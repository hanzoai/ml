//! Backend-agnostic, FFI-free native graph-capture guard state machines for ROCm HIP Graphs,
//! CUDA Graphs, and Vulkan Command Graphs (`VkGraph`).
//!
//! Kept free of HIP/CUDA/Vulkan driver FFI so every capture-safety invariant — immutable pinned
//! const-slab bump allocation, fail-closed blocking-H2D/D2H rejection, ROCm const-cache pinning,
//! CUDA graph-private allocation isolation, and Vulkan graph-lifetime pool reservation — compiles
//! and is unit-tested on every platform (including macOS without ROCm/CUDA/Vulkan toolkits).

#![allow(dead_code)]

use crate::Result;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

/// Maximum byte size of a single capture-time constant/metadata upload eligible for immutable
/// pinned async H2D staging (covers all DSL `meta`/`dims`/`scale` buffers).
pub const CAPTURE_CONST_MAX_BYTES: usize = 4096;

/// Default process-lifetime pinned host slab size for capture-time immutable const uploads (4 MiB).
/// Holds >= 16,384 distinct 256-byte-aligned DSL metadata entries without ever wrapping or syncing.
pub const CAPTURE_CONST_SLAB_BYTES: usize = 4 * 1024 * 1024;

/// Cache-line / DMA alignment for immutable pinned const-slab allocations.
pub const CAPTURE_CONST_ALIGN: usize = 256;

/// Bump-only, never-recycling offset allocator over a pinned host slab used for capture-time
/// `hipMemcpyAsync` / `cuMemcpyHtoDAsync` uploads.
///
/// A ring buffer (`Staging`) is UNSAFE during graph capture because:
/// 1. Wrapping calls `hipEventSynchronize`, which trips `HIP 906 (hipErrorStreamCaptureImplicit)`.
/// 2. Reusing a ring slot overwrites the host source bytes read by a captured graph's memcpy node
///    on subsequent replays.
///
/// This slab is strictly monotonic: once a slice is written for a captured graph, its offset is
/// never recycled and no synchronization call is ever issued. If exhausted (or if `bytes` exceeds
/// [`CAPTURE_CONST_MAX_BYTES`]), allocation fails closed with a clear descriptive error.
#[derive(Clone, Debug)]
pub struct CaptureConstSlabState {
    capacity: usize,
    used: usize,
    allocations: usize,
}

impl CaptureConstSlabState {
    pub const fn new(capacity: usize) -> Self {
        Self {
            capacity,
            used: 0,
            allocations: 0,
        }
    }

    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    pub const fn used(&self) -> usize {
        self.used
    }

    pub const fn remaining(&self) -> usize {
        self.capacity.saturating_sub(self.used)
    }

    pub const fn allocations(&self) -> usize {
        self.allocations
    }

    /// Reserve an aligned, immutable byte offset `[offset .. offset + bytes]` in the pinned slab.
    ///
    /// Fails closed if `bytes > CAPTURE_CONST_MAX_BYTES` or if the slab does not have enough
    /// remaining capacity.
    pub fn alloc_offset(&mut self, backend: &str, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Ok(self.used);
        }
        if bytes > CAPTURE_CONST_MAX_BYTES {
            crate::bail!(
                "{backend} graph capture: refusing H2D upload of {bytes} bytes \
                 (exceeds capture-const limit {CAPTURE_CONST_MAX_BYTES} B; pre-stage before capture \
                 to avoid blocking sync H2D)"
            );
        }
        let aligned = bytes.next_multiple_of(CAPTURE_CONST_ALIGN);
        let next = self.used.saturating_add(aligned);
        if next > self.capacity {
            crate::bail!(
                "{backend} graph capture: immutable pinned const slab exhausted \
                 ({} + {aligned} > {} bytes across {} allocations); pre-warm DSL constants before capture",
                self.used,
                self.capacity,
                self.allocations,
            );
        }
        let offset = self.used;
        self.used = next;
        self.allocations += 1;
        Ok(offset)
    }
}

/// Decision returned by [`decide_rocm_capture_htod`] for a host-to-device upload on ROCm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RocmHtodAction {
    /// Zero-byte upload: no memcpy required.
    ZeroLen,
    /// Outside hipGraph capture: normal ring-staged or direct H2D copy.
    NormalHtod,
    /// Inside hipGraph capture: copy into immutable pinned slab and issue `hipMemcpyAsync` on the
    /// active HIP stream (NEVER blocking `hipMemcpy`, which trips HIP 906).
    CaptureAsyncPinned { bytes: usize },
}

/// Fail-closed policy for ROCm H2D uploads: never allows blocking `hipMemcpy` during capture.
pub fn decide_rocm_capture_htod(capturing: bool, bytes: usize) -> Result<RocmHtodAction> {
    if bytes == 0 {
        return Ok(RocmHtodAction::ZeroLen);
    }
    if !capturing {
        return Ok(RocmHtodAction::NormalHtod);
    }
    if bytes > CAPTURE_CONST_MAX_BYTES {
        crate::bail!(
            "ROCm hipGraph capture: blocking H2D upload of {bytes} bytes forbidden \
             (would trigger HIP 906 hipErrorStreamCaptureImplicit; pre-stage tensor before capture \
             or keep DSL metadata <= {CAPTURE_CONST_MAX_BYTES} bytes)"
        );
    }
    Ok(RocmHtodAction::CaptureAsyncPinned { bytes })
}

/// Decision returned by [`decide_cuda_dsl_const_miss`] when a CUDA `dsl_const_*` lookup misses
/// the persistent per-device cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaConstMissAction {
    /// Outside CUDA graph capture: upload via `clone_htod` and insert into persistent global cache.
    EagerUploadAndCache,
    /// Inside CUDA graph capture: allocate a stream-ordered graph-local `CudaSlice`, upload via
    /// `cuMemcpyHtoDAsync` from the pre-allocated immutable pinned slab, and **DO NOT** insert
    /// into the global cache (preventing graph-private `cuMemAllocAsync` pointers from leaking to
    /// future eager calls or other graphs).
    CaptureGraphLocalAsyncNoGlobalCache { bytes: usize },
}

/// Fail-closed policy for CUDA DSL constant cache misses.
pub fn decide_cuda_dsl_const_miss(
    capturing: bool,
    bytes: usize,
    pinned_slab_ready: bool,
) -> Result<CudaConstMissAction> {
    if !capturing {
        return Ok(CudaConstMissAction::EagerUploadAndCache);
    }
    if bytes > CAPTURE_CONST_MAX_BYTES {
        crate::bail!(
            "CUDA graph capture: dsl_const_* cache miss for {bytes} bytes exceeds capture limit \
             ({CAPTURE_CONST_MAX_BYTES} B); blocking H2D upload is forbidden during stream capture \
             — pre-warm constants before begin_capture"
        );
    }
    if !pinned_slab_ready {
        crate::bail!(
            "CUDA graph capture: dsl_const_* cache miss ({bytes} B) while capturing without a \
             pre-allocated pinned const slab; call CudaDevice::capture() or \
             enable_cuda_graph_htod_cache() (or pre-warm constants) before begin_capture"
        );
    }
    Ok(CudaConstMissAction::CaptureGraphLocalAsyncNoGlobalCache { bytes })
}

/// Always forbid blocking D2H readbacks while a CUDA stream capture is active (even if the caller
/// began capture directly without `enable_cuda_graph_htod_cache`).
pub fn check_cuda_capture_d2h(capturing: bool, op: &str) -> Result<()> {
    if capturing {
        crate::bail!(
            "{op} during CUDA graph capture: blocking device-to-host readbacks are forbidden \
             while stream capture is active"
        );
    }
    Ok(())
}

/// Decision for Vulkan metadata uploads (`upload_u32` / `upload_f32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanUploadPath {
    /// Normal eager path: device-selected pool allocation + direct map or staged copy.
    Standard,
    /// During `VkGraph` command-buffer capture: MUST allocate a `HOST_VISIBLE | HOST_COHERENT`
    /// `STORAGE_BUFFER` and write directly via `vkMapMemory`, bypassing `staged_upload` /
    /// `flush()` / `copy_buffer_blocking` so capture hazard-tracking is never clobbered.
    CaptureHostVisibleDirectMap,
}

/// Select the capture-safe Vulkan upload path.
pub const fn decide_vulkan_upload_path(capturing: bool) -> VulkanUploadPath {
    if capturing {
        VulkanUploadPath::CaptureHostVisibleDirectMap
    } else {
        VulkanUploadPath::Standard
    }
}

/// Fail closed if any blocking Vulkan transfer, readback, or `device_wait_idle` is attempted
/// while a `VkGraph` command-buffer capture is in flight.
pub fn check_vulkan_not_capturing(capturing: bool, op: &str) -> Result<()> {
    if capturing {
        crate::bail!(
            "vulkan: `{op}` is forbidden during command-graph capture \
             (would flush/wait mid-capture or clobber VkGraph hazard barriers)"
        );
    }
    Ok(())
}

/// Pure, CPU-testable model of ROCm's pinned const-cache + capture-miss async upload guard.
#[derive(Default)]
pub struct RocmConstCacheModel<K: Eq + Hash + Clone> {
    eager: HashMap<K, usize>,
    pinned: HashMap<K, usize>,
    next_ptr: usize,
    slab: Option<CaptureConstSlabState>,
}

impl<K: Eq + Hash + Clone> RocmConstCacheModel<K> {
    pub fn new(slab_capacity: usize) -> Self {
        Self {
            eager: HashMap::new(),
            pinned: HashMap::new(),
            next_ptr: 0x1000,
            slab: Some(CaptureConstSlabState::new(slab_capacity)),
        }
    }

    /// Look up or upload `key` (`bytes` payload). Returns `(device_ptr, used_async_pinned)`.
    pub fn get_or_upload(
        &mut self,
        key: K,
        bytes: usize,
        capturing: bool,
    ) -> Result<(usize, bool)> {
        if let Some(&ptr) = self.pinned.get(&key) {
            return Ok((ptr, false));
        }
        if let Some(&ptr) = self.eager.get(&key) {
            if capturing {
                self.pinned.insert(key, ptr);
            }
            return Ok((ptr, false));
        }
        let action = decide_rocm_capture_htod(capturing, bytes)?;
        let used_async_pinned = match action {
            RocmHtodAction::ZeroLen | RocmHtodAction::NormalHtod => false,
            RocmHtodAction::CaptureAsyncPinned { bytes } => {
                let slab = self.slab.as_mut().ok_or_else(|| {
                    crate::Error::Msg(
                        "ROCm hipGraph capture: pinned const slab not initialized".into(),
                    )
                })?;
                let _off = slab.alloc_offset("ROCm hipGraph", bytes)?;
                true
            }
        };
        let ptr = self.next_ptr;
        self.next_ptr += 0x100;
        if capturing {
            self.pinned.insert(key, ptr);
        } else {
            self.eager.insert(key, ptr);
        }
        Ok((ptr, used_async_pinned))
    }

    /// Simulate eager cache eviction (`guard.clear()`): pinned capture pointers MUST survive.
    pub fn clear_eager(&mut self) {
        self.eager.clear();
    }

    pub fn is_pinned(&self, key: &K) -> bool {
        self.pinned.contains_key(key)
    }
}

/// Pure, CPU-testable model of Vulkan `BufPool` + `VkGraph` graph-lifetime reservation.
#[derive(Default)]
pub struct VulkanPoolReservationModel {
    capture_depth: usize,
    pending: Vec<usize>,
    free: HashSet<usize>,
    reserved: Vec<usize>,
    next_handle: usize,
}

impl VulkanPoolReservationModel {
    pub fn new() -> Self {
        Self {
            capture_depth: 0,
            pending: Vec::new(),
            free: HashSet::new(),
            reserved: Vec::new(),
            next_handle: 1,
        }
    }

    pub fn begin_capture(&mut self) -> Result<()> {
        if self.capture_depth > 0 {
            crate::bail!("vulkan graph capture already in flight");
        }
        self.capture_depth = 1;
        Ok(())
    }

    pub fn alloc(&mut self) -> usize {
        if let Some(&h) = self.free.iter().next() {
            self.free.remove(&h);
            return h;
        }
        let h = self.next_handle;
        self.next_handle += 1;
        h
    }

    pub fn drop_buf(&mut self, handle: usize) {
        if self.capture_depth > 0 {
            self.reserved.push(handle);
        } else {
            self.pending.push(handle);
        }
    }

    pub fn end_capture(&mut self) -> Result<Vec<usize>> {
        if self.capture_depth == 0 {
            crate::bail!("vulkan graph end_capture with no capture in flight");
        }
        self.capture_depth = 0;
        Ok(std::mem::take(&mut self.reserved))
    }

    pub fn drop_graph(&mut self, mut graph_reserved: Vec<usize>) {
        self.pending.append(&mut graph_reserved);
    }

    pub fn reclaim(&mut self) {
        for h in self.pending.drain(..) {
            self.free.insert(h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_const_slab_aligns_monotonically_and_fails_closed_on_overflow() {
        let mut slab = CaptureConstSlabState::new(1024);
        assert_eq!(slab.alloc_offset("ROCm", 12).unwrap(), 0);
        assert_eq!(slab.used(), 256);
        assert_eq!(slab.alloc_offset("ROCm", 256).unwrap(), 256);
        assert_eq!(slab.used(), 512);
        assert_eq!(slab.alloc_offset("ROCm", 300).unwrap(), 512);
        assert_eq!(slab.used(), 1024);
        assert_eq!(slab.remaining(), 0);
        assert_eq!(slab.allocations(), 3);

        // Next non-empty upload must fail closed (never wrap, never sync).
        let err = slab.alloc_offset("ROCm", 4).unwrap_err().to_string();
        assert!(err.contains("exhausted"), "unexpected error: {err}");

        // Oversized single upload fails closed immediately.
        let mut big_slab = CaptureConstSlabState::new(CAPTURE_CONST_SLAB_BYTES);
        let err = big_slab
            .alloc_offset("CUDA", CAPTURE_CONST_MAX_BYTES + 4)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds capture-const limit"));
    }

    #[test]
    fn rocm_capture_guard_uses_async_pinned_on_miss_and_pins_across_clear() {
        let mut cache = RocmConstCacheModel::<Vec<u32>>::new(2048);

        // 1. Warmup upload outside capture uses normal H2D.
        let (warm_ptr, async_used) = cache.get_or_upload(vec![1, 2, 3], 12, false).unwrap();
        assert!(!async_used);
        assert!(!cache.is_pinned(&vec![1, 2, 3]));

        // 2. Hit during capture pins the warmed pointer with zero new upload.
        let (hit_ptr, async_used) = cache.get_or_upload(vec![1, 2, 3], 12, true).unwrap();
        assert_eq!(hit_ptr, warm_ptr);
        assert!(!async_used);
        assert!(cache.is_pinned(&vec![1, 2, 3]));

        // 3. Cold miss during capture routes through immutable pinned async H2D (never blocking hipMemcpy / HIP 906).
        let (cold_ptr, async_used) = cache.get_or_upload(vec![9, 8, 7], 12, true).unwrap();
        assert!(async_used);
        assert!(cache.is_pinned(&vec![9, 8, 7]));

        // 4. Oversized upload during capture fails closed with descriptive HIP 906 guard error.
        let err = cache
            .get_or_upload(vec![0u32; 2048], 8192, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("HIP 906"));

        // 5. Eager cache clear never evicts either captured pointer.
        cache.clear_eager();
        assert_eq!(
            cache.get_or_upload(vec![1, 2, 3], 12, false).unwrap().0,
            warm_ptr
        );
        assert_eq!(
            cache.get_or_upload(vec![9, 8, 7], 12, false).unwrap().0,
            cold_ptr
        );
    }

    #[test]
    fn cuda_capture_guard_never_caches_graph_local_pointers_and_blocks_d2h() {
        assert_eq!(
            decide_cuda_dsl_const_miss(false, 16, false).unwrap(),
            CudaConstMissAction::EagerUploadAndCache
        );
        assert_eq!(
            decide_cuda_dsl_const_miss(true, 16, true).unwrap(),
            CudaConstMissAction::CaptureGraphLocalAsyncNoGlobalCache { bytes: 16 }
        );
        // Without a pre-allocated pinned slab, capture miss must fail closed (never blocking clone_htod).
        assert!(decide_cuda_dsl_const_miss(true, 16, false).is_err());
        // Oversized capture miss must fail closed even with slab ready.
        assert!(decide_cuda_dsl_const_miss(true, CAPTURE_CONST_MAX_BYTES + 1, true).is_err());

        // D2H always fails closed during capture.
        assert!(check_cuda_capture_d2h(false, "clone_dtoh").is_ok());
        assert!(check_cuda_capture_d2h(true, "clone_dtoh").is_err());
        assert!(check_cuda_capture_d2h(true, "memcpy_dtoh").is_err());
    }

    #[test]
    fn vulkan_capture_guard_enforces_direct_map_and_graph_lifetime_pool_reservation() {
        assert_eq!(decide_vulkan_upload_path(false), VulkanUploadPath::Standard);
        assert_eq!(
            decide_vulkan_upload_path(true),
            VulkanUploadPath::CaptureHostVisibleDirectMap
        );
        assert!(check_vulkan_not_capturing(false, "staged_upload").is_ok());
        for forbidden in [
            "staged_upload",
            "staged_readback",
            "copy_buffer_blocking",
            "read_f32",
            "read_u32",
            "synchronize",
        ] {
            assert!(check_vulkan_not_capturing(true, forbidden).is_err());
        }

        // Verify VkGraph pool reservation keeps captured DSL scratch & metadata non-aliasing
        // for the exact lifetime of the graph, then returns handles to the pool on graph drop.
        let mut pool = VulkanPoolReservationModel::new();
        pool.begin_capture().unwrap();
        let meta = pool.alloc();
        let partial = pool.alloc();
        // Both drop inside flash_attn_paged_dsl while capturing -> reserved, NOT recycled.
        pool.drop_buf(meta);
        pool.drop_buf(partial);
        pool.reclaim();
        // Next op during capture MUST receive a distinct handle (zero aliasing!).
        let next = pool.alloc();
        assert_ne!(next, meta);
        assert_ne!(next, partial);
        pool.drop_buf(next);

        let graph_handles = pool.end_capture().unwrap();
        assert_eq!(graph_handles, vec![meta, partial, next]);

        // Even after capture ends, while VkGraph is alive, none of its handles may be reused.
        pool.reclaim();
        let live_eager = pool.alloc();
        assert!(!graph_handles.contains(&live_eager));

        // Dropping VkGraph returns its working set cleanly to pending -> free on next reclaim.
        pool.drop_graph(graph_handles);
        pool.reclaim();
        let reused = pool.alloc();
        assert!([meta, partial, next].contains(&reused));
    }
}
