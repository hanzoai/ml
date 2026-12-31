use crate::metal_pool::{buf_size, MetalBufferCache, PoolKind};
use crate::{DType, Result};

use hanzo_metal_kernels::{
    metal::{
        BlitCommandsGuard, Buffer, Commands, CommandsGuard, Device, MTLResourceOptions,
        MetalGraphBatchGuard, ResidencySet,
    },
    Kernels,
};
use objc2_foundation::NSURL;
use objc2_metal::{
    MTLCaptureDescriptor, MTLCaptureDestination, MTLCaptureManager, MTLCompileOptions,
    MTLMathFloatingPointFunctions, MTLMathMode,
};
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

use super::MetalError;

/// Unique identifier for metal devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    pub(crate) fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

#[derive(Clone)]
pub struct MetalDevice {
    /// Unique identifier, the registryID is not sufficient as it identifies the GPU rather than
    /// the device itself.
    pub(crate) id: DeviceId,

    /// Raw metal device: <https://developer.apple.com/documentation/metal/mtldevice?language=objc>
    pub(crate) device: Device,

    pub(crate) commands: Arc<Commands>,

    /// Bounded buffer pool covering both `StorageModeShared` (`RESOURCE_OPTIONS`) and
    /// `StorageModePrivate` (`PRIVATE_RESOURCE_OPTIONS`) allocations.
    ///
    /// Buffers are stored in `BTreeMap` size buckets wrapped in [`Arc`]. Whenever a buffer has
    /// sole ownership (`Arc::strong_count == 1`, checked via `Arc::get_mut`), it is idle and
    /// eligible for bounded size-ratio reuse (`<= 2 * requested`) or LRU/oversized eviction
    /// once combined idle bytes exceed the configured cap (`HANZO_METAL_BUFFER_CACHE_MB`,
    /// default 512 MiB; `0` disables caching).
    ///
    /// Lock discipline: `buffer_cache` is NEVER held while calling Metal allocation APIs,
    /// `residency_set`, or `commands` (`retire_buffers` runs after dropping the pool lock).
    pub(crate) buffer_cache: Arc<Mutex<MetalBufferCache<Buffer>>>,

    /// Simple keeper struct to keep track of the already compiled kernels so we can reuse them.
    /// Heavily used by [`hanzo_metal_kernels`]
    pub(crate) kernels: Arc<Kernels>,
    /// Seed for random number generation.
    pub(crate) seed: Arc<Mutex<Buffer>>,
    /// Last seed value set on this device.
    pub(crate) seed_value: Arc<RwLock<u64>>,
    /// Residency set registered on the command queue.
    pub(crate) residency_set: Arc<ResidencySet>,
    /// Compiled DSL (`kernel_msl`) pipelines by entry name. `dispatch_dsl` used to call
    /// `compile_msl` (source -> library -> pipeline) on EVERY dispatch, so any timing through it
    /// measured codegen, not the kernel. Compile once per device, reuse forever.
    pub(crate) dsl_pipelines:
        Arc<RwLock<std::collections::HashMap<String, hanzo_metal_kernels::metal::ComputePipeline>>>,
    /// Immutable u32 kernel-argument buffers by content (`dsl_const_u32`), so a DSL dispatch on the
    /// decode path allocates nothing.
    pub(crate) dsl_consts: Arc<RwLock<std::collections::HashMap<Vec<u32>, Arc<Buffer>>>>,
}

// Resource options used for creating buffers. Shared storage mode allows both CPU and GPU to access the buffer.
pub const RESOURCE_OPTIONS: MTLResourceOptions = objc2_metal::MTLResourceOptions(
    MTLResourceOptions::StorageModeShared.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);
// Resource options used for `new_private_buffer`. This uses `private` where supported.
#[cfg(target_os = "ios")]
pub const PRIVATE_RESOURCE_OPTIONS: MTLResourceOptions = RESOURCE_OPTIONS;
#[cfg(not(target_os = "ios"))]
pub const PRIVATE_RESOURCE_OPTIONS: MTLResourceOptions = objc2_metal::MTLResourceOptions(
    MTLResourceOptions::StorageModePrivate.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);

impl std::fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MetalDevice({:?})", self.id)
    }
}

impl std::ops::Deref for MetalDevice {
    type Target = Device;

    fn deref(&self) -> &Self::Target {
        &self.device
    }
}

impl MetalDevice {
    /// Compile a raw MSL source string into a compute pipeline. cubecl-generated MSL (extracted via
    /// CUBECL_DEBUG_LOG, see tools/dsl/msl_extract.sh) drops in here, so a `#[kernel]` runs through the
    /// same Metal pipeline as every hand-written kernel -- the Metal twin of the Vulkan kernel_spv path.
    pub fn compile_msl(
        &self,
        func_name: &str,
        msl: &str,
    ) -> Result<hanzo_metal_kernels::metal::ComputePipeline> {
        let opts = MTLCompileOptions::new();
        let fast_math = !matches!(
            std::env::var("METAL_ENABLE_FAST_MATH").as_deref(),
            Ok("0") | Ok("false") | Ok("FALSE")
        );
        if fast_math {
            opts.setMathMode(MTLMathMode::Fast);
            opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
        } else {
            opts.setMathMode(MTLMathMode::Relaxed);
            opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        }
        let lib = self
            .device
            .new_library_with_source(msl, Some(&opts))
            .map_err(MetalError::from)?;
        let func = lib
            .get_function(func_name, None)
            .map_err(MetalError::from)?;
        let pl = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(MetalError::from)?;
        Ok(pl)
    }
    pub fn id(&self) -> DeviceId {
        self.id
    }

    pub fn metal_device(&self) -> &Device {
        &self.device
    }

    fn retire_buffers(&self, evicted: Vec<Arc<Buffer>>) {
        if !evicted.is_empty() {
            self.commands.retire_buffers(evicted, &self.residency_set);
        }
    }

    fn drop_unused_buffers(&self) -> Result<()> {
        let evicted = {
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            cache.drain_all_idle()
        };
        self.retire_buffers(evicted);
        Ok(())
    }

    /// Synchronize all pending GPU work and release every unreferenced cached Metal
    /// buffer (shared and private) back to macOS.
    ///
    /// Safe to call after dropping frozen model layers, after scoring passes, or
    /// periodically between training steps. Live tensors and in-flight GPU work
    /// are never disturbed.
    pub fn clear_buffer_cache(&self) -> Result<()> {
        self.wait_until_completed()
    }

    /// Configured idle buffer-pool byte cap (`0` = caching disabled).
    pub fn buffer_cache_cap_bytes(&self) -> Result<usize> {
        let cache = self.buffer_cache.lock().map_err(MetalError::from)?;
        Ok(cache.max_cached_bytes())
    }

    /// Update the idle buffer-pool byte cap and safely retire any idle buffers
    /// exceeding the new cap.
    pub fn set_buffer_cache_cap_bytes(&self, max_cached_bytes: usize) -> Result<()> {
        let evicted = {
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            cache.set_max_cached_bytes(max_cached_bytes)
        };
        self.retire_buffers(evicted);
        Ok(())
    }

    /// Current idle (`strong_count == 1`) bytes retained across shared and private pools.
    pub fn cached_idle_bytes(&self) -> Result<usize> {
        let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
        Ok(cache.idle_bytes())
    }

    pub fn command_encoder<'a>(&'a self) -> Result<CommandsGuard<'a>> {
        let command_encoder = self.commands.command_encoder().map_err(MetalError::from)?;
        Ok(command_encoder)
    }

    pub fn blit_command_encoder(&self) -> Result<BlitCommandsGuard<'_>> {
        let command_encoder = self
            .commands
            .blit_command_encoder()
            .map_err(MetalError::from)?;
        Ok(command_encoder)
    }

    pub fn wait_until_completed(&self) -> Result<()> {
        self.commands
            .wait_until_completed()
            .map_err(MetalError::from)?;

        self.drop_unused_buffers()?;
        Ok(())
    }

    /// Commit and wait on the command buffer holding the caller's own work. This is what a CPU readback
    /// needs: [`Self::wait_until_completed`] waits on the last in-flight buffer, which a concurrent
    /// flush on another thread may already have taken, returning before this caller's work has run.
    pub fn flush_and_wait_current(&self) -> Result<()> {
        self.commands
            .flush_and_wait_current()
            .map_err(MetalError::from)?;

        self.drop_unused_buffers()?;
        Ok(())
    }

    pub fn kernels(&self) -> &Kernels {
        &self.kernels
    }

    /// Encoders taken and command buffers committed so far.
    pub fn counts(&self) -> (u64, u64) {
        self.commands.totals()
    }

    /// Runs `f` with its dispatches on one command buffer.
    pub fn batch<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let _hold = self.commands.hold();
        f()
    }

    /// Open a native Metal graph-batching scope: dispatches coalesce into ONE single
    /// `MTLCommandBuffer` (up to `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER = 4096`, env-overridable)
    /// while preserving `MTLResidencySet` residency and fail-closed safety.
    ///
    /// Pair with [`Self::end_graph_batch_scope`], or prefer the RAII [`Self::graph_batch_guard`].
    pub fn begin_graph_batch_scope(&self) -> usize {
        self.commands.begin_graph_batch_scope()
    }

    /// Close a native Metal graph-batching scope opened by [`Self::begin_graph_batch_scope`],
    /// committing the single coalesced `MTLCommandBuffer` when the outermost scope closes and
    /// restoring normal per-buffer batching.
    pub fn end_graph_batch_scope(&self) -> Result<usize> {
        self.commands
            .end_graph_batch_scope()
            .map_err(|e| MetalError::from(e).into())
    }

    /// True while a native Metal graph-batching scope is active on this device.
    pub fn is_graph_batch_active(&self) -> bool {
        self.commands.is_graph_batch_active()
    }

    /// Open an RAII [`MetalGraphBatchGuard`] that coalesces all dispatches until drop (or
    /// explicit [`MetalGraphBatchGuard::finish`]), committing once cleanly and restoring normal
    /// batching even on early error return.
    pub fn graph_batch_guard(&self) -> MetalGraphBatchGuard<'_> {
        self.commands.graph_batch_guard()
    }

    /// Execute `f` inside a native Metal graph-batching scope, committing the single coalesced
    /// `MTLCommandBuffer` once when `f` completes.
    pub fn with_graph_batch<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let guard = self.graph_batch_guard();
        let out = f()?;
        guard.finish().map_err(MetalError::from)?;
        Ok(out)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Registers buffers in the device's residency set, keeping them
    /// permanently GPU-resident instead of paying per-command-buffer residency
    /// bookkeeping. Useful for buffers hanzo did not allocate, e.g.
    /// `newBufferWithBytesNoCopy` views over an mmap'd weights file. No-op on
    /// systems without residency-set support.
    pub fn register_buffers<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        self.residency_set.insert_batch(bufs);
    }

    /// Unregisters buffers previously passed to `register_buffers`, releasing
    /// the set's retain so they can be deallocated. Only unregister buffers
    /// you registered yourself, after GPU work referencing them has completed.
    pub fn unregister_buffers<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        self.residency_set.remove_batch(bufs);
    }

    /// Returns a builder for buffer allocation. See `BufferBuilder`.
    pub fn new_buffer_builder(&self) -> BufferBuilder<'_> {
        BufferBuilder::new(self)
    }

    /// Creates a new buffer (not necessarily zeroed).
    ///
    /// Uses StorageModePrivate on macOS for faster GPU access (no CPU coherency overhead).
    /// Falls back to StorageModeShared on iOS where Private is not always available.
    pub fn new_buffer(
        &self,
        element_count: usize,
        dtype: DType,
        _name: &str,
    ) -> Result<Arc<Buffer>> {
        let size = element_count * dtype.size_in_bytes();
        let evicted = {
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            if let Some(b) = cache.find_available(PoolKind::Private, size) {
                return Ok(b);
            }
            cache.evict_excess_idle()
        };
        self.retire_buffers(evicted);

        let alloc_size = buf_size(size);
        let new_buffer = self
            .device
            .new_buffer(alloc_size, PRIVATE_RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let actual_len = new_buffer.length();
        let new_buffer = Arc::new(new_buffer);
        {
            // Insert into the pool BEFORE registering in `residency_set` so a poisoned
            // mutex error can never leave an orphaned `MTLResidencySet` retain.
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            cache.insert(PoolKind::Private, actual_len, new_buffer.clone());
        }
        self.residency_set.insert(&new_buffer);
        Ok(new_buffer)
    }

    /// Creates a new private buffer (not necessarily zeroed).
    ///
    /// This is intentionally not in the Metal buffer pool to allow the efficient implementation of persistent buffers.
    pub fn new_private_buffer(
        &self,
        element_count: usize,
        dtype: DType,
        _name: &str,
    ) -> Result<Arc<Buffer>> {
        let size = element_count * dtype.size_in_bytes();
        let buffer = self
            .device
            .new_buffer(size, PRIVATE_RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let buffer = Arc::new(buffer);
        self.residency_set.insert(&buffer);
        Ok(buffer)
    }

    /// Creates a new buffer from data.
    ///
    /// Does not require synchronization, as [newBufferWithBytes](https://developer.apple.com/documentation/metal/mtldevice/1433429-newbufferwithbytes)
    /// allocates the buffer and copies over the existing data before returning the MTLBuffer.
    pub fn new_buffer_with_data<T>(&self, data: &[T]) -> Result<Arc<Buffer>> {
        let size = core::mem::size_of_val(data);
        // An empty tensor is a real tensor with nothing to copy. Metal returns nil for a
        // zero-length buffer, so take the pooled path, which rounds the length up to one.
        if size == 0 {
            return self.allocate_buffer(0);
        }
        let evicted = {
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            cache.evict_excess_idle()
        };
        self.retire_buffers(evicted);

        let new_buffer = self
            .device
            .new_buffer_with_data(data.as_ptr().cast(), size, RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let actual_len = new_buffer.length();
        let new_buffer = Arc::new(new_buffer);
        {
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            cache.insert(PoolKind::Shared, actual_len, new_buffer.clone());
        }
        self.residency_set.insert(&new_buffer);
        Ok(new_buffer)
    }

    pub fn allocate_zeros(&self, size_in_bytes: usize) -> Result<Arc<Buffer>> {
        let buffer = self.allocate_buffer(size_in_bytes)?;
        let mut blit = self.blit_command_encoder()?;
        blit.set_label("zeros");
        blit.fill_buffer(&buffer, (0, buffer.length()), 0);
        /*
        // Alternative impl
        if size_in_bytes > 0 {
            let encoder = self.command_encoder()?;
            call_const_fill(
                &self.device,
                &encoder,
                &self.kernels,
                "fill_u8",
                size_in_bytes,
                &buffer,
                0u8,
            )
            .map_err(crate::Error::wrap)?;
        }
        */
        Ok(buffer)
    }

    /// The critical allocator algorithm
    pub fn allocate_buffer(&self, size: usize) -> Result<Arc<Buffer>> {
        let evicted = {
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            if let Some(b) = cache.find_available(PoolKind::Shared, size) {
                return Ok(b);
            }
            cache.evict_excess_idle()
        };
        self.retire_buffers(evicted);

        let alloc_size = buf_size(size);
        let new_buffer = self
            .device
            .new_buffer(alloc_size, RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let actual_len = new_buffer.length();
        let new_buffer = Arc::new(new_buffer);
        {
            let mut cache = self.buffer_cache.lock().map_err(MetalError::from)?;
            cache.insert(PoolKind::Shared, actual_len, new_buffer.clone());
        }
        self.residency_set.insert(&new_buffer);
        Ok(new_buffer)
    }

    /// Create a metal GPU capture trace on [`path`].
    pub fn capture<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let capture = unsafe { MTLCaptureManager::sharedCaptureManager() };
        let descriptor = MTLCaptureDescriptor::new();
        descriptor.setDestination(MTLCaptureDestination::GPUTraceDocument);
        descriptor.set_capture_device(self.device().as_ref());
        // The [set_output_url] call requires an absolute path so we convert it if needed.
        if path.as_ref().is_absolute() {
            let url = NSURL::from_file_path(path);
            descriptor.setOutputURL(url.as_deref());
        } else {
            let path = std::env::current_dir()?.join(path);
            let url = NSURL::from_file_path(path);
            descriptor.setOutputURL(url.as_deref());
        }

        capture
            .startCaptureWithDescriptor_error(&descriptor)
            .map_err(|e| MetalError::from(e.to_string()))?;
        Ok(())
    }
}

/// Applies the [`BufferBuilder`] label, clearing any stale label on a reused pooled buffer.
#[cfg(feature = "metal-debug-labels")]
#[inline]
fn buffer_label(buffer: &Buffer, label: Option<&str>) {
    buffer.set_label(label.unwrap_or("unlabeled"));
}
#[cfg(not(feature = "metal-debug-labels"))]
#[inline]
fn buffer_label(_buffer: &Buffer, _label: Option<&str>) {}

type DataUpload<'a> = Box<dyn FnOnce(&MetalDevice) -> Result<Arc<Buffer>> + 'a>;

enum BufferInit<'a> {
    Typed { elem_count: usize, dtype: DType },
    Size(usize),
    Zeros(usize),
    Data(DataUpload<'a>),
}

/// Builder for `MTLBuffer` allocations; pool reuse handled by [`MetalDevice`].
pub struct BufferBuilder<'a> {
    device: &'a MetalDevice,
    label: Option<&'a str>,
}

/// [`BufferBuilder`] with an init kind set; `build()` lives here.
pub struct ReadyBufferBuilder<'a> {
    device: &'a MetalDevice,
    init: BufferInit<'a>,
    label: Option<&'a str>,
}

impl<'a> BufferBuilder<'a> {
    fn new(device: &'a MetalDevice) -> Self {
        Self {
            device,
            label: None,
        }
    }

    /// Allocate elem_count * dtype size bytes, uninitialized, private storage.
    pub fn with_size_for(self, elem_count: usize, dtype: DType) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Typed { elem_count, dtype })
    }

    /// Allocate size bytes, uninitialized, shared storage.
    pub fn with_size(self, size: usize) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Size(size))
    }

    /// Allocate size bytes, zero-filled, shared storage. Pool rounding may make
    /// the allocation larger than size; the extra bytes are also zeroed.
    pub fn with_zeros(self, size: usize) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Zeros(size))
    }

    /// Allocate a shared buffer initialized from data. Always allocates; does not
    /// reuse the pool.
    pub fn with_data<T>(self, data: &'a [T]) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Data(Box::new(move |device| {
            device.new_buffer_with_data(data)
        })))
    }

    pub fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    #[inline]
    fn ready(self, init: BufferInit<'a>) -> ReadyBufferBuilder<'a> {
        ReadyBufferBuilder {
            device: self.device,
            init,
            label: self.label,
        }
    }
}

impl<'a> ReadyBufferBuilder<'a> {
    pub fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    pub fn build(self) -> Result<Arc<Buffer>> {
        let buffer = match self.init {
            BufferInit::Typed { elem_count, dtype } => {
                self.device.new_buffer(elem_count, dtype, "")?
            }
            BufferInit::Size(size) => self.device.allocate_buffer(size)?,
            BufferInit::Zeros(size) => self.device.allocate_zeros(size)?,
            BufferInit::Data(upload) => upload(self.device)?,
        };
        buffer_label(&buffer, self.label);
        Ok(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buf_size_exact_powers_of_two() {
        assert_eq!(buf_size(1), 1);
        assert_eq!(buf_size(2), 2);
        assert_eq!(buf_size(4), 4);
        assert_eq!(buf_size(8), 8);
        assert_eq!(buf_size(16), 16);
        assert_eq!(buf_size(1024), 1024);
    }

    #[test]
    fn test_buf_size_rounds_up() {
        assert_eq!(buf_size(3), 4);
        assert_eq!(buf_size(5), 8);
        assert_eq!(buf_size(6), 8);
        assert_eq!(buf_size(7), 8);
        assert_eq!(buf_size(9), 16);
        assert_eq!(buf_size(1000), 1024);
        assert_eq!(buf_size(1025), 2048);
    }

    #[test]
    fn test_buf_size_bf16_f16_scalar() {
        // BF16 and F16 are 2 bytes per element. A scalar tensor requests
        // a 2-byte buffer. This must not be rounded down to 1.
        assert_eq!(buf_size(2), 2);
    }

    #[test]
    fn test_metal_device_graph_batch_scope_coalesces_single_command_buffer() -> Result<()> {
        use crate::backend::BackendDevice;
        let dev = match MetalDevice::new(0) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };
        dev.wait_until_completed()?;
        assert!(!dev.is_graph_batch_active());

        // Allocate a resident buffer before scope to confirm MTLResidencySet stays intact.
        let buf = dev.allocate_buffer(4096)?;
        assert_eq!(buf.length(), 4096);

        let (disp0, comm0) = dev.counts();
        dev.with_graph_batch(|| {
            assert!(dev.is_graph_batch_active());
            // 450 dispatches (~40-layer Zen 7 decode token) must coalesce into 1 CB (0 mid-token commits).
            for _ in 0..450 {
                let _enc = dev.command_encoder()?;
            }
            assert_eq!(
                dev.counts().1,
                comm0,
                "mid-token commit occurred inside Metal graph batch scope"
            );
            Ok(())
        })?;
        assert!(!dev.is_graph_batch_active());
        let (disp1, comm1) = dev.counts();
        assert_eq!(disp1 - disp0, 450);
        assert_eq!(
            comm1 - comm0,
            1,
            "with_graph_batch must flush exactly once at scope exit"
        );

        // Verify RAII drop commits cleanly even on early error return.
        let (_, comm2) = dev.counts();
        let err_res: Result<()> = (|| {
            let _guard = dev.graph_batch_guard();
            assert!(dev.is_graph_batch_active());
            for _ in 0..80 {
                let _enc = dev.command_encoder()?;
            }
            crate::bail!("simulated mid-step error");
        })();
        assert!(err_res.is_err());
        assert!(!dev.is_graph_batch_active());
        assert_eq!(dev.counts().1 - comm2, 1);

        // Verify explicit begin/end pair.
        let (_, comm3) = dev.counts();
        assert_eq!(dev.begin_graph_batch_scope(), 1);
        for _ in 0..90 {
            let _enc = dev.command_encoder()?;
        }
        assert_eq!(dev.counts().1, comm3);
        assert_eq!(dev.end_graph_batch_scope()?, 0);
        assert_eq!(dev.counts().1 - comm3, 1);

        dev.wait_until_completed()?;
        Ok(())
    }

    #[test]
    fn test_metal_buffer_pool_bounded_reuse_prevents_small_pinning_large() -> Result<()> {
        use crate::backend::BackendDevice;
        let dev = match MetalDevice::new(0) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };
        dev.clear_buffer_cache()?;

        // Allocate a 16 MiB shared buffer and drop it so it is idle in the pool.
        let big = dev.allocate_buffer(16 << 20)?;
        let big_ptr = Arc::as_ptr(&big);
        assert_eq!(big.length(), 16 << 20);
        drop(big);

        // Small allocations must NEVER reuse/pin the 16 MiB buffer.
        let scalar = dev.allocate_buffer(4)?;
        assert_eq!(scalar.length(), 4);
        assert_ne!(Arc::as_ptr(&scalar), big_ptr);

        let small = dev.allocate_buffer(4096)?;
        assert_eq!(small.length(), 4096);
        assert_ne!(Arc::as_ptr(&small), big_ptr);

        // Same-size and within-2x allocations DO hit the cached 16 MiB buffer.
        let reused_exact = dev.allocate_buffer(16 << 20)?;
        assert_eq!(Arc::as_ptr(&reused_exact), big_ptr);
        drop(reused_exact);

        let reused_within_2x = dev.allocate_buffer(10 << 20)?;
        assert_eq!(Arc::as_ptr(&reused_within_2x), big_ptr);
        drop(reused_within_2x);

        // Private pool obeys the same bounded size-ratio rule.
        let big_priv = dev.new_buffer(4 << 20, DType::F32, "big_priv")?; // 16 MiB
        let big_priv_ptr = Arc::as_ptr(&big_priv);
        drop(big_priv);

        let small_priv = dev.new_buffer(1024, DType::F32, "small_priv")?; // 4 KiB
        assert_eq!(small_priv.length(), 4096);
        assert_ne!(Arc::as_ptr(&small_priv), big_priv_ptr);

        let reused_priv = dev.new_buffer(4 << 20, DType::F32, "reused_priv")?;
        assert_eq!(Arc::as_ptr(&reused_priv), big_priv_ptr);
        drop(reused_priv);

        // Clearing cache releases the idle 16 MiB buffers even while small buffers stay live.
        dev.clear_buffer_cache()?;
        assert_eq!(dev.cached_idle_bytes()?, 0);
        assert_eq!(Arc::strong_count(&scalar), 2);
        assert_eq!(Arc::strong_count(&small), 2);
        assert_eq!(Arc::strong_count(&small_priv), 2);
        Ok(())
    }

    #[test]
    fn test_metal_buffer_pool_cap_eviction_and_zero_cap() -> Result<()> {
        use crate::backend::BackendDevice;
        let dev = match MetalDevice::new(0) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };
        dev.clear_buffer_cache()?;

        // Set cap to 4 MiB.
        let cap = 4 << 20;
        dev.set_buffer_cache_cap_bytes(cap)?;
        assert_eq!(dev.buffer_cache_cap_bytes()?, cap);

        // Hold 6 distinct 2 MiB buffers live simultaneously (12 MiB), then drop them all.
        let live: Vec<_> = (0..6)
            .map(|_| dev.new_buffer(512 << 10, DType::F32, "tmp"))
            .collect::<Result<Vec<_>>>()?;
        drop(live);
        assert_eq!(dev.cached_idle_bytes()?, 12 << 20);

        // Next cache-miss allocation (different size class: 64 KiB) evicts excess idle buffers <= cap.
        let probe = dev.new_buffer(16 << 10, DType::F32, "probe")?;
        assert!(
            dev.cached_idle_bytes()? <= cap,
            "idle bytes {} exceeded cap {cap}",
            dev.cached_idle_bytes()?
        );
        drop(probe);

        // Setting cap to 0 disables caching and immediately evicts all idle buffers.
        dev.set_buffer_cache_cap_bytes(0)?;
        assert_eq!(dev.cached_idle_bytes()?, 0);

        let a = dev.allocate_buffer(8192)?;
        // Stamp a non-zero sentinel into shared buffer `a`; Metal zero-initializes every
        // newly allocated MTLBuffer, so a non-reused fresh allocation will read back 0.
        unsafe {
            *a.contents() = 0xAA;
        }
        drop(a);
        let b = dev.allocate_buffer(8192)?;
        let first_byte = unsafe { *b.contents() };
        assert_eq!(
            first_byte, 0,
            "cap=0 must disable buffer cache reuse and allocate a fresh zeroed MTLBuffer"
        );
        assert_eq!(dev.cached_idle_bytes()?, 0);
        drop(b);

        dev.clear_buffer_cache()?;
        assert_eq!(dev.cached_idle_bytes()?, 0);
        Ok(())
    }

    #[test]
    fn test_metal_clear_buffer_cache_and_in_flight_gpu_safety() -> Result<()> {
        use crate::backend::BackendDevice;
        use crate::{Device as CoreDevice, Tensor};

        // CPU clear_buffer_cache is a no-op.
        CoreDevice::Cpu.clear_buffer_cache()?;

        let mdev = match MetalDevice::new(0) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };
        // Tight 1 MiB cap to force mid-flight evictions while GPU command buffers are pending.
        mdev.set_buffer_cache_cap_bytes(1 << 20)?;
        let dev = CoreDevice::Metal(mdev.clone());

        // Chain GPU ops with 4 MiB intermediates (> 1 MiB cap) dropped while still in-flight.
        let n = 1 << 20; // 1M f32 = 4 MiB
        let mut acc = Tensor::ones((n,), DType::F32, &dev)?;
        for _ in 0..6 {
            let step = Tensor::full(2.0f32, (n,), &dev)?;
            // `acc` and `step` are dropped as soon as the next op is encoded, while GPU work
            // referencing them is still uncommitted or in-flight.
            acc = (acc + step)?;
        }
        // Expected every element: 1.0 + 6 * 2.0 = 13.0.
        dev.clear_buffer_cache()?;
        assert_eq!(mdev.cached_idle_bytes()?, 0);

        let vals = acc.to_vec1::<f32>()?;
        assert_eq!(vals.len(), n);
        assert!((vals[0] - 13.0).abs() < 1e-5);
        assert!((vals[n - 1] - 13.0).abs() < 1e-5);

        drop(acc);
        dev.clear_buffer_cache()?;
        assert_eq!(mdev.cached_idle_bytes()?, 0);
        Ok(())
    }

    #[test]
    fn test_metal_buffer_pool_concurrent_threads_no_deadlock() -> Result<()> {
        use crate::backend::BackendDevice;
        use crate::{Device as CoreDevice, Tensor};
        use std::thread;

        let mdev = match MetalDevice::new(0) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };
        mdev.set_buffer_cache_cap_bytes(2 << 20)?;

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let d = mdev.clone();
            handles.push(thread::spawn(move || -> Result<()> {
                let core_dev = CoreDevice::Metal(d.clone());
                for iter in 0..16usize {
                    let size = if iter % 3 == 0 { 1 << 20 } else { 4096 };
                    let b_shared = d.allocate_buffer(size)?;
                    let b_priv = d.new_buffer(size / 4, DType::F32, "conc")?;
                    assert!(b_shared.length() >= size && b_shared.length() <= size * 2);
                    assert!(b_priv.length() >= size && b_priv.length() <= size * 2);
                    drop(b_shared);
                    drop(b_priv);

                    let t = Tensor::full((tid + 1) as f32, (256,), &core_dev)?;
                    let doubled = (&t + &t)?;
                    let v = doubled.to_vec1::<f32>()?;
                    assert!((v[0] - 2.0 * (tid + 1) as f32).abs() < 1e-5);

                    if iter % 5 == 0 {
                        core_dev.clear_buffer_cache()?;
                    }
                }
                Ok(())
            }));
        }

        for h in handles {
            h.join().expect("worker thread panicked")?;
        }
        mdev.clear_buffer_cache()?;
        assert_eq!(mdev.cached_idle_bytes()?, 0);
        Ok(())
    }

    #[test]
    fn test_metal_concurrent_flush_and_wait_vs_clear_buffer_cache_no_uaf() -> Result<()> {
        use crate::backend::BackendDevice;
        use crate::{Device as CoreDevice, Tensor};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::thread;

        let mdev = match MetalDevice::new(0) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };
        mdev.set_buffer_cache_cap_bytes(1 << 20)?;
        let core_dev = CoreDevice::Metal(mdev.clone());
        let done = Arc::new(AtomicBool::new(false));

        // Thread B hammers `clear_buffer_cache()` and buffer allocations/drops while Thread A
        // executes heavy GPU tensor chains and waits in `wait_until_completed()`.
        let d_b = core_dev.clone();
        let m_b = mdev.clone();
        let done_b = Arc::clone(&done);
        let handle_b = thread::spawn(move || -> Result<()> {
            while !done_b.load(Ordering::Acquire) {
                let tmp = m_b.allocate_buffer(2 << 20)?;
                drop(tmp);
                d_b.clear_buffer_cache()?;
            }
            Ok(())
        });

        let n = 1 << 20; // 4 MiB tensors (> 1 MiB cap)
        for round in 0..4usize {
            let mut acc = Tensor::ones((n,), DType::F32, &core_dev)?;
            for _ in 0..4 {
                let step = Tensor::full((round + 1) as f32, (n,), &core_dev)?;
                acc = (acc + step)?;
            }
            mdev.wait_until_completed()?;
            let vals = acc.to_vec1::<f32>()?;
            let expected = 1.0 + 4.0 * (round + 1) as f32;
            assert!((vals[0] - expected).abs() < 1e-4);
            assert!((vals[n - 1] - expected).abs() < 1e-4);
        }

        done.store(true, Ordering::Release);
        handle_b.join().expect("thread B panicked")?;
        core_dev.clear_buffer_cache()?;
        assert_eq!(mdev.cached_idle_bytes()?, 0);
        Ok(())
    }
}
