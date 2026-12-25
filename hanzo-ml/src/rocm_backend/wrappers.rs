use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

use rocm_rs::hip::error::Error as HipError;
use rocm_rs::hip::{bindings, DeviceMemory, Stream};
#[cfg(feature = "rocm-miopen")]
use rocm_rs::miopen::Handle;
use rocm_rs::rocrand::PseudoRng;

use crate::rocm_pool::{class_bytes, release_with, retire_with, trim_with};
pub use crate::rocm_pool::{PoolInner, POOL_IDLE_BYTES};

pub type DevicePool = Arc<Mutex<PoolInner>>;

/// True while a hipGraph capture is in flight on this pool's device.
pub fn capturing(pool: &DevicePool) -> bool {
    pool.lock().map(|p| p.is_capturing()).unwrap_or(false)
}

/// The device buffers one graph is captured with. A graph replays on their fixed addresses, so
/// its owner holds this beside the graph and drops it after destroying the graph: the buffers
/// then go back to the pool.
pub struct GraphBuffers {
    pool: DevicePool,
    id: u64,
}

impl GraphBuffers {
    /// Every buffer allocated on this pool until [`Self::close`] belongs to the graph.
    pub fn open(pool: &DevicePool) -> Self {
        let id = pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .begin_capture();
        Self {
            pool: pool.clone(),
            id,
        }
    }

    /// The capture has ended.
    pub fn close(&self) {
        if let Ok(mut inner) = self.pool.lock() {
            inner.end_capture(self.id);
        }
    }
}

impl Drop for GraphBuffers {
    fn drop(&mut self) {
        retire_with(&self.pool, self.id, |ptr| unsafe {
            let _ = bindings::hipFree(ptr as *mut std::ffi::c_void);
        });
    }
}

/// Pinned host ring that uploads pass through. A pageable `hipMemcpy` holds the host until the
/// device queue drains; a copy from pinned memory is enqueued on the stream and returns at once.
pub struct Staging {
    base: *mut u8,
    chunk: usize,
    used: usize,
    /// Per chunk: recorded on the stream when the ring moves past it, waited on before reuse.
    left: Vec<bindings::hipEvent_t>,
    pending: Vec<bool>,
}

unsafe impl Send for Staging {}

impl Staging {
    pub const CHUNK: usize = 1 << 20;
    const CHUNKS: usize = 8;
    const ALIGN: usize = 256;

    /// Process-lifetime, like the device's handles: never freed.
    pub fn new() -> Result<Self, HipError> {
        let mut base = std::ptr::null_mut();
        let err = unsafe {
            bindings::hipHostMalloc(
                &mut base,
                Self::CHUNK * Self::CHUNKS,
                bindings::hipHostMallocDefault,
            )
        };
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        let mut left = Vec::with_capacity(Self::CHUNKS);
        for _ in 0..Self::CHUNKS {
            let mut ev = std::ptr::null_mut();
            let err = unsafe {
                bindings::hipEventCreateWithFlags(&mut ev, bindings::hipEventDisableTiming)
            };
            if err != bindings::hipError_t_hipSuccess {
                return Err(HipError::new(err));
            }
            left.push(ev);
        }
        Ok(Self {
            base: base as *mut u8,
            chunk: 0,
            used: 0,
            left,
            pending: vec![false; Self::CHUNKS],
        })
    }

    /// Copies `src` (at most [`Self::CHUNK`] bytes) into the ring and enqueues ring -> `dst`.
    ///
    /// # Safety
    /// `dst` must hold `src.len()` bytes and be used only by work ordered after this on `stream`.
    pub unsafe fn upload(
        &mut self,
        dst: *mut std::ffi::c_void,
        src: &[u8],
        stream: bindings::hipStream_t,
    ) -> Result<(), HipError> {
        let n = src.len();
        if self.used + n > Self::CHUNK {
            let err = bindings::hipEventRecord(self.left[self.chunk], stream);
            if err != bindings::hipError_t_hipSuccess {
                return Err(HipError::new(err));
            }
            self.pending[self.chunk] = true;
            self.chunk = (self.chunk + 1) % Self::CHUNKS;
            self.used = 0;
            if std::mem::take(&mut self.pending[self.chunk]) {
                let err = bindings::hipEventSynchronize(self.left[self.chunk]);
                if err != bindings::hipError_t_hipSuccess {
                    return Err(HipError::new(err));
                }
            }
        }
        let slot = self.base.add(self.chunk * Self::CHUNK + self.used);
        std::ptr::copy_nonoverlapping(src.as_ptr(), slot, n);
        self.used += n.next_multiple_of(Self::ALIGN);
        let err = bindings::hipMemcpyAsync(
            dst,
            slot as *const std::ffi::c_void,
            n,
            bindings::hipMemcpyKind_hipMemcpyHostToDevice,
            stream,
        );
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(())
    }
}

/// Process-lifetime, bump-only pinned host slab for capture-time immutable DSL metadata uploads.
///
/// Unlike [`Staging`], this slab NEVER recycles offsets and NEVER calls `hipEventSynchronize`, so
/// `hipMemcpyAsync` nodes captured into a `hipGraph` always read immutable host bytes across every
/// replay without tripping `HIP 906 (hipErrorStreamCaptureImplicit)`.
pub struct CaptureConstSlab {
    base: *mut u8,
    state: crate::dsl_graph_guard::CaptureConstSlabState,
}

unsafe impl Send for CaptureConstSlab {}

impl CaptureConstSlab {
    /// Allocate a process-lifetime pinned host slab (never freed, mirroring [`Staging`]).
    pub fn new() -> Result<Self, HipError> {
        let cap = crate::dsl_graph_guard::CAPTURE_CONST_SLAB_BYTES;
        let mut base = std::ptr::null_mut();
        let err =
            unsafe { bindings::hipHostMalloc(&mut base, cap, bindings::hipHostMallocDefault) };
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(Self {
            base: base as *mut u8,
            state: crate::dsl_graph_guard::CaptureConstSlabState::new(cap),
        })
    }

    /// Copy `src` into a fresh, permanently-immutable pinned host slice and enqueue
    /// `hipMemcpyAsync` onto `stream`.
    ///
    /// # Safety
    /// `dst` must be a valid device allocation of at least `src.len()` bytes.
    pub unsafe fn upload_async(
        &mut self,
        dst: *mut std::ffi::c_void,
        src: &[u8],
        stream: bindings::hipStream_t,
    ) -> crate::Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let offset = self.state.alloc_offset("ROCm hipGraph", src.len())?;
        let slot = self.base.add(offset);
        std::ptr::copy_nonoverlapping(src.as_ptr(), slot, src.len());
        let err = bindings::hipMemcpyAsync(
            dst,
            slot as *const std::ffi::c_void,
            src.len(),
            bindings::hipMemcpyKind_hipMemcpyHostToDevice,
            stream,
        );
        if err != bindings::hipError_t_hipSuccess {
            return Err(crate::Error::Msg(format!(
                "ROCm hipGraph capture hipMemcpyAsync failed: {}",
                HipError::new(err)
            )));
        }
        Ok(())
    }
}

/// Return the pool's idle buffers to the driver, keeping at most `keep` bytes.
pub fn trim_pool(pool: &DevicePool, keep: usize) {
    trim_with(pool, keep, |ptr| unsafe {
        let _ = bindings::hipFree(ptr as *mut std::ffi::c_void);
    });
}

/// A device buffer, optionally backed by a caching pool (see [`DevicePool`]).
pub struct SendSyncDeviceMemory<T> {
    ptr: *mut std::ffi::c_void,
    size: usize, // bytes asked for
    /// Bytes allocated: the pool's class for `size`, which is what the freelist is keyed by.
    capacity: usize,
    pool: Option<DevicePool>,
    /// The hipGraph capture this buffer was allocated in: its address belongs to that graph.
    capture: Option<u64>,
    phantom: PhantomData<T>,
}

unsafe impl<T: Send> Send for SendSyncDeviceMemory<T> {}
unsafe impl<T: Sync> Sync for SendSyncDeviceMemory<T> {}

impl<T> SendSyncDeviceMemory<T> {
    pub fn new(len: usize) -> Result<Self, HipError> {
        Self::new_pooled(len, None)
    }

    /// Allocate `len` elements, reusing a pooled buffer of the same byte size when
    /// available (avoids the synchronizing `hipMalloc` on the hot path).
    pub fn new_pooled(len: usize, pool: Option<DevicePool>) -> Result<Self, HipError> {
        let size = len * std::mem::size_of::<T>();
        if size == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                size: 0,
                capacity: 0,
                pool,
                capture: None,
                phantom: PhantomData,
            });
        }
        // Whether a hipGraph capture is in flight. Read under the same lock we use
        // to pop a free buffer so the decision is consistent with the pool state.
        let mut capture = None;
        let mut capacity = size;
        if let Some(p) = &pool {
            if let Ok(mut inner) = p.lock() {
                capture = inner.capture();
                if size <= inner.max_cached_bytes() {
                    capacity = class_bytes(size);
                    if let Some(raw) = inner.acquire(capacity) {
                        return Ok(Self {
                            ptr: raw as *mut std::ffi::c_void,
                            size,
                            capacity,
                            pool: pool.clone(),
                            capture,
                            phantom: PhantomData,
                        });
                    }
                }
            }
        }
        let mut ptr = std::ptr::null_mut();
        let mut err = unsafe { bindings::hipMalloc(&mut ptr, capacity) };
        if err != bindings::hipError_t_hipSuccess {
            // The driver is out of memory while the pool sits on idle buffers: give them all back
            // and ask once more.
            if let Some(p) = &pool {
                trim_pool(p, 0);
                err = unsafe { bindings::hipMalloc(&mut ptr, capacity) };
            }
        }
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(Self {
            ptr,
            size,
            capacity,
            pool,
            capture,
            phantom: PhantomData,
        })
    }

    /// Take ownership of a rocm-rs `DeviceMemory` (e.g. a rocrand output buffer).
    /// Not pooled — freed on Drop. Lets us reuse rocrand's typed fill API without
    /// reimplementing it.
    pub fn from_device_memory(mem: DeviceMemory<T>) -> Self {
        let ptr = mem.as_ptr();
        let size = mem.size();
        std::mem::forget(mem); // we own the ptr now; our Drop frees it (pool = None)
        Self {
            ptr,
            size,
            capacity: size,
            pool: None,
            capture: None,
            phantom: PhantomData,
        }
    }

    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn count(&self) -> usize {
        let es = std::mem::size_of::<T>();
        if es == 0 {
            0
        } else {
            self.size / es
        }
    }

    /// Pointer advanced by `offset` ELEMENTS (not bytes). The base is a `c_void`
    /// (byte) pointer, so cast to the element type first or `.add` advances by bytes.
    ///
    /// # Safety
    /// `offset` must be within the allocation.
    pub unsafe fn offset_ptr(&self, offset: usize) -> *mut std::ffi::c_void {
        (self.ptr as *mut T).add(offset) as *mut std::ffi::c_void
    }

    pub fn copy_from_host(&mut self, data: &[T]) -> Result<(), HipError> {
        if self.ptr.is_null() || data.is_empty() {
            return Ok(());
        }
        let n = std::cmp::min(self.size, data.len() * std::mem::size_of::<T>());
        let err = unsafe {
            bindings::hipMemcpy(
                self.ptr,
                data.as_ptr() as *const std::ffi::c_void,
                n,
                bindings::hipMemcpyKind_hipMemcpyHostToDevice,
            )
        };
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(())
    }

    /// Capture-safe async H2D copy from a caller-pinned, graph-lifetime-immutable host buffer.
    ///
    /// # Safety
    /// `pinned_src` must remain valid and unmodified for the lifetime of any capturing `hipGraph`.
    pub unsafe fn copy_from_host_async(
        &mut self,
        pinned_src: *const std::ffi::c_void,
        bytes: usize,
        stream: bindings::hipStream_t,
    ) -> Result<(), HipError> {
        if self.ptr.is_null() || bytes == 0 {
            return Ok(());
        }
        let n = std::cmp::min(self.size, bytes);
        let err = bindings::hipMemcpyAsync(
            self.ptr,
            pinned_src,
            n,
            bindings::hipMemcpyKind_hipMemcpyHostToDevice,
            stream,
        );
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(())
    }

    pub fn copy_to_host(&self, data: &mut [T]) -> Result<(), HipError> {
        if self.ptr.is_null() || data.is_empty() {
            return Ok(());
        }
        let n = std::cmp::min(self.size, data.len() * std::mem::size_of::<T>());
        let err = unsafe {
            bindings::hipMemcpy(
                data.as_mut_ptr() as *mut std::ffi::c_void,
                self.ptr,
                n,
                bindings::hipMemcpyKind_hipMemcpyDeviceToHost,
            )
        };
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(())
    }

    pub fn copy_from_device(&mut self, src: &Self) -> Result<(), HipError> {
        if self.ptr.is_null() || src.ptr.is_null() {
            return Ok(());
        }
        let n = std::cmp::min(self.size, src.size);
        let err = unsafe {
            bindings::hipMemcpy(
                self.ptr,
                src.ptr,
                n,
                bindings::hipMemcpyKind_hipMemcpyDeviceToDevice,
            )
        };
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(())
    }

    pub fn memset(&mut self, value: i32) -> Result<(), HipError> {
        if self.ptr.is_null() {
            return Ok(());
        }
        let err = unsafe { bindings::hipMemset(self.ptr, value, self.size) };
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(())
    }

    /// Capture-safe memset: enqueues `hipMemsetAsync` on `stream` instead of the
    /// synchronizing `hipMemset`. The destination is device memory, so this op is
    /// fully recordable inside a hipGraph capture (no host-side sync). `stream` is
    /// the raw `hipStream_t` from `device.stream().as_raw()`. Ordering on the
    /// backend's single stream preserves correctness.
    pub fn memset_async(
        &mut self,
        value: i32,
        stream: bindings::hipStream_t,
    ) -> Result<(), HipError> {
        if self.ptr.is_null() {
            return Ok(());
        }
        let err = unsafe { bindings::hipMemsetAsync(self.ptr, value, self.size, stream) };
        if err != bindings::hipError_t_hipSuccess {
            return Err(HipError::new(err));
        }
        Ok(())
    }
}

impl<T> Drop for SendSyncDeviceMemory<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let free_ptr = |ptr: usize| unsafe {
            let _ = bindings::hipFree(ptr as *mut std::ffi::c_void);
        };
        if let Some(p) = &self.pool {
            release_with(p, self.capacity, self.ptr as usize, self.capture, free_ptr);
        } else {
            free_ptr(self.ptr as usize);
        }
    }
}

pub struct SendSyncStream(pub Stream);

unsafe impl Send for SendSyncStream {}
unsafe impl Sync for SendSyncStream {}

impl Deref for SendSyncStream {
    type Target = Stream;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub struct SendSyncRocblasHandle(pub rocm_rs::rocblas::Handle);

unsafe impl Send for SendSyncRocblasHandle {}
unsafe impl Sync for SendSyncRocblasHandle {}

impl SendSyncRocblasHandle {
    pub fn new() -> Result<Self, rocm_rs::rocblas::error::Error> {
        Ok(Self(rocm_rs::rocblas::Handle::new()?))
    }
}

impl Deref for SendSyncRocblasHandle {
    type Target = rocm_rs::rocblas::Handle;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub struct SendSyncPseudoRng(pub PseudoRng);

unsafe impl Send for SendSyncPseudoRng {}
unsafe impl Sync for SendSyncPseudoRng {}

impl SendSyncPseudoRng {
    pub fn new(
        rng_type: rocm_rs::rocrand::bindings::rocrand_rng_type,
    ) -> Result<Self, rocm_rs::rocrand::error::Error> {
        Ok(Self(PseudoRng::new(rng_type)?))
    }
}

impl Deref for SendSyncPseudoRng {
    type Target = PseudoRng;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for SendSyncPseudoRng {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(feature = "rocm-miopen")]
pub struct SendSyncMIOpenHandle(pub Handle);

#[cfg(feature = "rocm-miopen")]
unsafe impl Send for SendSyncMIOpenHandle {}
#[cfg(feature = "rocm-miopen")]
unsafe impl Sync for SendSyncMIOpenHandle {}

#[cfg(feature = "rocm-miopen")]
impl SendSyncMIOpenHandle {
    pub fn new(stream: &Stream) -> Result<Self, rocm_rs::miopen::error::Error> {
        let handle = Handle::with_stream(stream)?;
        Ok(Self(handle))
    }
}

#[cfg(feature = "rocm-miopen")]
impl Deref for SendSyncMIOpenHandle {
    type Target = Handle;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
