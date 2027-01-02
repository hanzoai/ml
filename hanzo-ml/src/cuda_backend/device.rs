use crate::backend::{BackendDevice, BackendStorage};
use crate::{CpuStorage, CpuStorageRef, DType, Layout, Result, Shape};
pub use cudarc;
use cudarc::driver::{
    result as cuda_result, sys as cuda_sys, CudaFunction, DevicePtr, DevicePtrMut, UnifiedSlice,
};
use float8::F8E4M3;
use half::{bf16, f16};
pub use hanzo_kernels as kernels;
use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use super::{CudaError, CudaStorage, CudaStorageSlice, WrapErr};

/// Unique identifier for cuda devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

struct CudaRng(cudarc::curand::CudaRng);
unsafe impl Send for CudaRng {}

/// Process-lifetime, bump-only pinned host slab (`cuMemHostAlloc`) for capture-safe async H2D
/// metadata uploads (`cuMemcpyHtoDAsync_v2`). Allocated BEFORE `begin_capture` and never recycled,
/// so captured CUDA graph memcpy nodes always read immutable pinned host memory across every replay.
struct CudaCaptureConstSlab {
    base: *mut u8,
    state: crate::dsl_graph_guard::CaptureConstSlabState,
}

unsafe impl Send for CudaCaptureConstSlab {}

impl CudaCaptureConstSlab {
    fn new() -> Result<Self> {
        let cap = crate::dsl_graph_guard::CAPTURE_CONST_SLAB_BYTES;
        let ptr = unsafe { cuda_result::malloc_host(cap, 0) }.w()?;
        Ok(Self {
            base: ptr as *mut u8,
            state: crate::dsl_graph_guard::CaptureConstSlabState::new(cap),
        })
    }

    unsafe fn upload_async(
        &mut self,
        dst: cuda_sys::CUdeviceptr,
        src: &[u8],
        stream: cuda_sys::CUstream,
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let offset = self.state.alloc_offset("CUDA", src.len())?;
        let slot = self.base.add(offset);
        std::ptr::copy_nonoverlapping(src.as_ptr(), slot, src.len());
        let pinned_slice = std::slice::from_raw_parts(slot as *const u8, src.len());
        cuda_result::memcpy_htod_async(dst, pinned_slice, stream).w()
    }
}

const CUDA_GRAPH_HTOD_CACHE_MAX_BYTES: usize = 4096;

/// Maximum number of elements supported in a single CUDA allocation or tensor.
/// All CUDA elementwise/strided kernels use 64-bit `size_t` indexing and 64-bit
/// `launch_cfg_for_num_elems`, so tensors beyond `i32::MAX` (e.g. 2.7B PLE tables
/// or 6.6B batched projections) execute without 32-bit overflow.
pub const MAX_CUDA_ELEMENTS: usize = 1usize << 40; // 1,099,511,627,776 (1T elements)

/// Maximum 1D `gridDim.x` supported on SM 3.0+ CUDA devices (`2^31 - 1`).
/// With 1024 threads/block, `MAX_CUDA_GRID_BLOCKS` covers `> 2.19T` elements in one launch
/// (exceeding `MAX_CUDA_ELEMENTS`), while grid-stride loops cover any remainder cleanly.
pub const MAX_CUDA_GRID_BLOCKS: u32 = i32::MAX as u32;

/// 64-bit safe replacement for `LaunchConfig::for_num_elems(numel as u32)`.
/// Avoids truncating `numel > u32::MAX` to `u32` when computing `grid_dim.x`.
#[inline]
pub fn launch_cfg_for_num_elems(numel: usize) -> cudarc::driver::LaunchConfig {
    const BLOCK_DIM: u32 = 1024;
    if numel == 0 {
        return cudarc::driver::LaunchConfig {
            grid_dim: (0, 1, 1),
            block_dim: (BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
    }
    let blocks = numel
        .div_ceil(BLOCK_DIM as usize)
        .min(MAX_CUDA_GRID_BLOCKS as usize) as u32;
    cudarc::driver::LaunchConfig {
        grid_dim: (blocks.max(1), 1, 1),
        block_dim: (BLOCK_DIM, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[inline]
pub fn check_elem_count(len: usize) -> Result<()> {
    if len > MAX_CUDA_ELEMENTS {
        return Err(CudaError::TooManyElements {
            elem_count: len,
            max_elements: MAX_CUDA_ELEMENTS,
        }
        .into());
    }
    Ok(())
}

/// Check that a shape's element count does not overflow `usize` and does not exceed `MAX_CUDA_ELEMENTS`.
/// Returns the verified element count.
#[inline]
pub fn check_shape_elem_count(shape: &Shape) -> Result<usize> {
    if shape.dims().contains(&0) {
        return Ok(0);
    }
    let mut count: usize = 1;
    for &d in shape.dims() {
        match count.checked_mul(d) {
            Some(c) if c <= MAX_CUDA_ELEMENTS => count = c,
            _ => {
                return Err(CudaError::TooManyElements {
                    elem_count: count.saturating_mul(d),
                    max_elements: MAX_CUDA_ELEMENTS,
                }
                .into());
            }
        }
    }
    Ok(count)
}

type CudaGraphHtodCacheKey = (DeviceId, TypeId, Vec<u8>);
type CudaGraphHtodCache = HashMap<CudaGraphHtodCacheKey, Box<dyn Any>>;

thread_local! {
    static CUDA_GRAPH_HTOD_CACHE: RefCell<CudaGraphHtodCache> =
        RefCell::new(HashMap::new());
    static CUDA_GRAPH_HTOD_CACHE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[must_use]
pub struct CudaGraphHtodCacheGuard;

impl Drop for CudaGraphHtodCacheGuard {
    fn drop(&mut self) {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| {
            debug_assert!(depth.get() > 0);
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

pub struct ModuleStore {
    mdls: [Option<Arc<cudarc::driver::CudaModule>>; kernels::ALL_IDS.len()],
}

#[derive(Clone)]
pub struct CudaDevice {
    id: DeviceId,
    context: Arc<cudarc::driver::CudaContext>,
    modules: Arc<std::sync::RwLock<ModuleStore>>,
    custom_modules: Arc<std::sync::RwLock<HashMap<String, Arc<cudarc::driver::CudaModule>>>>,
    stream: Arc<cudarc::driver::CudaStream>,
    pub(crate) blas: Arc<cudarc::cublas::CudaBlas>,
    curand: Arc<Mutex<CudaRng>>,
    seed_value: Arc<RwLock<u64>>,
    pub(crate) launches: Arc<AtomicU64>,
    graphs: Arc<AtomicU64>,
    capture_const_slab: Arc<Mutex<Option<CudaCaptureConstSlab>>>,
}

/// Captured work that replays as one launch.
pub struct Graph {
    graph: Mutex<cudarc::driver::CudaGraph>,
    launches: Arc<AtomicU64>,
}

// SAFETY: CUDA allows a graph on any thread once calls on it are serialized; the mutex does.
unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

impl Graph {
    pub fn launch(&self) -> Result<()> {
        self.launches.fetch_add(1, Ordering::Relaxed);
        self.graph.lock().unwrap().launch().w()
    }
}

/// Two events that time the device work between them on the device's stream.
pub struct Timer {
    start: cudarc::driver::CudaEvent,
    stop: cudarc::driver::CudaEvent,
    stream: Arc<cudarc::driver::CudaStream>,
}

impl Timer {
    pub fn start(&self) -> Result<()> {
        self.start.record(&self.stream).w()
    }

    pub fn stop(&self) -> Result<()> {
        self.stop.record(&self.stream).w()
    }

    /// Milliseconds from start to stop, waiting for stop.
    pub fn elapsed(&self) -> Result<f32> {
        self.start.elapsed_ms(&self.stop).w()
    }
}

impl std::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CudaDevice({:?})", self.id)
    }
}

impl CudaDevice {
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn alloc<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        check_elem_count(len)?;
        self.stream.alloc::<T>(len).w()
    }

    pub fn alloc_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        check_elem_count(len)?;
        self.stream.alloc_zeros::<T>(len).w()
    }

    pub fn enable_cuda_graph_htod_cache(&self) -> CudaGraphHtodCacheGuard {
        if !self.cuda_graph_capture_active() {
            let _ = self.ensure_capture_const_slab();
        }
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.set(depth.get() + 1));
        CudaGraphHtodCacheGuard
    }

    pub(crate) fn ensure_capture_const_slab(&self) -> Result<()> {
        let mut slab = self.capture_const_slab.lock().unwrap();
        if slab.is_none() {
            *slab = Some(CudaCaptureConstSlab::new()?);
        }
        Ok(())
    }

    pub(crate) fn capture_const_slab_ready(&self) -> bool {
        self.capture_const_slab.lock().unwrap().is_some()
    }

    /// Look up an already-warmed entry in `CUDA_GRAPH_HTOD_CACHE` without performing any upload.
    pub(crate) fn cached_htod_slice_if_present<T: cudarc::driver::DeviceRepr + 'static>(
        &self,
        src: &[T],
    ) -> Option<cudarc::driver::CudaSlice<T>> {
        let byte_len = std::mem::size_of_val(src);
        if byte_len == 0 || byte_len > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES {
            return None;
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), byte_len) }.to_vec();
        let key = (self.id, TypeId::of::<T>(), bytes);
        CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow().get(&key).and_then(|cached| {
                cached
                    .downcast_ref::<cudarc::driver::CudaSlice<T>>()
                    .cloned()
            })
        })
    }

    /// Stream-ordered async H2D upload from the pre-allocated immutable pinned slab for small
    /// capture-time constants. Never calls blocking/pageable `cuMemcpyHtoD` or `cuMemHostAlloc`
    /// while capture is active; fails closed with a descriptive error if the slab is missing or
    /// exhausted.
    pub(crate) fn clone_htod_capture_async<T: cudarc::driver::DeviceRepr>(
        &self,
        src: &[T],
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        check_elem_count(src.len())?;
        let byte_len = std::mem::size_of_val(src);
        if byte_len == 0 {
            return unsafe { self.alloc::<T>(0) };
        }
        let slab_ready = self.capture_const_slab_ready();
        let _ = crate::dsl_graph_guard::decide_cuda_dsl_const_miss(true, byte_len, slab_ready)?;
        let mut dst = unsafe { self.alloc::<T>(src.len())? };
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), byte_len) };
        let mut slab = self.capture_const_slab.lock().unwrap();
        let slab_ref = slab.as_mut().ok_or_else(|| {
            crate::Error::Msg(
                "CUDA graph capture: pinned const slab missing; pre-warm constants or call capture() before begin_capture".into(),
            )
        })?;
        {
            let (dptr, _guard) = dst.device_ptr_mut(&self.stream);
            unsafe {
                slab_ref.upload_async(dptr, bytes, self.stream.cu_stream())?;
            }
        }
        Ok(dst)
    }

    pub fn memcpy_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.memcpy_htod_capture_cached(src, dst);
        }
        if !src.is_empty() && self.cuda_graph_capture_active() {
            let (src_slice, _sync) = unsafe { src.stream_synced_slice(&self.stream) };
            let byte_len = std::mem::size_of_val(src_slice);
            let _ = crate::dsl_graph_guard::decide_cuda_dsl_const_miss(
                true,
                byte_len,
                self.capture_const_slab_ready(),
            )?;
            let bytes =
                unsafe { std::slice::from_raw_parts(src_slice.as_ptr().cast::<u8>(), byte_len) };
            let mut slab = self.capture_const_slab.lock().unwrap();
            let slab_ref = slab.as_mut().ok_or_else(|| {
                crate::Error::Msg(
                    "CUDA graph capture: pinned const slab missing; pre-warm constants or call capture() before begin_capture".into(),
                )
            })?;
            let (dptr, _guard) = dst.device_ptr_mut(&self.stream);
            unsafe {
                slab_ref.upload_async(dptr, bytes, self.stream.cu_stream())?;
            }
            return Ok(());
        }
        self.stream.memcpy_htod(src, dst).w()
    }

    pub fn clone_dtoh<T: cudarc::driver::DeviceRepr, Src: cudarc::driver::DevicePtr<T>>(
        &self,
        src: &Src,
    ) -> Result<Vec<T>> {
        self.check_capture_copy("clone_dtoh")?;
        self.stream.clone_dtoh(src).w()
    }

    pub fn memcpy_dtod<
        T,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.stream.memcpy_dtod(src, dst).w()
    }

    pub fn memcpy_dtoh<
        T: cudarc::driver::DeviceRepr,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::HostSlice<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.check_capture_copy("memcpy_dtoh")?;
        self.stream.memcpy_dtoh(src, dst).w()
    }

    pub fn clone_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        let (src_slice, _sync) = unsafe { src.stream_synced_slice(&self.stream) };
        check_elem_count(src_slice.len())?;
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.clone_htod_capture_cached(src);
        }
        if !src_slice.is_empty() && self.cuda_graph_capture_active() {
            return self.clone_htod_capture_async(src_slice);
        }
        self.stream.clone_htod(src).w()
    }

    fn check_capture_copy(&self, op: &str) -> Result<()> {
        crate::dsl_graph_guard::check_cuda_capture_d2h(self.cuda_graph_capture_active(), op)
    }

    fn memcpy_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        assert!(dst.len() >= src.len());
        if let Some(cached) = self.cached_htod_slice(src)? {
            return self.stream.memcpy_dtod(&cached, dst).w();
        }
        self.stream.memcpy_htod(src, dst).w()
    }

    fn clone_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if let Some(cached) = self.cached_htod_slice(src)? {
            return Ok(cached);
        }
        self.stream.clone_htod(src).w()
    }

    fn cached_htod_slice<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<Option<cudarc::driver::CudaSlice<T>>> {
        let (src_slice, _sync) = unsafe { src.stream_synced_slice(&self.stream) };
        let byte_len = std::mem::size_of_val(src_slice);
        if byte_len > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES {
            if self.cuda_graph_capture_active() {
                crate::bail!("CUDA graph capture cannot upload uncached host data");
            }
            return Ok(None);
        }

        let bytes =
            unsafe { std::slice::from_raw_parts(src_slice.as_ptr().cast::<u8>(), byte_len) }
                .to_vec();
        let key = (self.id, TypeId::of::<T>(), bytes);
        if let Some(cached) = CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow().get(&key).and_then(|cached| {
                cached
                    .downcast_ref::<cudarc::driver::CudaSlice<T>>()
                    .cloned()
            })
        }) {
            return Ok(Some(cached));
        }
        if self.cuda_graph_capture_active() {
            crate::bail!("CUDA graph capture missing cached host data");
        }

        let cached = self.stream.clone_htod(src).w()?;
        CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow_mut().insert(key, Box::new(cached.clone()));
        });
        Ok(Some(cached))
    }

    pub(crate) fn cuda_graph_capture_active(&self) -> bool {
        matches!(
            self.stream.capture_status(),
            Ok(status) if status != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        )
    }
}

pub(crate) fn cuda_graph_htod_cache_enabled() -> bool {
    CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.get() > 0)
}

pub struct CudaFunc {
    func: CudaFunction,
    stream: Arc<cudarc::driver::CudaStream>,
    launches: Arc<AtomicU64>,
}

impl std::ops::Deref for CudaFunc {
    type Target = CudaFunction;

    fn deref(&self) -> &Self::Target {
        &self.func
    }
}

impl CudaFunc {
    pub fn into_cuda_function(self) -> CudaFunction {
        self.func
    }
}

#[macro_export]
macro_rules! builder_arg {
    ($b:ident, $($arg:expr),*) => {
        $(
            let __arg = $arg;
            $b.arg(&__arg);
        )*
    };
}

impl CudaFunc {
    pub fn builder(&self) -> cudarc::driver::LaunchArgs<'_> {
        self.launches.fetch_add(1, Ordering::Relaxed);
        self.stream.launch_builder(&self.func)
    }
}

impl CudaDevice {
    pub fn cuda_stream(&self) -> Arc<cudarc::driver::CudaStream> {
        self.stream.clone()
    }

    pub fn timer(&self) -> Result<Timer> {
        use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        Ok(Timer {
            start: self.context.new_event(Some(CU_EVENT_DEFAULT)).w()?,
            stop: self.context.new_event(Some(CU_EVENT_DEFAULT)).w()?,
            stream: self.stream.clone(),
        })
    }

    /// Kernel and cuBLAS launches so far, and graph launches.
    pub fn counts(&self) -> (u64, u64) {
        (
            self.launches.load(Ordering::Relaxed),
            self.graphs.load(Ordering::Relaxed),
        )
    }

    /// Captures `f`'s work as a [`Graph`]; the tensors `f` returns are rewritten by every launch.
    pub fn capture<T>(&self, mut f: impl FnMut() -> Result<T>) -> Result<(T, Graph)> {
        use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
        let _cache = self.enable_cuda_graph_htod_cache();
        self.ensure_capture_const_slab()?;
        drop(f()?);
        self.stream.synchronize().w()?;
        self.stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .w()?;
        let out = f();
        let graph = self
            .stream
            .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .w();
        let out = out?;
        let graph = graph?.ok_or_else(|| crate::Error::Msg("capture: no work to replay".into()))?;
        Ok((
            out,
            Graph {
                graph: Mutex::new(graph),
                launches: self.graphs.clone(),
            },
        ))
    }

    /// When turned on, all cuda tensors **created after calling this function** will
    /// not track uses via cuda events.
    ///
    /// # Safety
    ///
    /// It is up to the user to ensure proper synchronization between multiple streams:
    /// - Ensure that no tensor is freed before a use on another stream is finished.
    /// - Ensure that a tensor is not used on another stream before allocation on the
    ///   allocating stream finishes.
    /// - Ensure that a tensor is not written two concurrently by multiple streams.
    pub unsafe fn disable_event_tracking(&self) {
        self.context.disable_event_tracking()
    }

    pub fn is_event_tracking(&self) -> bool {
        self.context.is_event_tracking()
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    /// Load (or fetch from cache) a kernel function from a custom CUDA module image
    /// (compiled CUBIN binary or PTX source).
    pub fn get_or_load_custom_module_func(
        &self,
        fn_name: &str,
        module_name: &str,
        module: cudarc::nvrtc::Ptx,
    ) -> Result<CudaFunc> {
        let ms = self.custom_modules.read().unwrap();
        if let Some(mdl) = ms.get(module_name).as_ref() {
            let func = mdl.load_function(fn_name).w()?;
            return Ok(CudaFunc {
                func,
                stream: self.stream.clone(),
                launches: self.launches.clone(),
            });
        }
        drop(ms);
        let mut ms = self.custom_modules.write().unwrap();
        if let Some(mdl) = ms.get(module_name).as_ref() {
            let func = mdl.load_function(fn_name).w()?;
            return Ok(CudaFunc {
                func,
                stream: self.stream.clone(),
                launches: self.launches.clone(),
            });
        }
        let cuda_module = self.context.load_module(module).w()?;
        ms.insert(module_name.to_string(), cuda_module.clone());
        let func = cuda_module.load_function(fn_name).w()?;
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
            launches: self.launches.clone(),
        })
    }

    pub fn get_or_load_custom_func(
        &self,
        fn_name: &str,
        module_name: &str,
        ptx: &str,
    ) -> Result<CudaFunc> {
        self.get_or_load_custom_module_func(fn_name, module_name, ptx.into())
    }

    pub fn get_or_load_func(&self, fn_name: &str, mdl: &kernels::Module) -> Result<CudaFunc> {
        let ms = self.modules.read().unwrap();
        if let Some(mdl) = ms.mdls[mdl.index()].as_ref() {
            let func = mdl.load_function(fn_name).w()?;
            return Ok(CudaFunc {
                func,
                stream: self.stream.clone(),
                launches: self.launches.clone(),
            });
        }
        drop(ms);
        let mut ms = self.modules.write().unwrap();
        let cuda_module = self.context.load_module(mdl.ptx().into()).w()?;
        ms.mdls[mdl.index()] = Some(cuda_module.clone());
        let func = cuda_module.load_function(fn_name).w()?;
        Ok(CudaFunc {
            func,
            stream: self.stream.clone(),
            launches: self.launches.clone(),
        })
    }

    pub fn cublas_handle(&self) -> Arc<cudarc::cublas::CudaBlas> {
        self.blas.clone()
    }
}

impl CudaDevice {
    pub fn new_with_stream(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.new_stream().w()?;
        Self::from_context_and_stream(context, stream)
    }

    /// Bytes the device's memory pool keeps reserved across synchronizations.
    const POOL: u64 = 16 << 30;

    fn retain(context: &cudarc::driver::CudaContext) -> Result<()> {
        use cudarc::driver::sys;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        let mut keep = Self::POOL;
        // SAFETY: ffi; `pool` and `keep` outlive the calls.
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, context.cu_device())
                .result()
                .w()?;
            sys::cuMemPoolSetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                &mut keep as *mut u64 as *mut c_void,
            )
            .result()
            .w()?;
        }
        Ok(())
    }

    fn from_context_and_stream(
        context: Arc<cudarc::driver::CudaContext>,
        stream: Arc<cudarc::driver::CudaStream>,
    ) -> Result<Self> {
        Self::retain(&context)?;
        let blas = cudarc::cublas::CudaBlas::new(stream.clone()).w()?;
        let curand = cudarc::curand::CudaRng::new(299792458, stream.clone()).w()?;
        let module_store = ModuleStore {
            mdls: [const { None }; kernels::ALL_IDS.len()],
        };
        Ok(Self {
            id: DeviceId::new(),
            context,
            stream,
            blas: Arc::new(blas),
            curand: Arc::new(Mutex::new(CudaRng(curand))),
            modules: Arc::new(std::sync::RwLock::new(module_store)),
            custom_modules: Arc::new(std::sync::RwLock::new(HashMap::new())),
            seed_value: Arc::new(RwLock::new(299792458)),
            launches: Arc::new(AtomicU64::new(0)),
            graphs: Arc::new(AtomicU64::new(0)),
            capture_const_slab: Arc::new(Mutex::new(None)),
        })
    }
}

// Unified memory: managed allocations and advise/prefetch hints where the device shares host memory.
// `CUmemLocation { type_, id }` is cudarc's layout for CUDA < 13.2.

/// Default managed-allocation size gate: a buffer at least this large on a
/// unified device is backed by `cuMemAllocManaged` instead of device-malloc.
/// Mirrors the ds4 reference's ">= 8 GiB KV" rule. Override (bytes) with
/// `ML_CUDA_UMA_THRESHOLD`.
const DEFAULT_UMA_THRESHOLD_BYTES: usize = 8 * 1024 * 1024 * 1024;

/// Process-wide managed-allocation threshold, read once from the environment.
fn uma_threshold_bytes() -> usize {
    static THRESHOLD: OnceLock<usize> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("ML_CUDA_UMA_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_UMA_THRESHOLD_BYTES)
    })
}

/// Pure managed-allocation policy: managed memory is chosen only on a unified
/// device that supports it, for buffers at or above the threshold. Factored out
/// so the decision is testable without a GPU.
fn want_managed(
    is_unified: bool,
    supports_managed: bool,
    num_bytes: usize,
    threshold: usize,
) -> bool {
    is_unified && supports_managed && num_bytes >= threshold
}

impl CudaDevice {
    fn device_attr(&self, attr: cuda_sys::CUdevice_attribute) -> i32 {
        // Fail safe: an unreadable attribute reads as 0 ("not supported"), which
        // keeps the device on the conservative discrete-GPU path.
        self.context.attribute(attr).unwrap_or(0)
    }

    /// True when the device can coherently access pageable host memory
    /// (`cudaDevAttrPageableMemoryAccess`) — i.e. a physically unified / HMM
    /// device such as GB10. This is the signal that the managed and HMM-direct
    /// paths are worthwhile; a discrete GPU returns false and stays on
    /// device-malloc.
    pub fn is_unified(&self) -> bool {
        self.device_attr(cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)
            != 0
    }

    /// True for an integrated GPU that shares physical RAM with the CPU
    /// (`cudaDevAttrIntegrated`). Mirrors `RocmDevice::is_integrated()`.
    pub fn is_integrated(&self) -> bool {
        self.device_attr(cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED) != 0
    }

    /// True when the device supports `cuMemAllocManaged`
    /// (`cudaDevAttrManagedMemory`).
    pub fn supports_managed_memory(&self) -> bool {
        self.device_attr(cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY) != 0
    }

    /// True when the device may access managed memory concurrently with the host
    /// (`cudaDevAttrConcurrentManagedAccess`); required for device prefetch.
    pub fn concurrent_managed_access(&self) -> bool {
        self.device_attr(
            cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
        ) != 0
    }

    /// The managed-allocation size gate in bytes (see `ML_CUDA_UMA_THRESHOLD`).
    pub fn unified_alloc_threshold(&self) -> usize {
        uma_threshold_bytes()
    }

    /// Whether a buffer of `num_bytes` should be backed by managed memory on this
    /// device. The single source of truth for the discrete-vs-managed decision;
    /// the loader / storage layer calls this and routes large, long-lived buffers
    /// to [`Self::alloc_unified`].
    pub fn should_use_managed(&self, num_bytes: usize) -> bool {
        want_managed(
            self.is_unified(),
            self.supports_managed_memory(),
            num_bytes,
            uma_threshold_bytes(),
        )
    }

    /// Allocate an uninitialised managed (`cuMemAllocManaged`) buffer attached
    /// globally, so any stream and the host may access it. It is freed with the
    /// correct `cuMemFree` via `UnifiedSlice`'s drop.
    ///
    /// # Safety
    /// The memory is returned uninitialised; it must be written before it is read
    /// (same contract as the device-malloc [`Self::alloc`]).
    pub unsafe fn alloc_unified<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<UnifiedSlice<T>> {
        unsafe { self.context.alloc_unified::<T>(len, true) }.w()
    }

    /// Allocate a zeroed managed buffer. The fill runs on the host view of the
    /// coherent buffer, matching the device-malloc `alloc_zeros` result.
    pub fn alloc_unified_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<UnifiedSlice<T>> {
        // SAFETY: written immediately below before any read.
        let mut buf = unsafe { self.alloc_unified::<T>(len) }?;
        {
            let host = buf.as_mut_slice().w()?;
            let num_bytes = std::mem::size_of_val(host);
            // SAFETY: the all-zero byte pattern is valid for `T: ValidAsZeroBits`,
            // and `num_bytes` is exactly this buffer's extent.
            unsafe { std::ptr::write_bytes(host.as_mut_ptr().cast::<u8>(), 0u8, num_bytes) };
        }
        Ok(buf)
    }

    fn unified_location(&self, to_device: bool) -> cuda_sys::CUmemLocation {
        #[repr(C)]
        struct RawLocation {
            type_: cuda_sys::CUmemLocationType,
            id: i32,
        }
        let raw = if to_device {
            RawLocation {
                type_: cuda_sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.context.ordinal() as i32,
            }
        } else {
            RawLocation {
                type_: cuda_sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST,
                id: 0,
            }
        };
        unsafe { std::mem::transmute(raw) }
    }

    fn mem_advise_raw(
        &self,
        dptr: cuda_sys::CUdeviceptr,
        num_bytes: usize,
        advice: cuda_sys::CUmem_advise,
        to_device: bool,
    ) -> Result<()> {
        let location = self.unified_location(to_device);
        // SAFETY: the caller guarantees `dptr`/`num_bytes` cover a single managed
        // or HMM-accessible range; `cuMemAdvise` only sets migration hints.
        unsafe { cuda_result::mem_advise(dptr, num_bytes, advice, location) }.w()
    }

    fn mem_prefetch_raw(
        &self,
        dptr: cuda_sys::CUdeviceptr,
        num_bytes: usize,
        to_device: bool,
    ) -> Result<()> {
        let location = self.unified_location(to_device);
        // SAFETY: as `mem_advise_raw`; prefetch is a stream-ordered migration.
        unsafe {
            cuda_result::mem_prefetch_async(dptr, num_bytes, location, self.stream.cu_stream())
        }
        .w()
    }

    /// Hint that a managed buffer is read-mostly (duplicate-on-read, cheap GPU
    /// reads) — the correct advice for read-only model weights.
    pub fn advise_read_mostly<T>(&self, buf: &UnifiedSlice<T>) -> Result<()> {
        let (dptr, _guard) = buf.device_ptr(&self.stream);
        self.mem_advise_raw(
            dptr,
            buf.num_bytes(),
            cuda_sys::CUmem_advise::CU_MEM_ADVISE_SET_READ_MOSTLY,
            true,
        )
    }

    /// Hint that a managed buffer's preferred residency is this device — keeps
    /// hot, write-heavy state (e.g. the KV cache) from migrating back to host.
    pub fn advise_preferred_location_device<T>(&self, buf: &UnifiedSlice<T>) -> Result<()> {
        let (dptr, _guard) = buf.device_ptr(&self.stream);
        self.mem_advise_raw(
            dptr,
            buf.num_bytes(),
            cuda_sys::CUmem_advise::CU_MEM_ADVISE_SET_PREFERRED_LOCATION,
            true,
        )
    }

    /// Hint that this device accesses a managed buffer, establishing a direct
    /// mapping so reads resolve over the coherent link without faulting.
    pub fn advise_accessed_by_device<T>(&self, buf: &UnifiedSlice<T>) -> Result<()> {
        let (dptr, _guard) = buf.device_ptr(&self.stream);
        self.mem_advise_raw(
            dptr,
            buf.num_bytes(),
            cuda_sys::CUmem_advise::CU_MEM_ADVISE_SET_ACCESSED_BY,
            true,
        )
    }

    /// Stream-ordered prefetch of a managed buffer onto this device. Requires
    /// `concurrent_managed_access()`; otherwise CUDA returns an error.
    pub fn prefetch_to_device<T>(&self, buf: &UnifiedSlice<T>) -> Result<()> {
        let (dptr, _guard) = buf.device_ptr(&self.stream);
        self.mem_prefetch_raw(dptr, buf.num_bytes(), true)
    }

    /// Stream-ordered prefetch of a managed buffer back to host memory.
    pub fn prefetch_to_host<T>(&self, buf: &UnifiedSlice<T>) -> Result<()> {
        let (dptr, _guard) = buf.device_ptr(&self.stream);
        self.mem_prefetch_raw(dptr, buf.num_bytes(), false)
    }

    /// HMM-direct loader seam: advise an mmap'd (pageable) weight region as
    /// read-mostly so the GPU reads it in place over the coherent link, with no
    /// host-to-device copy. Meaningful only on a unified device (`is_unified()`).
    ///
    /// # Safety
    /// `ptr`/`num_bytes` must describe a single, currently-mapped host range
    /// (e.g. an mmap'd safetensors region) that outlives the GPU work using it.
    pub unsafe fn advise_hmm_read_mostly(
        &self,
        ptr: *const c_void,
        num_bytes: usize,
    ) -> Result<()> {
        self.mem_advise_raw(
            ptr as cuda_sys::CUdeviceptr,
            num_bytes,
            cuda_sys::CUmem_advise::CU_MEM_ADVISE_SET_READ_MOSTLY,
            true,
        )
    }

    /// HMM-direct loader seam: prefetch an mmap'd (pageable) weight region onto
    /// this device. Meaningful only on a unified device with concurrent managed
    /// access.
    ///
    /// # Safety
    /// As [`Self::advise_hmm_read_mostly`].
    pub unsafe fn prefetch_hmm_to_device(
        &self,
        ptr: *const c_void,
        num_bytes: usize,
    ) -> Result<()> {
        self.mem_prefetch_raw(ptr as cuda_sys::CUdeviceptr, num_bytes, true)
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;

    fn new(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.per_thread_stream();
        Self::from_context_and_stream(context, stream)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        // We do not call set_seed but instead create a new curand object. This ensures that the
        // state will be identical and the same random numbers will be generated.
        let mut curand = self.curand.lock().unwrap();
        curand.0 = cudarc::curand::CudaRng::new(seed, self.stream.clone()).w()?;
        *self.seed_value.write().unwrap() = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.seed_value.read().unwrap())
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Cuda {
            gpu_id: self.context.ordinal(),
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        self.id == rhs.id
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let elem_count = check_shape_elem_count(shape)?;
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc_zeros::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc_zeros::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc_zeros::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc_zeros::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc_zeros::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc_zeros::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc_zeros::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc_zeros::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc_zeros::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc_zeros::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<CudaStorage> {
        let elem_count = check_shape_elem_count(shape)?;
        let curand = self.curand.lock().unwrap();
        let slice = match dtype {
            // TODO: Add support for F16 and BF16 though this is likely to require some upstream
            // cudarc changes.
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_uniform",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count)? };
                curand.0.fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count)? };
                curand.0.fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_uniform",
                })
                .w()?
            }
        };
        let slice = if lo == 0. && up == 1.0 {
            slice
        } else {
            use super::utils::Map1;
            let layout = Layout::contiguous(shape);
            super::Affine(up - lo, lo).map(&slice, self, &layout)?
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<CudaStorage> {
        // TODO: Add support for F16 and BF16 though this is likely to require some upstream
        // cudarc changes.
        let elem_count = check_shape_elem_count(shape)?;
        let curand = self.curand.lock().unwrap();
        // curand can only generate an odd number of values.
        // https://github.com/hanzoai/ml/issues/734
        let elem_count_round = if elem_count % 2 == 1 {
            elem_count.checked_add(1).ok_or_else(|| {
                crate::Error::from(CudaError::TooManyElements {
                    elem_count: usize::MAX,
                    max_elements: MAX_CUDA_ELEMENTS,
                })
            })?
        } else {
            elem_count
        };
        check_elem_count(elem_count_round)?;
        let slice = match dtype {
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_normal",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count_round)? };
                curand
                    .0
                    .fill_with_normal(&mut data, mean as f32, std as f32)
                    .w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count_round)? };
                curand.0.fill_with_normal(&mut data, mean, std).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_normal",
                })
                .w()?
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let elem_count = check_shape_elem_count(shape)?;
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        check_elem_count(s.len())?;
        let slice = match T::cpu_storage_ref(s) {
            CpuStorageRef::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorageRef::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorageRef::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorageRef::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorageRef::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorageRef::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorageRef::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorageRef::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorageRef::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorageRef::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorageRef::F4(_)
            | CpuStorageRef::F6E2M3(_)
            | CpuStorageRef::F6E3M2(_)
            | CpuStorageRef::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: T::DTYPE,
                    op: "storage_from_slice",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage_owned",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(crate::Error::wrap)?;
        Ok(())
    }
}

#[cfg(test)]
mod uma_tests {
    use super::*;

    // Pure managed-allocation policy — runs without a GPU.
    #[test]
    fn want_managed_policy() {
        let t = DEFAULT_UMA_THRESHOLD_BYTES;
        // Discrete device: never managed, regardless of size.
        assert!(!want_managed(false, true, t, t));
        // Unified but no managed support: never.
        assert!(!want_managed(true, false, t, t));
        // Unified + managed, below the gate: stay on device-malloc.
        assert!(!want_managed(true, true, t - 1, t));
        // Unified + managed, at / above the gate: use managed memory.
        assert!(want_managed(true, true, t, t));
        assert!(want_managed(true, true, t + 1, t));
    }

    // Detection + managed alloc/advise/prefetch roundtrip on real hardware.
    // Skips cleanly when no CUDA device (or no managed support) is present.
    #[test]
    fn unified_alloc_roundtrip_and_hints() {
        let dev = match CudaDevice::new(0) {
            Ok(d) => d,
            Err(_) => return, // no device in this environment
        };

        // Detection must never panic.
        let unified = dev.is_unified();
        let integrated = dev.is_integrated();
        let managed = dev.supports_managed_memory();
        let concurrent = dev.concurrent_managed_access();
        eprintln!(
            "cuda uma: unified={unified} integrated={integrated} managed={managed} \
             concurrent={concurrent} threshold={}",
            dev.unified_alloc_threshold()
        );

        if !managed {
            return; // device cannot allocate managed memory
        }

        let n = 4096usize;
        // SAFETY: written before any read, below.
        let mut buf = unsafe { dev.alloc_unified::<f32>(n) }.unwrap();
        for (i, x) in buf.as_mut_slice().unwrap().iter_mut().enumerate() {
            *x = i as f32;
        }

        // Exercise the v2 advise/prefetch hint path on the live device.
        dev.advise_read_mostly(&buf).unwrap();
        dev.advise_preferred_location_device(&buf).unwrap();
        dev.advise_accessed_by_device(&buf).unwrap();
        if concurrent {
            dev.prefetch_to_device(&buf).unwrap();
        }
        dev.synchronize().unwrap();

        // Read back through the coherent host view: same values.
        for (i, &x) in buf.as_slice().unwrap().iter().enumerate() {
            assert_eq!(x, i as f32);
        }

        // Zeroed managed allocation.
        let zeros = dev.alloc_unified_zeros::<f32>(n).unwrap();
        assert!(zeros.as_slice().unwrap().iter().all(|&x| x == 0.0));
    }
}
