use crate::{DType, Result};

use hanzo_metal_kernels::{
    metal::{
        BlitCommandsGuard, Buffer, BufferMap, Commands, CommandsGuard, Device, MTLResourceOptions,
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

    /// Simple allocator struct.
    /// The buffers are stored in size buckets since ML tends to use similar shapes over and over.
    /// We store the buffers in [`Arc`] because it's much faster than Obj-c internal ref counting
    /// (could be linked to FFI communication overhead).
    ///
    /// Whenever a buffer has a strong_count==1, we can reuse it, it means it was dropped in the
    /// graph calculation, and only we the allocator kept a reference to it, therefore it's free
    /// to be reused. However, in order for this to work, we need to guarantee the order of
    /// operation, so that this buffer is not being used by another kernel at the same time.
    /// Arc is the CPU reference count, it doesn't mean anything on the GPU side of things.
    ///
    /// Whenever we actually allocate a new buffer, we make a full sweep to clean up unused buffers
    /// (strong_count = 1).
    pub(crate) buffers: Arc<RwLock<BufferMap>>,

    /// Same as `buffers` but uses `PRIVATE_RESOURCE_OPTIONS` (StorageModePrivate on macOS).
    /// Intermediate compute buffers don't need CPU access so Private avoids coherency overhead.
    pub(crate) private_buffers: Arc<RwLock<BufferMap>>,

    /// Simple keeper struct to keep track of the already compiled kernels so we can reuse them.
    /// Heavily used by [`hanzo_metal_kernels`]
    pub(crate) kernels: Arc<Kernels>,
    /// Seed for random number generation.
    /// Where the random numbers stand. Each draw takes its seed here, before it is encoded.
    pub(crate) seed: Arc<Mutex<u64>>,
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

    fn drop_unused_buffers(&self) -> Result<()> {
        let mut buffers = self.buffers.write().map_err(MetalError::from)?;
        for subbuffers in buffers.values_mut() {
            subbuffers.retain(|s| {
                if Arc::strong_count(s) == 1 {
                    self.residency_set.remove(s);
                    false
                } else {
                    true
                }
            });
        }
        let mut private_buffers = self.private_buffers.write().map_err(MetalError::from)?;
        for subbuffers in private_buffers.values_mut() {
            subbuffers.retain(|s| {
                if Arc::strong_count(s) == 1 {
                    self.residency_set.remove(s);
                    false
                } else {
                    true
                }
            });
        }
        Ok(())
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
        let mut buffers = self.private_buffers.write().map_err(MetalError::from)?;
        if let Some(b) = find_available_buffer(size, &buffers) {
            return Ok(b.clone());
        }
        let size = buf_size(size);
        let subbuffers = buffers.entry(size).or_insert(vec![]);

        let new_buffer = self
            .device
            .new_buffer(size, PRIVATE_RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let new_buffer = Arc::new(new_buffer);
        self.residency_set.insert(&new_buffer);
        subbuffers.push(new_buffer.clone());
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
        let new_buffer = self
            .device
            .new_buffer_with_data(data.as_ptr().cast(), size, RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let mut buffers = self.buffers.write().map_err(MetalError::from)?;

        let subbuffers = buffers.entry(size).or_insert(vec![]);

        let new_buffer = Arc::new(new_buffer);
        self.residency_set.insert(&new_buffer);
        subbuffers.push(new_buffer.clone());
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
        let mut buffers = self.buffers.write().map_err(MetalError::from)?;
        if let Some(b) = find_available_buffer(size, &buffers) {
            // Cloning also ensures we increment the strong count
            return Ok(b.clone());
        }
        let size = buf_size(size);
        let subbuffers = buffers.entry(size).or_insert(vec![]);

        let new_buffer = self
            .device
            .new_buffer(size, RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let new_buffer = Arc::new(new_buffer);
        self.residency_set.insert(&new_buffer);
        subbuffers.push(new_buffer.clone());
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

/// Metal's page. Sizes up to it go to the next power of two.
const PAGE: usize = 16 * 1024;

/// The size a new buffer gets for a request: above a page, the next sixteenth of the power of two
/// above it, so that no more than an eighth is left over.
fn buf_size(size: usize) -> usize {
    let power = size.next_power_of_two();
    if size <= PAGE {
        power
    } else {
        size.next_multiple_of((power / 16).max(PAGE))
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
    fn a_large_buffer_leaves_at_most_an_eighth_over() {
        assert_eq!(buf_size(PAGE), PAGE);
        assert_eq!(buf_size(PAGE + 1), 2 * PAGE);
        assert_eq!(buf_size(1 << 30), 1 << 30);
        // The logits of 1,200 tokens in f32: 1.19 GB, not 2 GiB.
        let logits = 1200 * 248_320 * 4;
        assert!(buf_size(logits) >= logits && buf_size(logits) < logits + logits / 8);
        for size in (PAGE + 1..1 << 22).step_by(4099) {
            let got = buf_size(size);
            assert!(
                got >= size && got - size <= (size / 8).max(PAGE),
                "{size} -> {got}"
            );
        }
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
}

/// The seed of one draw, and `state` moved on to the next one (SplitMix64).
pub(crate) fn draw_seed(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*state ^ (*state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The smallest free buffer that holds `size` bytes and is at most twice what a new one would be:
/// a small tensor that lives long must not hold a large buffer.
fn find_available_buffer(size: usize, buffers: &BufferMap) -> Option<Arc<Buffer>> {
    let most = buf_size(size).saturating_mul(2);
    let mut best_buffer: Option<&Arc<Buffer>> = None;
    let mut best_buffer_size = most.saturating_add(1);
    for (buffer_size, subbuffers) in buffers.iter() {
        if buffer_size >= &size && buffer_size < &best_buffer_size {
            for sub in subbuffers {
                if Arc::strong_count(sub) == 1 {
                    best_buffer = Some(sub);
                    best_buffer_size = *buffer_size;
                }
            }
        }
    }
    best_buffer.cloned()
}
