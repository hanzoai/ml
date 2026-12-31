use crate::metal::{
    BlitCommandEncoder, Buffer, CommandBuffer, ComputeCommandEncoder, ComputePipeline, Device,
    Fence, PrevCeOutputs, ResidencySet,
};
use crate::MetalKernelError;
use block2::RcBlock;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue};
use std::collections::{HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

// Use Retained when appropriate. Gives us a more elegant way of handling memory (peaks) than autoreleasepool.
// https://docs.rs/objc2/latest/objc2/rc/struct.Retained.html
pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

const DEFAULT_METAL_COMPUTE_PER_BUFFER: usize = 50;
/// Maximum compute/blit encoders coalesced into a single `MTLCommandBuffer` while a native
/// Metal graph-batching scope is active (overridable via `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER`).
pub const METAL_GRAPH_MAX_COMPUTE_PER_BUFFER: usize = 4096;

fn parse_graph_compute_per_buffer(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(METAL_GRAPH_MAX_COMPUTE_PER_BUFFER)
}

/// GPU occupancy telemetry, gated by `METAL_PROFILE_GPU`. Each committed command buffer reports its
/// own on-GPU interval (`GPUEndTime - GPUStartTime`) from a completion handler; the totals are read
/// and reset at each host sync point (`flush_and_wait{,_current}`) — one report per decode token /
/// per prefill forward. Comparing accumulated GPU-busy time to the host wall of the same window
/// separates GPU-bound work from host/orchestration bubbles (the Metal analog of VK_PROFILE_GPU).
struct GpuProfile {
    busy_ns: AtomicU64,
    buffers: AtomicUsize,
    dispatches: AtomicUsize,
    window_start: Mutex<Instant>,
    /// Per-kernel GPU-time attribution for `METAL_PROFILE_OPS`: name -> (total_ns, count),
    /// accumulated across the whole run (never reset) so lagging completion handlers land
    /// in a later report rather than smearing a per-token snapshot. Under this mode each
    /// command buffer holds a single dispatch, so its GPU interval belongs to one kernel.
    ops: Mutex<HashMap<Arc<str>, (u64, u64)>>,
    ops_mode: bool,
}

impl GpuProfile {
    fn new(ops_mode: bool) -> Self {
        Self {
            busy_ns: AtomicU64::new(0),
            buffers: AtomicUsize::new(0),
            dispatches: AtomicUsize::new(0),
            window_start: Mutex::new(Instant::now()),
            ops: Mutex::new(HashMap::new()),
            ops_mode,
        }
    }

    fn report_and_reset(&self, phase: &str) {
        let disp = self.dispatches.swap(0, Ordering::Relaxed);
        let busy_ms = self.busy_ns.swap(0, Ordering::Relaxed) as f64 / 1e6;
        let buffers = self.buffers.swap(0, Ordering::Relaxed);
        let wall_ms = {
            let mut ws = self.window_start.lock().unwrap();
            let w = ws.elapsed().as_secs_f64() * 1e3;
            *ws = Instant::now();
            w
        };
        if disp == 0 {
            return;
        }
        let busy_pct = if wall_ms > 0.0 {
            busy_ms / wall_ms * 100.0
        } else {
            0.0
        };
        eprintln!(
            "[MTL_GPU] {phase} busy={busy_ms:.3}ms wall={wall_ms:.3}ms busy%={busy_pct:.0} buffers={buffers} disp={disp}"
        );
        if self.ops_mode {
            self.report_ops();
        }
    }

    /// Dump the cumulative per-kernel GPU-time breakdown, sorted by total time. `count` is the
    /// number of dispatches attributed to each kernel across the run (high count => decode-phase
    /// matvec, low count => a single prefill forward's GEMM/glue) — rank by measured time, never count.
    fn report_ops(&self) {
        let ops = self.ops.lock().unwrap();
        let mut rows: Vec<(Arc<str>, u64, u64)> = ops
            .iter()
            .map(|(k, (ns, c))| (k.clone(), *ns, *c))
            .collect();
        drop(ops);
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        let total_ns: u64 = rows.iter().map(|r| r.1).sum();
        let total_ms = total_ns as f64 / 1e6;
        eprintln!(
            "[MTL_OPS] cumulative total={total_ms:.2}ms across {} kernels:",
            rows.len()
        );
        for (name, ns, count) in rows.iter().take(24) {
            let ms = *ns as f64 / 1e6;
            let pct = if total_ns > 0 {
                *ns as f64 / total_ns as f64 * 100.0
            } else {
                0.0
            };
            let avg_us = if *count > 0 {
                *ns as f64 / *count as f64 / 1e3
            } else {
                0.0
            };
            eprintln!("[MTL_OPS]   {ms:8.2}ms {pct:5.1}%  n={count:<5} avg={avg_us:7.2}us  {name}");
        }
    }
}

fn create_command_buffer(command_queue: &CommandQueue) -> Result<CommandBuffer, MetalKernelError> {
    command_queue.commandBuffer().map(CommandBuffer::new).ok_or(
        MetalKernelError::FailedToCreateResource("CommandBuffer".to_string()),
    )
}

/// RAII guard for compute command encoder operations.
pub struct CommandsGuard<'a> {
    guard: MutexGuard<'a, EntryState>,
}

impl AsRef<ComputeCommandEncoder> for CommandsGuard<'_> {
    fn as_ref(&self) -> &ComputeCommandEncoder {
        self.guard.current_encoder.as_ref().unwrap()
    }
}

impl CommandsGuard<'_> {
    pub fn set_label(&self, label: &str) {
        self.as_ref().set_label(label);
    }

    pub fn set_compute_pipeline_state(&self, pipeline: &ComputePipeline) {
        self.as_ref().set_compute_pipeline_state(pipeline);
    }

    #[cfg(feature = "debug-labels")]
    #[must_use = "the debug group is popped when the returned guard is dropped"]
    pub fn debug_group(&self, label: &str) -> crate::metal::DebugGroupGuard<'_> {
        self.as_ref().debug_group(label)
    }
}

/// RAII guard for blit command encoder operations.
pub struct BlitCommandsGuard<'a> {
    _guard: MutexGuard<'a, EntryState>,
    state: BlitCommandEncoder,
}

impl<'a> AsRef<BlitCommandEncoder> for BlitCommandsGuard<'a> {
    fn as_ref(&self) -> &BlitCommandEncoder {
        &self.state
    }
}

impl<'a> AsMut<BlitCommandEncoder> for BlitCommandsGuard<'a> {
    fn as_mut(&mut self) -> &mut BlitCommandEncoder {
        &mut self.state
    }
}

impl BlitCommandsGuard<'_> {
    pub fn set_label(&self, label: &str) {
        self.as_ref().set_label(label);
    }

    pub fn copy_from_buffer(
        &mut self,
        src_buffer: &Buffer,
        src_offset: usize,
        dst_buffer: &Buffer,
        dst_offset: usize,
        size: usize,
    ) {
        self.as_mut()
            .copy_from_buffer(src_buffer, src_offset, dst_buffer, dst_offset, size)
    }

    pub fn fill_buffer(&mut self, buffer: &Buffer, range: (usize, usize), value: u8) {
        self.as_mut().fill_buffer(buffer, range, value);
    }
}

impl Drop for BlitCommandsGuard<'_> {
    fn drop(&mut self) {
        self.as_ref().end_encoding();
    }
}

type RetireBatch = (Arc<ResidencySet>, Vec<Arc<Buffer>>);
type RetireSlot = Arc<Mutex<Option<Vec<RetireBatch>>>>;

fn release_retire_batches(batches: Vec<RetireBatch>) {
    for (residency_set, buffers) in batches {
        if !buffers.is_empty() {
            residency_set.remove_batch(buffers.iter().map(|b| b.as_ref()));
            drop(buffers);
        }
    }
}

fn drain_retire_slot(slot: &RetireSlot) {
    let batches = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(batches) = batches {
        release_retire_batches(batches);
    }
}

struct EntryState {
    current: CommandBuffer,
    in_flight: Vec<CommandBuffer>,
    current_encoder: Option<ComputeCommandEncoder>,
    /// Already-committed command buffers paired with their deferred retire slots.
    in_flight_retire: VecDeque<(CommandBuffer, RetireSlot)>,
}

impl EntryState {
    pub fn new(cb: CommandBuffer) -> EntryState {
        EntryState {
            current: cb,
            in_flight: vec![],
            current_encoder: None,
            in_flight_retire: VecDeque::new(),
        }
    }
}

pub struct Commands {
    state: Mutex<EntryState>,
    /// Leaf lock holding evicted pool buffers waiting for the current command buffer to
    /// commit and complete before being unregistered from `MTLResidencySet` and dropped.
    ///
    /// Kept separate from `state` so `retire_buffers` can NEVER deadlock when invoked while
    /// the same thread already holds `CommandsGuard` (`state`) — e.g. `MetalStorage::binary`
    /// allocating an output buffer while holding an active compute encoder.
    pending_retire: Mutex<Vec<RetireBatch>>,
    compute_count: AtomicUsize,
    command_queue: CommandQueue,
    /// The maximum amount of [compute command encoder](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder?language=objc)
    /// per [command buffer](https://developer.apple.com/documentation/metal/mtlcommandbuffer?language=objc)
    compute_per_buffer: usize,
    /// Maximum encoders coalesced into one `MTLCommandBuffer` inside a graph-batch scope.
    graph_compute_per_buffer: usize,
    /// Nesting depth of active graph-batch scopes (`begin_graph_batch_scope` / `MetalGraphBatchGuard`).
    graph_batch_depth: AtomicUsize,
    /// Live [`Commands::hold`] guards.
    held: AtomicUsize,
    dispatched: AtomicU64,
    committed: AtomicU64,
    device: Device,
    /// Global cross-encoder output map. Maps buffer pointer to the fence of the last encoder
    /// that wrote it, enabling cross-command-buffer ordering for HazardTrackingModeUntracked.
    prev_ce_outputs: PrevCeOutputs,
    /// `METAL_PROFILE_GPU` GPU-occupancy telemetry (no-op unless the env var is set).
    profile: bool,
    prof: Arc<GpuProfile>,
}

unsafe impl Send for Commands {}
unsafe impl Sync for Commands {}

impl Commands {
    pub fn new(
        command_queue: CommandQueue,
        residency_set: &ResidencySet,
    ) -> Result<Self, MetalKernelError> {
        let profile_ops = std::env::var("METAL_PROFILE_OPS").is_ok();
        let profile = profile_ops || std::env::var("METAL_PROFILE_GPU").is_ok();
        // Per-op attribution needs one dispatch per command buffer so each buffer's GPU interval
        // belongs to a single kernel; the queue is FIFO so the next buffer's fence wait is already
        // satisfied and the interval measures clean kernel time, not a stall.
        let compute_per_buffer = if profile_ops {
            1
        } else {
            match std::env::var("METAL_COMPUTE_PER_BUFFER") {
                Ok(val) => val.parse().unwrap_or(DEFAULT_METAL_COMPUTE_PER_BUFFER),
                _ => DEFAULT_METAL_COMPUTE_PER_BUFFER,
            }
        };

        let graph_compute_per_buffer = parse_graph_compute_per_buffer(
            std::env::var("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER")
                .ok()
                .as_deref(),
        );

        if let Some(raw) = residency_set.raw() {
            command_queue.addResidencySet(raw);
        }

        let device = Device::new(command_queue.device());
        let cb = create_command_buffer(&command_queue)?;

        Ok(Self {
            state: Mutex::new(EntryState::new(cb)),
            pending_retire: Mutex::new(Vec::new()),
            compute_count: AtomicUsize::new(0),
            command_queue,
            compute_per_buffer,
            graph_compute_per_buffer,
            graph_batch_depth: AtomicUsize::new(0),
            held: AtomicUsize::new(0),
            dispatched: AtomicU64::new(0),
            committed: AtomicU64::new(0),
            device,
            prev_ce_outputs: Arc::new(Mutex::new(HashMap::new())),
            profile,
            prof: Arc::new(GpuProfile::new(profile_ops)),
        })
    }

    #[inline]
    fn effective_compute_per_buffer(&self) -> usize {
        if !self.prof.ops_mode && self.graph_batch_depth.load(Ordering::Acquire) > 0 {
            self.graph_compute_per_buffer
        } else {
            self.compute_per_buffer
        }
    }

    pub fn command_encoder(&self) -> Result<CommandsGuard<'_>, MetalKernelError> {
        let mut state_guard = self.state.lock().unwrap();
        let count = self.compute_count.fetch_add(1, Ordering::Relaxed);
        self.dispatched.fetch_add(1, Ordering::Relaxed);
        if self.profile {
            self.prof.dispatches.fetch_add(1, Ordering::Relaxed);
        }
        let flush =
            count >= self.effective_compute_per_buffer() && self.held.load(Ordering::Relaxed) == 0;

        if flush {
            self.commit_swap_locked(&mut state_guard, 1)?;
        }

        if state_guard.current_encoder.is_none() {
            let fence = Arc::new(Fence::new(&self.device));
            let enc = state_guard.current.compute_command_encoder(&fence);
            // Wait for all prior encoder fences before the first dispatch.
            // Using HazardTrackingModeUntracked implies that Metal does not automatically flush GPU caches
            // at encoder or command buffer boundaries.
            {
                use std::collections::HashSet;
                let map = self.prev_ce_outputs.lock().unwrap();
                let mut seen = HashSet::new();
                for f in map.values() {
                    let ptr = Arc::as_ptr(f) as usize;
                    if seen.insert(ptr) {
                        enc.wait_for_fence(f);
                    }
                }
            }
            state_guard.current_encoder = Some(enc);
        }

        Ok(CommandsGuard { guard: state_guard })
    }

    pub fn blit_command_encoder(&self) -> Result<BlitCommandsGuard<'_>, MetalKernelError> {
        let mut state_guard = self.state.lock().unwrap();
        let count = self.compute_count.fetch_add(1, Ordering::Relaxed);
        self.dispatched.fetch_add(1, Ordering::Relaxed);
        if self.profile {
            self.prof.dispatches.fetch_add(1, Ordering::Relaxed);
        }
        let flush =
            count >= self.effective_compute_per_buffer() && self.held.load(Ordering::Relaxed) == 0;

        if flush {
            self.commit_swap_locked(&mut state_guard, 1)?;
        }

        // End compute encoder before starting blit.
        if let Some(enc) = state_guard.current_encoder.take() {
            self.end_encoding(enc);
        }

        let fence = Arc::new(Fence::new(&self.device));
        let encoder = state_guard
            .current
            .blit_command_encoder(&fence, &self.prev_ce_outputs);

        // Wait for all prior encoder fences before any blit commands execute.
        // Required for HazardTrackingModeUntracked: GPU caches are not auto-flushed.
        {
            use std::collections::HashSet;
            let map = self.prev_ce_outputs.lock().unwrap();
            let mut seen = HashSet::new();
            for f in map.values() {
                let ptr = Arc::as_ptr(f) as usize;
                if seen.insert(ptr) {
                    encoder.wait_for_fence(f);
                }
            }
        }

        Ok(BlitCommandsGuard {
            _guard: state_guard,
            state: encoder,
        })
    }

    /// Prune finished (`Completed` / `Error`) command buffers from `state.in_flight` and
    /// `state.in_flight_retire` (pushing completed retire slots into `ready_slots` to be
    /// drained outside `self.state`), and return `true` iff no GPU work is uncommitted or
    /// in-flight.
    fn is_gpu_idle_locked(
        &self,
        state: &mut EntryState,
        ready_slots: &mut Vec<RetireSlot>,
    ) -> bool {
        state.in_flight.retain(|c| {
            !matches!(
                c.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            )
        });
        while let Some((cb, _)) = state.in_flight_retire.front() {
            if matches!(
                cb.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ) {
                if let Some((_, slot)) = state.in_flight_retire.pop_front() {
                    ready_slots.push(slot);
                }
            } else {
                break;
            }
        }
        self.compute_count.load(Ordering::Acquire) == 0
            && state.current_encoder.is_none()
            && state.in_flight.is_empty()
            && state.in_flight_retire.is_empty()
    }

    /// Safely retire evicted pool buffers, unregistering them from `residency_set` and
    /// dropping them only once no uncommitted or in-flight GPU command buffer can reference them.
    ///
    /// Lock discipline (deadlock-free even if the caller holds `CommandsGuard`):
    /// - Uses non-blocking `self.state.try_lock()` and [`Self::is_gpu_idle_locked`] to check
    ///   whether the GPU queue is completely idle.
    /// - If idle, drains `pending_retire` + `buffers` and releases them immediately outside locks.
    /// - Otherwise (including when `self.state` is held by this thread's `CommandsGuard` or
    ///   another thread), parks `buffers` into the leaf `pending_retire` queue so the next
    ///   `commit_swap_locked` attaches a Metal completion handler to `current` before committing
    ///   (and `flush_and_wait` / `flush_and_wait_current` drains synchronously upon completion).
    pub fn retire_buffers(&self, buffers: Vec<Arc<Buffer>>, residency_set: &Arc<ResidencySet>) {
        if buffers.is_empty() {
            return;
        }
        let mut ready_batches = Vec::new();
        let mut ready_slots = Vec::new();

        if let Ok(mut state) = self.state.try_lock() {
            let gpu_idle = self.is_gpu_idle_locked(&mut state, &mut ready_slots);
            let mut pending = self
                .pending_retire
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if gpu_idle {
                ready_batches.append(&mut pending);
                ready_batches.push((Arc::clone(residency_set), buffers));
            } else {
                pending.push((Arc::clone(residency_set), buffers));
            }
        } else {
            self.pending_retire
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((Arc::clone(residency_set), buffers));
        }

        for slot in ready_slots {
            drain_retire_slot(&slot);
        }
        release_retire_batches(ready_batches);
    }

    pub fn wait_until_completed(&self) -> Result<(), MetalKernelError> {
        self.flush_and_wait()
    }

    pub fn flush_and_wait(&self) -> Result<(), MetalKernelError> {
        // Clone `in_flight` rather than taking it so concurrent callers (e.g. `retire_buffers`
        // or another `flush_and_wait`) continue to see these CBs as in-flight while we wait
        // outside `self.state` and never prematurely unmap/drop buffers still used by the GPU.
        let to_wait = {
            let mut state = self.state.lock()?;
            if self.compute_count.load(Ordering::Acquire) > 0 {
                self.commit_swap_locked(&mut state, 0)?;
            }
            state.in_flight.clone()
        };

        // Wait only on the last CB. Metal executes CBs in queue order, so all earlier
        // CBs are guaranteed complete when the last one is. Calling waitUntilCompleted on
        // each CB individually pays OS notification latency (~1-2ms) N times unnecessarily.
        let mut wait_err: Option<MetalKernelError> = None;
        if let Some(last) = to_wait.last() {
            if let Err(e) = Self::ensure_completed(last) {
                wait_err = Some(e);
            }
        }
        // Check earlier CBs for errors before pruning (no need to block — they're already done).
        if wait_err.is_none() {
            for cb in &to_wait[..to_wait.len().saturating_sub(1)] {
                if cb.status() == MTLCommandBufferStatus::Error {
                    let msg = cb
                        .error()
                        .map(|e| e.to_string())
                        .unwrap_or_else(|| "unknown error".to_string());
                    wait_err = Some(MetalKernelError::CommandBufferError(msg));
                    break;
                }
            }
        }

        // Prune finished CBs and synchronously drain retired batches whose CBs have completed.
        let (ready_batches, ready_slots) = {
            let mut state = self.state.lock()?;
            let mut ready_slots = Vec::new();
            let gpu_idle = self.is_gpu_idle_locked(&mut state, &mut ready_slots);
            let ready_batches = if gpu_idle {
                self.prev_ce_outputs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                std::mem::take(
                    &mut *self
                        .pending_retire
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                )
            } else {
                Vec::new()
            };
            (ready_batches, ready_slots)
        };
        for slot in ready_slots {
            drain_retire_slot(&slot);
        }
        release_retire_batches(ready_batches);

        if let Some(err) = wait_err {
            return Err(err);
        }

        if self.profile {
            self.prof.report_and_reset("flush");
        }

        Ok(())
    }

    /// Commit the current command buffer and wait on THAT buffer -- the correct wait for a CPU readback.
    /// [`Self::flush_and_wait`] waits on all in-flight buffers at entry, whereas this commits and
    /// waits specifically on the caller's command buffer.
    pub fn flush_and_wait_current(&self) -> Result<(), MetalKernelError> {
        let cb = {
            let mut state = self.state.lock()?;
            self.commit_swap_locked(&mut state, 0)?;
            state.in_flight.last().cloned()
        };
        if let Some(cb) = cb {
            let wait_res = Self::ensure_completed(&cb);
            // The queue is FIFO, so everything committed before `cb` has completed as well.
            let (ready_batches, ready_slots) = {
                let mut state = self.state.lock()?;
                let mut ready_slots = Vec::new();
                let gpu_idle = self.is_gpu_idle_locked(&mut state, &mut ready_slots);
                let ready_batches = if gpu_idle {
                    std::mem::take(
                        &mut *self
                            .pending_retire
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()),
                    )
                } else {
                    Vec::new()
                };
                (ready_batches, ready_slots)
            };
            for slot in ready_slots {
                drain_retire_slot(&slot);
            }
            release_retire_batches(ready_batches);
            wait_res?;
        }
        if self.profile {
            self.prof.report_and_reset("token");
        }
        Ok(())
    }

    pub fn flush(&self) -> Result<(), MetalKernelError> {
        let mut state = self.state.lock()?;
        if self.compute_count.load(Ordering::Acquire) > 0 {
            self.commit_swap_locked(&mut state, 0)?;
        }
        Ok(())
    }

    /// Encoders taken and command buffers committed so far.
    pub fn totals(&self) -> (u64, u64) {
        (
            self.dispatched.load(Ordering::Relaxed),
            self.committed.load(Ordering::Relaxed),
        )
    }

    /// While the guard lives no encoder count commits the current command buffer.
    pub fn hold(&self) -> Hold<'_> {
        self.held.fetch_add(1, Ordering::Relaxed);
        Hold { commands: self }
    }

    /// Open a native Metal graph-batching scope: dispatches coalesce into ONE single
    /// `MTLCommandBuffer` (up to [`METAL_GRAPH_MAX_COMPUTE_PER_BUFFER`], env-overridable via
    /// `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER`) with zero mid-step commits while preserving
    /// `MTLResidencySet` residency and fail-closed safety.
    ///
    /// Nested scopes are reference-counted; the coalesced command buffer commits once when the
    /// outermost scope closes via [`Self::end_graph_batch_scope`].
    pub fn begin_graph_batch_scope(&self) -> usize {
        self.graph_batch_depth.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Close a native Metal graph-batching scope opened by [`Self::begin_graph_batch_scope`].
    ///
    /// When the outermost scope closes (`depth 1 -> 0`), flushes and commits the coalesced
    /// `MTLCommandBuffer` once and restores normal per-buffer batching. Unmatched calls saturate
    /// cleanly at `0` without underflowing.
    pub fn end_graph_batch_scope(&self) -> Result<usize, MetalKernelError> {
        let mut prev = self.graph_batch_depth.load(Ordering::Acquire);
        loop {
            if prev == 0 {
                return Ok(0);
            }
            let next = prev - 1;
            match self.graph_batch_depth.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if next == 0 {
                        self.flush()?;
                    }
                    return Ok(next);
                }
                Err(cur) => prev = cur,
            }
        }
    }

    /// Open an RAII [`MetalGraphBatchGuard`] that holds dispatches in one coalesced
    /// `MTLCommandBuffer` and commits cleanly on drop (or explicit [`MetalGraphBatchGuard::finish`]).
    pub fn graph_batch_guard(&self) -> MetalGraphBatchGuard<'_> {
        self.begin_graph_batch_scope();
        MetalGraphBatchGuard {
            commands: self,
            active: true,
        }
    }

    /// True while inside one or more active graph-batch scopes.
    pub fn is_graph_batch_active(&self) -> bool {
        self.graph_batch_depth.load(Ordering::Acquire) > 0
    }

    /// Current nesting depth of active graph-batch scopes.
    pub fn graph_batch_depth(&self) -> usize {
        self.graph_batch_depth.load(Ordering::Acquire)
    }

    /// Configured per-command-buffer dispatch cap while a graph-batch scope is active.
    pub fn graph_compute_per_buffer(&self) -> usize {
        self.graph_compute_per_buffer
    }

    fn commit_swap_locked(
        &self,
        state: &mut EntryState,
        reset_to: usize,
    ) -> Result<(), MetalKernelError> {
        // Read the kernel name off the encoder before it is consumed by end_encoding. In ops mode
        // this buffer holds one dispatch, so the name attributes the buffer's whole GPU interval.
        let op_name: Option<Arc<str>> = if self.prof.ops_mode {
            Some(
                state
                    .current_encoder
                    .as_ref()
                    .and_then(|e| e.state.lock().unwrap().op_name.clone())
                    .unwrap_or_else(|| Arc::from("(blit/unnamed)")),
            )
        } else {
            None
        };

        if let Some(enc) = state.current_encoder.take() {
            self.end_encoding(enc);
        }

        let mut attached_retire: Option<RetireSlot> = None;
        match state.current.status() {
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued => {
                let pending = std::mem::take(
                    &mut *self
                        .pending_retire
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                );
                if !pending.is_empty() {
                    let slot: RetireSlot = Arc::new(Mutex::new(Some(pending)));
                    let slot_for_cb = Arc::clone(&slot);
                    let block = RcBlock::new(
                        move |_cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                            drain_retire_slot(&slot_for_cb);
                        },
                    );
                    unsafe {
                        state
                            .current
                            .as_ref()
                            .addCompletedHandler(RcBlock::as_ptr(&block));
                    }
                    attached_retire = Some(slot);
                }
                if self.profile {
                    let prof = Arc::clone(&self.prof);
                    let block =
                        RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                            let cb = unsafe { cb.as_ref() };
                            let dt = cb.GPUEndTime() - cb.GPUStartTime();
                            if dt > 0.0 {
                                let ns = (dt * 1e9) as u64;
                                prof.busy_ns.fetch_add(ns, Ordering::Relaxed);
                                if let Some(name) = &op_name {
                                    let mut ops = prof.ops.lock().unwrap();
                                    let e = ops.entry(name.clone()).or_insert((0, 0));
                                    e.0 += ns;
                                    e.1 += 1;
                                }
                            }
                            prof.buffers.fetch_add(1, Ordering::Relaxed);
                        });
                    unsafe {
                        state
                            .current
                            .as_ref()
                            .addCompletedHandler(RcBlock::as_ptr(&block));
                    }
                }
                state.current.commit();
                self.committed.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        let new_cb = create_command_buffer(&self.command_queue)?;
        let old_cb = std::mem::replace(&mut state.current, new_cb);
        if let Some(slot) = attached_retire {
            state.in_flight_retire.push_back((old_cb.clone(), slot));
        }
        // Reclaim completed and already-drained tracking entries without dropping buffers under lock.
        while let Some((cb, slot)) = state.in_flight_retire.front() {
            if matches!(
                cb.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ) && slot.try_lock().map(|g| g.is_none()).unwrap_or(false)
            {
                state.in_flight_retire.pop_front();
            } else {
                break;
            }
        }
        state.in_flight.push(old_cb);
        self.compute_count.store(reset_to, Ordering::Release);

        Ok(())
    }

    fn ensure_completed(cb: &CommandBuffer) -> Result<(), MetalKernelError> {
        match cb.status() {
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued => {
                cb.commit();
                cb.wait_until_completed();
            }
            MTLCommandBufferStatus::Committed | MTLCommandBufferStatus::Scheduled => {
                cb.wait_until_completed();
            }
            MTLCommandBufferStatus::Completed => {}
            MTLCommandBufferStatus::Error => return Err(Self::cb_error(cb)),
            _ => unreachable!(),
        }

        if cb.status() == MTLCommandBufferStatus::Error {
            return Err(Self::cb_error(cb));
        }

        Ok(())
    }

    fn cb_error(cb: &CommandBuffer) -> MetalKernelError {
        let msg = cb
            .error()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "unknown error".to_string());
        MetalKernelError::CommandBufferError(msg)
    }

    fn end_encoding(&self, encoder: ComputeCommandEncoder) {
        use objc2_metal::MTLCommandEncoder as _;
        use objc2_metal::MTLComputeCommandEncoder as _;

        let all_outputs = {
            let s = encoder.state.lock().unwrap();
            s.all_outputs.clone()
        };

        {
            let mut prev_ce_outputs = self.prev_ce_outputs.lock().unwrap();
            // Register our outputs so subsequent encoders can wait for us.
            for output in all_outputs.iter() {
                let _ = prev_ce_outputs.insert(*output, encoder.fence.clone());
            }
        }

        // Signal this encoder's completion fence and end encoding.
        encoder.raw.updateFence(encoder.fence.raw());

        // Schedule cleanup of our output entries once the GPU completes.
        if !all_outputs.is_empty() {
            let fence_for_cleanup = Arc::clone(&encoder.fence);
            let map_for_cleanup = Arc::clone(&self.prev_ce_outputs);
            let block = RcBlock::new(move |_cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let mut map = map_for_cleanup.lock().unwrap();
                for &buf in &all_outputs {
                    if let Some(f) = map.get(&buf) {
                        if Arc::ptr_eq(f, &fence_for_cleanup) {
                            map.remove(&buf);
                        }
                    }
                }
            });
            unsafe {
                encoder
                    .command_buffer
                    .addCompletedHandler(RcBlock::as_ptr(&block))
            };
        }

        encoder.raw.endEncoding();
    }
}

/// A live [`Commands::hold`].
pub struct Hold<'a> {
    commands: &'a Commands,
}

impl Drop for Hold<'_> {
    fn drop(&mut self) {
        self.commands.held.fetch_sub(1, Ordering::Relaxed);
    }
}

/// RAII guard for a coalesced Metal command-graph batch scope.
///
/// While alive, compute and blit dispatches coalesce into one single `MTLCommandBuffer` (up to
/// `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER`, default 4096) instead of flushing every 50 encoders.
/// Dropping the guard (or calling [`Self::finish`]) commits the coalesced buffer cleanly and
/// restores normal batching even if an intermediate operation returns an error or unwinds.
#[must_use = "the Metal graph batch scope commits and restores normal batching on drop"]
pub struct MetalGraphBatchGuard<'a> {
    commands: &'a Commands,
    active: bool,
}

impl MetalGraphBatchGuard<'_> {
    /// Explicitly close the graph-batch scope and propagate any command-buffer commit error.
    pub fn finish(mut self) -> Result<(), MetalKernelError> {
        if self.active {
            self.active = false;
            self.commands.end_graph_batch_scope()?;
        }
        Ok(())
    }
}

impl Drop for MetalGraphBatchGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.commands.end_graph_batch_scope();
        }
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        let _ = self.flush();
        let (in_flight_wait, ready_batches, ready_slots) = {
            let mut state = match self.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let in_flight = std::mem::take(&mut state.in_flight);
            let ready_batches = std::mem::take(
                &mut *self
                    .pending_retire
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let in_flight_wait = if !ready_batches.is_empty() {
                in_flight.last().cloned()
            } else {
                None
            };
            let mut ready_slots = Vec::new();
            while let Some((cb, slot)) = state.in_flight_retire.pop_front() {
                if matches!(
                    cb.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                ) {
                    ready_slots.push(slot);
                }
            }
            (in_flight_wait, ready_batches, ready_slots)
        };
        if let Some(last) = in_flight_wait {
            let _ = Self::ensure_completed(&last);
        }
        for slot in ready_slots {
            drain_retire_slot(&slot);
        }
        release_retire_batches(ready_batches);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_graph_compute_per_buffer_defaults_and_overrides() {
        assert_eq!(
            parse_graph_compute_per_buffer(None),
            METAL_GRAPH_MAX_COMPUTE_PER_BUFFER
        );
        assert_eq!(
            parse_graph_compute_per_buffer(Some("")),
            METAL_GRAPH_MAX_COMPUTE_PER_BUFFER
        );
        assert_eq!(
            parse_graph_compute_per_buffer(Some("0")),
            METAL_GRAPH_MAX_COMPUTE_PER_BUFFER
        );
        assert_eq!(
            parse_graph_compute_per_buffer(Some("bad")),
            METAL_GRAPH_MAX_COMPUTE_PER_BUFFER
        );
        assert_eq!(parse_graph_compute_per_buffer(Some("1024")), 1024);
        assert_eq!(parse_graph_compute_per_buffer(Some(" 2048 ")), 2048);
    }

    #[test]
    fn graph_batch_scope_coalesces_dispatches_into_single_command_buffer() {
        let Some(dev) = Device::system_default() else {
            return;
        };
        let queue = dev.new_command_queue().expect("command queue");
        let residency = ResidencySet::new(&dev);
        let commands = Commands::new(queue, &residency).expect("commands");
        assert!(!commands.is_graph_batch_active());
        assert_eq!(commands.graph_batch_depth(), 0);
        assert_eq!(
            commands.graph_compute_per_buffer(),
            parse_graph_compute_per_buffer(
                std::env::var("METAL_GRAPH_MAX_COMPUTE_PER_BUFFER")
                    .ok()
                    .as_deref()
            )
        );

        let (disp0, comm0) = commands.totals();
        {
            let guard = commands.graph_batch_guard();
            assert!(commands.is_graph_batch_active());
            assert_eq!(commands.graph_batch_depth(), 1);

            // Nested scope must NOT commit on inner exit.
            {
                let _inner = commands.graph_batch_guard();
                assert_eq!(commands.graph_batch_depth(), 2);
                for _ in 0..100 {
                    let _enc = commands.command_encoder().expect("encoder");
                }
            }
            assert_eq!(commands.graph_batch_depth(), 1);
            assert_eq!(
                commands.totals().1,
                comm0,
                "inner nested scope must not commit command buffer early"
            );

            // Total 250 encoders (> 5x DEFAULT_METAL_COMPUTE_PER_BUFFER=50) in ONE CB.
            for _ in 0..150 {
                let _enc = commands.command_encoder().expect("encoder");
            }
            let (disp_mid, comm_mid) = commands.totals();
            assert_eq!(disp_mid - disp0, 250);
            assert_eq!(
                comm_mid, comm0,
                "graph batch scope must hold all 250 dispatches in one command buffer"
            );
            guard.finish().expect("finish graph batch");
        }

        assert!(!commands.is_graph_batch_active());
        assert_eq!(commands.graph_batch_depth(), 0);
        let (_, comm_after) = commands.totals();
        assert_eq!(
            comm_after - comm0,
            1,
            "closing outermost graph batch scope must commit exactly 1 coalesced command buffer"
        );

        // Unmatched end_graph_batch_scope saturates safely at 0.
        assert_eq!(commands.end_graph_batch_scope().expect("noop end"), 0);
        assert_eq!(commands.graph_batch_depth(), 0);

        // Normal batching (DEFAULT_METAL_COMPUTE_PER_BUFFER = 50) is restored after scope exit.
        for _ in 0..120 {
            let _enc = commands.command_encoder().expect("encoder");
        }
        let (_, comm_normal) = commands.totals();
        assert!(
            comm_normal > comm_after,
            "normal command-buffer batching must resume after graph batch scope closes"
        );
        commands.wait_until_completed().expect("drain");
    }

    #[test]
    fn retire_buffers_defers_while_in_flight_and_releases_on_completion() {
        let Some(dev) = Device::system_default() else {
            return;
        };
        let queue = dev.new_command_queue().expect("command queue");
        let residency = Arc::new(ResidencySet::new(&dev));
        let commands = Commands::new(queue, &residency).expect("commands");

        // Case 1: GPU idle -> immediate release.
        let b1 = Arc::new(
            dev.new_buffer(4096, crate::metal::MTLResourceOptions::StorageModeShared)
                .expect("buf1"),
        );
        residency.insert(&b1);
        let weak1 = Arc::downgrade(&b1);
        commands.retire_buffers(vec![b1], &residency);
        assert!(
            weak1.upgrade().is_none(),
            "idle GPU must release retired buffer immediately"
        );

        // Case 2: Active CommandsGuard held on the SAME thread (re-entrancy like MetalStorage::binary)
        // must never deadlock and must defer retirement until the CB completes.
        let b2 = Arc::new(
            dev.new_buffer(4096, crate::metal::MTLResourceOptions::StorageModeShared)
                .expect("buf2"),
        );
        residency.insert(&b2);
        let weak2 = Arc::downgrade(&b2);
        {
            let _enc = commands.command_encoder().expect("encoder");
            // Calling retire_buffers WHILE holding `_enc` (which holds `self.state`) must not deadlock!
            commands.retire_buffers(vec![b2], &residency);
            assert!(
                weak2.upgrade().is_some(),
                "retired buffer must stay alive while encoder is open"
            );
        }
        assert!(
            weak2.upgrade().is_some(),
            "retired buffer must stay alive while uncommitted GPU work is pending"
        );
        commands.wait_until_completed().expect("wait");
        assert!(
            weak2.upgrade().is_none(),
            "retired buffer must be synchronously released once wait_until_completed returns"
        );
    }

    #[test]
    fn flush_and_wait_keeps_in_flight_visible_to_concurrent_retire_buffers() {
        use std::sync::atomic::AtomicBool;
        use std::thread;

        let Some(dev) = Device::system_default() else {
            return;
        };
        let queue = dev.new_command_queue().expect("command queue");
        let residency = Arc::new(ResidencySet::new(&dev));
        let commands = Arc::new(Commands::new(queue, &residency).expect("commands"));

        // Allocate a 16 MiB target buffer for heavy blit work so the CB stays in-flight
        // while Thread A waits inside `flush_and_wait` and Thread B concurrently retires buffers.
        let big = Arc::new(
            dev.new_buffer(16 << 20, crate::metal::MTLResourceOptions::StorageModeShared)
                .expect("big buf"),
        );
        residency.insert(&big);

        for round in 0..4u8 {
            // Queue 8 x 16 MiB blit fills into one coalesced command buffer.
            {
                let _hold = commands.hold();
                for i in 0..8u8 {
                    let mut blit = commands.blit_command_encoder().expect("blit");
                    blit.fill_buffer(&big, (0, big.length()), round.wrapping_add(i));
                }
            }
            // Commit the heavy CB so it is actively running on the GPU and sitting in `in_flight`.
            commands.flush().expect("flush");
            let in_flight_cb = commands
                .state
                .lock()
                .unwrap()
                .in_flight
                .last()
                .cloned()
                .expect("committed CB must remain in state.in_flight");

            let flush_done = Arc::new(AtomicBool::new(false));
            let cmd_a = Arc::clone(&commands);
            let done_a = Arc::clone(&flush_done);
            let handle_a = thread::spawn(move || {
                cmd_a.flush_and_wait().expect("flush_and_wait");
                done_a.store(true, Ordering::Release);
            });

            // Concurrently retire buffers on Thread B while Thread A is inside `flush_and_wait`.
            // If `in_flight_cb` is still executing on GPU when `retire_buffers` runs, `b_tmp`
            // MUST NOT be prematurely dropped before `in_flight_cb` finishes.
            let mut deferred_weaks = Vec::new();
            for _ in 0..8 {
                let b_tmp = Arc::new(
                    dev.new_buffer(4096, crate::metal::MTLResourceOptions::StorageModeShared)
                        .expect("tmp"),
                );
                residency.insert(&b_tmp);
                let weak = Arc::downgrade(&b_tmp);
                let cb_still_running_before = !matches!(
                    in_flight_cb.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                );
                commands.retire_buffers(vec![b_tmp], &residency);
                let cb_still_running_after = !matches!(
                    in_flight_cb.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                );
                if cb_still_running_before && cb_still_running_after {
                    assert!(
                        weak.upgrade().is_some(),
                        "retire_buffers must NEVER drop/unmap a buffer while an in-flight CB is still executing during flush_and_wait"
                    );
                }
                deferred_weaks.push(weak);
                if flush_done.load(Ordering::Acquire) {
                    break;
                }
            }

            handle_a.join().expect("thread A panicked");
            // After all GPU work completes and a final drain, every retired buffer is released.
            commands.flush_and_wait().expect("final drain");
            for weak in deferred_weaks {
                assert!(
                    weak.upgrade().is_none(),
                    "all retired buffers must be released once flush_and_wait completes"
                );
            }
            // Verify last blit value landed cleanly without GPU page fault / error.
            let expected = round.wrapping_add(7);
            let actual = unsafe { *big.contents() };
            assert_eq!(actual, expected);
        }

        residency.remove(&big);
    }
}
