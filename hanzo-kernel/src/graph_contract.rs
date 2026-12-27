//! Compile- and plan-time native execution-graph contracts across every hardware architecture.
//!
//! Each accelerator family captures and replays steady-state decode/verify work using a distinct
//! native graph primitive:
//!
//! - [`NativeGraphKind::CudaGraph`]: NVIDIA `sm_80..sm_121a` stream-ordered
//!   `cudaStreamBeginCapture` / `cuGraphLaunch` (`CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH`).
//! - [`NativeGraphKind::HipGraph`]: AMD `gfx1151` / `gfx1201` / `gfx942` / `gfx950`
//!   `hipStreamBeginCapture` + `hipGraphInstantiate(flags=0)` + pinned const-cache & pool
//!   capture reservation.
//! - [`NativeGraphKind::MetalCommandGraph`]: Apple Silicon M1–M4 Max single-buffer coalesced
//!   `MTLCommandBuffer` + `MTLResidencySet` + stable `Var` buffers (zero mid-step encoder flushes).
//! - [`NativeGraphKind::VulkanCommandGraph`]: Vulkan 1.3 RADV/cross-GPU reusable
//!   `VkCommandBuffer` (`VkGraph`) + graph-lifetime pool reservation + device-SSBO advancing
//!   metadata.
//! - [`NativeGraphKind::CpuDirect`]: AMX / AVX-512 / NEON direct synchronous dispatch.
//!
//! [`GraphCaptureAudit`] and [`validate_graph_node`] enforce capture-safety invariants at
//! compile/plan time before any backend records a native graph: rejecting host-baked dynamic
//! scalars, blocking sync H2D/D2H transfers, unpinned scratch/metadata pointers, mid-graph
//! flushes/waits, multi-device graphs, and dispatch-budget overflows.

use crate::compiler::{HwProfile, OpKind};

/// Default per-command-buffer dispatch cap for coalesced native GPU graphs (matches
/// `METAL_GRAPH_MAX_COMPUTE_PER_BUFFER` and Vulkan `BATCH_CAP`).
pub const NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER: usize = 4096;

/// Target native execution-graph primitive for a hardware architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeGraphKind {
    /// NVIDIA `sm_80..sm_121a`: stream-ordered `cudaStreamBeginCapture` / `cuGraphLaunch`.
    CudaGraph,
    /// AMD `gfx1151` / `gfx1201` / `gfx942` / `gfx950`: `hipStreamBeginCapture` +
    /// `hipGraphInstantiate(flags=0)` + pinned const-cache.
    HipGraph,
    /// Apple Silicon M1–M4 Max: single-buffer coalesced `MTLCommandBuffer` + `MTLResidencySet` +
    /// stable `Var` buffers; zero mid-step encoder flushes.
    MetalCommandGraph,
    /// Vulkan 1.3 RADV/cross-GPU: reusable `VkCommandBuffer` (`VkGraph`) + graph-lifetime pool
    /// reservation + device-SSBO advancing metadata.
    VulkanCommandGraph,
    /// AMX / AVX-512 / NEON direct dispatch (no GPU graph capture).
    CpuDirect,
}

impl NativeGraphKind {
    /// Stable canonical tag embedded in content-addressed plan fingerprints and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaGraph => "cuda-graph",
            Self::HipGraph => "hip-graph",
            Self::MetalCommandGraph => "metal-command-graph",
            Self::VulkanCommandGraph => "vulkan-command-graph",
            Self::CpuDirect => "cpu-direct",
        }
    }

    /// True for GPU/accelerator targets that support native graph capture or coalesced command
    /// graphs.
    pub const fn supports_capture(self) -> bool {
        !matches!(self, Self::CpuDirect)
    }
}

/// Compile/plan-time contract specifying the exact capture, memory-lifetime, metadata-indirection,
/// and command-buffer coalescing requirements of a [`NativeGraphKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativeGraphContract {
    pub kind: NativeGraphKind,
    /// Advancing step metadata (`seq_k`, `context_lens`, token positions) must live in device
    /// memory / SSBOs rather than host-baked per-step scalar constants.
    pub requires_device_indirect_step_meta: bool,
    /// Blocking host-to-device (and device-to-host) synchronous copies are forbidden during
    /// capture (e.g. `HIP 906`, CUDA stream-capture error, Vulkan staged flush, Metal CB split).
    pub forbids_sync_htod_in_capture: bool,
    /// Backend does NOT auto-free capture-allocated scratch on graph launch (`hipGraphInstantiate`
    /// with `flags=0`, Vulkan `VkGraph` pool reservation, Metal `MTLResidencySet`); scratch must
    /// stay reserved/pinned for the graph or command-buffer lifetime.
    pub forbids_auto_free_on_launch: bool,
    /// Immutable DSL metadata/constant device buffers referenced during capture must remain pinned
    /// (never evicted from const caches) while any captured graph can still replay.
    pub requires_const_pinning: bool,
    /// Steady-state step dispatches coalesce into one native command buffer / graph launch with
    /// zero mid-step encoder flushes or host waits.
    pub coalesces_single_command_buffer: bool,
    /// Maximum dispatches permitted in a single coalesced command buffer / captured graph.
    pub max_dispatches_per_buffer: usize,
}

impl NativeGraphContract {
    /// Canonical contract for a [`NativeGraphKind`].
    pub const fn for_kind(kind: NativeGraphKind) -> Self {
        match kind {
            NativeGraphKind::CudaGraph => Self {
                kind,
                requires_device_indirect_step_meta: true,
                forbids_sync_htod_in_capture: true,
                forbids_auto_free_on_launch: false,
                requires_const_pinning: true,
                coalesces_single_command_buffer: true,
                max_dispatches_per_buffer: NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER,
            },
            NativeGraphKind::HipGraph => Self {
                kind,
                requires_device_indirect_step_meta: true,
                forbids_sync_htod_in_capture: true,
                forbids_auto_free_on_launch: true,
                requires_const_pinning: true,
                coalesces_single_command_buffer: true,
                max_dispatches_per_buffer: NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER,
            },
            NativeGraphKind::MetalCommandGraph => Self {
                kind,
                requires_device_indirect_step_meta: true,
                forbids_sync_htod_in_capture: true,
                forbids_auto_free_on_launch: true,
                requires_const_pinning: true,
                coalesces_single_command_buffer: true,
                max_dispatches_per_buffer: NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER,
            },
            NativeGraphKind::VulkanCommandGraph => Self {
                kind,
                requires_device_indirect_step_meta: true,
                forbids_sync_htod_in_capture: true,
                forbids_auto_free_on_launch: true,
                requires_const_pinning: true,
                coalesces_single_command_buffer: true,
                max_dispatches_per_buffer: NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER,
            },
            NativeGraphKind::CpuDirect => Self {
                kind,
                requires_device_indirect_step_meta: false,
                forbids_sync_htod_in_capture: false,
                forbids_auto_free_on_launch: false,
                requires_const_pinning: false,
                coalesces_single_command_buffer: false,
                max_dispatches_per_buffer: 1,
            },
        }
    }

    /// True if this contract supports native GPU graph capture or single-buffer coalescing.
    pub const fn supports_capture(self) -> bool {
        self.kind.supports_capture()
    }
}

impl HwProfile {
    /// Native execution-graph primitive for this hardware profile.
    pub const fn native_graph_kind(self) -> NativeGraphKind {
        match self {
            HwProfile::AppleM1Max | HwProfile::AppleM4Max => NativeGraphKind::MetalCommandGraph,
            HwProfile::NvidiaGb10 | HwProfile::NvidiaDatacenter => NativeGraphKind::CudaGraph,
            HwProfile::AmdRadeon8060S
            | HwProfile::AmdRdna35Handheld
            | HwProfile::AmdRdna2Console
            | HwProfile::AmdInstinct
            | HwProfile::AmdXdna2Npu => NativeGraphKind::HipGraph,
            HwProfile::VulkanWave32 | HwProfile::VulkanWave64 => {
                NativeGraphKind::VulkanCommandGraph
            }
            HwProfile::Arm64Neon | HwProfile::X86Avx512 => NativeGraphKind::CpuDirect,
        }
    }

    /// Compile/plan-time native graph contract for this hardware profile.
    pub const fn native_graph_contract(self) -> NativeGraphContract {
        NativeGraphContract::for_kind(self.native_graph_kind())
    }
}

/// Capture-safety behavioral descriptor for one operator/launch node audited against a
/// [`NativeGraphContract`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphNodeSpec {
    pub name: String,
    /// Node bakes a per-step dynamic scalar (`seq_k`, `pos`, dynamic token count) from host memory
    /// instead of reading device-indirect metadata (SSBO / device buffer).
    pub has_host_baked_dynamic_scalar: bool,
    /// Node executes a blocking host-to-device transfer (`hipMemcpy`, blocking `cuMemcpyHtoD`,
    /// Vulkan `staged_upload`).
    pub performs_sync_htod: bool,
    /// Node executes a blocking device-to-host readback (`hipMemcpyDtoH`, `clone_dtoh`, Vulkan
    /// `read_f32`, Metal `flush_and_wait_current`).
    pub performs_sync_dtoh: bool,
    /// Node allocates transient scratch from a shared/recyclable pool without capture pinning or
    /// stream-ordered graph isolation.
    pub uses_unpinned_scratch: bool,
    /// Node binds a cached const/metadata buffer pointer that can be evicted while the graph lives.
    pub uses_unpinned_const_meta: bool,
    /// Node explicitly triggers a mid-graph flush, queue submit, or `device_wait_idle`.
    pub triggers_mid_graph_flush: bool,
    /// Number of native GPU dispatches emitted by this node (default 1).
    pub dispatch_count: usize,
}

impl GraphNodeSpec {
    /// Construct a clean, capture-safe node descriptor (single dispatch, all hazards false).
    pub fn clean(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            has_host_baked_dynamic_scalar: false,
            performs_sync_htod: false,
            performs_sync_dtoh: false,
            uses_unpinned_scratch: false,
            uses_unpinned_const_meta: false,
            triggers_mid_graph_flush: false,
            dispatch_count: 1,
        }
    }

    pub fn with_host_baked_dynamic_scalar(mut self, yes: bool) -> Self {
        self.has_host_baked_dynamic_scalar = yes;
        self
    }

    pub fn with_sync_htod(mut self, yes: bool) -> Self {
        self.performs_sync_htod = yes;
        self
    }

    pub fn with_sync_dtoh(mut self, yes: bool) -> Self {
        self.performs_sync_dtoh = yes;
        self
    }

    pub fn with_unpinned_scratch(mut self, yes: bool) -> Self {
        self.uses_unpinned_scratch = yes;
        self
    }

    pub fn with_unpinned_const_meta(mut self, yes: bool) -> Self {
        self.uses_unpinned_const_meta = yes;
        self
    }

    pub fn with_mid_graph_flush(mut self, yes: bool) -> Self {
        self.triggers_mid_graph_flush = yes;
        self
    }

    pub fn with_dispatch_count(mut self, dispatches: usize) -> Self {
        self.dispatch_count = dispatches;
        self
    }
}

/// Specific contract violation detected during [`validate_graph_node`] or [`GraphCaptureAudit`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum GraphViolation {
    /// Attempted graph capture on a target without native graph capture ([`NativeGraphKind::CpuDirect`]).
    CaptureUnsupported { kind: NativeGraphKind, node: String },
    /// Host-baked dynamic scalar violates `requires_device_indirect_step_meta`.
    HostBakedDynamicScalar { kind: NativeGraphKind, node: String },
    /// Blocking synchronous H2D copy violates `forbids_sync_htod_in_capture`.
    BlockingSyncHtod { kind: NativeGraphKind, node: String },
    /// Blocking synchronous D2H readback violates `forbids_sync_htod_in_capture` / single-buffer coalescing.
    BlockingSyncDtoh { kind: NativeGraphKind, node: String },
    /// Unpinned / non-isolated scratch buffer violates capture memory lifetime rules.
    UnpinnedScratchInCapture { kind: NativeGraphKind, node: String },
    /// Evictable constant metadata buffer violates `requires_const_pinning`.
    UnpinnedConstMeta { kind: NativeGraphKind, node: String },
    /// Explicit mid-graph flush or `device_wait_idle` violates `coalesces_single_command_buffer`.
    MidGraphFlushOrWait { kind: NativeGraphKind, node: String },
    /// Cumulative dispatch count exceeds `max_dispatches_per_buffer`.
    DispatchBudgetExceeded {
        kind: NativeGraphKind,
        total_dispatches: usize,
        max_dispatches: usize,
    },
    /// Cross-device placement cannot be captured into a single-device native graph.
    MultiDeviceCaptureUnsupported {
        kind: NativeGraphKind,
        distinct_devices: usize,
    },
}

impl core::fmt::Display for GraphViolation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CaptureUnsupported { kind, node } => write!(
                f,
                "node `{node}` cannot be captured: {} does not support native graph capture",
                kind.as_str()
            ),
            Self::HostBakedDynamicScalar { kind, node } => write!(
                f,
                "node `{node}` violates {}: host-baked dynamic scalar forbidden (use device-indirect step metadata)",
                kind.as_str()
            ),
            Self::BlockingSyncHtod { kind, node } => write!(
                f,
                "node `{node}` violates {}: blocking sync H2D copy forbidden during capture",
                kind.as_str()
            ),
            Self::BlockingSyncDtoh { kind, node } => write!(
                f,
                "node `{node}` violates {}: blocking sync D2H readback forbidden during capture",
                kind.as_str()
            ),
            Self::UnpinnedScratchInCapture { kind, node } => write!(
                f,
                "node `{node}` violates {}: unpinned/aliasing scratch buffer forbidden during capture",
                kind.as_str()
            ),
            Self::UnpinnedConstMeta { kind, node } => write!(
                f,
                "node `{node}` violates {}: evictable const metadata pointer forbidden during capture",
                kind.as_str()
            ),
            Self::MidGraphFlushOrWait { kind, node } => write!(
                f,
                "node `{node}` violates {}: mid-graph flush or device_wait_idle breaks single command-buffer coalescing",
                kind.as_str()
            ),
            Self::DispatchBudgetExceeded {
                kind,
                total_dispatches,
                max_dispatches,
            } => write!(
                f,
                "{} dispatch budget exceeded: {total_dispatches} > max {max_dispatches} per buffer",
                kind.as_str()
            ),
            Self::MultiDeviceCaptureUnsupported {
                kind,
                distinct_devices,
            } => write!(
                f,
                "{} single-device capture cannot span {distinct_devices} devices",
                kind.as_str()
            ),
        }
    }
}

/// Validate one [`GraphNodeSpec`] against a [`NativeGraphContract`].
///
/// Rejects host-baked dynamic scalars, blocking sync H2D/D2H, unpinned scratch, unpinned const
/// metadata, mid-graph flushes, and capture on `CpuDirect`.
pub fn validate_graph_node(
    contract: &NativeGraphContract,
    node: &GraphNodeSpec,
) -> Result<(), Vec<GraphViolation>> {
    let mut violations = Vec::new();
    let kind = contract.kind;

    if !contract.supports_capture() {
        violations.push(GraphViolation::CaptureUnsupported {
            kind,
            node: node.name.clone(),
        });
        return Err(violations);
    }

    if contract.requires_device_indirect_step_meta && node.has_host_baked_dynamic_scalar {
        violations.push(GraphViolation::HostBakedDynamicScalar {
            kind,
            node: node.name.clone(),
        });
    }
    if contract.forbids_sync_htod_in_capture && node.performs_sync_htod {
        violations.push(GraphViolation::BlockingSyncHtod {
            kind,
            node: node.name.clone(),
        });
    }
    if (contract.forbids_sync_htod_in_capture || contract.coalesces_single_command_buffer)
        && node.performs_sync_dtoh
    {
        violations.push(GraphViolation::BlockingSyncDtoh {
            kind,
            node: node.name.clone(),
        });
    }
    if node.uses_unpinned_scratch {
        violations.push(GraphViolation::UnpinnedScratchInCapture {
            kind,
            node: node.name.clone(),
        });
    }
    if contract.requires_const_pinning && node.uses_unpinned_const_meta {
        violations.push(GraphViolation::UnpinnedConstMeta {
            kind,
            node: node.name.clone(),
        });
    }
    if contract.coalesces_single_command_buffer && node.triggers_mid_graph_flush {
        violations.push(GraphViolation::MidGraphFlushOrWait {
            kind,
            node: node.name.clone(),
        });
    }
    if node.dispatch_count > contract.max_dispatches_per_buffer {
        violations.push(GraphViolation::DispatchBudgetExceeded {
            kind,
            total_dispatches: node.dispatch_count,
            max_dispatches: contract.max_dispatches_per_buffer,
        });
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Whole-graph capture-safety audit attached to a [`crate::compiler::CompiledPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphCaptureAudit {
    pub contract: NativeGraphContract,
    pub checked_nodes: usize,
    pub total_dispatches: usize,
    pub violations: Vec<GraphViolation>,
}

impl GraphCaptureAudit {
    pub fn new(contract: NativeGraphContract) -> Self {
        Self {
            contract,
            checked_nodes: 0,
            total_dispatches: 0,
            violations: Vec::new(),
        }
    }

    /// True when zero capture-safety violations were recorded and the target supports capture.
    pub fn is_clean(&self) -> bool {
        self.contract.supports_capture() && self.violations.is_empty()
    }

    /// Audit and record a single node, updating cumulative dispatch count.
    pub fn record_node(&mut self, node: &GraphNodeSpec) {
        self.checked_nodes += 1;
        self.total_dispatches = self.total_dispatches.saturating_add(node.dispatch_count);
        if let Err(mut errs) = validate_graph_node(&self.contract, node) {
            self.violations.append(&mut errs);
        }
    }

    /// Record multi-device placement and check cumulative per-buffer dispatch budget.
    pub fn finalize(&mut self, distinct_devices: usize) {
        if !self.contract.supports_capture() {
            if self.checked_nodes == 0 {
                self.violations.push(GraphViolation::CaptureUnsupported {
                    kind: self.contract.kind,
                    node: "<graph>".into(),
                });
            }
            return;
        }
        if distinct_devices > 1 {
            self.violations
                .push(GraphViolation::MultiDeviceCaptureUnsupported {
                    kind: self.contract.kind,
                    distinct_devices,
                });
        }
        if self.total_dispatches > self.contract.max_dispatches_per_buffer
            && !self
                .violations
                .iter()
                .any(|v| matches!(v, GraphViolation::DispatchBudgetExceeded { .. }))
        {
            self.violations
                .push(GraphViolation::DispatchBudgetExceeded {
                    kind: self.contract.kind,
                    total_dispatches: self.total_dispatches,
                    max_dispatches: self.contract.max_dispatches_per_buffer,
                });
        }
    }

    /// Consume the audit, returning `Ok(self)` iff clean or `Err(violations)`.
    pub fn into_result(self) -> Result<Self, Vec<GraphViolation>> {
        if self.is_clean() {
            Ok(self)
        } else {
            Err(self.violations)
        }
    }
}

/// Audit a slice of [`GraphNodeSpec`] nodes against `hw.native_graph_contract()`.
pub fn audit_graph_nodes(
    hw: HwProfile,
    nodes: &[GraphNodeSpec],
    distinct_devices: usize,
) -> GraphCaptureAudit {
    let mut audit = GraphCaptureAudit::new(hw.native_graph_contract());
    for node in nodes {
        audit.record_node(node);
    }
    audit.finalize(distinct_devices);
    audit
}

/// Derive a [`GraphNodeSpec`] for one compiled IR operator step.
///
/// Native DSL ops emitted by [`crate::compiler::GraphCompiler`] use device-indirect metadata and
/// capture-safe scratch; `OpKind::StateBarrier` emits zero GPU dispatches, while multi-pass
/// split-KV attention (`split_kv > 1`) and 2-pass CSR MoE routing account for their exact dispatch
/// counts against `max_dispatches_per_buffer`.
pub fn node_spec_for_op(step_index: usize, op: &OpKind, split_kv: Option<usize>) -> GraphNodeSpec {
    let (label, dispatches) = match op {
        OpKind::StateBarrier => ("state_barrier", 0),
        OpKind::MoeRouteBin { .. } => ("moe_route_bin", 3),
        OpKind::QsaLsaAttn { .. } => {
            let extra = usize::from(split_kv.unwrap_or(1) > 1);
            ("qsa_lsa_attn", 1 + extra)
        }
        OpKind::FusedHyperReadNorm => ("fused_hyper_read_norm", 1),
        OpKind::FusedMoeGateUpSilu { .. } => ("fused_moe_gate_up_silu", 1),
        OpKind::FusedMoeDownCombine { .. } => ("fused_moe_down_combine", 1),
        OpKind::FusedPointwise { .. } => ("fused_pointwise", 1),
        OpKind::RouteExpert(_) => ("route_expert", 1),
        OpKind::HyperRead => ("hyper_read", 1),
        OpKind::RmsNorm => ("rms_norm", 1),
        OpKind::HyperWriteback => ("hyper_writeback", 1),
        OpKind::QuantLinear { .. } => ("quant_linear", 1),
        OpKind::GdnStep { .. } => ("gdn_step", 1),
        OpKind::PleLookup { .. } => ("ple_lookup", 1),
        OpKind::MoeGate { .. } => ("moe_gate", 1),
        OpKind::MoeUp { .. } => ("moe_up", 1),
        OpKind::SwiGlu => ("swiglu", 1),
        OpKind::MoeDown { .. } => ("moe_down", 1),
        OpKind::MoeWeightedCombine => ("moe_weighted_combine", 1),
        OpKind::PointwiseMap { .. } => ("pointwise_map", 1),
    };
    GraphNodeSpec::clean(format!("step{step_index}:{label}")).with_dispatch_count(dispatches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{ExecPhase, GraphCompiler, GraphIr, QuantFormat};

    const ALL_PROFILES: [HwProfile; 13] = [
        HwProfile::AppleM1Max,
        HwProfile::AppleM4Max,
        HwProfile::NvidiaGb10,
        HwProfile::NvidiaDatacenter,
        HwProfile::AmdRadeon8060S,
        HwProfile::AmdRdna35Handheld,
        HwProfile::AmdRdna2Console,
        HwProfile::AmdInstinct,
        HwProfile::AmdXdna2Npu,
        HwProfile::VulkanWave32,
        HwProfile::VulkanWave64,
        HwProfile::Arm64Neon,
        HwProfile::X86Avx512,
    ];

    #[test]
    fn every_hw_profile_maps_to_expected_native_graph_kind_and_contract() {
        for hw in ALL_PROFILES {
            let kind = hw.native_graph_kind();
            let contract = hw.native_graph_contract();
            assert_eq!(contract.kind, kind);
            assert_eq!(
                contract.supports_capture(),
                hw.caps().supports_graph_capture,
                "contract capture capability drifted from HwCaps for {hw:?}"
            );

            match hw {
                HwProfile::AppleM1Max | HwProfile::AppleM4Max => {
                    assert_eq!(kind, NativeGraphKind::MetalCommandGraph);
                    assert!(contract.coalesces_single_command_buffer);
                    assert!(contract.forbids_sync_htod_in_capture);
                    assert!(contract.forbids_auto_free_on_launch);
                    assert!(contract.requires_const_pinning);
                    assert!(contract.requires_device_indirect_step_meta);
                    assert_eq!(
                        contract.max_dispatches_per_buffer,
                        NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER
                    );
                }
                HwProfile::NvidiaGb10 | HwProfile::NvidiaDatacenter => {
                    assert_eq!(kind, NativeGraphKind::CudaGraph);
                    assert!(contract.requires_device_indirect_step_meta);
                    assert!(contract.forbids_sync_htod_in_capture);
                    assert!(!contract.forbids_auto_free_on_launch);
                    assert!(contract.requires_const_pinning);
                    assert!(contract.coalesces_single_command_buffer);
                    assert_eq!(
                        contract.max_dispatches_per_buffer,
                        NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER
                    );
                }
                HwProfile::AmdRadeon8060S
                | HwProfile::AmdRdna35Handheld
                | HwProfile::AmdRdna2Console
                | HwProfile::AmdInstinct
                | HwProfile::AmdXdna2Npu => {
                    assert_eq!(kind, NativeGraphKind::HipGraph);
                    assert!(contract.requires_device_indirect_step_meta);
                    assert!(contract.forbids_sync_htod_in_capture);
                    assert!(contract.forbids_auto_free_on_launch);
                    assert!(contract.requires_const_pinning);
                    assert!(contract.coalesces_single_command_buffer);
                    assert_eq!(
                        contract.max_dispatches_per_buffer,
                        NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER
                    );
                }
                HwProfile::VulkanWave32 | HwProfile::VulkanWave64 => {
                    assert_eq!(kind, NativeGraphKind::VulkanCommandGraph);
                    assert!(contract.requires_device_indirect_step_meta);
                    assert!(contract.forbids_sync_htod_in_capture);
                    assert!(contract.forbids_auto_free_on_launch);
                    assert!(contract.requires_const_pinning);
                    assert!(contract.coalesces_single_command_buffer);
                    assert_eq!(
                        contract.max_dispatches_per_buffer,
                        NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER
                    );
                }
                HwProfile::Arm64Neon | HwProfile::X86Avx512 => {
                    assert_eq!(kind, NativeGraphKind::CpuDirect);
                    assert!(!contract.supports_capture());
                    assert!(!contract.requires_device_indirect_step_meta);
                    assert!(!contract.forbids_sync_htod_in_capture);
                    assert!(!contract.coalesces_single_command_buffer);
                    assert_eq!(contract.max_dispatches_per_buffer, 1);
                }
            }
        }
    }

    #[test]
    fn validate_graph_node_accepts_clean_nodes_on_all_gpu_profiles_and_rejects_cpu() {
        let clean = GraphNodeSpec::clean("flash_attn_paged_dsl");
        for hw in ALL_PROFILES {
            let contract = hw.native_graph_contract();
            let res = validate_graph_node(&contract, &clean);
            if contract.supports_capture() {
                assert!(
                    res.is_ok(),
                    "clean node unexpectedly rejected on {hw:?}: {res:?}"
                );
            } else {
                let errs = res.expect_err("CpuDirect must reject graph capture");
                assert!(matches!(
                    errs.as_slice(),
                    [GraphViolation::CaptureUnsupported {
                        kind: NativeGraphKind::CpuDirect,
                        ..
                    }]
                ));
            }
        }
    }

    #[test]
    fn validate_graph_node_rejects_host_baked_scalars_sync_copies_and_unpinned_scratch() {
        for hw in ALL_PROFILES {
            let contract = hw.native_graph_contract();
            if !contract.supports_capture() {
                continue;
            }
            let kind = contract.kind;

            let host_scalar = GraphNodeSpec::clean("bad_attn").with_host_baked_dynamic_scalar(true);
            let errs = validate_graph_node(&contract, &host_scalar).unwrap_err();
            assert_eq!(
                errs,
                vec![GraphViolation::HostBakedDynamicScalar {
                    kind,
                    node: "bad_attn".into(),
                }]
            );

            let sync_htod = GraphNodeSpec::clean("bad_const_upload").with_sync_htod(true);
            let errs = validate_graph_node(&contract, &sync_htod).unwrap_err();
            assert_eq!(
                errs,
                vec![GraphViolation::BlockingSyncHtod {
                    kind,
                    node: "bad_const_upload".into(),
                }]
            );

            let sync_dtoh = GraphNodeSpec::clean("bad_readback").with_sync_dtoh(true);
            let errs = validate_graph_node(&contract, &sync_dtoh).unwrap_err();
            assert_eq!(
                errs,
                vec![GraphViolation::BlockingSyncDtoh {
                    kind,
                    node: "bad_readback".into(),
                }]
            );

            let unpinned_scratch = GraphNodeSpec::clean("bad_split_kv").with_unpinned_scratch(true);
            let errs = validate_graph_node(&contract, &unpinned_scratch).unwrap_err();
            assert_eq!(
                errs,
                vec![GraphViolation::UnpinnedScratchInCapture {
                    kind,
                    node: "bad_split_kv".into(),
                }]
            );

            let unpinned_const = GraphNodeSpec::clean("bad_meta").with_unpinned_const_meta(true);
            let errs = validate_graph_node(&contract, &unpinned_const).unwrap_err();
            assert_eq!(
                errs,
                vec![GraphViolation::UnpinnedConstMeta {
                    kind,
                    node: "bad_meta".into(),
                }]
            );

            let mid_flush = GraphNodeSpec::clean("bad_wait_idle").with_mid_graph_flush(true);
            let errs = validate_graph_node(&contract, &mid_flush).unwrap_err();
            assert_eq!(
                errs,
                vec![GraphViolation::MidGraphFlushOrWait {
                    kind,
                    node: "bad_wait_idle".into(),
                }]
            );
        }
    }

    #[test]
    fn audit_graph_nodes_enforces_dispatch_budget_and_single_device_constraint() {
        let big_nodes = vec![
            GraphNodeSpec::clean("block_a").with_dispatch_count(2500),
            GraphNodeSpec::clean("block_b").with_dispatch_count(2500),
        ];
        let audit = audit_graph_nodes(HwProfile::AppleM4Max, &big_nodes, 1);
        assert!(!audit.is_clean());
        assert_eq!(audit.total_dispatches, 5000);
        assert!(audit
            .violations
            .iter()
            .any(|v| matches!(v, GraphViolation::DispatchBudgetExceeded { .. })));

        let ok_nodes = vec![GraphNodeSpec::clean("gdn_step").with_dispatch_count(4)];
        let multi = audit_graph_nodes(HwProfile::NvidiaGb10, &ok_nodes, 2);
        assert!(!multi.is_clean());
        assert!(multi.violations.iter().any(|v| matches!(
            v,
            GraphViolation::MultiDeviceCaptureUnsupported {
                distinct_devices: 2,
                ..
            }
        )));
    }

    #[test]
    fn graph_compiler_attaches_native_graph_contract_and_audit_per_hw_profile() {
        let mut ir = GraphIr::new();
        let x = ir.add_external("x", 4096, QuantFormat::Bf16);
        let y = ir.add_temp("y", 4096, QuantFormat::Bf16);
        ir.push_op(
            OpKind::GdnStep { head_dim: 128 },
            vec![x],
            vec![y],
            vec![],
            false,
        );
        ir.mark_output(y);

        let compiler = GraphCompiler::new();
        let phase = ExecPhase::Decode {
            batch: 1,
            ctx_len: 4096,
        };
        for hw in ALL_PROFILES {
            let (plan, _) = compiler.compile(&ir, hw, phase, None).unwrap();
            assert_eq!(plan.graph_contract, hw.native_graph_contract());
            assert_eq!(plan.graph_audit.contract, hw.native_graph_contract());
            assert_eq!(plan.graph_capture_safe, hw.caps().supports_graph_capture);
            assert_eq!(
                plan.graph_audit.is_clean(),
                hw.caps().supports_graph_capture
            );
        }
    }
}
