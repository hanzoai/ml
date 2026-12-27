//! Integrated Hanzo Graph Compiler: unifies model-architecture IR, operator fusion, quantization
//! propagation, alias & buffer liveness planning, transactional hybrid-state effect verification,
//! hardware-profile cost modeling, placement (`crate::place`), and content-addressed plan caching.
//!
//! One canonical numerical algorithm, many hardware-specialized schedules:
//!
//! ```text
//!   Model IR (Qwen4 / Zen 7 / MoDE / Hybrid)
//!     -> GraphCompiler::compile(&ir, hw_profile, exec_phase, placement)
//!        1. State-effect & speculative rollback verifier (fail-closed)
//!        2. Pattern & pointwise fusion pass (hyper-conn, gate+up+SwiGLU, down+combine)
//!        3. Quantization-preserving schedule selection via HwProfile cost model
//!        4. Alias analysis + linear-scan BufferLivenessPlanner (zero steady-state decode allocs)
//!        5. Content-addressed PlanCache keyed by (ir_hash, hw_profile, phase, placement, rev)
//! ```

use crate::graph_contract::node_spec_for_op;
pub use crate::graph_contract::{
    GraphCaptureAudit, GraphNodeSpec, GraphViolation, NativeGraphContract, NativeGraphKind,
};
use crate::place::{Device, Expert, Place};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;

// =================================================================================================
// 1. Hardware Profiles & Cost Model (never conflating M1/M4/GB10/8060S/Instinct/Vulkan)
// =================================================================================================

/// Target accelerator profile with explicit microarchitectural capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HwProfile {
    AppleM1Max,
    AppleM4Max,
    NvidiaGb10,
    NvidiaDatacenter,
    AmdRadeon8060S,
    AmdRdna35Handheld,
    AmdRdna2Console,
    AmdInstinct,
    AmdXdna2Npu,
    VulkanWave32,
    VulkanWave64,
    Arm64Neon,
    X86Avx512,
}

/// Static microarchitectural capabilities for a [`HwProfile`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwCaps {
    pub name: &'static str,
    pub subgroup_size: u32,
    pub shared_mem_bytes: usize,
    pub bandwidth_gb_s: f32,
    pub peak_bf16_tflops: f32,
    pub unified_memory: bool,
    pub supports_fp4: bool,
    pub supports_fp8: bool,
    pub supports_int_dot8: bool,
    pub supports_wmma: bool,
    pub supports_graph_capture: bool,
    pub max_splits_kv: usize,
}

/// Execution phase driving dynamic shape specialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecPhase {
    Decode {
        batch: usize,
        ctx_len: usize,
    },
    Prefill {
        tokens: usize,
        ctx_len: usize,
    },
    SpecVerify {
        batch: usize,
        draft_len: usize,
        ctx_len: usize,
    },
}

impl ExecPhase {
    pub fn active_tokens(self) -> usize {
        match self {
            ExecPhase::Decode { batch, .. } => batch,
            ExecPhase::Prefill { tokens, .. } => tokens,
            ExecPhase::SpecVerify {
                batch, draft_len, ..
            } => batch * draft_len,
        }
    }

    pub fn ctx_len(self) -> usize {
        match self {
            ExecPhase::Decode { ctx_len, .. }
            | ExecPhase::Prefill { ctx_len, .. }
            | ExecPhase::SpecVerify { ctx_len, .. } => ctx_len,
        }
    }

    pub fn is_speculative(self) -> bool {
        matches!(self, ExecPhase::SpecVerify { .. })
    }
}

/// Quantized weight/activation format propagated without premature FP16 expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    Fp32,
    Fp16,
    Bf16,
    Fp8E4M3,
    MxFp4,
    Afq { bits: u8, group_size: u16 },
    Pq2_0,
    Ptq1_0,
    Q4K,
    Q6K,
}

impl QuantFormat {
    /// Average bits per stored element (for memory footprint and roofline estimation).
    pub fn bits_per_elem(self) -> f32 {
        match self {
            QuantFormat::Fp32 => 32.0,
            QuantFormat::Fp16 | QuantFormat::Bf16 => 16.0,
            QuantFormat::Fp8E4M3 => 8.0,
            QuantFormat::Q6K => 6.5625,
            QuantFormat::Q4K => 4.5,
            QuantFormat::MxFp4 => 4.25,
            QuantFormat::Afq { bits, group_size } => {
                bits as f32 + (32.0 / (group_size.max(1) as f32))
            }
            QuantFormat::Pq2_0 => 2.125,
            QuantFormat::Ptq1_0 => 1.75,
        }
    }

    /// Bytes required to store `elems` elements in this format (rounded up to 4-byte alignment).
    pub fn bytes_for(self, elems: usize) -> usize {
        let bits = (elems as f64) * (self.bits_per_elem() as f64);
        let bytes = (bits / 8.0).ceil() as usize;
        bytes.div_ceil(4) * 4
    }
}

/// Hardware-specialized MoE execution schedule chosen by [`HwProfile::select_moe_schedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeSchedule {
    /// Fused decode / small-speculative pass: `gate_up_silu` + `down_weighted` (+ shared residual).
    FusedDecodeWeighted,
    /// Persistent CSR-grouped prefill (`BM=4` weight reuse across expert bins) + weighted combine.
    CsrGroupedPrefill { bm: usize },
    /// Distributed expert-parallel grouped dispatch across multiple devices.
    DistributedExpertParallel { bm: usize },
}

impl HwProfile {
    pub const fn caps(self) -> HwCaps {
        match self {
            HwProfile::AppleM1Max => HwCaps {
                name: "apple-m1-max",
                subgroup_size: 32,
                shared_mem_bytes: 32 * 1024,
                bandwidth_gb_s: 400.0,
                peak_bf16_tflops: 10.4,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: false,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 32,
            },
            HwProfile::AppleM4Max => HwCaps {
                name: "apple-m4-max",
                subgroup_size: 32,
                shared_mem_bytes: 32 * 1024,
                bandwidth_gb_s: 546.0,
                peak_bf16_tflops: 36.0,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: false,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 64,
            },
            HwProfile::NvidiaGb10 => HwCaps {
                name: "nvidia-gb10-sm121",
                subgroup_size: 32,
                shared_mem_bytes: 100 * 1024,
                bandwidth_gb_s: 273.0,
                peak_bf16_tflops: 250.0,
                unified_memory: true,
                supports_fp4: true,
                supports_fp8: true,
                supports_int_dot8: true,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 64,
            },
            HwProfile::NvidiaDatacenter => HwCaps {
                name: "nvidia-datacenter",
                subgroup_size: 32,
                shared_mem_bytes: 228 * 1024,
                bandwidth_gb_s: 3350.0,
                peak_bf16_tflops: 1000.0,
                unified_memory: false,
                supports_fp4: true,
                supports_fp8: true,
                supports_int_dot8: true,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 128,
            },
            HwProfile::AmdRadeon8060S => HwCaps {
                name: "amd-radeon-8060s-gfx1151",
                subgroup_size: 32,
                shared_mem_bytes: 64 * 1024,
                bandwidth_gb_s: 256.0,
                peak_bf16_tflops: 59.0,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: true,
                supports_int_dot8: true,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 64,
            },
            HwProfile::AmdRdna35Handheld => HwCaps {
                name: "amd-rdna35-handheld-gfx1150",
                subgroup_size: 32,
                shared_mem_bytes: 64 * 1024,
                bandwidth_gb_s: 128.0,
                peak_bf16_tflops: 11.9,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: true,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 32,
            },
            HwProfile::AmdRdna2Console => HwCaps {
                name: "amd-rdna2-console-gfx1013",
                subgroup_size: 64,
                shared_mem_bytes: 64 * 1024,
                bandwidth_gb_s: 437.0,
                peak_bf16_tflops: 10.3,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: false,
                supports_wmma: false,
                supports_graph_capture: true,
                max_splits_kv: 32,
            },
            HwProfile::AmdInstinct => HwCaps {
                name: "amd-instinct-mi300",
                subgroup_size: 64,
                shared_mem_bytes: 64 * 1024,
                bandwidth_gb_s: 5300.0,
                peak_bf16_tflops: 1300.0,
                unified_memory: false,
                supports_fp4: true,
                supports_fp8: true,
                supports_int_dot8: true,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 128,
            },
            HwProfile::AmdXdna2Npu => HwCaps {
                name: "amd-xdna2-npu",
                subgroup_size: 1,
                shared_mem_bytes: 64 * 1024,
                bandwidth_gb_s: 256.0,
                peak_bf16_tflops: 50.0,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: true,
                supports_int_dot8: true,
                supports_wmma: true,
                supports_graph_capture: true,
                max_splits_kv: 8,
            },
            HwProfile::VulkanWave32 => HwCaps {
                name: "vulkan-wave32",
                subgroup_size: 32,
                shared_mem_bytes: 32 * 1024,
                bandwidth_gb_s: 256.0,
                peak_bf16_tflops: 40.0,
                unified_memory: false,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: true,
                supports_wmma: false,
                supports_graph_capture: true,
                max_splits_kv: 32,
            },
            HwProfile::VulkanWave64 => HwCaps {
                name: "vulkan-wave64",
                subgroup_size: 64,
                shared_mem_bytes: 32 * 1024,
                bandwidth_gb_s: 256.0,
                peak_bf16_tflops: 40.0,
                unified_memory: false,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: false,
                supports_wmma: false,
                supports_graph_capture: true,
                max_splits_kv: 32,
            },
            HwProfile::Arm64Neon => HwCaps {
                name: "cpu-arm64-neon",
                subgroup_size: 1,
                shared_mem_bytes: 0,
                bandwidth_gb_s: 120.0,
                peak_bf16_tflops: 2.0,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: true,
                supports_wmma: false,
                supports_graph_capture: false,
                max_splits_kv: 8,
            },
            HwProfile::X86Avx512 => HwCaps {
                name: "cpu-x86-avx512",
                subgroup_size: 1,
                shared_mem_bytes: 0,
                bandwidth_gb_s: 100.0,
                peak_bf16_tflops: 4.0,
                unified_memory: true,
                supports_fp4: false,
                supports_fp8: false,
                supports_int_dot8: true,
                supports_wmma: false,
                supports_graph_capture: false,
                max_splits_kv: 8,
            },
        }
    }

    /// Hardware-aware Split-KV split count selection based on hardware caps, head_dim, ctx_len,
    /// GQA ratio, and batch size (never a universal 128-split policy).
    pub fn select_split_kv(
        self,
        head_dim: usize,
        ctx_len: usize,
        gqa_ratio: usize,
        batch: usize,
    ) -> usize {
        let caps = self.caps();
        if ctx_len < 1024 || batch >= 16 {
            return 1;
        }
        // Target ~512 KV tokens per split at d=128, scaled for d=256 and high GQA locality.
        let tokens_per_split = match head_dim {
            0..=64 => 512,
            65..=128 => 512,
            _ => 256,
        };
        let raw = ctx_len / tokens_per_split;
        // High batch reduces need for KV splitting; high GQA ratio benefits from moderate splits.
        let batch_adj = raw / batch.max(1);
        let gqa_cap = if gqa_ratio >= 8 {
            caps.max_splits_kv
        } else {
            (caps.max_splits_kv / 2).max(4)
        };
        let clamped = batch_adj.clamp(1, gqa_cap);
        // Round down to nearest power of 2 for clean reduction trees.
        clamped.next_power_of_two().min(gqa_cap)
    }

    /// Hardware- and phase-aware MoE execution schedule selection.
    pub fn select_moe_schedule(
        self,
        phase: ExecPhase,
        num_experts: usize,
        distinct_devices: usize,
    ) -> MoeSchedule {
        let tokens = phase.active_tokens();
        if distinct_devices > 1 {
            return MoeSchedule::DistributedExpertParallel {
                bm: if tokens >= 32 { 8 } else { 4 },
            };
        }
        // Decode and small speculative verification batches keep fused down+weighted-reduce.
        let decode_crossover = match self {
            HwProfile::AppleM1Max | HwProfile::AppleM4Max => 12,
            HwProfile::NvidiaGb10 | HwProfile::AmdRadeon8060S => 16,
            HwProfile::NvidiaDatacenter | HwProfile::AmdInstinct => 16,
            HwProfile::AmdRdna35Handheld | HwProfile::AmdRdna2Console => 12,
            HwProfile::VulkanWave32 | HwProfile::VulkanWave64 => 12,
            HwProfile::AmdXdna2Npu | HwProfile::Arm64Neon | HwProfile::X86Avx512 => 8,
        };
        if tokens <= decode_crossover || num_experts == 1 {
            MoeSchedule::FusedDecodeWeighted
        } else {
            let bm = match self {
                HwProfile::NvidiaDatacenter | HwProfile::AmdInstinct if tokens >= 64 => 8,
                _ => 4,
            };
            MoeSchedule::CsrGroupedPrefill { bm }
        }
    }

    /// Format-aware MoE schedule selection.
    ///
    /// Packed `PQ2_0` expert banks on Vulkan / RDNA UMA targets switch to CSR-grouped
    /// execution as soon as `tokens > 1` so expert weights are streamed once per active
    /// expert across the batch instead of repeated per token.
    pub fn select_moe_schedule_for_format(
        self,
        phase: ExecPhase,
        format: QuantFormat,
        num_experts: usize,
        distinct_devices: usize,
    ) -> MoeSchedule {
        let tokens = phase.active_tokens();
        if distinct_devices == 1
            && num_experts > 1
            && tokens > 1
            && format == QuantFormat::Pq2_0
            && matches!(
                self,
                HwProfile::AmdRadeon8060S
                    | HwProfile::AmdRdna35Handheld
                    | HwProfile::AmdRdna2Console
                    | HwProfile::VulkanWave32
                    | HwProfile::VulkanWave64
            )
        {
            return MoeSchedule::CsrGroupedPrefill { bm: 4 };
        }
        self.select_moe_schedule(phase, num_experts, distinct_devices)
    }
}

// =================================================================================================
// 2. Transactional Hybrid State Effects
// =================================================================================================

/// Persistent hybrid-model state domains tracked explicitly by the compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StateKind {
    KvPages,
    GdnRecurrent,
    GdnConv,
    QsaLsaIndex,
    PleHistory,
    MemoryOverlayRev,
    SamplingRng,
    HyperStreams,
}

/// Explicit state-effect annotation on every IR operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateEffect {
    Read(StateKind),
    Write(StateKind),
    Checkpoint(StateKind),
    Rollback(StateKind),
}

// =================================================================================================
// 3. Model-Architecture IR & Graph Construction
// =================================================================================================

/// Compiler package version embedded into every compiled plan digest.
pub const COMPILER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Kernel ABI & tensor-layout version embedded into every compiled plan digest.
/// Bump whenever canonical DSL kernel argument layouts, `info_st` metadata, or scratch alignment change.
pub const KERNEL_ABI_VERSION: u32 = 2;

/// Content-addressed 256-bit SHA-256 digest identifying a [`CompiledPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlanFingerprint(pub [u8; 32]);

impl PlanFingerprint {
    /// Lowercase 64-character hexadecimal SHA-256 digest.
    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            use core::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

impl core::fmt::Display for PlanFingerprint {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Identifier for a tensor value in [`GraphIr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub usize);

/// Metadata for a tensor value in [`GraphIr`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueDesc {
    pub id: ValueId,
    pub name: String,
    /// Exact tensor dimensions (e.g. `[batch, seq, hidden]`); product equals `elems`.
    pub shape: Vec<usize>,
    pub elems: usize,
    pub format: QuantFormat,
    /// `true` for external inputs/weights or final graph outputs (never placed in scratch pool).
    pub external: bool,
}

impl ValueDesc {
    pub fn size_bytes(&self) -> usize {
        self.format.bytes_for(self.elems)
    }
}

/// High-level operators covering Qwen4, Zen 7, MoDE, and hybrid sparse-recurrent architectures.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    /// Four-stream hyper-connection read (`hyper_mean` / `hyper_combine`).
    HyperRead,
    /// RMSNorm over hidden dim.
    RmsNorm,
    /// Fused `HyperRead + RmsNorm` emitted by compiler fusion pass.
    FusedHyperReadNorm,
    /// Hyper-connection residual writeback (`hyper_split_silu_inj` / `hyper_combine_gated`).
    HyperWriteback,
    /// Quantized dense linear projection preserving packed weight format.
    QuantLinear { weight_fmt: QuantFormat },
    /// Gated DeltaNet recurrent + Conv1D + gated scan step.
    GdnStep { head_dim: usize },
    /// Qwen Sparse Attention / Hanzo LSA sparse index + Top-K + selected KV attention.
    QsaLsaAttn { head_dim: usize, gqa_ratio: usize },
    /// PLE N-gram device hash + quantized FP8 gather + EngramEdit/MoDE MVCC overlay.
    PleLookup { overlay_rev: u32 },
    /// MoE router + GPU CSR expert binning.
    MoeRouteBin { num_experts: usize, topk: usize },
    /// Separate MoE gate projection (fusable with `MoeUp` + `SwiGlu`).
    MoeGate {
        weight_fmt: QuantFormat,
        num_experts: usize,
    },
    /// Separate MoE up projection (fusable with `MoeGate` + `SwiGlu`).
    MoeUp {
        weight_fmt: QuantFormat,
        num_experts: usize,
    },
    /// Elementwise gated activation `silu(gate) * up`.
    SwiGlu,
    /// Fused persistent MoE `silu(gate(x, e)) * up(x, e)` emitted by fusion pass.
    FusedMoeGateUpSilu {
        weight_fmt: QuantFormat,
        num_experts: usize,
    },
    /// MoE down projection (fusable with `MoeWeightedCombine` on decode/verify).
    MoeDown {
        weight_fmt: QuantFormat,
        num_experts: usize,
    },
    /// Router-weighted expert combine (+ optional shared-expert residual).
    MoeWeightedCombine,
    /// Fused MoE down + router weighted reduce (+ optional shared residual) emitted by fusion pass.
    FusedMoeDownCombine {
        weight_fmt: QuantFormat,
        num_experts: usize,
    },
    /// Generic elementwise pointwise op (fusable with adjacent `PointwiseMap` ops).
    PointwiseMap { tag: String },
    /// Fused chain of pointwise ops emitted by fusion pass.
    FusedPointwise { ops: Vec<String> },
    /// Cross-device expert route fence addressed via placement map `π`.
    RouteExpert(Expert),
    /// Explicit state checkpoint / rollback barrier for speculative execution.
    StateBarrier,
}

/// One node in [`GraphIr`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OpNode {
    pub op: OpKind,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub effects: Vec<StateEffect>,
    /// Whether this op may safely overwrite `inputs[0]` in-place if `inputs[0]` dies here.
    pub allow_inplace: bool,
}

/// Complete model-layer or execution-region graph IR.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphIr {
    pub values: Vec<ValueDesc>,
    pub nodes: Vec<OpNode>,
    pub graph_outputs: Vec<ValueId>,
    pub overlay_rev: u32,
    /// Driver / runtime capability descriptor (e.g. `"cuda-13.4-sm121"`, `"metal-3.2"`,
    /// `"rocm-7.1-gfx1151"`, `"vulkan-1.3-w64"`) incorporated into plan-cache identity.
    pub driver_caps_tag: String,
}

impl GraphIr {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a backend/driver capability tag so driver or ISA changes invalidate cached plans.
    pub fn with_driver_caps(mut self, tag: impl Into<String>) -> Self {
        self.driver_caps_tag = tag.into();
        self
    }

    pub fn add_external(
        &mut self,
        name: impl Into<String>,
        elems: usize,
        format: QuantFormat,
    ) -> ValueId {
        self.add_external_shaped(name, vec![elems], format)
    }

    pub fn add_external_shaped(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        format: QuantFormat,
    ) -> ValueId {
        let elems = shape.iter().copied().product::<usize>();
        let id = ValueId(self.values.len());
        self.values.push(ValueDesc {
            id,
            name: name.into(),
            shape,
            elems,
            format,
            external: true,
        });
        id
    }

    pub fn add_temp(
        &mut self,
        name: impl Into<String>,
        elems: usize,
        format: QuantFormat,
    ) -> ValueId {
        self.add_temp_shaped(name, vec![elems], format)
    }

    pub fn add_temp_shaped(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        format: QuantFormat,
    ) -> ValueId {
        let elems = shape.iter().copied().product::<usize>();
        let id = ValueId(self.values.len());
        self.values.push(ValueDesc {
            id,
            name: name.into(),
            shape,
            elems,
            format,
            external: false,
        });
        id
    }

    pub fn push_op(
        &mut self,
        op: OpKind,
        inputs: Vec<ValueId>,
        outputs: Vec<ValueId>,
        effects: Vec<StateEffect>,
        allow_inplace: bool,
    ) {
        self.nodes.push(OpNode {
            op,
            inputs,
            outputs,
            effects,
            allow_inplace,
        });
    }

    pub fn mark_output(&mut self, id: ValueId) {
        self.values[id.0].external = true;
        if !self.graph_outputs.contains(&id) {
            self.graph_outputs.push(id);
        }
    }
}

// =================================================================================================
// 4. Buffer Liveness Planner & Alias Analysis
// =================================================================================================

/// One reusable scratch buffer slot in the compiled memory plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchSlot {
    pub slot_id: usize,
    pub byte_offset: usize,
    pub size_bytes: usize,
}

/// Assignment of every intermediate tensor to either a scratch slot or an in-place alias.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub slots: Vec<ScratchSlot>,
    pub value_to_slot: BTreeMap<ValueId, usize>,
    pub inplace_aliases: BTreeMap<ValueId, ValueId>,
    /// Total bytes if every non-external intermediate in the unfused IR were eagerly allocated.
    pub naive_intermediate_bytes: usize,
    /// Total bytes if every surviving post-fusion intermediate were eagerly allocated.
    pub post_fusion_intermediate_bytes: usize,
    /// Final aligned scratch arena bytes after fusion, alias analysis, and liveness coloring.
    pub planned_scratch_bytes: usize,
}

impl MemoryPlan {
    /// Fractional memory savings `(1 - planned / naive)` in `[0.0, 1.0]` vs unfused eager IR.
    pub fn reduction_ratio(&self) -> f64 {
        if self.naive_intermediate_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.planned_scratch_bytes as f64 / self.naive_intermediate_bytes as f64)
    }

    /// Fractional scratch reduction from liveness/alias reuse alone (post-fusion).
    pub fn liveness_reuse_ratio(&self) -> f64 {
        if self.post_fusion_intermediate_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.planned_scratch_bytes as f64 / self.post_fusion_intermediate_bytes as f64)
    }
}

fn align256(n: usize) -> usize {
    n.div_ceil(256) * 256
}

fn plan_buffer_liveness(
    values: &[ValueDesc],
    unfused_nodes: &[OpNode],
    nodes: &[OpNode],
) -> MemoryPlan {
    // Naive sum of all produced non-external intermediate tensors before fusion.
    let mut unfused_defs: HashSet<ValueId> = HashSet::new();
    for node in unfused_nodes {
        for &out in &node.outputs {
            if !values[out.0].external {
                unfused_defs.insert(out);
            }
        }
    }
    let naive_bytes: usize = unfused_defs
        .iter()
        .map(|vid| align256(values[vid.0].size_bytes()))
        .sum();

    // Compute [def_step, last_use_step] and consumer count for every surviving post-fusion value.
    let mut def_step: HashMap<ValueId, usize> = HashMap::new();
    let mut last_use: HashMap<ValueId, usize> = HashMap::new();
    let mut use_count: HashMap<ValueId, usize> = HashMap::new();

    for (step, node) in nodes.iter().enumerate() {
        for &inp in &node.inputs {
            *last_use.entry(inp).or_insert(step) = step;
            *use_count.entry(inp).or_insert(0) += 1;
        }
        for &out in &node.outputs {
            def_step.entry(out).or_insert(step);
            last_use.entry(out).or_insert(step);
        }
    }

    // Naive sum of surviving post-fusion non-external intermediate tensors.
    let mut post_fusion_bytes = 0usize;
    let mut live_vals: Vec<(ValueId, usize, usize, usize)> = Vec::new();
    for (&vid, &d) in &def_step {
        let desc = &values[vid.0];
        if desc.external {
            continue;
        }
        let sz = align256(desc.size_bytes());
        post_fusion_bytes += sz;
        let u = *last_use.get(&vid).unwrap_or(&d);
        live_vals.push((vid, d, u, sz));
    }

    // Safe alias analysis: if node allows in-place, inputs[0] is non-external, dies at this exact
    // step, has the same byte size, and is not already aliased to another still-live output, alias!
    let mut inplace_aliases: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut alias_root: HashMap<ValueId, ValueId> = HashMap::new();
    let mut extended_last_use = last_use.clone();

    for (step, node) in nodes.iter().enumerate() {
        if !node.allow_inplace || node.inputs.is_empty() || node.outputs.is_empty() {
            continue;
        }
        let src = node.inputs[0];
        let dst = node.outputs[0];
        if values[src.0].external || values[dst.0].external {
            continue;
        }
        if align256(values[src.0].size_bytes()) != align256(values[dst.0].size_bytes()) {
            continue;
        }
        let src_last = *extended_last_use.get(&src).unwrap_or(&0);
        let src_reads_in_node = node.inputs.iter().filter(|&&v| v == src).count();
        if src_last == step && src_reads_in_node == 1 {
            let root = *alias_root.get(&src).unwrap_or(&src);
            inplace_aliases.insert(dst, root);
            alias_root.insert(dst, root);
            let dst_last = *extended_last_use.get(&dst).unwrap_or(&step);
            let cur_root_last = *extended_last_use.get(&root).unwrap_or(&step);
            extended_last_use.insert(root, cur_root_last.max(dst_last));
        }
    }

    // Linear-scan interval graph coloring for non-aliased intermediates.
    let mut intervals: Vec<(ValueId, usize, usize, usize)> = live_vals
        .into_iter()
        .filter(|(vid, _, _, _)| !inplace_aliases.contains_key(vid))
        .map(|(vid, d, _, sz)| {
            let u = *extended_last_use.get(&vid).unwrap_or(&d);
            (vid, d, u, sz)
        })
        .collect();
    intervals.sort_by_key(|&(vid, d, u, _)| (d, u, vid.0));

    // Each active slot tracks `(slot_id, current_size, free_after_step)`.
    let mut slot_sizes: Vec<usize> = Vec::new();
    let mut slot_free_at: Vec<usize> = Vec::new();
    let mut value_to_slot: BTreeMap<ValueId, usize> = BTreeMap::new();

    for (vid, d, u, sz) in intervals {
        // Pick the best-fitting reusable slot whose previous occupant died strictly before `d`
        // (or at `d` when the producer reads it — safe because we only reuse after `free_at < d`).
        let mut best: Option<(usize, usize)> = None;
        for (sid, (&s_sz, &free_at)) in slot_sizes.iter().zip(&slot_free_at).enumerate() {
            if free_at < d {
                let waste = s_sz.abs_diff(sz);
                if best.is_none() || waste < best.unwrap().1 {
                    best = Some((sid, waste));
                }
            }
        }
        let sid = match best {
            Some((sid, _)) => {
                if sz > slot_sizes[sid] {
                    slot_sizes[sid] = sz;
                }
                slot_free_at[sid] = u;
                sid
            }
            None => {
                let sid = slot_sizes.len();
                slot_sizes.push(sz);
                slot_free_at.push(u);
                sid
            }
        };
        value_to_slot.insert(vid, sid);
    }

    // Propagate root slot assignment to in-place aliased values.
    for (&dst, &root) in &inplace_aliases {
        if let Some(&sid) = value_to_slot.get(&root) {
            value_to_slot.insert(dst, sid);
        }
    }

    let mut offset = 0usize;
    let mut slots = Vec::with_capacity(slot_sizes.len());
    for (slot_id, size_bytes) in slot_sizes.into_iter().enumerate() {
        slots.push(ScratchSlot {
            slot_id,
            byte_offset: offset,
            size_bytes,
        });
        offset += align256(size_bytes);
    }

    MemoryPlan {
        slots,
        value_to_slot,
        inplace_aliases,
        naive_intermediate_bytes: naive_bytes,
        post_fusion_intermediate_bytes: post_fusion_bytes,
        planned_scratch_bytes: offset,
    }
}

// =================================================================================================
// 5. Fusion Pass, State-Effect Verification, Compilation & Content-Addressed Plan Cache
// =================================================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// Speculative verification graph mutates hybrid state without an active checkpoint.
    UncheckpointedSpeculativeMutation(StateKind),
    /// Expert in `RouteExpert` is unplaced in `Place`.
    UnplacedExpert(Expert),
}

impl core::fmt::Display for CompileError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            CompileError::UncheckpointedSpeculativeMutation(k) => {
                write!(
                    f,
                    "speculative execution mutates hybrid state {k:?} without checkpoint"
                )
            }
            CompileError::UnplacedExpert(e) => write!(f, "expert {e:?} is unplaced in π"),
        }
    }
}

impl std::error::Error for CompileError {}

/// One scheduled kernel launch in a [`CompiledPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledStep {
    pub op: OpKind,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub device: Device,
    pub split_kv: Option<usize>,
    pub moe_schedule: Option<MoeSchedule>,
}

/// Compiled, immutable, content-addressed execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledPlan {
    pub fingerprint: PlanFingerprint,
    pub compiler_version: &'static str,
    pub kernel_abi_version: u32,
    pub driver_caps_tag: String,
    pub hw: HwProfile,
    pub phase: ExecPhase,
    pub overlay_rev: u32,
    pub original_op_count: usize,
    pub fused_op_count: usize,
    pub steps: Vec<ScheduledStep>,
    pub memory: MemoryPlan,
    pub graph_contract: NativeGraphContract,
    pub graph_audit: GraphCaptureAudit,
    pub graph_capture_safe: bool,
}

fn verify_state_effects(nodes: &[OpNode], phase: ExecPhase) -> Result<(), CompileError> {
    if !phase.is_speculative() {
        return Ok(());
    }
    let mut checkpointed: HashSet<StateKind> = HashSet::new();
    for node in nodes {
        for &eff in &node.effects {
            match eff {
                StateEffect::Checkpoint(k) => {
                    checkpointed.insert(k);
                }
                StateEffect::Write(k) => {
                    if !checkpointed.contains(&k) {
                        return Err(CompileError::UncheckpointedSpeculativeMutation(k));
                    }
                }
                StateEffect::Read(_) | StateEffect::Rollback(_) => {}
            }
        }
    }
    Ok(())
}

fn fuse_graph(nodes: &[OpNode], values: &[ValueDesc], moe_sched: MoeSchedule) -> Vec<OpNode> {
    // Count total uses of every ValueId so we never fuse away a value with external fan-out.
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    for node in nodes {
        for &inp in &node.inputs {
            *uses.entry(inp).or_insert(0) += 1;
        }
    }

    let mut out: Vec<OpNode> = Vec::with_capacity(nodes.len());
    let mut i = 0usize;
    while i < nodes.len() {
        // Pattern 1: HyperRead -> RmsNorm => FusedHyperReadNorm
        if i + 1 < nodes.len()
            && matches!(nodes[i].op, OpKind::HyperRead)
            && matches!(nodes[i + 1].op, OpKind::RmsNorm)
            && nodes[i].outputs.len() == 1
            && !values[nodes[i].outputs[0].0].external
            && uses.get(&nodes[i].outputs[0]).copied().unwrap_or(0) == 1
            && nodes[i + 1].inputs.first() == Some(&nodes[i].outputs[0])
        {
            let mut inputs = nodes[i].inputs.clone();
            inputs.extend_from_slice(&nodes[i + 1].inputs[1..]);
            let mut effects = nodes[i].effects.clone();
            effects.extend_from_slice(&nodes[i + 1].effects);
            out.push(OpNode {
                op: OpKind::FusedHyperReadNorm,
                inputs,
                outputs: nodes[i + 1].outputs.clone(),
                effects,
                allow_inplace: false,
            });
            i += 2;
            continue;
        }

        // Pattern 2: MoeGate + MoeUp + SwiGlu => FusedMoeGateUpSilu
        if i + 2 < nodes.len() {
            if let (
                OpKind::MoeGate {
                    weight_fmt: gf,
                    num_experts: ge,
                },
                OpKind::MoeUp {
                    weight_fmt: uf,
                    num_experts: ue,
                },
                OpKind::SwiGlu,
            ) = (&nodes[i].op, &nodes[i + 1].op, &nodes[i + 2].op)
            {
                if gf == uf
                    && ge == ue
                    && nodes[i].outputs.len() == 1
                    && nodes[i + 1].outputs.len() == 1
                    && !values[nodes[i].outputs[0].0].external
                    && !values[nodes[i + 1].outputs[0].0].external
                    && uses.get(&nodes[i].outputs[0]).copied().unwrap_or(0) == 1
                    && uses.get(&nodes[i + 1].outputs[0]).copied().unwrap_or(0) == 1
                    && nodes[i + 2].inputs == [nodes[i].outputs[0], nodes[i + 1].outputs[0]]
                {
                    let mut inputs = nodes[i].inputs.clone();
                    for &inp in &nodes[i + 1].inputs {
                        if !inputs.contains(&inp) {
                            inputs.push(inp);
                        }
                    }
                    let mut effects = nodes[i].effects.clone();
                    effects.extend_from_slice(&nodes[i + 1].effects);
                    effects.extend_from_slice(&nodes[i + 2].effects);
                    out.push(OpNode {
                        op: OpKind::FusedMoeGateUpSilu {
                            weight_fmt: *gf,
                            num_experts: *ge,
                        },
                        inputs,
                        outputs: nodes[i + 2].outputs.clone(),
                        effects,
                        allow_inplace: false,
                    });
                    i += 3;
                    continue;
                }
            }
        }

        // Pattern 3 (decode / small speculative batch): MoeDown + MoeWeightedCombine => FusedMoeDownCombine
        if i + 1 < nodes.len() && matches!(moe_sched, MoeSchedule::FusedDecodeWeighted) {
            if let (
                OpKind::MoeDown {
                    weight_fmt,
                    num_experts,
                },
                OpKind::MoeWeightedCombine,
            ) = (&nodes[i].op, &nodes[i + 1].op)
            {
                if nodes[i].outputs.len() == 1
                    && !values[nodes[i].outputs[0].0].external
                    && uses.get(&nodes[i].outputs[0]).copied().unwrap_or(0) == 1
                    && nodes[i + 1].inputs.first() == Some(&nodes[i].outputs[0])
                {
                    let mut inputs = nodes[i].inputs.clone();
                    inputs.extend_from_slice(&nodes[i + 1].inputs[1..]);
                    let mut effects = nodes[i].effects.clone();
                    effects.extend_from_slice(&nodes[i + 1].effects);
                    out.push(OpNode {
                        op: OpKind::FusedMoeDownCombine {
                            weight_fmt: *weight_fmt,
                            num_experts: *num_experts,
                        },
                        inputs,
                        outputs: nodes[i + 1].outputs.clone(),
                        effects,
                        allow_inplace: false,
                    });
                    i += 2;
                    continue;
                }
            }
        }

        // Pattern 4: Adjacent PointwiseMap chain => FusedPointwise
        if let OpKind::PointwiseMap { tag } = &nodes[i].op {
            let mut tags = vec![tag.clone()];
            let mut cur_out = nodes[i].outputs.clone();
            let mut cur_effects = nodes[i].effects.clone();
            let mut j = i + 1;
            while j < nodes.len() {
                if let OpKind::PointwiseMap { tag: next_tag } = &nodes[j].op {
                    if cur_out.len() == 1
                        && !values[cur_out[0].0].external
                        && uses.get(&cur_out[0]).copied().unwrap_or(0) == 1
                        && nodes[j].inputs.len() == 1
                        && nodes[j].inputs[0] == cur_out[0]
                    {
                        tags.push(next_tag.clone());
                        cur_out = nodes[j].outputs.clone();
                        cur_effects.extend_from_slice(&nodes[j].effects);
                        j += 1;
                        continue;
                    }
                }
                break;
            }
            if tags.len() > 1 {
                out.push(OpNode {
                    op: OpKind::FusedPointwise { ops: tags },
                    inputs: nodes[i].inputs.clone(),
                    outputs: cur_out,
                    effects: cur_effects,
                    allow_inplace: nodes[i].allow_inplace,
                });
                i = j;
                continue;
            }
        }

        out.push(nodes[i].clone());
        i += 1;
    }
    out
}

/// Minimal, zero-dependency FIPS 180-4 SHA-256 implementation for deterministic content-addressed
/// plan fingerprints across every target (including `default-features = false` builds).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: Self::INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(add);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn update_lp(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Exact structural cache key verified on every lookup to eliminate hash-collision risk.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PlanCacheKey {
    compiler_version: &'static str,
    kernel_abi_version: u32,
    hw: HwProfile,
    driver_caps_tag: String,
    phase: ExecPhase,
    overlay_rev: u32,
    values: Vec<ValueDesc>,
    nodes: Vec<OpNode>,
    graph_outputs: Vec<ValueId>,
    placements: Vec<(usize, usize)>,
}

impl PlanCacheKey {
    fn from_inputs(
        ir: &GraphIr,
        hw: HwProfile,
        phase: ExecPhase,
        placement: Option<&Place>,
    ) -> Self {
        let mut placements = Vec::new();
        if let Some(pi) = placement {
            for node in &ir.nodes {
                if let OpKind::RouteExpert(e) = node.op {
                    if let Some(d) = pi.device(e) {
                        placements.push((e.0, d.0));
                    }
                }
            }
        }
        Self {
            compiler_version: COMPILER_VERSION,
            kernel_abi_version: KERNEL_ABI_VERSION,
            hw,
            driver_caps_tag: ir.driver_caps_tag.clone(),
            phase,
            overlay_rev: ir.overlay_rev,
            values: ir.values.clone(),
            nodes: ir.nodes.clone(),
            graph_outputs: ir.graph_outputs.clone(),
            placements,
        }
    }

    /// Canonical length-prefixed SHA-256 fingerprint over compiler version, kernel ABI, hardware
    /// architecture/capabilities, driver tag, phase, overlay revision, shapes, quantization
    /// formats, operator graph, state contracts, and multi-device placement.
    fn fingerprint(&self) -> PlanFingerprint {
        let mut h = Sha256::new();
        h.update_lp(b"hanzo.graph_compiler.plan.v2");
        h.update_lp(self.compiler_version.as_bytes());
        h.update(&self.kernel_abi_version.to_le_bytes());

        let caps = self.hw.caps();
        let graph_contract = self.hw.native_graph_contract();
        h.update_lp(caps.name.as_bytes());
        h.update_lp(graph_contract.kind.as_str().as_bytes());
        h.update(&(graph_contract.max_dispatches_per_buffer as u64).to_le_bytes());
        h.update(&[
            u8::from(graph_contract.requires_device_indirect_step_meta),
            u8::from(graph_contract.forbids_sync_htod_in_capture),
            u8::from(graph_contract.forbids_auto_free_on_launch),
            u8::from(graph_contract.requires_const_pinning),
            u8::from(graph_contract.coalesces_single_command_buffer),
        ]);
        h.update(&(caps.subgroup_size as u64).to_le_bytes());
        h.update(&(caps.shared_mem_bytes as u64).to_le_bytes());
        h.update(&(caps.max_splits_kv as u64).to_le_bytes());
        h.update(&[
            u8::from(caps.supports_fp8),
            u8::from(caps.supports_fp4),
            u8::from(caps.supports_graph_capture),
            u8::from(caps.unified_memory),
        ]);
        h.update_lp(self.driver_caps_tag.as_bytes());

        match self.phase {
            ExecPhase::Decode { batch, ctx_len } => {
                h.update(&[0u8]);
                h.update(&(batch as u64).to_le_bytes());
                h.update(&(ctx_len as u64).to_le_bytes());
            }
            ExecPhase::Prefill { tokens, ctx_len } => {
                h.update(&[1u8]);
                h.update(&(tokens as u64).to_le_bytes());
                h.update(&(ctx_len as u64).to_le_bytes());
            }
            ExecPhase::SpecVerify {
                batch,
                draft_len,
                ctx_len,
            } => {
                h.update(&[2u8]);
                h.update(&(batch as u64).to_le_bytes());
                h.update(&(draft_len as u64).to_le_bytes());
                h.update(&(ctx_len as u64).to_le_bytes());
            }
        }
        h.update(&self.overlay_rev.to_le_bytes());

        h.update(&(self.values.len() as u64).to_le_bytes());
        for v in &self.values {
            h.update(&(v.id.0 as u64).to_le_bytes());
            h.update_lp(v.name.as_bytes());
            h.update(&(v.shape.len() as u64).to_le_bytes());
            for &dim in &v.shape {
                h.update(&(dim as u64).to_le_bytes());
            }
            h.update(&(v.elems as u64).to_le_bytes());
            h.update_lp(format!("{:?}", v.format).as_bytes());
            h.update(&[u8::from(v.external)]);
        }

        h.update(&(self.nodes.len() as u64).to_le_bytes());
        for n in &self.nodes {
            h.update_lp(format!("{:?}", n.op).as_bytes());
            h.update(&(n.inputs.len() as u64).to_le_bytes());
            for inp in &n.inputs {
                h.update(&(inp.0 as u64).to_le_bytes());
            }
            h.update(&(n.outputs.len() as u64).to_le_bytes());
            for out in &n.outputs {
                h.update(&(out.0 as u64).to_le_bytes());
            }
            h.update(&(n.effects.len() as u64).to_le_bytes());
            for eff in &n.effects {
                h.update_lp(format!("{eff:?}").as_bytes());
            }
            h.update(&[u8::from(n.allow_inplace)]);
        }

        h.update(&(self.graph_outputs.len() as u64).to_le_bytes());
        for out in &self.graph_outputs {
            h.update(&(out.0 as u64).to_le_bytes());
        }

        h.update(&(self.placements.len() as u64).to_le_bytes());
        for &(e, d) in &self.placements {
            h.update(&(e as u64).to_le_bytes());
            h.update(&(d as u64).to_le_bytes());
        }
        PlanFingerprint(h.finalize())
    }
}

/// Telemetry counters for [`GraphCompiler`]'s SHA-256 collision-verified plan cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub hash_collisions: u64,
}

#[derive(Default)]
struct PlanCacheInner {
    buckets: HashMap<PlanFingerprint, Vec<(PlanCacheKey, CompiledPlan)>>,
    hits: u64,
    misses: u64,
    hash_collisions: u64,
}

/// Integrated Hanzo Graph Compiler with SHA-256 content-addressed, collision-verified plan cache.
#[derive(Default)]
pub struct GraphCompiler {
    cache: Mutex<PlanCacheInner>,
}

impl GraphCompiler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compile `ir` for `(hw, phase, placement)`. Returns `(plan, from_cache)`.
    pub fn compile(
        &self,
        ir: &GraphIr,
        hw: HwProfile,
        phase: ExecPhase,
        placement: Option<&Place>,
    ) -> Result<(CompiledPlan, bool), CompileError> {
        let key = PlanCacheKey::from_inputs(ir, hw, phase, placement);
        let fp = key.fingerprint();
        {
            let mut inner = self.cache.lock().unwrap();
            if let Some(bucket) = inner.buckets.get(&fp) {
                if let Some((_, plan)) = bucket.iter().find(|(k, _)| *k == key) {
                    let plan = plan.clone();
                    inner.hits += 1;
                    return Ok((plan, true));
                }
                inner.hash_collisions += 1;
            }
            inner.misses += 1;
        }

        // 1. Fail-closed speculative state-effect verification.
        verify_state_effects(&ir.nodes, phase)?;

        // 2. Determine active device count from placement map (if multi-device).
        let mut devices_used: HashSet<Device> = HashSet::new();
        for node in &ir.nodes {
            if let OpKind::RouteExpert(e) = node.op {
                let dev = placement
                    .and_then(|pi| pi.device(e))
                    .ok_or(CompileError::UnplacedExpert(e))?;
                devices_used.insert(dev);
            }
        }
        let distinct_devices = devices_used.len().max(1);

        // 3. Hardware-specialized MoE schedule + graph-level fusion pass.
        let max_experts = ir
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                OpKind::MoeRouteBin { num_experts, .. }
                | OpKind::MoeGate { num_experts, .. }
                | OpKind::MoeUp { num_experts, .. }
                | OpKind::MoeDown { num_experts, .. }
                | OpKind::FusedMoeGateUpSilu { num_experts, .. }
                | OpKind::FusedMoeDownCombine { num_experts, .. } => Some(num_experts),
                _ => None,
            })
            .max()
            .unwrap_or(1);
        let moe_format = ir
            .nodes
            .iter()
            .filter(|n| {
                matches!(
                    n.op,
                    OpKind::MoeGate { .. }
                        | OpKind::MoeUp { .. }
                        | OpKind::MoeDown { .. }
                        | OpKind::FusedMoeGateUpSilu { .. }
                        | OpKind::FusedMoeDownCombine { .. }
                )
            })
            .flat_map(|n| n.inputs.iter())
            .filter_map(|vid| ir.values.get(vid.0).map(|v| v.format))
            .find(|f| *f == QuantFormat::Pq2_0)
            .unwrap_or(QuantFormat::Q4K);
        let moe_sched =
            hw.select_moe_schedule_for_format(phase, moe_format, max_experts, distinct_devices);
        let fused_nodes = fuse_graph(&ir.nodes, &ir.values, moe_sched);

        // 4. Alias analysis + linear-scan buffer liveness planner.
        let memory = plan_buffer_liveness(&ir.values, &ir.nodes, &fused_nodes);

        // 5. Lower to scheduled steps with per-op hardware schedule metadata.
        let batch = match phase {
            ExecPhase::Decode { batch, .. } => batch,
            ExecPhase::Prefill { .. } => 1,
            ExecPhase::SpecVerify { batch, .. } => batch,
        };
        let mut steps = Vec::with_capacity(fused_nodes.len());
        for node in &fused_nodes {
            let device = match node.op {
                OpKind::RouteExpert(e) => placement.unwrap().device(e).unwrap(),
                _ => Device(0),
            };
            let split_kv = match node.op {
                OpKind::QsaLsaAttn {
                    head_dim,
                    gqa_ratio,
                } => Some(hw.select_split_kv(head_dim, phase.ctx_len(), gqa_ratio, batch)),
                _ => None,
            };
            let step_moe = match node.op {
                OpKind::MoeRouteBin { .. }
                | OpKind::MoeGate { .. }
                | OpKind::MoeUp { .. }
                | OpKind::MoeDown { .. }
                | OpKind::FusedMoeGateUpSilu { .. }
                | OpKind::FusedMoeDownCombine { .. } => Some(moe_sched),
                _ => None,
            };
            steps.push(ScheduledStep {
                op: node.op.clone(),
                inputs: node.inputs.clone(),
                outputs: node.outputs.clone(),
                device,
                split_kv,
                moe_schedule: step_moe,
            });
        }

        let graph_contract = hw.native_graph_contract();
        let mut graph_audit = GraphCaptureAudit::new(graph_contract);
        for (idx, step) in steps.iter().enumerate() {
            let spec = node_spec_for_op(idx, &step.op, step.split_kv);
            graph_audit.record_node(&spec);
        }
        graph_audit.finalize(distinct_devices);
        let graph_capture_safe =
            hw.caps().supports_graph_capture && distinct_devices == 1 && graph_audit.is_clean();

        let plan = CompiledPlan {
            fingerprint: fp,
            compiler_version: COMPILER_VERSION,
            kernel_abi_version: KERNEL_ABI_VERSION,
            driver_caps_tag: ir.driver_caps_tag.clone(),
            hw,
            phase,
            overlay_rev: ir.overlay_rev,
            original_op_count: ir.nodes.len(),
            fused_op_count: steps.len(),
            steps,
            memory,
            graph_contract,
            graph_audit,
            graph_capture_safe,
        };
        let mut inner = self.cache.lock().unwrap();
        let bucket = inner.buckets.entry(fp).or_default();
        if !bucket.iter().any(|(k, _)| *k == key) {
            bucket.push((key, plan.clone()));
        }
        Ok((plan, false))
    }

    pub fn cached_plans(&self) -> usize {
        self.cache
            .lock()
            .unwrap()
            .buckets
            .values()
            .map(Vec::len)
            .sum()
    }

    pub fn stats(&self) -> PlanCacheStats {
        let inner = self.cache.lock().unwrap();
        PlanCacheStats {
            hits: inner.hits,
            misses: inner.misses,
            entries: inner.buckets.values().map(Vec::len).sum(),
            hash_collisions: inner.hash_collisions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a representative Qwen4 / Zen 7 sparse hybrid layer IR (4-stream hyper-connection,
    /// PLE N-gram overlay lookup, GDN or QSA attention, Sparse MoE gate/up/SwiGLU/down/combine,
    /// and hyper-connection writeback).
    fn build_qwen4_layer_ir(
        speculative: bool,
        checkpoint_state: bool,
        overlay_rev: u32,
    ) -> GraphIr {
        let mut ir = GraphIr::new();
        ir.overlay_rev = overlay_rev;
        let hidden = 4096usize;
        let inter = 1536usize;
        let topk = 8usize;
        let num_experts = 256usize;

        let streams_in = ir.add_external("hyper_streams_in", 4 * hidden, QuantFormat::Bf16);
        let token_ids = ir.add_external("token_ids", 1, QuantFormat::Fp32);
        let shared_out = ir.add_external("shared_expert_out", hidden, QuantFormat::Bf16);

        if checkpoint_state {
            ir.push_op(
                OpKind::StateBarrier,
                vec![],
                vec![],
                vec![
                    StateEffect::Checkpoint(StateKind::GdnRecurrent),
                    StateEffect::Checkpoint(StateKind::GdnConv),
                    StateEffect::Checkpoint(StateKind::KvPages),
                    StateEffect::Checkpoint(StateKind::PleHistory),
                ],
                false,
            );
        }

        // HyperRead + RmsNorm (fuses -> FusedHyperReadNorm)
        let h_read = ir.add_temp("h_read", hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::HyperRead,
            vec![streams_in],
            vec![h_read],
            vec![StateEffect::Read(StateKind::HyperStreams)],
            false,
        );
        let h_norm = ir.add_temp("h_norm", hidden, QuantFormat::Bf16);
        ir.push_op(OpKind::RmsNorm, vec![h_read], vec![h_norm], vec![], false);

        // PLE lookup with MVCC overlay revision
        let ple = ir.add_temp("ple_delta", hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::PleLookup { overlay_rev },
            vec![token_ids, h_norm],
            vec![ple],
            vec![
                StateEffect::Read(StateKind::MemoryOverlayRev),
                StateEffect::Write(StateKind::PleHistory),
            ],
            false,
        );

        // GDN step + QSA sparse attention
        let gdn_out = ir.add_temp("gdn_out", hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::GdnStep { head_dim: 128 },
            vec![h_norm, ple],
            vec![gdn_out],
            vec![
                StateEffect::Read(StateKind::GdnRecurrent),
                StateEffect::Write(StateKind::GdnRecurrent),
                StateEffect::Write(StateKind::GdnConv),
            ],
            false,
        );
        let qsa_out = ir.add_temp("qsa_out", hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::QsaLsaAttn {
                head_dim: 128,
                gqa_ratio: 12,
            },
            vec![gdn_out],
            vec![qsa_out],
            vec![
                StateEffect::Read(StateKind::KvPages),
                StateEffect::Write(StateKind::KvPages),
            ],
            false,
        );

        // Pointwise chain (fuses -> FusedPointwise + safe in-place alias)
        let pw1 = ir.add_temp("pw1", hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::PointwiseMap {
                tag: "residual_scale".into(),
            },
            vec![qsa_out],
            vec![pw1],
            vec![],
            true,
        );
        let pw2 = ir.add_temp("pw2", hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::PointwiseMap {
                tag: "clamp".into(),
            },
            vec![pw1],
            vec![pw2],
            vec![],
            true,
        );

        // Sparse MoE: RouteBin -> Gate + Up + SwiGLU (fuses!) -> Down + Combine (fuses on decode!)
        let bins = ir.add_temp("moe_bins", num_experts + 1 + 2 * topk, QuantFormat::Fp32);
        ir.push_op(
            OpKind::MoeRouteBin { num_experts, topk },
            vec![pw2],
            vec![bins],
            vec![],
            false,
        );
        let afq3 = QuantFormat::Afq {
            bits: 3,
            group_size: 64,
        };
        let gate_t = ir.add_temp("moe_gate", topk * inter, QuantFormat::Bf16);
        ir.push_op(
            OpKind::MoeGate {
                weight_fmt: afq3,
                num_experts,
            },
            vec![pw2, bins],
            vec![gate_t],
            vec![],
            false,
        );
        let up_t = ir.add_temp("moe_up", topk * inter, QuantFormat::Bf16);
        ir.push_op(
            OpKind::MoeUp {
                weight_fmt: afq3,
                num_experts,
            },
            vec![pw2, bins],
            vec![up_t],
            vec![],
            false,
        );
        let act_t = ir.add_temp("moe_act", topk * inter, QuantFormat::Bf16);
        ir.push_op(
            OpKind::SwiGlu,
            vec![gate_t, up_t],
            vec![act_t],
            vec![],
            false,
        );

        let down_t = ir.add_temp("moe_down", topk * hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::MoeDown {
                weight_fmt: afq3,
                num_experts,
            },
            vec![act_t, bins],
            vec![down_t],
            vec![],
            false,
        );
        let moe_out = ir.add_temp("moe_out", hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::MoeWeightedCombine,
            vec![down_t, shared_out],
            vec![moe_out],
            vec![],
            false,
        );

        let streams_out = ir.add_temp("hyper_streams_out", 4 * hidden, QuantFormat::Bf16);
        ir.push_op(
            OpKind::HyperWriteback,
            vec![streams_in, moe_out],
            vec![streams_out],
            vec![],
            false,
        );
        ir.mark_output(streams_out);
        let _ = speculative;
        ir
    }

    #[test]
    fn qwen4_layer_fuses_and_cuts_scratch_memory_over_50_percent() {
        let compiler = GraphCompiler::new();
        let ir = build_qwen4_layer_ir(false, false, 1);
        let phase = ExecPhase::Decode {
            batch: 1,
            ctx_len: 32_768,
        };
        let (plan, hit) = compiler
            .compile(&ir, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        assert!(!hit);
        assert!(plan.graph_capture_safe);
        // 14 ops fused down to 9 ops (HyperRead+RmsNorm, Pointwise chain, Gate+Up+SwiGLU, Down+Combine)
        assert_eq!(plan.original_op_count, 14);
        assert_eq!(plan.fused_op_count, 9);
        assert!(plan
            .steps
            .iter()
            .any(|s| matches!(s.op, OpKind::FusedHyperReadNorm)));
        assert!(plan
            .steps
            .iter()
            .any(|s| matches!(s.op, OpKind::FusedMoeGateUpSilu { .. })));
        assert!(plan
            .steps
            .iter()
            .any(|s| matches!(s.op, OpKind::FusedMoeDownCombine { .. })));
        // Liveness + alias reuse achieves > 50% intermediate scratch reduction
        let ratio = plan.memory.reduction_ratio();
        assert!(
            ratio >= 0.50,
            "expected >= 50% scratch reduction, got {:.1}% (naive={} planned={})",
            ratio * 100.0,
            plan.memory.naive_intermediate_bytes,
            plan.memory.planned_scratch_bytes
        );
        // Second identical compile hits content-addressed PlanCache
        let (plan2, hit2) = compiler
            .compile(&ir, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        assert!(hit2);
        assert_eq!(plan, plan2);
        // Bumping overlay revision invalidates the cached plan
        let ir_rev2 = build_qwen4_layer_ir(false, false, 2);
        let (plan3, hit3) = compiler
            .compile(&ir_rev2, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        assert!(!hit3);
        assert_ne!(plan.fingerprint, plan3.fingerprint);
    }

    #[test]
    fn speculative_verify_fails_closed_without_checkpoint_and_passes_with_checkpoint() {
        let compiler = GraphCompiler::new();
        let phase = ExecPhase::SpecVerify {
            batch: 1,
            draft_len: 8,
            ctx_len: 16_384,
        };
        let unsafe_ir = build_qwen4_layer_ir(true, false, 1);
        let err = compiler
            .compile(&unsafe_ir, HwProfile::AppleM4Max, phase, None)
            .unwrap_err();
        assert!(matches!(
            err,
            CompileError::UncheckpointedSpeculativeMutation(_)
        ));

        let safe_ir = build_qwen4_layer_ir(true, true, 1);
        let (plan, _) = compiler
            .compile(&safe_ir, HwProfile::AppleM4Max, phase, None)
            .unwrap();
        assert!(plan.graph_capture_safe);
        assert!(plan
            .steps
            .iter()
            .any(|s| matches!(s.moe_schedule, Some(MoeSchedule::FusedDecodeWeighted))));
    }

    #[test]
    fn hardware_profiles_specialize_split_kv_and_prefill_vs_decode_schedules() {
        // Distinct hardware profiles select distinct Split-KV counts and never blindly pick 128
        let s_m1 = HwProfile::AppleM1Max.select_split_kv(128, 32_768, 12, 1);
        let s_gb10 = HwProfile::NvidiaGb10.select_split_kv(128, 32_768, 12, 1);
        let s_dc = HwProfile::NvidiaDatacenter.select_split_kv(256, 32_768, 12, 1);
        assert_eq!(s_m1, 32);
        assert_eq!(s_gb10, 64);
        assert_eq!(s_dc, 128);
        assert_eq!(HwProfile::NvidiaGb10.select_split_kv(128, 512, 12, 1), 1);
        assert_eq!(
            HwProfile::NvidiaGb10.select_split_kv(128, 32_768, 12, 32),
            1
        );

        // Prefill selects CSR-grouped BM=4 (or BM=8 on datacenter), while Decode selects fused down+combine
        let compiler = GraphCompiler::new();
        let ir = build_qwen4_layer_ir(false, false, 1);
        let (prefill_plan, _) = compiler
            .compile(
                &ir,
                HwProfile::NvidiaGb10,
                ExecPhase::Prefill {
                    tokens: 512,
                    ctx_len: 512,
                },
                None,
            )
            .unwrap();
        assert!(prefill_plan.steps.iter().any(|s| matches!(
            s.moe_schedule,
            Some(MoeSchedule::CsrGroupedPrefill { bm: 4 })
        )));
        // On prefill, Down + Combine stay separated so Down uses CSR BM=4 weight reuse
        assert!(prefill_plan
            .steps
            .iter()
            .any(|s| matches!(s.op, OpKind::MoeDown { .. })));
    }

    #[test]
    fn sha256_plan_identity_invalidates_on_driver_shape_state_and_verifies_collisions() {
        // 1. Verify FIPS 180-4 SHA-256 NIST KAT ("abc")
        let mut h = Sha256::new();
        h.update(b"abc");
        let digest = PlanFingerprint(h.finalize());
        assert_eq!(
            digest.to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let compiler = GraphCompiler::new();
        let phase = ExecPhase::Decode {
            batch: 1,
            ctx_len: 8192,
        };

        // 2. Driver/ISA capability tag change invalidates fingerprint and plan cache
        let ir_a = build_qwen4_layer_ir(false, false, 1).with_driver_caps("cuda-13.4-sm121");
        let ir_b = build_qwen4_layer_ir(false, false, 1).with_driver_caps("cuda-13.4-sm100");
        let (plan_a, hit_a) = compiler
            .compile(&ir_a, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        let (plan_b, hit_b) = compiler
            .compile(&ir_b, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        assert!(!hit_a && !hit_b);
        assert_ne!(plan_a.fingerprint, plan_b.fingerprint);
        assert_eq!(plan_a.compiler_version, COMPILER_VERSION);
        assert_eq!(plan_a.kernel_abi_version, KERNEL_ABI_VERSION);

        // 3. Shape change (same total element count: [4, 4096] vs [2, 8192]) invalidates fingerprint
        let mut ir_s1 = GraphIr::new().with_driver_caps("cuda-13.4-sm121");
        let x1 = ir_s1.add_external_shaped("x", vec![4, 4096], QuantFormat::Bf16);
        let y1 = ir_s1.add_temp_shaped("y", vec![4, 4096], QuantFormat::Bf16);
        ir_s1.push_op(OpKind::RmsNorm, vec![x1], vec![y1], vec![], false);
        ir_s1.mark_output(y1);

        let mut ir_s2 = GraphIr::new().with_driver_caps("cuda-13.4-sm121");
        let x2 = ir_s2.add_external_shaped("x", vec![2, 8192], QuantFormat::Bf16);
        let y2 = ir_s2.add_temp_shaped("y", vec![2, 8192], QuantFormat::Bf16);
        ir_s2.push_op(OpKind::RmsNorm, vec![x2], vec![y2], vec![], false);
        ir_s2.mark_output(y2);

        let (ps1, _) = compiler
            .compile(&ir_s1, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        let (ps2, _) = compiler
            .compile(&ir_s2, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        assert_ne!(ps1.fingerprint, ps2.fingerprint);

        // 4. State-effect contract change invalidates fingerprint
        let mut ir_st = ir_s1.clone();
        ir_st.nodes[0]
            .effects
            .push(StateEffect::Read(StateKind::KvPages));
        let (pst, _) = compiler
            .compile(&ir_st, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        assert_ne!(ps1.fingerprint, pst.fingerprint);

        // 5. Exact cache hit increments stats.hits with 0 collisions
        let (_, hit_again) = compiler
            .compile(&ir_a, HwProfile::NvidiaGb10, phase, None)
            .unwrap();
        assert!(hit_again);
        let st = compiler.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 5);
        assert_eq!(st.entries, 5);
        assert_eq!(st.hash_collisions, 0);
    }

    #[test]
    fn compiler_lowers_all_hw_profiles_and_pq2_csr_schedule() {
        let ir = build_qwen4_layer_ir(false, false, 1);
        let compiler = GraphCompiler::new();
        let decode = ExecPhase::Decode {
            batch: 1,
            ctx_len: 8192,
        };
        let spec = ExecPhase::SpecVerify {
            batch: 1,
            draft_len: 8,
            ctx_len: 8192,
        };

        for hw in [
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
        ] {
            let (plan, _) = compiler.compile(&ir, hw, decode, None).unwrap();
            assert_eq!(plan.hw, hw);
            assert_eq!(plan.fused_op_count, 9);
            assert!(!plan.steps.is_empty());
        }

        // RDNA 2 console (GFX1013) disables int_dot8 and WMMA; RDNA 3.5 handheld enables both.
        assert!(!HwProfile::AmdRdna2Console.caps().supports_int_dot8);
        assert!(!HwProfile::AmdRdna2Console.caps().supports_wmma);
        assert!(HwProfile::AmdRdna35Handheld.caps().supports_int_dot8);
        assert!(HwProfile::AmdRdna35Handheld.caps().supports_wmma);
        assert!(HwProfile::AmdXdna2Npu.caps().supports_int_dot8);

        // Packed PQ2_0 switches to CSR-grouped BM=4 on Vulkan/RDNA targets for M > 1.
        assert_eq!(
            HwProfile::AmdRdna2Console.select_moe_schedule_for_format(
                spec,
                QuantFormat::Pq2_0,
                256,
                1,
            ),
            MoeSchedule::CsrGroupedPrefill { bm: 4 }
        );
        assert_eq!(
            HwProfile::AmdRdna35Handheld.select_moe_schedule_for_format(
                decode,
                QuantFormat::Pq2_0,
                256,
                1,
            ),
            MoeSchedule::FusedDecodeWeighted
        );
    }

    /// Independently verify the strict buffer liveness non-overlap invariant on any compiled plan:
    /// no two simultaneously live intermediate buffers (outside legal single-step in-place handoffs)
    /// may ever share overlapping byte offsets in the scratch arena.
    fn assert_strict_liveness_non_overlap(ir: &GraphIr, plan: &CompiledPlan) {
        let mut def_step: HashMap<ValueId, usize> = HashMap::new();
        let mut last_use: HashMap<ValueId, usize> = HashMap::new();
        for (step_idx, step) in plan.steps.iter().enumerate() {
            for &inp in &step.inputs {
                last_use.insert(inp, step_idx);
            }
            for &out in &step.outputs {
                def_step.entry(out).or_insert(step_idx);
                last_use.entry(out).or_insert(step_idx);
            }
        }

        // Verify every scratch slot is 256B-aligned and lies strictly within planned_scratch_bytes.
        for slot in &plan.memory.slots {
            assert_eq!(slot.byte_offset % 256, 0, "slot {} unaligned", slot.slot_id);
            let aligned_sz = align256(slot.size_bytes);
            assert!(
                slot.byte_offset + aligned_sz <= plan.memory.planned_scratch_bytes,
                "slot {} overflows scratch arena",
                slot.slot_id
            );
        }

        // Verify every distinct pair of ScratchSlots is strictly disjoint in byte offsets.
        for i in 0..plan.memory.slots.len() {
            let a = plan.memory.slots[i];
            let a_end = a.byte_offset + align256(a.size_bytes);
            for j in (i + 1)..plan.memory.slots.len() {
                let b = plan.memory.slots[j];
                let b_end = b.byte_offset + align256(b.size_bytes);
                assert!(
                    a_end <= b.byte_offset || b_end <= a.byte_offset,
                    "slots {} [{}, {}) and {} [{}, {}) overlap",
                    a.slot_id,
                    a.byte_offset,
                    a_end,
                    b.slot_id,
                    b.byte_offset,
                    b_end
                );
            }
        }

        // Verify every surviving non-external intermediate has a valid slot big enough for its data,
        // and collect (vid, def, last_use, byte_start, byte_end).
        let mut live_ranges: Vec<(ValueId, usize, usize, usize, usize)> = Vec::new();
        for (&vid, &d) in &def_step {
            let desc = &ir.values[vid.0];
            if desc.external {
                continue;
            }
            let &sid = plan
                .memory
                .value_to_slot
                .get(&vid)
                .expect("non-external intermediate missing scratch slot");
            let slot = plan.memory.slots[sid];
            let need = align256(desc.size_bytes());
            assert!(
                slot.size_bytes >= need,
                "value {:?} needs {need}B but slot {sid} is only {}B",
                vid,
                slot.size_bytes
            );
            let u = *last_use.get(&vid).unwrap_or(&d);
            live_ranges.push((
                vid,
                d,
                u,
                slot.byte_offset,
                slot.byte_offset + align256(slot.size_bytes),
            ));
        }

        // Pairwise check: two distinct values with overlapping byte ranges can ONLY touch at a
        // legal in-place alias handoff (u1 == d2 or u2 == d1 where one aliases the other's root),
        // NEVER strictly overlap in lifetime, and NEVER share bytes if non-aliased with overlapping [d, u].
        let alias_root =
            |v: ValueId| -> ValueId { plan.memory.inplace_aliases.get(&v).copied().unwrap_or(v) };
        for i in 0..live_ranges.len() {
            let (v1, d1, u1, s1, e1) = live_ranges[i];
            for j in (i + 1)..live_ranges.len() {
                let (v2, d2, u2, s2, e2) = live_ranges[j];
                let bytes_overlap = s1 < e2 && s2 < e1;
                if !bytes_overlap {
                    continue;
                }
                let same_alias_chain = alias_root(v1) == alias_root(v2);
                if same_alias_chain {
                    // Legal in-place chain: lifetimes may touch at the handoff step (u1 == d2 or u2 == d1),
                    // never strictly overlap (`d1 < u2 && d2 < u1` is forbidden unless strictly handoff).
                    assert!(
                        u1 <= d2 || u2 <= d1,
                        "aliased values {v1:?} [{d1},{u1}] and {v2:?} [{d2},{u2}] overlap strictly"
                    );
                } else {
                    // Non-aliased values reusing a slot must have completely disjoint closed intervals.
                    assert!(
                        u1 < d2 || u2 < d1,
                        "simultaneously live buffers {v1:?} [{d1},{u1}] and {v2:?} [{d2},{u2}] share bytes [{s1},{e1}) vs [{s2},{e2})"
                    );
                }
            }
        }

        assert!(plan.memory.planned_scratch_bytes <= plan.memory.post_fusion_intermediate_bytes);
        assert!(plan.memory.post_fusion_intermediate_bytes <= plan.memory.naive_intermediate_bytes);
    }

    #[test]
    fn buffer_liveness_non_overlap_invariant_across_complex_dags() {
        let compiler = GraphCompiler::new();
        let decode = ExecPhase::Decode {
            batch: 1,
            ctx_len: 8192,
        };
        let prefill = ExecPhase::Prefill {
            tokens: 64,
            ctx_len: 8192,
        };

        // 1. Full Qwen4/Zen7 layer IR under both decode and prefill fusion schedules.
        let qwen_ir = build_qwen4_layer_ir(false, false, 1);
        for phase in [decode, prefill] {
            let (plan, _) = compiler
                .compile(&qwen_ir, HwProfile::NvidiaGb10, phase, None)
                .unwrap();
            assert_strict_liveness_non_overlap(&qwen_ir, &plan);
        }

        // 2. Stress diamond + long-lived residual skip + chained in-place + fan-out guard DAG
        //    with mixed QuantFormats and varying buffer sizes.
        let mut ir = GraphIr::new().with_driver_caps("cpu-test");
        let inp = ir.add_external("inp", 4096, QuantFormat::Bf16);
        let w_pq2 = ir.add_external("w_pq2", 4096 * 4096, QuantFormat::Pq2_0);
        let w_q4k = ir.add_external("w_q4k", 4096 * 4096, QuantFormat::Q4K);

        let a = ir.add_temp("a", 4096, QuantFormat::Bf16); // long-lived residual skip
        let b = ir.add_temp("b", 4096, QuantFormat::Bf16); // branch 1
        let c = ir.add_temp("c", 8192, QuantFormat::Fp32); // branch 2 (larger)
        let d = ir.add_temp("d", 4096, QuantFormat::Bf16); // in-place on b
        let e = ir.add_temp("e", 8192, QuantFormat::Fp32); // in-place on c
        let f = ir.add_temp("f", 4096, QuantFormat::Fp8E4M3); // narrow buffer
        let g = ir.add_temp("g", 4096, QuantFormat::Bf16); // merge b/d + e
        let h = ir.add_temp("h", 4096, QuantFormat::Bf16); // fan-out value (used twice -> must NOT alias)
        let i_val = ir.add_temp("i", 4096, QuantFormat::Bf16);
        let j_val = ir.add_temp("j", 4096, QuantFormat::Bf16);
        let out = ir.add_external("out", 4096, QuantFormat::Bf16);

        ir.push_op(OpKind::RmsNorm, vec![inp], vec![a], vec![], false);
        ir.push_op(
            OpKind::QuantLinear {
                weight_fmt: QuantFormat::Pq2_0,
            },
            vec![a, w_pq2],
            vec![b],
            vec![],
            false,
        );
        ir.push_op(
            OpKind::QuantLinear {
                weight_fmt: QuantFormat::Q4K,
            },
            vec![a, w_q4k],
            vec![c],
            vec![],
            false,
        );
        ir.push_op(
            OpKind::PointwiseMap { tag: "silu".into() },
            vec![b],
            vec![d],
            vec![],
            true,
        );
        ir.push_op(
            OpKind::PointwiseMap {
                tag: "scale".into(),
            },
            vec![c],
            vec![e],
            vec![],
            true,
        );
        ir.push_op(OpKind::RmsNorm, vec![d], vec![f], vec![], false);
        ir.push_op(
            OpKind::HyperWriteback,
            vec![d, e, f],
            vec![g],
            vec![],
            false,
        );
        ir.push_op(OpKind::RmsNorm, vec![g], vec![h], vec![], true);
        // h is consumed by TWO later ops (i_val and j_val), so i_val must NOT alias h in-place!
        ir.push_op(
            OpKind::PointwiseMap { tag: "neg".into() },
            vec![h],
            vec![i_val],
            vec![],
            true,
        );
        ir.push_op(
            OpKind::HyperWriteback,
            vec![h, i_val, a],
            vec![j_val],
            vec![],
            false,
        );
        ir.push_op(OpKind::RmsNorm, vec![j_val], vec![out], vec![], false);
        ir.mark_output(out);

        let (plan, _) = compiler
            .compile(&ir, HwProfile::AmdRdna35Handheld, decode, None)
            .unwrap();
        assert_strict_liveness_non_overlap(&ir, &plan);
        // Fan-out guard: `i_val` must NOT in-place alias `h` because `h` is still live for `j_val`.
        assert!(
            !plan.memory.inplace_aliases.contains_key(&i_val),
            "fan-out value h must not be overwritten in-place by i_val"
        );
    }

    #[test]
    fn quant_format_bytes_for_exact_bit_packing_math() {
        // Exact bit-packing formulas (4-byte aligned ceil(elems * bits_per_elem / 8)):
        // Pq2_0: 2.125 bpw (34 B / 128 elems -> 36 B aligned; 68 B / 256 elems exact)
        assert_eq!(QuantFormat::Pq2_0.bytes_for(0), 0);
        assert_eq!(QuantFormat::Pq2_0.bytes_for(128), 36);
        assert_eq!(QuantFormat::Pq2_0.bytes_for(256), 68);
        assert_eq!(QuantFormat::Pq2_0.bytes_for(512), 136);
        assert_eq!(QuantFormat::Pq2_0.bytes_for(2048), 544);

        // Ptq1_0: 1.75 bpw (28 B / 128 elems exact)
        assert_eq!(QuantFormat::Ptq1_0.bytes_for(0), 0);
        assert_eq!(QuantFormat::Ptq1_0.bytes_for(128), 28);
        assert_eq!(QuantFormat::Ptq1_0.bytes_for(256), 56);
        assert_eq!(QuantFormat::Ptq1_0.bytes_for(2048), 448);

        // MxFp4: 4.25 bpw (17 B / 32 elems -> 20 B aligned; 68 B / 128 elems exact)
        assert_eq!(QuantFormat::MxFp4.bytes_for(0), 0);
        assert_eq!(QuantFormat::MxFp4.bytes_for(32), 20);
        assert_eq!(QuantFormat::MxFp4.bytes_for(128), 68);
        assert_eq!(QuantFormat::MxFp4.bytes_for(256), 136);

        // Q4K: 4.5 bpw (144 B / 256 elems exact)
        assert_eq!(QuantFormat::Q4K.bytes_for(0), 0);
        assert_eq!(QuantFormat::Q4K.bytes_for(256), 144);
        assert_eq!(QuantFormat::Q4K.bytes_for(512), 288);

        // Q6K: 6.5625 bpw (210 B / 256 elems -> 212 B aligned; 420 B / 512 elems exact)
        assert_eq!(QuantFormat::Q6K.bytes_for(0), 0);
        assert_eq!(QuantFormat::Q6K.bytes_for(256), 212);
        assert_eq!(QuantFormat::Q6K.bytes_for(512), 420);

        // Fp8E4M3: 8.0 bpw
        assert_eq!(QuantFormat::Fp8E4M3.bytes_for(0), 0);
        assert_eq!(QuantFormat::Fp8E4M3.bytes_for(1), 4);
        assert_eq!(QuantFormat::Fp8E4M3.bytes_for(4), 4);
        assert_eq!(QuantFormat::Fp8E4M3.bytes_for(5), 8);
        assert_eq!(QuantFormat::Fp8E4M3.bytes_for(256), 256);

        // Bf16 / Fp16: 16.0 bpw
        for fmt in [QuantFormat::Bf16, QuantFormat::Fp16] {
            assert_eq!(fmt.bytes_for(0), 0);
            assert_eq!(fmt.bytes_for(1), 4);
            assert_eq!(fmt.bytes_for(2), 4);
            assert_eq!(fmt.bytes_for(3), 8);
            assert_eq!(fmt.bytes_for(256), 512);
        }

        // Fp32: 32.0 bpw
        assert_eq!(QuantFormat::Fp32.bytes_for(0), 0);
        assert_eq!(QuantFormat::Fp32.bytes_for(1), 4);
        assert_eq!(QuantFormat::Fp32.bytes_for(256), 1024);

        // Universal invariants across all formats: 4-byte alignment, monotonicity, bit-capacity bound.
        let all_formats = [
            QuantFormat::Pq2_0,
            QuantFormat::Ptq1_0,
            QuantFormat::MxFp4,
            QuantFormat::Q4K,
            QuantFormat::Q6K,
            QuantFormat::Fp8E4M3,
            QuantFormat::Bf16,
            QuantFormat::Fp16,
            QuantFormat::Fp32,
            QuantFormat::Afq {
                bits: 4,
                group_size: 64,
            },
        ];
        let sizes = [0usize, 1, 3, 7, 32, 128, 256, 512, 2048];
        for fmt in all_formats {
            let mut prev = 0usize;
            for &n in &sizes {
                let b = fmt.bytes_for(n);
                assert_eq!(b % 4, 0, "{fmt:?}.bytes_for({n}) = {b} not 4-byte aligned");
                assert!(b >= prev, "{fmt:?} not monotonic at n={n}");
                let min_bytes = ((n as f64) * (fmt.bits_per_elem() as f64) / 8.0).ceil() as usize;
                assert!(b >= min_bytes, "{fmt:?}.bytes_for({n}) = {b} < {min_bytes}");
                assert!(
                    b < min_bytes + 4,
                    "{fmt:?}.bytes_for({n}) = {b} over-padded past 4B"
                );
                prev = b;
            }
        }
    }

    #[test]
    fn select_split_kv_power_of_two_and_bounds_across_all_13_profiles() {
        let all_profiles = [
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
        assert_eq!(all_profiles.len(), 13);

        let head_dims = [32usize, 64, 128, 256];
        let ctx_lens = [
            0usize, 512, 1023, 1024, 2048, 4096, 8192, 16_384, 32_768, 131_072,
        ];
        let gqa_ratios = [1usize, 2, 4, 8, 12, 16];
        let batches = [0usize, 1, 2, 4, 8, 15, 16, 32];

        for hw in all_profiles {
            let caps = hw.caps();
            assert!(
                caps.max_splits_kv.is_power_of_two() && caps.max_splits_kv >= 4,
                "{hw:?} max_splits_kv={} must be power of two >= 4",
                caps.max_splits_kv
            );
            for &hd in &head_dims {
                for &gqa in &gqa_ratios {
                    let expected_cap = if gqa >= 8 {
                        caps.max_splits_kv
                    } else {
                        (caps.max_splits_kv / 2).max(4)
                    };
                    for &batch in &batches {
                        let mut prev_splits = 0usize;
                        for &ctx in &ctx_lens {
                            let s = hw.select_split_kv(hd, ctx, gqa, batch);
                            assert!(s >= 1, "{hw:?} splits must be >= 1");
                            assert!(
                                s <= expected_cap && s <= caps.max_splits_kv,
                                "{hw:?} splits={s} exceeded cap {expected_cap} (hd={hd} ctx={ctx} gqa={gqa} b={batch})"
                            );
                            assert!(
                                s.is_power_of_two(),
                                "{hw:?} splits={s} is not a power of 2 (hd={hd} ctx={ctx} gqa={gqa} b={batch})"
                            );
                            if ctx < 1024 || batch >= 16 {
                                assert_eq!(
                                    s, 1,
                                    "{hw:?} short ctx or large batch must use 1 split"
                                );
                            }
                            assert!(
                                s >= prev_splits,
                                "{hw:?} splits not monotonic in ctx_len: {s} < {prev_splits}"
                            );
                            prev_splits = s;
                        }
                    }
                    // Monotonically non-increasing in batch for fixed ctx_len.
                    let mut prev_b = usize::MAX;
                    for &batch in &[1usize, 2, 4, 8, 15, 16, 32] {
                        let s = hw.select_split_kv(hd, 32_768, gqa, batch);
                        assert!(s <= prev_b, "{hw:?} splits increased with larger batch");
                        prev_b = s;
                    }
                }
            }
        }
    }

    #[test]
    fn speculative_rollback_fail_closed_all_state_kinds() {
        let compiler = GraphCompiler::new();
        let all_states = [
            StateKind::KvPages,
            StateKind::GdnRecurrent,
            StateKind::GdnConv,
            StateKind::QsaLsaIndex,
            StateKind::PleHistory,
            StateKind::MemoryOverlayRev,
            StateKind::SamplingRng,
            StateKind::HyperStreams,
        ];
        let spec = ExecPhase::SpecVerify {
            batch: 1,
            draft_len: 4,
            ctx_len: 4096,
        };
        let decode = ExecPhase::Decode {
            batch: 1,
            ctx_len: 4096,
        };

        for (idx, &kind) in all_states.iter().enumerate() {
            let other = all_states[(idx + 1) % all_states.len()];

            let build_ir = |effect_groups: &[Vec<StateEffect>]| -> GraphIr {
                let mut ir = GraphIr::new().with_driver_caps("spec-test");
                let mut cur = ir.add_external("x", 1024, QuantFormat::Bf16);
                for (i, effs) in effect_groups.iter().enumerate() {
                    let nxt = if i + 1 == effect_groups.len() {
                        ir.add_external("y", 1024, QuantFormat::Bf16)
                    } else {
                        ir.add_temp(format!("t{i}"), 1024, QuantFormat::Bf16)
                    };
                    ir.push_op(OpKind::RmsNorm, vec![cur], vec![nxt], effs.clone(), false);
                    cur = nxt;
                }
                ir.mark_output(cur);
                ir
            };

            // 1. Uncheckpointed write under SpecVerify MUST fail closed with exact StateKind.
            let ir_unck = build_ir(&[vec![StateEffect::Write(kind)]]);
            assert_eq!(
                compiler
                    .compile(&ir_unck, HwProfile::AppleM4Max, spec, None)
                    .unwrap_err(),
                CompileError::UncheckpointedSpeculativeMutation(kind)
            );
            // Same IR succeeds in non-speculative Decode phase.
            assert!(compiler
                .compile(&ir_unck, HwProfile::AppleM4Max, decode, None)
                .is_ok());

            // 2. Write BEFORE Checkpoint (wrong order) MUST fail closed.
            let ir_wrong_order = build_ir(&[
                vec![StateEffect::Write(kind)],
                vec![StateEffect::Checkpoint(kind)],
            ]);
            assert_eq!(
                compiler
                    .compile(&ir_wrong_order, HwProfile::AppleM4Max, spec, None)
                    .unwrap_err(),
                CompileError::UncheckpointedSpeculativeMutation(kind)
            );

            // 3. Checkpointing a DIFFERENT StateKind MUST still fail closed on `kind`.
            let ir_wrong_kind = build_ir(&[
                vec![StateEffect::Checkpoint(other)],
                vec![StateEffect::Write(kind)],
            ]);
            assert_eq!(
                compiler
                    .compile(&ir_wrong_kind, HwProfile::AppleM4Max, spec, None)
                    .unwrap_err(),
                CompileError::UncheckpointedSpeculativeMutation(kind)
            );

            // 4. Pure Read without checkpoint is allowed under SpecVerify.
            let ir_read = build_ir(&[vec![StateEffect::Read(kind)]]);
            assert!(compiler
                .compile(&ir_read, HwProfile::AppleM4Max, spec, None)
                .is_ok());

            // 5. Proper Checkpoint -> Write -> Rollback passes verification.
            let ir_safe = build_ir(&[
                vec![StateEffect::Checkpoint(kind)],
                vec![StateEffect::Write(kind)],
                vec![StateEffect::Rollback(kind)],
            ]);
            assert!(compiler
                .compile(&ir_safe, HwProfile::AppleM4Max, spec, None)
                .is_ok());
        }
    }
}
