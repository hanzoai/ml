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
    AmdInstinct,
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
                supports_graph_capture: true,
                max_splits_kv: 64,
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
                supports_graph_capture: true,
                max_splits_kv: 128,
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
            HwProfile::VulkanWave32 | HwProfile::VulkanWave64 => 12,
            HwProfile::Arm64Neon | HwProfile::X86Avx512 => 8,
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

/// Identifier for a tensor value in [`GraphIr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub usize);

/// Metadata for a tensor value in [`GraphIr`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueDesc {
    pub id: ValueId,
    pub name: String,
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpNode {
    pub op: OpKind,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub effects: Vec<StateEffect>,
    /// Whether this op may safely overwrite `inputs[0]` in-place if `inputs[0]` dies here.
    pub allow_inplace: bool,
}

/// Complete model-layer or execution-region graph IR.
#[derive(Clone, Debug, Default)]
pub struct GraphIr {
    pub values: Vec<ValueDesc>,
    pub nodes: Vec<OpNode>,
    pub graph_outputs: Vec<ValueId>,
    pub overlay_rev: u32,
}

impl GraphIr {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_external(
        &mut self,
        name: impl Into<String>,
        elems: usize,
        format: QuantFormat,
    ) -> ValueId {
        let id = ValueId(self.values.len());
        self.values.push(ValueDesc {
            id,
            name: name.into(),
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
        let id = ValueId(self.values.len());
        self.values.push(ValueDesc {
            id,
            name: name.into(),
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
    pub fingerprint: u128,
    pub hw: HwProfile,
    pub phase: ExecPhase,
    pub overlay_rev: u32,
    pub original_op_count: usize,
    pub fused_op_count: usize,
    pub steps: Vec<ScheduledStep>,
    pub memory: MemoryPlan,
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

/// Deterministic 128-bit FNV-1a content fingerprint over the compilation inputs.
fn fingerprint_plan(
    ir: &GraphIr,
    hw: HwProfile,
    phase: ExecPhase,
    placement: Option<&Place>,
) -> u128 {
    let mut h: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013B;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u128;
            h = h.wrapping_mul(PRIME);
        }
    };
    mix(hw.caps().name.as_bytes());
    mix(&(phase.active_tokens() as u64).to_le_bytes());
    mix(&(phase.ctx_len() as u64).to_le_bytes());
    mix(&[u8::from(phase.is_speculative())]);
    mix(&ir.overlay_rev.to_le_bytes());
    for v in &ir.values {
        mix(&(v.elems as u64).to_le_bytes());
        mix(&v.format.bits_per_elem().to_bits().to_le_bytes());
        mix(&[u8::from(v.external)]);
    }
    for n in &ir.nodes {
        mix(format!("{:?}", n.op).as_bytes());
        for inp in &n.inputs {
            mix(&(inp.0 as u64).to_le_bytes());
        }
        for out in &n.outputs {
            mix(&(out.0 as u64).to_le_bytes());
        }
        if let (OpKind::RouteExpert(e), Some(pi)) = (&n.op, placement) {
            if let Some(d) = pi.device(*e) {
                mix(&(d.0 as u64).to_le_bytes());
            }
        }
    }
    h
}

/// Integrated Hanzo Graph Compiler with content-addressed compiled-plan cache.
#[derive(Default)]
pub struct GraphCompiler {
    cache: Mutex<HashMap<u128, CompiledPlan>>,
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
        let fp = fingerprint_plan(ir, hw, phase, placement);
        if let Some(hit) = self.cache.lock().unwrap().get(&fp).cloned() {
            return Ok((hit, true));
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
        let moe_sched = hw.select_moe_schedule(phase, max_experts, distinct_devices);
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

        let plan = CompiledPlan {
            fingerprint: fp,
            hw,
            phase,
            overlay_rev: ir.overlay_rev,
            original_op_count: ir.nodes.len(),
            fused_op_count: steps.len(),
            steps,
            memory,
            graph_capture_safe: hw.caps().supports_graph_capture && distinct_devices == 1,
        };
        self.cache.lock().unwrap().insert(fp, plan.clone());
        Ok((plan, false))
    }

    pub fn cached_plans(&self) -> usize {
        self.cache.lock().unwrap().len()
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
}
