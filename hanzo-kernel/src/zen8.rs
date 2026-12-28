//! Canonical Zen 8 GPU DSL kernel namespace.
//!
//! Composes the orthogonal capability axes of [`crate::zen7`] with the integrated
//! hardware-aware [`crate::compiler`] and device-placement [`crate::island`] runtime
//! so Zen 8 models share one minimal, zero-duplication kernel lowering stack across
//! CUDA, ROCm, Metal, Vulkan (RDNA 2/3.5/desktop), and AMD XDNA2 NPU targets.

pub use crate::compiler::{
    CompiledPlan, ExecPhase, GraphCompiler, GraphIr, HwCaps, HwProfile, MoeSchedule, OpKind,
    QuantFormat, StateEffect, StateKind,
};
pub use crate::graph_contract::{
    GraphCaptureAudit, GraphNodeSpec, GraphViolation, NativeGraphContract, NativeGraphKind,
};
pub use crate::island;
pub use crate::zen7::{
    attention, gdn_decode_mixer_128, gdn_decode_mixer_128_run, hyper, hyper_combine,
    hyper_combine_gated, hyper_combine_gated_run, hyper_combine_run, hyper_mean, hyper_mean_run,
    hyper_rms_norm, hyper_rms_norm_run, hyper_silu_div, hyper_silu_div_run, hyper_split_silu_inj,
    hyper_split_silu_inj_run, memory, moe, moe_bin_count_prefix, moe_bin_count_prefix_run,
    moe_bin_scatter, moe_bin_scatter_run, moe_route_f32_dsl, moe_route_run, moe_swiglu_merged,
    moe_swiglu_merged_run, moe_weighted_combine, moe_weighted_combine_run, mul_sigmoid,
    mul_sigmoid_run, qk_norm_partial_rope, qk_norm_partial_rope_run, quant, recurrence,
};
