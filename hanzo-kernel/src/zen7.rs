//! Canonical Zen 7 GPU DSL kernel namespace.
//!
//! Organizes every fused Zen 7 kernel into orthogonal capability axes while keeping
//! `crate::zen6` intact for backward compatibility with existing callers and lowering manifests:
//!
//! - [`hyper`]: Multi-stream Hyper-Connections (`hyper_rms_norm`, `hyper_mean`, `hyper_silu_div`,
//!   `hyper_split_silu_inj`, `hyper_combine`, `hyper_combine_gated`).
//! - [`attention`]: Partial NeoX RoPE + QK-Norm, gated attention output, QSA/LSA indexing & DFlash2.
//! - [`recurrence`]: Gated DeltaNet scan, conv1d step, and fused 128-dim decode mixer.
//! - [`moe`]: Router softmax/top-k, binning, SwiGLU merged, weighted combine, and CSR-grouped MoE GEMMs.
//! - [`memory`]: PLE n-gram hashing, gating, dilated conv, and FP8 MVCC overlay gather.
//! - [`quant`]: Ternary/PQ2/PTQ1/FWHT/MMQ quantization primitives.

pub use crate::zen6::{
    gdn_decode_mixer_128, gdn_decode_mixer_128_run, hyper_combine, hyper_combine_gated,
    hyper_combine_gated_run, hyper_combine_run, hyper_mean, hyper_mean_run, hyper_rms_norm,
    hyper_rms_norm_run, hyper_silu_div, hyper_silu_div_run, hyper_split_silu_inj,
    hyper_split_silu_inj_run, moe_bin_count_prefix, moe_bin_count_prefix_run, moe_bin_scatter,
    moe_bin_scatter_run, moe_route_f32_dsl, moe_route_run, moe_swiglu_merged,
    moe_swiglu_merged_run, moe_weighted_combine, moe_weighted_combine_run, mul_sigmoid,
    mul_sigmoid_run, qk_norm_partial_rope, qk_norm_partial_rope_run,
};

/// Multi-stream Hyper-Connections DSL kernels.
pub mod hyper {
    pub use crate::zen6::{
        hyper_combine, hyper_combine_gated, hyper_combine_gated_run, hyper_combine_run, hyper_mean,
        hyper_mean_run, hyper_rms_norm, hyper_rms_norm_run, hyper_silu_div, hyper_silu_div_run,
        hyper_split_silu_inj, hyper_split_silu_inj_run,
    };
}

/// Partial-RoPE QK-Norm, gated attention, and QSA/LSA sparse-attention DSL kernels.
pub mod attention {
    pub use crate::attn;
    pub use crate::dflash2_qsa;
    pub use crate::flash;
    pub use crate::rope;
    pub use crate::zen6::{
        mul_sigmoid, mul_sigmoid_run, qk_norm_partial_rope, qk_norm_partial_rope_run,
    };
}

/// Linear-attention Gated DeltaNet recurrence DSL kernels.
pub mod recurrence {
    pub use crate::gdn::*;
    pub use crate::zen6::{gdn_decode_mixer_128, gdn_decode_mixer_128_run};
}

/// Sparse MoE routing, binning, grouped execution, and weighted-combine DSL kernels.
pub mod moe {
    pub use crate::grouped_q4k;
    pub use crate::moe_grouped;
    pub use crate::route;
    pub use crate::zen6::{
        moe_bin_count_prefix, moe_bin_count_prefix_run, moe_bin_scatter, moe_bin_scatter_run,
        moe_route_f32_dsl, moe_route_run, moe_swiglu_merged, moe_swiglu_merged_run,
        moe_weighted_combine, moe_weighted_combine_run,
    };
}

/// Programmable PLE n-gram / EngramEdit / MoDE overlay DSL kernels.
pub mod memory {
    pub use crate::ple_ngram::*;
}

/// Quantization, ternary/PQ2, Hadamard rotation, and MMQ DSL kernels.
pub mod quant {
    pub use crate::fwht;
    pub use crate::mmq;
    pub use crate::packed;
    pub use crate::pq2_pack17;
    pub use crate::quant as core;
    pub use crate::ternary;
}

/// Vision Transformer (ViT) M-RoPE, Spatial PatchMerger, tile-diff/delta-tile merge, delta M-RoPE, sparse delta SDPA, 2D spatial window delta SDPA, sparse delta MLP (`F32`, packed `F16`, exact GGUF `Q4_0`, native FP16 `simdgroup_half8x8` TC), and packed `F16` SDPA kernels.
pub mod vision {
    pub use crate::vision::*;
    pub use crate::vision_delta::*;
    pub use crate::vision_delta_fp16_fast::*;
    pub use crate::vision_delta_mlp::*;
    pub use crate::vision_delta_mlp_quant::*;
    pub use crate::vision_delta_mrope::*;
    pub use crate::vision_delta_sdpa::*;
    pub use crate::vision_delta_window_sdpa::*;
    pub use crate::vision_lower::*;
    pub use crate::vision_tile_diff::*;
}

/// Fused Audio NLMS AEC + DTD, STFT + Mel filterbank + log10/ln/dB, & spectral denoise/VAD front-end DSL kernels.
pub mod audio {
    pub use crate::audio_aec::*;
    pub use crate::audio_denoise::*;
    pub use crate::audio_lower::*;
}
