//! Unified ZenLM generational model family (Zen 1 through Zen 7) organized as a composable
//! orthogonal toolkit in `hanzo-transformers`.
//!
//! ## Generational Organization
//! - [`zen1`]: Zen 1 (Qwen2 dense transformer backbone)
//! - [`zen2`]: Zen 2 (Qwen2 dense + Qwen2-MoE transition)
//! - [`zen3`]: Zen 3 (Qwen3 QK-Norm dense + Qwen3-VL multimodal)
//! - [`zen4`]: Zen 4 (Qwen3 dense + Qwen3-MoE + DeepSeek-V2/V3 MLA)
//! - [`zen5`]: Zen 5 (Qwen3-MoE + DeepSeek-V2/V3 MLA + MoDE)
//! - [`zen6`]: Zen 6 (Hyper-Connected Hybrid GDN + Gated Full Attention + PLE + Sparse MoE)
//! - [`zen7`]: Zen 7 (Immutable Zen 6-class foundation + EngramEdit/MoDE programmable memory +
//!   zero-materialization compressed behavioral/capability deltas + loop-in-middle recurrence)
//!
//! ## Composable Orthogonal Building Blocks
//! - [`blocks`]: Independent, differentiable, batch-general neural blocks (`HyperConnectionBranch`,
//!   `GatedDeltaNetBlock`, `GatedFullAttentionBlock`, `SparseMoeWithSharedBlock`,
//!   `PleNgramMemoryBlock`, `LoopRecurrenceMixer`, `Zen7ResidualBundle`).

pub mod blocks;

pub use hanzo_ml::zen::generation::{
    ZenCapabilities, ZenExecutionFormat, ZenGeneration, ZenProfile,
};

/// Zen 1 family (Qwen2-class dense transformers).
pub mod zen1 {
    pub use crate::models::quantized_qwen2 as quantized;
    pub use crate::models::qwen2::{Config, ModelForCausalLM};
    pub const GENERATION: super::ZenGeneration = super::ZenGeneration::Zen1;
}

/// Zen 2 family (Qwen2.5-class dense + sparse MoE transformers).
pub mod zen2 {
    pub use crate::models::quantized_qwen2 as quantized;
    pub use crate::models::qwen2::{Config as DenseConfig, ModelForCausalLM as DenseModel};
    pub use crate::models::qwen2_moe::{Config as MoeConfig, Model as MoeModel};
    pub const GENERATION: super::ZenGeneration = super::ZenGeneration::Zen2;
}

/// Zen 3 family (Qwen3-class QK-Norm dense & multimodal VL transformers).
pub mod zen3 {
    pub use crate::models::quantized_qwen3 as quantized;
    pub use crate::models::qwen3::{Config, ModelForCausalLM};
    pub use crate::models::qwen3_vl as vl;
    pub const GENERATION: super::ZenGeneration = super::ZenGeneration::Zen3;
}

/// Zen 4 family (Qwen3 dense, Qwen3-MoE, and DeepSeek-V2/V3 MLA architectures).
pub mod zen4 {
    pub use crate::models::deepseek2::{DeepSeekV2 as MlaModel, DeepSeekV2Config as MlaConfig};
    pub use crate::models::quantized_qwen3 as quantized_dense;
    pub use crate::models::quantized_qwen3_moe as quantized_moe;
    pub use crate::models::qwen3::{Config as DenseConfig, ModelForCausalLM as DenseModel};
    pub use crate::models::qwen3_moe::{Config as MoeConfig, ModelForCausalLM as MoeModel};
    pub const GENERATION: super::ZenGeneration = super::ZenGeneration::Zen4;
}

/// Zen 5 family (Sparse MoE + MLA + MoDE routing).
pub mod zen5 {
    pub use crate::models::deepseek2::{DeepSeekV2 as MlaModel, DeepSeekV2Config as MlaConfig};
    pub use crate::models::quantized_qwen3_moe as quantized;
    pub use crate::models::qwen3_moe::{Config as MoeConfig, ModelForCausalLM as MoeModel};
    pub use hanzo_ml::zen::memory::{ModeBankRegistry, ModeMemoryBank, SparseMemoryOverlay};
    pub const GENERATION: super::ZenGeneration = super::ZenGeneration::Zen5;
}

/// Zen 6 family (Hyper-Connected Hybrid GDN + Gated Full Attention + PLE + Sparse MoE).
pub mod zen6 {
    pub use crate::models::zen7::{
        Config, Zen7Cache as Cache, Zen7ForwardOptions as ForwardOptions, Zen7Model as Model,
    };
    pub const GENERATION: super::ZenGeneration = super::ZenGeneration::Zen6;
}

/// Zen 7 family (Immutable foundation + EngramEdit/MoDE + compressed residuals + loop recurrence).
pub mod zen7 {
    pub use crate::models::zen7::*;
    pub const GENERATION: super::ZenGeneration = super::ZenGeneration::Zen7;
}
