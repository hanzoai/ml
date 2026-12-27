//! Canonical Zen 7 operator & composable runtime toolkit in `hanzo-ml`.
//!
//! Unifies every Zen 7 fused DSL operator, GDN recurrence, PLE / EngramEdit / MoDE programmable
//! memory overlay, QSA/LSA sparse attention, zero-materialization low-rank + sparse residual,
//! and resident weight registry under `hanzo_ml::zen7`.
//!
//! Backward compatibility: `hanzo_ml::zen6` remains intact so existing `hanzo-engine` callers
//! continue compiling unchanged while new Zen 7 code imports `hanzo_ml::zen7` directly.

use std::sync::OnceLock;

pub use crate::zen::{attention, generation, hyper, memory, moe, quant, recurrence, residual};
pub use crate::zen6::{
    try_gdn_decode_mixer_128, try_hyper_combine, try_hyper_combine_gated, try_hyper_mean,
    try_hyper_rms_norm, try_hyper_silu_div, try_hyper_split_silu_inj, try_moe_bin_ids,
    try_moe_route, try_moe_swiglu_merged, try_moe_weighted_combine, try_mul_sigmoid,
    try_qk_norm_partial_rope, zen6_dsl_enabled,
};

/// Returns `true` unless `HANZO_ZEN7_DSL`, `ML_ZEN7_DSL`, `HANZO_ZEN6_DSL`, or `ML_ZEN6_DSL`
/// disables fused Zen DSL kernels (`"0"`, `"false"`, `"legacy"`, `"off"`).
#[inline]
pub fn zen7_dsl_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let val = std::env::var("HANZO_ZEN7_DSL")
            .or_else(|_| std::env::var("ML_ZEN7_DSL"))
            .ok();
        if let Some(v) = val {
            return !matches!(
                v.trim(),
                "0" | "false" | "FALSE" | "legacy" | "LEGACY" | "off" | "OFF"
            );
        }
        zen6_dsl_enabled()
    })
}

/// Canonical capability matrix for Zen 7.
pub const ZEN7_CAPABILITIES: generation::ZenCapabilities =
    generation::ZenGeneration::Zen7.capabilities();

/// Composable descriptor of a Zen 7 model instance separating orthogonal axes:
/// immutable foundation, behavioral/capability delta, programmable memory banks,
/// recurrence depth, and numerical format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Zen7Composition {
    pub profile: generation::ZenProfile,
    pub format: generation::ZenExecutionFormat,
    pub num_streams: usize,
    pub max_recurrence_passes: usize,
    pub default_recurrence_passes: usize,
    pub has_ple_memory: bool,
    pub has_qsa_indexer: bool,
}

impl Default for Zen7Composition {
    fn default() -> Self {
        Self {
            profile: generation::ZenProfile::General,
            format: generation::ZenExecutionFormat::Auto,
            num_streams: 4,
            max_recurrence_passes: 3,
            default_recurrence_passes: 1,
            has_ple_memory: true,
            has_qsa_indexer: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen7_default_composition_has_expected_axes() {
        let comp = Zen7Composition::default();
        assert_eq!(comp.num_streams, 4);
        assert_eq!(comp.default_recurrence_passes, 1);
        assert!(comp.has_ple_memory);
        assert!(comp.has_qsa_indexer);
        assert!(ZEN7_CAPABILITIES.hyper_connections);
        assert!(ZEN7_CAPABILITIES.mode_programmable_memory);
        assert!(ZEN7_CAPABILITIES.compressed_deltas);
        assert!(ZEN7_CAPABILITIES.loop_in_middle_recurrence);
    }

    #[test]
    fn zen7_orthogonal_axes_vary_independently() {
        use generation::{ZenExecutionFormat, ZenGeneration, ZenProfile};
        assert_eq!(ZEN7_CAPABILITIES, ZenGeneration::Zen7.capabilities());

        let base = Zen7Composition::default();
        assert!(base.default_recurrence_passes >= 1);
        assert!(base.default_recurrence_passes <= base.max_recurrence_passes);

        // Profile axis and execution format axis are strictly orthogonal.
        let profiles = [
            ZenProfile::General,
            ZenProfile::Coder,
            ZenProfile::Cyber,
            ZenProfile::Mini,
            ZenProfile::Science,
            ZenProfile::Custom("legal".into()),
        ];
        let formats = [
            ZenExecutionFormat::Auto,
            ZenExecutionFormat::Bf16,
            ZenExecutionFormat::Fp8,
            ZenExecutionFormat::Nvfp4,
            ZenExecutionFormat::Gguf,
            ZenExecutionFormat::Pq2,
            ZenExecutionFormat::Ptq1,
            ZenExecutionFormat::MixedPrecision,
            ZenExecutionFormat::Mlx,
        ];
        for prof in &profiles {
            for &fmt in &formats {
                let comp = Zen7Composition {
                    profile: prof.clone(),
                    format: fmt,
                    ..base.clone()
                };
                assert_eq!(&comp.profile, prof);
                assert_eq!(comp.format, fmt);
                assert_eq!(comp.num_streams, base.num_streams);
                assert_eq!(comp.has_ple_memory, base.has_ple_memory);
                assert_eq!(comp.has_qsa_indexer, base.has_qsa_indexer);
            }
        }
    }
}
