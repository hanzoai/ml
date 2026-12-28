//! Canonical Zen 8 operator & composable runtime toolkit in `hanzo-ml`.
//!
//! Composes every orthogonal axis of [`crate::zen7`] and [`crate::zen`] without
//! duplicating dispatch glue, separating foundation weights, compressed residuals,
//! programmable memory banks, and hardware-specialized execution schedules.

pub use crate::zen::{attention, generation, hyper, memory, moe, quant, recurrence, residual};
pub use crate::zen7::{
    try_gdn_decode_mixer_128, try_hyper_combine, try_hyper_combine_gated, try_hyper_mean,
    try_hyper_rms_norm, try_hyper_silu_div, try_hyper_split_silu_inj, try_moe_bin_ids,
    try_moe_route, try_moe_swiglu_merged, try_moe_weighted_combine, try_mul_sigmoid,
    try_qk_norm_partial_rope, zen7_dsl_enabled, Zen7Composition,
};

/// Canonical capability matrix for Zen 8.
pub const ZEN8_CAPABILITIES: generation::ZenCapabilities =
    generation::ZenGeneration::Zen8.capabilities();

/// Composable descriptor of a Zen 8 model instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Zen8Composition {
    pub base: Zen7Composition,
    pub ttt_e2e_enabled: bool,
    pub nullspace_edit_enabled: bool,
}

impl Default for Zen8Composition {
    fn default() -> Self {
        Self {
            base: Zen7Composition::default(),
            ttt_e2e_enabled: true,
            nullspace_edit_enabled: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen8_default_composition_composes_orthogonally() {
        let comp = Zen8Composition::default();
        assert_eq!(comp.base.num_streams, 4);
        assert!(comp.ttt_e2e_enabled);
        assert!(comp.nullspace_edit_enabled);
        assert!(ZEN8_CAPABILITIES.mode_programmable_memory);
        assert!(ZEN8_CAPABILITIES.hyper_connections);
    }

    #[test]
    fn zen8_monotonic_superset_of_zen7_and_orthogonal_axes() {
        use crate::zen7::ZEN7_CAPABILITIES;
        use generation::{ZenExecutionFormat, ZenGeneration, ZenProfile};

        assert_eq!(ZEN8_CAPABILITIES, ZenGeneration::Zen8.capabilities());
        assert_eq!(ZEN8_CAPABILITIES, ZEN7_CAPABILITIES);
        assert!(ZenGeneration::Zen8 > ZenGeneration::Zen7);

        // Changing Zen8-specific continual-adaptation axes preserves the Zen7 foundation orthogonally.
        let mut comp = Zen8Composition::default();
        comp.base.profile = ZenProfile::Coder;
        comp.base.format = ZenExecutionFormat::Pq2;
        comp.ttt_e2e_enabled = false;
        assert_eq!(comp.base.profile, ZenProfile::Coder);
        assert_eq!(comp.base.format, ZenExecutionFormat::Pq2);
        assert!(!comp.ttt_e2e_enabled);
        assert!(comp.nullspace_edit_enabled);
        assert!(comp.base.has_ple_memory && comp.base.has_qsa_indexer);
    }
}
