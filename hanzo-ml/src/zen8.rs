//! Canonical Zen 8 operator & composable runtime toolkit in `hanzo-ml`.
//!
//! Composes every orthogonal axis of [`crate::zen7`] and [`crate::zen`] without
//! duplicating dispatch glue, separating foundation weights, compressed residuals,
//! programmable memory banks, and hardware-specialized execution schedules.

pub use crate::zen::{attention, generation, hyper, memory, moe, quant, recurrence, residual};
pub use crate::zen7::{
    try_gdn_decode_mixer_128, try_hyper_combine, try_hyper_combine_gated, try_hyper_mean,
    try_hyper_rms_norm, try_hyper_silu_div, try_hyper_split_silu_inj, try_moe_route,
    try_moe_weighted_combine, try_mul_sigmoid, try_qk_norm_partial_rope, zen7_dsl_enabled,
    Zen7Composition,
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
}
