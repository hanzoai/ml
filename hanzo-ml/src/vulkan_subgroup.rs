//! Which plane-32 canonical DSL artifacts may also run on 8- and 16-lane planes.
//!
//! Every `hanzo-ml` canonical DSL dispatch resolves an artifact by subgroup width: `*_p64` on a
//! 64-lane plane, the plain (plane-32) build on 32 lanes, and a bail otherwise. A device whose
//! compute plane is 8 or 16 lanes (Mali, Mesa lavapipe, Intel Arc before size-control pinning)
//! executes the plane-32 SPIR-V on a narrower plane. Only kernels written to read the plane width
//! at run time are valid there; kernels laid out for a 32-lane plane are not.
//!
//! The allowlist below names the plane-32 kernels proven width-independent: scratch sized for the
//! narrowest plane (`CUBE_DIM / 8` slots) summed over `CUBE_DIM / PLANE_DIM` planes, with every
//! other step element-independent. Each is held against the CPU in
//! `hanzo-ml/tests/vulkan_differential_parity.rs` (`HANZO_VK_ALLOW_CPU=1` selects lavapipe).
//! Anything not listed declines on 8/16 lanes exactly as before narrow planes were accepted, so
//! callers fall back to the CPU path.

/// Plane-32 canonical DSL artifacts that also run correctly on 8- and 16-lane planes.
pub const NARROW_PLANE_ALLOWLIST: &[&str] = &[
    "gdn_decode_mixer_128_f32",
    "qsa_index_score_f32",
    "qsa_sparse_prefill_f32",
];

/// Whether a plane-32 canonical DSL artifact may be dispatched on 8- or 16-lane planes.
pub fn vk_dsl_narrow_ok(artifact: &str) -> bool {
    NARROW_PLANE_ALLOWLIST.contains(&artifact)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_holds_the_three_fixed_kernels() {
        assert!(vk_dsl_narrow_ok("gdn_decode_mixer_128_f32"));
        assert!(vk_dsl_narrow_ok("qsa_index_score_f32"));
        assert!(vk_dsl_narrow_ok("qsa_sparse_prefill_f32"));
    }

    #[test]
    fn allowlist_excludes_fixed_plane_artifacts() {
        for art in [
            "mul_sigmoid_f32",
            "hyper_rms_norm_f32",
            "qk_norm_partial_rope_f32",
            "moe_route_f32",
            "moe_bin_count_prefix_u32",
            "moe_bin_scatter_u32",
            "moe_swiglu_merged_f32",
            "moe_weighted_combine_f32",
            "hyper_mean_f32",
            "hyper_combine_f32",
            "hyper_combine_gated_f32",
            "hyper_silu_div_f32",
            "hyper_split_silu_inj_f32",
            "dflash2_block_conv_f32",
            "dflash2_topk_f32",
            "dflash2_greedy_walk_f32",
            "qsa_topk_expand_f32",
            "qsa_gather_paged_kv_f32",
            "qsa_gather_paged_kv_fp8_f32",
            "gdn_scan_trail_io_k128_v128_f32",
            "gdn_scan_trail_io_k64_v64_f32",
            "ple_ngram_hash_u32",
            "ple_gate_norm_f32",
            "ple_dilated_conv_silu_add_f32",
            "ple_fp8_gather_overlay_f32",
            "moe_afq_gate_up_silu_f32",
            "moe_afq_down_weighted_f32",
            "moe_afq_grouped_proj_f32",
            "moe_grouped_pq2_0_f32",
            "moe_grouped_q4k_f32",
            "moe_mxfp4_grouped_proj_f32",
        ] {
            assert!(
                !vk_dsl_narrow_ok(art),
                "{art} is off the narrow-plane allowlist"
            );
        }
    }

    #[test]
    fn allowlist_is_unique_and_sorted() {
        let mut sorted = NARROW_PLANE_ALLOWLIST.to_vec();
        sorted.sort();
        for w in sorted.windows(2) {
            assert!(w[0] < w[1], "allowlist entries are unique and sorted");
        }
    }
}
