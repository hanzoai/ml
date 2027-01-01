//! 18-target planner, host `RGBA8` / `F16` weight packing helpers, GPU launchers, exact CPU
//! oracles, and offline CUDA/HIP/Metal/WGSL lowering for [`crate::vision_delta_patch_embed`].

use super::{
    vision_delta_patch_embed_blk_shared_bytes, vision_delta_patch_embed_f32,
    vision_delta_patch_embed_f32_blk, vision_delta_patch_embed_rgba8,
    vision_delta_patch_embed_rgba8_blk, vision_raw_rgba8_tile_diff_mask,
    vision_raw_rgba8_tile_diff_mask_blk, vision_raw_rgba8_tile_diff_mask_blk_shared_bytes,
    VISION_PATCH_EMBED_META_LEN, VISION_PATCH_EMBED_PARAMS_LEN, VISION_RAW_DIFF_META_LEN,
};
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::VisionGridThw;
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Output token layout mode for sparse dirty-only patch embedding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaPatchEmbedIoMode {
    /// Write compact `[n_dirty_tiles * unit, d_model]`.
    Compact = 0,
    /// Scatter into persistent `[n_full, d_model]` in merged macro-tile order (`tile_id * unit + sub`).
    ScatterFullMerged = 1,
    /// Scatter into persistent `[n_full, d_model]` in spatial raster order (`(ti*H + py)*W + px`).
    ScatterFullRaster = 2,
    /// Embed all `n_tiles * unit` patches sequentially in merged order (Frame 0 / full-frame baseline).
    AllTilesMerged = 3,
}

/// Optional 2D positional embedding addition fused into patch-embed epilogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaPatchEmbedPosMode {
    /// No positional embedding added (bias only).
    None = 0,
    /// Add learned 2D pos-embed stored in `bias_pos[d_model + raster_tok * d_model + col]`.
    Learned2D = 1,
    /// Add on-the-fly 2D sinusoidal `(sin/cos(py), sin/cos(px))` embedding scaled by `pos_scale`.
    Sinusoidal2D = 2,
}

/// Tile shape `(bm, bn, nt)` for [`vision_delta_patch_embed_rgba8_blk`] / [`vision_delta_patch_embed_f32_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionDeltaPatchEmbedTile {
    pub bm: usize,
    pub bn: usize,
    pub nt: usize,
}

/// Host configuration for sparse dirty-only raw-frame patch embedding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionDeltaPatchEmbedConfig {
    pub patch_size: usize,
    pub d_model: usize,
    pub merge_size: usize,
    pub has_bias: bool,
    pub pos_mode: VisionDeltaPatchEmbedPosMode,
    pub io_mode: VisionDeltaPatchEmbedIoMode,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub pos_scale: f32,
}

impl VisionDeltaPatchEmbedConfig {
    /// Canonical Zen 6 Nano (`14×14×3 = 588 -> 768`, `2×2` macro-tiles, Qwen/CLIP norm).
    pub fn zen6_nano_14(io_mode: VisionDeltaPatchEmbedIoMode, pos_mode: VisionDeltaPatchEmbedPosMode) -> Self {
        Self {
            patch_size: 14,
            d_model: 768,
            merge_size: 2,
            has_bias: true,
            pos_mode,
            io_mode,
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.26130258, 0.27577711],
            pos_scale: 1.0,
        }
    }

    /// Canonical Zen 7 (`16×16×3 = 768 -> 1024`, `2×2` macro-tiles, `[-1, 1]` SigLIP norm).
    pub fn zen7_16(io_mode: VisionDeltaPatchEmbedIoMode, pos_mode: VisionDeltaPatchEmbedPosMode) -> Self {
        Self {
            patch_size: 16,
            d_model: 1024,
            merge_size: 2,
            has_bias: true,
            pos_mode,
            io_mode,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            pos_scale: 1.0,
        }
    }

    #[inline]
    pub const fn k_patch(&self) -> usize {
        self.patch_size * self.patch_size * 3
    }

    /// Pack normalization parameters `[scale_r, scale_g, scale_b, off_r, off_g, off_b, pos_scale]`.
    /// For `rgba8 = true`, folds `/ 255.0` directly into `scale_c` (1 single FMA per channel!).
    pub fn pack_params(&self, rgba8: bool) -> [f32; VISION_PATCH_EMBED_PARAMS_LEN] {
        let denom = if rgba8 { 255.0f32 } else { 1.0f32 };
        [
            1.0 / (denom * self.std[0]),
            1.0 / (denom * self.std[1]),
            1.0 / (denom * self.std[2]),
            -self.mean[0] / self.std[0],
            -self.mean[1] / self.std[1],
            -self.mean[2] / self.std[2],
            self.pos_scale,
        ]
    }

    /// Pack metadata header (`10` `u32` words).
    pub fn pack_meta(&self, n_dirty_tiles: usize, grid: VisionGridThw) -> [u32; VISION_PATCH_EMBED_META_LEN] {
        [
            n_dirty_tiles as u32,
            grid.h as u32,
            grid.w as u32,
            self.patch_size as u32,
            self.d_model as u32,
            self.merge_size.max(1) as u32,
            self.has_bias as u32,
            self.pos_mode as u32,
            self.io_mode as u32,
            (grid.w * self.patch_size) as u32,
        ]
    }

    /// Pack metadata header for [`vision_raw_rgba8_tile_diff_mask`] (`6` `u32` words, directly
    /// compatible with [`crate::vision_tile_diff::vision_dirty_mask_compact_blk`]!).
    pub fn pack_raw_diff_meta(&self, grid: VisionGridThw) -> [u32; VISION_RAW_DIFF_META_LEN] {
        [
            grid.merged_tokens(self.merge_size) as u32,
            grid.h as u32,
            grid.w as u32,
            self.patch_size as u32,
            self.merge_size.max(1) as u32,
            (grid.w * self.patch_size) as u32,
        ]
    }
}

/// Pack `[d_model, k_patch]` row-major `f32` Conv2D weights into K-pair transposed `2×f16/u32`
/// layout `[ceil(k_patch / 2), d_model]` (`2×` smaller weight footprint + 100% coalesced loads!).
pub fn pack_patch_embed_weights_f16(weight: &[f32], d_model: usize, k_patch: usize) -> Vec<u32> {
    assert_eq!(weight.len(), d_model * k_patch, "patch embed weight len mismatch");
    let k_pairs = k_patch.div_ceil(2);
    let mut out = vec![0u32; k_pairs * d_model];
    for kp in 0..k_pairs {
        let k0 = 2 * kp;
        for col in 0..d_model {
            let lo = half::f16::from_f32(weight[col * k_patch + k0]).to_bits() as u32;
            let hi = if k0 + 1 < k_patch {
                half::f16::from_f32(weight[col * k_patch + k0 + 1]).to_bits() as u32
            } else {
                0
            };
            out[kp * d_model + col] = lo | (hi << 16);
        }
    }
    out
}

/// Pack optional `bias: [d_model]` and optional learned `pos_embed: [n_full_patches, d_model]`
/// into one single `bias_pos` buffer (keeps explicit bindings strictly `7` = WebGPU-safe!).
pub fn pack_patch_embed_bias_pos(
    d_model: usize,
    bias: Option<&[f32]>,
    pos_embed: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; d_model];
    if let Some(b) = bias {
        assert_eq!(b.len(), d_model, "bias len mismatch");
        out.copy_from_slice(b);
    }
    if let Some(pe) = pos_embed {
        out.extend_from_slice(pe);
    }
    out
}

/// Recommended tile `(bm, bn, nt)` for [`vision_delta_patch_embed_rgba8_blk`] across all 18 targets.
pub fn recommended_patch_embed_tile(profile: &TargetProfile) -> VisionDeltaPatchEmbedTile {
    match profile.target {
        Target::Metal => VisionDeltaPatchEmbedTile { bm: 32, bn: 64, nt: 128 },
        Target::Cuda | Target::Rocm => VisionDeltaPatchEmbedTile { bm: 32, bn: 32, nt: 128 },
        Target::Vulkan | Target::WebGpu | Target::Cpu => VisionDeltaPatchEmbedTile { bm: 16, bn: 32, nt: 64 },
    }
}

pub fn vision_raw_rgba8_tile_diff_mask_blk_spec(nt: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_raw_rgba8_tile_diff_mask_blk",
        nt as u32,
        vision_raw_rgba8_tile_diff_mask_blk_shared_bytes(nt),
    )
}

pub fn vision_delta_patch_embed_blk_spec(name: &'static str, tile: VisionDeltaPatchEmbedTile, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d(name, tile.nt as u32, vision_delta_patch_embed_blk_shared_bytes(tile.bm, tile.bn, tgt))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaPatchEmbedTargetPlan {
    pub raw_diff_spec: LaunchSpec,
    pub patch_embed_rgba8_spec: LaunchSpec,
    pub patch_embed_f32_spec: LaunchSpec,
}

pub fn plan_vision_delta_patch_embed_for_profile(
    profile: &TargetProfile,
) -> Result<VisionDeltaPatchEmbedTargetPlan, LaunchValidationError> {
    let diff_nt = profile.recommended_norm_nt(128);
    let tile = recommended_patch_embed_tile(profile);
    let raw_diff_spec = vision_raw_rgba8_tile_diff_mask_blk_spec(diff_nt);
    let patch_embed_rgba8_spec = vision_delta_patch_embed_blk_spec("vision_delta_patch_embed_rgba8_blk", tile, profile.target);
    let patch_embed_f32_spec = vision_delta_patch_embed_blk_spec("vision_delta_patch_embed_f32_blk", tile, profile.target);
    profile.validate_launch(&raw_diff_spec)?;
    profile.validate_launch(&patch_embed_rgba8_spec)?;
    profile.validate_launch(&patch_embed_f32_spec)?;
    Ok(VisionDeltaPatchEmbedTargetPlan { raw_diff_spec, patch_embed_rgba8_spec, patch_embed_f32_spec })
}

/// Zero-round-trip GPU-resident launcher for [`vision_raw_rgba8_tile_diff_mask_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_raw_rgba8_tile_diff_mask_handles<R: Runtime>(
    client: &ComputeClient<R>,
    prev_rgba8_handle: &cubecl::server::Handle,
    curr_rgba8_handle: &cubecl::server::Handle,
    frame_pixels: usize,
    tile_l1_handle: &cubecl::server::Handle,
    dirty_mask_handle: &cubecl::server::Handle,
    n_tiles: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
) -> Result<(), LaunchValidationError> {
    if n_tiles == 0 { return Ok(()); }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_raw_rgba8_tile_diff_mask", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        unsafe {
            vision_raw_rgba8_tile_diff_mask::launch_unchecked::<R>(
                client, Grid::Static((n_tiles as u32).div_ceil(block).max(1), 1, 1), Block::new_1d(block),
                ArrayArg::from_raw_parts(prev_rgba8_handle.clone(), frame_pixels),
                ArrayArg::from_raw_parts(curr_rgba8_handle.clone(), frame_pixels),
                ArrayArg::from_raw_parts(tile_l1_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_mask_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_RAW_DIFF_META_LEN),
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        profile.validate_launch(&vision_raw_rgba8_tile_diff_mask_blk_spec(nt))?;
        unsafe {
            vision_raw_rgba8_tile_diff_mask_blk::launch_unchecked::<R>(
                client, Grid::Static(n_tiles as u32, 1, 1), Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(prev_rgba8_handle.clone(), frame_pixels),
                ArrayArg::from_raw_parts(curr_rgba8_handle.clone(), frame_pixels),
                ArrayArg::from_raw_parts(tile_l1_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_mask_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_RAW_DIFF_META_LEN),
                nt, profile.target,
            );
        }
    }
    Ok(())
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_patch_embed_rgba8_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_patch_embed_rgba8_handles<R: Runtime>(
    client: &ComputeClient<R>,
    frame_rgba8_handle: &cubecl::server::Handle,
    frame_pixels: usize,
    weight_f16_handle: &cubecl::server::Handle,
    weight_words: usize,
    bias_pos_handle: &cubecl::server::Handle,
    bias_pos_len: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    dirty_idx_len: usize,
    n_dirty_tiles: usize,
    hidden_out_handle: &cubecl::server::Handle,
    hidden_out_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    d_model: usize,
    merge_size: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 { return Ok(()); }
    let profile = TargetProfile::from_runtime(client);
    let (n_dirty_tokens, safe_dirty) = (n_dirty_tiles * merge_size * merge_size, dirty_idx_len.max(1));
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_patch_embed_rgba8", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let total = (n_dirty_tokens * d_model) as u32;
        unsafe {
            vision_delta_patch_embed_rgba8::launch_unchecked::<f32, R>(
                client, Grid::Static(total.div_ceil(block).max(1), 1, 1), Block::new_1d(block),
                ArrayArg::from_raw_parts(frame_rgba8_handle.clone(), frame_pixels),
                ArrayArg::from_raw_parts(weight_f16_handle.clone(), weight_words),
                ArrayArg::from_raw_parts(bias_pos_handle.clone(), bias_pos_len.max(1)),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(hidden_out_handle.clone(), hidden_out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), VISION_PATCH_EMBED_PARAMS_LEN),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_PATCH_EMBED_META_LEN),
            );
        }
    } else {
        let tile = recommended_patch_embed_tile(&profile);
        profile.validate_launch(&vision_delta_patch_embed_blk_spec("vision_delta_patch_embed_rgba8_blk", tile, profile.target))?;
        let (gx, gy) = (d_model.div_ceil(tile.bn).max(1) as u32, n_dirty_tokens.div_ceil(tile.bm).max(1) as u32);
        unsafe {
            vision_delta_patch_embed_rgba8_blk::launch_unchecked::<f32, R>(
                client, Grid::Static(gx, gy, 1), Block::new_1d(tile.nt as u32),
                ArrayArg::from_raw_parts(frame_rgba8_handle.clone(), frame_pixels),
                ArrayArg::from_raw_parts(weight_f16_handle.clone(), weight_words),
                ArrayArg::from_raw_parts(bias_pos_handle.clone(), bias_pos_len.max(1)),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(hidden_out_handle.clone(), hidden_out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), VISION_PATCH_EMBED_PARAMS_LEN),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_PATCH_EMBED_META_LEN),
                tile.bm, tile.bn, tile.nt, profile.target,
            );
        }
    }
    Ok(())
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_patch_embed_f32_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_patch_embed_f32_handles<R: Runtime>(
    client: &ComputeClient<R>,
    frame_f32_handle: &cubecl::server::Handle,
    frame_len: usize,
    weight_f16_handle: &cubecl::server::Handle,
    weight_words: usize,
    bias_pos_handle: &cubecl::server::Handle,
    bias_pos_len: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    dirty_idx_len: usize,
    n_dirty_tiles: usize,
    hidden_out_handle: &cubecl::server::Handle,
    hidden_out_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    d_model: usize,
    merge_size: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 { return Ok(()); }
    let profile = TargetProfile::from_runtime(client);
    let (n_dirty_tokens, safe_dirty) = (n_dirty_tiles * merge_size * merge_size, dirty_idx_len.max(1));
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_patch_embed_f32", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let total = (n_dirty_tokens * d_model) as u32;
        unsafe {
            vision_delta_patch_embed_f32::launch_unchecked::<f32, R>(
                client, Grid::Static(total.div_ceil(block).max(1), 1, 1), Block::new_1d(block),
                ArrayArg::from_raw_parts(frame_f32_handle.clone(), frame_len),
                ArrayArg::from_raw_parts(weight_f16_handle.clone(), weight_words),
                ArrayArg::from_raw_parts(bias_pos_handle.clone(), bias_pos_len.max(1)),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(hidden_out_handle.clone(), hidden_out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), VISION_PATCH_EMBED_PARAMS_LEN),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_PATCH_EMBED_META_LEN),
            );
        }
    } else {
        let tile = recommended_patch_embed_tile(&profile);
        profile.validate_launch(&vision_delta_patch_embed_blk_spec("vision_delta_patch_embed_f32_blk", tile, profile.target))?;
        let (gx, gy) = (d_model.div_ceil(tile.bn).max(1) as u32, n_dirty_tokens.div_ceil(tile.bm).max(1) as u32);
        unsafe {
            vision_delta_patch_embed_f32_blk::launch_unchecked::<f32, R>(
                client, Grid::Static(gx, gy, 1), Block::new_1d(tile.nt as u32),
                ArrayArg::from_raw_parts(frame_f32_handle.clone(), frame_len),
                ArrayArg::from_raw_parts(weight_f16_handle.clone(), weight_words),
                ArrayArg::from_raw_parts(bias_pos_handle.clone(), bias_pos_len.max(1)),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(hidden_out_handle.clone(), hidden_out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), VISION_PATCH_EMBED_PARAMS_LEN),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_PATCH_EMBED_META_LEN),
                tile.bm, tile.bn, tile.nt, profile.target,
            );
        }
    }
    Ok(())
}

/// Slice launcher for [`vision_raw_rgba8_tile_diff_mask_blk`].
pub fn try_vision_raw_rgba8_tile_diff_mask_run<R: Runtime>(
    client: &ComputeClient<R>,
    prev_rgba8: &[u32],
    curr_rgba8: &[u32],
    grid: VisionGridThw,
    cfg: &VisionDeltaPatchEmbedConfig,
    l1_threshold: f32,
) -> Result<(Vec<f32>, Vec<u32>), LaunchValidationError> {
    assert_eq!(prev_rgba8.len(), curr_rgba8.len());
    let n_tiles = grid.merged_tokens(cfg.merge_size);
    if n_tiles == 0 { return Ok((Vec::new(), Vec::new())); }
    let meta = cfg.pack_raw_diff_meta(grid);
    let (ph, ch, l1h, mh, prh, mth) = (
        client.create_from_slice(u32::as_bytes(prev_rgba8)),
        client.create_from_slice(u32::as_bytes(curr_rgba8)),
        client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles])),
        client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
        client.create_from_slice(f32::as_bytes(&[l1_threshold])),
        client.create_from_slice(u32::as_bytes(&meta)),
    );
    try_vision_raw_rgba8_tile_diff_mask_handles::<R>(client, &ph, &ch, curr_rgba8.len(), &l1h, &mh, n_tiles, &prh, &mth)?;
    Ok((
        f32::from_bytes(&client.read_one_unchecked(l1h)).to_vec(),
        u32::from_bytes(&client.read_one_unchecked(mh)).to_vec(),
    ))
}

/// Slice launcher for [`vision_delta_patch_embed_rgba8_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_patch_embed_rgba8_run<R: Runtime>(
    client: &ComputeClient<R>,
    frame_rgba8: &[u32],
    weight_f16: &[u32],
    bias_pos: &[f32],
    dirty_idx: &[u32],
    initial_hidden: Option<&[f32]>,
    grid: VisionGridThw,
    cfg: &VisionDeltaPatchEmbedConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    let n_tiles_total = grid.merged_tokens(cfg.merge_size);
    let n_dirty_tiles = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::AllTilesMerged => n_tiles_total, _ => dirty_idx.len() };
    let out_tokens = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::Compact => n_dirty_tiles * cfg.merge_size * cfg.merge_size, _ => grid.tokens() };
    let out_len = out_tokens * cfg.d_model;
    let init = initial_hidden.map(|s| { assert_eq!(s.len(), out_len); s.to_vec() }).unwrap_or_else(|| vec![0.0f32; out_len]);
    if n_dirty_tiles == 0 { return Ok(init); }
    let (params, meta, dummy) = (cfg.pack_params(true), cfg.pack_meta(n_dirty_tiles, grid), [0u32]);
    let idx_s = if dirty_idx.is_empty() { &dummy[..] } else { dirty_idx };
    let (fh, wh, bph, dh, oh, ph, mh) = (
        client.create_from_slice(u32::as_bytes(frame_rgba8)), client.create_from_slice(u32::as_bytes(weight_f16)),
        client.create_from_slice(f32::as_bytes(bias_pos)), client.create_from_slice(u32::as_bytes(idx_s)),
        client.create_from_slice(f32::as_bytes(&init)), client.create_from_slice(f32::as_bytes(&params)),
        client.create_from_slice(u32::as_bytes(&meta)),
    );
    try_vision_delta_patch_embed_rgba8_handles::<R>(
        client, &fh, frame_rgba8.len(), &wh, weight_f16.len(), &bph, bias_pos.len(),
        &dh, idx_s.len(), n_dirty_tiles, &oh, out_len, &ph, &mh, cfg.d_model, cfg.merge_size,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Slice launcher for [`vision_delta_patch_embed_f32_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_patch_embed_f32_run<R: Runtime>(
    client: &ComputeClient<R>,
    frame_f32: &[f32],
    weight_f16: &[u32],
    bias_pos: &[f32],
    dirty_idx: &[u32],
    initial_hidden: Option<&[f32]>,
    grid: VisionGridThw,
    cfg: &VisionDeltaPatchEmbedConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    let n_tiles_total = grid.merged_tokens(cfg.merge_size);
    let n_dirty_tiles = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::AllTilesMerged => n_tiles_total, _ => dirty_idx.len() };
    let out_tokens = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::Compact => n_dirty_tiles * cfg.merge_size * cfg.merge_size, _ => grid.tokens() };
    let out_len = out_tokens * cfg.d_model;
    let init = initial_hidden.map(|s| { assert_eq!(s.len(), out_len); s.to_vec() }).unwrap_or_else(|| vec![0.0f32; out_len]);
    if n_dirty_tiles == 0 { return Ok(init); }
    let (params, meta, dummy) = (cfg.pack_params(false), cfg.pack_meta(n_dirty_tiles, grid), [0u32]);
    let idx_s = if dirty_idx.is_empty() { &dummy[..] } else { dirty_idx };
    let (fh, wh, bph, dh, oh, ph, mh) = (
        client.create_from_slice(f32::as_bytes(frame_f32)), client.create_from_slice(u32::as_bytes(weight_f16)),
        client.create_from_slice(f32::as_bytes(bias_pos)), client.create_from_slice(u32::as_bytes(idx_s)),
        client.create_from_slice(f32::as_bytes(&init)), client.create_from_slice(f32::as_bytes(&params)),
        client.create_from_slice(u32::as_bytes(&meta)),
    );
    try_vision_delta_patch_embed_f32_handles::<R>(
        client, &fh, frame_f32.len(), &wh, weight_f16.len(), &bph, bias_pos.len(),
        &dh, idx_s.len(), n_dirty_tiles, &oh, out_len, &ph, &mh, cfg.d_model, cfg.merge_size,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Exact CPU `f32` reference oracle for [`vision_raw_rgba8_tile_diff_mask`].
pub fn vision_raw_rgba8_tile_diff_mask_ref(
    prev_rgba8: &[u32],
    curr_rgba8: &[u32],
    grid: VisionGridThw,
    cfg: &VisionDeltaPatchEmbedConfig,
    l1_threshold: f32,
) -> (Vec<f32>, Vec<u32>) {
    let (ps, m) = (cfg.patch_size, cfg.merge_size.max(1));
    let (mh, mw, n_tiles, frame_w_px) = (grid.h / m, grid.w / m, grid.merged_tokens(m), grid.w * ps);
    let (per_frame, tile_px) = (mh * mw, m * ps);
    let (mut l1, mut mask) = (vec![0.0f32; n_tiles], vec![0u32; n_tiles]);
    for tile_idx in 0..n_tiles {
        let (ti, rem) = (tile_idx / per_frame, tile_idx % per_frame);
        let (br, bc) = (rem / mw, rem % mw);
        let (y0, x0) = ((ti * grid.h + br * m) * ps, bc * m * ps);
        let mut acc = 0.0f32;
        for dy in 0..tile_px {
            for dx in 0..tile_px {
                let (p0, p1) = (prev_rgba8[(y0 + dy) * frame_w_px + x0 + dx], curr_rgba8[(y0 + dy) * frame_w_px + x0 + dx]);
                acc += ((p1 & 0xFF) as f32 - (p0 & 0xFF) as f32).abs()
                    + (((p1 >> 8) & 0xFF) as f32 - ((p0 >> 8) & 0xFF) as f32).abs()
                    + (((p1 >> 16) & 0xFF) as f32 - ((p0 >> 16) & 0xFF) as f32).abs();
            }
        }
        let mean_l1 = acc / (765.0 * (tile_px * tile_px) as f32);
        l1[tile_idx] = mean_l1;
        mask[tile_idx] = u32::from(mean_l1 > l1_threshold);
    }
    (l1, mask)
}

fn patch_sincos_2d_host(py: usize, px: usize, col: usize, d_model: usize, pos_scale: f32) -> f32 {
    let q = d_model / 4;
    if q == 0 || col >= 4 * q { return 0.0; }
    let (sector, idx) = (col / q, col % q);
    let freq = (-(idx as f32) * 9.2103404f32 / (q as f32)).exp();
    let coord = if sector < 2 { py as f32 } else { px as f32 };
    let angle = coord * freq;
    (if sector % 2 == 0 { angle.sin() } else { angle.cos() }) * pos_scale
}

/// Exact CPU `f32` Conv2D reference oracle for [`vision_delta_patch_embed_rgba8`] (against true `f32` weights!).
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_patch_embed_rgba8_ref(
    frame_rgba8: &[u32],
    weight_f32: &[f32],
    bias_pos: &[f32],
    dirty_idx: &[u32],
    initial_hidden: Option<&[f32]>,
    grid: VisionGridThw,
    cfg: &VisionDeltaPatchEmbedConfig,
) -> Vec<f32> {
    let (ps, m, dm, k_patch) = (cfg.patch_size, cfg.merge_size.max(1), cfg.d_model, cfg.k_patch());
    let (unit, mh, mw, frame_w_px) = (m * m, grid.h / m, grid.w / m, grid.w * ps);
    let (per_frame, n_tiles_total) = (mh * mw, grid.merged_tokens(m));
    let n_dirty = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::AllTilesMerged => n_tiles_total, _ => dirty_idx.len() };
    let out_tokens = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::Compact => n_dirty * unit, _ => grid.tokens() };
    let mut out = initial_hidden.map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0f32; out_tokens * dm]);
    let params = cfg.pack_params(true);
    for slot in 0..n_dirty {
        let tile_id = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::AllTilesMerged => slot, _ => dirty_idx[slot] as usize };
        let (ti, rem) = (tile_id / per_frame, tile_id % per_frame);
        let (br, bc) = (rem / mw, rem % mw);
        for sub in 0..unit {
            let (py, px) = (br * m + sub / m, bc * m + sub % m);
            let (y0, x0, raster_tok) = ((ti * grid.h + py) * ps, px * ps, (ti * grid.h + py) * grid.w + px);
            let out_tok = match cfg.io_mode {
                VisionDeltaPatchEmbedIoMode::Compact => slot * unit + sub,
                VisionDeltaPatchEmbedIoMode::ScatterFullRaster => raster_tok,
                _ => tile_id * unit + sub,
            };
            let mut patch = vec![0.0f32; k_patch];
            for k in 0..k_patch {
                let (pix, ch) = (k / 3, k % 3);
                let pw = frame_rgba8[(y0 + pix / ps) * frame_w_px + x0 + pix % ps];
                patch[k] = (((pw >> (ch * 8)) & 0xFF) as f32) * params[ch] + params[3 + ch];
            }
            for col in 0..dm {
                let wrow = &weight_f32[col * k_patch..(col + 1) * k_patch];
                let mut acc: f32 = patch.iter().zip(wrow).map(|(&a, &b)| a * b).sum();
                if cfg.has_bias { acc += bias_pos[col]; }
                match cfg.pos_mode {
                    VisionDeltaPatchEmbedPosMode::None => {}
                    VisionDeltaPatchEmbedPosMode::Learned2D => acc += bias_pos[dm + raster_tok * dm + col],
                    VisionDeltaPatchEmbedPosMode::Sinusoidal2D => acc += patch_sincos_2d_host(py, px, col, dm, cfg.pos_scale),
                }
                out[out_tok * dm + col] = acc;
            }
        }
    }
    out
}

/// Exact CPU `f32` Conv2D reference oracle for [`vision_delta_patch_embed_f32`].
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_patch_embed_f32_ref(
    frame_f32: &[f32],
    weight_f32: &[f32],
    bias_pos: &[f32],
    dirty_idx: &[u32],
    initial_hidden: Option<&[f32]>,
    grid: VisionGridThw,
    cfg: &VisionDeltaPatchEmbedConfig,
) -> Vec<f32> {
    let (ps, m, dm, k_patch) = (cfg.patch_size, cfg.merge_size.max(1), cfg.d_model, cfg.k_patch());
    let (unit, mh, mw, frame_w_px) = (m * m, grid.h / m, grid.w / m, grid.w * ps);
    let (per_frame, n_tiles_total) = (mh * mw, grid.merged_tokens(m));
    let n_dirty = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::AllTilesMerged => n_tiles_total, _ => dirty_idx.len() };
    let out_tokens = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::Compact => n_dirty * unit, _ => grid.tokens() };
    let mut out = initial_hidden.map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0f32; out_tokens * dm]);
    let params = cfg.pack_params(false);
    for slot in 0..n_dirty {
        let tile_id = match cfg.io_mode { VisionDeltaPatchEmbedIoMode::AllTilesMerged => slot, _ => dirty_idx[slot] as usize };
        let (ti, rem) = (tile_id / per_frame, tile_id % per_frame);
        let (br, bc) = (rem / mw, rem % mw);
        for sub in 0..unit {
            let (py, px) = (br * m + sub / m, bc * m + sub % m);
            let (y0, x0, raster_tok) = ((ti * grid.h + py) * ps, px * ps, (ti * grid.h + py) * grid.w + px);
            let out_tok = match cfg.io_mode {
                VisionDeltaPatchEmbedIoMode::Compact => slot * unit + sub,
                VisionDeltaPatchEmbedIoMode::ScatterFullRaster => raster_tok,
                _ => tile_id * unit + sub,
            };
            let mut patch = vec![0.0f32; k_patch];
            for k in 0..k_patch {
                let (pix, ch) = (k / 3, k % 3);
                patch[k] = frame_f32[((y0 + pix / ps) * frame_w_px + x0 + pix % ps) * 3 + ch] * params[ch] + params[3 + ch];
            }
            for col in 0..dm {
                let wrow = &weight_f32[col * k_patch..(col + 1) * k_patch];
                let mut acc: f32 = patch.iter().zip(wrow).map(|(&a, &b)| a * b).sum();
                if cfg.has_bias { acc += bias_pos[col]; }
                match cfg.pos_mode {
                    VisionDeltaPatchEmbedPosMode::None => {}
                    VisionDeltaPatchEmbedPosMode::Learned2D => acc += bias_pos[dm + raster_tok * dm + col],
                    VisionDeltaPatchEmbedPosMode::Sinusoidal2D => acc += patch_sincos_2d_host(py, px, col, dm, cfg.pos_scale),
                }
                out[out_tok * dm + col] = acc;
            }
        }
    }
    out
}

fn build_raw_diff_blk_def(mut builder: KernelBuilder, nt: usize, tgt: Target) -> KernelDefinition {
    let (ty_f32, ty_u32) = (f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (prev, curr, l1, mask, params, meta) = (
        builder.input_array(ty_u32).into(), builder.input_array(ty_u32).into(),
        builder.output_array(ty_f32).into(), builder.output_array(ty_u32).into(),
        builder.input_array(ty_f32).into(), builder.input_array(ty_u32).into(),
    );
    vision_raw_rgba8_tile_diff_mask_blk::expand(&mut builder.scope, prev, curr, l1, mask, params, meta, nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(nt as u32)).address_type(AddressType::U32).kernel_name("vision_raw_rgba8_tile_diff_mask_blk"))
}

fn build_patch_embed_rgba8_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, tile: VisionDeltaPatchEmbedTile, tgt: Target) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (F::as_type(&builder.scope), f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (frame, wt, bp, dirty, out, params, meta) = (
        builder.input_array(ty_u32).into(), builder.input_array(ty_u32).into(),
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(),
        builder.output_array(ty_f).into(), builder.input_array(ty_f32).into(), builder.input_array(ty_u32).into(),
    );
    vision_delta_patch_embed_rgba8_blk::expand::<F>(&mut builder.scope, frame, wt, bp, dirty, out, params, meta, tile.bm, tile.bn, tile.nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(tile.nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_patch_embed_rgba8_blk_f_{}", elem_entry_suffix::<F>())))
}

fn build_patch_embed_f32_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, tile: VisionDeltaPatchEmbedTile, tgt: Target) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (F::as_type(&builder.scope), f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (frame, wt, bp, dirty, out, params, meta) = (
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(),
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(),
        builder.output_array(ty_f).into(), builder.input_array(ty_f32).into(), builder.input_array(ty_u32).into(),
    );
    vision_delta_patch_embed_f32_blk::expand::<F>(&mut builder.scope, frame, wt, bp, dirty, out, params, meta, tile.bm, tile.bn, tile.nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(tile.nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_patch_embed_f32_blk_f_{}", elem_entry_suffix::<F>())))
}

pub fn lower_vision_raw_rgba8_tile_diff_cuda(arch: &CudaArchitecture, nt: usize) -> Result<String, String> {
    compile_cuda_definition(build_raw_diff_blk_def(new_cuda_builder(), nt, Target::Cuda), arch)
}
pub fn lower_vision_raw_rgba8_tile_diff_hip(arch: &AMDArchitecture, nt: usize) -> Result<String, String> {
    compile_hip_definition(build_raw_diff_blk_def(new_hip_builder(arch), nt, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_raw_rgba8_tile_diff_metal(nt: usize) -> Result<String, String> {
    compile_metal_definition(build_raw_diff_blk_def(new_metal_builder(), nt, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_raw_rgba8_tile_diff_wgsl(nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_raw_diff_blk_def(new_wgsl_builder(), nt, Target::WebGpu))
}
pub fn lower_vision_delta_patch_embed_rgba8_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_cuda_definition(build_patch_embed_rgba8_blk_def::<F>(new_cuda_builder(), tile, Target::Cuda), arch)
}
pub fn lower_vision_delta_patch_embed_rgba8_hip<F: Float + CubeElement>(arch: &AMDArchitecture, tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_hip_definition(build_patch_embed_rgba8_blk_def::<F>(new_hip_builder(arch), tile, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_patch_embed_rgba8_metal<F: Float + CubeElement>(tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_metal_definition(build_patch_embed_rgba8_blk_def::<F>(new_metal_builder(), tile, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_patch_embed_rgba8_wgsl<F: Float + CubeElement>(tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_wgsl_definition(build_patch_embed_rgba8_blk_def::<F>(new_wgsl_builder(), tile, Target::WebGpu))
}
pub fn lower_vision_delta_patch_embed_f32_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_cuda_definition(build_patch_embed_f32_blk_def::<F>(new_cuda_builder(), tile, Target::Cuda), arch)
}
pub fn lower_vision_delta_patch_embed_f32_hip<F: Float + CubeElement>(arch: &AMDArchitecture, tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_hip_definition(build_patch_embed_f32_blk_def::<F>(new_hip_builder(arch), tile, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_patch_embed_f32_metal<F: Float + CubeElement>(tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_metal_definition(build_patch_embed_f32_blk_def::<F>(new_metal_builder(), tile, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_patch_embed_f32_wgsl<F: Float + CubeElement>(tile: VisionDeltaPatchEmbedTile) -> Result<String, String> {
    compile_wgsl_definition(build_patch_embed_f32_blk_def::<F>(new_wgsl_builder(), tile, Target::WebGpu))
}
