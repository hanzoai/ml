//! 18-target planner, adaptive GPU/host launchers, exact CPU dequantized oracles, and cross-backend
//! offline lowering for [`crate::vision_delta_mlp_quant`].

use super::{
    vision_delta_down_scatter_f16, vision_delta_down_scatter_f16_blk,
    vision_delta_down_scatter_q4_0, vision_delta_down_scatter_q4_0_blk,
    vision_delta_down_scatter_quant_blk_shared_bytes, vision_delta_ln_up_act_f16,
    vision_delta_ln_up_act_f16_blk, vision_delta_ln_up_act_q4_0, vision_delta_ln_up_act_q4_0_blk,
    vision_delta_ln_up_act_quant_blk_shared_bytes, Q4_0_BLOCK_SIZE,
};
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision_delta_mlp::{
    vision_delta_down_scatter_ref, vision_delta_ln_up_act_ref, VisionDeltaMlpConfig,
    VisionDeltaMlpTile, VISION_DELTA_DOWN_META_LEN, VISION_DELTA_LN_UP_META_LEN,
};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Weight quantization format for sparse Delta-ViT MLP kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaMlpQuantFormat {
    /// IEEE-754 binary16 packed `2×f16` per `u32` (`2.00 B/weight`, `2.00×` smaller than `F32`).
    F16 = 0,
    /// Symmetric 4-bit `Q4_0` (`f16` scale + 16 packed `u4` nibbles centered at `-8`, `18 B/32w`, `7.11×`).
    Q4_0 = 1,
}

impl VisionDeltaMlpQuantFormat {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self { Self::F16 => "F16", Self::Q4_0 => "Q4_0" }
    }
    #[inline]
    pub const fn bits_per_weight(self) -> f64 {
        match self { Self::F16 => 16.0, Self::Q4_0 => 4.5 }
    }
    #[inline]
    pub const fn compression_vs_f32(self) -> f64 { 32.0 / self.bits_per_weight() }
    #[inline]
    pub const fn packed_u32_len(self, rows: usize, k: usize) -> usize {
        match self {
            Self::F16 => k.div_ceil(2) * rows,
            Self::Q4_0 => k.div_ceil(Q4_0_BLOCK_SIZE) * (rows.div_ceil(2) + 4 * rows),
        }
    }
    #[inline]
    pub const fn packed_bytes(self, rows: usize, k: usize) -> usize {
        self.packed_u32_len(rows, k) * std::mem::size_of::<u32>()
    }
}

/// Pack a row-major `[rows, k]` `f32` matrix into warp-coalesced `[ceil(k/2), rows]` `2×f16/u32`.
pub fn pack_weights_f16(w: &[f32], rows: usize, k: usize) -> Vec<u32> {
    assert_eq!(w.len(), rows * k, "pack_weights_f16 len mismatch");
    let k_words = k.div_ceil(2);
    let mut out = vec![0u32; k_words * rows];
    for r in 0..rows {
        let row = &w[r * k..(r + 1) * k];
        for kp in 0..k_words {
            let lo = half::f16::from_f32(row[2 * kp]).to_bits() as u32;
            let hi = if 2 * kp + 1 < k { half::f16::from_f32(row[2 * kp + 1]).to_bits() as u32 } else { 0 };
            out[kp * rows + r] = lo | (hi << 16);
        }
    }
    out
}

/// Exact inverse of [`pack_weights_f16`].
pub fn dequant_weights_f16(packed: &[u32], rows: usize, k: usize) -> Vec<f32> {
    let k_words = k.div_ceil(2);
    assert_eq!(packed.len(), k_words * rows, "dequant_weights_f16 len mismatch");
    let mut out = vec![0.0f32; rows * k];
    for kp in 0..k_words {
        for r in 0..rows {
            let word = packed[kp * rows + r];
            out[r * k + 2 * kp] = half::f16::from_bits((word & 0xFFFF) as u16).to_f32();
            if 2 * kp + 1 < k { out[r * k + 2 * kp + 1] = half::f16::from_bits((word >> 16) as u16).to_f32(); }
        }
    }
    out
}

/// Pack a row-major `[rows, k]` `f32` matrix into per-K-block coalesced `Q4_0`
/// (`nb × [scales_f16 (ceil(rows/2) u32) | qs (4×rows u32)]` — exact `18 B / 32 w = 7.11×`).
pub fn pack_weights_q4_0(w: &[f32], rows: usize, k: usize) -> Vec<u32> {
    assert_eq!(w.len(), rows * k, "pack_weights_q4_0 len mismatch");
    let (nb, row_pairs) = (k.div_ceil(Q4_0_BLOCK_SIZE), rows.div_ceil(2));
    let ib_stride = row_pairs + 4 * rows;
    let mut out = vec![0u32; nb * ib_stride];
    for r in 0..rows {
        let row = &w[r * k..(r + 1) * k];
        for ib in 0..nb {
            let k0 = ib * Q4_0_BLOCK_SIZE;
            let mut blk = [0.0f32; Q4_0_BLOCK_SIZE];
            let valid = (k - k0).min(Q4_0_BLOCK_SIZE);
            blk[..valid].copy_from_slice(&row[k0..k0 + valid]);
            let (mut max_v, mut amax) = (0.0f32, 0.0f32);
            for &v in &blk { let av = v.abs(); if av > amax { amax = av; max_v = v; } }
            let d_f16 = half::f16::from_f32(max_v / -8.0f32);
            let id = { let d = d_f16.to_f32(); if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 } };
            let mut qs = [0u8; 16];
            for j in 0..16 {
                let q0 = ((blk[j] * id + 8.5f32).floor() as i32).clamp(0, 15) as u8;
                let q1 = ((blk[16 + j] * id + 8.5f32).floor() as i32).clamp(0, 15) as u8;
                qs[j] = q0 | (q1 << 4);
            }
            let ib_base = ib * ib_stride;
            out[ib_base + r / 2] |= (d_f16.to_bits() as u32) << ((r % 2) * 16);
            for wj in 0..4 {
                out[ib_base + row_pairs + wj * rows + r] =
                    u32::from_le_bytes([qs[4 * wj], qs[4 * wj + 1], qs[4 * wj + 2], qs[4 * wj + 3]]);
            }
        }
    }
    out
}

/// Exact inverse of [`pack_weights_q4_0`].
pub fn dequant_weights_q4_0(packed: &[u32], rows: usize, k: usize) -> Vec<f32> {
    let (nb, row_pairs) = (k.div_ceil(Q4_0_BLOCK_SIZE), rows.div_ceil(2));
    let ib_stride = row_pairs + 4 * rows;
    assert_eq!(packed.len(), nb * ib_stride, "dequant_weights_q4_0 len mismatch");
    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        for ib in 0..nb {
            let ib_base = ib * ib_stride;
            let sw = packed[ib_base + r / 2];
            let d = half::f16::from_bits(((sw >> ((r % 2) * 16)) & 0xFFFF) as u16).to_f32();
            let k0 = ib * Q4_0_BLOCK_SIZE;
            for wj in 0..4 {
                let qw = packed[ib_base + row_pairs + wj * rows + r];
                for b in 0..4 {
                    let byte = ((qw >> (8 * b)) & 0xFF) as u8;
                    let j = 4 * wj + b;
                    if k0 + j < k { out[r * k + k0 + j] = ((byte & 0x0F) as f32 - 8.0f32) * d; }
                    if k0 + 16 + j < k { out[r * k + k0 + 16 + j] = ((byte >> 4) as f32 - 8.0f32) * d; }
                }
            }
        }
    }
    out
}

pub fn pack_weights_quant(w: &[f32], rows: usize, k: usize, fmt: VisionDeltaMlpQuantFormat) -> Vec<u32> {
    match fmt { VisionDeltaMlpQuantFormat::F16 => pack_weights_f16(w, rows, k), VisionDeltaMlpQuantFormat::Q4_0 => pack_weights_q4_0(w, rows, k) }
}

pub fn dequant_weights_quant(packed: &[u32], rows: usize, k: usize, fmt: VisionDeltaMlpQuantFormat) -> Vec<f32> {
    match fmt { VisionDeltaMlpQuantFormat::F16 => dequant_weights_f16(packed, rows, k), VisionDeltaMlpQuantFormat::Q4_0 => dequant_weights_q4_0(packed, rows, k) }
}

/// Select the optimal `(bm, bn, nt)` tile for quantized [`vision_delta_ln_up_act_f16_blk`] /
/// [`vision_delta_ln_up_act_q4_0_blk`] on `profile`.
///
/// Strictly `< 16 KiB` shared memory across all 18 targets, with `bn % (nt / 4) == 0` so every
/// `Q4_0` and `F16` cooperative loader executes an exact whole number of tile iterations.
pub fn recommended_vision_delta_mlp_quant_ln_up_tile(
    profile: &TargetProfile,
    n_dirty_tokens: usize,
    d_ff: usize,
    gated: bool,
) -> VisionDeltaMlpTile {
    match profile.target {
        Target::Cuda | Target::Rocm | Target::Metal => {
            let nt = 128;
            let bn = if gated { 32 } else { 64 };
            let bm = if n_dirty_tokens >= 64 && d_ff >= 256 { 32 } else { 16 };
            VisionDeltaMlpTile { bm, bn, nt }
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => VisionDeltaMlpTile {
            bm: 16,
            bn: if gated { 16 } else { 32 },
            nt: 64,
        },
    }
}

/// Select the optimal `(bm, bn, nt)` tile for quantized [`vision_delta_down_scatter_f16_blk`] /
/// [`vision_delta_down_scatter_q4_0_blk`] on `profile`.
pub fn recommended_vision_delta_mlp_quant_down_tile(
    profile: &TargetProfile,
    n_dirty_tokens: usize,
    d_model: usize,
) -> VisionDeltaMlpTile {
    match profile.target {
        Target::Metal => {
            let nt = 128;
            if n_dirty_tokens >= 96 && d_model >= 256 {
                VisionDeltaMlpTile { bm: 32, bn: 64, nt }
            } else if n_dirty_tokens <= 80 && d_model <= 1024 {
                VisionDeltaMlpTile { bm: 16, bn: 32, nt }
            } else if d_model >= 256 {
                VisionDeltaMlpTile { bm: 16, bn: 64, nt }
            } else {
                VisionDeltaMlpTile { bm: 16, bn: 32, nt }
            }
        }
        Target::Cuda | Target::Rocm => {
            let nt = 128;
            if n_dirty_tokens >= 96 && d_model >= 256 {
                VisionDeltaMlpTile { bm: 32, bn: 64, nt }
            } else if d_model >= 256 {
                VisionDeltaMlpTile { bm: 16, bn: 64, nt }
            } else {
                VisionDeltaMlpTile { bm: 16, bn: 32, nt }
            }
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => VisionDeltaMlpTile {
            bm: 16,
            bn: 32,
            nt: 64,
        },
    }
}

/// Launch descriptor for quantized `ln_up_act_{f16,q4_0}_blk`.
pub fn vision_delta_ln_up_act_quant_blk_spec(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
    tgt: Target,
) -> LaunchSpec {
    let name = match fmt {
        VisionDeltaMlpQuantFormat::F16 => "vision_delta_ln_up_act_f16_blk",
        VisionDeltaMlpQuantFormat::Q4_0 => "vision_delta_ln_up_act_q4_0_blk",
    };
    LaunchSpec::new_1d(
        name,
        tile.nt as u32,
        vision_delta_ln_up_act_quant_blk_shared_bytes(tile.bm, tile.bn, tile.nt, gated, tgt),
    )
}

/// Launch descriptor for quantized `down_scatter_{f16,q4_0}_blk`.
pub fn vision_delta_down_scatter_quant_blk_spec(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    tgt: Target,
) -> LaunchSpec {
    let name = match fmt {
        VisionDeltaMlpQuantFormat::F16 => "vision_delta_down_scatter_f16_blk",
        VisionDeltaMlpQuantFormat::Q4_0 => "vision_delta_down_scatter_q4_0_blk",
    };
    LaunchSpec::new_1d(
        name,
        tile.nt as u32,
        vision_delta_down_scatter_quant_blk_shared_bytes(tile.bm, tile.bn, tgt),
    )
}

/// Validate quantized `ln_up_act` against `profile`.
pub fn vision_delta_ln_up_act_quant_blk_validate(
    profile: &TargetProfile,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_ln_up_act_quant_blk_spec(
        fmt,
        tile,
        gated,
        profile.target,
    ))
}

/// Validate quantized `down_scatter` against `profile`.
pub fn vision_delta_down_scatter_quant_blk_validate(
    profile: &TargetProfile,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_down_scatter_quant_blk_spec(
        fmt,
        tile,
        profile.target,
    ))
}

/// Target-validated launch schedule for quantized sparse Delta-ViT MLP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaMlpQuantTargetPlan {
    pub fmt: VisionDeltaMlpQuantFormat,
    pub ln_up_tile: VisionDeltaMlpTile,
    pub down_tile: VisionDeltaMlpTile,
    pub ln_up_spec: LaunchSpec,
    pub down_spec: LaunchSpec,
}

/// Compute and validate the optimal quantized Delta-ViT MLP launch schedule across all 18 targets.
pub fn plan_vision_delta_mlp_quant_for_profile(
    profile: &TargetProfile,
    fmt: VisionDeltaMlpQuantFormat,
    n_dirty_tokens: usize,
    d_model: usize,
    d_ff: usize,
    gated: bool,
) -> Result<VisionDeltaMlpQuantTargetPlan, LaunchValidationError> {
    let ln_up_tile =
        recommended_vision_delta_mlp_quant_ln_up_tile(profile, n_dirty_tokens, d_ff, gated);
    let down_tile = recommended_vision_delta_mlp_quant_down_tile(profile, n_dirty_tokens, d_model);
    let ln_up_spec =
        vision_delta_ln_up_act_quant_blk_spec(fmt, ln_up_tile, gated, profile.target);
    let down_spec = vision_delta_down_scatter_quant_blk_spec(fmt, down_tile, profile.target);
    profile.validate_launch(&ln_up_spec)?;
    profile.validate_launch(&down_spec)?;
    Ok(VisionDeltaMlpQuantTargetPlan {
        fmt,
        ln_up_tile,
        down_tile,
        ln_up_spec,
        down_spec,
    })
}

/// Zero-round-trip GPU-resident launcher for packed `F16` or exact GGUF `Q4_0` Norm + Up/(Gate) + Act.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_ln_up_act_quant_handles<R: Runtime>(
    client: &ComputeClient<R>,
    fmt: VisionDeltaMlpQuantFormat,
    x_handle: &cubecl::server::Handle,
    x_len: usize,
    norm_bias_handle: &cubecl::server::Handle,
    norm_bias_len: usize,
    w_up_gate_handle: &cubecl::server::Handle,
    w_up_gate_words: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    n_dirty_items: usize,
    out_handle: &cubecl::server::Handle,
    out_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    d_ff: usize,
    tile_unit: usize,
    gated: bool,
) -> Result<(), LaunchValidationError> {
    if n_dirty_items == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    let n_dirty_tokens = n_dirty_items * tile_unit.max(1);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let name = match fmt {
            VisionDeltaMlpQuantFormat::F16 => "vision_delta_ln_up_act_f16",
            VisionDeltaMlpQuantFormat::Q4_0 => "vision_delta_ln_up_act_q4_0",
        };
        let mut spec = LaunchSpec::new_1d(name, block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let grid = (n_dirty_tokens as u32).div_ceil(block).max(1);
        unsafe {
            match fmt {
                VisionDeltaMlpQuantFormat::F16 => {
                    vision_delta_ln_up_act_f16::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(grid, 1, 1),
                        Block::new_1d(block),
                        ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                        ArrayArg::from_raw_parts(norm_bias_handle.clone(), norm_bias_len),
                        ArrayArg::from_raw_parts(w_up_gate_handle.clone(), w_up_gate_words),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_LN_UP_META_LEN),
                        gated,
                    );
                }
                VisionDeltaMlpQuantFormat::Q4_0 => {
                    vision_delta_ln_up_act_q4_0::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(grid, 1, 1),
                        Block::new_1d(block),
                        ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                        ArrayArg::from_raw_parts(norm_bias_handle.clone(), norm_bias_len),
                        ArrayArg::from_raw_parts(w_up_gate_handle.clone(), w_up_gate_words),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_LN_UP_META_LEN),
                        gated,
                    );
                }
            }
        }
    } else {
        let tile =
            recommended_vision_delta_mlp_quant_ln_up_tile(&profile, n_dirty_tokens, d_ff, gated);
        vision_delta_ln_up_act_quant_blk_validate(&profile, fmt, tile, gated)?;
        let gx = (n_dirty_tokens as u32).div_ceil(tile.bm as u32).max(1);
        let gy = (d_ff as u32).div_ceil(tile.bn as u32).max(1);
        unsafe {
            match fmt {
                VisionDeltaMlpQuantFormat::F16 => {
                    vision_delta_ln_up_act_f16_blk::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(gx, gy, 1),
                        Block::new_1d(tile.nt as u32),
                        ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                        ArrayArg::from_raw_parts(norm_bias_handle.clone(), norm_bias_len),
                        ArrayArg::from_raw_parts(w_up_gate_handle.clone(), w_up_gate_words),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_LN_UP_META_LEN),
                        tile.bm,
                        tile.bn,
                        tile.nt,
                        gated,
                        profile.target,
                    );
                }
                VisionDeltaMlpQuantFormat::Q4_0 => {
                    vision_delta_ln_up_act_q4_0_blk::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(gx, gy, 1),
                        Block::new_1d(tile.nt as u32),
                        ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                        ArrayArg::from_raw_parts(norm_bias_handle.clone(), norm_bias_len),
                        ArrayArg::from_raw_parts(w_up_gate_handle.clone(), w_up_gate_words),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_LN_UP_META_LEN),
                        tile.bm,
                        tile.bn,
                        tile.nt,
                        gated,
                        profile.target,
                    );
                }
            }
        }
    }
    Ok(())
}

/// Zero-round-trip GPU-resident launcher for packed `F16` or exact GGUF `Q4_0` Down-Proj + Scatter.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_down_scatter_quant_handles<R: Runtime>(
    client: &ComputeClient<R>,
    fmt: VisionDeltaMlpQuantFormat,
    h_handle: &cubecl::server::Handle,
    h_len: usize,
    w_down_handle: &cubecl::server::Handle,
    w_down_words: usize,
    b_down_handle: &cubecl::server::Handle,
    b_down_len: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    n_dirty_items: usize,
    hidden_io_handle: &cubecl::server::Handle,
    hidden_io_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    d_model: usize,
    tile_unit: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_items == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    let n_dirty_tokens = n_dirty_items * tile_unit.max(1);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let name = match fmt {
            VisionDeltaMlpQuantFormat::F16 => "vision_delta_down_scatter_f16",
            VisionDeltaMlpQuantFormat::Q4_0 => "vision_delta_down_scatter_q4_0",
        };
        let mut spec = LaunchSpec::new_1d(name, block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let grid = ((n_dirty_tokens * d_model) as u32).div_ceil(block).max(1);
        unsafe {
            match fmt {
                VisionDeltaMlpQuantFormat::F16 => {
                    vision_delta_down_scatter_f16::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(grid, 1, 1),
                        Block::new_1d(block),
                        ArrayArg::from_raw_parts(h_handle.clone(), h_len),
                        ArrayArg::from_raw_parts(w_down_handle.clone(), w_down_words),
                        ArrayArg::from_raw_parts(b_down_handle.clone(), b_down_len.max(1)),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(hidden_io_handle.clone(), hidden_io_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_DOWN_META_LEN),
                    );
                }
                VisionDeltaMlpQuantFormat::Q4_0 => {
                    vision_delta_down_scatter_q4_0::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(grid, 1, 1),
                        Block::new_1d(block),
                        ArrayArg::from_raw_parts(h_handle.clone(), h_len),
                        ArrayArg::from_raw_parts(w_down_handle.clone(), w_down_words),
                        ArrayArg::from_raw_parts(b_down_handle.clone(), b_down_len.max(1)),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(hidden_io_handle.clone(), hidden_io_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_DOWN_META_LEN),
                    );
                }
            }
        }
    } else {
        let tile = recommended_vision_delta_mlp_quant_down_tile(&profile, n_dirty_tokens, d_model);
        vision_delta_down_scatter_quant_blk_validate(&profile, fmt, tile)?;
        let gx = (n_dirty_tokens as u32).div_ceil(tile.bm as u32).max(1);
        let gy = (d_model as u32).div_ceil(tile.bn as u32).max(1);
        unsafe {
            match fmt {
                VisionDeltaMlpQuantFormat::F16 => {
                    vision_delta_down_scatter_f16_blk::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(gx, gy, 1),
                        Block::new_1d(tile.nt as u32),
                        ArrayArg::from_raw_parts(h_handle.clone(), h_len),
                        ArrayArg::from_raw_parts(w_down_handle.clone(), w_down_words),
                        ArrayArg::from_raw_parts(b_down_handle.clone(), b_down_len.max(1)),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(hidden_io_handle.clone(), hidden_io_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_DOWN_META_LEN),
                        tile.bm,
                        tile.bn,
                        tile.nt,
                        profile.target,
                    );
                }
                VisionDeltaMlpQuantFormat::Q4_0 => {
                    vision_delta_down_scatter_q4_0_blk::launch_unchecked::<f32, R>(
                        client,
                        Grid::Static(gx, gy, 1),
                        Block::new_1d(tile.nt as u32),
                        ArrayArg::from_raw_parts(h_handle.clone(), h_len),
                        ArrayArg::from_raw_parts(w_down_handle.clone(), w_down_words),
                        ArrayArg::from_raw_parts(b_down_handle.clone(), b_down_len.max(1)),
                        ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                        ArrayArg::from_raw_parts(hidden_io_handle.clone(), hidden_io_len),
                        ArrayArg::from_raw_parts(params_handle.clone(), 1),
                        ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_DOWN_META_LEN),
                        tile.bm,
                        tile.bn,
                        tile.nt,
                        profile.target,
                    );
                }
            }
        }
    }
    Ok(())
}

/// Target-validated host slice launcher for quantized Norm + Up/(Gate) + Act.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_ln_up_act_quant_run<R: Runtime>(
    client: &ComputeClient<R>,
    fmt: VisionDeltaMlpQuantFormat,
    x: &[f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    w_up_gate_packed: &[u32],
    b_up_gate: Option<&[f32]>,
    dirty_idx: &[u32],
    n_dirty_items: usize,
    cfg: &VisionDeltaMlpConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    let unit = cfg.tile_unit.max(1);
    let n_dirty_tokens = n_dirty_items * unit;
    if n_dirty_tokens == 0 {
        return Ok(Vec::new());
    }
    let gated = cfg.act_mode.is_gated();
    let w_rows = if gated { 2 * cfg.d_ff } else { cfg.d_ff };
    assert_eq!(
        w_up_gate_packed.len(),
        fmt.packed_u32_len(w_rows, cfg.d_model),
        "w_up_gate_packed len mismatch"
    );
    let (norm_bias, beta_off, bias_off) = cfg.pack_norm_bias(gamma, beta, b_up_gate);
    let meta = cfg.pack_ln_up_meta(n_dirty_items, beta_off, bias_off);
    let out_len = n_dirty_tokens * cfg.d_ff;
    let idx_buf: &[u32] = if dirty_idx.is_empty() { &[0u32] } else { dirty_idx };

    let xh = client.create_from_slice(f32::as_bytes(x));
    let nbh = client.create_from_slice(f32::as_bytes(&norm_bias));
    let wh = client.create_from_slice(u32::as_bytes(w_up_gate_packed));
    let dh = client.create_from_slice(u32::as_bytes(idx_buf));
    let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let ph = client.create_from_slice(f32::as_bytes(&[cfg.eps]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_delta_ln_up_act_quant_handles::<R>(
        client,
        fmt,
        &xh,
        x.len(),
        &nbh,
        norm_bias.len(),
        &wh,
        w_up_gate_packed.len(),
        &dh,
        n_dirty_items,
        &oh,
        out_len,
        &ph,
        &mh,
        cfg.d_ff,
        unit,
        gated,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Target-validated host slice launcher for quantized Down-Proj + Bias + Residual Scatter.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_down_scatter_quant_run<R: Runtime>(
    client: &ComputeClient<R>,
    fmt: VisionDeltaMlpQuantFormat,
    h: &[f32],
    w_down_packed: &[u32],
    b_down: Option<&[f32]>,
    dirty_idx: &[u32],
    n_dirty_items: usize,
    hidden_init: &[f32],
    cfg: &VisionDeltaMlpConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    let unit = cfg.tile_unit.max(1);
    let n_dirty_tokens = n_dirty_items * unit;
    if n_dirty_tokens == 0 {
        return Ok(hidden_init.to_vec());
    }
    assert_eq!(h.len(), n_dirty_tokens * cfg.d_ff, "h len mismatch");
    assert_eq!(
        w_down_packed.len(),
        fmt.packed_u32_len(cfg.d_model, cfg.d_ff),
        "w_down_packed len mismatch"
    );
    let bias_slice: &[f32] = if cfg.has_down_bias {
        let b = b_down.expect("has_down_bias=true requires b_down slice");
        assert_eq!(b.len(), cfg.d_model, "b_down len mismatch");
        b
    } else {
        &[0.0f32]
    };
    let idx_buf: &[u32] = if dirty_idx.is_empty() { &[0u32] } else { dirty_idx };
    let meta = cfg.pack_down_meta(n_dirty_items);

    let hh = client.create_from_slice(f32::as_bytes(h));
    let wh = client.create_from_slice(u32::as_bytes(w_down_packed));
    let bh = client.create_from_slice(f32::as_bytes(bias_slice));
    let dh = client.create_from_slice(u32::as_bytes(idx_buf));
    let oh = client.create_from_slice(f32::as_bytes(hidden_init));
    let ph = client.create_from_slice(f32::as_bytes(&[cfg.residual_scale]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_delta_down_scatter_quant_handles::<R>(
        client,
        fmt,
        &hh,
        h.len(),
        &wh,
        w_down_packed.len(),
        &bh,
        bias_slice.len(),
        &dh,
        n_dirty_items,
        &oh,
        hidden_init.len(),
        &ph,
        &mh,
        cfg.d_model,
        unit,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Exact CPU oracle for quantized Norm + Up/(Gate) + Act (dequantizes packed weights then runs
/// the exact `f64`-accumulated reference).
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_ln_up_act_quant_ref(
    fmt: VisionDeltaMlpQuantFormat,
    x: &[f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    w_up_gate_packed: &[u32],
    b_up_gate: Option<&[f32]>,
    dirty_idx: &[u32],
    n_dirty_items: usize,
    cfg: &VisionDeltaMlpConfig,
) -> Vec<f32> {
    let w_rows = if cfg.act_mode.is_gated() {
        2 * cfg.d_ff
    } else {
        cfg.d_ff
    };
    let w_deq = dequant_weights_quant(w_up_gate_packed, w_rows, cfg.d_model, fmt);
    vision_delta_ln_up_act_ref(x, gamma, beta, &w_deq, b_up_gate, dirty_idx, n_dirty_items, cfg)
}

/// Exact CPU oracle for quantized Down-Proj + Bias + Residual Scatter.
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_down_scatter_quant_ref(
    fmt: VisionDeltaMlpQuantFormat,
    h: &[f32],
    w_down_packed: &[u32],
    b_down: Option<&[f32]>,
    dirty_idx: &[u32],
    n_dirty_items: usize,
    hidden_init: &[f32],
    cfg: &VisionDeltaMlpConfig,
) -> Vec<f32> {
    let w_deq = dequant_weights_quant(w_down_packed, cfg.d_model, cfg.d_ff, fmt);
    vision_delta_down_scatter_ref(h, &w_deq, b_down, dirty_idx, n_dirty_items, hidden_init, cfg)
}

fn build_ln_up_quant_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let x = builder.input_array(ty_f).into();
    let norm_bias = builder.input_array(ty_f).into();
    let w_up_gate = builder.input_array(ty_u32).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    match fmt {
        VisionDeltaMlpQuantFormat::F16 => vision_delta_ln_up_act_f16_blk::expand::<F>(
            &mut builder.scope,
            x,
            norm_bias,
            w_up_gate,
            dirty_idx,
            out,
            params,
            meta,
            tile.bm,
            tile.bn,
            tile.nt,
            gated,
            tgt,
        ),
        VisionDeltaMlpQuantFormat::Q4_0 => vision_delta_ln_up_act_q4_0_blk::expand::<F>(
            &mut builder.scope,
            x,
            norm_bias,
            w_up_gate,
            dirty_idx,
            out,
            params,
            meta,
            tile.bm,
            tile.bn,
            tile.nt,
            gated,
            tgt,
        ),
    }
    let ftag = match fmt {
        VisionDeltaMlpQuantFormat::F16 => "f16",
        VisionDeltaMlpQuantFormat::Q4_0 => "q4_0",
    };
    let gtag = if gated { "swiglu" } else { "gelu" };
    let entry = format!(
        "vision_delta_ln_up_act_{ftag}_blk_{gtag}_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(tile.nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_down_quant_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let h = builder.input_array(ty_f).into();
    let w_down = builder.input_array(ty_u32).into();
    let b_down = builder.input_array(ty_f).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let hidden_io = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    match fmt {
        VisionDeltaMlpQuantFormat::F16 => vision_delta_down_scatter_f16_blk::expand::<F>(
            &mut builder.scope,
            h,
            w_down,
            b_down,
            dirty_idx,
            hidden_io,
            params,
            meta,
            tile.bm,
            tile.bn,
            tile.nt,
            tgt,
        ),
        VisionDeltaMlpQuantFormat::Q4_0 => vision_delta_down_scatter_q4_0_blk::expand::<F>(
            &mut builder.scope,
            h,
            w_down,
            b_down,
            dirty_idx,
            hidden_io,
            params,
            meta,
            tile.bm,
            tile.bn,
            tile.nt,
            tgt,
        ),
    }
    let ftag = match fmt {
        VisionDeltaMlpQuantFormat::F16 => "f16",
        VisionDeltaMlpQuantFormat::Q4_0 => "q4_0",
    };
    let entry = format!(
        "vision_delta_down_scatter_{ftag}_blk_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(tile.nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower quantized `ln_up_act_{f16,q4_0}_blk` to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_ln_up_act_quant_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_cuda_definition(
        build_ln_up_quant_blk_def::<F>(new_cuda_builder(), fmt, tile, gated, Target::Cuda),
        arch,
    )
}

/// Lower quantized `down_scatter_{f16,q4_0}_blk` to canonical CUDA C++.
pub fn lower_vision_delta_down_scatter_quant_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_cuda_definition(
        build_down_quant_blk_def::<F>(new_cuda_builder(), fmt, tile, Target::Cuda),
        arch,
    )
}

/// Lower quantized `ln_up_act_{f16,q4_0}_blk` to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_ln_up_act_quant_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_hip_definition(
        build_ln_up_quant_blk_def::<F>(new_hip_builder(arch), fmt, tile, gated, Target::Rocm),
        arch,
    )
}

/// Lower quantized `down_scatter_{f16,q4_0}_blk` to canonical ROCm / HIP C++.
pub fn lower_vision_delta_down_scatter_quant_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_hip_definition(
        build_down_quant_blk_def::<F>(new_hip_builder(arch), fmt, tile, Target::Rocm),
        arch,
    )
}

/// Lower quantized `ln_up_act_{f16,q4_0}_blk` to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_ln_up_act_quant_metal<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_metal_definition(build_ln_up_quant_blk_def::<F>(
        new_metal_builder(),
        fmt,
        tile,
        gated,
        Target::Metal,
    ))
}

/// Lower quantized `down_scatter_{f16,q4_0}_blk` to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_down_scatter_quant_metal<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_metal_definition(build_down_quant_blk_def::<F>(
        new_metal_builder(),
        fmt,
        tile,
        Target::Metal,
    ))
}

/// Lower quantized `ln_up_act_{f16,q4_0}_blk` to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_ln_up_act_quant_wgsl<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_wgsl_definition(build_ln_up_quant_blk_def::<F>(
        new_wgsl_builder(),
        fmt,
        tile,
        gated,
        Target::WebGpu,
    ))
}

/// Lower quantized `down_scatter_{f16,q4_0}_blk` to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_down_scatter_quant_wgsl<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_wgsl_definition(build_down_quant_blk_def::<F>(
        new_wgsl_builder(),
        fmt,
        tile,
        Target::WebGpu,
    ))
}
