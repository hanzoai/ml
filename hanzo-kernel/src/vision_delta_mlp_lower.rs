//! 18-target planner, adaptive GPU/host launchers, exact CPU `f32` oracles, and cross-backend
//! offline lowering for [`crate::vision_delta_mlp`].

use super::{
    vision_delta_down_scatter, vision_delta_down_scatter_blk,
    vision_delta_down_scatter_blk_shared_bytes, vision_delta_ln_up_act, vision_delta_ln_up_act_blk,
    vision_delta_ln_up_act_blk_shared_bytes, VisionDeltaMlpActMode, VisionDeltaMlpConfig,
    VisionDeltaMlpIoMode, VisionDeltaMlpNormMode, VISION_DELTA_DOWN_META_LEN,
    VISION_DELTA_LN_UP_META_LEN,
};
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Workgroup tile geometry `(bm, bn, nt)` for cooperative Delta-ViT MLP kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisionDeltaMlpTile {
    pub bm: usize,
    pub bn: usize,
    pub nt: usize,
}

/// Select the optimal `(bm, bn, nt)` tile for [`vision_delta_ln_up_act_blk`] on `profile`.
///
/// Always strictly `< 16 KiB` shared memory across all 18 targets, switching smoothly between
/// high-occupancy `BM=16` tiles for small sparse token counts (`N_dirty <= 224`) and peak-TFLOPS
/// `BM=32` (`2.0 FMAs / shmem load`) tiles for larger batches and full-frame baselines.
pub fn recommended_vision_delta_ln_up_tile(
    profile: &TargetProfile,
    n_dirty_tokens: usize,
    d_ff: usize,
    gated: bool,
) -> VisionDeltaMlpTile {
    match profile.target {
        Target::Cuda | Target::Rocm | Target::Metal => {
            let nt = 128;
            if n_dirty_tokens >= 64 && d_ff >= 256 {
                VisionDeltaMlpTile {
                    bm: 32,
                    bn: if gated { 32 } else { 64 },
                    nt,
                }
            } else {
                VisionDeltaMlpTile {
                    bm: 16,
                    bn: if gated { 32 } else { 64 },
                    nt,
                }
            }
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => VisionDeltaMlpTile {
            bm: 16,
            bn: if gated { 16 } else { 32 },
            nt: 64,
        },
    }
}

/// Select the optimal `(bm, bn, nt)` tile for [`vision_delta_down_scatter_blk`] on `profile`.
pub fn recommended_vision_delta_down_tile(
    profile: &TargetProfile,
    n_dirty_tokens: usize,
    d_model: usize,
) -> VisionDeltaMlpTile {
    match profile.target {
        Target::Cuda | Target::Rocm | Target::Metal => {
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

/// Launch descriptor for [`vision_delta_ln_up_act_blk`].
pub fn vision_delta_ln_up_act_blk_spec(
    tile: VisionDeltaMlpTile,
    gated: bool,
    tgt: Target,
) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_ln_up_act_blk",
        tile.nt as u32,
        vision_delta_ln_up_act_blk_shared_bytes(tile.bm, tile.bn, tile.nt, gated, tgt),
    )
}

/// Launch descriptor for [`vision_delta_down_scatter_blk`].
pub fn vision_delta_down_scatter_blk_spec(tile: VisionDeltaMlpTile) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_down_scatter_blk",
        tile.nt as u32,
        vision_delta_down_scatter_blk_shared_bytes(tile.bm, tile.bn),
    )
}

/// Validate [`vision_delta_ln_up_act_blk`] against `profile`.
pub fn vision_delta_ln_up_act_blk_validate(
    profile: &TargetProfile,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_ln_up_act_blk_spec(tile, gated, profile.target))
}

/// Validate [`vision_delta_down_scatter_blk`] against `profile`.
pub fn vision_delta_down_scatter_blk_validate(
    profile: &TargetProfile,
    tile: VisionDeltaMlpTile,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_down_scatter_blk_spec(tile))
}

/// Target-validated launch schedule for sparse Delta-ViT Norm+Up+Act and Down+Residual+Scatter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaMlpTargetPlan {
    pub ln_up_tile: VisionDeltaMlpTile,
    pub down_tile: VisionDeltaMlpTile,
    pub ln_up_spec: LaunchSpec,
    pub down_spec: LaunchSpec,
}

/// Compute and validate the optimal Delta-ViT MLP launch schedule on any of the 18
/// [`TargetProfile`]s.
pub fn plan_vision_delta_mlp_for_profile(
    profile: &TargetProfile,
    n_dirty_tokens: usize,
    d_model: usize,
    d_ff: usize,
    gated: bool,
) -> Result<VisionDeltaMlpTargetPlan, LaunchValidationError> {
    let ln_up_tile = recommended_vision_delta_ln_up_tile(profile, n_dirty_tokens, d_ff, gated);
    let down_tile = recommended_vision_delta_down_tile(profile, n_dirty_tokens, d_model);
    let ln_up_spec = vision_delta_ln_up_act_blk_spec(ln_up_tile, gated, profile.target);
    let down_spec = vision_delta_down_scatter_blk_spec(down_tile);
    profile.validate_launch(&ln_up_spec)?;
    profile.validate_launch(&down_spec)?;
    Ok(VisionDeltaMlpTargetPlan {
        ln_up_tile,
        down_tile,
        ln_up_spec,
        down_spec,
    })
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_ln_up_act`] /
/// [`vision_delta_ln_up_act_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_ln_up_act_handles<R: Runtime>(
    client: &ComputeClient<R>,
    x_handle: &cubecl::server::Handle,
    x_len: usize,
    norm_bias_handle: &cubecl::server::Handle,
    norm_bias_len: usize,
    w_up_gate_handle: &cubecl::server::Handle,
    w_up_gate_len: usize,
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
        let mut spec = LaunchSpec::new_1d("vision_delta_ln_up_act", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let grid = (n_dirty_tokens as u32).div_ceil(block).max(1);
        unsafe {
            vision_delta_ln_up_act::launch_unchecked::<f32, R>(
                client,
                Grid::Static(grid, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                ArrayArg::from_raw_parts(norm_bias_handle.clone(), norm_bias_len),
                ArrayArg::from_raw_parts(w_up_gate_handle.clone(), w_up_gate_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_LN_UP_META_LEN),
                gated,
            );
        }
    } else {
        let tile = recommended_vision_delta_ln_up_tile(&profile, n_dirty_tokens, d_ff, gated);
        vision_delta_ln_up_act_blk_validate(&profile, tile, gated)?;
        let gx = (n_dirty_tokens as u32).div_ceil(tile.bm as u32).max(1);
        let gy = (d_ff as u32).div_ceil(tile.bn as u32).max(1);
        unsafe {
            vision_delta_ln_up_act_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(gx, gy, 1),
                Block::new_1d(tile.nt as u32),
                ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                ArrayArg::from_raw_parts(norm_bias_handle.clone(), norm_bias_len),
                ArrayArg::from_raw_parts(w_up_gate_handle.clone(), w_up_gate_len),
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
    Ok(())
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_down_scatter`] /
/// [`vision_delta_down_scatter_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_down_scatter_handles<R: Runtime>(
    client: &ComputeClient<R>,
    h_handle: &cubecl::server::Handle,
    h_len: usize,
    w_down_handle: &cubecl::server::Handle,
    w_down_len: usize,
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
        let mut spec = LaunchSpec::new_1d("vision_delta_down_scatter", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let grid = ((n_dirty_tokens * d_model) as u32).div_ceil(block).max(1);
        unsafe {
            vision_delta_down_scatter::launch_unchecked::<f32, R>(
                client,
                Grid::Static(grid, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(h_handle.clone(), h_len),
                ArrayArg::from_raw_parts(w_down_handle.clone(), w_down_len),
                ArrayArg::from_raw_parts(b_down_handle.clone(), b_down_len.max(1)),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                ArrayArg::from_raw_parts(hidden_io_handle.clone(), hidden_io_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_DOWN_META_LEN),
            );
        }
    } else {
        let tile = recommended_vision_delta_down_tile(&profile, n_dirty_tokens, d_model);
        vision_delta_down_scatter_blk_validate(&profile, tile)?;
        let gx = (n_dirty_tokens as u32).div_ceil(tile.bm as u32).max(1);
        let gy = (d_model as u32).div_ceil(tile.bn as u32).max(1);
        unsafe {
            vision_delta_down_scatter_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(gx, gy, 1),
                Block::new_1d(tile.nt as u32),
                ArrayArg::from_raw_parts(h_handle.clone(), h_len),
                ArrayArg::from_raw_parts(w_down_handle.clone(), w_down_len),
                ArrayArg::from_raw_parts(b_down_handle.clone(), b_down_len.max(1)),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items.max(1)),
                ArrayArg::from_raw_parts(hidden_io_handle.clone(), hidden_io_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_DOWN_META_LEN),
                tile.bm,
                tile.bn,
                tile.nt,
            );
        }
    }
    Ok(())
}

/// Target-validated host slice launcher for fused sparse Norm + Up/(Gate) + Act.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_ln_up_act_run<R: Runtime>(
    client: &ComputeClient<R>,
    x: &[f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    w_up_gate: &[f32],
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
    let expected_w = (if gated { 2 * cfg.d_ff } else { cfg.d_ff }) * cfg.d_model;
    assert_eq!(w_up_gate.len(), expected_w, "w_up_gate len mismatch");
    let (norm_bias, beta_off, bias_off) = cfg.pack_norm_bias(gamma, beta, b_up_gate);
    let meta = cfg.pack_ln_up_meta(n_dirty_items, beta_off, bias_off);
    let out_len = n_dirty_tokens * cfg.d_ff;
    let idx_buf: &[u32] = if dirty_idx.is_empty() { &[0u32] } else { dirty_idx };

    let xh = client.create_from_slice(f32::as_bytes(x));
    let nbh = client.create_from_slice(f32::as_bytes(&norm_bias));
    let wh = client.create_from_slice(f32::as_bytes(w_up_gate));
    let dh = client.create_from_slice(u32::as_bytes(idx_buf));
    let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let ph = client.create_from_slice(f32::as_bytes(&[cfg.eps]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_delta_ln_up_act_handles::<R>(
        client,
        &xh,
        x.len(),
        &nbh,
        norm_bias.len(),
        &wh,
        w_up_gate.len(),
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

/// Target-validated host slice launcher for sparse Down-Proj + Bias + Residual Add/Scatter.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_down_scatter_run<R: Runtime>(
    client: &ComputeClient<R>,
    h: &[f32],
    w_down: &[f32],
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
    assert_eq!(w_down.len(), cfg.d_model * cfg.d_ff, "w_down len mismatch");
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
    let wh = client.create_from_slice(f32::as_bytes(w_down));
    let bh = client.create_from_slice(f32::as_bytes(bias_slice));
    let dh = client.create_from_slice(u32::as_bytes(idx_buf));
    let oh = client.create_from_slice(f32::as_bytes(hidden_init));
    let ph = client.create_from_slice(f32::as_bytes(&[cfg.residual_scale]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_delta_down_scatter_handles::<R>(
        client,
        &hh,
        h.len(),
        &wh,
        w_down.len(),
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

/// Abramowitz & Stegun 7.1.26 error function (max error < 1.5e-7 over the entire real line).
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-a * a).exp())
}

/// Exact CPU `f32` reference oracle for [`vision_delta_ln_up_act`] / [`vision_delta_ln_up_act_blk`].
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_ln_up_act_ref(
    x: &[f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    w_up_gate: &[f32],
    b_up_gate: Option<&[f32]>,
    dirty_idx: &[u32],
    n_dirty_items: usize,
    cfg: &VisionDeltaMlpConfig,
) -> Vec<f32> {
    let unit = cfg.tile_unit.max(1);
    let n_dirty_tokens = n_dirty_items * unit;
    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let gated = cfg.act_mode.is_gated();
    let use_beta = cfg.has_norm_bias && cfg.norm_mode == VisionDeltaMlpNormMode::LayerNorm;
    let mut out = vec![0.0f32; n_dirty_tokens * d_ff];
    let mut xn = vec![0.0f64; d_model];

    for q_slot in 0..n_dirty_tokens {
        let src_tok = match cfg.io_mode {
            VisionDeltaMlpIoMode::Compact => q_slot,
            VisionDeltaMlpIoMode::ScatterFull => {
                let tile_slot = q_slot / unit;
                let sub = q_slot - tile_slot * unit;
                (dirty_idx[tile_slot] as usize) * unit + sub
            }
        };
        let xbase = src_tok * d_model;
        let mean = if cfg.norm_mode == VisionDeltaMlpNormMode::LayerNorm {
            x[xbase..xbase + d_model].iter().map(|&v| v as f64).sum::<f64>() / d_model as f64
        } else {
            0.0f64
        };
        let var = x[xbase..xbase + d_model]
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / d_model as f64;
        let inv_std = 1.0 / (var + cfg.eps as f64).sqrt();
        for k in 0..d_model {
            let mut v = (x[xbase + k] as f64 - mean) * inv_std * gamma[k] as f64;
            if use_beta {
                v += beta.unwrap()[k] as f64;
            }
            xn[k] = v;
        }
        let obase = q_slot * d_ff;
        for n in 0..d_ff {
            let mut u = if cfg.has_up_bias {
                b_up_gate.unwrap()[n] as f64
            } else {
                0.0
            };
            let w_row = &w_up_gate[n * d_model..(n + 1) * d_model];
            for k in 0..d_model {
                u += xn[k] * w_row[k] as f64;
            }
            let y = match cfg.act_mode {
                VisionDeltaMlpActMode::GeluExact => {
                    0.5 * u * (1.0 + erf_f64(u * std::f64::consts::FRAC_1_SQRT_2))
                }
                VisionDeltaMlpActMode::GeluTanh => {
                    let inner = (0.7978845608028654 * (u + 0.044715 * u * u * u)).clamp(-15.0, 15.0);
                    0.5 * u * (1.0 + inner.tanh())
                }
                VisionDeltaMlpActMode::Silu => u / (1.0 + (-u).exp()),
                VisionDeltaMlpActMode::SwiGlu => {
                    let mut g = if cfg.has_up_bias {
                        b_up_gate.unwrap()[d_ff + n] as f64
                    } else {
                        0.0
                    };
                    let wg_row = &w_up_gate[(d_ff + n) * d_model..(d_ff + n + 1) * d_model];
                    for k in 0..d_model {
                        g += xn[k] * wg_row[k] as f64;
                    }
                    g * (u / (1.0 + (-u).exp()))
                }
            };
            let _ = gated;
            out[obase + n] = y as f32;
        }
    }
    out
}

/// Exact CPU `f32` reference oracle for [`vision_delta_down_scatter`] /
/// [`vision_delta_down_scatter_blk`].
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_down_scatter_ref(
    h: &[f32],
    w_down: &[f32],
    b_down: Option<&[f32]>,
    dirty_idx: &[u32],
    n_dirty_items: usize,
    hidden_init: &[f32],
    cfg: &VisionDeltaMlpConfig,
) -> Vec<f32> {
    let unit = cfg.tile_unit.max(1);
    let n_dirty_tokens = n_dirty_items * unit;
    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let mut out = hidden_init.to_vec();
    for q_slot in 0..n_dirty_tokens {
        let out_tok = match cfg.io_mode {
            VisionDeltaMlpIoMode::Compact => q_slot,
            VisionDeltaMlpIoMode::ScatterFull => {
                let tile_slot = q_slot / unit;
                let sub = q_slot - tile_slot * unit;
                (dirty_idx[tile_slot] as usize) * unit + sub
            }
        };
        let h_row = &h[q_slot * d_ff..(q_slot + 1) * d_ff];
        let obase = out_tok * d_model;
        for c in 0..d_model {
            let mut acc = if cfg.has_down_bias {
                b_down.unwrap()[c] as f64
            } else {
                0.0
            };
            let w_row = &w_down[c * d_ff..(c + 1) * d_ff];
            for k in 0..d_ff {
                acc += h_row[k] as f64 * w_row[k] as f64;
            }
            if cfg.residual_scale != 0.0f32 {
                acc += cfg.residual_scale as f64 * out[obase + c] as f64;
            }
            out[obase + c] = acc as f32;
        }
    }
    out
}

fn build_vision_delta_ln_up_act_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    tile: VisionDeltaMlpTile,
    gated: bool,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let x = builder.input_array(ty_f).into();
    let norm_bias = builder.input_array(ty_f).into();
    let w_up_gate = builder.input_array(ty_f).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_delta_ln_up_act_blk::expand::<F>(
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
    );
    let tag = if gated { "swiglu" } else { "gelu" };
    let entry = format!(
        "vision_delta_ln_up_act_blk_{tag}_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(tile.nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_vision_delta_down_scatter_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    tile: VisionDeltaMlpTile,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let h = builder.input_array(ty_f).into();
    let w_down = builder.input_array(ty_f).into();
    let b_down = builder.input_array(ty_f).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let hidden_io = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_delta_down_scatter_blk::expand::<F>(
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
    );
    let entry = format!("vision_delta_down_scatter_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(tile.nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`vision_delta_ln_up_act_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_ln_up_act_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_ln_up_act_blk_def::<F>(new_cuda_builder(), tile, gated, Target::Cuda),
        arch,
    )
}

/// Lower [`vision_delta_down_scatter_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_down_scatter_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_down_scatter_blk_def::<F>(new_cuda_builder(), tile),
        arch,
    )
}

/// Lower [`vision_delta_ln_up_act_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_ln_up_act_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_ln_up_act_blk_def::<F>(new_hip_builder(arch), tile, gated, Target::Rocm),
        arch,
    )
}

/// Lower [`vision_delta_down_scatter_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_down_scatter_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_down_scatter_blk_def::<F>(new_hip_builder(arch), tile),
        arch,
    )
}

/// Lower [`vision_delta_ln_up_act_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_ln_up_act_metal<F: Float + CubeElement>(
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_ln_up_act_blk_def::<F>(
        new_metal_builder(),
        tile,
        gated,
        Target::Metal,
    ))
}

/// Lower [`vision_delta_down_scatter_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_down_scatter_metal<F: Float + CubeElement>(
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_down_scatter_blk_def::<F>(
        new_metal_builder(),
        tile,
    ))
}

/// Lower [`vision_delta_ln_up_act_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_ln_up_act_wgsl<F: Float + CubeElement>(
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_ln_up_act_blk_def::<F>(
        new_wgsl_builder(),
        tile,
        gated,
        Target::WebGpu,
    ))
}

/// Lower [`vision_delta_down_scatter_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_down_scatter_wgsl<F: Float + CubeElement>(
    tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_down_scatter_blk_def::<F>(
        new_wgsl_builder(),
        tile,
    ))
}
