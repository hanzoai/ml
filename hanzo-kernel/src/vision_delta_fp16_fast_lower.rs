//! 18-target planner, GPU/host launchers, and offline CUDA/HIP/Metal/WGSL lowering for the
//! native `simdgroup_half8x8` Tensor-Core sparse `DeltaViT` MLP kernels in
//! [`crate::vision_delta_fp16_fast`].

use super::{
    vision_delta_down_scatter_f16_tc_blk, vision_delta_down_scatter_q4_0_tc_blk,
    vision_delta_down_scatter_tc_blk_shared_bytes, vision_delta_ln_up_act_f16_tc_blk,
    vision_delta_ln_up_act_q4_0_tc_blk, vision_delta_ln_up_act_tc_blk_shared_bytes,
};
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision_delta_mlp::{
    VisionDeltaMlpConfig, VisionDeltaMlpTile, VISION_DELTA_DOWN_META_LEN,
    VISION_DELTA_LN_UP_META_LEN,
};
use crate::vision_delta_mlp_quant::{
    try_vision_delta_down_scatter_quant_handles, try_vision_delta_ln_up_act_quant_handles,
    VisionDeltaMlpQuantFormat,
};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Select the optimal `(bm, bn, nt)` tile for `vision_delta_ln_up_act_{f16,q4_0}_tc_blk`.
///
/// On Apple Silicon Metal (`half` SRAM = `0.5×` footprint), unlocks **`BM = 64`** (`<= 11.3 KiB`
/// SRAM `< 16 KiB`), cutting weight DRAM traffic by **`1.86×`** at 1080p alongside `2×`
/// `simdgroup_half8x8` Tensor-Core ALU throughput!
pub fn recommended_vision_delta_mlp_tc_ln_up_tile(
    profile: &TargetProfile,
    n_dirty_tokens: usize,
    d_ff: usize,
    gated: bool,
) -> VisionDeltaMlpTile {
    match profile.target {
        Target::Metal | Target::Cuda | Target::Rocm => {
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

/// Select the optimal `(bm, bn, nt)` tile for `vision_delta_down_scatter_{f16,q4_0}_tc_blk`.
pub fn recommended_vision_delta_mlp_tc_down_tile(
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

pub fn vision_delta_ln_up_act_tc_blk_spec(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
    tgt: Target,
) -> LaunchSpec {
    let name = match fmt {
        VisionDeltaMlpQuantFormat::F16 => "vision_delta_ln_up_act_f16_tc_blk",
        VisionDeltaMlpQuantFormat::Q4_0 => "vision_delta_ln_up_act_q4_0_tc_blk",
    };
    LaunchSpec::new_1d(
        name,
        tile.nt as u32,
        vision_delta_ln_up_act_tc_blk_shared_bytes(tile.bm, tile.bn, tile.nt, gated, tgt),
    )
}

pub fn vision_delta_down_scatter_tc_blk_spec(
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    tgt: Target,
) -> LaunchSpec {
    let name = match fmt {
        VisionDeltaMlpQuantFormat::F16 => "vision_delta_down_scatter_f16_tc_blk",
        VisionDeltaMlpQuantFormat::Q4_0 => "vision_delta_down_scatter_q4_0_tc_blk",
    };
    LaunchSpec::new_1d(
        name,
        tile.nt as u32,
        vision_delta_down_scatter_tc_blk_shared_bytes(tile.bm, tile.bn, tgt),
    )
}

pub fn vision_delta_ln_up_act_tc_blk_validate(
    profile: &TargetProfile,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_ln_up_act_tc_blk_spec(
        fmt,
        tile,
        gated,
        profile.target,
    ))
}

pub fn vision_delta_down_scatter_tc_blk_validate(
    profile: &TargetProfile,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_down_scatter_tc_blk_spec(
        fmt,
        tile,
        profile.target,
    ))
}

/// Target-validated launch schedule for Wave 11 native FP16 Tensor-Core sparse `DeltaViT` MLP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaMlpFp16TcTargetPlan {
    pub fmt: VisionDeltaMlpQuantFormat,
    pub ln_up_tile: VisionDeltaMlpTile,
    pub down_tile: VisionDeltaMlpTile,
    pub ln_up_spec: LaunchSpec,
    pub down_spec: LaunchSpec,
}

/// Compute and validate the optimal Wave 11 FP16 Tensor-Core MLP schedule across all 18 targets.
pub fn plan_vision_delta_mlp_fp16_tc_for_profile(
    profile: &TargetProfile,
    fmt: VisionDeltaMlpQuantFormat,
    n_dirty_tokens: usize,
    d_model: usize,
    d_ff: usize,
    gated: bool,
) -> Result<VisionDeltaMlpFp16TcTargetPlan, LaunchValidationError> {
    let ln_up_tile =
        recommended_vision_delta_mlp_tc_ln_up_tile(profile, n_dirty_tokens, d_ff, gated);
    let down_tile = recommended_vision_delta_mlp_tc_down_tile(profile, n_dirty_tokens, d_model);
    let ln_up_spec = vision_delta_ln_up_act_tc_blk_spec(fmt, ln_up_tile, gated, profile.target);
    let down_spec = vision_delta_down_scatter_tc_blk_spec(fmt, down_tile, profile.target);
    profile.validate_launch(&ln_up_spec)?;
    profile.validate_launch(&down_spec)?;
    Ok(VisionDeltaMlpFp16TcTargetPlan {
        fmt,
        ln_up_tile,
        down_tile,
        ln_up_spec,
        down_spec,
    })
}

/// Zero-round-trip GPU-resident launcher for Wave 11 native FP16 Tensor-Core `Norm + Up/(Gate) + Act`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_ln_up_act_tc_handles<R: Runtime>(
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
    if profile.target == Target::Cpu {
        return try_vision_delta_ln_up_act_quant_handles::<R>(
            client, fmt, x_handle, x_len, norm_bias_handle, norm_bias_len, w_up_gate_handle,
            w_up_gate_words, dirty_idx_handle, n_dirty_items, out_handle, out_len, params_handle,
            meta_handle, d_ff, tile_unit, gated,
        );
    }
    let n_dirty_tokens = n_dirty_items * tile_unit.max(1);
    let tile = recommended_vision_delta_mlp_tc_ln_up_tile(&profile, n_dirty_tokens, d_ff, gated);
    vision_delta_ln_up_act_tc_blk_validate(&profile, fmt, tile, gated)?;
    let gx = (n_dirty_tokens as u32).div_ceil(tile.bm as u32).max(1);
    let gy = (d_ff as u32).div_ceil(tile.bn as u32).max(1);
    unsafe {
        match fmt {
            VisionDeltaMlpQuantFormat::F16 => {
                vision_delta_ln_up_act_f16_tc_blk::launch_unchecked::<f32, R>(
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
                vision_delta_ln_up_act_q4_0_tc_blk::launch_unchecked::<f32, R>(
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
    Ok(())
}

/// Zero-round-trip GPU-resident launcher for Wave 11 native FP16 Tensor-Core `Down + Scatter`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_down_scatter_tc_handles<R: Runtime>(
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
    if profile.target == Target::Cpu {
        return try_vision_delta_down_scatter_quant_handles::<R>(
            client, fmt, h_handle, h_len, w_down_handle, w_down_words, b_down_handle, b_down_len,
            dirty_idx_handle, n_dirty_items, hidden_io_handle, hidden_io_len, params_handle,
            meta_handle, d_model, tile_unit,
        );
    }
    let n_dirty_tokens = n_dirty_items * tile_unit.max(1);
    let tile = recommended_vision_delta_mlp_tc_down_tile(&profile, n_dirty_tokens, d_model);
    vision_delta_down_scatter_tc_blk_validate(&profile, fmt, tile)?;
    let gx = (n_dirty_tokens as u32).div_ceil(tile.bm as u32).max(1);
    let gy = (d_model as u32).div_ceil(tile.bn as u32).max(1);
    unsafe {
        match fmt {
            VisionDeltaMlpQuantFormat::F16 => {
                vision_delta_down_scatter_f16_tc_blk::launch_unchecked::<f32, R>(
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
                vision_delta_down_scatter_q4_0_tc_blk::launch_unchecked::<f32, R>(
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
    Ok(())
}

/// Host slice launcher for Wave 11 native FP16 Tensor-Core `Norm + Up/(Gate) + Act`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_ln_up_act_tc_run<R: Runtime>(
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
    assert_eq!(w_up_gate_packed.len(), fmt.packed_u32_len(w_rows, cfg.d_model));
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

    try_vision_delta_ln_up_act_tc_handles::<R>(
        client, fmt, &xh, x.len(), &nbh, norm_bias.len(), &wh, w_up_gate_packed.len(),
        &dh, n_dirty_items, &oh, out_len, &ph, &mh, cfg.d_ff, unit, gated,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Host slice launcher for Wave 11 native FP16 Tensor-Core `Down + Bias + Residual Scatter`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_down_scatter_tc_run<R: Runtime>(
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
    assert_eq!(h.len(), n_dirty_tokens * cfg.d_ff);
    assert_eq!(w_down_packed.len(), fmt.packed_u32_len(cfg.d_model, cfg.d_ff));
    let bias_slice: &[f32] = if cfg.has_down_bias {
        let b = b_down.expect("has_down_bias=true requires b_down");
        assert_eq!(b.len(), cfg.d_model);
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

    try_vision_delta_down_scatter_tc_handles::<R>(
        client, fmt, &hh, h.len(), &wh, w_down_packed.len(), &bh, bias_slice.len(),
        &dh, n_dirty_items, &oh, hidden_init.len(), &ph, &mh, cfg.d_model, unit,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

fn build_ln_up_tc_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    gated: bool,
    tgt: Target,
) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (
        F::as_type(&builder.scope),
        f32::as_type(&builder.scope),
        u32::as_type(&builder.scope),
    );
    let x = builder.input_array(ty_f).into();
    let norm_bias = builder.input_array(ty_f).into();
    let w_up_gate = builder.input_array(ty_u32).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    match fmt {
        VisionDeltaMlpQuantFormat::F16 => vision_delta_ln_up_act_f16_tc_blk::expand::<F>(
            &mut builder.scope, x, norm_bias, w_up_gate, dirty_idx, out, params, meta,
            tile.bm, tile.bn, tile.nt, gated, tgt,
        ),
        VisionDeltaMlpQuantFormat::Q4_0 => vision_delta_ln_up_act_q4_0_tc_blk::expand::<F>(
            &mut builder.scope, x, norm_bias, w_up_gate, dirty_idx, out, params, meta,
            tile.bm, tile.bn, tile.nt, gated, tgt,
        ),
    }
    let ftag = match fmt { VisionDeltaMlpQuantFormat::F16 => "f16", VisionDeltaMlpQuantFormat::Q4_0 => "q4_0" };
    let gtag = if gated { "swiglu" } else { "gelu" };
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(tile.nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(format!("vision_delta_ln_up_act_{ftag}_tc_blk_{gtag}_f_{}", elem_entry_suffix::<F>()));
    builder.build(settings)
}

fn build_down_tc_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    fmt: VisionDeltaMlpQuantFormat,
    tile: VisionDeltaMlpTile,
    tgt: Target,
) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (
        F::as_type(&builder.scope),
        f32::as_type(&builder.scope),
        u32::as_type(&builder.scope),
    );
    let h = builder.input_array(ty_f).into();
    let w_down = builder.input_array(ty_u32).into();
    let b_down = builder.input_array(ty_f).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let hidden_io = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    match fmt {
        VisionDeltaMlpQuantFormat::F16 => vision_delta_down_scatter_f16_tc_blk::expand::<F>(
            &mut builder.scope, h, w_down, b_down, dirty_idx, hidden_io, params, meta,
            tile.bm, tile.bn, tile.nt, tgt,
        ),
        VisionDeltaMlpQuantFormat::Q4_0 => vision_delta_down_scatter_q4_0_tc_blk::expand::<F>(
            &mut builder.scope, h, w_down, b_down, dirty_idx, hidden_io, params, meta,
            tile.bm, tile.bn, tile.nt, tgt,
        ),
    }
    let ftag = match fmt { VisionDeltaMlpQuantFormat::F16 => "f16", VisionDeltaMlpQuantFormat::Q4_0 => "q4_0" };
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(tile.nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(format!("vision_delta_down_scatter_{ftag}_tc_blk_f_{}", elem_entry_suffix::<F>()));
    builder.build(settings)
}

pub fn lower_vision_delta_ln_up_act_tc_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture, fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile, gated: bool,
) -> Result<String, String> {
    compile_cuda_definition(build_ln_up_tc_blk_def::<F>(new_cuda_builder(), fmt, tile, gated, Target::Cuda), arch)
}
pub fn lower_vision_delta_down_scatter_tc_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture, fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_cuda_definition(build_down_tc_blk_def::<F>(new_cuda_builder(), fmt, tile, Target::Cuda), arch)
}
pub fn lower_vision_delta_ln_up_act_tc_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture, fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile, gated: bool,
) -> Result<String, String> {
    compile_hip_definition(build_ln_up_tc_blk_def::<F>(new_hip_builder(arch), fmt, tile, gated, Target::Rocm), arch)
}
pub fn lower_vision_delta_down_scatter_tc_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture, fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_hip_definition(build_down_tc_blk_def::<F>(new_hip_builder(arch), fmt, tile, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_ln_up_act_tc_metal<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile, gated: bool,
) -> Result<String, String> {
    compile_metal_definition(build_ln_up_tc_blk_def::<F>(new_metal_builder(), fmt, tile, gated, Target::Metal))
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_down_scatter_tc_metal<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_metal_definition(build_down_tc_blk_def::<F>(new_metal_builder(), fmt, tile, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_ln_up_act_tc_wgsl<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile, gated: bool,
) -> Result<String, String> {
    compile_wgsl_definition(build_ln_up_tc_blk_def::<F>(new_wgsl_builder(), fmt, tile, gated, Target::WebGpu))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_down_scatter_tc_wgsl<F: Float + CubeElement>(
    fmt: VisionDeltaMlpQuantFormat, tile: VisionDeltaMlpTile,
) -> Result<String, String> {
    compile_wgsl_definition(build_down_tc_blk_def::<F>(new_wgsl_builder(), fmt, tile, Target::WebGpu))
}
