//! 18-target planner, packed `F16` K/V host helpers, GPU launchers, exact CPU oracles, and
//! offline CUDA/HIP/Metal/WGSL lowering for [`crate::vision_delta_sdpa_f16`].

use super::{
    vision_delta_sdpa_f16_portable, vision_delta_sdpa_global_f16_blk,
    vision_delta_sdpa_global_f16_blk_shared_bytes, vision_delta_window_sdpa_f16_blk,
    vision_delta_window_sdpa_f16_blk_shared_bytes, VISION_DELTA_SDPA_F16_MAX_D,
    VISION_DELTA_SDPA_F16_META_LEN,
};
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::VisionGridThw;
use crate::vision_delta_mrope::{VISION_DELTA_MROPE_MAX_D, VISION_DELTA_MROPE_MAX_UNIT};
use crate::vision_delta_mrope_f16::vision_delta_mrope_qkv_f16_blk_spec;
use crate::vision_delta_window_sdpa::{
    recommended_vision_delta_window_sdpa_max_d, recommended_vision_delta_window_sdpa_nt,
    vision_delta_window_sdpa_ref, VisionDeltaWindowSdpaConfig, VisionDeltaWindowSdpaIoMode,
};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Pack a `[n_tokens, n_kv_heads, d]` `f32` K or V tensor into 32-bit aligned `[n_tokens,
/// n_kv_heads, ceil(d/2)]` `2×f16/u32` words (`2.00×` memory bandwidth reduction).
pub fn pack_kv_f16(kv: &[f32], n_tokens: usize, n_kv_heads: usize, d: usize) -> Vec<u32> {
    assert_eq!(kv.len(), n_tokens * n_kv_heads * d, "pack_kv_f16 len mismatch");
    let (d_words, rows) = (d.div_ceil(2), n_tokens * n_kv_heads);
    let mut out = vec![0u32; rows * d_words];
    for r in 0..rows {
        let (src, dst) = (&kv[r * d..(r + 1) * d], &mut out[r * d_words..(r + 1) * d_words]);
        for w in 0..d_words {
            let lo = half::f16::from_f32(src[2 * w]).to_bits() as u32;
            let hi = if 2 * w + 1 < d { half::f16::from_f32(src[2 * w + 1]).to_bits() as u32 } else { 0 };
            dst[w] = lo | (hi << 16);
        }
    }
    out
}

/// Exact inverse of [`pack_kv_f16`].
pub fn dequant_kv_f16(packed: &[u32], n_tokens: usize, n_kv_heads: usize, d: usize) -> Vec<f32> {
    let (d_words, rows) = (d.div_ceil(2), n_tokens * n_kv_heads);
    assert_eq!(packed.len(), rows * d_words, "dequant_kv_f16 len mismatch");
    let mut out = vec![0.0f32; rows * d];
    for r in 0..rows {
        let (src, dst) = (&packed[r * d_words..(r + 1) * d_words], &mut out[r * d..(r + 1) * d]);
        for w in 0..d_words {
            let word = src[w];
            dst[2 * w] = half::f16::from_bits((word & 0xFFFF) as u16).to_f32();
            if 2 * w + 1 < d { dst[2 * w + 1] = half::f16::from_bits((word >> 16) as u16).to_f32(); }
        }
    }
    out
}

/// Recommended cooperative workgroup width `nt` for [`vision_delta_sdpa_global_f16_blk`].
pub fn recommended_vision_delta_sdpa_global_f16_nt(profile: &TargetProfile) -> usize {
    recommended_vision_delta_sdpa_global_f16_nt_for_tiles(profile, 64, 64)
}

/// Resolution-adaptive `nt` for [`vision_delta_sdpa_global_f16_blk`]: on Apple Metal `d <= 64`,
/// selects `nt = 256` (`16` tiles/WG = `64` queries/WG, `9.5 KiB` SRAM, `1.86×` fewer K/V reads)
/// for `n_dirty_tiles >= 48` (720p/1080p) and `nt = 128` (`8` tiles/WG, `13.5 KiB`) for small grids.
pub fn recommended_vision_delta_sdpa_global_f16_nt_for_tiles(
    profile: &TargetProfile,
    n_dirty_tiles: usize,
    max_d: usize,
) -> usize {
    match profile.target {
        Target::Metal => {
            if n_dirty_tiles >= 48 && max_d <= 64 && profile.memory.max_workgroup_threads >= 256 {
                256
            } else {
                128
            }
        }
        Target::Cuda | Target::Rocm => 256
            .min(profile.memory.max_workgroup_threads as usize)
            .max(profile.subgroup.max_width.max(32) as usize),
        Target::Vulkan | Target::WebGpu | Target::Cpu => {
            64.min(profile.memory.max_workgroup_threads as usize).max(32)
        }
    }
}

/// Number of `2×2` macro-tiles processed per workgroup by [`vision_delta_sdpa_global_f16_blk`].
pub fn vision_delta_sdpa_global_f16_tiles_per_wg(profile: &TargetProfile, nt: usize) -> usize {
    match profile.target {
        Target::Metal => (nt / 32) * 2,
        Target::Cuda | Target::Rocm => (nt / profile.subgroup.preferred_width.max(32) as usize).max(1),
        Target::Vulkan | Target::WebGpu | Target::Cpu => (nt / 4).max(1),
    }
}

pub fn vision_delta_sdpa_global_f16_blk_spec(nt: usize, max_d: usize, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_sdpa_global_f16_blk",
        nt as u32,
        vision_delta_sdpa_global_f16_blk_shared_bytes(max_d, nt, tgt),
    )
}

pub fn vision_delta_window_sdpa_f16_blk_spec(nt: usize, max_d: usize, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_window_sdpa_f16_blk",
        nt as u32,
        vision_delta_window_sdpa_f16_blk_shared_bytes(max_d, nt, tgt),
    )
}

pub fn vision_delta_sdpa_global_f16_blk_validate(
    profile: &TargetProfile, nt: usize, max_d: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_sdpa_global_f16_blk_spec(nt, max_d, profile.target))
}

pub fn vision_delta_window_sdpa_f16_blk_validate(
    profile: &TargetProfile, nt: usize, max_d: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_window_sdpa_f16_blk_spec(nt, max_d, profile.target))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaSdpaF16TargetPlan {
    pub mrope_qkv_f16_spec: LaunchSpec,
    pub window_sdpa_f16_spec: LaunchSpec,
    pub global_sdpa_f16_spec: LaunchSpec,
}

pub fn plan_vision_delta_sdpa_f16_for_profile(
    profile: &TargetProfile,
    max_d: usize,
) -> Result<VisionDeltaSdpaF16TargetPlan, LaunchValidationError> {
    let mrope_nt = profile.recommended_norm_nt(128);
    let win_nt = recommended_vision_delta_window_sdpa_nt(profile);
    let glob_nt = recommended_vision_delta_sdpa_global_f16_nt_for_tiles(profile, 102, max_d);
    let mrope_qkv_f16_spec = vision_delta_mrope_qkv_f16_blk_spec(mrope_nt, VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2);
    let window_sdpa_f16_spec = vision_delta_window_sdpa_f16_blk_spec(win_nt, max_d, profile.target);
    let global_sdpa_f16_spec = vision_delta_sdpa_global_f16_blk_spec(glob_nt, max_d, profile.target);
    profile.validate_launch(&mrope_qkv_f16_spec)?;
    profile.validate_launch(&window_sdpa_f16_spec)?;
    profile.validate_launch(&global_sdpa_f16_spec)?;
    Ok(VisionDeltaSdpaF16TargetPlan { mrope_qkv_f16_spec, window_sdpa_f16_spec, global_sdpa_f16_spec })
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_window_sdpa_f16_handles<R: Runtime>(
    client: &ComputeClient<R>, q_handle: &cubecl::server::Handle, q_len: usize,
    k_f16_handle: &cubecl::server::Handle, v_f16_handle: &cubecl::server::Handle, kv_f16_words: usize,
    dirty_idx_handle: &cubecl::server::Handle, dirty_idx_len: usize, n_dirty_tiles: usize,
    out_handle: &cubecl::server::Handle, out_len: usize,
    params_handle: &cubecl::server::Handle, meta_handle: &cubecl::server::Handle,
    n_heads: usize, head_dim: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 { return Ok(()); }
    let profile = TargetProfile::from_runtime(client);
    let (max_d, safe_dirty) = (recommended_vision_delta_window_sdpa_max_d(head_dim), dirty_idx_len.max(1));
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_sdpa_f16_portable", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (n_dirty_tiles * 4 * n_heads) as u32;
        unsafe {
            vision_delta_sdpa_f16_portable::launch_unchecked::<f32, R>(
                client, Grid::Static(rows.div_ceil(block).max(1), 1, 1), Block::new_1d(block),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_f16_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(v_f16_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_SDPA_F16_META_LEN),
                max_d,
            );
        }
    } else {
        let nt = recommended_vision_delta_window_sdpa_nt(&profile);
        vision_delta_window_sdpa_f16_blk_validate(&profile, nt, max_d)?;
        unsafe {
            vision_delta_window_sdpa_f16_blk::launch_unchecked::<f32, R>(
                client, Grid::Static(n_dirty_tiles as u32, n_heads as u32, 1), Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_f16_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(v_f16_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_SDPA_F16_META_LEN),
                max_d, nt, profile.target,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_sdpa_global_f16_handles<R: Runtime>(
    client: &ComputeClient<R>, q_handle: &cubecl::server::Handle, q_len: usize,
    k_f16_handle: &cubecl::server::Handle, v_f16_handle: &cubecl::server::Handle, kv_f16_words: usize,
    dirty_idx_handle: &cubecl::server::Handle, dirty_idx_len: usize, n_dirty_tiles: usize,
    out_handle: &cubecl::server::Handle, out_len: usize,
    params_handle: &cubecl::server::Handle, meta_handle: &cubecl::server::Handle,
    n_heads: usize, head_dim: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 { return Ok(()); }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        return try_vision_delta_window_sdpa_f16_handles::<R>(
            client, q_handle, q_len, k_f16_handle, v_f16_handle, kv_f16_words, dirty_idx_handle,
            dirty_idx_len, n_dirty_tiles, out_handle, out_len, params_handle, meta_handle, n_heads, head_dim,
        );
    }
    let max_d = recommended_vision_delta_window_sdpa_max_d(head_dim);
    let nt = recommended_vision_delta_sdpa_global_f16_nt_for_tiles(&profile, n_dirty_tiles, max_d);
    vision_delta_sdpa_global_f16_blk_validate(&profile, nt, max_d)?;
    let tpw = vision_delta_sdpa_global_f16_tiles_per_wg(&profile, nt);
    let (gx, safe_dirty) = (n_dirty_tiles.div_ceil(tpw).max(1) as u32, dirty_idx_len.max(1));
    unsafe {
        vision_delta_sdpa_global_f16_blk::launch_unchecked::<f32, R>(
            client, Grid::Static(gx, n_heads as u32, 1), Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(q_handle.clone(), q_len),
            ArrayArg::from_raw_parts(k_f16_handle.clone(), kv_f16_words),
            ArrayArg::from_raw_parts(v_f16_handle.clone(), kv_f16_words),
            ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
            ArrayArg::from_raw_parts(out_handle.clone(), out_len),
            ArrayArg::from_raw_parts(params_handle.clone(), 1),
            ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_SDPA_F16_META_LEN),
            max_d, nt, profile.target,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_sdpa_f16_run<R: Runtime>(
    client: &ComputeClient<R>, q: &[f32], k_f16: &[u32], v_f16: &[u32],
    dirty_idx: &[u32], initial_out: Option<&[f32]>, grid: VisionGridThw,
    cfg: &VisionDeltaWindowSdpaConfig, is_global: bool,
) -> Result<Vec<f32>, LaunchValidationError> {
    assert!(cfg.head_dim <= VISION_DELTA_SDPA_F16_MAX_D && grid.h % 2 == 0 && grid.w % 2 == 0);
    let (n_tiles_total, n_full) = (grid.merged_tokens(2), grid.tokens());
    let n_dirty_tiles = match cfg.io_mode { VisionDeltaWindowSdpaIoMode::AllTiles => n_tiles_total, _ => dirty_idx.len() };
    let out_tokens = match cfg.io_mode { VisionDeltaWindowSdpaIoMode::Compact => n_dirty_tiles * 4, _ => n_full };
    let expected_out_len = out_tokens * cfg.n_heads * cfg.head_dim;
    let init_out = initial_out.map(|s| { assert_eq!(s.len(), expected_out_len); s.to_vec() }).unwrap_or_else(|| vec![0.0f32; expected_out_len]);
    if n_dirty_tiles == 0 { return Ok(init_out); }
    let (meta, dummy) = (cfg.pack_meta_grid(n_dirty_tiles, grid), [0u32]);
    let idx_slice = if dirty_idx.is_empty() { &dummy[..] } else { dirty_idx };
    let (qh, kh, vh, dh, oh, ph, mh) = (
        client.create_from_slice(f32::as_bytes(q)), client.create_from_slice(u32::as_bytes(k_f16)),
        client.create_from_slice(u32::as_bytes(v_f16)), client.create_from_slice(u32::as_bytes(idx_slice)),
        client.create_from_slice(f32::as_bytes(&init_out)), client.create_from_slice(f32::as_bytes(&[cfg.scale])),
        client.create_from_slice(u32::as_bytes(&meta)),
    );
    if is_global && grid.t == 1 {
        try_vision_delta_sdpa_global_f16_handles::<R>(client, &qh, q.len(), &kh, &vh, k_f16.len(), &dh, idx_slice.len(), n_dirty_tiles, &oh, expected_out_len, &ph, &mh, cfg.n_heads, cfg.head_dim)?;
    } else {
        try_vision_delta_window_sdpa_f16_handles::<R>(client, &qh, q.len(), &kh, &vh, k_f16.len(), &dh, idx_slice.len(), n_dirty_tiles, &oh, expected_out_len, &ph, &mh, cfg.n_heads, cfg.head_dim)?;
    }
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

#[allow(clippy::too_many_arguments)]
pub fn vision_delta_sdpa_f16_ref(
    q: &[f32], k_f16: &[u32], v_f16: &[u32], dirty_idx: &[u32],
    initial_out: Option<&[f32]>, grid: VisionGridThw, cfg: &VisionDeltaWindowSdpaConfig,
) -> Vec<f32> {
    let n_full = grid.tokens();
    let k_deq = dequant_kv_f16(k_f16, n_full, cfg.n_kv_heads, cfg.head_dim);
    let v_deq = dequant_kv_f16(v_f16, n_full, cfg.n_kv_heads, cfg.head_dim);
    vision_delta_window_sdpa_ref(q, &k_deq, &v_deq, dirty_idx, initial_out, grid, cfg)
}

fn build_sdpa_global_f16_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, max_d: usize, nt: usize, tgt: Target) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (F::as_type(&builder.scope), f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (q, k_f16, v_f16, dirty, out, params, meta) = (
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(), builder.input_array(ty_u32).into(),
        builder.input_array(ty_u32).into(), builder.output_array(ty_f).into(), builder.input_array(ty_f32).into(), builder.input_array(ty_u32).into(),
    );
    vision_delta_sdpa_global_f16_blk::expand::<F>(&mut builder.scope, q, k_f16, v_f16, dirty, out, params, meta, max_d, nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_sdpa_global_f16_blk_f_{}", elem_entry_suffix::<F>())))
}

fn build_window_sdpa_f16_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, max_d: usize, nt: usize, tgt: Target) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (F::as_type(&builder.scope), f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (q, k_f16, v_f16, dirty, out, params, meta) = (
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(), builder.input_array(ty_u32).into(),
        builder.input_array(ty_u32).into(), builder.output_array(ty_f).into(), builder.input_array(ty_f32).into(), builder.input_array(ty_u32).into(),
    );
    vision_delta_window_sdpa_f16_blk::expand::<F>(&mut builder.scope, q, k_f16, v_f16, dirty, out, params, meta, max_d, nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_window_sdpa_f16_blk_f_{}", elem_entry_suffix::<F>())))
}

pub fn lower_vision_delta_sdpa_global_f16_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, max_d: usize, nt: usize) -> Result<String, String> {
    compile_cuda_definition(build_sdpa_global_f16_blk_def::<F>(new_cuda_builder(), max_d, nt, Target::Cuda), arch)
}
pub fn lower_vision_delta_sdpa_global_f16_hip<F: Float + CubeElement>(arch: &AMDArchitecture, max_d: usize, nt: usize) -> Result<String, String> {
    compile_hip_definition(build_sdpa_global_f16_blk_def::<F>(new_hip_builder(arch), max_d, nt, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_sdpa_global_f16_metal<F: Float + CubeElement>(max_d: usize, nt: usize) -> Result<String, String> {
    compile_metal_definition(build_sdpa_global_f16_blk_def::<F>(new_metal_builder(), max_d, nt, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_sdpa_global_f16_wgsl<F: Float + CubeElement>(max_d: usize, nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_sdpa_global_f16_blk_def::<F>(new_wgsl_builder(), max_d, nt, Target::WebGpu))
}
pub fn lower_vision_delta_window_sdpa_f16_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, max_d: usize, nt: usize) -> Result<String, String> {
    compile_cuda_definition(build_window_sdpa_f16_blk_def::<F>(new_cuda_builder(), max_d, nt, Target::Cuda), arch)
}
pub fn lower_vision_delta_window_sdpa_f16_hip<F: Float + CubeElement>(arch: &AMDArchitecture, max_d: usize, nt: usize) -> Result<String, String> {
    compile_hip_definition(build_window_sdpa_f16_blk_def::<F>(new_hip_builder(arch), max_d, nt, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_window_sdpa_f16_metal<F: Float + CubeElement>(max_d: usize, nt: usize) -> Result<String, String> {
    compile_metal_definition(build_window_sdpa_f16_blk_def::<F>(new_metal_builder(), max_d, nt, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_window_sdpa_f16_wgsl<F: Float + CubeElement>(max_d: usize, nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_window_sdpa_f16_blk_def::<F>(new_wgsl_builder(), max_d, nt, Target::WebGpu))
}
