//! 18-target planner, self-contained `Q8_0` K/V host pack/dequant helpers, GPU launchers,
//! exact CPU oracles, and offline CUDA/HIP/Metal/WGSL lowering for [`crate::vision_delta_q8_kv`].

use super::{
    vision_delta_kv_pack_q8, vision_delta_kv_pack_q8_blk,
    vision_delta_kv_pack_q8_blk_shared_bytes, vision_delta_mrope_qkv_q8_blk_spec,
    vision_delta_sdpa_global_q8_kv_blk, vision_delta_sdpa_global_q8_kv_blk_shared_bytes,
    vision_delta_sdpa_global_q8_kv_portable, VISION_DELTA_Q8_KV_GROUP, VISION_DELTA_Q8_KV_MAX_D,
    VISION_DELTA_Q8_KV_PACK_META_LEN, VISION_DELTA_Q8_KV_SDPA_META_LEN,
};
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::VisionGridThw;
use crate::vision_delta_window_sdpa::{
    recommended_vision_delta_window_sdpa_max_d, vision_delta_window_sdpa_ref,
    VisionDeltaWindowSdpaConfig, VisionDeltaWindowSdpaIoMode,
};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaQ8KvPackIoMode {
    CompactInScatterFull = 0,
    FullInScatterFull = 1,
    AllTiles = 2,
}

#[inline]
pub const fn kv_q8_d_qwords(d: usize) -> usize { d.div_ceil(4) }

#[inline]
pub const fn kv_q8_d_swords(d: usize) -> usize { d.div_ceil(VISION_DELTA_Q8_KV_GROUP).div_ceil(2) }

#[inline]
pub const fn kv_q8_total_words(n_tokens: usize, n_kv_heads: usize, d: usize) -> usize {
    n_tokens * n_kv_heads * (kv_q8_d_qwords(d) + kv_q8_d_swords(d))
}

#[inline]
pub fn kv_q8_compression_vs_f32(d: usize) -> (f64, f64) {
    let f32_w = d as f64;
    (f32_w / kv_q8_d_qwords(d) as f64, f32_w / (kv_q8_d_qwords(d) + kv_q8_d_swords(d)) as f64)
}

pub fn pack_kv_q8(kv: &[f32], n_tokens: usize, n_kv_heads: usize, d: usize) -> Vec<u32> {
    assert_eq!(kv.len(), n_tokens * n_kv_heads * d, "pack_kv_q8 len mismatch");
    let rows = n_tokens * n_kv_heads;
    let (d_qwords, n_sblocks, d_swords) = (kv_q8_d_qwords(d), d.div_ceil(32), kv_q8_d_swords(d));
    let scale_off = rows * d_qwords;
    let mut out = vec![0u32; rows * (d_qwords + d_swords)];
    for r in 0..rows {
        let (src, qb, sb) = (&kv[r * d..(r + 1) * d], r * d_qwords, scale_off + r * d_swords);
        for sw in 0..d_swords {
            let mut sword = 0u32;
            for hi in 0..2usize {
                let blk = 2 * sw + hi;
                if blk >= n_sblocks { break; }
                let (b0, b1) = (blk * 32, (blk * 32 + 32).min(d));
                let amax = src[b0..b1].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let s_h = half::f16::from_f32(amax / 127.0);
                let s_f = s_h.to_f32();
                let inv = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
                sword |= (s_h.to_bits() as u32) << (hi * 16);
                for qw in 0..8usize {
                    let qi = blk * 8 + qw;
                    if qi >= d_qwords { break; }
                    let mut word = 0u32;
                    for e in 0..4usize {
                        let idx = b0 + qw * 4 + e;
                        if idx < d {
                            let q = (src[idx] * inv).round().clamp(-127.0, 127.0) as i8;
                            word |= (q as u8 as u32) << (e * 8);
                        }
                    }
                    out[qb + qi] = word;
                }
            }
            out[sb + sw] = sword;
        }
    }
    out
}

pub fn dequant_kv_q8(packed: &[u32], n_tokens: usize, n_kv_heads: usize, d: usize) -> Vec<f32> {
    let rows = n_tokens * n_kv_heads;
    let (d_qwords, d_swords) = (kv_q8_d_qwords(d), kv_q8_d_swords(d));
    assert_eq!(packed.len(), rows * (d_qwords + d_swords), "dequant_kv_q8 len mismatch");
    let scale_off = rows * d_qwords;
    let mut out = vec![0.0f32; rows * d];
    for r in 0..rows {
        let (qb, sb, dst) = (r * d_qwords, scale_off + r * d_swords, &mut out[r * d..(r + 1) * d]);
        for qi in 0..d_qwords {
            let blk = qi / 8;
            let sw = packed[sb + blk / 2];
            let scale = half::f16::from_bits(if blk % 2 == 0 { (sw & 0xFFFF) as u16 } else { (sw >> 16) as u16 }).to_f32();
            let word = packed[qb + qi];
            for e in 0..4usize {
                if 4 * qi + e < d { dst[4 * qi + e] = (((word >> (e * 8)) & 0xFF) as u8 as i8 as f32) * scale; }
            }
        }
    }
    out
}

pub fn pack_kv_q8_meta(
    n_dirty_tiles: usize, n_full_tokens: usize, n_kv_heads: usize, head_dim: usize, tile_unit: usize, io_mode: VisionDeltaQ8KvPackIoMode,
) -> [u32; VISION_DELTA_Q8_KV_PACK_META_LEN] {
    [n_dirty_tiles as u32, n_full_tokens as u32, n_kv_heads as u32, head_dim as u32, tile_unit.max(1) as u32, io_mode as u32, 0u32]
}

pub fn recommended_vision_delta_kv_pack_q8_nt(profile: &TargetProfile) -> usize {
    match profile.target {
        Target::Metal | Target::Cuda => 128.min(profile.memory.max_workgroup_threads as usize).max(32),
        _ => 64.min(profile.memory.max_workgroup_threads as usize).max(32),
    }
}

pub fn recommended_vision_delta_sdpa_global_q8_kv_nt(profile: &TargetProfile) -> usize {
    match profile.target {
        Target::Metal => 128,
        Target::Cuda | Target::Rocm => 256.min(profile.memory.max_workgroup_threads as usize).max(profile.subgroup.max_width.max(32) as usize),
        Target::Vulkan | Target::WebGpu | Target::Cpu => 64.min(profile.memory.max_workgroup_threads as usize).max(32),
    }
}

pub fn vision_delta_sdpa_global_q8_kv_tiles_per_wg(profile: &TargetProfile, nt: usize) -> usize {
    match profile.target {
        Target::Metal => (nt / 32) * 2,
        Target::Cuda | Target::Rocm => (nt / profile.subgroup.preferred_width.max(32) as usize).max(1),
        Target::Vulkan | Target::WebGpu | Target::Cpu => (nt / 4).max(1),
    }
}

pub fn vision_delta_kv_pack_q8_blk_spec(nt: usize, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d("vision_delta_kv_pack_q8_blk", nt as u32, vision_delta_kv_pack_q8_blk_shared_bytes(tgt))
}

pub fn vision_delta_sdpa_global_q8_kv_blk_spec(max_d: usize, nt: usize, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d("vision_delta_sdpa_global_q8_kv_blk", nt as u32, vision_delta_sdpa_global_q8_kv_blk_shared_bytes(max_d, nt, tgt))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaQ8KvTargetPlan {
    pub kv_pack_q8_spec: LaunchSpec,
    pub mrope_qkv_q8_spec: LaunchSpec,
    pub global_sdpa_q8_spec: LaunchSpec,
}

pub fn plan_vision_delta_q8_kv_for_profile(
    profile: &TargetProfile, max_d: usize,
) -> Result<VisionDeltaQ8KvTargetPlan, LaunchValidationError> {
    let (pack_nt, sdpa_nt) = (recommended_vision_delta_kv_pack_q8_nt(profile), recommended_vision_delta_sdpa_global_q8_kv_nt(profile));
    let kv_pack_q8_spec = vision_delta_kv_pack_q8_blk_spec(pack_nt, profile.target);
    let mrope_qkv_q8_spec = vision_delta_mrope_qkv_q8_blk_spec(pack_nt, profile.target);
    let global_sdpa_q8_spec = vision_delta_sdpa_global_q8_kv_blk_spec(max_d, sdpa_nt, profile.target);
    profile.validate_launch(&kv_pack_q8_spec)?;
    profile.validate_launch(&mrope_qkv_q8_spec)?;
    profile.validate_launch(&global_sdpa_q8_spec)?;
    Ok(VisionDeltaQ8KvTargetPlan { kv_pack_q8_spec, mrope_qkv_q8_spec, global_sdpa_q8_spec })
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_kv_pack_q8_handles<R: Runtime>(
    client: &ComputeClient<R>, k_in_handle: &cubecl::server::Handle, v_in_handle: &cubecl::server::Handle,
    kv_in_len: usize, dirty_idx_handle: &cubecl::server::Handle, dirty_idx_len: usize, n_dirty_tiles: usize,
    k_q8_out_handle: &cubecl::server::Handle, v_q8_out_handle: &cubecl::server::Handle, kv_q8_words: usize,
    meta_handle: &cubecl::server::Handle, n_kv_heads: usize, tile_unit: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 { return Ok(()); }
    let (profile, safe_dirty) = (TargetProfile::from_runtime(client), dirty_idx_len.max(1));
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_kv_pack_q8", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (n_dirty_tiles * tile_unit.max(1) * n_kv_heads) as u32;
        unsafe {
            vision_delta_kv_pack_q8::launch_unchecked::<f32, R>(
                client, Grid::Static(rows.div_ceil(block).max(1), 1, 1), Block::new_1d(block),
                ArrayArg::from_raw_parts(k_in_handle.clone(), kv_in_len), ArrayArg::from_raw_parts(v_in_handle.clone(), kv_in_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty), ArrayArg::from_raw_parts(k_q8_out_handle.clone(), kv_q8_words),
                ArrayArg::from_raw_parts(v_q8_out_handle.clone(), kv_q8_words), ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_Q8_KV_PACK_META_LEN),
            );
        }
    } else {
        let nt = recommended_vision_delta_kv_pack_q8_nt(&profile);
        profile.validate_launch(&vision_delta_kv_pack_q8_blk_spec(nt, profile.target))?;
        unsafe {
            vision_delta_kv_pack_q8_blk::launch_unchecked::<f32, R>(
                client, Grid::Static(n_dirty_tiles as u32, n_kv_heads as u32, 1), Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(k_in_handle.clone(), kv_in_len), ArrayArg::from_raw_parts(v_in_handle.clone(), kv_in_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty), ArrayArg::from_raw_parts(k_q8_out_handle.clone(), kv_q8_words),
                ArrayArg::from_raw_parts(v_q8_out_handle.clone(), kv_q8_words), ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_Q8_KV_PACK_META_LEN),
                nt, profile.target,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_sdpa_global_q8_kv_handles<R: Runtime>(
    client: &ComputeClient<R>, q_handle: &cubecl::server::Handle, q_len: usize,
    k_q8_handle: &cubecl::server::Handle, v_q8_handle: &cubecl::server::Handle, kv_q8_words: usize,
    dirty_idx_handle: &cubecl::server::Handle, dirty_idx_len: usize, n_dirty_tiles: usize,
    out_handle: &cubecl::server::Handle, out_len: usize,
    params_handle: &cubecl::server::Handle, meta_handle: &cubecl::server::Handle,
    n_heads: usize, head_dim: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 { return Ok(()); }
    let (profile, max_d, safe_dirty) = (TargetProfile::from_runtime(client), recommended_vision_delta_window_sdpa_max_d(head_dim), dirty_idx_len.max(1));
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_sdpa_global_q8_kv_portable", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (n_dirty_tiles * 4 * n_heads) as u32;
        unsafe {
            vision_delta_sdpa_global_q8_kv_portable::launch_unchecked::<f32, R>(
                client, Grid::Static(rows.div_ceil(block).max(1), 1, 1), Block::new_1d(block),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len), ArrayArg::from_raw_parts(k_q8_handle.clone(), kv_q8_words),
                ArrayArg::from_raw_parts(v_q8_handle.clone(), kv_q8_words), ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len), ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_Q8_KV_SDPA_META_LEN), max_d,
            );
        }
    } else {
        let nt = recommended_vision_delta_sdpa_global_q8_kv_nt(&profile);
        profile.validate_launch(&vision_delta_sdpa_global_q8_kv_blk_spec(max_d, nt, profile.target))?;
        let tpw = vision_delta_sdpa_global_q8_kv_tiles_per_wg(&profile, nt);
        let gx = n_dirty_tiles.div_ceil(tpw).max(1) as u32;
        unsafe {
            vision_delta_sdpa_global_q8_kv_blk::launch_unchecked::<f32, R>(
                client, Grid::Static(gx, n_heads as u32, 1), Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len), ArrayArg::from_raw_parts(k_q8_handle.clone(), kv_q8_words),
                ArrayArg::from_raw_parts(v_q8_handle.clone(), kv_q8_words), ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len), ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_Q8_KV_SDPA_META_LEN), max_d, nt, profile.target,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_kv_pack_q8_run<R: Runtime>(
    client: &ComputeClient<R>, k_in: &[f32], v_in: &[f32], dirty_idx: &[u32],
    init_k_q8: &[u32], init_v_q8: &[u32], n_full_tokens: usize, n_kv_heads: usize,
    head_dim: usize, tile_unit: usize, io_mode: VisionDeltaQ8KvPackIoMode,
) -> Result<(Vec<u32>, Vec<u32>), LaunchValidationError> {
    assert_eq!(k_in.len(), v_in.len());
    let expected_words = kv_q8_total_words(n_full_tokens, n_kv_heads, head_dim);
    assert_eq!(init_k_q8.len(), expected_words); assert_eq!(init_v_q8.len(), expected_words);
    let n_dirty_tiles = match io_mode { VisionDeltaQ8KvPackIoMode::AllTiles => n_full_tokens / tile_unit.max(1), _ => dirty_idx.len() };
    if n_dirty_tiles == 0 { return Ok((init_k_q8.to_vec(), init_v_q8.to_vec())); }
    let (meta, dummy) = (pack_kv_q8_meta(n_dirty_tiles, n_full_tokens, n_kv_heads, head_dim, tile_unit, io_mode), [0u32]);
    let idx_s = if dirty_idx.is_empty() { &dummy[..] } else { dirty_idx };
    let (kh, vh, dh, kqh, vqh, mh) = (
        client.create_from_slice(f32::as_bytes(k_in)), client.create_from_slice(f32::as_bytes(v_in)),
        client.create_from_slice(u32::as_bytes(idx_s)), client.create_from_slice(u32::as_bytes(init_k_q8)),
        client.create_from_slice(u32::as_bytes(init_v_q8)), client.create_from_slice(u32::as_bytes(&meta)),
    );
    try_vision_delta_kv_pack_q8_handles::<R>(client, &kh, &vh, k_in.len(), &dh, idx_s.len(), n_dirty_tiles, &kqh, &vqh, expected_words, &mh, n_kv_heads, tile_unit)?;
    Ok((u32::from_bytes(&client.read_one_unchecked(kqh)).to_vec(), u32::from_bytes(&client.read_one_unchecked(vqh)).to_vec()))
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_sdpa_global_q8_kv_run<R: Runtime>(
    client: &ComputeClient<R>, q: &[f32], k_q8: &[u32], v_q8: &[u32], dirty_idx: &[u32],
    initial_out: Option<&[f32]>, grid: VisionGridThw, cfg: &VisionDeltaWindowSdpaConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    assert!(cfg.head_dim <= VISION_DELTA_Q8_KV_MAX_D && grid.t == 1 && grid.h % 2 == 0 && grid.w % 2 == 0);
    let (n_tiles_total, n_full) = (grid.merged_tokens(2), grid.tokens());
    let n_dirty_tiles = match cfg.io_mode { VisionDeltaWindowSdpaIoMode::AllTiles => n_tiles_total, _ => dirty_idx.len() };
    let out_tokens = match cfg.io_mode { VisionDeltaWindowSdpaIoMode::Compact => n_dirty_tiles * 4, _ => n_full };
    let expected_out_len = out_tokens * cfg.n_heads * cfg.head_dim;
    let init_out = initial_out.map(|s| { assert_eq!(s.len(), expected_out_len); s.to_vec() }).unwrap_or_else(|| vec![0.0f32; expected_out_len]);
    if n_dirty_tiles == 0 { return Ok(init_out); }
    let (meta, dummy) = (cfg.pack_meta_grid(n_dirty_tiles, grid), [0u32]);
    let idx_s = if dirty_idx.is_empty() { &dummy[..] } else { dirty_idx };
    let (qh, kh, vh, dh, oh, ph, mh) = (
        client.create_from_slice(f32::as_bytes(q)), client.create_from_slice(u32::as_bytes(k_q8)),
        client.create_from_slice(u32::as_bytes(v_q8)), client.create_from_slice(u32::as_bytes(idx_s)),
        client.create_from_slice(f32::as_bytes(&init_out)), client.create_from_slice(f32::as_bytes(&[cfg.scale])),
        client.create_from_slice(u32::as_bytes(&meta)),
    );
    try_vision_delta_sdpa_global_q8_kv_handles::<R>(client, &qh, q.len(), &kh, &vh, k_q8.len(), &dh, idx_s.len(), n_dirty_tiles, &oh, expected_out_len, &ph, &mh, cfg.n_heads, cfg.head_dim)?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

#[allow(clippy::too_many_arguments)]
pub fn vision_delta_kv_pack_q8_ref(
    k_in: &[f32], v_in: &[f32], dirty_idx: &[u32], init_k_q8: &[u32], init_v_q8: &[u32],
    n_full_tokens: usize, n_kv_heads: usize, head_dim: usize, tile_unit: usize, io_mode: VisionDeltaQ8KvPackIoMode,
) -> (Vec<u32>, Vec<u32>) {
    let (mut k_out, mut v_out) = (init_k_q8.to_vec(), init_v_q8.to_vec());
    let (dq, ds, unit) = (kv_q8_d_qwords(head_dim), kv_q8_d_swords(head_dim), tile_unit.max(1));
    let (scale_off, local_soff) = (n_full_tokens * n_kv_heads * dq, n_kv_heads * dq);
    let n_dirty_tiles = match io_mode { VisionDeltaQ8KvPackIoMode::AllTiles => n_full_tokens / unit, _ => dirty_idx.len() };
    for slot in 0..n_dirty_tiles {
        let tile = match io_mode { VisionDeltaQ8KvPackIoMode::AllTiles => slot, _ => dirty_idx[slot] as usize };
        for sub in 0..unit {
            let out_tok = tile * unit + sub;
            let in_tok = match io_mode { VisionDeltaQ8KvPackIoMode::FullInScatterFull => out_tok, _ => slot * unit + sub };
            let kp = pack_kv_q8(&k_in[in_tok * n_kv_heads * head_dim..(in_tok + 1) * n_kv_heads * head_dim], 1, n_kv_heads, head_dim);
            let vp = pack_kv_q8(&v_in[in_tok * n_kv_heads * head_dim..(in_tok + 1) * n_kv_heads * head_dim], 1, n_kv_heads, head_dim);
            for h in 0..n_kv_heads {
                let row = out_tok * n_kv_heads + h;
                k_out[row * dq..(row + 1) * dq].copy_from_slice(&kp[h * dq..(h + 1) * dq]);
                v_out[row * dq..(row + 1) * dq].copy_from_slice(&vp[h * dq..(h + 1) * dq]);
                k_out[scale_off + row * ds..scale_off + (row + 1) * ds].copy_from_slice(&kp[local_soff + h * ds..local_soff + (h + 1) * ds]);
                v_out[scale_off + row * ds..scale_off + (row + 1) * ds].copy_from_slice(&vp[local_soff + h * ds..local_soff + (h + 1) * ds]);
            }
        }
    }
    (k_out, v_out)
}

#[allow(clippy::too_many_arguments)]
pub fn vision_delta_sdpa_global_q8_kv_ref(
    q: &[f32], k_q8: &[u32], v_q8: &[u32], dirty_idx: &[u32],
    initial_out: Option<&[f32]>, grid: VisionGridThw, cfg: &VisionDeltaWindowSdpaConfig,
) -> Vec<f32> {
    let n_full = grid.tokens();
    let k_deq = dequant_kv_q8(k_q8, n_full, cfg.n_kv_heads, cfg.head_dim);
    let v_deq = dequant_kv_q8(v_q8, n_full, cfg.n_kv_heads, cfg.head_dim);
    vision_delta_window_sdpa_ref(q, &k_deq, &v_deq, dirty_idx, initial_out, grid, cfg)
}

fn build_kv_pack_q8_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, nt: usize, tgt: Target) -> KernelDefinition {
    let (ty_f, ty_u32) = (F::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (k_in, v_in, dirty, k_q8, v_q8, meta) = (
        builder.input_array(ty_f).into(), builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(),
        builder.output_array(ty_u32).into(), builder.output_array(ty_u32).into(), builder.input_array(ty_u32).into(),
    );
    vision_delta_kv_pack_q8_blk::expand::<F>(&mut builder.scope, k_in, v_in, dirty, k_q8, v_q8, meta, nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_kv_pack_q8_blk_f_{}", elem_entry_suffix::<F>())))
}

fn build_sdpa_global_q8_kv_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, max_d: usize, nt: usize, tgt: Target) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (F::as_type(&builder.scope), f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (q, k_q8, v_q8, dirty, out, params, meta) = (
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(), builder.input_array(ty_u32).into(),
        builder.input_array(ty_u32).into(), builder.output_array(ty_f).into(), builder.input_array(ty_f32).into(),
        builder.input_array(ty_u32).into(),
    );
    vision_delta_sdpa_global_q8_kv_blk::expand::<F>(&mut builder.scope, q, k_q8, v_q8, dirty, out, params, meta, max_d, nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_sdpa_global_q8_kv_blk_f_{}", elem_entry_suffix::<F>())))
}

pub fn lower_vision_delta_kv_pack_q8_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, nt: usize) -> Result<String, String> {
    compile_cuda_definition(build_kv_pack_q8_blk_def::<F>(new_cuda_builder(), nt, Target::Cuda), arch)
}
pub fn lower_vision_delta_kv_pack_q8_hip<F: Float + CubeElement>(arch: &AMDArchitecture, nt: usize) -> Result<String, String> {
    compile_hip_definition(build_kv_pack_q8_blk_def::<F>(new_hip_builder(arch), nt, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_kv_pack_q8_metal<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_metal_definition(build_kv_pack_q8_blk_def::<F>(new_metal_builder(), nt, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_kv_pack_q8_wgsl<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_kv_pack_q8_blk_def::<F>(new_wgsl_builder(), nt, Target::WebGpu))
}
pub fn lower_vision_delta_sdpa_global_q8_kv_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, max_d: usize, nt: usize) -> Result<String, String> {
    compile_cuda_definition(build_sdpa_global_q8_kv_blk_def::<F>(new_cuda_builder(), max_d, nt, Target::Cuda), arch)
}
pub fn lower_vision_delta_sdpa_global_q8_kv_hip<F: Float + CubeElement>(arch: &AMDArchitecture, max_d: usize, nt: usize) -> Result<String, String> {
    compile_hip_definition(build_sdpa_global_q8_kv_blk_def::<F>(new_hip_builder(arch), max_d, nt, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_sdpa_global_q8_kv_metal<F: Float + CubeElement>(max_d: usize, nt: usize) -> Result<String, String> {
    compile_metal_definition(build_sdpa_global_q8_kv_blk_def::<F>(new_metal_builder(), max_d, nt, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_sdpa_global_q8_kv_wgsl<F: Float + CubeElement>(max_d: usize, nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_sdpa_global_q8_kv_blk_def::<F>(new_wgsl_builder(), max_d, nt, Target::WebGpu))
}
