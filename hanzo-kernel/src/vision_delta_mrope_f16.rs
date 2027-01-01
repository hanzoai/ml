//! Zero-extra-dispatch dirty-tile 3D M-RoPE + packed `F16` (`2×f16/u32`) K/V cache scatter DSL
//! kernels for Wave 11 `DeltaViT` encoders (`7` explicit bindings, `2,048 B` SRAM `< 16 KiB`).
#![allow(unstable_name_collisions)]

use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::{VisionGridThw, VisionMRoPEConfig};
use crate::vision_delta_mrope::{
    vision_delta_mrope_qk_ref, VisionDeltaMRoPEIoMode, VISION_DELTA_MROPE_MAX_D,
    VISION_DELTA_MROPE_MAX_UNIT,
};
use crate::vision_delta_sdpa_f16::dequant_kv_f16;
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Portable IEEE-754 round-to-nearest-even `f32 -> f16` bit conversion (`u32` in low 16 bits).
/// Works identically across CUDA, ROCm, Metal, Vulkan, WebGPU/WGSL, and CPU.
#[device]
pub fn f32_to_f16_bits(v: f32) -> u32 {
    let bits = u32::reinterpret(v);
    let sign = (bits >> 16u32) & 0x8000u32;
    let abs_bits = bits & 0x7FFF_FFFFu32;
    let mut out = 0u32;
    if abs_bits >= 0x4780_0000u32 {
        out = select(abs_bits > 0x7F80_0000u32, 0x7E00u32, 0x7C00u32);
    } else if abs_bits < 0x3880_0000u32 {
        if abs_bits >= 0x3300_0000u32 {
            let exp = abs_bits >> 23u32;
            let shift = 126u32 - exp;
            let mant = (abs_bits & 0x007F_FFFFu32) | 0x0080_0000u32;
            let half_bit = 1u32 << (shift - 1u32);
            let round = mant + half_bit - 1u32 + ((mant >> shift) & 1u32);
            out = round >> shift;
        }
    } else {
        let exp = (abs_bits >> 23u32) - 112u32;
        let mant = abs_bits & 0x007F_FFFFu32;
        let rounded = (exp << 10u32) + (mant >> 13u32);
        let rem = mant & 0x1FFFu32;
        let bump = select(
            rem > 0x1000u32 || (rem == 0x1000u32 && (rounded & 1u32) != 0u32),
            1u32,
            0u32,
        );
        out = rounded + bump;
    }
    sign | out
}

/// Pack two `f32` values into one 32-bit aligned `2×f16` `u32` word (`lo = f16(a)`, `hi = f16(b)`).
#[device]
pub fn pack_f16x2(a: f32, b: f32) -> u32 {
    f32_to_f16_bits(a) | (f32_to_f16_bits(b) << 16u32)
}

/// Portable CPU/fallback dirty-tile 3D M-RoPE writing rotated `q_out` (`F`) plus packed `2×f16/u32`
/// `k_f16_out` and `v_f16_out` (`7` bindings, `0.00e0` clean-token drift).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_mrope_qkv_f16<F: Float>(
    x_in: &Array<F>,
    dirty_indices: &Array<u32>,
    inv_freq: &Array<f32>,
    q_out: &mut Array<F>,
    k_f16_out: &mut Array<u32>,
    v_f16_out: &mut Array<u32>,
    meta: &Array<u32>,
) {
    let (n_dirty, h, w) = (meta[0] as usize, meta[1] as usize, meta[2] as usize);
    let (n_q_heads, n_kv_heads, d, m) = (meta[3] as usize, meta[4] as usize, meta[5] as usize, meta[6] as usize);
    let (interleaved, io_mode, t_offset) = (meta[7], meta[8], meta[9] as usize);

    let unit = m * m;
    let row = ABSOLUTE_POS;
    if row < n_dirty * unit * n_q_heads {
        let head = row % n_q_heads;
        let p_idx = row / n_q_heads;
        let (slot, sub) = (p_idx / unit, p_idx % unit);
        let tile_idx = dirty_indices[slot] as usize;
        let (mh, mw) = (h / m, w / m);
        let per_frame = mh * mw;
        let (ti, rem) = (tile_idx / per_frame, tile_idx % per_frame);
        let (br, bc, ir, ic) = (rem / mw, rem % mw, sub / m, sub % m);
        let (tf, hf, wf) = (
            f32::cast_from((t_offset + ti) as u32),
            f32::cast_from((br * m + ir) as u32),
            f32::cast_from((bc * m + ic) as u32),
        );
        let tok = if io_mode == 0u32 {
            slot * unit + sub
        } else if io_mode == 1u32 {
            tile_idx * unit + sub
        } else {
            (ti * h + br * m + ir) * w + (bc * m + ic)
        };
        let d2 = d / 2usize;
        let (qb, kv_wb, write_kv) = ((tok * n_q_heads + head) * d, (tok * n_kv_heads + head) * d2, head < n_kv_heads);

        if interleaved == 1u32 {
            for j in 0..d2 {
                let ax = meta[10usize + j];
                let angle = select(ax == 0u32, tf, select(ax == 1u32, hf, wf)) * inv_freq[j];
                let (c, s) = (angle.cos(), angle.sin());
                let (a, b) = (f32::cast_from(x_in[qb + 2usize * j]), f32::cast_from(x_in[qb + 2usize * j + 1usize]));
                let (r0, r1) = (a * c - b * s, a * s + b * c);
                q_out[qb + 2usize * j] = F::cast_from(r0);
                q_out[qb + 2usize * j + 1usize] = F::cast_from(r1);
                if write_kv {
                    k_f16_out[kv_wb + j] = pack_f16x2(r0, r1);
                    v_f16_out[kv_wb + j] = pack_f16x2(a, b);
                }
            }
        } else {
            let d4 = d / 4usize;
            for p in 0..d4 {
                let (j0, j1) = (2usize * p, 2usize * p + 1usize);
                let (ax0, ax1) = (meta[10usize + j0], meta[10usize + j1]);
                let ang0 = select(ax0 == 0u32, tf, select(ax0 == 1u32, hf, wf)) * inv_freq[j0];
                let ang1 = select(ax1 == 0u32, tf, select(ax1 == 1u32, hf, wf)) * inv_freq[j1];
                let (c0, s0, c1, s1) = (ang0.cos(), ang0.sin(), ang1.cos(), ang1.sin());
                let (a0, b0) = (f32::cast_from(x_in[qb + j0]), f32::cast_from(x_in[qb + d2 + j0]));
                let (a1, b1) = (f32::cast_from(x_in[qb + j1]), f32::cast_from(x_in[qb + d2 + j1]));
                let (lo0, hi0, lo1, hi1) = (a0 * c0 - b0 * s0, a0 * s0 + b0 * c0, a1 * c1 - b1 * s1, a1 * s1 + b1 * c1);
                q_out[qb + j0] = F::cast_from(lo0); q_out[qb + j1] = F::cast_from(lo1);
                q_out[qb + d2 + j0] = F::cast_from(hi0); q_out[qb + d2 + j1] = F::cast_from(hi1);
                if write_kv {
                    k_f16_out[kv_wb + p] = pack_f16x2(lo0, lo1);
                    k_f16_out[kv_wb + d4 + p] = pack_f16x2(hi0, hi1);
                    v_f16_out[kv_wb + p] = pack_f16x2(a0, a1);
                    v_f16_out[kv_wb + d4 + p] = pack_f16x2(b0, b1);
                }
            }
        }
    }
}

/// Cooperative workgroup-per-dirty-tile fused 3D M-RoPE + packed `F16` K/V cache scatter kernel
/// (`Grid::Static(n_dirty, 1, 1)`, `2,048 B` SRAM, `7` explicit bindings, WebGPU-safe).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_mrope_qkv_f16_blk<F: Float>(
    x_in: &Array<F>,
    dirty_indices: &Array<u32>,
    inv_freq: &Array<f32>,
    q_out: &mut Array<F>,
    k_f16_out: &mut Array<u32>,
    v_f16_out: &mut Array<u32>,
    meta: &Array<u32>,
    #[comptime] max_unit: usize,
    #[comptime] max_d2: usize,
) {
    let (slot, t, step) = (CUBE_POS as usize, UNIT_POS as usize, CUBE_DIM as usize);
    let (h, w, n_q_heads, n_kv_heads) = (meta[1] as usize, meta[2] as usize, meta[3] as usize, meta[4] as usize);
    let (d, m, interleaved, io_mode, t_offset) = (meta[5] as usize, meta[6] as usize, meta[7], meta[8], meta[9] as usize);

    let (d2, unit) = (d / 2usize, m * m);
    let tile_idx = dirty_indices[slot] as usize;
    let (mh, mw) = (h / m, w / m);
    let per_frame = mh * mw;
    let (ti, rem) = (tile_idx / per_frame, tile_idx % per_frame);
    let (br, bc) = (rem / mw, rem % mw);

    let mut s_cos = SharedMemory::<f32>::new(max_unit * max_d2);
    let mut s_sin = SharedMemory::<f32>::new(max_unit * max_d2);

    let total_cs = unit * d2;
    let mut p = t;
    while p < total_cs {
        let (sub, j) = (p / d2, p % d2);
        let (ir, ic, ax) = (sub / m, sub % m, meta[10usize + j]);
        let pos = select(
            ax == 0u32, f32::cast_from((t_offset + ti) as u32),
            select(ax == 1u32, f32::cast_from((br * m + ir) as u32), f32::cast_from((bc * m + ic) as u32)),
        );
        let angle = pos * inv_freq[j];
        s_cos[sub * max_d2 + j] = angle.cos();
        s_sin[sub * max_d2 + j] = angle.sin();
        p += step;
    }
    sync_cube();

    if interleaved == 1u32 {
        let total = unit * n_q_heads * d2;
        let mut idx = t;
        while idx < total {
            let (j, rem_h) = (idx % d2, idx / d2);
            let (head, sub) = (rem_h % n_q_heads, rem_h / n_q_heads);
            let tok = if io_mode == 0u32 { slot * unit + sub } else if io_mode == 1u32 { tile_idx * unit + sub } else { (ti * h + br * m + sub / m) * w + (bc * m + sub % m) };
            let qb = (tok * n_q_heads + head) * d;
            let (c, s) = (s_cos[sub * max_d2 + j], s_sin[sub * max_d2 + j]);
            let (a, b) = (f32::cast_from(x_in[qb + 2usize * j]), f32::cast_from(x_in[qb + 2usize * j + 1usize]));
            let (r0, r1) = (a * c - b * s, a * s + b * c);
            q_out[qb + 2usize * j] = F::cast_from(r0);
            q_out[qb + 2usize * j + 1usize] = F::cast_from(r1);
            if head < n_kv_heads {
                let kv_wb = (tok * n_kv_heads + head) * d2 + j;
                k_f16_out[kv_wb] = pack_f16x2(r0, r1);
                v_f16_out[kv_wb] = pack_f16x2(a, b);
            }
            idx += step;
        }
    } else {
        let d4 = d / 4usize;
        let total = unit * n_q_heads * d4;
        let mut idx = t;
        while idx < total {
            let (qpair, rem_h) = (idx % d4, idx / d4);
            let (head, sub) = (rem_h % n_q_heads, rem_h / n_q_heads);
            let tok = if io_mode == 0u32 { slot * unit + sub } else if io_mode == 1u32 { tile_idx * unit + sub } else { (ti * h + br * m + sub / m) * w + (bc * m + sub % m) };
            let qb = (tok * n_q_heads + head) * d;
            let (j0, j1, cs_base) = (2usize * qpair, 2usize * qpair + 1usize, sub * max_d2);
            let (c0, s0, c1, s1) = (s_cos[cs_base + j0], s_sin[cs_base + j0], s_cos[cs_base + j1], s_sin[cs_base + j1]);
            let (a0, b0) = (f32::cast_from(x_in[qb + j0]), f32::cast_from(x_in[qb + d2 + j0]));
            let (a1, b1) = (f32::cast_from(x_in[qb + j1]), f32::cast_from(x_in[qb + d2 + j1]));
            let (lo0, hi0, lo1, hi1) = (a0 * c0 - b0 * s0, a0 * s0 + b0 * c0, a1 * c1 - b1 * s1, a1 * s1 + b1 * c1);
            q_out[qb + j0] = F::cast_from(lo0); q_out[qb + j1] = F::cast_from(lo1);
            q_out[qb + d2 + j0] = F::cast_from(hi0); q_out[qb + d2 + j1] = F::cast_from(hi1);
            if head < n_kv_heads {
                let kv_wb = (tok * n_kv_heads + head) * d2;
                k_f16_out[kv_wb + qpair] = pack_f16x2(lo0, lo1);
                k_f16_out[kv_wb + d4 + qpair] = pack_f16x2(hi0, hi1);
                v_f16_out[kv_wb + qpair] = pack_f16x2(a0, a1);
                v_f16_out[kv_wb + d4 + qpair] = pack_f16x2(b0, b1);
            }
            idx += step;
        }
    }
}

#[inline]
pub const fn vision_delta_mrope_qkv_f16_blk_shared_bytes(max_unit: usize, max_d2: usize) -> usize {
    2 * max_unit * max_d2 * std::mem::size_of::<f32>()
}

pub fn vision_delta_mrope_qkv_f16_blk_spec(nt: usize, max_unit: usize, max_d2: usize) -> LaunchSpec {
    LaunchSpec::new_1d("vision_delta_mrope_qkv_f16_blk", nt as u32, vision_delta_mrope_qkv_f16_blk_shared_bytes(max_unit, max_d2))
}

pub fn vision_delta_mrope_qkv_f16_blk_validate(
    profile: &TargetProfile, nt: usize, max_unit: usize, max_d2: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_mrope_qkv_f16_blk_spec(nt, max_unit, max_d2))
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_mrope_qkv_f16_handles<R: Runtime>(
    client: &ComputeClient<R>, x_handle: &cubecl::server::Handle, x_len: usize,
    dirty_idx_handle: &cubecl::server::Handle, n_dirty: usize,
    inv_freq_handle: &cubecl::server::Handle, inv_freq_len: usize,
    q_out_handle: &cubecl::server::Handle, k_f16_out_handle: &cubecl::server::Handle,
    v_f16_out_handle: &cubecl::server::Handle, kv_f16_words: usize,
    meta_handle: &cubecl::server::Handle, meta_len: usize,
    spatial_merge_size: usize, n_q_heads: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty == 0 { return Ok(()); }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_mrope_qkv_f16", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (n_dirty * spatial_merge_size * spatial_merge_size * n_q_heads) as u32;
        unsafe {
            vision_delta_mrope_qkv_f16::launch_unchecked::<f32, R>(
                client, Grid::Static(rows.div_ceil(block).max(1), 1, 1), Block::new_1d(block),
                ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty),
                ArrayArg::from_raw_parts(inv_freq_handle.clone(), inv_freq_len),
                ArrayArg::from_raw_parts(q_out_handle.clone(), x_len),
                ArrayArg::from_raw_parts(k_f16_out_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(v_f16_out_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len),
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        vision_delta_mrope_qkv_f16_blk_validate(&profile, nt, VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2)?;
        unsafe {
            vision_delta_mrope_qkv_f16_blk::launch_unchecked::<f32, R>(
                client, Grid::Static(n_dirty as u32, 1, 1), Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(x_handle.clone(), x_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty),
                ArrayArg::from_raw_parts(inv_freq_handle.clone(), inv_freq_len),
                ArrayArg::from_raw_parts(q_out_handle.clone(), x_len),
                ArrayArg::from_raw_parts(k_f16_out_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(v_f16_out_handle.clone(), kv_f16_words),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len),
                VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn vision_delta_mrope_qkv_f16_ref(
    x_in: &[f32], dirty_idx: &[u32], init_q: Option<&[f32]>, init_k_f16: Option<&[u32]>, init_v_f16: Option<&[u32]>,
    grid: VisionGridThw, n_q_heads: usize, n_kv_heads: usize, cfg: &VisionMRoPEConfig,
    io_mode: VisionDeltaMRoPEIoMode, t_offset: usize,
) -> (Vec<f32>, Vec<u32>, Vec<u32>) {
    let n_tokens = x_in.len() / (n_q_heads * cfg.head_dim);
    let init_k_f32 = init_k_f16.map(|p| dequant_kv_f16(p, n_tokens, n_kv_heads, cfg.head_dim));
    let (q_out, k_f32) = vision_delta_mrope_qk_ref(x_in, x_in, dirty_idx, init_q, init_k_f32.as_deref(), grid, n_q_heads, n_kv_heads, cfg, io_mode, t_offset);
    let (d, d_words) = (cfg.head_dim, cfg.head_dim.div_ceil(2));
    let mut k_f16_out = init_k_f16.map(|s| s.to_vec()).unwrap_or_else(|| vec![0u32; n_tokens * n_kv_heads * d_words]);
    let mut v_f16_out = init_v_f16.map(|s| s.to_vec()).unwrap_or_else(|| vec![0u32; n_tokens * n_kv_heads * d_words]);
    let (m, mh, mw) = (cfg.spatial_merge_size.max(1), grid.h / cfg.spatial_merge_size.max(1), grid.w / cfg.spatial_merge_size.max(1));
    let (unit, per_frame) = (m * m, mh * mw);
    for (slot, &raw_tile) in dirty_idx.iter().enumerate() {
        let tile = raw_tile as usize;
        let (ti, rem) = (tile / per_frame, tile % per_frame);
        let (br, bc) = (rem / mw, rem % mw);
        for sub in 0..unit {
            let tok = match io_mode {
                VisionDeltaMRoPEIoMode::Compact => slot * unit + sub,
                VisionDeltaMRoPEIoMode::ScatterFullMerged => tile * unit + sub,
                VisionDeltaMRoPEIoMode::ScatterFullRaster => (ti * grid.h + br * m + sub / m) * grid.w + (bc * m + sub % m),
            };
            for h in 0..n_kv_heads {
                let (kb, wb) = ((tok * n_kv_heads + h) * d, (tok * n_kv_heads + h) * d_words);
                for w_i in 0..d_words {
                    let lo_k = half::f16::from_f32(k_f32[kb + 2 * w_i]).to_bits() as u32;
                    let hi_k = if 2 * w_i + 1 < d { half::f16::from_f32(k_f32[kb + 2 * w_i + 1]).to_bits() as u32 } else { 0 };
                    k_f16_out[wb + w_i] = lo_k | (hi_k << 16);
                    let lo_v = half::f16::from_f32(x_in[kb + 2 * w_i]).to_bits() as u32;
                    let hi_v = if 2 * w_i + 1 < d { half::f16::from_f32(x_in[kb + 2 * w_i + 1]).to_bits() as u32 } else { 0 };
                    v_f16_out[wb + w_i] = lo_v | (hi_v << 16);
                }
            }
        }
    }
    (q_out, k_f16_out, v_f16_out)
}

fn build_mrope_qkv_f16_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, nt: usize) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (F::as_type(&builder.scope), f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (x_in, dirty, inv_freq, q_out, k_f16, v_f16, meta) = (
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(), builder.input_array(ty_f32).into(),
        builder.output_array(ty_f).into(), builder.output_array(ty_u32).into(), builder.output_array(ty_u32).into(),
        builder.input_array(ty_u32).into(),
    );
    vision_delta_mrope_qkv_f16_blk::expand::<F>(&mut builder.scope, x_in, dirty, inv_freq, q_out, k_f16, v_f16, meta, VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_mrope_qkv_f16_blk_f_{}", elem_entry_suffix::<F>())))
}

pub fn lower_vision_delta_mrope_qkv_f16_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, nt: usize) -> Result<String, String> {
    compile_cuda_definition(build_mrope_qkv_f16_blk_def::<F>(new_cuda_builder(), nt), arch)
}
pub fn lower_vision_delta_mrope_qkv_f16_hip<F: Float + CubeElement>(arch: &AMDArchitecture, nt: usize) -> Result<String, String> {
    compile_hip_definition(build_mrope_qkv_f16_blk_def::<F>(new_hip_builder(arch), nt), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_mrope_qkv_f16_metal<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_metal_definition(build_mrope_qkv_f16_blk_def::<F>(new_metal_builder(), nt))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_mrope_qkv_f16_wgsl<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_mrope_qkv_f16_blk_def::<F>(new_wgsl_builder(), nt))
}
