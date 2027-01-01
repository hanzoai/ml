//! Zero-extra-dispatch fused dirty-tile 3D M-RoPE + `Q8_0` (`4×i8/u32` + `2×f16/u32` scales)
//! K/V cache scatter DSL kernel for Wave 12 `DeltaViT` encoders (`7` bindings, `<= 1,024 B` SRAM).
#![allow(unstable_name_collisions)]

use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision_delta_mrope::try_vision_delta_mrope_qk_handles;
use crate::vision_delta_mrope_f16::f32_to_f16_bits;
use crate::vision_delta_q8_kv::{
    pack_kv_q8_meta, q8_quant_byte, recommended_vision_delta_kv_pack_q8_nt,
    try_vision_delta_kv_pack_q8_handles, vision_delta_kv_pack_q8_blk_shared_bytes,
    VisionDeltaQ8KvPackIoMode,
};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

#[device]
fn mrope_q8_scale_inv(amax: f32) -> (u32, f32) {
    let s_bits = f32_to_f16_bits(amax * f32::new(1.0f32 / 127.0f32));
    let s_f32 = crate::quant::f16lo_to_f32(s_bits);
    (s_bits, select(s_f32 > f32::new(0.0f32), f32::new(1.0f32) / s_f32, f32::new(0.0f32)))
}

/// Zero-extra-dispatch fused dirty-tile 3D M-RoPE + `Q8_0` K/V cache scatter (`7` bindings,
/// `0 B` SRAM on Metal/CUDA, `<= 1,024 B` SRAM on ROCm/Vulkan/WGSL, `Grid(n_dirty, n_q_heads, 1)`).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_mrope_qkv_q8_blk<F: Float>(
    x_in: &Array<F>, dirty_idx: &Array<u32>, inv_freq: &Array<f32>,
    q_out: &mut Array<F>, k_q8_out: &mut Array<u32>, v_q8_out: &mut Array<u32>, meta: &Array<u32>,
    #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (slot, head) = (CUBE_POS_X as usize, CUBE_POS_Y as usize);
    let (h, w, n_q_heads, n_kv_heads) = (meta[1] as usize, meta[2] as usize, meta[3] as usize, meta[4] as usize);
    let (d, m, interleaved, io_mode, t_offset) = (meta[5] as usize, meta[6] as usize, meta[7], meta[8], meta[9] as usize);
    let (unit, d2, tile_id) = (m * m, d / 2usize, dirty_idx[slot] as usize);
    let (mh, mw) = (h / m, w / m);
    let (per_frame, d_qwords, n_sblocks) = (mh * mw, (d + 3usize) / 4usize, (d + 31usize) / 32usize);
    let (d_swords, n_full) = ((n_sblocks + 1usize) / 2usize, h * w);
    let (scale_off, ti, rem) = (n_full * n_kv_heads * d_qwords, tile_id / per_frame, tile_id % per_frame);
    let (br, bc, write_kv) = (rem / mw, rem % mw, head < n_kv_heads);

    island! {
        metal | cuda => {
            let (lane, wid, n_warps) = ((UNIT_POS % 32) as usize, (UNIT_POS / 32) as usize, comptime!(nt / 32usize));
            let mut sub = wid;
            while sub < unit {
                let (ir, ic) = (sub / m, sub % m);
                let (tf, hf, wf) = (f32::cast_from((t_offset + ti) as u32), f32::cast_from((br * m + ir) as u32), f32::cast_from((bc * m + ic) as u32));
                let tok = if io_mode == 0u32 { slot * unit + sub } else if io_mode == 1u32 { tile_id * unit + sub } else { (ti * h + br * m + ir) * w + (bc * m + ic) };
                let (qb, out_row) = ((tok * n_q_heads + head) * d, tok * n_kv_heads + head);
                let (q_base, s_base) = (out_row * d_qwords, scale_off + out_row * d_swords);
                for sw in 0..d_swords {
                    let mut k_sw = 0u32;
                    let mut v_sw = 0u32;
                    for half_i in 0..2usize {
                        let blk = 2usize * sw + half_i;
                        if blk < n_sblocks {
                            let dd = blk * 32usize + lane;
                            let (mut rot_v, mut raw_v) = (f32::new(0.0f32), f32::new(0.0f32));
                            if dd < d {
                                raw_v = f32::cast_from(x_in[qb + dd]);
                                let (j, is_odd) = if interleaved == 1u32 { (dd / 2usize, dd % 2usize == 1usize) } else { (dd % d2, dd >= d2) };
                                let ax = meta[10usize + j];
                                let angle = select(ax == 0u32, tf, select(ax == 1u32, hf, wf)) * inv_freq[j];
                                let (c, s) = (angle.cos(), angle.sin());
                                let mate_idx = if interleaved == 1u32 { select(is_odd, dd - 1usize, dd + 1usize) } else { select(is_odd, dd - d2, dd + d2) };
                                let mate_v = f32::cast_from(x_in[qb + mate_idx]);
                                rot_v = select(is_odd, mate_v * s + raw_v * c, raw_v * c - mate_v * s);
                                q_out[qb + dd] = F::cast_from(rot_v);
                            }
                            if write_kv {
                                let (ak, av) = (plane_max(rot_v.abs()), plane_max(raw_v.abs()));
                                let (ks_f, vs_f) = (
                                    f32::cast_from(half::f16::cast_from(ak * f32::new(1.0f32 / 127.0f32))),
                                    f32::cast_from(half::f16::cast_from(av * f32::new(1.0f32 / 127.0f32))),
                                );
                                let k_inv = select(ks_f > f32::new(0.0f32), f32::new(1.0f32) / ks_f, f32::new(0.0f32));
                                let v_inv = select(vs_f > f32::new(0.0f32), f32::new(1.0f32) / vs_f, f32::new(0.0f32));
                                if lane == 0usize {
                                    let sh_h = (half_i * 16usize) as u32;
                                    k_sw |= f32_to_f16_bits(ks_f) << sh_h;
                                    v_sw |= f32_to_f16_bits(vs_f) << sh_h;
                                }
                                let (kb, vb) = (q8_quant_byte(rot_v, k_inv), q8_quant_byte(raw_v, v_inv));
                                let kp = kb | (plane_shuffle_xor(kb, 1u32) << 8u32);
                                let kw = kp | (plane_shuffle_xor(kp, 2u32) << 16u32);
                                let vp = vb | (plane_shuffle_xor(vb, 1u32) << 8u32);
                                let vw = vp | (plane_shuffle_xor(vp, 2u32) << 16u32);
                                if lane % 4usize == 0usize {
                                    let qi = blk * 8usize + lane / 4usize;
                                    if qi < d_qwords { k_q8_out[q_base + qi] = kw; v_q8_out[q_base + qi] = vw; }
                                }
                            }
                        }
                    }
                    if write_kv && lane == 0usize { k_q8_out[s_base + sw] = k_sw; v_q8_out[s_base + sw] = v_sw; }
                }
                sub += n_warps;
            }
        }
        default => {
            let (t, g_sz) = (UNIT_POS as usize, comptime!(nt / 4usize));
            let (gid, gl, g_off) = (t / g_sz, t % g_sz, (t / g_sz) * 32usize);
            let (mut s_k, mut s_v) = (SharedMemory::<f32>::new(128usize), SharedMemory::<f32>::new(128usize));
            let mut sub = gid;
            while sub < unit {
                let (ir, ic) = (sub / m, sub % m);
                let (tf, hf, wf) = (f32::cast_from((t_offset + ti) as u32), f32::cast_from((br * m + ir) as u32), f32::cast_from((bc * m + ic) as u32));
                let tok = if io_mode == 0u32 { slot * unit + sub } else if io_mode == 1u32 { tile_id * unit + sub } else { (ti * h + br * m + ir) * w + (bc * m + ic) };
                let (qb, out_row) = ((tok * n_q_heads + head) * d, tok * n_kv_heads + head);
                let (q_base, s_base) = (out_row * d_qwords, scale_off + out_row * d_swords);
                for sw in 0..d_swords {
                    let mut k_sw = 0u32;
                    let mut v_sw = 0u32;
                    for half_i in 0..2usize {
                        let blk = 2usize * sw + half_i;
                        if blk < n_sblocks {
                            let mut j = gl;
                            while j < 32usize {
                                let dd = blk * 32usize + j;
                                let (mut rot_v, mut raw_v) = (f32::new(0.0f32), f32::new(0.0f32));
                                if dd < d {
                                    raw_v = f32::cast_from(x_in[qb + dd]);
                                    let (jj, is_odd) = if interleaved == 1u32 { (dd / 2usize, dd % 2usize == 1usize) } else { (dd % d2, dd >= d2) };
                                    let ax = meta[10usize + jj];
                                    let angle = select(ax == 0u32, tf, select(ax == 1u32, hf, wf)) * inv_freq[jj];
                                    let (c, s) = (angle.cos(), angle.sin());
                                    let mate = f32::cast_from(x_in[qb + if interleaved == 1u32 { select(is_odd, dd - 1usize, dd + 1usize) } else { select(is_odd, dd - d2, dd + d2) }]);
                                    rot_v = select(is_odd, mate * s + raw_v * c, raw_v * c - mate * s);
                                    q_out[qb + dd] = F::cast_from(rot_v);
                                }
                                s_k[g_off + j] = rot_v; s_v[g_off + j] = raw_v; j += g_sz;
                            }
                            sync_cube();
                            if write_kv {
                                let (mut ak, mut av) = (f32::new(0.0f32), f32::new(0.0f32));
                                for e in 0..32usize {
                                    let (kae, vae) = (s_k[g_off + e].abs(), s_v[g_off + e].abs());
                                    if kae > ak { ak = kae; }
                                    if vae > av { av = vae; }
                                }
                                let (ks_b, k_inv) = mrope_q8_scale_inv(ak);
                                let (vs_b, v_inv) = mrope_q8_scale_inv(av);
                                k_sw |= ks_b << ((half_i * 16usize) as u32);
                                v_sw |= vs_b << ((half_i * 16usize) as u32);
                                if gl < 8usize {
                                    let qi = blk * 8usize + gl;
                                    if qi < d_qwords {
                                        let b0 = g_off + gl * 4usize;
                                        k_q8_out[q_base + qi] = q8_quant_byte(s_k[b0], k_inv) | (q8_quant_byte(s_k[b0 + 1usize], k_inv) << 8u32) | (q8_quant_byte(s_k[b0 + 2usize], k_inv) << 16u32) | (q8_quant_byte(s_k[b0 + 3usize], k_inv) << 24u32);
                                        v_q8_out[q_base + qi] = q8_quant_byte(s_v[b0], v_inv) | (q8_quant_byte(s_v[b0 + 1usize], v_inv) << 8u32) | (q8_quant_byte(s_v[b0 + 2usize], v_inv) << 16u32) | (q8_quant_byte(s_v[b0 + 3usize], v_inv) << 24u32);
                                    }
                                }
                            }
                            sync_cube();
                        }
                    }
                    if write_kv && gl == 0usize { k_q8_out[s_base + sw] = k_sw; v_q8_out[s_base + sw] = v_sw; }
                }
                sub += 4usize;
            }
        }
    }
}

pub fn vision_delta_mrope_qkv_q8_blk_spec(nt: usize, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d("vision_delta_mrope_qkv_q8_blk", nt as u32, vision_delta_kv_pack_q8_blk_shared_bytes(tgt))
}

#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_mrope_qkv_q8_handles<R: Runtime>(
    client: &ComputeClient<R>, x_handle: &cubecl::server::Handle, x_len: usize,
    dirty_idx_handle: &cubecl::server::Handle, n_dirty: usize,
    inv_freq_handle: &cubecl::server::Handle, inv_freq_len: usize,
    q_out_handle: &cubecl::server::Handle, k_q8_out_handle: &cubecl::server::Handle,
    v_q8_out_handle: &cubecl::server::Handle, kv_q8_words: usize,
    meta_handle: &cubecl::server::Handle, meta_len: usize,
    n_q_heads: usize, n_kv_heads: usize, head_dim: usize, n_full_tokens: usize, merge_size: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty == 0 { return Ok(()); }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let tmp_k = client.create_from_slice(f32::as_bytes(&vec![0.0f32; x_len]));
        try_vision_delta_mrope_qk_handles::<R>(
            client, x_handle, x_len, x_handle, x_len, dirty_idx_handle, n_dirty,
            inv_freq_handle, inv_freq_len, q_out_handle, &tmp_k, meta_handle, meta_len,
            merge_size, n_q_heads, n_kv_heads,
        )?;
        let pm = pack_kv_q8_meta(n_dirty, n_full_tokens, n_kv_heads, head_dim, merge_size * merge_size, VisionDeltaQ8KvPackIoMode::FullInScatterFull);
        let pmh = client.create_from_slice(u32::as_bytes(&pm));
        try_vision_delta_kv_pack_q8_handles::<R>(
            client, &tmp_k, x_handle, x_len, dirty_idx_handle, n_dirty, n_dirty,
            k_q8_out_handle, v_q8_out_handle, kv_q8_words, &pmh, n_kv_heads, merge_size * merge_size,
        )?;
    } else {
        let nt = recommended_vision_delta_kv_pack_q8_nt(&profile);
        profile.validate_launch(&vision_delta_mrope_qkv_q8_blk_spec(nt, profile.target))?;
        unsafe {
            vision_delta_mrope_qkv_q8_blk::launch_unchecked::<f32, R>(
                client, Grid::Static(n_dirty as u32, n_q_heads as u32, 1), Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(x_handle.clone(), x_len), ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty),
                ArrayArg::from_raw_parts(inv_freq_handle.clone(), inv_freq_len), ArrayArg::from_raw_parts(q_out_handle.clone(), x_len),
                ArrayArg::from_raw_parts(k_q8_out_handle.clone(), kv_q8_words), ArrayArg::from_raw_parts(v_q8_out_handle.clone(), kv_q8_words),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len), nt, profile.target,
            );
        }
    }
    Ok(())
}

fn build_mrope_qkv_q8_blk_def<F: Float + CubeElement>(mut builder: KernelBuilder, nt: usize, tgt: Target) -> KernelDefinition {
    let (ty_f, ty_f32, ty_u32) = (F::as_type(&builder.scope), f32::as_type(&builder.scope), u32::as_type(&builder.scope));
    let (x_in, dirty, inv_freq, q_out, k_q8, v_q8, meta) = (
        builder.input_array(ty_f).into(), builder.input_array(ty_u32).into(), builder.input_array(ty_f32).into(),
        builder.output_array(ty_f).into(), builder.output_array(ty_u32).into(), builder.output_array(ty_u32).into(),
        builder.input_array(ty_u32).into(),
    );
    vision_delta_mrope_qkv_q8_blk::expand::<F>(&mut builder.scope, x_in, dirty, inv_freq, q_out, k_q8, v_q8, meta, nt, tgt);
    builder.build(KernelSettings::default().cube_dim(Block::new_1d(nt as u32)).address_type(AddressType::U32).kernel_name(format!("vision_delta_mrope_qkv_q8_blk_f_{}", elem_entry_suffix::<F>())))
}

pub fn lower_vision_delta_mrope_qkv_q8_cuda<F: Float + CubeElement>(arch: &CudaArchitecture, nt: usize) -> Result<String, String> {
    compile_cuda_definition(build_mrope_qkv_q8_blk_def::<F>(new_cuda_builder(), nt, Target::Cuda), arch)
}
pub fn lower_vision_delta_mrope_qkv_q8_hip<F: Float + CubeElement>(arch: &AMDArchitecture, nt: usize) -> Result<String, String> {
    compile_hip_definition(build_mrope_qkv_q8_blk_def::<F>(new_hip_builder(arch), nt, Target::Rocm), arch)
}
#[cfg(feature = "metal")]
pub fn lower_vision_delta_mrope_qkv_q8_metal<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_metal_definition(build_mrope_qkv_q8_blk_def::<F>(new_metal_builder(), nt, Target::Metal))
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_mrope_qkv_q8_wgsl<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_mrope_qkv_q8_blk_def::<F>(new_wgsl_builder(), nt, Target::WebGpu))
}
