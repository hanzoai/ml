//! Wave 12 `Q8_0` Symmetric INT8 Global-KV Sparse `DeltaViT` FlashAttention-2 DSL Kernels
//! (`<= 7` explicit bindings, strictly `< 16 KiB` SRAM across all 18 `TargetProfile`s).
//!
//! Stores global `K_full` and `V_full` in **32-bit `u32`-aligned self-contained `Q8_0` format**
//! (`4×i8` packed per `u32` in a 64-byte-aligned quant region + per-32-element `f16` scales
//! packed `2×f16/u32` in a trailing scale region -> **`4.00×` quant / `3.76×` total VRAM
//! compression vs `F32`, `1.88×–2.00×` vs Wave 11 `F16`**):
//! - **[`vision_delta_kv_pack_q8_blk`]**: Dirty-only in-place `Q8_0` K/V cache quantizer (`6`
//!   bindings, `0 B` Metal/CUDA SRAM, `<= 1,024 B` portable SRAM, `0.00e0` clean-token drift).
//! - **[`vision_delta_mrope_qkv_q8_blk`]**: Zero-extra-dispatch fused dirty-tile 3D M-RoPE +
//!   `Q8_0` K/V cache scatter (`7` bindings, `<= 2,048 B` SRAM, eliminates F32 K/V roundtrip).
//! - **[`vision_delta_sdpa_global_q8_kv_blk`]**: Multi-warp shared-KV FlashAttention-2 reading
//!   `Q8_0` `K`/`V` with software-pipelined register prefetch, in-register `Q8_0 -> f16/f32`
//!   dequantization, native Apple Metal `simdgroup_half8x8 -> simdgroup_float8x8` (`BK = 32`,
//!   only `4` barriers per 32 keys, single-pass 64-col `P@V`, `15,872 B < 16 KiB` SRAM),
//!   CUDA/ROCm `f32` FMA (`8,192 B` SRAM), and pure-`u32`/`f32` WGSL/Vulkan fallback.
#![allow(unstable_name_collisions)]

use crate::prelude::*;
use crate::vision_delta_mrope_f16::f32_to_f16_bits;
pub use crate::vision_delta_mrope_q8::*;

#[path = "vision_delta_q8_kv_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "vision_delta_q8_kv_tests.rs"]
mod vision_delta_q8_kv_tests;

pub const VISION_DELTA_Q8_KV_GROUP: usize = 32;
pub const VISION_DELTA_Q8_KV_MAX_D: usize = 128;
pub const VISION_DELTA_Q8_KV_PACK_META_LEN: usize = 7;
pub const VISION_DELTA_Q8_KV_SDPA_META_LEN: usize = 10;

#[device]
fn q8_inv_l(l: f32) -> f32 {
    select(l > f32::new(0.0f32), f32::new(1.0f32) / l, f32::new(0.0f32))
}

#[device]
pub fn q8_quant_byte(v: f32, inv_scale: f32) -> u32 {
    let mut qc = v * inv_scale;
    if qc > f32::new(127.0f32) { qc = f32::new(127.0f32); }
    if qc < f32::new(-127.0f32) { qc = f32::new(-127.0f32); }
    let q_int = i32::cast_from(qc + select(qc >= f32::new(0.0f32), f32::new(0.5f32), f32::new(-0.5f32)));
    u32::cast_from(select(q_int < 0i32, q_int + 256i32, q_int)) & 0xFFu32
}

#[device]
pub fn q8_byte_to_f32(word: u32, shift: u32) -> f32 {
    let b = (word >> shift) & 0xFFu32;
    f32::cast_from(b) - select(b >= 128u32, f32::new(256.0f32), f32::new(0.0f32))
}

#[device]
fn q8_scale_inv_from_amax(amax: f32) -> (u32, f32) {
    let s_bits = f32_to_f16_bits(amax / f32::new(127.0f32));
    let s_f32 = crate::quant::f16lo_to_f32(s_bits);
    (s_bits, select(s_f32 > f32::new(0.0f32), f32::new(1.0f32) / s_f32, f32::new(0.0f32)))
}

#[device]
fn q8_unpack_scale_f32(sword: u32, is_hi: bool, #[comptime] hw_f16: bool) -> f32 {
    if hw_f16 {
        let h2 = Vector::<half::f16, Const<2>>::reinterpret::<u32>(sword);
        f32::cast_from(if is_hi { h2[1] } else { h2[0] })
    } else {
        crate::quant::f16lo_to_f32(select(is_hi, sword >> 16u32, sword))
    }
}

/// Portable CPU/fallback dirty-only in-place `Q8_0` K/V cache quantizer (`6` bindings, `0 B` SRAM).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_kv_pack_q8<F: Float>(
    k_in: &Array<F>, v_in: &Array<F>, dirty_idx: &Array<u32>,
    k_q8_out: &mut Array<u32>, v_q8_out: &mut Array<u32>, meta: &Array<u32>,
) {
    let (n_dirty_tiles, n_full, n_kv_heads) = (meta[0] as usize, meta[1] as usize, meta[2] as usize);
    let (d, unit, io_mode) = (meta[3] as usize, meta[4] as usize, meta[5]);
    let r = ABSOLUTE_POS;
    if r < n_dirty_tiles * unit * n_kv_heads {
        let (tok_slot, kv_h) = (r / n_kv_heads, r % n_kv_heads);
        let (slot, sub) = (tok_slot / unit, tok_slot % unit);
        let out_tok = select(io_mode == 2u32, slot * unit + sub, dirty_idx[select(io_mode == 2u32, 0usize, slot)] as usize * unit + sub);
        let in_tok = select(io_mode == 1u32, out_tok, slot * unit + sub);
        let (d_qwords, n_sblocks) = ((d + 3usize) / 4usize, (d + 31usize) / 32usize);
        let (d_swords, scale_off) = ((n_sblocks + 1usize) / 2usize, n_full * n_kv_heads * d_qwords);
        let (in_base, out_row) = ((in_tok * n_kv_heads + kv_h) * d, out_tok * n_kv_heads + kv_h);
        let (q_base, s_base) = (out_row * d_qwords, scale_off + out_row * d_swords);
        for sw in 0..d_swords {
            let mut k_sw = 0u32;
            let mut v_sw = 0u32;
            for half_i in 0..2usize {
                let blk = 2usize * sw + half_i;
                if blk < n_sblocks {
                    let b_start = blk * 32usize;
                    let (mut ak, mut av) = (f32::new(0.0f32), f32::new(0.0f32));
                    for j in 0..32usize {
                        if b_start + j < d {
                            let (kv, vv) = (f32::cast_from(k_in[in_base + b_start + j]).abs(), f32::cast_from(v_in[in_base + b_start + j]).abs());
                            if kv > ak { ak = kv; }
                            if vv > av { av = vv; }
                        }
                    }
                    let (ks_b, k_inv) = q8_scale_inv_from_amax(ak);
                    let (vs_b, v_inv) = q8_scale_inv_from_amax(av);
                    let sh_h = (half_i * 16usize) as u32;
                    k_sw |= ks_b << sh_h; v_sw |= vs_b << sh_h;
                    for qw in 0..8usize {
                        let qi = blk * 8usize + qw;
                        if qi < d_qwords {
                            let d0 = b_start + qw * 4usize;
                            let mut kw = 0u32;
                            let mut vw = 0u32;
                            for e in 0..4usize {
                                if d0 + e < d {
                                    let sh = (e * 8usize) as u32;
                                    kw |= q8_quant_byte(f32::cast_from(k_in[in_base + d0 + e]), k_inv) << sh;
                                    vw |= q8_quant_byte(f32::cast_from(v_in[in_base + d0 + e]), v_inv) << sh;
                                }
                            }
                            k_q8_out[q_base + qi] = kw; v_q8_out[q_base + qi] = vw;
                        }
                    }
                }
            }
            k_q8_out[s_base + sw] = k_sw; v_q8_out[s_base + sw] = v_sw;
        }
    }
}

/// Cooperative GPU dirty-only in-place `Q8_0` K/V cache quantizer (`6` bindings, `<= 1,024 B` SRAM).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_kv_pack_q8_blk<F: Float>(
    k_in: &Array<F>, v_in: &Array<F>, dirty_idx: &Array<u32>,
    k_q8_out: &mut Array<u32>, v_q8_out: &mut Array<u32>, meta: &Array<u32>,
    #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (slot, kv_h) = (CUBE_POS_X as usize, CUBE_POS_Y as usize);
    let (n_full, n_kv_heads, d, unit, io_mode) = (meta[1] as usize, meta[2] as usize, meta[3] as usize, meta[4] as usize, meta[5]);
    let tile_id = select(io_mode == 2u32, slot, dirty_idx[select(io_mode == 2u32, 0usize, slot)] as usize);
    let (d_qwords, n_sblocks) = ((d + 3usize) / 4usize, (d + 31usize) / 32usize);
    let (d_swords, scale_off) = ((n_sblocks + 1usize) / 2usize, n_full * n_kv_heads * d_qwords);

    island! {
        metal | cuda => {
            let (lane, wid, n_warps) = ((UNIT_POS % 32) as usize, (UNIT_POS / 32) as usize, comptime!(nt / 32usize));
            let mut sub = wid;
            while sub < unit {
                let out_tok = tile_id * unit + sub;
                let in_tok = select(io_mode == 1u32, out_tok, slot * unit + sub);
                let (in_base, out_row) = ((in_tok * n_kv_heads + kv_h) * d, out_tok * n_kv_heads + kv_h);
                let (q_base, s_base) = (out_row * d_qwords, scale_off + out_row * d_swords);
                for sw in 0..d_swords {
                    let mut k_sw = 0u32;
            let mut v_sw = 0u32;
                    for half_i in 0..2usize {
                        let blk = 2usize * sw + half_i;
                        if blk < n_sblocks {
                            let dd = blk * 32usize + lane;
                            let (mut kv, mut vv) = (f32::new(0.0f32), f32::new(0.0f32));
                            if dd < d { kv = f32::cast_from(k_in[in_base + dd]); vv = f32::cast_from(v_in[in_base + dd]); }
                            let (ak, av) = (plane_max(kv.abs()), plane_max(vv.abs()));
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
                            let (kb, vb) = (q8_quant_byte(kv, k_inv), q8_quant_byte(vv, v_inv));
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
                    if lane == 0usize { k_q8_out[s_base + sw] = k_sw; v_q8_out[s_base + sw] = v_sw; }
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
                let out_tok = tile_id * unit + sub;
                let in_tok = select(io_mode == 1u32, out_tok, slot * unit + sub);
                let (in_base, out_row) = ((in_tok * n_kv_heads + kv_h) * d, out_tok * n_kv_heads + kv_h);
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
                                let (mut kv, mut vv) = (f32::new(0.0f32), f32::new(0.0f32));
                                if dd < d { kv = f32::cast_from(k_in[in_base + dd]); vv = f32::cast_from(v_in[in_base + dd]); }
                                s_k[g_off + j] = kv; s_v[g_off + j] = vv; j += g_sz;
                            }
                            sync_cube();
                            let (mut ak, mut av) = (f32::new(0.0f32), f32::new(0.0f32));
                            for e in 0..32usize {
                                let (kae, vae) = (s_k[g_off + e].abs(), s_v[g_off + e].abs());
                                if kae > ak { ak = kae; }
                                if vae > av { av = vae; }
                            }
                            let (ks_b, k_inv) = q8_scale_inv_from_amax(ak);
                            let (vs_b, v_inv) = q8_scale_inv_from_amax(av);
                            k_sw |= ks_b << ((half_i * 16usize) as u32); v_sw |= vs_b << ((half_i * 16usize) as u32);
                            if gl < 8usize {
                                let qi = blk * 8usize + gl;
                                if qi < d_qwords {
                                    let b0 = g_off + gl * 4usize;
                                    k_q8_out[q_base + qi] = q8_quant_byte(s_k[b0], k_inv) | (q8_quant_byte(s_k[b0 + 1usize], k_inv) << 8u32) | (q8_quant_byte(s_k[b0 + 2usize], k_inv) << 16u32) | (q8_quant_byte(s_k[b0 + 3usize], k_inv) << 24u32);
                                    v_q8_out[q_base + qi] = q8_quant_byte(s_v[b0], v_inv) | (q8_quant_byte(s_v[b0 + 1usize], v_inv) << 8u32) | (q8_quant_byte(s_v[b0 + 2usize], v_inv) << 16u32) | (q8_quant_byte(s_v[b0 + 3usize], v_inv) << 24u32);
                                }
                            }
                            sync_cube();
                        }
                    }
                    if gl == 0usize { k_q8_out[s_base + sw] = k_sw; v_q8_out[s_base + sw] = v_sw; }
                }
                sub += 4usize;
            }
        }
    }
}

#[inline]
pub const fn vision_delta_kv_pack_q8_blk_shared_bytes(tgt: Target) -> usize {
    match tgt { Target::Metal | Target::Cuda => 0, _ => 2 * 128 * std::mem::size_of::<f32>() }
}

/// Portable CPU/fallback global sparse SDPA reading self-contained `Q8_0` K/V caches (`7` bindings).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_sdpa_global_q8_kv_portable<F: Float>(
    q: &Array<F>, k_q8: &Array<u32>, v_q8: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>, #[comptime] max_d: usize,
) {
    let (n_dirty_tiles, grid_h_tiles, grid_w_tiles) = (meta[0] as usize, meta[2] as usize, meta[3] as usize);
    let (n_heads, n_kv_heads, d, io_mode, sc) = (meta[6] as usize, meta[7] as usize, meta[8] as usize, meta[9], params[0]);
    let (n_full, d_qwords, n_sblocks) = (grid_h_tiles * grid_w_tiles * 4usize, (d + 3usize) / 4usize, (d + 31usize) / 32usize);
    let (d_swords, scale_off) = ((n_sblocks + 1usize) / 2usize, n_full * n_kv_heads * d_qwords);
    let row = ABSOLUTE_POS;
    if row < n_dirty_tiles * 4usize * n_heads {
        let (q_slot, h) = (row / n_heads, row % n_heads);
        let (kv_h, tile_slot, sub) = (h / (n_heads / n_kv_heads), q_slot / 4usize, q_slot % 4usize);
        let tile_id = select(io_mode == 3u32, tile_slot, dirty_idx[select(io_mode == 3u32, 0usize, tile_slot)] as usize);
        let full_tok = tile_id * 4usize + sub;
        let qbase = (select(io_mode >= 2u32, full_tok, q_slot) * n_heads + h) * d;
        let obase = (select(io_mode == 0u32, q_slot, full_tok) * n_heads + h) * d;
        let mut acc = Array::<f32>::new(max_d);
        for dd in 0..d { acc[dd] = f32::new(0.0f32); }
        let (mut m, mut l) = (f32::new(-1.0e30f32), f32::new(0.0f32));
        for kk in 0..n_full {
            let kv_row = kk * n_kv_heads + kv_h;
            let (qb_k, sb_k, mut score) = (kv_row * d_qwords, scale_off + kv_row * d_swords, f32::new(0.0f32));
            for qi in 0..d_qwords {
                let blk = qi / 8usize;
                let ks = q8_unpack_scale_f32(k_q8[sb_k + blk / 2usize], blk % 2usize == 1usize, false);
                let (kw, d0) = (k_q8[qb_k + qi], 4usize * qi);
                for e in 0..4usize {
                    if d0 + e < d { score += f32::cast_from(q[qbase + d0 + e]) * (q8_byte_to_f32(kw, (e * 8usize) as u32) * ks); }
                }
            }
            score *= sc;
            let new_m = select(score > m, score, m);
            let (corr, p) = ((m - new_m).exp(), (score - new_m).exp());
            l = l * corr + p;
            for qi in 0..d_qwords {
                let blk = qi / 8usize;
                let vs = q8_unpack_scale_f32(v_q8[sb_k + blk / 2usize], blk % 2usize == 1usize, false);
                let (vw, d0) = (v_q8[qb_k + qi], 4usize * qi);
                for e in 0..4usize {
                    if d0 + e < d { acc[d0 + e] = acc[d0 + e] * corr + p * (q8_byte_to_f32(vw, (e * 8usize) as u32) * vs); }
                }
            }
            m = new_m;
        }
        let inv = q8_inv_l(l);
        for dd in 0..d { out[obase + dd] = F::cast_from(acc[dd] * inv); }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn prefetch_kv_q8_metal(
    kv_q8: &Array<u32>, q_reg: &mut Array<u32>, s_reg: &mut Array<u32>,
    k0: usize, n_full: usize, kv_q_stride: usize, kv_q_off: usize, scale_off: usize,
    kv_s_stride: usize, kv_s_off: usize, d_qwords: usize, row_g: usize, lane_q: usize,
    sw_idx: usize, exact_d: bool, #[comptime] bk: usize, #[comptime] row_step: usize, #[comptime] rows_per_t: usize,
) {
    if exact_d && k0 + bk <= n_full {
        let (mut q_ptr, mut s_ptr) = ((k0 + row_g) * kv_q_stride + kv_q_off + lane_q, scale_off + (k0 + row_g) * kv_s_stride + kv_s_off + sw_idx);
        let (q_inc, s_inc) = (row_step * kv_q_stride, row_step * kv_s_stride);
        #[unroll]
        for ri in 0..rows_per_t {
            q_reg[ri] = kv_q8[q_ptr]; s_reg[ri] = kv_q8[s_ptr]; q_ptr += q_inc; s_ptr += s_inc;
        }
    } else {
        let valid_q = lane_q < d_qwords;
        #[unroll]
        for ri in 0..rows_per_t {
            let kk = k0 + row_g + ri * row_step;
            if kk < n_full && valid_q {
                q_reg[ri] = kv_q8[kk * kv_q_stride + kv_q_off + lane_q];
                s_reg[ri] = kv_q8[scale_off + kk * kv_s_stride + kv_s_off + sw_idx];
            } else {
                q_reg[ri] = 0u32; s_reg[ri] = 0u32;
            }
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn unpack_kv_q8_to_half_smem(
    q_reg: &Array<u32>, s_reg: &Array<u32>, s_kv: &mut SharedMemory<half::f16>,
    tile_len: usize, d: usize, row_g: usize, lane_q: usize, is_hi: bool, exact_d: bool,
    #[comptime] bk: usize, #[comptime] row_step: usize, #[comptime] kv_stride: usize, #[comptime] rows_per_t: usize,
) {
    let (d0, zero_h) = (4usize * lane_q, half::f16::cast_from(0.0f32));
    if exact_d && tile_len == bk {
        #[unroll]
        for ri in 0..rows_per_t {
            let (lk, sh2, q4) = (row_g + ri * row_step, Vector::<half::f16, Const<2>>::reinterpret::<u32>(s_reg[ri]), Vector::<i8, Const<4>>::reinterpret::<u32>(q_reg[ri]));
            let (sc_h, off) = (if is_hi { sh2[1] } else { sh2[0] }, lk * kv_stride + d0);
            s_kv[off] = half::f16::cast_from(q4[0]) * sc_h; s_kv[off + 1usize] = half::f16::cast_from(q4[1]) * sc_h;
            s_kv[off + 2usize] = half::f16::cast_from(q4[2]) * sc_h; s_kv[off + 3usize] = half::f16::cast_from(q4[3]) * sc_h;
        }
    } else {
        #[unroll]
        for ri in 0..rows_per_t {
            let (lk, off) = (row_g + ri * row_step, (row_g + ri * row_step) * kv_stride + d0);
            if lk < tile_len && d0 < d {
                let (sh2, q4) = (Vector::<half::f16, Const<2>>::reinterpret::<u32>(s_reg[ri]), Vector::<i8, Const<4>>::reinterpret::<u32>(q_reg[ri]));
                let sc_h = if is_hi { sh2[1] } else { sh2[0] };
                s_kv[off] = half::f16::cast_from(q4[0]) * sc_h;
                s_kv[off + 1usize] = if d0 + 1usize < d { half::f16::cast_from(q4[1]) * sc_h } else { zero_h };
                s_kv[off + 2usize] = if d0 + 2usize < d { half::f16::cast_from(q4[2]) * sc_h } else { zero_h };
                s_kv[off + 3usize] = if d0 + 3usize < d { half::f16::cast_from(q4[3]) * sc_h } else { zero_h };
            } else {
                s_kv[off] = zero_h; s_kv[off + 1usize] = zero_h; s_kv[off + 2usize] = zero_h; s_kv[off + 3usize] = zero_h;
            }
        }
    }
}

/// Multi-warp Shared-KV `Q8_0` Global Sparse `DeltaViT` FlashAttention-2 GPU Kernel
/// (`7` explicit bindings, strictly `< 16 KiB` SRAM across ALL 18 `TargetProfile`s!).
///
/// On Metal (`nt = 128`, `4` warps = `8` tiles = `32` queries/WG): `BK = 32` (`d <= 64`,
/// `15,872 B` SRAM) / `BK = 16` (`d <= 128`, `14,592 B` SRAM), software-pipelined `Q8_0`
/// prefetch, in-register `half` dequant -> `simdgroup_half8x8 -> simdgroup_float8x8` MMA,
/// single-pass 64-col `P@V` (`4` barriers per 32 keys!), and in-place `o_reg` softmax rescale.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_sdpa_global_q8_kv_blk<F: Float>(
    q: &Array<F>, k_q8: &Array<u32>, v_q8: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] max_d: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (n_dirty_tiles, grid_h_tiles, grid_w_tiles) = (meta[0] as usize, meta[2] as usize, meta[3] as usize);
    let (n_heads, n_kv_heads, d, io_mode, sc) = (meta[6] as usize, meta[7] as usize, meta[8] as usize, meta[9], params[0]);
    let (h, kv_h, n_full) = (CUBE_POS_Y as usize, CUBE_POS_Y as usize / (n_heads / n_kv_heads), grid_h_tiles * grid_w_tiles * 4usize);
    let (tok_stride, d_qwords, n_sblocks) = (n_heads * d, (d + 3usize) / 4usize, (d + 31usize) / 32usize);
    let (d_swords, scale_off) = ((n_sblocks + 1usize) / 2usize, n_full * n_kv_heads * d_qwords);
    let (kv_q_stride, kv_q_off, kv_s_stride, kv_s_off) = (n_kv_heads * d_qwords, kv_h * d_qwords, n_kv_heads * d_swords, kv_h * d_swords);

    island! {
        metal => {
            let (lane, wid, t) = ((UNIT_POS % 32) as usize, (UNIT_POS / 32) as usize, UNIT_POS as usize);
            let n_warps = comptime!(nt / 32usize);
            let kv_stride = comptime!(max_d + 8usize);
            let exact_d = d == max_d;
            let bk = comptime!(if max_d <= 64usize { 32usize } else { 16usize });
            let s_kv_len = comptime!(bk * kv_stride);
            let p_stride = comptime!(bk + 8usize);
            let s_s_stride = comptime!(68usize);
            let s_p_len = comptime!(n_warps * 8usize * p_stride);
            let s_s_len = comptime!(n_warps * 8usize * s_s_stride);
            let d_blks = comptime!(max_d / 8usize);
            let bc_blks = comptime!(bk / 8usize);
            let d_chunks64 = comptime!(max_d / 64usize);
            let qwords_row = comptime!(max_d / 4usize);
            let row_step = comptime!(128usize / (max_d / 4usize));

            let (slot0, slot1) = (CUBE_POS_X as usize * comptime!(n_warps * 2usize) + wid * 2usize, CUBE_POS_X as usize * comptime!(n_warps * 2usize) + wid * 2usize + 1usize);
            let (act0, act1) = (slot0 < n_dirty_tiles, slot1 < n_dirty_tiles);
            let (safe0, safe1) = (select(act0, slot0, 0usize), select(act1, slot1, 0usize));
            let tid0 = select(io_mode == 3u32, safe0, dirty_idx[select(io_mode == 3u32, 0usize, safe0)] as usize);
            let tid1 = select(io_mode == 3u32, safe1, dirty_idx[select(io_mode == 3u32, 0usize, safe1)] as usize);
            let qb0 = (select(io_mode >= 2u32, tid0 * 4usize, safe0 * 4usize) * n_heads + h) * d;
            let qb1 = (select(io_mode >= 2u32, tid1 * 4usize, safe1 * 4usize) * n_heads + h) * d;
            let ob0 = (select(io_mode == 0u32, safe0 * 4usize, tid0 * 4usize) * n_heads + h) * d;
            let ob1 = (select(io_mode == 0u32, safe1 * 4usize, tid1 * 4usize) * n_heads + h) * d;

            let (mut s_kv, mut s_p, mut s_s) = (SharedMemory::<half::f16>::new(s_kv_len), SharedMemory::<half::f16>::new(s_p_len), SharedMemory::<f32>::new(s_s_len));
            let mut q_frags = Sequence::<cmma::Matrix<half::f16>>::new();
            let q_phases = comptime!(if max_d > 64usize { 2usize } else { 1usize });
            let warps_per_phase = comptime!(n_warps / if max_d > 64usize { 2usize } else { 1usize });
            let q_d_chunks = comptime!(max_d / 32usize);
            if wid < warps_per_phase {
                let row_off = wid * 8usize * kv_stride;
                for r in 0..8usize {
                    let (is_t1, sub) = (r >= 4usize, if r >= 4usize { r - 4usize } else { r });
                    let (active_r, qbase_r) = (if is_t1 { act1 } else { act0 }, if is_t1 { qb1 + sub * tok_stride } else { qb0 + sub * tok_stride });
                    for j in 0..q_d_chunks {
                        let dd = lane + j * 32usize;
                        let mut qv = f32::new(0.0f32);
                        if active_r && dd < d { qv = f32::cast_from(q[qbase_r + dd]); }
                        s_kv[row_off + r * kv_stride + dd] = half::f16::cast_from(qv);
                    }
                }
            }
            sync_cube();
            let lo_off = (wid % warps_per_phase) * 8usize * kv_stride;
            #[unroll]
            for dk in 0..d_blks {
                q_frags.push(cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_kv.slice(lo_off + dk * 8usize, s_kv_len), kv_stride as u32));
            }
            sync_cube();
            #[unroll]
            for ph in 1..q_phases {
                let w_lo = ph * warps_per_phase;
                if wid >= w_lo && wid < w_lo + warps_per_phase {
                    let row_off = (wid - w_lo) * 8usize * kv_stride;
                    for r in 0..8usize {
                        let (is_t1, sub) = (r >= 4usize, if r >= 4usize { r - 4usize } else { r });
                        let (active_r, qbase_r) = (if is_t1 { act1 } else { act0 }, if is_t1 { qb1 + sub * tok_stride } else { qb0 + sub * tok_stride });
                        for j in 0..q_d_chunks {
                            let dd = lane + j * 32usize;
                            let mut qv = f32::new(0.0f32);
                            if active_r && dd < d { qv = f32::cast_from(q[qbase_r + dd]); }
                            s_kv[row_off + r * kv_stride + dd] = half::f16::cast_from(qv);
                        }
                    }
                }
                sync_cube();
                if wid >= w_lo && wid < w_lo + warps_per_phase {
                    let row_off = (wid - w_lo) * 8usize * kv_stride;
                    #[unroll]
                    for dk in 0..d_blks {
                        cmma::load_with_layout(q_frags.index(dk), &s_kv.slice(row_off + dk * 8usize, s_kv_len), kv_stride as u32, cmma::MatrixLayout::RowMajor);
                    }
                }
                sync_cube();
            }

            let (mut m_arr, mut l_arr) = (Array::<f32>::new(8usize), Array::<f32>::new(8usize));
            let o_cols_per_lane = comptime!(max_d / 32usize);
            let mut o_reg = Array::<f32>::new(comptime!(8usize * (max_d / 32usize)));
            #[unroll]
            for r in 0..8usize { m_arr[r] = f32::new(-1.0e30f32); l_arr[r] = f32::new(0.0f32); }
            #[unroll]
            for i in 0..comptime!(8usize * (max_d / 32usize)) { o_reg[i] = f32::new(0.0f32); }

            let (w_s_base, w_p_base, lane_q, row_g) = (wid * 8usize * s_s_stride, wid * 8usize * p_stride, t % qwords_row, t / qwords_row);
            let (sw_idx, is_hi) = (lane_q / 16usize, (lane_q / 8usize) % 2usize == 1usize);
            let (mut kq_r, mut ks_r, mut vq_r, mut vs_r) = (Array::<u32>::new(4usize), Array::<u32>::new(4usize), Array::<u32>::new(4usize), Array::<u32>::new(4usize));

            if n_full > 0usize {
                let first_len = select(n_full < bk, n_full, bk);
                prefetch_kv_q8_metal(k_q8, &mut kq_r, &mut ks_r, 0usize, n_full, kv_q_stride, kv_q_off, scale_off, kv_s_stride, kv_s_off, d_qwords, row_g, lane_q, sw_idx, exact_d, bk, row_step, 4usize);
                unpack_kv_q8_to_half_smem(&kq_r, &ks_r, &mut s_kv, first_len, d, row_g, lane_q, is_hi, exact_d, bk, row_step, kv_stride, 4usize);
                prefetch_kv_q8_metal(v_q8, &mut vq_r, &mut vs_r, 0usize, n_full, kv_q_stride, kv_q_off, scale_off, kv_s_stride, kv_s_off, d_qwords, row_g, lane_q, sw_idx, exact_d, bk, row_step, 4usize);
            }

            let mut k0 = 0usize;
            while k0 < n_full {
                let (tile_len, k_next) = (select(n_full - k0 < bk, n_full - k0, bk), k0 + bk);
                sync_cube();
                #[unroll]
                for tc in 0..bc_blks {
                    let cacc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32);
                    #[unroll]
                    for dk in 0..d_blks {
                        let kb = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::ColMajor, &s_kv.slice(tc * 8usize * kv_stride + dk * 8usize, s_kv_len), kv_stride as u32);
                        cmma::execute::<half::f16, half::f16, f32, f32>(q_frags.index(dk), &kb, &cacc, &cacc);
                    }
                    cmma::store(&mut s_s.slice_mut(w_s_base + tc * 8usize, s_s_len), &cacc, s_s_stride as u32, cmma::MatrixLayout::RowMajor);
                }
                sync_cube();
                unpack_kv_q8_to_half_smem(&vq_r, &vs_r, &mut s_kv, tile_len, d, row_g, lane_q, is_hi, exact_d, bk, row_step, kv_stride, 4usize);
                if k_next < n_full {
                    prefetch_kv_q8_metal(k_q8, &mut kq_r, &mut ks_r, k_next, n_full, kv_q_stride, kv_q_off, scale_off, kv_s_stride, kv_s_off, d_qwords, row_g, lane_q, sw_idx, exact_d, bk, row_step, 4usize);
                }
                let valid_lane = lane < tile_len;
                #[unroll]
                for r in 0..8usize {
                    let s_val = if valid_lane { s_s[w_s_base + r * s_s_stride + lane] * sc } else { f32::new(-1.0e30f32) };
                    let rmax = plane_max(s_val);
                    let m_old = m_arr[r];
                    let nm = select(rmax > m_old, rmax, m_old);
                    let corr = (m_old - nm).exp();
                    let p_val = if valid_lane { (s_val - nm).exp() } else { f32::new(0.0f32) };
                    l_arr[r] = l_arr[r] * corr + plane_sum(p_val);
                    m_arr[r] = nm;
                    #[unroll]
                    for ch in 0..o_cols_per_lane { o_reg[r * o_cols_per_lane + ch] *= corr; }
                    if lane < bk { s_p[w_p_base + r * p_stride + lane] = half::f16::cast_from(p_val); }
                }
                sync_cube();
                let mut p_frags = Sequence::<cmma::Matrix<half::f16>>::new();
                #[unroll]
                for k8 in 0..bc_blks {
                    p_frags.push(cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_p.slice(w_p_base + k8 * 8usize, s_p_len), p_stride as u32));
                }
                #[unroll]
                for ch64 in 0..d_chunks64 {
                    if ch64 > 0usize { sync_cube(); }
                    let col_base = ch64 * 64usize;
                    #[unroll]
                    for tn in 0..8usize {
                        let oacc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32);
                        #[unroll]
                        for k8 in 0..bc_blks {
                            let vb = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_kv.slice(k8 * 8usize * kv_stride + col_base + tn * 8usize, s_kv_len), kv_stride as u32);
                            cmma::execute::<half::f16, half::f16, f32, f32>(p_frags.index(k8), &vb, &oacc, &oacc);
                        }
                        cmma::store(&mut s_s.slice_mut(w_s_base + tn * 8usize, s_s_len), &oacc, s_s_stride as u32, cmma::MatrixLayout::RowMajor);
                    }
                    sync_cube();
                    #[unroll]
                    for r in 0..8usize {
                        let (sb, oi0) = (w_s_base + r * s_s_stride, r * o_cols_per_lane + ch64 * 2usize);
                        o_reg[oi0] += s_s[sb + lane]; o_reg[oi0 + 1usize] += s_s[sb + 32usize + lane];
                    }
                }
                if k_next < n_full {
                    let next_len = select(n_full - k_next < bk, n_full - k_next, bk);
                    unpack_kv_q8_to_half_smem(&kq_r, &ks_r, &mut s_kv, next_len, d, row_g, lane_q, is_hi, exact_d, bk, row_step, kv_stride, 4usize);
                    prefetch_kv_q8_metal(v_q8, &mut vq_r, &mut vs_r, k_next, n_full, kv_q_stride, kv_q_off, scale_off, kv_s_stride, kv_s_off, d_qwords, row_g, lane_q, sw_idx, exact_d, bk, row_step, 4usize);
                }
                k0 = k_next;
            }
            #[unroll]
            for r in 0..8usize {
                let (is_t1, sub) = (r >= 4usize, if r >= 4usize { r - 4usize } else { r });
                if if is_t1 { act1 } else { act0 } {
                    let (obase_r, inv) = (if is_t1 { ob1 + sub * tok_stride } else { ob0 + sub * tok_stride }, q8_inv_l(l_arr[r]));
                    #[unroll]
                    for ch in 0..o_cols_per_lane {
                        let dd = lane + ch * 32usize;
                        if dd < d { out[obase_r + dd] = F::cast_from(o_reg[r * o_cols_per_lane + ch] * inv); }
                    }
                }
            }
        }
        cuda | rocm => {
            let (plane, lane, wid, n_warps) = (PLANE_DIM as usize, (UNIT_POS % PLANE_DIM) as usize, (UNIT_POS / PLANE_DIM) as usize, (CUBE_DIM / PLANE_DIM) as usize);
            let bk = comptime!(if max_d <= 64usize { 16usize } else { 8usize });
            let q_per_lane = comptime!((max_d / 4 + 31) / 32);
            let d_per_lane = comptime!((max_d + 31) / 32);
            let tile_slot = CUBE_POS_X as usize * n_warps + wid;
            let active = tile_slot < n_dirty_tiles;
            let safe_slot = select(active, tile_slot, 0usize);
            let tile_id = select(io_mode == 3u32, safe_slot, dirty_idx[select(io_mode == 3u32, 0usize, safe_slot)] as usize);
            let q0_base = (select(io_mode >= 2u32, tile_id * 4usize, safe_slot * 4usize) * n_heads + h) * d;
            let o0_base = (select(io_mode == 0u32, safe_slot * 4usize, tile_id * 4usize) * n_heads + h) * d;
            let (mut q0, mut q1, mut q2, mut q3) = (Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane));
            let (mut a0, mut a1, mut a2, mut a3) = (Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane));
            #[unroll]
            for j in 0..d_per_lane {
                let dd = lane + j * plane;
                let (mut v0, mut v1, mut v2, mut v3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                if active && dd < d {
                    v0 = f32::cast_from(q[q0_base + dd]); v1 = f32::cast_from(q[q0_base + tok_stride + dd]);
                    v2 = f32::cast_from(q[q0_base + 2usize * tok_stride + dd]); v3 = f32::cast_from(q[q0_base + 3usize * tok_stride + dd]);
                }
                q0[j] = v0; q1[j] = v1; q2[j] = v2; q3[j] = v3;
                a0[j] = f32::new(0.0f32); a1[j] = f32::new(0.0f32); a2[j] = f32::new(0.0f32); a3[j] = f32::new(0.0f32);
            }
            let (mut m0, mut m1, mut m2, mut m3) = (f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32));
            let (mut l0, mut l1, mut l2, mut l3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
            let (mut s_k, mut s_v) = (SharedMemory::<f32>::new(bk * max_d), SharedMemory::<f32>::new(bk * max_d));
            let mut k0 = 0usize;
            while k0 < n_full {
                let (tile_len, mut lk) = (select(n_full - k0 < bk, n_full - k0, bk), wid);
                while lk < tile_len {
                    let kk = k0 + lk;
                    let (q_base, s_base, s_off) = (kk * kv_q_stride + kv_q_off, scale_off + kk * kv_s_stride + kv_s_off, lk * max_d);
                    #[unroll]
                    for j in 0..q_per_lane {
                        let qi = lane + j * plane;
                        if qi < d_qwords {
                            let blk = qi / 8usize;
                            let ks = q8_unpack_scale_f32(k_q8[s_base + blk / 2usize], blk % 2usize == 1usize, true);
                            let vs = q8_unpack_scale_f32(v_q8[s_base + blk / 2usize], blk % 2usize == 1usize, true);
                            let (kq4, vq4, d0) = (Vector::<i8, Const<4>>::reinterpret::<u32>(k_q8[q_base + qi]), Vector::<i8, Const<4>>::reinterpret::<u32>(v_q8[q_base + qi]), 4usize * qi);
                            if d0 < d { s_k[s_off + d0] = f32::cast_from(kq4[0]) * ks; s_v[s_off + d0] = f32::cast_from(vq4[0]) * vs; }
                            if d0 + 1usize < d { s_k[s_off + d0 + 1usize] = f32::cast_from(kq4[1]) * ks; s_v[s_off + d0 + 1usize] = f32::cast_from(vq4[1]) * vs; }
                            if d0 + 2usize < d { s_k[s_off + d0 + 2usize] = f32::cast_from(kq4[2]) * ks; s_v[s_off + d0 + 2usize] = f32::cast_from(vq4[2]) * vs; }
                            if d0 + 3usize < d { s_k[s_off + d0 + 3usize] = f32::cast_from(kq4[3]) * ks; s_v[s_off + d0 + 3usize] = f32::cast_from(vq4[3]) * vs; }
                        }
                    }
                    lk += n_warps;
                }
                sync_cube();
                if active {
                    for sk in 0..tile_len {
                        let sb = sk * max_d;
                        let (mut p0, mut p1, mut p2, mut p3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                        #[unroll]
                        for j in 0..d_per_lane {
                            let dd = lane + j * plane;
                            if dd < d { let kv = s_k[sb + dd]; p0 += q0[j] * kv; p1 += q1[j] * kv; p2 += q2[j] * kv; p3 += q3[j] * kv; }
                        }
                        let (s0, s1, s2, s3) = (plane_sum(p0) * sc, plane_sum(p1) * sc, plane_sum(p2) * sc, plane_sum(p3) * sc);
                        let (nm0, nm1, nm2, nm3) = (select(s0 > m0, s0, m0), select(s1 > m1, s1, m1), select(s2 > m2, s2, m2), select(s3 > m3, s3, m3));
                        let (c0, w0) = ((m0 - nm0).exp(), (s0 - nm0).exp()); l0 = l0 * c0 + w0; m0 = nm0;
                        let (c1, w1) = ((m1 - nm1).exp(), (s1 - nm1).exp()); l1 = l1 * c1 + w1; m1 = nm1;
                        let (c2, w2) = ((m2 - nm2).exp(), (s2 - nm2).exp()); l2 = l2 * c2 + w2; m2 = nm2;
                        let (c3, w3) = ((m3 - nm3).exp(), (s3 - nm3).exp()); l3 = l3 * c3 + w3; m3 = nm3;
                        #[unroll]
                        for j in 0..d_per_lane {
                            let dd = lane + j * plane;
                            if dd < d {
                                let vv = s_v[sb + dd];
                                a0[j] = a0[j] * c0 + w0 * vv; a1[j] = a1[j] * c1 + w1 * vv;
                                a2[j] = a2[j] * c2 + w2 * vv; a3[j] = a3[j] * c3 + w3 * vv;
                            }
                        }
                    }
                }
                sync_cube(); k0 += bk;
            }
            if active {
                let (inv0, inv1, inv2, inv3) = (q8_inv_l(l0), q8_inv_l(l1), q8_inv_l(l2), q8_inv_l(l3));
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        out[o0_base + dd] = F::cast_from(a0[j] * inv0); out[o0_base + tok_stride + dd] = F::cast_from(a1[j] * inv1);
                        out[o0_base + 2usize * tok_stride + dd] = F::cast_from(a2[j] * inv2); out[o0_base + 3usize * tok_stride + dd] = F::cast_from(a3[j] * inv3);
                    }
                }
            }
        }
        default => {
            let t = UNIT_POS as usize;
            let bk = comptime!(if max_d <= 64usize { 16usize } else { 8usize });
            let q_slot = CUBE_POS_X as usize * nt + t;
            let active = q_slot < n_dirty_tiles * 4usize;
            let safe_q = select(active, q_slot, 0usize);
            let (tile_slot, sub) = (safe_q / 4usize, safe_q % 4usize);
            let tile_id = select(io_mode == 3u32, tile_slot, dirty_idx[select(io_mode == 3u32, 0usize, tile_slot)] as usize);
            let full_tok = tile_id * 4usize + sub;
            let qbase = (select(io_mode >= 2u32, full_tok, safe_q) * n_heads + h) * d;
            let obase = (select(io_mode == 0u32, safe_q, full_tok) * n_heads + h) * d;
            let (mut q_loc, mut acc) = (Array::<f32>::new(max_d), Array::<f32>::new(max_d));
            for dd in 0..d {
                let mut qv = f32::new(0.0f32);
                if active { qv = f32::cast_from(q[qbase + dd]); }
                q_loc[dd] = qv; acc[dd] = f32::new(0.0f32);
            }
            let (mut m, mut l, mut s_k, mut s_v) = (f32::new(-1.0e30f32), f32::new(0.0f32), SharedMemory::<f32>::new(bk * max_d), SharedMemory::<f32>::new(bk * max_d));
            let mut k0 = 0usize;
            while k0 < n_full {
                let tile_len = select(n_full - k0 < bk, n_full - k0, bk);
                let (total_q, mut idx) = (tile_len * d_qwords, t);
                while idx < total_q {
                    let (lk, qi) = (idx / d_qwords, idx % d_qwords);
                    let (kk, blk) = (k0 + lk, qi / 8usize);
                    let s_ptr = scale_off + kk * kv_s_stride + kv_s_off + blk / 2usize;
                    let (ks, vs) = (q8_unpack_scale_f32(k_q8[s_ptr], blk % 2usize == 1usize, false), q8_unpack_scale_f32(v_q8[s_ptr], blk % 2usize == 1usize, false));
                    let (kw, vw, d0) = (k_q8[kk * kv_q_stride + kv_q_off + qi], v_q8[kk * kv_q_stride + kv_q_off + qi], 4usize * qi);
                    for e in 0..4usize {
                        if d0 + e < d { let sh = (e * 8usize) as u32; s_k[lk * max_d + d0 + e] = q8_byte_to_f32(kw, sh) * ks; s_v[lk * max_d + d0 + e] = q8_byte_to_f32(vw, sh) * vs; }
                    }
                    idx += nt;
                }
                sync_cube();
                if active {
                    for lk in 0..tile_len {
                        let (sb, mut score) = (lk * max_d, f32::new(0.0f32));
                        for dd in 0..d { score += q_loc[dd] * s_k[sb + dd]; }
                        score *= sc;
                        let new_m = select(score > m, score, m);
                        let (corr, p) = ((m - new_m).exp(), (score - new_m).exp());
                        l = l * corr + p;
                        for dd in 0..d { acc[dd] = acc[dd] * corr + p * s_v[sb + dd]; }
                        m = new_m;
                    }
                }
                sync_cube(); k0 += bk;
            }
            if active { let inv = q8_inv_l(l); for dd in 0..d { out[obase + dd] = F::cast_from(acc[dd] * inv); } }
        }
    }
}

/// Shared memory bytes used by [`vision_delta_sdpa_global_q8_kv_blk`]: strictly `< 16 KiB` across
/// ALL 18 [`crate::target::TargetProfile`]s (`15,872 B` Metal `d<=64/BK=32`, `14,592 B` Metal
/// `d<=128/BK=16`, `8,192 B` CUDA/ROCm/Vulkan/WebGPU).
#[inline]
pub const fn vision_delta_sdpa_global_q8_kv_blk_shared_bytes(max_d: usize, nt: usize, tgt: Target) -> usize {
    match tgt {
        Target::Metal => {
            let (n_warps, bk) = (nt / 32, if max_d <= 64 { 32 } else { 16 });
            bk * (max_d + 8) * 2 + n_warps * 8 * (bk + 8) * 2 + n_warps * 8 * 68 * std::mem::size_of::<f32>()
        }
        _ => {
            let bk = if max_d <= 64 { 16 } else { 8 };
            2 * bk * max_d * std::mem::size_of::<f32>()
        }
    }
}
