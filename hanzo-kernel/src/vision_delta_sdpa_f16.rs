//! Packed `F16` (`2×f16/u32`, `2×` less K/V DRAM bandwidth) Global & 2D Window Shared-KV
//! Sparse `DeltaViT` FlashAttention DSL Kernels (`<= 7` bindings, strictly `< 16 KiB` SRAM).
//!
//! - **[`vision_delta_sdpa_global_f16_blk`]**:
//!   - **Apple Metal (`Target::Metal`)**: Native **`simdgroup_half8x8` -> `simdgroup_float8x8`**
//!     FlashAttention-2 with zero-hoist register-lean loops, zero-div/zero-mod coalesced `K/V`
//!     loading, software-pipelined `K/V` prefetch (`nt = 256` -> `16` dirty tiles = `64` queries/WG
//!     at `BC = 16`, `9,728 B` SRAM `< 16 KiB`; `nt = 128` -> `8` dirty tiles = `32` queries/WG
//!     at `BC = 32`/`16`, `13,824 B` max SRAM `< 16 KiB`), warp-parallel `plane_max`/`plane_sum`
//!     `f32` online softmax, and `f32` register `O` accumulation (`~3e-5` parity, `0.00e0` drift).
//!   - **CUDA / ROCm / Vulkan / WebGPU**: Packed `u32` (`2×f16`) K/V streaming into `8,192 B` SRAM.
//! - **[`vision_delta_window_sdpa_f16_blk`]**: Unified packed `F16` (`2×f16/u32`) K/V cache
//!   2D spatial window FlashAttention (`1` `u32` load/lane at `d = 64`, `<= 5,376 B` SRAM).
#![allow(unstable_name_collisions)]

use crate::prelude::*;
pub use crate::vision_delta_mrope_f16::*;

#[path = "vision_delta_sdpa_f16_lower.rs"]
mod lower;
pub use lower::*;

pub const VISION_DELTA_SDPA_F16_MAX_D: usize = 128;
pub const VISION_DELTA_SDPA_F16_META_LEN: usize = 10;

#[device]
fn sdpa_f16_inv_l(l: f32) -> f32 {
    let mut inv = f32::new(0.0f32);
    if l > f32::new(0.0f32) { inv = f32::new(1.0f32) / l; }
    inv
}

#[device]
fn unpack_f16x2_lo(word: u32, #[comptime] hw_f16: bool) -> f32 {
    if hw_f16 { f32::cast_from(Vector::<half::f16, Const<2>>::reinterpret::<u32>(word)[0]) } else { crate::quant::f16lo_to_f32(word) }
}

#[device]
fn unpack_f16x2_hi(word: u32, #[comptime] hw_f16: bool) -> f32 {
    if hw_f16 { f32::cast_from(Vector::<half::f16, Const<2>>::reinterpret::<u32>(word)[1]) } else { crate::quant::f16lo_to_f32(word >> 16u32) }
}

/// Portable CPU/fallback 2D window or global sparse SDPA reading packed `u32` (`2×f16`) K/V caches.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_sdpa_f16_portable<F: Float>(
    q: &Array<F>, k_f16: &Array<u32>, v_f16: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>, #[comptime] max_d: usize,
) {
    let (n_dirty_tiles, grid_h_tiles, grid_w_tiles) = (meta[0] as usize, meta[2] as usize, meta[3] as usize);
    let (win_h, win_w, n_heads, n_kv_heads) = (meta[4] as usize, meta[5] as usize, meta[6] as usize, meta[7] as usize);
    let (d, io_mode, sc, d_words) = (meta[8] as usize, meta[9], params[0], (meta[8] as usize + 1usize) / 2usize);

    let row = ABSOLUTE_POS;
    if row < n_dirty_tiles * 4usize * n_heads {
        let (q_slot, h) = (row / n_heads, row % n_heads);
        let (kv_h, tile_slot, sub) = (h / (n_heads / n_kv_heads), q_slot / 4usize, q_slot % 4usize);
        let tile_id = select(io_mode == 3u32, tile_slot, dirty_idx[select(io_mode == 3u32, 0usize, tile_slot)] as usize);
        let full_tok = tile_id * 4usize + sub;

        let per_frame = grid_h_tiles * grid_w_tiles;
        let (f, rem) = (tile_id / per_frame, tile_id % per_frame);
        let (ty, tx) = (rem / grid_w_tiles, rem % grid_w_tiles);
        let (wy0, wx0) = ((ty / win_h) * win_h, (tx / win_w) * win_w);
        let (w_h, w_w) = (select(grid_h_tiles - wy0 < win_h, grid_h_tiles - wy0, win_h), select(grid_w_tiles - wx0 < win_w, grid_w_tiles - wx0, win_w));
        let qbase = (select(io_mode >= 2u32, full_tok, q_slot) * n_heads + h) * d;
        let obase = (select(io_mode == 0u32, q_slot, full_tok) * n_heads + h) * d;

        let mut acc = Array::<f32>::new(max_d);
        for dd in 0..d { acc[dd] = f32::new(0.0f32); }
        let (mut m, mut l) = (f32::new(-1.0e30f32), f32::new(0.0f32));
        let (frame_row_base, win_tokens) = (f * grid_h_tiles, w_h * w_w * 4usize);
        for local_k in 0..win_tokens {
            let (local_tile, sub_k) = (local_k / 4usize, local_k % 4usize);
            let (dy, dx) = (local_tile / w_w, local_tile % w_w);
            let kk = ((frame_row_base + wy0 + dy) * grid_w_tiles + (wx0 + dx)) * 4usize + sub_k;
            let kbase_w = (kk * n_kv_heads + kv_h) * d_words;
            let mut score = f32::new(0.0f32);
            for w_i in 0..d_words {
                let (kw, d0) = (k_f16[kbase_w + w_i], 2usize * w_i);
                score += f32::cast_from(q[qbase + d0]) * crate::quant::f16lo_to_f32(kw);
                if d0 + 1usize < d { score += f32::cast_from(q[qbase + d0 + 1usize]) * crate::quant::f16lo_to_f32(kw >> 16u32); }
            }
            score *= sc;
            let new_m = select(score > m, score, m);
            let (corr, p) = ((m - new_m).exp(), (score - new_m).exp());
            l = l * corr + p;
            for w_i in 0..d_words {
                let (vw, d0) = (v_f16[kbase_w + w_i], 2usize * w_i);
                acc[d0] = acc[d0] * corr + p * crate::quant::f16lo_to_f32(vw);
                if d0 + 1usize < d { acc[d0 + 1usize] = acc[d0 + 1usize] * corr + p * crate::quant::f16lo_to_f32(vw >> 16u32); }
            }
            m = new_m;
        }
        let inv = sdpa_f16_inv_l(l);
        for dd in 0..d { out[obase + dd] = F::cast_from(acc[dd] * inv); }
    }
}

/// Fused 2×2 macro-tile 4-query 2D spatial window FlashAttention reading packed `2×f16/u32` K/V.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_window_sdpa_f16_blk<F: Float>(
    q: &Array<F>, k_f16: &Array<u32>, v_f16: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] max_d: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (tile_slot, h) = (CUBE_POS_X as usize, CUBE_POS_Y as usize);
    let (grid_h_tiles, grid_w_tiles, win_h, win_w) = (meta[2] as usize, meta[3] as usize, meta[4] as usize, meta[5] as usize);
    let (n_heads, n_kv_heads, d, io_mode, sc) = (meta[6] as usize, meta[7] as usize, meta[8] as usize, meta[9], params[0]);

    let kv_h = h / (n_heads / n_kv_heads);
    let tile_id = select(io_mode == 3u32, tile_slot, dirty_idx[select(io_mode == 3u32, 0usize, tile_slot)] as usize);
    let full_base_tok = tile_id * 4usize;

    let per_frame = grid_h_tiles * grid_w_tiles;
    let (f, rem) = (tile_id / per_frame, tile_id % per_frame);
    let (ty, tx) = (rem / grid_w_tiles, rem % grid_w_tiles);
    let (wy0, wx0) = ((ty / win_h) * win_h, (tx / win_w) * win_w);
    let (w_h, w_w) = (select(grid_h_tiles - wy0 < win_h, grid_h_tiles - wy0, win_h), select(grid_w_tiles - wx0 < win_w, grid_w_tiles - wx0, win_w));
    let (wy1, frame_row_base) = (wy0 + w_h, f * grid_h_tiles);

    let (tok_stride, d_words) = (n_heads * d, (d + 1usize) / 2usize);
    let q0_base = (select(io_mode >= 2u32, full_base_tok, tile_slot * 4usize) * n_heads + h) * d;
    let o0_base = (select(io_mode == 0u32, tile_slot * 4usize, full_base_tok) * n_heads + h) * d;

    island! {
        cuda | rocm | metal => {
            let (plane, lane, wid, n_warps) = (PLANE_DIM as usize, (UNIT_POS % PLANE_DIM) as usize, (UNIT_POS / PLANE_DIM) as usize, (CUBE_DIM / PLANE_DIM) as usize);
            let w_per_lane = comptime!((max_d / 2 + 31) / 32);
            let max_warps = comptime!((nt + 31) / 32);
            let d_per_lane = comptime!(w_per_lane * 2);

            let (mut q0, mut q1, mut q2, mut q3) = (Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane));
            let (mut a0, mut a1, mut a2, mut a3) = (Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane), Array::<f32>::new(d_per_lane));
            #[unroll]
            for j in 0..w_per_lane {
                let d0 = (lane + j * plane) * 2usize;
                let (mut u0, mut u1, mut u2, mut u3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                let (mut v0, mut v1, mut v2, mut v3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                if d0 < d {
                    u0 = f32::cast_from(q[q0_base + d0]); u1 = f32::cast_from(q[q0_base + tok_stride + d0]);
                    u2 = f32::cast_from(q[q0_base + 2usize * tok_stride + d0]); u3 = f32::cast_from(q[q0_base + 3usize * tok_stride + d0]);
                }
                if d0 + 1usize < d {
                    v0 = f32::cast_from(q[q0_base + d0 + 1usize]); v1 = f32::cast_from(q[q0_base + tok_stride + d0 + 1usize]);
                    v2 = f32::cast_from(q[q0_base + 2usize * tok_stride + d0 + 1usize]); v3 = f32::cast_from(q[q0_base + 3usize * tok_stride + d0 + 1usize]);
                }
                q0[2usize * j] = u0; q0[2usize * j + 1usize] = v0; q1[2usize * j] = u1; q1[2usize * j + 1usize] = v1;
                q2[2usize * j] = u2; q2[2usize * j + 1usize] = v2; q3[2usize * j] = u3; q3[2usize * j + 1usize] = v3;
                a0[2usize * j] = f32::new(0.0f32); a0[2usize * j + 1usize] = f32::new(0.0f32);
                a1[2usize * j] = f32::new(0.0f32); a1[2usize * j + 1usize] = f32::new(0.0f32);
                a2[2usize * j] = f32::new(0.0f32); a2[2usize * j + 1usize] = f32::new(0.0f32);
                a3[2usize * j] = f32::new(0.0f32); a3[2usize * j + 1usize] = f32::new(0.0f32);
            }

            let (mut m0, mut m1, mut m2, mut m3) = (f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32));
            let (mut l0, mut l1, mut l2, mut l3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
            let (row_tok_len, kv_tok_stride_w, kv_head_off_w) = (w_w * 4usize, n_kv_heads * d_words, kv_h * d_words);
            let k_step = n_warps * kv_tok_stride_w;
            let mut wy = wy0;
            while wy < wy1 {
                let row_start = ((frame_row_base + wy) * grid_w_tiles + wx0) * 4usize;
                let mut kbase = (row_start + wid) * kv_tok_stride_w + kv_head_off_w;
                let kbase_end = (row_start + row_tok_len) * kv_tok_stride_w + kv_head_off_w;
                while kbase < kbase_end {
                    let (mut p0, mut p1, mut p2, mut p3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                    #[unroll]
                    for j in 0..w_per_lane {
                        let w_i = lane + j * plane;
                        if w_i < d_words {
                            let h2 = Vector::<half::f16, Const<2>>::reinterpret::<u32>(k_f16[kbase + w_i]);
                            let (k0v, k1v) = (f32::cast_from(h2[0]), select(2usize * w_i + 1usize < d, f32::cast_from(h2[1]), f32::new(0.0f32)));
                            p0 += q0[2usize * j] * k0v + q0[2usize * j + 1usize] * k1v;
                            p1 += q1[2usize * j] * k0v + q1[2usize * j + 1usize] * k1v;
                            p2 += q2[2usize * j] * k0v + q2[2usize * j + 1usize] * k1v;
                            p3 += q3[2usize * j] * k0v + q3[2usize * j + 1usize] * k1v;
                        }
                    }
                    let (s0, s1, s2, s3) = (plane_sum(p0) * sc, plane_sum(p1) * sc, plane_sum(p2) * sc, plane_sum(p3) * sc);
                    let (nm0, nm1, nm2, nm3) = (select(s0 > m0, s0, m0), select(s1 > m1, s1, m1), select(s2 > m2, s2, m2), select(s3 > m3, s3, m3));
                    let (c0, w0) = ((m0 - nm0).exp(), (s0 - nm0).exp()); l0 = l0 * c0 + w0; m0 = nm0;
                    let (c1, w1) = ((m1 - nm1).exp(), (s1 - nm1).exp()); l1 = l1 * c1 + w1; m1 = nm1;
                    let (c2, w2) = ((m2 - nm2).exp(), (s2 - nm2).exp()); l2 = l2 * c2 + w2; m2 = nm2;
                    let (c3, w3) = ((m3 - nm3).exp(), (s3 - nm3).exp()); l3 = l3 * c3 + w3; m3 = nm3;
                    #[unroll]
                    for j in 0..w_per_lane {
                        let w_i = lane + j * plane;
                        if w_i < d_words {
                            let h2 = Vector::<half::f16, Const<2>>::reinterpret::<u32>(v_f16[kbase + w_i]);
                            let (v0v, v1v) = (f32::cast_from(h2[0]), f32::cast_from(h2[1]));
                            a0[2usize * j] = a0[2usize * j] * c0 + w0 * v0v; a0[2usize * j + 1usize] = a0[2usize * j + 1usize] * c0 + w0 * v1v;
                            a1[2usize * j] = a1[2usize * j] * c1 + w1 * v0v; a1[2usize * j + 1usize] = a1[2usize * j + 1usize] * c1 + w1 * v1v;
                            a2[2usize * j] = a2[2usize * j] * c2 + w2 * v0v; a2[2usize * j + 1usize] = a2[2usize * j + 1usize] * c2 + w2 * v1v;
                            a3[2usize * j] = a3[2usize * j] * c3 + w3 * v0v; a3[2usize * j + 1usize] = a3[2usize * j + 1usize] * c3 + w3 * v1v;
                        }
                    }
                    kbase += k_step;
                }
                wy += 1usize;
            }

            if comptime!(nt <= 32usize) {
                let (inv0, inv1, inv2, inv3) = (sdpa_f16_inv_l(l0), sdpa_f16_inv_l(l1), sdpa_f16_inv_l(l2), sdpa_f16_inv_l(l3));
                #[unroll]
                for j in 0..w_per_lane {
                    let d0 = (lane + j * plane) * 2usize;
                    if d0 < d {
                        out[o0_base + d0] = F::cast_from(a0[2usize * j] * inv0);
                        out[o0_base + tok_stride + d0] = F::cast_from(a1[2usize * j] * inv1);
                        out[o0_base + 2usize * tok_stride + d0] = F::cast_from(a2[2usize * j] * inv2);
                        out[o0_base + 3usize * tok_stride + d0] = F::cast_from(a3[2usize * j] * inv3);
                    }
                    if d0 + 1usize < d {
                        out[o0_base + d0 + 1usize] = F::cast_from(a0[2usize * j + 1usize] * inv0);
                        out[o0_base + tok_stride + d0 + 1usize] = F::cast_from(a1[2usize * j + 1usize] * inv1);
                        out[o0_base + 2usize * tok_stride + d0 + 1usize] = F::cast_from(a2[2usize * j + 1usize] * inv2);
                        out[o0_base + 3usize * tok_stride + d0 + 1usize] = F::cast_from(a3[2usize * j + 1usize] * inv3);
                    }
                }
            } else {
                let (mut s_m, mut s_l, mut s_acc) = (SharedMemory::<f32>::new(4usize * max_warps), SharedMemory::<f32>::new(4usize * max_warps), SharedMemory::<f32>::new(4usize * max_warps * max_d));
                if lane == 0usize {
                    s_m[wid] = m0; s_m[max_warps + wid] = m1; s_m[2usize * max_warps + wid] = m2; s_m[3usize * max_warps + wid] = m3;
                    s_l[wid] = l0; s_l[max_warps + wid] = l1; s_l[2usize * max_warps + wid] = l2; s_l[3usize * max_warps + wid] = l3;
                }
                let (stride_sp, w_off) = (max_warps * max_d, wid * max_d);
                #[unroll]
                for j in 0..w_per_lane {
                    let d0 = (lane + j * plane) * 2usize;
                    if d0 < d {
                        s_acc[w_off + d0] = a0[2usize * j]; s_acc[stride_sp + w_off + d0] = a1[2usize * j];
                        s_acc[2usize * stride_sp + w_off + d0] = a2[2usize * j]; s_acc[3usize * stride_sp + w_off + d0] = a3[2usize * j];
                    }
                    if d0 + 1usize < d {
                        s_acc[w_off + d0 + 1usize] = a0[2usize * j + 1usize]; s_acc[stride_sp + w_off + d0 + 1usize] = a1[2usize * j + 1usize];
                        s_acc[2usize * stride_sp + w_off + d0 + 1usize] = a2[2usize * j + 1usize]; s_acc[3usize * stride_sp + w_off + d0 + 1usize] = a3[2usize * j + 1usize];
                    }
                }
                sync_cube();
                let mut sp = wid;
                while sp < 4usize {
                    let (ml_base, acc_base, obase) = (sp * max_warps, sp * stride_sp, o0_base + sp * tok_stride);
                    let mut gm = f32::new(-1.0e30f32);
                    for w in 0..n_warps { if s_l[ml_base + w] > f32::new(0.0f32) { let mw = s_m[ml_base + w]; if mw > gm { gm = mw; } } }
                    let mut ltot = f32::new(0.0f32);
                    for w in 0..n_warps { let lw = s_l[ml_base + w]; if lw > f32::new(0.0f32) { ltot += lw * (s_m[ml_base + w] - gm).exp(); } }
                    let inv_l = sdpa_f16_inv_l(ltot);
                    #[unroll]
                    for j in 0..w_per_lane {
                        let d0 = (lane + j * plane) * 2usize;
                        if d0 < d {
                            let mut s0v = f32::new(0.0f32);
                            for w in 0..n_warps { if s_l[ml_base + w] > f32::new(0.0f32) { s0v += s_acc[acc_base + w * max_d + d0] * ((s_m[ml_base + w] - gm).exp() * inv_l); } }
                            out[obase + d0] = F::cast_from(s0v);
                        }
                        if d0 + 1usize < d {
                            let mut s1v = f32::new(0.0f32);
                            for w in 0..n_warps { if s_l[ml_base + w] > f32::new(0.0f32) { s1v += s_acc[acc_base + w * max_d + d0 + 1usize] * ((s_m[ml_base + w] - gm).exp() * inv_l); } }
                            out[obase + d0 + 1usize] = F::cast_from(s1v);
                        }
                    }
                    sp += n_warps;
                }
            }
        }
        default => {
            let t = UNIT_POS as usize;
            let (mut s_q, mut rm, mut rl, mut sacc) = (SharedMemory::<f32>::new(max_d), SharedMemory::<f32>::new(nt), SharedMemory::<f32>::new(nt), SharedMemory::<f32>::new(nt * 17usize));
            let win_tokens = (wy1 - wy0) * w_w * 4usize;
            for sp in 0..4usize {
                let (qbase, obase) = (q0_base + sp * tok_stride, o0_base + sp * tok_stride);
                let mut dq = t;
                while dq < d { s_q[dq] = f32::cast_from(q[qbase + dq]); dq += nt; }
                sync_cube();
                let mut acc = Array::<f32>::new(max_d);
                for dd in 0..d { acc[dd] = f32::new(0.0f32); }
                let (mut m, mut l, mut local_k) = (f32::new(-1.0e30f32), f32::new(0.0f32), t);
                while local_k < win_tokens {
                    let (local_tile, sub_k) = (local_k / 4usize, local_k % 4usize);
                    let kk = ((frame_row_base + wy0 + local_tile / w_w) * grid_w_tiles + (wx0 + local_tile % w_w)) * 4usize + sub_k;
                    let kbase_w = (kk * n_kv_heads + kv_h) * d_words;
                    let mut score = f32::new(0.0f32);
                    for w_i in 0..d_words {
                        let (kw, d0) = (k_f16[kbase_w + w_i], 2usize * w_i);
                        score += s_q[d0] * crate::quant::f16lo_to_f32(kw);
                        if d0 + 1usize < d { score += s_q[d0 + 1usize] * crate::quant::f16lo_to_f32(kw >> 16u32); }
                    }
                    score *= sc;
                    let new_m = select(score > m, score, m);
                    let (corr, p) = ((m - new_m).exp(), (score - new_m).exp());
                    l = l * corr + p;
                    for w_i in 0..d_words {
                        let (vw, d0) = (v_f16[kbase_w + w_i], 2usize * w_i);
                        acc[d0] = acc[d0] * corr + p * crate::quant::f16lo_to_f32(vw);
                        if d0 + 1usize < d { acc[d0 + 1usize] = acc[d0 + 1usize] * corr + p * crate::quant::f16lo_to_f32(vw >> 16u32); }
                    }
                    m = new_m; local_k += nt;
                }
                rm[t] = m; rl[t] = l; sync_cube();
                let mut stride = CUBE_DIM / 2;
                while stride > 0 {
                    if UNIT_POS < stride {
                        let o = (UNIT_POS + stride) as usize;
                        let (mo, lo_w, mc, lc) = (rm[o], rl[o], rm[t], rl[t]);
                        let gm = select(mo > mc, mo, mc);
                        rm[t] = gm; rl[t] = lc * (mc - gm).exp() + lo_w * (mo - gm).exp();
                    }
                    sync_cube(); stride /= 2;
                }
                let (gm, ltot) = (rm[0], rl[0]);
                let mut w_sc = f32::new(0.0f32);
                if l > f32::new(0.0f32) && ltot > f32::new(0.0f32) { w_sc = (m - gm).exp() / ltot; }
                for ch in 0..(d + 15usize) / 16usize {
                    let base = ch * 16usize;
                    for j in 0..16usize { if base + j < d { sacc[t * 17usize + j] = acc[base + j] * w_sc; } }
                    sync_cube();
                    if t < 16usize && base + t < d {
                        let mut sum = f32::new(0.0f32);
                        for tt in 0..nt { sum += sacc[tt * 17usize + t]; }
                        out[obase + base + t] = F::cast_from(sum);
                    }
                    sync_cube();
                }
            }
        }
    }
}

#[inline]
pub const fn vision_delta_window_sdpa_f16_blk_shared_bytes(max_d: usize, nt: usize, tgt: Target) -> usize {
    match tgt {
        Target::Cuda | Target::Rocm | Target::Metal => {
            if nt <= 32 { 0 } else { (8 * nt.div_ceil(32) + 4 * nt.div_ceil(32) * max_d) * std::mem::size_of::<f32>() }
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => (max_d + 2 * nt + nt * 17) * std::mem::size_of::<f32>(),
    }
}

/// Software-pipelined `nt = 256` (`8` warps = `16` tiles = `64` queries/WG, `BC = 16`, `9,728 B`
/// SRAM!) & `nt = 128` (`4` warps = `8` tiles = `32` queries/WG, `BC = 32`/`16`, `13,824 B` SRAM)
/// Packed-`F16` Global Shared-KV Sparse `DeltaViT` FlashAttention-2 GPU Kernel.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_sdpa_global_f16_blk<F: Float>(
    q: &Array<F>, k_f16: &Array<u32>, v_f16: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] max_d: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (n_dirty_tiles, grid_h_tiles, grid_w_tiles) = (meta[0] as usize, meta[2] as usize, meta[3] as usize);
    let (n_heads, n_kv_heads, d, io_mode, sc) = (meta[6] as usize, meta[7] as usize, meta[8] as usize, meta[9], params[0]);
    let (h, kv_h, n_full) = (CUBE_POS_Y as usize, CUBE_POS_Y as usize / (n_heads / n_kv_heads), grid_h_tiles * grid_w_tiles * 4usize);
    let (tok_stride, d_words) = (n_heads * d, (d + 1usize) / 2usize);
    let (kv_tok_stride_w, kv_head_off_w) = (n_kv_heads * d_words, kv_h * d_words);

    island! {
        metal => {
            let (lane, wid, t) = ((UNIT_POS % 32) as usize, (UNIT_POS / 32) as usize, UNIT_POS as usize);
            let n_warps = comptime!(nt / 32usize);
            let use_256 = comptime!(nt == 256usize && max_d <= 64usize);
            let bk = comptime!(if use_256 || max_d > 64usize { 16usize } else { 32usize });
            let kv_stride = comptime!(max_d + 8usize);
            let s_kv_len = comptime!(bk * kv_stride);
            let s_s_stride = comptime!(if use_256 { 20usize } else { 36usize });
            let s_s_len = comptime!(n_warps * 8usize * s_s_stride);
            let p_stride = comptime!(if use_256 { 18usize } else { bk + 8usize });
            let d_blks = comptime!(max_d / 8usize);
            let bc_blks = comptime!(bk / 8usize);

            let slot0 = CUBE_POS_X as usize * comptime!(n_warps * 2usize) + wid * 2usize;
            let slot1 = slot0 + 1usize;
            let (act0, act1) = (slot0 < n_dirty_tiles, slot1 < n_dirty_tiles);
            let (safe0, safe1) = (select(act0, slot0, 0usize), select(act1, slot1, 0usize));
            let tid0 = select(io_mode == 3u32, safe0, dirty_idx[select(io_mode == 3u32, 0usize, safe0)] as usize);
            let tid1 = select(io_mode == 3u32, safe1, dirty_idx[select(io_mode == 3u32, 0usize, safe1)] as usize);
            let qb0 = (select(io_mode >= 2u32, tid0 * 4usize, safe0 * 4usize) * n_heads + h) * d;
            let qb1 = (select(io_mode >= 2u32, tid1 * 4usize, safe1 * 4usize) * n_heads + h) * d;
            let ob0 = (select(io_mode == 0u32, safe0 * 4usize, tid0 * 4usize) * n_heads + h) * d;
            let ob1 = (select(io_mode == 0u32, safe1 * 4usize, tid1 * 4usize) * n_heads + h) * d;

            let mut s_k = SharedMemory::<half::f16>::new(s_kv_len);
            let mut s_v = SharedMemory::<half::f16>::new(s_kv_len);
            let mut s_s = SharedMemory::<f32>::new(s_s_len);
            let mut q_frags = Sequence::<cmma::Matrix<half::f16>>::new();

            // Stage Q into s_k (1 pass for nt=128/d<=64; 2 passes for d=128; 4 passes for nt=256)
            let q_phases = comptime!(if use_256 { 4usize } else if max_d > 64usize { 2usize } else { 1usize });
            let warps_per_phase = comptime!(n_warps / q_phases);
            let q_d_chunks = comptime!(max_d / 32usize);
            if wid < warps_per_phase {
                let row_off = wid * 8usize * kv_stride;
                for r in 0..8usize {
                    let is_t1 = r >= 4usize;
                    let sub = if is_t1 { r - 4usize } else { r };
                    let active_r = if is_t1 { act1 } else { act0 };
                    let qbase_r = if is_t1 { qb1 + sub * tok_stride } else { qb0 + sub * tok_stride };
                    for j in 0..q_d_chunks {
                        let dd = lane + j * 32usize;
                        let mut qv = f32::new(0.0f32);
                        if active_r && dd < d { qv = f32::cast_from(q[qbase_r + dd]); }
                        s_k[row_off + r * kv_stride + dd] = half::f16::cast_from(qv);
                    }
                }
            }
            sync_cube();
            let lo_off = (wid % warps_per_phase) * 8usize * kv_stride;
            #[unroll]
            for dk in 0..d_blks {
                q_frags.push(cmma::Matrix::<half::f16>::from_slice(
                    cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor,
                    &s_k.slice(lo_off + dk * 8usize, s_kv_len), kv_stride as u32,
                ));
            }
            sync_cube();
            #[unroll]
            for ph in 1..q_phases {
                let w_lo = ph * warps_per_phase;
                if wid >= w_lo && wid < w_lo + warps_per_phase {
                    let row_off = (wid - w_lo) * 8usize * kv_stride;
                    for r in 0..8usize {
                        let is_t1 = r >= 4usize;
                        let sub = if is_t1 { r - 4usize } else { r };
                        let active_r = if is_t1 { act1 } else { act0 };
                        let qbase_r = if is_t1 { qb1 + sub * tok_stride } else { qb0 + sub * tok_stride };
                        for j in 0..q_d_chunks {
                            let dd = lane + j * 32usize;
                            let mut qv = f32::new(0.0f32);
                            if active_r && dd < d { qv = f32::cast_from(q[qbase_r + dd]); }
                            s_k[row_off + r * kv_stride + dd] = half::f16::cast_from(qv);
                        }
                    }
                }
                sync_cube();
                if wid >= w_lo && wid < w_lo + warps_per_phase {
                    let row_off = (wid - w_lo) * 8usize * kv_stride;
                    #[unroll]
                    for dk in 0..d_blks {
                        cmma::load_with_layout(q_frags.index(dk), &s_k.slice(row_off + dk * 8usize, s_kv_len), kv_stride as u32, cmma::MatrixLayout::RowMajor);
                    }
                }
                sync_cube();
            }

            let (mut m_arr, mut l_arr, mut corr_arr) = (Array::<f32>::new(8usize), Array::<f32>::new(8usize), Array::<f32>::new(8usize));
            let o_reg_len = comptime!(if use_256 { 16usize } else { 8usize * (max_d / 32usize) });
            let mut o_reg = Array::<f32>::new(o_reg_len);
            for r in 0..8usize { m_arr[r] = f32::new(-1.0e30f32); l_arr[r] = f32::new(0.0f32); }
            for i in 0..o_reg_len { o_reg[i] = f32::new(0.0f32); }

            let (w_s_base, w_p_base, exact_d) = (wid * 8usize * s_s_stride, wid * 8usize * p_stride, d == max_d);
            if comptime!(nt == 256usize && max_d <= 64usize) {
                // High-reuse nt=256 (16 dirty tiles = 64 queries/WG, BC=16, 9.5 KiB SRAM, 2 u32 loads/thread + software-pipelined prefetch!)
                let mut k0_r = 0u32;
                let mut k1_r = 0u32;
                let mut v0_r = 0u32;
                let mut v1_r = 0u32;
                let (r_base, c_in) = ((lane / 16usize) * 4usize, lane % 16usize);
                let (s_off0, s_off1) = (wid * kv_stride + 2usize * lane, (wid + 8usize) * kv_stride + 2usize * lane);
                let mut k0 = 0usize;
                // Prologue prefetch for k0 = 0
                if exact_d && 16usize <= n_full {
                    let g0 = wid * kv_tok_stride_w + kv_head_off_w + lane;
                    let g1 = g0 + 8usize * kv_tok_stride_w;
                    k0_r = k_f16[g0]; v0_r = v_f16[g0]; k1_r = k_f16[g1]; v1_r = v_f16[g1];
                } else {
                    if wid < n_full && lane < d_words { let g0 = wid * kv_tok_stride_w + kv_head_off_w + lane; k0_r = k_f16[g0]; v0_r = v_f16[g0]; }
                    if wid + 8usize < n_full && lane < d_words { let g1 = (wid + 8usize) * kv_tok_stride_w + kv_head_off_w + lane; k1_r = k_f16[g1]; v1_r = v_f16[g1]; }
                }
                while k0 < n_full {
                    let rem_k = n_full - k0;
                    let tile_len = select(rem_k < 16usize, rem_k, 16usize);
                    // Unpack prefetched registers straight into half SRAM (0 div/mod!)
                    let (kh0, vh0) = (Vector::<half::f16, Const<2>>::reinterpret::<u32>(k0_r), Vector::<half::f16, Const<2>>::reinterpret::<u32>(v0_r));
                    let (kh1, vh1) = (Vector::<half::f16, Const<2>>::reinterpret::<u32>(k1_r), Vector::<half::f16, Const<2>>::reinterpret::<u32>(v1_r));
                    if exact_d && tile_len == 16usize {
                        s_k[s_off0] = kh0[0]; s_k[s_off0 + 1usize] = kh0[1]; s_v[s_off0] = vh0[0]; s_v[s_off0 + 1usize] = vh0[1];
                        s_k[s_off1] = kh1[0]; s_k[s_off1 + 1usize] = kh1[1]; s_v[s_off1] = vh1[0]; s_v[s_off1 + 1usize] = vh1[1];
                    } else {
                        let v0_lo = wid < tile_len && lane < d_words;
                        let v0_hi = v0_lo && 2usize * lane + 1usize < d;
                        let v1_lo = wid + 8usize < tile_len && lane < d_words;
                        let v1_hi = v1_lo && 2usize * lane + 1usize < d;
                        s_k[s_off0] = if v0_lo { kh0[0] } else { half::f16::cast_from(0.0f32) };
                        s_k[s_off0 + 1usize] = if v0_hi { kh0[1] } else { half::f16::cast_from(0.0f32) };
                        s_v[s_off0] = if v0_lo { vh0[0] } else { half::f16::cast_from(0.0f32) };
                        s_v[s_off0 + 1usize] = if v0_hi { vh0[1] } else { half::f16::cast_from(0.0f32) };
                        s_k[s_off1] = if v1_lo { kh1[0] } else { half::f16::cast_from(0.0f32) };
                        s_k[s_off1 + 1usize] = if v1_hi { kh1[1] } else { half::f16::cast_from(0.0f32) };
                        s_v[s_off1] = if v1_lo { vh1[0] } else { half::f16::cast_from(0.0f32) };
                        s_v[s_off1 + 1usize] = if v1_hi { vh1[1] } else { half::f16::cast_from(0.0f32) };
                    }
                    // Issue async next-tile K/V DRAM prefetch into registers BEFORE sync + MMAs!
                    let k_next = k0 + 16usize;
                    if k_next < n_full {
                        if exact_d && k_next + 16usize <= n_full {
                            let g0 = (k_next + wid) * kv_tok_stride_w + kv_head_off_w + lane;
                            let g1 = g0 + 8usize * kv_tok_stride_w;
                            k0_r = k_f16[g0]; v0_r = v_f16[g0]; k1_r = k_f16[g1]; v1_r = v_f16[g1];
                        } else {
                            k0_r = 0u32; v0_r = 0u32; k1_r = 0u32; v1_r = 0u32;
                            if k_next + wid < n_full && lane < d_words { let g0 = (k_next + wid) * kv_tok_stride_w + kv_head_off_w + lane; k0_r = k_f16[g0]; v0_r = v_f16[g0]; }
                            if k_next + wid + 8usize < n_full && lane < d_words { let g1 = (k_next + wid + 8usize) * kv_tok_stride_w + kv_head_off_w + lane; k1_r = k_f16[g1]; v1_r = v_f16[g1]; }
                        }
                    }
                    sync_cube();

                    // Q[8, 64] @ K[16, 64]^T -> s_s[wid, 8, 16] (ZERO unroll hoisting!)
                    for tc in 0..2usize {
                        let cacc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32);
                        #[unroll]
                        for dk in 0..8usize {
                            let kb = cmma::Matrix::<half::f16>::from_slice(
                                cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::ColMajor,
                                &s_k.slice(tc * 8usize * kv_stride + dk * 8usize, s_kv_len), kv_stride as u32,
                            );
                            cmma::execute::<half::f16, half::f16, f32, f32>(q_frags.index(dk), &kb, &cacc, &cacc);
                        }
                        cmma::store(&mut s_s.slice_mut(w_s_base + tc * 8usize, s_s_len), &cacc, s_s_stride as u32, cmma::MatrixLayout::RowMajor);
                    }
                    sync_cube();

                    // Warp-parallel f32 softmax (lanes 0..15 hold keys 0..15); writes P into reused s_k!
                    let valid_lane = lane < tile_len;
                    for r in 0..8usize {
                        let s_val = if valid_lane { s_s[w_s_base + r * s_s_stride + lane] * sc } else { f32::new(-1.0e30f32) };
                        let rmax = plane_max(s_val);
                        let m_old = m_arr[r];
                        let nm = select(rmax > m_old, rmax, m_old);
                        let corr = (m_old - nm).exp();
                        let p_val = if valid_lane { (s_val - nm).exp() } else { f32::new(0.0f32) };
                        l_arr[r] = l_arr[r] * corr + plane_sum(p_val);
                        m_arr[r] = nm;
                        corr_arr[r] = corr;
                        if lane < 16usize { s_k[w_p_base + r * p_stride + lane] = half::f16::cast_from(p_val); }
                    }
                    sync_cube();

                    // P[8, 16] @ V[16, 64] in 4×16-col chunks (compact 5 KiB s_s!)
                    let p0 = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_k.slice(w_p_base, s_kv_len), p_stride as u32);
                    let p1 = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_k.slice(w_p_base + 8usize, s_kv_len), p_stride as u32);
                    for ch in 0..4usize {
                        for tn in 0..2usize {
                            let oacc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32);
                            let vb0 = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_v.slice(ch * 16usize + tn * 8usize, s_kv_len), kv_stride as u32);
                            let vb1 = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_v.slice(8usize * kv_stride + ch * 16usize + tn * 8usize, s_kv_len), kv_stride as u32);
                            cmma::execute::<half::f16, half::f16, f32, f32>(&p0, &vb0, &oacc, &oacc);
                            cmma::execute::<half::f16, half::f16, f32, f32>(&p1, &vb1, &oacc, &oacc);
                            cmma::store(&mut s_s.slice_mut(w_s_base + tn * 8usize, s_s_len), &oacc, s_s_stride as u32, cmma::MatrixLayout::RowMajor);
                        }
                        sync_cube();
                        #[unroll]
                        for dr in 0..4usize {
                            let r = r_base + dr;
                            o_reg[dr * 4usize + ch] = o_reg[dr * 4usize + ch] * corr_arr[r] + s_s[w_s_base + r * s_s_stride + c_in];
                        }
                        sync_cube();
                    }
                    k0 += 16usize;
                }
                let is_t1 = r_base >= 4usize;
                let active_r = if is_t1 { act1 } else { act0 };
                if active_r {
                    for dr in 0..4usize {
                        let r = r_base + dr;
                        let obase_r = if is_t1 { ob1 + dr * tok_stride } else { ob0 + dr * tok_stride };
                        let inv = sdpa_f16_inv_l(l_arr[r]);
                        #[unroll]
                        for ch in 0..4usize {
                            let dd = ch * 16usize + c_in;
                            if dd < d { out[obase_r + dd] = F::cast_from(o_reg[dr * 4usize + ch] * inv); }
                        }
                    }
                }
            } else {
                // nt=128 (8 dirty tiles = 32 queries/WG, BC=32 at d<=64 / BC=16 at d<=128, zero-hoist!)
                let d_chunks = comptime!(max_d / 32usize);
                let load_iters = comptime!((bk * (max_d / 2usize)) / 128usize);
                let half_max_d = comptime!(max_d / 2usize);
                let mut k0 = 0usize;
                while k0 < n_full {
                    let rem_k = n_full - k0;
                    let tile_len = select(rem_k < bk, rem_k, bk);
                    if exact_d && tile_len == bk && comptime!(max_d <= 64usize) {
                        for li in 0..8usize {
                            let lk = wid + li * 4usize;
                            let gbase_w = (k0 + lk) * kv_tok_stride_w + kv_head_off_w + lane;
                            let s_off = lk * kv_stride + 2usize * lane;
                            let kh = Vector::<half::f16, Const<2>>::reinterpret::<u32>(k_f16[gbase_w]);
                            let vh = Vector::<half::f16, Const<2>>::reinterpret::<u32>(v_f16[gbase_w]);
                            s_k[s_off] = kh[0]; s_k[s_off + 1usize] = kh[1]; s_v[s_off] = vh[0]; s_v[s_off + 1usize] = vh[1];
                        }
                    } else {
                        for li in 0..load_iters {
                            let flat = t + li * 128usize;
                            let (lk, w_i) = (flat / half_max_d, flat % half_max_d);
                            let s_off = lk * kv_stride + 2usize * w_i;
                            if lk < tile_len && w_i < d_words {
                                let gbase_w = (k0 + lk) * kv_tok_stride_w + kv_head_off_w + w_i;
                                let kh = Vector::<half::f16, Const<2>>::reinterpret::<u32>(k_f16[gbase_w]);
                                let vh = Vector::<half::f16, Const<2>>::reinterpret::<u32>(v_f16[gbase_w]);
                                s_k[s_off] = kh[0]; s_v[s_off] = vh[0];
                                s_k[s_off + 1usize] = if 2usize * w_i + 1usize < d { kh[1] } else { half::f16::cast_from(0.0f32) };
                                s_v[s_off + 1usize] = if 2usize * w_i + 1usize < d { vh[1] } else { half::f16::cast_from(0.0f32) };
                            } else {
                                s_k[s_off] = half::f16::cast_from(0.0f32); s_k[s_off + 1usize] = half::f16::cast_from(0.0f32);
                                s_v[s_off] = half::f16::cast_from(0.0f32); s_v[s_off + 1usize] = half::f16::cast_from(0.0f32);
                            }
                        }
                    }
                    sync_cube();
                    for tc in 0..bc_blks {
                        let cacc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32);
                        #[unroll]
                        for dk in 0..d_blks {
                            let kb = cmma::Matrix::<half::f16>::from_slice(
                                cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::ColMajor,
                                &s_k.slice(tc * 8usize * kv_stride + dk * 8usize, s_kv_len), kv_stride as u32,
                            );
                            cmma::execute::<half::f16, half::f16, f32, f32>(q_frags.index(dk), &kb, &cacc, &cacc);
                        }
                        cmma::store(&mut s_s.slice_mut(w_s_base + tc * 8usize, s_s_len), &cacc, s_s_stride as u32, cmma::MatrixLayout::RowMajor);
                    }
                    sync_cube();
                    let valid_lane = lane < tile_len;
                    for r in 0..8usize {
                        let s_val = if valid_lane { s_s[w_s_base + r * s_s_stride + lane] * sc } else { f32::new(-1.0e30f32) };
                        let rmax = plane_max(s_val);
                        let m_old = m_arr[r];
                        let nm = select(rmax > m_old, rmax, m_old);
                        let corr = (m_old - nm).exp();
                        let p_val = if valid_lane { (s_val - nm).exp() } else { f32::new(0.0f32) };
                        l_arr[r] = l_arr[r] * corr + plane_sum(p_val);
                        m_arr[r] = nm; corr_arr[r] = corr;
                        if lane < bk { s_k[w_p_base + r * p_stride + lane] = half::f16::cast_from(p_val); }
                    }
                    sync_cube();
                    let mut p_frags = Sequence::<cmma::Matrix<half::f16>>::new();
                    #[unroll]
                    for k8 in 0..bc_blks {
                        p_frags.push(cmma::Matrix::<half::f16>::from_slice(
                            cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor,
                            &s_k.slice(w_p_base + k8 * 8usize, s_kv_len), p_stride as u32,
                        ));
                    }
                    for ch in 0..d_chunks {
                        for tn in 0..4usize {
                            let oacc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32);
                            #[unroll]
                            for k8 in 0..bc_blks {
                                let vb = cmma::Matrix::<half::f16>::from_slice(
                                    cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor,
                                    &s_v.slice(k8 * 8usize * kv_stride + ch * 32usize + tn * 8usize, s_kv_len), kv_stride as u32,
                                );
                                cmma::execute::<half::f16, half::f16, f32, f32>(p_frags.index(k8), &vb, &oacc, &oacc);
                            }
                            cmma::store(&mut s_s.slice_mut(w_s_base + tn * 8usize, s_s_len), &oacc, s_s_stride as u32, cmma::MatrixLayout::RowMajor);
                        }
                        sync_cube();
                        for r in 0..8usize { o_reg[r * d_chunks + ch] = o_reg[r * d_chunks + ch] * corr_arr[r] + s_s[w_s_base + r * s_s_stride + lane]; }
                        sync_cube();
                    }
                    k0 += bk;
                }
                for r in 0..8usize {
                    let is_t1 = r >= 4usize;
                    let active_r = if is_t1 { act1 } else { act0 };
                    if active_r {
                        let sub = if is_t1 { r - 4usize } else { r };
                        let obase_r = if is_t1 { ob1 + sub * tok_stride } else { ob0 + sub * tok_stride };
                        let inv = sdpa_f16_inv_l(l_arr[r]);
                        for ch in 0..d_chunks {
                            let dd = lane + ch * 32usize;
                            if dd < d { out[obase_r + dd] = F::cast_from(o_reg[r * d_chunks + ch] * inv); }
                        }
                    }
                }
            }
        }
        cuda | rocm => {
            let (plane, lane, wid, n_warps) = (PLANE_DIM as usize, (UNIT_POS % PLANE_DIM) as usize, (UNIT_POS / PLANE_DIM) as usize, (CUBE_DIM / PLANE_DIM) as usize);
            let bk = comptime!(if max_d <= 64usize { 16usize } else { 8usize });
            let w_per_lane = comptime!((max_d / 2 + 31) / 32);
            let d_per_lane = comptime!((max_d + 31) / 32);
            let tile_slot = CUBE_POS_X as usize * n_warps + wid;
            let active = tile_slot < n_dirty_tiles;
            let safe_slot = select(active, tile_slot, 0usize);
            let tile_id = select(io_mode == 3u32, safe_slot, dirty_idx[select(io_mode == 3u32, 0usize, safe_slot)] as usize);
            let full_base_tok = tile_id * 4usize;
            let q0_base = (select(io_mode >= 2u32, full_base_tok, safe_slot * 4usize) * n_heads + h) * d;
            let o0_base = (select(io_mode == 0u32, safe_slot * 4usize, full_base_tok) * n_heads + h) * d;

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
                let tile_len = select(n_full - k0 < bk, n_full - k0, bk);
                let mut lk = wid;
                while lk < tile_len {
                    let (gbase_w, s_off) = ((k0 + lk) * kv_tok_stride_w + kv_head_off_w, lk * max_d);
                    #[unroll]
                    for j in 0..w_per_lane {
                        let w_i = lane + j * plane;
                        if w_i < d_words {
                            let (kw, vw, d0) = (k_f16[gbase_w + w_i], v_f16[gbase_w + w_i], 2usize * w_i);
                            s_k[s_off + d0] = unpack_f16x2_lo(kw, true); s_v[s_off + d0] = unpack_f16x2_lo(vw, true);
                            if d0 + 1usize < d { s_k[s_off + d0 + 1usize] = unpack_f16x2_hi(kw, true); s_v[s_off + d0 + 1usize] = unpack_f16x2_hi(vw, true); }
                        }
                    }
                    lk += n_warps;
                }
                sync_cube();
                if active {
                    let mut sk = 0usize;
                    while sk < tile_len {
                        let (sb0, sb1) = (sk * max_d, sk * max_d + max_d);
                        let (mut p0a, mut p1a, mut p2a, mut p3a) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                        let (mut p0b, mut p1b, mut p2b, mut p3b) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                        #[unroll]
                        for j in 0..d_per_lane {
                            let dd = lane + j * plane;
                            if dd < d {
                                let (kva, kvb) = (s_k[sb0 + dd], s_k[sb1 + dd]);
                                p0a += q0[j] * kva; p1a += q1[j] * kva; p2a += q2[j] * kva; p3a += q3[j] * kva;
                                p0b += q0[j] * kvb; p1b += q1[j] * kvb; p2b += q2[j] * kvb; p3b += q3[j] * kvb;
                            }
                        }
                        let (s0a, s1a, s2a, s3a) = (plane_sum(p0a) * sc, plane_sum(p1a) * sc, plane_sum(p2a) * sc, plane_sum(p3a) * sc);
                        let (s0b, s1b, s2b, s3b) = (plane_sum(p0b) * sc, plane_sum(p1b) * sc, plane_sum(p2b) * sc, plane_sum(p3b) * sc);
                        let bm0 = select(s0a > s0b, s0a, s0b); let nm0 = select(bm0 > m0, bm0, m0);
                        let (c0, w0a, w0b) = ((m0 - nm0).exp(), (s0a - nm0).exp(), (s0b - nm0).exp()); l0 = l0 * c0 + w0a + w0b; m0 = nm0;
                        let bm1 = select(s1a > s1b, s1a, s1b); let nm1 = select(bm1 > m1, bm1, m1);
                        let (c1, w1a, w1b) = ((m1 - nm1).exp(), (s1a - nm1).exp(), (s1b - nm1).exp()); l1 = l1 * c1 + w1a + w1b; m1 = nm1;
                        let bm2 = select(s2a > s2b, s2a, s2b); let nm2 = select(bm2 > m2, bm2, m2);
                        let (c2, w2a, w2b) = ((m2 - nm2).exp(), (s2a - nm2).exp(), (s2b - nm2).exp()); l2 = l2 * c2 + w2a + w2b; m2 = nm2;
                        let bm3 = select(s3a > s3b, s3a, s3b); let nm3 = select(bm3 > m3, bm3, m3);
                        let (c3, w3a, w3b) = ((m3 - nm3).exp(), (s3a - nm3).exp(), (s3b - nm3).exp()); l3 = l3 * c3 + w3a + w3b; m3 = nm3;
                        #[unroll]
                        for j in 0..d_per_lane {
                            let dd = lane + j * plane;
                            if dd < d {
                                let (vva, vvb) = (s_v[sb0 + dd], s_v[sb1 + dd]);
                                a0[j] = a0[j] * c0 + w0a * vva + w0b * vvb; a1[j] = a1[j] * c1 + w1a * vva + w1b * vvb;
                                a2[j] = a2[j] * c2 + w2a * vva + w2b * vvb; a3[j] = a3[j] * c3 + w3a * vva + w3b * vvb;
                            }
                        }
                        sk += 2usize;
                    }
                }
                sync_cube(); k0 += bk;
            }
            if active {
                let (inv0, inv1, inv2, inv3) = (sdpa_f16_inv_l(l0), sdpa_f16_inv_l(l1), sdpa_f16_inv_l(l2), sdpa_f16_inv_l(l3));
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
            let (mut m, mut l) = (f32::new(-1.0e30f32), f32::new(0.0f32));
            let (mut s_k, mut s_v) = (SharedMemory::<f32>::new(bk * max_d), SharedMemory::<f32>::new(bk * max_d));
            let mut k0 = 0usize;
            while k0 < n_full {
                let tile_len = select(n_full - k0 < bk, n_full - k0, bk);
                let (total_w, mut idx) = (tile_len * d_words, t);
                while idx < total_w {
                    let (lk, w_i) = (idx / d_words, idx % d_words);
                    let gbase_w = (k0 + lk) * kv_tok_stride_w + kv_head_off_w + w_i;
                    let (kw, vw, d0) = (k_f16[gbase_w], v_f16[gbase_w], 2usize * w_i);
                    s_k[lk * max_d + d0] = crate::quant::f16lo_to_f32(kw); s_v[lk * max_d + d0] = crate::quant::f16lo_to_f32(vw);
                    if d0 + 1usize < d {
                        s_k[lk * max_d + d0 + 1usize] = crate::quant::f16lo_to_f32(kw >> 16u32);
                        s_v[lk * max_d + d0 + 1usize] = crate::quant::f16lo_to_f32(vw >> 16u32);
                    }
                    idx += nt;
                }
                sync_cube();
                if active {
                    for lk in 0..tile_len {
                        let sb = lk * max_d;
                        let mut score = f32::new(0.0f32);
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
            if active {
                let inv = sdpa_f16_inv_l(l);
                for dd in 0..d { out[obase + dd] = F::cast_from(acc[dd] * inv); }
            }
        }
    }
}

/// Shared memory bytes used by [`vision_delta_sdpa_global_f16_blk`]: strictly `< 16 KiB` across
/// ALL 18 [`crate::target::TargetProfile`]s (`9,728 B` on Metal `nt=256/d<=64`; `13,824 B` on
/// Metal `nt=128/d<=64`; `13,312 B` on Metal `nt=128/d<=128`; `8,192 B` on CUDA/ROCm/WGPU).
#[inline]
pub const fn vision_delta_sdpa_global_f16_blk_shared_bytes(max_d: usize, nt: usize, tgt: Target) -> usize {
    match tgt {
        Target::Metal => {
            if nt == 256 && max_d <= 64 {
                2 * 16 * (max_d + 8) * 2 + 8 * 8 * 20 * std::mem::size_of::<f32>()
            } else {
                let bk = if max_d <= 64 { 32 } else { 16 };
                2 * bk * (max_d + 8) * 2 + (nt / 32) * 8 * 36 * std::mem::size_of::<f32>()
            }
        }
        _ => {
            let bk = if max_d <= 64 { 16 } else { 8 };
            2 * bk * max_d * std::mem::size_of::<f32>()
        }
    }
}
