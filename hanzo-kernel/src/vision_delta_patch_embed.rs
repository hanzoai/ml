//! Wave 12 Sparse Dirty-Only Raw-Frame Patch-Embed Conv2D (`14×14×3` / `16×16×3` -> `d_model`)
//! & Raw Packed `RGBA8` Macro-Tile Frame-Diff DSL Kernels (`<= 7` bindings, `< 12 KiB` SRAM).
//!
//! Completes **100% Raw-Pixels-In to Merged-ViT-Tokens-Out on GPU** across all 18 `TargetProfile`s:
//! - **[`vision_raw_rgba8_tile_diff_mask_blk`]**: Mean RGB L1 difference per `m×m` macro-tile
//!   directly on packed `u32` `RGBA8` desktop framebuffers (`6` bindings, `<= 512 B` SRAM).
//! - **[`vision_delta_patch_embed_rgba8_blk`]**: Sparse dirty-only `14×14×3` / `16×16×3` Conv2D
//!   + fused pixel norm + bias + optional Learned/2D-Sinusoidal pos-embed (`7` bindings, Metal
//!   `simdgroup_half8x8` with 4-barrier epilogue `11,328 B < 16 KiB` SRAM, `0.00e0` clean drift).
//! - **[`vision_delta_patch_embed_f32_blk`]**: Identical sparse Conv2D for raw HWC `f32` frames.
#![allow(unstable_name_collisions)]

use crate::prelude::*;

#[path = "vision_delta_patch_embed_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "vision_delta_patch_embed_tests.rs"]
mod vision_delta_patch_embed_tests;

pub const VISION_RAW_DIFF_META_LEN: usize = 6;
pub const VISION_PATCH_EMBED_PARAMS_LEN: usize = 7;
pub const VISION_PATCH_EMBED_META_LEN: usize = 10;
const PATCH_METAL_W_STRIDE: usize = 72;

#[device]
fn patch_sincos_2d(py: u32, px: u32, col: usize, d_model: usize, pos_scale: f32) -> f32 {
    let q = d_model / 4usize;
    let mut out = f32::new(0.0f32);
    if q > 0usize && col < 4usize * q {
        let (sector, idx) = (col / q, col % q);
        let freq = (-f32::cast_from(idx as u32) * f32::new(9.2103404f32) / f32::cast_from(q as u32)).exp();
        let angle = select(sector < 2usize, f32::cast_from(py), f32::cast_from(px)) * freq;
        out = select(sector % 2usize == 0usize, angle.sin(), angle.cos()) * pos_scale;
    }
    out
}

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_raw_rgba8_tile_diff_mask(
    prev_rgba8: &Array<u32>, curr_rgba8: &Array<u32>, tile_l1: &mut Array<f32>,
    dirty_mask: &mut Array<u32>, params: &Array<f32>, meta: &Array<u32>,
) {
    let (n_tiles, grid_h, grid_w) = (meta[0] as usize, meta[1] as usize, meta[2] as usize);
    let (ps, m, frame_w_px, thresh) = (meta[3] as usize, meta[4] as usize, meta[5] as usize, params[0]);
    let tile_idx = ABSOLUTE_POS;
    if tile_idx < n_tiles {
        let (mh, mw) = (grid_h / m, grid_w / m);
        let (ti, rem) = (tile_idx / (mh * mw), tile_idx % (mh * mw));
        let (br, bc, tile_px) = (rem / mw, rem % mw, m * ps);
        let (y0, x0, mut acc) = ((ti * grid_h + br * m) * ps, bc * m * ps, f32::new(0.0f32));
        for dy in 0..tile_px {
            let row_base = (y0 + dy) * frame_w_px + x0;
            for dx in 0..tile_px {
                let (p0, p1) = (prev_rgba8[row_base + dx], curr_rgba8[row_base + dx]);
                acc += (f32::cast_from(p1 & 0xFFu32) - f32::cast_from(p0 & 0xFFu32)).abs()
                    + (f32::cast_from((p1 >> 8u32) & 0xFFu32) - f32::cast_from((p0 >> 8u32) & 0xFFu32)).abs()
                    + (f32::cast_from((p1 >> 16u32) & 0xFFu32) - f32::cast_from((p0 >> 16u32) & 0xFFu32)).abs();
            }
        }
        let mean_l1 = acc / (f32::new(765.0f32) * f32::cast_from((tile_px * tile_px) as u32));
        tile_l1[tile_idx] = mean_l1;
        dirty_mask[tile_idx] = select(mean_l1 > thresh, 1u32, 0u32);
    }
}

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_raw_rgba8_tile_diff_mask_blk(
    prev_rgba8: &Array<u32>, curr_rgba8: &Array<u32>, tile_l1: &mut Array<f32>,
    dirty_mask: &mut Array<u32>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (tile_idx, t, step) = (CUBE_POS as usize, UNIT_POS as usize, CUBE_DIM as usize);
    let (grid_h, grid_w, ps, m, frame_w_px, thresh) = (meta[1] as usize, meta[2] as usize, meta[3] as usize, meta[4] as usize, meta[5] as usize, params[0]);
    let (mh, mw) = (grid_h / m, grid_w / m);
    let (ti, rem) = (tile_idx / (mh * mw), tile_idx % (mh * mw));
    let (br, bc, tile_px) = (rem / mw, rem % mw, m * ps);
    let (y0, x0, total_px) = ((ti * grid_h + br * m) * ps, bc * m * ps, tile_px * tile_px);

    let (mut s_sum, mut psum, mut idx) = (SharedMemory::<f32>::new(nt), f32::new(0.0f32), t);
    while idx < total_px {
        let addr = (y0 + idx / tile_px) * frame_w_px + (x0 + idx % tile_px);
        let (p0, p1) = (prev_rgba8[addr], curr_rgba8[addr]);
        psum += (f32::cast_from(p1 & 0xFFu32) - f32::cast_from(p0 & 0xFFu32)).abs()
            + (f32::cast_from((p1 >> 8u32) & 0xFFu32) - f32::cast_from((p0 >> 8u32) & 0xFFu32)).abs()
            + (f32::cast_from((p1 >> 16u32) & 0xFFu32) - f32::cast_from((p0 >> 16u32) & 0xFFu32)).abs();
        idx += step;
    }
    let tot = island! {
        rocm | metal => {
            let (ws, nwarps) = (plane_sum(psum), CUBE_DIM / PLANE_DIM);
            if UNIT_POS % PLANE_DIM == 0 { s_sum[(UNIT_POS / PLANE_DIM) as usize] = ws; }
            sync_cube();
            let lane = UNIT_POS % PLANE_DIM;
            let mut vs = f32::new(0.0f32);
            if lane < nwarps { vs = s_sum[lane as usize]; }
            plane_sum(vs)
        }
        default => {
            s_sum[t] = psum; sync_cube();
            let mut stride = CUBE_DIM / 2;
            while stride > 0 {
                if UNIT_POS < stride { s_sum[t] += s_sum[(UNIT_POS + stride) as usize]; }
                sync_cube(); stride /= 2;
            }
            s_sum[0]
        }
    };
    if t == 0usize {
        let mean_l1 = tot / (f32::new(765.0f32) * f32::cast_from(total_px as u32));
        tile_l1[tile_idx] = mean_l1;
        dirty_mask[tile_idx] = select(mean_l1 > thresh, 1u32, 0u32);
    }
}

#[inline]
pub const fn vision_raw_rgba8_tile_diff_mask_blk_shared_bytes(nt: usize) -> usize {
    nt * std::mem::size_of::<f32>()
}

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_patch_embed_rgba8<F: Float>(
    frame_rgba8: &Array<u32>, weight_f16: &Array<u32>, bias_pos: &Array<F>, dirty_idx: &Array<u32>,
    hidden_out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
) {
    let (n_dirty_tiles, grid_h, grid_w, ps) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (d_model, m, has_bias, pos_mode, io_mode, frame_w_px) = (meta[4] as usize, meta[5] as usize, meta[6], meta[7], meta[8], meta[9] as usize);
    let (unit, k_patch, idx) = (m * m, ps * ps * 3usize, ABSOLUTE_POS);
    if idx < n_dirty_tiles * unit * d_model {
        let (tok_slot, col) = (idx / d_model, idx % d_model);
        let (slot, sub) = (tok_slot / unit, tok_slot % unit);
        let tile_id = select(io_mode == 3u32, slot, dirty_idx[select(io_mode == 3u32, 0usize, slot)] as usize);
        let (mh, mw) = (grid_h / m, grid_w / m);
        let (ti, rem) = (tile_id / (mh * mw), tile_id % (mh * mw));
        let (py, px) = ((rem / mw) * m + sub / m, (rem % mw) * m + sub % m);
        let (y0, x0, raster_tok) = ((ti * grid_h + py) * ps, px * ps, (ti * grid_h + py) * grid_w + px);
        let out_tok = if io_mode == 0u32 { tok_slot } else if io_mode == 2u32 { raster_tok } else { tile_id * unit + sub };
        let (mut acc, k_pairs) = (f32::new(0.0f32), (k_patch + 1usize) / 2usize);
        for kp in 0..k_pairs {
            let (w_word, k0) = (weight_f16[kp * d_model + col], 2usize * kp);
            let (p0, c0) = (k0 / 3usize, k0 % 3usize);
            let px0 = frame_rgba8[(y0 + p0 / ps) * frame_w_px + (x0 + p0 % ps)];
            acc += (f32::cast_from((px0 >> ((c0 * 8usize) as u32)) & 0xFFu32) * params[c0] + params[3usize + c0]) * crate::quant::f16lo_to_f32(w_word);
            if k0 + 1usize < k_patch {
                let (p1, c1) = ((k0 + 1usize) / 3usize, (k0 + 1usize) % 3usize);
                let px1 = frame_rgba8[(y0 + p1 / ps) * frame_w_px + (x0 + p1 % ps)];
                acc += (f32::cast_from((px1 >> ((c1 * 8usize) as u32)) & 0xFFu32) * params[c1] + params[3usize + c1]) * crate::quant::f16lo_to_f32(w_word >> 16u32);
            }
        }
        if has_bias == 1u32 { acc += f32::cast_from(bias_pos[col]); }
        if pos_mode == 1u32 { acc += f32::cast_from(bias_pos[d_model + raster_tok * d_model + col]); }
        else if pos_mode == 2u32 { acc += patch_sincos_2d(py as u32, px as u32, col, d_model, params[6]); }
        hidden_out[out_tok * d_model + col] = F::cast_from(acc);
    }
}

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_patch_embed_f32<F: Float>(
    frame_f32: &Array<F>, weight_f16: &Array<u32>, bias_pos: &Array<F>, dirty_idx: &Array<u32>,
    hidden_out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
) {
    let (n_dirty_tiles, grid_h, grid_w, ps) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (d_model, m, has_bias, pos_mode, io_mode, frame_w_px) = (meta[4] as usize, meta[5] as usize, meta[6], meta[7], meta[8], meta[9] as usize);
    let (unit, k_patch, idx) = (m * m, ps * ps * 3usize, ABSOLUTE_POS);
    if idx < n_dirty_tiles * unit * d_model {
        let (tok_slot, col) = (idx / d_model, idx % d_model);
        let (slot, sub) = (tok_slot / unit, tok_slot % unit);
        let tile_id = select(io_mode == 3u32, slot, dirty_idx[select(io_mode == 3u32, 0usize, slot)] as usize);
        let (mh, mw) = (grid_h / m, grid_w / m);
        let (ti, rem) = (tile_id / (mh * mw), tile_id % (mh * mw));
        let (py, px) = ((rem / mw) * m + sub / m, (rem % mw) * m + sub % m);
        let (y0, x0, raster_tok) = ((ti * grid_h + py) * ps, px * ps, (ti * grid_h + py) * grid_w + px);
        let out_tok = if io_mode == 0u32 { tok_slot } else if io_mode == 2u32 { raster_tok } else { tile_id * unit + sub };
        let (mut acc, k_pairs) = (f32::new(0.0f32), (k_patch + 1usize) / 2usize);
        for kp in 0..k_pairs {
            let (w_word, k0) = (weight_f16[kp * d_model + col], 2usize * kp);
            let (p0, c0) = (k0 / 3usize, k0 % 3usize);
            acc += (f32::cast_from(frame_f32[((y0 + p0 / ps) * frame_w_px + (x0 + p0 % ps)) * 3usize + c0]) * params[c0] + params[3usize + c0]) * crate::quant::f16lo_to_f32(w_word);
            if k0 + 1usize < k_patch {
                let (p1, c1) = ((k0 + 1usize) / 3usize, (k0 + 1usize) % 3usize);
                acc += (f32::cast_from(frame_f32[((y0 + p1 / ps) * frame_w_px + (x0 + p1 % ps)) * 3usize + c1]) * params[c1] + params[3usize + c1]) * crate::quant::f16lo_to_f32(w_word >> 16u32);
            }
        }
        if has_bias == 1u32 { acc += f32::cast_from(bias_pos[col]); }
        if pos_mode == 1u32 { acc += f32::cast_from(bias_pos[d_model + raster_tok * d_model + col]); }
        else if pos_mode == 2u32 { acc += patch_sincos_2d(py as u32, px as u32, col, d_model, params[6]); }
        hidden_out[out_tok * d_model + col] = F::cast_from(acc);
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn resolve_dirty_patch_coords(
    dirty_idx: &Array<u32>, s_y0: &mut SharedMemory<u32>, s_x0: &mut SharedMemory<u32>,
    s_out_tok: &mut SharedMemory<u32>, s_py_px: &mut SharedMemory<u32>,
    m_base: usize, n_dirty_tokens: usize, grid_h: usize, grid_w: usize, ps: usize, m: usize, io_mode: u32, t: usize, #[comptime] bm: usize,
) {
    if t < bm {
        let g_tok = m_base + t;
        if g_tok < n_dirty_tokens {
            let (unit, mh, mw) = (m * m, grid_h / m, grid_w / m);
            let (slot, sub) = (g_tok / unit, g_tok % unit);
            let tile_id = select(io_mode == 3u32, slot, dirty_idx[select(io_mode == 3u32, 0usize, slot)] as usize);
            let (ti, rem) = (tile_id / (mh * mw), tile_id % (mh * mw));
            let (py, px) = ((rem / mw) * m + sub / m, (rem % mw) * m + sub % m);
            let raster_tok = (ti * grid_h + py) * grid_w + px;
            s_y0[t] = ((ti * grid_h + py) * ps) as u32;
            s_x0[t] = (px * ps) as u32;
            s_out_tok[t] = (if io_mode == 0u32 { g_tok } else if io_mode == 2u32 { raster_tok } else { tile_id * unit + sub }) as u32;
            s_py_px[t] = ((py as u32) << 16u32) | ((px as u32) & 0xFFFFu32);
        } else {
            s_y0[t] = 0u32; s_x0[t] = 0u32; s_out_tok[t] = 0u32; s_py_px[t] = 0u32;
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn load_patch_w_metal_half(
    weight_f16: &Array<u32>, s_w: &mut SharedMemory<half::f16>,
    n_base: usize, d_model: usize, k_base: usize, k_patch: usize, full_n: bool, full_k: bool, t: usize,
) {
    let (lane_n, warp_id, kp0, dk_step, zero_h) = (t % 32usize, t / 32usize, k_base / 2usize, comptime!(8usize * PATCH_METAL_W_STRIDE), half::f16::cast_from(0.0f32));
    if full_n && full_k {
        #[unroll]
        for nh in 0..2usize {
            let n_eff = nh * 32usize + lane_n;
            let (blk_n, mut w_ptr) = ((n_eff / 8usize) * PATCH_METAL_W_STRIDE + (n_eff % 8usize), (kp0 + warp_id) * d_model + n_base + n_eff);
            #[unroll]
            for ki in 0..4usize {
                let (kp, h2) = (warp_id + ki * 4usize, Vector::<half::f16, Const<2>>::reinterpret::<u32>(weight_f16[w_ptr]));
                let dst = (kp / 4usize) * dk_step + blk_n + (kp % 4usize) * 16usize;
                s_w[dst] = h2[0]; s_w[dst + 8usize] = h2[1]; w_ptr += 4usize * d_model;
            }
        }
    } else {
        #[unroll]
        for nh in 0..2usize {
            let n_eff = nh * 32usize + lane_n;
            let (g_col, blk_n) = (n_base + n_eff, (n_eff / 8usize) * PATCH_METAL_W_STRIDE + (n_eff % 8usize));
            #[unroll]
            for ki in 0..4usize {
                let kp = warp_id + ki * 4usize;
                let dst = (kp / 4usize) * dk_step + blk_n + (kp % 4usize) * 16usize;
                if g_col < d_model && k_base + 2usize * kp < k_patch {
                    let h2 = Vector::<half::f16, Const<2>>::reinterpret::<u32>(weight_f16[(kp0 + kp) * d_model + g_col]);
                    s_w[dst] = h2[0];
                    s_w[dst + 8usize] = if k_base + 2usize * kp + 1usize < k_patch { h2[1] } else { zero_h };
                } else { s_w[dst] = zero_h; s_w[dst + 8usize] = zero_h; }
            }
        }
    }
}

#[device]
fn mma_patch_metal_half8x8(
    s_a: &SharedMemory<half::f16>, s_w: &SharedMemory<half::f16>, acc: &mut Sequence<cmma::Matrix<f32>>, warp_m: usize, warp_n: usize,
) {
    let (sa_dk_stride, sa_len, sw_len) = (comptime!(4usize * 64usize + 8usize), comptime!(4usize * (4usize * 64usize + 8usize)), comptime!(4usize * 8usize * PATCH_METAL_W_STRIDE));
    for dk in 0..4usize {
        let ma0 = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_a.slice(dk * sa_dk_stride + (warp_m * 2usize) * 64usize, sa_len), 8u32);
        let ma1 = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_a.slice(dk * sa_dk_stride + (warp_m * 2usize + 1usize) * 64usize, sa_len), 8u32);
        #[unroll]
        for jn in 0..4usize {
            let mb = cmma::Matrix::<half::f16>::from_slice(cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_w.slice((dk * 8usize + warp_n * 4usize + jn) * PATCH_METAL_W_STRIDE, sw_len), 8u32);
            cmma::execute::<half::f16, half::f16, f32, f32>(&ma0, &mb, acc.index(jn), acc.index(jn));
            cmma::execute::<half::f16, half::f16, f32, f32>(&ma1, &mb, acc.index(4usize + jn), acc.index(4usize + jn));
        }
    }
}

/// Fast 4-barrier Metal epilogue (`s_out` = `4 * 8 * 32` floats = `4,096 B`, 4x fewer barriers!).
#[device]
#[allow(clippy::too_many_arguments)]
fn epilogue_patch_metal<F: Float>(
    acc: &Sequence<cmma::Matrix<f32>>, s_out: &mut SharedMemory<f32>,
    s_out_tok: &SharedMemory<u32>, s_py_px: &SharedMemory<u32>, s_y0: &SharedMemory<u32>,
    bias_pos: &Array<F>, hidden_out: &mut Array<F>,
    m_base: usize, n_dirty_tokens: usize, n_base: usize, d_model: usize, grid_h: usize, grid_w: usize,
    ps: usize, has_bias: u32, pos_mode: u32, pos_scale: f32, wid: usize, lane: usize, warp_m: usize, warp_n: usize,
) {
    let (w_off, s_out_len) = (wid * 256usize, comptime!(4usize * 256usize));
    #[unroll]
    for im in 0..2usize {
        if im > 0usize { sync_cube(); }
        #[unroll]
        for jn in 0..4usize {
            cmma::store(&mut s_out.slice_mut(w_off + jn * 8usize, s_out_len), acc.index(im * 4usize + jn), 32u32, cmma::MatrixLayout::RowMajor);
        }
        sync_cube();
        let col = n_base + warp_n * 32usize + lane;
        if col < d_model {
            let b_val = if has_bias == 1u32 { f32::cast_from(bias_pos[col]) } else { f32::new(0.0f32) };
            for lr in 0..8usize {
                let lm = warp_m * 16usize + im * 8usize + lr;
                if m_base + lm < n_dirty_tokens {
                    let mut val = s_out[w_off + lr * 32usize + lane] + b_val;
                    if pos_mode == 1u32 {
                        let py_px = s_py_px[lm];
                        let (py, px, ti) = ((py_px >> 16u32) as usize, (py_px & 0xFFFFu32) as usize, (s_y0[lm] as usize / ps) / grid_h);
                        val += f32::cast_from(bias_pos[d_model + ((ti * grid_h + py) * grid_w + px) * d_model + col]);
                    } else if pos_mode == 2u32 {
                        let py_px = s_py_px[lm];
                        val += patch_sincos_2d(py_px >> 16u32, py_px & 0xFFFFu32, col, d_model, pos_scale);
                    }
                    let out_tok = s_out_tok[lm] as usize;
                    hidden_out[out_tok * d_model + col] = F::cast_from(val);
                }
            }
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn load_patch_w_portable(
    weight_f16: &Array<u32>, s_w: &mut SharedMemory<f32>, n_base: usize, d_model: usize, k_base: usize, k_patch: usize, t: usize,
    #[comptime] bn: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (sw_stride, hw_f16, kp0, mut idx) = (comptime!(bn + 1usize), comptime!(matches!(tgt, Target::Cuda | Target::Rocm)), k_base / 2usize, t);
    while idx < comptime!(16usize * bn) {
        let (kp, ln) = (idx / bn, idx % bn);
        let (g_col, k0, mut v0, mut v1) = (n_base + ln, k_base + 2usize * kp, f32::new(0.0f32), f32::new(0.0f32));
        if g_col < d_model && k0 < k_patch {
            let word = weight_f16[(kp0 + kp) * d_model + g_col];
            if hw_f16 {
                let h2 = Vector::<half::f16, Const<2>>::reinterpret::<u32>(word);
                v0 = f32::cast_from(h2[0]); v1 = if k0 + 1usize < k_patch { f32::cast_from(h2[1]) } else { f32::new(0.0f32) };
            } else {
                v0 = crate::quant::f16lo_to_f32(word); v1 = if k0 + 1usize < k_patch { crate::quant::f16lo_to_f32(word >> 16u32) } else { f32::new(0.0f32) };
            }
        }
        s_w[(2usize * kp) * sw_stride + ln] = v0; s_w[(2usize * kp + 1usize) * sw_stride + ln] = v1; idx += nt;
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn epilogue_patch_portable<F: Float>(
    acc: &Array<f32>, s_out_tok: &SharedMemory<u32>, s_py_px: &SharedMemory<u32>, s_y0: &SharedMemory<u32>,
    bias_pos: &Array<F>, hidden_out: &mut Array<F>, m_base: usize, n_dirty_tokens: usize, n_base: usize,
    d_model: usize, grid_h: usize, grid_w: usize, ps: usize, has_bias: u32, pos_mode: u32, pos_scale: f32,
    tm: usize, tn: usize, #[comptime] tm_dim: usize, #[comptime] rm: usize, #[comptime] rn: usize,
) {
    if tm < tm_dim {
        for r in 0..rm {
            let lm = tm * rm + r;
            if m_base + lm < n_dirty_tokens {
                let (out_tok, py_px) = (s_out_tok[lm] as usize, s_py_px[lm]);
                let (py, px, ti) = ((py_px >> 16u32) as usize, (py_px & 0xFFFFu32) as usize, (s_y0[lm] as usize / ps) / grid_h);
                let raster_tok = (ti * grid_h + py) * grid_w + px;
                for c in 0..rn {
                    let col = n_base + tn * rn + c;
                    if col < d_model {
                        let mut val = acc[r * rn + c];
                        if has_bias == 1u32 { val += f32::cast_from(bias_pos[col]); }
                        if pos_mode == 1u32 { val += f32::cast_from(bias_pos[d_model + raster_tok * d_model + col]); }
                        else if pos_mode == 2u32 { val += patch_sincos_2d(py as u32, px as u32, col, d_model, pos_scale); }
                        hidden_out[out_tok * d_model + col] = F::cast_from(val);
                    }
                }
            }
        }
    }
}

/// Sparse dirty-only raw packed `RGBA8` Patch-Embed Conv2D + bias + optional 2D pos-embed GPU kernel
/// (`7` explicit bindings, `<= 11,328 B < 16 KiB` SRAM across all 18 `TargetProfile`s!).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_patch_embed_rgba8_blk<F: Float>(
    frame_rgba8: &Array<u32>, weight_f16: &Array<u32>, bias_pos: &Array<F>, dirty_idx: &Array<u32>,
    hidden_out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (n_dirty_tiles, grid_h, grid_w, ps) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (d_model, m, has_bias, pos_mode, io_mode, frame_w_px) = (meta[4] as usize, meta[5] as usize, meta[6], meta[7], meta[8], meta[9] as usize);
    let (n_dirty_tokens, k_patch, m_base, n_base, t) = (n_dirty_tiles * m * m, ps * ps * 3usize, CUBE_POS_Y as usize * bm, CUBE_POS_X as usize * bn, UNIT_POS as usize);
    let (mut s_y0, mut s_x0, mut s_out_tok, mut s_py_px) = (SharedMemory::<u32>::new(bm), SharedMemory::<u32>::new(bm), SharedMemory::<u32>::new(bm), SharedMemory::<u32>::new(bm));
    resolve_dirty_patch_coords(dirty_idx, &mut s_y0, &mut s_x0, &mut s_out_tok, &mut s_py_px, m_base, n_dirty_tokens, grid_h, grid_w, ps, m, io_mode, t, bm);
    sync_cube();

    island! {
        metal => {
            let (wid, lane, warp_m, warp_n) = (t / 32usize, t % 32usize, (t / 32usize) / 2usize, (t / 32usize) % 2usize);
            let (load_k, load_row, sa_dk_stride) = (t % 32usize, t / 32usize, comptime!(4usize * 64usize + 8usize));
            let (mut s_a, mut s_w, mut s_out) = (SharedMemory::<half::f16>::new(comptime!(4usize * (4usize * 64usize + 8usize))), SharedMemory::<half::f16>::new(comptime!(4usize * 8usize * PATCH_METAL_W_STRIDE)), SharedMemory::<f32>::new(comptime!(4usize * 256usize)));
            let mut acc = Sequence::<cmma::Matrix<f32>>::new();
            #[unroll]
            for _ in 0..8usize { acc.push(cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32)); }
            let (full_m, full_n, dk_off, zero_h) = (m_base + 32usize <= n_dirty_tokens, n_base + 64usize <= d_model, (load_k / 8usize) * sa_dk_stride + (load_k % 8usize), half::f16::cast_from(0.0f32));
            let mut k_base = 0usize;
            while k_base < k_patch {
                let (full_k, k_idx) = (k_base + 32usize <= k_patch, k_base + load_k);
                if full_k || k_idx < k_patch {
                    let (pix, ch) = (k_idx / 3usize, k_idx % 3usize);
                    let (dy, dx, sh, sc_c, of_c) = (pix / ps, pix % ps, (ch * 8usize) as u32, params[ch], params[3usize + ch]);
                    if full_m {
                        #[unroll]
                        for r in 0..8usize {
                            let lm = load_row + r * 4usize;
                            let px_w = frame_rgba8[(s_y0[lm] as usize + dy) * frame_w_px + (s_x0[lm] as usize + dx)];
                            s_a[dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize] = half::f16::cast_from(f32::cast_from((px_w >> sh) & 0xFFu32) * sc_c + of_c);
                        }
                    } else {
                        #[unroll]
                        for r in 0..8usize {
                            let lm = load_row + r * 4usize;
                            let dst = dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize;
                            if m_base + lm < n_dirty_tokens {
                                let px_w = frame_rgba8[(s_y0[lm] as usize + dy) * frame_w_px + (s_x0[lm] as usize + dx)];
                                s_a[dst] = half::f16::cast_from(f32::cast_from((px_w >> sh) & 0xFFu32) * sc_c + of_c);
                            } else { s_a[dst] = zero_h; }
                        }
                    }
                } else {
                    #[unroll]
                    for r in 0..8usize { let lm = load_row + r * 4usize; s_a[dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize] = zero_h; }
                }
                load_patch_w_metal_half(weight_f16, &mut s_w, n_base, d_model, k_base, k_patch, full_n, full_k, t);
                sync_cube();
                mma_patch_metal_half8x8(&s_a, &s_w, &mut acc, warp_m, warp_n);
                sync_cube();
                k_base += 32usize;
            }
            epilogue_patch_metal(&acc, &mut s_out, &s_out_tok, &s_py_px, &s_y0, bias_pos, hidden_out, m_base, n_dirty_tokens, n_base, d_model, grid_h, grid_w, ps, has_bias, pos_mode, params[6], wid, lane, warp_m, warp_n);
        }
        default => {
            let (sa_stride, sw_stride, rm, rn) = (comptime!(bm + 1usize), comptime!(bn + 1usize), comptime!(if nt >= 128usize { 4usize } else { 2usize }), 4usize);
            let (tm_dim, tn_dim) = (comptime!(bm / rm), comptime!(bn / rn));
            let (tm, tn, mut s_a, mut s_w, mut acc) = (t / tn_dim, t % tn_dim, SharedMemory::<f32>::new(comptime!(32usize * (bm + 1usize))), SharedMemory::<f32>::new(comptime!(32usize * (bn + 1usize))), Array::<f32>::new(comptime!(rm * rn)));
            for i in 0..comptime!(rm * rn) { acc[i] = f32::new(0.0f32); }
            let mut k_base = 0usize;
            while k_base < k_patch {
                let mut idx = t;
                while idx < comptime!(32usize * bm) {
                    let (lk, lm, mut xv) = (idx / bm, idx % bm, f32::new(0.0f32));
                    let k_idx = k_base + lk;
                    if m_base + lm < n_dirty_tokens && k_idx < k_patch {
                        let (pix, ch) = (k_idx / 3usize, k_idx % 3usize);
                        let px_w = frame_rgba8[(s_y0[lm] as usize + pix / ps) * frame_w_px + (s_x0[lm] as usize + pix % ps)];
                        xv = f32::cast_from((px_w >> ((ch * 8usize) as u32)) & 0xFFu32) * params[ch] + params[3usize + ch];
                    }
                    s_a[lk * sa_stride + lm] = xv; idx += nt;
                }
                load_patch_w_portable(weight_f16, &mut s_w, n_base, d_model, k_base, k_patch, t, bn, nt, tgt);
                sync_cube();
                if tm < tm_dim {
                    for lk in 0..32usize {
                        let (a_base, w_base) = (lk * sa_stride + tm * rm, lk * sw_stride + tn * rn);
                        #[unroll]
                        for r in 0..rm { let av = s_a[a_base + r]; #[unroll] for c in 0..rn { acc[r * rn + c] += av * s_w[w_base + c]; } }
                    }
                }
                sync_cube(); k_base += 32usize;
            }
            epilogue_patch_portable(&acc, &s_out_tok, &s_py_px, &s_y0, bias_pos, hidden_out, m_base, n_dirty_tokens, n_base, d_model, grid_h, grid_w, ps, has_bias, pos_mode, params[6], tm, tn, tm_dim, rm, rn);
        }
    }
}

/// Sparse dirty-only raw HWC `f32` Patch-Embed Conv2D + bias + optional 2D pos-embed GPU kernel
/// (`7` explicit bindings, `<= 11,328 B < 16 KiB` SRAM across all 18 `TargetProfile`s!).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_patch_embed_f32_blk<F: Float>(
    frame_f32: &Array<F>, weight_f16: &Array<u32>, bias_pos: &Array<F>, dirty_idx: &Array<u32>,
    hidden_out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) {
    let (n_dirty_tiles, grid_h, grid_w, ps) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (d_model, m, has_bias, pos_mode, io_mode, frame_w_px) = (meta[4] as usize, meta[5] as usize, meta[6], meta[7], meta[8], meta[9] as usize);
    let (n_dirty_tokens, k_patch, m_base, n_base, t) = (n_dirty_tiles * m * m, ps * ps * 3usize, CUBE_POS_Y as usize * bm, CUBE_POS_X as usize * bn, UNIT_POS as usize);
    let (mut s_y0, mut s_x0, mut s_out_tok, mut s_py_px) = (SharedMemory::<u32>::new(bm), SharedMemory::<u32>::new(bm), SharedMemory::<u32>::new(bm), SharedMemory::<u32>::new(bm));
    resolve_dirty_patch_coords(dirty_idx, &mut s_y0, &mut s_x0, &mut s_out_tok, &mut s_py_px, m_base, n_dirty_tokens, grid_h, grid_w, ps, m, io_mode, t, bm);
    sync_cube();

    island! {
        metal => {
            let (wid, lane, warp_m, warp_n) = (t / 32usize, t % 32usize, (t / 32usize) / 2usize, (t / 32usize) % 2usize);
            let (load_k, load_row, sa_dk_stride) = (t % 32usize, t / 32usize, comptime!(4usize * 64usize + 8usize));
            let (mut s_a, mut s_w, mut s_out) = (SharedMemory::<half::f16>::new(comptime!(4usize * (4usize * 64usize + 8usize))), SharedMemory::<half::f16>::new(comptime!(4usize * 8usize * PATCH_METAL_W_STRIDE)), SharedMemory::<f32>::new(comptime!(4usize * 256usize)));
            let mut acc = Sequence::<cmma::Matrix<f32>>::new();
            #[unroll]
            for _ in 0..8usize { acc.push(cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32)); }
            let (full_m, full_n, dk_off, zero_h) = (m_base + 32usize <= n_dirty_tokens, n_base + 64usize <= d_model, (load_k / 8usize) * sa_dk_stride + (load_k % 8usize), half::f16::cast_from(0.0f32));
            let mut k_base = 0usize;
            while k_base < k_patch {
                let (full_k, k_idx) = (k_base + 32usize <= k_patch, k_base + load_k);
                if full_k || k_idx < k_patch {
                    let (pix, ch) = (k_idx / 3usize, k_idx % 3usize);
                    let (dy, dx, sc_c, of_c) = (pix / ps, pix % ps, params[ch], params[3usize + ch]);
                    #[unroll]
                    for r in 0..8usize {
                        let lm = load_row + r * 4usize;
                        let dst = dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize;
                        if full_m || m_base + lm < n_dirty_tokens {
                            let addr = ((s_y0[lm] as usize + dy) * frame_w_px + (s_x0[lm] as usize + dx)) * 3usize + ch;
                            s_a[dst] = half::f16::cast_from(f32::cast_from(frame_f32[addr]) * sc_c + of_c);
                        } else { s_a[dst] = zero_h; }
                    }
                } else {
                    #[unroll]
                    for r in 0..8usize { let lm = load_row + r * 4usize; s_a[dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize] = zero_h; }
                }
                load_patch_w_metal_half(weight_f16, &mut s_w, n_base, d_model, k_base, k_patch, full_n, full_k, t);
                sync_cube();
                mma_patch_metal_half8x8(&s_a, &s_w, &mut acc, warp_m, warp_n);
                sync_cube();
                k_base += 32usize;
            }
            epilogue_patch_metal(&acc, &mut s_out, &s_out_tok, &s_py_px, &s_y0, bias_pos, hidden_out, m_base, n_dirty_tokens, n_base, d_model, grid_h, grid_w, ps, has_bias, pos_mode, params[6], wid, lane, warp_m, warp_n);
        }
        default => {
            let (sa_stride, sw_stride, rm, rn) = (comptime!(bm + 1usize), comptime!(bn + 1usize), comptime!(if nt >= 128usize { 4usize } else { 2usize }), 4usize);
            let (tm_dim, tn_dim) = (comptime!(bm / rm), comptime!(bn / rn));
            let (tm, tn, mut s_a, mut s_w, mut acc) = (t / tn_dim, t % tn_dim, SharedMemory::<f32>::new(comptime!(32usize * (bm + 1usize))), SharedMemory::<f32>::new(comptime!(32usize * (bn + 1usize))), Array::<f32>::new(comptime!(rm * rn)));
            for i in 0..comptime!(rm * rn) { acc[i] = f32::new(0.0f32); }
            let mut k_base = 0usize;
            while k_base < k_patch {
                let mut idx = t;
                while idx < comptime!(32usize * bm) {
                    let (lk, lm, mut xv) = (idx / bm, idx % bm, f32::new(0.0f32));
                    let k_idx = k_base + lk;
                    if m_base + lm < n_dirty_tokens && k_idx < k_patch {
                        let (pix, ch) = (k_idx / 3usize, k_idx % 3usize);
                        let addr = ((s_y0[lm] as usize + pix / ps) * frame_w_px + (s_x0[lm] as usize + pix % ps)) * 3usize + ch;
                        xv = f32::cast_from(frame_f32[addr]) * params[ch] + params[3usize + ch];
                    }
                    s_a[lk * sa_stride + lm] = xv; idx += nt;
                }
                load_patch_w_portable(weight_f16, &mut s_w, n_base, d_model, k_base, k_patch, t, bn, nt, tgt);
                sync_cube();
                if tm < tm_dim {
                    for lk in 0..32usize {
                        let (a_base, w_base) = (lk * sa_stride + tm * rm, lk * sw_stride + tn * rn);
                        #[unroll]
                        for r in 0..rm { let av = s_a[a_base + r]; #[unroll] for c in 0..rn { acc[r * rn + c] += av * s_w[w_base + c]; } }
                    }
                }
                sync_cube(); k_base += 32usize;
            }
            epilogue_patch_portable(&acc, &s_out_tok, &s_py_px, &s_y0, bias_pos, hidden_out, m_base, n_dirty_tokens, n_base, d_model, grid_h, grid_w, ps, has_bias, pos_mode, params[6], tm, tn, tm_dim, rm, rn);
        }
    }
}

/// Shared memory bytes used by [`vision_delta_patch_embed_rgba8_blk`] / [`vision_delta_patch_embed_f32_blk`]:
/// strictly `< 12 KiB` (`11,328 B` on Metal, `8,960 B` on CUDA/ROCm, `6,848 B` on Vulkan/WebGPU).
#[inline]
pub const fn vision_delta_patch_embed_blk_shared_bytes(bm: usize, bn: usize, tgt: Target) -> usize {
    let coord_bytes = 4 * bm * std::mem::size_of::<u32>();
    match tgt {
        Target::Metal => coord_bytes + 4 * (4 * 64 + 8) * 2 + 4 * 8 * PATCH_METAL_W_STRIDE * 2 + 4 * 256 * std::mem::size_of::<f32>(),
        _ => coord_bytes + 32 * (bm + 1) * std::mem::size_of::<f32>() + 32 * (bn + 1) * std::mem::size_of::<f32>(),
    }
}
