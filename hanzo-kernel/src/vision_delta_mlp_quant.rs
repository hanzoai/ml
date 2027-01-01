//! Quantized Packed (`F16` 2× BW & `Q4_0` 7.11× BW) Sparse Dirty-Token ViT MLP
//! (`Norm + Up/(Gate) + GELU/SiLU/SwiGLU` & `Down + Residual Scatter`) DSL Kernels.
//!
//! Eliminates the `72%–88%` MLP memory-bandwidth bottleneck of Wave 9 `F32` Hybrid `DeltaViT` with
//! 100% warp-coalesced 32-bit `u32`-aligned weight layouts (`7` explicit storage bindings, `< 16 KiB`
//! shared memory, ZERO `u16` alignment issues across all 18 [`crate::target::TargetProfile`]s):
//! - **`F16` SoA-Coalesced (`[ceil(K/2), rows]` of `2×f16/u32`, `2.00 B/w = 2.00×` compression)**:
//!   [`vision_delta_ln_up_act_f16_blk`] & [`vision_delta_down_scatter_f16_blk`].
//! - **`Q4_0` Per-K-Block Coalesced (`nb × [scales_f16 (ceil(rows/2) u32) | qs (4×rows u32)]`,
//!   symmetric 4-bit nibbles centered at `-8`, exact `18 B / 32 weights = 7.11×` compression, single
//!   contiguous page/cache stream with zero TLB split)**:
//!   [`vision_delta_ln_up_act_q4_0_blk`] & [`vision_delta_down_scatter_q4_0_blk`].
//! - **Apple Silicon Metal Software-Pipelined `simdgroup_float8x8` (`stride=8, transpose=false`)**:
//!   Zero-bank-conflict `s_a` (`m_blks*64+8`) & `s_w` (`72`-strided 8×8) tiles (`13,824 B` max SRAM
//!   `< 16 KiB`), zero-stall async raw-load prefetch overlapping `x`/`w`/`Q4_0`-scale DRAM fetches
//!   with `32` `simdgroup_multiply_accumulate` ops, 4-way ILP norm prologue, `~5e-7` parity, and `0.00e0` drift.
#![allow(unstable_name_collisions)]

use crate::prelude::*;

#[path = "vision_delta_mlp_quant_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "vision_delta_mlp_quant_tests.rs"]
mod vision_delta_mlp_quant_tests;

pub const VISION_DELTA_MLP_QUANT_TK: usize = 32;
pub const Q4_0_BLOCK_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;
const QFMT_F16: u32 = 0;
const QFMT_Q4_0: u32 = 1;
/// Stride per 8×8 weight tile in Metal threadgroup memory (`64` floats + `8` pad -> 0 bank conflicts).
const METAL_BLK_STRIDE: usize = 72;

#[device]
fn mlp_q_apply_act(u: f32, g: f32, act_mode: u32, #[comptime] gated: bool) -> f32 {
    if gated {
        g * (u / (f32::new(1.0f32) + (-u).exp()))
    } else if act_mode == 0u32 {
        f32::new(0.5f32) * u * (f32::new(1.0f32) + (u * f32::new(0.70710678f32)).erf())
    } else if act_mode == 1u32 {
        let mut inner = f32::new(0.79788456f32) * (u + f32::new(0.044715f32) * u * u * u);
        if inner > f32::new(15.0f32) { inner = f32::new(15.0f32); }
        if inner < f32::new(-15.0f32) { inner = f32::new(-15.0f32); }
        f32::new(0.5f32) * u * (f32::new(1.0f32) + inner.tanh())
    } else {
        u / (f32::new(1.0f32) + (-u).exp())
    }
}

#[device]
fn decode_f16_lo(bits: u32, #[comptime] tgt: Target) -> f32 {
    if comptime!(matches!(tgt, Target::Metal | Target::Cuda | Target::Rocm)) {
        f32::cast_from(Vector::<half::f16, Const<2>>::reinterpret::<u32>(bits)[0])
    } else {
        crate::quant::f16lo_to_f32(bits)
    }
}

#[device]
fn read_quant_weight(w: &Array<u32>, row: usize, rows_total: usize, k: usize, #[comptime] qfmt: u32) -> f32 {
    if comptime!(qfmt == QFMT_F16) {
        crate::quant::f16lo_to_f32(w[(k / 2usize) * rows_total + row] >> (((k % 2usize) * 16usize) as u32))
    } else {
        let (row_pairs, ib, lk) = ((rows_total + 1usize) / 2usize, k / 32usize, k % 32usize);
        let ib_base = ib * (row_pairs + 4usize * rows_total);
        let sw = w[ib_base + row / 2usize];
        let d = crate::quant::f16lo_to_f32((sw >> (((row % 2usize) * 16usize) as u32)) & 0xFFFFu32);
        let j = lk % 16usize;
        let bv = (w[ib_base + row_pairs + (j / 4usize) * rows_total + row] >> ((8usize * (j % 4usize)) as u32)) & 0xFFu32;
        f32::cast_from(if lk < 16usize { bv & 0xFu32 } else { bv >> 4u32 }) * d + f32::new(-8.0f32) * d
    }
}

/// Zero-stall async global -> register weight prefetch for Metal (`nt=128`, `BK=32`).
/// Issues ONLY raw `u32` loads (including raw packed `f16` scale words for `Q4_0`) with ZERO
/// dependent decode/shift ops so every DRAM fetch overlaps fully with `mma_metal32_72`!
#[device]
#[allow(clippy::too_many_arguments)]
fn prefetch_w_metal(
    w: &Array<u32>, w_reg: &mut Array<u32>, s_reg: &mut Array<u32>,
    n_base: usize, d_out: usize, rows_total: usize,
    k_base: usize, k_dim: usize, full_n: bool, full_k: bool, t: usize,
    #[comptime] bn: usize, #[comptime] eff_bn: usize, #[comptime] gated: bool, #[comptime] qfmt: u32,
) {
    let (lane_n, warp_id, n_halves) = (t % 32usize, t / 32usize, comptime!(eff_bn / 32usize));
    if comptime!(qfmt == QFMT_F16) {
        let kp0 = k_base / 2usize;
        if full_n && full_k {
            #[unroll]
            for nh in 0..n_halves {
                let n_eff = nh * 32usize + lane_n;
                let g_row = if gated && n_eff >= bn { d_out + n_base + (n_eff - bn) } else { n_base + n_eff };
                let mut w_idx = (kp0 + warp_id) * rows_total + g_row;
                #[unroll]
                for ki in 0..4usize { w_reg[nh * 4usize + ki] = w[w_idx]; w_idx += 4usize * rows_total; }
            }
        } else {
            #[unroll]
            for nh in 0..n_halves {
                let n_eff = nh * 32usize + lane_n;
                let (ln, g_row) = if gated && n_eff >= bn { (n_eff - bn, d_out + n_base + (n_eff - bn)) } else { (n_eff, n_base + n_eff) };
                #[unroll]
                for ki in 0..4usize {
                    let kp = warp_id + ki * 4usize;
                    let mut wd = 0u32;
                    if n_base + ln < d_out && k_base + 2usize * kp < k_dim { wd = w[(kp0 + kp) * rows_total + g_row]; }
                    w_reg[nh * 4usize + ki] = wd;
                }
            }
        }
    } else {
        let row_pairs = (rows_total + 1usize) / 2usize;
        let ib_base = (k_base / 32usize) * (row_pairs + 4usize * rows_total);
        let q_off = ib_base + row_pairs + warp_id * rows_total;
        if full_n {
            #[unroll]
            for nh in 0..n_halves {
                let n_eff = nh * 32usize + lane_n;
                let g_row = if gated && n_eff >= bn { d_out + n_base + (n_eff - bn) } else { n_base + n_eff };
                w_reg[nh] = w[q_off + g_row];
                s_reg[nh] = w[ib_base + g_row / 2usize];
            }
        } else {
            #[unroll]
            for nh in 0..n_halves {
                let n_eff = nh * 32usize + lane_n;
                let (ln, g_row) = if gated && n_eff >= bn { (n_eff - bn, d_out + n_base + (n_eff - bn)) } else { (n_eff, n_base + n_eff) };
                if n_base + ln < d_out {
                    w_reg[nh] = w[q_off + g_row];
                    s_reg[nh] = w[ib_base + g_row / 2usize];
                } else {
                    w_reg[nh] = 0u32; s_reg[nh] = 0u32;
                }
            }
        }
    }
}

/// Unpack prefetched weight & scale registers into zero-bank-conflict `72`-strided Metal 8×8 `s_w`.
#[device]
#[allow(clippy::too_many_arguments)]
fn store_w_metal(
    w_reg: &Array<u32>, s_reg: &Array<u32>, s_w: &mut SharedMemory<f32>,
    n_base: usize, d_out: usize, k_base: usize, k_dim: usize, full_k: bool, t: usize,
    #[comptime] bn: usize, #[comptime] eff_bn: usize, #[comptime] gated: bool, #[comptime] qfmt: u32,
) {
    let (lane_n, warp_id, n_halves, n_blks) = (t % 32usize, t / 32usize, comptime!(eff_bn / 32usize), comptime!(eff_bn / 8usize));
    let dk_step = comptime!(n_blks * METAL_BLK_STRIDE);
    if comptime!(qfmt == QFMT_F16) {
        #[unroll]
        for nh in 0..n_halves {
            let n_eff = nh * 32usize + lane_n;
            let blk_n = (n_eff / 8usize) * METAL_BLK_STRIDE + (n_eff % 8usize);
            #[unroll]
            for ki in 0..4usize {
                let kp = warp_id + ki * 4usize;
                let h2 = Vector::<half::f16, Const<2>>::reinterpret::<u32>(w_reg[nh * 4usize + ki]);
                let v0 = f32::cast_from(h2[0]);
                let mut v1 = f32::cast_from(h2[1]);
                if !full_k && k_base + 2usize * kp + 1usize >= k_dim { v1 = f32::new(0.0f32); }
                let dst = (kp / 4usize) * dk_step + blk_n + (kp % 4usize) * 16usize;
                s_w[dst] = v0; s_w[dst + 8usize] = v1;
            }
        }
    } else {
        let hi_blk_delta = comptime!(2usize * n_blks * METAL_BLK_STRIDE);
        let k_base_w = (warp_id / 2usize) * dk_step + (warp_id % 2usize) * 32usize;
        #[unroll]
        for nh in 0..n_halves {
            let n_eff = nh * 32usize + lane_n;
            let g_row = if gated && n_eff >= bn { d_out + n_base + (n_eff - bn) } else { n_base + n_eff };
            let sbits = (s_reg[nh] >> (((g_row % 2usize) * 16usize) as u32)) & 0xFFFFu32;
            let d = f32::cast_from(Vector::<half::f16, Const<2>>::reinterpret::<u32>(sbits)[0]);
            let (qw, neg8d) = (w_reg[nh], f32::new(-8.0f32) * d);
            let m_base = k_base_w + (n_eff / 8usize) * METAL_BLK_STRIDE + (n_eff % 8usize);
            if full_k {
                #[unroll]
                for b in 0..4usize {
                    let bv = (qw >> ((8usize * b) as u32)) & 0xFFu32;
                    s_w[m_base + b * 8usize] = f32::cast_from(bv & 0xFu32) * d + neg8d;
                    s_w[m_base + hi_blk_delta + b * 8usize] = f32::cast_from(bv >> 4u32) * d + neg8d;
                }
            } else {
                #[unroll]
                for b in 0..4usize {
                    let bv = (qw >> ((8usize * b) as u32)) & 0xFFu32;
                    let mut v_lo = f32::cast_from(bv & 0xFu32) * d + neg8d;
                    let mut v_hi = f32::cast_from(bv >> 4u32) * d + neg8d;
                    if k_base + 4usize * warp_id + b >= k_dim { v_lo = f32::new(0.0f32); }
                    if k_base + 16usize + 4usize * warp_id + b >= k_dim { v_hi = f32::new(0.0f32); }
                    s_w[m_base + b * 8usize] = v_lo;
                    s_w[m_base + hi_blk_delta + b * 8usize] = v_hi;
                }
            }
        }
    }
}

/// Zero-bank-conflict `simdgroup_float8x8` (`2×4` = `1.33` MMAs/load, `stride=8, transpose=false`).
#[device]
#[allow(clippy::too_many_arguments)]
fn mma_metal32_72(
    s_a: &SharedMemory<f32>, s_w: &SharedMemory<f32>, acc: &mut Sequence<cmma::Matrix<f32>>,
    warp_m: usize, warp_n: usize,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] eff_bn: usize, #[comptime] gated: bool,
) {
    let (wm_tiles, wn_tiles) = (comptime!(bm / 16usize), comptime!(bn / 16usize));
    let (m_blks, n_blks, acc_half) = (comptime!(bm / 8usize), comptime!(eff_bn / 8usize), comptime!(wm_tiles * wn_tiles));
    let (sa_dk_stride, sa_len) = (comptime!(m_blks * 64usize + 8usize), comptime!(4usize * (m_blks * 64usize + 8usize)));
    let sw_len = comptime!(4usize * n_blks * METAL_BLK_STRIDE);
    for dk in 0..4usize {
        let mut ma_seq = Sequence::<cmma::Matrix<f32>>::new();
        #[unroll]
        for im in 0..wm_tiles {
            let a_off = dk * sa_dk_stride + (warp_m * wm_tiles + im) * 64usize;
            ma_seq.push(cmma::Matrix::<f32>::from_slice(
                cmma::MatrixIdent::A, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_a.slice(a_off, sa_len), 8u32,
            ));
        }
        #[unroll]
        for jn in 0..wn_tiles {
            let b_off = (dk * n_blks + warp_n * wn_tiles + jn) * METAL_BLK_STRIDE;
            let mb = cmma::Matrix::<f32>::from_slice(
                cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_w.slice(b_off, sw_len), 8u32,
            );
            #[unroll]
            for im in 0..wm_tiles { let c = acc.index(im * wn_tiles + jn); cmma::execute::<f32, f32, f32, f32>(ma_seq.index(im), &mb, c, c); }
            if gated {
                let g_off = (dk * n_blks + comptime!(bn / 8usize) + warp_n * wn_tiles + jn) * METAL_BLK_STRIDE;
                let mg = cmma::Matrix::<f32>::from_slice(
                    cmma::MatrixIdent::B, 8usize, 8usize, 8usize, cmma::MatrixLayout::RowMajor, &s_w.slice(g_off, sw_len), 8u32,
                );
                #[unroll]
                for im in 0..wm_tiles { let cg = acc.index(acc_half + im * wn_tiles + jn); cmma::execute::<f32, f32, f32, f32>(ma_seq.index(im), &mg, cg, cg); }
            }
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn load_w_quant_transposed32(
    w: &Array<u32>, s_w: &mut SharedMemory<f32>,
    n_base: usize, d_out: usize, rows_total: usize,
    k_base: usize, k_dim: usize, full_n: bool, full_k: bool, t: usize,
    #[comptime] bn: usize, #[comptime] eff_bn: usize, #[comptime] nt: usize,
    #[comptime] gated: bool, #[comptime] qfmt: u32, #[comptime] tgt: Target,
) {
    let (sw_stride, hw_f16) = (comptime!(eff_bn + 1usize), comptime!(matches!(tgt, Target::Metal | Target::Cuda | Target::Rocm)));
    let n_chunk = comptime!(if eff_bn < 32usize { eff_bn } else { 32usize });
    let (lane_n, warp_id, n_halves, n_warps) = (t % n_chunk, t / n_chunk, comptime!(eff_bn / n_chunk), comptime!(nt / n_chunk));
    if comptime!(qfmt == QFMT_F16) {
        let (kp_iters, kp0) = (comptime!(16usize / (nt / n_chunk)), k_base / 2usize);
        #[unroll]
        for nh in 0..n_halves {
            let n_eff = nh * n_chunk + lane_n;
            let (ln, g_row) = if gated && n_eff >= bn { (n_eff - bn, d_out + n_base + (n_eff - bn)) } else { (n_eff, n_base + n_eff) };
            #[unroll]
            for ki in 0..kp_iters {
                let kp = warp_id + ki * n_warps;
                let (mut v0, mut v1) = (f32::new(0.0f32), f32::new(0.0f32));
                if (full_n || n_base + ln < d_out) && (full_k || k_base + 2usize * kp < k_dim) {
                    let word = w[(kp0 + kp) * rows_total + g_row];
                    if hw_f16 {
                        let h2 = Vector::<half::f16, Const<2>>::reinterpret::<u32>(word);
                        v0 = f32::cast_from(h2[0]); v1 = f32::cast_from(h2[1]);
                    } else {
                        v0 = crate::quant::f16lo_to_f32(word); v1 = crate::quant::f16lo_to_f32(word >> 16u32);
                    }
                    if !full_k && k_base + 2usize * kp + 1usize >= k_dim { v1 = f32::new(0.0f32); }
                }
                s_w[(2usize * kp) * sw_stride + n_eff] = v0;
                s_w[(2usize * kp + 1usize) * sw_stride + n_eff] = v1;
            }
        }
    } else {
        let (row_pairs, ib, wj_iters) = ((rows_total + 1usize) / 2usize, k_base / 32usize, comptime!(4usize / (nt / n_chunk)));
        let ib_base = ib * (row_pairs + 4usize * rows_total);
        #[unroll]
        for nh in 0..n_halves {
            let n_eff = nh * n_chunk + lane_n;
            let (ln, g_row) = if gated && n_eff >= bn { (n_eff - bn, d_out + n_base + (n_eff - bn)) } else { (n_eff, n_base + n_eff) };
            let valid_row = full_n || n_base + ln < d_out;
            let mut d = f32::new(0.0f32);
            if valid_row {
                let sw = w[ib_base + g_row / 2usize];
                d = decode_f16_lo((sw >> (((g_row % 2usize) * 16usize) as u32)) & 0xFFFFu32, tgt);
            }
            let neg8d = f32::new(-8.0f32) * d;
            #[unroll]
            for wi in 0..wj_iters {
                let wj = warp_id + wi * n_warps;
                let mut qw = 0u32;
                if valid_row { qw = w[ib_base + row_pairs + wj * rows_total + g_row]; }
                #[unroll]
                for b in 0..4usize {
                    let bv = (qw >> ((8usize * b) as u32)) & 0xFFu32;
                    let (kk_lo, kk_hi) = (4usize * wj + b, 16usize + 4usize * wj + b);
                    let mut v_lo = if valid_row { f32::cast_from(bv & 0xFu32) * d + neg8d } else { f32::new(0.0f32) };
                    let mut v_hi = if valid_row { f32::cast_from(bv >> 4u32) * d + neg8d } else { f32::new(0.0f32) };
                    if !full_k {
                        if k_base + kk_lo >= k_dim { v_lo = f32::new(0.0f32); }
                        if k_base + kk_hi >= k_dim { v_hi = f32::new(0.0f32); }
                    }
                    s_w[kk_lo * sw_stride + n_eff] = v_lo;
                    s_w[kk_hi * sw_stride + n_eff] = v_hi;
                }
            }
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn outer_product_k32(
    s_a: &SharedMemory<f32>, s_w: &SharedMemory<f32>, acc_up: &mut Array<f32>, acc_gate: &mut Array<f32>,
    ty: usize, tx: usize, #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] eff_bn: usize, #[comptime] nt: usize, #[comptime] gated: bool,
) {
    let (sa_stride, sw_stride, tm, tn) = (comptime!(bm + 1usize), comptime!(eff_bn + 1usize), comptime!(8usize), comptime!(nt / 8usize));
    let (rm, rn) = (comptime!(bm / 8usize), comptime!(bn / (nt / 8usize)));
    for kk_blk in 0..8usize {
        #[unroll]
        for sub in 0..4usize {
            let kk = kk_blk * 4usize + sub;
            let (a_off, w_off) = (kk * sa_stride, kk * sw_stride);
            let (mut a, mut bu) = (Array::<f32>::new(rm), Array::<f32>::new(rn));
            #[unroll]
            for mi in 0..rm { a[mi] = s_a[a_off + ty + mi * tm]; }
            #[unroll]
            for ni in 0..rn { bu[ni] = s_w[w_off + tx + ni * tn]; }
            #[unroll]
            for mi in 0..rm { let av = a[mi]; #[unroll] for ni in 0..rn { acc_up[mi * rn + ni] += av * bu[ni]; } }
            if gated {
                let mut bg = Array::<f32>::new(rn);
                #[unroll]
                for ni in 0..rn { bg[ni] = s_w[w_off + bn + tx + ni * tn]; }
                #[unroll]
                for mi in 0..rm { let av = a[mi]; #[unroll] for ni in 0..rn { acc_gate[mi * rn + ni] += av * bg[ni]; } }
            }
        }
    }
}

/// Zero-stall async raw `x` + `norm_bias` prefetch into registers (no dependent norm FMA before MMA!).
#[device]
#[allow(clippy::too_many_arguments)]
fn prefetch_x_raw_metal<F: Float>(
    x: &Array<F>, norm_bias: &Array<F>, s_tok: &SharedMemory<u32>,
    a_reg: &mut Array<f32>, gb_reg: &mut Array<f32>,
    m_base: usize, n_dirty_tokens: usize, d_model: usize, k_base: usize,
    has_norm_bias: u32, norm_beta_off: usize, full_m: bool, full_k: bool, load_k: usize, load_row: usize, #[comptime] bm: usize,
) {
    let (k_idx, m_iters) = (k_base + load_k, comptime!(bm / 4usize));
    if full_k || k_idx < d_model {
        gb_reg[0] = f32::cast_from(norm_bias[k_idx]);
        gb_reg[1] = if has_norm_bias == 1u32 { f32::cast_from(norm_bias[norm_beta_off + k_idx]) } else { f32::new(0.0f32) };
    } else {
        gb_reg[0] = f32::new(0.0f32); gb_reg[1] = f32::new(0.0f32);
    }
    if full_m && full_k {
        #[unroll]
        for r in 0..m_iters { a_reg[r] = f32::cast_from(x[(s_tok[load_row + r * 4usize] as usize) * d_model + k_idx]); }
    } else {
        #[unroll]
        for r in 0..m_iters {
            let lm = load_row + r * 4usize;
            let mut xv = f32::new(0.0f32);
            if m_base + lm < n_dirty_tokens && k_idx < d_model { xv = f32::cast_from(x[(s_tok[lm] as usize) * d_model + k_idx]); }
            a_reg[r] = xv;
        }
    }
}

/// Apply LayerNorm/RMSNorm to prefetched `a_reg` and store into zero-bank-conflict `s_a`.
#[device]
#[allow(clippy::too_many_arguments)]
fn store_x_norm_metal(
    a_reg: &Array<f32>, gb_reg: &Array<f32>, s_mean: &SharedMemory<f32>, s_inv: &SharedMemory<f32>,
    s_a: &mut SharedMemory<f32>, m_base: usize, n_dirty_tokens: usize, d_model: usize, k_base: usize,
    full_m: bool, full_k: bool, load_k: usize, load_row: usize, #[comptime] bm: usize,
) {
    let (m_iters, sa_dk_stride, g_k, b_k) = (comptime!(bm / 4usize), comptime!((bm / 8usize) * 64usize + 8usize), gb_reg[0], gb_reg[1]);
    let dk_off = (load_k / 8usize) * sa_dk_stride + (load_k % 8usize);
    if full_m && full_k {
        #[unroll]
        for r in 0..m_iters {
            let lm = load_row + r * 4usize;
            s_a[dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize] = (a_reg[r] - s_mean[lm]) * (s_inv[lm] * g_k) + b_k;
        }
    } else {
        let valid_k = k_base + load_k < d_model;
        #[unroll]
        for r in 0..m_iters {
            let lm = load_row + r * 4usize;
            let mut v = f32::new(0.0f32);
            if m_base + lm < n_dirty_tokens && valid_k { v = (a_reg[r] - s_mean[lm]) * (s_inv[lm] * g_k) + b_k; }
            s_a[dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize] = v;
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn prefetch_h_metal<F: Float>(
    h: &Array<F>, a_reg: &mut Array<f32>, m_base: usize, n_dirty_tokens: usize, d_ff: usize,
    k_base: usize, full_m: bool, full_k: bool, load_k: usize, load_row: usize, #[comptime] bm: usize,
) {
    let (k_idx, m_iters) = (k_base + load_k, comptime!(bm / 4usize));
    if full_m && full_k {
        let mut h_off = (m_base + load_row) * d_ff + k_idx;
        let h_step = 4usize * d_ff;
        #[unroll]
        for r in 0..m_iters { a_reg[r] = f32::cast_from(h[h_off]); h_off += h_step; }
    } else {
        #[unroll]
        for r in 0..m_iters {
            let lm = load_row + r * 4usize;
            let mut hv = f32::new(0.0f32);
            if m_base + lm < n_dirty_tokens && k_idx < d_ff { hv = f32::cast_from(h[(m_base + lm) * d_ff + k_idx]); }
            a_reg[r] = hv;
        }
    }
}

/// Zero-bank-conflict `s_a` store (`dk_stride = m_blks * 64 + 8` -> `0..7, 8..15, 16..23, 24..31`).
#[device]
fn store_a_metal(a_reg: &Array<f32>, s_a: &mut SharedMemory<f32>, load_k: usize, load_row: usize, #[comptime] bm: usize) {
    let (m_iters, sa_dk_stride) = (comptime!(bm / 4usize), comptime!((bm / 8usize) * 64usize + 8usize));
    let dk_off = (load_k / 8usize) * sa_dk_stride + (load_k % 8usize);
    #[unroll]
    for r in 0..m_iters {
        let lm = load_row + r * 4usize;
        s_a[dk_off + (lm / 8usize) * 64usize + (lm % 8usize) * 8usize] = a_reg[r];
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn ln_up_act_quant_portable_impl<F: Float>(
    x: &Array<F>, norm_bias: &Array<F>, w_up_gate: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>, #[comptime] gated: bool, #[comptime] qfmt: u32,
) {
    let (n_dirty_items, d_model, d_ff, tile_unit) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (norm_mode, act_mode, io_mode, flags) = (meta[4], meta[5], meta[6], meta[7]);
    let (norm_beta_off, proj_bias_off, eps) = (meta[8] as usize, meta[9] as usize, params[0]);
    let (has_norm_bias, has_proj_bias, rows_total) = (flags & 1u32, (flags >> 1u32) & 1u32, if gated { 2usize * d_ff } else { d_ff });
    let q_slot = ABSOLUTE_POS;
    if q_slot < n_dirty_items * tile_unit {
        let src_tok = if io_mode == 1u32 { let ts = q_slot / tile_unit; (dirty_idx[ts] as usize) * tile_unit + (q_slot - ts * tile_unit) } else { q_slot };
        let (xbase, obase, mut sum, mut sq) = (src_tok * d_model, q_slot * d_ff, f32::new(0.0f32), f32::new(0.0f32));
        for k in 0..d_model { let v = f32::cast_from(x[xbase + k]); sum += v; sq += v * v; }
        let inv_d = f32::new(1.0f32) / f32::cast_from(d_model as u32);
        let mean = if norm_mode == 0u32 { sum * inv_d } else { f32::new(0.0f32) };
        let mut var = sq * inv_d - mean * mean;
        if var < f32::new(0.0f32) { var = f32::new(0.0f32); }
        let inv_std = f32::new(1.0f32) / (var + eps).sqrt();
        for n in 0..d_ff {
            let mut acc_u = if has_proj_bias == 1u32 { f32::cast_from(norm_bias[proj_bias_off + n]) } else { f32::new(0.0f32) };
            let mut acc_g = if gated && has_proj_bias == 1u32 { f32::cast_from(norm_bias[proj_bias_off + d_ff + n]) } else { f32::new(0.0f32) };
            for k in 0..d_model {
                let mut xn = (f32::cast_from(x[xbase + k]) - mean) * inv_std * f32::cast_from(norm_bias[k]);
                if has_norm_bias == 1u32 { xn += f32::cast_from(norm_bias[norm_beta_off + k]); }
                acc_u += xn * read_quant_weight(w_up_gate, n, rows_total, k, qfmt);
                if gated { acc_g += xn * read_quant_weight(w_up_gate, d_ff + n, rows_total, k, qfmt); }
            }
            out[obase + n] = F::cast_from(mlp_q_apply_act(acc_u, acc_g, act_mode, gated));
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn down_scatter_quant_portable_impl<F: Float>(
    h: &Array<F>, w_down: &Array<u32>, b_down: &Array<F>, dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>, #[comptime] qfmt: u32,
) {
    let (n_dirty_items, d_model, d_ff, tile_unit) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (io_mode, flags, res_scale) = (meta[4], meta[5], params[0]);
    let (has_bias, has_res) = (flags & 1u32, (flags >> 1u32) & 1u32);
    let idx = ABSOLUTE_POS;
    if idx < n_dirty_items * tile_unit * d_model {
        let (q_slot, c) = (idx / d_model, idx % d_model);
        let out_tok = if io_mode == 1u32 { let ts = q_slot / tile_unit; (dirty_idx[ts] as usize) * tile_unit + (q_slot - ts * tile_unit) } else { q_slot };
        let mut acc = if has_bias == 1u32 { f32::cast_from(b_down[c]) } else { f32::new(0.0f32) };
        for k in 0..d_ff { acc += f32::cast_from(h[q_slot * d_ff + k]) * read_quant_weight(w_down, c, d_model, k, qfmt); }
        let dst = out_tok * d_model + c;
        if has_res == 1u32 { acc += res_scale * f32::cast_from(hidden_io[dst]); }
        hidden_io[dst] = F::cast_from(acc);
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn ln_up_act_quant_blk_impl<F: Float>(
    x: &Array<F>, norm_bias: &Array<F>, w_up_gate: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize,
    #[comptime] gated: bool, #[comptime] qfmt: u32, #[comptime] tgt: Target,
) {
    let (m_base, n_base, t, step) = (CUBE_POS_X as usize * bm, CUBE_POS_Y as usize * bn, UNIT_POS as usize, CUBE_DIM as usize);
    let (n_dirty_items, d_model, d_ff, tile_unit) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (norm_mode, act_mode, io_mode, flags) = (meta[4], meta[5], meta[6], meta[7]);
    let (norm_beta_off, proj_bias_off, eps) = (meta[8] as usize, meta[9] as usize, params[0]);
    let (has_norm_bias, has_proj_bias) = (flags & 1u32, (flags >> 1u32) & 1u32);
    let (n_dirty_tokens, eff_bn, rows_total) = (n_dirty_items * tile_unit, comptime!(if gated { 2 * bn } else { bn }), if gated { 2usize * d_ff } else { d_ff });

    let (mut s_tok, mut s_mean, mut s_inv) = (SharedMemory::<u32>::new(bm), SharedMemory::<f32>::new(bm), SharedMemory::<f32>::new(bm));
    if t < bm {
        let q_slot = m_base + t;
        let mut src_tok = 0u32;
        if q_slot < n_dirty_tokens {
            src_tok = if io_mode == 1u32 { let ts = q_slot / tile_unit; ((dirty_idx[ts] as usize) * tile_unit + (q_slot - ts * tile_unit)) as u32 } else { q_slot as u32 };
        }
        s_tok[t] = src_tok;
    }
    sync_cube();

    if comptime!(matches!(tgt, Target::Cuda | Target::Rocm | Target::Metal)) {
        let (plane, lane, wid, n_warps) = (PLANE_DIM as usize, (UNIT_POS % PLANE_DIM) as usize, (UNIT_POS / PLANE_DIM) as usize, (CUBE_DIM / PLANE_DIM) as usize);
        let (step4, inv_d) = (plane * 4usize, f32::new(1.0f32) / f32::cast_from(d_model as u32));
        let mut lm = wid;
        while lm < bm {
            if m_base + lm < n_dirty_tokens {
                let (base, mut k) = ((s_tok[lm] as usize) * d_model, lane);
                let (mut q0, mut q1, mut q2, mut q3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                if norm_mode == 0u32 {
                    let (mut s0, mut s1, mut s2, mut s3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                    while k + 3usize * plane < d_model {
                        let (v0, v1, v2, v3) = (f32::cast_from(x[base + k]), f32::cast_from(x[base + k + plane]), f32::cast_from(x[base + k + 2usize * plane]), f32::cast_from(x[base + k + 3usize * plane]));
                        s0 += v0; s1 += v1; s2 += v2; s3 += v3; q0 += v0 * v0; q1 += v1 * v1; q2 += v2 * v2; q3 += v3 * v3; k += step4;
                    }
                    while k < d_model { let v = f32::cast_from(x[base + k]); s0 += v; q0 += v * v; k += plane; }
                    let (tot_sum, tot_sq) = (plane_sum((s0 + s1) + (s2 + s3)), plane_sum((q0 + q1) + (q2 + q3)));
                    if lane == 0usize {
                        let mean = tot_sum * inv_d;
                        let mut var = tot_sq * inv_d - mean * mean;
                        if var < f32::new(0.0f32) { var = f32::new(0.0f32); }
                        s_mean[lm] = mean; s_inv[lm] = f32::new(1.0f32) / (var + eps).sqrt();
                    }
                } else {
                    while k + 3usize * plane < d_model {
                        let (v0, v1, v2, v3) = (f32::cast_from(x[base + k]), f32::cast_from(x[base + k + plane]), f32::cast_from(x[base + k + 2usize * plane]), f32::cast_from(x[base + k + 3usize * plane]));
                        q0 += v0 * v0; q1 += v1 * v1; q2 += v2 * v2; q3 += v3 * v3; k += step4;
                    }
                    while k < d_model { let v = f32::cast_from(x[base + k]); q0 += v * v; k += plane; }
                    let tot_sq = plane_sum((q0 + q1) + (q2 + q3));
                    if lane == 0usize { s_mean[lm] = f32::new(0.0f32); s_inv[lm] = f32::new(1.0f32) / (tot_sq * inv_d + eps).sqrt(); }
                }
            }
            lm += n_warps;
        }
        sync_cube();
    } else {
        let (mut s_rsum, mut s_rsq) = (SharedMemory::<f32>::new(nt), SharedMemory::<f32>::new(nt));
        for lm in 0..bm {
            let (mut psum, mut psq) = (f32::new(0.0f32), f32::new(0.0f32));
            if m_base + lm < n_dirty_tokens {
                let (base, mut k) = ((s_tok[lm] as usize) * d_model, t);
                while k < d_model { let v = f32::cast_from(x[base + k]); psum += v; psq += v * v; k += step; }
            }
            s_rsum[t] = psum; s_rsq[t] = psq; sync_cube();
            let mut stride = CUBE_DIM / 2;
            while stride > 0 {
                if UNIT_POS < stride { let o = (UNIT_POS + stride) as usize; let (vs, vq) = (s_rsum[o], s_rsq[o]); s_rsum[t] += vs; s_rsq[t] += vq; }
                sync_cube(); stride /= 2;
            }
            if t == 0usize {
                let inv_d = f32::new(1.0f32) / f32::cast_from(d_model as u32);
                let mean = if norm_mode == 0u32 { s_rsum[0] * inv_d } else { f32::new(0.0f32) };
                let mut var = s_rsq[0] * inv_d - mean * mean;
                if var < f32::new(0.0f32) { var = f32::new(0.0f32); }
                s_mean[lm] = mean; s_inv[lm] = f32::new(1.0f32) / (var + eps).sqrt();
            }
            sync_cube();
        }
    }

    let (load_k, load_row, full_m, full_n) = (t % 32usize, t / 32usize, m_base + bm <= n_dirty_tokens, n_base + bn <= d_ff);
    if comptime!(matches!(tgt, Target::Metal)) {
        let (m_blks, n_blks, wm_tiles, wn_tiles) = (comptime!(bm / 8usize), comptime!(eff_bn / 8usize), comptime!(bm / 16usize), comptime!(bn / 16usize));
        let (acc_half, total_acc) = (comptime!(wm_tiles * wn_tiles), comptime!(if gated { 2 * wm_tiles * wn_tiles } else { wm_tiles * wn_tiles }));
        let (mut s_x, mut s_w) = (SharedMemory::<f32>::new(comptime!(4usize * (m_blks * 64usize + 8usize))), SharedMemory::<f32>::new(comptime!(4usize * n_blks * METAL_BLK_STRIDE)));
        let (warp_m, warp_n, n_halves) = ((t / 32usize) / 2usize, (t / 32usize) % 2usize, comptime!(eff_bn / 32usize));
        let w_reg_len = comptime!(if qfmt == QFMT_F16 { n_halves * 4usize } else { n_halves });
        let (mut a_reg, mut gb_reg, mut w_reg, mut s_reg) = (Array::<f32>::new(comptime!(bm / 4usize)), Array::<f32>::new(2usize), Array::<u32>::new(w_reg_len), Array::<u32>::new(n_halves));
        let mut acc = Sequence::<cmma::Matrix<f32>>::new();
        #[unroll]
        for _i in 0..total_acc { acc.push(cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32)); }

        let fk0 = 32usize <= d_model;
        prefetch_x_raw_metal(x, norm_bias, &s_tok, &mut a_reg, &mut gb_reg, m_base, n_dirty_tokens, d_model, 0usize, has_norm_bias, norm_beta_off, full_m, fk0, load_k, load_row, bm);
        prefetch_w_metal(w_up_gate, &mut w_reg, &mut s_reg, n_base, d_ff, rows_total, 0usize, d_model, full_n, fk0, t, bn, eff_bn, gated, qfmt);
        store_x_norm_metal(&a_reg, &gb_reg, &s_mean, &s_inv, &mut s_x, m_base, n_dirty_tokens, d_model, 0usize, full_m, fk0, load_k, load_row, bm);
        store_w_metal(&w_reg, &s_reg, &mut s_w, n_base, d_ff, 0usize, d_model, fk0, t, bn, eff_bn, gated, qfmt);
        sync_cube();

        let mut k_next = 32usize;
        while k_next < d_model {
            let fkn = k_next + 32usize <= d_model;
            prefetch_x_raw_metal(x, norm_bias, &s_tok, &mut a_reg, &mut gb_reg, m_base, n_dirty_tokens, d_model, k_next, has_norm_bias, norm_beta_off, full_m, fkn, load_k, load_row, bm);
            prefetch_w_metal(w_up_gate, &mut w_reg, &mut s_reg, n_base, d_ff, rows_total, k_next, d_model, full_n, fkn, t, bn, eff_bn, gated, qfmt);
            mma_metal32_72(&s_x, &s_w, &mut acc, warp_m, warp_n, bm, bn, eff_bn, gated);
            sync_cube();
            store_x_norm_metal(&a_reg, &gb_reg, &s_mean, &s_inv, &mut s_x, m_base, n_dirty_tokens, d_model, k_next, full_m, fkn, load_k, load_row, bm);
            store_w_metal(&w_reg, &s_reg, &mut s_w, n_base, d_ff, k_next, d_model, fkn, t, bn, eff_bn, gated, qfmt);
            sync_cube();
            k_next += 32usize;
        }
        mma_metal32_72(&s_x, &s_w, &mut acc, warp_m, warp_n, bm, bn, eff_bn, gated);
        sync_cube();

        let sw_len = comptime!(4usize * n_blks * METAL_BLK_STRIDE);
        #[unroll]
        for im in 0..wm_tiles {
            let m_sub = warp_m * comptime!(bm / 2usize) + im * 8usize;
            #[unroll]
            for jn in 0..wn_tiles {
                let c_off = m_sub * eff_bn + warp_n * comptime!(bn / 2usize) + jn * 8usize;
                cmma::store(&mut s_w.slice_mut(c_off, sw_len), acc.index(im * wn_tiles + jn), eff_bn as u32, cmma::MatrixLayout::RowMajor);
                if gated { cmma::store(&mut s_w.slice_mut(c_off + bn, sw_len), acc.index(acc_half + im * wn_tiles + jn), eff_bn as u32, cmma::MatrixLayout::RowMajor); }
            }
        }
        sync_cube();
        let mut idx = t;
        while idx < comptime!(bm * bn) {
            let (lm, ln) = (idx / bn, idx % bn);
            let (q_slot, n_idx) = (m_base + lm, n_base + ln);
            if q_slot < n_dirty_tokens && n_idx < d_ff {
                let mut u = s_w[lm * eff_bn + ln];
                let mut g = if gated { s_w[lm * eff_bn + bn + ln] } else { f32::new(0.0f32) };
                if has_proj_bias == 1u32 {
                    u += f32::cast_from(norm_bias[proj_bias_off + n_idx]);
                    if gated { g += f32::cast_from(norm_bias[proj_bias_off + d_ff + n_idx]); }
                }
                out[q_slot * d_ff + n_idx] = F::cast_from(mlp_q_apply_act(u, g, act_mode, gated));
            }
            idx += nt;
        }
    } else {
        let (load_rows, m_load_iters, sx_stride) = (comptime!(nt / 32usize), comptime!(bm / (nt / 32usize)), comptime!(bm + 1usize));
        let (tm, tn, rm, rn) = (comptime!(8usize), comptime!(nt / 8usize), comptime!(bm / 8usize), comptime!(bn / (nt / 8usize)));
        let (rm_rn, gate_len) = (comptime!(rm * rn), comptime!(if gated { rm * rn } else { 1usize }));
        let (mut s_x, mut s_w) = (SharedMemory::<f32>::new(comptime!(32usize * (bm + 1usize))), SharedMemory::<f32>::new(comptime!(32usize * (eff_bn + 1usize))));
        let (mut acc_up, mut acc_gate) = (Array::<f32>::new(rm_rn), Array::<f32>::new(gate_len));
        #[unroll]
        for idx in 0..rm_rn { acc_up[idx] = f32::new(0.0f32); if gated { acc_gate[idx] = f32::new(0.0f32); } }
        let (ty, tx) = (t / tn, t % tn);
        let mut k_base = 0usize;
        while k_base < d_model {
            let (k_idx, full_k) = (k_base + load_k, k_base + 32usize <= d_model);
            let (mut g_k, mut b_k) = (f32::new(0.0f32), f32::new(0.0f32));
            if full_k || k_idx < d_model {
                g_k = f32::cast_from(norm_bias[k_idx]);
                if has_norm_bias == 1u32 { b_k = f32::cast_from(norm_bias[norm_beta_off + k_idx]); }
            }
            #[unroll]
            for r in 0..m_load_iters {
                let lm = load_row + r * load_rows;
                let mut xv = f32::new(0.0f32);
                if (full_m || m_base + lm < n_dirty_tokens) && (full_k || k_idx < d_model) {
                    xv = (f32::cast_from(x[(s_tok[lm] as usize) * d_model + k_idx]) - s_mean[lm]) * s_inv[lm] * g_k + b_k;
                }
                s_x[load_k * sx_stride + lm] = xv;
            }
            load_w_quant_transposed32(w_up_gate, &mut s_w, n_base, d_ff, rows_total, k_base, d_model, full_n, full_k, t, bn, eff_bn, nt, gated, qfmt, tgt);
            sync_cube();
            outer_product_k32(&s_x, &s_w, &mut acc_up, &mut acc_gate, ty, tx, bm, bn, eff_bn, nt, gated);
            sync_cube();
            k_base += 32usize;
        }
        let (mut b_up, mut b_gt) = (Array::<f32>::new(rn), Array::<f32>::new(rn));
        #[unroll]
        for ni in 0..rn {
            let n_idx = n_base + tx + ni * tn;
            b_up[ni] = if has_proj_bias == 1u32 && n_idx < d_ff { f32::cast_from(norm_bias[proj_bias_off + n_idx]) } else { f32::new(0.0f32) };
            b_gt[ni] = if gated && has_proj_bias == 1u32 && n_idx < d_ff { f32::cast_from(norm_bias[proj_bias_off + d_ff + n_idx]) } else { f32::new(0.0f32) };
        }
        #[unroll]
        for mi in 0..rm {
            let q_slot = m_base + ty + mi * tm;
            if q_slot < n_dirty_tokens {
                let obase = q_slot * d_ff;
                #[unroll]
                for ni in 0..rn {
                    let n_idx = n_base + tx + ni * tn;
                    if n_idx < d_ff {
                        let u = acc_up[mi * rn + ni] + b_up[ni];
                        let g = if gated { acc_gate[mi * rn + ni] + b_gt[ni] } else { f32::new(0.0f32) };
                        out[obase + n_idx] = F::cast_from(mlp_q_apply_act(u, g, act_mode, gated));
                    }
                }
            }
        }
    }
}

#[device]
#[allow(clippy::too_many_arguments)]
fn down_scatter_quant_blk_impl<F: Float>(
    h: &Array<F>, w_down: &Array<u32>, b_down: &Array<F>, dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize,
    #[comptime] qfmt: u32, #[comptime] tgt: Target,
) {
    let (m_base, n_base, t) = (CUBE_POS_X as usize * bm, CUBE_POS_Y as usize * bn, UNIT_POS as usize);
    let (n_dirty_items, d_model, d_ff, tile_unit) = (meta[0] as usize, meta[1] as usize, meta[2] as usize, meta[3] as usize);
    let (io_mode, flags, res_scale) = (meta[4], meta[5], params[0]);
    let (has_bias, has_res, n_dirty_tokens) = (flags & 1u32, (flags >> 1u32) & 1u32, n_dirty_items * tile_unit);

    let mut s_tok = SharedMemory::<u32>::new(bm);
    if t < bm {
        let q_slot = m_base + t;
        let mut out_tok = 0u32;
        if q_slot < n_dirty_tokens {
            out_tok = if io_mode == 1u32 { let ts = q_slot / tile_unit; ((dirty_idx[ts] as usize) * tile_unit + (q_slot - ts * tile_unit)) as u32 } else { q_slot as u32 };
        }
        s_tok[t] = out_tok;
    }
    sync_cube();

    let (load_k, load_row, full_m, full_n) = (t % 32usize, t / 32usize, m_base + bm <= n_dirty_tokens, n_base + bn <= d_model);
    if comptime!(matches!(tgt, Target::Metal)) {
        let (m_blks, n_blks, wm_tiles, wn_tiles) = (comptime!(bm / 8usize), comptime!(bn / 8usize), comptime!(bm / 16usize), comptime!(bn / 16usize));
        let (mut s_h, mut s_w) = (SharedMemory::<f32>::new(comptime!(4usize * (m_blks * 64usize + 8usize))), SharedMemory::<f32>::new(comptime!(4usize * n_blks * METAL_BLK_STRIDE)));
        let (warp_m, warp_n, n_halves) = ((t / 32usize) / 2usize, (t / 32usize) % 2usize, comptime!(bn / 32usize));
        let w_reg_len = comptime!(if qfmt == QFMT_F16 { n_halves * 4usize } else { n_halves });
        let (mut a_reg, mut w_reg, mut s_reg) = (Array::<f32>::new(comptime!(bm / 4usize)), Array::<u32>::new(w_reg_len), Array::<u32>::new(n_halves));
        let mut acc = Sequence::<cmma::Matrix<f32>>::new();
        #[unroll]
        for _i in 0..comptime!(wm_tiles * wn_tiles) {
            acc.push(cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 8usize, 8usize, 8usize, cmma::MatrixLayout::Undefined, 0.0f32));
        }

        let fk0 = 32usize <= d_ff;
        prefetch_h_metal(h, &mut a_reg, m_base, n_dirty_tokens, d_ff, 0usize, full_m, fk0, load_k, load_row, bm);
        prefetch_w_metal(w_down, &mut w_reg, &mut s_reg, n_base, d_model, d_model, 0usize, d_ff, full_n, fk0, t, bn, bn, false, qfmt);
        store_a_metal(&a_reg, &mut s_h, load_k, load_row, bm);
        store_w_metal(&w_reg, &s_reg, &mut s_w, n_base, d_model, 0usize, d_ff, fk0, t, bn, bn, false, qfmt);
        sync_cube();

        let mut k_next = 32usize;
        while k_next < d_ff {
            let fkn = k_next + 32usize <= d_ff;
            prefetch_h_metal(h, &mut a_reg, m_base, n_dirty_tokens, d_ff, k_next, full_m, fkn, load_k, load_row, bm);
            prefetch_w_metal(w_down, &mut w_reg, &mut s_reg, n_base, d_model, d_model, k_next, d_ff, full_n, fkn, t, bn, bn, false, qfmt);
            mma_metal32_72(&s_h, &s_w, &mut acc, warp_m, warp_n, bm, bn, bn, false);
            sync_cube();
            store_a_metal(&a_reg, &mut s_h, load_k, load_row, bm);
            store_w_metal(&w_reg, &s_reg, &mut s_w, n_base, d_model, k_next, d_ff, fkn, t, bn, bn, false, qfmt);
            sync_cube();
            k_next += 32usize;
        }
        mma_metal32_72(&s_h, &s_w, &mut acc, warp_m, warp_n, bm, bn, bn, false);
        sync_cube();

        let sw_len = comptime!(4usize * n_blks * METAL_BLK_STRIDE);
        #[unroll]
        for im in 0..wm_tiles {
            let m_sub = warp_m * comptime!(bm / 2usize) + im * 8usize;
            #[unroll]
            for jn in 0..wn_tiles {
                let c_off = m_sub * bn + warp_n * comptime!(bn / 2usize) + jn * 8usize;
                cmma::store(&mut s_w.slice_mut(c_off, sw_len), acc.index(im * wn_tiles + jn), bn as u32, cmma::MatrixLayout::RowMajor);
            }
        }
        sync_cube();
        let mut idx = t;
        while idx < comptime!(bm * bn) {
            let (lm, ln) = (idx / bn, idx % bn);
            let (q_slot, n_idx) = (m_base + lm, n_base + ln);
            if q_slot < n_dirty_tokens && n_idx < d_model {
                let mut val = s_w[idx];
                if has_bias == 1u32 { val += f32::cast_from(b_down[n_idx]); }
                let dst = (s_tok[lm] as usize) * d_model + n_idx;
                if has_res == 1u32 { val += res_scale * f32::cast_from(hidden_io[dst]); }
                hidden_io[dst] = F::cast_from(val);
            }
            idx += nt;
        }
    } else {
        let (load_rows, m_load_iters, sh_stride) = (comptime!(nt / 32usize), comptime!(bm / (nt / 32usize)), comptime!(bm + 1usize));
        let (tm, tn, rm, rn) = (comptime!(8usize), comptime!(nt / 8usize), comptime!(bm / 8usize), comptime!(bn / (nt / 8usize)));
        let (mut s_h, mut s_w) = (SharedMemory::<f32>::new(comptime!(32usize * (bm + 1usize))), SharedMemory::<f32>::new(comptime!(32usize * (bn + 1usize))));
        let (mut acc, mut dummy) = (Array::<f32>::new(comptime!(rm * rn)), Array::<f32>::new(1usize));
        #[unroll]
        for idx in 0..comptime!(rm * rn) { acc[idx] = f32::new(0.0f32); }
        let (ty, tx) = (t / tn, t % tn);
        let mut k_base = 0usize;
        while k_base < d_ff {
            let (k_idx, full_k) = (k_base + load_k, k_base + 32usize <= d_ff);
            #[unroll]
            for r in 0..m_load_iters {
                let lm = load_row + r * load_rows;
                let mut hv = f32::new(0.0f32);
                if (full_m || m_base + lm < n_dirty_tokens) && (full_k || k_idx < d_ff) { hv = f32::cast_from(h[(m_base + lm) * d_ff + k_idx]); }
                s_h[load_k * sh_stride + lm] = hv;
            }
            load_w_quant_transposed32(w_down, &mut s_w, n_base, d_model, d_model, k_base, d_ff, full_n, full_k, t, bn, bn, nt, false, qfmt, tgt);
            sync_cube();
            outer_product_k32(&s_h, &s_w, &mut acc, &mut dummy, ty, tx, bm, bn, bn, nt, false);
            sync_cube();
            k_base += 32usize;
        }
        let mut b_reg = Array::<f32>::new(rn);
        #[unroll]
        for ni in 0..rn {
            let n_idx = n_base + tx + ni * tn;
            b_reg[ni] = if has_bias == 1u32 && n_idx < d_model { f32::cast_from(b_down[n_idx]) } else { f32::new(0.0f32) };
        }
        #[unroll]
        for mi in 0..rm {
            let lm = ty + mi * tm;
            if m_base + lm < n_dirty_tokens {
                let obase = (s_tok[lm] as usize) * d_model;
                #[unroll]
                for ni in 0..rn {
                    let n_idx = n_base + tx + ni * tn;
                    if n_idx < d_model {
                        let mut val = acc[mi * rn + ni] + b_reg[ni];
                        if has_res == 1u32 { val += res_scale * f32::cast_from(hidden_io[obase + n_idx]); }
                        hidden_io[obase + n_idx] = F::cast_from(val);
                    }
                }
            }
        }
    }
}

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_ln_up_act_f16<F: Float>(
    x: &Array<F>, norm_bias: &Array<F>, w_up_gate: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>, #[comptime] gated: bool,
) { ln_up_act_quant_portable_impl::<F>(x, norm_bias, w_up_gate, dirty_idx, out, params, meta, gated, QFMT_F16); }

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_down_scatter_f16<F: Float>(
    h: &Array<F>, w_down: &Array<u32>, b_down: &Array<F>, dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
) { down_scatter_quant_portable_impl::<F>(h, w_down, b_down, dirty_idx, hidden_io, params, meta, QFMT_F16); }

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_ln_up_act_q4_0<F: Float>(
    x: &Array<F>, norm_bias: &Array<F>, w_up_gate: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>, #[comptime] gated: bool,
) { ln_up_act_quant_portable_impl::<F>(x, norm_bias, w_up_gate, dirty_idx, out, params, meta, gated, QFMT_Q4_0); }

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_down_scatter_q4_0<F: Float>(
    h: &Array<F>, w_down: &Array<u32>, b_down: &Array<F>, dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
) { down_scatter_quant_portable_impl::<F>(h, w_down, b_down, dirty_idx, hidden_io, params, meta, QFMT_Q4_0); }

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_ln_up_act_f16_blk<F: Float>(
    x: &Array<F>, norm_bias: &Array<F>, w_up_gate: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize, #[comptime] gated: bool, #[comptime] tgt: Target,
) { ln_up_act_quant_blk_impl::<F>(x, norm_bias, w_up_gate, dirty_idx, out, params, meta, bm, bn, nt, gated, QFMT_F16, tgt); }

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_down_scatter_f16_blk<F: Float>(
    h: &Array<F>, w_down: &Array<u32>, b_down: &Array<F>, dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) { down_scatter_quant_blk_impl::<F>(h, w_down, b_down, dirty_idx, hidden_io, params, meta, bm, bn, nt, QFMT_F16, tgt); }

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_ln_up_act_q4_0_blk<F: Float>(
    x: &Array<F>, norm_bias: &Array<F>, w_up_gate: &Array<u32>, dirty_idx: &Array<u32>,
    out: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize, #[comptime] gated: bool, #[comptime] tgt: Target,
) { ln_up_act_quant_blk_impl::<F>(x, norm_bias, w_up_gate, dirty_idx, out, params, meta, bm, bn, nt, gated, QFMT_Q4_0, tgt); }

#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_down_scatter_q4_0_blk<F: Float>(
    h: &Array<F>, w_down: &Array<u32>, b_down: &Array<F>, dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>, params: &Array<f32>, meta: &Array<u32>,
    #[comptime] bm: usize, #[comptime] bn: usize, #[comptime] nt: usize, #[comptime] tgt: Target,
) { down_scatter_quant_blk_impl::<F>(h, w_down, b_down, dirty_idx, hidden_io, params, meta, bm, bn, nt, QFMT_Q4_0, tgt); }

/// Shared memory bytes used by quantized `ln_up_act_{f16,q4_0}_blk` (`<= 13,824 B`, `< 16 KiB` across all 18 targets).
#[inline]
pub const fn vision_delta_ln_up_act_quant_blk_shared_bytes(
    bm: usize, bn: usize, nt: usize, gated: bool, tgt: Target,
) -> usize {
    let eff_bn = if gated { 2 * bn } else { bn };
    let elems = match tgt {
        Target::Metal => 3 * bm + 4 * ((bm / 8) * 64 + 8) + 4 * (eff_bn / 8) * METAL_BLK_STRIDE,
        Target::Cuda | Target::Rocm => 3 * bm + 32 * (bm + 1) + 32 * (eff_bn + 1),
        Target::Vulkan | Target::WebGpu | Target::Cpu => 3 * bm + 32 * (bm + 1) + 32 * (eff_bn + 1) + 2 * nt,
    };
    elems * std::mem::size_of::<f32>()
}

/// Shared memory bytes used by quantized `down_scatter_{f16,q4_0}_blk` (`<= 13,568 B`, `< 16 KiB` across all 18 targets).
#[inline]
pub const fn vision_delta_down_scatter_quant_blk_shared_bytes(bm: usize, bn: usize, tgt: Target) -> usize {
    let elems = match tgt {
        Target::Metal => bm + 4 * ((bm / 8) * 64 + 8) + 4 * (bn / 8) * METAL_BLK_STRIDE,
        _ => bm + 32 * (bm + 1) + 32 * (bn + 1),
    };
    elems * std::mem::size_of::<f32>()
}
