//! Canonical DSL persistent grouped quantized MoE kernels across CUDA, Metal, ROCm, and Vulkan.
//!
//! One canonical numerical algorithm per quantized format, lowered to all four GPU backends via
//! `kernel-gen`:
//!
//! 1. [`moe_afq_gate_up_silu`] — Persistent CSR-grouped fused `act(gate(x, e)) * up(x, e)` for
//!    AFQ packed 2/3/4/6/8-bit weights (`group_size` ∈ {32, 64, 128}). Reads `x` once per
//!    `(expert, col)` across both `gate` and `up`, amortizes packed weight loads across `BM = 4`
//!    routed tokens per expert bin, and writes directly to `[T, topk, N]` with zero intermediate
//!    gate/up buffers and zero unpermute scatter pass.
//! 2. [`moe_afq_down_weighted`] — Fused AFQ down projection + router-weighted reduction + optional
//!    shared-expert residual in a single pass for decode and small speculative batches, avoiding
//!    materialization of `[T, topk, hidden]`.
//! 3. [`moe_afq_grouped_proj`] — Persistent CSR-grouped AFQ projection for large prefill batches
//!    (`T > 16`), amortizing packed weight loads across `BM = 4` routed tokens per expert bin.
//! 4. [`moe_grouped_pq2_0`] — Persistent CSR-grouped ternary `PQ2_0` (34 B / 128-weight GGUF
//!    blocks) MoE projection consuming canonical GPU CSR `(offsets, rowids)`.
//! 5. [`moe_grouped_q4k`] — Persistent CSR-grouped GGUF `Q4_K` (144 B / 256-weight superblocks)
//!    MoE projection across all backends (generalizing the ROCm-only `grouped_q4k` path).
//! 6. [`moe_mxfp4_grouped_proj`] — Persistent CSR-grouped OCP MXFP4 (4-bit E2M1 nibbles + packed
//!    E8M0 power-of-2 block-32 scales) MoE projection across all backends.
//!
//! All six kernels use uniform 128-thread workgroups (`4 × 32`-lane row groups) with shared-memory
//! tree reduction (`sync_cube()`), guaranteeing wave-size-agnostic, bit-consistent execution across
//! NVIDIA Warp32, Apple SIMD32, AMD ROCm Wave64, and Vulkan Wave32/Wave64.

use crate::prelude::*;
use crate::quant::{f16lo_to_f32, q4k_m, q4k_sc};
use crate::ternary::pq2_gguf_codes;

/// Uniform 32-lane reduction inside a 128-thread workgroup (`4` independent 32-lane groups).
/// Every thread in the workgroup MUST call this helper uniformly so `sync_cube()` is always reached
/// by all 128 threads (required by SPIR-V `OpControlBarrier` and CUDA/HIP/Metal).
#[device]
fn reduce_sg32(smem: &mut SharedMemory<f32>, sg: usize, lane: usize, val: f32) -> f32 {
    let base = sg * 32usize;
    smem[base + lane] = val;
    sync_cube();
    if lane < 16usize {
        smem[base + lane] += smem[base + lane + 16usize];
    }
    sync_cube();
    if lane < 8usize {
        smem[base + lane] += smem[base + lane + 8usize];
    }
    sync_cube();
    if lane < 4usize {
        smem[base + lane] += smem[base + lane + 4usize];
    }
    sync_cube();
    if lane < 2usize {
        smem[base + lane] += smem[base + lane + 2usize];
    }
    sync_cube();
    if lane < 1usize {
        smem[base] += smem[base + 1usize];
    }
    sync_cube();
    let res = smem[base];
    sync_cube();
    res
}

/// Batched 4-way uniform 32-lane reduction inside a 128-thread workgroup (`SharedMemory<f32>` of
/// length 512 = 4 channels × 128 threads). Reduces `(v0, v1, v2, v3)` simultaneously with only 6
/// barriers instead of 28. Results sit at `smem[c * 128 + sg * 32]` for `c in 0..4`.
#[device]
#[allow(clippy::too_many_arguments)]
fn reduce_sg32_x4(
    smem: &mut SharedMemory<f32>,
    sg: usize,
    lane: usize,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
) {
    let base = sg * 32usize;
    smem[base + lane] = v0;
    smem[128usize + base + lane] = v1;
    smem[256usize + base + lane] = v2;
    smem[384usize + base + lane] = v3;
    sync_cube();
    if lane < 16usize {
        smem[base + lane] += smem[base + lane + 16usize];
        smem[128usize + base + lane] += smem[128usize + base + lane + 16usize];
        smem[256usize + base + lane] += smem[256usize + base + lane + 16usize];
        smem[384usize + base + lane] += smem[384usize + base + lane + 16usize];
    }
    sync_cube();
    if lane < 8usize {
        smem[base + lane] += smem[base + lane + 8usize];
        smem[128usize + base + lane] += smem[128usize + base + lane + 8usize];
        smem[256usize + base + lane] += smem[256usize + base + lane + 8usize];
        smem[384usize + base + lane] += smem[384usize + base + lane + 8usize];
    }
    sync_cube();
    if lane < 4usize {
        smem[base + lane] += smem[base + lane + 4usize];
        smem[128usize + base + lane] += smem[128usize + base + lane + 4usize];
        smem[256usize + base + lane] += smem[256usize + base + lane + 4usize];
        smem[384usize + base + lane] += smem[384usize + base + lane + 4usize];
    }
    sync_cube();
    if lane < 2usize {
        smem[base + lane] += smem[base + lane + 2usize];
        smem[128usize + base + lane] += smem[128usize + base + lane + 2usize];
        smem[256usize + base + lane] += smem[256usize + base + lane + 2usize];
        smem[384usize + base + lane] += smem[384usize + base + lane + 2usize];
    }
    sync_cube();
    if lane < 1usize {
        smem[base] += smem[base + 1usize];
        smem[128usize + base] += smem[128usize + base + 1usize];
        smem[256usize + base] += smem[256usize + base + 1usize];
        smem[384usize + base] += smem[384usize + base + 1usize];
    }
    sync_cube();
}

/// Extract an unsigned `bits`-wide AFQ integer code (`bits` ∈ {2, 3, 4, 6, 8}) at element index `j`
/// within a packed `u32` row starting at `row_base`. Handles 3-bit and 6-bit word-boundary straddles
/// identically to `hanzo_quant::afq::ops::cpu_backend::afq_dequantize_op`.
#[device]
fn afq_extract_q(wq: &Array<u32>, row_base: usize, j: usize, bits: usize) -> f32 {
    let bit_off = j * bits;
    let word_id = bit_off / 32usize;
    let shift = (bit_off % 32usize) as u32;
    let b32 = bits as u32;
    let mask = (1u32 << b32) - 1u32;
    let mut q = (wq[row_base + word_id] >> shift) & mask;
    if shift + b32 > 32u32 {
        q |= (wq[row_base + word_id + 1usize] << (32u32 - shift)) & mask;
    }
    f32::cast_from(q)
}

/// Decode one OCP FP4 E2M1 nibble (`[sign:1, exp:2, mant:1]`) into `f32`.
/// Values: ±{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
#[device]
fn mxfp4_e2m1_decode(nibble: u32) -> f32 {
    let mag = nibble & 7u32;
    let exp = (mag >> 1u32) & 3u32;
    let mant = mag & 1u32;
    let mut val = if exp == 0u32 {
        f32::cast_from(mant) * 0.5f32
    } else {
        let pow2 = f32::cast_from(1u32 << (exp - 1u32));
        pow2 * (1.0f32 + 0.5f32 * f32::cast_from(mant))
    };
    if (nibble & 8u32) != 0u32 {
        val = -val;
    }
    val
}

/// Decode one packed OCP E8M0 scale byte at byte index `byte_idx` inside `scales_u32` (4 bytes/word).
/// Returns `2^(eb - 127)` for `1..=254`, `2^-127` for `0`, and `0.0` for `255` (NaN sentinel).
#[device]
fn mxfp4_e8m0_scale(scales_u32: &Array<u32>, byte_idx: usize) -> f32 {
    let word = scales_u32[byte_idx / 4usize];
    let eb = (word >> (((byte_idx % 4usize) * 8usize) as u32)) & 0xFFu32;
    let mut s = f32::new(0.0f32);
    if eb == 0u32 {
        s = f32::reinterpret(0x0040_0000u32);
    } else if eb < 255u32 {
        s = f32::reinterpret(eb << 23u32);
    }
    s
}

/// Apply gated activation `act(g) * u` in `f32`:
/// `act_mode == 0`: SiLU (`g / (1 + exp(-g)) * u`),
/// `act_mode == 1`: GELU tanh approximation,
/// `act_mode == 2`: ReLU (`max(g, 0) * u`).
#[device]
fn apply_gated_act(g: f32, u: f32, act_mode: u32) -> f32 {
    let mut act = f32::new(0.0f32);
    if act_mode == 0u32 {
        act = g / (1.0f32 + f32::exp(-g));
    } else if act_mode == 1u32 {
        let k0 = 0.7978845608f32; // sqrt(2 / pi)
        let k1 = 0.044715f32;
        let inner = k0 * (g + k1 * g * g * g);
        act = 0.5f32 * g * (1.0f32 + f32::tanh(inner));
    } else if g > 0.0f32 {
        act = g;
    }
    act * u
}

// =================================================================================================
// 1. Persistent CSR-grouped AFQ fused gate + up + gated activation
// =================================================================================================

/// Persistent CSR-grouped fused AFQ `act(gate(x, e)) * up(x, e)` across all `E` experts in one launch.
///
/// - `x`: `[T, K]` activations (shared across top-k slots per token)
/// - `w_gate`, `w_up`: `[E, N, K_packed]` packed `u32` (`K_packed = K * bits / 32`)
/// - `s_gate`, `b_gate`, `s_up`, `b_up`: `[E, N, K / group_size]` per-group scales and biases
/// - `offsets`: `[E + 1]` CSR prefix sums from `moe_bin_count_prefix`
/// - `rowids`: `[2 * T * topk]` CSR `(slot_idx, token_idx)` pairs from `moe_bin_scatter`
/// - `out`: `[T, topk, N]` written directly in `(tok * topk + slot) * N + col` order
/// - `meta`: `[E, N, K, topk, group_size, bits, act_mode]`
///
/// Grid: `(ceil(N / 4), E, 1)`, Block: `(128, 1, 1)`.
#[kernel(targets(cuda, metal, rocm, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_afq_gate_up_silu<F: Float>(
    x: &Array<F>,
    w_gate: &Array<u32>,
    s_gate: &Array<F>,
    b_gate: &Array<F>,
    w_up: &Array<u32>,
    s_up: &Array<F>,
    b_up: &Array<F>,
    offsets: &Array<u32>,
    rowids: &Array<u32>,
    out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let tid = UNIT_POS_X as usize;
    let sg = tid / 32usize;
    let lane = tid % 32usize;
    let n = meta[1] as usize;
    let k = meta[2] as usize;
    let topk = meta[3] as usize;
    let gs = meta[4] as usize;
    let bits = meta[5] as usize;
    let act_mode = meta[6];

    let e = CUBE_POS_Y as usize;
    let start = offsets[e] as usize;
    let end = offsets[e + 1usize] as usize;

    let mut smem = SharedMemory::<f32>::new(512usize);

    if start < end {
        let col = CUBE_POS_X as usize * 4usize + sg;
        let safe_col = if col < n { col } else { n - 1usize };
        let k_packed = (k * bits) / 32usize;
        let groups_per_row = k / gs;
        let w_row_base = (e * n + safe_col) * k_packed;
        let s_row_base = (e * n + safe_col) * groups_per_row;
        let subs_per_group = gs / 32usize;

        let mut p = start;
        while p + 4usize <= end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let sl1 = rowids[(p + 1usize) * 2usize] as usize;
            let t1 = rowids[(p + 1usize) * 2usize + 1usize] as usize;
            let sl2 = rowids[(p + 2usize) * 2usize] as usize;
            let t2 = rowids[(p + 2usize) * 2usize + 1usize] as usize;
            let sl3 = rowids[(p + 3usize) * 2usize] as usize;
            let t3 = rowids[(p + 3usize) * 2usize + 1usize] as usize;

            let mut g0 = 0.0f32;
            let mut g1 = 0.0f32;
            let mut g2 = 0.0f32;
            let mut g3 = 0.0f32;
            let mut u0 = 0.0f32;
            let mut u1 = 0.0f32;
            let mut u2 = 0.0f32;
            let mut u3 = 0.0f32;

            for g in 0usize..groups_per_row {
                let sg_val = f32::cast_from(s_gate[s_row_base + g]);
                let bg_val = f32::cast_from(b_gate[s_row_base + g]);
                let su_val = f32::cast_from(s_up[s_row_base + g]);
                let bu_val = f32::cast_from(b_up[s_row_base + g]);

                let mut dg0 = 0.0f32;
                let mut dg1 = 0.0f32;
                let mut dg2 = 0.0f32;
                let mut dg3 = 0.0f32;
                let mut du0 = 0.0f32;
                let mut du1 = 0.0f32;
                let mut du2 = 0.0f32;
                let mut du3 = 0.0f32;
                let mut sx0 = 0.0f32;
                let mut sx1 = 0.0f32;
                let mut sx2 = 0.0f32;
                let mut sx3 = 0.0f32;

                let g_base = g * gs;
                for sub in 0usize..subs_per_group {
                    let j = g_base + sub * 32usize + lane;
                    let qg = afq_extract_q(w_gate, w_row_base, j, bits);
                    let qu = afq_extract_q(w_up, w_row_base, j, bits);

                    let x0 = f32::cast_from(x[t0 * k + j]);
                    let x1 = f32::cast_from(x[t1 * k + j]);
                    let x2 = f32::cast_from(x[t2 * k + j]);
                    let x3 = f32::cast_from(x[t3 * k + j]);

                    dg0 += qg * x0;
                    dg1 += qg * x1;
                    dg2 += qg * x2;
                    dg3 += qg * x3;
                    du0 += qu * x0;
                    du1 += qu * x1;
                    du2 += qu * x2;
                    du3 += qu * x3;
                    sx0 += x0;
                    sx1 += x1;
                    sx2 += x2;
                    sx3 += x3;
                }

                g0 += sg_val * dg0 + bg_val * sx0;
                g1 += sg_val * dg1 + bg_val * sx1;
                g2 += sg_val * dg2 + bg_val * sx2;
                g3 += sg_val * dg3 + bg_val * sx3;
                u0 += su_val * du0 + bu_val * sx0;
                u1 += su_val * du1 + bu_val * sx1;
                u2 += su_val * du2 + bu_val * sx2;
                u3 += su_val * du3 + bu_val * sx3;
            }

            let sb = sg * 32usize;
            reduce_sg32_x4(&mut smem, sg, lane, g0, g1, g2, g3);
            let rg0 = smem[sb];
            let rg1 = smem[128usize + sb];
            let rg2 = smem[256usize + sb];
            let rg3 = smem[384usize + sb];
            sync_cube();
            reduce_sg32_x4(&mut smem, sg, lane, u0, u1, u2, u3);
            let ru0 = smem[sb];
            let ru1 = smem[128usize + sb];
            let ru2 = smem[256usize + sb];
            let ru3 = smem[384usize + sb];
            sync_cube();

            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] =
                    F::cast_from(apply_gated_act(rg0, ru0, act_mode));
                out[(t1 * topk + sl1) * n + col] =
                    F::cast_from(apply_gated_act(rg1, ru1, act_mode));
                out[(t2 * topk + sl2) * n + col] =
                    F::cast_from(apply_gated_act(rg2, ru2, act_mode));
                out[(t3 * topk + sl3) * n + col] =
                    F::cast_from(apply_gated_act(rg3, ru3, act_mode));
            }
            p += 4usize;
        }

        while p < end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let mut g0 = 0.0f32;
            let mut u0 = 0.0f32;

            for g in 0usize..groups_per_row {
                let sg_val = f32::cast_from(s_gate[s_row_base + g]);
                let bg_val = f32::cast_from(b_gate[s_row_base + g]);
                let su_val = f32::cast_from(s_up[s_row_base + g]);
                let bu_val = f32::cast_from(b_up[s_row_base + g]);
                let mut dg0 = 0.0f32;
                let mut du0 = 0.0f32;
                let mut sx0 = 0.0f32;
                let g_base = g * gs;
                for sub in 0usize..subs_per_group {
                    let j = g_base + sub * 32usize + lane;
                    let qg = afq_extract_q(w_gate, w_row_base, j, bits);
                    let qu = afq_extract_q(w_up, w_row_base, j, bits);
                    let x0 = f32::cast_from(x[t0 * k + j]);
                    dg0 += qg * x0;
                    du0 += qu * x0;
                    sx0 += x0;
                }
                g0 += sg_val * dg0 + bg_val * sx0;
                u0 += su_val * du0 + bu_val * sx0;
            }

            let rg0 = reduce_sg32(&mut smem, sg, lane, g0);
            let ru0 = reduce_sg32(&mut smem, sg, lane, u0);
            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] =
                    F::cast_from(apply_gated_act(rg0, ru0, act_mode));
            }
            p += 1usize;
        }
    }
}

// =================================================================================================
// 2. Fused AFQ down projection + router weighted combine + optional shared residual (decode/small-M)
// =================================================================================================

/// Fused AFQ down projection + router weighted combine (+ optional shared-expert residual):
/// `out[t, col] = (shared[t, col]?) + sum_{slot=0..topk} weights[t, slot] * dot(act[t, slot], W_down[ids[t, slot], col])`.
///
/// Eliminates the `[T, topk, hidden]` intermediate tensor and separate combine launch.
/// - `act`: `[T, topk, K]`
/// - `w_down`: `[E, N, K_packed]` (`u32`)
/// - `s_down`, `b_down`: `[E, N, K / group_size]`
/// - `ids`: `[T, topk]` (`u32`)
/// - `weights`: `[T, topk]` (`f32`)
/// - `shared`: `[T, N]` (or 1-element dummy when `has_shared == 0`)
/// - `out`: `[T, N]`
/// - `meta`: `[T, N, K, topk, group_size, bits, has_shared]`
///
/// Grid: `(ceil(N / 4), T, 1)`, Block: `(128, 1, 1)`.
#[kernel(targets(cuda, metal, rocm, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_afq_down_weighted<F: Float>(
    act: &Array<F>,
    w_down: &Array<u32>,
    s_down: &Array<F>,
    b_down: &Array<F>,
    ids: &Array<u32>,
    weights: &Array<f32>,
    shared: &Array<F>,
    out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let tid = UNIT_POS_X as usize;
    let sg = tid / 32usize;
    let lane = tid % 32usize;
    let n = meta[1] as usize;
    let k = meta[2] as usize;
    let topk = meta[3] as usize;
    let gs = meta[4] as usize;
    let bits = meta[5] as usize;
    let has_shared = meta[6];

    let tok = CUBE_POS_Y as usize;
    let col = CUBE_POS_X as usize * 4usize + sg;
    let safe_col = if col < n { col } else { n - 1usize };
    let k_packed = (k * bits) / 32usize;
    let groups_per_row = k / gs;
    let subs_per_group = gs / 32usize;

    let mut smem = SharedMemory::<f32>::new(128usize);
    let mut total = 0.0f32;

    for slot in 0usize..topk {
        let e = ids[tok * topk + slot] as usize;
        let rw = weights[tok * topk + slot];
        let w_row_base = (e * n + safe_col) * k_packed;
        let s_row_base = (e * n + safe_col) * groups_per_row;
        let a_base = (tok * topk + slot) * k;

        let mut acc = 0.0f32;
        for g in 0usize..groups_per_row {
            let sv = f32::cast_from(s_down[s_row_base + g]);
            let bv = f32::cast_from(b_down[s_row_base + g]);
            let mut dq = 0.0f32;
            let mut sa = 0.0f32;
            let g_base = g * gs;
            for sub in 0usize..subs_per_group {
                let j = g_base + sub * 32usize + lane;
                let q = afq_extract_q(w_down, w_row_base, j, bits);
                let av = f32::cast_from(act[a_base + j]);
                dq += q * av;
                sa += av;
            }
            acc += sv * dq + bv * sa;
        }
        let slot_sum = reduce_sg32(&mut smem, sg, lane, acc);
        total += rw * slot_sum;
    }

    if lane == 0usize && col < n {
        if has_shared != 0u32 {
            total += f32::cast_from(shared[tok * n + col]);
        }
        out[tok * n + col] = F::cast_from(total);
    }
}

// =================================================================================================
// 3. Persistent CSR-grouped AFQ projection (prefill / general expert projection)
// =================================================================================================

/// Persistent CSR-grouped AFQ projection for large prefill batches (`BM = 4` token weight reuse).
///
/// - `x`: `[T, 1, K]` when `x_has_slot == 0`, or `[T, topk, K]` when `x_has_slot == 1`
/// - `w_q`: `[E, N, K_packed]`, `scales`, `biases`: `[E, N, K / group_size]`
/// - `offsets`: `[E + 1]`, `rowids`: `[2 * T * topk]`
/// - `out`: `[T, topk, N]`
/// - `meta`: `[E, N, K, topk, group_size, bits, x_has_slot]`
///
/// Grid: `(ceil(N / 4), E, 1)`, Block: `(128, 1, 1)`.
#[kernel(targets(cuda, metal, rocm, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_afq_grouped_proj<F: Float>(
    x: &Array<F>,
    w_q: &Array<u32>,
    scales: &Array<F>,
    biases: &Array<F>,
    offsets: &Array<u32>,
    rowids: &Array<u32>,
    out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let tid = UNIT_POS_X as usize;
    let sg = tid / 32usize;
    let lane = tid % 32usize;
    let n = meta[1] as usize;
    let k = meta[2] as usize;
    let topk = meta[3] as usize;
    let gs = meta[4] as usize;
    let bits = meta[5] as usize;
    let x_has_slot = meta[6];

    let e = CUBE_POS_Y as usize;
    let start = offsets[e] as usize;
    let end = offsets[e + 1usize] as usize;
    let mut smem = SharedMemory::<f32>::new(512usize);

    if start < end {
        let col = CUBE_POS_X as usize * 4usize + sg;
        let safe_col = if col < n { col } else { n - 1usize };
        let k_packed = (k * bits) / 32usize;
        let groups_per_row = k / gs;
        let w_row_base = (e * n + safe_col) * k_packed;
        let s_row_base = (e * n + safe_col) * groups_per_row;
        let subs_per_group = gs / 32usize;

        let mut p = start;
        while p + 4usize <= end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let sl1 = rowids[(p + 1usize) * 2usize] as usize;
            let t1 = rowids[(p + 1usize) * 2usize + 1usize] as usize;
            let sl2 = rowids[(p + 2usize) * 2usize] as usize;
            let t2 = rowids[(p + 2usize) * 2usize + 1usize] as usize;
            let sl3 = rowids[(p + 3usize) * 2usize] as usize;
            let t3 = rowids[(p + 3usize) * 2usize + 1usize] as usize;

            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let xb1 = if x_has_slot != 0u32 {
                (t1 * topk + sl1) * k
            } else {
                t1 * k
            };
            let xb2 = if x_has_slot != 0u32 {
                (t2 * topk + sl2) * k
            } else {
                t2 * k
            };
            let xb3 = if x_has_slot != 0u32 {
                (t3 * topk + sl3) * k
            } else {
                t3 * k
            };

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;

            for g in 0usize..groups_per_row {
                let sv = f32::cast_from(scales[s_row_base + g]);
                let bv = f32::cast_from(biases[s_row_base + g]);
                let mut dq0 = 0.0f32;
                let mut dq1 = 0.0f32;
                let mut dq2 = 0.0f32;
                let mut dq3 = 0.0f32;
                let mut sx0 = 0.0f32;
                let mut sx1 = 0.0f32;
                let mut sx2 = 0.0f32;
                let mut sx3 = 0.0f32;
                let g_base = g * gs;
                for sub in 0usize..subs_per_group {
                    let j = g_base + sub * 32usize + lane;
                    let q = afq_extract_q(w_q, w_row_base, j, bits);
                    let x0 = f32::cast_from(x[xb0 + j]);
                    let x1 = f32::cast_from(x[xb1 + j]);
                    let x2 = f32::cast_from(x[xb2 + j]);
                    let x3 = f32::cast_from(x[xb3 + j]);
                    dq0 += q * x0;
                    dq1 += q * x1;
                    dq2 += q * x2;
                    dq3 += q * x3;
                    sx0 += x0;
                    sx1 += x1;
                    sx2 += x2;
                    sx3 += x3;
                }
                a0 += sv * dq0 + bv * sx0;
                a1 += sv * dq1 + bv * sx1;
                a2 += sv * dq2 + bv * sx2;
                a3 += sv * dq3 + bv * sx3;
            }

            let sb = sg * 32usize;
            reduce_sg32_x4(&mut smem, sg, lane, a0, a1, a2, a3);
            let r0 = smem[sb];
            let r1 = smem[128usize + sb];
            let r2 = smem[256usize + sb];
            let r3 = smem[384usize + sb];
            sync_cube();

            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
                out[(t1 * topk + sl1) * n + col] = F::cast_from(r1);
                out[(t2 * topk + sl2) * n + col] = F::cast_from(r2);
                out[(t3 * topk + sl3) * n + col] = F::cast_from(r3);
            }
            p += 4usize;
        }

        while p < end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let mut a0 = 0.0f32;
            for g in 0usize..groups_per_row {
                let sv = f32::cast_from(scales[s_row_base + g]);
                let bv = f32::cast_from(biases[s_row_base + g]);
                let mut dq0 = 0.0f32;
                let mut sx0 = 0.0f32;
                let g_base = g * gs;
                for sub in 0usize..subs_per_group {
                    let j = g_base + sub * 32usize + lane;
                    let q = afq_extract_q(w_q, w_row_base, j, bits);
                    let x0 = f32::cast_from(x[xb0 + j]);
                    dq0 += q * x0;
                    sx0 += x0;
                }
                a0 += sv * dq0 + bv * sx0;
            }
            let r0 = reduce_sg32(&mut smem, sg, lane, a0);
            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
            }
            p += 1usize;
        }
    }
}

// =================================================================================================
// 4. Persistent CSR-grouped GGUF Ternary PQ2_0 MoE projection
// =================================================================================================

/// Persistent CSR-grouped ternary `PQ2_0` MoE projection over verbatim GGUF 34-byte blocks.
///
/// - `wq`: packed GGUF `PQ2_0` expert bank `[E, N, K]` as `u32` words (`ceil(34 * E * N * (K/128) / 4)`)
/// - `x`: `[T, 1, K]` (`x_has_slot == 0`) or `[T, topk, K]` (`x_has_slot == 1`)
/// - `offsets`: `[E + 1]`, `rowids`: `[2 * T * topk]`
/// - `out`: `[T, topk, N]`
/// - `meta`: `[E, N, K, topk, x_has_slot]` (`K` multiple of 128)
///
/// Grid: `(ceil(N / 4), E, 1)`, Block: `(128, 1, 1)`.
#[kernel(targets(cuda, metal, rocm, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_pq2_0<F: Float>(
    wq: &Array<u32>,
    x: &Array<F>,
    offsets: &Array<u32>,
    rowids: &Array<u32>,
    out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let tid = UNIT_POS_X as usize;
    let sg = tid / 32usize;
    let lane = tid % 32usize;
    let n = meta[1] as usize;
    let k = meta[2] as usize;
    let topk = meta[3] as usize;
    let x_has_slot = meta[4];

    let e = CUBE_POS_Y as usize;
    let start = offsets[e] as usize;
    let end = offsets[e + 1usize] as usize;
    let mut smem = SharedMemory::<f32>::new(512usize);

    if start < end {
        let col = CUBE_POS_X as usize * 4usize + sg;
        let safe_col = if col < n { col } else { n - 1usize };
        let nb = k / 128usize;
        let w_row = e * n + safe_col;
        let ix = lane / 8usize;
        let il = lane % 8usize;

        let mut p = start;
        while p + 4usize <= end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let sl1 = rowids[(p + 1usize) * 2usize] as usize;
            let t1 = rowids[(p + 1usize) * 2usize + 1usize] as usize;
            let sl2 = rowids[(p + 2usize) * 2usize] as usize;
            let t2 = rowids[(p + 2usize) * 2usize + 1usize] as usize;
            let sl3 = rowids[(p + 3usize) * 2usize] as usize;
            let t3 = rowids[(p + 3usize) * 2usize + 1usize] as usize;

            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let xb1 = if x_has_slot != 0u32 {
                (t1 * topk + sl1) * k
            } else {
                t1 * k
            };
            let xb2 = if x_has_slot != 0u32 {
                (t2 * topk + sl2) * k
            } else {
                t2 * k
            };
            let xb3 = if x_has_slot != 0u32 {
                (t3 * topk + sl3) * k
            } else {
                t3 * k
            };

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;

            let mut ib = ix;
            while ib < nb {
                let g = w_row * nb + ib;
                let sword = wq[17usize * (g / 2usize) + 8usize * (g % 2usize)];
                let sbits = (sword >> ((16usize * (g % 2usize)) as u32)) & 0xFFFFu32;
                let d = f16lo_to_f32(sbits);
                let w32 = pq2_gguf_codes(wq, g, il);
                let k_off = ib * 128usize + il * 16usize;

                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                #[unroll]
                for i in 0usize..16usize {
                    let c_bits = ((w32 >> ((2usize * i) as u32)) & 3u32) | 0x4B00_0000u32;
                    let wv = f32::reinterpret(c_bits) - 8_388_609.0f32;
                    s0 += wv * f32::cast_from(x[xb0 + k_off + i]);
                    s1 += wv * f32::cast_from(x[xb1 + k_off + i]);
                    s2 += wv * f32::cast_from(x[xb2 + k_off + i]);
                    s3 += wv * f32::cast_from(x[xb3 + k_off + i]);
                }
                a0 += d * s0;
                a1 += d * s1;
                a2 += d * s2;
                a3 += d * s3;
                ib += 4usize;
            }

            let sb = sg * 32usize;
            reduce_sg32_x4(&mut smem, sg, lane, a0, a1, a2, a3);
            let r0 = smem[sb];
            let r1 = smem[128usize + sb];
            let r2 = smem[256usize + sb];
            let r3 = smem[384usize + sb];
            sync_cube();

            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
                out[(t1 * topk + sl1) * n + col] = F::cast_from(r1);
                out[(t2 * topk + sl2) * n + col] = F::cast_from(r2);
                out[(t3 * topk + sl3) * n + col] = F::cast_from(r3);
            }
            p += 4usize;
        }

        while p < end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let mut a0 = 0.0f32;
            let mut ib = ix;
            while ib < nb {
                let g = w_row * nb + ib;
                let sword = wq[17usize * (g / 2usize) + 8usize * (g % 2usize)];
                let sbits = (sword >> ((16usize * (g % 2usize)) as u32)) & 0xFFFFu32;
                let d = f16lo_to_f32(sbits);
                let w32 = pq2_gguf_codes(wq, g, il);
                let k_off = ib * 128usize + il * 16usize;
                let mut s0 = 0.0f32;
                #[unroll]
                for i in 0usize..16usize {
                    let c_bits = ((w32 >> ((2usize * i) as u32)) & 3u32) | 0x4B00_0000u32;
                    let wv = f32::reinterpret(c_bits) - 8_388_609.0f32;
                    s0 += wv * f32::cast_from(x[xb0 + k_off + i]);
                }
                a0 += d * s0;
                ib += 4usize;
            }
            let r0 = reduce_sg32(&mut smem, sg, lane, a0);
            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
            }
            p += 1usize;
        }
    }
}

// =================================================================================================
// 5. Persistent CSR-grouped GGUF Q4_K MoE projection (all 4 GPU backends)
// =================================================================================================

/// Persistent CSR-grouped GGUF `Q4_K` MoE projection over verbatim 144-byte (`36 u32`) superblocks.
///
/// - `wq`: packed GGUF `Q4_K` expert bank `[E, N, K]` as `u32` words (`36 * E * N * (K/256)`)
/// - `x`: `[T, 1, K]` (`x_has_slot == 0`) or `[T, topk, K]` (`x_has_slot == 1`)
/// - `offsets`: `[E + 1]`, `rowids`: `[2 * T * topk]`
/// - `out`: `[T, topk, N]`
/// - `meta`: `[E, N, K, topk, x_has_slot]` (`K` multiple of 256)
///
/// Grid: `(ceil(N / 4), E, 1)`, Block: `(128, 1, 1)`.
#[kernel(targets(cuda, metal, rocm, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_q4k<F: Float>(
    wq: &Array<u32>,
    x: &Array<F>,
    offsets: &Array<u32>,
    rowids: &Array<u32>,
    out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let tid = UNIT_POS_X as usize;
    let sg = tid / 32usize;
    let lane = tid % 32usize;
    let n = meta[1] as usize;
    let k = meta[2] as usize;
    let topk = meta[3] as usize;
    let x_has_slot = meta[4];

    let e = CUBE_POS_Y as usize;
    let start = offsets[e] as usize;
    let end = offsets[e + 1usize] as usize;
    let mut smem = SharedMemory::<f32>::new(512usize);

    if start < end {
        let col = CUBE_POS_X as usize * 4usize + sg;
        let safe_col = if col < n { col } else { n - 1usize };
        let nblocks = k / 256usize;
        let rowbase = (e * n + safe_col) * nblocks * 36usize;

        let itid = lane & 15usize;
        let ix = lane / 16usize;
        let hg = itid / 8usize;
        let qq = (itid & 7usize) * 4usize;
        let qw = itid;
        let j0 = 2usize * hg;
        let j1 = j0 + 1usize;
        let j2 = 4usize + 2usize * hg;
        let j3 = j2 + 1usize;
        let ya = hg * 64usize + qq;
        let yb = ya + 32usize;
        let yc = 128usize + hg * 64usize + qq;
        let yd = yc + 32usize;

        let mut p = start;
        while p + 4usize <= end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let sl1 = rowids[(p + 1usize) * 2usize] as usize;
            let t1 = rowids[(p + 1usize) * 2usize + 1usize] as usize;
            let sl2 = rowids[(p + 2usize) * 2usize] as usize;
            let t2 = rowids[(p + 2usize) * 2usize + 1usize] as usize;
            let sl3 = rowids[(p + 3usize) * 2usize] as usize;
            let t3 = rowids[(p + 3usize) * 2usize + 1usize] as usize;

            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let xb1 = if x_has_slot != 0u32 {
                (t1 * topk + sl1) * k
            } else {
                t1 * k
            };
            let xb2 = if x_has_slot != 0u32 {
                (t2 * topk + sl2) * k
            } else {
                t2 * k
            };
            let xb3 = if x_has_slot != 0u32 {
                (t3 * topk + sl3) * k
            } else {
                t3 * k
            };

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;

            let mut blk = ix;
            while blk < nblocks {
                let b = rowbase + blk * 36usize;
                let d = f16lo_to_f32(wq[b]);
                let dmin = f16lo_to_f32(wq[b] >> 16u32);
                let wlo = wq[b + 4usize + qw];
                let whi = wq[b + 4usize + qw + 16usize];
                let dj0 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j0));
                let mj0 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j0));
                let dj1 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j1));
                let mj1 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j1));
                let dj2 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j2));
                let mj2 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j2));
                let dj3 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j3));
                let mj3 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j3));
                let yblk = blk * 256usize;

                #[unroll]
                for l in 0usize..4usize {
                    let s8 = (l * 8usize) as u32;
                    let wa = dj0 * f32::cast_from((wlo >> s8) & 0x0Fu32) - mj0;
                    let wb = dj1 * f32::cast_from((wlo >> (s8 + 4u32)) & 0x0Fu32) - mj1;
                    let wc = dj2 * f32::cast_from((whi >> s8) & 0x0Fu32) - mj2;
                    let wd = dj3 * f32::cast_from((whi >> (s8 + 4u32)) & 0x0Fu32) - mj3;

                    let ka = yblk + ya + l;
                    let kb = yblk + yb + l;
                    let kc = yblk + yc + l;
                    let kd = yblk + yd + l;

                    a0 += wa * f32::cast_from(x[xb0 + ka])
                        + wb * f32::cast_from(x[xb0 + kb])
                        + wc * f32::cast_from(x[xb0 + kc])
                        + wd * f32::cast_from(x[xb0 + kd]);
                    a1 += wa * f32::cast_from(x[xb1 + ka])
                        + wb * f32::cast_from(x[xb1 + kb])
                        + wc * f32::cast_from(x[xb1 + kc])
                        + wd * f32::cast_from(x[xb1 + kd]);
                    a2 += wa * f32::cast_from(x[xb2 + ka])
                        + wb * f32::cast_from(x[xb2 + kb])
                        + wc * f32::cast_from(x[xb2 + kc])
                        + wd * f32::cast_from(x[xb2 + kd]);
                    a3 += wa * f32::cast_from(x[xb3 + ka])
                        + wb * f32::cast_from(x[xb3 + kb])
                        + wc * f32::cast_from(x[xb3 + kc])
                        + wd * f32::cast_from(x[xb3 + kd]);
                }
                blk += 2usize;
            }

            let sb = sg * 32usize;
            reduce_sg32_x4(&mut smem, sg, lane, a0, a1, a2, a3);
            let r0 = smem[sb];
            let r1 = smem[128usize + sb];
            let r2 = smem[256usize + sb];
            let r3 = smem[384usize + sb];
            sync_cube();

            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
                out[(t1 * topk + sl1) * n + col] = F::cast_from(r1);
                out[(t2 * topk + sl2) * n + col] = F::cast_from(r2);
                out[(t3 * topk + sl3) * n + col] = F::cast_from(r3);
            }
            p += 4usize;
        }

        while p < end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let mut a0 = 0.0f32;
            let mut blk = ix;
            while blk < nblocks {
                let b = rowbase + blk * 36usize;
                let d = f16lo_to_f32(wq[b]);
                let dmin = f16lo_to_f32(wq[b] >> 16u32);
                let wlo = wq[b + 4usize + qw];
                let whi = wq[b + 4usize + qw + 16usize];
                let dj0 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j0));
                let mj0 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j0));
                let dj1 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j1));
                let mj1 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j1));
                let dj2 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j2));
                let mj2 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j2));
                let dj3 = d * f32::cast_from(q4k_sc(wq, b + 1usize, j3));
                let mj3 = dmin * f32::cast_from(q4k_m(wq, b + 1usize, j3));
                let yblk = blk * 256usize;
                #[unroll]
                for l in 0usize..4usize {
                    let s8 = (l * 8usize) as u32;
                    let wa = dj0 * f32::cast_from((wlo >> s8) & 0x0Fu32) - mj0;
                    let wb = dj1 * f32::cast_from((wlo >> (s8 + 4u32)) & 0x0Fu32) - mj1;
                    let wc = dj2 * f32::cast_from((whi >> s8) & 0x0Fu32) - mj2;
                    let wd = dj3 * f32::cast_from((whi >> (s8 + 4u32)) & 0x0Fu32) - mj3;
                    a0 += wa * f32::cast_from(x[xb0 + yblk + ya + l])
                        + wb * f32::cast_from(x[xb0 + yblk + yb + l])
                        + wc * f32::cast_from(x[xb0 + yblk + yc + l])
                        + wd * f32::cast_from(x[xb0 + yblk + yd + l]);
                }
                blk += 2usize;
            }
            let r0 = reduce_sg32(&mut smem, sg, lane, a0);
            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
            }
            p += 1usize;
        }
    }
}

// =================================================================================================
// 6. Persistent CSR-grouped OCP MXFP4 (E2M1 + E8M0 block-32) MoE projection
// =================================================================================================

/// Persistent CSR-grouped OCP MXFP4 MoE projection across all four GPU backends.
///
/// - `w_fp4`: `[E, N, K / 8]` packed `u32` (8 little-endian FP4 E2M1 nibbles per `u32` word)
/// - `scales_e8m0`: packed `u32` (4 little-endian E8M0 scale bytes per `u32`, 1 byte per 32 weights)
/// - `x`: `[T, 1, K]` (`x_has_slot == 0`) or `[T, topk, K]` (`x_has_slot == 1`)
/// - `offsets`: `[E + 1]`, `rowids`: `[2 * T * topk]`
/// - `out`: `[T, topk, N]`
/// - `meta`: `[E, N, K, topk, x_has_slot]` (`K` multiple of 32)
///
/// Grid: `(ceil(N / 4), E, 1)`, Block: `(128, 1, 1)`.
#[kernel(targets(cuda, metal, rocm, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_mxfp4_grouped_proj<F: Float>(
    w_fp4: &Array<u32>,
    scales_e8m0: &Array<u32>,
    x: &Array<F>,
    offsets: &Array<u32>,
    rowids: &Array<u32>,
    out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let tid = UNIT_POS_X as usize;
    let sg = tid / 32usize;
    let lane = tid % 32usize;
    let n = meta[1] as usize;
    let k = meta[2] as usize;
    let topk = meta[3] as usize;
    let x_has_slot = meta[4];

    let e = CUBE_POS_Y as usize;
    let start = offsets[e] as usize;
    let end = offsets[e + 1usize] as usize;
    let mut smem = SharedMemory::<f32>::new(512usize);

    if start < end {
        let col = CUBE_POS_X as usize * 4usize + sg;
        let safe_col = if col < n { col } else { n - 1usize };
        let k_words = k / 8usize;
        let nblocks = k / 32usize;
        let w_row_base = (e * n + safe_col) * k_words;
        let s_row_bytes = (e * n + safe_col) * nblocks;

        let mut p = start;
        while p + 4usize <= end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let sl1 = rowids[(p + 1usize) * 2usize] as usize;
            let t1 = rowids[(p + 1usize) * 2usize + 1usize] as usize;
            let sl2 = rowids[(p + 2usize) * 2usize] as usize;
            let t2 = rowids[(p + 2usize) * 2usize + 1usize] as usize;
            let sl3 = rowids[(p + 3usize) * 2usize] as usize;
            let t3 = rowids[(p + 3usize) * 2usize + 1usize] as usize;

            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let xb1 = if x_has_slot != 0u32 {
                (t1 * topk + sl1) * k
            } else {
                t1 * k
            };
            let xb2 = if x_has_slot != 0u32 {
                (t2 * topk + sl2) * k
            } else {
                t2 * k
            };
            let xb3 = if x_has_slot != 0u32 {
                (t3 * topk + sl3) * k
            } else {
                t3 * k
            };

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;

            for blk in 0usize..nblocks {
                let sc = mxfp4_e8m0_scale(scales_e8m0, s_row_bytes + blk);
                let j = blk * 32usize + lane;
                let word = w_fp4[w_row_base + j / 8usize];
                let nib = (word >> (((j % 8usize) * 4usize) as u32)) & 0x0Fu32;
                let wv = sc * mxfp4_e2m1_decode(nib);
                a0 += wv * f32::cast_from(x[xb0 + j]);
                a1 += wv * f32::cast_from(x[xb1 + j]);
                a2 += wv * f32::cast_from(x[xb2 + j]);
                a3 += wv * f32::cast_from(x[xb3 + j]);
            }

            let sb = sg * 32usize;
            reduce_sg32_x4(&mut smem, sg, lane, a0, a1, a2, a3);
            let r0 = smem[sb];
            let r1 = smem[128usize + sb];
            let r2 = smem[256usize + sb];
            let r3 = smem[384usize + sb];
            sync_cube();

            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
                out[(t1 * topk + sl1) * n + col] = F::cast_from(r1);
                out[(t2 * topk + sl2) * n + col] = F::cast_from(r2);
                out[(t3 * topk + sl3) * n + col] = F::cast_from(r3);
            }
            p += 4usize;
        }

        while p < end {
            let sl0 = rowids[p * 2usize] as usize;
            let t0 = rowids[p * 2usize + 1usize] as usize;
            let xb0 = if x_has_slot != 0u32 {
                (t0 * topk + sl0) * k
            } else {
                t0 * k
            };
            let mut a0 = 0.0f32;
            for blk in 0usize..nblocks {
                let sc = mxfp4_e8m0_scale(scales_e8m0, s_row_bytes + blk);
                let j = blk * 32usize + lane;
                let word = w_fp4[w_row_base + j / 8usize];
                let nib = (word >> (((j % 8usize) * 4usize) as u32)) & 0x0Fu32;
                let wv = sc * mxfp4_e2m1_decode(nib);
                a0 += wv * f32::cast_from(x[xb0 + j]);
            }
            let r0 = reduce_sg32(&mut smem, sg, lane, a0);
            if lane == 0usize && col < n {
                out[(t0 * topk + sl0) * n + col] = F::cast_from(r0);
            }
            p += 1usize;
        }
    }
}

// =================================================================================================
// Host launch wrappers (used by `kernel-gen` and CPU/GPU unit tests)
// =================================================================================================

#[allow(clippy::too_many_arguments)]
pub fn moe_afq_gate_up_silu_run_as<E: Float + CubeElement + Default, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[E],
    w_gate: &[u32],
    s_gate: &[E],
    b_gate: &[E],
    w_up: &[u32],
    s_up: &[E],
    b_up: &[E],
    offsets: &[u32],
    rowids: &[u32],
    num_experts: usize,
    n: usize,
    k: usize,
    num_tokens: usize,
    topk: usize,
    group_size: usize,
    bits: usize,
    act_mode: u32,
) -> Vec<E> {
    let xh = client.create_from_slice(E::as_bytes(x));
    let wgh = client.create_from_slice(u32::as_bytes(w_gate));
    let sgh = client.create_from_slice(E::as_bytes(s_gate));
    let bgh = client.create_from_slice(E::as_bytes(b_gate));
    let wuh = client.create_from_slice(u32::as_bytes(w_up));
    let suh = client.create_from_slice(E::as_bytes(s_up));
    let buh = client.create_from_slice(E::as_bytes(b_up));
    let offh = client.create_from_slice(u32::as_bytes(offsets));
    let rowh = client.create_from_slice(u32::as_bytes(rowids));
    let out_len = num_tokens * topk * n;
    let outh = client.create_from_slice(E::as_bytes(&vec![E::default(); out_len]));
    let meta = [
        num_experts as u32,
        n as u32,
        k as u32,
        topk as u32,
        group_size as u32,
        bits as u32,
        act_mode,
    ];
    let metah = client.create_from_slice(u32::as_bytes(&meta));
    let grid = Grid::Static((n as u32).div_ceil(4), num_experts as u32, 1);
    unsafe {
        moe_afq_gate_up_silu::launch_unchecked::<E, R>(
            client,
            grid,
            Block::new_1d(128),
            ArrayArg::from_raw_parts(xh, x.len()),
            ArrayArg::from_raw_parts(wgh, w_gate.len()),
            ArrayArg::from_raw_parts(sgh, s_gate.len()),
            ArrayArg::from_raw_parts(bgh, b_gate.len()),
            ArrayArg::from_raw_parts(wuh, w_up.len()),
            ArrayArg::from_raw_parts(suh, s_up.len()),
            ArrayArg::from_raw_parts(buh, b_up.len()),
            ArrayArg::from_raw_parts(offh, offsets.len()),
            ArrayArg::from_raw_parts(rowh, rowids.len()),
            ArrayArg::from_raw_parts(outh.clone(), out_len),
            ArrayArg::from_raw_parts(metah, meta.len()),
        );
    }
    let bytes = client.read_one(outh).unwrap();
    E::from_bytes(&bytes).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn moe_afq_down_weighted_run_as<E: Float + CubeElement + Default, R: Runtime>(
    client: &ComputeClient<R>,
    act: &[E],
    w_down: &[u32],
    s_down: &[E],
    b_down: &[E],
    ids: &[u32],
    weights: &[f32],
    shared: &[E],
    num_tokens: usize,
    n: usize,
    k: usize,
    topk: usize,
    group_size: usize,
    bits: usize,
    has_shared: bool,
) -> Vec<E> {
    let ah = client.create_from_slice(E::as_bytes(act));
    let wdh = client.create_from_slice(u32::as_bytes(w_down));
    let sdh = client.create_from_slice(E::as_bytes(s_down));
    let bdh = client.create_from_slice(E::as_bytes(b_down));
    let idh = client.create_from_slice(u32::as_bytes(ids));
    let wh = client.create_from_slice(f32::as_bytes(weights));
    let sh = client.create_from_slice(E::as_bytes(shared));
    let out_len = num_tokens * n;
    let outh = client.create_from_slice(E::as_bytes(&vec![E::default(); out_len]));
    let meta = [
        num_tokens as u32,
        n as u32,
        k as u32,
        topk as u32,
        group_size as u32,
        bits as u32,
        u32::from(has_shared),
    ];
    let metah = client.create_from_slice(u32::as_bytes(&meta));
    let grid = Grid::Static((n as u32).div_ceil(4), num_tokens as u32, 1);
    unsafe {
        moe_afq_down_weighted::launch_unchecked::<E, R>(
            client,
            grid,
            Block::new_1d(128),
            ArrayArg::from_raw_parts(ah, act.len()),
            ArrayArg::from_raw_parts(wdh, w_down.len()),
            ArrayArg::from_raw_parts(sdh, s_down.len()),
            ArrayArg::from_raw_parts(bdh, b_down.len()),
            ArrayArg::from_raw_parts(idh, ids.len()),
            ArrayArg::from_raw_parts(wh, weights.len()),
            ArrayArg::from_raw_parts(sh, shared.len()),
            ArrayArg::from_raw_parts(outh.clone(), out_len),
            ArrayArg::from_raw_parts(metah, meta.len()),
        );
    }
    let bytes = client.read_one(outh).unwrap();
    E::from_bytes(&bytes).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn moe_afq_grouped_proj_run_as<E: Float + CubeElement + Default, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[E],
    w_q: &[u32],
    scales: &[E],
    biases: &[E],
    offsets: &[u32],
    rowids: &[u32],
    num_experts: usize,
    n: usize,
    k: usize,
    num_tokens: usize,
    topk: usize,
    group_size: usize,
    bits: usize,
    x_has_slot: bool,
) -> Vec<E> {
    let xh = client.create_from_slice(E::as_bytes(x));
    let wqh = client.create_from_slice(u32::as_bytes(w_q));
    let sh = client.create_from_slice(E::as_bytes(scales));
    let bh = client.create_from_slice(E::as_bytes(biases));
    let offh = client.create_from_slice(u32::as_bytes(offsets));
    let rowh = client.create_from_slice(u32::as_bytes(rowids));
    let out_len = num_tokens * topk * n;
    let outh = client.create_from_slice(E::as_bytes(&vec![E::default(); out_len]));
    let meta = [
        num_experts as u32,
        n as u32,
        k as u32,
        topk as u32,
        group_size as u32,
        bits as u32,
        u32::from(x_has_slot),
    ];
    let metah = client.create_from_slice(u32::as_bytes(&meta));
    let grid = Grid::Static((n as u32).div_ceil(4), num_experts as u32, 1);
    unsafe {
        moe_afq_grouped_proj::launch_unchecked::<E, R>(
            client,
            grid,
            Block::new_1d(128),
            ArrayArg::from_raw_parts(xh, x.len()),
            ArrayArg::from_raw_parts(wqh, w_q.len()),
            ArrayArg::from_raw_parts(sh, scales.len()),
            ArrayArg::from_raw_parts(bh, biases.len()),
            ArrayArg::from_raw_parts(offh, offsets.len()),
            ArrayArg::from_raw_parts(rowh, rowids.len()),
            ArrayArg::from_raw_parts(outh.clone(), out_len),
            ArrayArg::from_raw_parts(metah, meta.len()),
        );
    }
    let bytes = client.read_one(outh).unwrap();
    E::from_bytes(&bytes).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_pq2_0_run_as<E: Float + CubeElement + Default, R: Runtime>(
    client: &ComputeClient<R>,
    wq: &[u32],
    x: &[E],
    offsets: &[u32],
    rowids: &[u32],
    num_experts: usize,
    n: usize,
    k: usize,
    num_tokens: usize,
    topk: usize,
    x_has_slot: bool,
) -> Vec<E> {
    let wqh = client.create_from_slice(u32::as_bytes(wq));
    let xh = client.create_from_slice(E::as_bytes(x));
    let offh = client.create_from_slice(u32::as_bytes(offsets));
    let rowh = client.create_from_slice(u32::as_bytes(rowids));
    let out_len = num_tokens * topk * n;
    let outh = client.create_from_slice(E::as_bytes(&vec![E::default(); out_len]));
    let meta = [
        num_experts as u32,
        n as u32,
        k as u32,
        topk as u32,
        u32::from(x_has_slot),
    ];
    let metah = client.create_from_slice(u32::as_bytes(&meta));
    let grid = Grid::Static((n as u32).div_ceil(4), num_experts as u32, 1);
    unsafe {
        moe_grouped_pq2_0::launch_unchecked::<E, R>(
            client,
            grid,
            Block::new_1d(128),
            ArrayArg::from_raw_parts(wqh, wq.len()),
            ArrayArg::from_raw_parts(xh, x.len()),
            ArrayArg::from_raw_parts(offh, offsets.len()),
            ArrayArg::from_raw_parts(rowh, rowids.len()),
            ArrayArg::from_raw_parts(outh.clone(), out_len),
            ArrayArg::from_raw_parts(metah, meta.len()),
        );
    }
    let bytes = client.read_one(outh).unwrap();
    E::from_bytes(&bytes).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_q4k_run_as<E: Float + CubeElement + Default, R: Runtime>(
    client: &ComputeClient<R>,
    wq: &[u32],
    x: &[E],
    offsets: &[u32],
    rowids: &[u32],
    num_experts: usize,
    n: usize,
    k: usize,
    num_tokens: usize,
    topk: usize,
    x_has_slot: bool,
) -> Vec<E> {
    let wqh = client.create_from_slice(u32::as_bytes(wq));
    let xh = client.create_from_slice(E::as_bytes(x));
    let offh = client.create_from_slice(u32::as_bytes(offsets));
    let rowh = client.create_from_slice(u32::as_bytes(rowids));
    let out_len = num_tokens * topk * n;
    let outh = client.create_from_slice(E::as_bytes(&vec![E::default(); out_len]));
    let meta = [
        num_experts as u32,
        n as u32,
        k as u32,
        topk as u32,
        u32::from(x_has_slot),
    ];
    let metah = client.create_from_slice(u32::as_bytes(&meta));
    let grid = Grid::Static((n as u32).div_ceil(4), num_experts as u32, 1);
    unsafe {
        moe_grouped_q4k::launch_unchecked::<E, R>(
            client,
            grid,
            Block::new_1d(128),
            ArrayArg::from_raw_parts(wqh, wq.len()),
            ArrayArg::from_raw_parts(xh, x.len()),
            ArrayArg::from_raw_parts(offh, offsets.len()),
            ArrayArg::from_raw_parts(rowh, rowids.len()),
            ArrayArg::from_raw_parts(outh.clone(), out_len),
            ArrayArg::from_raw_parts(metah, meta.len()),
        );
    }
    let bytes = client.read_one(outh).unwrap();
    E::from_bytes(&bytes).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn moe_mxfp4_grouped_proj_run_as<E: Float + CubeElement + Default, R: Runtime>(
    client: &ComputeClient<R>,
    w_fp4: &[u32],
    scales_e8m0: &[u32],
    x: &[E],
    offsets: &[u32],
    rowids: &[u32],
    num_experts: usize,
    n: usize,
    k: usize,
    num_tokens: usize,
    topk: usize,
    x_has_slot: bool,
) -> Vec<E> {
    let wfh = client.create_from_slice(u32::as_bytes(w_fp4));
    let sch = client.create_from_slice(u32::as_bytes(scales_e8m0));
    let xh = client.create_from_slice(E::as_bytes(x));
    let offh = client.create_from_slice(u32::as_bytes(offsets));
    let rowh = client.create_from_slice(u32::as_bytes(rowids));
    let out_len = num_tokens * topk * n;
    let outh = client.create_from_slice(E::as_bytes(&vec![E::default(); out_len]));
    let meta = [
        num_experts as u32,
        n as u32,
        k as u32,
        topk as u32,
        u32::from(x_has_slot),
    ];
    let metah = client.create_from_slice(u32::as_bytes(&meta));
    let grid = Grid::Static((n as u32).div_ceil(4), num_experts as u32, 1);
    unsafe {
        moe_mxfp4_grouped_proj::launch_unchecked::<E, R>(
            client,
            grid,
            Block::new_1d(128),
            ArrayArg::from_raw_parts(wfh, w_fp4.len()),
            ArrayArg::from_raw_parts(sch, scales_e8m0.len()),
            ArrayArg::from_raw_parts(xh, x.len()),
            ArrayArg::from_raw_parts(offh, offsets.len()),
            ArrayArg::from_raw_parts(rowh, rowids.len()),
            ArrayArg::from_raw_parts(outh.clone(), out_len),
            ArrayArg::from_raw_parts(metah, meta.len()),
        );
    }
    let bytes = client.read_one(outh).unwrap();
    E::from_bytes(&bytes).to_vec()
}

// =================================================================================================
// CPU reference helpers and bit-exact / tolerance tests
// =================================================================================================

/// Pack integer AFQ codes `[rows, k]` (`0..(1<<bits)`) into little-endian `u32` words matching
/// `hanzo_quant::afq::ops`.
pub fn afq_pack_u32(codes: &[u32], rows: usize, k: usize, bits: usize) -> Vec<u32> {
    assert_eq!(codes.len(), rows * k);
    assert!((k * bits).is_multiple_of(32));
    let k_packed = (k * bits) / 32;
    let mask = (1u32 << bits) - 1;
    let mut out = vec![0u32; rows * k_packed];
    for r in 0..rows {
        for j in 0..k {
            let q = codes[r * k + j] & mask;
            let bit_off = j * bits;
            let w = bit_off / 32;
            let sh = bit_off % 32;
            out[r * k_packed + w] |= q << sh;
            if sh + bits > 32 {
                out[r * k_packed + w + 1] |= q >> (32 - sh);
            }
        }
    }
    out
}

/// Build canonical CSR `(offsets, rowids)` from `[T, topk]` expert IDs (CPU mirror of `moe_bin_*`).
pub fn build_csr_bins_cpu(ids: &[u32], num_experts: usize, topk: usize) -> (Vec<u32>, Vec<u32>) {
    let total = ids.len();
    assert!(total.is_multiple_of(topk));
    let mut counts = vec![0u32; num_experts];
    for &e in ids {
        counts[e as usize] += 1;
    }
    let mut offsets = vec![0u32; num_experts + 1];
    for e in 0..num_experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut cursor = offsets[..num_experts].to_vec();
    let mut rowids = vec![0u32; total * 2];
    for (idx, &e) in ids.iter().enumerate() {
        let pos = cursor[e as usize] as usize;
        cursor[e as usize] += 1;
        rowids[pos * 2] = (idx % topk) as u32;
        rowids[pos * 2 + 1] = (idx / topk) as u32;
    }
    (offsets, rowids)
}

#[cfg(all(test, any(feature = "cuda", feature = "cpu")))]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    type TestRuntime = cubecl::cuda::CudaRuntime;
    #[cfg(all(not(feature = "cuda"), feature = "cpu"))]
    type TestRuntime = cubecl::cpu::TestRuntime;

    fn test_client() -> ComputeClient<TestRuntime> {
        #[cfg(feature = "cuda")]
        {
            cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0))
        }
        #[cfg(all(not(feature = "cuda"), feature = "cpu"))]
        {
            cubecl::cpu::TestRuntime::client(&cubecl::cpu::CpuDevice)
        }
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    fn rand_f32(seed: &mut u64) -> f32 {
        let u = ((lcg(seed) >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn afq_dequant_cpu(
        wq: &[u32],
        scales: &[f32],
        biases: &[f32],
        rows: usize,
        k: usize,
        gs: usize,
        bits: usize,
    ) -> Vec<f32> {
        let kp = (k * bits) / 32;
        let gpr = k / gs;
        let mask = (1u32 << bits) - 1;
        let mut out = vec![0.0f32; rows * k];
        for r in 0..rows {
            for j in 0..k {
                let bit_off = j * bits;
                let w = bit_off / 32;
                let sh = bit_off % 32;
                let mut q = (wq[r * kp + w] >> sh) & mask;
                if sh + bits > 32 {
                    q |= (wq[r * kp + w + 1] << (32 - sh)) & mask;
                }
                let g = j / gs;
                out[r * k + j] = biases[r * gpr + g] + (q as f32) * scales[r * gpr + g];
            }
        }
        out
    }

    #[test]
    fn cpu_afq_gate_up_down_and_grouped_match_reference_all_bit_widths() {
        let client = test_client();
        let mut seed = 0x5EED_AF01u64;
        let num_experts = 6usize;
        let num_tokens = 9usize; // exercises empty expert, BM=4 full tiles, and ragged tail
        let topk = 2usize;
        let n = 11usize; // non-multiple of 4 exercises safe_col clamp
        let k = 128usize;

        // Deliberately leave expert 3 empty and pack >= 5 tokens onto expert 1.
        let mut ids = Vec::with_capacity(num_tokens * topk);
        for t in 0..num_tokens {
            let e0 = if t < 5 { 1u32 } else { (t % 5) as u32 };
            let e0 = if e0 == 3 { 4 } else { e0 };
            let e1 = if e0 == 1 { 2 } else { 1 };
            ids.push(e0);
            ids.push(e1);
        }
        let (offsets, rowids) = build_csr_bins_cpu(&ids, num_experts, topk);

        let x: Vec<f32> = (0..num_tokens * k)
            .map(|_| rand_f32(&mut seed) * 0.5)
            .collect();
        let weights: Vec<f32> = (0..num_tokens * topk)
            .map(|i| if i % 2 == 0 { 0.65 } else { 0.35 })
            .collect();
        let shared: Vec<f32> = (0..num_tokens * n)
            .map(|_| rand_f32(&mut seed) * 0.2)
            .collect();

        for &(bits, gs) in &[(2usize, 32usize), (3, 64), (4, 64), (6, 32), (8, 128)] {
            let rows = num_experts * n;
            let gpr = k / gs;
            let mask = (1u32 << bits) - 1;
            let cg: Vec<u32> = (0..rows * k)
                .map(|_| (lcg(&mut seed) as u32) & mask)
                .collect();
            let cu: Vec<u32> = (0..rows * k)
                .map(|_| (lcg(&mut seed) as u32) & mask)
                .collect();
            let wg = afq_pack_u32(&cg, rows, k, bits);
            let wu = afq_pack_u32(&cu, rows, k, bits);
            let sg: Vec<f32> = (0..rows * gpr).map(|_| rand_f32(&mut seed) * 0.1).collect();
            let bg: Vec<f32> = (0..rows * gpr)
                .map(|_| rand_f32(&mut seed) * 0.05)
                .collect();
            let su: Vec<f32> = (0..rows * gpr).map(|_| rand_f32(&mut seed) * 0.1).collect();
            let bu: Vec<f32> = (0..rows * gpr)
                .map(|_| rand_f32(&mut seed) * 0.05)
                .collect();

            let wg_ref = afq_dequant_cpu(&wg, &sg, &bg, rows, k, gs, bits);
            let wu_ref = afq_dequant_cpu(&wu, &su, &bu, rows, k, gs, bits);

            let got = moe_afq_gate_up_silu_run_as::<f32, TestRuntime>(
                &client,
                &x,
                &wg,
                &sg,
                &bg,
                &wu,
                &su,
                &bu,
                &offsets,
                &rowids,
                num_experts,
                n,
                k,
                num_tokens,
                topk,
                gs,
                bits,
                0,
            );
            let mut max_err = 0.0f32;
            for t in 0..num_tokens {
                for sl in 0..topk {
                    let e = ids[t * topk + sl] as usize;
                    for c in 0..n {
                        let mut g_acc = 0.0f32;
                        let mut u_acc = 0.0f32;
                        for j in 0..k {
                            let xv = x[t * k + j];
                            g_acc += wg_ref[(e * n + c) * k + j] * xv;
                            u_acc += wu_ref[(e * n + c) * k + j] * xv;
                        }
                        let want = (g_acc / (1.0 + (-g_acc).exp())) * u_acc;
                        let err = (got[(t * topk + sl) * n + c] - want).abs() / want.abs().max(1.0);
                        max_err = max_err.max(err);
                    }
                }
            }
            assert!(
                max_err < 5e-5,
                "moe_afq_gate_up_silu bits={bits} gs={gs}: max_rel_err={max_err}"
            );

            // Also verify moe_afq_grouped_proj (x_has_slot=false) and moe_afq_down_weighted (with shared)
            let proj_got = moe_afq_grouped_proj_run_as::<f32, TestRuntime>(
                &client,
                &x,
                &wg,
                &sg,
                &bg,
                &offsets,
                &rowids,
                num_experts,
                n,
                k,
                num_tokens,
                topk,
                gs,
                bits,
                false,
            );
            let act_slots: Vec<f32> = (0..num_tokens * topk * k)
                .map(|_| rand_f32(&mut seed) * 0.4)
                .collect();
            let down_got = moe_afq_down_weighted_run_as::<f32, TestRuntime>(
                &client, &act_slots, &wg, &sg, &bg, &ids, &weights, &shared, num_tokens, n, k,
                topk, gs, bits, true,
            );
            let mut proj_err = 0.0f32;
            let mut down_err = 0.0f32;
            for t in 0..num_tokens {
                for c in 0..n {
                    let mut want_down = shared[t * n + c];
                    for sl in 0..topk {
                        let e = ids[t * topk + sl] as usize;
                        let mut p_acc = 0.0f32;
                        let mut d_acc = 0.0f32;
                        for j in 0..k {
                            let wv = wg_ref[(e * n + c) * k + j];
                            p_acc += wv * x[t * k + j];
                            d_acc += wv * act_slots[(t * topk + sl) * k + j];
                        }
                        proj_err = proj_err.max(
                            (proj_got[(t * topk + sl) * n + c] - p_acc).abs()
                                / p_acc.abs().max(1.0),
                        );
                        want_down += weights[t * topk + sl] * d_acc;
                    }
                    down_err = down_err
                        .max((down_got[t * n + c] - want_down).abs() / want_down.abs().max(1.0));
                }
            }
            assert!(
                proj_err < 5e-5,
                "moe_afq_grouped_proj bits={bits}: {proj_err}"
            );
            assert!(
                down_err < 5e-5,
                "moe_afq_down_weighted bits={bits}: {down_err}"
            );
        }
    }

    #[test]
    fn cpu_grouped_pq2_q4k_and_mxfp4_match_references() {
        let client = test_client();
        let mut seed = 0xBEEF_9001u64;
        let num_experts = 4usize;
        let num_tokens = 7usize;
        let topk = 2usize;
        let n = 7usize;
        let k = 256usize;
        let ids: Vec<u32> = (0..num_tokens * topk)
            .map(|i| if i % 3 == 0 { 0 } else { ((i % 3) + 1) as u32 })
            .collect();
        let (offsets, rowids) = build_csr_bins_cpu(&ids, num_experts, topk);
        let x: Vec<f32> = (0..num_tokens * k)
            .map(|_| rand_f32(&mut seed) * 0.5)
            .collect();

        // 1. PQ2_0 ternary
        let (pq_codes, pq_d) = crate::ternary::pq2_0_synth(num_experts * n, k, 42);
        let pq_words = crate::ternary::pq2_0_gguf_words(&crate::ternary::pq2_0_gguf_bytes(
            &pq_codes,
            &pq_d,
            num_experts * n,
            k,
        ));
        let pq_got = moe_grouped_pq2_0_run_as::<f32, TestRuntime>(
            &client,
            &pq_words,
            &x,
            &offsets,
            &rowids,
            num_experts,
            n,
            k,
            num_tokens,
            topk,
            false,
        );
        let mut pq_err = 0.0f32;
        for t in 0..num_tokens {
            for sl in 0..topk {
                let e = ids[t * topk + sl] as usize;
                for c in 0..n {
                    let row = e * n + c;
                    let mut want = 0.0f32;
                    for j in 0..k {
                        let d = half::f16::from_f32(pq_d[row * (k / 128) + j / 128]).to_f32();
                        let wv = d * (pq_codes[row * k + j] as f32 - 1.0);
                        want += wv * x[t * k + j];
                    }
                    pq_err = pq_err.max((pq_got[(t * topk + sl) * n + c] - want).abs());
                }
            }
        }
        assert!(pq_err < 1e-4, "moe_grouped_pq2_0 err={pq_err}");

        // 2. Q4_K GGUF
        let (wqs, wsc, wd, wdm, _) = crate::quant::gen_q4k(num_experts * n, k);
        let q4_words = crate::quant::pack_q4k(&wqs, &wsc, &wd, &wdm);
        let q4_got = moe_grouped_q4k_run_as::<f32, TestRuntime>(
            &client,
            &q4_words,
            &x,
            &offsets,
            &rowids,
            num_experts,
            n,
            k,
            num_tokens,
            topk,
            false,
        );
        let mut q4_err = 0.0f32;
        for t in 0..num_tokens {
            for sl in 0..topk {
                let e = ids[t * topk + sl] as usize;
                let row0 = e * n;
                let nblocks = k / 256;
                let ref_e = crate::quant::matvec_q4k_ref(
                    &wqs[row0 * nblocks * 32..(row0 + n) * nblocks * 32],
                    &wsc[row0 * nblocks * 3..(row0 + n) * nblocks * 3],
                    &wd[row0 * nblocks..(row0 + n) * nblocks],
                    &wdm[row0 * nblocks..(row0 + n) * nblocks],
                    &x[t * k..(t + 1) * k],
                    n,
                    k,
                );
                for c in 0..n {
                    q4_err = q4_err.max((q4_got[(t * topk + sl) * n + c] - ref_e[c]).abs());
                }
            }
        }
        assert!(q4_err < 1e-4, "moe_grouped_q4k err={q4_err}");

        // 3. OCP MXFP4 (E2M1 + E8M0)
        const LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let rows = num_experts * n;
        let mut w_fp4 = vec![0u32; rows * (k / 8)];
        let mut s_bytes = vec![0u8; rows * (k / 32)];
        for w in &mut w_fp4 {
            *w = lcg(&mut seed) as u32;
        }
        for b in &mut s_bytes {
            *b = 124 + ((lcg(&mut seed) % 7) as u8); // scales 2^-3 .. 2^+3
        }
        let mut s_u32 = vec![0u32; s_bytes.len().div_ceil(4)];
        for (i, &b) in s_bytes.iter().enumerate() {
            s_u32[i / 4] |= (b as u32) << ((i % 4) * 8);
        }
        let fp4_got = moe_mxfp4_grouped_proj_run_as::<f32, TestRuntime>(
            &client,
            &w_fp4,
            &s_u32,
            &x,
            &offsets,
            &rowids,
            num_experts,
            n,
            k,
            num_tokens,
            topk,
            false,
        );
        let mut fp4_err = 0.0f32;
        for t in 0..num_tokens {
            for sl in 0..topk {
                let e = ids[t * topk + sl] as usize;
                for c in 0..n {
                    let row = e * n + c;
                    let mut want = 0.0f32;
                    for j in 0..k {
                        let eb = s_bytes[row * (k / 32) + j / 32] as u32;
                        let sc = f32::from_bits(eb << 23);
                        let word = w_fp4[row * (k / 8) + j / 8];
                        let nib = ((word >> ((j % 8) * 4)) & 0xF) as usize;
                        want += sc * LUT[nib] * x[t * k + j];
                    }
                    fp4_err = fp4_err.max((fp4_got[(t * topk + sl) * n + c] - want).abs());
                }
            }
        }
        assert!(fp4_err < 1e-4, "moe_mxfp4_grouped_proj err={fp4_err}");
    }
}
