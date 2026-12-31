//! Canonical Hanzo Kernels DSL for Qwen4 / Zen 7 Per-Layer Embeddings (PLE),
//! N-gram rolling hashing, fused gated injection + dilated depthwise conv, and
//! EngramEdit / MoDE versioned sparse-memory overlays.
//!
//! One canonical numerical algorithm per operator lowered via `kernel-gen` to Metal MSL,
//! CUDA, ROCm HIP, and Vulkan SPIR-V (Wave32 + Wave64).

#![allow(clippy::too_many_arguments)]

use crate::prelude::*;

const OVERLAY_EMPTY_KEY: u32 = 0xffff_ffffu32;
const OVERLAY_MAX_PROBES: usize = 16;

/// Exact low 32 bits of `u64::from(a) * ((u64::from(b_hi) << 32) | u64::from(b_lo))`.
#[cube]
fn mul_u32_u64_lo(a: u32, b_lo: u32) -> u32 {
    let a_lo = a & 0xffffu32;
    let a_hi = a >> 16u32;
    let m_lo = b_lo & 0xffffu32;
    let m_hi = b_lo >> 16u32;
    let p0 = a_lo * m_lo;
    let p1 = a_lo * m_hi;
    let p2 = a_hi * m_lo;
    let mid = (p0 >> 16u32) + (p1 & 0xffffu32) + (p2 & 0xffffu32);
    (p0 & 0xffffu32) | ((mid & 0xffffu32) << 16u32)
}

/// Exact high 32 bits of `u64::from(a) * ((u64::from(b_hi) << 32) | u64::from(b_lo))`.
#[cube]
fn mul_u32_u64_hi(a: u32, b_lo: u32, b_hi: u32) -> u32 {
    let a_lo = a & 0xffffu32;
    let a_hi = a >> 16u32;
    let m_lo = b_lo & 0xffffu32;
    let m_hi = b_lo >> 16u32;
    let p0 = a_lo * m_lo;
    let p1 = a_lo * m_hi;
    let p2 = a_hi * m_lo;
    let p3 = a_hi * m_hi;
    let mid = (p0 >> 16u32) + (p1 & 0xffffu32) + (p2 & 0xffffu32);
    (mid >> 16u32) + (p1 >> 16u32) + (p2 >> 16u32) + p3 + a * b_hi
}

/// Exact `((u64::from(hi) << 32) | u64::from(lo)) % u64::from(d)` in pure `u32` arithmetic,
/// valid for all `0 < d <= u32::MAX` without `Int64` capability.
#[cube]
fn mod_u64_u32(hi: u32, lo: u32, d: u32) -> u32 {
    let mut r = hi % d;
    for b in 0..32u32 {
        let bit = (lo >> (31u32 - b)) & 1u32;
        let msb = (r >> 31u32) != 0u32;
        let r2 = (r << 1u32) | bit;
        if msb || r2 >= d {
            r = r2 - d;
        } else {
            r = r2;
        }
    }
    r
}

/// Canonical DSL `ple_ngram_hash`: batched device-side N-gram rolling hash matching
/// `hanzo-engine`'s `Hash::rows` bit-for-bit without 64-bit GPU integer requirements.
///
/// - `seq`: `[batch, span + seq_len]` (`u32`, where `span = order - 1`, left-padded with `eos`)
/// - `mult_lo`, `mult_hi`: `[order]` (`u32`, low/high halves of 64-bit multipliers)
/// - `sizes`, `offsets`: `[(order - 1) * heads_per_ngram]` (`u32`, head prime sizes & global offsets)
/// - `rows_out`: `[batch, seq_len, (order - 1) * heads_per_ngram]` (`u32`)
/// - `dims`: `[batch, seq_len, order, heads_per_ngram, eos_token_id]`
///
/// Grid: `(ceil(batch * seq_len / 256), 1, 1)`, Block: `(256, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn ple_ngram_hash(
    seq: &Array<u32>,
    mult_lo: &Array<u32>,
    mult_hi: &Array<u32>,
    sizes: &Array<u32>,
    offsets: &Array<u32>,
    rows_out: &mut Array<u32>,
    dims: &Array<u32>,
) {
    let batch = dims[0] as usize;
    let seq_len = dims[1] as usize;
    let order = dims[2] as usize;
    let heads = dims[3] as usize;
    let eos = dims[4];

    let total_tokens = batch * seq_len;
    let idx = ABSOLUTE_POS;
    if idx >= total_tokens {
        terminate!();
    }

    let b = idx / seq_len;
    let t = idx % seq_len;
    let span = order - 1usize;
    let total_heads = span * heads;
    let seq_stride = span + seq_len;
    let seq_base = b * seq_stride;
    let pos = span + t;

    let cur = seq[seq_base + pos];
    let mut mix_lo = mul_u32_u64_lo(cur, mult_lo[0]);
    let mut mix_hi = mul_u32_u64_hi(cur, mult_lo[0], mult_hi[0]);
    let mut cut = false;

    let out_base = idx * total_heads;
    for n in 2..=order {
        let back = seq[seq_base + pos + 1usize - n];
        let eff = if cut { eos } else { back };
        let m_idx = n - 1usize;
        let p_lo = mul_u32_u64_lo(eff, mult_lo[m_idx]);
        let p_hi = mul_u32_u64_hi(eff, mult_lo[m_idx], mult_hi[m_idx]);
        mix_lo ^= p_lo;
        mix_hi ^= p_hi;
        if back == eos {
            cut = true;
        }
        let h_start = (n - 2usize) * heads;
        let h_end = (n - 1usize) * heads;
        for h in h_start..h_end {
            let rem = mod_u64_u32(mix_hi, mix_lo, sizes[h]);
            rows_out[out_base + h] = rem + offsets[h];
        }
    }
}

/// Shared-memory 256-thread sum reduction (Wave32 & Wave64 safe).
#[cube]
fn reduce_sum_256(smem: &mut SharedMemory<f32>, tid: usize, val: f32) -> f32 {
    smem[tid] = val;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride >>= 1usize;
    }
    smem[0]
}

/// Canonical DSL `ple_gate_norm`: fuses Qwen4 / Zen 7 PLE per-stream RMSNorm(x), RMSNorm(key),
/// scaled dot-product gate `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, gated value `gv = gate * value`,
/// and post-gate RMSNorm (`u = rms_norm(gv) * norm_conv`) into a single GPU launch.
///
/// - `x`, `key`: `[tokens, n_streams, hidden]` (`F`)
/// - `value`: `[tokens, hidden]` (`F`)
/// - `norm_query`, `norm_key`, `norm_conv`: `[n_streams, hidden]` (`f32`)
/// - `gv_out`, `u_out`: `[tokens, n_streams, hidden]` (`F`)
/// - `cfg`: `[eps]` (`f32`)
/// - `dims`: `[tokens, n_streams, hidden]` (`u32`)
///
/// Grid: `(tokens * n_streams, 1, 1)`, Block: `(256, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn ple_gate_norm<F: Float>(
    x: &Array<F>,
    key: &Array<F>,
    value: &Array<F>,
    norm_query: &Array<f32>,
    norm_key: &Array<f32>,
    norm_conv: &Array<f32>,
    gv_out: &mut Array<F>,
    u_out: &mut Array<F>,
    cfg: &Array<f32>,
    dims: &Array<u32>,
) {
    let tokens = dims[0] as usize;
    let n_streams = dims[1] as usize;
    let hidden = dims[2] as usize;
    let eps = cfg[0];

    let row = CUBE_POS_X as usize;
    let total_rows = tokens * n_streams;
    if row >= total_rows {
        terminate!();
    }

    let tid = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let tok = row / n_streams;
    let stream = row % n_streams;
    let row_base = row * hidden;
    let w_base = stream * hidden;
    let v_base = tok * hidden;

    let mut s_a = SharedMemory::<f32>::new(256usize);
    let mut s_b = SharedMemory::<f32>::new(256usize);

    // Pass 1: simultaneous sum-of-squares for x and key.
    let mut sq_q = 0.0f32;
    let mut sq_k = 0.0f32;
    let mut c = tid;
    while c < hidden {
        let qv = f32::cast_from(x[row_base + c]);
        let kv = f32::cast_from(key[row_base + c]);
        sq_q += qv * qv;
        sq_k += kv * kv;
        c += step;
    }
    let inv_h = 1.0f32 / f32::cast_from(hidden as u32);
    let sum_q = reduce_sum_256(&mut s_a, tid, sq_q);
    let sum_k = reduce_sum_256(&mut s_b, tid, sq_k);
    let rstd_q = 1.0f32 / (sum_q * inv_h + eps).sqrt();
    let rstd_k = 1.0f32 / (sum_k * inv_h + eps).sqrt();

    // Pass 2: dot product of normed query & normed key -> signed-sqrt sigmoid gate.
    let mut dot_part = 0.0f32;
    let mut c2 = tid;
    while c2 < hidden {
        let qn = f32::cast_from(x[row_base + c2]) * rstd_q * norm_query[w_base + c2];
        let kn = f32::cast_from(key[row_base + c2]) * rstd_k * norm_key[w_base + c2];
        dot_part += qn * kn;
        c2 += step;
    }
    let dot_sum = reduce_sum_256(&mut s_a, tid, dot_part);
    let score = dot_sum * inv_h.sqrt();
    let abs_s = if score < 0.0f32 { -score } else { score };
    let mut clamped = f32::new(1e-6f32);
    if abs_s > 1e-6f32 {
        clamped = abs_s;
    }
    let mut sign = f32::new(0.0f32);
    if score > 0.0f32 {
        sign = f32::new(1.0f32);
    } else if score < 0.0f32 {
        sign = f32::new(-1.0f32);
    }
    let signed_sqrt = sign * clamped.sqrt();
    let gate = 1.0f32 / (1.0f32 + (-signed_sqrt).exp());

    // Pass 3: sum-of-squares of unrounded `gate * value`, matching ngram.rs:797-801.
    let mut sq_gv = 0.0f32;
    let mut c3 = tid;
    while c3 < hidden {
        let gvf = gate * f32::cast_from(value[v_base + c3]);
        sq_gv += gvf * gvf;
        c3 += step;
    }
    let sum_gv = reduce_sum_256(&mut s_b, tid, sq_gv);
    let rstd_gv = 1.0f32 / (sum_gv * inv_h + eps).sqrt();

    // Pass 4: store rounded `gv` and normed `u`.
    let mut c4 = tid;
    while c4 < hidden {
        let gvf = gate * f32::cast_from(value[v_base + c4]);
        let gv_q = F::cast_from(gvf);
        gv_out[row_base + c4] = gv_q;
        let u_val = f32::cast_from(gv_q) * rstd_gv * norm_conv[w_base + c4];
        u_out[row_base + c4] = F::cast_from(u_val);
        c4 += step;
    }
}

/// Canonical DSL `ple_dilated_conv_silu_add`: fuses causal depthwise dilated conv1d
/// (`out_t = sum_j w_j * history[t + j * dilation]`), `silu`, residual add `gv + silu(conv)`,
/// trailing history update `state_out`, and optional per-step speculative conv trail recording.
///
/// - `u`, `gv`: `[batch, seq_len, channels]` (`F`)
/// - `conv_w`: `[channels, kernel]` (`F`)
/// - `state_in`, `state_out`: `[batch, channels, rows]` (`F`, `rows = (kernel - 1) * dilation`)
/// - `delta_out`: `[batch, seq_len, channels]` (`f32`)
/// - `trail_out`: `[seq_len, batch, channels, rows]` (`F`, only written when `record_trail != 0`)
/// - `dims`: `[batch, seq_len, channels, kernel, dilation, has_state, record_trail]`
///
/// Grid: `(ceil(batch * seq_len * channels / 256), 1, 1)`, Block: `(256, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn ple_dilated_conv_silu_add<F: Float>(
    u: &Array<F>,
    gv: &Array<F>,
    conv_w: &Array<F>,
    state_in: &Array<F>,
    state_out: &mut Array<F>,
    delta_out: &mut Array<f32>,
    trail_out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let batch = dims[0] as usize;
    let seq_len = dims[1] as usize;
    let channels = dims[2] as usize;
    let kernel = dims[3] as usize;
    let dilation = dims[4] as usize;
    let has_state = dims[5];
    let record_trail = dims[6];

    let total = batch * seq_len * channels;
    let idx = ABSOLUTE_POS;
    if idx >= total {
        terminate!();
    }

    let c = idx % channels;
    let bt = idx / channels;
    let t = bt % seq_len;
    let b = bt / seq_len;
    let rows = (kernel - 1usize) * dilation;
    let state_base = (b * channels + c) * rows;

    let mut acc = 0.0f32;
    for j in 0..kernel {
        let hist_pos = t + j * dilation;
        let mut h_val = f32::new(0.0f32);
        if hist_pos < rows {
            if has_state != 0u32 {
                h_val = f32::cast_from(state_in[state_base + hist_pos]);
            }
        } else {
            let u_t = hist_pos - rows;
            h_val = f32::cast_from(u[(b * seq_len + u_t) * channels + c]);
        }
        let w_val = f32::cast_from(conv_w[c * kernel + j]);
        acc += h_val * w_val;
    }

    // Match ngram.rs:846-847 rounding: round conv sum to F, then silu in f32, round to F, add gv.
    let conv_q = f32::cast_from(F::cast_from(acc));
    let silu_f = conv_q / (1.0f32 + (-conv_q).exp());
    let silu_q = f32::cast_from(F::cast_from(silu_f));
    let gv_f = f32::cast_from(gv[idx]);
    delta_out[idx] = gv_f + silu_q;

    // Update final conv_state on the last token of the chunk.
    if t + 1usize == seq_len {
        for r in 0..rows {
            let hist_pos = seq_len + r;
            let val = if hist_pos < rows {
                if has_state != 0u32 {
                    state_in[state_base + hist_pos]
                } else {
                    F::cast_from(0.0f32)
                }
            } else {
                let u_t = hist_pos - rows;
                u[(b * seq_len + u_t) * channels + c]
            };
            state_out[state_base + r] = val;
        }
    }

    // Record per-step conv state trail for transactional speculative rollback if requested.
    if record_trail != 0u32 {
        let trail_base = ((t * batch + b) * channels + c) * rows;
        let step_end = t + 1usize;
        for r in 0..rows {
            let hist_pos = step_end + r;
            let val = if hist_pos < rows {
                if has_state != 0u32 {
                    state_in[state_base + hist_pos]
                } else {
                    F::cast_from(0.0f32)
                }
            } else {
                let u_t = hist_pos - rows;
                u[(b * seq_len + u_t) * channels + c]
            };
            trail_out[trail_base + r] = val;
        }
    }
}

/// Bit-exact OCP FP8 E4M3FN byte decoder in pure `u32` + `f32` (0 ULP error for all 254 finite values).
#[cube]
fn decode_fp8_e4m3(byte: u32) -> f32 {
    let sign = (byte >> 7u32) & 1u32;
    let exp = (byte >> 3u32) & 0xfu32;
    let mant = byte & 0x7u32;
    let mut mag = f32::new(0.0f32);
    if exp == 0u32 {
        mag = f32::cast_from(mant) * 0.001953125f32;
    } else if exp != 15u32 || mant != 7u32 {
        let e = exp - 1u32;
        let mut p = f32::new(0.015625f32);
        if (e & 1u32) != 0u32 {
            p *= 2.0f32;
        }
        if (e & 2u32) != 0u32 {
            p *= 4.0f32;
        }
        if (e & 4u32) != 0u32 {
            p *= 16.0f32;
        }
        if (e & 8u32) != 0u32 {
            p *= 256.0f32;
        }
        mag = p * (1.0f32 + f32::cast_from(mant) * 0.125f32);
    }
    let mut res = mag;
    if sign != 0u32 {
        res = -mag;
    }
    res
}

/// Canonical DSL `ple_fp8_gather_overlay`: fused FP8 E4M3 PLE table gather + dequantization
/// with **EngramEdit / MoDE versioned sparse-memory overlay** (snapshot isolation via `pinned_rev`,
/// zero mutation/copy of the immutable base table).
///
/// - `row_ids`: `[num_lookups]` (`u32`, row index into `base_fp8_u32` & overlay key)
/// - `base_fp8_u32`: `[base_rows * width / 4]` (`u32`, 4 packed E4M3 bytes per word; `width % 4 == 0`)
/// - `overlay_keys`: `[overlay_cap]` (`u32`, `0xffff_ffff` = empty; `overlay_cap` power of 2)
/// - `overlay_revs`: `[overlay_cap]` (`u32`, monotone revision stamp per slot)
/// - `overlay_vals`: `[overlay_cap, width]` (`F`, edited sparse memory rows)
/// - `out`: `[num_lookups, width]` (`F`)
/// - `cfg`: `[scale]` (`f32`)
/// - `dims`: `[num_lookups, width, overlay_mask, pinned_rev, has_overlay]` (`u32`)
///
/// Grid: `(ceil(num_lookups * width / 256), 1, 1)`, Block: `(256, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn ple_fp8_gather_overlay<F: Float>(
    row_ids: &Array<u32>,
    base_fp8_u32: &Array<u32>,
    overlay_keys: &Array<u32>,
    overlay_revs: &Array<u32>,
    overlay_vals: &Array<F>,
    out: &mut Array<F>,
    cfg: &Array<f32>,
    dims: &Array<u32>,
) {
    let num_lookups = dims[0] as usize;
    let width = dims[1] as usize;
    let overlay_mask = dims[2];
    let pinned_rev = dims[3];
    let has_overlay = dims[4];
    let scale = cfg[0];

    let total = num_lookups * width;
    let idx = ABSOLUTE_POS;
    if idx >= total {
        terminate!();
    }

    let lookup = idx / width;
    let col = idx % width;
    let row_id = row_ids[lookup];

    let mut hit = false;
    let mut best_slot = 0usize;
    let mut best_rev = 0u32;

    if has_overlay != 0u32 {
        let mut slot = (row_id * 2654435761u32) & overlay_mask;
        let mut done = false;
        for _probe in 0..OVERLAY_MAX_PROBES {
            if !done {
                let k = overlay_keys[slot as usize];
                if k == OVERLAY_EMPTY_KEY {
                    done = true;
                } else {
                    if k == row_id {
                        let rev = overlay_revs[slot as usize];
                        if rev <= pinned_rev && (!hit || rev >= best_rev) {
                            hit = true;
                            best_slot = slot as usize;
                            best_rev = rev;
                        }
                    }
                    slot = (slot + 1u32) & overlay_mask;
                }
            }
        }
    }

    if hit {
        out[idx] = overlay_vals[best_slot * width + col];
    } else {
        let byte_idx = (row_id as usize) * width + col;
        let word = base_fp8_u32[byte_idx >> 2usize];
        let shift = ((byte_idx & 3usize) as u32) * 8u32;
        let byte = (word >> shift) & 0xffu32;
        out[idx] = F::cast_from(decode_fp8_e4m3(byte) * scale);
    }
}

// ===========================================================================
// Host launch wrappers (used by `kernel-gen` to lower & capture all 4 backends)
// ===========================================================================

pub fn ple_ngram_hash_run<R: Runtime>(
    client: &ComputeClient<R>,
    seq: &[u32],
    mult_lo: &[u32],
    mult_hi: &[u32],
    sizes: &[u32],
    offsets: &[u32],
    batch: usize,
    seq_len: usize,
    order: usize,
    heads: usize,
    eos: u32,
) -> Vec<u32> {
    let total_tokens = batch * seq_len;
    let total_heads = (order - 1) * heads;
    let sh = client.create_from_slice(u32::as_bytes(seq));
    let mlh = client.create_from_slice(u32::as_bytes(mult_lo));
    let mhh = client.create_from_slice(u32::as_bytes(mult_hi));
    let szh = client.create_from_slice(u32::as_bytes(sizes));
    let offh = client.create_from_slice(u32::as_bytes(offsets));
    let oh = client.empty(total_tokens * total_heads * 4);
    let dh = client.create_from_slice(u32::as_bytes(&[
        batch as u32,
        seq_len as u32,
        order as u32,
        heads as u32,
        eos,
    ]));
    let blocks = (total_tokens as u32).div_ceil(256).max(1);
    unsafe {
        ple_ngram_hash::launch_unchecked::<R>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(sh, seq.len()),
            ArrayArg::from_raw_parts(mlh, mult_lo.len()),
            ArrayArg::from_raw_parts(mhh, mult_hi.len()),
            ArrayArg::from_raw_parts(szh, sizes.len()),
            ArrayArg::from_raw_parts(offh, offsets.len()),
            ArrayArg::from_raw_parts(oh.clone(), total_tokens * total_heads),
            ArrayArg::from_raw_parts(dh, 5),
        );
    }
    u32::from_bytes(&client.read_one(oh).unwrap()).to_vec()
}

pub fn ple_gate_norm_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[F],
    key: &[F],
    value: &[F],
    norm_query: &[f32],
    norm_key: &[f32],
    norm_conv: &[f32],
    tokens: usize,
    n_streams: usize,
    hidden: usize,
    eps: f32,
) -> (Vec<F>, Vec<F>) {
    let total = tokens * n_streams * hidden;
    let xh = client.create_from_slice(F::as_bytes(x));
    let kh = client.create_from_slice(F::as_bytes(key));
    let vh = client.create_from_slice(F::as_bytes(value));
    let nqh = client.create_from_slice(f32::as_bytes(norm_query));
    let nkh = client.create_from_slice(f32::as_bytes(norm_key));
    let nch = client.create_from_slice(f32::as_bytes(norm_conv));
    let gvh = client.empty(total * core::mem::size_of::<F>());
    let uh = client.empty(total * core::mem::size_of::<F>());
    let cfgh = client.create_from_slice(f32::as_bytes(&[eps]));
    let dh = client.create_from_slice(u32::as_bytes(&[
        tokens as u32,
        n_streams as u32,
        hidden as u32,
    ]));
    unsafe {
        ple_gate_norm::launch_unchecked::<F, R>(
            client,
            CubeCount::Static((tokens * n_streams) as u32, 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(xh, total),
            ArrayArg::from_raw_parts(kh, total),
            ArrayArg::from_raw_parts(vh, tokens * hidden),
            ArrayArg::from_raw_parts(nqh, n_streams * hidden),
            ArrayArg::from_raw_parts(nkh, n_streams * hidden),
            ArrayArg::from_raw_parts(nch, n_streams * hidden),
            ArrayArg::from_raw_parts(gvh.clone(), total),
            ArrayArg::from_raw_parts(uh.clone(), total),
            ArrayArg::from_raw_parts(cfgh, 1),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    (
        F::from_bytes(&client.read_one(gvh).unwrap()).to_vec(),
        F::from_bytes(&client.read_one(uh).unwrap()).to_vec(),
    )
}

pub fn ple_dilated_conv_silu_add_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    u: &[F],
    gv: &[F],
    conv_w: &[F],
    state_in: &[F],
    batch: usize,
    seq_len: usize,
    channels: usize,
    kernel: usize,
    dilation: usize,
    has_state: bool,
    record_trail: bool,
) -> (Vec<f32>, Vec<F>, Vec<F>) {
    let total = batch * seq_len * channels;
    let rows = (kernel - 1) * dilation;
    let state_elems = (batch * channels * rows).max(1);
    let trail_elems = if record_trail {
        (seq_len * batch * channels * rows).max(1)
    } else {
        1
    };
    let uh = client.create_from_slice(F::as_bytes(u));
    let gvh = client.create_from_slice(F::as_bytes(gv));
    let wh = client.create_from_slice(F::as_bytes(conv_w));
    let sih = client.create_from_slice(F::as_bytes(state_in));
    let soh = client.empty(state_elems * core::mem::size_of::<F>());
    let doh = client.empty(total * 4);
    let toh = client.empty(trail_elems * core::mem::size_of::<F>());
    let dh = client.create_from_slice(u32::as_bytes(&[
        batch as u32,
        seq_len as u32,
        channels as u32,
        kernel as u32,
        dilation as u32,
        u32::from(has_state),
        u32::from(record_trail),
    ]));
    let blocks = (total as u32).div_ceil(256).max(1);
    unsafe {
        ple_dilated_conv_silu_add::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(uh, total),
            ArrayArg::from_raw_parts(gvh, total),
            ArrayArg::from_raw_parts(wh, channels * kernel),
            ArrayArg::from_raw_parts(sih, state_in.len()),
            ArrayArg::from_raw_parts(soh.clone(), state_elems),
            ArrayArg::from_raw_parts(doh.clone(), total),
            ArrayArg::from_raw_parts(toh.clone(), trail_elems),
            ArrayArg::from_raw_parts(dh, 7),
        );
    }
    (
        f32::from_bytes(&client.read_one(doh).unwrap()).to_vec(),
        F::from_bytes(&client.read_one(soh).unwrap()).to_vec(),
        F::from_bytes(&client.read_one(toh).unwrap()).to_vec(),
    )
}

pub fn ple_fp8_gather_overlay_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    row_ids: &[u32],
    base_fp8_u32: &[u32],
    overlay_keys: &[u32],
    overlay_revs: &[u32],
    overlay_vals: &[F],
    width: usize,
    scale: f32,
    pinned_rev: u32,
    has_overlay: bool,
) -> Vec<F> {
    let num_lookups = row_ids.len();
    let total = num_lookups * width;
    let mask = if has_overlay && !overlay_keys.is_empty() {
        (overlay_keys.len() as u32) - 1
    } else {
        0u32
    };
    let rh = client.create_from_slice(u32::as_bytes(row_ids));
    let bh = client.create_from_slice(u32::as_bytes(base_fp8_u32));
    let okh = client.create_from_slice(u32::as_bytes(overlay_keys));
    let orh = client.create_from_slice(u32::as_bytes(overlay_revs));
    let ovh = client.create_from_slice(F::as_bytes(overlay_vals));
    let oh = client.empty(total * core::mem::size_of::<F>());
    let cfgh = client.create_from_slice(f32::as_bytes(&[scale]));
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_lookups as u32,
        width as u32,
        mask,
        pinned_rev,
        u32::from(has_overlay),
    ]));
    let blocks = (total as u32).div_ceil(256).max(1);
    unsafe {
        ple_fp8_gather_overlay::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(rh, num_lookups),
            ArrayArg::from_raw_parts(bh, base_fp8_u32.len()),
            ArrayArg::from_raw_parts(okh, overlay_keys.len()),
            ArrayArg::from_raw_parts(orh, overlay_revs.len()),
            ArrayArg::from_raw_parts(ovh, overlay_vals.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(cfgh, 1),
            ArrayArg::from_raw_parts(dh, 5),
        );
    }
    F::from_bytes(&client.read_one(oh).unwrap()).to_vec()
}
