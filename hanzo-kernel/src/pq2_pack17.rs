// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-padding `17 x u32` (`68 B`) paired `PQ2_0` GPU DSL kernels.
//!
//! Written once in Rust; lowers to CUDA, ROCm, Vulkan, WebGPU, and Metal:
//! - [`pq2_pair17_embed_gather`]: direct GPU single-row / batched quantized embedding lookup
//!   (eliminates FP32 embedding materialization, saving `>1.6 GiB` on `248,320`-vocab models).
//! - [`pq2_pair17_matvec_f32`]: coalesced `u32` decode matvec over zero-padding `17`-word pairs
//!   (eliminates `34 B -> 36 B` GPU alignment padding, saving `~384 MiB` across 123 expert banks).
//! - [`pq2_pair17_vocab_subset_matvec`]: selective LM-head matvec evaluating ONLY active hot-tier
//!   and unpruned tail-bucket token IDs for Cauchy-Schwarz exact early-exit decoding.
//!
//! Pair layout (`17 x u32` = `68` bytes = `256` weights, `2.125 bpw`, exact parity with
//! `hanzo_ml::quantized::pq2_pack17::Pq2Pair17`):
//! - `words[0]`: low 16 bits = `b0.d` (`f16`), high 16 bits = `b1.d` (`f16`).
//! - `words[1..9]`: `b0` 2-bit trits (`128` weights, `16` per `u32`, `code - 1 in {-1, 0, +1, +2}`).
//! - `words[9..17]`: `b1` 2-bit trits (`128` weights, `16` per `u32`).

use crate::prelude::*;
use cubecl::server::Handle;

/// Weights represented by one `17`-word `PQ2_0` pair (`2 * 128 = 256`).
pub const PQ2_PAIR_ELEMS: usize = 256;

/// `u32` words per packed `PQ2_0` pair (`68 / 4 = 17`).
pub const PQ2_PAIR_WORDS: usize = 17;

/// Decode one `u32` of 16 packed 2-bit trits and dot against `x[x_base..x_base+16]`.
#[device]
fn dot_word16_f32(word: u32, x: &Array<f32>, x_base: usize) -> f32 {
    let mut acc = f32::new(0.0f32);
    #[unroll]
    for lane in 0u32..16u32 {
        let q = (word >> (2u32 * lane)) & 3u32;
        let w = f32::cast_from(q) - f32::new(1.0f32);
        acc += w * x[x_base + lane as usize];
    }
    acc
}

/// Direct GPU quantized embedding gather from `17 x u32` `PQ2_0` storage.
///
/// - `ids`: `[batch]` token indices to gather.
/// - `pairs`: `[vocab * pairs_per_row * 17]` packed `u32` words.
/// - `out`: `[batch * cols]` decoded `f32` embedding rows.
/// - `meta`: `[batch, cols]` where `cols % 256 == 0`.
///
/// Grid: `(batch, pairs_per_row, 1)`, Block: `16` threads (one thread per `u32` trit word in a pair).
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn pq2_pair17_embed_gather(
    ids: &Array<u32>,
    pairs: &Array<u32>,
    out: &mut Array<f32>,
    meta: &Array<u32>,
) {
    let batch_idx = CUBE_POS_X as usize;
    let pair_idx = CUBE_POS_Y as usize;
    let w_lane = UNIT_POS as usize; // 0..16: 0..8 -> block 0, 8..16 -> block 1
    let batch = meta[0] as usize;
    let cols = meta[1] as usize;
    let pairs_per_row = cols / 256;

    if batch_idx < batch && pair_idx < pairs_per_row && w_lane < 16 {
        let row = ids[batch_idx] as usize;
        let pair_base = (row * pairs_per_row + pair_idx) * 17;
        let scale_word = pairs[pair_base];
        let d = if w_lane < 8 {
            crate::quant::f16lo_to_f32(scale_word)
        } else {
            crate::quant::f16lo_to_f32(scale_word >> 16u32)
        };
        let q_word = pairs[pair_base + 1 + w_lane];
        let out_base = batch_idx * cols + pair_idx * 256 + w_lane * 16;

        #[unroll]
        for lane in 0u32..16u32 {
            let q = (q_word >> (2u32 * lane)) & 3u32;
            let val = (f32::cast_from(q) - f32::new(1.0f32)) * d;
            out[out_base + lane as usize] = val;
        }
    }
}

/// Zero-padding `17 x u32` `PQ2_0` decode matvec: `out[r] = dot(W[r], x)`.
///
/// - `pairs`: `[rows * pairs_per_row * 17]` packed `u32` words.
/// - `x`: `[cols]` dense `f32` activation vector (`cols % 256 == 0`).
/// - `out`: `[rows]` output logits / activations.
/// - `meta`: `[rows, cols]`.
///
/// Grid: `(rows, 1, 1)`, Block: `nt` threads (power of 2, e.g. `32` or `64`).
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn pq2_pair17_matvec_f32(
    pairs: &Array<u32>,
    x: &Array<f32>,
    out: &mut Array<f32>,
    meta: &Array<u32>,
    #[comptime] nt: usize,
) {
    let row = CUBE_POS_X as usize;
    let t = UNIT_POS as usize;
    let rows = meta[0] as usize;
    let cols = meta[1] as usize;
    let pairs_per_row = cols / 256;

    let mut partial = f32::new(0.0f32);
    if row < rows {
        let row_word_base = row * pairs_per_row * 17;
        let mut p = t;
        while p < pairs_per_row {
            let pb = row_word_base + p * 17;
            let sw = pairs[pb];
            let d0 = crate::quant::f16lo_to_f32(sw);
            let d1 = crate::quant::f16lo_to_f32(sw >> 16u32);
            let x_base = p * 256;

            let mut acc0 = f32::new(0.0f32);
            #[unroll]
            for wi in 0usize..8usize {
                acc0 += dot_word16_f32(pairs[pb + 1 + wi], x, x_base + wi * 16);
            }
            let mut acc1 = f32::new(0.0f32);
            #[unroll]
            for wi in 0usize..8usize {
                acc1 += dot_word16_f32(pairs[pb + 9 + wi], x, x_base + 128 + wi * 16);
            }
            partial += acc0 * d0 + acc1 * d1;
            p += nt;
        }
    }

    let mut smem = SharedMemory::<f32>::new(nt);
    smem[t] = partial;
    sync_cube();

    let mut stride = nt / 2;
    while stride > 0 {
        if t < stride {
            smem[t] = smem[t] + smem[t + stride];
        }
        sync_cube();
        stride /= 2;
    }

    if t == 0 && row < rows {
        out[row] = smem[0];
    }
}

/// Selective vocabulary-head matvec over an explicit subset of token IDs (`token_ids[0..n_active]`).
///
/// Directly accelerates Cauchy-Schwarz bucketed vocab decoding on GPU by reading ONLY the
/// active hot-tier + unpruned tail rows from `17 x u32` `PQ2_0` storage.
///
/// - `pairs`: `[vocab * pairs_per_row * 17]` packed `u32` words.
/// - `token_ids`: `[n_active]` subset of vocabulary row indices to evaluate.
/// - `x`: `[cols]` hidden state vector (`cols % 256 == 0`).
/// - `out`: `[n_active]` output logits corresponding to `token_ids[i]`.
/// - `meta`: `[n_active, cols]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn pq2_pair17_vocab_subset_matvec(
    pairs: &Array<u32>,
    token_ids: &Array<u32>,
    x: &Array<f32>,
    out: &mut Array<f32>,
    meta: &Array<u32>,
    #[comptime] nt: usize,
) {
    let slot = CUBE_POS_X as usize;
    let t = UNIT_POS as usize;
    let n_active = meta[0] as usize;
    let cols = meta[1] as usize;
    let pairs_per_row = cols / 256;

    let mut partial = f32::new(0.0f32);
    if slot < n_active {
        let row = token_ids[slot] as usize;
        let row_word_base = row * pairs_per_row * 17;
        let mut p = t;
        while p < pairs_per_row {
            let pb = row_word_base + p * 17;
            let sw = pairs[pb];
            let d0 = crate::quant::f16lo_to_f32(sw);
            let d1 = crate::quant::f16lo_to_f32(sw >> 16u32);
            let x_base = p * 256;

            let mut acc0 = f32::new(0.0f32);
            #[unroll]
            for wi in 0usize..8usize {
                acc0 += dot_word16_f32(pairs[pb + 1 + wi], x, x_base + wi * 16);
            }
            let mut acc1 = f32::new(0.0f32);
            #[unroll]
            for wi in 0usize..8usize {
                acc1 += dot_word16_f32(pairs[pb + 9 + wi], x, x_base + 128 + wi * 16);
            }
            partial += acc0 * d0 + acc1 * d1;
            p += nt;
        }
    }

    let mut smem = SharedMemory::<f32>::new(nt);
    smem[t] = partial;
    sync_cube();

    let mut stride = nt / 2;
    while stride > 0 {
        if t < stride {
            smem[t] = smem[t] + smem[t + stride];
        }
        sync_cube();
        stride /= 2;
    }

    if t == 0 && slot < n_active {
        out[slot] = smem[0];
    }
}

/// Pack row-major 2-bit codes (`0..=3`, `rows * cols`, `cols % 256 == 0`) and per-128-element
/// scales (`rows * cols / 128`) into zero-padding `17 x u32` pair words.
pub fn pack_pq2_pair17_words(codes: &[u8], scales: &[f32], rows: usize, cols: usize) -> Vec<u32> {
    assert!(cols % PQ2_PAIR_ELEMS == 0, "cols {cols} must be divisible by 256");
    assert_eq!(codes.len(), rows * cols);
    assert_eq!(scales.len(), rows * cols / 128);
    let total_pairs = (rows * cols) / PQ2_PAIR_ELEMS;
    let mut words = vec![0u32; total_pairs * PQ2_PAIR_WORDS];
    for p in 0..total_pairs {
        let d0 = half::f16::from_f32(scales[p * 2]).to_bits() as u32;
        let d1 = half::f16::from_f32(scales[p * 2 + 1]).to_bits() as u32;
        let pb = p * PQ2_PAIR_WORDS;
        words[pb] = d0 | (d1 << 16);
        for wi in 0..16 {
            let mut w = 0u32;
            let base = p * PQ2_PAIR_ELEMS + wi * 16;
            for lane in 0..16 {
                w |= ((codes[base + lane] as u32) & 3) << (2 * lane);
            }
            words[pb + 1 + wi] = w;
        }
    }
    words
}

/// Host reference for [`pq2_pair17_embed_gather`].
pub fn pq2_pair17_embed_gather_ref(
    ids: &[u32],
    pairs: &[u32],
    cols: usize,
) -> Vec<f32> {
    assert!(cols % PQ2_PAIR_ELEMS == 0);
    let pairs_per_row = cols / PQ2_PAIR_ELEMS;
    let mut out = vec![0.0f32; ids.len() * cols];
    for (bi, &row) in ids.iter().enumerate() {
        let row = row as usize;
        for p in 0..pairs_per_row {
            let pb = (row * pairs_per_row + p) * PQ2_PAIR_WORDS;
            let sw = pairs[pb];
            let d0 = half::f16::from_bits((sw & 0xFFFF) as u16).to_f32();
            let d1 = half::f16::from_bits((sw >> 16) as u16).to_f32();
            for wi in 0..16 {
                let d = if wi < 8 { d0 } else { d1 };
                let q_word = pairs[pb + 1 + wi];
                let ob = bi * cols + p * PQ2_PAIR_ELEMS + wi * 16;
                for lane in 0..16 {
                    let q = ((q_word >> (2 * lane)) & 3) as i32;
                    out[ob + lane] = (q - 1) as f32 * d;
                }
            }
        }
    }
    out
}

/// Host reference for [`pq2_pair17_vocab_subset_matvec`] (and full matvec when `ids = 0..rows`).
pub fn pq2_pair17_vocab_subset_ref(
    pairs: &[u32],
    token_ids: &[u32],
    x: &[f32],
    cols: usize,
) -> Vec<f32> {
    let gathered = pq2_pair17_embed_gather_ref(token_ids, pairs, cols);
    token_ids
        .iter()
        .enumerate()
        .map(|(i, _)| {
            gathered[i * cols..(i + 1) * cols]
                .iter()
                .zip(x)
                .map(|(&w, &v)| (w as f64) * (v as f64))
                .sum::<f64>() as f32
        })
        .collect()
}

/// Launch [`pq2_pair17_embed_gather`] on any CubeCL runtime.
pub fn pq2_pair17_embed_gather_launch<R: Runtime>(
    client: &ComputeClient<R>,
    ids: &Handle,
    pairs: &Handle,
    out: &Handle,
    batch: usize,
    cols: usize,
    total_pair_words: usize,
) {
    assert!(cols % PQ2_PAIR_ELEMS == 0);
    let pairs_per_row = cols / PQ2_PAIR_ELEMS;
    let meta = [batch as u32, cols as u32];
    let meta_h = client.create_from_slice(u32::as_bytes(&meta));
    unsafe {
        pq2_pair17_embed_gather::launch_unchecked::<R>(
            client,
            Grid::Static(batch as u32, pairs_per_row as u32, 1),
            Block::new_1d(16),
            ArrayArg::from_raw_parts(ids.clone(), batch),
            ArrayArg::from_raw_parts(pairs.clone(), total_pair_words),
            ArrayArg::from_raw_parts(out.clone(), batch * cols),
            ArrayArg::from_raw_parts(meta_h, 2),
        );
    }
}

/// Launch [`pq2_pair17_matvec_f32`] on any CubeCL runtime.
pub fn pq2_pair17_matvec_launch<R: Runtime>(
    client: &ComputeClient<R>,
    pairs: &Handle,
    x: &Handle,
    out: &Handle,
    rows: usize,
    cols: usize,
    nt: usize,
) {
    assert!(cols % PQ2_PAIR_ELEMS == 0);
    assert!(nt.is_power_of_two() && nt >= 16);
    let total_words = (rows * cols / PQ2_PAIR_ELEMS) * PQ2_PAIR_WORDS;
    let meta = [rows as u32, cols as u32];
    let meta_h = client.create_from_slice(u32::as_bytes(&meta));
    unsafe {
        pq2_pair17_matvec_f32::launch_unchecked::<R>(
            client,
            Grid::Static(rows as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(pairs.clone(), total_words),
            ArrayArg::from_raw_parts(x.clone(), cols),
            ArrayArg::from_raw_parts(out.clone(), rows),
            ArrayArg::from_raw_parts(meta_h, 2),
            nt,
        );
    }
}

/// Launch [`pq2_pair17_vocab_subset_matvec`] on any CubeCL runtime.
pub fn pq2_pair17_vocab_subset_launch<R: Runtime>(
    client: &ComputeClient<R>,
    pairs: &Handle,
    token_ids: &Handle,
    x: &Handle,
    out: &Handle,
    n_active: usize,
    cols: usize,
    total_pair_words: usize,
    nt: usize,
) {
    assert!(cols % PQ2_PAIR_ELEMS == 0);
    assert!(nt.is_power_of_two() && nt >= 16);
    let meta = [n_active as u32, cols as u32];
    let meta_h = client.create_from_slice(u32::as_bytes(&meta));
    unsafe {
        pq2_pair17_vocab_subset_matvec::launch_unchecked::<R>(
            client,
            Grid::Static(n_active as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(pairs.clone(), total_pair_words),
            ArrayArg::from_raw_parts(token_ids.clone(), n_active),
            ArrayArg::from_raw_parts(x.clone(), cols),
            ArrayArg::from_raw_parts(out.clone(), n_active),
            ArrayArg::from_raw_parts(meta_h, 2),
            nt,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ternary::pq2_0_synth;

    #[test]
    fn pack17_kernel_layout_and_oracles_match_ternary_ref() {
        let rows = 12usize;
        let cols = 512usize;
        let (codes, scales) = pq2_0_synth(rows, cols, 0x2026_1224);
        let words = pack_pq2_pair17_words(&codes, &scales, rows, cols);
        assert_eq!(words.len(), (rows * cols / PQ2_PAIR_ELEMS) * PQ2_PAIR_WORDS);

        // Verify gather oracle matches raw code/scale decoding bit-for-bit.
        let ids = [0u32, 5, 11, 3];
        let gathered = pq2_pair17_embed_gather_ref(&ids, &words, cols);
        for (bi, &r) in ids.iter().enumerate() {
            for c in 0..cols {
                let d = half::f16::from_f32(scales[(r as usize) * (cols / 128) + (c / 128)]).to_f32();
                let want = (codes[(r as usize) * cols + c] as i32 - 1) as f32 * d;
                assert_eq!(gathered[bi * cols + c].to_bits(), want.to_bits());
            }
        }

        // Verify selective vocab subset matvec oracle matches full matvec on selected rows.
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
        let all_ids: Vec<u32> = (0..rows as u32).collect();
        let full = pq2_pair17_vocab_subset_ref(&words, &all_ids, &x, cols);
        let sub = pq2_pair17_vocab_subset_ref(&words, &ids, &x, cols);
        for (i, &r) in ids.iter().enumerate() {
            assert_eq!(sub[i].to_bits(), full[r as usize].to_bits());
        }
    }
}
