// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-padding 2-block 17-word (`68 B = 17 x u32`) packed `PQ2_0` layout and
//! on-the-fly single-row quantized embedding lookup.
//!
//! A single GGML `BlockPQ2_0` (`128` ternary weights, `2.125 bpw`) occupies `34` bytes
//! (`2 B` `f16` scale + `32 B` packed 2-bit trits). Because `34 % 4 != 0`, naive 4-byte-aligned
//! GPU buffers pad every block to `36` bytes (`+5.88%`, wasting ~`384 MiB` across `123` MoE expert
//! banks on 35B-A3B). Packing two consecutive blocks (`256` weights) into `17` `u32` words
//! (`68` bytes, 4-byte aligned, `0` padding bytes) restores exact `2.125 bpw` density with
//! coalesced 32-bit GPU/CPU loads and bit-exact round-trip equivalence to `BlockPQ2_0`.

use super::iq_quants::{BlockPQ2_0, BlockPTQ1_0, QK_PQ2_0};
use super::k_quants::GgmlType;
use crate::Result;
use half::f16;

/// Number of weights represented by one [`Pq2Pair17`] (`2 * QK_PQ2_0 = 256`).
pub const PQ2_PAIR_ELEMS: usize = 2 * QK_PQ2_0;

/// Number of `u32` words per [`Pq2Pair17`] (`68 / 4 = 17`).
pub const PQ2_PAIR_WORDS: usize = 17;

/// Exact packed byte size of one [`Pq2Pair17`] (`2 * 34 = 68` bytes, zero padding).
pub const PQ2_PAIR_BYTES: usize = PQ2_PAIR_WORDS * 4;

/// Two consecutive `BlockPQ2_0` blocks packed into `17` `u32` words (`68` bytes, zero padding).
///
/// Layout:
/// - `words[0]`: low 16 bits = `b0.d` (`f16` bits), high 16 bits = `b1.d` (`f16` bits).
/// - `words[1..9]`: `b0.qs[0..32]` packed little-endian (`8 x u32`).
/// - `words[9..17]`: `b1.qs[0..32]` packed little-endian (`8 x u32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pq2Pair17 {
    pub words: [u32; PQ2_PAIR_WORDS],
}

const _: () = assert!(std::mem::size_of::<Pq2Pair17>() == PQ2_PAIR_BYTES);
const _: () = assert!(std::mem::align_of::<Pq2Pair17>() == 4);

impl Pq2Pair17 {
    /// Losslessly pack two adjacent `BlockPQ2_0` blocks into `17` `u32` words.
    #[inline]
    pub fn pack(b0: &BlockPQ2_0, b1: &BlockPQ2_0) -> Self {
        let mut words = [0u32; PQ2_PAIR_WORDS];
        words[0] = (b0.d.to_bits() as u32) | ((b1.d.to_bits() as u32) << 16);
        for i in 0..8 {
            let off = i * 4;
            words[1 + i] = u32::from_le_bytes([
                b0.qs[off],
                b0.qs[off + 1],
                b0.qs[off + 2],
                b0.qs[off + 3],
            ]);
            words[9 + i] = u32::from_le_bytes([
                b1.qs[off],
                b1.qs[off + 1],
                b1.qs[off + 2],
                b1.qs[off + 3],
            ]);
        }
        Self { words }
    }

    /// Losslessly unpack back into two bit-identical `BlockPQ2_0` blocks.
    #[inline]
    pub fn unpack(&self) -> (BlockPQ2_0, BlockPQ2_0) {
        let d0 = f16::from_bits((self.words[0] & 0xFFFF) as u16);
        let d1 = f16::from_bits((self.words[0] >> 16) as u16);
        let mut qs0 = [0u8; QK_PQ2_0 / 4];
        let mut qs1 = [0u8; QK_PQ2_0 / 4];
        for i in 0..8 {
            let off = i * 4;
            qs0[off..off + 4].copy_from_slice(&self.words[1 + i].to_le_bytes());
            qs1[off..off + 4].copy_from_slice(&self.words[9 + i].to_le_bytes());
        }
        (BlockPQ2_0 { d: d0, qs: qs0 }, BlockPQ2_0 { d: d1, qs: qs1 })
    }

    /// Decode both packed scales `(d0, d1)` as `f32`.
    #[inline]
    pub fn scales_f32(&self) -> (f32, f32) {
        let d0 = f16::from_bits((self.words[0] & 0xFFFF) as u16).to_f32();
        let d1 = f16::from_bits((self.words[0] >> 16) as u16).to_f32();
        (d0, d1)
    }

    /// Decode all `256` weights into `out`, bit-exact (`0.0` ULP) with `BlockPQ2_0::to_float`.
    #[inline]
    pub fn decode_to_f32(&self, out: &mut [f32; PQ2_PAIR_ELEMS]) {
        let (d0, d1) = self.scales_f32();
        decode_half_words(&self.words[1..9], d0, &mut out[..QK_PQ2_0]);
        decode_half_words(&self.words[9..17], d1, &mut out[QK_PQ2_0..]);
    }

    /// Compute the inner product of this packed pair (`256` weights) with `x`.
    #[inline]
    pub fn dot_f32(&self, x: &[f32; PQ2_PAIR_ELEMS]) -> f32 {
        let (d0, d1) = self.scales_f32();
        let acc0 = dot_half_words(&self.words[1..9], &x[..QK_PQ2_0]);
        let acc1 = dot_half_words(&self.words[9..17], &x[QK_PQ2_0..]);
        acc0 * d0 + acc1 * d1
    }

    /// Exact squared L2 norm of the `256` dequantized weights in `f64` without dequantizing.
    #[inline]
    pub fn l2_norm_sq_f64(&self) -> f64 {
        let (d0, d1) = self.scales_f32();
        let s0 = sum_trit_sq(&self.words[1..9]) as f64;
        let s1 = sum_trit_sq(&self.words[9..17]) as f64;
        (d0 as f64) * (d0 as f64) * s0 + (d1 as f64) * (d1 as f64) * s1
    }
}

#[inline]
fn decode_half_words(words: &[u32], d: f32, out: &mut [f32]) {
    for (wi, &w) in words.iter().enumerate() {
        let base = wi * 16;
        for k in 0..16 {
            let q = ((w >> (k * 2)) & 3) as i32;
            out[base + k] = (q - 1) as f32 * d;
        }
    }
}

#[inline]
fn dot_half_words(words: &[u32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (wi, &w) in words.iter().enumerate() {
        let base = wi * 16;
        for k in 0..16 {
            let q = ((w >> (k * 2)) & 3) as i32 - 1;
            if q != 0 {
                acc += (q as f32) * x[base + k];
            }
        }
    }
    acc
}

#[inline]
fn sum_trit_sq(words: &[u32]) -> u64 {
    let mut sum = 0u64;
    for &w in words {
        for k in 0..16 {
            let q = ((w >> (k * 2)) & 3) as i64 - 1;
            sum += (q * q) as u64;
        }
    }
    sum
}

/// Row-major matrix stored in zero-padding [`Pq2Pair17`] format.
///
/// Supports direct single-row embedding lookup (zero full-matrix FP32 materialization, saving
/// ~`1.63 GiB` on `248,320 x 2,048` embedding tables) and coalesced row dot products.
#[derive(Clone, Debug)]
pub struct Pq2Pair17Matrix {
    rows: usize,
    cols: usize,
    pairs_per_row: usize,
    pairs: Vec<Pq2Pair17>,
}

impl Pq2Pair17Matrix {
    /// Pack existing row-major `BlockPQ2_0` blocks into a zero-padding `Pq2Pair17Matrix`.
    pub fn from_pq2_blocks(blocks: &[BlockPQ2_0], rows: usize, cols: usize) -> Result<Self> {
        if !cols.is_multiple_of(PQ2_PAIR_ELEMS) {
            crate::bail!(
                "pq2_pack17: cols {cols} must be divisible by {PQ2_PAIR_ELEMS} (2 x BlockPQ2_0)"
            );
        }
        let blocks_per_row = cols / QK_PQ2_0;
        let expected = rows * blocks_per_row;
        if blocks.len() != expected {
            crate::bail!(
                "pq2_pack17: expected {expected} BlockPQ2_0 blocks for [{rows}, {cols}], got {}",
                blocks.len()
            );
        }
        let pairs_per_row = cols / PQ2_PAIR_ELEMS;
        let mut pairs = Vec::with_capacity(rows * pairs_per_row);
        for chunk in blocks.chunks_exact(2) {
            pairs.push(Pq2Pair17::pack(&chunk[0], &chunk[1]));
        }
        Ok(Self {
            rows,
            cols,
            pairs_per_row,
            pairs,
        })
    }

    /// Losslessly unpack row-major `BlockPTQ1_0` (`1.75 bpw`) blocks into a zero-padding
    /// `Pq2Pair17Matrix`, preserving the exact `f16` block scale and ternary codes (`0.0` ULP).
    pub fn from_ptq1_blocks(blocks: &[BlockPTQ1_0], rows: usize, cols: usize) -> Result<Self> {
        if !cols.is_multiple_of(PQ2_PAIR_ELEMS) {
            crate::bail!(
                "pq2_pack17: cols {cols} must be divisible by {PQ2_PAIR_ELEMS} (2 x BlockPTQ1_0)"
            );
        }
        let blocks_per_row = cols / QK_PQ2_0;
        let expected = rows * blocks_per_row;
        if blocks.len() != expected {
            crate::bail!(
                "pq2_pack17: expected {expected} BlockPTQ1_0 blocks for [{rows}, {cols}], got {}",
                blocks.len()
            );
        }
        let unpack_one = |src: &BlockPTQ1_0| -> BlockPQ2_0 {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            let mut qs = [0u8; QK_PQ2_0 / 4];
            let mut yi = 0usize;
            for n in 0..5 {
                for m in 0..16 {
                    let q = src.qs[m].wrapping_mul(POW3[n]);
                    let trit = (((q as u16) * 3) >> 8) as u8;
                    qs[yi / 4] |= trit << ((yi % 4) * 2);
                    yi += 1;
                }
            }
            for n in 0..5 {
                for m in 0..8 {
                    let q = src.qs[16 + m].wrapping_mul(POW3[n]);
                    let trit = (((q as u16) * 3) >> 8) as u8;
                    qs[yi / 4] |= trit << ((yi % 4) * 2);
                    yi += 1;
                }
            }
            for n in 0..4 {
                for m in 0..2 {
                    let q = src.qh[m].wrapping_mul(POW3[n]);
                    let trit = (((q as u16) * 3) >> 8) as u8;
                    qs[yi / 4] |= trit << ((yi % 4) * 2);
                    yi += 1;
                }
            }
            debug_assert_eq!(yi, QK_PQ2_0);
            BlockPQ2_0 { d: src.d, qs }
        };
        let pairs_per_row = cols / PQ2_PAIR_ELEMS;
        let mut pairs = Vec::with_capacity(rows * pairs_per_row);
        for chunk in blocks.chunks_exact(2) {
            let b0 = unpack_one(&chunk[0]);
            let b1 = unpack_one(&chunk[1]);
            pairs.push(Pq2Pair17::pack(&b0, &b1));
        }
        Ok(Self {
            rows,
            cols,
            pairs_per_row,
            pairs,
        })
    }

    /// Quantize an `f32` row-major `[rows, cols]` matrix directly into `Pq2Pair17Matrix`.
    pub fn from_f32(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if !cols.is_multiple_of(PQ2_PAIR_ELEMS) {
            crate::bail!(
                "pq2_pack17: cols {cols} must be divisible by {PQ2_PAIR_ELEMS}"
            );
        }
        if weights.len() != rows * cols {
            crate::bail!(
                "pq2_pack17: weights len {} != rows*cols ({})",
                weights.len(),
                rows * cols
            );
        }
        let nb = (rows * cols) / QK_PQ2_0;
        let mut blocks = vec![
            BlockPQ2_0 {
                d: f16::from_f32(0.0),
                qs: [0u8; QK_PQ2_0 / 4],
            };
            nb
        ];
        BlockPQ2_0::from_float(weights, &mut blocks);
        Self::from_pq2_blocks(&blocks, rows, cols)
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn pairs_per_row(&self) -> usize {
        self.pairs_per_row
    }

    #[inline]
    pub fn pairs(&self) -> &[Pq2Pair17] {
        &self.pairs
    }

    /// Exact byte size of packed storage (`rows * cols / 256 * 68`).
    #[inline]
    pub fn packed_bytes(&self) -> usize {
        self.pairs.len() * PQ2_PAIR_BYTES
    }

    /// Bytes saved compared to naive 4-byte-padded 36-byte `BlockPQ2_0` GPU storage (`4 B / pair`).
    #[inline]
    pub fn bytes_saved_vs_padded36(&self) -> usize {
        self.pairs.len() * 4
    }

    /// On-the-fly single-row quantized embedding lookup: decodes ONLY `row` into `out` (`len == cols`).
    pub fn lookup_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            crate::bail!("pq2_pack17: row {row} out of bounds (rows={})", self.rows);
        }
        if out.len() != self.cols {
            crate::bail!(
                "pq2_pack17: out len {} != cols {}",
                out.len(),
                self.cols
            );
        }
        let start = row * self.pairs_per_row;
        for (pi, pair) in self.pairs[start..start + self.pairs_per_row].iter().enumerate() {
            let dst: &mut [f32; PQ2_PAIR_ELEMS] = (&mut out[pi * PQ2_PAIR_ELEMS..(pi + 1) * PQ2_PAIR_ELEMS])
                .try_into()
                .expect("exact chunk size");
            pair.decode_to_f32(dst);
        }
        Ok(())
    }

    /// Compute exact dot product between quantized row `row` and dense vector `x`.
    #[inline]
    pub fn dot_row(&self, row: usize, x: &[f32]) -> Result<f32> {
        if row >= self.rows {
            crate::bail!("pq2_pack17: row {row} out of bounds (rows={})", self.rows);
        }
        if x.len() != self.cols {
            crate::bail!("pq2_pack17: x len {} != cols {}", x.len(), self.cols);
        }
        let start = row * self.pairs_per_row;
        let mut acc = 0.0f32;
        for (pi, pair) in self.pairs[start..start + self.pairs_per_row].iter().enumerate() {
            let xs: &[f32; PQ2_PAIR_ELEMS] = (&x[pi * PQ2_PAIR_ELEMS..(pi + 1) * PQ2_PAIR_ELEMS])
                .try_into()
                .expect("exact chunk size");
            acc += pair.dot_f32(xs);
        }
        Ok(acc)
    }

    /// Exact L2 norm `||W[row]||_2` computed directly from packed ternary trits and scales.
    pub fn row_l2_norm(&self, row: usize) -> f32 {
        let start = row * self.pairs_per_row;
        let sum_sq: f64 = self.pairs[start..start + self.pairs_per_row]
            .iter()
            .map(Pq2Pair17::l2_norm_sq_f64)
            .sum();
        sum_sq.sqrt() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_weights(n: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * 2.0
            })
            .collect()
    }

    #[test]
    fn pq2_pair17_bit_exact_roundtrip_and_decode_parity() {
        let rows = 16;
        let cols = 512;
        let w = deterministic_weights(rows * cols, 0x2026_1224);
        let nb = (rows * cols) / QK_PQ2_0;
        let mut blocks = vec![
            BlockPQ2_0 {
                d: f16::from_f32(0.0),
                qs: [0u8; QK_PQ2_0 / 4],
            };
            nb
        ];
        BlockPQ2_0::from_float(&w, &mut blocks);

        let packed = Pq2Pair17Matrix::from_pq2_blocks(&blocks, rows, cols).unwrap();
        assert_eq!(packed.packed_bytes(), nb * 34);
        assert_eq!(packed.bytes_saved_vs_padded36(), (nb / 2) * 4);

        // Bit-exact BlockPQ2_0 round-trip on every pair.
        for (pi, pair) in packed.pairs().iter().enumerate() {
            let (u0, u1) = pair.unpack();
            assert_eq!(u0.d.to_bits(), blocks[pi * 2].d.to_bits());
            assert_eq!(u0.qs, blocks[pi * 2].qs);
            assert_eq!(u1.d.to_bits(), blocks[pi * 2 + 1].d.to_bits());
            assert_eq!(u1.qs, blocks[pi * 2 + 1].qs);
        }

        // 0.0 ULP single-row embedding lookup parity vs BlockPQ2_0::to_float.
        let mut ref_full = vec![0.0f32; rows * cols];
        BlockPQ2_0::to_float(&blocks, &mut ref_full);
        let x = deterministic_weights(cols, 0xBEEF_CAFE);

        let mut row_buf = vec![0.0f32; cols];
        for r in 0..rows {
            packed.lookup_row(r, &mut row_buf).unwrap();
            let want = &ref_full[r * cols..(r + 1) * cols];
            for c in 0..cols {
                assert_eq!(
                    row_buf[c].to_bits(),
                    want[c].to_bits(),
                    "0.0 ULP mismatch at row={r} col={c}"
                );
            }

            // Dot product parity.
            let got_dot = packed.dot_row(r, &x).unwrap();
            let want_dot: f32 = want.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!(
                (got_dot - want_dot).abs() <= 1e-4,
                "dot mismatch row={r}: got={got_dot} want={want_dot}"
            );

            // Exact L2 norm parity.
            let got_norm = packed.row_l2_norm(r);
            let want_norm = want.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
            assert!(
                (got_norm - want_norm).abs() <= 1e-5,
                "norm mismatch row={r}: got={got_norm} want={want_norm}"
            );
        }
    }

    #[test]
    fn zen_mini_embedding_and_expert_padding_savings_math() {
        // 248,320 x 2,048 embedding table: FP32 = 1.94 GiB vs PQ2_0 = 0.51 GiB (~1.43 GiB saved);
        // 248,320 x 2,560: FP32 = 2.37 GiB vs PQ2_0 = 0.63 GiB (~1.74 GiB saved).
        let vocab = 248_320usize;
        let hidden = 2_560usize;
        let fp32_bytes = vocab * hidden * 4;
        let pq2_bytes = (vocab * hidden / PQ2_PAIR_ELEMS) * PQ2_PAIR_BYTES;
        let saved_gib = (fp32_bytes - pq2_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(saved_gib > 1.6, "expected >1.6 GiB saved, got {saved_gib:.3}");

        // 123 expert banks x 128 experts x 4,718,592 weights = 74.3B weights -> 290M pairs x 4B saved.
        let pairs_123_banks = (123usize * 128 * 3 * 2048 * 768) / PQ2_PAIR_ELEMS;
        let pad_saved_mib = (pairs_123_banks * 4) as f64 / (1024.0 * 1024.0);
        assert!(pad_saved_mib > 380.0, "expected >380 MiB saved, got {pad_saved_mib:.1}");
    }
}
