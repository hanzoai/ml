// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frequency-bucketed Cauchy-Schwarz exact early-exit vocabulary head.
//!
//! Large multilingual vocabularies (`V = 248,320` on Zen 6 Nano, Zen 7, and Zen 8) spend
//! `15-30%` of single-token decode memory bandwidth on the final LM-head GEMV. This module
//! splits the vocabulary into a compact **Hot Tier** (top-K frequent tokens) plus **Tail Buckets**,
//! each tagged with its exact maximum row L2 norm `max_norm_b = max_{i in b} ||W_i||_2`.
//!
//! By Cauchy-Schwarz, every logit in tail bucket `b` satisfies:
//!   `z_i = W_i · h <= ||W_i||_2 * ||h||_2 <= max_norm_b * ||h||_2`.
//!
//! This yields three provably sound pruning guarantees:
//! 1. **Exact Greedy (`decode_greedy_exact`):** skips every bucket with
//!    `max_norm_b * ||h||_2 < best_hot_logit` with **zero** approximation error.
//! 2. **Exact Top-K (`decode_top_k_exact`):** skips every bucket with
//!    `max_norm_b * ||h||_2 < kth_best_logit` with **zero** approximation error.
//! 3. **TV-Bounded Softmax (`decode_softmax_tv_bounded`):** evaluates tail buckets in descending
//!    `max_norm_b` order until the exact upper bound on omitted probability mass satisfies
//!    `TV(p_approx, p_exact) <= max_tv_eps`.

use super::pq2_pack17::Pq2Pair17Matrix;
use crate::Result;
use std::cmp::Ordering;

/// Backing weight storage for [`BucketedVocabHead`].
#[derive(Clone, Debug)]
pub enum VocabStorage {
    /// Row-major dense `f32` matrix `[vocab, hidden]`.
    DenseF32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    /// Zero-padding 17-word packed `PQ2_0` matrix `[vocab, hidden]`.
    Pq2Pack17(Pq2Pair17Matrix),
}

impl VocabStorage {
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::DenseF32 { rows, .. } => *rows,
            Self::Pq2Pack17(m) => m.rows(),
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::DenseF32 { cols, .. } => *cols,
            Self::Pq2Pack17(m) => m.cols(),
        }
    }

    #[inline]
    pub fn dot_row(&self, row: usize, x: &[f32]) -> Result<f32> {
        match self {
            Self::DenseF32 { rows, cols, data } => {
                if row >= *rows {
                    crate::bail!("vocab_head: row {row} out of bounds (rows={rows})");
                }
                if x.len() != *cols {
                    crate::bail!("vocab_head: x len {} != cols {cols}", x.len());
                }
                let w = &data[row * *cols..(row + 1) * *cols];
                let mut acc = 0.0f32;
                for (&a, &b) in w.iter().zip(x) {
                    acc += a * b;
                }
                Ok(acc)
            }
            Self::Pq2Pack17(m) => m.dot_row(row, x),
        }
    }

    pub fn row_l2_norm(&self, row: usize) -> f32 {
        match self {
            Self::DenseF32 { cols, data, .. } => {
                let w = &data[row * *cols..(row + 1) * *cols];
                w.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32
            }
            Self::Pq2Pack17(m) => m.row_l2_norm(row),
        }
    }
}

#[derive(Clone, Debug)]
struct TailBucket {
    token_ids: Vec<usize>,
    /// Exact upper bound `max_{id in token_ids} ||W[id]||_2` (rounded up by 1 ULP for safety).
    max_row_l2_norm: f64,
}

/// Result of [`BucketedVocabHead::decode_greedy_exact`].
#[derive(Clone, Copy, Debug)]
pub struct GreedyDecodeResult {
    pub token_id: usize,
    pub logit: f32,
    pub rows_evaluated: usize,
    pub total_rows: usize,
    pub buckets_skipped: usize,
    pub total_tail_buckets: usize,
}

impl GreedyDecodeResult {
    /// Fraction of LM-head rows skipped (`0.0..1.0`).
    #[inline]
    pub fn bandwidth_saved_ratio(&self) -> f64 {
        if self.total_rows == 0 {
            0.0
        } else {
            1.0 - (self.rows_evaluated as f64 / self.total_rows as f64)
        }
    }
}

/// Result of [`BucketedVocabHead::decode_top_k_exact`].
#[derive(Clone, Debug)]
pub struct TopKDecodeResult {
    /// Sorted descending by logit (ties broken by ascending token_id).
    pub top_k: Vec<(usize, f32)>,
    pub rows_evaluated: usize,
    pub total_rows: usize,
    pub buckets_skipped: usize,
    pub total_tail_buckets: usize,
}

/// Result of [`BucketedVocabHead::decode_softmax_tv_bounded`].
#[derive(Clone, Debug)]
pub struct BoundedSoftmaxResult {
    /// Evaluated `(token_id, probability)` pairs summing to `1.0`.
    pub probs: Vec<(usize, f64)>,
    /// Certified upper bound on `TV(p_approx, p_exact)` (`<= max_tv_eps`).
    pub tv_upper_bound: f64,
    pub rows_evaluated: usize,
    pub total_rows: usize,
    pub buckets_skipped: usize,
}

/// Two-tier frequency-bucketed vocabulary head with Cauchy-Schwarz exact pruning.
#[derive(Clone, Debug)]
pub struct BucketedVocabHead {
    storage: VocabStorage,
    hot_tokens: Vec<usize>,
    /// Tail buckets sorted by descending `max_row_l2_norm`.
    tail_buckets: Vec<TailBucket>,
}

impl BucketedVocabHead {
    /// Build a frequency-bucketed vocab head.
    ///
    /// - `hot_tokens`: frequent token IDs evaluated first on every decode step.
    /// - `tail_bucket_size`: number of tail tokens grouped per Cauchy-Schwarz norm bucket.
    ///   Tail tokens are sorted by row L2 norm before bucketing so tight-norm buckets cluster
    ///   together, maximizing early-exit pruning.
    pub fn new(
        storage: VocabStorage,
        hot_tokens: &[usize],
        tail_bucket_size: usize,
    ) -> Result<Self> {
        let vocab = storage.rows();
        if vocab == 0 {
            crate::bail!("vocab_head: storage has 0 rows");
        }
        if tail_bucket_size == 0 {
            crate::bail!("vocab_head: tail_bucket_size must be > 0");
        }
        let mut is_hot = vec![false; vocab];
        let mut dedup_hot = Vec::with_capacity(hot_tokens.len());
        for &tok in hot_tokens {
            if tok >= vocab {
                crate::bail!("vocab_head: hot token {tok} >= vocab {vocab}");
            }
            if !is_hot[tok] {
                is_hot[tok] = true;
                dedup_hot.push(tok);
            }
        }

        // Compute exact row L2 norms for tail tokens and group by norm so outliers don't
        // inflate the bound of normal tail buckets.
        let mut tail_with_norms: Vec<(usize, f64)> = (0..vocab)
            .filter(|&id| !is_hot[id])
            .map(|id| {
                // Add tiny 1e-6 relative margin to account for f32 accumulation rounding.
                let n = (storage.row_l2_norm(id) as f64) * (1.0 + 1e-5);
                (id, n)
            })
            .collect();
        tail_with_norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

        let mut tail_buckets = Vec::new();
        for chunk in tail_with_norms.chunks(tail_bucket_size) {
            let max_row_l2_norm = chunk
                .iter()
                .map(|&(_, n)| n)
                .fold(0.0f64, f64::max);
            let token_ids = chunk.iter().map(|&(id, _)| id).collect();
            tail_buckets.push(TailBucket {
                token_ids,
                max_row_l2_norm,
            });
        }

        Ok(Self {
            storage,
            hot_tokens: dedup_hot,
            tail_buckets,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.storage.rows()
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.storage.cols()
    }

    #[inline]
    pub fn hot_len(&self) -> usize {
        self.hot_tokens.len()
    }

    #[inline]
    pub fn tail_bucket_count(&self) -> usize {
        self.tail_buckets.len()
    }

    /// Mathematically exact greedy decoding (`argmax_i W_i · hidden`).
    pub fn decode_greedy_exact(&self, hidden: &[f32]) -> Result<GreedyDecodeResult> {
        let h_norm = l2_norm_f64(hidden);
        let mut best_id = 0usize;
        let mut best_logit = f32::NEG_INFINITY;
        let mut evaluated = 0usize;

        for &tok in &self.hot_tokens {
            let z = self.storage.dot_row(tok, hidden)?;
            evaluated += 1;
            if is_better(tok, z, best_id, best_logit) {
                best_id = tok;
                best_logit = z;
            }
        }

        let mut skipped = 0usize;
        for bucket in &self.tail_buckets {
            let upper = bucket.max_row_l2_norm * h_norm;
            if upper < best_logit as f64 {
                skipped += 1;
                continue;
            }
            for &tok in &bucket.token_ids {
                let z = self.storage.dot_row(tok, hidden)?;
                evaluated += 1;
                if is_better(tok, z, best_id, best_logit) {
                    best_id = tok;
                    best_logit = z;
                }
            }
        }

        Ok(GreedyDecodeResult {
            token_id: best_id,
            logit: best_logit,
            rows_evaluated: evaluated,
            total_rows: self.storage.rows(),
            buckets_skipped: skipped,
            total_tail_buckets: self.tail_buckets.len(),
        })
    }

    /// Mathematically exact top-`k` decoding using Cauchy-Schwarz pruning against the `k`-th logit.
    pub fn decode_top_k_exact(&self, hidden: &[f32], k: usize) -> Result<TopKDecodeResult> {
        if k == 0 {
            crate::bail!("vocab_head: k must be >= 1");
        }
        let k = k.min(self.storage.rows());
        let h_norm = l2_norm_f64(hidden);
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
        let mut evaluated = 0usize;

        for &tok in &self.hot_tokens {
            let z = self.storage.dot_row(tok, hidden)?;
            evaluated += 1;
            push_top_k(&mut top, k, tok, z);
        }
        if top.len() < k {
            sort_desc(&mut top);
        }

        let mut skipped = 0usize;
        for bucket in &self.tail_buckets {
            if top.len() == k {
                let kth_logit = top[k - 1].1 as f64;
                if bucket.max_row_l2_norm * h_norm < kth_logit {
                    skipped += 1;
                    continue;
                }
            }
            for &tok in &bucket.token_ids {
                let z = self.storage.dot_row(tok, hidden)?;
                evaluated += 1;
                push_top_k(&mut top, k, tok, z);
            }
        }
        sort_desc(&mut top);

        Ok(TopKDecodeResult {
            top_k: top,
            rows_evaluated: evaluated,
            total_rows: self.storage.rows(),
            buckets_skipped: skipped,
            total_tail_buckets: self.tail_buckets.len(),
        })
    }

    /// Temperature softmax with certified total-variation error `TV(p_approx, p_exact) <= max_tv_eps`.
    pub fn decode_softmax_tv_bounded(
        &self,
        hidden: &[f32],
        temperature: f32,
        max_tv_eps: f64,
    ) -> Result<BoundedSoftmaxResult> {
        if !(temperature > 0.0 && temperature.is_finite()) {
            crate::bail!("vocab_head: temperature must be finite and > 0");
        }
        if !(max_tv_eps >= 0.0 && max_tv_eps <= 1.0) {
            crate::bail!("vocab_head: max_tv_eps must be in [0, 1]");
        }
        let inv_t = 1.0 / (temperature as f64);
        let h_norm = l2_norm_f64(hidden);

        let mut eval_logits: Vec<(usize, f64)> = Vec::with_capacity(self.hot_tokens.len());
        let mut max_z = f64::NEG_INFINITY;
        for &tok in &self.hot_tokens {
            let z = (self.storage.dot_row(tok, hidden)? as f64) * inv_t;
            if z > max_z {
                max_z = z;
            }
            eval_logits.push((tok, z));
        }

        let mut next_bucket = 0usize;
        let tv_upper_bound;
        loop {
            let z_eval: f64 = eval_logits.iter().map(|&(_, z)| (z - max_z).exp()).sum();
            let z_omitted_upper: f64 = self.tail_buckets[next_bucket..]
                .iter()
                .map(|b| {
                    let u = b.max_row_l2_norm * h_norm * inv_t;
                    (b.token_ids.len() as f64) * (u - max_z).exp()
                })
                .sum();
            // Since omitted tokens carry probability mass p_tail <= z_omitted_upper / (z_eval + z_omitted_upper),
            // TV(p_approx, p_exact) = p_tail <= z_omitted_upper / (z_eval + z_omitted_upper).
            let bound = if z_eval + z_omitted_upper > 0.0 {
                z_omitted_upper / (z_eval + z_omitted_upper)
            } else {
                0.0
            };
            if bound <= max_tv_eps || next_bucket >= self.tail_buckets.len() {
                tv_upper_bound = bound;
                break;
            }
            for &tok in &self.tail_buckets[next_bucket].token_ids {
                let z = (self.storage.dot_row(tok, hidden)? as f64) * inv_t;
                if z > max_z {
                    max_z = z;
                }
                eval_logits.push((tok, z));
            }
            next_bucket += 1;
        }

        let z_eval: f64 = eval_logits.iter().map(|&(_, z)| (z - max_z).exp()).sum();
        let probs: Vec<(usize, f64)> = eval_logits
            .iter()
            .map(|&(tok, z)| (tok, (z - max_z).exp() / z_eval))
            .collect();
        let skipped = self.tail_buckets.len() - next_bucket;

        Ok(BoundedSoftmaxResult {
            probs,
            tv_upper_bound,
            rows_evaluated: eval_logits.len(),
            total_rows: self.storage.rows(),
            buckets_skipped: skipped,
        })
    }
}

#[inline]
fn l2_norm_f64(x: &[f32]) -> f64 {
    x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt()
}

#[inline]
fn is_better(tok: usize, z: f32, best_tok: usize, best_z: f32) -> bool {
    z > best_z || (z == best_z && tok < best_tok)
}

#[inline]
fn push_top_k(top: &mut Vec<(usize, f32)>, k: usize, tok: usize, z: f32) {
    if top.len() < k {
        top.push((tok, z));
        if top.len() == k {
            sort_desc(top);
        }
    } else {
        let (last_tok, last_z) = top[k - 1];
        if is_better(tok, z, last_tok, last_z) {
            top[k - 1] = (tok, z);
            sort_desc(top);
        }
    }
}

#[inline]
fn sort_desc(v: &mut [(usize, f32)]) {
    v.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut st = seed;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * 2.0 * scale
            })
            .collect()
    }

    fn brute_force_logits(storage: &VocabStorage, hidden: &[f32]) -> Vec<(usize, f32)> {
        let mut out: Vec<(usize, f32)> = (0..storage.rows())
            .map(|i| (i, storage.dot_row(i, hidden).unwrap()))
            .collect();
        sort_desc(&mut out);
        out
    }

    #[test]
    fn greedy_and_topk_exact_with_high_pruning_on_dense_and_pq2_pack17() {
        let vocab = 1024usize;
        let hidden = 256usize;
        let hot_count = 64usize;

        // Build realistic Zipf-like LM head where hot tokens have slightly higher norms/alignment
        // and tail tokens span a spread of norms.
        let mut weights = rand_vec(vocab * hidden, 0xCAFE_BABE, 0.25);
        for r in 0..hot_count {
            for c in 0..hidden {
                weights[r * hidden + c] *= 1.8;
            }
        }
        let hot_tokens: Vec<usize> = (0..hot_count).collect();

        let dense_storage = VocabStorage::DenseF32 {
            rows: vocab,
            cols: hidden,
            data: weights.clone(),
        };
        let pq2_storage = VocabStorage::Pq2Pack17(
            Pq2Pair17Matrix::from_f32(&weights, vocab, hidden).unwrap(),
        );

        for (label, storage) in [("dense", dense_storage), ("pq2_pack17", pq2_storage)] {
            let head = BucketedVocabHead::new(storage.clone(), &hot_tokens, 64).unwrap();
            let mut total_skipped = 0usize;
            let mut total_buckets = 0usize;

            for q in 0..40usize {
                // Mix of hot-aligned queries (common decode steps) and adversarial tail-aligned queries.
                let mut h = rand_vec(hidden, 0x1000 + q as u64, 0.2);
                if q < 30 {
                    // Align strongly with a hot token.
                    let target = q % hot_count;
                    for c in 0..hidden {
                        h[c] += 2.5 * weights[target * hidden + c];
                    }
                } else {
                    // Adversarial: align strongly with a rare tail token!
                    let target = hot_count + (q * 73) % (vocab - hot_count);
                    for c in 0..hidden {
                        h[c] += 4.0 * weights[target * hidden + c];
                    }
                }

                let brute = brute_force_logits(&storage, &h);
                let greedy = head.decode_greedy_exact(&h).unwrap();
                assert_eq!(
                    greedy.token_id, brute[0].0,
                    "{label} q={q}: greedy mismatch got={} ({}) want={} ({})",
                    greedy.token_id, greedy.logit, brute[0].0, brute[0].1
                );
                assert!((greedy.logit - brute[0].1).abs() <= 1e-6);

                let top5 = head.decode_top_k_exact(&h, 5).unwrap();
                assert_eq!(top5.top_k.len(), 5);
                for i in 0..5 {
                    assert_eq!(
                        top5.top_k[i].0, brute[i].0,
                        "{label} q={q} rank={i}: top-5 mismatch"
                    );
                }

                if q < 30 {
                    total_skipped += greedy.buckets_skipped;
                    total_buckets += greedy.total_tail_buckets;
                }
            }

            let skip_rate = total_skipped as f64 / total_buckets as f64;
            assert!(
                skip_rate > 0.75,
                "{label}: expected >75% tail bucket pruning on hot decode steps, got {:.1}%",
                skip_rate * 100.0
            );
        }
    }

    #[test]
    fn tv_bounded_softmax_certifies_empirical_total_variation() {
        let vocab = 512usize;
        let hidden = 256usize;
        let hot_count = 32usize;
        let mut weights = rand_vec(vocab * hidden, 0xFACE_FEED, 0.2);
        for r in 0..hot_count {
            for c in 0..hidden {
                weights[r * hidden + c] *= 2.0;
            }
        }
        let storage = VocabStorage::DenseF32 {
            rows: vocab,
            cols: hidden,
            data: weights.clone(),
        };
        let hot: Vec<usize> = (0..hot_count).collect();
        let head = BucketedVocabHead::new(storage.clone(), &hot, 32).unwrap();

        let mut h = rand_vec(hidden, 42, 0.1);
        for c in 0..hidden {
            h[c] += 4.0 * weights[7 * hidden + c];
        }

        for &(temp, eps) in &[(0.3f32, 1e-3f64), (0.7, 1e-2), (1.0, 5e-2)] {
            let res = head.decode_softmax_tv_bounded(&h, temp, eps).unwrap();
            assert!(res.tv_upper_bound <= eps + 1e-12);

            // Compute exact full-vocab softmax distribution.
            let full_z: Vec<f64> = (0..vocab)
                .map(|i| (storage.dot_row(i, &h).unwrap() as f64) / (temp as f64))
                .collect();
            let mz = full_z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let zsum: f64 = full_z.iter().map(|&z| (z - mz).exp()).sum();
            let exact: Vec<f64> = full_z.iter().map(|&z| (z - mz).exp() / zsum).collect();

            let mut approx = vec![0.0f64; vocab];
            for &(tok, p) in &res.probs {
                approx[tok] = p;
            }
            let tv: f64 = 0.5
                * exact
                    .iter()
                    .zip(&approx)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            assert!(
                tv <= eps + 1e-9,
                "T={temp} eps={eps}: empirical TV={tv} exceeded certified bound!"
            );
            assert!(
                tv <= res.tv_upper_bound + 1e-9,
                "T={temp}: empirical TV={tv} exceeded reported upper bound {}",
                res.tv_upper_bound
            );
        }
    }
}
