//! Canonical Hanzo Kernels DSL for DFlash 2 block-diffusion speculative decoding,
//! GDN speculative state-trail recurrence, and QSA/LSA GPU sparse index scoring.
//!
//! One canonical numerical algorithm per operator lowered via `kernel-gen` to Metal MSL,
//! CUDA, ROCm HIP, and Vulkan SPIR-V (Wave32 + Wave64) — replacing duplicated handwritten
//! `.cu` and `.metal` shaders (`dflash2.cu`, `dflash2.metal`, `gdn.metal::gated_delta_rule_with_trail`)
//! and host-side QSA/LSA scoring/ranking.

#![allow(clippy::too_many_arguments)]

use crate::prelude::*;

const DFLASH2_TOPK_THREADS: usize = 256;
const DFLASH2_TOPK_BUF: usize = 512;
const DFLASH2_INVALID_IDX: u32 = 0xffff_ffffu32;

/// Canonical DSL `dflash2_block_conv`: fused dynamic 2-tap block convolution + optional residual.
///
/// - `x`: `[slots, hidden]` (`F`)
/// - `dynamic_k`: `[slots, 2, kernel_size, hidden / group_size]` (`F`)
/// - `base_kernel`: `[2, kernel_size, hidden]` (`F`)
/// - `residual`: `[slots, hidden]` (`F`, ignored when `has_residual == 0`)
/// - `out`: `[slots, hidden]` (`F`)
/// - `dims`: `[slots, hidden, kernel_size, group_size, half_idx, has_residual]`
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn dflash2_block_conv<F: Float>(
    x: &Array<F>,
    dynamic_k: &Array<F>,
    base_kernel: &Array<F>,
    residual: &Array<F>,
    out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let slots = dims[0] as usize;
    let hidden = dims[1] as usize;
    let kernel_size = dims[2] as usize;
    let group_size = dims[3] as usize;
    let half_idx = dims[4] as usize;
    let has_residual = dims[5];

    let total = slots * hidden;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let slot = idx / hidden;
        let ch = idx % hidden;
        let groups = hidden / group_size;
        let group = ch / group_size;

        let mut acc = 0.0f32;
        for offset in 0..kernel_size {
            if offset <= slot {
                let base_val =
                    f32::cast_from(base_kernel[(half_idx * kernel_size + offset) * hidden + ch]);
                let dyn_val = f32::cast_from(
                    dynamic_k[((slot * 2usize + half_idx) * kernel_size + offset) * groups + group],
                );
                let w = base_val + dyn_val;
                let x_val = f32::cast_from(x[(slot - offset) * hidden + ch]);
                let term = w * x_val;
                if offset == 0usize {
                    acc = term;
                } else {
                    acc += term;
                }
            }
        }
        if has_residual != 0u32 {
            acc += f32::cast_from(residual[slot * hidden + ch]);
        }
        out[slot * hidden + ch] = F::cast_from(acc);
    }
}

/// Deterministic tie-broken comparator matching DFlash 2 & QSA/LSA contract:
/// larger value wins; ties break to smaller index; `INVALID_IDX` always loses.
#[cube]
fn topk_better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    let mut res = false;
    if ia == DFLASH2_INVALID_IDX {
        res = false;
    } else if ib == DFLASH2_INVALID_IDX {
        res = true;
    } else if va > vb {
        res = true;
    } else if va == vb && ia < ib {
        res = true;
    }
    res
}

/// In-place 512-element descending bitonic sort in shared memory (`256` threads = 1 block).
#[cube]
fn bitonic_sort_512(sv: &mut SharedMemory<f32>, si: &mut SharedMemory<u32>, tid: usize) {
    let mut size = 2usize;
    while size <= DFLASH2_TOPK_BUF {
        let mut stride = size >> 1usize;
        while stride > 0usize {
            let pos = 2usize * tid - (tid & (stride - 1usize));
            let asc = (pos & size) != 0usize;
            let a_v = sv[pos];
            let a_i = si[pos];
            let b_v = sv[pos + stride];
            let b_i = si[pos + stride];
            let do_swap = if asc {
                topk_better(a_v, a_i, b_v, b_i)
            } else {
                topk_better(b_v, b_i, a_v, a_i)
            };
            if do_swap {
                sv[pos] = b_v;
                sv[pos + stride] = a_v;
                si[pos] = b_i;
                si[pos + stride] = a_i;
            }
            sync_cube();
            stride >>= 1usize;
        }
        size <<= 1usize;
    }
}

/// Canonical DSL `dflash2_topk`: single-dispatch deterministic streaming top-k (`k <= 128`) over
/// arbitrary width rows (`[nrows, ncols]`, e.g. 248K vocab logits for DFlash 2 OR compressed key
/// groups for QSA/LSA).
///
/// Uses the barrier-free 2-pass lower-bound pruning algorithm (>99.98% pruning on 248K vocab) with
/// an exact chunked compaction fallback for degenerate >512-way ties.
/// Grid: `(nrows, 1, 1)`, Block: `(256, 1, 1)`. `dims = [nrows, ncols, k]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn dflash2_topk<F: Float>(
    logits: &Array<F>,
    values_out: &mut Array<f32>,
    indices_out: &mut Array<u32>,
    dims: &Array<u32>,
) {
    let nrows = dims[0] as usize;
    let ncols = dims[1] as usize;
    let k_u32 = dims[2];
    let k = k_u32 as usize;
    let row = CUBE_POS as usize;
    if row >= nrows {
        terminate!();
    }
    let tid = UNIT_POS as usize;
    let row_base = row * ncols;
    let neg_inf = f32::new(-3.40282347e38f32);

    let mut sv = SharedMemory::<f32>::new(512usize);
    let mut si = SharedMemory::<u32>::new(512usize);
    let atomics = SharedMemory::<Atomic<u32>>::new(2usize); // [0]=count, [1]=chunk_hits
    let mut kth_v_s = SharedMemory::<f32>::new(1usize);
    let mut kth_i_s = SharedMemory::<u32>::new(1usize);

    // Pass 1 (barrier-free): each thread finds its local best (val, idx).
    let mut best_v = neg_inf;
    let mut best_i = u32::new(0xffff_ffffi64);
    let mut col = tid;
    while col < ncols {
        let v = f32::cast_from(logits[row_base + col]);
        // NaN check: v == v is false iff v is NaN.
        if v == v && topk_better(v, col as u32, best_v, best_i) {
            best_v = v;
            best_i = col as u32;
        }
        col += DFLASH2_TOPK_THREADS;
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    sv[tid + DFLASH2_TOPK_THREADS] = neg_inf;
    si[tid + DFLASH2_TOPK_THREADS] = DFLASH2_INVALID_IDX;
    sync_cube();
    bitonic_sort_512(&mut sv, &mut si, tid);

    if ncols <= DFLASH2_TOPK_THREADS || si[k - 1usize] == DFLASH2_INVALID_IDX {
        if tid < k {
            values_out[row * k + tid] = sv[tid];
            indices_out[row * k + tid] = si[tid];
        }
        terminate!();
    }

    if tid == 0usize {
        kth_v_s[0] = sv[k - 1usize];
        kth_i_s[0] = si[k - 1usize];
        atomics[0].store(0u32);
    }
    sync_cube();

    // Pass 2 (barrier-free): collect every element >= (kth_val, kth_idx).
    let thresh_v = kth_v_s[0];
    let thresh_i = kth_i_s[0];
    let mut col2 = tid;
    while col2 < ncols {
        let v = f32::cast_from(logits[row_base + col2]);
        let c_u = col2 as u32;
        if v == v
            && (topk_better(v, c_u, thresh_v, thresh_i) || (v == thresh_v && c_u == thresh_i))
        {
            let pos = atomics[0].fetch_add(1u32) as usize;
            if pos < DFLASH2_TOPK_BUF {
                sv[pos] = v;
                si[pos] = c_u;
            }
        }
        col2 += DFLASH2_TOPK_THREADS;
    }
    sync_cube();

    let collected = atomics[0].load() as usize;
    if collected <= DFLASH2_TOPK_BUF {
        let mut i = tid;
        while i < DFLASH2_TOPK_BUF {
            if i >= collected {
                sv[i] = neg_inf;
                si[i] = DFLASH2_INVALID_IDX;
            }
            i += DFLASH2_TOPK_THREADS;
        }
        sync_cube();
        bitonic_sort_512(&mut sv, &mut si, tid);
        if tid < k {
            values_out[row * k + tid] = sv[tid];
            indices_out[row * k + tid] = si[tid];
        }
        terminate!();
    }

    // Degenerate tie fallback (>512 elements tied at thresh_v): chunked exact compaction.
    sv[tid] = neg_inf;
    si[tid] = DFLASH2_INVALID_IDX;
    sv[tid + DFLASH2_TOPK_THREADS] = neg_inf;
    si[tid + DFLASH2_TOPK_THREADS] = DFLASH2_INVALID_IDX;
    if tid == 0usize {
        atomics[0].store(0u32);
        kth_v_s[0] = neg_inf;
        kth_i_s[0] = DFLASH2_INVALID_IDX;
    }
    sync_cube();

    let mut base = 0usize;
    while base < ncols {
        let c = base + tid;
        let mut v = neg_inf;
        let mut valid = false;
        if c < ncols {
            v = f32::cast_from(logits[row_base + c]);
            valid = v == v;
        }
        let mut pass = valid && topk_better(v, c as u32, kth_v_s[0], kth_i_s[0]);

        if tid == 0usize {
            atomics[1].store(0u32);
        }
        sync_cube();

        if pass {
            atomics[1].fetch_add(1u32);
        }
        sync_cube();

        let total_hits = atomics[1].load() as usize;
        if total_hits > 0usize {
            let cur_count = atomics[0].load() as usize;
            if cur_count + total_hits > DFLASH2_TOPK_BUF {
                let mut i = tid;
                while i < DFLASH2_TOPK_BUF {
                    if i >= cur_count {
                        sv[i] = neg_inf;
                        si[i] = DFLASH2_INVALID_IDX;
                    }
                    i += DFLASH2_TOPK_THREADS;
                }
                sync_cube();
                bitonic_sort_512(&mut sv, &mut si, tid);
                if tid == 0usize {
                    atomics[0].store(k_u32);
                    kth_v_s[0] = sv[k - 1usize];
                    kth_i_s[0] = si[k - 1usize];
                }
                sync_cube();
                pass = valid && topk_better(v, c as u32, kth_v_s[0], kth_i_s[0]);
            }

            if pass {
                let pos = atomics[0].fetch_add(1u32) as usize;
                if pos < DFLASH2_TOPK_BUF {
                    sv[pos] = v;
                    si[pos] = c as u32;
                }
            }
            sync_cube();

            let after_count = atomics[0].load() as usize;
            if kth_i_s[0] == DFLASH2_INVALID_IDX && after_count >= k {
                let mut i = tid;
                while i < DFLASH2_TOPK_BUF {
                    if i >= after_count {
                        sv[i] = neg_inf;
                        si[i] = DFLASH2_INVALID_IDX;
                    }
                    i += DFLASH2_TOPK_THREADS;
                }
                sync_cube();
                bitonic_sort_512(&mut sv, &mut si, tid);
                if tid == 0usize {
                    atomics[0].store(k_u32);
                    kth_v_s[0] = sv[k - 1usize];
                    kth_i_s[0] = si[k - 1usize];
                }
                sync_cube();
            }
        }
        base += DFLASH2_TOPK_THREADS;
    }

    let final_count = atomics[0].load() as usize;
    let mut i = tid;
    while i < DFLASH2_TOPK_BUF {
        if i >= final_count {
            sv[i] = neg_inf;
            si[i] = DFLASH2_INVALID_IDX;
        }
        i += DFLASH2_TOPK_THREADS;
    }
    sync_cube();
    bitonic_sort_512(&mut sv, &mut si, tid);

    if tid < k {
        values_out[row * k + tid] = sv[tid];
        indices_out[row * k + tid] = si[tid];
    }
}

/// Canonical DSL `dflash2_greedy_walk`: single-dispatch pairwise candidate path walk over all
/// draft slots (`rank <= 4096`, `top_k <= 128`). Wave32 & Wave64 safe.
///
/// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
/// `dims = [anchor_token, slots, top_k, rank]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn dflash2_greedy_walk<F: Float>(
    topk_vals: &Array<f32>,
    topk_ids: &Array<u32>,
    gate_hidden: &Array<F>,
    pred_codebook: &Array<F>,
    succ_codebook: &Array<F>,
    out_tokens: &mut Array<u32>,
    dims: &Array<u32>,
) {
    let anchor_token = dims[0];
    let slots = dims[1] as usize;
    let top_k = dims[2] as usize;
    let rank = dims[3] as usize;

    let tid = UNIT_POS as usize;
    let plane_dim = PLANE_DIM as usize;
    let sg_id = tid / plane_dim;
    let lane = tid % plane_dim;
    let num_sgs = (CUBE_DIM as usize) / plane_dim;
    let neg_inf = f32::new(-3.40282347e38f32);

    let mut s_gate = SharedMemory::<f32>::new(4096usize);
    let mut s_scores = SharedMemory::<f32>::new(128usize);
    let mut s_prev = SharedMemory::<u32>::new(1usize);

    if tid == 0usize {
        s_prev[0] = anchor_token;
    }
    sync_cube();

    for slot in 0..slots {
        let prev_tok = s_prev[0];
        if prev_tok == DFLASH2_INVALID_IDX {
            if tid == 0usize {
                out_tokens[slot] = DFLASH2_INVALID_IDX;
            }
            sync_cube();
        } else {
            let pred_base = (prev_tok as usize) * rank;
            let gh_base = slot * rank;
            let mut r = tid;
            while r < rank {
                s_gate[r] =
                    f32::cast_from(pred_codebook[pred_base + r]) * f32::cast_from(gate_hidden[gh_base + r]);
                r += CUBE_DIM as usize;
            }
            sync_cube();

            let mut cand = sg_id;
            while cand < top_k {
                let cand_id = topk_ids[slot * top_k + cand];
                let unary = topk_vals[slot * top_k + cand];
                let mut score = neg_inf;
                // Finite check: unary == unary and unary > neg_inf
                if cand_id != DFLASH2_INVALID_IDX && unary == unary && unary > neg_inf {
                    let succ_base = (cand_id as usize) * rank;
                    let mut dot = 0.0f32;
                    let mut j = lane;
                    while j < rank {
                        dot += s_gate[j] * f32::cast_from(succ_codebook[succ_base + j]);
                        j += plane_dim;
                    }
                    dot = plane_sum(dot);
                    score = unary + dot;
                }
                if lane == 0usize {
                    s_scores[cand] = score;
                }
                cand += num_sgs;
            }
            sync_cube();

            if tid == 0usize {
                let mut best_score = neg_inf;
                let mut best_cand = 0usize;
                let mut has_cand = false;
                for c in 0..top_k {
                    let sc = s_scores[c];
                    if sc == sc
                        && sc > neg_inf
                        && (!has_cand || sc > best_score || (sc == best_score && c < best_cand))
                    {
                        best_score = sc;
                        best_cand = c;
                        has_cand = true;
                    }
                }
                if has_cand {
                    let chosen = topk_ids[slot * top_k + best_cand];
                    s_prev[0] = chosen;
                    out_tokens[slot] = chosen;
                } else {
                    s_prev[0] = DFLASH2_INVALID_IDX;
                    out_tokens[slot] = DFLASH2_INVALID_IDX;
                }
            }
            sync_cube();
        }
    }
}

/// Canonical DSL `qsa_index_score`: fused Qwen Sparse Attention (QSA) & Hanzo LSA compressed-key
/// index scoring:
/// `scores[r, g] = (1 / sqrt(dim)) * sum_{h=0..heads} max(0.0, dot(q[r, h, :], kc[g, :]))`
///
/// Eliminates the `[G, rows, heads]` intermediate tensor, dtype casts, and transposes.
/// Caches `kc[g, 0..dim]` in shared memory once across all `heads` (`dim <= 256`).
/// Grid: `(groups, rows, 1)`, Block: `(64, 1, 1)`. `dims = [rows, heads, groups, dim]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn qsa_index_score<F: Float>(
    q: &Array<F>,
    kc: &Array<F>,
    scores: &mut Array<f32>,
    dims: &Array<u32>,
) {
    let rows = dims[0] as usize;
    let heads = dims[1] as usize;
    let groups = dims[2] as usize;
    let dim = dims[3] as usize;

    let g = CUBE_POS_X as usize;
    let r = CUBE_POS_Y as usize;
    if g >= groups || r >= rows {
        terminate!();
    }
    let tid = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let plane_dim = PLANE_DIM as usize;
    let nwarps = step / plane_dim;

    let mut s_kc = SharedMemory::<f32>::new(256usize);
    let mut s_warp = SharedMemory::<f32>::new(4usize);
    if tid < 4usize {
        s_warp[tid] = 0.0f32;
    }
    let mut d = tid;
    while d < dim {
        s_kc[d] = f32::cast_from(kc[g * dim + d]);
        d += step;
    }
    sync_cube();

    let mut total_score = 0.0f32;
    for h in 0..heads {
        let q_base = (r * heads + h) * dim;
        let mut dot = 0.0f32;
        let mut j = tid;
        while j < dim {
            dot += f32::cast_from(q[q_base + j]) * s_kc[j];
            j += step;
        }
        let wdot = plane_sum(dot);
        if tid % plane_dim == 0usize {
            s_warp[tid / plane_dim] = wdot;
        }
        sync_cube();
        if tid == 0usize {
            let mut hdot = 0.0f32;
            for w in 0..nwarps {
                hdot += s_warp[w];
            }
            if hdot > 0.0f32 {
                total_score += hdot;
            }
        }
        sync_cube();
    }

    if tid == 0usize {
        let inv_sqrt_d = 1.0f32 / f32::cast_from(dim as u32).sqrt();
        scores[r * groups + g] = total_score * inv_sqrt_d;
    }
}

/// Canonical DSL `gdn_scan_trail_io`: fused Gated DeltaNet recurrent scan with per-step state-trail
/// recording for speculative verification (DFlash 2 / MTP) with O(1) atomic rollback.
///
/// - `q`, `k`: `[bh, seq, k_dim]` (`F`, `q` pre-scaled by `1/sqrt(k_dim)`)
/// - `v`, `out`: `[bh, seq, v_dim]` (`F`)
/// - `g`, `beta`: `[bh, seq]` (`f32`)
/// - `state`: `[bh, k_dim, v_dim]` (`f32`, updated in place to step `seq - 1`)
/// - `trail_states`: `[seq, bh, k_dim, v_dim]` (`f32`, post-update state after each step `t`)
/// - `dims`: `[bh_total, seq_len]`
///
/// Grid: `(v_dim / 64, bh_total, 1)`, Block: `(64, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn gdn_scan_trail_io<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    g: &Array<f32>,
    beta: &Array<f32>,
    state: &mut Array<f32>,
    out: &mut Array<F>,
    trail_states: &mut Array<f32>,
    dims: &Array<u32>,
    #[comptime] k_dim: usize,
    #[comptime] v_dim: usize,
) {
    let bh_total = dims[0] as usize;
    let seq_len = dims[1] as usize;
    let v_tile = CUBE_POS_X as usize;
    let bh = CUBE_POS_Y as usize;
    let tid = UNIT_POS as usize;
    let v_idx = v_tile * 64usize + tid;

    if bh >= bh_total || v_idx >= v_dim {
        terminate!();
    }

    let qk_bh = bh * seq_len * k_dim;
    let v_bh = bh * seq_len * v_dim;
    let gb_bh = bh * seq_len;
    let st_stride = k_dim * v_dim;
    let state_base = bh * st_stride;

    let mut k_buf = SharedMemory::<f32>::new(k_dim);
    let mut q_buf = SharedMemory::<f32>::new(k_dim);

    let mut s = Array::<f32>::new(k_dim);
    for j in 0..k_dim {
        s[j] = state[state_base + j * v_dim + v_idx];
    }

    for t in 0..seq_len {
        let mut jk = tid;
        while jk < k_dim {
            k_buf[jk] = f32::cast_from(k[qk_bh + t * k_dim + jk]);
            q_buf[jk] = f32::cast_from(q[qk_bh + t * k_dim + jk]);
            jk += 64usize;
        }
        sync_cube();

        let decay = g[gb_bh + t].exp();
        let beta_t = beta[gb_bh + t];
        let v_t = f32::cast_from(v[v_bh + t * v_dim + v_idx]);

        let mut kv_mem = 0.0f32;
        for j in 0..k_dim {
            let sj = s[j] * decay;
            s[j] = sj;
            kv_mem += sj * k_buf[j];
        }
        let delta = (v_t - kv_mem) * beta_t;

        let trail_base = (t * bh_total + bh) * st_stride;
        let mut y_t = 0.0f32;
        for j in 0..k_dim {
            let sj = s[j] + k_buf[j] * delta;
            s[j] = sj;
            y_t += sj * q_buf[j];
            trail_states[trail_base + j * v_dim + v_idx] = sj;
        }
        out[v_bh + t * v_dim + v_idx] = F::cast_from(y_t);
        sync_cube();
    }

    for j in 0..k_dim {
        state[state_base + j * v_dim + v_idx] = s[j];
    }
}

// ===========================================================================
// Host launch wrappers (used by `kernel-gen` to lower & capture all 4 backends)
// ===========================================================================

pub fn dflash2_block_conv_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[F],
    dynamic_k: &[F],
    base_kernel: &[F],
    residual: &[F],
    slots: usize,
    hidden: usize,
    kernel_size: usize,
    group_size: usize,
    half_idx: usize,
    has_residual: bool,
) -> Vec<F> {
    let total = slots * hidden;
    let xh = client.create_from_slice(F::as_bytes(x));
    let dh = client.create_from_slice(F::as_bytes(dynamic_k));
    let bh = client.create_from_slice(F::as_bytes(base_kernel));
    let rh = client.create_from_slice(F::as_bytes(residual));
    let oh = client.create_from_slice(&vec![0u8; total * std::mem::size_of::<F>()]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[
        slots as u32,
        hidden as u32,
        kernel_size as u32,
        group_size as u32,
        half_idx as u32,
        u32::from(has_residual),
    ]));
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    unsafe {
        dflash2_block_conv::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(xh, x.len()),
            ArrayArg::from_raw_parts(dh, dynamic_k.len()),
            ArrayArg::from_raw_parts(bh, base_kernel.len()),
            ArrayArg::from_raw_parts(rh, residual.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(dimsh, 6),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn dflash2_topk_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    logits: &[F],
    nrows: usize,
    ncols: usize,
    k: usize,
) -> (Vec<f32>, Vec<u32>) {
    let lh = client.create_from_slice(F::as_bytes(logits));
    let vh = client.create_from_slice(&vec![0u8; nrows * k * 4]);
    let ih = client.create_from_slice(&vec![0u8; nrows * k * 4]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[nrows as u32, ncols as u32, k as u32]));
    unsafe {
        dflash2_topk::launch_unchecked::<F, R>(
            client,
            Grid::Static(nrows as u32, 1, 1),
            Block::new_1d(256),
            ArrayArg::from_raw_parts(lh, logits.len()),
            ArrayArg::from_raw_parts(vh.clone(), nrows * k),
            ArrayArg::from_raw_parts(ih.clone(), nrows * k),
            ArrayArg::from_raw_parts(dimsh, 3),
        );
    }
    (
        f32::from_bytes(&client.read_one_unchecked(vh)).to_vec(),
        u32::from_bytes(&client.read_one_unchecked(ih)).to_vec(),
    )
}

pub fn dflash2_greedy_walk_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    topk_vals: &[f32],
    topk_ids: &[u32],
    gate_hidden: &[F],
    pred_codebook: &[F],
    succ_codebook: &[F],
    anchor_token: u32,
    slots: usize,
    top_k: usize,
    rank: usize,
) -> Vec<u32> {
    let vh = client.create_from_slice(f32::as_bytes(topk_vals));
    let ih = client.create_from_slice(u32::as_bytes(topk_ids));
    let gh = client.create_from_slice(F::as_bytes(gate_hidden));
    let ph = client.create_from_slice(F::as_bytes(pred_codebook));
    let sh = client.create_from_slice(F::as_bytes(succ_codebook));
    let oh = client.create_from_slice(&vec![0u8; slots * 4]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[
        anchor_token,
        slots as u32,
        top_k as u32,
        rank as u32,
    ]));
    unsafe {
        dflash2_greedy_walk::launch_unchecked::<F, R>(
            client,
            Grid::Static(1, 1, 1),
            Block::new_1d(256),
            ArrayArg::from_raw_parts(vh, topk_vals.len()),
            ArrayArg::from_raw_parts(ih, topk_ids.len()),
            ArrayArg::from_raw_parts(gh, gate_hidden.len()),
            ArrayArg::from_raw_parts(ph, pred_codebook.len()),
            ArrayArg::from_raw_parts(sh, succ_codebook.len()),
            ArrayArg::from_raw_parts(oh.clone(), slots),
            ArrayArg::from_raw_parts(dimsh, 4),
        );
    }
    u32::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn qsa_index_score_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    q: &[F],
    kc: &[F],
    rows: usize,
    heads: usize,
    groups: usize,
    dim: usize,
) -> Vec<f32> {
    let qh = client.create_from_slice(F::as_bytes(q));
    let kh = client.create_from_slice(F::as_bytes(kc));
    let sh = client.create_from_slice(&vec![0u8; rows * groups * 4]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[
        rows as u32,
        heads as u32,
        groups as u32,
        dim as u32,
    ]));
    unsafe {
        qsa_index_score::launch_unchecked::<F, R>(
            client,
            Grid::Static(groups as u32, rows as u32, 1),
            Block::new_1d(64),
            ArrayArg::from_raw_parts(qh, q.len()),
            ArrayArg::from_raw_parts(kh, kc.len()),
            ArrayArg::from_raw_parts(sh.clone(), rows * groups),
            ArrayArg::from_raw_parts(dimsh, 4),
        );
    }
    f32::from_bytes(&client.read_one_unchecked(sh)).to_vec()
}

pub fn gdn_scan_trail_io_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    q: &[F],
    k: &[F],
    v: &[F],
    g: &[f32],
    beta: &[f32],
    state: &[f32],
    bh_total: usize,
    seq_len: usize,
    k_dim: usize,
    v_dim: usize,
) -> (Vec<F>, Vec<f32>) {
    let qh = client.create_from_slice(F::as_bytes(q));
    let kh = client.create_from_slice(F::as_bytes(k));
    let vh = client.create_from_slice(F::as_bytes(v));
    let gh = client.create_from_slice(f32::as_bytes(g));
    let bh = client.create_from_slice(f32::as_bytes(beta));
    let sth = client.create_from_slice(f32::as_bytes(state));
    let out_n = bh_total * seq_len * v_dim;
    let trail_n = seq_len * bh_total * k_dim * v_dim;
    let oh = client.create_from_slice(&vec![0u8; out_n * std::mem::size_of::<F>()]);
    let trh = client.create_from_slice(&vec![0u8; trail_n * 4]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[bh_total as u32, seq_len as u32]));
    unsafe {
        gdn_scan_trail_io::launch_unchecked::<F, R>(
            client,
            Grid::Static((v_dim / 64) as u32, bh_total as u32, 1),
            Block::new_1d(64),
            ArrayArg::from_raw_parts(qh, q.len()),
            ArrayArg::from_raw_parts(kh, k.len()),
            ArrayArg::from_raw_parts(vh, v.len()),
            ArrayArg::from_raw_parts(gh, g.len()),
            ArrayArg::from_raw_parts(bh, beta.len()),
            ArrayArg::from_raw_parts(sth, state.len()),
            ArrayArg::from_raw_parts(oh.clone(), out_n),
            ArrayArg::from_raw_parts(trh.clone(), trail_n),
            ArrayArg::from_raw_parts(dimsh, 2),
            k_dim,
            v_dim,
        );
    }
    (
        F::from_bytes(&client.read_one_unchecked(oh)).to_vec(),
        f32::from_bytes(&client.read_one_unchecked(trh)).to_vec(),
    )
}
