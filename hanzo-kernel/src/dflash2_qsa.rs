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
        if v == v && (topk_better(v, c_u, thresh_v, thresh_i) || (v == thresh_v && c_u == thresh_i))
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
                s_gate[r] = f32::cast_from(pred_codebook[pred_base + r])
                    * f32::cast_from(gate_hidden[gh_base + r]);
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
    // One slot per plane: up to 256 threads over planes as narrow as 8 lanes.
    let mut s_warp = SharedMemory::<f32>::new(32usize);
    if tid < 32usize {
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

/// Maps an IEEE-754 `f32` score to a monotonic `u32` descending-order radix key
/// (`+inf` -> smallest key, higher finite > lower finite, `-0.0 == +0.0`, NaN -> `u32::MAX`).
#[device]
fn f32_desc_key(v: f32) -> u32 {
    let mut out = u32::new(0xffff_ffffi64);
    if v == v {
        let mut vn = v;
        if vn == 0.0f32 {
            vn = 0.0f32;
        }
        let bits = u32::reinterpret(vn);
        if (bits & 0x8000_0000u32) != 0u32 {
            out = bits;
        } else {
            out = 0x7fff_ffffu32 - bits;
        }
    }
    out
}

/// Exact IEEE FP8 E4M3FN byte (`0..=255` in low 8 bits of `u32`) to `f32`.
#[device]
fn fp8_e4m3_to_f32(byte: u32) -> f32 {
    let sign = (byte & 0x80u32) << 24u32;
    let exp = (byte >> 3u32) & 0x0fu32;
    let mant = byte & 0x07u32;
    let out = if exp == 0u32 {
        let mag = f32::cast_from(mant) * 0.001953125f32; // 2^-9
        if sign != 0u32 {
            -mag
        } else {
            mag
        }
    } else if exp == 15u32 && mant == 7u32 {
        f32::reinterpret(sign | 0x7fc0_0000u32)
    } else {
        let f32_exp = (exp + 120u32) << 23u32;
        let f32_mant = mant << 20u32;
        f32::reinterpret(sign | f32_exp | f32_mant)
    };
    out
}

/// Canonical DSL `qsa_topk_expand`: exact deterministic on-GPU QSA top-k group selection
/// (supports arbitrary `blocks`, including `blocks = 512` for Zen7/Qwen4 `top_k = 2048, ratio = 4`,
/// and arbitrary context lengths up to 1M+) with fused ascending token expansion + open-tail append.
///
/// Matches `qsa::top` bit-for-bit: score descending, `-0.0` tied with `+0.0`, ties broken by lower
/// group index, emitted in ascending group order, each selected group `j` expanded to
/// `[j*ratio .. (j+1)*ratio)` followed by `[tail_start .. tail_start + tail_len)`.
///
/// - `scores`: `[rows, stride_groups]` (`f32`)
/// - `row_meta`: `[rows * 3]` (`u32`): per row `[visible_groups, tail_start, tail_len]`
/// - `out_tokens`: `[rows, out_width]` (`u32`, unused tail slots filled with `u32::MAX`)
/// - `dims`: `[rows, stride_groups, blocks, ratio, out_width]`
///
/// Grid: `(rows, 1, 1)`, Block: `(256, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn qsa_topk_expand(
    scores: &Array<f32>,
    row_meta: &Array<u32>,
    out_tokens: &mut Array<u32>,
    dims: &Array<u32>,
) {
    let rows = dims[0] as usize;
    let stride_groups = dims[1] as usize;
    let blocks = dims[2] as usize;
    let ratio = dims[3] as usize;
    let out_width = dims[4] as usize;

    let row = CUBE_POS as usize;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS as usize;
    let row_base = row * stride_groups;
    let out_base = row * out_width;
    let visible_g = row_meta[row * 3usize] as usize;
    let tail_start = row_meta[row * 3usize + 1usize];
    let tail_len = row_meta[row * 3usize + 2usize] as usize;

    let hist = SharedMemory::<Atomic<u32>>::new(256usize);
    let mut s_state = SharedMemory::<u32>::new(4usize); // [0]=prefix, [1]=mask, [2]=rem, [3]=out_idx
    let mut s_flag = SharedMemory::<u32>::new(256usize);
    let mut s_slot = SharedMemory::<u32>::new(256usize);

    if visible_g <= blocks {
        // Keep all visible groups in ascending order.
        let mut g = tid;
        while g < visible_g {
            let mut r = 0usize;
            while r < ratio {
                let dst = g * ratio + r;
                if dst < out_width {
                    out_tokens[out_base + dst] = (g * ratio + r) as u32;
                }
                r += 1usize;
            }
            g += DFLASH2_TOPK_THREADS;
        }
        let tail_off = visible_g * ratio;
        let mut t = tid;
        while t < tail_len {
            let dst = tail_off + t;
            if dst < out_width {
                out_tokens[out_base + dst] = tail_start + (t as u32);
            }
            t += DFLASH2_TOPK_THREADS;
        }
        let mut p = tail_off + tail_len + tid;
        while p < out_width {
            out_tokens[out_base + p] = DFLASH2_INVALID_IDX;
            p += DFLASH2_TOPK_THREADS;
        }
        terminate!();
    }

    if tid == 0usize {
        s_state[0] = 0u32; // prefix
        s_state[1] = 0u32; // mask
        s_state[2] = blocks as u32; // remaining rank (1-based)
        s_state[3] = 0u32; // emitted group count
    }
    sync_cube();

    // 4-pass 8-bit MSB radix select finds exact (thresh, ties_needed) for any blocks <= visible_g.
    let mut pass = 0u32;
    while pass < 4u32 {
        let shift = 24u32 - pass * 8u32;
        hist[tid].store(0u32);
        sync_cube();

        let prefix = s_state[0];
        let mask = s_state[1];
        let mut j = tid;
        while j < visible_g {
            let key = f32_desc_key(scores[row_base + j]);
            if (key & mask) == prefix {
                let bucket = ((key >> shift) & 0xffu32) as usize;
                hist[bucket].fetch_add(1u32);
            }
            j += DFLASH2_TOPK_THREADS;
        }
        sync_cube();

        if tid == 0usize {
            let rem = s_state[2];
            let mut acc = u32::new(0i64);
            let mut chosen = u32::new(255i64);
            let mut prev_acc = u32::new(0i64);
            let mut found = u32::new(0i64);
            let mut b = 0usize;
            while b < 256usize {
                if found == 0u32 {
                    let c = hist[b].load();
                    if acc + c >= rem {
                        chosen = b as u32;
                        prev_acc = acc;
                        found = u32::new(1i64);
                    }
                    acc += c;
                }
                b += 1usize;
            }
            s_state[0] = prefix | (chosen << shift);
            s_state[1] = mask | (0xffu32 << shift);
            s_state[2] = rem - prev_acc;
        }
        sync_cube();
        pass += 1u32;
    }

    // Emit selected groups in ascending group-index order in 256-group chunks.
    let thresh = s_state[0];
    let mut chunk_base = 0usize;
    while chunk_base < visible_g {
        let j = chunk_base + tid;
        let mut fl = 0u32;
        if j < visible_g {
            let key = f32_desc_key(scores[row_base + j]);
            if key < thresh {
                fl = 1u32;
            } else if key == thresh {
                fl = 2u32;
            }
        }
        s_flag[tid] = fl;
        sync_cube();

        if tid == 0usize {
            let mut out_idx = s_state[3];
            let mut ties_left = s_state[2];
            let mut i = 0usize;
            while i < DFLASH2_TOPK_THREADS {
                let f = s_flag[i];
                if f == 1u32 {
                    s_slot[i] = out_idx;
                    out_idx += 1u32;
                } else if f == 2u32 && ties_left > 0u32 {
                    s_slot[i] = out_idx;
                    out_idx += 1u32;
                    ties_left -= 1u32;
                } else {
                    s_slot[i] = DFLASH2_INVALID_IDX;
                }
                i += 1usize;
            }
            s_state[3] = out_idx;
            s_state[2] = ties_left;
        }
        sync_cube();

        let slot = s_slot[tid];
        if slot != DFLASH2_INVALID_IDX {
            let slot_u = slot as usize;
            let mut r = 0usize;
            while r < ratio {
                let dst = slot_u * ratio + r;
                if dst < out_width {
                    out_tokens[out_base + dst] = (j * ratio + r) as u32;
                }
                r += 1usize;
            }
        }
        sync_cube();
        chunk_base += DFLASH2_TOPK_THREADS;
    }

    // Append open tail tokens and pad any unused output slots.
    let tail_off = blocks * ratio;
    let mut t = tid;
    while t < tail_len {
        let dst = tail_off + t;
        if dst < out_width {
            out_tokens[out_base + dst] = tail_start + (t as u32);
        }
        t += DFLASH2_TOPK_THREADS;
    }
    let mut p = tail_off + tail_len + tid;
    while p < out_width {
        out_tokens[out_base + p] = DFLASH2_INVALID_IDX;
        p += DFLASH2_TOPK_THREADS;
    }
}

/// Canonical DSL `qsa_gather_paged_kv`: coalesced single-launch gather from paged KV cache
/// (`Key [B,H,D/x,S,x]`, `Value [B,H,D,S]`, or `Hnd [B,H,S,D]`) indexed directly by GPU
/// `block_table` and GPU `tokens` (`[n_tokens]` u32) into contiguous `[H, n_tokens, D]`.
///
/// Eliminates the `n_tokens * H * D` (1M+ element) scalar `index_select` index tensor,
/// host block-table downloads, and transpose/contiguous passes on QSA sparse decode/prefill.
///
/// - `dims`: `[layout_kind, heads, dim, block_size, x_vec, n_tokens]`
///   (`layout_kind`: `0 = Key`, `1 = Value`, `2 = Hnd`)
///
/// Grid: `(n_tokens, heads, 1)`, Block: `(256, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn qsa_gather_paged_kv<F: Float>(
    cache: &Array<F>,
    block_table: &Array<u32>,
    tokens: &Array<u32>,
    out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let layout_kind = dims[0];
    let heads = dims[1] as usize;
    let dim = dims[2] as usize;
    let block_size = dims[3] as usize;
    let x_vec = dims[4] as usize;
    let n_tokens = dims[5] as usize;

    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    if t >= n_tokens || h >= heads {
        terminate!();
    }
    let tok = tokens[t] as usize;
    let blk = block_table[tok / block_size] as usize;
    let off = tok % block_size;
    let out_row = (h * n_tokens + t) * dim;

    let mut d = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    while d < dim {
        let src = if layout_kind == 0u32 {
            // Key: [blocks, heads, dim/x, block_size, x]
            let chunks = dim / x_vec;
            let c = d / x_vec;
            let xi = d % x_vec;
            (((blk * heads + h) * chunks + c) * block_size + off) * x_vec + xi
        } else if layout_kind == 1u32 {
            // Value: [blocks, heads, dim, block_size]
            ((blk * heads + h) * dim + d) * block_size + off
        } else {
            // Hnd: [blocks, heads, block_size, dim]
            ((blk * heads + h) * block_size + off) * dim + d
        };
        out[out_row + d] = cache[src];
        d += step;
    }
}

/// Canonical DSL `qsa_gather_paged_kv_fp8`: fused paged `F8E4M3` KV gather + exact E4M3FN
/// dequantization + scale multiplication into contiguous `[H, n_tokens, D]` (`F` = BF16/F16/F32).
///
/// `cache_u32` views the raw `u8` F8E4M3 paged buffer as packed `u32` words (4 bytes/word,
/// avoiding Vulkan 8-bit storage-buffer capability requirements).
/// `scale` holds `[1]` f32 scalar multiplier (`1.0` when unscaled).
///
/// - `dims`: `[layout_kind, heads, dim, block_size, x_vec, n_tokens]`
///
/// Grid: `(n_tokens, heads, 1)`, Block: `(256, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn qsa_gather_paged_kv_fp8<F: Float>(
    cache_u32: &Array<u32>,
    scale: &Array<f32>,
    block_table: &Array<u32>,
    tokens: &Array<u32>,
    out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let layout_kind = dims[0];
    let heads = dims[1] as usize;
    let dim = dims[2] as usize;
    let block_size = dims[3] as usize;
    let x_vec = dims[4] as usize;
    let n_tokens = dims[5] as usize;

    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    if t >= n_tokens || h >= heads {
        terminate!();
    }
    let tok = tokens[t] as usize;
    let blk = block_table[tok / block_size] as usize;
    let off = tok % block_size;
    let out_row = (h * n_tokens + t) * dim;
    let sc = scale[0];

    let mut d = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    while d < dim {
        let src_byte = if layout_kind == 0u32 {
            let chunks = dim / x_vec;
            let c = d / x_vec;
            let xi = d % x_vec;
            (((blk * heads + h) * chunks + c) * block_size + off) * x_vec + xi
        } else if layout_kind == 1u32 {
            ((blk * heads + h) * dim + d) * block_size + off
        } else {
            ((blk * heads + h) * block_size + off) * dim + d
        };
        let word = cache_u32[src_byte >> 2usize];
        let shift = ((src_byte & 3usize) as u32) * 8u32;
        let b = (word >> shift) & 0xffu32;
        out[out_row + d] = F::cast_from(fp8_e4m3_to_f32(b) * sc);
        d += step;
    }
}

pub fn qsa_topk_expand_run<R: Runtime>(
    client: &ComputeClient<R>,
    scores: &[f32],
    row_meta: &[u32],
    rows: usize,
    stride_groups: usize,
    blocks: usize,
    ratio: usize,
    out_width: usize,
) -> Vec<u32> {
    let sh = client.create_from_slice(f32::as_bytes(scores));
    let mh = client.create_from_slice(u32::as_bytes(row_meta));
    let oh = client.create_from_slice(&vec![0u8; rows * out_width * 4]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[
        rows as u32,
        stride_groups as u32,
        blocks as u32,
        ratio as u32,
        out_width as u32,
    ]));
    unsafe {
        qsa_topk_expand::launch_unchecked::<R>(
            client,
            Grid::Static(rows as u32, 1, 1),
            Block::new_1d(DFLASH2_TOPK_THREADS as u32),
            ArrayArg::from_raw_parts(sh, scores.len()),
            ArrayArg::from_raw_parts(mh, row_meta.len()),
            ArrayArg::from_raw_parts(oh.clone(), rows * out_width),
            ArrayArg::from_raw_parts(dimsh, 5),
        );
    }
    u32::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_gather_paged_kv_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    cache: &[F],
    block_table: &[u32],
    tokens: &[u32],
    layout_kind: u32,
    heads: usize,
    dim: usize,
    block_size: usize,
    x_vec: usize,
) -> Vec<F> {
    let n_tokens = tokens.len();
    let ch = client.create_from_slice(F::as_bytes(cache));
    let bth = client.create_from_slice(u32::as_bytes(block_table));
    let tkh = client.create_from_slice(u32::as_bytes(tokens));
    let out_n = heads * n_tokens * dim;
    let oh = client.create_from_slice(&vec![0u8; out_n * std::mem::size_of::<F>()]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[
        layout_kind,
        heads as u32,
        dim as u32,
        block_size as u32,
        x_vec as u32,
        n_tokens as u32,
    ]));
    unsafe {
        qsa_gather_paged_kv::launch_unchecked::<F, R>(
            client,
            Grid::Static(n_tokens as u32, heads as u32, 1),
            Block::new_1d(256),
            ArrayArg::from_raw_parts(ch, cache.len()),
            ArrayArg::from_raw_parts(bth, block_table.len()),
            ArrayArg::from_raw_parts(tkh, tokens.len()),
            ArrayArg::from_raw_parts(oh.clone(), out_n),
            ArrayArg::from_raw_parts(dimsh, 6),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_gather_paged_kv_fp8_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    cache_u32: &[u32],
    scale: &[f32],
    block_table: &[u32],
    tokens: &[u32],
    layout_kind: u32,
    heads: usize,
    dim: usize,
    block_size: usize,
    x_vec: usize,
) -> Vec<F> {
    let n_tokens = tokens.len();
    let ch = client.create_from_slice(u32::as_bytes(cache_u32));
    let sch = client.create_from_slice(f32::as_bytes(scale));
    let bth = client.create_from_slice(u32::as_bytes(block_table));
    let tkh = client.create_from_slice(u32::as_bytes(tokens));
    let out_n = heads * n_tokens * dim;
    let oh = client.create_from_slice(&vec![0u8; out_n * std::mem::size_of::<F>()]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[
        layout_kind,
        heads as u32,
        dim as u32,
        block_size as u32,
        x_vec as u32,
        n_tokens as u32,
    ]));
    unsafe {
        qsa_gather_paged_kv_fp8::launch_unchecked::<F, R>(
            client,
            Grid::Static(n_tokens as u32, heads as u32, 1),
            Block::new_1d(256),
            ArrayArg::from_raw_parts(ch, cache_u32.len()),
            ArrayArg::from_raw_parts(sch, scale.len()),
            ArrayArg::from_raw_parts(bth, block_table.len()),
            ArrayArg::from_raw_parts(tkh, tokens.len()),
            ArrayArg::from_raw_parts(oh.clone(), out_n),
            ArrayArg::from_raw_parts(dimsh, 6),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

/// Helper: resolve element index in K cache for `(kv_layout, kv_head, tok, d)`.
/// - `kv_layout == 0`: Eager `[kv_heads, kv_stride, head_dim]`
/// - `kv_layout == 1`: Paged Standard Key `[num_blocks, kv_heads, head_dim / x_vec, block_size, x_vec]`
/// - `kv_layout == 2`: Paged HND `[num_blocks, kv_heads, block_size, head_dim]`
#[cube]
fn qsa_k_elem_idx(
    kv_layout: u32,
    kv_head: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    block_size: usize,
    x_vec: usize,
    blk: usize,
    off: usize,
    tok: usize,
    d: usize,
) -> usize {
    if kv_layout == 0u32 {
        (kv_head * kv_stride + tok) * head_dim + d
    } else if kv_layout == 1u32 {
        let chunks = head_dim / x_vec;
        let c = d / x_vec;
        let xi = d % x_vec;
        (((blk * kv_heads + kv_head) * chunks + c) * block_size + off) * x_vec + xi
    } else {
        ((blk * kv_heads + kv_head) * block_size + off) * head_dim + d
    }
}

/// Helper: resolve element index in V cache for `(kv_layout, kv_head, tok, d)`.
/// - `kv_layout == 0`: Eager `[kv_heads, kv_stride, head_dim]`
/// - `kv_layout == 1`: Paged Standard Value `[num_blocks, kv_heads, head_dim, block_size]`
/// - `kv_layout == 2`: Paged HND `[num_blocks, kv_heads, block_size, head_dim]`
#[cube]
fn qsa_v_elem_idx(
    kv_layout: u32,
    kv_head: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    block_size: usize,
    blk: usize,
    off: usize,
    tok: usize,
    d: usize,
) -> usize {
    if kv_layout == 0u32 {
        (kv_head * kv_stride + tok) * head_dim + d
    } else if kv_layout == 1u32 {
        ((blk * kv_heads + kv_head) * head_dim + d) * block_size + off
    } else {
        ((blk * kv_heads + kv_head) * block_size + off) * head_dim + d
    }
}

/// Canonical DSL `qsa_sparse_prefill`: zero-sync fused QSA sparse attention over GPU-resident
/// `top_groups` (`[sparse_n, blocks]` u32, padded with `0xFFFFFFFF`) + Eager or Paged KV cache,
/// supporting Wave32 & Wave64 across Vulkan (Intel Xe2 / AMD / NVIDIA), CUDA, ROCm, and Metal.
///
/// - `q`: `[heads, sparse_n, head_dim]` (`head_dim <= 256`)
/// - `k`, `v`: Eager (`kv_layout == 0`), Paged Standard (`kv_layout == 1`), or Paged HND (`kv_layout == 2`)
/// - `top_groups`: `[sparse_n, blocks]` (`u32`)
/// - `block_table`: `[max_blocks]` (`u32`, unused dummy `[1]` when `kv_layout == 0`)
/// - `out`: `[heads, sparse_n, head_dim]`
/// - `dims`: `[sparse_n, heads, kv_heads, head_dim, kv_stride, blocks, ratio, pos_start, kv_layout, block_size, x_vec]`
///
/// Grid: `(heads, sparse_n, 1)`, Block: `(64, 1, 1)`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn qsa_sparse_prefill<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    top_groups: &Array<u32>,
    block_table: &Array<u32>,
    out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let sparse_n = dims[0] as usize;
    let heads = dims[1] as usize;
    let kv_heads = dims[2] as usize;
    let head_dim = dims[3] as usize;
    let kv_stride = dims[4] as usize;
    let blocks = dims[5] as usize;
    let ratio = dims[6] as usize;
    let pos_start = dims[7] as usize;
    let kv_layout = dims[8];
    let block_size = dims[9] as usize;
    let x_vec = dims[10] as usize;

    let head = CUBE_POS_X as usize;
    let q_idx = CUBE_POS_Y as usize;
    if head >= heads || q_idx >= sparse_n {
        terminate!();
    }

    let tid = UNIT_POS as usize; // 0..63
    let plane_dim = PLANE_DIM as usize;
    let nwarps = 64usize / plane_dim;
    let fold = heads / kv_heads;
    let kv_head = head / fold;

    let q_scale = 1.0f32 / f32::cast_from(head_dim as u32).sqrt();
    let q_base = (head * sparse_n + q_idx) * head_dim;

    let d0 = tid;
    let d1 = tid + 64usize;
    let d2 = tid + 128usize;
    let d3 = tid + 192usize;

    let mut q0 = 0.0f32;
    if d0 < head_dim {
        q0 = f32::cast_from(q[q_base + d0]) * q_scale;
    }
    let mut q1 = 0.0f32;
    if d1 < head_dim {
        q1 = f32::cast_from(q[q_base + d1]) * q_scale;
    }
    let mut q2 = 0.0f32;
    if d2 < head_dim {
        q2 = f32::cast_from(q[q_base + d2]) * q_scale;
    }
    let mut q3 = 0.0f32;
    if d3 < head_dim {
        q3 = f32::cast_from(q[q_base + d3]) * q_scale;
    }

    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    let neg_inf = f32::new(-3.4e38f32);
    let neg_thresh = f32::new(-3.0e38f32);
    let mut m_i = neg_inf;
    let mut l_i = f32::new(0.0f32);

    let mut s_toks = SharedMemory::<u32>::new(8usize);
    let mut s_count = SharedMemory::<u32>::new(1usize);
    // 8 token slots per plane, up to 8 planes (64 threads over 8-lane planes).
    let mut s_warp = SharedMemory::<f32>::new(64usize);

    let g_base = q_idx * blocks;
    let pos = pos_start + q_idx;
    let tail_start = ((pos + 1usize) / ratio) * ratio;
    let tail_len = (pos + 1usize) - tail_start;

    let mut b_cursor = 0usize;
    let mut tail_done = 0usize;
    let mut done = u32::new(0);

    while done == 0u32 {
        if tid == 0usize {
            let mut cnt = 0usize;
            while b_cursor < blocks && (cnt + ratio) <= 8usize {
                let g = top_groups[g_base + b_cursor];
                if g == DFLASH2_INVALID_IDX {
                    b_cursor = blocks;
                } else {
                    let t0 = (g as usize) * ratio;
                    for r in 0..ratio {
                        s_toks[cnt + r] = (t0 + r) as u32;
                    }
                    cnt += ratio;
                    b_cursor += 1usize;
                }
            }
            if b_cursor >= blocks && tail_done < tail_len {
                while tail_done < tail_len && cnt < 8usize {
                    s_toks[cnt] = (tail_start + tail_done) as u32;
                    cnt += 1usize;
                    tail_done += 1usize;
                }
            }
            s_count[0] = cnt as u32;
        }
        sync_cube();

        let count = s_count[0] as usize;
        if count == 0usize {
            done = 1u32;
        } else {
            for t in 0..count {
                let tok = s_toks[t] as usize;
                let mut blk = 0usize;
                let mut off = 0usize;
                if kv_layout != 0u32 {
                    blk = block_table[tok / block_size] as usize;
                    off = tok % block_size;
                }

                let mut dot = 0.0f32;
                if d0 < head_dim {
                    let idx = qsa_k_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, x_vec, blk,
                        off, tok, d0,
                    );
                    dot += q0 * f32::cast_from(k[idx]);
                }
                if d1 < head_dim {
                    let idx = qsa_k_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, x_vec, blk,
                        off, tok, d1,
                    );
                    dot += q1 * f32::cast_from(k[idx]);
                }
                if d2 < head_dim {
                    let idx = qsa_k_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, x_vec, blk,
                        off, tok, d2,
                    );
                    dot += q2 * f32::cast_from(k[idx]);
                }
                if d3 < head_dim {
                    let idx = qsa_k_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, x_vec, blk,
                        off, tok, d3,
                    );
                    dot += q3 * f32::cast_from(k[idx]);
                }
                let wdot = plane_sum(dot);
                if tid % plane_dim == 0usize {
                    s_warp[(tid / plane_dim) * 8usize + t] = wdot;
                }
            }
            sync_cube();

            let mut m_tile = neg_inf;
            for t in 0..count {
                let mut sc = 0.0f32;
                for w in 0..nwarps {
                    sc += s_warp[w * 8usize + t];
                }
                if sc > m_tile {
                    m_tile = sc;
                }
            }

            let mut m_new = m_tile;
            if m_i > m_new {
                m_new = m_i;
            }
            let mut alpha = f32::new(0.0f32);
            if m_i > neg_thresh {
                alpha = (m_i - m_new).exp();
            }
            l_i *= alpha;
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            o3 *= alpha;

            for t in 0..count {
                let mut sc = 0.0f32;
                for w in 0..nwarps {
                    sc += s_warp[w * 8usize + t];
                }
                let prob = (sc - m_new).exp();
                l_i += prob;
                let tok = s_toks[t] as usize;
                let mut blk = 0usize;
                let mut off = 0usize;
                if kv_layout != 0u32 {
                    blk = block_table[tok / block_size] as usize;
                    off = tok % block_size;
                }

                if d0 < head_dim {
                    let idx = qsa_v_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, blk, off,
                        tok, d0,
                    );
                    o0 += prob * f32::cast_from(v[idx]);
                }
                if d1 < head_dim {
                    let idx = qsa_v_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, blk, off,
                        tok, d1,
                    );
                    o1 += prob * f32::cast_from(v[idx]);
                }
                if d2 < head_dim {
                    let idx = qsa_v_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, blk, off,
                        tok, d2,
                    );
                    o2 += prob * f32::cast_from(v[idx]);
                }
                if d3 < head_dim {
                    let idx = qsa_v_elem_idx(
                        kv_layout, kv_head, kv_heads, head_dim, kv_stride, block_size, blk, off,
                        tok, d3,
                    );
                    o3 += prob * f32::cast_from(v[idx]);
                }
            }
            m_i = m_new;
            sync_cube();
        }
    }

    let mut inv_l = 0.0f32;
    if l_i > 0.0f32 {
        inv_l = 1.0f32 / l_i;
    }
    if d0 < head_dim {
        out[q_base + d0] = F::cast_from(o0 * inv_l);
    }
    if d1 < head_dim {
        out[q_base + d1] = F::cast_from(o1 * inv_l);
    }
    if d2 < head_dim {
        out[q_base + d2] = F::cast_from(o2 * inv_l);
    }
    if d3 < head_dim {
        out[q_base + d3] = F::cast_from(o3 * inv_l);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_sparse_prefill_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    q: &[F],
    k: &[F],
    v: &[F],
    top_groups: &[u32],
    block_table: &[u32],
    sparse_n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    blocks: usize,
    ratio: usize,
    pos_start: usize,
    kv_layout: u32,
    block_size: usize,
    x_vec: usize,
) -> Vec<F> {
    let qh = client.create_from_slice(F::as_bytes(q));
    let kh = client.create_from_slice(F::as_bytes(k));
    let vh = client.create_from_slice(F::as_bytes(v));
    let tgh = client.create_from_slice(u32::as_bytes(top_groups));
    let bth = client.create_from_slice(u32::as_bytes(block_table));
    let out_n = heads * sparse_n * head_dim;
    let oh = client.create_from_slice(&vec![0u8; out_n * std::mem::size_of::<F>()]);
    let dimsh = client.create_from_slice(u32::as_bytes(&[
        sparse_n as u32,
        heads as u32,
        kv_heads as u32,
        head_dim as u32,
        kv_stride as u32,
        blocks as u32,
        ratio as u32,
        pos_start as u32,
        kv_layout,
        block_size as u32,
        x_vec as u32,
    ]));
    unsafe {
        qsa_sparse_prefill::launch_unchecked::<F, R>(
            client,
            Grid::Static(heads as u32, sparse_n as u32, 1),
            Block::new_1d(64),
            ArrayArg::from_raw_parts(qh, q.len()),
            ArrayArg::from_raw_parts(kh, k.len()),
            ArrayArg::from_raw_parts(vh, v.len()),
            ArrayArg::from_raw_parts(tgh, top_groups.len()),
            ArrayArg::from_raw_parts(bth, block_table.len()),
            ArrayArg::from_raw_parts(oh.clone(), out_n),
            ArrayArg::from_raw_parts(dimsh, 11),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}
