//! Qwen4 / Zen6 / Qwen3.5 fused hot-path kernels in the Hanzo GPU DSL.
//!
//! Written once in Rust (`#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]`) and
//! lowered to native Metal Shading Language (`hanzo-ml/src/metal/dsl/*.metal`), CUDA, ROCm, and
//! Vulkan via `kernel-gen`. Every reduction uses hardware `plane_sum` / `plane_max` / `plane_min`
//! (`simd_sum` / `simd_max` / `simd_min` on Apple Silicon Metal).

use crate::prelude::*;

/// Fused gated-attention output: `out[i] = a[i] * sigmoid(b[i])` in F32, rounded once to `F`.
/// `dims = [total_elements]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn mul_sigmoid<F: Float>(a: &Array<F>, b: &Array<F>, out: &mut Array<F>, dims: &Array<u32>) {
    let idx = ABSOLUTE_POS;
    if idx < dims[0] as usize {
        let bv = f32::cast_from(b[idx]);
        let sig = 1.0f32 / (1.0f32 + (-bv).exp());
        out[idx] = F::cast_from(f32::cast_from(a[idx]) * sig);
    }
}

/// Fused Hyper-Connections stream aggregation:
/// `out[t, h] = (1 / n_streams) * sum_{s=0..n_streams} sigmoid(g[t, s, h]) * xn[t, s, h]`.
/// `dims = [num_tokens, n_streams, hidden]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn hyper_mean<F: Float>(xn: &Array<F>, g: &Array<F>, out: &mut Array<F>, dims: &Array<u32>) {
    let num_tokens = dims[0] as usize;
    let n_streams = dims[1] as usize;
    let hidden = dims[2] as usize;
    let total = num_tokens * hidden;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let t = idx / hidden;
        let h = idx % hidden;
        let base = t * n_streams * hidden + h;
        let mut acc = 0.0f32;
        for s in 0..n_streams {
            let off = base + s * hidden;
            let gv = f32::cast_from(g[off]);
            let sig = 1.0f32 / (1.0f32 + (-gv).exp());
            acc += sig * f32::cast_from(xn[off]);
        }
        out[idx] = F::cast_from(acc / f32::cast_from(n_streams as u32));
    }
}

/// Fused Hyper-Connections residual combine:
/// `out[t, s, h] = x[t, s, h] + 2 * sigmoid(inj[t, s] / n_streams) * y[t, h]`.
/// `dims = [num_tokens, n_streams, hidden]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn hyper_combine<F: Float>(
    x: &Array<F>,
    y: &Array<F>,
    inj: &Array<F>,
    out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let num_tokens = dims[0] as usize;
    let n_streams = dims[1] as usize;
    let hidden = dims[2] as usize;
    let total = num_tokens * n_streams * hidden;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let h = idx % hidden;
        let ts = idx / hidden;
        let t = ts / n_streams;
        let inv_n = 1.0f32 / f32::cast_from(n_streams as u32);
        let iv = f32::cast_from(inj[ts]) * inv_n;
        let gate = 2.0f32 / (1.0f32 + (-iv).exp());
        let yv = f32::cast_from(y[t * hidden + h]);
        out[idx] = F::cast_from(gate * yv + f32::cast_from(x[idx]));
    }
}

/// Fused Hyper-Connections scaled SiLU: `out[i] = silu(r[i] * inv_n)` rounded once to `F`.
/// `dims = [total_elements]`, `cfg = [inv_n]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn hyper_silu_div<F: Float>(
    r: &Array<F>,
    out: &mut Array<F>,
    cfg: &Array<f32>,
    dims: &Array<u32>,
) {
    let idx = ABSOLUTE_POS;
    if idx < dims[0] as usize {
        let v = f32::cast_from(r[idx]) * cfg[0];
        out[idx] = F::cast_from(v / (1.0f32 + (-v).exp()));
    }
}

/// Fused per-stream Hyper-Connections RMSNorm with per-stream F32 weight:
/// `x: [num_tokens, n_streams, hidden]` (`F`), `weight: [n_streams, hidden]` (`f32`).
/// One 256-thread block per `(token, stream)` row using hardware `plane_sum` (`simd_sum` on Metal).
/// `cfg = [eps]`, `dims = [n_streams, hidden]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn hyper_rms_norm<F: Float>(
    x: &Array<F>,
    weight: &Array<f32>,
    out: &mut Array<F>,
    cfg: &Array<f32>,
    dims: &Array<u32>,
) {
    let n_streams = dims[0] as usize;
    let hidden = dims[1] as usize;
    let eps = cfg[0];
    let row = CUBE_POS as usize;
    let stream = row % n_streams;
    let x_base = row * hidden;
    let w_base = stream * hidden;
    let tid = UNIT_POS as usize;
    let step = CUBE_DIM as usize;

    let mut sq = 0.0f32;
    let mut i = tid;
    while i < hidden {
        let v = f32::cast_from(x[x_base + i]);
        sq += v * v;
        i += step;
    }

    let ws = plane_sum(sq);
    let mut smem = SharedMemory::<f32>::new(8usize);
    let nwarps = CUBE_DIM / PLANE_DIM;
    if UNIT_POS % PLANE_DIM == 0 {
        smem[(UNIT_POS / PLANE_DIM) as usize] = ws;
    }
    sync_cube();
    let lane = UNIT_POS % PLANE_DIM;
    let mut v = 0.0f32;
    if lane < nwarps {
        v = smem[lane as usize];
    }
    let total_sq = plane_sum(v);
    let inv_rms = 1.0f32 / (total_sq / f32::cast_from(hidden as u32) + eps).sqrt();

    let mut o = tid;
    while o < hidden {
        let xv = f32::cast_from(x[x_base + o]);
        out[x_base + o] = F::cast_from(xv * inv_rms * weight[w_base + o]);
        o += step;
    }
}

/// Fused MoE router: softmax + top-k + optional top-k renormalization in one 32-lane simdgroup/warp.
/// `logits: [num_tokens, num_experts]` (`f32`, `num_experts <= 512`),
/// `out_indices: [num_tokens, topk]` (`u32`), `out_scores: [num_tokens, topk]` (`f32`).
/// `dims = [num_experts, topk, norm_topk]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn moe_route_f32_dsl(
    logits: &Array<f32>,
    out_indices: &mut Array<u32>,
    out_scores: &mut Array<f32>,
    dims: &Array<u32>,
) {
    let num_experts = dims[0] as usize;
    let topk = dims[1] as usize;
    let norm_topk = dims[2];
    let t = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    let row_base = t * num_experts;
    let out_base = t * topk;

    let stride = CUBE_DIM as usize;
    let mut probs = SharedMemory::<f32>::new(512usize);

    // Pass 1: row max
    let mut local_max = f32::new(-3.4e38f32);
    let mut e = lane;
    while e < num_experts {
        let v = logits[row_base + e];
        if v > local_max {
            local_max = v;
        }
        e += stride;
    }
    let row_max = plane_max(local_max);

    // Pass 2: exp + sum
    let mut local_sum = f32::new(0.0f32);
    e = lane;
    while e < num_experts {
        let p = (logits[row_base + e] - row_max).exp();
        probs[e] = p;
        local_sum += p;
        e += stride;
    }
    let inv_sum = f32::new(1.0f32) / plane_sum(local_sum);

    // Pass 3: normalize probabilities
    e = lane;
    while e < num_experts {
        probs[e] = probs[e] * inv_sum;
        e += stride;
    }
    sync_cube();

    // Pass 4: top-k selection with deterministic lowest-index tie-breaking
    let mut sum_topk = f32::new(0.0f32);
    for slot in 0..topk {
        let mut best_val = f32::new(-1.0f32);
        let mut best_idx = u32::new(0x7fff_ffffi64);
        e = lane;
        while e < num_experts {
            let p = probs[e];
            let eu = e as u32;
            if p > best_val || (p == best_val && eu < best_idx) {
                best_val = p;
                best_idx = eu;
            }
            e += stride;
        }
        let win_val = plane_max(best_val);
        let mut cand_idx = u32::new(0x7fff_ffffi64);
        if best_val == win_val {
            cand_idx = best_idx;
        }
        let win_idx = plane_min(cand_idx);
        if lane == 0usize {
            out_indices[out_base + slot] = win_idx;
            out_scores[out_base + slot] = win_val;
            probs[win_idx as usize] = f32::new(-2.0f32);
            sum_topk += win_val;
        }
        sync_cube();
    }

    if norm_topk != 0u32 && lane == 0usize && sum_topk > f32::new(0.0f32) {
        let inv_topk = f32::new(1.0f32) / sum_topk;
        for slot in 0..topk {
            out_scores[out_base + slot] = out_scores[out_base + slot] * inv_topk;
        }
    }
}

/// Fused per-head Q/K RMSNorm + partial GPT-NeoX RoPE (`rotary_dim = 2 * half_rot <= 256`).
/// `x, out: [B, H, S, D]` (`F`), `weight: [D]` (`f32`), `cos, sin: [B, S, half_rot]` (`f32`).
/// One 256-thread block per `(b, h, s)` head vector (`CUBE_POS = (b * H + h) * S + s`).
/// `cfg = [eps]`, `dims = [n_heads, seq_len, head_dim, half_rot]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn qk_norm_partial_rope<F: Float>(
    x: &Array<F>,
    weight: &Array<f32>,
    cos_in: &Array<f32>,
    sin_in: &Array<f32>,
    out: &mut Array<F>,
    cfg: &Array<f32>,
    dims: &Array<u32>,
) {
    let n_heads = dims[0] as usize;
    let seq_len = dims[1] as usize;
    let head_dim = dims[2] as usize;
    let half_rot = dims[3] as usize;
    let eps = cfg[0];

    let row = CUBE_POS as usize;
    let s = row % seq_len;
    let bh = row / seq_len;
    let b = bh / n_heads;
    let base = row * head_dim;
    let cs_base = (b * seq_len + s) * half_rot;
    let tid = UNIT_POS as usize;
    let step = CUBE_DIM as usize;

    let mut sq = 0.0f32;
    let mut i = tid;
    while i < head_dim {
        let v = f32::cast_from(x[base + i]);
        sq += v * v;
        i += step;
    }

    let ws = plane_sum(sq);
    let mut smem = SharedMemory::<f32>::new(8usize);
    let nwarps = CUBE_DIM / PLANE_DIM;
    if UNIT_POS % PLANE_DIM == 0 {
        smem[(UNIT_POS / PLANE_DIM) as usize] = ws;
    }
    sync_cube();
    let lane = UNIT_POS % PLANE_DIM;
    let mut v = 0.0f32;
    if lane < nwarps {
        v = smem[lane as usize];
    }
    let total_sq = plane_sum(v);
    let inv_rms = 1.0f32 / (total_sq / f32::cast_from(head_dim as u32) + eps).sqrt();

    let mut rot_buf = SharedMemory::<f32>::new(256usize);
    let rot_dim = 2usize * half_rot;
    let mut j = tid;
    while j < rot_dim {
        let normed = F::cast_from(f32::cast_from(x[base + j]) * inv_rms * weight[j]);
        rot_buf[j] = f32::cast_from(normed);
        j += step;
    }
    sync_cube();

    let mut o = tid;
    while o < head_dim {
        if o < half_rot {
            let x1 = rot_buf[o];
            let x2 = rot_buf[o + half_rot];
            out[base + o] = F::cast_from(x1 * cos_in[cs_base + o] - x2 * sin_in[cs_base + o]);
        } else if o < rot_dim {
            let k = o - half_rot;
            let x1 = rot_buf[k];
            let x2 = rot_buf[o];
            out[base + o] = F::cast_from(x2 * cos_in[cs_base + k] + x1 * sin_in[cs_base + k]);
        } else {
            out[base + o] = F::cast_from(f32::cast_from(x[base + o]) * inv_rms * weight[o]);
        }
        o += step;
    }
}

/// Fused single-token GDN decode mixer (`k_dim = v_dim = 128`, `batch = 1`, `seq = 1`):
/// fuses Q/K L2-norm + gating (`sigmoid(b)`, `exp(neg_exp_a * softplus(a + dt_bias))`) +
/// coalesced 128x128 in-place state update + Gated RMSNorm into ONE GPU dispatch.
/// Grid: `(num_v_heads, 1, 1)`, Block: `(128, 1, 1)`.
/// `cfg = [eps]`, `dims = [num_k_heads, use_sigmoid]`.
#[allow(clippy::too_many_arguments)]
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn gdn_decode_mixer_128<F: Float>(
    mixed_qkv: &Array<f32>,
    a_in: &Array<f32>,
    b_in: &Array<f32>,
    z_in: &Array<f32>,
    neg_exp_a: &Array<f32>,
    dt_bias: &Array<f32>,
    norm_w: &Array<f32>,
    state: &mut Array<f32>,
    out: &mut Array<F>,
    cfg: &Array<f32>,
    dims: &Array<u32>,
) {
    let num_k_heads = dims[0] as usize;
    let use_sigmoid = dims[1];
    let num_v_heads = dims[2] as usize;
    let eps = cfg[0];

    let gvh = CUBE_POS as usize;
    let b_idx = gvh / num_v_heads;
    let vh = gvh % num_v_heads;
    let tid = UNIT_POS as usize;
    let kh = vh % num_k_heads;
    let key_dim = num_k_heads * 128usize;
    let val_dim = num_v_heads * 128usize;
    let qkv_base = b_idx * (2usize * key_dim + val_dim);

    let q_raw = mixed_qkv[qkv_base + kh * 128usize + tid];
    let k_raw = mixed_qkv[qkv_base + key_dim + kh * 128usize + tid];
    let v_val = mixed_qkv[qkv_base + 2usize * key_dim + vh * 128usize + tid];
    let zv = z_in[b_idx * val_dim + vh * 128usize + tid];
    let st_base = gvh * 16384usize;

    let mut q_buf = SharedMemory::<f32>::new(128usize);
    let mut k_buf = SharedMemory::<f32>::new(128usize);
    // One slot per plane: 128 lanes over planes of 8 (lavapipe), 16 (Mali), 32 or 64.
    let nwarps = 128usize / (PLANE_DIM as usize);
    let mut sg_q = SharedMemory::<f32>::new(16usize);
    let mut sg_k = SharedMemory::<f32>::new(16usize);
    if tid < 16usize {
        sg_q[tid] = 0.0f32;
        sg_k[tid] = 0.0f32;
    }
    sync_cube();

    let q_sq = plane_sum(q_raw * q_raw);
    let k_sq = plane_sum(k_raw * k_raw);
    if UNIT_POS % PLANE_DIM == 0 {
        let sg = (UNIT_POS / PLANE_DIM) as usize;
        sg_q[sg] = q_sq;
        sg_k[sg] = k_sq;
    }
    sync_cube();
    let mut q_tot = 0.0f32;
    let mut k_tot = 0.0f32;
    for w in 0..nwarps {
        q_tot += sg_q[w];
        k_tot += sg_k[w];
    }
    // q_scale = 1 / sqrt(128)
    q_buf[tid] = q_raw / (q_tot + 1e-6f32).sqrt() * 0.08838835f32;
    k_buf[tid] = k_raw / (k_tot + 1e-6f32).sqrt();
    sync_cube();

    let beta = 1.0f32 / (1.0f32 + (-b_in[gvh]).exp());
    let xa = a_in[gvh] + dt_bias[vh];
    let sp = if xa > 20.0f32 {
        xa
    } else if xa > 0.0f32 {
        xa + (1.0f32 + (-xa).exp()).ln()
    } else {
        (1.0f32 + xa.exp()).ln()
    };
    let decay = (neg_exp_a[vh] * sp).exp();

    let mut kv_mem = 0.0f32;
    for j in 0usize..128usize {
        let sj = state[st_base + j * 128usize + tid] * decay;
        kv_mem += sj * k_buf[j];
    }
    let delta = (v_val - kv_mem) * beta;

    let mut y_val = 0.0f32;
    for j in 0usize..128usize {
        let off = st_base + j * 128usize + tid;
        let sj = state[off] * decay + k_buf[j] * delta;
        state[off] = sj;
        y_val += sj * q_buf[j];
    }

    if tid < 16usize {
        sg_q[tid] = 0.0f32;
    }
    sync_cube();
    let y_sq = plane_sum(y_val * y_val);
    if UNIT_POS % PLANE_DIM == 0 {
        sg_q[(UNIT_POS / PLANE_DIM) as usize] = y_sq;
    }
    sync_cube();
    let mut y_tot = 0.0f32;
    for w in 0..nwarps {
        y_tot += sg_q[w];
    }
    let inv_rms = 1.0f32 / (y_tot / 128.0f32 + eps).sqrt();

    let z_sig = 1.0f32 / (1.0f32 + (-zv).exp());
    let gate = if use_sigmoid != 0u32 {
        z_sig
    } else {
        zv * z_sig
    };
    out[gvh * 128usize + tid] = F::cast_from(y_val * inv_rms * norm_w[tid] * gate);
}

// ---------------------------------------------------------------------------
// Host launch wrappers (used by `kernel-gen` to lower + capture MSL/CUDA/HIP/SPIR-V)
// ---------------------------------------------------------------------------

pub fn mul_sigmoid_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    a: &[F],
    b: &[F],
) -> Vec<F> {
    let n = a.len();
    let ah = client.create_from_slice(F::as_bytes(a));
    let bh = client.create_from_slice(F::as_bytes(b));
    let oh = client.create_from_slice(&vec![0u8; n * std::mem::size_of::<F>()]);
    let dh = client.create_from_slice(u32::as_bytes(&[n as u32]));
    let block = 256u32;
    let grid = (n as u32).div_ceil(block);
    unsafe {
        mul_sigmoid::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(ah, n),
            ArrayArg::from_raw_parts(bh, n),
            ArrayArg::from_raw_parts(oh.clone(), n),
            ArrayArg::from_raw_parts(dh, 1),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn hyper_mean_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    xn: &[F],
    g: &[F],
    num_tokens: usize,
    n_streams: usize,
    hidden: usize,
) -> Vec<F> {
    let out_n = num_tokens * hidden;
    let xh = client.create_from_slice(F::as_bytes(xn));
    let gh = client.create_from_slice(F::as_bytes(g));
    let oh = client.create_from_slice(&vec![0u8; out_n * std::mem::size_of::<F>()]);
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_tokens as u32,
        n_streams as u32,
        hidden as u32,
    ]));
    let block = 256u32;
    let grid = (out_n as u32).div_ceil(block);
    unsafe {
        hyper_mean::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(xh, xn.len()),
            ArrayArg::from_raw_parts(gh, g.len()),
            ArrayArg::from_raw_parts(oh.clone(), out_n),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn hyper_combine_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[F],
    y: &[F],
    inj: &[F],
    num_tokens: usize,
    n_streams: usize,
    hidden: usize,
) -> Vec<F> {
    let total = num_tokens * n_streams * hidden;
    let xh = client.create_from_slice(F::as_bytes(x));
    let yh = client.create_from_slice(F::as_bytes(y));
    let ih = client.create_from_slice(F::as_bytes(inj));
    let oh = client.create_from_slice(&vec![0u8; total * std::mem::size_of::<F>()]);
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_tokens as u32,
        n_streams as u32,
        hidden as u32,
    ]));
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    unsafe {
        hyper_combine::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(xh, total),
            ArrayArg::from_raw_parts(yh, y.len()),
            ArrayArg::from_raw_parts(ih, inj.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn hyper_silu_div_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    r: &[F],
    inv_n: f32,
) -> Vec<F> {
    let n = r.len();
    let rh = client.create_from_slice(F::as_bytes(r));
    let oh = client.create_from_slice(&vec![0u8; n * std::mem::size_of::<F>()]);
    let ch = client.create_from_slice(f32::as_bytes(&[inv_n]));
    let dh = client.create_from_slice(u32::as_bytes(&[n as u32]));
    let block = 256u32;
    let grid = (n as u32).div_ceil(block);
    unsafe {
        hyper_silu_div::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(rh, n),
            ArrayArg::from_raw_parts(oh.clone(), n),
            ArrayArg::from_raw_parts(ch, 1),
            ArrayArg::from_raw_parts(dh, 1),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn hyper_rms_norm_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[F],
    weight: &[f32],
    num_tokens: usize,
    n_streams: usize,
    hidden: usize,
    eps: f32,
) -> Vec<F> {
    let rows = num_tokens * n_streams;
    let total = rows * hidden;
    let xh = client.create_from_slice(F::as_bytes(x));
    let wh = client.create_from_slice(f32::as_bytes(weight));
    let oh = client.create_from_slice(&vec![0u8; total * std::mem::size_of::<F>()]);
    let ch = client.create_from_slice(f32::as_bytes(&[eps]));
    let dh = client.create_from_slice(u32::as_bytes(&[n_streams as u32, hidden as u32]));
    unsafe {
        hyper_rms_norm::launch_unchecked::<F, R>(
            client,
            Grid::Static(rows as u32, 1, 1),
            Block::new_1d(256),
            ArrayArg::from_raw_parts(xh, total),
            ArrayArg::from_raw_parts(wh, weight.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(ch, 1),
            ArrayArg::from_raw_parts(dh, 2),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn moe_route_run<R: Runtime>(
    client: &ComputeClient<R>,
    logits: &[f32],
    num_tokens: usize,
    num_experts: usize,
    topk: usize,
    norm_topk: bool,
) -> (Vec<u32>, Vec<f32>) {
    let lh = client.create_from_slice(f32::as_bytes(logits));
    let ih = client.create_from_slice(&vec![0u8; num_tokens * topk * 4]);
    let sh = client.create_from_slice(&vec![0u8; num_tokens * topk * 4]);
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_experts as u32,
        topk as u32,
        u32::from(norm_topk),
    ]));
    let plane = client.properties().hardware.plane_size_max.clamp(32, 64);
    unsafe {
        moe_route_f32_dsl::launch_unchecked::<R>(
            client,
            Grid::Static(num_tokens as u32, 1, 1),
            Block::new_1d(plane),
            ArrayArg::from_raw_parts(lh, logits.len()),
            ArrayArg::from_raw_parts(ih.clone(), num_tokens * topk),
            ArrayArg::from_raw_parts(sh.clone(), num_tokens * topk),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    let idx = u32::from_bytes(&client.read_one_unchecked(ih)).to_vec();
    let sc = f32::from_bytes(&client.read_one_unchecked(sh)).to_vec();
    (idx, sc)
}

#[allow(clippy::too_many_arguments)]
pub fn qk_norm_partial_rope_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[F],
    weight: &[f32],
    cos_in: &[f32],
    sin_in: &[f32],
    batch: usize,
    n_heads: usize,
    seq_len: usize,
    head_dim: usize,
    half_rot: usize,
    eps: f32,
) -> Vec<F> {
    let rows = batch * n_heads * seq_len;
    let total = rows * head_dim;
    let xh = client.create_from_slice(F::as_bytes(x));
    let wh = client.create_from_slice(f32::as_bytes(weight));
    let cosh = client.create_from_slice(f32::as_bytes(cos_in));
    let sinh = client.create_from_slice(f32::as_bytes(sin_in));
    let oh = client.create_from_slice(&vec![0u8; total * std::mem::size_of::<F>()]);
    let ch = client.create_from_slice(f32::as_bytes(&[eps]));
    let dh = client.create_from_slice(u32::as_bytes(&[
        n_heads as u32,
        seq_len as u32,
        head_dim as u32,
        half_rot as u32,
    ]));
    unsafe {
        qk_norm_partial_rope::launch_unchecked::<F, R>(
            client,
            Grid::Static(rows as u32, 1, 1),
            Block::new_1d(256),
            ArrayArg::from_raw_parts(xh, total),
            ArrayArg::from_raw_parts(wh, head_dim),
            ArrayArg::from_raw_parts(cosh, cos_in.len()),
            ArrayArg::from_raw_parts(sinh, sin_in.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(ch, 1),
            ArrayArg::from_raw_parts(dh, 4),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_mixer_128_run<Out: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    mixed_qkv: &[f32],
    a_in: &[f32],
    b_in: &[f32],
    z_in: &[f32],
    neg_exp_a: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    state: &[f32],
    num_k_heads: usize,
    num_v_heads: usize,
    eps: f32,
    use_sigmoid: bool,
) -> Vec<Out> {
    let qkvh = client.create_from_slice(f32::as_bytes(mixed_qkv));
    let ah = client.create_from_slice(f32::as_bytes(a_in));
    let bh = client.create_from_slice(f32::as_bytes(b_in));
    let zh = client.create_from_slice(f32::as_bytes(z_in));
    let neh = client.create_from_slice(f32::as_bytes(neg_exp_a));
    let dth = client.create_from_slice(f32::as_bytes(dt_bias));
    let nwh = client.create_from_slice(f32::as_bytes(norm_w));
    let sth = client.create_from_slice(f32::as_bytes(state));
    let batch_size = (state.len() / (num_v_heads * 16384)).max(1);
    let total_v_heads = batch_size * num_v_heads;
    let out_n = total_v_heads * 128;
    let oh = client.create_from_slice(&vec![0u8; out_n * std::mem::size_of::<Out>()]);
    let ch = client.create_from_slice(f32::as_bytes(&[eps]));
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_k_heads as u32,
        u32::from(use_sigmoid),
        num_v_heads as u32,
    ]));
    unsafe {
        gdn_decode_mixer_128::launch_unchecked::<Out, R>(
            client,
            Grid::Static(total_v_heads as u32, 1, 1),
            Block::new_1d(128),
            ArrayArg::from_raw_parts(qkvh, mixed_qkv.len()),
            ArrayArg::from_raw_parts(ah, a_in.len()),
            ArrayArg::from_raw_parts(bh, b_in.len()),
            ArrayArg::from_raw_parts(zh, z_in.len()),
            ArrayArg::from_raw_parts(neh, neg_exp_a.len()),
            ArrayArg::from_raw_parts(dth, dt_bias.len()),
            ArrayArg::from_raw_parts(nwh, norm_w.len()),
            ArrayArg::from_raw_parts(sth, state.len()),
            ArrayArg::from_raw_parts(oh.clone(), out_n),
            ArrayArg::from_raw_parts(ch, 1),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    Out::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

// ===========================================================================
// P0 Qwen4 / Zen7 Fused Hyper-Connections & Canonical GPU-Binned Sparse MoE
// ===========================================================================

/// Fused Hyper-Connections merged `down_inject` split + activation in ONE dispatch:
/// Given `di: [num_tokens, rank + n_streams]` (`F`):
/// - `r_act[t, r] = silu(di[t, r] / n_streams)` (`r in 0..rank`),
/// - `inj_gate[t, s] = 2 * sigmoid(di[t, rank + s] / n_streams)` (`s in 0..n_streams`).
/// Eliminates two `.narrow().contiguous()` copies + separate SiLU/sigmoid passes.
/// `dims = [num_tokens, rank, n_streams]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn hyper_split_silu_inj<F: Float>(
    di: &Array<F>,
    r_act: &mut Array<F>,
    inj_gate: &mut Array<F>,
    dims: &Array<u32>,
) {
    let num_tokens = dims[0] as usize;
    let rank = dims[1] as usize;
    let n_streams = dims[2] as usize;
    let width = rank + n_streams;
    let total = num_tokens * width;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let t = idx / width;
        let c = idx % width;
        let inv_n = 1.0f32 / f32::cast_from(n_streams as u32);
        let v = f32::cast_from(di[idx]) * inv_n;
        let sig = 1.0f32 / (1.0f32 + (-v).exp());
        if c < rank {
            r_act[t * rank + c] = F::cast_from(v * sig);
        } else {
            let s = c - rank;
            inj_gate[t * n_streams + s] = F::cast_from(2.0f32 * sig);
        }
    }
}

/// Fused Hyper-Connections pre-gated residual combine:
/// `out[t, s, h] = x[t, s, h] + gate[t, s] * y[t, h]` in F32, rounded once to `F`.
/// Paired with [`hyper_split_silu_inj`]. `dims = [num_tokens, n_streams, hidden]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn hyper_combine_gated<F: Float>(
    x: &Array<F>,
    y: &Array<F>,
    gate: &Array<F>,
    out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let num_tokens = dims[0] as usize;
    let n_streams = dims[1] as usize;
    let hidden = dims[2] as usize;
    let total = num_tokens * n_streams * hidden;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let h = idx % hidden;
        let ts = idx / hidden;
        let t = ts / n_streams;
        let gv = f32::cast_from(gate[ts]);
        let yv = f32::cast_from(y[t * hidden + h]);
        out[idx] = F::cast_from(gv * yv + f32::cast_from(x[idx]));
    }
}

/// Canonical DSL Pass 1 of O(t * topk) GPU CSR MoE expert binning (`n_experts <= 512`):
/// counts routed expert IDs in shared-memory atomics (100% `sync_cube()`-coherent across Metal,
/// CUDA, ROCm, and Vulkan) and writes `(counts_out, offsets, cursor)` for [`moe_bin_scatter`].
/// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`. `dims = [total_slots, n_experts]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn moe_bin_count_prefix(
    ids: &Array<u32>,
    counts_out: &mut Array<u32>,
    offsets: &mut Array<u32>,
    cursor: &mut Array<u32>,
    dims: &Array<u32>,
) {
    let total = dims[0] as usize;
    let n_experts = dims[1] as usize;
    let tid = UNIT_POS as usize;
    let step = CUBE_DIM as usize;

    let smem = SharedMemory::<Atomic<u32>>::new(512usize);
    let mut e = tid;
    while e < n_experts {
        smem[e].store(0u32);
        e += step;
    }
    sync_cube();

    let mut idx = tid;
    while idx < total {
        let id = ids[idx] as usize;
        if id < n_experts {
            smem[id].fetch_add(1u32);
        }
        idx += step;
    }
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for ex in 0..n_experts {
            let c = smem[ex].load();
            counts_out[ex] = c;
            offsets[ex] = acc;
            cursor[ex] = acc;
            acc += c;
        }
        offsets[n_experts] = acc;
    }
}

/// Canonical DSL Pass 2 of O(t * topk) GPU CSR MoE expert binning:
/// scatters each `(slot = idx % topk, token = idx / topk)` pair into `rowids[2*pos..2*pos+2]`
/// (interleaved `uint2(slot, token)` ABI-compatible with Metal `kernel_mul_mm_id` and grouped
/// CUDA/ROCm/Vulkan MoE GEMMs). `dims = [total_slots, topk, n_experts]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn moe_bin_scatter(
    ids: &Array<u32>,
    cursor: &mut Array<Atomic<u32>>,
    rowids: &mut Array<u32>,
    dims: &Array<u32>,
) {
    let total = dims[0] as usize;
    let topk = dims[1] as usize;
    let n_experts = dims[2] as usize;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let id = ids[idx] as usize;
        if id < n_experts {
            let pos = cursor[id].fetch_add(1u32) as usize;
            let token = (idx / topk) as u32;
            let slot = (idx % topk) as u32;
            rowids[2usize * pos] = slot;
            rowids[2usize * pos + 1usize] = token;
        }
    }
}

/// Fused MoE SwiGLU over merged `[rows, 2 * inter]` gate-up output:
/// `out[r, i] = silu(gate_up[r, i]) * gate_up[r, inter + i]` in F32, rounded once to `F`.
/// Eliminates two `.narrow().contiguous()` copies + separate `silu` and `mul` kernels.
/// `dims = [rows, inter]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn moe_swiglu_merged<F: Float>(gate_up: &Array<F>, out: &mut Array<F>, dims: &Array<u32>) {
    let rows = dims[0] as usize;
    let inter = dims[1] as usize;
    let total = rows * inter;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let r = idx / inter;
        let i = idx % inter;
        let base = r * (2usize * inter);
        let gv = f32::cast_from(gate_up[base + i]);
        let uv = f32::cast_from(gate_up[base + inter + i]);
        let sig = 1.0f32 / (1.0f32 + (-gv).exp());
        out[idx] = F::cast_from(gv * sig * uv);
    }
}

/// Fused sparse MoE weighted top-k combine + optional shared-expert residual:
/// `out[t, h] = (has_shared ? shared[t, h] : 0) + sum_{k=0..topk} scores[t, k] * experts[(t * topk + k) * hidden + h]`
/// accumulated in F32 and rounded once to `F`. Eliminates `[T, topk, H]` broadcast-mul + sum +
/// shared-add intermediate tensors. `dims = [num_tokens, topk, hidden, has_shared]`.
#[kernel(targets(cuda, metal, vulkan, webgpu, rocm), unchecked)]
pub fn moe_weighted_combine<F: Float>(
    experts: &Array<F>,
    scores: &Array<f32>,
    shared: &Array<F>,
    out: &mut Array<F>,
    dims: &Array<u32>,
) {
    let num_tokens = dims[0] as usize;
    let topk = dims[1] as usize;
    let hidden = dims[2] as usize;
    let has_shared = dims[3];
    let total = num_tokens * hidden;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let t = idx / hidden;
        let h = idx % hidden;
        let mut acc = 0.0f32;
        if has_shared != 0u32 {
            acc = f32::cast_from(shared[idx]);
        }
        let s_base = t * topk;
        let e_base = t * topk * hidden + h;
        for k in 0..topk {
            acc += scores[s_base + k] * f32::cast_from(experts[e_base + k * hidden]);
        }
        out[idx] = F::cast_from(acc);
    }
}

pub fn hyper_split_silu_inj_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    di: &[F],
    num_tokens: usize,
    rank: usize,
    n_streams: usize,
) -> (Vec<F>, Vec<F>) {
    let r_n = num_tokens * rank;
    let g_n = num_tokens * n_streams;
    let total = num_tokens * (rank + n_streams);
    let dih = client.create_from_slice(F::as_bytes(di));
    let rh = client.create_from_slice(&vec![0u8; r_n * std::mem::size_of::<F>()]);
    let gh = client.create_from_slice(&vec![0u8; g_n * std::mem::size_of::<F>()]);
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_tokens as u32,
        rank as u32,
        n_streams as u32,
    ]));
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    unsafe {
        hyper_split_silu_inj::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(dih, total),
            ArrayArg::from_raw_parts(rh.clone(), r_n),
            ArrayArg::from_raw_parts(gh.clone(), g_n),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    (
        F::from_bytes(&client.read_one_unchecked(rh)).to_vec(),
        F::from_bytes(&client.read_one_unchecked(gh)).to_vec(),
    )
}

pub fn hyper_combine_gated_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    x: &[F],
    y: &[F],
    gate: &[F],
    num_tokens: usize,
    n_streams: usize,
    hidden: usize,
) -> Vec<F> {
    let total = num_tokens * n_streams * hidden;
    let xh = client.create_from_slice(F::as_bytes(x));
    let yh = client.create_from_slice(F::as_bytes(y));
    let gh = client.create_from_slice(F::as_bytes(gate));
    let oh = client.create_from_slice(&vec![0u8; total * std::mem::size_of::<F>()]);
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_tokens as u32,
        n_streams as u32,
        hidden as u32,
    ]));
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    unsafe {
        hyper_combine_gated::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(xh, total),
            ArrayArg::from_raw_parts(yh, y.len()),
            ArrayArg::from_raw_parts(gh, gate.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

pub fn moe_bin_count_prefix_run<R: Runtime>(
    client: &ComputeClient<R>,
    ids: &[u32],
    n_experts: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let total = ids.len();
    let ih = client.create_from_slice(u32::as_bytes(ids));
    let ch = client.create_from_slice(&vec![0u8; n_experts * 4]);
    let oh = client.create_from_slice(&vec![0u8; (n_experts + 1) * 4]);
    let curh = client.create_from_slice(&vec![0u8; n_experts * 4]);
    let dh = client.create_from_slice(u32::as_bytes(&[total as u32, n_experts as u32]));
    unsafe {
        moe_bin_count_prefix::launch_unchecked::<R>(
            client,
            Grid::Static(1, 1, 1),
            Block::new_1d(256),
            ArrayArg::from_raw_parts(ih, total),
            ArrayArg::from_raw_parts(ch.clone(), n_experts),
            ArrayArg::from_raw_parts(oh.clone(), n_experts + 1),
            ArrayArg::from_raw_parts(curh.clone(), n_experts),
            ArrayArg::from_raw_parts(dh, 2),
        );
    }
    (
        u32::from_bytes(&client.read_one_unchecked(ch)).to_vec(),
        u32::from_bytes(&client.read_one_unchecked(oh)).to_vec(),
        u32::from_bytes(&client.read_one_unchecked(curh)).to_vec(),
    )
}

pub fn moe_bin_scatter_run<R: Runtime>(
    client: &ComputeClient<R>,
    ids: &[u32],
    cursor_init: &[u32],
    topk: usize,
    n_experts: usize,
) -> Vec<u32> {
    let total = ids.len();
    let ih = client.create_from_slice(u32::as_bytes(ids));
    let curh = client.create_from_slice(u32::as_bytes(cursor_init));
    let rh = client.create_from_slice(&vec![0u8; (total * 2).max(2) * 4]);
    let dh = client.create_from_slice(u32::as_bytes(&[
        total as u32,
        topk as u32,
        n_experts as u32,
    ]));
    let block = 256u32;
    let grid = (total as u32).max(1).div_ceil(block);
    unsafe {
        moe_bin_scatter::launch_unchecked::<R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(ih, total),
            ArrayArg::from_raw_parts(curh, n_experts),
            ArrayArg::from_raw_parts(rh.clone(), (total * 2).max(2)),
            ArrayArg::from_raw_parts(dh, 3),
        );
    }
    u32::from_bytes(&client.read_one_unchecked(rh)).to_vec()
}

pub fn moe_swiglu_merged_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    gate_up: &[F],
    rows: usize,
    inter: usize,
) -> Vec<F> {
    let total = rows * inter;
    let guh = client.create_from_slice(F::as_bytes(gate_up));
    let oh = client.create_from_slice(&vec![0u8; total * std::mem::size_of::<F>()]);
    let dh = client.create_from_slice(u32::as_bytes(&[rows as u32, inter as u32]));
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    unsafe {
        moe_swiglu_merged::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(guh, gate_up.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(dh, 2),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}

#[allow(clippy::too_many_arguments)]
pub fn moe_weighted_combine_run<F: Float + CubeElement, R: Runtime>(
    client: &ComputeClient<R>,
    experts: &[F],
    scores: &[f32],
    shared: &[F],
    num_tokens: usize,
    topk: usize,
    hidden: usize,
    has_shared: bool,
) -> Vec<F> {
    let total = num_tokens * hidden;
    let eh = client.create_from_slice(F::as_bytes(experts));
    let sh = client.create_from_slice(f32::as_bytes(scores));
    let shh = client.create_from_slice(F::as_bytes(shared));
    let oh = client.create_from_slice(&vec![0u8; total * std::mem::size_of::<F>()]);
    let dh = client.create_from_slice(u32::as_bytes(&[
        num_tokens as u32,
        topk as u32,
        hidden as u32,
        u32::from(has_shared),
    ]));
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    unsafe {
        moe_weighted_combine::launch_unchecked::<F, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(eh, experts.len()),
            ArrayArg::from_raw_parts(sh, scores.len()),
            ArrayArg::from_raw_parts(shh, shared.len()),
            ArrayArg::from_raw_parts(oh.clone(), total),
            ArrayArg::from_raw_parts(dh, 4),
        );
    }
    F::from_bytes(&client.read_one_unchecked(oh)).to_vec()
}
