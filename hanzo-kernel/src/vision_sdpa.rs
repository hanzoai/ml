//! Variable-resolution packed `cu_seqlens` Vision SDPA DSL kernels.

use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};

/// Portable 1-thread-per-(token, head) packed `cu_seqlens` Vision SDPA (CPU + GPU).
///
/// Layouts: `q: [total_tokens, n_heads, d]`, `k`/`v: [total_tokens, n_kv_heads, d]`,
/// `cu_seqlens: [num_seqs + 1]`. `meta = [total_tokens, n_heads, n_kv_heads, d, num_seqs, causal]`.
/// `max_d` is comptime (e.g. `128`), so one compiled kernel handles `d = 64, 72, 80, 96, 128`.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_varlen_sdpa<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    cu_seqlens: &Array<u32>,
    out: &mut Array<F>,
    scale: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_d: usize,
) {
    let total_tokens = meta[0] as usize;
    let n_heads = meta[1] as usize;
    let n_kv_heads = meta[2] as usize;
    let d = meta[3] as usize;
    let num_seqs = meta[4] as usize;
    let causal = meta[5];
    let row = ABSOLUTE_POS;
    if row < total_tokens * n_heads {
        let tok = row / n_heads;
        let h = row - tok * n_heads;
        let kv_h = h / (n_heads / n_kv_heads);
        let sc = scale[0];

        let mut lo = 0usize;
        let mut hi = num_seqs;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if cu_seqlens[mid] as usize <= tok {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let seg_start = cu_seqlens[lo] as usize;
        let mut seg_end = cu_seqlens[lo + 1] as usize;
        if causal == 1 && tok + 1 < seg_end {
            seg_end = tok + 1;
        }

        let qbase = row * d;
        let mut acc = Array::<f32>::new(max_d);
        for dd in 0..d {
            acc[dd] = f32::new(0.0f32);
        }
        let mut m = f32::new(-3.4e38f32);
        let mut l = f32::new(0.0f32);

        for kk in seg_start..seg_end {
            let kbase = (kk * n_kv_heads + kv_h) * d;
            let mut score = f32::new(0.0f32);
            for dd in 0..d {
                score += f32::cast_from(q[qbase + dd]) * f32::cast_from(k[kbase + dd]);
            }
            score *= sc;
            let mut new_m = m;
            if score > new_m {
                new_m = score;
            }
            let corr = (m - new_m).exp();
            let p = (score - new_m).exp();
            l = l * corr + p;
            for dd in 0..d {
                let av = acc[dd];
                acc[dd] = av * corr + p * f32::cast_from(v[kbase + dd]);
            }
            m = new_m;
        }

        let mut inv = f32::new(0.0f32);
        if l > f32::new(0.0f32) {
            inv = f32::new(1.0f32) / l;
        }
        for dd in 0..d {
            out[qbase + dd] = F::cast_from(acc[dd] * inv);
        }
    }
}

/// Cooperative workgroup-per-(token, head) packed `cu_seqlens` Vision Flash SDPA (GPUs).
///
/// Threads stripe across `[seg_start, seg_end)` in parallel, maintaining per-thread online-softmax
/// state `(m, l, acc[..d])` in `f32`, then combine with bank-conflict-free `sacc[nt * 33]` shared
/// memory (`140 * nt` bytes: `8,960 B` at `nt = 64`, `17,920 B` at `nt = 128`).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_varlen_sdpa_blk<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    cu_seqlens: &Array<u32>,
    out: &mut Array<F>,
    scale: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_d: usize,
    #[comptime] nt: usize,
) {
    let row = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let n_heads = meta[1] as usize;
    let n_kv_heads = meta[2] as usize;
    let d = meta[3] as usize;
    let num_seqs = meta[4] as usize;
    let causal = meta[5];
    let sc = scale[0];

    let tok = row / n_heads;
    let h = row - tok * n_heads;
    let kv_h = h / (n_heads / n_kv_heads);

    let mut lo = 0usize;
    let mut hi = num_seqs;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if cu_seqlens[mid] as usize <= tok {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let seg_start = cu_seqlens[lo] as usize;
    let mut seg_end = cu_seqlens[lo + 1] as usize;
    if causal == 1 && tok + 1 < seg_end {
        seg_end = tok + 1;
    }

    let qbase = row * d;
    let mut acc = Array::<f32>::new(max_d);
    for dd in 0..d {
        acc[dd] = f32::new(0.0f32);
    }
    let mut m = f32::new(-3.4e38f32);
    let mut l = f32::new(0.0f32);

    let mut kk = seg_start + t;
    while kk < seg_end {
        let kbase = (kk * n_kv_heads + kv_h) * d;
        let mut score = f32::new(0.0f32);
        for dd in 0..d {
            score += f32::cast_from(q[qbase + dd]) * f32::cast_from(k[kbase + dd]);
        }
        score *= sc;
        let mut new_m = m;
        if score > new_m {
            new_m = score;
        }
        let corr = (m - new_m).exp();
        let p = (score - new_m).exp();
        l = l * corr + p;
        for dd in 0..d {
            let av = acc[dd];
            acc[dd] = av * corr + p * f32::cast_from(v[kbase + dd]);
        }
        m = new_m;
        kk += nt;
    }

    let mut rm = SharedMemory::<f32>::new(nt);
    let mut rl = SharedMemory::<f32>::new(nt);
    rm[t] = m;
    rl[t] = l;
    sync_cube();
    let mut stride = CUBE_DIM / 2;
    while stride > 0 {
        if UNIT_POS < stride {
            let mo = rm[(UNIT_POS + stride) as usize];
            let lo_w = rl[(UNIT_POS + stride) as usize];
            let mc = rm[t];
            let lc = rl[t];
            let mut gm = mc;
            if mo > gm {
                gm = mo;
            }
            let ca = (mc - gm).exp();
            let cb = (mo - gm).exp();
            rm[t] = gm;
            rl[t] = lc * ca + lo_w * cb;
        }
        sync_cube();
        stride /= 2;
    }

    let gm = rm[0];
    let ltot = rl[0];
    let mut w = f32::new(0.0f32);
    if l > f32::new(0.0f32) && ltot > f32::new(0.0f32) {
        w = (m - gm).exp() / ltot;
    }

    let mut sacc = SharedMemory::<f32>::new(nt * 33);
    for ch in 0..(d + 31) / 32 {
        let base = ch * 32;
        for j in 0..32usize {
            if base + j < d {
                sacc[t * 33 + j] = acc[base + j] * w;
            }
        }
        sync_cube();
        if t < 32usize && base + t < d {
            let mut sum = f32::new(0.0f32);
            for tt in 0..nt {
                sum += sacc[tt * 33 + t];
            }
            out[qbase + base + t] = F::cast_from(sum);
        }
        sync_cube();
    }
}

/// Launch descriptor for [`vision_varlen_sdpa_blk`].
pub fn vision_varlen_sdpa_blk_spec(nt: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_varlen_sdpa_blk",
        nt as u32,
        crate::target::sdpa_blk_shared_bytes(nt),
    )
}

/// Validate [`vision_varlen_sdpa_blk`] against `profile` (`<= 32 KiB` on Metal/Vulkan/DX12/Console).
pub fn vision_varlen_sdpa_blk_validate(
    profile: &TargetProfile,
    nt: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_varlen_sdpa_blk_spec(nt))
}

/// Target-validated host launch for packed `cu_seqlens` Vision SDPA (`max_d = 128`).
#[allow(clippy::too_many_arguments)]
pub fn try_vision_varlen_sdpa_run<R: Runtime>(
    client: &ComputeClient<R>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu_seqlens: &[u32],
    total_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    d: usize,
    scale: f32,
    causal: bool,
) -> Result<Vec<f32>, LaunchValidationError> {
    assert!(d <= 128, "vision_varlen_sdpa_run: head_dim {d} > 128");
    let profile = TargetProfile::from_runtime(client);
    let num_seqs = cu_seqlens.len().saturating_sub(1);
    let meta = [
        total_tokens as u32,
        n_heads as u32,
        n_kv_heads as u32,
        d as u32,
        num_seqs as u32,
        causal as u32,
    ];
    let qh = client.create_from_slice(f32::as_bytes(q));
    let kh = client.create_from_slice(f32::as_bytes(k));
    let vh = client.create_from_slice(f32::as_bytes(v));
    let ch = client.create_from_slice(u32::as_bytes(cu_seqlens));
    let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; total_tokens * n_heads * d]));
    let sh = client.create_from_slice(f32::as_bytes(&[scale]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_varlen_sdpa", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (total_tokens * n_heads) as u32;
        unsafe {
            vision_varlen_sdpa::launch_unchecked::<f32, R>(
                client,
                Grid::Static(rows.div_ceil(block).max(1), 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(qh.clone(), q.len()),
                ArrayArg::from_raw_parts(kh.clone(), k.len()),
                ArrayArg::from_raw_parts(vh.clone(), v.len()),
                ArrayArg::from_raw_parts(ch.clone(), cu_seqlens.len()),
                ArrayArg::from_raw_parts(oh.clone(), total_tokens * n_heads * d),
                ArrayArg::from_raw_parts(sh.clone(), 1),
                ArrayArg::from_raw_parts(mh.clone(), meta.len()),
                128,
            );
        }
    } else {
        let nt = profile.recommended_sdpa_blk_nt(128);
        vision_varlen_sdpa_blk_validate(&profile, nt)?;
        unsafe {
            vision_varlen_sdpa_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static((total_tokens * n_heads) as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(qh.clone(), q.len()),
                ArrayArg::from_raw_parts(kh.clone(), k.len()),
                ArrayArg::from_raw_parts(vh.clone(), v.len()),
                ArrayArg::from_raw_parts(ch.clone(), cu_seqlens.len()),
                ArrayArg::from_raw_parts(oh.clone(), total_tokens * n_heads * d),
                ArrayArg::from_raw_parts(sh.clone(), 1),
                ArrayArg::from_raw_parts(mh.clone(), meta.len()),
                128,
                nt,
            );
        }
    }
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Exact two-pass CPU reference oracle for packed `cu_seqlens` Vision SDPA.
#[allow(clippy::too_many_arguments)]
pub fn vision_varlen_sdpa_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu_seqlens: &[u32],
    total_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    d: usize,
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let groups = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; total_tokens * n_heads * d];
    for w in cu_seqlens.windows(2) {
        let seg_start = w[0] as usize;
        let seg_end = w[1] as usize;
        if seg_end <= seg_start {
            continue;
        }
        for tok in seg_start..seg_end {
            let k_end = if causal { tok + 1 } else { seg_end };
            let klen = k_end - seg_start;
            for h in 0..n_heads {
                let kv_h = h / groups;
                let qbase = (tok * n_heads + h) * d;
                let mut scores = vec![0.0f32; klen];
                let mut max_s = f32::NEG_INFINITY;
                for (idx, kk) in (seg_start..k_end).enumerate() {
                    let kbase = (kk * n_kv_heads + kv_h) * d;
                    let mut s = 0.0f32;
                    for dd in 0..d {
                        s += q[qbase + dd] * k[kbase + dd];
                    }
                    s *= scale;
                    scores[idx] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for dd in 0..d {
                    let mut acc = 0.0f32;
                    for (idx, kk) in (seg_start..k_end).enumerate() {
                        let vbase = (kk * n_kv_heads + kv_h) * d;
                        acc += scores[idx] * inv * v[vbase + dd];
                    }
                    out[qbase + dd] = acc;
                }
            }
        }
    }
    out
}
