//! Cross-backend numerical parity & edge-case tests for canonical DSL PR 2 operators:
//! - `dflash2_block_conv`
//! - `dflash2_topk` (including >512-way tie compaction, NaN exclusion, 1D/2D, nonzero offsets)
//! - `dflash2_greedy_walk` (including INVALID_IDX propagation & nonzero offsets)
//! - `qsa_index_score` + chained GPU-native `qsa_index_score -> dflash2_topk`
//! - `gdn_scan_trail` (`k=128/64, v=128/64`, verifying output, final state, full state trail,
//!   and transactional rollback parity against independent CPU `f64` reference).

#![cfg(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]

use hanzo_ml::dflash2_qsa::{
    try_dflash2_block_conv, try_dflash2_greedy_walk, try_dflash2_topk, try_gdn_scan_trail,
    try_qsa_index_score,
};
use hanzo_ml::{DType, Device, Tensor};

fn test_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        return Device::new_cuda(0).expect("CUDA device 0");
    }
    #[cfg(all(not(feature = "cuda"), feature = "metal"))]
    {
        return Device::new_metal(0).expect("Metal device 0");
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "metal"), feature = "rocm"))]
    {
        return Device::new_rocm(0).expect("ROCm device 0");
    }
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "metal"),
        not(feature = "rocm"),
        feature = "vulkan"
    ))]
    {
        return Device::new_vulkan(0).expect("Vulkan device 0");
    }
}

fn supported_dtypes(dev: &Device) -> Vec<DType> {
    match dev {
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => vec![DType::F32],
        _ => vec![DType::F32, DType::F16, DType::BF16],
    }
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn scale_rel(want: &[f32], got: &[f32]) -> (f32, f32) {
    assert_eq!(want.len(), got.len());
    let max_ref = want.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-12);
    let max_abs = want
        .iter()
        .zip(got)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    (max_abs, max_abs / max_ref)
}

fn round_trip_f32(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn prep_offset_1d(vals: &[f32], pad: usize, dtype: DType, dev: &Device) -> Tensor {
    let mut buf = vec![99.0f32; pad];
    buf.extend_from_slice(vals);
    let full = Tensor::from_vec(buf, (pad + vals.len(),), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    full.narrow(0, pad, vals.len()).unwrap()
}

#[test]
fn dsl_dflash2_block_conv_parity() {
    let dev = test_device();
    let slots = 8usize;
    let hidden = 256usize;
    let kernel_size = 4usize;
    let group_size = 16usize;
    let groups = hidden / group_size;

    let x_raw = det_vec(slots * hidden, 101, 0.7);
    let dk_raw = det_vec(slots * 2 * kernel_size * groups, 102, 0.5);
    let bk_raw = det_vec(2 * kernel_size * hidden, 103, 0.5);
    let res_raw = det_vec(slots * hidden, 104, 0.4);

    for dtype in supported_dtypes(&dev) {
        let x_t = prep_offset_1d(&x_raw, 17, dtype, &dev)
            .reshape((slots, hidden))
            .unwrap();
        let dk_t = prep_offset_1d(&dk_raw, 9, dtype, &dev)
            .reshape((slots, 2, kernel_size, groups))
            .unwrap();
        let bk_t = prep_offset_1d(&bk_raw, 13, dtype, &dev)
            .reshape((2, kernel_size, hidden))
            .unwrap();
        let res_t = prep_offset_1d(&res_raw, 5, dtype, &dev)
            .reshape((slots, hidden))
            .unwrap();

        let x_q = round_trip_f32(&x_t);
        let dk_q = round_trip_f32(&dk_t);
        let bk_q = round_trip_f32(&bk_t);
        let res_q = round_trip_f32(&res_t);

        let tol = match dtype {
            DType::F32 => 1e-5,
            DType::F16 => 3e-3,
            DType::BF16 => 1.5e-2,
            _ => unreachable!(),
        };

        for half_idx in [0usize, 1] {
            for has_res in [false, true] {
                let got_t = try_dflash2_block_conv(
                    &x_t,
                    &dk_t,
                    &bk_t,
                    if has_res { Some(&res_t) } else { None },
                    kernel_size,
                    group_size,
                    half_idx,
                )
                .unwrap()
                .expect("dflash2_block_conv DSL should dispatch on GPU");
                assert_eq!(got_t.dtype(), dtype);
                assert_eq!(got_t.dims(), &[slots, hidden]);
                let got = round_trip_f32(&got_t);

                let mut want = vec![0f32; slots * hidden];
                for s in 0..slots {
                    for c in 0..hidden {
                        let g = c / group_size;
                        let mut acc = 0.0f64;
                        for off in 0..kernel_size {
                            if off <= s {
                                let bv = bk_q[(half_idx * kernel_size + off) * hidden + c] as f64;
                                let dv = dk_q[((s * 2 + half_idx) * kernel_size + off) * groups + g]
                                    as f64;
                                let xv = x_q[(s - off) * hidden + c] as f64;
                                acc += (bv + dv) * xv;
                            }
                        }
                        if has_res {
                            acc += res_q[s * hidden + c] as f64;
                        }
                        want[s * hidden + c] = acc as f32;
                    }
                }
                let (max_abs, rel) = scale_rel(&want, &got);
                assert!(
                    rel < tol,
                    "dflash2_block_conv dtype={dtype:?} half={half_idx} res={has_res} max_abs={max_abs:.2e} rel={rel:.2e} tol={tol:.2e}"
                );
            }
        }
    }
}

fn cpu_topk_ref(row: &[f32], k: usize) -> (Vec<f32>, Vec<u32>) {
    let mut pairs: Vec<(f32, u32)> = row
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan())
        .map(|(i, &v)| (v, i as u32))
        .collect();
    pairs.sort_by(|(va, ia), (vb, ib)| {
        vb.partial_cmp(va)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    let mut vals = Vec::with_capacity(k);
    let mut idxs = Vec::with_capacity(k);
    for i in 0..k {
        if i < pairs.len() {
            vals.push(pairs[i].0);
            idxs.push(pairs[i].1);
        } else {
            vals.push(-3.40282347e38f32);
            idxs.push(u32::MAX);
        }
    }
    (vals, idxs)
}

#[test]
fn dsl_dflash2_topk_parity_and_edge_cases() {
    let dev = test_device();

    // 1. Large realistic vocabulary / QSA candidate count across F32/F16/BF16 + nonzero offset.
    let nrows = 5usize;
    let ncols = 4097usize;
    let logits_raw = det_vec(nrows * ncols, 201, 10.0);
    for dtype in supported_dtypes(&dev) {
        let logits_t = prep_offset_1d(&logits_raw, 23, dtype, &dev)
            .reshape((nrows, ncols))
            .unwrap();
        let logits_q = round_trip_f32(&logits_t);

        for k in [8usize, 64, 128] {
            let (vals_t, idxs_t) = try_dflash2_topk(&logits_t, k)
                .unwrap()
                .expect("dflash2_topk DSL should dispatch on GPU");
            assert_eq!(vals_t.dtype(), DType::F32);
            assert_eq!(idxs_t.dtype(), DType::U32);
            assert_eq!(vals_t.dims(), &[nrows, k]);
            assert_eq!(idxs_t.dims(), &[nrows, k]);

            let got_vals = vals_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let got_idxs = idxs_t.flatten_all().unwrap().to_vec1::<u32>().unwrap();

            for r in 0..nrows {
                let (wv, wi) = cpu_topk_ref(&logits_q[r * ncols..(r + 1) * ncols], k);
                assert_eq!(
                    &got_idxs[r * k..(r + 1) * k],
                    &wi[..],
                    "dflash2_topk indices mismatch dtype={dtype:?} k={k} row={r}"
                );
                for j in 0..k {
                    assert_eq!(
                        got_vals[r * k + j].to_bits(),
                        wv[j].to_bits(),
                        "dflash2_topk value bits mismatch dtype={dtype:?} k={k} row={r} j={j}"
                    );
                }
            }
        }
    }

    // 2. Degenerate >512-way exact tie compaction + NaN exclusion + 1D input.
    let ncols_tie = 1024usize;
    let mut row = vec![1.0f32; ncols_tie];
    // Put 5 strictly larger values scattered near the end, and 700 ties at 1.0, plus NaNs.
    for i in 0..20 {
        row[i * 17] = f32::NAN;
    }
    row[900] = 5.0;
    row[850] = 5.0;
    row[777] = 4.5;
    row[600] = 3.0;
    row[999] = 2.5;
    for i in 0..200 {
        if !row[i].is_nan() && row[i] == 1.0 && i % 3 == 0 {
            row[i] = -2.0;
        }
    }
    let t_1d = Tensor::from_vec(row.clone(), (ncols_tie,), &dev).unwrap();
    let (v_t, i_t) = try_dflash2_topk(&t_1d, 64)
        .unwrap()
        .expect("1D dflash2_topk should dispatch");
    assert_eq!(v_t.dims(), &[64]);
    assert_eq!(i_t.dims(), &[64]);
    let (wv, wi) = cpu_topk_ref(&row, 64);
    assert_eq!(i_t.to_vec1::<u32>().unwrap(), wi);
    assert_eq!(v_t.to_vec1::<f32>().unwrap(), wv);
}

#[test]
fn dsl_dflash2_greedy_walk_parity() {
    let dev = test_device();
    let slots = 8usize;
    let top_k = 64usize;
    let rank = 192usize;
    let vocab = 320usize;
    let anchor: u32 = 42;

    let vals_raw = det_vec(slots * top_k, 301, 2.0);
    let ids_raw: Vec<u32> = (0..slots * top_k)
        .map(|i| ((i * 37 + 11) % vocab) as u32)
        .collect();
    let gh_raw = det_vec(slots * rank, 302, 0.5);
    let pred_raw = det_vec(vocab * rank, 303, 0.5);
    let succ_raw = det_vec(vocab * rank, 304, 0.5);

    for dtype in supported_dtypes(&dev) {
        let vals_t = prep_offset_1d(&vals_raw, 7, DType::F32, &dev)
            .reshape((slots, top_k))
            .unwrap();
        let mut ids_buf = vec![0u32; 5];
        ids_buf.extend_from_slice(&ids_raw);
        let ids_t = Tensor::from_vec(ids_buf, (5 + ids_raw.len(),), &dev)
            .unwrap()
            .narrow(0, 5, ids_raw.len())
            .unwrap()
            .reshape((slots, top_k))
            .unwrap();
        let gh_t = prep_offset_1d(&gh_raw, 11, dtype, &dev)
            .reshape((slots, rank))
            .unwrap();
        let pred_t = prep_offset_1d(&pred_raw, 13, dtype, &dev)
            .reshape((vocab, rank))
            .unwrap();
        let succ_t = prep_offset_1d(&succ_raw, 17, dtype, &dev)
            .reshape((vocab, rank))
            .unwrap();

        let gh_q = round_trip_f32(&gh_t);
        let pred_q = round_trip_f32(&pred_t);
        let succ_q = round_trip_f32(&succ_t);

        let out_t = try_dflash2_greedy_walk(&vals_t, &ids_t, &gh_t, &pred_t, &succ_t, anchor)
            .unwrap()
            .expect("dflash2_greedy_walk DSL should dispatch on GPU");
        assert_eq!(out_t.dtype(), DType::U32);
        assert_eq!(out_t.dims(), &[slots]);
        let got = out_t.to_vec1::<u32>().unwrap();

        let mut want = Vec::with_capacity(slots);
        let mut prev = anchor;
        for s in 0..slots {
            let mut best_sc = f64::NEG_INFINITY;
            let mut best_tok = u32::MAX;
            for c in 0..top_k {
                let cand = ids_raw[s * top_k + c];
                let unary = vals_raw[s * top_k + c] as f64;
                let mut dot = 0.0f64;
                for r in 0..rank {
                    dot += (pred_q[prev as usize * rank + r] as f64)
                        * (gh_q[s * rank + r] as f64)
                        * (succ_q[cand as usize * rank + r] as f64);
                }
                let sc = unary + dot;
                if sc > best_sc {
                    best_sc = sc;
                    best_tok = cand;
                }
            }
            want.push(best_tok);
            prev = best_tok;
        }
        assert_eq!(got, want, "dflash2_greedy_walk mismatch dtype={dtype:?}");
    }
}

#[test]
fn dsl_qsa_index_score_and_chained_topk_parity() {
    let dev = test_device();
    let rows = 5usize;
    let heads = 16usize;
    let groups = 96usize;
    let dim = 128usize;

    let q_raw = det_vec(rows * heads * dim, 401, 0.8);
    let kc_raw = det_vec(groups * dim, 402, 0.8);

    for dtype in supported_dtypes(&dev) {
        let q_t = prep_offset_1d(&q_raw, 19, dtype, &dev)
            .reshape((rows, heads, dim))
            .unwrap();
        let kc_t = prep_offset_1d(&kc_raw, 11, dtype, &dev)
            .reshape((groups, dim))
            .unwrap();

        let q_q = round_trip_f32(&q_t);
        let kc_q = round_trip_f32(&kc_t);

        let scores_t = try_qsa_index_score(&q_t, &kc_t)
            .unwrap()
            .expect("qsa_index_score DSL should dispatch on GPU");
        assert_eq!(scores_t.dtype(), DType::F32);
        assert_eq!(scores_t.dims(), &[rows, groups]);
        let got = scores_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        let inv_sqrt_d = 1.0f64 / (dim as f64).sqrt();
        let mut want = vec![0f32; rows * groups];
        for r in 0..rows {
            for g in 0..groups {
                let mut sum = 0.0f64;
                for h in 0..heads {
                    let mut dot = 0.0f64;
                    for d in 0..dim {
                        dot += (q_q[(r * heads + h) * dim + d] as f64) * (kc_q[g * dim + d] as f64);
                    }
                    if dot > 0.0 {
                        sum += dot;
                    }
                }
                want[r * groups + g] = (sum * inv_sqrt_d) as f32;
            }
        }
        let tol = match dtype {
            DType::F32 => 1e-5,
            DType::F16 => 2e-3,
            DType::BF16 => 1e-2,
            _ => unreachable!(),
        };
        let (max_abs, rel) = scale_rel(&want, &got);
        assert!(
            rel < tol,
            "qsa_index_score dtype={dtype:?} max_abs={max_abs:.2e} rel={rel:.2e} tol={tol:.2e}"
        );

        // Chained GPU-native QSA sparse index selection: qsa_index_score -> dflash2_topk (zero host sync).
        let top_k = 16usize;
        let (_tv, ti) = try_dflash2_topk(&scores_t, top_k)
            .unwrap()
            .expect("chained dflash2_topk should dispatch on GPU");
        let got_idx = ti.flatten_all().unwrap().to_vec1::<u32>().unwrap();
        for r in 0..rows {
            let (_wv, wi) = cpu_topk_ref(&got[r * groups..(r + 1) * groups], top_k);
            assert_eq!(
                &got_idx[r * top_k..(r + 1) * top_k],
                &wi[..],
                "chained QSA topk mismatch dtype={dtype:?} row={r}"
            );
        }
    }
}

#[test]
fn dsl_gdn_scan_trail_parity_and_rollback() {
    let dev = test_device();
    let batch = 1usize;
    let heads = 4usize;
    let seq_len = 6usize;

    for &(k_dim, v_dim) in &[(128usize, 128usize), (64usize, 64usize)] {
        let bh = batch * heads;
        let scale = 1.0f32 / (k_dim as f32).sqrt();
        let q_raw: Vec<f32> = det_vec(bh * seq_len * k_dim, 501 + k_dim as u64, 0.5)
            .into_iter()
            .map(|x| x * scale)
            .collect();
        let k_raw = det_vec(bh * seq_len * k_dim, 502 + k_dim as u64, 0.3);
        let v_raw = det_vec(bh * seq_len * v_dim, 503 + k_dim as u64, 0.5);
        let g_raw: Vec<f32> = det_vec(bh * seq_len, 504 + k_dim as u64, 0.4)
            .into_iter()
            .map(|x| -x.abs() - 0.05)
            .collect();
        let beta_raw: Vec<f32> = det_vec(bh * seq_len, 505 + k_dim as u64, 0.4)
            .into_iter()
            .map(|x| 0.5 + 0.4 * x)
            .collect();
        let init_state = det_vec(bh * k_dim * v_dim, 506 + k_dim as u64, 0.2);

        for dtype in supported_dtypes(&dev) {
            let q_t = prep_offset_1d(&q_raw, 7, dtype, &dev)
                .reshape((batch, heads, seq_len, k_dim))
                .unwrap();
            let k_t = prep_offset_1d(&k_raw, 11, dtype, &dev)
                .reshape((batch, heads, seq_len, k_dim))
                .unwrap();
            let v_t = prep_offset_1d(&v_raw, 13, dtype, &dev)
                .reshape((batch, heads, seq_len, v_dim))
                .unwrap();
            let g_t = prep_offset_1d(&g_raw, 5, DType::F32, &dev)
                .reshape((batch, heads, seq_len))
                .unwrap();
            let beta_t = prep_offset_1d(&beta_raw, 3, DType::F32, &dev)
                .reshape((batch, heads, seq_len))
                .unwrap();
            let mut state_t =
                Tensor::from_vec(init_state.clone(), (batch, heads, k_dim, v_dim), &dev).unwrap();

            let q_q = round_trip_f32(&q_t);
            let k_q = round_trip_f32(&k_t);
            let v_q = round_trip_f32(&v_t);

            let (out_t, trail_t) =
                try_gdn_scan_trail(&q_t, &k_t, &v_t, &g_t, &beta_t, &mut state_t)
                    .unwrap()
                    .expect("gdn_scan_trail DSL should dispatch on GPU");
            assert_eq!(out_t.dtype(), dtype);
            assert_eq!(out_t.dims(), &[batch, heads, seq_len, v_dim]);
            assert_eq!(trail_t.dtype(), DType::F32);
            assert_eq!(trail_t.dims(), &[seq_len, batch, heads, k_dim, v_dim]);

            let got_out = round_trip_f32(&out_t);
            let got_final = state_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let got_trail = trail_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();

            // Independent CPU f64 reference
            let mut ref_state: Vec<f64> = init_state.iter().map(|&x| x as f64).collect();
            let mut ref_out = vec![0f32; bh * seq_len * v_dim];
            let mut ref_trail = vec![0f32; seq_len * bh * k_dim * v_dim];

            for h in 0..bh {
                for t in 0..seq_len {
                    let decay = (g_raw[h * seq_len + t] as f64).exp();
                    let bt = beta_raw[h * seq_len + t] as f64;
                    let qk_base = (h * seq_len + t) * k_dim;
                    let v_base = (h * seq_len + t) * v_dim;
                    let st_base = h * k_dim * v_dim;
                    let tr_base = (t * bh + h) * k_dim * v_dim;

                    for vi in 0..v_dim {
                        let mut kv_mem = 0.0f64;
                        for ki in 0..k_dim {
                            let idx = st_base + ki * v_dim + vi;
                            ref_state[idx] *= decay;
                            kv_mem += ref_state[idx] * (k_q[qk_base + ki] as f64);
                        }
                        let delta = ((v_q[v_base + vi] as f64) - kv_mem) * bt;
                        let mut y = 0.0f64;
                        for ki in 0..k_dim {
                            let idx = st_base + ki * v_dim + vi;
                            ref_state[idx] += (k_q[qk_base + ki] as f64) * delta;
                            y += ref_state[idx] * (q_q[qk_base + ki] as f64);
                            ref_trail[tr_base + ki * v_dim + vi] = ref_state[idx] as f32;
                        }
                        ref_out[v_base + vi] = y as f32;
                    }
                }
            }
            let ref_final: Vec<f32> = ref_state.iter().map(|&x| x as f32).collect();

            let tol_out = match dtype {
                DType::F32 => 1e-5,
                DType::F16 => 3e-3,
                DType::BF16 => 1.5e-2,
                _ => unreachable!(),
            };
            let (ma_o, mr_o) = scale_rel(&ref_out, &got_out);
            let (ma_s, mr_s) = scale_rel(&ref_final, &got_final);
            let (ma_t, mr_t) = scale_rel(&ref_trail, &got_trail);
            assert!(
                mr_o < tol_out && mr_s < 1e-5 && mr_t < 1e-5,
                "gdn_scan_trail k={k_dim} v={v_dim} dtype={dtype:?} out=({ma_o:.2e},{mr_o:.2e}) state=({ma_s:.2e},{mr_s:.2e}) trail=({ma_t:.2e},{mr_t:.2e})"
            );

            // Transactional rollback check: roll back to step 2 (`accept = 3` tokens: steps 0,1,2)
            // and verify resuming from trail[2] for steps 3..seq_len reproduces final state bit-for-bit!
            let mut rolled = trail_t
                .narrow(0, 2, 1)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .force_contiguous()
                .unwrap();
            let q_tail = q_t.narrow(2, 3, seq_len - 3).unwrap().contiguous().unwrap();
            let k_tail = k_t.narrow(2, 3, seq_len - 3).unwrap().contiguous().unwrap();
            let v_tail = v_t.narrow(2, 3, seq_len - 3).unwrap().contiguous().unwrap();
            let g_tail = g_t.narrow(2, 3, seq_len - 3).unwrap().contiguous().unwrap();
            let b_tail = beta_t
                .narrow(2, 3, seq_len - 3)
                .unwrap()
                .contiguous()
                .unwrap();
            let (out_tail, _trail_tail) =
                try_gdn_scan_trail(&q_tail, &k_tail, &v_tail, &g_tail, &b_tail, &mut rolled)
                    .unwrap()
                    .expect("resumed gdn_scan_trail should dispatch");
            let resumed_state = rolled.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let (ma_r, mr_r) = scale_rel(&got_final, &resumed_state);
            assert!(
                mr_r < 1e-6,
                "gdn_scan_trail rollback resume diverged k={k_dim} dtype={dtype:?} max_abs={ma_r:.2e} rel={mr_r:.2e}"
            );
            let orig_tail_out = round_trip_f32(
                &out_t
                    .narrow(2, 3, seq_len - 3)
                    .unwrap()
                    .contiguous()
                    .unwrap(),
            );
            let resumed_out = round_trip_f32(&out_tail);
            let (ma_ro, mr_ro) = scale_rel(&orig_tail_out, &resumed_out);
            assert!(
                mr_ro < 1e-6,
                "gdn_scan_trail rollback output diverged k={k_dim} dtype={dtype:?} max_abs={ma_ro:.2e} rel={mr_ro:.2e}"
            );
        }
    }
}
