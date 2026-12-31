//! Numerical finite-difference gradient-check tests for differentiable `gdn_scan`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hanzo_ml::gdn::{
    gdn_scan, gdn_scan_bwd, gdn_scan_with_backend, CpuGdnScanBackend, GdnScanBackend, GdnScanGrads,
};
use hanzo_ml::{DType, Device, Result, Tensor, Var};

/// Deterministic pseudo-random vector in `[-scale, scale]` using splitmix64.
fn det_vec_f64(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = (z >> 11) as f64 / ((1u64 << 53) as f64); // [0, 1)
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn err_metrics(analytical: &[f64], numerical: &[f64]) -> (f64, f64) {
    assert_eq!(analytical.len(), numerical.len());
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for (&a, &n) in analytical.iter().zip(numerical.iter()) {
        assert!(a.is_finite(), "non-finite analytical gradient: {a}");
        assert!(n.is_finite(), "non-finite numerical gradient: {n}");
        let abs = (a - n).abs();
        let denom = a.abs().max(n.abs()).max(1e-6);
        let rel = abs / denom;
        if abs > max_abs {
            max_abs = abs;
        }
        if rel > max_rel {
            max_rel = rel;
        }
    }
    (max_abs, max_rel)
}

#[allow(clippy::too_many_arguments)]
fn scalar_loss_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    g: &[f64],
    beta: &[f64],
    state0: &[f64],
    w_out: &[f64],
    w_state: Option<&[f64]>,
    b: usize,
    s: usize,
    h: usize,
    kd: usize,
    vd: usize,
    apply_q_scale: bool,
) -> Result<f64> {
    let dev = &Device::Cpu;
    let qt = Tensor::from_slice(q, (b, s, h, kd), dev)?;
    let kt = Tensor::from_slice(k, (b, s, h, kd), dev)?;
    let vt = Tensor::from_slice(v, (b, s, h, vd), dev)?;
    let gt = Tensor::from_slice(g, (b, s, h), dev)?;
    let bt = Tensor::from_slice(beta, (b, s, h), dev)?;
    let s0t = Tensor::from_slice(state0, (b, h, kd, vd), dev)?;

    let (out, final_state) = gdn_scan(&qt, &kt, &vt, &gt, &bt, &s0t, apply_q_scale)?;
    let out_v = out.flatten_all()?.to_vec1::<f64>()?;
    let mut loss: f64 = out_v.iter().zip(w_out.iter()).map(|(y, w)| y * w).sum();
    if let Some(ws) = w_state {
        let fs_v = final_state.flatten_all()?.to_vec1::<f64>()?;
        loss += fs_v.iter().zip(ws.iter()).map(|(st, w)| st * w).sum::<f64>();
    }
    Ok(loss)
}

#[allow(clippy::too_many_arguments)]
fn check_finite_diff_f64(
    label: &str,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    g: Vec<f64>,
    beta: Vec<f64>,
    state0: Vec<f64>,
    b: usize,
    s: usize,
    h: usize,
    kd: usize,
    vd: usize,
    apply_q_scale: bool,
    include_final_state_loss: bool,
    max_abs_tol: f64,
    max_rel_tol: f64,
) -> Result<()> {
    let dev = &Device::Cpu;
    let w_out = det_vec_f64(b * s * h * vd, 0x1001, 0.7);
    let w_state = if include_final_state_loss {
        Some(det_vec_f64(b * h * kd * vd, 0x2002, 0.7))
    } else {
        None
    };

    let q_var = Var::from_slice(&q, (b, s, h, kd), dev)?;
    let k_var = Var::from_slice(&k, (b, s, h, kd), dev)?;
    let v_var = Var::from_slice(&v, (b, s, h, vd), dev)?;
    let g_var = Var::from_slice(&g, (b, s, h), dev)?;
    let b_var = Var::from_slice(&beta, (b, s, h), dev)?;
    let s0_var = Var::from_slice(&state0, (b, h, kd, vd), dev)?;

    let (out, final_state) = gdn_scan(
        q_var.as_tensor(),
        k_var.as_tensor(),
        v_var.as_tensor(),
        g_var.as_tensor(),
        b_var.as_tensor(),
        s0_var.as_tensor(),
        apply_q_scale,
    )?;

    let w_out_t = Tensor::from_slice(&w_out, (b, s, h, vd), dev)?;
    let mut loss = (out * w_out_t)?.sum_all()?;
    if let Some(ref ws) = w_state {
        let w_st_t = Tensor::from_slice(ws, (b, h, kd, vd), dev)?;
        loss = (loss + (final_state * w_st_t)?.sum_all()?)?;
    }
    let grads = loss.backward()?;

    let dq_ana = grads
        .get(&q_var)
        .expect("dq present")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let dk_ana = grads
        .get(&k_var)
        .expect("dk present")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let dv_ana = grads
        .get(&v_var)
        .expect("dv present")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let dg_ana = grads
        .get(&g_var)
        .expect("dg present")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let db_ana = grads
        .get(&b_var)
        .expect("dbeta present")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let ds0_ana = grads
        .get(&s0_var)
        .expect("dstate0 present")
        .flatten_all()?
        .to_vec1::<f64>()?;

    let eps = 1e-6f64;
    let num_grad = |which: usize, len: usize| -> Result<Vec<f64>> {
        let mut out_g = vec![0.0f64; len];
        let mut qm = q.clone();
        let mut km = k.clone();
        let mut vm = v.clone();
        let mut gm = g.clone();
        let mut bm = beta.clone();
        let mut sm = state0.clone();
        for i in 0..len {
            let orig = match which {
                0 => qm[i],
                1 => km[i],
                2 => vm[i],
                3 => gm[i],
                4 => bm[i],
                5 => sm[i],
                _ => unreachable!(),
            };
            match which {
                0 => qm[i] = orig + eps,
                1 => km[i] = orig + eps,
                2 => vm[i] = orig + eps,
                3 => gm[i] = orig + eps,
                4 => bm[i] = orig + eps,
                5 => sm[i] = orig + eps,
                _ => unreachable!(),
            }
            let l_plus = scalar_loss_f64(
                &qm,
                &km,
                &vm,
                &gm,
                &bm,
                &sm,
                &w_out,
                w_state.as_deref(),
                b,
                s,
                h,
                kd,
                vd,
                apply_q_scale,
            )?;
            match which {
                0 => qm[i] = orig - eps,
                1 => km[i] = orig - eps,
                2 => vm[i] = orig - eps,
                3 => gm[i] = orig - eps,
                4 => bm[i] = orig - eps,
                5 => sm[i] = orig - eps,
                _ => unreachable!(),
            }
            let l_minus = scalar_loss_f64(
                &qm,
                &km,
                &vm,
                &gm,
                &bm,
                &sm,
                &w_out,
                w_state.as_deref(),
                b,
                s,
                h,
                kd,
                vd,
                apply_q_scale,
            )?;
            match which {
                0 => qm[i] = orig,
                1 => km[i] = orig,
                2 => vm[i] = orig,
                3 => gm[i] = orig,
                4 => bm[i] = orig,
                5 => sm[i] = orig,
                _ => unreachable!(),
            }
            out_g[i] = (l_plus - l_minus) / (2.0 * eps);
        }
        Ok(out_g)
    };

    let checks: [(&str, &[f64], usize); 6] = [
        ("dQ", &dq_ana, 0),
        ("dK", &dk_ana, 1),
        ("dV", &dv_ana, 2),
        ("dG", &dg_ana, 3),
        ("dBeta", &db_ana, 4),
        ("dState0", &ds0_ana, 5),
    ];

    for (name, ana, idx) in checks {
        let num = num_grad(idx, ana.len())?;
        let (max_abs, max_rel) = err_metrics(ana, &num);
        eprintln!("[{label}] {name}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}");
        assert!(
            max_abs < max_abs_tol && max_rel < max_rel_tol,
            "[{label}] {name} gradient mismatch: max_abs={max_abs:.3e} (tol {max_abs_tol:.1e}), max_rel={max_rel:.3e} (tol {max_rel_tol:.1e})"
        );
    }

    Ok(())
}

#[test]
fn gdn_scan_gradcheck_f64_batched_multihead_multistep() -> Result<()> {
    let (b, s, h, kd, vd) = (2, 5, 3, 4, 5);
    let q = det_vec_f64(b * s * h * kd, 11, 0.5);
    let k = det_vec_f64(b * s * h * kd, 22, 0.4);
    let v = det_vec_f64(b * s * h * vd, 33, 0.5);
    let g: Vec<f64> = det_vec_f64(b * s * h, 44, 0.4)
        .into_iter()
        .map(|x| x - 0.5) // negative log-decay gates
        .collect();
    let beta: Vec<f64> = det_vec_f64(b * s * h, 55, 0.3)
        .into_iter()
        .map(|x| 0.5 + x) // (0.2, 0.8)
        .collect();
    let state0 = det_vec_f64(b * h * kd * vd, 66, 0.4);

    check_finite_diff_f64(
        "f64_scaled_out_only",
        q.clone(),
        k.clone(),
        v.clone(),
        g.clone(),
        beta.clone(),
        state0.clone(),
        b,
        s,
        h,
        kd,
        vd,
        true,
        false,
        1e-8,
        1e-5,
    )?;
    check_finite_diff_f64(
        "f64_unscaled_out_and_state",
        q,
        k,
        v,
        g,
        beta,
        state0,
        b,
        s,
        h,
        kd,
        vd,
        false,
        true,
        1e-8,
        1e-5,
    )
}

#[test]
fn gdn_scan_gradcheck_f32_finite_diff_and_f64_parity() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, s, h, kd, vd) = (2, 4, 3, 4, 4);

    let q64 = det_vec_f64(b * s * h * kd, 101, 0.45);
    let k64 = det_vec_f64(b * s * h * kd, 202, 0.35);
    let v64 = det_vec_f64(b * s * h * vd, 303, 0.45);
    let g64: Vec<f64> = det_vec_f64(b * s * h, 404, 0.35)
        .into_iter()
        .map(|x| x - 0.45)
        .collect();
    let b64: Vec<f64> = det_vec_f64(b * s * h, 505, 0.25)
        .into_iter()
        .map(|x| 0.5 + x)
        .collect();
    let s064 = det_vec_f64(b * h * kd * vd, 606, 0.35);
    let w_out64 = det_vec_f64(b * s * h * vd, 707, 0.6);

    // Quantize inputs to f32 so f32 and f64 runs evaluate the exact same input points.
    let q32: Vec<f32> = q64.iter().map(|&x| x as f32).collect();
    let k32: Vec<f32> = k64.iter().map(|&x| x as f32).collect();
    let v32: Vec<f32> = v64.iter().map(|&x| x as f32).collect();
    let g32: Vec<f32> = g64.iter().map(|&x| x as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&x| x as f32).collect();
    let s032: Vec<f32> = s064.iter().map(|&x| x as f32).collect();
    let w_out32: Vec<f32> = w_out64.iter().map(|&x| x as f32).collect();

    let q_var = Var::from_slice(&q32, (b, s, h, kd), dev)?;
    let k_var = Var::from_slice(&k32, (b, s, h, kd), dev)?;
    let v_var = Var::from_slice(&v32, (b, s, h, vd), dev)?;
    let g_var = Var::from_slice(&g32, (b, s, h), dev)?;
    let b_var = Var::from_slice(&b32, (b, s, h), dev)?;
    let s0_var = Var::from_slice(&s032, (b, h, kd, vd), dev)?;

    let (out, _fs) = gdn_scan(
        q_var.as_tensor(),
        k_var.as_tensor(),
        v_var.as_tensor(),
        g_var.as_tensor(),
        b_var.as_tensor(),
        s0_var.as_tensor(),
        true,
    )?;
    assert_eq!(out.dtype(), DType::F32);
    let w_t = Tensor::from_slice(&w_out32, (b, s, h, vd), dev)?;
    let loss = (out * w_t)?.sum_all()?;
    let grads32 = loss.backward()?;

    // Compare f32 analytical gradients against high-precision f64 finite differences
    // evaluated at the exact same f32-representable input points.
    let q_exact: Vec<f64> = q32.iter().map(|&x| x as f64).collect();
    let k_exact: Vec<f64> = k32.iter().map(|&x| x as f64).collect();
    let v_exact: Vec<f64> = v32.iter().map(|&x| x as f64).collect();
    let g_exact: Vec<f64> = g32.iter().map(|&x| x as f64).collect();
    let b_exact: Vec<f64> = b32.iter().map(|&x| x as f64).collect();
    let s0_exact: Vec<f64> = s032.iter().map(|&x| x as f64).collect();
    let w_exact: Vec<f64> = w_out32.iter().map(|&x| x as f64).collect();

    let eps = 1e-6f64;
    let f32_grads: [(&str, &Var, usize); 6] = [
        ("dQ", &q_var, 0),
        ("dK", &k_var, 1),
        ("dV", &v_var, 2),
        ("dG", &g_var, 3),
        ("dBeta", &b_var, 4),
        ("dState0", &s0_var, 5),
    ];

    for (name, var, which) in f32_grads {
        let g_t = grads32.get(var).expect("grad present");
        assert_eq!(g_t.dtype(), DType::F32);
        let ana: Vec<f64> = g_t
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|x| x as f64)
            .collect();

        let mut qm = q_exact.clone();
        let mut km = k_exact.clone();
        let mut vm = v_exact.clone();
        let mut gm = g_exact.clone();
        let mut bm = b_exact.clone();
        let mut sm = s0_exact.clone();
        let mut num = vec![0.0f64; ana.len()];
        for i in 0..ana.len() {
            let orig = match which {
                0 => qm[i],
                1 => km[i],
                2 => vm[i],
                3 => gm[i],
                4 => bm[i],
                5 => sm[i],
                _ => unreachable!(),
            };
            match which {
                0 => qm[i] = orig + eps,
                1 => km[i] = orig + eps,
                2 => vm[i] = orig + eps,
                3 => gm[i] = orig + eps,
                4 => bm[i] = orig + eps,
                5 => sm[i] = orig + eps,
                _ => unreachable!(),
            }
            let lp = scalar_loss_f64(
                &qm, &km, &vm, &gm, &bm, &sm, &w_exact, None, b, s, h, kd, vd, true,
            )?;
            match which {
                0 => qm[i] = orig - eps,
                1 => km[i] = orig - eps,
                2 => vm[i] = orig - eps,
                3 => gm[i] = orig - eps,
                4 => bm[i] = orig - eps,
                5 => sm[i] = orig - eps,
                _ => unreachable!(),
            }
            let lm = scalar_loss_f64(
                &qm, &km, &vm, &gm, &bm, &sm, &w_exact, None, b, s, h, kd, vd, true,
            )?;
            match which {
                0 => qm[i] = orig,
                1 => km[i] = orig,
                2 => vm[i] = orig,
                3 => gm[i] = orig,
                4 => bm[i] = orig,
                5 => sm[i] = orig,
                _ => unreachable!(),
            }
            num[i] = (lp - lm) / (2.0 * eps);
        }

        let (max_abs, max_rel) = err_metrics(&ana, &num);
        eprintln!("[f32] {name}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}");
        assert!(
            max_abs < 1e-4 && max_rel < 1e-3,
            "[f32] {name} mismatch: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
        );
    }

    Ok(())
}

#[test]
fn gdn_scan_gradcheck_zero_gate_and_nonzero_state0_edge_cases() -> Result<()> {
    let (b, s, h, kd, vd) = (2, 4, 2, 3, 4);
    let q = det_vec_f64(b * s * h * kd, 1001, 0.5);
    let k = det_vec_f64(b * s * h * kd, 1002, 0.4);
    let v = det_vec_f64(b * s * h * vd, 1003, 0.5);
    let state0 = det_vec_f64(b * h * kd * vd, 1004, 0.6);

    // 1. Zero log-decay gate (g == 0 => alpha == 1.0, lossless state carry) + non-zero state0.
    let g_zero = vec![0.0f64; b * s * h];
    let beta_mid = vec![0.4f64; b * s * h];
    check_finite_diff_f64(
        "zero_g_nonzero_state0",
        q.clone(),
        k.clone(),
        v.clone(),
        g_zero,
        beta_mid,
        state0.clone(),
        b,
        s,
        h,
        kd,
        vd,
        true,
        true,
        1e-8,
        1e-5,
    )?;

    // 2. Zero step gate (beta == 0 => pure decayed carry, dBeta still exact non-zero!).
    let g_neg = vec![-0.3f64; b * s * h];
    let beta_zero = vec![0.0f64; b * s * h];
    check_finite_diff_f64(
        "zero_beta_nonzero_state0",
        q.clone(),
        k.clone(),
        v.clone(),
        g_neg,
        beta_zero,
        state0.clone(),
        b,
        s,
        h,
        kd,
        vd,
        true,
        true,
        1e-8,
        1e-5,
    )?;

    // 3. Extreme negative gate (g == -50 => exp(g) ~ 2e-22, verifies zero division in backward).
    let g_reset = vec![-50.0f64; b * s * h];
    let beta_high = vec![0.75f64; b * s * h];
    check_finite_diff_f64(
        "extreme_neg_gate_reset",
        q.clone(),
        k.clone(),
        v.clone(),
        g_reset,
        beta_high,
        state0,
        b,
        s,
        h,
        kd,
        vd,
        false,
        true,
        1e-8,
        1e-5,
    )?;

    // 4. Zero initial state (state0 == 0) + mixed gates.
    let g_mix = det_vec_f64(b * s * h, 1005, 0.5);
    let beta_mix = det_vec_f64(b * s * h, 1006, 0.5);
    let state0_zero = vec![0.0f64; b * h * kd * vd];
    check_finite_diff_f64(
        "zero_state0_mixed_gates",
        q,
        k,
        v,
        g_mix,
        beta_mix,
        state0_zero,
        b,
        s,
        h,
        kd,
        vd,
        true,
        false,
        1e-8,
        1e-5,
    )
}

#[test]
fn gdn_scan_chunked_autograd_matches_full_sequence() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, s, h, kd, vd) = (2, 6, 2, 4, 3);
    let split = 3;

    let q_v = det_vec_f64(b * s * h * kd, 21, 0.4);
    let k_v = det_vec_f64(b * s * h * kd, 22, 0.4);
    let v_v = det_vec_f64(b * s * h * vd, 23, 0.4);
    let g_v: Vec<f64> = det_vec_f64(b * s * h, 24, 0.3)
        .into_iter()
        .map(|x| x - 0.4)
        .collect();
    let b_v: Vec<f64> = det_vec_f64(b * s * h, 25, 0.25)
        .into_iter()
        .map(|x| 0.5 + x)
        .collect();
    let s0_v = det_vec_f64(b * h * kd * vd, 26, 0.3);
    let w_out_v = det_vec_f64(b * s * h * vd, 27, 0.7);
    let w_st_v = det_vec_f64(b * h * kd * vd, 28, 0.7);

    let w_out = Tensor::from_slice(&w_out_v, (b, s, h, vd), dev)?;
    let w_st = Tensor::from_slice(&w_st_v, (b, h, kd, vd), dev)?;

    // Full unchunked scan
    let q_full = Var::from_slice(&q_v, (b, s, h, kd), dev)?;
    let k_full = Var::from_slice(&k_v, (b, s, h, kd), dev)?;
    let v_full = Var::from_slice(&v_v, (b, s, h, vd), dev)?;
    let g_full = Var::from_slice(&g_v, (b, s, h), dev)?;
    let b_full = Var::from_slice(&b_v, (b, s, h), dev)?;
    let s0_full = Var::from_slice(&s0_v, (b, h, kd, vd), dev)?;
    let (out_full, fs_full) = gdn_scan(
        q_full.as_tensor(),
        k_full.as_tensor(),
        v_full.as_tensor(),
        g_full.as_tensor(),
        b_full.as_tensor(),
        s0_full.as_tensor(),
        true,
    )?;
    let loss_full = ((&out_full * &w_out)?.sum_all()? + (&fs_full * &w_st)?.sum_all()?)?;
    let grads_full = loss_full.backward()?;

    // Chunked two-segment scan chained through state1
    let q_c = Var::from_slice(&q_v, (b, s, h, kd), dev)?;
    let k_c = Var::from_slice(&k_v, (b, s, h, kd), dev)?;
    let v_c = Var::from_slice(&v_v, (b, s, h, vd), dev)?;
    let g_c = Var::from_slice(&g_v, (b, s, h), dev)?;
    let b_c = Var::from_slice(&b_v, (b, s, h), dev)?;
    let s0_c = Var::from_slice(&s0_v, (b, h, kd, vd), dev)?;

    let (out1, st1) = gdn_scan(
        &q_c.as_tensor().narrow(1, 0, split)?,
        &k_c.as_tensor().narrow(1, 0, split)?,
        &v_c.as_tensor().narrow(1, 0, split)?,
        &g_c.as_tensor().narrow(1, 0, split)?,
        &b_c.as_tensor().narrow(1, 0, split)?,
        s0_c.as_tensor(),
        true,
    )?;
    let (out2, fs_chunked) = gdn_scan(
        &q_c.as_tensor().narrow(1, split, s - split)?,
        &k_c.as_tensor().narrow(1, split, s - split)?,
        &v_c.as_tensor().narrow(1, split, s - split)?,
        &g_c.as_tensor().narrow(1, split, s - split)?,
        &b_c.as_tensor().narrow(1, split, s - split)?,
        &st1,
        true,
    )?;
    let out_chunked = Tensor::cat(&[&out1, &out2], 1)?;
    let loss_chunked = ((&out_chunked * &w_out)?.sum_all()? + (&fs_chunked * &w_st)?.sum_all()?)?;
    let grads_chunked = loss_chunked.backward()?;

    for (name, full_v, chunk_v) in [
        ("dQ", &q_full, &q_c),
        ("dK", &k_full, &k_c),
        ("dV", &v_full, &v_c),
        ("dG", &g_full, &g_c),
        ("dBeta", &b_full, &b_c),
        ("dState0", &s0_full, &s0_c),
    ] {
        let a = grads_full
            .get(full_v)
            .expect("full grad")
            .flatten_all()?
            .to_vec1::<f64>()?;
        let c = grads_chunked
            .get(chunk_v)
            .expect("chunked grad")
            .flatten_all()?
            .to_vec1::<f64>()?;
        let (ma, mr) = err_metrics(&a, &c);
        assert!(
            ma < 1e-12 && mr < 1e-11,
            "chunked vs full {name} mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
        );
    }
    Ok(())
}

#[test]
fn gdn_scan_end_to_end_upstream_projection_gradcheck() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, s, h, d_in, kd, vd) = (1, 3, 2, 4, 3, 3);
    let x_v = det_vec_f64(b * s * d_in, 901, 0.5);
    let wq_v = det_vec_f64(d_in * h * kd, 902, 0.4);
    let wk_v = det_vec_f64(d_in * h * kd, 903, 0.4);
    let wv_v = det_vec_f64(d_in * h * vd, 904, 0.4);
    let g_v = vec![-0.25f64; b * s * h];
    let b_v = vec![0.6f64; b * s * h];
    let s0_v = det_vec_f64(b * h * kd * vd, 905, 0.25);

    let x = Tensor::from_slice(&x_v, (b * s, d_in), dev)?;
    let wq = Var::from_slice(&wq_v, (d_in, h * kd), dev)?;
    let wk = Var::from_slice(&wk_v, (d_in, h * kd), dev)?;
    let wv = Var::from_slice(&wv_v, (d_in, h * vd), dev)?;
    let g = Tensor::from_slice(&g_v, (b, s, h), dev)?;
    let beta = Tensor::from_slice(&b_v, (b, s, h), dev)?;
    let state0 = Tensor::from_slice(&s0_v, (b, h, kd, vd), dev)?;

    let q = x.matmul(wq.as_tensor())?.reshape((b, s, h, kd))?;
    let k = x.matmul(wk.as_tensor())?.reshape((b, s, h, kd))?;
    let v = x.matmul(wv.as_tensor())?.reshape((b, s, h, vd))?;
    let (out, _) = gdn_scan(&q, &k, &v, &g, &beta, &state0, true)?;
    let loss = (out.sqr()?.sum_all()? * 0.5)?;
    let grads = loss.backward()?;

    let eval_wq = |wq_cur: &[f64]| -> Result<f64> {
        let wq_t = Tensor::from_slice(wq_cur, (d_in, h * kd), dev)?;
        let q = x.matmul(&wq_t)?.reshape((b, s, h, kd))?;
        let k = x.matmul(wk.as_tensor())?.reshape((b, s, h, kd))?;
        let v = x.matmul(wv.as_tensor())?.reshape((b, s, h, vd))?;
        let (out, _) = gdn_scan(&q, &k, &v, &g, &beta, &state0, true)?;
        (out.sqr()?.sum_all()? * 0.5)?.to_scalar::<f64>()
    };

    let dwq_ana = grads
        .get(&wq)
        .expect("dWq present")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let eps = 1e-6f64;
    let mut wq_m = wq_v.clone();
    let mut dwq_num = vec![0.0f64; wq_v.len()];
    for i in 0..wq_v.len() {
        let orig = wq_m[i];
        wq_m[i] = orig + eps;
        let lp = eval_wq(&wq_m)?;
        wq_m[i] = orig - eps;
        let lm = eval_wq(&wq_m)?;
        wq_m[i] = orig;
        dwq_num[i] = (lp - lm) / (2.0 * eps);
    }
    let (ma, mr) = err_metrics(&dwq_ana, &dwq_num);
    assert!(
        ma < 1e-8 && mr < 1e-7,
        "upstream dWq mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
    );
    Ok(())
}

#[test]
fn gdn_scan_single_step_and_empty_seq_and_backend_trait() -> Result<()> {
    // Single-step S=1 finite diff check
    check_finite_diff_f64(
        "single_step_s1",
        det_vec_f64(2 * 3, 301, 0.5),
        det_vec_f64(2 * 3, 302, 0.5),
        det_vec_f64(2 * 4, 303, 0.5),
        vec![-0.2, -0.7],
        vec![0.3, 0.8],
        det_vec_f64(2 * 3 * 4, 304, 0.4),
        1,
        1,
        2,
        3,
        4,
        true,
        true,
        1e-8,
        1e-7,
    )?;

    // Empty sequence S=0: final_state == state0 and dstate0 == d_state_final
    let dev = &Device::Cpu;
    let q = Tensor::zeros((1, 0, 2, 3), DType::F32, dev)?;
    let k = Tensor::zeros((1, 0, 2, 3), DType::F32, dev)?;
    let v = Tensor::zeros((1, 0, 2, 4), DType::F32, dev)?;
    let g = Tensor::zeros((1, 0, 2), DType::F32, dev)?;
    let beta = Tensor::zeros((1, 0, 2), DType::F32, dev)?;
    let s0_data: Vec<f32> = (0..24).map(|i| (i as f32) * 0.1).collect();
    let s0 = Var::from_slice(&s0_data, (1, 2, 3, 4), dev)?;
    let (out, fs) = gdn_scan(&q, &k, &v, &g, &beta, s0.as_tensor(), true)?;
    assert_eq!(out.dims(), &[1, 0, 2, 4]);
    assert_eq!(fs.flatten_all()?.to_vec1::<f32>()?, s0_data);
    let grads = fs.sum_all()?.backward()?;
    let ds0 = grads
        .get(&s0)
        .expect("dstate0")
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(ds0, vec![1.0f32; 24]);

    // Custom GdnScanBackend trait instrumentation + inference no-track verification
    struct CountingBackend {
        fwd_calls: AtomicUsize,
        bwd_calls: AtomicUsize,
        saved_flag_count: AtomicUsize,
    }
    impl GdnScanBackend for CountingBackend {
        fn forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            g: &Tensor,
            beta: &Tensor,
            state0: &Tensor,
            apply_q_scale: bool,
            save_states: bool,
        ) -> Result<(Tensor, Tensor, Tensor)> {
            self.fwd_calls.fetch_add(1, Ordering::SeqCst);
            if save_states {
                self.saved_flag_count.fetch_add(1, Ordering::SeqCst);
            }
            CpuGdnScanBackend.forward(q, k, v, g, beta, state0, apply_q_scale, save_states)
        }
        fn backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            g: &Tensor,
            beta: &Tensor,
            state0: &Tensor,
            saved_states: &Tensor,
            d_out: Option<&Tensor>,
            d_state_final: Option<&Tensor>,
            apply_q_scale: bool,
        ) -> Result<GdnScanGrads> {
            self.bwd_calls.fetch_add(1, Ordering::SeqCst);
            gdn_scan_bwd(
                q,
                k,
                v,
                g,
                beta,
                state0,
                saved_states,
                d_out,
                d_state_final,
                apply_q_scale,
            )
        }
    }

    let backend = Arc::new(CountingBackend {
        fwd_calls: AtomicUsize::new(0),
        bwd_calls: AtomicUsize::new(0),
        saved_flag_count: AtomicUsize::new(0),
    });

    // Inference (no Var): save_states must be false and output must not track op.
    let qi = Tensor::ones((1, 2, 1, 3), DType::F32, dev)?;
    let ki = Tensor::ones((1, 2, 1, 3), DType::F32, dev)?;
    let vi = Tensor::ones((1, 2, 1, 3), DType::F32, dev)?;
    let gi = Tensor::zeros((1, 2, 1), DType::F32, dev)?;
    let bi = Tensor::ones((1, 2, 1), DType::F32, dev)?;
    let si = Tensor::zeros((1, 1, 3, 3), DType::F32, dev)?;
    let (oi, fsi) = gdn_scan_with_backend(backend.clone(), &qi, &ki, &vi, &gi, &bi, &si, true)?;
    assert!(!oi.track_op() && !fsi.track_op());
    assert_eq!(backend.fwd_calls.load(Ordering::SeqCst), 1);
    assert_eq!(backend.saved_flag_count.load(Ordering::SeqCst), 0);

    // Training (with Var): save_states must be true and backward must invoke backend.backward.
    let qv = Var::from_tensor(&qi)?;
    let (ot, _fst) = gdn_scan_with_backend(
        backend.clone(),
        qv.as_tensor(),
        &ki,
        &vi,
        &gi,
        &bi,
        &si,
        true,
    )?;
    assert!(ot.track_op());
    let grads = ot.sum_all()?.backward()?;
    assert!(grads.get(&qv).is_some());
    assert_eq!(backend.fwd_calls.load(Ordering::SeqCst), 2);
    assert_eq!(backend.saved_flag_count.load(Ordering::SeqCst), 1);
    assert_eq!(backend.bwd_calls.load(Ordering::SeqCst), 1);

    Ok(())
}
