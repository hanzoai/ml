//! Comprehensive unit, invariant, edge-case, and F64 central finite-difference gradient tests for:
//! 1. Differentiable Sparse MoE Top-K Routing (`moe_topk_route`) and Auxiliary Load-Balance Loss
//!    (`moe_load_balance_loss`, `moe_load_balance_loss_from_probs`).
//! 2. Differentiable Adaptive Computation Time (`act_step_accumulate`, `act_accumulate`).
//! 3. Differentiable Null-Space Orthogonal Projection (`project_nullspace`, `project_nullspace_bwd`).

use hanzo_ml::act::{act_accumulate, act_step_accumulate, ActState};
use hanzo_ml::moe::{
    moe_load_balance_loss, moe_load_balance_loss_from_probs, moe_topk_route, MoeRoutingNorm,
};
use hanzo_ml::nullspace::{
    project_nullspace, project_nullspace_bwd, project_nullspace_left, project_nullspace_right,
    NullspaceSide,
};
use hanzo_ml::{DType, Device, Result, Tensor, Var, D};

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
            let u = (z >> 11) as f64 / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut max_err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite(), "non-finite analytical value: {x}");
        assert!(y.is_finite(), "non-finite reference value: {y}");
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
        }
    }
    max_err
}

fn max_abs_err_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut max_err = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite(), "non-finite f32 value: {x}");
        assert!(y.is_finite(), "non-finite f32 value: {y}");
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
        }
    }
    max_err
}

fn frobenius_norm_f64(t: &Tensor) -> Result<f64> {
    let v = t.flatten_all()?.to_vec1::<f64>()?;
    Ok(v.iter().map(|x| x * x).sum::<f64>().sqrt())
}

fn frobenius_norm_f32(t: &Tensor) -> Result<f32> {
    let v = t.flatten_all()?.to_vec1::<f32>()?;
    Ok(v.iter().map(|x| x * x).sum::<f32>().sqrt())
}

fn central_finite_diff<F>(base: &[f64], eps: f64, mut eval: F) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let mut cur = base.to_vec();
    let mut grad = vec![0.0f64; base.len()];
    for i in 0..base.len() {
        let orig = cur[i];
        cur[i] = orig + eps;
        let lp = eval(&cur)?;
        cur[i] = orig - eps;
        let lm = eval(&cur)?;
        cur[i] = orig;
        grad[i] = (lp - lm) / (2.0 * eps);
    }
    Ok(grad)
}

/// Deterministic modified Gram-Schmidt orthonormal column basis `U` of shape `[rows, r]` in F64.
fn orthonormal_basis_f64(rows: usize, r: usize, seed: u64) -> Vec<f64> {
    assert!(r <= rows);
    let raw = det_vec_f64(rows * r, seed, 1.0);
    // Work column-major, then transpose to row-major [rows, r].
    let mut cols: Vec<Vec<f64>> = (0..r)
        .map(|c| {
            let mut col = vec![0.0f64; rows];
            for i in 0..rows {
                col[i] = raw[i * r + c] + if i == c { 1.5 } else { 0.0 };
            }
            col
        })
        .collect();

    for c in 0..r {
        // Two passes of modified Gram-Schmidt for machine-precision orthogonality.
        for _ in 0..2 {
            for prev in 0..c {
                let dot: f64 = cols[prev]
                    .iter()
                    .zip(cols[c].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                for i in 0..rows {
                    cols[c][i] -= dot * cols[prev][i];
                }
            }
        }
        let norm: f64 = cols[c].iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(norm > 1e-8, "degenerate column during Gram-Schmidt");
        for x in &mut cols[c] {
            *x /= norm;
        }
    }

    let mut out = vec![0.0f64; rows * r];
    for i in 0..rows {
        for c in 0..r {
            out[i * r + c] = cols[c][i];
        }
    }
    out
}

// =========================================================================
// 1. Sparse MoE Top-K Routing & Load-Balance Loss Tests
// =========================================================================

#[test]
fn moe_topk_route_gradcheck_f64_both_norms() -> Result<()> {
    let dev = &Device::Cpu;
    let (t, e, k) = (5, 6, 3);
    // Construct well-separated logits so eps=1e-6 cannot flip top-k membership.
    let mut logits_v = vec![0.0f64; t * e];
    let noise = det_vec_f64(t * e, 101, 0.15);
    for row in 0..t {
        for col in 0..e {
            let perm = (col + row * 2) % e;
            logits_v[row * e + col] = (perm as f64) * 0.45 + noise[row * e + col];
        }
    }
    let w_v = det_vec_f64(t * k, 202, 0.8);
    let w_t = Tensor::from_slice(&w_v, (t, k), dev)?;

    let mut topk_weights_ref = Vec::new();
    let mut topk_indices_ref = Vec::new();

    for norm in [MoeRoutingNorm::SoftmaxTopK, MoeRoutingNorm::SoftmaxRenorm] {
        let logits_var = Var::from_slice(&logits_v, (t, e), dev)?;
        let out = moe_topk_route(logits_var.as_tensor(), k, norm)?;
        assert_eq!(out.weights.dims(), &[t, k]);
        assert_eq!(out.indices.dims(), &[t, k]);
        assert_eq!(out.indices.dtype(), DType::U32);
        assert_eq!(out.probs.dims(), &[t, e]);

        // Simplex invariant: top-k weights sum to 1.0 per token.
        let sums = out.weights.sum(D::Minus1)?.to_vec1::<f64>()?;
        for s in sums {
            assert!((s - 1.0).abs() <= 1e-14, "weight sum != 1: {s}");
        }

        // Descending order invariant on selected logits.
        let idx_v = out.indices.flatten_all()?.to_vec1::<u32>()?;
        for row in 0..t {
            for j in 1..k {
                let prev_e = idx_v[row * k + j - 1] as usize;
                let cur_e = idx_v[row * k + j] as usize;
                assert!(
                    logits_v[row * e + prev_e] >= logits_v[row * e + cur_e],
                    "indices not sorted descending"
                );
            }
        }

        let w_flat = out.weights.flatten_all()?.to_vec1::<f64>()?;
        if topk_weights_ref.is_empty() {
            topk_weights_ref = w_flat;
            topk_indices_ref = idx_v;
        } else {
            assert_eq!(topk_indices_ref, idx_v);
            assert!(
                max_abs_err(&topk_weights_ref, &w_flat) <= 1e-14,
                "SoftmaxTopK and SoftmaxRenorm should match in F64"
            );
        }

        let loss = (&out.weights * &w_t)?.sum_all()?;
        let grads = loss.backward()?;
        let grad_ana = grads
            .get(&logits_var)
            .expect("d_logits")
            .flatten_all()?
            .to_vec1::<f64>()?;

        let grad_num = central_finite_diff(&logits_v, 1e-6, |xs| {
            let lt = Tensor::from_slice(xs, (t, e), dev)?;
            let o = moe_topk_route(&lt, k, norm)?;
            (&o.weights * &w_t)?.sum_all()?.to_scalar::<f64>()
        })?;

        let err = max_abs_err(&grad_ana, &grad_num);
        println!("moe_topk_route ({norm:?}) F64 finite-diff max_abs_err = {err:.3e}");
        assert!(
            err <= 1e-8,
            "moe_topk_route ({norm:?}) grad error {err} > 1e-8"
        );
    }

    Ok(())
}

#[test]
fn moe_topk_route_batched_3d_and_edges_k1_k_eq_e() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, s, e) = (2, 3, 4);
    let mut logits_v = vec![0.0f64; b * s * e];
    let noise = det_vec_f64(b * s * e, 303, 0.1);
    for row in 0..(b * s) {
        for col in 0..e {
            let perm = (col + row) % e;
            logits_v[row * e + col] = (perm as f64) * 0.6 + noise[row * e + col];
        }
    }

    // Edge case: k = 1 on batched 3D tensor [B, S, E].
    {
        let logits_var = Var::from_slice(&logits_v, (b, s, e), dev)?;
        let out = moe_topk_route(logits_var.as_tensor(), 1, MoeRoutingNorm::SoftmaxTopK)?;
        assert_eq!(out.weights.dims(), &[b, s, 1]);
        assert_eq!(out.indices.dims(), &[b, s, 1]);
        let wv = out.weights.flatten_all()?.to_vec1::<f64>()?;
        for w in wv {
            assert!((w - 1.0).abs() <= 1e-15);
        }
        let coeff = Tensor::from_vec(det_vec_f64(b * s, 304, 1.0), (b, s, 1), dev)?;
        let loss = (&out.weights * &coeff)?.sum_all()?;
        let grads = loss.backward()?;
        let g = grads
            .get(&logits_var)
            .expect("d_logits k=1")
            .flatten_all()?
            .to_vec1::<f64>()?;
        for v in g {
            assert!(
                v.abs() <= 1e-15,
                "k=1 normalized weight grad must be 0, got {v}"
            );
        }
    }

    // Edge case: k = E on batched 3D tensor [B, S, E] with F64 finite-diff.
    {
        let coeff_v = det_vec_f64(b * s * e, 305, 0.7);
        let coeff = Tensor::from_slice(&coeff_v, (b, s, e), dev)?;
        let logits_var = Var::from_slice(&logits_v, (b, s, e), dev)?;
        let out = moe_topk_route(logits_var.as_tensor(), e, MoeRoutingNorm::SoftmaxRenorm)?;
        assert_eq!(out.weights.dims(), &[b, s, e]);
        let loss = (&out.weights * &coeff)?.sum_all()?;
        let grads = loss.backward()?;
        let grad_ana = grads
            .get(&logits_var)
            .expect("d_logits k=E")
            .flatten_all()?
            .to_vec1::<f64>()?;
        let grad_num = central_finite_diff(&logits_v, 1e-6, |xs| {
            let lt = Tensor::from_slice(xs, (b, s, e), dev)?;
            let o = moe_topk_route(&lt, e, MoeRoutingNorm::SoftmaxRenorm)?;
            (&o.weights * &coeff)?.sum_all()?.to_scalar::<f64>()
        })?;
        let err = max_abs_err(&grad_ana, &grad_num);
        println!("moe_topk_route 3D (k=E) F64 finite-diff max_abs_err = {err:.3e}");
        assert!(err <= 1e-8, "k=E 3D grad error {err} > 1e-8");
    }

    // 1D [E] input and non-contiguous transposed [T, E] input.
    {
        let logits_1d = Var::from_slice(&[0.2f64, 1.5, -0.3, 0.8], (4,), dev)?;
        let out = moe_topk_route(logits_1d.as_tensor(), 2, MoeRoutingNorm::SoftmaxTopK)?;
        assert_eq!(out.weights.dims(), &[2]);
        assert_eq!(out.indices.to_vec1::<u32>()?, vec![1, 3]);

        let raw = Var::from_slice(&logits_v[..8], (4, 2), dev)?;
        let transposed = raw.as_tensor().t()?; // non-contiguous [2, 4]
        let out_t = moe_topk_route(&transposed, 2, MoeRoutingNorm::SoftmaxTopK)?;
        assert_eq!(out_t.weights.dims(), &[2, 2]);
        let grads = out_t.weights.sum_all()?.backward()?;
        assert!(grads.get(&raw).is_some());
    }

    Ok(())
}

#[test]
fn moe_load_balance_loss_invariants_and_gradcheck_f64() -> Result<()> {
    let dev = &Device::Cpu;

    // Invariant 1: Perfectly uniform logits + balanced routing => L_bal == 1.0 for k=1, 2, E.
    for (e, k) in [(4usize, 1usize), (4, 2), (4, 4)] {
        let n = e;
        let logits = Tensor::zeros((n, e), DType::F64, dev)?;
        let mut idx_v = Vec::with_capacity(n * k);
        for tok in 0..n {
            for j in 0..k {
                idx_v.push(((tok + j) % e) as u32);
            }
        }
        let indices = Tensor::from_vec(idx_v, (n, k), dev)?;
        let loss = moe_load_balance_loss(&logits, &indices)?.to_scalar::<f64>()?;
        assert!(
            (loss - 1.0).abs() <= 1e-14,
            "uniform routing (E={e}, k={k}) must give L_bal=1.0, got {loss}"
        );
    }

    // Invariant 2: Collapsed routing (all tokens pick expert 0 with high probability) => L_bal -> E.
    {
        let (n, e) = (4, 4);
        let mut lv = vec![-20.0f64; n * e];
        for tok in 0..n {
            lv[tok * e] = 20.0;
        }
        let logits = Tensor::from_vec(lv, (n, e), dev)?;
        let out = moe_topk_route(&logits, 1, MoeRoutingNorm::SoftmaxTopK)?;
        let loss = moe_load_balance_loss(&logits, &out.indices)?.to_scalar::<f64>()?;
        assert!(
            (loss - e as f64).abs() <= 1e-12,
            "collapsed routing must yield L_bal ~= E={e}, got {loss}"
        );
    }

    // F64 finite-difference gradient check across k=1, k=2 (batched 3D), k=E, and joint loss.
    let (b, s, e) = (2, 3, 5);
    let n = b * s;
    let mut logits_v = vec![0.0f64; n * e];
    let noise = det_vec_f64(n * e, 404, 0.25);
    for tok in 0..n {
        for col in 0..e {
            // Bias expert 0 and 1 so load is deliberately imbalanced (non-zero gradient!).
            let bias = match col {
                0 => 1.4,
                1 => 0.8,
                _ => -0.3 * (col as f64),
            };
            logits_v[tok * e + col] = bias + noise[tok * e + col];
        }
    }

    for k in [1usize, 2, e] {
        let logits_var = Var::from_slice(&logits_v, (b, s, e), dev)?;
        let routed = moe_topk_route(logits_var.as_tensor(), k, MoeRoutingNorm::SoftmaxTopK)?;
        let loss_from_probs = moe_load_balance_loss_from_probs(&routed.probs, &routed.indices)?;
        let loss_direct = moe_load_balance_loss(logits_var.as_tensor(), &routed.indices)?;
        assert!(
            (loss_from_probs.to_scalar::<f64>()? - loss_direct.to_scalar::<f64>()?).abs() <= 1e-15
        );

        let grads = loss_direct.backward()?;
        let grad_ana = grads
            .get(&logits_var)
            .expect("d_logits_bal")
            .flatten_all()?
            .to_vec1::<f64>()?;

        // Compare against exact analytical closed-form gradient:
        // dL/dz_{t,e} = (E / N) * p_{t,e} * (f_e - sum_{e'} p_{t,e'} f_{e'})
        let idx_v = routed.indices.flatten_all()?.to_vec1::<u32>()?;
        let probs_v = routed.probs.flatten_all()?.to_vec1::<f64>()?;
        let mut f_vec = vec![0.0f64; e];
        for &idx in &idx_v {
            f_vec[idx as usize] += 1.0 / ((n * k) as f64);
        }
        let mut grad_closed = vec![0.0f64; n * e];
        for tok in 0..n {
            let mut dot_pf = 0.0f64;
            for col in 0..e {
                dot_pf += probs_v[tok * e + col] * f_vec[col];
            }
            for col in 0..e {
                grad_closed[tok * e + col] =
                    ((e as f64) / (n as f64)) * probs_v[tok * e + col] * (f_vec[col] - dot_pf);
            }
        }
        assert!(
            max_abs_err(&grad_ana, &grad_closed) <= 1e-14,
            "autograd vs closed-form mismatch for k={k}"
        );

        // Central finite-difference check holding discrete indices fixed (smooth away from ties).
        let indices_fixed = routed.indices.clone();
        let grad_num = central_finite_diff(&logits_v, 1e-6, |xs| {
            let lt = Tensor::from_slice(xs, (b, s, e), dev)?;
            moe_load_balance_loss(&lt, &indices_fixed)?.to_scalar::<f64>()
        })?;
        let err = max_abs_err(&grad_ana, &grad_num);
        println!("moe_load_balance_loss 3D (k={k}) F64 finite-diff max_abs_err = {err:.3e}");
        assert!(
            err <= 1e-8,
            "moe_load_balance_loss (k={k}) grad err {err} > 1e-8"
        );

        if k == e {
            // For k = E, f_e = 1/E identically => L_bal = 1.0 and gradient is identically 0.
            let max_g = grad_ana.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            assert!(
                max_g <= 1e-14,
                "k=E load-balance grad must be 0, got {max_g}"
            );
        }
    }

    // Joint loss: dispatch weights + 0.1 * load_balance_loss with F64 finite-diff.
    {
        let k = 2;
        let coeff_v = det_vec_f64(n * k, 405, 0.9);
        let coeff = Tensor::from_slice(&coeff_v, (b, s, k), dev)?;
        let logits_var = Var::from_slice(&logits_v, (b, s, e), dev)?;
        let routed = moe_topk_route(logits_var.as_tensor(), k, MoeRoutingNorm::SoftmaxTopK)?;
        let l_disp = (&routed.weights * &coeff)?.sum_all()?;
        let l_bal = moe_load_balance_loss_from_probs(&routed.probs, &routed.indices)?;
        let total = (&l_disp + (&l_bal * 0.1)?)?;
        let grads = total.backward()?;
        let grad_ana = grads
            .get(&logits_var)
            .expect("d_logits_joint")
            .flatten_all()?
            .to_vec1::<f64>()?;

        let grad_num = central_finite_diff(&logits_v, 1e-6, |xs| {
            let lt = Tensor::from_slice(xs, (b, s, e), dev)?;
            let r = moe_topk_route(&lt, k, MoeRoutingNorm::SoftmaxTopK)?;
            let ld = (&r.weights * &coeff)?.sum_all()?;
            let lb = moe_load_balance_loss_from_probs(&r.probs, &r.indices)?;
            (&ld + (&lb * 0.1)?)?.to_scalar::<f64>()
        })?;
        let err = max_abs_err(&grad_ana, &grad_num);
        println!("moe joint (route + 0.1*bal) F64 finite-diff max_abs_err = {err:.3e}");
        assert!(err <= 1e-8, "joint moe grad err {err} > 1e-8");
    }

    // F32 forward/backward sanity & error validation.
    {
        let logits_f32: Vec<f32> = logits_v.iter().map(|&x| x as f32).collect();
        let lv = Var::from_slice(&logits_f32, (b, s, e), dev)?;
        let r = moe_topk_route(lv.as_tensor(), 2, MoeRoutingNorm::SoftmaxRenorm)?;
        let lb = moe_load_balance_loss_from_probs(&r.probs, &r.indices)?;
        assert_eq!(r.weights.dtype(), DType::F32);
        assert_eq!(lb.dtype(), DType::F32);
        let grads = lb.backward()?;
        assert_eq!(grads.get(&lv).expect("f32 grad").dims(), &[b, s, e]);

        // Invalid k=0, k>E, scalar input.
        assert!(moe_topk_route(lv.as_tensor(), 0, MoeRoutingNorm::SoftmaxTopK).is_err());
        assert!(moe_topk_route(lv.as_tensor(), e + 1, MoeRoutingNorm::SoftmaxTopK).is_err());
        let scalar = Tensor::new(1.0f32, dev)?;
        assert!(moe_topk_route(&scalar, 1, MoeRoutingNorm::SoftmaxTopK).is_err());
    }

    Ok(())
}

// =========================================================================
// 2. Adaptive Computation Time (ACT) Halting Accumulator Tests
// =========================================================================

#[test]
fn act_single_step_halting_invariants_and_gradcheck_f64() -> Result<()> {
    let dev = &Device::Cpu;
    let (t_steps, b, d) = (3, 2, 4);
    let threshold = 0.99;

    // All tokens halt immediately on step 0 (p_0 = 0.995 >= 0.99).
    let h_v = det_vec_f64(t_steps * b * d, 501, 0.7);
    let p_v = vec![
        0.995, 0.996, // step 0: both halt immediately
        0.40, 0.50, // step 1: already halted
        0.30, 0.60, // step 2: already halted
    ];
    let w_v = det_vec_f64(b * d, 502, 0.8);
    let w_t = Tensor::from_slice(&w_v, (b, d), dev)?;

    let h_var = Var::from_slice(&h_v, (t_steps, b, d), dev)?;
    let p_var = Var::from_slice(&p_v, (t_steps, b), dev)?;

    let out = act_accumulate(h_var.as_tensor(), p_var.as_tensor(), threshold)?;
    assert_eq!(out.output.dims(), &[b, d]);
    assert_eq!(out.step_weights.dims(), &[t_steps, b]);

    // Exact invariants for single-step halting:
    // N = 1, R = 1 - 0 = 1, ponder_cost = 2, w_0 = 1, w_1 = 0, w_2 = 0, output == h_0.
    assert_eq!(out.n_updates.to_vec1::<f64>()?, vec![1.0, 1.0]);
    assert_eq!(out.remainders.to_vec1::<f64>()?, vec![1.0, 1.0]);
    assert_eq!(out.ponder_cost.to_vec1::<f64>()?, vec![2.0, 2.0]);
    assert_eq!(out.halting_prob.to_vec1::<f64>()?, vec![1.0, 1.0]);
    assert_eq!(
        out.step_weights.flatten_all()?.to_vec1::<f64>()?,
        vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    );
    let out_v = out.output.flatten_all()?.to_vec1::<f64>()?;
    assert!(max_abs_err(&out_v, &h_v[..b * d]) <= 1e-15);

    // Verify all_halted() early-exit on step 0 via online act_step_accumulate.
    let state0 = ActState::zeros((b, d), DType::F64, dev)?;
    assert!(!state0.all_halted()?);
    let h0 = h_var.as_tensor().narrow(0, 0, 1)?.squeeze(0)?;
    let p0 = p_var.as_tensor().narrow(0, 0, 1)?.squeeze(0)?;
    let step0 = act_step_accumulate(&state0, &h0, &p0, threshold, false)?;
    assert!(step0.state.all_halted()?);

    // Finite-difference check on combined loss.
    let loss = ((&out.output * &w_t)?.sum_all()? + (out.ponder_cost.sum_all()? * 0.25)?)?;
    let grads = loss.backward()?;
    let dh_ana = grads
        .get(&h_var)
        .expect("dH")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let dp_ana = grads
        .get(&p_var)
        .expect("dP")
        .flatten_all()?
        .to_vec1::<f64>()?;

    let dh_num = central_finite_diff(&h_v, 1e-6, |hs| {
        let ht = Tensor::from_slice(hs, (t_steps, b, d), dev)?;
        let pt = Tensor::from_slice(&p_v, (t_steps, b), dev)?;
        let o = act_accumulate(&ht, &pt, threshold)?;
        ((&o.output * &w_t)?.sum_all()? + (o.ponder_cost.sum_all()? * 0.25)?)?.to_scalar::<f64>()
    })?;
    let dp_num = central_finite_diff(&p_v, 1e-6, |ps| {
        let ht = Tensor::from_slice(&h_v, (t_steps, b, d), dev)?;
        let pt = Tensor::from_slice(ps, (t_steps, b), dev)?;
        let o = act_accumulate(&ht, &pt, threshold)?;
        ((&o.output * &w_t)?.sum_all()? + (o.ponder_cost.sum_all()? * 0.25)?)?.to_scalar::<f64>()
    })?;

    let err_h = max_abs_err(&dh_ana, &dh_num);
    let err_p = max_abs_err(&dp_ana, &dp_num);
    println!("act single-step F64 finite-diff max_abs_err: dH={err_h:.3e}, dP={err_p:.3e}");
    assert!(err_h <= 1e-8 && err_p <= 1e-8);

    Ok(())
}

#[test]
fn act_multistep_heterogeneous_batched_3d_gradcheck_f64() -> Result<()> {
    let dev = &Device::Cpu;
    // Batched 3D states [T, B, S, D] with 4 tokens halting at steps:
    //   tok(0,0): step 0 (p_0 = 0.995)            -> N=1, R=1.00
    //   tok(0,1): step 1 (p_0 = 0.60, p_1 = 0.45) -> N=2, R=0.40
    //   tok(1,0): step 2 (p_0 = 0.30, p_1 = 0.35, p_2 = 0.40) -> N=3, R=0.35
    //   tok(1,1): forced last step 3 (0.20+0.25+0.15 = 0.60 < 0.99) -> N=4, R=0.40
    let (t_steps, b, s, d) = (4, 2, 2, 3);
    let threshold = 0.99;

    let h_v = det_vec_f64(t_steps * b * s * d, 601, 0.75);
    let p_v = vec![
        // t = 0
        0.995, 0.60, 0.30, 0.20, //
        // t = 1
        0.50, 0.45, 0.35, 0.25, //
        // t = 2
        0.40, 0.30, 0.40, 0.15, //
        // t = 3 (last step)
        0.20, 0.20, 0.20, 0.10, //
    ];
    let w_v = det_vec_f64(b * s * d, 602, 0.85);
    let w_t = Tensor::from_slice(&w_v, (b, s, d), dev)?;
    let tau = 0.3;

    let h_var = Var::from_slice(&h_v, (t_steps, b, s, d), dev)?;
    let p_var = Var::from_slice(&p_v, (t_steps, b, s), dev)?;

    let out = act_accumulate(h_var.as_tensor(), p_var.as_tensor(), threshold)?;

    // Check exact step counts N, remainders R, ponder costs N + R, and simplex sum == 1.
    let n_v = out.n_updates.flatten_all()?.to_vec1::<f64>()?;
    let r_v = out.remainders.flatten_all()?.to_vec1::<f64>()?;
    let pc_v = out.ponder_cost.flatten_all()?.to_vec1::<f64>()?;
    let hp_v = out.halting_prob.flatten_all()?.to_vec1::<f64>()?;
    let w_sum = out.step_weights.sum(0)?.flatten_all()?.to_vec1::<f64>()?;

    assert_eq!(n_v, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(max_abs_err(&r_v, &[1.0, 0.40, 0.35, 0.40]) <= 1e-14);
    assert!(max_abs_err(&pc_v, &[2.0, 2.40, 3.35, 4.40]) <= 1e-14);
    assert!(max_abs_err(&hp_v, &[1.0, 1.0, 1.0, 1.0]) <= 1e-14);
    assert!(max_abs_err(&w_sum, &[1.0, 1.0, 1.0, 1.0]) <= 1e-14);

    // Combined loss = <W, output> + tau * sum(ponder_cost).
    let loss = ((&out.output * &w_t)?.sum_all()? + (out.ponder_cost.sum_all()? * tau)?)?;
    let grads = loss.backward()?;
    let dh_ana = grads
        .get(&h_var)
        .expect("dH")
        .flatten_all()?
        .to_vec1::<f64>()?;
    let dp_ana = grads
        .get(&p_var)
        .expect("dP")
        .flatten_all()?
        .to_vec1::<f64>()?;

    let dh_num = central_finite_diff(&h_v, 1e-6, |hs| {
        let ht = Tensor::from_slice(hs, (t_steps, b, s, d), dev)?;
        let pt = Tensor::from_slice(&p_v, (t_steps, b, s), dev)?;
        let o = act_accumulate(&ht, &pt, threshold)?;
        ((&o.output * &w_t)?.sum_all()? + (o.ponder_cost.sum_all()? * tau)?)?.to_scalar::<f64>()
    })?;
    let dp_num = central_finite_diff(&p_v, 1e-6, |ps| {
        let ht = Tensor::from_slice(&h_v, (t_steps, b, s, d), dev)?;
        let pt = Tensor::from_slice(ps, (t_steps, b, s), dev)?;
        let o = act_accumulate(&ht, &pt, threshold)?;
        ((&o.output * &w_t)?.sum_all()? + (o.ponder_cost.sum_all()? * tau)?)?.to_scalar::<f64>()
    })?;

    let err_h = max_abs_err(&dh_ana, &dh_num);
    let err_p = max_abs_err(&dp_ana, &dp_num);
    println!("act multi-step 3D F64 finite-diff max_abs_err: dH={err_h:.3e}, dP={err_p:.3e}");
    assert!(err_h <= 1e-8, "ACT dH err {err_h} > 1e-8");
    assert!(err_p <= 1e-8, "ACT dP err {err_p} > 1e-8");

    // Verify online act_step_accumulate matches act_accumulate bit-for-bit on forward & gradients.
    let mut state = ActState::zeros((b, s, d), DType::F64, dev)?;
    let mut step_h_vars = Vec::new();
    let mut step_p_vars = Vec::new();
    for t in 0..t_steps {
        let hv = Var::from_slice(&h_v[t * b * s * d..(t + 1) * b * s * d], (b, s, d), dev)?;
        let pv = Var::from_slice(&p_v[t * b * s..(t + 1) * b * s], (b, s), dev)?;
        let so = act_step_accumulate(
            &state,
            hv.as_tensor(),
            pv.as_tensor(),
            threshold,
            t + 1 == t_steps,
        )?;
        state = so.state;
        step_h_vars.push(hv);
        step_p_vars.push(pv);
    }
    assert!(state.all_halted()?);
    let online_loss =
        ((&state.accumulated_state * &w_t)?.sum_all()? + (state.ponder_cost()?.sum_all()? * tau)?)?;
    assert!((online_loss.to_scalar::<f64>()? - loss.to_scalar::<f64>()?).abs() <= 1e-14);
    let online_grads = online_loss.backward()?;
    for t in 0..t_steps {
        let gh = online_grads
            .get(&step_h_vars[t])
            .expect("online dH")
            .flatten_all()?
            .to_vec1::<f64>()?;
        let gp = online_grads
            .get(&step_p_vars[t])
            .expect("online dP")
            .flatten_all()?
            .to_vec1::<f64>()?;
        assert!(max_abs_err(&gh, &dh_ana[t * b * s * d..(t + 1) * b * s * d]) <= 1e-14);
        assert!(max_abs_err(&gp, &dp_ana[t * b * s..(t + 1) * b * s]) <= 1e-14);
    }

    // Also test 0-D scalar token ([D], []) and F32 dtype + validation errors.
    {
        let h_1d = Var::from_slice(&[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), dev)?;
        let p_1d = Var::from_slice(&[0.3f64, 0.8], (2,), dev)?;
        let o = act_accumulate(h_1d.as_tensor(), p_1d.as_tensor(), 0.99)?;
        assert_eq!(o.output.dims(), &[3]);
        assert_eq!(o.ponder_cost.dims(), &[] as &[usize]);
        assert!((o.ponder_cost.to_scalar::<f64>()? - 2.7).abs() <= 1e-14);

        let h_f32: Vec<f32> = h_v.iter().map(|&x| x as f32).collect();
        let p_f32: Vec<f32> = p_v.iter().map(|&x| x as f32).collect();
        let hv = Var::from_slice(&h_f32, (t_steps, b, s, d), dev)?;
        let pv = Var::from_slice(&p_f32, (t_steps, b, s), dev)?;
        let o32 = act_accumulate(hv.as_tensor(), pv.as_tensor(), 0.99)?;
        let g32 = (o32.output.sum_all()? + o32.ponder_cost.sum_all()?)?.backward()?;
        assert!(g32.get(&hv).is_some() && g32.get(&pv).is_some());

        // Validation errors: invalid threshold.
        assert!(act_accumulate(hv.as_tensor(), pv.as_tensor(), 0.0).is_err());
        assert!(act_accumulate(hv.as_tensor(), pv.as_tensor(), 1.1).is_err());
    }

    Ok(())
}

// =========================================================================
// 3. Null-Space Orthogonal Projection (`project_nullspace`) Tests
// =========================================================================

#[test]
fn project_nullspace_invariants_f64_and_f32() -> Result<()> {
    let dev = &Device::Cpu;
    let (m, n, r) = (6, 8, 3);

    // ---- Right projection F64: Δ ∈ R^{m×n}, U ∈ R^{n×r} ----
    let delta_v = det_vec_f64(m * n, 701, 1.2);
    let u_right_v = orthonormal_basis_f64(n, r, 702);
    let delta = Tensor::from_slice(&delta_v, (m, n), dev)?;
    let u_right = Tensor::from_slice(&u_right_v, (n, r), dev)?;

    // Confirm basis is orthonormal: ||U^T U - I||_F <= 1e-14.
    let gram_r = u_right.t()?.matmul(&u_right)?;
    let eye_r = Tensor::eye(r, DType::F64, dev)?;
    assert!(frobenius_norm_f64(&(gram_r - eye_r)?)? <= 1e-14);

    let proj_r = project_nullspace_right(&delta, &u_right)?;
    // Orthogonality invariant: ||Δ_proj U||_F <= 1e-12.
    let ortho_r_f64 = frobenius_norm_f64(&proj_r.matmul(&u_right)?)?;
    // Idempotency invariant: ||P(P(Δ)) - P(Δ)||_F <= 1e-12.
    let proj_r2 = project_nullspace(&proj_r, &u_right, NullspaceSide::Right)?;
    let idemp_r_f64 = frobenius_norm_f64(&(&proj_r2 - &proj_r)?)?;
    // Self-adjointness: <P(A), B> == <A, P(B)>.
    let other = Tensor::from_vec(det_vec_f64(m * n, 703, 1.0), (m, n), dev)?;
    let lhs_ip = (&proj_r * &other)?.sum_all()?.to_scalar::<f64>()?;
    let rhs_ip = (&delta * &project_nullspace_right(&other, &u_right)?)?
        .sum_all()?
        .to_scalar::<f64>()?;
    assert!((lhs_ip - rhs_ip).abs() <= 1e-12);
    println!(
        "project_nullspace Right F64: ||Δ_proj U||_F={ortho_r_f64:.3e}, idemp={idemp_r_f64:.3e}"
    );
    assert!(ortho_r_f64 <= 1e-12);
    assert!(idemp_r_f64 <= 1e-12);

    // ---- Left projection F64: Δ ∈ R^{m×n}, U ∈ R^{m×r} ----
    let u_left_v = orthonormal_basis_f64(m, r, 704);
    let u_left = Tensor::from_slice(&u_left_v, (m, r), dev)?;
    let proj_l = project_nullspace_left(&delta, &u_left)?;
    let ortho_l_f64 = frobenius_norm_f64(&u_left.t()?.matmul(&proj_l)?)?;
    let proj_l2 = project_nullspace(&proj_l, &u_left, NullspaceSide::Left)?;
    let idemp_l_f64 = frobenius_norm_f64(&(&proj_l2 - &proj_l)?)?;
    println!(
        "project_nullspace Left  F64: ||U^T Δ_proj||_F={ortho_l_f64:.3e}, idemp={idemp_l_f64:.3e}"
    );
    assert!(ortho_l_f64 <= 1e-12);
    assert!(idemp_l_f64 <= 1e-12);

    // ---- F32 orthogonality & idempotency invariants (<= 1e-5) ----
    let delta_f32 = delta.to_dtype(DType::F32)?;
    let u_right_f32 = u_right.to_dtype(DType::F32)?;
    let u_left_f32 = u_left.to_dtype(DType::F32)?;

    let proj_r_32 = project_nullspace_right(&delta_f32, &u_right_f32)?;
    let ortho_r_f32 = frobenius_norm_f32(&proj_r_32.matmul(&u_right_f32)?)?;
    let idemp_r_f32 =
        frobenius_norm_f32(&(&project_nullspace_right(&proj_r_32, &u_right_f32)? - &proj_r_32)?)?;
    println!(
        "project_nullspace Right F32: ||Δ_proj U||_F={ortho_r_f32:.3e}, idemp={idemp_r_f32:.3e}"
    );
    assert!(ortho_r_f32 <= 1e-5);
    assert!(idemp_r_f32 <= 1e-5);

    let proj_l_32 = project_nullspace_left(&delta_f32, &u_left_f32)?;
    let ortho_l_f32 = frobenius_norm_f32(&u_left_f32.t()?.matmul(&proj_l_32)?)?;
    let idemp_l_f32 =
        frobenius_norm_f32(&(&project_nullspace_left(&proj_l_32, &u_left_f32)? - &proj_l_32)?)?;
    println!(
        "project_nullspace Left  F32: ||U^T Δ_proj||_F={ortho_l_f32:.3e}, idemp={idemp_l_f32:.3e}"
    );
    assert!(ortho_l_f32 <= 1e-5);
    assert!(idemp_l_f32 <= 1e-5);

    // Check F32 vs F64 accuracy.
    let proj_r_32_v = proj_r_32.flatten_all()?.to_vec1::<f32>()?;
    let proj_r_64_as_32: Vec<f32> = proj_r
        .flatten_all()?
        .to_vec1::<f64>()?
        .into_iter()
        .map(|x| x as f32)
        .collect();
    assert!(max_abs_err_f32(&proj_r_32_v, &proj_r_64_as_32) <= 1e-5);

    Ok(())
}

#[test]
fn project_nullspace_edges_r0_full_rank_and_batched_3d() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, m, n, r) = (2, 4, 5, 2);

    // Edge case 1: r = 0 (empty anchor basis -> exact identity + exact gradient dΔ = G).
    {
        let delta_v = det_vec_f64(m * n, 801, 1.0);
        let w_v = det_vec_f64(m * n, 802, 0.9);
        let delta_var = Var::from_slice(&delta_v, (m, n), dev)?;
        let w_t = Tensor::from_slice(&w_v, (m, n), dev)?;

        let u_empty_r = Tensor::zeros((n, 0), DType::F64, dev)?;
        let proj_r = project_nullspace(&delta_var.as_tensor(), &u_empty_r, NullspaceSide::Right)?;
        assert_eq!(proj_r.flatten_all()?.to_vec1::<f64>()?, delta_v);
        let grads = (&proj_r * &w_t)?.sum_all()?.backward()?;
        assert_eq!(
            grads
                .get(&delta_var)
                .expect("d_delta r=0")
                .flatten_all()?
                .to_vec1::<f64>()?,
            w_v
        );

        let u_empty_l = Tensor::zeros((m, 0), DType::F64, dev)?;
        let proj_l = project_nullspace(&delta_var.as_tensor(), &u_empty_l, NullspaceSide::Left)?;
        assert_eq!(proj_l.flatten_all()?.to_vec1::<f64>()?, delta_v);

        let bwd = project_nullspace_bwd(
            delta_var.as_tensor(),
            &u_empty_r,
            &w_t,
            NullspaceSide::Right,
        )?;
        assert_eq!(bwd.d_delta.flatten_all()?.to_vec1::<f64>()?, w_v);
        assert_eq!(bwd.d_basis.dims(), &[n, 0]);
    }

    // Edge case 2: r = n (Right full-rank) and r = m (Left full-rank) -> zero projection & zero dΔ.
    {
        let delta_v = det_vec_f64(m * n, 803, 1.0);
        let w_v = det_vec_f64(m * n, 804, 1.0);
        let delta_var = Var::from_slice(&delta_v, (m, n), dev)?;
        let w_t = Tensor::from_slice(&w_v, (m, n), dev)?;

        let u_full_r = Tensor::from_vec(orthonormal_basis_f64(n, n, 805), (n, n), dev)?;
        let proj_r = project_nullspace_right(delta_var.as_tensor(), &u_full_r)?;
        assert!(frobenius_norm_f64(&proj_r)? <= 1e-12);
        let grads_r = (&proj_r * &w_t)?.sum_all()?.backward()?;
        assert!(frobenius_norm_f64(grads_r.get(&delta_var).expect("d_delta full r"))? <= 1e-12);

        let u_full_l = Tensor::from_vec(orthonormal_basis_f64(m, m, 806), (m, m), dev)?;
        let proj_l = project_nullspace_left(delta_var.as_tensor(), &u_full_l)?;
        assert!(frobenius_norm_f64(&proj_l)? <= 1e-12);
        let grads_l = (&proj_l * &w_t)?.sum_all()?.backward()?;
        assert!(frobenius_norm_f64(grads_l.get(&delta_var).expect("d_delta full l"))? <= 1e-12);
    }

    // Edge case 3: Batched 3D [B, m, n] with shared 2D basis AND per-batch 3D basis.
    {
        let delta_v = det_vec_f64(b * m * n, 807, 1.0);
        let delta = Tensor::from_slice(&delta_v, (b, m, n), dev)?;

        // Shared 2D Right basis [n, r]
        let u_shared_r = Tensor::from_vec(orthonormal_basis_f64(n, r, 808), (n, r), dev)?;
        let pr_shared = project_nullspace_right(&delta, &u_shared_r)?;
        assert_eq!(pr_shared.dims(), &[b, m, n]);
        for bi in 0..b {
            let slice = pr_shared.narrow(0, bi, 1)?.squeeze(0)?;
            assert!(frobenius_norm_f64(&slice.matmul(&u_shared_r)?)? <= 1e-12);
        }

        // Shared 2D Left basis [m, r]
        let u_shared_l = Tensor::from_vec(orthonormal_basis_f64(m, r, 809), (m, r), dev)?;
        let pl_shared = project_nullspace_left(&delta, &u_shared_l)?;
        assert_eq!(pl_shared.dims(), &[b, m, n]);
        for bi in 0..b {
            let slice = pl_shared.narrow(0, bi, 1)?.squeeze(0)?;
            assert!(frobenius_norm_f64(&u_shared_l.t()?.matmul(&slice)?)? <= 1e-12);
        }

        // Per-batch 3D Right basis [B, n, r]
        let mut u_batched_v = orthonormal_basis_f64(n, r, 810);
        u_batched_v.extend(orthonormal_basis_f64(n, r, 811));
        let u_batched_r = Tensor::from_vec(u_batched_v, (b, n, r), dev)?;
        let pr_batched = project_nullspace_right(&delta, &u_batched_r)?;
        assert!(frobenius_norm_f64(&pr_batched.matmul(&u_batched_r)?)? <= 1e-12);

        // Non-contiguous transposed delta [n, m].t() -> [m, n]
        let raw = Tensor::from_vec(det_vec_f64(n * m, 812, 1.0), (n, m), dev)?;
        let delta_t = raw.t()?;
        let pr_t = project_nullspace_right(&delta_t, &u_shared_r)?;
        assert!(frobenius_norm_f64(&pr_t.matmul(&u_shared_r)?)? <= 1e-12);

        // Validation error cases: r > dim, wrong row dim, rank < 2.
        let bad_rank = Tensor::zeros((n, n + 1), DType::F64, dev)?;
        assert!(project_nullspace_right(&delta, &bad_rank).is_err());
        let bad_dim = Tensor::zeros((n + 1, r), DType::F64, dev)?;
        assert!(project_nullspace_right(&delta, &bad_dim).is_err());
        let bad_1d = Tensor::zeros((n,), DType::F64, dev)?;
        assert!(project_nullspace_right(&bad_1d, &u_shared_r).is_err());
    }

    Ok(())
}

#[test]
fn project_nullspace_gradcheck_f64_all_modes() -> Result<()> {
    let dev = &Device::Cpu;
    let eps = 1e-6;

    // Test 1: 2D Right & Left (gradients w.r.t. both delta and basis U).
    {
        let (m, n, r) = (4, 5, 2);
        let delta_v = det_vec_f64(m * n, 901, 0.8);
        let w_v = det_vec_f64(m * n, 902, 0.9);
        let w_t = Tensor::from_slice(&w_v, (m, n), dev)?;

        for (side, u_rows, seed) in [
            (NullspaceSide::Right, n, 903u64),
            (NullspaceSide::Left, m, 904u64),
        ] {
            let u_v = orthonormal_basis_f64(u_rows, r, seed);
            let d_var = Var::from_slice(&delta_v, (m, n), dev)?;
            let u_var = Var::from_slice(&u_v, (u_rows, r), dev)?;

            let proj = project_nullspace(d_var.as_tensor(), u_var.as_tensor(), side)?;
            let loss = (&proj * &w_t)?.sum_all()?;
            let grads = loss.backward()?;
            let dd_ana = grads
                .get(&d_var)
                .expect("dDelta")
                .flatten_all()?
                .to_vec1::<f64>()?;
            let du_ana = grads
                .get(&u_var)
                .expect("dU")
                .flatten_all()?
                .to_vec1::<f64>()?;

            // Standalone analytical backward must match autograd to machine precision.
            let standalone =
                project_nullspace_bwd(d_var.as_tensor(), u_var.as_tensor(), &w_t, side)?;
            assert!(
                max_abs_err(
                    &dd_ana,
                    &standalone.d_delta.flatten_all()?.to_vec1::<f64>()?
                ) <= 1e-13
            );
            assert!(
                max_abs_err(
                    &du_ana,
                    &standalone.d_basis.flatten_all()?.to_vec1::<f64>()?
                ) <= 1e-13
            );

            let dd_num = central_finite_diff(&delta_v, eps, |ds| {
                let dt = Tensor::from_slice(ds, (m, n), dev)?;
                let ut = Tensor::from_slice(&u_v, (u_rows, r), dev)?;
                (&project_nullspace(&dt, &ut, side)? * &w_t)?
                    .sum_all()?
                    .to_scalar::<f64>()
            })?;
            let du_num = central_finite_diff(&u_v, eps, |us| {
                let dt = Tensor::from_slice(&delta_v, (m, n), dev)?;
                let ut = Tensor::from_slice(us, (u_rows, r), dev)?;
                (&project_nullspace(&dt, &ut, side)? * &w_t)?
                    .sum_all()?
                    .to_scalar::<f64>()
            })?;

            let err_d = max_abs_err(&dd_ana, &dd_num);
            let err_u = max_abs_err(&du_ana, &du_num);
            println!(
                "project_nullspace 2D ({side:?}) F64 finite-diff max_abs_err: dDelta={err_d:.3e}, dU={err_u:.3e}"
            );
            assert!(err_d <= 1e-9, "2D {side:?} dDelta err {err_d} > 1e-9");
            assert!(err_u <= 1e-9, "2D {side:?} dU err {err_u} > 1e-9");
        }
    }

    // Test 2: Batched 3D [B, m, n] with shared 2D basis AND per-batch 3D basis (Right & Left).
    {
        let (b, m, n, r) = (2, 3, 4, 2);
        let delta_v = det_vec_f64(b * m * n, 910, 0.8);
        let w_v = det_vec_f64(b * m * n, 911, 0.7);
        let w_t = Tensor::from_slice(&w_v, (b, m, n), dev)?;

        for (side, u_rows, shared, seed) in [
            (NullspaceSide::Right, n, true, 912u64),
            (NullspaceSide::Left, m, true, 913u64),
            (NullspaceSide::Right, n, false, 914u64),
            (NullspaceSide::Left, m, false, 915u64),
        ] {
            let (u_v, u_shape): (Vec<f64>, Vec<usize>) = if shared {
                (orthonormal_basis_f64(u_rows, r, seed), vec![u_rows, r])
            } else {
                let mut v = orthonormal_basis_f64(u_rows, r, seed);
                v.extend(orthonormal_basis_f64(u_rows, r, seed + 100));
                (v, vec![b, u_rows, r])
            };

            let d_var = Var::from_slice(&delta_v, (b, m, n), dev)?;
            let u_var = Var::from_slice(&u_v, u_shape.as_slice(), dev)?;

            let proj = project_nullspace(d_var.as_tensor(), u_var.as_tensor(), side)?;
            let loss = (&proj * &w_t)?.sum_all()?;
            let grads = loss.backward()?;
            let dd_ana = grads
                .get(&d_var)
                .expect("dDelta")
                .flatten_all()?
                .to_vec1::<f64>()?;
            let du_ana = grads
                .get(&u_var)
                .expect("dU")
                .flatten_all()?
                .to_vec1::<f64>()?;

            let standalone =
                project_nullspace_bwd(d_var.as_tensor(), u_var.as_tensor(), &w_t, side)?;
            assert!(
                max_abs_err(
                    &dd_ana,
                    &standalone.d_delta.flatten_all()?.to_vec1::<f64>()?
                ) <= 1e-13
            );
            assert!(
                max_abs_err(
                    &du_ana,
                    &standalone.d_basis.flatten_all()?.to_vec1::<f64>()?
                ) <= 1e-13
            );

            let dd_num = central_finite_diff(&delta_v, eps, |ds| {
                let dt = Tensor::from_slice(ds, (b, m, n), dev)?;
                let ut = Tensor::from_slice(&u_v, u_shape.as_slice(), dev)?;
                (&project_nullspace(&dt, &ut, side)? * &w_t)?
                    .sum_all()?
                    .to_scalar::<f64>()
            })?;
            let du_num = central_finite_diff(&u_v, eps, |us| {
                let dt = Tensor::from_slice(&delta_v, (b, m, n), dev)?;
                let ut = Tensor::from_slice(us, u_shape.as_slice(), dev)?;
                (&project_nullspace(&dt, &ut, side)? * &w_t)?
                    .sum_all()?
                    .to_scalar::<f64>()
            })?;

            let err_d = max_abs_err(&dd_ana, &dd_num);
            let err_u = max_abs_err(&du_ana, &du_num);
            println!(
                "project_nullspace 3D ({side:?}, shared={shared}) F64 finite-diff max_abs_err: dDelta={err_d:.3e}, dU={err_u:.3e}"
            );
            assert!(
                err_d <= 1e-9,
                "3D {side:?} shared={shared} dDelta err {err_d} > 1e-9"
            );
            assert!(
                err_u <= 1e-9,
                "3D {side:?} shared={shared} dU err {err_u} > 1e-9"
            );
        }
    }

    Ok(())
}
