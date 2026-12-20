//! Strict central finite-difference numerical gradient-check tests for:
//! 1. Differentiable sparse top-k attention (`qsa_sparse_attn`, `qsa_bwd`,
//!    `qsa_indexed_sparse_attn`, `qsa_indexed_bwd`) with GQA, masks, `u32::MAX` padding,
//!    fully-masked rows, duplicate indices, F64 and F32 dtypes, and upstream projections.
//! 2. Differentiable bi-level TTT inner-loop adjoints (`ttt_linear_step`, `ttt_mlp_step`)
//!    including exact second-order meta-gradients w.r.t. initial fast weights, inner
//!    inputs/targets, inner learning rate, and multi-step unrolled bi-level optimization.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hanzo_ml::qsa::{
    qsa_bwd, qsa_indexed_sparse_attn, qsa_sparse_attn, qsa_sparse_attn_fwd_with_lse,
    qsa_sparse_attn_with_backend, CpuQsaAttnBackend, QsaAttnBackend, QsaSparseAttnGrads,
};
use hanzo_ml::ttt::{ttt_linear_step, ttt_mlp_step};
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
            let u = (z >> 11) as f64 / ((1u64 << 53) as f64);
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

fn finite_diff_1d<F>(base: &[f64], eps: f64, mut eval: F) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let mut cur = base.to_vec();
    let mut out = vec![0.0f64; base.len()];
    for i in 0..base.len() {
        let orig = cur[i];
        cur[i] = orig + eps;
        let lp = eval(&cur)?;
        cur[i] = orig - eps;
        let lm = eval(&cur)?;
        cur[i] = orig;
        out[i] = (lp - lm) / (2.0 * eps);
    }
    Ok(out)
}

// =========================================================================
// 1. QSA Sparse Top-K Attention Gradient-Check Tests
// =========================================================================

#[test]
fn qsa_sparse_attn_gradcheck_f64_gqa_and_masks() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, h, h_kv, sq, k_slots, d, dv) = (2, 4, 2, 3, 5, 4, 3);
    let scale = 1.0 / (d as f64).sqrt();

    let q_v = det_vec_f64(b * h * sq * d, 11, 0.6);
    let k_v = det_vec_f64(b * h_kv * sq * k_slots * d, 22, 0.6);
    let v_v = det_vec_f64(b * h_kv * sq * k_slots * dv, 33, 0.6);
    let w_v = det_vec_f64(b * h * sq * dv, 44, 0.7);

    // Mask with partial masks AND one completely-masked row (row 0, sq=2 -> all 0s!)
    let mut mask_u8 = vec![1u8; b * sq * k_slots];
    mask_u8[3] = 0;
    mask_u8[4] = 0;
    for j in 0..k_slots {
        mask_u8[2 * k_slots + j] = 0; // fully masked row -> must yield 0.0 out and 0.0 grads!
    }
    mask_u8[4 * k_slots + 1] = 0;

    let mask_t = Tensor::from_slice(&mask_u8, (b, sq, k_slots), dev)?;
    let w_t = Tensor::from_slice(&w_v, (b, h, sq, dv), dev)?;

    let q_var = Var::from_slice(&q_v, (b, h, sq, d), dev)?;
    let k_var = Var::from_slice(&k_v, (b, h_kv, sq, k_slots, d), dev)?;
    let v_var = Var::from_slice(&v_v, (b, h_kv, sq, k_slots, dv), dev)?;

    let out = qsa_sparse_attn(
        q_var.as_tensor(),
        k_var.as_tensor(),
        v_var.as_tensor(),
        Some(&mask_t),
        scale,
    )?;
    // Verify fully-masked row output is exact 0.0 (not NaN)
    let out_v = out.flatten_all()?.to_vec1::<f64>()?;
    assert!(out_v.iter().all(|x| x.is_finite()));
    for hi in 0..h {
        let off = (hi * sq + 2) * dv;
        for vi in 0..dv {
            assert_eq!(out_v[off + vi], 0.0);
        }
    }

    let loss = (out * &w_t)?.sum_all()?;
    let grads = loss.backward()?;

    let dq_ana = grads.get(&q_var).expect("dQ").flatten_all()?.to_vec1::<f64>()?;
    let dk_ana = grads.get(&k_var).expect("dK_sel").flatten_all()?.to_vec1::<f64>()?;
    let dv_ana = grads.get(&v_var).expect("dV_sel").flatten_all()?.to_vec1::<f64>()?;

    // Also verify standalone qsa_bwd matches autograd bit-for-bit
    let (out_s, lse_s) = qsa_sparse_attn_fwd_with_lse(
        q_var.as_tensor(),
        k_var.as_tensor(),
        v_var.as_tensor(),
        Some(&mask_t),
        scale,
    )?;
    let standalone = qsa_bwd(
        q_var.as_tensor(),
        k_var.as_tensor(),
        v_var.as_tensor(),
        Some(&mask_t),
        &out_s,
        &lse_s,
        &w_t,
        scale,
    )?;
    assert_eq!(dq_ana, standalone.dq.flatten_all()?.to_vec1::<f64>()?);
    assert_eq!(dk_ana, standalone.dk_sel.flatten_all()?.to_vec1::<f64>()?);
    assert_eq!(dv_ana, standalone.dv_sel.flatten_all()?.to_vec1::<f64>()?);

    let eval_loss = |q: &[f64], k: &[f64], v: &[f64]| -> Result<f64> {
        let qt = Tensor::from_slice(q, (b, h, sq, d), dev)?;
        let kt = Tensor::from_slice(k, (b, h_kv, sq, k_slots, d), dev)?;
        let vt = Tensor::from_slice(v, (b, h_kv, sq, k_slots, dv), dev)?;
        let o = qsa_sparse_attn(&qt, &kt, &vt, Some(&mask_t), scale)?;
        (o * &w_t)?.sum_all()?.to_scalar::<f64>()
    };

    let eps = 1e-6f64;
    let dq_num = finite_diff_1d(&q_v, eps, |qm| eval_loss(qm, &k_v, &v_v))?;
    let dk_num = finite_diff_1d(&k_v, eps, |km| eval_loss(&q_v, km, &v_v))?;
    let dv_num = finite_diff_1d(&v_v, eps, |vm| eval_loss(&q_v, &k_v, vm))?;

    for (name, ana, num) in [
        ("qsa_f64_dQ", &dq_ana, &dq_num),
        ("qsa_f64_dK_sel", &dk_ana, &dk_num),
        ("qsa_f64_dV_sel", &dv_ana, &dv_num),
    ] {
        let (ma, mr) = err_metrics(ana, num);
        eprintln!("[{name}] max_abs={ma:.3e}, max_rel={mr:.3e}");
        assert!(
            ma < 1e-8 && mr < 1e-4,
            "[{name}] mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
        );
    }
    Ok(())
}

#[test]
fn qsa_sparse_attn_gradcheck_f32_parity() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, h, h_kv, sq, k_slots, d, dv) = (2, 4, 2, 2, 4, 4, 4);
    let scale = 1.0 / (d as f64).sqrt();

    let q32: Vec<f32> = det_vec_f64(b * h * sq * d, 101, 0.5)
        .into_iter()
        .map(|x| x as f32)
        .collect();
    let k32: Vec<f32> = det_vec_f64(b * h_kv * sq * k_slots * d, 102, 0.5)
        .into_iter()
        .map(|x| x as f32)
        .collect();
    let v32: Vec<f32> = det_vec_f64(b * h_kv * sq * k_slots * dv, 103, 0.5)
        .into_iter()
        .map(|x| x as f32)
        .collect();
    let w32: Vec<f32> = det_vec_f64(b * h * sq * dv, 104, 0.6)
        .into_iter()
        .map(|x| x as f32)
        .collect();

    let q_var = Var::from_slice(&q32, (b, h, sq, d), dev)?;
    let k_var = Var::from_slice(&k32, (b, h_kv, sq, k_slots, d), dev)?;
    let v_var = Var::from_slice(&v32, (b, h_kv, sq, k_slots, dv), dev)?;
    let w_t32 = Tensor::from_slice(&w32, (b, h, sq, dv), dev)?;

    let out = qsa_sparse_attn(q_var.as_tensor(), k_var.as_tensor(), v_var.as_tensor(), None, scale)?;
    assert_eq!(out.dtype(), DType::F32);
    let grads = (out * &w_t32)?.sum_all()?.backward()?;

    let q64: Vec<f64> = q32.iter().map(|&x| x as f64).collect();
    let k64: Vec<f64> = k32.iter().map(|&x| x as f64).collect();
    let v64: Vec<f64> = v32.iter().map(|&x| x as f64).collect();
    let w64: Vec<f64> = w32.iter().map(|&x| x as f64).collect();
    let w_t64 = Tensor::from_slice(&w64, (b, h, sq, dv), dev)?;

    let eval64 = |q: &[f64], k: &[f64], v: &[f64]| -> Result<f64> {
        let qt = Tensor::from_slice(q, (b, h, sq, d), dev)?;
        let kt = Tensor::from_slice(k, (b, h_kv, sq, k_slots, d), dev)?;
        let vt = Tensor::from_slice(v, (b, h_kv, sq, k_slots, dv), dev)?;
        let o = qsa_sparse_attn(&qt, &kt, &vt, None, scale)?;
        (o * &w_t64)?.sum_all()?.to_scalar::<f64>()
    };

    let eps = 1e-6f64;
    let dq_ana: Vec<f64> = grads.get(&q_var).unwrap().flatten_all()?.to_vec1::<f32>()?.into_iter().map(|x| x as f64).collect();
    let dk_ana: Vec<f64> = grads.get(&k_var).unwrap().flatten_all()?.to_vec1::<f32>()?.into_iter().map(|x| x as f64).collect();
    let dv_ana: Vec<f64> = grads.get(&v_var).unwrap().flatten_all()?.to_vec1::<f32>()?.into_iter().map(|x| x as f64).collect();

    let dq_num = finite_diff_1d(&q64, eps, |qm| eval64(qm, &k64, &v64))?;
    let dk_num = finite_diff_1d(&k64, eps, |km| eval64(&q64, km, &v64))?;
    let dv_num = finite_diff_1d(&v64, eps, |vm| eval64(&q64, &k64, vm))?;

    for (name, ana, num) in [
        ("qsa_f32_dQ", &dq_ana, &dq_num),
        ("qsa_f32_dK_sel", &dk_ana, &dk_num),
        ("qsa_f32_dV_sel", &dv_ana, &dv_num),
    ] {
        let (ma, mr) = err_metrics(ana, num);
        eprintln!("[{name}] max_abs={ma:.3e}, max_rel={mr:.3e}");
        assert!(
            ma < 1e-4 && mr < 1e-3,
            "[{name}] mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
        );
    }
    Ok(())
}

#[test]
fn qsa_indexed_sparse_attn_gradcheck_with_duplicates_and_u32_max_padding() -> Result<()> {
    let dev = &Device::Cpu;
    let (b, h, h_kv, sq, skv, k_slots, d, dv) = (2, 4, 2, 3, 6, 4, 3, 4);
    let scale = 1.0 / (d as f64).sqrt();

    let q_v = det_vec_f64(b * h * sq * d, 201, 0.55);
    let k_v = det_vec_f64(b * h_kv * skv * d, 202, 0.55);
    let v_v = det_vec_f64(b * h_kv * skv * dv, 203, 0.55);
    let w_v = det_vec_f64(b * h * sq * dv, 204, 0.65);

    // Selected indices with shared tokens across queries, duplicates, AND u32::MAX padding
    let idx_data: Vec<u32> = vec![
        // batch 0
        0, 2, 2, u32::MAX, // duplicate index 2 + padding
        1, 3, 5, 0, // full
        u32::MAX, u32::MAX, u32::MAX, u32::MAX, // fully masked row
        // batch 1
        4, 1, u32::MAX, 2,
        0, 5, 3, 1,
        2, 2, 4, u32::MAX,
    ];
    let idx_t = Tensor::from_slice(&idx_data, (b, sq, k_slots), dev)?;
    let w_t = Tensor::from_slice(&w_v, (b, h, sq, dv), dev)?;

    let q_var = Var::from_slice(&q_v, (b, h, sq, d), dev)?;
    let k_var = Var::from_slice(&k_v, (b, h_kv, skv, d), dev)?;
    let v_var = Var::from_slice(&v_v, (b, h_kv, skv, dv), dev)?;

    let out = qsa_indexed_sparse_attn(
        q_var.as_tensor(),
        k_var.as_tensor(),
        v_var.as_tensor(),
        &idx_t,
        scale,
    )?;
    let grads = (out * &w_t)?.sum_all()?.backward()?;

    let dq_ana = grads.get(&q_var).unwrap().flatten_all()?.to_vec1::<f64>()?;
    let dk_ana = grads.get(&k_var).unwrap().flatten_all()?.to_vec1::<f64>()?;
    let dv_ana = grads.get(&v_var).unwrap().flatten_all()?.to_vec1::<f64>()?;

    let eval_loss = |q: &[f64], k: &[f64], v: &[f64]| -> Result<f64> {
        let qt = Tensor::from_slice(q, (b, h, sq, d), dev)?;
        let kt = Tensor::from_slice(k, (b, h_kv, skv, d), dev)?;
        let vt = Tensor::from_slice(v, (b, h_kv, skv, dv), dev)?;
        let o = qsa_indexed_sparse_attn(&qt, &kt, &vt, &idx_t, scale)?;
        (o * &w_t)?.sum_all()?.to_scalar::<f64>()
    };

    let eps = 1e-6f64;
    let dq_num = finite_diff_1d(&q_v, eps, |qm| eval_loss(qm, &k_v, &v_v))?;
    let dk_num = finite_diff_1d(&k_v, eps, |km| eval_loss(&q_v, km, &v_v))?;
    let dv_num = finite_diff_1d(&v_v, eps, |vm| eval_loss(&q_v, &k_v, vm))?;

    for (name, ana, num) in [
        ("qsa_indexed_dQ", &dq_ana, &dq_num),
        ("qsa_indexed_dK", &dk_ana, &dk_num),
        ("qsa_indexed_dV", &dv_ana, &dv_num),
    ] {
        let (ma, mr) = err_metrics(ana, num);
        eprintln!("[{name}] max_abs={ma:.3e}, max_rel={mr:.3e}");
        assert!(
            ma < 1e-8 && mr < 1e-4,
            "[{name}] mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
        );
    }
    Ok(())
}

#[test]
fn qsa_sparse_attn_custom_backend_no_save_in_inference() -> Result<()> {
    struct CountingQsa {
        fwd: AtomicUsize,
        bwd: AtomicUsize,
        saved: AtomicUsize,
    }
    impl QsaAttnBackend for CountingQsa {
        fn forward(
            &self,
            q: &Tensor,
            k_sel: &Tensor,
            v_sel: &Tensor,
            mask: Option<&Tensor>,
            scale: f64,
            save_lse: bool,
        ) -> Result<(Tensor, Tensor)> {
            self.fwd.fetch_add(1, Ordering::SeqCst);
            if save_lse {
                self.saved.fetch_add(1, Ordering::SeqCst);
            }
            CpuQsaAttnBackend.forward(q, k_sel, v_sel, mask, scale, save_lse)
        }
        fn backward(
            &self,
            q: &Tensor,
            k_sel: &Tensor,
            v_sel: &Tensor,
            mask: Option<&Tensor>,
            out: &Tensor,
            lse: &Tensor,
            d_out: &Tensor,
            scale: f64,
        ) -> Result<QsaSparseAttnGrads> {
            self.bwd.fetch_add(1, Ordering::SeqCst);
            CpuQsaAttnBackend.backward(q, k_sel, v_sel, mask, out, lse, d_out, scale)
        }
    }

    let dev = &Device::Cpu;
    let be = Arc::new(CountingQsa {
        fwd: AtomicUsize::new(0),
        bwd: AtomicUsize::new(0),
        saved: AtomicUsize::new(0),
    });

    // Inference (no Var): save_lse must be false
    let q = Tensor::zeros((1, 2, 2, 4), DType::F32, dev)?;
    let k = Tensor::zeros((1, 2, 2, 3, 4), DType::F32, dev)?;
    let v = Tensor::zeros((1, 2, 2, 3, 4), DType::F32, dev)?;
    let _ = qsa_sparse_attn_with_backend(be.clone(), &q, &k, &v, None, 0.5)?;
    assert_eq!(be.fwd.load(Ordering::SeqCst), 1);
    assert_eq!(be.saved.load(Ordering::SeqCst), 0);
    assert_eq!(be.bwd.load(Ordering::SeqCst), 0);

    // Training (with Var): save_lse must be true and backward invoked
    let qv = Var::from_tensor(&q)?;
    let out = qsa_sparse_attn_with_backend(be.clone(), qv.as_tensor(), &k, &v, None, 0.5)?;
    let _ = out.sum_all()?.backward()?;
    assert_eq!(be.fwd.load(Ordering::SeqCst), 2);
    assert_eq!(be.saved.load(Ordering::SeqCst), 1);
    assert_eq!(be.bwd.load(Ordering::SeqCst), 1);
    Ok(())
}

// =========================================================================
// 2. Bi-Level TTT Inner-Loop Adjoint Gradient-Check Tests
// =========================================================================

#[test]
fn ttt_linear_step_bilevel_gradcheck_f64_single_and_multistep() -> Result<()> {
    let dev = &Device::Cpu;
    let (n, d_in, d_out) = (4, 5, 3);
    let wd = 0.03f64;

    let w_v = det_vec_f64(d_out * d_in, 301, 0.45);
    let b_v = det_vec_f64(d_out, 302, 0.35);
    let x1_v = det_vec_f64(n * d_in, 303, 0.6);
    let y1_v = det_vec_f64(n * d_out, 304, 0.6);
    let x2_v = det_vec_f64(n * d_in, 305, 0.6);
    let y2_v = det_vec_f64(n * d_out, 306, 0.6);
    let xq_v = det_vec_f64(3 * d_in, 307, 0.5);
    let yq_v = det_vec_f64(3 * d_out, 308, 0.5);
    let lr_v = vec![0.18f64];

    let xq = Tensor::from_slice(&xq_v, (3, d_in), dev)?;
    let yq = Tensor::from_slice(&yq_v, (3, d_out), dev)?;

    // Two chained inner TTT-Linear steps followed by an outer query MSE loss!
    let w_var = Var::from_slice(&w_v, (d_out, d_in), dev)?;
    let b_var = Var::from_slice(&b_v, (d_out,), dev)?;
    let x1_var = Var::from_slice(&x1_v, (n, d_in), dev)?;
    let y1_var = Var::from_slice(&y1_v, (n, d_out), dev)?;
    let lr_var = Var::from_slice(&lr_v, (1,), dev)?;
    let x2_t = Tensor::from_slice(&x2_v, (n, d_in), dev)?;
    let y2_t = Tensor::from_slice(&y2_v, (n, d_out), dev)?;

    let (w1, b1) = ttt_linear_step(
        w_var.as_tensor(),
        b_var.as_tensor(),
        x1_var.as_tensor(),
        y1_var.as_tensor(),
        lr_var.as_tensor(),
        wd,
    )?;
    let (w2, b2) = ttt_linear_step(&w1, &b1, &x2_t, &y2_t, lr_var.as_tensor(), wd)?;

    let yq_hat = xq.matmul(&w2.t()?)?.broadcast_add(&b2)?;
    let outer_loss = (yq_hat - &yq)?.sqr()?.mean_all()?;
    let grads = outer_loss.backward()?;

    let eval_outer = |w: &[f64], b: &[f64], x1: &[f64], y1: &[f64], lr: &[f64]| -> Result<f64> {
        let wt = Tensor::from_slice(w, (d_out, d_in), dev)?;
        let bt = Tensor::from_slice(b, (d_out,), dev)?;
        let x1t = Tensor::from_slice(x1, (n, d_in), dev)?;
        let y1t = Tensor::from_slice(y1, (n, d_out), dev)?;
        let lrt = Tensor::from_slice(lr, (1,), dev)?;
        let (w1, b1) = ttt_linear_step(&wt, &bt, &x1t, &y1t, &lrt, wd)?;
        let (w2, b2) = ttt_linear_step(&w1, &b1, &x2_t, &y2_t, &lrt, wd)?;
        let yh = xq.matmul(&w2.t()?)?.broadcast_add(&b2)?;
        (yh - &yq)?.sqr()?.mean_all()?.to_scalar::<f64>()
    };

    let eps = 1e-6f64;
    let checks: [(&str, &Var, Vec<f64>); 5] = [
        ("ttt_lin_dW0", &w_var, finite_diff_1d(&w_v, eps, |m| eval_outer(m, &b_v, &x1_v, &y1_v, &lr_v))?),
        ("ttt_lin_dB0", &b_var, finite_diff_1d(&b_v, eps, |m| eval_outer(&w_v, m, &x1_v, &y1_v, &lr_v))?),
        ("ttt_lin_dX1", &x1_var, finite_diff_1d(&x1_v, eps, |m| eval_outer(&w_v, &b_v, m, &y1_v, &lr_v))?),
        ("ttt_lin_dY1", &y1_var, finite_diff_1d(&y1_v, eps, |m| eval_outer(&w_v, &b_v, &x1_v, m, &lr_v))?),
        ("ttt_lin_dLr", &lr_var, finite_diff_1d(&lr_v, eps, |m| eval_outer(&w_v, &b_v, &x1_v, &y1_v, m))?),
    ];

    for (name, var, num) in checks {
        let ana = grads.get(var).expect(name).flatten_all()?.to_vec1::<f64>()?;
        let (ma, mr) = err_metrics(&ana, &num);
        eprintln!("[{name}] max_abs={ma:.3e}, max_rel={mr:.3e}");
        assert!(
            ma < 1e-8 && mr < 1e-4,
            "[{name}] mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
        );
    }
    Ok(())
}

#[test]
fn ttt_mlp_step_bilevel_gradcheck_f64_second_order_silu_and_multistep() -> Result<()> {
    let dev = &Device::Cpu;
    let (n, d_in, h_dim, d_out) = (3, 4, 5, 3);
    let wd = 0.02f64;

    let w1_v = det_vec_f64(h_dim * d_in, 401, 0.5);
    let b1_v = det_vec_f64(h_dim, 402, 0.4);
    let w2_v = det_vec_f64(d_out * h_dim, 403, 0.5);
    let b2_v = det_vec_f64(d_out, 404, 0.4);
    let x1_v = det_vec_f64(n * d_in, 405, 0.65);
    let y1_v = det_vec_f64(n * d_out, 406, 0.65);
    let x2_v = det_vec_f64(n * d_in, 407, 0.65);
    let y2_v = det_vec_f64(n * d_out, 408, 0.65);
    let xq_v = det_vec_f64(3 * d_in, 409, 0.55);
    let yq_v = det_vec_f64(3 * d_out, 410, 0.55);
    let lr_v = vec![0.15f64];

    let x2_t = Tensor::from_slice(&x2_v, (n, d_in), dev)?;
    let y2_t = Tensor::from_slice(&y2_v, (n, d_out), dev)?;
    let xq = Tensor::from_slice(&xq_v, (3, d_in), dev)?;
    let yq = Tensor::from_slice(&yq_v, (3, d_out), dev)?;

    let w1_var = Var::from_slice(&w1_v, (h_dim, d_in), dev)?;
    let b1_var = Var::from_slice(&b1_v, (h_dim,), dev)?;
    let w2_var = Var::from_slice(&w2_v, (d_out, h_dim), dev)?;
    let b2_var = Var::from_slice(&b2_v, (d_out,), dev)?;
    let x1_var = Var::from_slice(&x1_v, (n, d_in), dev)?;
    let y1_var = Var::from_slice(&y1_v, (n, d_out), dev)?;
    let lr_var = Var::from_slice(&lr_v, (), dev)?; // scalar [] shape!

    // Two chained nonlinear SiLU TTT-MLP inner steps + outer query MLP loss
    let (w1_a, b1_a, w2_a, b2_a) = ttt_mlp_step(
        w1_var.as_tensor(),
        b1_var.as_tensor(),
        w2_var.as_tensor(),
        b2_var.as_tensor(),
        x1_var.as_tensor(),
        y1_var.as_tensor(),
        lr_var.as_tensor(),
        wd,
    )?;
    let (w1_b, b1_b, w2_b, b2_b) = ttt_mlp_step(
        &w1_a,
        &b1_a,
        &w2_a,
        &b2_a,
        &x2_t,
        &y2_t,
        lr_var.as_tensor(),
        wd,
    )?;

    let hq = xq.matmul(&w1_b.t()?)?.broadcast_add(&b1_b)?.silu()?;
    let yq_hat = hq.matmul(&w2_b.t()?)?.broadcast_add(&b2_b)?;
    let outer_loss = (yq_hat - &yq)?.sqr()?.mean_all()?;
    let grads = outer_loss.backward()?;

    let eval_outer = |w1: &[f64],
                      b1: &[f64],
                      w2: &[f64],
                      b2: &[f64],
                      x1: &[f64],
                      y1: &[f64],
                      lr: &[f64]|
     -> Result<f64> {
        let w1t = Tensor::from_slice(w1, (h_dim, d_in), dev)?;
        let b1t = Tensor::from_slice(b1, (h_dim,), dev)?;
        let w2t = Tensor::from_slice(w2, (d_out, h_dim), dev)?;
        let b2t = Tensor::from_slice(b2, (d_out,), dev)?;
        let x1t = Tensor::from_slice(x1, (n, d_in), dev)?;
        let y1t = Tensor::from_slice(y1, (n, d_out), dev)?;
        let lrt = Tensor::from_slice(lr, (), dev)?;
        let (w1a, b1a, w2a, b2a) = ttt_mlp_step(&w1t, &b1t, &w2t, &b2t, &x1t, &y1t, &lrt, wd)?;
        let (w1b, b1b, w2b, b2b) = ttt_mlp_step(&w1a, &b1a, &w2a, &b2a, &x2_t, &y2_t, &lrt, wd)?;
        let hq = xq.matmul(&w1b.t()?)?.broadcast_add(&b1b)?.silu()?;
        let yh = hq.matmul(&w2b.t()?)?.broadcast_add(&b2b)?;
        (yh - &yq)?.sqr()?.mean_all()?.to_scalar::<f64>()
    };

    let eps = 1e-6f64;
    let checks: [(&str, &Var, Vec<f64>); 7] = [
        ("ttt_mlp_dW1", &w1_var, finite_diff_1d(&w1_v, eps, |m| eval_outer(m, &b1_v, &w2_v, &b2_v, &x1_v, &y1_v, &lr_v))?),
        ("ttt_mlp_dB1", &b1_var, finite_diff_1d(&b1_v, eps, |m| eval_outer(&w1_v, m, &w2_v, &b2_v, &x1_v, &y1_v, &lr_v))?),
        ("ttt_mlp_dW2", &w2_var, finite_diff_1d(&w2_v, eps, |m| eval_outer(&w1_v, &b1_v, m, &b2_v, &x1_v, &y1_v, &lr_v))?),
        ("ttt_mlp_dB2", &b2_var, finite_diff_1d(&b2_v, eps, |m| eval_outer(&w1_v, &b1_v, &w2_v, m, &x1_v, &y1_v, &lr_v))?),
        ("ttt_mlp_dX1", &x1_var, finite_diff_1d(&x1_v, eps, |m| eval_outer(&w1_v, &b1_v, &w2_v, &b2_v, m, &y1_v, &lr_v))?),
        ("ttt_mlp_dY1", &y1_var, finite_diff_1d(&y1_v, eps, |m| eval_outer(&w1_v, &b1_v, &w2_v, &b2_v, &x1_v, m, &lr_v))?),
        ("ttt_mlp_dLr", &lr_var, finite_diff_1d(&lr_v, eps, |m| eval_outer(&w1_v, &b1_v, &w2_v, &b2_v, &x1_v, &y1_v, m))?),
    ];

    for (name, var, num) in checks {
        let ana = grads.get(var).expect(name).flatten_all()?.to_vec1::<f64>()?;
        let (ma, mr) = err_metrics(&ana, &num);
        eprintln!("[{name}] max_abs={ma:.3e}, max_rel={mr:.3e}");
        assert!(
            ma < 1e-8 && mr < 1e-4,
            "[{name}] mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
        );
    }
    Ok(())
}

#[test]
fn ttt_mlp_step_bilevel_gradcheck_f32_and_upstream_encoder() -> Result<()> {
    let dev = &Device::Cpu;
    let (n, d_obs, d_in, h_dim, d_out) = (3, 4, 3, 4, 3);
    let wd = 0.01f64;

    let enc_v: Vec<f32> = det_vec_f64(d_obs * d_in, 501, 0.45).into_iter().map(|x| x as f32).collect();
    let obs_v: Vec<f32> = det_vec_f64(n * d_obs, 502, 0.55).into_iter().map(|x| x as f32).collect();
    let y_v: Vec<f32> = det_vec_f64(n * d_out, 503, 0.55).into_iter().map(|x| x as f32).collect();
    let w1_v: Vec<f32> = det_vec_f64(h_dim * d_in, 504, 0.45).into_iter().map(|x| x as f32).collect();
    let b1_v: Vec<f32> = det_vec_f64(h_dim, 505, 0.35).into_iter().map(|x| x as f32).collect();
    let w2_v: Vec<f32> = det_vec_f64(d_out * h_dim, 506, 0.45).into_iter().map(|x| x as f32).collect();
    let b2_v: Vec<f32> = det_vec_f64(d_out, 507, 0.35).into_iter().map(|x| x as f32).collect();
    let xq_v: Vec<f32> = det_vec_f64(2 * d_in, 508, 0.5).into_iter().map(|x| x as f32).collect();
    let yq_v: Vec<f32> = det_vec_f64(2 * d_out, 509, 0.5).into_iter().map(|x| x as f32).collect();
    let lr_v: Vec<f32> = vec![0.12f32];

    let enc_var = Var::from_slice(&enc_v, (d_obs, d_in), dev)?;
    let obs_t = Tensor::from_slice(&obs_v, (n, d_obs), dev)?;
    let y_t = Tensor::from_slice(&y_v, (n, d_out), dev)?;
    let w1_var = Var::from_slice(&w1_v, (h_dim, d_in), dev)?;
    let b1_t = Tensor::from_slice(&b1_v, (h_dim,), dev)?;
    let w2_var = Var::from_slice(&w2_v, (d_out, h_dim), dev)?;
    let b2_t = Tensor::from_slice(&b2_v, (d_out,), dev)?;
    let lr_var = Var::from_slice(&lr_v, (1,), dev)?;
    let xq = Tensor::from_slice(&xq_v, (2, d_in), dev)?;
    let yq = Tensor::from_slice(&yq_v, (2, d_out), dev)?;

    // Upstream slow encoder projects obs -> inner x; outer meta-loss differentiates
    // through ttt_mlp_step all the way back into enc_var!
    let x_inner = obs_t.matmul(enc_var.as_tensor())?;
    let (w1n, b1n, w2n, b2n) = ttt_mlp_step(
        w1_var.as_tensor(),
        &b1_t,
        w2_var.as_tensor(),
        &b2_t,
        &x_inner,
        &y_t,
        lr_var.as_tensor(),
        wd,
    )?;
    assert_eq!(w1n.dtype(), DType::F32);
    let hq = xq.matmul(&w1n.t()?)?.broadcast_add(&b1n)?.silu()?;
    let yh = hq.matmul(&w2n.t()?)?.broadcast_add(&b2n)?;
    let loss = (yh - &yq)?.sqr()?.mean_all()?;
    let grads = loss.backward()?;

    // Compare F32 analytical meta-gradients against exact F64 finite differences
    let enc64: Vec<f64> = enc_v.iter().map(|&x| x as f64).collect();
    let obs64 = Tensor::from_slice(&obs_v.iter().map(|&x| x as f64).collect::<Vec<_>>(), (n, d_obs), dev)?;
    let y64 = Tensor::from_slice(&y_v.iter().map(|&x| x as f64).collect::<Vec<_>>(), (n, d_out), dev)?;
    let w1_64: Vec<f64> = w1_v.iter().map(|&x| x as f64).collect();
    let b1_64 = Tensor::from_slice(&b1_v.iter().map(|&x| x as f64).collect::<Vec<_>>(), (h_dim,), dev)?;
    let w2_64: Vec<f64> = w2_v.iter().map(|&x| x as f64).collect();
    let b2_64 = Tensor::from_slice(&b2_v.iter().map(|&x| x as f64).collect::<Vec<_>>(), (d_out,), dev)?;
    let lr64: Vec<f64> = lr_v.iter().map(|&x| x as f64).collect();
    let xq64 = Tensor::from_slice(&xq_v.iter().map(|&x| x as f64).collect::<Vec<_>>(), (2, d_in), dev)?;
    let yq64 = Tensor::from_slice(&yq_v.iter().map(|&x| x as f64).collect::<Vec<_>>(), (2, d_out), dev)?;

    let eval64 = |enc: &[f64], w1: &[f64], w2: &[f64], lr: &[f64]| -> Result<f64> {
        let et = Tensor::from_slice(enc, (d_obs, d_in), dev)?;
        let w1t = Tensor::from_slice(w1, (h_dim, d_in), dev)?;
        let w2t = Tensor::from_slice(w2, (d_out, h_dim), dev)?;
        let lrt = Tensor::from_slice(lr, (1,), dev)?;
        let xi = obs64.matmul(&et)?;
        let (w1n, b1n, w2n, b2n) = ttt_mlp_step(&w1t, &b1_64, &w2t, &b2_64, &xi, &y64, &lrt, wd)?;
        let hq = xq64.matmul(&w1n.t()?)?.broadcast_add(&b1n)?.silu()?;
        let yh = hq.matmul(&w2n.t()?)?.broadcast_add(&b2n)?;
        (yh - &yq64)?.sqr()?.mean_all()?.to_scalar::<f64>()
    };

    let eps = 1e-6f64;
    let checks: [(&str, &Var, Vec<f64>); 4] = [
        ("ttt_f32_dEnc", &enc_var, finite_diff_1d(&enc64, eps, |m| eval64(m, &w1_64, &w2_64, &lr64))?),
        ("ttt_f32_dW1", &w1_var, finite_diff_1d(&w1_64, eps, |m| eval64(&enc64, m, &w2_64, &lr64))?),
        ("ttt_f32_dW2", &w2_var, finite_diff_1d(&w2_64, eps, |m| eval64(&enc64, &w1_64, m, &lr64))?),
        ("ttt_f32_dLr", &lr_var, finite_diff_1d(&lr64, eps, |m| eval64(&enc64, &w1_64, &w2_64, m))?),
    ];

    for (name, var, num) in checks {
        let g = grads.get(var).expect(name);
        assert_eq!(g.dtype(), DType::F32);
        let ana: Vec<f64> = g.flatten_all()?.to_vec1::<f32>()?.into_iter().map(|x| x as f64).collect();
        let (ma, mr) = err_metrics(&ana, &num);
        eprintln!("[{name}] max_abs={ma:.3e}, max_rel={mr:.3e}");
        assert!(
            ma < 1e-4 && mr < 1e-3,
            "[{name}] mismatch: max_abs={ma:.3e}, max_rel={mr:.3e}"
        );
    }
    Ok(())
}
