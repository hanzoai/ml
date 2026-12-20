//! Differentiable Bi-Level Test-Time Training (TTT) Inner-Loop Adjoint Primitives.
//!
//! Provides exact second-order outer differentiation through inner-loop fast-weight
//! gradient descent updates without requiring higher-order autograd tape retention:
//!
//! - [`ttt_linear_step`] / [`ttt_linear_step_bwd`]: Linear fast-weight inner update
//!   `y_hat = x W^T + b`, minimizing inner MSE `mean((y_hat - y)^2)`, with exact outer
//!   meta-gradients `(dW, dB, dX, dY, dLr)`.
//! - [`ttt_mlp_step`] / [`ttt_mlp_step_bwd`]: 2-layer SiLU nonlinear MLP fast-weight inner
//!   update `y_hat = silu(x W1^T + b1) W2^T + b2`, minimizing inner MSE `mean((y_hat - y)^2)`,
//!   with exact analytical second-order adjoint `(dW1, dB1, dW2, dB2, dX, dY, dLr)` including
//!   the exact second derivative `silu''(u) = s(1-s)(2 + u(1 - 2s))`.
//!
//! Both primitives are wired directly into `hanzo-ml`'s autograd graph (`Tensor::backward()`),
//! supporting single-step and chained multi-step unrolled bi-level meta-optimization.

use crate::op::BackpropOp;
use crate::{DType, Device, Result, Shape, Tensor};

/// Output selector for [`crate::op::Op::TttLinearStep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TttLinearOutput {
    /// Updated weight matrix `w_next`: `[D_out, D_in]`.
    Weight,
    /// Updated bias vector `b_next`: `[D_out]`.
    Bias,
}

/// Exact second-order outer meta-gradients for [`ttt_linear_step`].
#[derive(Clone, Debug)]
pub struct TttLinearGrads {
    /// Outer gradient w.r.t. initial weight `w`: `[D_out, D_in]`.
    pub dw: Tensor,
    /// Outer gradient w.r.t. initial bias `b`: `[D_out]`.
    pub db: Tensor,
    /// Outer gradient w.r.t. inner inputs `x`: `[N, D_in]`.
    pub dx: Tensor,
    /// Outer gradient w.r.t. inner targets `y`: `[N, D_out]`.
    pub dy: Tensor,
    /// Outer gradient w.r.t. inner learning rate `lr` (same shape as `lr`).
    pub dlr: Tensor,
}

/// Output selector for [`crate::op::Op::TttMlpStep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TttMlpOutput {
    /// Updated layer-1 weight `w1_next`: `[H, D_in]`.
    W1,
    /// Updated layer-1 bias `b1_next`: `[H]`.
    B1,
    /// Updated layer-2 weight `w2_next`: `[D_out, H]`.
    W2,
    /// Updated layer-2 bias `b2_next`: `[D_out]`.
    B2,
}

/// Exact second-order outer meta-gradients for [`ttt_mlp_step`].
#[derive(Clone, Debug)]
pub struct TttMlpGrads {
    /// Outer gradient w.r.t. `w1`: `[H, D_in]`.
    pub dw1: Tensor,
    /// Outer gradient w.r.t. `b1`: `[H]`.
    pub db1: Tensor,
    /// Outer gradient w.r.t. `w2`: `[D_out, H]`.
    pub dw2: Tensor,
    /// Outer gradient w.r.t. `b2`: `[D_out]`.
    pub db2: Tensor,
    /// Outer gradient w.r.t. inner inputs `x`: `[N, D_in]`.
    pub dx: Tensor,
    /// Outer gradient w.r.t. inner targets `y`: `[N, D_out]`.
    pub dy: Tensor,
    /// Outer gradient w.r.t. inner learning rate `lr` (same shape as `lr`).
    pub dlr: Tensor,
}

fn to_host_f64(t: &Tensor) -> Result<Vec<f64>> {
    t.detach()
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()
}

fn from_host_f64(
    data: Vec<f64>,
    shape: impl Into<Shape>,
    dtype: DType,
    dev: &Device,
) -> Result<Tensor> {
    let t = Tensor::from_vec(data, shape, &Device::Cpu)?;
    let t = if dtype == DType::F64 {
        t
    } else {
        t.to_dtype(dtype)?
    };
    if dev.is_cpu() {
        Ok(t)
    } else {
        t.to_device(dev)
    }
}

fn attach_op(raw: Tensor, op: BackpropOp) -> Result<Tensor> {
    if op.is_none() {
        return Ok(raw);
    }
    let c = if raw.layout().start_offset() == 0 {
        raw.contiguous()?
    } else {
        raw.force_contiguous()?
    };
    let storage = c.storage().try_clone(c.layout())?;
    Ok(Tensor::from_storage(storage, c.shape().clone(), op, false))
}

fn read_scalar_lr(lr: &Tensor) -> Result<f64> {
    if lr.elem_count() != 1 {
        crate::bail!(
            "ttt_step: lr must have exactly 1 element (scalar or [1]), got shape {:?}",
            lr.dims()
        );
    }
    let v = to_host_f64(lr)?;
    Ok(v[0])
}

// =============================== TTT-Linear Inner Step ===============================

fn validate_ttt_linear_shapes(
    w: &Tensor,
    b: &Tensor,
    x: &Tensor,
    y: &Tensor,
    lr: &Tensor,
) -> Result<(usize, usize, usize)> {
    let (d_out, d_in) = w.dims2()?;
    let b_dim = b.dims1()?;
    let (n, x_in) = x.dims2()?;
    let (yn, y_out) = y.dims2()?;
    if b_dim != d_out {
        crate::bail!("ttt_linear_step: b len {b_dim} != w d_out {d_out}");
    }
    if x_in != d_in {
        crate::bail!("ttt_linear_step: x d_in {x_in} != w d_in {d_in}");
    }
    if yn != n || y_out != d_out {
        crate::bail!(
            "ttt_linear_step: y shape [{yn}, {y_out}] does not match [N, D_out] = [{n}, {d_out}]"
        );
    }
    if n == 0 || d_in == 0 || d_out == 0 {
        crate::bail!("ttt_linear_step: dims N={n}, D_in={d_in}, D_out={d_out} must be non-zero");
    }
    if lr.elem_count() != 1 {
        crate::bail!("ttt_linear_step: lr must have 1 element, got {:?}", lr.dims());
    }
    Ok((n, d_in, d_out))
}

/// Differentiable single-step linear TTT inner-loop fast-weight update.
///
/// Minimizes inner MSE `L_in(w, b) = (1 / (N * D_out)) * ||x w^T + b - y||_F^2` via:
/// - `w_next = (1 - weight_decay) * w - lr * dL_in/dw`
/// - `b_next = (1 - weight_decay) * b - lr * dL_in/db`
///
/// Returns `(w_next, b_next)`, both wired into `hanzo-ml`'s autograd graph for exact
/// second-order meta-gradient backpropagation into `(w, b, x, y, lr)`.
pub fn ttt_linear_step(
    w: &Tensor,
    b: &Tensor,
    x: &Tensor,
    y: &Tensor,
    lr: &Tensor,
    weight_decay: f64,
) -> Result<(Tensor, Tensor)> {
    let (n, d_in, d_out) = validate_ttt_linear_shapes(w, b, x, y, lr)?;
    let wv = to_host_f64(w)?;
    let bv = to_host_f64(b)?;
    let xv = to_host_f64(x)?;
    let yv = to_host_f64(y)?;
    let lr_val = read_scalar_lr(lr)?;

    let c = 2.0 / ((n * d_out) as f64);
    let alpha = 1.0 - weight_decay;

    let mut r = vec![0.0f64; n * d_out];
    for i in 0..n {
        for o in 0..d_out {
            let mut acc = bv[o];
            let w_off = o * d_in;
            let x_off = i * d_in;
            for j in 0..d_in {
                acc += xv[x_off + j] * wv[w_off + j];
            }
            r[i * d_out + o] = acc - yv[i * d_out + o];
        }
    }

    let mut w_next_v = vec![0.0f64; d_out * d_in];
    let mut b_next_v = vec![0.0f64; d_out];
    for o in 0..d_out {
        let mut gb = 0.0f64;
        for i in 0..n {
            gb += r[i * d_out + o];
        }
        b_next_v[o] = alpha * bv[o] - lr_val * (c * gb);

        let w_off = o * d_in;
        for j in 0..d_in {
            let mut gw = 0.0f64;
            for i in 0..n {
                gw += r[i * d_out + o] * xv[i * d_in + j];
            }
            w_next_v[w_off + j] = alpha * wv[w_off + j] - lr_val * (c * gw);
        }
    }

    let w_next_raw = from_host_f64(w_next_v, (d_out, d_in), w.dtype(), w.device())?;
    let b_next_raw = from_host_f64(b_next_v, (d_out,), b.dtype(), b.device())?;

    let track_grad = [w, b, x, y, lr].iter().any(|t| t.track_op());
    if !track_grad {
        return Ok((w_next_raw, b_next_raw));
    }

    let w_op = BackpropOp::new(&[w, b, x, y, lr], |args| crate::op::Op::TttLinearStep {
        w: args[0].clone(),
        b: args[1].clone(),
        x: args[2].clone(),
        y: args[3].clone(),
        lr: args[4].clone(),
        weight_decay,
        output: TttLinearOutput::Weight,
    });
    let b_op = BackpropOp::new(&[w, b, x, y, lr], |args| crate::op::Op::TttLinearStep {
        w: args[0].clone(),
        b: args[1].clone(),
        x: args[2].clone(),
        y: args[3].clone(),
        lr: args[4].clone(),
        weight_decay,
        output: TttLinearOutput::Bias,
    });
    Ok((attach_op(w_next_raw, w_op)?, attach_op(b_next_raw, b_op)?))
}

/// Standalone exact analytical bi-level reverse-mode adjoint for [`ttt_linear_step`].
#[allow(clippy::too_many_arguments)]
pub fn ttt_linear_step_bwd(
    w: &Tensor,
    b: &Tensor,
    x: &Tensor,
    y: &Tensor,
    lr: &Tensor,
    weight_decay: f64,
    dw_next: Option<&Tensor>,
    db_next: Option<&Tensor>,
) -> Result<TttLinearGrads> {
    let (n, d_in, d_out) = validate_ttt_linear_shapes(w, b, x, y, lr)?;
    let wv = to_host_f64(w)?;
    let bv = to_host_f64(b)?;
    let xv = to_host_f64(x)?;
    let yv = to_host_f64(y)?;
    let lr_val = read_scalar_lr(lr)?;

    let dwn = match dw_next {
        Some(t) => {
            if t.dims() != [d_out, d_in] {
                crate::bail!("ttt_linear_step_bwd: dw_next shape {:?} != [{d_out}, {d_in}]", t.dims());
            }
            to_host_f64(t)?
        }
        None => vec![0.0f64; d_out * d_in],
    };
    let dbn = match db_next {
        Some(t) => {
            if t.dims() != [d_out] {
                crate::bail!("ttt_linear_step_bwd: db_next shape {:?} != [{d_out}]", t.dims());
            }
            to_host_f64(t)?
        }
        None => vec![0.0f64; d_out],
    };

    let c = 2.0 / ((n * d_out) as f64);
    let alpha = 1.0 - weight_decay;

    // Recompute forward residual r = x W^T + b - y and inner grads (g_w, g_b).
    let mut r = vec![0.0f64; n * d_out];
    for i in 0..n {
        for o in 0..d_out {
            let mut acc = bv[o];
            let w_off = o * d_in;
            let x_off = i * d_in;
            for j in 0..d_in {
                acc += xv[x_off + j] * wv[w_off + j];
            }
            r[i * d_out + o] = acc - yv[i * d_out + o];
        }
    }

    let mut dlr_acc = 0.0f64;
    let mut dgw = vec![0.0f64; d_out * d_in];
    let mut dgb = vec![0.0f64; d_out];
    for o in 0..d_out {
        let mut gb = 0.0f64;
        for i in 0..n {
            gb += r[i * d_out + o];
        }
        gb *= c;
        dlr_acc -= dbn[o] * gb;
        dgb[o] = -lr_val * dbn[o];

        let w_off = o * d_in;
        for j in 0..d_in {
            let mut gw = 0.0f64;
            for i in 0..n {
                gw += r[i * d_out + o] * xv[i * d_in + j];
            }
            gw *= c;
            dlr_acc -= dwn[w_off + j] * gw;
            dgw[w_off + j] = -lr_val * dwn[w_off + j];
        }
    }

    // Reverse through g_w = c * r^T x and g_b = c * sum_i r[i, :]
    let mut dr = vec![0.0f64; n * d_out];
    let mut dx = vec![0.0f64; n * d_in];
    for i in 0..n {
        let x_off = i * d_in;
        for o in 0..d_out {
            let w_off = o * d_in;
            let mut acc = dgb[o];
            for j in 0..d_in {
                acc += dgw[w_off + j] * xv[x_off + j];
            }
            let dr_io = c * acc;
            dr[i * d_out + o] = dr_io;

            let r_io = r[i * d_out + o];
            for j in 0..d_in {
                dx[x_off + j] += c * r_io * dgw[w_off + j] + dr_io * wv[w_off + j];
            }
        }
    }

    // Reverse through r = x W^T + b - y
    let mut dw = vec![0.0f64; d_out * d_in];
    let mut db = vec![0.0f64; d_out];
    let mut dy = vec![0.0f64; n * d_out];
    for o in 0..d_out {
        let mut db_acc = alpha * dbn[o];
        for i in 0..n {
            let dr_io = dr[i * d_out + o];
            db_acc += dr_io;
            dy[i * d_out + o] = -dr_io;
        }
        db[o] = db_acc;

        let w_off = o * d_in;
        for j in 0..d_in {
            let mut dw_acc = alpha * dwn[w_off + j];
            for i in 0..n {
                dw_acc += dr[i * d_out + o] * xv[i * d_in + j];
            }
            dw[w_off + j] = dw_acc;
        }
    }

    Ok(TttLinearGrads {
        dw: from_host_f64(dw, (d_out, d_in), w.dtype(), w.device())?,
        db: from_host_f64(db, (d_out,), b.dtype(), b.device())?,
        dx: from_host_f64(dx, (n, d_in), x.dtype(), x.device())?,
        dy: from_host_f64(dy, (n, d_out), y.dtype(), y.device())?,
        dlr: from_host_f64(vec![dlr_acc], lr.shape().clone(), lr.dtype(), lr.device())?,
    })
}

// =============================== TTT-MLP (2-Layer SiLU) Inner Step ===============================

#[allow(clippy::too_many_arguments)]
fn validate_ttt_mlp_shapes(
    w1: &Tensor,
    b1: &Tensor,
    w2: &Tensor,
    b2: &Tensor,
    x: &Tensor,
    y: &Tensor,
    lr: &Tensor,
) -> Result<(usize, usize, usize, usize)> {
    let (h, d_in) = w1.dims2()?;
    let b1_dim = b1.dims1()?;
    let (d_out, w2_h) = w2.dims2()?;
    let b2_dim = b2.dims1()?;
    let (n, x_in) = x.dims2()?;
    let (yn, y_out) = y.dims2()?;
    if b1_dim != h {
        crate::bail!("ttt_mlp_step: b1 len {b1_dim} != hidden H={h}");
    }
    if w2_h != h {
        crate::bail!("ttt_mlp_step: w2 in_dim {w2_h} != hidden H={h}");
    }
    if b2_dim != d_out {
        crate::bail!("ttt_mlp_step: b2 len {b2_dim} != d_out={d_out}");
    }
    if x_in != d_in {
        crate::bail!("ttt_mlp_step: x d_in {x_in} != w1 d_in {d_in}");
    }
    if yn != n || y_out != d_out {
        crate::bail!(
            "ttt_mlp_step: y shape [{yn}, {y_out}] != [N, D_out] = [{n}, {d_out}]"
        );
    }
    if n == 0 || d_in == 0 || h == 0 || d_out == 0 {
        crate::bail!("ttt_mlp_step: dims N={n}, D_in={d_in}, H={h}, D_out={d_out} must be non-zero");
    }
    if lr.elem_count() != 1 {
        crate::bail!("ttt_mlp_step: lr must have 1 element, got {:?}", lr.dims());
    }
    Ok((n, d_in, h, d_out))
}

#[inline]
fn silu_and_derivs(u: f64) -> (f64, f64, f64) {
    // Numerically stable sigmoid s = 1 / (1 + exp(-u))
    let s = if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let eu = u.exp();
        eu / (1.0 + eu)
    };
    let s1 = s * (1.0 - s);
    let val = u * s;
    let d1 = s + u * s1;
    let d2 = s1 * (2.0 + u * (1.0 - 2.0 * s));
    (val, d1, d2)
}

/// Differentiable single-step 2-layer SiLU MLP TTT inner-loop fast-weight update.
///
/// Minimizes inner MSE `L_in = (1 / (N * D_out)) * ||silu(x W1^T + b1) W2^T + b2 - y||_F^2`
/// via one exact gradient step with learning rate `lr` and weight decay `weight_decay`.
///
/// Returns `(w1_next, b1_next, w2_next, b2_next)`, all wired into `hanzo-ml`'s autograd graph
/// for exact second-order outer differentiation into `(w1, b1, w2, b2, x, y, lr)`.
#[allow(clippy::too_many_arguments)]
pub fn ttt_mlp_step(
    w1: &Tensor,
    b1: &Tensor,
    w2: &Tensor,
    b2: &Tensor,
    x: &Tensor,
    y: &Tensor,
    lr: &Tensor,
    weight_decay: f64,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let (n, d_in, h_dim, d_out) = validate_ttt_mlp_shapes(w1, b1, w2, b2, x, y, lr)?;
    let w1v = to_host_f64(w1)?;
    let b1v = to_host_f64(b1)?;
    let w2v = to_host_f64(w2)?;
    let b2v = to_host_f64(b2)?;
    let xv = to_host_f64(x)?;
    let yv = to_host_f64(y)?;
    let lr_val = read_scalar_lr(lr)?;

    let c = 2.0 / ((n * d_out) as f64);
    let alpha = 1.0 - weight_decay;

    let mut h_act = vec![0.0f64; n * h_dim];
    let mut phi1 = vec![0.0f64; n * h_dim];
    for i in 0..n {
        let x_off = i * d_in;
        for j in 0..h_dim {
            let w1_off = j * d_in;
            let mut u = b1v[j];
            for k in 0..d_in {
                u += xv[x_off + k] * w1v[w1_off + k];
            }
            let (s_val, d1, _) = silu_and_derivs(u);
            h_act[i * h_dim + j] = s_val;
            phi1[i * h_dim + j] = d1;
        }
    }

    let mut d_yhat = vec![0.0f64; n * d_out];
    for i in 0..n {
        let h_off = i * h_dim;
        for o in 0..d_out {
            let w2_off = o * h_dim;
            let mut yh = b2v[o];
            for j in 0..h_dim {
                yh += h_act[h_off + j] * w2v[w2_off + j];
            }
            d_yhat[i * d_out + o] = c * (yh - yv[i * d_out + o]);
        }
    }

    let mut gw2 = vec![0.0f64; d_out * h_dim];
    let mut gb2 = vec![0.0f64; d_out];
    for o in 0..d_out {
        let mut gbo = 0.0f64;
        for i in 0..n {
            let dy_io = d_yhat[i * d_out + o];
            gbo += dy_io;
            let h_off = i * h_dim;
            let w2_off = o * h_dim;
            for j in 0..h_dim {
                gw2[w2_off + j] += dy_io * h_act[h_off + j];
            }
        }
        gb2[o] = gbo;
    }

    let mut du = vec![0.0f64; n * h_dim];
    for i in 0..n {
        for j in 0..h_dim {
            let mut dh = 0.0f64;
            for o in 0..d_out {
                dh += d_yhat[i * d_out + o] * w2v[o * h_dim + j];
            }
            du[i * h_dim + j] = dh * phi1[i * h_dim + j];
        }
    }

    let mut gw1 = vec![0.0f64; h_dim * d_in];
    let mut gb1 = vec![0.0f64; h_dim];
    for j in 0..h_dim {
        let mut gbj = 0.0f64;
        let w1_off = j * d_in;
        for i in 0..n {
            let du_ij = du[i * h_dim + j];
            gbj += du_ij;
            let x_off = i * d_in;
            for k in 0..d_in {
                gw1[w1_off + k] += du_ij * xv[x_off + k];
            }
        }
        gb1[j] = gbj;
    }

    let w1_next_v: Vec<f64> = w1v
        .iter()
        .zip(&gw1)
        .map(|(&w, &g)| alpha * w - lr_val * g)
        .collect();
    let b1_next_v: Vec<f64> = b1v
        .iter()
        .zip(&gb1)
        .map(|(&b, &g)| alpha * b - lr_val * g)
        .collect();
    let w2_next_v: Vec<f64> = w2v
        .iter()
        .zip(&gw2)
        .map(|(&w, &g)| alpha * w - lr_val * g)
        .collect();
    let b2_next_v: Vec<f64> = b2v
        .iter()
        .zip(&gb2)
        .map(|(&b, &g)| alpha * b - lr_val * g)
        .collect();

    let w1_raw = from_host_f64(w1_next_v, (h_dim, d_in), w1.dtype(), w1.device())?;
    let b1_raw = from_host_f64(b1_next_v, (h_dim,), b1.dtype(), b1.device())?;
    let w2_raw = from_host_f64(w2_next_v, (d_out, h_dim), w2.dtype(), w2.device())?;
    let b2_raw = from_host_f64(b2_next_v, (d_out,), b2.dtype(), b2.device())?;

    let track_grad = [w1, b1, w2, b2, x, y, lr].iter().any(|t| t.track_op());
    if !track_grad {
        return Ok((w1_raw, b1_raw, w2_raw, b2_raw));
    }

    let make_op = |output: TttMlpOutput| {
        BackpropOp::new(&[w1, b1, w2, b2, x, y, lr], |args| {
            crate::op::Op::TttMlpStep {
                w1: args[0].clone(),
                b1: args[1].clone(),
                w2: args[2].clone(),
                b2: args[3].clone(),
                x: args[4].clone(),
                y: args[5].clone(),
                lr: args[6].clone(),
                weight_decay,
                output,
            }
        })
    };

    Ok((
        attach_op(w1_raw, make_op(TttMlpOutput::W1))?,
        attach_op(b1_raw, make_op(TttMlpOutput::B1))?,
        attach_op(w2_raw, make_op(TttMlpOutput::W2))?,
        attach_op(b2_raw, make_op(TttMlpOutput::B2))?,
    ))
}

/// Standalone exact analytical second-order outer adjoint for [`ttt_mlp_step`].
#[allow(clippy::too_many_arguments)]
pub fn ttt_mlp_step_bwd(
    w1: &Tensor,
    b1: &Tensor,
    w2: &Tensor,
    b2: &Tensor,
    x: &Tensor,
    y: &Tensor,
    lr: &Tensor,
    weight_decay: f64,
    dw1_next: Option<&Tensor>,
    db1_next: Option<&Tensor>,
    dw2_next: Option<&Tensor>,
    db2_next: Option<&Tensor>,
) -> Result<TttMlpGrads> {
    let (n, d_in, h_dim, d_out) = validate_ttt_mlp_shapes(w1, b1, w2, b2, x, y, lr)?;
    let w1v = to_host_f64(w1)?;
    let b1v = to_host_f64(b1)?;
    let w2v = to_host_f64(w2)?;
    let b2v = to_host_f64(b2)?;
    let xv = to_host_f64(x)?;
    let yv = to_host_f64(y)?;
    let lr_val = read_scalar_lr(lr)?;

    let dw1n = match dw1_next {
        Some(t) => to_host_f64(t)?,
        None => vec![0.0f64; h_dim * d_in],
    };
    let db1n = match db1_next {
        Some(t) => to_host_f64(t)?,
        None => vec![0.0f64; h_dim],
    };
    let dw2n = match dw2_next {
        Some(t) => to_host_f64(t)?,
        None => vec![0.0f64; d_out * h_dim],
    };
    let db2n = match db2_next {
        Some(t) => to_host_f64(t)?,
        None => vec![0.0f64; d_out],
    };

    let c = 2.0 / ((n * d_out) as f64);
    let alpha = 1.0 - weight_decay;

    // 1. Recompute inner forward + inner backward intermediates in f64.
    let mut h_act = vec![0.0f64; n * h_dim];
    let mut phi1 = vec![0.0f64; n * h_dim];
    let mut phi2 = vec![0.0f64; n * h_dim];
    for i in 0..n {
        let x_off = i * d_in;
        for j in 0..h_dim {
            let w1_off = j * d_in;
            let mut u = b1v[j];
            for k in 0..d_in {
                u += xv[x_off + k] * w1v[w1_off + k];
            }
            let (s_val, d1, d2) = silu_and_derivs(u);
            h_act[i * h_dim + j] = s_val;
            phi1[i * h_dim + j] = d1;
            phi2[i * h_dim + j] = d2;
        }
    }

    let mut d_yhat = vec![0.0f64; n * d_out];
    for i in 0..n {
        let h_off = i * h_dim;
        for o in 0..d_out {
            let w2_off = o * h_dim;
            let mut yh = b2v[o];
            for j in 0..h_dim {
                yh += h_act[h_off + j] * w2v[w2_off + j];
            }
            d_yhat[i * d_out + o] = c * (yh - yv[i * d_out + o]);
        }
    }

    let mut gw2 = vec![0.0f64; d_out * h_dim];
    let mut gb2 = vec![0.0f64; d_out];
    for o in 0..d_out {
        let mut gbo = 0.0f64;
        for i in 0..n {
            let dy_io = d_yhat[i * d_out + o];
            gbo += dy_io;
            let h_off = i * h_dim;
            let w2_off = o * h_dim;
            for j in 0..h_dim {
                gw2[w2_off + j] += dy_io * h_act[h_off + j];
            }
        }
        gb2[o] = gbo;
    }

    let mut d_h = vec![0.0f64; n * h_dim];
    let mut d_u = vec![0.0f64; n * h_dim];
    for i in 0..n {
        for j in 0..h_dim {
            let mut dh = 0.0f64;
            for o in 0..d_out {
                dh += d_yhat[i * d_out + o] * w2v[o * h_dim + j];
            }
            d_h[i * h_dim + j] = dh;
            d_u[i * h_dim + j] = dh * phi1[i * h_dim + j];
        }
    }

    let mut gw1 = vec![0.0f64; h_dim * d_in];
    let mut gb1 = vec![0.0f64; h_dim];
    for j in 0..h_dim {
        let mut gbj = 0.0f64;
        let w1_off = j * d_in;
        for i in 0..n {
            let du_ij = d_u[i * h_dim + j];
            gbj += du_ij;
            let x_off = i * d_in;
            for k in 0..d_in {
                gw1[w1_off + k] += du_ij * xv[x_off + k];
            }
        }
        gb1[j] = gbj;
    }

    // 2. Outer reverse pass through the fast-weight updates.
    let mut dlr_acc = 0.0f64;
    for (&dn, &g) in dw1n.iter().zip(&gw1) {
        dlr_acc -= dn * g;
    }
    for (&dn, &g) in db1n.iter().zip(&gb1) {
        dlr_acc -= dn * g;
    }
    for (&dn, &g) in dw2n.iter().zip(&gw2) {
        dlr_acc -= dn * g;
    }
    for (&dn, &g) in db2n.iter().zip(&gb2) {
        dlr_acc -= dn * g;
    }

    let dgw1: Vec<f64> = dw1n.iter().map(|&d| -lr_val * d).collect();
    let dgb1: Vec<f64> = db1n.iter().map(|&d| -lr_val * d).collect();
    let dgw2: Vec<f64> = dw2n.iter().map(|&d| -lr_val * d).collect();
    let dgb2: Vec<f64> = db2n.iter().map(|&d| -lr_val * d).collect();

    let mut dw1: Vec<f64> = dw1n.iter().map(|&d| alpha * d).collect();
    let mut db1: Vec<f64> = db1n.iter().map(|&d| alpha * d).collect();
    let mut dw2: Vec<f64> = dw2n.iter().map(|&d| alpha * d).collect();
    let mut db2: Vec<f64> = db2n.iter().map(|&d| alpha * d).collect();
    let mut dx = vec![0.0f64; n * d_in];
    let mut dy = vec![0.0f64; n * d_out];

    // 3. Reverse through g_w1 = d_u^T x and g_b1 = sum_i d_u[i, :]
    let mut d_du = vec![0.0f64; n * h_dim];
    for i in 0..n {
        let x_off = i * d_in;
        for j in 0..h_dim {
            let w1_off = j * d_in;
            let mut acc = dgb1[j];
            for k in 0..d_in {
                acc += xv[x_off + k] * dgw1[w1_off + k];
            }
            d_du[i * h_dim + j] = acc;
            let du_ij = d_u[i * h_dim + j];
            for k in 0..d_in {
                dx[x_off + k] += du_ij * dgw1[w1_off + k];
            }
        }
    }

    // 4. Reverse through d_u = d_h * phi1(u)
    let mut d_dh = vec![0.0f64; n * h_dim];
    let mut du_total = vec![0.0f64; n * h_dim];
    for idx in 0..(n * h_dim) {
        d_dh[idx] = d_du[idx] * phi1[idx];
        du_total[idx] = d_du[idx] * d_h[idx] * phi2[idx];
    }

    // 5. Reverse through d_h = d_yhat @ w2
    let mut d_dyhat = vec![0.0f64; n * d_out];
    for i in 0..n {
        let h_off = i * h_dim;
        for o in 0..d_out {
            let w2_off = o * h_dim;
            let mut acc = 0.0f64;
            let dy_io = d_yhat[i * d_out + o];
            for j in 0..h_dim {
                let d_dh_ij = d_dh[h_off + j];
                acc += d_dh_ij * w2v[w2_off + j];
                dw2[w2_off + j] += dy_io * d_dh_ij;
            }
            d_dyhat[i * d_out + o] = acc;
        }
    }

    // 6. Reverse through g_w2 = d_yhat^T @ h_act and g_b2 = sum_i d_yhat[i, :]
    let mut dh_total = vec![0.0f64; n * h_dim];
    for i in 0..n {
        let h_off = i * h_dim;
        for o in 0..d_out {
            let w2_off = o * h_dim;
            let mut acc = dgb2[o];
            for j in 0..h_dim {
                acc += h_act[h_off + j] * dgw2[w2_off + j];
            }
            d_dyhat[i * d_out + o] += acc;
            let dy_io = d_yhat[i * d_out + o];
            for j in 0..h_dim {
                dh_total[h_off + j] += dy_io * dgw2[w2_off + j];
            }
        }
    }

    // 7. Reverse through d_yhat = c * (y_hat - y)
    let mut dy_hat = vec![0.0f64; n * d_out];
    for idx in 0..(n * d_out) {
        let g = c * d_dyhat[idx];
        dy_hat[idx] = g;
        dy[idx] = -g;
    }

    // 8. Reverse through y_hat = h_act @ w2^T + b2
    for i in 0..n {
        let h_off = i * h_dim;
        for o in 0..d_out {
            let g_io = dy_hat[i * d_out + o];
            db2[o] += g_io;
            let w2_off = o * h_dim;
            for j in 0..h_dim {
                dw2[w2_off + j] += g_io * h_act[h_off + j];
                dh_total[h_off + j] += g_io * w2v[w2_off + j];
            }
        }
    }

    // 9. Reverse through h_act = silu(u)
    for idx in 0..(n * h_dim) {
        du_total[idx] += dh_total[idx] * phi1[idx];
    }

    // 10. Reverse through u = x @ w1^T + b1
    for i in 0..n {
        let x_off = i * d_in;
        for j in 0..h_dim {
            let g_ij = du_total[i * h_dim + j];
            db1[j] += g_ij;
            let w1_off = j * d_in;
            for k in 0..d_in {
                dw1[w1_off + k] += g_ij * xv[x_off + k];
                dx[x_off + k] += g_ij * w1v[w1_off + k];
            }
        }
    }

    Ok(TttMlpGrads {
        dw1: from_host_f64(dw1, (h_dim, d_in), w1.dtype(), w1.device())?,
        db1: from_host_f64(db1, (h_dim,), b1.dtype(), b1.device())?,
        dw2: from_host_f64(dw2, (d_out, h_dim), w2.dtype(), w2.device())?,
        db2: from_host_f64(db2, (d_out,), b2.dtype(), b2.device())?,
        dx: from_host_f64(dx, (n, d_in), x.dtype(), x.device())?,
        dy: from_host_f64(dy, (n, d_out), y.dtype(), y.device())?,
        dlr: from_host_f64(vec![dlr_acc], lr.shape().clone(), lr.dtype(), lr.device())?,
    })
}
