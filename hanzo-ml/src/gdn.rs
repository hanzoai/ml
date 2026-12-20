//! Backend-independent production Gated DeltaNet (GDN) operators powered by canonical
//! `hanzo-kernel` DSL artifacts (Metal, CUDA, Vulkan).
//!
//! All operators are gated behind [`crate::quantized::dsl::gdn_impl`] (`ML_GDN_IMPL`,
//! defaulting to `legacy`), returning `Ok(None)` when legacy execution is active or when a
//! backend/shape/dtype does not have a committed DSL specialization, so callers fall back cleanly
//! without duplicating backend-specific dispatch logic.

#![allow(unused_variables, unused_mut, unreachable_code, dead_code)]

#[allow(unused_imports)]
use crate::op::BackpropOp;
use crate::quantized::dsl::{self, QkImpl};
#[allow(unused_imports)]
use crate::{DType, Result, Storage, Tensor};

fn ensure_contiguous_offset_zero(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() && t.layout().start_offset() == 0 {
        Ok(t.clone())
    } else {
        t.force_contiguous()
    }
}

fn ensure_contiguous_view(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

/// Single-token GDN causal conv1d decode step (`k = 4`, in-place `conv_state` shift + SiLU).
///
/// - `x`: `[batch, 1, conv_dim]` or `[batch, conv_dim]` (`F32`, `F16`, or `BF16` on Metal/CUDA;
///   `F32` on Vulkan)
/// - `weight`: `[conv_dim, 4]` or `[conv_dim, 1, 4]` (same dtype as `x`)
/// - `conv_state`: `[batch, conv_dim, 4]` (same dtype as `x`), updated in place (or replaced with
///   a contiguous copy if it was non-contiguous)
///
/// Returns `Ok(Some(out))` with shape `[batch, 1, conv_dim]` in `x.dtype()` when `ML_GDN_IMPL=dsl`
/// handled the op, or `Ok(None)` to fall back to the legacy path.
pub fn try_conv1d_step(
    x: &Tensor,
    weight: &Tensor,
    conv_state: &mut Tensor,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[x, weight, conv_state]) {
        return Ok(None);
    }
    if dsl::select_impl(
        dsl::QkBackend::from_device(x.device()),
        dsl::QkOp::Gdn {
            seq_len: 1,
            k_dim: 128,
            v_dim: 128,
        },
    ) != QkImpl::Dsl
    {
        return Ok(None);
    }
    let (batch, conv_dim) = match x.dims() {
        [b, 1, c] => (*b, *c),
        [b, c] => (*b, *c),
        _ => return Ok(None),
    };
    let (s_b, s_c, s_k) = conv_state.dims3()?;
    if s_b != batch || s_c != conv_dim || s_k != 4 {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let w = if weight.rank() == 3 && weight.dim(1)? == 1 {
        weight.squeeze(1)?
    } else {
        weight.clone()
    };
    if w.dims() != [conv_dim, 4] {
        return Ok(None);
    }
    let w = if w.dtype() == dtype {
        w
    } else {
        w.to_dtype(dtype)?
    };
    if conv_state.dtype() != dtype {
        *conv_state = conv_state.to_dtype(dtype)?;
    }

    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let x_c = ensure_contiguous_view(x)?;
            let w_c = ensure_contiguous_view(&w)?;
            if !conv_state.is_contiguous() {
                *conv_state = conv_state.contiguous()?;
            }
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (mut ss, sl) = conv_state.storage_mut_and_layout();
            let (Storage::Cuda(xs), Storage::Cuda(ws), Storage::Cuda(ss)) = (&*xs, &*ws, &mut *ss)
            else {
                return Ok(None);
            };
            let out_s = dev.gdn_conv1d_step_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                conv_dim,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out_s),
                (batch, 1, conv_dim),
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let x_c = ensure_contiguous_view(x)?;
            let w_c = ensure_contiguous_view(&w)?;
            if !conv_state.is_contiguous() {
                *conv_state = conv_state.contiguous()?;
            }
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (mut ss, sl) = conv_state.storage_mut_and_layout();
            let (Storage::Rocm(xs), Storage::Rocm(ws), Storage::Rocm(ss)) = (&*xs, &*ws, &mut *ss)
            else {
                return Ok(None);
            };
            let out_s = dev.gdn_conv1d_step_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                conv_dim,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out_s),
                (batch, 1, conv_dim),
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let x_c = ensure_contiguous_view(x)?;
            let w_c = ensure_contiguous_view(&w)?;
            if !conv_state.is_contiguous() {
                *conv_state = conv_state.contiguous()?;
            }
            let elem_bytes = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(batch * conv_dim, dtype, "gdn_conv1d_step_dsl_out")?;
            {
                let (xs, xl) = x_c.storage_and_layout();
                let (ws, wl) = w_c.storage_and_layout();
                let (mut ss, sl) = conv_state.storage_mut_and_layout();
                let (Storage::Metal(xs), Storage::Metal(ws), Storage::Metal(ss)) =
                    (&*xs, &*ws, &mut *ss)
                else {
                    return Ok(None);
                };
                dev.gdn_conv1d_step_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * elem_bytes),
                    (ws.buffer(), wl.start_offset() * elem_bytes),
                    (ss.buffer(), sl.start_offset() * elem_bytes),
                    (&out_buf, 0),
                    batch,
                    conv_dim,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), batch * conv_dim, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                (batch, 1, conv_dim),
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let x_c = ensure_contiguous_offset_zero(x)?;
            let w_c = ensure_contiguous_offset_zero(&w)?;
            if !conv_state.is_contiguous() || conv_state.layout().start_offset() != 0 {
                *conv_state = conv_state.force_contiguous()?;
            }
            let (xs, _) = x_c.storage_and_layout();
            let (ws, _) = w_c.storage_and_layout();
            let (mut ss, _) = conv_state.storage_mut_and_layout();
            let (Storage::Vulkan(xs), Storage::Vulkan(ws), Storage::Vulkan(ss)) =
                (&*xs, &*ws, &mut *ss)
            else {
                return Ok(None);
            };
            let out_s = dev.gdn_conv1d_step_dsl(xs, ws, ss, batch, conv_dim)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out_s),
                (batch, 1, conv_dim),
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Stateful GDN causal conv1d for one-shot or chunked prefill (`k = 4`, SiLU fused).
///
/// - `x_t`: `[batch, conv_dim, seq_len]` (`F32`, `F16`, or `BF16` on Metal/CUDA; `F32` on Vulkan)
/// - `weight`: `[conv_dim, 4]` or `[conv_dim, 1, 4]`
/// - `state_in`: `[batch, conv_dim, 4]` (used when `has_state == true`; ignored when `false`)
///
/// Returns `Ok(Some((out_t, state_out)))` where `out_t` is `[batch, conv_dim, seq_len]` and
/// `state_out` is `[batch, conv_dim, 4]` holding the exact trailing 4 tokens for subsequent chunks
/// or decode steps.
pub fn try_conv1d_stateful(
    x_t: &Tensor,
    weight: &Tensor,
    state_in: &Tensor,
    has_state: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    if crate::autograd_live::blocked(&[x_t, weight, state_in]) {
        return Ok(None);
    }
    let (batch, conv_dim, seq_len) = x_t.dims3()?;
    if dsl::select_impl(
        dsl::QkBackend::from_device(x_t.device()),
        dsl::QkOp::Gdn {
            seq_len,
            k_dim: 128,
            v_dim: 128,
        },
    ) != QkImpl::Dsl
    {
        return Ok(None);
    }
    if state_in.dims() != [batch, conv_dim, 4] {
        return Ok(None);
    }
    let dtype = x_t.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let w = if weight.rank() == 3 && weight.dim(1)? == 1 {
        weight.squeeze(1)?
    } else {
        weight.clone()
    };
    if w.dims() != [conv_dim, 4] {
        return Ok(None);
    }
    let w = if w.dtype() == dtype {
        w
    } else {
        w.to_dtype(dtype)?
    };
    let s_in = if state_in.dtype() == dtype {
        state_in.clone()
    } else {
        state_in.to_dtype(dtype)?
    };

    match x_t.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let x_c = ensure_contiguous_view(x_t)?;
            let w_c = ensure_contiguous_view(&w)?;
            let s_c = ensure_contiguous_view(&s_in)?;
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (Storage::Cuda(xs), Storage::Cuda(ws), Storage::Cuda(ss)) = (&*xs, &*ws, &*ss)
            else {
                return Ok(None);
            };
            let (out_s, state_out_s) = dev.gdn_conv1d_stateful_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                conv_dim,
                seq_len,
                has_state,
            )?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Cuda(out_s),
                    (batch, conv_dim, seq_len),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Cuda(state_out_s),
                    (batch, conv_dim, 4),
                    BackpropOp::none(),
                    false,
                ),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let x_c = ensure_contiguous_view(x_t)?;
            let w_c = ensure_contiguous_view(&w)?;
            let s_c = ensure_contiguous_view(&s_in)?;
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (Storage::Rocm(xs), Storage::Rocm(ws), Storage::Rocm(ss)) = (&*xs, &*ws, &*ss)
            else {
                return Ok(None);
            };
            let (out_s, state_out_s) = dev.gdn_conv1d_stateful_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                conv_dim,
                seq_len,
                has_state,
            )?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Rocm(out_s),
                    (batch, conv_dim, seq_len),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Rocm(state_out_s),
                    (batch, conv_dim, 4),
                    BackpropOp::none(),
                    false,
                ),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let x_c = ensure_contiguous_view(x_t)?;
            let w_c = ensure_contiguous_view(&w)?;
            let s_c = ensure_contiguous_view(&s_in)?;
            let elem_bytes = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(
                batch * conv_dim * seq_len,
                dtype,
                "gdn_conv1d_stateful_dsl_out",
            )?;
            let state_buf =
                dev.new_buffer(batch * conv_dim * 4, dtype, "gdn_conv1d_stateful_dsl_state")?;
            {
                let (xs, xl) = x_c.storage_and_layout();
                let (ws, wl) = w_c.storage_and_layout();
                let (ss, sl) = s_c.storage_and_layout();
                let (Storage::Metal(xs), Storage::Metal(ws), Storage::Metal(ss)) =
                    (&*xs, &*ws, &*ss)
                else {
                    return Ok(None);
                };
                dev.gdn_conv1d_stateful_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * elem_bytes),
                    (ws.buffer(), wl.start_offset() * elem_bytes),
                    (ss.buffer(), sl.start_offset() * elem_bytes),
                    (&state_buf, 0),
                    (&out_buf, 0),
                    batch,
                    conv_dim,
                    seq_len,
                    has_state,
                )?;
            }
            let out_s =
                crate::MetalStorage::new(out_buf, dev.clone(), batch * conv_dim * seq_len, dtype);
            let st_s =
                crate::MetalStorage::new(state_buf, dev.clone(), batch * conv_dim * 4, dtype);
            Ok(Some((
                Tensor::from_storage(
                    Storage::Metal(out_s),
                    (batch, conv_dim, seq_len),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Metal(st_s),
                    (batch, conv_dim, 4),
                    BackpropOp::none(),
                    false,
                ),
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let x_c = ensure_contiguous_offset_zero(x_t)?;
            let w_c = ensure_contiguous_offset_zero(&w)?;
            let s_c = ensure_contiguous_offset_zero(&s_in)?;
            let (xs, _) = x_c.storage_and_layout();
            let (ws, _) = w_c.storage_and_layout();
            let (ss, _) = s_c.storage_and_layout();
            let (Storage::Vulkan(xs), Storage::Vulkan(ws), Storage::Vulkan(ss)) =
                (&*xs, &*ws, &*ss)
            else {
                return Ok(None);
            };
            let (out_s, state_out_s) =
                dev.gdn_conv1d_stateful_dsl(xs, ws, ss, batch, conv_dim, seq_len, has_state)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Vulkan(out_s),
                    (batch, conv_dim, seq_len),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Vulkan(state_out_s),
                    (batch, conv_dim, 4),
                    BackpropOp::none(),
                    false,
                ),
            )))
        }
        _ => Ok(None),
    }
}

/// Fused GDN gating: `beta = sigmoid(b)`, `g = -exp(a_log) * softplus(a + dt_bias)`.
///
/// - `b`, `a`: `[..., num_heads]` (`F32`, `F16`, or `BF16` on Metal/CUDA; `F32` on Vulkan)
/// - `a_log`, `dt_bias`: `[num_heads]` (converted to `F32` if needed)
///
/// Returns `Ok(Some((beta, g)))` with the same shape and dtype as `b`.
pub fn try_gating(
    b: &Tensor,
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    if crate::autograd_live::blocked(&[b, a, a_log, dt_bias]) {
        return Ok(None);
    }
    if b.shape() != a.shape() || b.rank() == 0 {
        return Ok(None);
    }
    let dtype = b.dtype();
    if a.dtype() != dtype || !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let num_heads = b.dims()[b.rank() - 1];
    let total = b.elem_count();
    if num_heads == 0 || total == 0 || !total.is_multiple_of(num_heads) {
        return Ok(None);
    }
    let batch_tokens = total / num_heads;
    if dsl::select_impl(
        dsl::QkBackend::from_device(b.device()),
        dsl::QkOp::Gdn {
            seq_len: batch_tokens,
            k_dim: 128,
            v_dim: 128,
        },
    ) != QkImpl::Dsl
    {
        return Ok(None);
    }
    let al = if a_log.dtype() == DType::F32 {
        a_log.clone()
    } else {
        a_log.to_dtype(DType::F32)?
    };
    let dt = if dt_bias.dtype() == DType::F32 {
        dt_bias.clone()
    } else {
        dt_bias.to_dtype(DType::F32)?
    };
    let out_shape = b.shape().clone();

    match b.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let b_c = ensure_contiguous_view(b)?;
            let a_c = ensure_contiguous_view(a)?;
            let al_c = ensure_contiguous_view(&al)?;
            let dt_c = ensure_contiguous_view(&dt)?;
            let (bs, bl) = b_c.storage_and_layout();
            let (as_, al_l) = a_c.storage_and_layout();
            let (als, all) = al_c.storage_and_layout();
            let (dts, dtl) = dt_c.storage_and_layout();
            let (Storage::Cuda(bs), Storage::Cuda(as_), Storage::Cuda(als), Storage::Cuda(dts)) =
                (&*bs, &*as_, &*als, &*dts)
            else {
                return Ok(None);
            };
            let (beta_s, g_s) = dev.gdn_gating_io_dsl(
                dtype,
                (bs, bl.start_offset()),
                (as_, al_l.start_offset()),
                (als, all.start_offset()),
                (dts, dtl.start_offset()),
                batch_tokens,
                num_heads,
            )?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Cuda(beta_s),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Cuda(g_s), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let b_c = ensure_contiguous_view(b)?;
            let a_c = ensure_contiguous_view(a)?;
            let al_c = ensure_contiguous_view(&al)?;
            let dt_c = ensure_contiguous_view(&dt)?;
            let (bs, bl) = b_c.storage_and_layout();
            let (as_, al_l) = a_c.storage_and_layout();
            let (als, all) = al_c.storage_and_layout();
            let (dts, dtl) = dt_c.storage_and_layout();
            let (Storage::Rocm(bs), Storage::Rocm(as_), Storage::Rocm(als), Storage::Rocm(dts)) =
                (&*bs, &*as_, &*als, &*dts)
            else {
                return Ok(None);
            };
            let (beta_s, g_s) = dev.gdn_gating_io_dsl(
                dtype,
                (bs, bl.start_offset()),
                (as_, al_l.start_offset()),
                (als, all.start_offset()),
                (dts, dtl.start_offset()),
                batch_tokens,
                num_heads,
            )?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Rocm(beta_s),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Rocm(g_s), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let b_c = ensure_contiguous_view(b)?;
            let a_c = ensure_contiguous_view(a)?;
            let al_c = ensure_contiguous_view(&al)?;
            let dt_c = ensure_contiguous_view(&dt)?;
            let elem_bytes = dtype.size_in_bytes();
            let beta_buf = dev.new_buffer(total, dtype, "gdn_gating_dsl_beta")?;
            let g_buf = dev.new_buffer(total, dtype, "gdn_gating_dsl_g")?;
            {
                let (bs, bl) = b_c.storage_and_layout();
                let (as_, al_l) = a_c.storage_and_layout();
                let (als, all) = al_c.storage_and_layout();
                let (dts, dtl) = dt_c.storage_and_layout();
                let (
                    Storage::Metal(bs),
                    Storage::Metal(as_),
                    Storage::Metal(als),
                    Storage::Metal(dts),
                ) = (&*bs, &*as_, &*als, &*dts)
                else {
                    return Ok(None);
                };
                dev.gdn_gating_io_dsl(
                    dtype,
                    (bs.buffer(), bl.start_offset() * elem_bytes),
                    (as_.buffer(), al_l.start_offset() * elem_bytes),
                    (als.buffer(), all.start_offset() * 4),
                    (dts.buffer(), dtl.start_offset() * 4),
                    (&beta_buf, 0),
                    (&g_buf, 0),
                    batch_tokens,
                    num_heads,
                )?;
            }
            let beta_s = crate::MetalStorage::new(beta_buf, dev.clone(), total, dtype);
            let g_s = crate::MetalStorage::new(g_buf, dev.clone(), total, dtype);
            Ok(Some((
                Tensor::from_storage(
                    Storage::Metal(beta_s),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Metal(g_s), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let b_c = ensure_contiguous_offset_zero(b)?;
            let a_c = ensure_contiguous_offset_zero(a)?;
            let al_c = ensure_contiguous_offset_zero(&al)?;
            let dt_c = ensure_contiguous_offset_zero(&dt)?;
            let (bs, _) = b_c.storage_and_layout();
            let (as_, _) = a_c.storage_and_layout();
            let (als, _) = al_c.storage_and_layout();
            let (dts, _) = dt_c.storage_and_layout();
            let (
                Storage::Vulkan(bs),
                Storage::Vulkan(as_),
                Storage::Vulkan(als),
                Storage::Vulkan(dts),
            ) = (&*bs, &*as_, &*als, &*dts)
            else {
                return Ok(None);
            };
            let (beta_s, g_s) =
                dev.gdn_gating_io_dsl(bs, as_, als, dts, batch_tokens, num_heads)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Vulkan(beta_s),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Vulkan(g_s), out_shape, BackpropOp::none(), false),
            )))
        }
        _ => Ok(None),
    }
}

/// Fused GDN gated delta rule recurrence scan (single-token decode or multi-token prefill/chunk).
///
/// - `q`, `k`: `[batch, seq, num_v_heads, k_dim]` (`F32`/`F16`/`BF16` on Metal/CUDA; `F32` on Vulkan)
/// - `v`: `[batch, seq, num_v_heads, v_dim]` (same dtype as `q`)
/// - `g`, `beta`: `[batch, seq, num_v_heads]` (same dtype as `q`)
/// - `state`: `[batch, num_v_heads, k_dim, v_dim]` (`F32`), updated in place
/// - `apply_q_scale`: when `true`, scales `q` by `1 / sqrt(k_dim)` (matching Engine's
///   `gated_delta_rule_recurrence` contract).
///
/// Returns `Ok(Some(out))` with shape `[batch, seq, num_v_heads, v_dim]` in `q.dtype()`.
#[allow(clippy::too_many_arguments)]
pub fn try_recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    apply_q_scale: bool,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[q, k, v, g, beta, state]) {
        return Ok(None);
    }
    let (b, seq, nh, kd) = q.dims4()?;
    let vd = v.dim(3)?;
    if dsl::select_impl(
        dsl::QkBackend::from_device(q.device()),
        dsl::QkOp::Gdn {
            seq_len: seq,
            k_dim: kd,
            v_dim: vd,
        },
    ) != QkImpl::Dsl
    {
        return Ok(None);
    }
    if !matches!((kd, vd), (128, 128) | (64, 64)) {
        return Ok(None);
    }
    let dtype = q.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    if state.dims() != [b, nh, kd, vd] {
        return Ok(None);
    }
    #[cfg(feature = "vulkan")]
    if q.device().is_vulkan() && dtype != DType::F32 {
        return Ok(None);
    }

    let bh = b * nh;
    let q_scaled = if apply_q_scale {
        let scale = 1.0 / (kd as f64).sqrt();
        (q.to_dtype(DType::F32)? * scale)?.to_dtype(dtype)?
    } else {
        q.clone()
    };

    // Transpose [B, S, H, D] -> [BH, S, D] (no-op reshape when S == 1).
    let to_bh_sd = |t: &Tensor, d: usize| -> Result<Tensor> {
        let t = if t.dtype() == dtype {
            t.clone()
        } else {
            t.to_dtype(dtype)?
        };
        if seq == 1 {
            t.reshape((bh, 1, d))?.contiguous()
        } else {
            t.transpose(1, 2)?.contiguous()?.reshape((bh, seq, d))
        }
    };
    let to_bh_s = |t: &Tensor| -> Result<Tensor> {
        let t = if t.dtype() == dtype {
            t.clone()
        } else {
            t.to_dtype(dtype)?
        };
        if seq == 1 {
            t.reshape((bh, 1))?.contiguous()
        } else {
            t.transpose(1, 2)?.contiguous()?.reshape((bh, seq))
        }
    };

    let q_bh = to_bh_sd(&q_scaled, kd)?;
    let k_bh = to_bh_sd(k, kd)?;
    let v_bh = to_bh_sd(v, vd)?;
    let g_bh = to_bh_s(g)?;
    let beta_bh = to_bh_s(beta)?;

    let orig_state_dtype = state.dtype();
    let mut state_f32 = if orig_state_dtype == DType::F32
        && state.is_contiguous()
        && (!q.device().is_vulkan() || state.layout().start_offset() == 0)
    {
        state.clone()
    } else {
        let s = state.to_dtype(DType::F32)?;
        if q.device().is_vulkan() {
            ensure_contiguous_offset_zero(&s)?
        } else {
            ensure_contiguous_view(&s)?
        }
    };

    let out_bh: Tensor = match q.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let (qs, ql) = q_bh.storage_and_layout();
            let (ks, kl) = k_bh.storage_and_layout();
            let (vs, vl) = v_bh.storage_and_layout();
            let (gs, gl) = g_bh.storage_and_layout();
            let (bs, bl) = beta_bh.storage_and_layout();
            let (mut ss, sl) = state_f32.storage_mut_and_layout();
            let (
                Storage::Cuda(qs),
                Storage::Cuda(ks),
                Storage::Cuda(vs),
                Storage::Cuda(gs),
                Storage::Cuda(bs),
                Storage::Cuda(ss),
            ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &mut *ss)
            else {
                return Ok(None);
            };
            let out_s = dev.gdn_scan_lanes_io_dsl(
                dtype,
                (qs, ql.start_offset()),
                (ks, kl.start_offset()),
                (vs, vl.start_offset()),
                (gs, gl.start_offset()),
                (bs, bl.start_offset()),
                (ss, sl.start_offset()),
                bh,
                seq,
                kd,
                vd,
            )?;
            Tensor::from_storage(
                Storage::Cuda(out_s),
                (bh, seq, vd),
                BackpropOp::none(),
                false,
            )
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let (qs, ql) = q_bh.storage_and_layout();
            let (ks, kl) = k_bh.storage_and_layout();
            let (vs, vl) = v_bh.storage_and_layout();
            let (gs, gl) = g_bh.storage_and_layout();
            let (bs, bl) = beta_bh.storage_and_layout();
            let (mut ss, sl) = state_f32.storage_mut_and_layout();
            let (
                Storage::Rocm(qs),
                Storage::Rocm(ks),
                Storage::Rocm(vs),
                Storage::Rocm(gs),
                Storage::Rocm(bs),
                Storage::Rocm(ss),
            ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &mut *ss)
            else {
                return Ok(None);
            };
            let out_s = dev.gdn_scan_lanes_io_dsl(
                dtype,
                (qs, ql.start_offset()),
                (ks, kl.start_offset()),
                (vs, vl.start_offset()),
                (gs, gl.start_offset()),
                (bs, bl.start_offset()),
                (ss, sl.start_offset()),
                bh,
                seq,
                kd,
                vd,
            )?;
            Tensor::from_storage(
                Storage::Rocm(out_s),
                (bh, seq, vd),
                BackpropOp::none(),
                false,
            )
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let elem_bytes = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(bh * seq * vd, dtype, "gdn_scan_lanes_io_dsl_out")?;
            {
                let (qs, ql) = q_bh.storage_and_layout();
                let (ks, kl) = k_bh.storage_and_layout();
                let (vs, vl) = v_bh.storage_and_layout();
                let (gs, gl) = g_bh.storage_and_layout();
                let (bs, bl) = beta_bh.storage_and_layout();
                let (mut ss, sl) = state_f32.storage_mut_and_layout();
                let (
                    Storage::Metal(qs),
                    Storage::Metal(ks),
                    Storage::Metal(vs),
                    Storage::Metal(gs),
                    Storage::Metal(bs),
                    Storage::Metal(ss),
                ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &mut *ss)
                else {
                    return Ok(None);
                };
                dev.gdn_scan_lanes_io_dsl(
                    dtype,
                    (qs.buffer(), ql.start_offset() * elem_bytes),
                    (ks.buffer(), kl.start_offset() * elem_bytes),
                    (vs.buffer(), vl.start_offset() * elem_bytes),
                    (gs.buffer(), gl.start_offset() * elem_bytes),
                    (bs.buffer(), bl.start_offset() * elem_bytes),
                    (ss.buffer(), sl.start_offset() * 4),
                    (&out_buf, 0),
                    bh,
                    seq,
                    kd,
                    vd,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), bh * seq * vd, dtype);
            Tensor::from_storage(
                Storage::Metal(out_s),
                (bh, seq, vd),
                BackpropOp::none(),
                false,
            )
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            let q_c = ensure_contiguous_offset_zero(&q_bh)?;
            let k_c = ensure_contiguous_offset_zero(&k_bh)?;
            let v_c = ensure_contiguous_offset_zero(&v_bh)?;
            let g_c = ensure_contiguous_offset_zero(&g_bh)?;
            let b_c = ensure_contiguous_offset_zero(&beta_bh)?;
            let (qs, _) = q_c.storage_and_layout();
            let (ks, _) = k_c.storage_and_layout();
            let (vs, _) = v_c.storage_and_layout();
            let (gs, _) = g_c.storage_and_layout();
            let (bs, _) = b_c.storage_and_layout();
            let (mut ss, _) = state_f32.storage_mut_and_layout();
            let (
                Storage::Vulkan(qs),
                Storage::Vulkan(ks),
                Storage::Vulkan(vs),
                Storage::Vulkan(gs),
                Storage::Vulkan(bs),
                Storage::Vulkan(ss),
            ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &mut *ss)
            else {
                return Ok(None);
            };
            let Some(out_s) = dev.gdn_scan_lanes_io_dsl(qs, ks, vs, gs, bs, ss, bh, seq, kd, vd)?
            else {
                return Ok(None);
            };
            Tensor::from_storage(
                Storage::Vulkan(out_s),
                (bh, seq, vd),
                BackpropOp::none(),
                false,
            )
        }
        _ => return Ok(None),
    };

    // Write back if we had to convert or copy `state`.
    if orig_state_dtype != DType::F32 {
        *state = state_f32.to_dtype(orig_state_dtype)?;
    } else if !state.is_contiguous()
        || (q.device().is_vulkan() && state.layout().start_offset() != 0)
    {
        *state = state_f32;
    }

    let out = if seq == 1 {
        out_bh.reshape((b, 1, nh, vd))?
    } else {
        out_bh
            .reshape((b, nh, seq, vd))?
            .transpose(1, 2)?
            .contiguous()?
    };
    Ok(Some(out))
}

// ========================= Differentiable GDN Scan (Forward + Analytical Backward) ==============

/// Output selector for the differentiable Gated DeltaNet scan autograd node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnScanOutput {
    /// Sequence output tensor `out` with shape `[B, S, H, V]`.
    Out,
    /// Final recurrent state tensor `state_final` with shape `[B, H, K, V]`.
    FinalState,
}

/// Exact analytical reverse-mode gradients for [`gdn_scan`].
#[derive(Clone, Debug)]
pub struct GdnScanGrads {
    /// Gradient w.r.t. queries `q`: `[B, S, H, K]` (in `q.dtype()`).
    pub dq: Tensor,
    /// Gradient w.r.t. keys `k`: `[B, S, H, K]` (in `k.dtype()`).
    pub dk: Tensor,
    /// Gradient w.r.t. values `v`: `[B, S, H, V]` (in `v.dtype()`).
    pub dv: Tensor,
    /// Gradient w.r.t. log-decay gate `g`: `[B, S, H]` (in `g.dtype()`).
    pub dg: Tensor,
    /// Gradient w.r.t. step gate `beta`: `[B, S, H]` (in `beta.dtype()`).
    pub dbeta: Tensor,
    /// Gradient w.r.t. initial state `state0`: `[B, H, K, V]` (in `state0.dtype()`).
    pub dstate0: Tensor,
}

/// Backend-independent execution contract for differentiable Gated DeltaNet recurrent scans.
///
/// Implementations supply a forward pass returning `(out, final_state, saved_states)` and an
/// exact reverse-mode adjoint [`GdnScanBackend::backward`]. `saved_states` stores the pre-step
/// recurrent state trajectory `[B, H, S, K, V]` (state `S_t` entering step `t`), so the reverse
/// pass computes exact gradients with zero division even when `exp(g_t) -> 0` or `beta_t == 0`.
pub trait GdnScanBackend: Send + Sync {
    /// Forward scan returning `(out, final_state, saved_states)`.
    ///
    /// - `q`, `k`: `[B, S, H, K]`
    /// - `v`: `[B, S, H, V]`
    /// - `g`, `beta`: `[B, S, H]`
    /// - `state0`: `[B, H, K, V]`
    /// - `apply_q_scale`: scales `q` by `1 / sqrt(K)` when `true`
    /// - `save_states`: when `false`, `saved_states` may be an empty placeholder (inference mode)
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<(Tensor, Tensor, Tensor)>;

    /// Exact reverse-mode adjoint given upstream `d_out` (`[B, S, H, V]`) and/or
    /// `d_state_final` (`[B, H, K, V]`), using saved pre-step states `[B, H, S, K, V]`.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<GdnScanGrads>;
}

/// CPU reference implementation of [`GdnScanBackend`].
///
/// Supports `F64` (full `f64` forward and backward), `F32` (`f32` forward matching the DSL
/// recurrence contract and `f64`-accumulated analytical backward), and `F16`/`BF16` (promoted to
/// `F32` internally and cast back to caller dtypes). Works transparently for tensors on any device
/// by staging host buffers and returning results on the caller's device.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuGdnScanBackend;

fn validate_gdn_shapes(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state0: &Tensor,
) -> Result<(usize, usize, usize, usize, usize)> {
    let (b, s, h, kd) = q.dims4()?;
    let (kb, ks, kh, kkd) = k.dims4()?;
    let (vb, vs, vh, vd) = v.dims4()?;
    let (gb, gs, gh) = g.dims3()?;
    let (bb, bs, bh) = beta.dims3()?;
    let (sb, sh, sk, sv) = state0.dims4()?;

    if (kb, ks, kh, kkd) != (b, s, h, kd) {
        crate::bail!(
            "gdn_scan: k shape {:?} does not match q shape {:?}",
            k.dims(),
            q.dims()
        );
    }
    if (vb, vs, vh) != (b, s, h) {
        crate::bail!(
            "gdn_scan: v leading dims {:?} do not match q leading dims {:?}",
            &v.dims()[..3],
            &q.dims()[..3]
        );
    }
    if (gb, gs, gh) != (b, s, h) {
        crate::bail!(
            "gdn_scan: g shape {:?} does not match [B, S, H] = [{b}, {s}, {h}]",
            g.dims()
        );
    }
    if (bb, bs, bh) != (b, s, h) {
        crate::bail!(
            "gdn_scan: beta shape {:?} does not match [B, S, H] = [{b}, {s}, {h}]",
            beta.dims()
        );
    }
    if (sb, sh, sk, sv) != (b, h, kd, vd) {
        crate::bail!(
            "gdn_scan: state0 shape {:?} does not match [B, H, K, V] = [{b}, {h}, {kd}, {vd}]",
            state0.dims()
        );
    }
    if kd == 0 || vd == 0 {
        crate::bail!("gdn_scan: head dims K={kd}, V={vd} must be non-zero");
    }
    Ok((b, s, h, kd, vd))
}

fn to_host_f64(t: &Tensor) -> Result<Vec<f64>> {
    t.detach()
        .to_device(&crate::Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()
}

fn to_host_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.detach()
        .to_device(&crate::Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

fn from_host_f64(
    data: Vec<f64>,
    shape: impl Into<crate::Shape>,
    dtype: DType,
    dev: &crate::Device,
) -> Result<Tensor> {
    let t = Tensor::from_vec(data, shape, &crate::Device::Cpu)?;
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

fn from_host_f32(
    data: Vec<f32>,
    shape: impl Into<crate::Shape>,
    dtype: DType,
    dev: &crate::Device,
) -> Result<Tensor> {
    let t = Tensor::from_vec(data, shape, &crate::Device::Cpu)?;
    let t = if dtype == DType::F32 {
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

#[allow(clippy::too_many_arguments)]
fn gdn_scan_fwd_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state0: &[f32],
    b: usize,
    s: usize,
    h: usize,
    kd: usize,
    vd: usize,
    apply_q_scale: bool,
    save_states: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_scale = if apply_q_scale {
        1.0f32 / (kd as f32).sqrt()
    } else {
        1.0f32
    };
    let mut out = vec![0.0f32; b * s * h * vd];
    let mut final_state = state0.to_vec();
    let mut saved = if save_states {
        vec![0.0f32; b * h * s * kd * vd]
    } else {
        Vec::new()
    };

    let kv = kd * vd;
    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            let st_off = bh * kv;
            let st = &mut final_state[st_off..st_off + kv];

            for t in 0..s {
                if save_states {
                    let save_off = (bh * s + t) * kv;
                    saved[save_off..save_off + kv].copy_from_slice(st);
                }
                let gb_idx = (bi * s + t) * h + hi;
                let decay = g[gb_idx].exp();
                let beta_t = beta[gb_idx];
                let qk_off = gb_idx * kd;
                let v_off = gb_idx * vd;

                for vi in 0..vd {
                    let mut kv_mem = 0.0f32;
                    for j in 0..kd {
                        let idx = j * vd + vi;
                        let sj = st[idx] * decay;
                        st[idx] = sj;
                        kv_mem += sj * k[qk_off + j];
                    }
                    let delta = (v[v_off + vi] - kv_mem) * beta_t;
                    let mut y_t = 0.0f32;
                    for j in 0..kd {
                        let idx = j * vd + vi;
                        let sj = st[idx] + k[qk_off + j] * delta;
                        st[idx] = sj;
                        y_t += sj * (q[qk_off + j] * q_scale);
                    }
                    out[v_off + vi] = y_t;
                }
            }
        }
    }

    (out, final_state, saved)
}

#[allow(clippy::too_many_arguments)]
fn gdn_scan_fwd_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    g: &[f64],
    beta: &[f64],
    state0: &[f64],
    b: usize,
    s: usize,
    h: usize,
    kd: usize,
    vd: usize,
    apply_q_scale: bool,
    save_states: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let q_scale = if apply_q_scale {
        1.0f64 / (kd as f64).sqrt()
    } else {
        1.0f64
    };
    let mut out = vec![0.0f64; b * s * h * vd];
    let mut final_state = state0.to_vec();
    let mut saved = if save_states {
        vec![0.0f64; b * h * s * kd * vd]
    } else {
        Vec::new()
    };

    let kv = kd * vd;
    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            let st_off = bh * kv;
            let st = &mut final_state[st_off..st_off + kv];

            for t in 0..s {
                if save_states {
                    let save_off = (bh * s + t) * kv;
                    saved[save_off..save_off + kv].copy_from_slice(st);
                }
                let gb_idx = (bi * s + t) * h + hi;
                let decay = g[gb_idx].exp();
                let beta_t = beta[gb_idx];
                let qk_off = gb_idx * kd;
                let v_off = gb_idx * vd;

                for vi in 0..vd {
                    let mut kv_mem = 0.0f64;
                    for j in 0..kd {
                        let idx = j * vd + vi;
                        let sj = st[idx] * decay;
                        st[idx] = sj;
                        kv_mem += sj * k[qk_off + j];
                    }
                    let delta = (v[v_off + vi] - kv_mem) * beta_t;
                    let mut y_t = 0.0f64;
                    for j in 0..kd {
                        let idx = j * vd + vi;
                        let sj = st[idx] + k[qk_off + j] * delta;
                        st[idx] = sj;
                        y_t += sj * (q[qk_off + j] * q_scale);
                    }
                    out[v_off + vi] = y_t;
                }
            }
        }
    }

    (out, final_state, saved)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gdn_scan_bwd_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    g: &[f64],
    beta: &[f64],
    saved_states: &[f64],
    d_out: Option<&[f64]>,
    d_state_final: Option<&[f64]>,
    b: usize,
    s: usize,
    h: usize,
    kd: usize,
    vd: usize,
    apply_q_scale: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let q_scale = if apply_q_scale {
        1.0f64 / (kd as f64).sqrt()
    } else {
        1.0f64
    };
    let mut dq = vec![0.0f64; b * s * h * kd];
    let mut dk = vec![0.0f64; b * s * h * kd];
    let mut dv = vec![0.0f64; b * s * h * vd];
    let mut dg = vec![0.0f64; b * s * h];
    let mut dbeta = vec![0.0f64; b * s * h];
    let mut dstate0 = vec![0.0f64; b * h * kd * vd];

    let kv = kd * vd;
    let mut ds = vec![0.0f64; kv];
    let mut s_tilde = vec![0.0f64; kv];
    let mut s_next = vec![0.0f64; kv];
    let mut err = vec![0.0f64; vd];
    let mut delta = vec![0.0f64; vd];
    let mut d_delta = vec![0.0f64; vd];
    let mut de = vec![0.0f64; vd];

    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            let st_off = bh * kv;
            if let Some(dsf) = d_state_final {
                ds.copy_from_slice(&dsf[st_off..st_off + kv]);
            } else {
                ds.fill(0.0);
            }

            for t in (0..s).rev() {
                let save_off = (bh * s + t) * kv;
                let s_t = &saved_states[save_off..save_off + kv];
                let gb_idx = (bi * s + t) * h + hi;
                let alpha = g[gb_idx].exp();
                let beta_t = beta[gb_idx];
                let qk_off = gb_idx * kd;
                let v_off = gb_idx * vd;

                // Reconstruct step-t intermediates from saved pre-step state S_t (zero division).
                for idx in 0..kv {
                    s_tilde[idx] = alpha * s_t[idx];
                }
                for vi in 0..vd {
                    let mut kv_mem = 0.0f64;
                    for j in 0..kd {
                        kv_mem += s_tilde[j * vd + vi] * k[qk_off + j];
                    }
                    let e_vi = v[v_off + vi] - kv_mem;
                    err[vi] = e_vi;
                    delta[vi] = beta_t * e_vi;
                }
                for j in 0..kd {
                    let kj = k[qk_off + j];
                    for vi in 0..vd {
                        let idx = j * vd + vi;
                        s_next[idx] = s_tilde[idx] + kj * delta[vi];
                    }
                }

                // Step 5 backward: y_t = S_{t+1}^T (q_scale * q_t).
                if let Some(dout) = d_out {
                    for j in 0..kd {
                        let q_eff = q[qk_off + j] * q_scale;
                        let mut dq_acc = 0.0f64;
                        for vi in 0..vd {
                            let idx = j * vd + vi;
                            let dy = dout[v_off + vi];
                            dq_acc += s_next[idx] * dy;
                            ds[idx] += q_eff * dy;
                        }
                        dq[qk_off + j] = dq_acc * q_scale;
                    }
                }

                // Step 4 backward: S_{t+1} = S_tilde + k_t * delta_t^T.
                for vi in 0..vd {
                    let mut dd_acc = 0.0f64;
                    for j in 0..kd {
                        dd_acc += ds[j * vd + vi] * k[qk_off + j];
                    }
                    d_delta[vi] = dd_acc;
                }

                // Step 3 backward: delta_t = beta_t * (v_t - kv_mem).
                let mut dbeta_acc = 0.0f64;
                for vi in 0..vd {
                    dbeta_acc += d_delta[vi] * err[vi];
                    let de_vi = beta_t * d_delta[vi];
                    de[vi] = de_vi;
                    dv[v_off + vi] = de_vi;
                }
                dbeta[gb_idx] = dbeta_acc;

                // Step 4 + Step 2 backward for k_t: dk = dS_{t+1} delta - S_tilde de.
                for j in 0..kd {
                    let mut dk_acc = 0.0f64;
                    for vi in 0..vd {
                        let idx = j * vd + vi;
                        dk_acc += ds[idx] * delta[vi] - s_tilde[idx] * de[vi];
                    }
                    dk[qk_off + j] = dk_acc;
                }

                // Step 2 + Step 1 backward for S_tilde, g_t, and S_t:
                // dS_tilde = dS_{t+1} - k_t * de^T
                // dg_t = <dS_tilde, S_tilde> = alpha * <dS_tilde, S_t>
                // dS_t = alpha * dS_tilde
                let mut dg_acc = 0.0f64;
                for j in 0..kd {
                    let kj = k[qk_off + j];
                    for vi in 0..vd {
                        let idx = j * vd + vi;
                        let dst = ds[idx] - kj * de[vi];
                        dg_acc += dst * s_tilde[idx];
                        ds[idx] = alpha * dst;
                    }
                }
                dg[gb_idx] = dg_acc;
            }

            dstate0[st_off..st_off + kv].copy_from_slice(&ds);
        }
    }

    (dq, dk, dv, dg, dbeta, dstate0)
}

impl GdnScanBackend for CpuGdnScanBackend {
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
        let (b, s, h, kd, vd) = validate_gdn_shapes(q, k, v, g, beta, state0)?;
        let dev = q.device();
        let out_dtype = q.dtype();
        let state_dtype = state0.dtype();
        let use_f64 = q.dtype() == DType::F64
            || k.dtype() == DType::F64
            || v.dtype() == DType::F64
            || g.dtype() == DType::F64
            || beta.dtype() == DType::F64
            || state0.dtype() == DType::F64;

        if use_f64 {
            let qv = to_host_f64(q)?;
            let kv_in = to_host_f64(k)?;
            let vv = to_host_f64(v)?;
            let gv = to_host_f64(g)?;
            let bv = to_host_f64(beta)?;
            let s0v = to_host_f64(state0)?;
            let (out_v, final_v, saved_v) = gdn_scan_fwd_f64(
                &qv,
                &kv_in,
                &vv,
                &gv,
                &bv,
                &s0v,
                b,
                s,
                h,
                kd,
                vd,
                apply_q_scale,
                save_states,
            );
            let out = from_host_f64(out_v, (b, s, h, vd), out_dtype, dev)?;
            let final_state = from_host_f64(final_v, (b, h, kd, vd), state_dtype, dev)?;
            let saved = if save_states {
                Tensor::from_vec(saved_v, (b, h, s, kd, vd), &crate::Device::Cpu)?
            } else {
                Tensor::zeros((0,), DType::F64, &crate::Device::Cpu)?
            };
            Ok((out, final_state, saved))
        } else {
            let qv = to_host_f32(q)?;
            let kv_in = to_host_f32(k)?;
            let vv = to_host_f32(v)?;
            let gv = to_host_f32(g)?;
            let bv = to_host_f32(beta)?;
            let s0v = to_host_f32(state0)?;
            let (out_v, final_v, saved_v) = gdn_scan_fwd_f32(
                &qv,
                &kv_in,
                &vv,
                &gv,
                &bv,
                &s0v,
                b,
                s,
                h,
                kd,
                vd,
                apply_q_scale,
                save_states,
            );
            let out = from_host_f32(out_v, (b, s, h, vd), out_dtype, dev)?;
            let final_state = from_host_f32(final_v, (b, h, kd, vd), state_dtype, dev)?;
            let saved = if save_states {
                Tensor::from_vec(saved_v, (b, h, s, kd, vd), &crate::Device::Cpu)?
            } else {
                Tensor::zeros((0,), DType::F32, &crate::Device::Cpu)?
            };
            Ok((out, final_state, saved))
        }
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
        let (b, s, h, kd, vd) = validate_gdn_shapes(q, k, v, g, beta, state0)?;
        if saved_states.dims() != [b, h, s, kd, vd] {
            crate::bail!(
                "gdn_scan_bwd: saved_states shape {:?} does not match [B, H, S, K, V] = [{b}, {h}, {s}, {kd}, {vd}]",
                saved_states.dims()
            );
        }
        if let Some(do_t) = d_out {
            if do_t.dims() != [b, s, h, vd] {
                crate::bail!(
                    "gdn_scan_bwd: d_out shape {:?} does not match [B, S, H, V] = [{b}, {s}, {h}, {vd}]",
                    do_t.dims()
                );
            }
        }
        if let Some(ds_t) = d_state_final {
            if ds_t.dims() != [b, h, kd, vd] {
                crate::bail!(
                    "gdn_scan_bwd: d_state_final shape {:?} does not match [B, H, K, V] = [{b}, {h}, {kd}, {vd}]",
                    ds_t.dims()
                );
            }
        }

        let qv = to_host_f64(q)?;
        let kv_in = to_host_f64(k)?;
        let vv = to_host_f64(v)?;
        let gv = to_host_f64(g)?;
        let bv = to_host_f64(beta)?;
        let saved_v = to_host_f64(saved_states)?;
        let dout_v = d_out.map(to_host_f64).transpose()?;
        let dsf_v = d_state_final.map(to_host_f64).transpose()?;

        let (dq_v, dk_v, dv_v, dg_v, dbeta_v, ds0_v) = gdn_scan_bwd_f64(
            &qv,
            &kv_in,
            &vv,
            &gv,
            &bv,
            &saved_v,
            dout_v.as_deref(),
            dsf_v.as_deref(),
            b,
            s,
            h,
            kd,
            vd,
            apply_q_scale,
        );

        Ok(GdnScanGrads {
            dq: from_host_f64(dq_v, (b, s, h, kd), q.dtype(), q.device())?,
            dk: from_host_f64(dk_v, (b, s, h, kd), k.dtype(), k.device())?,
            dv: from_host_f64(dv_v, (b, s, h, vd), v.dtype(), v.device())?,
            dg: from_host_f64(dg_v, (b, s, h), g.dtype(), g.device())?,
            dbeta: from_host_f64(dbeta_v, (b, s, h), beta.dtype(), beta.device())?,
            dstate0: from_host_f64(ds0_v, (b, h, kd, vd), state0.dtype(), state0.device())?,
        })
    }
}

fn attach_gdn_op(raw: Tensor, op: BackpropOp) -> Result<Tensor> {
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

/// Differentiable Gated DeltaNet recurrent scan with a pluggable [`GdnScanBackend`].
///
/// Computes the exact recurrence:
/// - `S_tilde = exp(g_t) * S_t`
/// - `kv_mem = S_tilde^T k_t`
/// - `delta = (v_t - kv_mem) * beta_t`
/// - `S_{t+1} = S_tilde + k_t delta^T`
/// - `out_t = S_{t+1}^T (q_scale * q_t)`
///
/// Returns `(out, state_final)` where both outputs are wired into `hanzo-ml`'s autograd graph
/// when any input tracks gradients. When no input tracks gradients, forward states are not saved.
#[allow(clippy::too_many_arguments)]
pub fn gdn_scan_with_backend(
    backend: std::sync::Arc<dyn GdnScanBackend>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state0: &Tensor,
    apply_q_scale: bool,
) -> Result<(Tensor, Tensor)> {
    let track_grad = [q, k, v, g, beta, state0].iter().any(|t| t.track_op());
    let (out_raw, state_raw, saved_states) =
        backend.forward(q, k, v, g, beta, state0, apply_q_scale, track_grad)?;

    if !track_grad {
        return Ok((out_raw, state_raw));
    }

    let saved_detached = saved_states.detach();
    let out_op = BackpropOp::new(&[q, k, v, g, beta, state0], |args| {
        crate::op::Op::GdnScan {
            q: args[0].clone(),
            k: args[1].clone(),
            v: args[2].clone(),
            g: args[3].clone(),
            beta: args[4].clone(),
            state0: args[5].clone(),
            saved_states: saved_detached.clone(),
            apply_q_scale,
            output: GdnScanOutput::Out,
            backend: backend.clone(),
        }
    });
    let state_op = BackpropOp::new(&[q, k, v, g, beta, state0], |args| {
        crate::op::Op::GdnScan {
            q: args[0].clone(),
            k: args[1].clone(),
            v: args[2].clone(),
            g: args[3].clone(),
            beta: args[4].clone(),
            state0: args[5].clone(),
            saved_states: saved_detached.clone(),
            apply_q_scale,
            output: GdnScanOutput::FinalState,
            backend: backend.clone(),
        }
    });

    let out = attach_gdn_op(out_raw, out_op)?;
    let state_final = attach_gdn_op(state_raw, state_op)?;
    Ok((out, state_final))
}

/// Differentiable Gated DeltaNet recurrent scan using [`CpuGdnScanBackend`].
///
/// - `q`, `k`: `[B, S, H, K]`
/// - `v`: `[B, S, H, V]`
/// - `g`, `beta`: `[B, S, H]`
/// - `state0`: `[B, H, K, V]`
/// - `apply_q_scale`: scales `q` by `1 / sqrt(K)` when `true`
///
/// Returns `(out: [B, S, H, V], state_final: [B, H, K, V])`, both end-to-end differentiable via
/// `Tensor::backward()`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_scan(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state0: &Tensor,
    apply_q_scale: bool,
) -> Result<(Tensor, Tensor)> {
    let backend: std::sync::Arc<dyn GdnScanBackend> = std::sync::Arc::new(CpuGdnScanBackend);
    gdn_scan_with_backend(backend, q, k, v, g, beta, state0, apply_q_scale)
}

/// Standalone analytical reverse-mode adjoint for the Gated DeltaNet recurrent scan.
#[allow(clippy::too_many_arguments)]
pub fn gdn_scan_bwd(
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
    CpuGdnScanBackend.backward(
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
