//! Backend-independent Qwen4 / Zen7 fused operators powered by canonical `hanzo-kernel` DSL
//! artifacts across CUDA, Metal, ROCm, and Vulkan.
//!
//! Each `try_*` entry point validates shapes/dtypes, honours nonzero tensor offsets cleanly
//! (zero-copy byte/element offsets on CUDA, Metal, and ROCm; `force_contiguous()` on Vulkan),
//! and returns `Ok(None)` on CPU or unsupported dtypes/shapes so callers fall back seamlessly
//! without duplicating backend-specific dispatch glue.

#![allow(unused_variables, unused_mut, unreachable_code, dead_code)]

#[allow(unused_imports)]
use crate::op::BackpropOp;
#[allow(unused_imports)]
use crate::{DType, Result, Shape, Storage, Tensor};
use std::sync::OnceLock;

/// Returns `true` unless `HANZO_ZEN6_DSL` or `ML_ZEN6_DSL` is set to `"0"`, `"false"`, or
/// `"legacy"` (providing a zero-cost rollback and matched A/B diagnostic toggle).
#[inline]
pub fn zen6_dsl_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let val = std::env::var("HANZO_ZEN6_DSL")
            .or_else(|_| std::env::var("ML_ZEN6_DSL"))
            .ok();
        !matches!(
            val.as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "legacy" | "LEGACY" | "off" | "OFF")
        )
    })
}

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

fn ensure_dtype(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

/// Fused elementwise `a * sigmoid(b)` in F32, rounded once to `a.dtype()`.
///
/// Supports `F32`/`F16`/`BF16` on CUDA, Metal, and ROCm; `F32` on Vulkan.
pub fn try_mul_sigmoid(a: &Tensor, b: &Tensor) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[a, b]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        return Ok(None);
    }
    let dtype = a.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let total = a.elem_count();
    if total == 0 {
        return Ok(None);
    }
    let shape = a.shape().clone();
    match a.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let ac = ensure_contiguous_view(a)?;
            let bc = ensure_contiguous_view(b)?;
            let (as_, al) = ac.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (Storage::Cuda(as_), Storage::Cuda(bs)) = (&*as_, &*bs) else {
                return Ok(None);
            };
            let out = dev.mul_sigmoid_dsl(
                dtype,
                (as_, al.start_offset()),
                (bs, bl.start_offset()),
                total,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let ac = ensure_contiguous_view(a)?;
            let bc = ensure_contiguous_view(b)?;
            let (as_, al) = ac.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (Storage::Rocm(as_), Storage::Rocm(bs)) = (&*as_, &*bs) else {
                return Ok(None);
            };
            let out = dev.mul_sigmoid_dsl(
                dtype,
                (as_, al.start_offset()),
                (bs, bl.start_offset()),
                total,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let ac = ensure_contiguous_view(a)?;
            let bc = ensure_contiguous_view(b)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "mul_sigmoid_dsl_out")?;
            {
                let (as_, al) = ac.storage_and_layout();
                let (bs, bl) = bc.storage_and_layout();
                let (Storage::Metal(as_), Storage::Metal(bs)) = (&*as_, &*bs) else {
                    return Ok(None);
                };
                dev.mul_sigmoid_dsl(
                    dtype,
                    (as_.buffer(), al.start_offset() * eb),
                    (bs.buffer(), bl.start_offset() * eb),
                    (&out_buf, 0),
                    total,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let ac = ensure_contiguous_offset_zero(a)?;
            let bc = ensure_contiguous_offset_zero(b)?;
            let (as_, _) = ac.storage_and_layout();
            let (bs, _) = bc.storage_and_layout();
            let (Storage::Vulkan(as_), Storage::Vulkan(bs)) = (&*as_, &*bs) else {
                return Ok(None);
            };
            let out = dev.mul_sigmoid_dsl(as_, bs, total)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused per-stream RMSNorm for multi-stream hyper-connections.
///
/// - `x`: `[..., n_streams, hidden]` (`F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan)
/// - `weight`: `[n_streams, hidden]` (converted to `F32` if needed)
pub fn try_hyper_rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[x, weight]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let x_dims = x.dims();
    if x_dims.len() < 2 {
        return Ok(None);
    }
    let n_streams = x_dims[x_dims.len() - 2];
    let hidden = x_dims[x_dims.len() - 1];
    if weight.dims() != [n_streams, hidden] {
        return Ok(None);
    }
    let num_tokens: usize = x_dims[..x_dims.len() - 2].iter().product::<usize>().max(1);
    let total = num_tokens * n_streams * hidden;
    if total == 0 {
        return Ok(None);
    }
    let shape = x.shape().clone();
    let w32 = ensure_dtype(weight, DType::F32)?;
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let wc = ensure_contiguous_view(&w32)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ws, wl) = wc.storage_and_layout();
            let (Storage::Cuda(xs), Storage::Cuda(ws)) = (&*xs, &*ws) else {
                return Ok(None);
            };
            let out = dev.hyper_rms_norm_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                num_tokens,
                n_streams,
                hidden,
                eps,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let wc = ensure_contiguous_view(&w32)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ws, wl) = wc.storage_and_layout();
            let (Storage::Rocm(xs), Storage::Rocm(ws)) = (&*xs, &*ws) else {
                return Ok(None);
            };
            let out = dev.hyper_rms_norm_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                num_tokens,
                n_streams,
                hidden,
                eps,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let wc = ensure_contiguous_view(&w32)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "hyper_rms_norm_dsl_out")?;
            {
                let (xs, xl) = xc.storage_and_layout();
                let (ws, wl) = wc.storage_and_layout();
                let (Storage::Metal(xs), Storage::Metal(ws)) = (&*xs, &*ws) else {
                    return Ok(None);
                };
                dev.hyper_rms_norm_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * eb),
                    (ws.buffer(), wl.start_offset() * 4),
                    (&out_buf, 0),
                    num_tokens,
                    n_streams,
                    hidden,
                    eps,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let xc = ensure_contiguous_offset_zero(x)?;
            let wc = ensure_contiguous_offset_zero(&w32)?;
            let (xs, _) = xc.storage_and_layout();
            let (ws, _) = wc.storage_and_layout();
            let (Storage::Vulkan(xs), Storage::Vulkan(ws)) = (&*xs, &*ws) else {
                return Ok(None);
            };
            let out = dev.hyper_rms_norm_dsl(xs, ws, num_tokens, n_streams, hidden, eps)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused Hyper-Connections gated stream mean:
/// `out[t, h] = (1 / n_streams) * sum_s sigmoid(g[t, s, h]) * xn[t, s, h]`.
pub fn try_hyper_mean(xn: &Tensor, g: &Tensor) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[xn, g]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    if xn.shape() != g.shape() || xn.dtype() != g.dtype() {
        return Ok(None);
    }
    let dtype = xn.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let dims = xn.dims();
    if dims.len() < 2 {
        return Ok(None);
    }
    let n_streams = dims[dims.len() - 2];
    let hidden = dims[dims.len() - 1];
    let num_tokens: usize = dims[..dims.len() - 2].iter().product::<usize>().max(1);
    let total = num_tokens * hidden;
    if total == 0 || n_streams == 0 {
        return Ok(None);
    }
    let mut out_dims = dims[..dims.len() - 2].to_vec();
    out_dims.push(hidden);
    let out_shape = Shape::from(out_dims);
    match xn.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let xnc = ensure_contiguous_view(xn)?;
            let gc = ensure_contiguous_view(g)?;
            let (xns, xnl) = xnc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (Storage::Cuda(xns), Storage::Cuda(gs)) = (&*xns, &*gs) else {
                return Ok(None);
            };
            let out = dev.hyper_mean_dsl(
                dtype,
                (xns, xnl.start_offset()),
                (gs, gl.start_offset()),
                num_tokens,
                n_streams,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let xnc = ensure_contiguous_view(xn)?;
            let gc = ensure_contiguous_view(g)?;
            let (xns, xnl) = xnc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (Storage::Rocm(xns), Storage::Rocm(gs)) = (&*xns, &*gs) else {
                return Ok(None);
            };
            let out = dev.hyper_mean_dsl(
                dtype,
                (xns, xnl.start_offset()),
                (gs, gl.start_offset()),
                num_tokens,
                n_streams,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let xnc = ensure_contiguous_view(xn)?;
            let gc = ensure_contiguous_view(g)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "hyper_mean_dsl_out")?;
            {
                let (xns, xnl) = xnc.storage_and_layout();
                let (gs, gl) = gc.storage_and_layout();
                let (Storage::Metal(xns), Storage::Metal(gs)) = (&*xns, &*gs) else {
                    return Ok(None);
                };
                dev.hyper_mean_dsl(
                    dtype,
                    (xns.buffer(), xnl.start_offset() * eb),
                    (gs.buffer(), gl.start_offset() * eb),
                    (&out_buf, 0),
                    num_tokens,
                    n_streams,
                    hidden,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let xnc = ensure_contiguous_offset_zero(xn)?;
            let gc = ensure_contiguous_offset_zero(g)?;
            let (xns, _) = xnc.storage_and_layout();
            let (gs, _) = gc.storage_and_layout();
            let (Storage::Vulkan(xns), Storage::Vulkan(gs)) = (&*xns, &*gs) else {
                return Ok(None);
            };
            let out = dev.hyper_mean_dsl(xns, gs, num_tokens, n_streams, hidden)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused Hyper-Connections `silu(r / n_streams)`.
pub fn try_hyper_silu_div(r: &Tensor, n_streams: usize) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[r]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = r.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) || n_streams == 0 {
        return Ok(None);
    }
    let total = r.elem_count();
    if total == 0 {
        return Ok(None);
    }
    let inv_n = 1.0f32 / n_streams as f32;
    let shape = r.shape().clone();
    match r.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let rc = ensure_contiguous_view(r)?;
            let (rs, rl) = rc.storage_and_layout();
            let Storage::Cuda(rs) = &*rs else {
                return Ok(None);
            };
            let out = dev.hyper_silu_div_dsl(dtype, (rs, rl.start_offset()), total, inv_n)?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let rc = ensure_contiguous_view(r)?;
            let (rs, rl) = rc.storage_and_layout();
            let Storage::Rocm(rs) = &*rs else {
                return Ok(None);
            };
            let out = dev.hyper_silu_div_dsl(dtype, (rs, rl.start_offset()), total, inv_n)?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let rc = ensure_contiguous_view(r)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "hyper_silu_div_dsl_out")?;
            {
                let (rs, rl) = rc.storage_and_layout();
                let Storage::Metal(rs) = &*rs else {
                    return Ok(None);
                };
                dev.hyper_silu_div_dsl(
                    dtype,
                    (rs.buffer(), rl.start_offset() * eb),
                    (&out_buf, 0),
                    total,
                    inv_n,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let rc = ensure_contiguous_offset_zero(r)?;
            let (rs, _) = rc.storage_and_layout();
            let Storage::Vulkan(rs) = &*rs else {
                return Ok(None);
            };
            let out = dev.hyper_silu_div_dsl(rs, total, inv_n)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused Hyper-Connections merged `down_inject` split + activation in ONE dispatch:
/// Given `di: [..., rank + n_streams]`:
/// - `r_act[..., r] = silu(di[..., r] / n_streams)` (`[..., rank]`)
/// - `inj_gate[..., s] = 2 * sigmoid(di[..., rank + s] / n_streams)` (`[..., n_streams]`)
pub fn try_hyper_split_silu_inj(
    di: &Tensor,
    rank: usize,
    n_streams: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    if crate::autograd_live::blocked(&[di]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = di.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) || rank == 0 || n_streams == 0 {
        return Ok(None);
    }
    let dims = di.dims();
    if dims.is_empty() || dims[dims.len() - 1] != rank + n_streams {
        return Ok(None);
    }
    let num_tokens: usize = dims[..dims.len() - 1].iter().product::<usize>().max(1);
    if num_tokens == 0 {
        return Ok(None);
    }
    let mut r_dims = dims[..dims.len() - 1].to_vec();
    r_dims.push(rank);
    let mut g_dims = dims[..dims.len() - 1].to_vec();
    g_dims.push(n_streams);
    let r_shape = Shape::from(r_dims);
    let g_shape = Shape::from(g_dims);
    match di.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let dic = ensure_contiguous_view(di)?;
            let (dis, dil) = dic.storage_and_layout();
            let Storage::Cuda(dis) = &*dis else {
                return Ok(None);
            };
            let (rs, gs) = dev.hyper_split_silu_inj_dsl(
                dtype,
                (dis, dil.start_offset()),
                num_tokens,
                rank,
                n_streams,
            )?;
            Ok(Some((
                Tensor::from_storage(Storage::Cuda(rs), r_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Cuda(gs), g_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let dic = ensure_contiguous_view(di)?;
            let (dis, dil) = dic.storage_and_layout();
            let Storage::Rocm(dis) = &*dis else {
                return Ok(None);
            };
            let (rs, gs) = dev.hyper_split_silu_inj_dsl(
                dtype,
                (dis, dil.start_offset()),
                num_tokens,
                rank,
                n_streams,
            )?;
            Ok(Some((
                Tensor::from_storage(Storage::Rocm(rs), r_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Rocm(gs), g_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let dic = ensure_contiguous_view(di)?;
            let eb = dtype.size_in_bytes();
            let r_buf = dev.new_buffer(num_tokens * rank, dtype, "hyper_split_r_out")?;
            let g_buf = dev.new_buffer(num_tokens * n_streams, dtype, "hyper_split_g_out")?;
            {
                let (dis, dil) = dic.storage_and_layout();
                let Storage::Metal(dis) = &*dis else {
                    return Ok(None);
                };
                dev.hyper_split_silu_inj_dsl(
                    dtype,
                    (dis.buffer(), dil.start_offset() * eb),
                    (&r_buf, 0),
                    (&g_buf, 0),
                    num_tokens,
                    rank,
                    n_streams,
                )?;
            }
            let r_s = crate::MetalStorage::new(r_buf, dev.clone(), num_tokens * rank, dtype);
            let g_s = crate::MetalStorage::new(g_buf, dev.clone(), num_tokens * n_streams, dtype);
            Ok(Some((
                Tensor::from_storage(Storage::Metal(r_s), r_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Metal(g_s), g_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let dic = ensure_contiguous_offset_zero(di)?;
            let (dis, _) = dic.storage_and_layout();
            let Storage::Vulkan(dis) = &*dis else {
                return Ok(None);
            };
            let (rs, gs) = dev.hyper_split_silu_inj_dsl(dis, num_tokens, rank, n_streams)?;
            Ok(Some((
                Tensor::from_storage(Storage::Vulkan(rs), r_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Vulkan(gs), g_shape, BackpropOp::none(), false),
            )))
        }
        _ => Ok(None),
    }
}

/// Fused Hyper-Connections residual combine:
/// `out[t, s, h] = x[t, s, h] + 2 * sigmoid(inj[t, s] / n_streams) * y[t, h]`.
pub fn try_hyper_combine(x: &Tensor, y: &Tensor, inj: &Tensor) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[x, y, inj]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if y.dtype() != dtype || inj.dtype() != dtype {
        return Ok(None);
    }
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let dims = x.dims();
    if dims.len() < 2 {
        return Ok(None);
    }
    let n_streams = dims[dims.len() - 2];
    let hidden = dims[dims.len() - 1];
    let num_tokens: usize = dims[..dims.len() - 2].iter().product::<usize>().max(1);
    if y.elem_count() != num_tokens * hidden || inj.elem_count() != num_tokens * n_streams {
        return Ok(None);
    }
    let total = num_tokens * n_streams * hidden;
    if total == 0 {
        return Ok(None);
    }
    let shape = x.shape().clone();
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let yc = ensure_contiguous_view(y)?;
            let ic = ensure_contiguous_view(inj)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ys, yl) = yc.storage_and_layout();
            let (is_, il) = ic.storage_and_layout();
            let (Storage::Cuda(xs), Storage::Cuda(ys), Storage::Cuda(is_)) = (&*xs, &*ys, &*is_)
            else {
                return Ok(None);
            };
            let out = dev.hyper_combine_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ys, yl.start_offset()),
                (is_, il.start_offset()),
                num_tokens,
                n_streams,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let yc = ensure_contiguous_view(y)?;
            let ic = ensure_contiguous_view(inj)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ys, yl) = yc.storage_and_layout();
            let (is_, il) = ic.storage_and_layout();
            let (Storage::Rocm(xs), Storage::Rocm(ys), Storage::Rocm(is_)) = (&*xs, &*ys, &*is_)
            else {
                return Ok(None);
            };
            let out = dev.hyper_combine_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ys, yl.start_offset()),
                (is_, il.start_offset()),
                num_tokens,
                n_streams,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let yc = ensure_contiguous_view(y)?;
            let ic = ensure_contiguous_view(inj)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "hyper_combine_dsl_out")?;
            {
                let (xs, xl) = xc.storage_and_layout();
                let (ys, yl) = yc.storage_and_layout();
                let (is_, il) = ic.storage_and_layout();
                let (Storage::Metal(xs), Storage::Metal(ys), Storage::Metal(is_)) =
                    (&*xs, &*ys, &*is_)
                else {
                    return Ok(None);
                };
                dev.hyper_combine_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * eb),
                    (ys.buffer(), yl.start_offset() * eb),
                    (is_.buffer(), il.start_offset() * eb),
                    (&out_buf, 0),
                    num_tokens,
                    n_streams,
                    hidden,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let xc = ensure_contiguous_offset_zero(x)?;
            let yc = ensure_contiguous_offset_zero(y)?;
            let ic = ensure_contiguous_offset_zero(inj)?;
            let (xs, _) = xc.storage_and_layout();
            let (ys, _) = yc.storage_and_layout();
            let (is_, _) = ic.storage_and_layout();
            let (Storage::Vulkan(xs), Storage::Vulkan(ys), Storage::Vulkan(is_)) =
                (&*xs, &*ys, &*is_)
            else {
                return Ok(None);
            };
            let out = dev.hyper_combine_dsl(xs, ys, is_, num_tokens, n_streams, hidden)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused Hyper-Connections pre-gated residual combine (paired with [`try_hyper_split_silu_inj`]):
/// `out[t, s, h] = x[t, s, h] + gate[t, s] * y[t, h]`.
pub fn try_hyper_combine_gated(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[x, y, gate]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if y.dtype() != dtype || gate.dtype() != dtype {
        return Ok(None);
    }
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let dims = x.dims();
    if dims.len() < 2 {
        return Ok(None);
    }
    let n_streams = dims[dims.len() - 2];
    let hidden = dims[dims.len() - 1];
    let num_tokens: usize = dims[..dims.len() - 2].iter().product::<usize>().max(1);
    if y.elem_count() != num_tokens * hidden || gate.elem_count() != num_tokens * n_streams {
        return Ok(None);
    }
    let total = num_tokens * n_streams * hidden;
    if total == 0 {
        return Ok(None);
    }
    let shape = x.shape().clone();
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let yc = ensure_contiguous_view(y)?;
            let gc = ensure_contiguous_view(gate)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ys, yl) = yc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (Storage::Cuda(xs), Storage::Cuda(ys), Storage::Cuda(gs)) = (&*xs, &*ys, &*gs)
            else {
                return Ok(None);
            };
            let out = dev.hyper_combine_gated_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ys, yl.start_offset()),
                (gs, gl.start_offset()),
                num_tokens,
                n_streams,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let yc = ensure_contiguous_view(y)?;
            let gc = ensure_contiguous_view(gate)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ys, yl) = yc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (Storage::Rocm(xs), Storage::Rocm(ys), Storage::Rocm(gs)) = (&*xs, &*ys, &*gs)
            else {
                return Ok(None);
            };
            let out = dev.hyper_combine_gated_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ys, yl.start_offset()),
                (gs, gl.start_offset()),
                num_tokens,
                n_streams,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let yc = ensure_contiguous_view(y)?;
            let gc = ensure_contiguous_view(gate)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "hyper_combine_gated_dsl_out")?;
            {
                let (xs, xl) = xc.storage_and_layout();
                let (ys, yl) = yc.storage_and_layout();
                let (gs, gl) = gc.storage_and_layout();
                let (Storage::Metal(xs), Storage::Metal(ys), Storage::Metal(gs)) =
                    (&*xs, &*ys, &*gs)
                else {
                    return Ok(None);
                };
                dev.hyper_combine_gated_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * eb),
                    (ys.buffer(), yl.start_offset() * eb),
                    (gs.buffer(), gl.start_offset() * eb),
                    (&out_buf, 0),
                    num_tokens,
                    n_streams,
                    hidden,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let xc = ensure_contiguous_offset_zero(x)?;
            let yc = ensure_contiguous_offset_zero(y)?;
            let gc = ensure_contiguous_offset_zero(gate)?;
            let (xs, _) = xc.storage_and_layout();
            let (ys, _) = yc.storage_and_layout();
            let (gs, _) = gc.storage_and_layout();
            let (Storage::Vulkan(xs), Storage::Vulkan(ys), Storage::Vulkan(gs)) =
                (&*xs, &*ys, &*gs)
            else {
                return Ok(None);
            };
            let out = dev.hyper_combine_gated_dsl(xs, ys, gs, num_tokens, n_streams, hidden)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused per-head RMSNorm + partial NeoX RoPE on `x: [batch, n_heads, seq_len, head_dim]`.
///
/// `weight: [head_dim]`, `cos`/`sin`: `[seq_len, half_rot]` (`half_rot <= 128`, `2*half_rot <= head_dim`).
pub fn try_qk_norm_partial_rope(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    eps: f32,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[x, weight, cos, sin]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let (batch, n_heads, seq_len, head_dim) = match x.dims() {
        [b, h, t, d] => (*b, *h, *t, *d),
        _ => return Ok(None),
    };
    let half_rot = match cos.dims() {
        [cb, ct, r] if *cb == batch && *ct == seq_len => *r,
        [ct, r] if batch == 1 && *ct == seq_len => *r,
        _ => return Ok(None),
    };
    if half_rot == 0 || half_rot > 128 || 2 * half_rot > head_dim || sin.dims() != cos.dims() {
        return Ok(None);
    }
    if weight.dims() != [head_dim] {
        return Ok(None);
    }
    let total = batch * n_heads * seq_len * head_dim;
    if total == 0 {
        return Ok(None);
    }
    let w32 = ensure_dtype(weight, DType::F32)?;
    let cos32 = ensure_dtype(cos, DType::F32)?;
    let sin32 = ensure_dtype(sin, DType::F32)?;
    let shape = x.shape().clone();
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let wc = ensure_contiguous_view(&w32)?;
            let cc = ensure_contiguous_view(&cos32)?;
            let sc = ensure_contiguous_view(&sin32)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ws, wl) = wc.storage_and_layout();
            let (cs, cl) = cc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (Storage::Cuda(xs), Storage::Cuda(ws), Storage::Cuda(cs), Storage::Cuda(ss)) =
                (&*xs, &*ws, &*cs, &*ss)
            else {
                return Ok(None);
            };
            let out = dev.qk_norm_partial_rope_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                (cs, cl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                n_heads,
                seq_len,
                head_dim,
                half_rot,
                eps,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let wc = ensure_contiguous_view(&w32)?;
            let cc = ensure_contiguous_view(&cos32)?;
            let sc = ensure_contiguous_view(&sin32)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ws, wl) = wc.storage_and_layout();
            let (cs, cl) = cc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (Storage::Rocm(xs), Storage::Rocm(ws), Storage::Rocm(cs), Storage::Rocm(ss)) =
                (&*xs, &*ws, &*cs, &*ss)
            else {
                return Ok(None);
            };
            let out = dev.qk_norm_partial_rope_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ws, wl.start_offset()),
                (cs, cl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                n_heads,
                seq_len,
                head_dim,
                half_rot,
                eps,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let wc = ensure_contiguous_view(&w32)?;
            let cc = ensure_contiguous_view(&cos32)?;
            let sc = ensure_contiguous_view(&sin32)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "qk_norm_partial_rope_dsl_out")?;
            {
                let (xs, xl) = xc.storage_and_layout();
                let (ws, wl) = wc.storage_and_layout();
                let (cs, cl) = cc.storage_and_layout();
                let (ss, sl) = sc.storage_and_layout();
                let (
                    Storage::Metal(xs),
                    Storage::Metal(ws),
                    Storage::Metal(cs),
                    Storage::Metal(ss),
                ) = (&*xs, &*ws, &*cs, &*ss)
                else {
                    return Ok(None);
                };
                dev.qk_norm_partial_rope_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * eb),
                    (ws.buffer(), wl.start_offset() * 4),
                    (cs.buffer(), cl.start_offset() * 4),
                    (ss.buffer(), sl.start_offset() * 4),
                    (&out_buf, 0),
                    batch,
                    n_heads,
                    seq_len,
                    head_dim,
                    half_rot,
                    eps,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let xc = ensure_contiguous_offset_zero(x)?;
            let wc = ensure_contiguous_offset_zero(&w32)?;
            let cc = ensure_contiguous_offset_zero(&cos32)?;
            let sc = ensure_contiguous_offset_zero(&sin32)?;
            let (xs, _) = xc.storage_and_layout();
            let (ws, _) = wc.storage_and_layout();
            let (cs, _) = cc.storage_and_layout();
            let (ss, _) = sc.storage_and_layout();
            let (
                Storage::Vulkan(xs),
                Storage::Vulkan(ws),
                Storage::Vulkan(cs),
                Storage::Vulkan(ss),
            ) = (&*xs, &*ws, &*cs, &*ss)
            else {
                return Ok(None);
            };
            let out = dev.qk_norm_partial_rope_dsl(
                xs, ws, cs, ss, batch, n_heads, seq_len, head_dim, half_rot, eps,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused single-token GDN decode mixer (`head_k_dim = head_v_dim = 128`):
/// L2-norm(q, k) + gating + in-place 128×128 state recurrence + Gated RMSNorm in ONE launch.
///
/// Updates `state` (`[1, num_v_heads, 128, 128]` F32) in place and returns
/// `[1, 1, num_v_heads * 128]` in `out_dtype`.
#[allow(clippy::too_many_arguments)]
pub fn try_gdn_decode_mixer_128(
    mixed_qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    z: &Tensor,
    neg_exp_a: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    state: &mut Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    eps: f32,
    use_sigmoid: bool,
    out_dtype: DType,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[mixed_qkv, a, b, z, neg_exp_a, dt_bias, norm_w, state]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    if num_k_heads == 0 || num_v_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
        return Ok(None);
    }
    let state_per_batch = num_v_heads * 128 * 128;
    if state.dtype() != DType::F32
        || state.elem_count() == 0
        || !state.elem_count().is_multiple_of(state_per_batch)
    {
        return Ok(None);
    }
    let batch_size = state.elem_count() / state_per_batch;
    let expected_qkv = batch_size * (2 * num_k_heads + num_v_heads) * 128;
    let expected_ab = batch_size * num_v_heads;
    let expected_z = batch_size * num_v_heads * 128;
    if mixed_qkv.elem_count() != expected_qkv
        || a.elem_count() != expected_ab
        || b.elem_count() != expected_ab
        || z.elem_count() != expected_z
    {
        return Ok(None);
    }
    if !matches!(out_dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let qkv32 = ensure_dtype(mixed_qkv, DType::F32)?;
    let a32 = ensure_dtype(a, DType::F32)?;
    let b32 = ensure_dtype(b, DType::F32)?;
    let z32 = ensure_dtype(z, DType::F32)?;
    let nea32 = ensure_dtype(neg_exp_a, DType::F32)?;
    let dt32 = ensure_dtype(dt_bias, DType::F32)?;
    let nw32 = ensure_dtype(norm_w, DType::F32)?;
    let out_shape = (batch_size, 1, num_v_heads * 128);
    match mixed_qkv.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let qkvc = ensure_contiguous_view(&qkv32)?;
            let ac = ensure_contiguous_view(&a32)?;
            let bc = ensure_contiguous_view(&b32)?;
            let zc = ensure_contiguous_view(&z32)?;
            let neac = ensure_contiguous_view(&nea32)?;
            let dtc = ensure_contiguous_view(&dt32)?;
            let nwc = ensure_contiguous_view(&nw32)?;
            if !state.is_contiguous() {
                *state = state.contiguous()?;
            }
            let (qkvs, qkvl) = qkvc.storage_and_layout();
            let (as_, al) = ac.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (zs, zl) = zc.storage_and_layout();
            let (neas, neal) = neac.storage_and_layout();
            let (dts, dtl) = dtc.storage_and_layout();
            let (nws, nwl) = nwc.storage_and_layout();
            let (mut sts, stl) = state.storage_mut_and_layout();
            let (
                Storage::Cuda(qkvs),
                Storage::Cuda(as_),
                Storage::Cuda(bs),
                Storage::Cuda(zs),
                Storage::Cuda(neas),
                Storage::Cuda(dts),
                Storage::Cuda(nws),
                Storage::Cuda(sts),
            ) = (&*qkvs, &*as_, &*bs, &*zs, &*neas, &*dts, &*nws, &mut *sts)
            else {
                return Ok(None);
            };
            let out = dev.gdn_decode_mixer_128_dsl(
                out_dtype,
                (qkvs, qkvl.start_offset()),
                (as_, al.start_offset()),
                (bs, bl.start_offset()),
                (zs, zl.start_offset()),
                (neas, neal.start_offset()),
                (dts, dtl.start_offset()),
                (nws, nwl.start_offset()),
                (sts, stl.start_offset()),
                batch_size,
                num_k_heads,
                num_v_heads,
                eps,
                use_sigmoid,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let qkvc = ensure_contiguous_view(&qkv32)?;
            let ac = ensure_contiguous_view(&a32)?;
            let bc = ensure_contiguous_view(&b32)?;
            let zc = ensure_contiguous_view(&z32)?;
            let neac = ensure_contiguous_view(&nea32)?;
            let dtc = ensure_contiguous_view(&dt32)?;
            let nwc = ensure_contiguous_view(&nw32)?;
            if !state.is_contiguous() {
                *state = state.contiguous()?;
            }
            let (qkvs, qkvl) = qkvc.storage_and_layout();
            let (as_, al) = ac.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (zs, zl) = zc.storage_and_layout();
            let (neas, neal) = neac.storage_and_layout();
            let (dts, dtl) = dtc.storage_and_layout();
            let (nws, nwl) = nwc.storage_and_layout();
            let (mut sts, stl) = state.storage_mut_and_layout();
            let (
                Storage::Rocm(qkvs),
                Storage::Rocm(as_),
                Storage::Rocm(bs),
                Storage::Rocm(zs),
                Storage::Rocm(neas),
                Storage::Rocm(dts),
                Storage::Rocm(nws),
                Storage::Rocm(sts),
            ) = (&*qkvs, &*as_, &*bs, &*zs, &*neas, &*dts, &*nws, &mut *sts)
            else {
                return Ok(None);
            };
            let out = dev.gdn_decode_mixer_128_dsl(
                out_dtype,
                (qkvs, qkvl.start_offset()),
                (as_, al.start_offset()),
                (bs, bl.start_offset()),
                (zs, zl.start_offset()),
                (neas, neal.start_offset()),
                (dts, dtl.start_offset()),
                (nws, nwl.start_offset()),
                (sts, stl.start_offset()),
                batch_size,
                num_k_heads,
                num_v_heads,
                eps,
                use_sigmoid,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let qkvc = ensure_contiguous_view(&qkv32)?;
            let ac = ensure_contiguous_view(&a32)?;
            let bc = ensure_contiguous_view(&b32)?;
            let zc = ensure_contiguous_view(&z32)?;
            let neac = ensure_contiguous_view(&nea32)?;
            let dtc = ensure_contiguous_view(&dt32)?;
            let nwc = ensure_contiguous_view(&nw32)?;
            if !state.is_contiguous() {
                *state = state.contiguous()?;
            }
            let out_elems = batch_size * num_v_heads * 128;
            let out_buf = dev.new_buffer(out_elems, out_dtype, "gdn_decode_mixer_128_dsl_out")?;
            {
                let (qkvs, qkvl) = qkvc.storage_and_layout();
                let (as_, al) = ac.storage_and_layout();
                let (bs, bl) = bc.storage_and_layout();
                let (zs, zl) = zc.storage_and_layout();
                let (neas, neal) = neac.storage_and_layout();
                let (dts, dtl) = dtc.storage_and_layout();
                let (nws, nwl) = nwc.storage_and_layout();
                let (mut sts, stl) = state.storage_mut_and_layout();
                let (
                    Storage::Metal(qkvs),
                    Storage::Metal(as_),
                    Storage::Metal(bs),
                    Storage::Metal(zs),
                    Storage::Metal(neas),
                    Storage::Metal(dts),
                    Storage::Metal(nws),
                    Storage::Metal(sts),
                ) = (&*qkvs, &*as_, &*bs, &*zs, &*neas, &*dts, &*nws, &mut *sts)
                else {
                    return Ok(None);
                };
                dev.gdn_decode_mixer_128_dsl(
                    out_dtype,
                    (qkvs.buffer(), qkvl.start_offset() * 4),
                    (as_.buffer(), al.start_offset() * 4),
                    (bs.buffer(), bl.start_offset() * 4),
                    (zs.buffer(), zl.start_offset() * 4),
                    (neas.buffer(), neal.start_offset() * 4),
                    (dts.buffer(), dtl.start_offset() * 4),
                    (nws.buffer(), nwl.start_offset() * 4),
                    (sts.buffer(), stl.start_offset() * 4),
                    (&out_buf, 0),
                    batch_size,
                    num_k_heads,
                    num_v_heads,
                    eps,
                    use_sigmoid,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), out_elems, out_dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if !dev.vk_dsl_loadable("gdn_decode_mixer_128_f32") {
                return Ok(None);
            }
            if out_dtype != DType::F32 {
                return Ok(None);
            }
            let qkvc = ensure_contiguous_offset_zero(&qkv32)?;
            let ac = ensure_contiguous_offset_zero(&a32)?;
            let bc = ensure_contiguous_offset_zero(&b32)?;
            let zc = ensure_contiguous_offset_zero(&z32)?;
            let neac = ensure_contiguous_offset_zero(&nea32)?;
            let dtc = ensure_contiguous_offset_zero(&dt32)?;
            let nwc = ensure_contiguous_offset_zero(&nw32)?;
            if !state.is_contiguous() || state.layout().start_offset() != 0 {
                *state = state.force_contiguous()?;
            }
            let (qkvs, _) = qkvc.storage_and_layout();
            let (as_, _) = ac.storage_and_layout();
            let (bs, _) = bc.storage_and_layout();
            let (zs, _) = zc.storage_and_layout();
            let (neas, _) = neac.storage_and_layout();
            let (dts, _) = dtc.storage_and_layout();
            let (nws, _) = nwc.storage_and_layout();
            let (mut sts, _) = state.storage_mut_and_layout();
            let (
                Storage::Vulkan(qkvs),
                Storage::Vulkan(as_),
                Storage::Vulkan(bs),
                Storage::Vulkan(zs),
                Storage::Vulkan(neas),
                Storage::Vulkan(dts),
                Storage::Vulkan(nws),
                Storage::Vulkan(sts),
            ) = (&*qkvs, &*as_, &*bs, &*zs, &*neas, &*dts, &*nws, &mut *sts)
            else {
                return Ok(None);
            };
            let out = dev.gdn_decode_mixer_128_dsl(
                qkvs,
                as_,
                bs,
                zs,
                neas,
                dts,
                nws,
                sts,
                batch_size,
                num_k_heads,
                num_v_heads,
                eps,
                use_sigmoid,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused MoE router: softmax + top-k + optional top-k renormalization in ONE warp/wavefront launch.
///
/// - `logits`: `[num_tokens, num_experts]` (`num_experts <= 512`, converted to F32 if needed)
/// - Returns `(indices [num_tokens, topk] U32, scores [num_tokens, topk] F32)`.
pub fn try_moe_route(
    logits: &Tensor,
    topk: usize,
    norm_topk: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    if crate::autograd_live::blocked(&[logits]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let (num_tokens, num_experts) = match logits.dims() {
        [t, e] => (*t, *e),
        _ => return Ok(None),
    };
    if num_tokens == 0 || num_experts == 0 || num_experts > 512 || topk == 0 || topk > num_experts {
        return Ok(None);
    }
    let l32 = ensure_dtype(logits, DType::F32)?;
    let out_shape = (num_tokens, topk);
    match logits.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let lc = ensure_contiguous_view(&l32)?;
            let (ls, ll) = lc.storage_and_layout();
            let Storage::Cuda(ls) = &*ls else {
                return Ok(None);
            };
            let (idx_s, sc_s) = dev.moe_route_dsl(
                (ls, ll.start_offset()),
                num_tokens,
                num_experts,
                topk,
                norm_topk,
            )?;
            Ok(Some((
                Tensor::from_storage(Storage::Cuda(idx_s), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Cuda(sc_s), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let lc = ensure_contiguous_view(&l32)?;
            let (ls, ll) = lc.storage_and_layout();
            let Storage::Rocm(ls) = &*ls else {
                return Ok(None);
            };
            let (idx_s, sc_s) = dev.moe_route_dsl(
                (ls, ll.start_offset()),
                num_tokens,
                num_experts,
                topk,
                norm_topk,
            )?;
            Ok(Some((
                Tensor::from_storage(Storage::Rocm(idx_s), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Rocm(sc_s), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let lc = ensure_contiguous_view(&l32)?;
            let idx_buf = dev.new_buffer(num_tokens * topk, DType::U32, "moe_route_idx_out")?;
            let sc_buf = dev.new_buffer(num_tokens * topk, DType::F32, "moe_route_sc_out")?;
            {
                let (ls, ll) = lc.storage_and_layout();
                let Storage::Metal(ls) = &*ls else {
                    return Ok(None);
                };
                dev.moe_route_dsl(
                    (ls.buffer(), ll.start_offset() * 4),
                    (&idx_buf, 0),
                    (&sc_buf, 0),
                    num_tokens,
                    num_experts,
                    topk,
                    norm_topk,
                )?;
            }
            let idx_s =
                crate::MetalStorage::new(idx_buf, dev.clone(), num_tokens * topk, DType::U32);
            let sc_s = crate::MetalStorage::new(sc_buf, dev.clone(), num_tokens * topk, DType::F32);
            Ok(Some((
                Tensor::from_storage(Storage::Metal(idx_s), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Metal(sc_s), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            let lc = ensure_contiguous_offset_zero(&l32)?;
            let (ls, _) = lc.storage_and_layout();
            let Storage::Vulkan(ls) = &*ls else {
                return Ok(None);
            };
            let (idx_s, sc_s) = dev.moe_route_dsl(ls, num_tokens, num_experts, topk, norm_topk)?;
            Ok(Some((
                Tensor::from_storage(Storage::Vulkan(idx_s), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Vulkan(sc_s), out_shape, BackpropOp::none(), false),
            )))
        }
        _ => Ok(None),
    }
}

/// Canonical DSL O(t * topk) GPU CSR MoE expert binning (`num_experts <= 512`).
///
/// - `ids`: `[num_tokens, topk]` `U32`
/// - Returns `(counts [num_experts], offsets [num_experts + 1], cursor [num_experts], rowids [num_tokens * topk, 2])`
///   all `U32`, where `rowids[pos] = [slot, token]` (`uint2(ii0, ii1)`).
pub fn try_moe_bin_ids(
    ids: &Tensor,
    num_experts: usize,
) -> Result<Option<(Tensor, Tensor, Tensor, Tensor)>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let (num_tokens, topk) = match ids.dims() {
        [t, k] => (*t, *k),
        _ => return Ok(None),
    };
    if num_tokens == 0
        || topk == 0
        || num_experts == 0
        || num_experts > 512
        || ids.dtype() != DType::U32
    {
        return Ok(None);
    }
    let total = num_tokens * topk;
    match ids.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let ic = ensure_contiguous_view(ids)?;
            let (is_, il) = ic.storage_and_layout();
            let Storage::Cuda(is_) = &*is_ else {
                return Ok(None);
            };
            let (counts, offsets, cursor, rowids) =
                dev.moe_bin_ids_dsl((is_, il.start_offset()), num_tokens, topk, num_experts)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Cuda(counts),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Cuda(offsets),
                    num_experts + 1,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Cuda(cursor),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Cuda(rowids), (total, 2), BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let ic = ensure_contiguous_view(ids)?;
            let (is_, il) = ic.storage_and_layout();
            let Storage::Rocm(is_) = &*is_ else {
                return Ok(None);
            };
            let (counts, offsets, cursor, rowids) =
                dev.moe_bin_ids_dsl((is_, il.start_offset()), num_tokens, topk, num_experts)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Rocm(counts),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Rocm(offsets),
                    num_experts + 1,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Rocm(cursor),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Rocm(rowids), (total, 2), BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let ic = ensure_contiguous_view(ids)?;
            let counts_b = dev.new_buffer(num_experts, DType::U32, "moe_bin_counts_dsl")?;
            let offsets_b = dev.new_buffer(num_experts + 1, DType::U32, "moe_bin_offsets_dsl")?;
            let cursor_b = dev.new_buffer(num_experts, DType::U32, "moe_bin_cursor_dsl")?;
            let rowids_b = dev.new_buffer(total * 2, DType::U32, "moe_bin_rowids_dsl")?;
            {
                let (is_, il) = ic.storage_and_layout();
                let Storage::Metal(is_) = &*is_ else {
                    return Ok(None);
                };
                dev.moe_bin_ids_dsl(
                    (is_.buffer(), il.start_offset() * 4),
                    (&counts_b, 0),
                    (&offsets_b, 0),
                    (&cursor_b, 0),
                    (&rowids_b, 0),
                    num_tokens,
                    topk,
                    num_experts,
                )?;
            }
            Ok(Some((
                Tensor::from_storage(
                    Storage::Metal(crate::MetalStorage::new(
                        counts_b,
                        dev.clone(),
                        num_experts,
                        DType::U32,
                    )),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Metal(crate::MetalStorage::new(
                        offsets_b,
                        dev.clone(),
                        num_experts + 1,
                        DType::U32,
                    )),
                    num_experts + 1,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Metal(crate::MetalStorage::new(
                        cursor_b,
                        dev.clone(),
                        num_experts,
                        DType::U32,
                    )),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Metal(crate::MetalStorage::new(
                        rowids_b,
                        dev.clone(),
                        total * 2,
                        DType::U32,
                    )),
                    (total, 2),
                    BackpropOp::none(),
                    false,
                ),
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            let ic = ensure_contiguous_offset_zero(ids)?;
            let (is_, _) = ic.storage_and_layout();
            let Storage::Vulkan(is_) = &*is_ else {
                return Ok(None);
            };
            let (counts, offsets, cursor, rowids) =
                dev.moe_bin_ids_dsl(is_, num_tokens, topk, num_experts)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Vulkan(counts),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Vulkan(offsets),
                    num_experts + 1,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Vulkan(cursor),
                    num_experts,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Vulkan(rowids),
                    (total, 2),
                    BackpropOp::none(),
                    false,
                ),
            )))
        }
        _ => Ok(None),
    }
}

/// Fused MoE SwiGLU over merged `[..., 2 * inter]` gate-up output:
/// `out[..., i] = silu(gate_up[..., i]) * gate_up[..., inter + i]`.
pub fn try_moe_swiglu_merged(gate_up: &Tensor) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[gate_up]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = gate_up.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let dims = gate_up.dims();
    if dims.is_empty() || dims[dims.len() - 1] == 0 || !dims[dims.len() - 1].is_multiple_of(2) {
        return Ok(None);
    }
    let inter = dims[dims.len() - 1] / 2;
    let rows: usize = dims[..dims.len() - 1].iter().product::<usize>().max(1);
    let total = rows * inter;
    if total == 0 {
        return Ok(None);
    }
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(inter);
    let out_shape = Shape::from(out_dims);
    match gate_up.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let gc = ensure_contiguous_view(gate_up)?;
            let (gs, gl) = gc.storage_and_layout();
            let Storage::Cuda(gs) = &*gs else {
                return Ok(None);
            };
            let out = dev.moe_swiglu_merged_dsl(dtype, (gs, gl.start_offset()), rows, inter)?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let gc = ensure_contiguous_view(gate_up)?;
            let (gs, gl) = gc.storage_and_layout();
            let Storage::Rocm(gs) = &*gs else {
                return Ok(None);
            };
            let out = dev.moe_swiglu_merged_dsl(dtype, (gs, gl.start_offset()), rows, inter)?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let gc = ensure_contiguous_view(gate_up)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(total, dtype, "moe_swiglu_merged_dsl_out")?;
            {
                let (gs, gl) = gc.storage_and_layout();
                let Storage::Metal(gs) = &*gs else {
                    return Ok(None);
                };
                dev.moe_swiglu_merged_dsl(
                    dtype,
                    (gs.buffer(), gl.start_offset() * eb),
                    (&out_buf, 0),
                    rows,
                    inter,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let gc = ensure_contiguous_offset_zero(gate_up)?;
            let (gs, _) = gc.storage_and_layout();
            let Storage::Vulkan(gs) = &*gs else {
                return Ok(None);
            };
            let out = dev.moe_swiglu_merged_dsl(gs, rows, inter)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused sparse MoE weighted top-k combine + optional shared-expert residual:
/// `out[t, h] = (shared[t, h] if Some) + sum_{k=0..topk} scores[t, k] * experts[t, k, h]`.
pub fn try_moe_weighted_combine(
    experts: &Tensor,
    scores: &Tensor,
    shared: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[experts, scores])
        || shared.is_some_and(|s| crate::autograd_live::blocked(&[s]))
    {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = experts.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let (num_tokens, topk, hidden) = match experts.dims() {
        [t, k, h] => (*t, *k, *h),
        _ => return Ok(None),
    };
    if num_tokens == 0 || topk == 0 || hidden == 0 {
        return Ok(None);
    }
    if scores.elem_count() != num_tokens * topk {
        return Ok(None);
    }
    if let Some(sh) = shared {
        if sh.elem_count() != num_tokens * hidden || sh.dtype() != dtype {
            return Ok(None);
        }
    }
    let sc32 = ensure_dtype(scores, DType::F32)?;
    let out_shape = (num_tokens, hidden);
    match experts.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let ec = ensure_contiguous_view(experts)?;
            let scc = ensure_contiguous_view(&sc32)?;
            let shc = match shared {
                Some(sh) => Some(ensure_contiguous_view(sh)?),
                None => None,
            };
            let (es, el) = ec.storage_and_layout();
            let (scs, scl) = scc.storage_and_layout();
            let sh_guard = shc.as_ref().map(|t| t.storage_and_layout());
            let (Storage::Cuda(es), Storage::Cuda(scs)) = (&*es, &*scs) else {
                return Ok(None);
            };
            let sh_arg = match sh_guard.as_ref() {
                Some((s, l)) => match &**s {
                    Storage::Cuda(cs) => Some((cs, l.start_offset())),
                    _ => return Ok(None),
                },
                None => None,
            };
            let out = dev.moe_weighted_combine_dsl(
                dtype,
                (es, el.start_offset()),
                (scs, scl.start_offset()),
                sh_arg,
                num_tokens,
                topk,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let ec = ensure_contiguous_view(experts)?;
            let scc = ensure_contiguous_view(&sc32)?;
            let shc = match shared {
                Some(sh) => Some(ensure_contiguous_view(sh)?),
                None => None,
            };
            let (es, el) = ec.storage_and_layout();
            let (scs, scl) = scc.storage_and_layout();
            let sh_guard = shc.as_ref().map(|t| t.storage_and_layout());
            let (Storage::Rocm(es), Storage::Rocm(scs)) = (&*es, &*scs) else {
                return Ok(None);
            };
            let sh_arg = match sh_guard.as_ref() {
                Some((s, l)) => match &**s {
                    Storage::Rocm(rs) => Some((rs, l.start_offset())),
                    _ => return Ok(None),
                },
                None => None,
            };
            let out = dev.moe_weighted_combine_dsl(
                dtype,
                (es, el.start_offset()),
                (scs, scl.start_offset()),
                sh_arg,
                num_tokens,
                topk,
                hidden,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let ec = ensure_contiguous_view(experts)?;
            let scc = ensure_contiguous_view(&sc32)?;
            let shc = match shared {
                Some(sh) => Some(ensure_contiguous_view(sh)?),
                None => None,
            };
            let eb = dtype.size_in_bytes();
            let out_buf =
                dev.new_buffer(num_tokens * hidden, dtype, "moe_weighted_combine_dsl_out")?;
            {
                let (es, el) = ec.storage_and_layout();
                let (scs, scl) = scc.storage_and_layout();
                let sh_guard = shc.as_ref().map(|t| t.storage_and_layout());
                let (Storage::Metal(es), Storage::Metal(scs)) = (&*es, &*scs) else {
                    return Ok(None);
                };
                let sh_arg = match sh_guard.as_ref() {
                    Some((s, l)) => match &**s {
                        Storage::Metal(ms) => Some((ms.buffer(), l.start_offset() * eb)),
                        _ => return Ok(None),
                    },
                    None => None,
                };
                dev.moe_weighted_combine_dsl(
                    dtype,
                    (es.buffer(), el.start_offset() * eb),
                    (scs.buffer(), scl.start_offset() * 4),
                    sh_arg,
                    (&out_buf, 0),
                    num_tokens,
                    topk,
                    hidden,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), num_tokens * hidden, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let ec = ensure_contiguous_offset_zero(experts)?;
            let scc = ensure_contiguous_offset_zero(&sc32)?;
            let shc = match shared {
                Some(sh) => Some(ensure_contiguous_offset_zero(sh)?),
                None => None,
            };
            let (es, _) = ec.storage_and_layout();
            let (scs, _) = scc.storage_and_layout();
            let sh_guard = shc.as_ref().map(|t| t.storage_and_layout());
            let (Storage::Vulkan(es), Storage::Vulkan(scs)) = (&*es, &*scs) else {
                return Ok(None);
            };
            let sh_arg = match sh_guard.as_ref() {
                Some((s, _)) => match &**s {
                    Storage::Vulkan(vs) => Some(vs),
                    _ => return Ok(None),
                },
                None => None,
            };
            let out = dev.moe_weighted_combine_dsl(es, scs, sh_arg, num_tokens, topk, hidden)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}
