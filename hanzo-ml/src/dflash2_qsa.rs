//! Backend-independent DFlash 2 speculative decoding, GDN state-trail recurrence,
//! and QSA/LSA GPU sparse index scoring powered by canonical `hanzo-kernel` DSL
//! artifacts across CUDA, Metal, ROCm, and Vulkan (Wave32 + Wave64).
//!
//! Each `try_*` entry point validates shapes/dtypes, honours nonzero tensor offsets cleanly
//! (zero-copy byte/element offsets on CUDA, Metal, and ROCm; `force_contiguous()` on Vulkan),
//! and returns `Ok(None)` when disabled via `HANZO_ZEN6_DSL=0` / `ML_ZEN6_DSL=0` or on CPU /
//! unsupported shapes/dtypes so callers fall back seamlessly.

#![allow(unused_variables, unused_mut, unreachable_code, dead_code)]

#[allow(unused_imports)]
use crate::op::BackpropOp;
use crate::zen6::zen6_dsl_enabled;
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

fn ensure_dtype(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

/// Fused dynamic 2-tap DFlash 2 block convolution + optional residual add.
///
/// - `x`: `[slots, hidden]` (`F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan)
/// - `dynamic_k`: `[slots, 2, kernel_size, hidden / group_size]` (same dtype as `x`)
/// - `base_kernel`: `[2, kernel_size, hidden]` (same dtype as `x`)
/// - `residual`: optional `[slots, hidden]` (same dtype as `x`)
/// - `half_idx`: `0` or `1`
#[allow(clippy::too_many_arguments)]
pub fn try_dflash2_block_conv(
    x: &Tensor,
    dynamic_k: &Tensor,
    base_kernel: &Tensor,
    residual: Option<&Tensor>,
    kernel_size: usize,
    group_size: usize,
    half_idx: usize,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[x, dynamic_k, base_kernel])
        || residual.is_some_and(|r| crate::autograd_live::blocked(&[r]))
    {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let (slots, hidden) = match x.dims() {
        &[s, h] => (s, h),
        _ => return Ok(None),
    };
    if slots == 0
        || hidden == 0
        || kernel_size == 0
        || group_size == 0
        || !hidden.is_multiple_of(group_size)
        || half_idx > 1
    {
        return Ok(None);
    }
    let groups = hidden / group_size;
    if dynamic_k.dtype() != dtype
        || dynamic_k.elem_count() != slots * 2 * kernel_size * groups
        || base_kernel.dtype() != dtype
        || base_kernel.elem_count() != 2 * kernel_size * hidden
    {
        return Ok(None);
    }
    if let Some(res) = residual {
        if res.dtype() != dtype || res.dims() != [slots, hidden] {
            return Ok(None);
        }
    }
    let out_shape = (slots, hidden);
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let dkc = ensure_contiguous_view(dynamic_k)?;
            let bkc = ensure_contiguous_view(base_kernel)?;
            let rc = match residual {
                Some(r) => Some(ensure_contiguous_view(r)?),
                None => None,
            };
            let (xs, xl) = xc.storage_and_layout();
            let (dks, dkl) = dkc.storage_and_layout();
            let (bks, bkl) = bkc.storage_and_layout();
            let r_guard = rc.as_ref().map(|t| t.storage_and_layout());
            let (Storage::Cuda(xs), Storage::Cuda(dks), Storage::Cuda(bks)) = (&*xs, &*dks, &*bks)
            else {
                return Ok(None);
            };
            let r_arg = match r_guard.as_ref() {
                Some((s, l)) => match &**s {
                    Storage::Cuda(cs) => Some((cs, l.start_offset())),
                    _ => return Ok(None),
                },
                None => None,
            };
            let out = dev.dflash2_block_conv_dsl(
                dtype,
                (xs, xl.start_offset()),
                (dks, dkl.start_offset()),
                (bks, bkl.start_offset()),
                r_arg,
                slots,
                hidden,
                kernel_size,
                group_size,
                half_idx,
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
            let xc = ensure_contiguous_view(x)?;
            let dkc = ensure_contiguous_view(dynamic_k)?;
            let bkc = ensure_contiguous_view(base_kernel)?;
            let rc = match residual {
                Some(r) => Some(ensure_contiguous_view(r)?),
                None => None,
            };
            let (xs, xl) = xc.storage_and_layout();
            let (dks, dkl) = dkc.storage_and_layout();
            let (bks, bkl) = bkc.storage_and_layout();
            let r_guard = rc.as_ref().map(|t| t.storage_and_layout());
            let (Storage::Rocm(xs), Storage::Rocm(dks), Storage::Rocm(bks)) = (&*xs, &*dks, &*bks)
            else {
                return Ok(None);
            };
            let r_arg = match r_guard.as_ref() {
                Some((s, l)) => match &**s {
                    Storage::Rocm(rs) => Some((rs, l.start_offset())),
                    _ => return Ok(None),
                },
                None => None,
            };
            let out = dev.dflash2_block_conv_dsl(
                dtype,
                (xs, xl.start_offset()),
                (dks, dkl.start_offset()),
                (bks, bkl.start_offset()),
                r_arg,
                slots,
                hidden,
                kernel_size,
                group_size,
                half_idx,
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
            let xc = ensure_contiguous_view(x)?;
            let dkc = ensure_contiguous_view(dynamic_k)?;
            let bkc = ensure_contiguous_view(base_kernel)?;
            let rc = match residual {
                Some(r) => Some(ensure_contiguous_view(r)?),
                None => None,
            };
            let eb = dtype.size_in_bytes();
            let total = slots * hidden;
            let out_buf = dev.new_buffer(total, dtype, "dflash2_block_conv_dsl_out")?;
            {
                let (xs, xl) = xc.storage_and_layout();
                let (dks, dkl) = dkc.storage_and_layout();
                let (bks, bkl) = bkc.storage_and_layout();
                let r_guard = rc.as_ref().map(|t| t.storage_and_layout());
                let (Storage::Metal(xs), Storage::Metal(dks), Storage::Metal(bks)) =
                    (&*xs, &*dks, &*bks)
                else {
                    return Ok(None);
                };
                let r_arg = match r_guard.as_ref() {
                    Some((s, l)) => match &**s {
                        Storage::Metal(ms) => Some((ms.buffer(), l.start_offset() * eb)),
                        _ => return Ok(None),
                    },
                    None => None,
                };
                dev.dflash2_block_conv_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * eb),
                    (dks.buffer(), dkl.start_offset() * eb),
                    (bks.buffer(), bkl.start_offset() * eb),
                    r_arg,
                    (&out_buf, 0),
                    slots,
                    hidden,
                    kernel_size,
                    group_size,
                    half_idx,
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
            let xc = ensure_contiguous_offset_zero(x)?;
            let dkc = ensure_contiguous_offset_zero(dynamic_k)?;
            let bkc = ensure_contiguous_offset_zero(base_kernel)?;
            let rc = match residual {
                Some(r) => Some(ensure_contiguous_offset_zero(r)?),
                None => None,
            };
            let (xs, _) = xc.storage_and_layout();
            let (dks, _) = dkc.storage_and_layout();
            let (bks, _) = bkc.storage_and_layout();
            let r_guard = rc.as_ref().map(|t| t.storage_and_layout());
            let (Storage::Vulkan(xs), Storage::Vulkan(dks), Storage::Vulkan(bks)) =
                (&*xs, &*dks, &*bks)
            else {
                return Ok(None);
            };
            let r_arg = match r_guard.as_ref() {
                Some((s, _)) => match &**s {
                    Storage::Vulkan(vs) => Some(vs),
                    _ => return Ok(None),
                },
                None => None,
            };
            let out = dev.dflash2_block_conv_dsl(
                xs,
                dks,
                bks,
                r_arg,
                slots,
                hidden,
                kernel_size,
                group_size,
                half_idx,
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

/// Single-dispatch deterministic streaming top-k (`1 <= k <= 128`) along the last dimension.
///
/// Larger value wins; ties break deterministically to the smaller column index; `NaN`s are
/// excluded (padded with `(-inf, u32::MAX)` if fewer than `k` finite entries exist).
///
/// - `logits`: `[nrows, ncols]` or `[ncols]` (`F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan)
/// - Returns `(values_f32, indices_u32)` shaped `[nrows, k]` (or `[k]` for 1D input).
pub fn try_dflash2_topk(logits: &Tensor, k: usize) -> Result<Option<(Tensor, Tensor)>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = logits.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let (nrows, ncols, is_1d) = match *logits.dims() {
        [c] => (1usize, c, true),
        [r, c] => (r, c, false),
        _ => return Ok(None),
    };
    if nrows == 0 || ncols == 0 || k == 0 || k > 128 || k > ncols {
        return Ok(None);
    }
    let out_shape: crate::Shape = if is_1d {
        crate::Shape::from((k,))
    } else {
        crate::Shape::from((nrows, k))
    };
    match logits.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let lc = ensure_contiguous_view(logits)?;
            let (ls, ll) = lc.storage_and_layout();
            let Storage::Cuda(ls) = &*ls else {
                return Ok(None);
            };
            let (vals, idxs) =
                dev.dflash2_topk_dsl(dtype, (ls, ll.start_offset()), nrows, ncols, k)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Cuda(vals),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Cuda(idxs), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let lc = ensure_contiguous_view(logits)?;
            let (ls, ll) = lc.storage_and_layout();
            let Storage::Rocm(ls) = &*ls else {
                return Ok(None);
            };
            let (vals, idxs) =
                dev.dflash2_topk_dsl(dtype, (ls, ll.start_offset()), nrows, ncols, k)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Rocm(vals),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Rocm(idxs), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let lc = ensure_contiguous_view(logits)?;
            let eb = dtype.size_in_bytes();
            let out_elems = nrows * k;
            let vals_buf = dev.new_buffer(out_elems, DType::F32, "dflash2_topk_vals_out")?;
            let idxs_buf = dev.new_buffer(out_elems, DType::U32, "dflash2_topk_idxs_out")?;
            {
                let (ls, ll) = lc.storage_and_layout();
                let Storage::Metal(ls) = &*ls else {
                    return Ok(None);
                };
                dev.dflash2_topk_dsl(
                    dtype,
                    (ls.buffer(), ll.start_offset() * eb),
                    (&vals_buf, 0),
                    (&idxs_buf, 0),
                    nrows,
                    ncols,
                    k,
                )?;
            }
            let vs = crate::MetalStorage::new(vals_buf, dev.clone(), out_elems, DType::F32);
            let is = crate::MetalStorage::new(idxs_buf, dev.clone(), out_elems, DType::U32);
            Ok(Some((
                Tensor::from_storage(
                    Storage::Metal(vs),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Metal(is), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let lc = ensure_contiguous_offset_zero(logits)?;
            let (ls, _) = lc.storage_and_layout();
            let Storage::Vulkan(ls) = &*ls else {
                return Ok(None);
            };
            let (vals, idxs) = dev.dflash2_topk_dsl(ls, nrows, ncols, k)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Vulkan(vals),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Vulkan(idxs), out_shape, BackpropOp::none(), false),
            )))
        }
        _ => Ok(None),
    }
}

/// Single-dispatch DFlash 2 pairwise candidate greedy walk across `slots`.
///
/// - `topk_vals`: `[slots, top_k]` (`F32`)
/// - `topk_ids`: `[slots, top_k]` (`U32`)
/// - `gate_hidden`: `[slots, rank]` (`F32`/`F16`/`BF16`; `rank <= 4096`)
/// - `pred_codebook`: `[vocab, rank]` (same dtype as `gate_hidden`)
/// - `succ_codebook`: `[vocab, rank]` (same dtype as `gate_hidden`)
/// - Returns `[slots]` (`U32`)
#[allow(clippy::too_many_arguments)]
pub fn try_dflash2_greedy_walk(
    topk_vals: &Tensor,
    topk_ids: &Tensor,
    gate_hidden: &Tensor,
    pred_codebook: &Tensor,
    succ_codebook: &Tensor,
    anchor_token: u32,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = gate_hidden.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let (slots, top_k) = match topk_vals.dims() {
        &[s, k] => (s, k),
        _ => return Ok(None),
    };
    if slots == 0 || top_k == 0 || top_k > 128 {
        return Ok(None);
    }
    let (gh_slots, rank) = match gate_hidden.dims() {
        &[s, r] => (s, r),
        _ => return Ok(None),
    };
    if gh_slots != slots || rank == 0 || rank > 4096 {
        return Ok(None);
    }
    if topk_ids.dims() != [slots, top_k]
        || topk_ids.dtype() != DType::U32
        || pred_codebook.dtype() != dtype
        || succ_codebook.dtype() != dtype
        || pred_codebook.dims().len() != 2
        || succ_codebook.dims().len() != 2
        || pred_codebook.dims()[1] != rank
        || succ_codebook.dims()[1] != rank
    {
        return Ok(None);
    }
    let vals32 = ensure_dtype(topk_vals, DType::F32)?;
    let out_shape = (slots,);
    match gate_hidden.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let vc = ensure_contiguous_view(&vals32)?;
            let ic = ensure_contiguous_view(topk_ids)?;
            let gc = ensure_contiguous_view(gate_hidden)?;
            let pc = ensure_contiguous_view(pred_codebook)?;
            let sc = ensure_contiguous_view(succ_codebook)?;
            let (vs, vl) = vc.storage_and_layout();
            let (is, il) = ic.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (ps, pl) = pc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (
                Storage::Cuda(vs),
                Storage::Cuda(is),
                Storage::Cuda(gs),
                Storage::Cuda(ps),
                Storage::Cuda(ss),
            ) = (&*vs, &*is, &*gs, &*ps, &*ss)
            else {
                return Ok(None);
            };
            let out = dev.dflash2_greedy_walk_dsl(
                dtype,
                (vs, vl.start_offset()),
                (is, il.start_offset()),
                (gs, gl.start_offset()),
                (ps, pl.start_offset()),
                (ss, sl.start_offset()),
                anchor_token,
                slots,
                top_k,
                rank,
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
            let vc = ensure_contiguous_view(&vals32)?;
            let ic = ensure_contiguous_view(topk_ids)?;
            let gc = ensure_contiguous_view(gate_hidden)?;
            let pc = ensure_contiguous_view(pred_codebook)?;
            let sc = ensure_contiguous_view(succ_codebook)?;
            let (vs, vl) = vc.storage_and_layout();
            let (is, il) = ic.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (ps, pl) = pc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (
                Storage::Rocm(vs),
                Storage::Rocm(is),
                Storage::Rocm(gs),
                Storage::Rocm(ps),
                Storage::Rocm(ss),
            ) = (&*vs, &*is, &*gs, &*ps, &*ss)
            else {
                return Ok(None);
            };
            let out = dev.dflash2_greedy_walk_dsl(
                dtype,
                (vs, vl.start_offset()),
                (is, il.start_offset()),
                (gs, gl.start_offset()),
                (ps, pl.start_offset()),
                (ss, sl.start_offset()),
                anchor_token,
                slots,
                top_k,
                rank,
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
            let vc = ensure_contiguous_view(&vals32)?;
            let ic = ensure_contiguous_view(topk_ids)?;
            let gc = ensure_contiguous_view(gate_hidden)?;
            let pc = ensure_contiguous_view(pred_codebook)?;
            let sc = ensure_contiguous_view(succ_codebook)?;
            let eb = dtype.size_in_bytes();
            let out_buf = dev.new_buffer(slots, DType::U32, "dflash2_greedy_walk_dsl_out")?;
            {
                let (vs, vl) = vc.storage_and_layout();
                let (is, il) = ic.storage_and_layout();
                let (gs, gl) = gc.storage_and_layout();
                let (ps, pl) = pc.storage_and_layout();
                let (ss, sl) = sc.storage_and_layout();
                let (
                    Storage::Metal(vs),
                    Storage::Metal(is),
                    Storage::Metal(gs),
                    Storage::Metal(ps),
                    Storage::Metal(ss),
                ) = (&*vs, &*is, &*gs, &*ps, &*ss)
                else {
                    return Ok(None);
                };
                dev.dflash2_greedy_walk_dsl(
                    dtype,
                    (vs.buffer(), vl.start_offset() * 4),
                    (is.buffer(), il.start_offset() * 4),
                    (gs.buffer(), gl.start_offset() * eb),
                    (ps.buffer(), pl.start_offset() * eb),
                    (ss.buffer(), sl.start_offset() * eb),
                    (&out_buf, 0),
                    anchor_token,
                    slots,
                    top_k,
                    rank,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), slots, DType::U32);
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
            let vc = ensure_contiguous_offset_zero(&vals32)?;
            let ic = ensure_contiguous_offset_zero(topk_ids)?;
            let gc = ensure_contiguous_offset_zero(gate_hidden)?;
            let pc = ensure_contiguous_offset_zero(pred_codebook)?;
            let sc = ensure_contiguous_offset_zero(succ_codebook)?;
            let (vs, _) = vc.storage_and_layout();
            let (is, _) = ic.storage_and_layout();
            let (gs, _) = gc.storage_and_layout();
            let (ps, _) = pc.storage_and_layout();
            let (ss, _) = sc.storage_and_layout();
            let (
                Storage::Vulkan(vs),
                Storage::Vulkan(is),
                Storage::Vulkan(gs),
                Storage::Vulkan(ps),
                Storage::Vulkan(ss),
            ) = (&*vs, &*is, &*gs, &*ps, &*ss)
            else {
                return Ok(None);
            };
            let out =
                dev.dflash2_greedy_walk_dsl(vs, is, gs, ps, ss, anchor_token, slots, top_k, rank)?;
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

/// Fused Qwen Sparse Attention (QSA) & Hanzo LSA compressed-key index scoring:
/// `scores[r, g] = (1 / sqrt(dim)) * sum_{h=0..heads} max(0.0, dot(q[r, h, :], kc[g, :]))`.
///
/// - `q`: `[rows, heads, dim]` (`F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan; `dim <= 256`)
/// - `kc`: `[groups, dim]` (same dtype as `q`)
/// - Returns `[rows, groups]` (`F32`).
pub fn try_qsa_index_score(q: &Tensor, kc: &Tensor) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[q, kc]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = q.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) || kc.dtype() != dtype {
        return Ok(None);
    }
    let (rows, heads, dim) = match q.dims() {
        &[r, h, d] => (r, h, d),
        _ => return Ok(None),
    };
    let (groups, kdim) = match kc.dims() {
        &[g, d] => (g, d),
        _ => return Ok(None),
    };
    if rows == 0 || heads == 0 || groups == 0 || dim == 0 || dim > 256 || kdim != dim {
        return Ok(None);
    }
    let out_shape = (rows, groups);
    match q.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let qc = ensure_contiguous_view(q)?;
            let kcc = ensure_contiguous_view(kc)?;
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kcc.storage_and_layout();
            let (Storage::Cuda(qs), Storage::Cuda(ks)) = (&*qs, &*ks) else {
                return Ok(None);
            };
            let out = dev.qsa_index_score_dsl(
                dtype,
                (qs, ql.start_offset()),
                (ks, kl.start_offset()),
                rows,
                heads,
                groups,
                dim,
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
            let qc = ensure_contiguous_view(q)?;
            let kcc = ensure_contiguous_view(kc)?;
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kcc.storage_and_layout();
            let (Storage::Rocm(qs), Storage::Rocm(ks)) = (&*qs, &*ks) else {
                return Ok(None);
            };
            let out = dev.qsa_index_score_dsl(
                dtype,
                (qs, ql.start_offset()),
                (ks, kl.start_offset()),
                rows,
                heads,
                groups,
                dim,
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
            let qc = ensure_contiguous_view(q)?;
            let kcc = ensure_contiguous_view(kc)?;
            let eb = dtype.size_in_bytes();
            let out_elems = rows * groups;
            let out_buf = dev.new_buffer(out_elems, DType::F32, "qsa_index_score_dsl_out")?;
            {
                let (qs, ql) = qc.storage_and_layout();
                let (ks, kl) = kcc.storage_and_layout();
                let (Storage::Metal(qs), Storage::Metal(ks)) = (&*qs, &*ks) else {
                    return Ok(None);
                };
                dev.qsa_index_score_dsl(
                    dtype,
                    (qs.buffer(), ql.start_offset() * eb),
                    (ks.buffer(), kl.start_offset() * eb),
                    (&out_buf, 0),
                    rows,
                    heads,
                    groups,
                    dim,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), out_elems, DType::F32);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if !dev.vk_dsl_loadable("qsa_index_score_f32") {
                return Ok(None);
            }
            let q32 = if dtype == DType::F32 {
                q.clone()
            } else {
                q.to_dtype(DType::F32)?
            };
            let kc32 = if kc.dtype() == DType::F32 {
                kc.clone()
            } else {
                kc.to_dtype(DType::F32)?
            };
            let qc = ensure_contiguous_offset_zero(&q32)?;
            let kcc = ensure_contiguous_offset_zero(&kc32)?;
            let (qs, _) = qc.storage_and_layout();
            let (ks, _) = kcc.storage_and_layout();
            let (Storage::Vulkan(qs), Storage::Vulkan(ks)) = (&*qs, &*ks) else {
                return Ok(None);
            };
            let out = dev.qsa_index_score_dsl(qs, ks, rows, heads, groups, dim)?;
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

/// Fused Gated DeltaNet recurrent scan with per-step state-trail recording for speculative
/// verification (DFlash 2 / MTP) with O(1) atomic rollback across all GPU backends.
///
/// - `q`, `k`: `[B, H, S, K]` (`F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan; `q` pre-scaled by `1/sqrt(K)`)
/// - `v`: `[B, H, S, V]` (same dtype as `q`; `(K, V) in {(128, 128), (64, 64)}`)
/// - `g`, `beta`: `[B, H, S]` (converted to `F32` if needed)
/// - `state`: `&mut [B, H, K, V]` (`F32`, updated in place to post-step `S - 1`)
/// - Returns `(out: [B, H, S, V] in q.dtype(), trail_states: [S, B, H, K, V] in F32)` where
///   `trail_states.narrow(0, t, 1)` holds the exact post-update state after step `t`.
#[allow(clippy::too_many_arguments)]
pub fn try_gdn_scan_trail(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    if crate::autograd_live::blocked(&[q, k, v, g, beta]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = q.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || k.dtype() != dtype
        || v.dtype() != dtype
        || state.dtype() != DType::F32
    {
        return Ok(None);
    }
    let (batch, heads, seq_len, k_dim) = match q.dims() {
        &[b, h, s, kd] => (b, h, s, kd),
        _ => return Ok(None),
    };
    let v_dim = match v.dims() {
        &[b, h, s, vd] if b == batch && h == heads && s == seq_len => vd,
        _ => return Ok(None),
    };
    if !matches!((k_dim, v_dim), (128, 128) | (64, 64)) {
        return Ok(None);
    }
    if k.dims() != [batch, heads, seq_len, k_dim]
        || g.dims() != [batch, heads, seq_len]
        || beta.dims() != [batch, heads, seq_len]
        || state.dims() != [batch, heads, k_dim, v_dim]
    {
        return Ok(None);
    }
    let bh_total = batch * heads;
    if bh_total == 0 || seq_len == 0 {
        return Ok(None);
    }
    let g32 = ensure_dtype(g, DType::F32)?;
    let beta32 = ensure_dtype(beta, DType::F32)?;
    let out_shape = (batch, heads, seq_len, v_dim);
    let trail_shape = (seq_len, batch, heads, k_dim, v_dim);
    match q.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let qc = ensure_contiguous_view(q)?;
            let kc = ensure_contiguous_view(k)?;
            let vc = ensure_contiguous_view(v)?;
            let gc = ensure_contiguous_view(&g32)?;
            let bc = ensure_contiguous_view(&beta32)?;
            if !state.is_contiguous() {
                *state = state.contiguous()?;
            }
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (mut sts, stl) = state.storage_mut_and_layout();
            let (
                Storage::Cuda(qs),
                Storage::Cuda(ks),
                Storage::Cuda(vs),
                Storage::Cuda(gs),
                Storage::Cuda(bs),
                Storage::Cuda(sts),
            ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &mut *sts)
            else {
                return Ok(None);
            };
            let (out, trail) = dev.gdn_scan_trail_dsl(
                dtype,
                (qs, ql.start_offset()),
                (ks, kl.start_offset()),
                (vs, vl.start_offset()),
                (gs, gl.start_offset()),
                (bs, bl.start_offset()),
                (sts, stl.start_offset()),
                bh_total,
                seq_len,
                k_dim,
                v_dim,
            )?;
            Ok(Some((
                Tensor::from_storage(Storage::Cuda(out), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Cuda(trail), trail_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let qc = ensure_contiguous_view(q)?;
            let kc = ensure_contiguous_view(k)?;
            let vc = ensure_contiguous_view(v)?;
            let gc = ensure_contiguous_view(&g32)?;
            let bc = ensure_contiguous_view(&beta32)?;
            if !state.is_contiguous() {
                *state = state.contiguous()?;
            }
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (mut sts, stl) = state.storage_mut_and_layout();
            let (
                Storage::Rocm(qs),
                Storage::Rocm(ks),
                Storage::Rocm(vs),
                Storage::Rocm(gs),
                Storage::Rocm(bs),
                Storage::Rocm(sts),
            ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &mut *sts)
            else {
                return Ok(None);
            };
            let (out, trail) = dev.gdn_scan_trail_dsl(
                dtype,
                (qs, ql.start_offset()),
                (ks, kl.start_offset()),
                (vs, vl.start_offset()),
                (gs, gl.start_offset()),
                (bs, bl.start_offset()),
                (sts, stl.start_offset()),
                bh_total,
                seq_len,
                k_dim,
                v_dim,
            )?;
            Ok(Some((
                Tensor::from_storage(Storage::Rocm(out), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(Storage::Rocm(trail), trail_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let qc = ensure_contiguous_view(q)?;
            let kc = ensure_contiguous_view(k)?;
            let vc = ensure_contiguous_view(v)?;
            let gc = ensure_contiguous_view(&g32)?;
            let bc = ensure_contiguous_view(&beta32)?;
            if !state.is_contiguous() {
                *state = state.contiguous()?;
            }
            let eb = dtype.size_in_bytes();
            let out_elems = bh_total * seq_len * v_dim;
            let trail_elems = seq_len * bh_total * k_dim * v_dim;
            let out_buf = dev.new_buffer(out_elems, dtype, "gdn_scan_trail_dsl_out")?;
            let trail_buf = dev.new_buffer(trail_elems, DType::F32, "gdn_scan_trail_dsl_trail")?;
            {
                let (qs, ql) = qc.storage_and_layout();
                let (ks, kl) = kc.storage_and_layout();
                let (vs, vl) = vc.storage_and_layout();
                let (gs, gl) = gc.storage_and_layout();
                let (bs, bl) = bc.storage_and_layout();
                let (mut sts, stl) = state.storage_mut_and_layout();
                let (
                    Storage::Metal(qs),
                    Storage::Metal(ks),
                    Storage::Metal(vs),
                    Storage::Metal(gs),
                    Storage::Metal(bs),
                    Storage::Metal(sts),
                ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &mut *sts)
                else {
                    return Ok(None);
                };
                dev.gdn_scan_trail_dsl(
                    dtype,
                    (qs.buffer(), ql.start_offset() * eb),
                    (ks.buffer(), kl.start_offset() * eb),
                    (vs.buffer(), vl.start_offset() * eb),
                    (gs.buffer(), gl.start_offset() * 4),
                    (bs.buffer(), bl.start_offset() * 4),
                    (sts.buffer(), stl.start_offset() * 4),
                    (&out_buf, 0),
                    (&trail_buf, 0),
                    bh_total,
                    seq_len,
                    k_dim,
                    v_dim,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), out_elems, dtype);
            let trail_s = crate::MetalStorage::new(trail_buf, dev.clone(), trail_elems, DType::F32);
            Ok(Some((
                Tensor::from_storage(Storage::Metal(out_s), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(
                    Storage::Metal(trail_s),
                    trail_shape,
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
            let qc = ensure_contiguous_offset_zero(q)?;
            let kc = ensure_contiguous_offset_zero(k)?;
            let vc = ensure_contiguous_offset_zero(v)?;
            let gc = ensure_contiguous_offset_zero(&g32)?;
            let bc = ensure_contiguous_offset_zero(&beta32)?;
            if !state.is_contiguous() || state.layout().start_offset() != 0 {
                *state = state.force_contiguous()?;
            }
            let (qs, _) = qc.storage_and_layout();
            let (ks, _) = kc.storage_and_layout();
            let (vs, _) = vc.storage_and_layout();
            let (gs, _) = gc.storage_and_layout();
            let (bs, _) = bc.storage_and_layout();
            let (sts, _) = state.storage_and_layout();
            let (
                Storage::Vulkan(qs),
                Storage::Vulkan(ks),
                Storage::Vulkan(vs),
                Storage::Vulkan(gs),
                Storage::Vulkan(bs),
                Storage::Vulkan(sts),
            ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &*sts)
            else {
                return Ok(None);
            };
            let (out, trail) =
                dev.gdn_scan_trail_dsl(qs, ks, vs, gs, bs, sts, bh_total, seq_len, k_dim, v_dim)?;
            Ok(Some((
                Tensor::from_storage(Storage::Vulkan(out), out_shape, BackpropOp::none(), false),
                Tensor::from_storage(
                    Storage::Vulkan(trail),
                    trail_shape,
                    BackpropOp::none(),
                    false,
                ),
            )))
        }
        _ => Ok(None),
    }
}

/// Exact deterministic on-GPU QSA top-k group selection + ascending token expansion + open-tail
/// append for arbitrary `blocks` (including `blocks = 512` for Zen7/Qwen4 `top_k = 2048, ratio = 4`).
///
/// - `scores`: `[rows, stride_groups]` (`F32`)
/// - `row_meta`: `[rows * 3]` (`U32`): per row `[visible_groups, tail_start, tail_len]`
/// - Returns `[rows, out_width]` (`U32`) with unused slots filled with `u32::MAX`.
pub fn try_qsa_topk_expand(
    scores: &Tensor,
    row_meta: &Tensor,
    blocks: usize,
    ratio: usize,
    out_width: usize,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[scores, row_meta]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let (rows, stride_groups) = match scores.dims() {
        &[r, g] => (r, g),
        _ => return Ok(None),
    };
    if rows == 0
        || stride_groups == 0
        || blocks == 0
        || ratio == 0
        || out_width == 0
        || scores.dtype() != DType::F32
        || row_meta.dtype() != DType::U32
        || row_meta.elem_count() != rows * 3
    {
        return Ok(None);
    }
    let out_shape = (rows, out_width);
    match scores.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let sc = ensure_contiguous_view(scores)?;
            let mc = ensure_contiguous_view(row_meta)?;
            let (ss, sl) = sc.storage_and_layout();
            let (ms, ml) = mc.storage_and_layout();
            let (Storage::Cuda(ss), Storage::Cuda(ms)) = (&*ss, &*ms) else {
                return Ok(None);
            };
            let out = dev.qsa_topk_expand_dsl(
                (ss, sl.start_offset()),
                (ms, ml.start_offset()),
                rows,
                stride_groups,
                blocks,
                ratio,
                out_width,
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
            let sc = ensure_contiguous_view(scores)?;
            let mc = ensure_contiguous_view(row_meta)?;
            let (ss, sl) = sc.storage_and_layout();
            let (ms, ml) = mc.storage_and_layout();
            let (Storage::Rocm(ss), Storage::Rocm(ms)) = (&*ss, &*ms) else {
                return Ok(None);
            };
            let out = dev.qsa_topk_expand_dsl(
                (ss, sl.start_offset()),
                (ms, ml.start_offset()),
                rows,
                stride_groups,
                blocks,
                ratio,
                out_width,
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
            let sc = ensure_contiguous_view(scores)?;
            let mc = ensure_contiguous_view(row_meta)?;
            let out_buf = dev.new_buffer(rows * out_width, DType::U32, "qsa_topk_expand_out")?;
            {
                let (ss, sl) = sc.storage_and_layout();
                let (ms, ml) = mc.storage_and_layout();
                let (Storage::Metal(ss), Storage::Metal(ms)) = (&*ss, &*ms) else {
                    return Ok(None);
                };
                dev.qsa_topk_expand_dsl(
                    (ss.buffer(), sl.start_offset() * 4),
                    (ms.buffer(), ml.start_offset() * 4),
                    (&out_buf, 0),
                    rows,
                    stride_groups,
                    blocks,
                    ratio,
                    out_width,
                )?;
            }
            let out_s =
                crate::MetalStorage::new(out_buf, dev.clone(), rows * out_width, DType::U32);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            let sc = ensure_contiguous_offset_zero(scores)?;
            let mc = ensure_contiguous_offset_zero(row_meta)?;
            let (ss, _) = sc.storage_and_layout();
            let (ms, _) = mc.storage_and_layout();
            let (Storage::Vulkan(ss), Storage::Vulkan(ms)) = (&*ss, &*ms) else {
                return Ok(None);
            };
            let out =
                dev.qsa_topk_expand_dsl(ss, ms, rows, stride_groups, blocks, ratio, out_width)?;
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

/// Coalesced single-launch gather from a paged KV cache (`Key`, `Value`, or `Hnd` layout)
/// indexed directly by GPU `block_table` and GPU `tokens` (`[n_tokens]` u32) into contiguous
/// `[heads, n_tokens, dim]`. Supports `F32`/`F16`/`BF16` and fused `F8E4M3` dequant+scale.
///
/// - `layout_kind`: `0 = Key [B,H,D/x,S,x]`, `1 = Value [B,H,D,S]`, `2 = Hnd [B,H,S,D]`
#[allow(clippy::too_many_arguments)]
pub fn try_qsa_gather_paged_kv(
    cache: &Tensor,
    block_table: &Tensor,
    tokens: &Tensor,
    layout_kind: u32,
    heads: usize,
    dim: usize,
    block_size: usize,
    x_vec: usize,
    scale: Option<&Tensor>,
    target_dtype: Option<DType>,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[cache, block_table, tokens]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    if layout_kind > 2
        || heads == 0
        || dim == 0
        || block_size == 0
        || (layout_kind == 0 && (x_vec == 0 || !dim.is_multiple_of(x_vec)))
        || block_table.dtype() != DType::U32
        || tokens.dtype() != DType::U32
        || tokens.rank() != 1
    {
        return Ok(None);
    }
    let n_tokens = tokens.dim(0)?;
    if n_tokens == 0 {
        return Ok(None);
    }
    let cache_dtype = cache.dtype();
    let is_fp8 = cache_dtype == DType::F8E4M3;
    let is_fp8_packed_u32 =
        cache_dtype == DType::U32 && cache.device().is_vulkan() && target_dtype.is_some();
    let out_dtype = if is_fp8 || is_fp8_packed_u32 {
        target_dtype.unwrap_or(DType::BF16)
    } else {
        cache_dtype
    };
    if !matches!(out_dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    if is_fp8 && (!cache.is_contiguous() || cache.layout().start_offset() % 4 != 0) {
        return Ok(None);
    }
    let out_shape = (heads, n_tokens, dim);

    let scale_f32_opt = if is_fp8 || is_fp8_packed_u32 {
        let s = match scale {
            Some(sc) => {
                let sc = if sc.device().same_device(cache.device()) {
                    sc.clone()
                } else {
                    sc.to_device(cache.device())?
                };
                ensure_dtype(&sc, DType::F32)?.contiguous()?
            }
            None => Tensor::ones((1,), DType::F32, cache.device())?,
        };
        Some(s)
    } else {
        None
    };

    match cache.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let cc = ensure_contiguous_view(cache)?;
            let btc = ensure_contiguous_view(block_table)?;
            let tkc = ensure_contiguous_view(tokens)?;
            let (cs, cl) = cc.storage_and_layout();
            let (bts, btl) = btc.storage_and_layout();
            let (tks, tkl) = tkc.storage_and_layout();
            let (Storage::Cuda(cs), Storage::Cuda(bts), Storage::Cuda(tks)) = (&*cs, &*bts, &*tks)
            else {
                return Ok(None);
            };
            let out = if let Some(sc_t) = &scale_f32_opt {
                let (scs, scl) = sc_t.storage_and_layout();
                let Storage::Cuda(scs) = &*scs else {
                    return Ok(None);
                };
                dev.qsa_gather_paged_kv_fp8_dsl(
                    out_dtype,
                    (cs, cl.start_offset()),
                    (scs, scl.start_offset()),
                    (bts, btl.start_offset()),
                    (tks, tkl.start_offset()),
                    layout_kind,
                    heads,
                    dim,
                    block_size,
                    x_vec,
                    n_tokens,
                )?
            } else {
                dev.qsa_gather_paged_kv_dsl(
                    out_dtype,
                    (cs, cl.start_offset()),
                    (bts, btl.start_offset()),
                    (tks, tkl.start_offset()),
                    layout_kind,
                    heads,
                    dim,
                    block_size,
                    x_vec,
                    n_tokens,
                )?
            };
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let cc = ensure_contiguous_view(cache)?;
            let btc = ensure_contiguous_view(block_table)?;
            let tkc = ensure_contiguous_view(tokens)?;
            let (cs, cl) = cc.storage_and_layout();
            let (bts, btl) = btc.storage_and_layout();
            let (tks, tkl) = tkc.storage_and_layout();
            let (Storage::Rocm(cs), Storage::Rocm(bts), Storage::Rocm(tks)) = (&*cs, &*bts, &*tks)
            else {
                return Ok(None);
            };
            let out = if let Some(sc_t) = &scale_f32_opt {
                let (scs, scl) = sc_t.storage_and_layout();
                let Storage::Rocm(scs) = &*scs else {
                    return Ok(None);
                };
                dev.qsa_gather_paged_kv_fp8_dsl(
                    out_dtype,
                    (cs, cl.start_offset()),
                    (scs, scl.start_offset()),
                    (bts, btl.start_offset()),
                    (tks, tkl.start_offset()),
                    layout_kind,
                    heads,
                    dim,
                    block_size,
                    x_vec,
                    n_tokens,
                )?
            } else {
                dev.qsa_gather_paged_kv_dsl(
                    out_dtype,
                    (cs, cl.start_offset()),
                    (bts, btl.start_offset()),
                    (tks, tkl.start_offset()),
                    layout_kind,
                    heads,
                    dim,
                    block_size,
                    x_vec,
                    n_tokens,
                )?
            };
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let cc = ensure_contiguous_view(cache)?;
            let btc = ensure_contiguous_view(block_table)?;
            let tkc = ensure_contiguous_view(tokens)?;
            let out_elems = heads * n_tokens * dim;
            let out_buf = dev.new_buffer(out_elems, out_dtype, "qsa_gather_paged_kv_out")?;
            {
                let (cs, cl) = cc.storage_and_layout();
                let (bts, btl) = btc.storage_and_layout();
                let (tks, tkl) = tkc.storage_and_layout();
                let (Storage::Metal(cs), Storage::Metal(bts), Storage::Metal(tks)) =
                    (&*cs, &*bts, &*tks)
                else {
                    return Ok(None);
                };
                if let Some(sc_t) = &scale_f32_opt {
                    let (scs, scl) = sc_t.storage_and_layout();
                    let Storage::Metal(scs) = &*scs else {
                        return Ok(None);
                    };
                    dev.qsa_gather_paged_kv_fp8_dsl(
                        out_dtype,
                        (cs.buffer(), cl.start_offset()),
                        (scs.buffer(), scl.start_offset() * 4),
                        (bts.buffer(), btl.start_offset() * 4),
                        (tks.buffer(), tkl.start_offset() * 4),
                        (&out_buf, 0),
                        layout_kind,
                        heads,
                        dim,
                        block_size,
                        x_vec,
                        n_tokens,
                    )?;
                } else {
                    let eb = out_dtype.size_in_bytes();
                    dev.qsa_gather_paged_kv_dsl(
                        out_dtype,
                        (cs.buffer(), cl.start_offset() * eb),
                        (bts.buffer(), btl.start_offset() * 4),
                        (tks.buffer(), tkl.start_offset() * 4),
                        (&out_buf, 0),
                        layout_kind,
                        heads,
                        dim,
                        block_size,
                        x_vec,
                        n_tokens,
                    )?;
                }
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
            if is_fp8_packed_u32 {
                let Some(sc_t) = &scale_f32_opt else {
                    return Ok(None);
                };
                return crate::dflash2_qsa_dispatch::dispatch_vulkan_qsa_gather_fp8_u32(
                    dev,
                    cache,
                    sc_t,
                    block_table,
                    tokens,
                    layout_kind,
                    heads,
                    dim,
                    block_size,
                    x_vec,
                    n_tokens,
                    out_dtype,
                );
            }
            if is_fp8 || cache.dtype() != DType::F32 {
                return Ok(None);
            }
            let cc = ensure_contiguous_offset_zero(cache)?;
            let btc = ensure_contiguous_offset_zero(block_table)?;
            let tkc = ensure_contiguous_offset_zero(tokens)?;
            let (cs, _) = cc.storage_and_layout();
            let (bts, _) = btc.storage_and_layout();
            let (tks, _) = tkc.storage_and_layout();
            let (Storage::Vulkan(cs), Storage::Vulkan(bts), Storage::Vulkan(tks)) =
                (&*cs, &*bts, &*tks)
            else {
                return Ok(None);
            };
            let out = dev.qsa_gather_paged_kv_dsl(
                cs,
                bts,
                tks,
                layout_kind,
                heads,
                dim,
                block_size,
                x_vec,
                n_tokens,
            )?;
            let out_t =
                Tensor::from_storage(Storage::Vulkan(out), out_shape, BackpropOp::none(), false);
            let out_t = if out_dtype == DType::F32 {
                out_t
            } else {
                out_t.to_dtype(out_dtype)?
            };
            Ok(Some(out_t))
        }
        _ => Ok(None),
    }
}

/// Cross-backend zero-sync GPU DSL QSA sparse prefill attention over GPU-resident `top_groups`
/// (`[sparse_n, blocks]` u32, padded with `u32::MAX`) and either an Eager or Paged KV cache.
///
/// Runs across Vulkan (Intel Arc Pro B60/B70 Xe2, AMD Wave64, NVIDIA Wave32), CUDA, ROCm, and Metal.
///
/// - `q`: `[heads, sparse_n, head_dim]` (`F32`/`F16`/`BF16` on CUDA/ROCm/Metal; `F32` on Vulkan; `head_dim <= 256`)
/// - `k`, `v`: matching dtype as `q`, shaped per `kv_layout`:
///   - `0` (Eager): `[1, kv_heads, kv_stride, head_dim]` or `[kv_heads, kv_stride, head_dim]`
///   - `1` (Paged Standard): `k = [num_blocks, kv_heads, head_dim / x_vec, block_size, x_vec]`,
///     `v = [num_blocks, kv_heads, head_dim, block_size]`
///   - `2` (Paged Hnd): `k = v = [num_blocks, kv_heads, block_size, head_dim]`
/// - `top_groups`: `[sparse_n, blocks]` (`U32`, ascending valid group ids, padded with `u32::MAX`)
/// - `block_table`: `Some(&[num_logical_blocks] U32)` when `kv_layout != 0` (`None` for Eager)
/// - Returns `[heads, sparse_n, head_dim]` in `q`'s dtype, or `Ok(None)` if unsupported.
#[allow(clippy::too_many_arguments)]
pub fn try_qsa_sparse_prefill(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    top_groups: &Tensor,
    block_table: Option<&Tensor>,
    kv_heads: usize,
    kv_stride: usize,
    ratio: usize,
    pos_start: usize,
    kv_layout: u32,
    block_size: usize,
    x_vec: usize,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[q, k, v, top_groups]) {
        return Ok(None);
    }
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = q.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || k.dtype() != dtype
        || v.dtype() != dtype
        || top_groups.dtype() != DType::U32
    {
        return Ok(None);
    }
    let (heads, sparse_n, head_dim) = match q.dims() {
        &[h, s, d] => (h, s, d),
        _ => return Ok(None),
    };
    let (tg_rows, blocks) = match top_groups.dims() {
        &[r, b] => (r, b),
        _ => return Ok(None),
    };
    if sparse_n == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || head_dim == 0
        || head_dim > 256
        || tg_rows != sparse_n
        || blocks == 0
        || ratio == 0
        || ratio > 8
        || kv_layout > 2
        || (kv_layout == 0 && kv_stride == 0)
        || (kv_layout != 0 && block_size == 0)
        || (kv_layout == 1 && (x_vec == 0 || !head_dim.is_multiple_of(x_vec)))
    {
        return Ok(None);
    }
    let dummy_bt;
    let bt = match block_table {
        Some(t) => {
            if t.dtype() != DType::U32 {
                return Ok(None);
            }
            t
        }
        None => {
            if kv_layout != 0 {
                return Ok(None);
            }
            dummy_bt = Tensor::zeros((1,), DType::U32, q.device())?;
            &dummy_bt
        }
    };
    let out_shape = (heads, sparse_n, head_dim);
    let bs_arg = block_size.max(1);
    let xv_arg = x_vec.max(1);

    match q.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let qc = ensure_contiguous_view(q)?;
            let kc = ensure_contiguous_view(k)?;
            let vc = ensure_contiguous_view(v)?;
            let tgc = ensure_contiguous_view(top_groups)?;
            let btc = ensure_contiguous_view(bt)?;
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (tgs, tgl) = tgc.storage_and_layout();
            let (bts, btl) = btc.storage_and_layout();
            let (
                Storage::Cuda(qs),
                Storage::Cuda(ks),
                Storage::Cuda(vs),
                Storage::Cuda(tgs),
                Storage::Cuda(bts),
            ) = (&*qs, &*ks, &*vs, &*tgs, &*bts)
            else {
                return Ok(None);
            };
            let out = dev.qsa_sparse_prefill_dsl(
                dtype,
                (qs, ql.start_offset()),
                (ks, kl.start_offset()),
                (vs, vl.start_offset()),
                (tgs, tgl.start_offset()),
                (bts, btl.start_offset()),
                sparse_n,
                heads,
                kv_heads,
                head_dim,
                kv_stride,
                blocks,
                ratio,
                pos_start,
                kv_layout,
                bs_arg,
                xv_arg,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => crate::dflash2_qsa_dispatch::dispatch_rocm_qsa_sparse_prefill(
            dev, dtype, q, k, v, top_groups, bt, sparse_n, heads, kv_heads, head_dim, kv_stride,
            blocks, ratio, pos_start, kv_layout, bs_arg, xv_arg,
        ),
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let qc = ensure_contiguous_view(q)?;
            let kc = ensure_contiguous_view(k)?;
            let vc = ensure_contiguous_view(v)?;
            let tgc = ensure_contiguous_view(top_groups)?;
            let btc = ensure_contiguous_view(bt)?;
            let eb = dtype.size_in_bytes();
            let out_elems = heads * sparse_n * head_dim;
            let out_buf = dev.new_buffer(out_elems, dtype, "qsa_sparse_prefill_dsl_out")?;
            {
                let (qs, ql) = qc.storage_and_layout();
                let (ks, kl) = kc.storage_and_layout();
                let (vs, vl) = vc.storage_and_layout();
                let (tgs, tgl) = tgc.storage_and_layout();
                let (bts, btl) = btc.storage_and_layout();
                let (
                    Storage::Metal(qs),
                    Storage::Metal(ks),
                    Storage::Metal(vs),
                    Storage::Metal(tgs),
                    Storage::Metal(bts),
                ) = (&*qs, &*ks, &*vs, &*tgs, &*bts)
                else {
                    return Ok(None);
                };
                dev.qsa_sparse_prefill_dsl(
                    dtype,
                    (qs.buffer(), ql.start_offset() * eb),
                    (ks.buffer(), kl.start_offset() * eb),
                    (vs.buffer(), vl.start_offset() * eb),
                    (tgs.buffer(), tgl.start_offset() * 4),
                    (bts.buffer(), btl.start_offset() * 4),
                    (&out_buf, 0),
                    sparse_n,
                    heads,
                    kv_heads,
                    head_dim,
                    kv_stride,
                    blocks,
                    ratio,
                    pos_start,
                    kv_layout,
                    bs_arg,
                    xv_arg,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), out_elems, dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if !dev.vk_dsl_loadable("qsa_sparse_prefill_f32") {
                return Ok(None);
            }
            if dtype != DType::F32 {
                return Ok(None);
            }
            let qc = ensure_contiguous_offset_zero(q)?;
            let kc = ensure_contiguous_offset_zero(k)?;
            let vc = ensure_contiguous_offset_zero(v)?;
            let tgc = ensure_contiguous_offset_zero(top_groups)?;
            let btc = ensure_contiguous_offset_zero(bt)?;
            let (qs, _) = qc.storage_and_layout();
            let (ks, _) = kc.storage_and_layout();
            let (vs, _) = vc.storage_and_layout();
            let (tgs, _) = tgc.storage_and_layout();
            let (bts, _) = btc.storage_and_layout();
            let (
                Storage::Vulkan(qs),
                Storage::Vulkan(ks),
                Storage::Vulkan(vs),
                Storage::Vulkan(tgs),
                Storage::Vulkan(bts),
            ) = (&*qs, &*ks, &*vs, &*tgs, &*bts)
            else {
                return Ok(None);
            };
            let out = dev.qsa_sparse_prefill_dsl(
                qs, ks, vs, tgs, bts, sparse_n, heads, kv_heads, head_dim, kv_stride, blocks,
                ratio, pos_start, kv_layout, bs_arg, xv_arg,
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
