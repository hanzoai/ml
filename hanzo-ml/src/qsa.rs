//! Differentiable Sparse Top-K Attention (`qsa_sparse_attn`, `qsa_indexed_sparse_attn`)
//! with exact analytical reverse-mode gradients (`qsa_bwd`, `qsa_indexed_bwd`).
//!
//! Computes exact scaled dot-product softmax attention over per-query selected key/value
//! slots with optional validity masks (including `u32::MAX`-padded sparse index tables and
//! grouped-query attention `H % H_kv == 0`), and provides exact analytical backward
//! differentiation wired into `hanzo-ml`'s autograd graph.

use std::sync::Arc;

use crate::op::BackpropOp;
use crate::{DType, Device, Result, Shape, Tensor};

/// Exact analytical reverse-mode gradients for [`qsa_sparse_attn`].
#[derive(Clone, Debug)]
pub struct QsaSparseAttnGrads {
    /// Gradient w.r.t. queries `q`: `[B, H, Sq, D]` (in `q.dtype()`).
    pub dq: Tensor,
    /// Gradient w.r.t. selected keys `k_sel`: `[B, H_kv, Sq, K, D]` (in `k_sel.dtype()`).
    pub dk_sel: Tensor,
    /// Gradient w.r.t. selected values `v_sel`: `[B, H_kv, Sq, K, Dv]` (in `v_sel.dtype()`).
    pub dv_sel: Tensor,
}

/// Exact analytical reverse-mode gradients for [`qsa_indexed_sparse_attn`].
#[derive(Clone, Debug)]
pub struct QsaIndexedAttnGrads {
    /// Gradient w.r.t. queries `q`: `[B, H, Sq, D]` (in `q.dtype()`).
    pub dq: Tensor,
    /// Gradient w.r.t. full keys `k`: `[B, H_kv, Skv, D]` (in `k.dtype()`).
    pub dk: Tensor,
    /// Gradient w.r.t. full values `v`: `[B, H_kv, Skv, Dv]` (in `v.dtype()`).
    pub dv: Tensor,
}

/// Backend-independent execution contract for differentiable sparse top-k attention.
pub trait QsaAttnBackend: Send + Sync {
    /// Forward sparse attention over pre-selected KV slots returning `(out, lse)`.
    ///
    /// - `q`: `[B, H, Sq, D]`
    /// - `k_sel`: `[B, H_kv, Sq, K, D]` (`H % H_kv == 0`)
    /// - `v_sel`: `[B, H_kv, Sq, K, Dv]`
    /// - `mask`: optional validity mask (`[B, Sq, K]`, `[B, 1, Sq, K]`, or `[B, H, Sq, K]`;
    ///   nonzero = attend, zero = masked out)
    /// - `scale`: attention logit scale (typically `1.0 / sqrt(D)`)
    /// - `save_lse`: when `false`, `lse` may be an empty placeholder
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        q: &Tensor,
        k_sel: &Tensor,
        v_sel: &Tensor,
        mask: Option<&Tensor>,
        scale: f64,
        save_lse: bool,
    ) -> Result<(Tensor, Tensor)>;

    /// Exact analytical reverse-mode adjoint given `d_out` (`[B, H, Sq, Dv]`), forward `out`,
    /// and saved log-sum-exp `lse` (`[B, H, Sq]`).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<QsaSparseAttnGrads>;
}

/// CPU reference implementation of [`QsaAttnBackend`].
///
/// Executes numerically stable `f64`-accumulated masked softmax forward and exact analytical
/// backward with FlashAttention-style `D_i = <dO_i, O_i>` reduction. Handles fully-masked rows
/// with exact zero outputs and zero gradients (never producing NaN or Inf).
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuQsaAttnBackend;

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

fn validate_sparse_shapes(
    q: &Tensor,
    k_sel: &Tensor,
    v_sel: &Tensor,
) -> Result<(usize, usize, usize, usize, usize, usize, usize)> {
    let (b, h, sq, d) = q.dims4()?;
    let (kb, h_kv, ksq, k_slots, kd) = k_sel.dims5()?;
    let (vb, vh_kv, vsq, vk_slots, dv) = v_sel.dims5()?;
    if (kb, ksq, kd) != (b, sq, d) {
        crate::bail!(
            "qsa_sparse_attn: k_sel shape {:?} incompatible with q shape {:?}",
            k_sel.dims(),
            q.dims()
        );
    }
    if (vb, vh_kv, vsq, vk_slots) != (b, h_kv, sq, k_slots) {
        crate::bail!(
            "qsa_sparse_attn: v_sel shape {:?} incompatible with k_sel shape {:?}",
            v_sel.dims(),
            k_sel.dims()
        );
    }
    if h == 0 || h_kv == 0 || !h.is_multiple_of(h_kv) {
        crate::bail!("qsa_sparse_attn: heads H={h} must be a positive multiple of H_kv={h_kv}");
    }
    if d == 0 || dv == 0 {
        crate::bail!("qsa_sparse_attn: head dims D={d}, Dv={dv} must be non-zero");
    }
    Ok((b, h, h_kv, sq, k_slots, d, dv))
}

/// Flatten an optional mask into a boolean vector of length `B * H * Sq * K`.
fn expand_mask_bool(
    mask: Option<&Tensor>,
    b: usize,
    h: usize,
    sq: usize,
    k_slots: usize,
) -> Result<Option<Vec<bool>>> {
    let Some(m) = mask else {
        return Ok(None);
    };
    let m_cpu = m.detach().to_device(&Device::Cpu)?;
    let raw_bool: Vec<bool> = match m_cpu.dtype() {
        DType::U8 => m_cpu
            .flatten_all()?
            .to_vec1::<u8>()?
            .into_iter()
            .map(|x| x != 0)
            .collect(),
        DType::U32 => m_cpu
            .flatten_all()?
            .to_vec1::<u32>()?
            .into_iter()
            .map(|x| x != 0)
            .collect(),
        DType::F32 | DType::F64 | DType::F16 | DType::BF16 => m_cpu
            .to_dtype(DType::F64)?
            .flatten_all()?
            .to_vec1::<f64>()?
            .into_iter()
            .map(|x| x != 0.0)
            .collect(),
        dt => crate::bail!("qsa_sparse_attn: unsupported mask dtype {dt:?}"),
    };

    let dims = m.dims();
    let expanded = if dims == [b, h, sq, k_slots] {
        raw_bool
    } else if dims == [b, 1, sq, k_slots] || dims == [b, sq, k_slots] {
        let mut out = vec![false; b * h * sq * k_slots];
        let sk = sq * k_slots;
        for bi in 0..b {
            let src = &raw_bool[bi * sk..(bi + 1) * sk];
            for hi in 0..h {
                let dst_off = (bi * h + hi) * sk;
                out[dst_off..dst_off + sk].copy_from_slice(src);
            }
        }
        out
    } else {
        crate::bail!(
            "qsa_sparse_attn: mask shape {:?} must be [B, Sq, K], [B, 1, Sq, K], or [B, H, Sq, K] (B={b}, H={h}, Sq={sq}, K={k_slots})",
            dims
        );
    };
    Ok(Some(expanded))
}

#[allow(clippy::too_many_arguments)]
fn qsa_fwd_f64(
    q: &[f64],
    k_sel: &[f64],
    v_sel: &[f64],
    mask: Option<&[bool]>,
    b: usize,
    h: usize,
    h_kv: usize,
    sq: usize,
    k_slots: usize,
    d: usize,
    dv: usize,
    scale: f64,
    save_lse: bool,
) -> (Vec<f64>, Vec<f64>) {
    let fold = h / h_kv;
    let mut out = vec![0.0f64; b * h * sq * dv];
    let mut lse = if save_lse {
        vec![f64::NEG_INFINITY; b * h * sq]
    } else {
        Vec::new()
    };
    let mut scores = vec![0.0f64; k_slots];
    let mut probs = vec![0.0f64; k_slots];

    for bi in 0..b {
        for hi in 0..h {
            let kvh = hi / fold;
            for qi in 0..sq {
                let row_idx = (bi * h + hi) * sq + qi;
                let q_off = row_idx * d;
                let kv_row = (bi * h_kv + kvh) * sq + qi;
                let k_row_off = kv_row * k_slots * d;
                let v_row_off = kv_row * k_slots * dv;
                let m_off = row_idx * k_slots;
                let out_off = row_idx * dv;

                let mut max_s = f64::NEG_INFINITY;
                let mut any_valid = false;
                for j in 0..k_slots {
                    let valid = mask.is_none_or(|m| m[m_off + j]);
                    if !valid {
                        scores[j] = f64::NEG_INFINITY;
                        continue;
                    }
                    any_valid = true;
                    let k_off = k_row_off + j * d;
                    let mut dot = 0.0f64;
                    for di in 0..d {
                        dot += q[q_off + di] * k_sel[k_off + di];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                if !any_valid {
                    if save_lse {
                        lse[row_idx] = f64::NEG_INFINITY;
                    }
                    continue;
                }

                let mut sum_exp = 0.0f64;
                for j in 0..k_slots {
                    let valid = mask.is_none_or(|m| m[m_off + j]);
                    if valid {
                        let e = (scores[j] - max_s).exp();
                        probs[j] = e;
                        sum_exp += e;
                    } else {
                        probs[j] = 0.0;
                    }
                }
                let inv_sum = 1.0 / sum_exp;
                if save_lse {
                    lse[row_idx] = max_s + sum_exp.ln();
                }

                for j in 0..k_slots {
                    let p = probs[j] * inv_sum;
                    if p == 0.0 {
                        continue;
                    }
                    let v_off = v_row_off + j * dv;
                    for vi in 0..dv {
                        out[out_off + vi] += p * v_sel[v_off + vi];
                    }
                }
            }
        }
    }

    (out, lse)
}

#[allow(clippy::too_many_arguments)]
fn qsa_bwd_f64(
    q: &[f64],
    k_sel: &[f64],
    v_sel: &[f64],
    mask: Option<&[bool]>,
    out: &[f64],
    lse: &[f64],
    d_out: &[f64],
    b: usize,
    h: usize,
    h_kv: usize,
    sq: usize,
    k_slots: usize,
    d: usize,
    dv: usize,
    scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let fold = h / h_kv;
    let mut dq = vec![0.0f64; b * h * sq * d];
    let mut dk_sel = vec![0.0f64; b * h_kv * sq * k_slots * d];
    let mut dv_sel = vec![0.0f64; b * h_kv * sq * k_slots * dv];

    for bi in 0..b {
        for hi in 0..h {
            let kvh = hi / fold;
            for qi in 0..sq {
                let row_idx = (bi * h + hi) * sq + qi;
                let row_lse = lse[row_idx];
                if !row_lse.is_finite() {
                    // Fully masked row: zero probabilities and zero gradients.
                    continue;
                }
                let q_off = row_idx * d;
                let out_off = row_idx * dv;
                let kv_row = (bi * h_kv + kvh) * sq + qi;
                let k_row_off = kv_row * k_slots * d;
                let v_row_off = kv_row * k_slots * dv;
                let m_off = row_idx * k_slots;

                // D_i = <dO_i, O_i>
                let mut d_dot_o = 0.0f64;
                for vi in 0..dv {
                    d_dot_o += d_out[out_off + vi] * out[out_off + vi];
                }

                for j in 0..k_slots {
                    let valid = mask.is_none_or(|m| m[m_off + j]);
                    if !valid {
                        continue;
                    }
                    let k_off = k_row_off + j * d;
                    let v_off = v_row_off + j * dv;

                    let mut dot = 0.0f64;
                    for di in 0..d {
                        dot += q[q_off + di] * k_sel[k_off + di];
                    }
                    let p = (dot * scale - row_lse).exp();

                    let mut dp = 0.0f64;
                    for vi in 0..dv {
                        let dy = d_out[out_off + vi];
                        dp += dy * v_sel[v_off + vi];
                        dv_sel[v_off + vi] += p * dy;
                    }

                    let ds = p * (dp - d_dot_o) * scale;
                    for di in 0..d {
                        dq[q_off + di] += ds * k_sel[k_off + di];
                        dk_sel[k_off + di] += ds * q[q_off + di];
                    }
                }
            }
        }
    }

    (dq, dk_sel, dv_sel)
}

impl QsaAttnBackend for CpuQsaAttnBackend {
    fn forward(
        &self,
        q: &Tensor,
        k_sel: &Tensor,
        v_sel: &Tensor,
        mask: Option<&Tensor>,
        scale: f64,
        save_lse: bool,
    ) -> Result<(Tensor, Tensor)> {
        let (b, h, h_kv, sq, k_slots, d, dv) = validate_sparse_shapes(q, k_sel, v_sel)?;
        let dev = q.device();
        let out_dtype = q.dtype();

        let qv = to_host_f64(q)?;
        let kv = to_host_f64(k_sel)?;
        let vv = to_host_f64(v_sel)?;
        let mask_b = expand_mask_bool(mask, b, h, sq, k_slots)?;

        let (out_v, lse_v) = qsa_fwd_f64(
            &qv,
            &kv,
            &vv,
            mask_b.as_deref(),
            b,
            h,
            h_kv,
            sq,
            k_slots,
            d,
            dv,
            scale,
            save_lse,
        );
        let out = from_host_f64(out_v, (b, h, sq, dv), out_dtype, dev)?;
        let lse = if save_lse {
            Tensor::from_vec(lse_v, (b, h, sq), &Device::Cpu)?
        } else {
            Tensor::zeros((0,), DType::F64, &Device::Cpu)?
        };
        Ok((out, lse))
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
        let (b, h, h_kv, sq, k_slots, d, dv) = validate_sparse_shapes(q, k_sel, v_sel)?;
        if out.dims() != [b, h, sq, dv] {
            crate::bail!(
                "qsa_bwd: out shape {:?} does not match [B, H, Sq, Dv] = [{b}, {h}, {sq}, {dv}]",
                out.dims()
            );
        }
        if lse.dims() != [b, h, sq] {
            crate::bail!(
                "qsa_bwd: lse shape {:?} does not match [B, H, Sq] = [{b}, {h}, {sq}]",
                lse.dims()
            );
        }
        if d_out.dims() != [b, h, sq, dv] {
            crate::bail!(
                "qsa_bwd: d_out shape {:?} does not match [B, H, Sq, Dv] = [{b}, {h}, {sq}, {dv}]",
                d_out.dims()
            );
        }

        let qv = to_host_f64(q)?;
        let kv = to_host_f64(k_sel)?;
        let vv = to_host_f64(v_sel)?;
        let ov = to_host_f64(out)?;
        let lsev = to_host_f64(lse)?;
        let dov = to_host_f64(d_out)?;
        let mask_b = expand_mask_bool(mask, b, h, sq, k_slots)?;

        let (dq_v, dk_v, dv_v) = qsa_bwd_f64(
            &qv,
            &kv,
            &vv,
            mask_b.as_deref(),
            &ov,
            &lsev,
            &dov,
            b,
            h,
            h_kv,
            sq,
            k_slots,
            d,
            dv,
            scale,
        );

        Ok(QsaSparseAttnGrads {
            dq: from_host_f64(dq_v, (b, h, sq, d), q.dtype(), q.device())?,
            dk_sel: from_host_f64(dk_v, (b, h_kv, sq, k_slots, d), k_sel.dtype(), k_sel.device())?,
            dv_sel: from_host_f64(
                dv_v,
                (b, h_kv, sq, k_slots, dv),
                v_sel.dtype(),
                v_sel.device(),
            )?,
        })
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

/// Differentiable masked sparse top-k attention with a pluggable [`QsaAttnBackend`].
///
/// - `q`: `[B, H, Sq, D]`
/// - `k_sel`: `[B, H_kv, Sq, K, D]` (`H % H_kv == 0`)
/// - `v_sel`: `[B, H_kv, Sq, K, Dv]`
/// - `mask`: optional validity mask (`[B, Sq, K]`, `[B, 1, Sq, K]`, or `[B, H, Sq, K]`)
/// - `scale`: logit scale factor (typically `1.0 / sqrt(D)`)
///
/// Returns `[B, H, Sq, Dv]` wired into `hanzo-ml`'s autograd graph when any of `q`, `k_sel`,
/// or `v_sel` tracks gradients.
pub fn qsa_sparse_attn_with_backend(
    backend: Arc<dyn QsaAttnBackend>,
    q: &Tensor,
    k_sel: &Tensor,
    v_sel: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    let track_grad = [q, k_sel, v_sel].iter().any(|t| t.track_op());
    let (out_raw, lse) = backend.forward(q, k_sel, v_sel, mask, scale, track_grad)?;
    if !track_grad {
        return Ok(out_raw);
    }
    let out_saved = out_raw.detach();
    let lse_saved = lse.detach();
    let mask_saved = mask.map(|m| m.detach());
    let op = BackpropOp::new(&[q, k_sel, v_sel], |args| {
        crate::op::Op::QsaSparseAttn {
            q: args[0].clone(),
            k_sel: args[1].clone(),
            v_sel: args[2].clone(),
            mask: mask_saved.clone(),
            out: out_saved.clone(),
            lse: lse_saved.clone(),
            scale,
            backend: backend.clone(),
        }
    });
    attach_op(out_raw, op)
}

/// Differentiable masked sparse top-k attention using [`CpuQsaAttnBackend`].
pub fn qsa_sparse_attn(
    q: &Tensor,
    k_sel: &Tensor,
    v_sel: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    let backend: Arc<dyn QsaAttnBackend> = Arc::new(CpuQsaAttnBackend);
    qsa_sparse_attn_with_backend(backend, q, k_sel, v_sel, mask, scale)
}

/// Forward pass returning `(out, lse)` for standalone callers invoking [`qsa_bwd`].
pub fn qsa_sparse_attn_fwd_with_lse(
    q: &Tensor,
    k_sel: &Tensor,
    v_sel: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<(Tensor, Tensor)> {
    CpuQsaAttnBackend.forward(q, k_sel, v_sel, mask, scale, true)
}

/// Standalone exact analytical reverse-mode backward for masked sparse top-k attention.
///
/// Computes exact `(dQ, dK_sel, dV_sel)` given upstream `d_out` (`[B, H, Sq, Dv]`), forward
/// `out`, and saved log-sum-exp `lse` (`[B, H, Sq]`).
#[allow(clippy::too_many_arguments)]
pub fn qsa_bwd(
    q: &Tensor,
    k_sel: &Tensor,
    v_sel: &Tensor,
    mask: Option<&Tensor>,
    out: &Tensor,
    lse: &Tensor,
    d_out: &Tensor,
    scale: f64,
) -> Result<QsaSparseAttnGrads> {
    CpuQsaAttnBackend.backward(q, k_sel, v_sel, mask, out, lse, d_out, scale)
}

// ==================== Indexed Full-KV Sparse Top-K Attention (Gather + Scatter-Add Backward) ====================

struct IndexedShapes {
    b: usize,
    h: usize,
    h_kv: usize,
    sq: usize,
    skv: usize,
    k_slots: usize,
    d: usize,
    dv: usize,
}

fn validate_indexed_shapes(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    indices: &Tensor,
) -> Result<IndexedShapes> {
    let (b, h, sq, d) = q.dims4()?;
    let (kb, h_kv, skv, kd) = k.dims4()?;
    let (vb, vh_kv, vskv, dv) = v.dims4()?;
    let (ib, isq, k_slots) = indices.dims3()?;
    if (kb, kd) != (b, d) {
        crate::bail!(
            "qsa_indexed_sparse_attn: k shape {:?} incompatible with q shape {:?}",
            k.dims(),
            q.dims()
        );
    }
    if (vb, vh_kv, vskv) != (b, h_kv, skv) {
        crate::bail!(
            "qsa_indexed_sparse_attn: v shape {:?} incompatible with k shape {:?}",
            v.dims(),
            k.dims()
        );
    }
    if (ib, isq) != (b, sq) || indices.dtype() != DType::U32 {
        crate::bail!(
            "qsa_indexed_sparse_attn: indices must be U32 [B, Sq, K] = [{b}, {sq}, K], got {:?} {:?}",
            indices.dtype(),
            indices.dims()
        );
    }
    if h == 0 || h_kv == 0 || !h.is_multiple_of(h_kv) || d == 0 || dv == 0 {
        crate::bail!(
            "qsa_indexed_sparse_attn: invalid dims H={h}, H_kv={h_kv}, D={d}, Dv={dv}"
        );
    }
    Ok(IndexedShapes {
        b,
        h,
        h_kv,
        sq,
        skv,
        k_slots,
        d,
        dv,
    })
}

/// Differentiable indexed sparse top-k attention over a full KV cache with `u32::MAX` padding.
///
/// - `q`: `[B, H, Sq, D]`
/// - `k`: `[B, H_kv, Skv, D]` (`H % H_kv == 0`)
/// - `v`: `[B, H_kv, Skv, Dv]`
/// - `indices`: `[B, Sq, K]` (`U32`); entries `>= Skv` or equal to `u32::MAX` are masked out.
/// - `scale`: logit scale factor (typically `1.0 / sqrt(D)`)
///
/// Forward gathers selected KV slots and computes exact masked sparse softmax attention;
/// backward computes exact `(dQ, dK, dV)` by scatter-adding `dK_sel`/`dV_sel` across selected
/// KV positions (correctly accumulating duplicate indices and ignoring `u32::MAX` padding).
pub fn qsa_indexed_sparse_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    indices: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    let IndexedShapes {
        b,
        h,
        h_kv,
        sq,
        skv,
        k_slots,
        d,
        dv,
    } = validate_indexed_shapes(q, k, v, indices)?;
    let track_grad = [q, k, v].iter().any(|t| t.track_op());

    let qv = to_host_f64(q)?;
    let kv = to_host_f64(k)?;
    let vv = to_host_f64(v)?;
    let idx_u32 = indices
        .detach()
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<u32>()?;

    let mut k_sel_v = vec![0.0f64; b * h_kv * sq * k_slots * d];
    let mut v_sel_v = vec![0.0f64; b * h_kv * sq * k_slots * dv];
    let mut mask_b = vec![false; b * h * sq * k_slots];

    for bi in 0..b {
        for qi in 0..sq {
            let idx_base = (bi * sq + qi) * k_slots;
            for j in 0..k_slots {
                let tok = idx_u32[idx_base + j] as usize;
                let valid = idx_u32[idx_base + j] != u32::MAX && tok < skv;
                for hi in 0..h {
                    mask_b[((bi * h + hi) * sq + qi) * k_slots + j] = valid;
                }
                if !valid {
                    continue;
                }
                for kvh in 0..h_kv {
                    let src_k = ((bi * h_kv + kvh) * skv + tok) * d;
                    let dst_k = (((bi * h_kv + kvh) * sq + qi) * k_slots + j) * d;
                    k_sel_v[dst_k..dst_k + d].copy_from_slice(&kv[src_k..src_k + d]);

                    let src_v = ((bi * h_kv + kvh) * skv + tok) * dv;
                    let dst_v = (((bi * h_kv + kvh) * sq + qi) * k_slots + j) * dv;
                    v_sel_v[dst_v..dst_v + dv].copy_from_slice(&vv[src_v..src_v + dv]);
                }
            }
        }
    }

    let (out_v, lse_v) = qsa_fwd_f64(
        &qv,
        &k_sel_v,
        &v_sel_v,
        Some(&mask_b),
        b,
        h,
        h_kv,
        sq,
        k_slots,
        d,
        dv,
        scale,
        track_grad,
    );
    let out_raw = from_host_f64(out_v, (b, h, sq, dv), q.dtype(), q.device())?;
    if !track_grad {
        return Ok(out_raw);
    }

    let out_saved = out_raw.detach();
    let lse_saved = Tensor::from_vec(lse_v, (b, h, sq), &Device::Cpu)?;
    let idx_saved = indices.detach();
    let op = BackpropOp::new(&[q, k, v], |args| crate::op::Op::QsaIndexedSparseAttn {
        q: args[0].clone(),
        k: args[1].clone(),
        v: args[2].clone(),
        indices: idx_saved.clone(),
        out: out_saved.clone(),
        lse: lse_saved.clone(),
        scale,
    });
    attach_op(out_raw, op)
}

/// Standalone exact analytical reverse-mode backward for [`qsa_indexed_sparse_attn`].
#[allow(clippy::too_many_arguments)]
pub fn qsa_indexed_bwd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    indices: &Tensor,
    out: &Tensor,
    lse: &Tensor,
    d_out: &Tensor,
    scale: f64,
) -> Result<QsaIndexedAttnGrads> {
    let IndexedShapes {
        b,
        h,
        h_kv,
        sq,
        skv,
        k_slots,
        d,
        dv,
    } = validate_indexed_shapes(q, k, v, indices)?;
    let qv = to_host_f64(q)?;
    let kv = to_host_f64(k)?;
    let vv = to_host_f64(v)?;
    let ov = to_host_f64(out)?;
    let lsev = to_host_f64(lse)?;
    let dov = to_host_f64(d_out)?;
    let idx_u32 = indices
        .detach()
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<u32>()?;

    let mut k_sel_v = vec![0.0f64; b * h_kv * sq * k_slots * d];
    let mut v_sel_v = vec![0.0f64; b * h_kv * sq * k_slots * dv];
    let mut mask_b = vec![false; b * h * sq * k_slots];

    for bi in 0..b {
        for qi in 0..sq {
            let idx_base = (bi * sq + qi) * k_slots;
            for j in 0..k_slots {
                let tok = idx_u32[idx_base + j] as usize;
                let valid = idx_u32[idx_base + j] != u32::MAX && tok < skv;
                for hi in 0..h {
                    mask_b[((bi * h + hi) * sq + qi) * k_slots + j] = valid;
                }
                if !valid {
                    continue;
                }
                for kvh in 0..h_kv {
                    let src_k = ((bi * h_kv + kvh) * skv + tok) * d;
                    let dst_k = (((bi * h_kv + kvh) * sq + qi) * k_slots + j) * d;
                    k_sel_v[dst_k..dst_k + d].copy_from_slice(&kv[src_k..src_k + d]);

                    let src_v = ((bi * h_kv + kvh) * skv + tok) * dv;
                    let dst_v = (((bi * h_kv + kvh) * sq + qi) * k_slots + j) * dv;
                    v_sel_v[dst_v..dst_v + dv].copy_from_slice(&vv[src_v..src_v + dv]);
                }
            }
        }
    }

    let (dq_v, dk_sel_v, dv_sel_v) = qsa_bwd_f64(
        &qv,
        &k_sel_v,
        &v_sel_v,
        Some(&mask_b),
        &ov,
        &lsev,
        &dov,
        b,
        h,
        h_kv,
        sq,
        k_slots,
        d,
        dv,
        scale,
    );

    // Scatter-add selected gradients back into full KV cache gradients.
    let mut dk_v = vec![0.0f64; b * h_kv * skv * d];
    let mut dv_v = vec![0.0f64; b * h_kv * skv * dv];
    for bi in 0..b {
        for qi in 0..sq {
            let idx_base = (bi * sq + qi) * k_slots;
            for j in 0..k_slots {
                let raw = idx_u32[idx_base + j];
                let tok = raw as usize;
                if raw == u32::MAX || tok >= skv {
                    continue;
                }
                for kvh in 0..h_kv {
                    let src_k = (((bi * h_kv + kvh) * sq + qi) * k_slots + j) * d;
                    let dst_k = ((bi * h_kv + kvh) * skv + tok) * d;
                    for di in 0..d {
                        dk_v[dst_k + di] += dk_sel_v[src_k + di];
                    }

                    let src_v = (((bi * h_kv + kvh) * sq + qi) * k_slots + j) * dv;
                    let dst_v = ((bi * h_kv + kvh) * skv + tok) * dv;
                    for vi in 0..dv {
                        dv_v[dst_v + vi] += dv_sel_v[src_v + vi];
                    }
                }
            }
        }
    }

    Ok(QsaIndexedAttnGrads {
        dq: from_host_f64(dq_v, (b, h, sq, d), q.dtype(), q.device())?,
        dk: from_host_f64(dk_v, (b, h_kv, skv, d), k.dtype(), k.device())?,
        dv: from_host_f64(dv_v, (b, h_kv, skv, dv), v.dtype(), v.device())?,
    })
}
