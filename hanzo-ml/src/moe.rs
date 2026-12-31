//! Differentiable Sparse Mixture-of-Experts (MoE) Top-K Routing and Auxiliary Load-Balance Loss.
//!
//! Provides backend-independent tensor operations that execute natively on CPU and GPU backends
//! with exact autograd backpropagation:
//!
//! - [`moe_topk_route`]: selects top-`k` experts per token along the last dimension `[..., E]`
//!   and produces normalized top-`k` dispatch weights (`[..., k]`), expert indices (`[..., k]`,
//!   `U32`), and full softmax probabilities (`[..., E]`).
//! - [`moe_load_balance_loss`] / [`moe_load_balance_loss_from_probs`]: Switch/Mixtral auxiliary
//!   load-balancing loss `L_bal = E * sum_e (f_e * P_e)` with exact gradients through `P_e`.

use crate::{DType, Result, Tensor, D};

/// Normalization mode for top-`k` MoE routing dispatch weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeRoutingNorm {
    /// Apply numerically stable softmax directly over the `k` selected top-`k` logits.
    /// Dispatch weights sum to `1` per token and gradients flow strictly into selected experts.
    SoftmaxTopK,
    /// Apply numerically stable softmax over all `E` expert logits, gather the top-`k`
    /// probabilities, and renormalize them by their sum so dispatch weights sum to `1` per token.
    SoftmaxRenorm,
}

/// Output of [`moe_topk_route`].
#[derive(Clone, Debug)]
pub struct MoeRoutingOutput {
    /// Normalized top-`k` dispatch weights, shape `[..., k]`, same dtype and device as `logits`.
    pub weights: Tensor,
    /// Selected expert indices in `[0, E)`, shape `[..., k]`, dtype `U32`, same device as `logits`.
    pub indices: Tensor,
    /// Full softmax routing probabilities over all `E` experts, shape `[..., E]`, same dtype and
    /// device as `logits`. Can be passed directly to [`moe_load_balance_loss_from_probs`].
    pub probs: Tensor,
}

/// Numerically stable softmax along the last dimension using backend-independent tensor ops.
///
/// Detaches the row-wise maximum shift `c = stop_grad(max(xs))` because `softmax(x - c)` is
/// algebraically invariant to `c`, avoiding argmax tie-breaking noise in the backward graph.
fn softmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    let max = xs.max_keepdim(D::Minus1)?.detach();
    let shifted = xs.broadcast_sub(&max)?;
    let exp = shifted.exp()?;
    let sum_exp = exp.sum_keepdim(D::Minus1)?;
    exp.broadcast_div(&sum_exp)
}

fn validate_logits(op: &str, logits: &Tensor) -> Result<(usize, usize)> {
    if logits.rank() == 0 {
        crate::bail!("{op}: logits must have rank >= 1 (shape [..., E]), got scalar");
    }
    if !logits.dtype().is_float() {
        crate::bail!(
            "{op}: logits must have a floating-point dtype, got {:?}",
            logits.dtype()
        );
    }
    let num_experts = *logits.dims().last().expect("rank >= 1 checked above");
    if num_experts == 0 {
        crate::bail!("{op}: num_experts (last dim) must be non-zero");
    }
    let elem_count = logits.elem_count();
    if elem_count == 0 {
        crate::bail!(
            "{op}: logits must be non-empty, got shape {:?}",
            logits.dims()
        );
    }
    let num_tokens = elem_count / num_experts;
    Ok((num_tokens, num_experts))
}

/// Differentiable Sparse MoE Top-`k` Routing.
///
/// Given router `logits` of shape `[..., E]` (any rank `>= 1`, e.g. `[E]`, `[T, E]`, `[B, S, E]`)
/// and `1 <= k <= E`:
/// - Selects the `k` highest-scoring experts per token along the last dimension (`U32` indices).
/// - Computes normalized top-`k` dispatch weights summing to `1` per token according to `norm`.
/// - Returns full softmax routing probabilities `probs` (`[..., E]`) for downstream load balancing.
///
/// Both `weights` and `probs` participate directly in `hanzo-ml`'s autograd graph.
pub fn moe_topk_route(logits: &Tensor, k: usize, norm: MoeRoutingNorm) -> Result<MoeRoutingOutput> {
    let (_num_tokens, num_experts) = validate_logits("moe_topk_route", logits)?;
    if k == 0 || k > num_experts {
        crate::bail!("moe_topk_route: k={k} must satisfy 1 <= k <= E={num_experts}");
    }

    let logits_c = logits.contiguous()?;
    let sorted_idx = logits_c.detach().arg_sort_last_dim(false)?;
    let indices = sorted_idx.narrow(D::Minus1, 0, k)?.contiguous()?;

    let probs = softmax_last_dim(&logits_c)?;
    let weights = match norm {
        MoeRoutingNorm::SoftmaxTopK => {
            let topk_logits = logits_c.gather(&indices, D::Minus1)?;
            softmax_last_dim(&topk_logits)?
        }
        MoeRoutingNorm::SoftmaxRenorm => {
            let topk_probs = probs.gather(&indices, D::Minus1)?;
            let denom = topk_probs.sum_keepdim(D::Minus1)?;
            topk_probs.broadcast_div(&denom)?
        }
    };

    Ok(MoeRoutingOutput {
        weights,
        indices,
        probs,
    })
}

/// Differentiable Switch/Mixtral auxiliary load-balancing loss computed from precomputed routing
/// probabilities `probs: [..., E]` and selected expert indices `indices: [..., k]`.
///
/// Computes:
/// ```text
/// f_e   = (1 / (N * k)) * sum_{t, j} 1[indices_{t, j} == e]   (stop-gradient)
/// P_e   = (1 / N)       * sum_t      probs_{t, e}             (differentiable)
/// L_bal = E * sum_{e=0}^{E-1} (f_e * P_e)
/// ```
/// where `N` is the total number of tokens (`probs.elem_count() / E`).
///
/// For perfectly uniform routing (`f_e = P_e = 1/E`), `L_bal = 1.0` for any `1 <= k <= E`.
pub fn moe_load_balance_loss_from_probs(probs: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let (num_tokens, num_experts) = validate_logits("moe_load_balance_loss", probs)?;
    if !probs.device().same_device(indices.device()) {
        crate::bail!(
            "moe_load_balance_loss: device mismatch between probs ({:?}) and indices ({:?})",
            probs.device(),
            indices.device()
        );
    }
    if indices.rank() != probs.rank() {
        crate::bail!(
            "moe_load_balance_loss: indices rank {} does not match probs rank {}",
            indices.rank(),
            probs.rank()
        );
    }
    let rank = probs.rank();
    if indices.dims()[..rank - 1] != probs.dims()[..rank - 1] {
        crate::bail!(
            "moe_load_balance_loss: leading dims mismatch between probs {:?} and indices {:?}",
            probs.dims(),
            indices.dims()
        );
    }
    let k = *indices.dims().last().expect("rank >= 1 checked above");
    if k == 0 {
        crate::bail!("moe_load_balance_loss: k (last dim of indices) must be >= 1");
    }
    if !matches!(
        indices.dtype(),
        DType::U8 | DType::U32 | DType::I16 | DType::I32 | DType::I64
    ) {
        crate::bail!(
            "moe_load_balance_loss: indices must have an integer dtype, got {:?}",
            indices.dtype()
        );
    }

    let dtype = probs.dtype();
    let dev = probs.device();
    let total_assignments = num_tokens * k;

    // Discrete dispatch fraction f_e (stop-gradient, computed natively on-device via scatter_add).
    let flat_idx = indices
        .detach()
        .contiguous()?
        .reshape((total_assignments,))?;
    let counts = Tensor::zeros((num_experts,), dtype, dev)?;
    let ones = Tensor::ones((total_assignments,), dtype, dev)?;
    let counts = counts.scatter_add(&flat_idx, &ones, 0)?;
    let f = (counts / (total_assignments as f64))?;

    // Differentiable mean router probability P_e across all N tokens.
    let probs_2d = probs.contiguous()?.reshape((num_tokens, num_experts))?;
    let mean_probs = probs_2d.mean(0)?;

    // L_bal = E * sum_e (f_e * P_e)
    let weighted = f.mul(&mean_probs)?;
    let loss = (weighted.sum_all()? * (num_experts as f64))?;
    Ok(loss)
}

/// Differentiable Switch/Mixtral auxiliary load-balancing loss computed directly from router
/// `logits: [..., E]` and selected expert `indices: [..., k]`.
///
/// Equivalent to `moe_load_balance_loss_from_probs(&softmax(logits, -1), indices)`.
pub fn moe_load_balance_loss(logits: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let _ = validate_logits("moe_load_balance_loss", logits)?;
    let probs = softmax_last_dim(&logits.contiguous()?)?;
    moe_load_balance_loss_from_probs(&probs, indices)
}
