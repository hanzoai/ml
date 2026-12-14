//! Composable orthogonal building blocks for Zen-family models (Zen 1 through Zen 7).
//!
//! Every block is self-contained, batch-general (`batch >= 1`), differentiable under `hanzo-ml`
//! autograd (`autograd_live`-safe), and delegates to fused `hanzo_ml::zen` DSL operators when
//! running inference on GPU:
//!
//! 1. [`HyperStreamMixer`] / [`HyperConnectionBranch`] — Multi-stream Hyper-Connections.
//! 2. [`GatedDeltaNetBlock`] — Linear-attention Gated DeltaNet with causal Conv1d + recurrent state.
//! 3. [`GatedFullAttentionBlock`] — Doubled `[q | gate]` QK-Norm partial-RoPE GQA attention.
//! 4. [`SparseMoeWithSharedBlock`] — Top-k routed SwiGLU experts + sigmoid-gated shared expert.
//! 5. [`PleNgramMemoryBlock`] — Programmable PLE n-gram block with MVCC `SparseMemoryOverlay`.
//! 6. [`LoopRecurrenceMixer`] — Re-entrant loop-in-middle pass mixer with exact `passes=1` parity.
//! 7. [`Zen7ResidualBundle`] — Zero-materialization low-rank + sparse residual registry (`0.0` unmount).

use std::collections::HashMap;
use std::sync::Arc;

use hanzo_ml::zen::hyper;
use hanzo_ml::zen::memory::SparseMemoryOverlay;
use hanzo_ml::zen::residual::LowRankSparseResidual;
use hanzo_ml::{DType, Device, IndexOp, Module, Result, Tensor, D};
use hanzo_nn::{linear_no_bias, ops, Linear, VarBuilder};

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    (x.neg()?.exp()? + 1.0)?.recip()
}

fn silu(x: &Tensor) -> Result<Tensor> {
    let s = sigmoid(x)?;
    x * s
}

fn l2_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let x32 = x.to_dtype(DType::F32)?;
    let inv = (x32.sqr()?.sum_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    x32.broadcast_mul(&inv)?.to_dtype(x.dtype())
}

fn rms_norm_weight(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    let inv = (x32.sqr()?.mean_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    x32.broadcast_mul(&inv)?
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(dtype)
}

// ============================================================================
// 1. Zero-materialization residual targets & bundle
// ============================================================================

/// Target dense projection inside a Zen decoder layer for zero-materialization residuals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidualTarget {
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    LinearAttnOut,
    SharedExpertGate,
    SharedExpertUp,
    SharedExpertDown,
    MoeGate,
}

/// Composable collection of zero-materialization [`LowRankSparseResidual`] deltas keyed by
/// `(layer_idx, ResidualTarget)`. Mounting or unmounting never mutates base foundation weights.
#[derive(Clone, Debug, Default)]
pub struct Zen7ResidualBundle {
    modules: HashMap<(usize, ResidualTarget), LowRankSparseResidual>,
}

impl Zen7ResidualBundle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, layer: usize, target: ResidualTarget, delta: LowRankSparseResidual) {
        self.modules.insert((layer, target), delta);
    }

    pub fn get(&self, layer: usize, target: ResidualTarget) -> Option<&LowRankSparseResidual> {
        self.modules.get(&(layer, target))
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Apply a residual delta into `base_out` if `(layer, target)` is present in this bundle.
    pub fn apply_if_present(
        bundle: Option<&Self>,
        layer: usize,
        target: ResidualTarget,
        x: &Tensor,
        base_out: Tensor,
    ) -> Result<Tensor> {
        match bundle.and_then(|b| b.get(layer, target)) {
            Some(delta) => delta.apply_into(x, &base_out),
            None => Ok(base_out),
        }
    }
}

// ============================================================================
// 2. Multi-stream Hyper-Connections
// ============================================================================

/// Multi-stream Hyper-Connection mixer collapsing `[B, S, N, H]` -> `[B, S, H]`.
#[derive(Clone, Debug)]
pub struct HyperStreamMixer {
    norm_weight: Tensor, // [N, H]
    down: Linear,        // [rank, N*H]
    up: Linear,          // [N*H, rank]
    streams: usize,
    eps: f64,
}

impl HyperStreamMixer {
    pub fn new(
        streams: usize,
        hidden: usize,
        rank: usize,
        eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let norm_weight = vb.get((streams, hidden), "norm.weight")?;
        let down = linear_no_bias(streams * hidden, rank, vb.pp("down"))?;
        let up = linear_no_bias(rank, streams * hidden, vb.pp("up"))?;
        Ok(Self {
            norm_weight,
            down,
            up,
            streams,
            eps,
        })
    }

    pub fn norm(&self, x: &Tensor) -> Result<Tensor> {
        hyper::rms_norm(x, &self.norm_weight, self.eps)
    }

    pub fn mix_normed(&self, xn: &Tensor) -> Result<Tensor> {
        let (b, s, n, h) = xn.dims4()?;
        let flat = xn.reshape((b, s, n * h))?;
        let r = self.down.forward(&flat)?;
        let r_act = hyper::scaled_silu(&r, self.streams)?;
        let g = self.up.forward(&r_act)?.reshape((b, s, n, h))?;
        hyper::stream_mean(xn, &g)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let xn = self.norm(x)?;
        self.mix_normed(&xn)
    }
}

/// Hyper-Connection branch wrapping any residual sub-layer `f: [B, S, H] -> [B, S, H]`
/// over `N` residual streams `[B, S, N, H]`:
///
/// $$x'_{s} = x_s + 2 \sigma\left(\frac{(W_{\text{inj}} \operatorname{vec}(x_{\text{norm}}))_s}{N}\right) f(u)$$
#[derive(Clone, Debug)]
pub struct HyperConnectionBranch {
    mixer: HyperStreamMixer,
    inject: Linear, // [N, N*H]
}

impl HyperConnectionBranch {
    pub fn new(
        streams: usize,
        hidden: usize,
        rank: usize,
        eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let mixer = HyperStreamMixer::new(streams, hidden, rank, eps, vb.clone())?;
        let inject = linear_no_bias(streams * hidden, streams, vb.pp("inject"))?;
        Ok(Self { mixer, inject })
    }

    pub fn apply(&self, x: &Tensor, f: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
        let xn = self.mixer.norm(x)?;
        let (b, s, n, h) = xn.dims4()?;
        let flat = xn.reshape((b, s, n * h))?;
        let u = self.mixer.mix_normed(&xn)?;
        let inj = self.inject.forward(&flat)?;
        let y = f(&u)?;
        hyper::combine(x, &y, &inj)
    }
}

// ============================================================================
// 3. Partial NeoX RoPE helper
// ============================================================================

/// Precomputed partial NeoX Rotary Position Embedding (`rot_dim <= head_dim`).
#[derive(Clone, Debug)]
pub struct PartialRotaryEmbedding {
    cos: Tensor, // [max_seq, half_rot] F32
    sin: Tensor, // [max_seq, half_rot] F32
    half_rot: usize,
}

impl PartialRotaryEmbedding {
    pub fn new(rot_dim: usize, max_seq_len: usize, theta: f64, device: &Device) -> Result<Self> {
        let half_rot = rot_dim / 2;
        let inv_freq: Vec<f32> = (0..rot_dim)
            .step_by(2)
            .map(|i| 1.0f32 / (theta as f32).powf(i as f32 / rot_dim as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (1, half_rot), device)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            cos: freqs.cos()?,
            sin: freqs.sin()?,
            half_rot,
        })
    }

    /// Return `(cos, sin)` of shape `[batch, seq_len, half_rot]` for per-sequence start offsets.
    pub fn cos_sin_for_offsets(
        &self,
        offsets: &[usize],
        seq_len: usize,
    ) -> Result<(Tensor, Tensor)> {
        let mut cos_rows = Vec::with_capacity(offsets.len());
        let mut sin_rows = Vec::with_capacity(offsets.len());
        for &off in offsets {
            cos_rows.push(self.cos.narrow(0, off, seq_len)?);
            sin_rows.push(self.sin.narrow(0, off, seq_len)?);
        }
        Ok((Tensor::stack(&cos_rows, 0)?, Tensor::stack(&sin_rows, 0)?))
    }

    /// Apply per-head RMSNorm + partial NeoX RoPE on `x: [B, H, S, D]` with `cos/sin: [B, S, r/2]`.
    pub fn norm_and_rope(
        &self,
        x: &Tensor,
        weight: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        eps: f64,
    ) -> Result<Tensor> {
        if let Some(out) =
            hanzo_ml::zen::attention::try_qk_norm_partial_rope(x, weight, cos, sin, eps as f32)?
        {
            return Ok(out);
        }
        let dtype = x.dtype();
        let (_, _, _, d) = x.dims4()?;
        let xn = rms_norm_weight(x, weight, eps)?.to_dtype(DType::F32)?;
        let c = cos.to_dtype(DType::F32)?.unsqueeze(1)?;
        let s = sin.to_dtype(DType::F32)?.unsqueeze(1)?;
        let x1 = xn.narrow(D::Minus1, 0, self.half_rot)?;
        let x2 = xn.narrow(D::Minus1, self.half_rot, self.half_rot)?;
        let o1 = (x1.broadcast_mul(&c)? - x2.broadcast_mul(&s)?)?;
        let o2 = (x2.broadcast_mul(&c)? + x1.broadcast_mul(&s)?)?;
        let out = if 2 * self.half_rot < d {
            let pass = xn.narrow(D::Minus1, 2 * self.half_rot, d - 2 * self.half_rot)?;
            Tensor::cat(&[o1, o2, pass], D::Minus1)?
        } else {
            Tensor::cat(&[o1, o2], D::Minus1)?
        };
        out.to_dtype(dtype)
    }
}

// ============================================================================
// 4. Gated Full Attention Block (QK-Norm + Partial RoPE + GQA + Output Gate)
// ============================================================================

/// Per-layer KV cache for [`GatedFullAttentionBlock`].
#[derive(Clone, Debug, Default)]
pub struct AttentionKvCache {
    pub k: Option<Tensor>, // [B, H_kv, L, D]
    pub v: Option<Tensor>, // [B, H_kv, L, D]
}

impl AttentionKvCache {
    pub fn reset(&mut self) {
        self.k = None;
        self.v = None;
    }

    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (k_all, v_all) = match (&self.k, &self.v) {
            (Some(prev_k), Some(prev_v)) => {
                (Tensor::cat(&[prev_k, k], 2)?, Tensor::cat(&[prev_v, v], 2)?)
            }
            _ => (k.clone(), v.clone()),
        };
        self.k = Some(k_all.clone());
        self.v = Some(v_all.clone());
        Ok((k_all, v_all))
    }
}

/// Doubled `[q | gate]` QK-Norm partial-RoPE GQA full-attention block.
#[derive(Clone, Debug)]
pub struct GatedFullAttentionBlock {
    q_proj: Linear, // [2 * H_q * D, hidden]
    k_proj: Linear, // [H_kv * D, hidden]
    v_proj: Linear, // [H_kv * D, hidden]
    o_proj: Linear, // [hidden, H_q * D]
    q_norm: Tensor, // [D]
    k_norm: Tensor, // [D]
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f64,
    rotary: Arc<PartialRotaryEmbedding>,
}

impl GatedFullAttentionBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f64,
        rotary: Arc<PartialRotaryEmbedding>,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: linear_no_bias(hidden, 2 * num_heads * head_dim, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(hidden, num_kv_heads * head_dim, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(hidden, num_kv_heads * head_dim, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(num_heads * head_dim, hidden, vb.pp("o_proj"))?,
            q_norm: vb.get(head_dim, "q_norm.weight")?,
            k_norm: vb.get(head_dim, "k_norm.weight")?,
            num_heads,
            num_kv_heads,
            head_dim,
            eps,
            rotary,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
        cache: &mut AttentionKvCache,
        layer_idx: usize,
        residuals: Option<&Zen7ResidualBundle>,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let dtype = x.dtype();
        let q_gate = Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::AttnQ,
            x,
            self.q_proj.forward(x)?,
        )?;
        let k = Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::AttnK,
            x,
            self.k_proj.forward(x)?,
        )?;
        let v = Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::AttnV,
            x,
            self.v_proj.forward(x)?,
        )?;

        let q_gate = q_gate.reshape((b, s, self.num_heads, self.head_dim * 2))?;
        let q = q_gate
            .narrow(D::Minus1, 0, self.head_dim)?
            .transpose(1, 2)?
            .contiguous()?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        let k = k
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self
            .rotary
            .norm_and_rope(&q, &self.q_norm, &cos_sin.0, &cos_sin.1, self.eps)?;
        let k = self
            .rotary
            .norm_and_rope(&k, &self.k_norm, &cos_sin.0, &cos_sin.1, self.eps)?;

        let (k_all, v_all) = cache.append(&k, &v)?;
        let total_l = k_all.dim(2)?;
        let group = self.num_heads / self.num_kv_heads;
        let expand = |t: &Tensor| -> Result<Tensor> {
            if group == 1 {
                return t.to_dtype(DType::F32);
            }
            t.to_dtype(DType::F32)?
                .unsqueeze(2)?
                .broadcast_as((b, self.num_kv_heads, group, total_l, self.head_dim))?
                .reshape((b, self.num_heads, total_l, self.head_dim))
        };
        let (kf, vf) = (expand(&k_all)?, expand(&v_all)?);
        let qf = q.to_dtype(DType::F32)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = (qf.matmul(&kf.t()?.contiguous()?)? * scale)?;
        if s > 1 {
            let offset = total_l - s;
            let mask: Vec<f32> = (0..s)
                .flat_map(|i| {
                    (0..total_l).map(move |j| {
                        if j <= offset + i {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                })
                .collect();
            let mask_t = Tensor::from_vec(mask, (1, 1, s, total_l), x.device())?;
            scores = scores.broadcast_add(&mask_t)?;
        }
        let probs = ops::softmax_last_dim(&scores)?;
        let y = probs
            .matmul(&vf.contiguous()?)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?
            .to_dtype(dtype)?;

        let gated = if let Some(out) = hanzo_ml::zen::attention::try_mul_sigmoid(&y, &gate)? {
            out
        } else {
            let g = sigmoid(&gate.to_dtype(DType::F32)?)?;
            y.to_dtype(DType::F32)?.broadcast_mul(&g)?.to_dtype(dtype)?
        };
        Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::AttnO,
            &gated,
            self.o_proj.forward(&gated)?,
        )
    }
}

// ============================================================================
// 5. Gated DeltaNet (Linear-Attention) Block
// ============================================================================

/// Per-layer recurrent state for [`GatedDeltaNetBlock`].
#[derive(Clone, Debug, Default)]
pub struct GatedDeltaNetCache {
    pub conv_state: Option<Tensor>,      // [B, conv_dim, kernel]
    pub recurrent_state: Option<Tensor>, // [B, H_v, D_k, D_v] F32
    pub seqlen_offset: usize,
}

impl GatedDeltaNetCache {
    pub fn reset(&mut self) {
        self.conv_state = None;
        self.recurrent_state = None;
        self.seqlen_offset = 0;
    }
}

/// Linear-attention Gated DeltaNet block with causal depthwise Conv1d + SiLU, L2-normalized Q/K,
/// softplus decay gating, recurrent delta-rule update, and sigmoid-gated RMSNorm.
#[derive(Clone, Debug)]
pub struct GatedDeltaNetBlock {
    in_proj_qkv: Linear, // [2*key_dim + value_dim, hidden]
    in_proj_z: Linear,   // [value_dim, hidden]
    in_proj_b: Linear,   // [num_v_heads, hidden]
    in_proj_a: Linear,   // [num_v_heads, hidden]
    conv1d_w: Tensor,    // [conv_dim, kernel]
    dt_bias: Tensor,     // [num_v_heads]
    a_log: Tensor,       // [num_v_heads]
    norm_w: Tensor,      // [head_v_dim]
    out_proj: Linear,    // [hidden, value_dim]
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    conv_kernel: usize,
    eps: f64,
}

impl GatedDeltaNetBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_dim = 2 * key_dim + value_dim;
        Ok(Self {
            in_proj_qkv: linear_no_bias(hidden, conv_dim, vb.pp("in_proj_qkv"))?,
            in_proj_z: linear_no_bias(hidden, value_dim, vb.pp("in_proj_z"))?,
            in_proj_b: linear_no_bias(hidden, num_v_heads, vb.pp("in_proj_b"))?,
            in_proj_a: linear_no_bias(hidden, num_v_heads, vb.pp("in_proj_a"))?,
            conv1d_w: vb.get((conv_dim, conv_kernel), "conv1d.weight")?,
            dt_bias: vb.get(num_v_heads, "dt_bias")?,
            a_log: vb.get(num_v_heads, "A_log")?,
            norm_w: vb.get(head_v_dim, "norm.weight")?,
            out_proj: linear_no_bias(value_dim, hidden, vb.pp("out_proj"))?,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            eps,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        cache: &mut GatedDeltaNetCache,
        layer_idx: usize,
        residuals: Option<&Zen7ResidualBundle>,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let dtype = x.dtype();
        let dev = x.device();
        let key_dim = self.num_k_heads * self.head_k_dim;
        let value_dim = self.num_v_heads * self.head_v_dim;
        let conv_dim = 2 * key_dim + value_dim;

        let qkv_raw = self.in_proj_qkv.forward(x)?;
        let z = self
            .in_proj_z
            .forward(x)?
            .reshape((b, s, self.num_v_heads, self.head_v_dim))?;
        let beta_raw = self.in_proj_b.forward(x)?.to_dtype(DType::F32)?;
        let alpha_raw = self.in_proj_a.forward(x)?.to_dtype(DType::F32)?;

        // Causal depthwise Conv1d + SiLU over [B, S, conv_dim]
        let x_t = qkv_raw.transpose(1, 2)?.to_dtype(DType::F32)?; // [B, C, S]
        let kw = self.conv_kernel;
        let left = match &cache.conv_state {
            Some(prev) if cache.seqlen_offset > 0 => {
                prev.narrow(D::Minus1, 1, kw - 1)?.to_dtype(DType::F32)?
            }
            _ => Tensor::zeros((b, conv_dim, kw - 1), DType::F32, dev)?,
        };
        let hist = Tensor::cat(&[&left, &x_t], D::Minus1)?; // [B, C, kw - 1 + S]
        let total = hist.dim(D::Minus1)?;
        cache.conv_state = Some(hist.narrow(D::Minus1, total - kw, kw)?.to_dtype(dtype)?);
        let w = self.conv1d_w.to_dtype(DType::F32)?;
        let mut conv_acc = hist
            .narrow(D::Minus1, 0, s)?
            .broadcast_mul(&w.narrow(1, 0, 1)?.unsqueeze(0)?)?;
        for j in 1..kw {
            let tap = hist
                .narrow(D::Minus1, j, s)?
                .broadcast_mul(&w.narrow(1, j, 1)?.unsqueeze(0)?)?;
            conv_acc = (conv_acc + tap)?;
        }
        let mixed_qkv = silu(&conv_acc)?.transpose(1, 2)?; // [B, S, conv_dim] F32

        let q = mixed_qkv.narrow(D::Minus1, 0, key_dim)?.reshape((
            b,
            s,
            self.num_k_heads,
            self.head_k_dim,
        ))?;
        let k = mixed_qkv.narrow(D::Minus1, key_dim, key_dim)?.reshape((
            b,
            s,
            self.num_k_heads,
            self.head_k_dim,
        ))?;
        let v = mixed_qkv
            .narrow(D::Minus1, 2 * key_dim, value_dim)?
            .reshape((b, s, self.num_v_heads, self.head_v_dim))?;

        let q = l2_norm(&q, 1e-6)?;
        let k = l2_norm(&k, 1e-6)?;
        let v_per_group = self.num_v_heads / self.num_k_heads;
        let (q, k) = if v_per_group > 1 {
            let tile = |t: &Tensor| -> Result<Tensor> {
                t.unsqueeze(2)?.repeat((1, 1, v_per_group, 1, 1))?.reshape((
                    b,
                    s,
                    self.num_v_heads,
                    self.head_k_dim,
                ))
            };
            (tile(&q)?, tile(&k)?)
        } else {
            (q, k)
        };

        let beta = sigmoid(&beta_raw)?;
        let dt_bias = self
            .dt_bias
            .to_dtype(DType::F32)?
            .reshape((1, 1, self.num_v_heads))?;
        let neg_exp_a =
            self.a_log
                .to_dtype(DType::F32)?
                .exp()?
                .neg()?
                .reshape((1, 1, self.num_v_heads))?;
        let xa = alpha_raw.broadcast_add(&dt_bias)?;
        // Numerically stable softplus(xa) = max(xa, 0) + log(1 + exp(-|xa|))
        let abs_xa = xa.abs()?;
        let zero = xa.zeros_like()?;
        let sp = (xa.maximum(&zero)? + (abs_xa.neg()?.exp()? + 1.0)?.log()?)?;
        let g = neg_exp_a.broadcast_mul(&sp)?; // [B, S, H_v]

        let mut state = match cache.recurrent_state.take() {
            Some(st) if st.dim(0)? == b => st,
            _ => Tensor::zeros(
                (b, self.num_v_heads, self.head_k_dim, self.head_v_dim),
                DType::F32,
                dev,
            )?,
        };

        // Delegate to fused DSL recurrence when eligible (automatically declines on autograd graph)
        let y_rec = if let Some(out) =
            hanzo_ml::zen::recurrence::try_recurrence(&q, &k, &v, &g, &beta, &mut state, true)?
        {
            out
        } else {
            // Differentiable portable delta-rule scan over sequence length `s`.
            let q_scale = 1.0 / (self.head_k_dim as f64).sqrt();
            let q_s = (q * q_scale)?;
            let mut ys = Vec::with_capacity(s);
            for t in 0..s {
                let qt = q_s.i((.., t, .., ..))?.contiguous()?; // [B, H, K]
                let kt = k.i((.., t, .., ..))?.contiguous()?; // [B, H, K]
                let vt = v.i((.., t, .., ..))?.contiguous()?; // [B, H, V]
                let decay = g.i((.., t, ..))?.exp()?.unsqueeze(2)?.unsqueeze(3)?; // [B, H, 1, 1]
                let bt = beta.i((.., t, ..))?.unsqueeze(2)?; // [B, H, 1]
                state = state.broadcast_mul(&decay)?;
                // kv_mem = sum_k state[b,h,k,v] * kt[b,h,k] -> [B, H, V]
                let kv_mem = kt.unsqueeze(2)?.matmul(&state)?.squeeze(2)?;
                let delta = (vt - kv_mem)?.broadcast_mul(&bt)?.contiguous()?; // [B, H, V]
                let upd = kt.unsqueeze(3)?.matmul(&delta.unsqueeze(2)?)?; // [B, H, K, V]
                state = (state + upd)?;
                let yt = qt.unsqueeze(2)?.matmul(&state)?.squeeze(2)?; // [B, H, V]
                ys.push(yt);
            }
            Tensor::stack(&ys, 1)?
        };
        cache.recurrent_state = Some(state);
        cache.seqlen_offset += s;

        // Sigmoid-gated RMSNorm + output projection
        let normed = rms_norm_weight(&y_rec, &self.norm_w, self.eps)?;
        let z_gate = sigmoid(&z.to_dtype(DType::F32)?)?;
        let y = (normed * z_gate)?
            .reshape((b, s, value_dim))?
            .to_dtype(dtype)?;
        Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::LinearAttnOut,
            &y,
            self.out_proj.forward(&y)?,
        )
    }
}

// ============================================================================
// 6. Sparse MoE + Sigmoid-Gated Shared Expert Block
// ============================================================================

#[derive(Clone, Debug)]
struct SwiGluExpert {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl SwiGluExpert {
    fn new(hidden: usize, inter: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden, inter, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden, inter, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(inter, hidden, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = silu(&self.gate_proj.forward(x)?.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?;
        let u = self.up_proj.forward(x)?;
        self.down_proj.forward(&(g * u)?)
    }
}

/// Sparse top-k routed SwiGLU MoE + sigmoid-gated shared SwiGLU expert with optional per-pass
/// `router_bias` and zero-materialization [`Zen7ResidualBundle`] hooks.
#[derive(Clone, Debug)]
pub struct SparseMoeWithSharedBlock {
    gate: Linear, // [num_experts, hidden]
    experts: Vec<SwiGluExpert>,
    shared_gate: Linear, // [1, hidden]
    shared_gate_proj: Linear,
    shared_up_proj: Linear,
    shared_down_proj: Linear,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
}

impl SparseMoeWithSharedBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden: usize,
        moe_inter: usize,
        shared_inter: usize,
        num_experts: usize,
        num_experts_per_tok: usize,
        norm_topk_prob: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let gate = linear_no_bias(hidden, num_experts, vb.pp("gate"))?;
        let mut experts = Vec::with_capacity(num_experts);
        let vb_e = vb.pp("experts");
        for e in 0..num_experts {
            experts.push(SwiGluExpert::new(hidden, moe_inter, vb_e.pp(e))?);
        }
        let shared_gate = linear_no_bias(hidden, 1, vb.pp("shared_expert_gate"))?;
        let vb_sh = vb.pp("shared_expert");
        let shared_gate_proj = linear_no_bias(hidden, shared_inter, vb_sh.pp("gate_proj"))?;
        let shared_up_proj = linear_no_bias(hidden, shared_inter, vb_sh.pp("up_proj"))?;
        let shared_down_proj = linear_no_bias(shared_inter, hidden, vb_sh.pp("down_proj"))?;
        Ok(Self {
            gate,
            experts,
            shared_gate,
            shared_gate_proj,
            shared_up_proj,
            shared_down_proj,
            num_experts_per_tok,
            norm_topk_prob,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        router_bias: Option<&Tensor>,
        layer_idx: usize,
        residuals: Option<&Zen7ResidualBundle>,
    ) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let dtype = xs.dtype();
        let flat = xs.reshape((b * s, h))?;

        // Shared expert with optional compressed residuals
        let sh_g = Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::SharedExpertGate,
            &flat,
            self.shared_gate_proj.forward(&flat)?,
        )?;
        let sh_u = Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::SharedExpertUp,
            &flat,
            self.shared_up_proj.forward(&flat)?,
        )?;
        let sh_act =
            (silu(&sh_g.to_dtype(DType::F32)?)? * sh_u.to_dtype(DType::F32)?)?.to_dtype(dtype)?;
        let sh_out = Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::SharedExpertDown,
            &sh_act,
            self.shared_down_proj.forward(&sh_act)?,
        )?;
        let sh_sig =
            sigmoid(&self.shared_gate.forward(&flat)?.to_dtype(DType::F32)?)?.to_dtype(dtype)?;
        let shared = sh_out.broadcast_mul(&sh_sig)?;

        // Router logits + top-k selection
        let mut logits = Zen7ResidualBundle::apply_if_present(
            residuals,
            layer_idx,
            ResidualTarget::MoeGate,
            &flat,
            self.gate.forward(&flat)?,
        )?
        .to_dtype(DType::F32)?;
        if let Some(bias) = router_bias {
            logits = logits.broadcast_add(&bias.to_dtype(DType::F32)?)?;
        }
        let probs = ops::softmax_last_dim(&logits)?; // [T, E]
        let t_cnt = b * s;
        let k = self.num_experts_per_tok.min(self.experts.len());
        let probs_vec = probs.to_device(&Device::Cpu)?.to_vec2::<f32>()?;

        let mut token_outs = Vec::with_capacity(t_cnt);
        for (ti, row) in probs_vec.iter().enumerate() {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            order.truncate(k);
            let sum_w: f32 = if self.norm_topk_prob {
                order.iter().map(|&e| row[e]).sum::<f32>().max(1e-12)
            } else {
                1.0
            };
            let x_tok = flat.narrow(0, ti, 1)?;
            let mut acc = Tensor::zeros((1, h), DType::F32, xs.device())?;
            for &e in &order {
                let w = f64::from(row[e] / sum_w);
                let eo = self.experts[e].forward(&x_tok)?.to_dtype(DType::F32)?;
                acc = (acc + (eo * w)?)?;
            }
            token_outs.push(acc);
        }
        let routed = Tensor::cat(&token_outs, 0)?.to_dtype(dtype)?;
        (routed + shared)?.reshape((b, s, h))
    }
}

// ============================================================================
// 7. Programmable PLE N-gram / EngramEdit / MoDE Memory Block
// ============================================================================

/// Per-layer dilated conv history for [`PleNgramMemoryBlock`].
#[derive(Clone, Debug, Default)]
pub struct PleConvCache {
    pub conv_state: Option<Tensor>, // [B, N*H, (kernel - 1) * order]
    pub seqlen_offset: usize,
}

impl PleConvCache {
    pub fn reset(&mut self) {
        self.conv_state = None;
        self.seqlen_offset = 0;
    }
}

/// Programmable Per-Layer Embedding (PLE) n-gram block with optional MVCC [`SparseMemoryOverlay`].
///
/// Immutable base 2-gram rows live in `table`; live programmable 3-gram knowledge edits ride on
/// the attached [`SparseMemoryOverlay`] without mutating foundation weights.
#[derive(Clone, Debug)]
pub struct PleNgramMemoryBlock {
    table: Tensor,      // [num_rows, head_width]
    key_proj: Linear,   // [streams*hidden, num_heads*head_width]
    value_proj: Linear, // [hidden, num_heads*head_width]
    norm_query: Tensor, // [streams, hidden]
    norm_key: Tensor,   // [streams, hidden]
    norm_conv: Tensor,  // [streams, hidden]
    conv_w: Tensor,     // [streams*hidden, kernel]
    num_heads: usize,
    head_width: usize,
    order: usize,
    eps: f64,
    overlay: Option<Arc<SparseMemoryOverlay>>,
}

impl PleNgramMemoryBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_rows: usize,
        num_heads: usize,
        head_width: usize,
        streams: usize,
        hidden: usize,
        conv_kernel: usize,
        order: usize,
        eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let embed_dim = num_heads * head_width;
        Ok(Self {
            table: vb.get((num_rows, head_width), "table.weight")?,
            key_proj: linear_no_bias(embed_dim, streams * hidden, vb.pp("key_proj"))?,
            value_proj: linear_no_bias(embed_dim, hidden, vb.pp("value_proj"))?,
            norm_query: vb.get((streams, hidden), "norm_query.weight")?,
            norm_key: vb.get((streams, hidden), "norm_key.weight")?,
            norm_conv: vb.get((streams, hidden), "norm_conv.weight")?,
            conv_w: vb.get((streams * hidden, conv_kernel), "conv1d.weight")?,
            num_heads,
            head_width,
            order: order.max(1),
            eps,
            overlay: None,
        })
    }

    pub fn mount_overlay(&mut self, overlay: Arc<SparseMemoryOverlay>) {
        self.overlay = Some(overlay);
    }

    pub fn unmount_overlay(&mut self) {
        self.overlay = None;
    }

    /// Hash each sequence's tokens `[B, S]` into `[B, S, num_heads]` table rows and gather
    /// base embeddings + any active MVCC [`SparseMemoryOverlay`] overrides.
    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        let ids_vec = input_ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        let num_rows = self.table.dim(0)? as u64;
        let mut row_ids = Vec::with_capacity(b * s * self.num_heads);
        for seq in &ids_vec {
            for pos in 0..s {
                let tok = u64::from(seq[pos]);
                let prev = if pos > 0 { u64::from(seq[pos - 1]) } else { 0 };
                for h in 0..self.num_heads {
                    let mult = 2_654_435_761u64.wrapping_add((h as u64).wrapping_mul(40_503));
                    let mixed = prev.wrapping_mul(mult) ^ tok.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let row = (mixed % num_rows) as u32;
                    row_ids.push(row);
                }
            }
        }
        let dev = self.table.device();
        let row_t = Tensor::from_vec(row_ids.clone(), b * s * self.num_heads, dev)?;
        let mut gathered = self.table.index_select(&row_t, 0)?;
        if let Some(ov) = &self.overlay {
            if ov.active_slots() > 0 {
                gathered = ov.apply_to_gathered(&row_ids, ov.revision(), &gathered)?;
            }
        }
        gathered
            .reshape((b, s, self.num_heads * self.head_width))?
            .to_dtype(self.table.dtype())
    }

    /// Compute the additive `[B, S, streams, hidden]` PLE delta for `x`.
    pub fn forward(&self, x: &Tensor, e: &Tensor, cache: &mut PleConvCache) -> Result<Tensor> {
        let (b, s, n, h) = x.dims4()?;
        let dtype = x.dtype();
        let key = self
            .key_proj
            .forward(&e.to_dtype(dtype)?)?
            .reshape((b, s, n, h))?;
        let value = self.value_proj.forward(&e.to_dtype(dtype)?)?; // [B, S, H]

        let kn = rms_norm_weight(&key, &self.norm_key, self.eps)?.to_dtype(DType::F32)?;
        let qn = rms_norm_weight(x, &self.norm_query, self.eps)?.to_dtype(DType::F32)?;
        let scale = 1.0 / (h as f64).sqrt();
        let score = ((kn * qn)?.sum_keepdim(D::Minus1)? * scale)?;
        let mag = score.abs()?.maximum(1e-6)?.sqrt()?;
        let gate = sigmoid(&(score.sign()? * mag)?)?;
        let gv = gate.broadcast_mul(&value.to_dtype(DType::F32)?.unsqueeze(2)?)?; // [B, S, N, H]

        let u = rms_norm_weight(&gv, &self.norm_conv, self.eps)?.reshape((b, s, n * h))?;
        let c = n * h;
        let k = self.conv_w.dim(1)?;
        let rows = (k - 1) * self.order;
        let prev = match &cache.conv_state {
            Some(st) if cache.seqlen_offset > 0 && st.dim(0)? == b => {
                st.to_dtype(DType::F32)?.transpose(1, 2)?
            }
            _ => Tensor::zeros((b, rows, c), DType::F32, x.device())?,
        };
        let hist = Tensor::cat(&[&prev, &u], 1)?; // [B, rows + s, c]
        cache.conv_state = Some(
            hist.narrow(1, s, rows)?
                .transpose(1, 2)?
                .contiguous()?
                .to_dtype(dtype)?,
        );
        cache.seqlen_offset += s;

        let w = self.conv_w.to_dtype(DType::F32)?;
        let mut conv_out = hist.narrow(1, 0, s)?.broadcast_mul(&w.i((.., 0))?)?;
        for j in 1..k {
            let tap = hist
                .narrow(1, j * self.order, s)?
                .broadcast_mul(&w.i((.., j))?)?;
            conv_out = (conv_out + tap)?;
        }
        let conv_act = silu(&conv_out)?;
        (gv.reshape((b, s, c))? + conv_act)?
            .reshape((b, s, n, h))?
            .to_dtype(dtype)
    }
}

// ============================================================================
// 8. Loop-in-Middle Adaptive Recurrence Mixer
// ============================================================================

/// Re-entrant loop-in-middle mixer over a contiguous decoder span `[core_start..core_end]`.
///
/// When `passes == 1`, the span runs once with zero mixing overhead (bit-exact single-pass parity).
/// For pass `p >= 1`, the span input blends the anchor state `h_anchor` and previous pass exit
/// `h_prev` via learned per-pass scalar gate `alpha_p = sigmoid(gate_logit[p - 1])`:
///
/// $$h_{\text{in}}^{(p)} = (1 - \alpha_p) h_{\text{anchor}} + \alpha_p h_{\text{prev}}$$
///
/// plus optional per-pass MoE router biases for pass-specific expert specialization.
#[derive(Clone, Debug)]
pub struct LoopRecurrenceMixer {
    pub core_start: usize,
    pub core_end: usize,
    pub max_passes: usize,
    /// Per-extra-pass gate logits `[max_passes - 1]`.
    pub gate_logits: Tensor,
    /// Optional per-extra-pass router bias `[max_passes - 1, num_experts]`.
    pub router_biases: Option<Tensor>,
}

impl LoopRecurrenceMixer {
    pub fn new(
        core_start: usize,
        core_end: usize,
        max_passes: usize,
        gate_logits: Tensor,
        router_biases: Option<Tensor>,
    ) -> Result<Self> {
        if core_start >= core_end {
            hanzo_ml::bail!("LoopRecurrenceMixer invalid span {core_start}..{core_end}");
        }
        if max_passes < 1 {
            hanzo_ml::bail!("LoopRecurrenceMixer max_passes must be >= 1");
        }
        Ok(Self {
            core_start,
            core_end,
            max_passes,
            gate_logits,
            router_biases,
        })
    }

    /// Mix anchor state and previous pass output for extra pass `pass >= 1`.
    pub fn mix_pass(&self, pass: usize, anchor: &Tensor, prev: &Tensor) -> Result<Tensor> {
        if pass == 0 {
            return Ok(anchor.clone());
        }
        let idx = (pass - 1).min(self.gate_logits.dim(0)?.saturating_sub(1));
        let logit = self.gate_logits.narrow(0, idx, 1)?.to_dtype(DType::F32)?;
        let alpha = sigmoid(&logit)?.reshape(())?; // scalar
        let one_minus = (1.0 - alpha.to_scalar::<f32>()?) as f64;
        let alpha_f = alpha.to_scalar::<f32>()? as f64;
        let dtype = anchor.dtype();
        (((anchor.to_dtype(DType::F32)? * one_minus)? + (prev.to_dtype(DType::F32)? * alpha_f)?)?)
            .to_dtype(dtype)
    }

    /// Optional MoE router bias for pass `pass` (`None` on pass 0 for exact single-pass parity).
    pub fn router_bias_for_pass(&self, pass: usize) -> Result<Option<Tensor>> {
        if pass == 0 {
            return Ok(None);
        }
        match &self.router_biases {
            Some(rb) => {
                let idx = (pass - 1).min(rb.dim(0)?.saturating_sub(1));
                Ok(Some(rb.i(idx)?))
            }
            None => Ok(None),
        }
    }
}
