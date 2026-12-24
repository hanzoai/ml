//! Composable orthogonal Zen toolkit across all Zen generations (Zen 1 through Zen 7).
//!
//! Organizes every Zen architectural capability into independent, composable axes so models,
//! training pipelines, and research experiments can mix and match primitives without duplicating
//! backend dispatch glue or coupling orthogonal concerns:
//!
//! $$W_{\text{Zen7}} = Q(W_{\text{base}}) + \Delta W_{\text{residual}} + \Delta W_{\text{memory}}$$
//!
//! ## Orthogonal Axes
//! - [`generation`]: Generational descriptors (`Zen1`..`Zen7`), capability matrices, profiles,
//!   and execution formats (strictly orthogonal to capability identity).
//! - [`hyper`]: Multi-stream Hyper-Connections (`expand_streams`, RMSNorm, stream mixing, combine).
//! - [`attention`]: Partial NeoX RoPE + QK-Norm, gated attention output, QSA/LSA, flash attention.
//! - [`recurrence`]: Linear-attention Gated DeltaNet (`gdn`) recurrence and decode mixer.
//! - [`moe`]: Sparse MoE routing, CSR-grouped projections, and weighted combine.
//! - [`memory`]: Programmable PLE n-gram / EngramEdit / MoDE MVCC sparse memory overlays.
//! - [`residual`]: Reversible zero-materialization low-rank + sparse residual operators
//!   ($y = y_{\text{base}} + U_r (V_r^\top x) + S x$), BitDelta, Model Soup, and FWHT rotations.
//! - [`quant`]: Unified quantized execution, resident shared weight registry, and autograd guards.

use crate::{DType, Result, Tensor, D};

/// Generational taxonomy, orthogonal capability flags, profiles, and execution formats for Zen 1–7.
pub mod generation {
    /// All seven ZenLM generations supported natively across the Hanzo ML stack.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum ZenGeneration {
        /// Zen 1: Dense Qwen2-class transformer foundation.
        Zen1,
        /// Zen 2: Qwen2.5-class dense + MoE transition.
        Zen2,
        /// Zen 3: Qwen3-class QK-Norm dense, multimodal VL/Omni, audio & embedding family.
        Zen3,
        /// Zen 4: Open-weight ladder (dense, sparse MoE, hybrid GDN/Next, MLA).
        Zen4,
        /// Zen 5: Sparse MoE + MLA + early MoDE routing.
        Zen5,
        /// Zen 6: Hyper-Connected Hybrid GDN + QSA/LSA + PLE n-gram + Sparse MoE.
        Zen6,
        /// Zen 7: Immutable foundation + EngramEdit/MoDE programmable memory +
        /// zero-materialization compressed behavioral/capability deltas + loop-in-middle recurrence.
        Zen7,
        /// Zen 8: Test-time training (TTT-E2E) + persistent memory + null-space continual edits.
        Zen8,
    }

    /// Orthogonal architectural capability matrix for a Zen generation or custom composition.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct ZenCapabilities {
        pub qk_norm: bool,
        pub partial_rope: bool,
        pub gated_attention: bool,
        pub sparse_moe: bool,
        pub shared_expert: bool,
        pub gated_deltanet: bool,
        pub hyper_connections: bool,
        pub ple_ngram: bool,
        pub qsa_sparse_attention: bool,
        pub mode_programmable_memory: bool,
        pub compressed_deltas: bool,
        pub loop_in_middle_recurrence: bool,
    }

    impl ZenGeneration {
        /// Canonical lowercase generation slug (`"zen1"` .. `"zen8"`).
        pub const fn as_str(self) -> &'static str {
            match self {
                Self::Zen1 => "zen1",
                Self::Zen2 => "zen2",
                Self::Zen3 => "zen3",
                Self::Zen4 => "zen4",
                Self::Zen5 => "zen5",
                Self::Zen6 => "zen6",
                Self::Zen7 => "zen7",
                Self::Zen8 => "zen8",
            }
        }

        /// Canonical default architectural capabilities for this generation.
        pub const fn capabilities(self) -> ZenCapabilities {
            match self {
                Self::Zen1 => ZenCapabilities {
                    qk_norm: false,
                    partial_rope: false,
                    gated_attention: false,
                    sparse_moe: false,
                    shared_expert: false,
                    gated_deltanet: false,
                    hyper_connections: false,
                    ple_ngram: false,
                    qsa_sparse_attention: false,
                    mode_programmable_memory: false,
                    compressed_deltas: false,
                    loop_in_middle_recurrence: false,
                },
                Self::Zen2 => ZenCapabilities {
                    qk_norm: false,
                    partial_rope: false,
                    gated_attention: false,
                    sparse_moe: true,
                    shared_expert: true,
                    gated_deltanet: false,
                    hyper_connections: false,
                    ple_ngram: false,
                    qsa_sparse_attention: false,
                    mode_programmable_memory: false,
                    compressed_deltas: false,
                    loop_in_middle_recurrence: false,
                },
                Self::Zen3 => ZenCapabilities {
                    qk_norm: true,
                    partial_rope: false,
                    gated_attention: false,
                    sparse_moe: false,
                    shared_expert: false,
                    gated_deltanet: false,
                    hyper_connections: false,
                    ple_ngram: false,
                    qsa_sparse_attention: false,
                    mode_programmable_memory: false,
                    compressed_deltas: false,
                    loop_in_middle_recurrence: false,
                },
                Self::Zen4 => ZenCapabilities {
                    qk_norm: true,
                    partial_rope: true,
                    gated_attention: true,
                    sparse_moe: true,
                    shared_expert: true,
                    gated_deltanet: true,
                    hyper_connections: false,
                    ple_ngram: false,
                    qsa_sparse_attention: false,
                    mode_programmable_memory: false,
                    compressed_deltas: false,
                    loop_in_middle_recurrence: false,
                },
                Self::Zen5 => ZenCapabilities {
                    qk_norm: true,
                    partial_rope: true,
                    gated_attention: true,
                    sparse_moe: true,
                    shared_expert: true,
                    gated_deltanet: false,
                    hyper_connections: false,
                    ple_ngram: false,
                    qsa_sparse_attention: false,
                    mode_programmable_memory: true,
                    compressed_deltas: false,
                    loop_in_middle_recurrence: false,
                },
                Self::Zen6 => ZenCapabilities {
                    qk_norm: true,
                    partial_rope: true,
                    gated_attention: true,
                    sparse_moe: true,
                    shared_expert: true,
                    gated_deltanet: true,
                    hyper_connections: true,
                    ple_ngram: true,
                    qsa_sparse_attention: true,
                    mode_programmable_memory: false,
                    compressed_deltas: false,
                    loop_in_middle_recurrence: false,
                },
                Self::Zen7 => ZenCapabilities {
                    qk_norm: true,
                    partial_rope: true,
                    gated_attention: true,
                    sparse_moe: true,
                    shared_expert: true,
                    gated_deltanet: true,
                    hyper_connections: true,
                    ple_ngram: true,
                    qsa_sparse_attention: true,
                    mode_programmable_memory: true,
                    compressed_deltas: true,
                    loop_in_middle_recurrence: true,
                },
                Self::Zen8 => ZenCapabilities {
                    qk_norm: true,
                    partial_rope: true,
                    gated_attention: true,
                    sparse_moe: true,
                    shared_expert: true,
                    gated_deltanet: true,
                    hyper_connections: true,
                    ple_ngram: true,
                    qsa_sparse_attention: true,
                    mode_programmable_memory: true,
                    compressed_deltas: true,
                    loop_in_middle_recurrence: true,
                },
            }
        }

        /// Infer the Zen generation from a model ID, SKU, or Hugging Face repo slug.
        pub fn from_model_id(model_id: &str) -> Option<Self> {
            let lower = model_id.trim().to_ascii_lowercase();
            let norm = lower
                .rsplit_once('/')
                .map_or(lower.as_str(), |(_, tail)| tail);
            if norm.starts_with("zen8") || norm.starts_with("zen-8") {
                Some(Self::Zen8)
            } else if norm.starts_with("zen7") || norm.starts_with("zen-7") {
                Some(Self::Zen7)
            } else if norm.starts_with("zen6") || norm.starts_with("zen-6") {
                Some(Self::Zen6)
            } else if norm.starts_with("zen5") || norm.starts_with("zen-5") {
                Some(Self::Zen5)
            } else if norm.starts_with("zen4") || norm.starts_with("zen-4") {
                Some(Self::Zen4)
            } else if norm.starts_with("zen3") || norm.starts_with("zen-3") {
                Some(Self::Zen3)
            } else if norm.starts_with("zen2") || norm.starts_with("zen-2") {
                Some(Self::Zen2)
            } else if norm.starts_with("zen1")
                || norm.starts_with("zen-1")
                || norm.starts_with("zen-")
                || norm == "zen"
            {
                Some(Self::Zen1)
            } else {
                None
            }
        }
    }

    /// Capability profile served over a shared Zen foundation (orthogonal to execution format).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum ZenProfile {
        General,
        Coder,
        Cyber,
        Mini,
        Science,
        Custom(String),
    }

    /// Numerical / checkpoint execution format (orthogonal to [`ZenProfile`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum ZenExecutionFormat {
        Auto,
        Bf16,
        Fp8,
        Nvfp4,
        Gguf,
        Pq2,
        Ptq1,
        MixedPrecision,
        Mlx,
    }
}

/// Axis 1 — Multi-stream Hyper-Connections operators (DSL-accelerated with differentiable fallback).
pub mod hyper {
    use super::*;
    pub use crate::zen6::{
        try_hyper_combine, try_hyper_combine_gated, try_hyper_mean, try_hyper_rms_norm,
        try_hyper_silu_div, try_hyper_split_silu_inj,
    };

    /// Expand token embeddings `[batch, seq, hidden]` into `n_streams` identical residual streams
    /// `[batch, seq, n_streams, hidden]`.
    pub fn expand_streams(e: &Tensor, n_streams: usize) -> Result<Tensor> {
        let (b, s, h) = e.dims3()?;
        e.unsqueeze(2)?
            .broadcast_as((b, s, n_streams, h))?
            .contiguous()
    }

    /// Per-stream RMSNorm over `[batch, seq, n_streams, hidden]` with `[n_streams, hidden]` weights.
    /// Automatically dispatches to the fused DSL kernel when not on an autograd graph and falls
    /// back cleanly to differentiable primitives on CPU or during training.
    pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
        if let Some(out) = try_hyper_rms_norm(x, weight, eps as f32)? {
            return Ok(out);
        }
        let dtype = x.dtype();
        let (_, _, n, h) = x.dims4()?;
        let x32 = x.to_dtype(DType::F32)?;
        let inv = ((x32.sqr()?.mean_keepdim(D::Minus1)?) + eps)?
            .sqrt()?
            .recip()?;
        let w = weight.to_dtype(DType::F32)?.reshape((1, 1, n, h))?;
        x32.broadcast_mul(&inv)?.broadcast_mul(&w)?.to_dtype(dtype)
    }

    /// Gated stream mean `(1/n) * sum_s sigmoid(g_s) * xn_s` -> `[batch, seq, hidden]`.
    pub fn stream_mean(xn: &Tensor, g: &Tensor) -> Result<Tensor> {
        if let Some(out) = try_hyper_mean(xn, g)? {
            return Ok(out);
        }
        let dtype = xn.dtype();
        let n = xn.dim(2)?;
        let g32 = g.to_dtype(DType::F32)?;
        let sig = (g32.neg()?.exp()? + 1.0)?.recip()?;
        let gated = (sig * xn.to_dtype(DType::F32)?)?;
        (gated.sum(2)? / (n as f64))?.to_dtype(dtype)
    }

    /// Scaled SiLU activation `silu(r / n_streams)`.
    pub fn scaled_silu(r: &Tensor, n_streams: usize) -> Result<Tensor> {
        if let Some(out) = try_hyper_silu_div(r, n_streams)? {
            return Ok(out);
        }
        let dtype = r.dtype();
        let v = (r.to_dtype(DType::F32)? / (n_streams as f64))?;
        let sig = (v.neg()?.exp()? + 1.0)?.recip()?;
        (v * sig)?.to_dtype(dtype)
    }

    /// Residual stream injection `x_s + 2 * sigmoid(inj_s / n) * y`.
    pub fn combine(x: &Tensor, y: &Tensor, inj: &Tensor) -> Result<Tensor> {
        if let Some(out) = try_hyper_combine(x, y, inj)? {
            return Ok(out);
        }
        let dtype = x.dtype();
        let n = x.dim(2)?;
        let v = (inj.to_dtype(DType::F32)? / (n as f64))?;
        let gate = ((v.neg()?.exp()? + 1.0)?.recip()? * 2.0)?;
        let y_s = y
            .to_dtype(DType::F32)?
            .unsqueeze(2)?
            .broadcast_mul(&gate.unsqueeze(3)?)?;
        x.to_dtype(DType::F32)?.broadcast_add(&y_s)?.to_dtype(dtype)
    }
}

/// Axis 2 — Attention operators (Partial RoPE + QK-Norm, Gated Attention, QSA/LSA, FlashAttention).
pub mod attention {
    pub use crate::dflash2_qsa::*;
    pub use crate::fattn_decode;
    pub use crate::flash_attn;
    pub use crate::zen6::{try_mul_sigmoid, try_qk_norm_partial_rope};
}

/// Axis 3 — Linear-attention Gated DeltaNet (GDN) recurrence operators.
pub mod recurrence {
    pub use crate::gdn::*;
    pub use crate::zen6::try_gdn_decode_mixer_128;
}

/// Axis 4 — Sparse MoE routing, CSR-grouped projections, and weighted combine operators.
pub mod moe {
    pub use crate::moe_grouped::*;
    pub use crate::zen6::{
        try_moe_bin_ids, try_moe_route, try_moe_swiglu_merged, try_moe_weighted_combine,
    };
}

/// Axis 5 — Programmable PLE n-gram / EngramEdit / MoDE MVCC sparse memory overlays.
pub mod memory {
    pub use crate::ple_ngram::*;
}

/// Axis 6 — Reversible zero-materialization low-rank + sparse residuals, BitDelta, Soup, and FWHT.
pub mod residual {
    use super::*;
    pub use crate::fwht;
    pub use crate::model_delta;

    /// Zero-materialization compressed linear residual:
    ///
    /// $$\Delta y = \alpha \cdot U_r (V_r^\top x) + S x$$
    ///
    /// Applied directly onto an activation `x` (`[.., k_in]`) and added into a base projection
    /// output `base_out` (`[.., n_out]`) without ever materializing a dense `[n_out, k_in]` delta.
    /// Both `u` (`[n_out, r]`) and `v` (`[r, k_in]`) participate cleanly in autograd when backed by
    /// trainable [`crate::Var`]s, and unmounting yields bit-exact `0.0` difference.
    #[derive(Clone, Debug)]
    pub struct LowRankSparseResidual {
        /// Left low-rank factor `U_r`: `[n_out, rank]`.
        pub u: Tensor,
        /// Right low-rank factor `V_r^T`: `[rank, k_in]`.
        pub v: Tensor,
        /// Multiplicative scale (e.g. `1.0` for SVD null-space deltas or `lora_alpha / rank`).
        pub scale: f64,
        /// Optional sparse outlier entries `(row_idx, col_idx, val)` for `S x`.
        pub sparse_rows: Vec<u32>,
        pub sparse_cols: Vec<u32>,
        pub sparse_vals: Vec<f32>,
    }

    impl LowRankSparseResidual {
        /// Construct a pure low-rank residual (`S = 0`).
        pub fn low_rank(u: Tensor, v: Tensor, scale: f64) -> Result<Self> {
            let (_n_out, r_u) = u.dims2()?;
            let (r_v, _k_in) = v.dims2()?;
            if r_u != r_v {
                crate::bail!(
                    "LowRankSparseResidual rank mismatch: u has rank {r_u}, v has rank {r_v}"
                );
            }
            Ok(Self {
                u,
                v,
                scale,
                sparse_rows: Vec::new(),
                sparse_cols: Vec::new(),
                sparse_vals: Vec::new(),
            })
        }

        /// Attach sparse outlier entries `(row, col, value)` for the `S x` term.
        pub fn with_sparse(
            mut self,
            rows: Vec<u32>,
            cols: Vec<u32>,
            vals: Vec<f32>,
        ) -> Result<Self> {
            if rows.len() != cols.len() || rows.len() != vals.len() {
                crate::bail!(
                    "sparse triplet length mismatch: rows={}, cols={}, vals={}",
                    rows.len(),
                    cols.len(),
                    vals.len()
                );
            }
            self.sparse_rows = rows;
            self.sparse_cols = cols;
            self.sparse_vals = vals;
            Ok(self)
        }

        /// Output dimension `n_out`.
        pub fn out_dim(&self) -> Result<usize> {
            self.u.dim(0)
        }

        /// Input dimension `k_in`.
        pub fn in_dim(&self) -> Result<usize> {
            self.v.dim(1)
        }

        /// Spectral / adapter rank `r`.
        pub fn rank(&self) -> Result<usize> {
            self.u.dim(1)
        }

        /// Evaluate the residual delta `scale * U (V x) + S x` for `x: [.., k_in]` without
        /// materializing `[n_out, k_in]`. Preserves `x`'s leading batch/sequence dimensions.
        pub fn delta(&self, x: &Tensor) -> Result<Tensor> {
            let orig_dims = x.dims();
            if orig_dims.is_empty() {
                crate::bail!("LowRankSparseResidual expects rank >= 1 input");
            }
            let k_in = *orig_dims.last().unwrap();
            let (n_out, _) = self.u.dims2()?;
            if k_in != self.v.dim(1)? {
                crate::bail!(
                    "LowRankSparseResidual input dim mismatch: got {k_in}, expected {}",
                    self.v.dim(1)?
                );
            }
            let leading: usize = orig_dims[..orig_dims.len() - 1].iter().product();
            let x2d = x.reshape((leading, k_in))?;
            let x_f32 = x2d.to_dtype(DType::F32)?;
            let v_t = self.v.to_dtype(DType::F32)?.t()?;
            let u_t = self.u.to_dtype(DType::F32)?.t()?;
            // (leading, k_in) @ (k_in, r) -> (leading, r) @ (r, n_out) -> (leading, n_out)
            let mut dy = x_f32.matmul(&v_t)?.matmul(&u_t)?;
            if (self.scale - 1.0).abs() > 0.0 {
                dy = (dy * self.scale)?;
            }
            if !self.sparse_vals.is_empty() {
                // Gather active input columns, scale by sparse vals, and scatter-add into rows.
                let dev = x.device();
                let cols_t =
                    Tensor::from_vec(self.sparse_cols.clone(), self.sparse_cols.len(), dev)?;
                let vals_t =
                    Tensor::from_vec(self.sparse_vals.clone(), (1, self.sparse_vals.len()), dev)?;
                let rows_t =
                    Tensor::from_vec(self.sparse_rows.clone(), self.sparse_rows.len(), dev)?;
                // x_sel: [leading, nnz]
                let x_sel = x_f32.index_select(&cols_t, 1)?.broadcast_mul(&vals_t)?;
                let zeros = Tensor::zeros((leading, n_out), DType::F32, dev)?;
                // Build dense sparse contribution via index_add along dim 1 on transposed [n_out, leading].
                let sparse_t =
                    zeros
                        .t()?
                        .contiguous()?
                        .index_add(&rows_t, &x_sel.t()?.contiguous()?, 0)?;
                dy = (dy + sparse_t.t()?)?;
            }
            let mut out_dims = orig_dims[..orig_dims.len() - 1].to_vec();
            out_dims.push(n_out);
            dy.reshape(out_dims)?.to_dtype(x.dtype())
        }

        /// Apply the residual additively into `base_out`: `base_out + delta(x)`.
        pub fn apply_into(&self, x: &Tensor, base_out: &Tensor) -> Result<Tensor> {
            let dy = self.delta(x)?.to_dtype(base_out.dtype())?;
            base_out.add(&dy)
        }
    }
}

/// Axis 7 — Quantization, resident shared weight registry, and autograd-aware dispatch guards.
pub mod quant {
    pub use crate::autograd_live;
    pub use crate::quantized;
    pub use crate::resident;
}

#[cfg(test)]
mod tests {
    use super::generation::*;
    use super::residual::LowRankSparseResidual;
    use crate::{Device, Tensor};

    #[test]
    fn zen_generations_are_ordered_and_orthogonal() {
        assert_eq!(
            ZenGeneration::from_model_id("zenlm/zen7-coder-nvfp4"),
            Some(ZenGeneration::Zen7)
        );
        assert_eq!(
            ZenGeneration::from_model_id("zen6-flash"),
            Some(ZenGeneration::Zen6)
        );
        assert_eq!(
            ZenGeneration::from_model_id("zen5-max"),
            Some(ZenGeneration::Zen5)
        );
        assert_eq!(
            ZenGeneration::from_model_id("zen4-next"),
            Some(ZenGeneration::Zen4)
        );
        assert_eq!(
            ZenGeneration::from_model_id("zen3-omni"),
            Some(ZenGeneration::Zen3)
        );
        assert_eq!(
            ZenGeneration::from_model_id("zen2"),
            Some(ZenGeneration::Zen2)
        );
        assert_eq!(
            ZenGeneration::from_model_id("zen1"),
            Some(ZenGeneration::Zen1)
        );

        let c6 = ZenGeneration::Zen6.capabilities();
        let c7 = ZenGeneration::Zen7.capabilities();
        assert!(
            c6.hyper_connections && c6.gated_deltanet && c6.ple_ngram && c6.qsa_sparse_attention
        );
        assert!(
            !c6.mode_programmable_memory && !c6.compressed_deltas && !c6.loop_in_middle_recurrence
        );
        assert!(
            c7.mode_programmable_memory && c7.compressed_deltas && c7.loop_in_middle_recurrence
        );
    }

    #[test]
    fn low_rank_sparse_residual_matches_dense_and_preserves_batch_parity() -> crate::Result<()> {
        let dev = Device::Cpu;
        let u = Tensor::from_vec(vec![0.5f32, -0.2, 0.3, 0.1, -0.4, 0.7], (3, 2), &dev)?;
        let v = Tensor::from_vec(
            vec![0.2f32, 0.4, -0.1, 0.6, -0.3, 0.5, 0.2, -0.2],
            (2, 4),
            &dev,
        )?;
        let res = LowRankSparseResidual::low_rank(u.clone(), v.clone(), 0.5)?.with_sparse(
            vec![0, 2],
            vec![1, 3],
            vec![1.25, -0.75],
        )?;

        // Dense reference: 0.5 * U @ V + S
        let mut s_dense = vec![0.0f32; 3 * 4];
        s_dense[0 * 4 + 1] = 1.25;
        s_dense[2 * 4 + 3] = -0.75;
        let s_t = Tensor::from_vec(s_dense, (3, 4), &dev)?;
        let dw = ((u.matmul(&v)? * 0.5)? + s_t)?;

        let x0 = Tensor::from_vec(vec![1.0f32, -2.0, 0.5, 3.0], (1, 1, 4), &dev)?;
        let x1 = Tensor::from_vec(vec![-0.5f32, 1.5, 2.0, -1.0], (1, 1, 4), &dev)?;
        let xb = Tensor::cat(&[&x0, &x1], 0)?;

        let y0 = res.delta(&x0)?;
        let yb = res.delta(&xb)?;
        let ref_b = xb.reshape((2, 4))?.matmul(&dw.t()?)?.reshape((2, 1, 3))?;

        let err_ref = (yb.clone() - ref_b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err_ref < 1e-6, "dense ref diff {err_ref}");
        let err_batch = (yb.narrow(0, 0, 1)? - y0)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(err_batch < 1e-6, "batch parity diff {err_batch}");
        Ok(())
    }

    #[test]
    fn zen_capability_monotonicity_and_slug_roundtrip() {
        let all = [
            ZenGeneration::Zen1,
            ZenGeneration::Zen2,
            ZenGeneration::Zen3,
            ZenGeneration::Zen4,
            ZenGeneration::Zen5,
            ZenGeneration::Zen6,
            ZenGeneration::Zen7,
            ZenGeneration::Zen8,
        ];
        // Strict total ordering and unique canonical slug round-trips.
        for w in all.windows(2) {
            assert!(w[0] < w[1], "{:?} must order before {:?}", w[0], w[1]);
        }
        for (i, &g) in all.iter().enumerate() {
            let slug = g.as_str();
            assert_eq!(slug, format!("zen{}", i + 1));
            assert_eq!(ZenGeneration::from_model_id(slug), Some(g));
            assert_eq!(
                ZenGeneration::from_model_id(&format!("zenlm/zen-{}-pro-pq2", i + 1)),
                Some(g)
            );
        }
        assert_eq!(
            ZenGeneration::from_model_id("zenlm/zen8-coder-pq2"),
            Some(ZenGeneration::Zen8)
        );
        assert_eq!(ZenGeneration::from_model_id("llama-3-8b"), None);

        // Helper: capability bit-inclusion `a <= b` (every feature enabled in `a` is enabled in `b`).
        let is_superset = |hi: ZenCapabilities, lo: ZenCapabilities| -> bool {
            (!lo.qk_norm || hi.qk_norm)
                && (!lo.partial_rope || hi.partial_rope)
                && (!lo.gated_attention || hi.gated_attention)
                && (!lo.sparse_moe || hi.sparse_moe)
                && (!lo.shared_expert || hi.shared_expert)
                && (!lo.gated_deltanet || hi.gated_deltanet)
                && (!lo.hyper_connections || hi.hyper_connections)
                && (!lo.ple_ngram || hi.ple_ngram)
                && (!lo.qsa_sparse_attention || hi.qsa_sparse_attention)
                && (!lo.mode_programmable_memory || hi.mode_programmable_memory)
                && (!lo.compressed_deltas || hi.compressed_deltas)
                && (!lo.loop_in_middle_recurrence || hi.loop_in_middle_recurrence)
        };

        // Monotonic capability chain: Zen1 <= Zen2/3 <= Zen4 <= Zen6 <= Zen7 <= Zen8,
        // and Zen5 <= Zen7 <= Zen8 (Zen7 unifies Zen5 MoDE + Zen6 hybrid GDN/QSA/PLE/Hyper).
        let c1 = ZenGeneration::Zen1.capabilities();
        let c2 = ZenGeneration::Zen2.capabilities();
        let c3 = ZenGeneration::Zen3.capabilities();
        let c4 = ZenGeneration::Zen4.capabilities();
        let c5 = ZenGeneration::Zen5.capabilities();
        let c6 = ZenGeneration::Zen6.capabilities();
        let c7 = ZenGeneration::Zen7.capabilities();
        let c8 = ZenGeneration::Zen8.capabilities();
        assert!(is_superset(c2, c1));
        assert!(is_superset(c3, c1));
        assert!(is_superset(c4, c2));
        assert!(is_superset(c4, c3));
        assert!(is_superset(c6, c4));
        assert!(is_superset(c7, c5));
        assert!(is_superset(c7, c6));
        assert!(is_superset(c8, c7));
        // Zen7 & Zen8 carry all 12 core architectural capability flags.
        assert_eq!(c7, c8);
        assert!(
            c7.qk_norm
                && c7.partial_rope
                && c7.gated_attention
                && c7.sparse_moe
                && c7.shared_expert
                && c7.gated_deltanet
                && c7.hyper_connections
                && c7.ple_ngram
                && c7.qsa_sparse_attention
                && c7.mode_programmable_memory
                && c7.compressed_deltas
                && c7.loop_in_middle_recurrence
        );
    }
}
