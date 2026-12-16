//! LLaDA / Jin 1 (Masked Diffusion Language Model) implementation.
//!
//! Native implementation of the LLaDA bidirectional masked diffusion transformer
//! (used by `GSAI-ML/LLaDA-8B-Base`, `GSAI-ML/LLaDA-8B-Instruct`, `GSAI-ML/LLaDA-1.5`,
//! and Hanzo Jin 1) with Fast-dLLM Prefix & Dual Block KV-Caching and modernized
//! parallel confidence-threshold unmasking.
//!
//! Weight layout matches the published Hugging Face `LLaDAModelLM` checkpoints directly
//! (`model.transformer.{wte, blocks.N.{attn_norm, q_proj, k_proj, v_proj, attn_out,
//! ff_norm, ff_proj, up_proj, ff_out}, ln_f, ff_out}`):
//!
//! - Bidirectional (non-causal) multi-head / grouped-query self-attention
//! - Pre-norm RMSNorm (`attn_norm`, `ff_norm`, `ln_f`)
//! - NeoX half-split Rotary Position Embeddings (`rope_full_precision`) with arbitrary
//!   start offset for cached active-block attention
//! - Split SwiGLU feed-forward network (`silu(ff_proj(x)) * up_proj(x)` -> `ff_out`)
//! - Untied output projection (`model.transformer.ff_out`, optional `weight_tying`)
//! - Fast-dLLM `BlockKvCache` supporting `CacheMode::{None, Prefix, Dual}`
//! - Semi-autoregressive block unmasking with optional confidence-threshold parallel
//!   decoding, exact `f64` Gumbel-max temperature sampling, and early EOS-block stopping
//!
//! References:
//! - LLaDA: "Large Language Diffusion Models" (<https://arxiv.org/abs/2502.09992>)
//! - LLaDA 1.5: "Variance-Reduced Preference Optimization for Large Language Diffusion Models"
//!   (<https://arxiv.org/abs/2505.19223>)
//! - Fast-dLLM: "Training-free Acceleration of Diffusion LLM by Enabling KV Cache and
//!   Parallel Decoding" (<https://arxiv.org/abs/2505.22618>)

use super::with_tracing::{linear_b, Embedding, Linear, RmsNorm};
use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_nn::VarBuilder;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::Arc;

fn default_mlp_ratio() -> usize {
    4
}

fn default_max_sequence_length() -> usize {
    4096
}

fn default_rms_norm_eps() -> f64 {
    1e-5
}

fn default_rope_theta() -> f64 {
    500_000.0
}

fn default_rope_full_precision() -> bool {
    true
}

fn default_mask_token_id() -> u32 {
    126_336
}

fn default_eos_token_id() -> u32 {
    126_081
}

/// Configuration for LLaDA / Jin 1 masked diffusion models.
///
/// Deserializes directly from OLMo/LLaDA `config.json` files shipped with
/// `GSAI-ML/LLaDA-8B-Base`, `GSAI-ML/LLaDA-8B-Instruct`, and `GSAI-ML/LLaDA-1.5`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub d_model: usize,
    pub n_heads: usize,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    pub n_layers: usize,
    #[serde(default)]
    pub mlp_hidden_size: Option<usize>,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub embedding_size: Option<usize>,
    #[serde(default = "default_max_sequence_length")]
    pub max_sequence_length: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_full_precision")]
    pub rope_full_precision: bool,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub include_bias: bool,
    #[serde(default)]
    pub include_qkv_bias: bool,
    #[serde(default)]
    pub weight_tying: bool,
    #[serde(default)]
    pub scale_logits: bool,
}

impl Config {
    /// Preset matching `GSAI-ML/LLaDA-8B-Base`, `GSAI-ML/LLaDA-8B-Instruct`,
    /// and `GSAI-ML/LLaDA-1.5`.
    pub fn llada_8b() -> Self {
        Self {
            d_model: 4096,
            n_heads: 32,
            n_kv_heads: Some(32),
            n_layers: 32,
            mlp_hidden_size: Some(12_288),
            mlp_ratio: 4,
            vocab_size: 126_464,
            embedding_size: Some(126_464),
            max_sequence_length: 4096,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            rope_full_precision: true,
            mask_token_id: 126_336,
            eos_token_id: 126_081,
            include_bias: false,
            include_qkv_bias: false,
            weight_tying: false,
            scale_logits: false,
        }
    }

    /// Alias for [`Config::llada_8b`] (Hanzo Jin 1 8B architecture).
    pub fn jin1_8b() -> Self {
        Self::llada_8b()
    }

    /// Tiny configuration for fast CPU unit and integration tests.
    ///
    /// Uses grouped-query attention (`n_heads = 4`, `n_kv_heads = 2`) so both GQA
    /// expansion and multi-layer block KV caching are exercised.
    pub fn tiny_for_test() -> Self {
        Self {
            d_model: 64,
            n_heads: 4,
            n_kv_heads: Some(2),
            n_layers: 2,
            mlp_hidden_size: Some(128),
            mlp_ratio: 4,
            vocab_size: 256,
            embedding_size: Some(256),
            max_sequence_length: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_full_precision: true,
            mask_token_id: 255,
            eos_token_id: 254,
            include_bias: false,
            include_qkv_bias: false,
            weight_tying: false,
            scale_logits: false,
        }
    }

    /// Number of key/value heads (defaults to `n_heads` when `n_kv_heads` is absent).
    pub fn effective_n_kv_heads(&self) -> usize {
        self.n_kv_heads.unwrap_or(self.n_heads)
    }

    /// Embedding table / output projection row count (defaults to `vocab_size`).
    pub fn effective_embedding_size(&self) -> usize {
        self.embedding_size.unwrap_or(self.vocab_size)
    }

    /// Intermediate SwiGLU dimension (defaults to `d_model * mlp_ratio`).
    pub fn effective_mlp_hidden_size(&self) -> usize {
        self.mlp_hidden_size
            .unwrap_or(self.d_model * self.mlp_ratio)
    }

    /// Per-head dimension (`d_model / n_heads`).
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.n_heads == 0 || self.n_layers == 0 {
            hanzo_ml::bail!(
                "invalid LLaDA config: d_model ({}), n_heads ({}), and n_layers ({}) must be > 0",
                self.d_model,
                self.n_heads,
                self.n_layers
            );
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            hanzo_ml::bail!(
                "invalid LLaDA config: d_model ({}) must be divisible by n_heads ({})",
                self.d_model,
                self.n_heads
            );
        }
        let head_dim = self.head_dim();
        if !head_dim.is_multiple_of(2) {
            hanzo_ml::bail!("invalid LLaDA config: head_dim ({head_dim}) must be even for RoPE");
        }
        let n_kv = self.effective_n_kv_heads();
        if n_kv == 0 || !self.n_heads.is_multiple_of(n_kv) {
            hanzo_ml::bail!(
                "invalid LLaDA config: n_heads ({}) must be divisible by n_kv_heads ({n_kv})",
                self.n_heads
            );
        }
        if self.vocab_size == 0 || self.effective_embedding_size() < self.vocab_size {
            hanzo_ml::bail!(
                "invalid LLaDA config: embedding_size ({}) must be >= vocab_size ({})",
                self.effective_embedding_size(),
                self.vocab_size
            );
        }
        if self.max_sequence_length == 0 {
            hanzo_ml::bail!("invalid LLaDA config: max_sequence_length must be > 0");
        }
        Ok(())
    }
}

/// Fast-dLLM KV-cache mode for semi-autoregressive block diffusion decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheMode {
    /// Full-sequence bidirectional forward on every step (reference baseline, exact
    /// parity with `GSAI-ML/LLaDA` `modeling_llada.py`).
    None,
    /// Fast-dLLM Prefix KV-cache: caches `[0..block_start)` and forwards only the
    /// active block `[block_start..block_end)` attending to `[prefix_kv, active_kv]`.
    Prefix,
    /// Fast-dLLM Dual KV-cache: caches both prefix `[0..block_start)` and suffix
    /// `[block_end..total_len)`, forwarding only the active block attending to
    /// `[prefix_kv, active_kv, suffix_kv]`.
    #[default]
    Dual,
}

/// Per-layer prefix and suffix K/V cache for Fast-dLLM bidirectional block attention.
///
/// Keys are stored post-RoPE at their absolute sequence positions so active-block
/// queries rotated at `[block_start..block_end)` attend with exact relative distances.
#[derive(Debug, Clone)]
pub struct BlockKvCache {
    prefix: Vec<Option<(Tensor, Tensor)>>,
    suffix: Vec<Option<(Tensor, Tensor)>>,
    block_start: usize,
    block_end: usize,
    total_len: usize,
}

impl BlockKvCache {
    /// Create an empty block KV-cache sized for `n_layers` transformer blocks.
    pub fn new(n_layers: usize) -> Self {
        Self {
            prefix: vec![None; n_layers],
            suffix: vec![None; n_layers],
            block_start: 0,
            block_end: 0,
            total_len: 0,
        }
    }

    /// Clear all cached prefix and suffix K/V tensors.
    pub fn clear(&mut self) {
        for slot in &mut self.prefix {
            *slot = None;
        }
        for slot in &mut self.suffix {
            *slot = None;
        }
        self.block_start = 0;
        self.block_end = 0;
        self.total_len = 0;
    }

    /// Number of transformer layers tracked by this cache.
    pub fn n_layers(&self) -> usize {
        self.prefix.len()
    }

    /// Number of cached prefix tokens (`block_start`), or `0` if empty.
    pub fn prefix_len(&self) -> usize {
        self.prefix
            .first()
            .and_then(|kv| kv.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }

    /// Number of cached suffix tokens (`total_len - block_end`), or `0` if empty.
    pub fn suffix_len(&self) -> usize {
        self.suffix
            .first()
            .and_then(|kv| kv.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }

    /// Active block range `(block_start, block_end)` associated with the cached entries.
    pub fn block_range(&self) -> (usize, usize) {
        (self.block_start, self.block_end)
    }

    /// Total sequence length from the most recent prefill pass.
    pub fn total_len(&self) -> usize {
        self.total_len
    }

    /// Inspect cached prefix `(K, V)` tensors for a specific layer.
    pub fn layer_prefix(&self, layer: usize) -> Option<&(Tensor, Tensor)> {
        self.prefix.get(layer).and_then(|kv| kv.as_ref())
    }

    /// Inspect cached suffix `(K, V)` tensors for a specific layer.
    pub fn layer_suffix(&self, layer: usize) -> Option<&(Tensor, Tensor)> {
        self.suffix.get(layer).and_then(|kv| kv.as_ref())
    }
}

/// Remasking confidence heuristic used to choose which masked positions commit each step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Remasking {
    /// Unmask positions with highest softmax probability for the predicted token.
    #[default]
    LowConfidence,
    /// Unmask positions in uniform random order.
    Random,
}

/// Parameters controlling semi-autoregressive masked diffusion generation.
#[derive(Debug, Clone)]
pub struct GenParams {
    /// Total number of tokens to generate after the prompt.
    pub gen_length: usize,
    /// Maximum total diffusion denoising steps across all blocks.
    pub steps: usize,
    /// Number of tokens per semi-autoregressive block.
    pub block_length: usize,
    /// Gumbel-max sampling temperature (`<= 0.0` for deterministic greedy decoding).
    pub temperature: f32,
    /// Remasking strategy (`LowConfidence` or `Random`).
    pub remasking: Remasking,
    /// Fast-dLLM KV-cache mode (`None`, `Prefix`, or `Dual`).
    pub cache_mode: CacheMode,
    /// Optional confidence threshold `tau` in `(0, 1]` for parallel unmasking.
    ///
    /// When `Some(tau)`, all masked positions in the active block whose predicted
    /// token confidence is `>= tau` are unmasked simultaneously (always unmasking at
    /// least `max(schedule[step], 1)` tokens to guarantee forward progress), and any
    /// remaining steps in the block are skipped once all positions are unmasked.
    pub confidence_threshold: Option<f32>,
    /// Stop advancing to subsequent blocks once an EOS/EOT token is committed inside
    /// a completed block.
    pub stop_on_eos_block: bool,
    /// Additional EOS/EOT token IDs checked alongside `Config::eos_token_id` when
    /// `stop_on_eos_block` is enabled (e.g. `<|eot_id|>` = `126348`).
    pub extra_eos_token_ids: Vec<u32>,
    /// Optional deterministic RNG seed for Gumbel-max noise and random remasking.
    pub seed: Option<u64>,
    /// Prevent sampling `Config::mask_token_id` by masking its logit to `-inf`.
    pub forbid_mask_token: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            gen_length: 128,
            steps: 128,
            block_length: 32,
            temperature: 0.0,
            remasking: Remasking::LowConfidence,
            cache_mode: CacheMode::Dual,
            confidence_threshold: None,
            stop_on_eos_block: true,
            extra_eos_token_ids: Vec::new(),
            seed: None,
            forbid_mask_token: true,
        }
    }
}

/// Telemetry returned alongside generated tokens from [`LLaDA::generate`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenStats {
    /// Actual number of model denoising steps executed.
    pub steps_executed: usize,
    /// Maximum scheduled steps (`GenParams::steps`).
    pub max_steps: usize,
    /// Number of generated tokens returned.
    pub tokens_generated: usize,
    /// Effective throughput in tokens unmasked per executed diffusion step.
    pub tokens_per_step: f32,
    /// KV-cache mode used during generation.
    pub cache_mode: CacheMode,
    /// Whether generation halted before the final block due to `stop_on_eos_block`.
    pub early_stopped: bool,
}

/// Compute the linear per-step unmasking schedule for `mask_count` tokens over `steps`.
///
/// Mirrors `get_num_transfer_tokens` from `GSAI-ML/LLaDA`: distributes `mask_count / steps`
/// evenly across steps and adds `+1` to the first `mask_count % steps` steps so the sum
/// equals `mask_count`.
pub fn num_transfer_tokens(mask_count: usize, steps: usize) -> Vec<usize> {
    if steps == 0 || mask_count == 0 {
        return Vec::new();
    }
    let base = mask_count / steps;
    let rem = mask_count % steps;
    (0..steps).map(|i| base + usize::from(i < rem)).collect()
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    max_seq_len: usize,
    full_precision: bool,
}

impl RotaryEmbedding {
    fn new(cfg: &Config, device: &Device) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let max_seq_len = cfg.max_sequence_length;
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / (cfg.rope_theta.powf(i as f64 / head_dim as f64) as f32))
            .collect();
        let half_dim = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, half_dim), device)?;
        let pos = Tensor::arange(0u32, max_seq_len as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = pos.matmul(&inv_freq)?;
        let cos = freqs.cos()?.contiguous()?;
        let sin = freqs.sin()?.contiguous()?;
        Ok(Self {
            cos,
            sin,
            max_seq_len,
            full_precision: cfg.rope_full_precision,
        })
    }

    fn apply_qk(&self, q: &Tensor, k: &Tensor, rope_offset: usize) -> Result<(Tensor, Tensor)> {
        let (_b, _h, seq_len, _d) = q.dims4()?;
        let end = rope_offset + seq_len;
        if end > self.max_seq_len {
            hanzo_ml::bail!(
                "LLaDA RoPE range [{rope_offset}..{end}) exceeds max_sequence_length ({})",
                self.max_seq_len
            );
        }
        let in_dtype = q.dtype();
        let cos = self.cos.narrow(0, rope_offset, seq_len)?.contiguous()?;
        let sin = self.sin.narrow(0, rope_offset, seq_len)?.contiguous()?;
        if self.full_precision || in_dtype == DType::F32 {
            let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
            let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
            let q_rot = hanzo_nn::rotary_emb::rope(&q_f32, &cos, &sin)?.to_dtype(in_dtype)?;
            let k_rot = hanzo_nn::rotary_emb::rope(&k_f32, &cos, &sin)?.to_dtype(in_dtype)?;
            Ok((q_rot, k_rot))
        } else {
            let cos = cos.to_dtype(in_dtype)?.contiguous()?;
            let sin = sin.to_dtype(in_dtype)?.contiguous()?;
            let q_rot = hanzo_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
            let k_rot = hanzo_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
            Ok((q_rot, k_rot))
        }
    }
}

#[derive(Debug, Clone)]
struct LLaDABlock {
    attn_norm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    attn_out: Linear,
    ff_norm: RmsNorm,
    ff_proj: Linear,
    up_proj: Linear,
    ff_out: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    n_kv_groups: usize,
    head_dim: usize,
    d_model: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    span_attn: tracing::Span,
    span_mlp: tracing::Span,
}

impl LLaDABlock {
    fn new(cfg: &Config, rotary_emb: Arc<RotaryEmbedding>, vb: VarBuilder) -> Result<Self> {
        let d_model = cfg.d_model;
        let n_heads = cfg.n_heads;
        let n_kv_heads = cfg.effective_n_kv_heads();
        let head_dim = cfg.head_dim();
        let kv_dim = n_kv_heads * head_dim;
        let mlp_hidden = cfg.effective_mlp_hidden_size();
        let qkv_bias = cfg.include_bias || cfg.include_qkv_bias;
        let lin_bias = cfg.include_bias;

        let attn_norm = RmsNorm::new(d_model, cfg.rms_norm_eps, vb.pp("attn_norm"))?;
        let q_proj = linear_b(d_model, d_model, qkv_bias, vb.pp("q_proj"))?;
        let k_proj = linear_b(d_model, kv_dim, qkv_bias, vb.pp("k_proj"))?;
        let v_proj = linear_b(d_model, kv_dim, qkv_bias, vb.pp("v_proj"))?;
        let attn_out = linear_b(d_model, d_model, lin_bias, vb.pp("attn_out"))?;

        let ff_norm = RmsNorm::new(d_model, cfg.rms_norm_eps, vb.pp("ff_norm"))?;
        let ff_proj = linear_b(d_model, mlp_hidden, lin_bias, vb.pp("ff_proj"))?;
        let up_proj = linear_b(d_model, mlp_hidden, lin_bias, vb.pp("up_proj"))?;
        let ff_out = linear_b(mlp_hidden, d_model, lin_bias, vb.pp("ff_out"))?;

        Ok(Self {
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            attn_out,
            ff_norm,
            ff_proj,
            up_proj,
            ff_out,
            n_heads,
            n_kv_heads,
            n_kv_groups: n_heads / n_kv_heads,
            head_dim,
            d_model,
            rotary_emb,
            span_attn: tracing::span!(tracing::Level::TRACE, "llada-attn"),
            span_mlp: tracing::span!(tracing::Level::TRACE, "llada-mlp"),
        })
    }

    /// Run one bidirectional transformer layer.
    ///
    /// - `rope_offset`: absolute position index of token 0 in `xs`.
    /// - `cached_prefix`: optional pre-rotated `(K, V)` for `[0..block_start)`.
    /// - `cached_suffix`: optional pre-rotated `(K, V)` for `[block_end..total_len)`.
    /// - Returns `(output_hidden, (post_rope_k, v))` for `xs` so callers can populate
    ///   [`BlockKvCache`] slices on prefill passes without recomputing projections.
    fn forward(
        &self,
        xs: &Tensor,
        rope_offset: usize,
        cached_prefix: Option<&(Tensor, Tensor)>,
        cached_suffix: Option<&(Tensor, Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let (b_sz, q_len, _) = xs.dims3()?;

        let (attn_out, active_kv) = {
            let _enter = self.span_attn.enter();
            let h = self.attn_norm.forward(xs)?;

            let q = self
                .q_proj
                .forward(&h)?
                .reshape((b_sz, q_len, self.n_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = self
                .k_proj
                .forward(&h)?
                .reshape((b_sz, q_len, self.n_kv_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = self
                .v_proj
                .forward(&h)?
                .reshape((b_sz, q_len, self.n_kv_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;

            let (q, k) = self.rotary_emb.apply_qk(&q, &k, rope_offset)?;
            let active_kv = (k.clone(), v.clone());

            let (k_full, v_full) = match (cached_prefix, cached_suffix) {
                (None, None) => (k, v),
                (Some((pk, pv)), None) => (
                    Tensor::cat(&[pk, &k], 2)?.contiguous()?,
                    Tensor::cat(&[pv, &v], 2)?.contiguous()?,
                ),
                (None, Some((sk, sv))) => (
                    Tensor::cat(&[&k, sk], 2)?.contiguous()?,
                    Tensor::cat(&[&v, sv], 2)?.contiguous()?,
                ),
                (Some((pk, pv)), Some((sk, sv))) => (
                    Tensor::cat(&[pk, &k, sk], 2)?.contiguous()?,
                    Tensor::cat(&[pv, &v, sv], 2)?.contiguous()?,
                ),
            };

            let k_full = crate::utils::repeat_kv(k_full, self.n_kv_groups)?.contiguous()?;
            let v_full = crate::utils::repeat_kv(v_full, self.n_kv_groups)?.contiguous()?;

            // Bidirectional scaled dot-product attention (no causal mask).
            let in_dtype = q.dtype();
            let q_f32 = q.to_dtype(DType::F32)?;
            let k_f32 = k_full.to_dtype(DType::F32)?;
            let v_f32 = v_full.to_dtype(DType::F32)?;
            let scale = 1.0f64 / (self.head_dim as f64).sqrt();
            let scores = (q_f32.matmul(&k_f32.transpose(2, 3)?.contiguous()?)? * scale)?;
            let probs = hanzo_nn::ops::softmax_last_dim(&scores)?;
            let att = probs
                .matmul(&v_f32.contiguous()?)?
                .to_dtype(in_dtype)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, q_len, self.d_model))?;
            (self.attn_out.forward(&att)?, active_kv)
        };

        let x = (xs + attn_out)?;

        let mlp_out = {
            let _enter = self.span_mlp.enter();
            let h = self.ff_norm.forward(&x)?;
            let gate = hanzo_nn::ops::silu(&self.ff_proj.forward(&h)?)?;
            let up = self.up_proj.forward(&h)?;
            self.ff_out.forward(&(gate * up)?)?
        };

        Ok(((x + mlp_out)?, active_kv))
    }
}

/// Native LLaDA / Jin 1 bidirectional masked diffusion language model.
#[derive(Debug, Clone)]
pub struct LLaDA {
    wte: Embedding,
    blocks: Vec<LLaDABlock>,
    ln_f: RmsNorm,
    ff_out: Linear,
    config: Config,
    device: Device,
}

/// Alias matching other `hanzo_transformers::models::*` modules.
pub type Model = LLaDA;

impl LLaDA {
    /// Load a LLaDA / Jin 1 model from a `VarBuilder` rooted at the HF checkpoint
    /// (`model.transformer.{wte, blocks.N.*, ln_f, ff_out}`).
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        cfg.validate()?;
        let device = vb.device().clone();
        let t_vb = vb.pp("model").pp("transformer");
        let emb_size = cfg.effective_embedding_size();

        let wte = Embedding::new(emb_size, cfg.d_model, t_vb.pp("wte"))?;
        let rotary_emb = Arc::new(RotaryEmbedding::new(cfg, &device)?);

        let blocks_vb = t_vb.pp("blocks");
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for layer_idx in 0..cfg.n_layers {
            blocks.push(LLaDABlock::new(
                cfg,
                Arc::clone(&rotary_emb),
                blocks_vb.pp(layer_idx),
            )?);
        }

        let ln_f = RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, t_vb.pp("ln_f"))?;
        let ff_out = if cfg.weight_tying {
            Linear::from_weights(wte.embeddings().clone(), None)
        } else {
            linear_b(cfg.d_model, emb_size, cfg.include_bias, t_vb.pp("ff_out"))?
        };

        Ok(Self {
            wte,
            blocks,
            ln_f,
            ff_out,
            config: cfg.clone(),
            device,
        })
    }

    /// Reference to the model configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Device on which the model parameters reside.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Allocate an empty [`BlockKvCache`] sized for this model's layer count.
    pub fn new_kv_cache(&self) -> BlockKvCache {
        BlockKvCache::new(self.blocks.len())
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let h = self.ln_f.forward(hidden)?;
        let logits = self.ff_out.forward(&h)?;
        if self.config.scale_logits {
            logits * (1.0f64 / (self.config.d_model as f64).sqrt())
        } else {
            Ok(logits)
        }
    }

    /// Full-sequence bidirectional forward pass with no KV caching (`CacheMode::None`).
    ///
    /// Expects `input_ids` of shape `(batch, seq_len)` and returns logits of shape
    /// `(batch, seq_len, embedding_size)`.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut x = self.wte.forward(input_ids)?;
        for block in &self.blocks {
            let (next_x, _kv) = block.forward(&x, 0, None, None)?;
            x = next_x;
        }
        self.project_logits(&x)
    }

    /// Run a full bidirectional forward pass over `input_ids` while populating `cache`
    /// with prefix `[0..block_start)` K/V tensors (and suffix `[block_end..seq_len)`
    /// K/V tensors when `mode == CacheMode::Dual`).
    ///
    /// Returns full-sequence logits of shape `(batch, seq_len, embedding_size)` so
    /// step 0 of a block reuses this prefill pass with zero wasted compute.
    pub fn forward_prefill_cache(
        &self,
        input_ids: &Tensor,
        block_start: usize,
        block_end: usize,
        mode: CacheMode,
        cache: &mut BlockKvCache,
    ) -> Result<Tensor> {
        let (_b_sz, seq_len) = input_ids.dims2()?;
        if block_start > block_end || block_end > seq_len {
            hanzo_ml::bail!(
                "invalid block range [{block_start}..{block_end}) for sequence length {seq_len}"
            );
        }
        if cache.n_layers() != self.blocks.len() {
            hanzo_ml::bail!(
                "BlockKvCache layer count ({}) does not match model n_layers ({})",
                cache.n_layers(),
                self.blocks.len()
            );
        }

        cache.clear();
        cache.block_start = block_start;
        cache.block_end = block_end;
        cache.total_len = seq_len;

        let mut x = self.wte.forward(input_ids)?;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (next_x, (k, v)) = block.forward(&x, 0, None, None)?;
            if mode != CacheMode::None && block_start > 0 {
                let pk = k.narrow(2, 0, block_start)?.contiguous()?;
                let pv = v.narrow(2, 0, block_start)?.contiguous()?;
                cache.prefix[layer_idx] = Some((pk, pv));
            }
            if mode == CacheMode::Dual && block_end < seq_len {
                let suffix_len = seq_len - block_end;
                let sk = k.narrow(2, block_end, suffix_len)?.contiguous()?;
                let sv = v.narrow(2, block_end, suffix_len)?.contiguous()?;
                cache.suffix[layer_idx] = Some((sk, sv));
            }
            x = next_x;
        }
        self.project_logits(&x)
    }

    /// Forward ONLY the active block tokens `block_ids` with RoPE starting at
    /// `rope_offset`, attending bidirectionally over `[prefix_kv?, active_kv, suffix_kv?]`.
    ///
    /// Expects `block_ids` of shape `(batch, block_len)` and returns logits of shape
    /// `(batch, block_len, embedding_size)`.
    pub fn forward_block_cached(
        &self,
        block_ids: &Tensor,
        rope_offset: usize,
        cache: &BlockKvCache,
    ) -> Result<Tensor> {
        if cache.n_layers() != self.blocks.len() {
            hanzo_ml::bail!(
                "BlockKvCache layer count ({}) does not match model n_layers ({})",
                cache.n_layers(),
                self.blocks.len()
            );
        }
        let mut x = self.wte.forward(block_ids)?;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let prefix = cache.layer_prefix(layer_idx);
            let suffix = cache.layer_suffix(layer_idx);
            let (next_x, _kv) = block.forward(&x, rope_offset, prefix, suffix)?;
            x = next_x;
        }
        self.project_logits(&x)
    }

    /// Semi-autoregressive masked diffusion generation with Fast-dLLM KV caching,
    /// confidence-threshold parallel unmasking, exact `f64` Gumbel-max sampling,
    /// and early EOS-block stopping.
    ///
    /// Returns `(generated_tokens, stats)` where `generated_tokens` excludes `prompt`.
    pub fn generate(&self, prompt: &[u32], params: &GenParams) -> Result<(Vec<u32>, GenStats)> {
        if params.gen_length == 0 {
            return Ok((
                Vec::new(),
                GenStats {
                    steps_executed: 0,
                    max_steps: 0,
                    tokens_generated: 0,
                    tokens_per_step: 0.0,
                    cache_mode: params.cache_mode,
                    early_stopped: false,
                },
            ));
        }
        if params.block_length == 0 {
            hanzo_ml::bail!("LLaDA generate: block_length must be > 0");
        }
        if params.steps == 0 {
            hanzo_ml::bail!("LLaDA generate: steps must be > 0");
        }

        let prompt_len = prompt.len();
        let total_len = prompt_len + params.gen_length;
        if total_len > self.config.max_sequence_length {
            hanzo_ml::bail!(
                "LLaDA generate: prompt_len ({prompt_len}) + gen_length ({}) = {total_len} \
                 exceeds max_sequence_length ({})",
                params.gen_length,
                self.config.max_sequence_length
            );
        }

        let num_blocks = params.gen_length.div_ceil(params.block_length);
        if params.steps < num_blocks {
            hanzo_ml::bail!(
                "LLaDA generate: steps ({}) must be >= num_blocks ({num_blocks})",
                params.steps
            );
        }

        let steps_per_block = num_transfer_tokens(params.steps, num_blocks);
        let mask_id = self.config.mask_token_id;
        let eos_id = self.config.eos_token_id;
        let vocab_limit = self.config.vocab_size;

        let mut seq = Vec::with_capacity(total_len);
        seq.extend_from_slice(prompt);
        seq.resize(total_len, mask_id);

        let mut rng = match params.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_rng(&mut rand::rng()),
        };

        let mut cache = self.new_kv_cache();
        let mut steps_executed = 0usize;
        let mut early_stopped = false;
        let mut completed_end = total_len;

        for (block_idx, &block_steps) in steps_per_block.iter().enumerate() {
            let block_start = prompt_len + block_idx * params.block_length;
            let block_end = (block_start + params.block_length).min(total_len);
            let block_len = block_end - block_start;
            let schedule = num_transfer_tokens(block_len, block_steps);

            for (step_idx, &k_sched) in schedule.iter().enumerate() {
                let remaining_positions: Vec<usize> = (0..block_len)
                    .filter(|&offset| seq[block_start + offset] == mask_id)
                    .collect();
                if remaining_positions.is_empty() {
                    break;
                }

                let block_logits = match params.cache_mode {
                    CacheMode::None => {
                        let input = Tensor::from_slice(&seq, (1, total_len), &self.device)?;
                        let full_logits = self.forward(&input)?;
                        full_logits.narrow(1, block_start, block_len)?
                    }
                    CacheMode::Prefix => {
                        if step_idx == 0 {
                            let input = Tensor::from_slice(
                                &seq[..block_end],
                                (1, block_end),
                                &self.device,
                            )?;
                            let prefill_logits = self.forward_prefill_cache(
                                &input,
                                block_start,
                                block_end,
                                CacheMode::Prefix,
                                &mut cache,
                            )?;
                            prefill_logits.narrow(1, block_start, block_len)?
                        } else {
                            let block_input = Tensor::from_slice(
                                &seq[block_start..block_end],
                                (1, block_len),
                                &self.device,
                            )?;
                            self.forward_block_cached(&block_input, block_start, &cache)?
                        }
                    }
                    CacheMode::Dual => {
                        if step_idx == 0 {
                            let input = Tensor::from_slice(&seq, (1, total_len), &self.device)?;
                            let prefill_logits = self.forward_prefill_cache(
                                &input,
                                block_start,
                                block_end,
                                CacheMode::Dual,
                                &mut cache,
                            )?;
                            prefill_logits.narrow(1, block_start, block_len)?
                        } else {
                            let block_input = Tensor::from_slice(
                                &seq[block_start..block_end],
                                (1, block_len),
                                &self.device,
                            )?;
                            self.forward_block_cached(&block_input, block_start, &cache)?
                        }
                    }
                };
                steps_executed += 1;

                let (_, _, logits_vocab) = block_logits.dims3()?;
                let sample_vocab = logits_vocab.min(vocab_limit);
                let flat_logits = block_logits
                    .squeeze(0)?
                    .to_dtype(DType::F32)?
                    .contiguous()?
                    .to_vec2::<f32>()?;

                // Score each still-masked position in the active block.
                let mut candidates: Vec<(usize, u32, f32)> =
                    Vec::with_capacity(remaining_positions.len());
                for &offset in &remaining_positions {
                    let row = &flat_logits[offset][..sample_vocab];
                    let (token_id, confidence) = sample_token_and_confidence(
                        row,
                        params.temperature,
                        params.remasking,
                        if params.forbid_mask_token {
                            Some(mask_id)
                        } else {
                            None
                        },
                        &mut rng,
                    );
                    candidates.push((offset, token_id, confidence));
                }

                let is_last_step = step_idx + 1 == block_steps;
                let remaining = candidates.len();

                let to_commit: Vec<(usize, u32)> = if is_last_step {
                    candidates
                        .into_iter()
                        .map(|(off, tok, _)| (off, tok))
                        .collect()
                } else if let Some(tau) = params.confidence_threshold {
                    let min_unmask = k_sched.max(1).min(remaining);
                    let above: Vec<(usize, u32)> = candidates
                        .iter()
                        .filter(|(_, _, conf)| *conf >= tau)
                        .map(|&(off, tok, _)| (off, tok))
                        .collect();
                    if above.len() >= min_unmask {
                        above
                    } else {
                        sort_candidates_desc(&mut candidates);
                        candidates
                            .into_iter()
                            .take(min_unmask)
                            .map(|(off, tok, _)| (off, tok))
                            .collect()
                    }
                } else {
                    let k = k_sched.min(remaining);
                    if k == 0 {
                        Vec::new()
                    } else {
                        sort_candidates_desc(&mut candidates);
                        candidates
                            .into_iter()
                            .take(k)
                            .map(|(off, tok, _)| (off, tok))
                            .collect()
                    }
                };

                for (offset, token_id) in to_commit {
                    seq[block_start + offset] = token_id;
                }

                let all_unmasked = (block_start..block_end).all(|pos| seq[pos] != mask_id);
                if all_unmasked {
                    break;
                }
            }

            if params.stop_on_eos_block && block_end < total_len {
                let committed_eos = seq[block_start..block_end]
                    .iter()
                    .any(|&tok| tok == eos_id || params.extra_eos_token_ids.contains(&tok));
                if committed_eos {
                    early_stopped = true;
                    completed_end = block_end;
                    break;
                }
            }
        }

        let generated = seq[prompt_len..completed_end].to_vec();
        let tokens_generated = generated.len();
        let tokens_per_step = if steps_executed > 0 {
            tokens_generated as f32 / steps_executed as f32
        } else {
            0.0
        };

        Ok((
            generated,
            GenStats {
                steps_executed,
                max_steps: params.steps,
                tokens_generated,
                tokens_per_step,
                cache_mode: params.cache_mode,
                early_stopped,
            },
        ))
    }
}

/// Sort `(offset, token_id, confidence)` by descending confidence with deterministic
/// tie-breaking on ascending block offset.
fn sort_candidates_desc(candidates: &mut [(usize, u32, f32)]) {
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
}

/// Sample a token ID and its confidence score for a single masked position.
///
/// Uses exact `f64` Gumbel-max perturbation (`z_i + T * (-ln(-ln(u_i)))`, mathematically
/// identical in argmax to LLaDA's `exp(z_i) / (-ln(u_i))^T` without `exp` overflow) when
/// `temperature > 0.0`, and deterministic argmax when `temperature <= 0.0`.
fn sample_token_and_confidence(
    logits: &[f32],
    temperature: f32,
    remasking: Remasking,
    forbid_token: Option<u32>,
    rng: &mut StdRng,
) -> (u32, f32) {
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut max_raw = f64::NEG_INFINITY;
    let temp = temperature as f64;
    let use_gumbel = temp > 0.0;

    for (idx, &raw) in logits.iter().enumerate() {
        if forbid_token == Some(idx as u32) {
            continue;
        }
        let val = raw as f64;
        if val > max_raw {
            max_raw = val;
        }
        let score = if use_gumbel {
            // Clamp u strictly inside (0, 1) so -ln(-ln(u)) is always finite.
            let u = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
            let gumbel = -(-u.ln()).ln();
            val + temp * gumbel
        } else {
            val
        };
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    let confidence = match remasking {
        Remasking::LowConfidence => {
            if !max_raw.is_finite() {
                0.0
            } else {
                let mut sum_exp = 0.0f64;
                for (idx, &raw) in logits.iter().enumerate() {
                    if forbid_token == Some(idx as u32) {
                        continue;
                    }
                    sum_exp += ((raw as f64) - max_raw).exp();
                }
                let chosen_raw = logits[best_idx] as f64;
                let prob = ((chosen_raw - max_raw).exp()) / sum_exp;
                prob as f32
            }
        }
        Remasking::Random => rng.random::<f32>(),
    };

    (best_idx as u32, confidence)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn num_transfer_tokens_exact_sum() {
        assert_eq!(num_transfer_tokens(8, 4), vec![2, 2, 2, 2]);
        assert_eq!(num_transfer_tokens(10, 4), vec![3, 3, 2, 2]);
        assert_eq!(num_transfer_tokens(4, 8), vec![1, 1, 1, 1, 0, 0, 0, 0]);
        assert!(num_transfer_tokens(0, 4).is_empty());
        assert!(num_transfer_tokens(4, 0).is_empty());
    }

    #[test]
    fn presets_match_llada_8b() {
        let a = Config::llada_8b();
        let b = Config::jin1_8b();
        assert_eq!(a.d_model, 4096);
        assert_eq!(a.n_heads, 32);
        assert_eq!(a.effective_n_kv_heads(), 32);
        assert_eq!(a.n_layers, 32);
        assert_eq!(a.effective_mlp_hidden_size(), 12_288);
        assert_eq!(a.vocab_size, 126_464);
        assert_eq!(a.effective_embedding_size(), 126_464);
        assert_eq!(a.max_sequence_length, 4096);
        assert_eq!(a.mask_token_id, 126_336);
        assert_eq!(a.eos_token_id, 126_081);
        assert!((a.rope_theta - 500_000.0).abs() < 1e-6);
        assert!((a.rms_norm_eps - 1e-5).abs() < 1e-12);
        assert_eq!(a.d_model, b.d_model);
        assert_eq!(a.mask_token_id, b.mask_token_id);
        assert_eq!(a.eos_token_id, b.eos_token_id);
    }

    #[test]
    fn config_validation_rejects_bad_dims() {
        let mut cfg = Config::tiny_for_test();
        cfg.n_heads = 3; // 64 % 3 != 0
        assert!(cfg.validate().is_err());

        let mut cfg2 = Config::tiny_for_test();
        cfg2.n_kv_heads = Some(3); // 4 % 3 != 0
        assert!(cfg2.validate().is_err());
    }
}
