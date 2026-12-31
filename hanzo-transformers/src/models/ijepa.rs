//! I-JEPA and Jin 1 (Saccade-JEPA) native Rust implementation.
//!
//! This module implements the full Jin 1 Joint-Embedding Predictive Architecture:
//!
//! 1. **[`IJepaModel`]** — Vision Transformer context/target encoder compatible with
//!    Hugging Face `transformers.IJepaModel` and the published `facebook/ijepa_vith14_1k`
//!    checkpoint (`embeddings.*`, `encoder.layer.N.*`, `layernorm.*`, no `[CLS]` token).
//!    Supports both full-image encoding ([`IJepaModel::forward`], [`IJepaModel::forward_pooled`])
//!    and sparse masked-context encoding ([`IJepaModel::forward_masked`]).
//! 2. **[`IJepaPredictor`]** — Narrow ViT masked-target latent predictor that projects
//!    context patch latents (`encoder_dim -> predictor_dim`), appends learnable `[MASK]`
//!    tokens with target patch positional embeddings, runs bidirectional transformer
//!    blocks, and projects predicted target latents back to `encoder_dim`.
//! 3. **[`SaccadePredictor`]** — Jin 1 Saccade-JEPA action-conditioned latent transition
//!    head: maps `(z_t, action)` through sinusoidal Fourier pose encoding and pre-LayerNorm
//!    residual MLP blocks to predict `z_hat_{t+1} = z_t + delta`, with built-in
//!    forward/backward [`SaccadePredictor::cycle_consistency_loss`].
//! 4. **[`vicreg_loss`]** & **[`ema_update_params`]** — Native `hanzo_ml::Tensor`
//!    Variance-Invariance-Covariance Regularization (anti-collapse loss) and exponential
//!    moving-average target-encoder parameter update.
//!
//! Attention dispatches through [`crate::utils::bidirectional_sdpa`] and normalization
//! through fused [`hanzo_nn::ops::layer_norm`], accelerating automatically on Metal,
//! ROCm, CUDA/DSL, and CPU without duplicate backend-specific model code.
//!
//! References:
//! - I-JEPA (Assran et al., 2023): <https://arxiv.org/abs/2301.08243>
//! - VICReg (Bardes et al., 2021): <https://arxiv.org/abs/2105.04906>
//! - Checkpoint: <https://huggingface.co/facebook/ijepa_vith14_1k>

use crate::models::with_tracing::{conv2d, layer_norm, linear_b, Conv2d, LayerNorm, Linear};
use crate::utils::bidirectional_sdpa;
use hanzo_ml::{DType, Module, Result, Tensor, Var};
use hanzo_nn::VarBuilder;
use std::f64::consts::PI;

// https://huggingface.co/facebook/ijepa_vith14_1k/blob/main/config.json
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_act: hanzo_nn::Activation,
    pub layer_norm_eps: f64,
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub qkv_bias: bool,
}

impl Config {
    /// ViT-Base/14 (224x224, 256 patches, `head_dim = 64`).
    pub fn vit_base_patch14_224() -> Self {
        Self {
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3072,
            hidden_act: hanzo_nn::Activation::Gelu,
            layer_norm_eps: 1e-6,
            image_size: 224,
            patch_size: 14,
            num_channels: 3,
            qkv_bias: true,
        }
    }

    /// ViT-Huge/14 — the `facebook/ijepa_vith14_1k` reference checkpoint
    /// (224x224, 256 patches, `head_dim = 80`).
    pub fn vit_huge_patch14_224() -> Self {
        Self {
            hidden_size: 1280,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            intermediate_size: 5120,
            hidden_act: hanzo_nn::Activation::Gelu,
            layer_norm_eps: 1e-6,
            image_size: 224,
            patch_size: 14,
            num_channels: 3,
            qkv_bias: true,
        }
    }

    /// Number of non-overlapping patches in the image grid (`(image_size / patch_size)^2`).
    pub fn num_patches(&self) -> usize {
        let grid = self.image_size / self.patch_size;
        grid * grid
    }
}

/// Shared transformer block dimensions used by both [`IJepaModel`] and [`IJepaPredictor`].
#[derive(Debug, Clone, Copy)]
struct BlockConfig {
    hidden_size: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    hidden_act: hanzo_nn::Activation,
    layer_norm_eps: f64,
    qkv_bias: bool,
}

impl From<&Config> for BlockConfig {
    fn from(c: &Config) -> Self {
        Self {
            hidden_size: c.hidden_size,
            num_attention_heads: c.num_attention_heads,
            intermediate_size: c.intermediate_size,
            hidden_act: c.hidden_act,
            layer_norm_eps: c.layer_norm_eps,
            qkv_bias: c.qkv_bias,
        }
    }
}

#[derive(Debug, Clone)]
struct PatchEmbeddings {
    projection: Conv2d,
    num_patches: usize,
}

impl PatchEmbeddings {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let conv_cfg = hanzo_nn::Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let projection = conv2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            conv_cfg,
            vb.pp("projection"),
        )?;
        Ok(Self {
            projection,
            num_patches: cfg.num_patches(),
        })
    }
}

impl Module for PatchEmbeddings {
    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        // (b, c, h, w) -> (b, hidden, gh, gw) -> (b, num_patches, hidden)
        self.projection
            .forward(pixel_values)?
            .flatten_from(2)?
            .transpose(1, 2)
    }
}

#[derive(Debug, Clone)]
struct Embeddings {
    patch_embeddings: PatchEmbeddings,
    position_embeddings: Tensor,
}

impl Embeddings {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let patch_embeddings = PatchEmbeddings::new(cfg, vb.pp("patch_embeddings"))?;
        let position_embeddings = vb.get_with_hints(
            (1, patch_embeddings.num_patches, cfg.hidden_size),
            "position_embeddings",
            hanzo_nn::Init::Randn {
                mean: 0.0,
                stdev: 0.02,
            },
        )?;
        Ok(Self {
            patch_embeddings,
            position_embeddings,
        })
    }
}

impl Module for Embeddings {
    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let embeddings = self.patch_embeddings.forward(pixel_values)?;
        let n = embeddings.dim(1)?;
        let expected = self.position_embeddings.dim(1)?;
        if n != expected {
            hanzo_ml::bail!(
                "I-JEPA patch count {n} does not match the learned position grid {expected}; \
                 pass an image sized to the model's `image_size` (no pos-embed interpolation)"
            )
        }
        embeddings.broadcast_add(&self.position_embeddings)
    }
}

#[derive(Debug, Clone)]
struct SelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl SelfAttention {
    fn new(cfg: &BlockConfig, vb: VarBuilder) -> Result<Self> {
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let all = cfg.num_attention_heads * head_dim;
        let query = linear_b(cfg.hidden_size, all, cfg.qkv_bias, vb.pp("query"))?;
        let key = linear_b(cfg.hidden_size, all, cfg.qkv_bias, vb.pp("key"))?;
        let value = linear_b(cfg.hidden_size, all, cfg.qkv_bias, vb.pp("value"))?;
        Ok(Self {
            query,
            key,
            value,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        })
    }

    fn shape_heads(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, n, _) = xs.dims3()?;
        xs.reshape((b, n, self.num_heads, self.head_dim))?
            .permute((0, 2, 1, 3))?
            .contiguous()
    }
}

impl Module for SelfAttention {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, n, c) = xs.dims3()?;
        let q = self.shape_heads(&self.query.forward(xs)?)?;
        let k = self.shape_heads(&self.key.forward(xs)?)?;
        let v = self.shape_heads(&self.value.forward(xs)?)?;
        let out = bidirectional_sdpa(&q, &k, &v, self.scale)?;
        out.permute((0, 2, 1, 3))?.reshape((b, n, c))
    }
}

#[derive(Debug, Clone)]
struct Attention {
    attention: SelfAttention,
    output: Linear,
}

impl Attention {
    fn new(cfg: &BlockConfig, vb: VarBuilder) -> Result<Self> {
        let attention = SelfAttention::new(cfg, vb.pp("attention"))?;
        let output = linear_b(
            cfg.hidden_size,
            cfg.hidden_size,
            true,
            vb.pp("output").pp("dense"),
        )?;
        Ok(Self { attention, output })
    }
}

impl Module for Attention {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.output.forward(&self.attention.forward(xs)?)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    intermediate: Linear,
    output: Linear,
    act: hanzo_nn::Activation,
}

impl Mlp {
    fn new(cfg: &BlockConfig, vb: VarBuilder) -> Result<Self> {
        let intermediate = linear_b(
            cfg.hidden_size,
            cfg.intermediate_size,
            true,
            vb.pp("intermediate").pp("dense"),
        )?;
        let output = linear_b(
            cfg.intermediate_size,
            cfg.hidden_size,
            true,
            vb.pp("output").pp("dense"),
        )?;
        Ok(Self {
            intermediate,
            output,
            act: cfg.hidden_act,
        })
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.output
            .forward(&self.intermediate.forward(xs)?.apply(&self.act)?)
    }
}

#[derive(Debug, Clone)]
struct Layer {
    attention: Attention,
    mlp: Mlp,
    layernorm_before: LayerNorm,
    layernorm_after: LayerNorm,
}

impl Layer {
    fn new(cfg: &BlockConfig, vb: VarBuilder) -> Result<Self> {
        // In the published checkpoint `intermediate.dense` and `output.dense` are direct
        // children of the layer (no `mlp.` prefix), so the MLP consumes the layer vb.
        let attention = Attention::new(cfg, vb.pp("attention"))?;
        let layernorm_before = layer_norm(
            cfg.hidden_size,
            cfg.layer_norm_eps,
            vb.pp("layernorm_before"),
        )?;
        let layernorm_after = layer_norm(
            cfg.hidden_size,
            cfg.layer_norm_eps,
            vb.pp("layernorm_after"),
        )?;
        let mlp = Mlp::new(cfg, vb)?;
        Ok(Self {
            attention,
            mlp,
            layernorm_before,
            layernorm_after,
        })
    }
}

impl Module for Layer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // Pre-norm attention with residual, then pre-norm MLP with residual.
        let xs = (self
            .attention
            .forward(&self.layernorm_before.forward(xs)?)?
            + xs)?;
        let ys = self.mlp.forward(&self.layernorm_after.forward(&xs)?)?;
        ys + xs
    }
}

/// Gather patch tokens from `xs: (B, N, D)` using `indices` of shape `(K,)` (shared across
/// batch) or `(B, K)` (per-sample) via pure `index_select` so every backend stays fused.
fn gather_patches(xs: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let (b, n, d) = xs.dims3()?;
    match indices.rank() {
        1 => xs.index_select(indices, 1),
        2 => {
            let (ib, k) = indices.dims2()?;
            if ib != b {
                hanzo_ml::bail!("patch indices batch {ib} != input batch {b}");
            }
            if b == 1 {
                return xs.index_select(&indices.squeeze(0)?, 1);
            }
            let offsets: Vec<u32> = (0..b).map(|i| (i * n) as u32).collect();
            let offsets = Tensor::from_vec(offsets, (b, 1), xs.device())?;
            let flat_idx = indices
                .to_dtype(DType::U32)?
                .broadcast_add(&offsets)?
                .reshape(b * k)?;
            xs.contiguous()?
                .reshape((b * n, d))?
                .index_select(&flat_idx, 0)?
                .reshape((b, k, d))
        }
        r => hanzo_ml::bail!("patch indices must have rank 1 or 2, got rank {r}"),
    }
}

/// Gather positional embeddings from `pos_embed: (1, N, D)` for `indices` of shape
/// `(K,)` or `(B, K)`, returning `(1, K, D)` (for 1D) or `(B, K, D)` (for 2D).
fn gather_pos_embed(pos_embed: &Tensor, indices: &Tensor, batch: usize) -> Result<Tensor> {
    let (_one, _n, d) = pos_embed.dims3()?;
    match indices.rank() {
        1 => pos_embed.index_select(indices, 1),
        2 => {
            let (ib, k) = indices.dims2()?;
            if ib != batch {
                hanzo_ml::bail!("position indices batch {ib} != latent batch {batch}");
            }
            let flat_idx = indices.to_dtype(DType::U32)?.reshape(ib * k)?;
            pos_embed
                .squeeze(0)?
                .index_select(&flat_idx, 0)?
                .reshape((ib, k, d))
        }
        r => hanzo_ml::bail!("position indices must have rank 1 or 2, got rank {r}"),
    }
}

#[derive(Debug, Clone)]
pub struct IJepaModel {
    embeddings: Embeddings,
    layers: Vec<Layer>,
    layernorm: LayerNorm,
}

impl IJepaModel {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let block_cfg = BlockConfig::from(cfg);
        let embeddings = Embeddings::new(cfg, vb.pp("embeddings"))?;
        let vb_l = vb.pp("encoder").pp("layer");
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| Layer::new(&block_cfg, vb_l.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let layernorm = layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layernorm"))?;
        Ok(Self {
            embeddings,
            layers,
            layernorm,
        })
    }

    fn encode_tokens(&self, mut xs: Tensor) -> Result<Tensor> {
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        self.layernorm.forward(&xs)
    }

    /// Per-patch `last_hidden_state`, shape `(batch, num_patches, hidden_size)`.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let xs = self.embeddings.forward(pixel_values)?;
        self.encode_tokens(xs)
    }

    /// Sparse context-encoder forward pass over visible patch indices only.
    ///
    /// Computes patch + position embeddings for `pixel_values`, selects only the
    /// `context_indices` (`(num_ctx,)` or `(batch, num_ctx)` of `u32` patch indices),
    /// and runs the transformer blocks exclusively on those visible context patches,
    /// returning `(batch, num_ctx, hidden_size)`.
    pub fn forward_masked(
        &self,
        pixel_values: &Tensor,
        context_indices: &Tensor,
    ) -> Result<Tensor> {
        let xs = self.embeddings.forward(pixel_values)?;
        let xs = gather_patches(&xs, context_indices)?;
        self.encode_tokens(xs)
    }

    /// Mean-pooled image embedding, shape `(batch, hidden_size)`.
    pub fn forward_pooled(&self, pixel_values: &Tensor) -> Result<Tensor> {
        self.forward(pixel_values)?.mean(1)
    }
}

impl Module for IJepaModel {
    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        IJepaModel::forward(self, pixel_values)
    }
}

// ============================================================================
// I-JEPA Masked-Target Latent Predictor
// ============================================================================

/// Configuration for [`IJepaPredictor`], the narrow bidirectional ViT predictor
/// that rolls out masked target patch representations from visible context latents.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct PredictorConfig {
    pub encoder_hidden_size: usize,
    pub predictor_hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_act: hanzo_nn::Activation,
    pub layer_norm_eps: f64,
    pub num_patches: usize,
    pub qkv_bias: bool,
}

impl PredictorConfig {
    /// Narrow 6-layer ViT predictor paired with [`Config::vit_base_patch14_224`]
    /// (`encoder_dim=768 -> predictor_dim=384`, `head_dim=64`, 256 patches).
    pub fn for_vit_base_patch14_224() -> Self {
        Self {
            encoder_hidden_size: 768,
            predictor_hidden_size: 384,
            num_hidden_layers: 6,
            num_attention_heads: 6,
            intermediate_size: 1536,
            hidden_act: hanzo_nn::Activation::Gelu,
            layer_norm_eps: 1e-6,
            num_patches: 256,
            qkv_bias: true,
        }
    }

    /// Narrow 12-layer ViT predictor paired with [`Config::vit_huge_patch14_224`]
    /// (`encoder_dim=1280 -> predictor_dim=384`, `head_dim=64`, 256 patches).
    pub fn for_vit_huge_patch14_224() -> Self {
        Self {
            encoder_hidden_size: 1280,
            predictor_hidden_size: 384,
            num_hidden_layers: 12,
            num_attention_heads: 6,
            intermediate_size: 1536,
            hidden_act: hanzo_nn::Activation::Gelu,
            layer_norm_eps: 1e-6,
            num_patches: 256,
            qkv_bias: true,
        }
    }
}

impl From<&PredictorConfig> for BlockConfig {
    fn from(c: &PredictorConfig) -> Self {
        Self {
            hidden_size: c.predictor_hidden_size,
            num_attention_heads: c.num_attention_heads,
            intermediate_size: c.intermediate_size,
            hidden_act: c.hidden_act,
            layer_norm_eps: c.layer_norm_eps,
            qkv_bias: c.qkv_bias,
        }
    }
}

/// Narrow bidirectional ViT latent predictor for I-JEPA masked-target rollout.
///
/// Weight layout under `vb`:
/// - `predictor_embed.{weight,bias}`: `(predictor_hidden_size, encoder_hidden_size)`
/// - `mask_token`: `(1, 1, predictor_hidden_size)`
/// - `predictor_pos_embed`: `(1, num_patches, predictor_hidden_size)`
/// - `predictor_blocks.N.*`: standard [`Layer`] transformer blocks
/// - `predictor_norm.{weight,bias}`: final LayerNorm in predictor space
/// - `predictor_proj.{weight,bias}`: `(encoder_hidden_size, predictor_hidden_size)`
#[derive(Debug, Clone)]
pub struct IJepaPredictor {
    predictor_embed: Linear,
    mask_token: Tensor,
    predictor_pos_embed: Tensor,
    predictor_blocks: Vec<Layer>,
    predictor_norm: LayerNorm,
    predictor_proj: Linear,
}

impl IJepaPredictor {
    pub fn new(cfg: &PredictorConfig, vb: VarBuilder) -> Result<Self> {
        let block_cfg = BlockConfig::from(cfg);
        let predictor_embed = linear_b(
            cfg.encoder_hidden_size,
            cfg.predictor_hidden_size,
            true,
            vb.pp("predictor_embed"),
        )?;
        let mask_token = vb.get_with_hints(
            (1, 1, cfg.predictor_hidden_size),
            "mask_token",
            hanzo_nn::Init::Randn {
                mean: 0.0,
                stdev: 0.02,
            },
        )?;
        let predictor_pos_embed = vb.get_with_hints(
            (1, cfg.num_patches, cfg.predictor_hidden_size),
            "predictor_pos_embed",
            hanzo_nn::Init::Randn {
                mean: 0.0,
                stdev: 0.02,
            },
        )?;
        let vb_b = vb.pp("predictor_blocks");
        let predictor_blocks = (0..cfg.num_hidden_layers)
            .map(|i| Layer::new(&block_cfg, vb_b.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let predictor_norm = layer_norm(
            cfg.predictor_hidden_size,
            cfg.layer_norm_eps,
            vb.pp("predictor_norm"),
        )?;
        let predictor_proj = linear_b(
            cfg.predictor_hidden_size,
            cfg.encoder_hidden_size,
            true,
            vb.pp("predictor_proj"),
        )?;
        Ok(Self {
            predictor_embed,
            mask_token,
            predictor_pos_embed,
            predictor_blocks,
            predictor_norm,
            predictor_proj,
        })
    }

    /// Predict target-encoder patch latents at `target_indices` conditioned on
    /// `context_latents` at `context_indices`.
    ///
    /// - `context_latents`: `(batch, n_ctx, encoder_hidden_size)`
    /// - `context_indices`: `(n_ctx,)` or `(batch, n_ctx)` of `u32` patch indices in `0..num_patches`
    /// - `target_indices`: `(n_tgt,)` or `(batch, n_tgt)` of `u32` patch indices in `0..num_patches`
    ///
    /// Returns predicted target patch latents of shape `(batch, n_tgt, encoder_hidden_size)`.
    pub fn forward(
        &self,
        context_latents: &Tensor,
        context_indices: &Tensor,
        target_indices: &Tensor,
    ) -> Result<Tensor> {
        let (b, n_ctx, _) = context_latents.dims3()?;
        let n_tgt = match target_indices.rank() {
            1 => target_indices.dim(0)?,
            2 => target_indices.dim(1)?,
            r => hanzo_ml::bail!("target_indices must have rank 1 or 2, got rank {r}"),
        };

        let ctx_pos = gather_pos_embed(&self.predictor_pos_embed, context_indices, b)?;
        let ctx_tokens = self
            .predictor_embed
            .forward(context_latents)?
            .broadcast_add(&ctx_pos)?;

        let tgt_pos = gather_pos_embed(&self.predictor_pos_embed, target_indices, b)?;
        let pred_dim = self.mask_token.dim(2)?;
        let pred_tokens = self
            .mask_token
            .broadcast_as((b, n_tgt, pred_dim))?
            .broadcast_add(&tgt_pos)?;

        let mut xs = Tensor::cat(&[&ctx_tokens, &pred_tokens], 1)?;
        for block in &self.predictor_blocks {
            xs = block.forward(&xs)?;
        }
        let xs = self.predictor_norm.forward(&xs)?;
        let predicted = xs.narrow(1, n_ctx, n_tgt)?.contiguous()?;
        self.predictor_proj.forward(&predicted)
    }
}

// ============================================================================
// Jin 1 Saccade-JEPA Action-Conditioned Predictor
// ============================================================================

/// Configuration for [`SaccadePredictor`] (Jin 1 Saccade-JEPA head).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct SaccadeConfig {
    /// Latent embedding width (`z_t` and `z_hat_{t+1}` dimension).
    pub latent_dim: usize,
    /// Continuous saccade/affine action dimension (e.g., 6 for 2D affine transform).
    pub action_dim: usize,
    /// Number of octave sinusoidal Fourier bands per action coordinate (`2^k * pi`).
    pub num_fourier_bands: usize,
    /// Hidden width of the pre-LayerNorm residual MLP blocks.
    pub hidden_dim: usize,
    /// Number of pre-LayerNorm residual MLP blocks.
    pub num_layers: usize,
    /// LayerNorm epsilon.
    pub layer_norm_eps: f64,
}

impl SaccadeConfig {
    /// Default 6-DoF affine saccade predictor for a given encoder latent dimension.
    pub fn for_latent_dim(latent_dim: usize) -> Self {
        Self {
            latent_dim,
            action_dim: 6,
            num_fourier_bands: 8,
            hidden_dim: latent_dim,
            num_layers: 2,
            layer_norm_eps: 1e-6,
        }
    }

    /// Encoded pose vector dimension: `action_dim * (1 + 2 * num_fourier_bands)`.
    pub fn pose_dim(&self) -> usize {
        self.action_dim * (1 + 2 * self.num_fourier_bands)
    }
}

#[derive(Debug, Clone)]
struct ResidualMlpBlock {
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl ResidualMlpBlock {
    fn new(hidden_dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let norm = layer_norm(hidden_dim, eps, vb.pp("norm"))?;
        let fc1 = linear_b(hidden_dim, hidden_dim * 2, true, vb.pp("fc1"))?;
        let fc2 = linear_b(hidden_dim * 2, hidden_dim, true, vb.pp("fc2"))?;
        Ok(Self { norm, fc1, fc2 })
    }
}

impl Module for ResidualMlpBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.norm.forward(xs)?;
        let h = self.fc1.forward(&h)?.gelu()?;
        let h = self.fc2.forward(&h)?;
        h + xs
    }
}

/// Jin 1 Saccade-JEPA action-conditioned latent predictor.
///
/// Encodes a continuous affine/saccade action with octave sinusoidal Fourier features,
/// concatenates it with the current latent state `z_t`, applies pre-LayerNorm residual
/// MLP blocks, and adds the predicted residual displacement back to `z_t`:
///
/// `z_hat_{t+1} = z_t + f_theta(z_t, fourier(action))`.
#[derive(Debug, Clone)]
pub struct SaccadePredictor {
    action_dim: usize,
    freqs: Option<Tensor>,
    input_proj: Linear,
    blocks: Vec<ResidualMlpBlock>,
    output_norm: LayerNorm,
    output_proj: Linear,
}

impl SaccadePredictor {
    pub fn new(cfg: &SaccadeConfig, vb: VarBuilder) -> Result<Self> {
        let freqs = if cfg.num_fourier_bands > 0 {
            let bands: Vec<f32> = (0..cfg.num_fourier_bands)
                .map(|k| ((1u64 << k) as f64 * PI) as f32)
                .collect();
            Some(
                Tensor::from_vec(bands, (1, 1, cfg.num_fourier_bands), vb.device())?
                    .to_dtype(vb.dtype())?,
            )
        } else {
            None
        };
        let input_proj = linear_b(
            cfg.latent_dim + cfg.pose_dim(),
            cfg.hidden_dim,
            true,
            vb.pp("input_proj"),
        )?;
        let vb_b = vb.pp("blocks");
        let blocks = (0..cfg.num_layers)
            .map(|i| ResidualMlpBlock::new(cfg.hidden_dim, cfg.layer_norm_eps, vb_b.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let output_norm = layer_norm(cfg.hidden_dim, cfg.layer_norm_eps, vb.pp("output_norm"))?;
        let output_proj = linear_b(cfg.hidden_dim, cfg.latent_dim, true, vb.pp("output_proj"))?;
        Ok(Self {
            action_dim: cfg.action_dim,
            freqs,
            input_proj,
            blocks,
            output_norm,
            output_proj,
        })
    }

    fn encode_pose(&self, action: &Tensor) -> Result<Tensor> {
        let (b, ad) = action.dims2()?;
        if ad != self.action_dim {
            hanzo_ml::bail!("saccade action_dim {ad} != expected {}", self.action_dim);
        }
        let Some(freqs) = &self.freqs else {
            return Ok(action.clone());
        };
        let bands = freqs.dim(2)?;
        let freqs = if freqs.dtype() == action.dtype() {
            freqs.clone()
        } else {
            freqs.to_dtype(action.dtype())?
        };
        let scaled = action.unsqueeze(2)?.broadcast_mul(&freqs)?;
        let sin_f = scaled.sin()?.reshape((b, ad * bands))?;
        let cos_f = scaled.cos()?.reshape((b, ad * bands))?;
        Tensor::cat(&[action, &sin_f, &cos_f], 1)
    }

    /// Predict the next latent state `z_hat_{t+1}` of shape `(batch, latent_dim)` given
    /// `z_t: (batch, latent_dim)` and `action: (batch, action_dim)`.
    pub fn forward(&self, z_t: &Tensor, action: &Tensor) -> Result<Tensor> {
        let pose = self.encode_pose(action)?;
        let x = Tensor::cat(&[z_t, &pose], 1)?;
        let mut h = self.input_proj.forward(&x)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        let delta = self.output_proj.forward(&self.output_norm.forward(&h)?)?;
        z_t + delta
    }

    /// Forward/backward cycle-consistency helper:
    /// rolls `z_t` forward with `forward_action`, rolls back with `inverse_action`,
    /// and returns `(z_hat_next, cycle_mse)` where `cycle_mse = mean((z_cyc - z_t)^2)`.
    pub fn cycle_consistency_loss(
        &self,
        z_t: &Tensor,
        forward_action: &Tensor,
        inverse_action: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let z_fwd = self.forward(z_t, forward_action)?;
        let z_cyc = self.forward(&z_fwd, inverse_action)?;
        let cycle_mse = (&z_cyc - z_t)?.sqr()?.mean_all()?;
        Ok((z_fwd, cycle_mse))
    }
}

// ============================================================================
// VICReg Anti-Collapse Loss & EMA Target-Encoder Update
// ============================================================================

/// Decomposed VICReg loss terms (all scalar `F32` tensors).
#[derive(Debug, Clone)]
pub struct VicRegLoss {
    pub total: Tensor,
    pub invariance: Tensor,
    pub variance: Tensor,
    pub covariance: Tensor,
}

fn flatten_embeddings_f32(z: &Tensor) -> Result<(Tensor, usize, usize)> {
    let z = if z.dtype() == DType::F32 {
        z.clone()
    } else {
        z.to_dtype(DType::F32)?
    };
    match z.rank() {
        2 => {
            let (n, d) = z.dims2()?;
            Ok((z, n, d))
        }
        3 => {
            let (b, t, d) = z.dims3()?;
            Ok((z.reshape((b * t, d))?, b * t, d))
        }
        r => hanzo_ml::bail!("vicreg_loss expects rank 2 (N, D) or 3 (B, T, D), got rank {r}"),
    }
}

fn variance_and_covariance(
    z: &Tensor,
    n: usize,
    d: usize,
    eps: f64,
    off_diag_mask: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let denom = n.saturating_sub(1).max(1) as f64;
    let centered = z.broadcast_sub(&z.mean_keepdim(0)?)?;
    let std = ((centered.sqr()?.sum(0)? / denom)? + eps)?.sqrt()?;
    let var_loss = (1.0 - std)?.relu()?.mean_all()?;

    let cov = (centered.t()?.matmul(&centered)? / denom)?;
    let off_diag = (cov * off_diag_mask)?;
    let cov_loss = (off_diag.sqr()?.sum_all()? / (d as f64))?;
    Ok((var_loss, cov_loss))
}

/// Native VICReg (Variance-Invariance-Covariance Regularization) anti-collapse loss.
///
/// Accepts `z_a` and `z_b` of matching shape `(N, D)` (or `(B, T, D)`, flattened to `(B*T, D)`):
/// - **Invariance**: `mean((z_a - z_b)^2)`
/// - **Variance**: `0.5 * (mean(relu(1 - std(z_a))) + mean(relu(1 - std(z_b))))`
/// - **Covariance**: `0.5 * (||off_diag(cov(z_a))||_F^2 / D + ||off_diag(cov(z_b))||_F^2 / D)`
/// - **Total**: `inv_w * invariance + var_w * variance + cov_w * covariance`
pub fn vicreg_loss(
    z_a: &Tensor,
    z_b: &Tensor,
    inv_w: f64,
    var_w: f64,
    cov_w: f64,
    eps: f64,
) -> Result<VicRegLoss> {
    let (za, n_a, d_a) = flatten_embeddings_f32(z_a)?;
    let (zb, n_b, d_b) = flatten_embeddings_f32(z_b)?;
    if n_a != n_b || d_a != d_b {
        hanzo_ml::bail!("vicreg_loss shape mismatch: ({n_a}, {d_a}) vs ({n_b}, {d_b})");
    }
    if n_a < 2 || d_a == 0 {
        hanzo_ml::bail!("vicreg_loss requires N >= 2 and D >= 1, got ({n_a}, {d_a})");
    }

    let invariance = (&za - &zb)?.sqr()?.mean_all()?;
    let eye = Tensor::eye(d_a, DType::F32, za.device())?;
    let off_diag_mask = (1.0 - eye)?;

    let (var_a, cov_a) = variance_and_covariance(&za, n_a, d_a, eps, &off_diag_mask)?;
    let (var_b, cov_b) = variance_and_covariance(&zb, n_b, d_b, eps, &off_diag_mask)?;
    let variance = ((var_a + var_b)? * 0.5)?;
    let covariance = ((cov_a + cov_b)? * 0.5)?;
    let total = (((&invariance * inv_w)? + (&variance * var_w)?)? + (&covariance * cov_w)?)?;

    Ok(VicRegLoss {
        total,
        invariance,
        variance,
        covariance,
    })
}

/// In-place exponential moving average (EMA) update for a JEPA target encoder:
///
/// `target_i <- momentum * target_i + (1 - momentum) * online_i`
///
/// Runs directly on the variables' resident device without detaching/copying to host.
pub fn ema_update_params(target: &[Var], online: &[Var], momentum: f64) -> Result<()> {
    if target.len() != online.len() {
        hanzo_ml::bail!(
            "ema_update_params length mismatch: {} target vars vs {} online vars",
            target.len(),
            online.len()
        );
    }
    if !(0.0..=1.0).contains(&momentum) {
        hanzo_ml::bail!("ema_update_params momentum must be in [0, 1], got {momentum}");
    }
    let alpha = 1.0 - momentum;
    for (t, o) in target.iter().zip(online.iter()) {
        let updated = ((t.as_detached_tensor() * momentum)? + (o.as_detached_tensor() * alpha)?)?;
        t.set(&updated)?;
    }
    Ok(())
}
