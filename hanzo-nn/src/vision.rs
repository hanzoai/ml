//! Vision Transformer (ViT) hot-path primitives for `Zen 6 Nano` (`Qwen3.5-VL`),
//! `Zen 7` (`qwen4_moe_vision`), and `Kai` (`SigLIP`).
//!
//! Provides zero-padding multi-frame / variable-resolution ViT building blocks backed by
//! `hanzo-ml`'s fused Metal DSL, WGPU WGSL, and Rayon-parallel CPU kernels (with automatic
//! differentiable composite fallbacks when autograd is enabled or on non-F32 dtypes):
//! - [`VisionMRoPEConfig`] / [`apply_vision_mrope_qk`]: Interleaved 3D M-RoPE & 2D Vision RoPE.
//! - [`fused_patch_merge_norm`] / [`VisionPatchMerger`]: Fused `m x m` spatial fold + LayerNorm +
//!   projection.
//! - [`vision_varlen_sdpa`]: Single-dispatch block-diagonal `cu_seqlens` packed Vision SDPA.
//! - [`VisionBlockFast`]: Composed ViT transformer block using all three fused primitives.

use crate::{ops, Activation, LayerNorm, Linear, Module};
use hanzo_ml::{DType, Device, Result, Tensor, D};

/// Patch grid dimensions `(t, h, w)` for an image (`t = 1`) or multi-frame video burst.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisionGridThw {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl VisionGridThw {
    pub const fn new(t: usize, h: usize, w: usize) -> Self {
        Self { t, h, w }
    }

    /// Build a `(1, h, w)` patch grid from pixel dimensions, rounded up to a multiple of
    /// `spatial_merge_size`.
    pub const fn from_image_hw(
        height: usize,
        width: usize,
        patch_size: usize,
        spatial_merge_size: usize,
    ) -> Self {
        Self::from_video_thw(1, height, width, 1, patch_size, spatial_merge_size)
    }

    /// Build a `(t, h, w)` patch grid from `(frames, height, width)`.
    pub const fn from_video_thw(
        frames: usize,
        height: usize,
        width: usize,
        temporal_patch_size: usize,
        patch_size: usize,
        spatial_merge_size: usize,
    ) -> Self {
        let tp = if temporal_patch_size == 0 {
            1
        } else {
            temporal_patch_size
        };
        let ps = if patch_size == 0 { 1 } else { patch_size };
        let m = if spatial_merge_size == 0 {
            1
        } else {
            spatial_merge_size
        };
        let t = frames.div_ceil(tp);
        let h = height.div_ceil(ps).div_ceil(m) * m;
        let w = width.div_ceil(ps).div_ceil(m) * m;
        Self { t, h, w }
    }

    pub const fn tokens(self) -> usize {
        self.t * self.h * self.w
    }

    pub const fn merged_tokens(self, spatial_merge_size: usize) -> usize {
        let m = if spatial_merge_size == 0 {
            1
        } else {
            spatial_merge_size
        };
        self.t * (self.h / m) * (self.w / m)
    }
}

/// Build cumulative per-frame sequence boundaries (`cu_seqlens`) with zero padding.
pub fn build_vision_cu_seqlens(grids: &[VisionGridThw]) -> Vec<u32> {
    let total_frames: usize = grids.iter().map(|g| g.t).sum();
    let mut cu = Vec::with_capacity(total_frames + 1);
    cu.push(0u32);
    let mut acc = 0usize;
    for g in grids {
        let area = g.h * g.w;
        for _ in 0..g.t {
            acc += area;
            cu.push(acc as u32);
        }
    }
    cu
}

/// Frequency & axis layout scheme for 2D Vision RoPE and 3D M-RoPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VisionRopeMode {
    /// Interleaved 3D M-RoPE (`[T, H, W, T, H, W, ...]`, e.g. `mrope_section = [11, 11, 10]`).
    Interleaved3D,
    /// Section-contiguous 3D M-RoPE (`[T..., H..., W...]`) over global `inv_freq`.
    Sectioned3D,
    /// 2D Vision RoPE (`[H..., W...]`) with per-axis frequency banks (`Qwen3-VL` / `SigLIP`).
    PerAxis2D,
}

/// Configuration for variable-resolution `[T, H, W]` rotary embedding tables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionMRoPEConfig {
    pub head_dim: usize,
    pub mrope_section: [usize; 3],
    pub mode: VisionRopeMode,
    pub interleaved_pairs: bool,
    pub spatial_merge_size: usize,
    pub theta: f32,
}

impl VisionMRoPEConfig {
    /// 2D Vision RoPE splitting `head_dim / 2` across height and width (`[0, d/4, d/4]`).
    pub const fn rope_2d(head_dim: usize, spatial_merge_size: usize, theta: f32) -> Self {
        let q = head_dim / 4;
        Self {
            head_dim,
            mrope_section: [0, q, head_dim / 2 - q],
            mode: VisionRopeMode::PerAxis2D,
            interleaved_pairs: false,
            spatial_merge_size,
            theta,
        }
    }

    /// Interleaved 3D M-RoPE (e.g. `head_dim = 64`, `mrope_section = [11, 11, 10]`).
    pub const fn mrope_3d_interleaved(
        head_dim: usize,
        mrope_section: [usize; 3],
        spatial_merge_size: usize,
        theta: f32,
    ) -> Self {
        Self {
            head_dim,
            mrope_section,
            mode: VisionRopeMode::Interleaved3D,
            interleaved_pairs: false,
            spatial_merge_size,
            theta,
        }
    }

    /// Build exact host-F32 rotary tables (`[total_tokens, head_dim/2]`) and `cu_seqlens`
    /// without materializing padded grids.
    pub fn build_tables(&self, grids: &[VisionGridThw]) -> Result<VisionMRoPETables> {
        let half = self.head_dim / 2;
        if self.head_dim % 2 != 0 {
            hanzo_ml::bail!("VisionMRoPEConfig: head_dim {} must be even", self.head_dim);
        }
        if self.mrope_section[0] + self.mrope_section[1] + self.mrope_section[2] != half {
            hanzo_ml::bail!(
                "VisionMRoPEConfig: mrope_section {:?} must sum to head_dim/2 ({half})",
                self.mrope_section
            );
        }
        let m = self.spatial_merge_size.max(1);
        let mut slot_axis = vec![0u8; half];
        let mut slot_inv_freq = vec![0.0f32; half];

        match self.mode {
            VisionRopeMode::Interleaved3D => {
                let mut rem = self.mrope_section;
                let mut cursor = 0usize;
                for j in 0..half {
                    let mut picked = 0usize;
                    for step in 0..3 {
                        let ax = (cursor + step) % 3;
                        if rem[ax] > 0 {
                            picked = ax;
                            rem[ax] -= 1;
                            cursor = (ax + 1) % 3;
                            break;
                        }
                    }
                    slot_axis[j] = picked as u8;
                    slot_inv_freq[j] =
                        1.0f32 / self.theta.powf(2.0 * j as f32 / self.head_dim as f32);
                }
            }
            VisionRopeMode::Sectioned3D => {
                let [st, sh, _sw] = self.mrope_section;
                for j in 0..half {
                    slot_axis[j] = if j < st {
                        0
                    } else if j < st + sh {
                        1
                    } else {
                        2
                    };
                    slot_inv_freq[j] =
                        1.0f32 / self.theta.powf(2.0 * j as f32 / self.head_dim as f32);
                }
            }
            VisionRopeMode::PerAxis2D => {
                let [st, sh, sw] = self.mrope_section;
                for j in 0..st {
                    slot_axis[j] = 0;
                    slot_inv_freq[j] = 1.0f32 / self.theta.powf(j as f32 / st.max(1) as f32);
                }
                for j in 0..sh {
                    slot_axis[st + j] = 1;
                    slot_inv_freq[st + j] = 1.0f32 / self.theta.powf(j as f32 / sh.max(1) as f32);
                }
                for j in 0..sw {
                    slot_axis[st + sh + j] = 2;
                    slot_inv_freq[st + sh + j] =
                        1.0f32 / self.theta.powf(j as f32 / sw.max(1) as f32);
                }
            }
        }

        let total_tokens: usize = grids.iter().map(|g| g.tokens()).sum();
        let mut cos = Vec::with_capacity(total_tokens * half);
        let mut sin = Vec::with_capacity(total_tokens * half);
        let cu_seqlens = build_vision_cu_seqlens(grids);

        for g in grids {
            if g.h % m != 0 || g.w % m != 0 {
                hanzo_ml::bail!(
                    "VisionMRoPEConfig: grid ({},{},{}) not divisible by spatial_merge_size={m}",
                    g.t,
                    g.h,
                    g.w
                );
            }
            let mh = g.h / m;
            let mw = g.w / m;
            let mut spatial_rc = Vec::with_capacity(g.h * g.w);
            if m == 1 {
                for r in 0..g.h {
                    for c in 0..g.w {
                        spatial_rc.push((r as f32, c as f32));
                    }
                }
            } else {
                for br in 0..mh {
                    for bc in 0..mw {
                        for ir in 0..m {
                            for ic in 0..m {
                                spatial_rc.push(((br * m + ir) as f32, (bc * m + ic) as f32));
                            }
                        }
                    }
                }
            }

            for ti in 0..g.t {
                let tf = ti as f32;
                for &(rf, cf) in &spatial_rc {
                    for j in 0..half {
                        let pos = match slot_axis[j] {
                            0 => tf,
                            1 => rf,
                            _ => cf,
                        };
                        let angle = pos * slot_inv_freq[j];
                        cos.push(angle.cos());
                        sin.push(angle.sin());
                    }
                }
            }
        }

        Ok(VisionMRoPETables {
            cos,
            sin,
            cu_seqlens,
            total_tokens,
            half_dim: half,
        })
    }
}

/// Precomputed rotary tables & `cu_seqlens` for a packed ViT batch.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionMRoPETables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub cu_seqlens: Vec<u32>,
    pub total_tokens: usize,
    pub half_dim: usize,
}

impl VisionMRoPETables {
    /// Materialize `(cos, sin)` device tensors of shape `[total_tokens, head_dim / 2]`.
    pub fn to_tensors(&self, device: &Device, dtype: DType) -> Result<(Tensor, Tensor)> {
        let cos = Tensor::from_slice(&self.cos, (self.total_tokens, self.half_dim), device)?;
        let sin = Tensor::from_slice(&self.sin, (self.total_tokens, self.half_dim), device)?;
        if dtype == DType::F32 {
            Ok((cos, sin))
        } else {
            Ok((cos.to_dtype(dtype)?, sin.to_dtype(dtype)?))
        }
    }
}

fn apply_rope_single_fallback(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    interleaved_pairs: bool,
) -> Result<Tensor> {
    let (total_tokens, n_heads, d) = x.dims3()?;
    let half = d / 2;
    if interleaved_pairs {
        let x2 = x.reshape((total_tokens, n_heads, half, 2))?;
        let x0 = x2.narrow(D::Minus1, 0, 1)?;
        let x1 = x2.narrow(D::Minus1, 1, 1)?;
        let c = cos.reshape((total_tokens, 1, half, 1))?;
        let s = sin.reshape((total_tokens, 1, half, 1))?;
        let y0 = (x0.broadcast_mul(&c)? - x1.broadcast_mul(&s)?)?;
        let y1 = (x0.broadcast_mul(&s)? + x1.broadcast_mul(&c)?)?;
        Tensor::cat(&[y0, y1], D::Minus1)?.reshape((total_tokens, n_heads, d))
    } else {
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let c = cos.unsqueeze(1)?;
        let s = sin.unsqueeze(1)?;
        let y1 = (x1.broadcast_mul(&c)? - x2.broadcast_mul(&s)?)?;
        let y2 = (x1.broadcast_mul(&s)? + x2.broadcast_mul(&c)?)?;
        Tensor::cat(&[y1, y2], D::Minus1)
    }
}

/// Apply fused Vision M-RoPE / 2D RoPE to packed `q: [total_tokens, n_q_heads, d]` and
/// `k: [total_tokens, n_kv_heads, d]` using `[total_tokens, d/2]` `cos`/`sin` tables.
pub fn apply_vision_mrope_qk(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    interleaved_pairs: bool,
) -> Result<(Tensor, Tensor)> {
    if let Some(pair) = hanzo_ml::vision::try_vision_mrope_qk(q, k, cos, sin, interleaved_pairs)? {
        return Ok(pair);
    }
    let qo = apply_rope_single_fallback(q, cos, sin, interleaved_pairs)?;
    let ko = apply_rope_single_fallback(k, cos, sin, interleaved_pairs)?;
    Ok((qo, ko))
}

/// Fused `m x m` spatial fold + pre-shuffle or post-shuffle LayerNorm.
///
/// Maps `xs: [t * h * w, d]` -> `[t * (h/m) * (w/m), m * m * d]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_patch_merge_norm(
    xs: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    grid: VisionGridThw,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    eps: f32,
) -> Result<Tensor> {
    if let Some(out) = hanzo_ml::vision::try_vision_patch_merge_norm(
        xs,
        gamma,
        beta,
        grid.h,
        grid.w,
        merge_size,
        raster_input,
        postshuffle_norm,
        eps,
    )? {
        return Ok(out);
    }
    // Differentiable / non-F32 composite fallback
    let (total_tokens, d) = xs.dims2()?;
    let unit = merge_size * merge_size;
    let num_merged = total_tokens / unit;
    let merged_d = unit * d;
    let ordered = if raster_input {
        xs.reshape((
            grid.t,
            grid.h / merge_size,
            merge_size,
            grid.w / merge_size,
            merge_size,
            d,
        ))?
        .permute((0, 1, 3, 2, 4, 5))?
        .contiguous()?
        .reshape((total_tokens, d))?
    } else {
        xs.contiguous()?
    };
    if postshuffle_norm {
        let grouped = ordered.reshape((num_merged, merged_d))?;
        ops::layer_norm(&grouped, gamma, beta, eps)
    } else {
        let normed = ops::layer_norm(&ordered, gamma, beta, eps)?;
        normed.reshape((num_merged, merged_d))
    }
}

/// Fused `m x m` Spatial `PatchMerger` module: spatial fold + LayerNorm + MLP / linear projection.
#[derive(Clone, Debug)]
pub struct VisionPatchMerger {
    norm_weight: Tensor,
    norm_bias: Tensor,
    fc1: Linear,
    fc2: Option<Linear>,
    act: Activation,
    spatial_merge_size: usize,
    use_postshuffle_norm: bool,
    eps: f32,
}

impl VisionPatchMerger {
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        norm_weight: Tensor,
        norm_bias: Tensor,
        fc1: Linear,
        fc2: Option<Linear>,
        act: Activation,
        spatial_merge_size: usize,
        use_postshuffle_norm: bool,
        eps: f32,
    ) -> Self {
        Self {
            norm_weight,
            norm_bias,
            fc1,
            fc2,
            act,
            spatial_merge_size,
            use_postshuffle_norm,
            eps,
        }
    }

    /// Forward pass: folds `(t, h, w, d)` -> `(t*(h/m)*(w/m), out_dim)` with fused norm + projection.
    pub fn forward(&self, xs: &Tensor, grid: VisionGridThw, raster_input: bool) -> Result<Tensor> {
        let merged = fused_patch_merge_norm(
            xs,
            &self.norm_weight,
            &self.norm_bias,
            grid,
            self.spatial_merge_size,
            raster_input,
            self.use_postshuffle_norm,
            self.eps,
        )?;
        let h = self.fc1.forward(&merged)?;
        match &self.fc2 {
            Some(fc2) => {
                let h = h.apply(&self.act)?;
                fc2.forward(&h)
            }
            None => Ok(h),
        }
    }
}

/// Variable-resolution packed `cu_seqlens` Vision SDPA in a single dispatch.
///
/// - `q`: `[total_tokens, n_heads, head_dim]`
/// - `k`, `v`: `[total_tokens, n_kv_heads, head_dim]` (`n_heads % n_kv_heads == 0`)
/// - `cu_seqlens`: cumulative token offsets `[0, l_0, l_0 + l_1, ..., total_tokens]`
pub fn vision_varlen_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cu_seqlens: &[u32],
    scale: f32,
    causal: bool,
) -> Result<Tensor> {
    if let Some(out) = hanzo_ml::vision::try_vision_varlen_sdpa(q, k, v, cu_seqlens, scale, causal)? {
        return Ok(out);
    }
    let seqlens: Vec<u32> = cu_seqlens
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]))
        .collect();
    let max_len = seqlens.iter().copied().max().unwrap_or(0) as usize;
    let seqlens_t = Tensor::from_vec(seqlens, (cu_seqlens.len() - 1,), q.device())?;
    crate::attention::varlen::flash_attn_varlen_unfused(
        q, k, v, None, &seqlens_t, &seqlens_t, max_len, max_len, scale, causal, None, None,
    )
}

/// Composed fast ViT Transformer block using fused M-RoPE and packed `cu_seqlens` Vision SDPA.
#[derive(Clone, Debug)]
pub struct VisionBlockFast {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
    act: Activation,
    num_heads: usize,
    head_dim: usize,
}

impl VisionBlockFast {
    #[allow(clippy::too_many_arguments)]
    pub fn from_layers(
        norm1: LayerNorm,
        norm2: LayerNorm,
        qkv: Linear,
        proj: Linear,
        fc1: Linear,
        fc2: Linear,
        act: Activation,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            norm1,
            norm2,
            qkv,
            proj,
            fc1,
            fc2,
            act,
            num_heads,
            head_dim,
        }
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        cu_seqlens: &[u32],
        cos: &Tensor,
        sin: &Tensor,
        interleaved_pairs: bool,
    ) -> Result<Tensor> {
        let seq_len = xs.dim(0)?;
        let normed = self.norm1.forward(xs)?;
        let qkv = self
            .qkv
            .forward(&normed)?
            .reshape((seq_len, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(1, 0, 1)?.squeeze(1)?;
        let k = qkv.narrow(1, 1, 1)?.squeeze(1)?;
        let v = qkv.narrow(1, 2, 1)?.squeeze(1)?;

        let (q, k) = apply_vision_mrope_qk(&q, &k, cos, sin, interleaved_pairs)?;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let attn = vision_varlen_sdpa(&q, &k, &v, cu_seqlens, scale, false)?
            .reshape((seq_len, self.num_heads * self.head_dim))?;
        let xs_att = (xs + self.proj.forward(&attn)?)?;

        let mlp_in = self.norm2.forward(&xs_att)?;
        let mlp_out = self.fc2.forward(&self.fc1.forward(&mlp_in)?.apply(&self.act)?)?;
        xs_att + mlp_out
    }
}
