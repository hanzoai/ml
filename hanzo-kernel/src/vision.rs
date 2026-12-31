//! Vision Transformer (ViT) GPU DSL kernels & host grid builders.
//!
//! One Rust source in `hanzo-kernel` lowering across CUDA, ROCm/HIP, Metal, Vulkan SPIR-V,
//! WGPU/DX12/WebGPU, and CPU fallback for:
//! - **Interleaved 3D M-RoPE & 2D Vision RoPE** (`vision_mrope_qk`): fuses Q and K rotary
//!   application across packed variable-resolution `[T, H, W]` grids (`Zen 6 Nano` / `Qwen3.5-VL`,
//!   `Zen 7` / `qwen4_moe_vision`, and `Kai` / `SigLIP`) without padding.
//! - **Fused Spatial `PatchMerger`** (`vision_patch_merge_norm`, `vision_patch_merge_norm_blk`):
//!   folds `(t, h, w, d)` -> `(t * (h/m) * (w/m), m*m*d)` (configurable `spatial_merge_size = 2`)
//!   with fused pre-shuffle or post-shuffle LayerNorm in one dispatch.
//! - **Variable-Resolution Packed `cu_seqlens` Vision SDPA** (`vision_varlen_sdpa`,
//!   `vision_varlen_sdpa_blk`, in `vision_sdpa.rs`): block-diagonal GQA online-softmax
//!   self-attention across packed multi-frame / multi-window UI bursts (`640x360`, `960x540`,
//!   `1280x720`) with zero padding.

#[path = "vision_sdpa.rs"]
mod vision_sdpa;
pub use vision_sdpa::*;

use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};

/// Patch grid dimensions `(t, h, w)` for a single image (`t = 1`) or multi-frame video burst.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisionGridThw {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl VisionGridThw {
    /// Construct a grid directly from patch counts `(t, h, w)`.
    pub const fn new(t: usize, h: usize, w: usize) -> Self {
        Self { t, h, w }
    }

    /// Construct a single-frame `(1, h, w)` patch grid from pixel height/width and `patch_size`,
    /// rounding up to a multiple of `spatial_merge_size` so spatial merging stays exact.
    pub const fn from_image_hw(
        height: usize,
        width: usize,
        patch_size: usize,
        spatial_merge_size: usize,
    ) -> Self {
        Self::from_video_thw(1, height, width, 1, patch_size, spatial_merge_size)
    }

    /// Construct a multi-frame `(t, h, w)` patch grid from `(frames, height, width)`.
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
        let h_raw = height.div_ceil(ps);
        let w_raw = width.div_ceil(ps);
        let h = h_raw.div_ceil(m) * m;
        let w = w_raw.div_ceil(m) * m;
        Self { t, h, w }
    }

    /// Total patch tokens in this grid (`t * h * w`).
    pub const fn tokens(self) -> usize {
        self.t * self.h * self.w
    }

    /// Merged tokens after `m x m` spatial pooling (`t * (h/m) * (w/m)`).
    pub const fn merged_tokens(self, spatial_merge_size: usize) -> usize {
        let m = if spatial_merge_size == 0 {
            1
        } else {
            spatial_merge_size
        };
        self.t * (self.h / m) * (self.w / m)
    }
}

/// Frequency & axis layout scheme for 2D Vision RoPE and 3D M-RoPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VisionRopeMode {
    /// Interleaved 3D M-RoPE (`[T, H, W, T, H, W, ...]`, e.g. `mrope_section = [11, 11, 10]` for
    /// `head_dim = 64` in `Qwen3.5-VL` / `Zen 6 Nano` / `Zen 7`). Uses global `inv_freq[0..d/2]`.
    Interleaved3D,
    /// Section-contiguous 3D M-RoPE (`[T..., H..., W...]`) using global `inv_freq[0..d/2]`.
    Sectioned3D,
    /// 2D Vision RoPE (`[H..., W...]`) where each spatial axis has its own per-axis frequency bank
    /// `theta^(-i / sec_axis)` (`Qwen3-VL` / `SigLIP` / `Gemma4`).
    PerAxis2D,
}

/// Configuration for building variable-resolution `[T, H, W]` rotary cos/sin tables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionMRoPEConfig {
    pub head_dim: usize,
    /// Number of frequency pairs assigned to `(T, H, W)`. Sum must equal `head_dim / 2`.
    pub mrope_section: [usize; 3],
    pub mode: VisionRopeMode,
    /// `true` for GPT-J adjacent-pair rotation `(2j, 2j+1)`, `false` for GPT-NeoX half-split.
    pub interleaved_pairs: bool,
    /// Spatial merge block order (`2` for Qwen3-VL / Qwen3.5-VL `(br, bc, ir, ic)` order; `1` for
    /// raster `(r, c)` order).
    pub spatial_merge_size: usize,
    pub theta: f32,
}

impl VisionMRoPEConfig {
    /// 2D Vision RoPE splitting `head_dim / 2` equally between height and width (`[0, d/4, d/4]`).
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

    /// Build exact host-precision `f32` rotary tables (`[total_tokens, head_dim/2]`) and
    /// per-frame `cu_seqlens` boundaries across a packed list of variable-resolution grids.
    pub fn build_tables(&self, grids: &[VisionGridThw]) -> VisionMRoPETables {
        let half = self.head_dim / 2;
        assert_eq!(self.head_dim % 2, 0, "head_dim {} must be even", self.head_dim);
        assert_eq!(
            self.mrope_section[0] + self.mrope_section[1] + self.mrope_section[2],
            half,
            "mrope_section {:?} must sum to head_dim/2 ({half})",
            self.mrope_section
        );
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
        let total_frames: usize = grids.iter().map(|g| g.t).sum();
        let mut cos = Vec::with_capacity(total_tokens * half);
        let mut sin = Vec::with_capacity(total_tokens * half);
        let mut cu_seqlens = Vec::with_capacity(total_frames + 1);
        cu_seqlens.push(0u32);

        let mut acc_tok = 0usize;
        for g in grids {
            assert!(
                g.h % m == 0 && g.w % m == 0,
                "grid ({},{},{}) must be divisible by spatial_merge_size={m}",
                g.t,
                g.h,
                g.w
            );
            let mh = g.h / m;
            let mw = g.w / m;
            let frame_area = g.h * g.w;
            let mut spatial_rc = Vec::with_capacity(frame_area);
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
                acc_tok += frame_area;
                cu_seqlens.push(acc_tok as u32);
            }
        }

        VisionMRoPETables {
            cos,
            sin,
            cu_seqlens,
            total_tokens,
            half_dim: half,
        }
    }
}

/// Precomputed exact-F32 rotary tables and cumulative segment boundaries for packed ViT batches.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionMRoPETables {
    /// `[total_tokens, head_dim / 2]` row-major cosines.
    pub cos: Vec<f32>,
    /// `[total_tokens, head_dim / 2]` row-major sines.
    pub sin: Vec<f32>,
    /// `[num_frames + 1]` cumulative token offsets (`cu_seqlens[0] == 0`).
    pub cu_seqlens: Vec<u32>,
    pub total_tokens: usize,
    pub half_dim: usize,
}

// =================================================================================================
// 1. Fused Vision M-RoPE / 2D RoPE on packed (Q, K)
// =================================================================================================

/// Fused rotary application to packed `Q: [total_tokens, n_q_heads, d]` and
/// `K: [total_tokens, n_kv_heads, d]` in a single dispatch with zero intermediate padding.
///
/// `meta = [total_tokens, n_q_heads, n_kv_heads, d, interleaved_pairs]`.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_mrope_qk<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    cos: &Array<F>,
    sin: &Array<F>,
    q_out: &mut Array<F>,
    k_out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let total_tokens = meta[0] as usize;
    let n_q_heads = meta[1] as usize;
    let n_kv_heads = meta[2] as usize;
    let d = meta[3] as usize;
    let interleaved = meta[4];
    let total_heads = n_q_heads + n_kv_heads;
    let row = ABSOLUTE_POS;
    if row < total_tokens * total_heads {
        let tok = row / total_heads;
        let head = row % total_heads;
        let d2 = d / 2;
        let cb = tok * d2;
        if head < n_q_heads {
            let qb = (tok * n_q_heads + head) * d;
            for j in 0..d2 {
                let c = f32::cast_from(cos[cb + j]);
                let s = f32::cast_from(sin[cb + j]);
                if interleaved == 1 {
                    let a = f32::cast_from(q[qb + 2 * j]);
                    let b = f32::cast_from(q[qb + 2 * j + 1]);
                    q_out[qb + 2 * j] = F::cast_from(a * c - b * s);
                    q_out[qb + 2 * j + 1] = F::cast_from(a * s + b * c);
                } else {
                    let a = f32::cast_from(q[qb + j]);
                    let b = f32::cast_from(q[qb + j + d2]);
                    q_out[qb + j] = F::cast_from(a * c - b * s);
                    q_out[qb + j + d2] = F::cast_from(a * s + b * c);
                }
            }
        } else {
            let kv = head - n_q_heads;
            let kb = (tok * n_kv_heads + kv) * d;
            for j in 0..d2 {
                let c = f32::cast_from(cos[cb + j]);
                let s = f32::cast_from(sin[cb + j]);
                if interleaved == 1 {
                    let a = f32::cast_from(k[kb + 2 * j]);
                    let b = f32::cast_from(k[kb + 2 * j + 1]);
                    k_out[kb + 2 * j] = F::cast_from(a * c - b * s);
                    k_out[kb + 2 * j + 1] = F::cast_from(a * s + b * c);
                } else {
                    let a = f32::cast_from(k[kb + j]);
                    let b = f32::cast_from(k[kb + j + d2]);
                    k_out[kb + j] = F::cast_from(a * c - b * s);
                    k_out[kb + j + d2] = F::cast_from(a * s + b * c);
                }
            }
        }
    }
}

/// Launch descriptor for [`vision_mrope_qk`].
pub fn vision_mrope_qk_spec(block: u32) -> LaunchSpec {
    let mut spec = LaunchSpec::new_1d("vision_mrope_qk", block, 0);
    spec.requires_coop_block = false;
    spec
}

/// Validate [`vision_mrope_qk`] launch geometry against `profile`.
pub fn vision_mrope_qk_validate(
    profile: &TargetProfile,
    block: u32,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_mrope_qk_spec(block))
}

/// Target-validated host launch for [`vision_mrope_qk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_mrope_qk_run<R: Runtime>(
    client: &ComputeClient<R>,
    q: &[f32],
    k: &[f32],
    cos: &[f32],
    sin: &[f32],
    total_tokens: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    d: usize,
    interleaved_pairs: bool,
) -> Result<(Vec<f32>, Vec<f32>), LaunchValidationError> {
    let profile = TargetProfile::from_runtime(client);
    let block = profile.recommended_rope_block();
    vision_mrope_qk_validate(&profile, block)?;
    let meta = [
        total_tokens as u32,
        n_q_heads as u32,
        n_kv_heads as u32,
        d as u32,
        interleaved_pairs as u32,
    ];
    let qh = client.create_from_slice(f32::as_bytes(q));
    let kh = client.create_from_slice(f32::as_bytes(k));
    let ch = client.create_from_slice(f32::as_bytes(cos));
    let sh = client.create_from_slice(f32::as_bytes(sin));
    let qoh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; q.len()]));
    let koh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; k.len()]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));
    let rows = (total_tokens * (n_q_heads + n_kv_heads)) as u32;
    let grid = rows.div_ceil(block).max(1);
    unsafe {
        vision_mrope_qk::launch_unchecked::<f32, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(qh.clone(), q.len()),
            ArrayArg::from_raw_parts(kh.clone(), k.len()),
            ArrayArg::from_raw_parts(ch.clone(), cos.len()),
            ArrayArg::from_raw_parts(sh.clone(), sin.len()),
            ArrayArg::from_raw_parts(qoh.clone(), q.len()),
            ArrayArg::from_raw_parts(koh.clone(), k.len()),
            ArrayArg::from_raw_parts(mh.clone(), meta.len()),
        );
    }
    let qo = f32::from_bytes(&client.read_one_unchecked(qoh)).to_vec();
    let ko = f32::from_bytes(&client.read_one_unchecked(koh)).to_vec();
    Ok((qo, ko))
}

/// CPU reference oracle for [`vision_mrope_qk`].
#[allow(clippy::too_many_arguments)]
pub fn vision_mrope_qk_ref(
    q: &[f32],
    k: &[f32],
    cos: &[f32],
    sin: &[f32],
    total_tokens: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    d: usize,
    interleaved_pairs: bool,
) -> (Vec<f32>, Vec<f32>) {
    let d2 = d / 2;
    let mut qo = vec![0.0f32; q.len()];
    let mut ko = vec![0.0f32; k.len()];
    for tok in 0..total_tokens {
        let cb = tok * d2;
        for h in 0..n_q_heads {
            let qb = (tok * n_q_heads + h) * d;
            for j in 0..d2 {
                let (c, s) = (cos[cb + j], sin[cb + j]);
                let (i0, i1) = if interleaved_pairs {
                    (qb + 2 * j, qb + 2 * j + 1)
                } else {
                    (qb + j, qb + j + d2)
                };
                qo[i0] = q[i0] * c - q[i1] * s;
                qo[i1] = q[i0] * s + q[i1] * c;
            }
        }
        for h in 0..n_kv_heads {
            let kb = (tok * n_kv_heads + h) * d;
            for j in 0..d2 {
                let (c, s) = (cos[cb + j], sin[cb + j]);
                let (i0, i1) = if interleaved_pairs {
                    (kb + 2 * j, kb + 2 * j + 1)
                } else {
                    (kb + j, kb + j + d2)
                };
                ko[i0] = k[i0] * c - k[i1] * s;
                ko[i1] = k[i0] * s + k[i1] * c;
            }
        }
    }
    (qo, ko)
}

// =================================================================================================
// 2. Fused Spatial PatchMerger (m x m spatial fold + pre/post-shuffle LayerNorm)
// =================================================================================================

/// Portable 1-thread-per-merged-token spatial `PatchMerger` + fused LayerNorm (CPU + GPU).
///
/// `meta = [num_merged, h, w, d, merge_size, raster_input, postshuffle_norm]`.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_patch_merge_norm<F: Float>(
    x: &Array<F>,
    gamma: &Array<F>,
    beta: &Array<F>,
    out: &mut Array<F>,
    eps: &Array<f32>,
    meta: &Array<u32>,
) {
    let num_merged = meta[0] as usize;
    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let d = meta[3] as usize;
    let m = meta[4] as usize;
    let raster = meta[5];
    let postshuffle = meta[6];
    let out_row = ABSOLUTE_POS;
    if out_row < num_merged {
        let unit = m * m;
        let merged_d = unit * d;
        let mh = h / m;
        let mw = w / m;
        let per_frame = mh * mw;
        let ti = out_row / per_frame;
        let rem = out_row - ti * per_frame;
        let br = rem / mw;
        let bc = rem - br * mw;
        let obase = out_row * merged_d;
        let eps_v = eps[0];

        if postshuffle == 1 {
            let mut sum = 0.0f32;
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub - ir * m;
                let in_tok = if raster == 1 {
                    (ti * h + br * m + ir) * w + (bc * m + ic)
                } else {
                    out_row * unit + sub
                };
                let ibase = in_tok * d;
                for c in 0..d {
                    sum += f32::cast_from(x[ibase + c]);
                }
            }
            let mean = sum / (merged_d as f32);
            let mut var_sum = 0.0f32;
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub - ir * m;
                let in_tok = if raster == 1 {
                    (ti * h + br * m + ir) * w + (bc * m + ic)
                } else {
                    out_row * unit + sub
                };
                let ibase = in_tok * d;
                for c in 0..d {
                    let diff = f32::cast_from(x[ibase + c]) - mean;
                    var_sum += diff * diff;
                }
            }
            let inv_std = 1.0f32 / (var_sum / (merged_d as f32) + eps_v).sqrt();
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub - ir * m;
                let in_tok = if raster == 1 {
                    (ti * h + br * m + ir) * w + (bc * m + ic)
                } else {
                    out_row * unit + sub
                };
                let ibase = in_tok * d;
                let osub = sub * d;
                for c in 0..d {
                    let v = (f32::cast_from(x[ibase + c]) - mean) * inv_std;
                    let k = osub + c;
                    out[obase + k] =
                        F::cast_from(v * f32::cast_from(gamma[k]) + f32::cast_from(beta[k]));
                }
            }
        } else {
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub - ir * m;
                let in_tok = if raster == 1 {
                    (ti * h + br * m + ir) * w + (bc * m + ic)
                } else {
                    out_row * unit + sub
                };
                let ibase = in_tok * d;
                let mut sum = 0.0f32;
                for c in 0..d {
                    sum += f32::cast_from(x[ibase + c]);
                }
                let mean = sum / (d as f32);
                let mut var_sum = 0.0f32;
                for c in 0..d {
                    let diff = f32::cast_from(x[ibase + c]) - mean;
                    var_sum += diff * diff;
                }
                let inv_std = 1.0f32 / (var_sum / (d as f32) + eps_v).sqrt();
                let osub = obase + sub * d;
                for c in 0..d {
                    let v = (f32::cast_from(x[ibase + c]) - mean) * inv_std;
                    out[osub + c] =
                        F::cast_from(v * f32::cast_from(gamma[c]) + f32::cast_from(beta[c]));
                }
            }
        }
    }
}

/// Cooperative workgroup-per-merged-token spatial `PatchMerger` + LayerNorm for GPUs.
///
/// Uses `2 * nt * 4` bytes of shared memory (`1,024 B` at `nt = 128`, well under `16 KiB` / `32 KiB`)
/// with `island!` `plane_sum` on Metal/ROCm and shared-mem tree reduction on CUDA/Vulkan/WGPU.
/// Computes both `sum(x)` and `sum(x^2)` in a single coalesced pass per reduction.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_patch_merge_norm_blk<F: Float>(
    x: &Array<F>,
    gamma: &Array<F>,
    beta: &Array<F>,
    out: &mut Array<F>,
    eps: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] nt: usize,
    #[comptime] tgt: Target,
) {
    let out_row = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let d = meta[3] as usize;
    let m = meta[4] as usize;
    let raster = meta[5];
    let postshuffle = meta[6];
    let unit = m * m;
    let merged_d = unit * d;
    let mh = h / m;
    let mw = w / m;
    let per_frame = mh * mw;
    let ti = out_row / per_frame;
    let rem = out_row - ti * per_frame;
    let br = rem / mw;
    let bc = rem - br * mw;
    let obase = out_row * merged_d;
    let eps_v = eps[0];
    let mut s_sum = SharedMemory::<f32>::new(nt);
    let mut s_sq = SharedMemory::<f32>::new(nt);

    if postshuffle == 1 {
        let mut psum = 0.0f32;
        let mut psq = 0.0f32;
        let mut idx = t;
        while idx < merged_d {
            let sub = idx / d;
            let c = idx - sub * d;
            let ir = sub / m;
            let ic = sub - ir * m;
            let in_tok = if raster == 1 {
                (ti * h + br * m + ir) * w + (bc * m + ic)
            } else {
                out_row * unit + sub
            };
            let v = f32::cast_from(x[in_tok * d + c]);
            psum += v;
            psq += v * v;
            idx += step;
        }
        let (tot_sum, tot_sq) = island! {
            rocm | metal => {
                let ws = plane_sum(psum);
                let wq = plane_sum(psq);
                let nwarps = CUBE_DIM / PLANE_DIM;
                if UNIT_POS % PLANE_DIM == 0 {
                    let wid = (UNIT_POS / PLANE_DIM) as usize;
                    s_sum[wid] = ws;
                    s_sq[wid] = wq;
                }
                sync_cube();
                let lane = UNIT_POS % PLANE_DIM;
                let mut vs = 0.0f32;
                let mut vq = 0.0f32;
                if lane < nwarps {
                    vs = s_sum[lane as usize];
                    vq = s_sq[lane as usize];
                }
                (plane_sum(vs), plane_sum(vq))
            }
            default => {
                s_sum[t] = psum;
                s_sq[t] = psq;
                sync_cube();
                let mut stride = CUBE_DIM / 2;
                while stride > 0 {
                    if UNIT_POS < stride {
                        let o = (UNIT_POS + stride) as usize;
                        s_sum[t] += s_sum[o];
                        s_sq[t] += s_sq[o];
                    }
                    sync_cube();
                    stride /= 2;
                }
                (s_sum[0], s_sq[0])
            }
        };
        let inv_n = 1.0f32 / (merged_d as f32);
        let mean = tot_sum * inv_n;
        let mut var = tot_sq * inv_n - mean * mean;
        if var < 0.0f32 {
            var = 0.0f32;
        }
        let inv_std = 1.0f32 / (var + eps_v).sqrt();
        let mut idx2 = t;
        while idx2 < merged_d {
            let sub = idx2 / d;
            let c = idx2 - sub * d;
            let ir = sub / m;
            let ic = sub - ir * m;
            let in_tok = if raster == 1 {
                (ti * h + br * m + ir) * w + (bc * m + ic)
            } else {
                out_row * unit + sub
            };
            let v = (f32::cast_from(x[in_tok * d + c]) - mean) * inv_std;
            out[obase + idx2] =
                F::cast_from(v * f32::cast_from(gamma[idx2]) + f32::cast_from(beta[idx2]));
            idx2 += step;
        }
    } else {
        for sub in 0..unit {
            let ir = sub / m;
            let ic = sub - ir * m;
            let in_tok = if raster == 1 {
                (ti * h + br * m + ir) * w + (bc * m + ic)
            } else {
                out_row * unit + sub
            };
            let ibase = in_tok * d;
            let mut psum = 0.0f32;
            let mut psq = 0.0f32;
            let mut c = t;
            while c < d {
                let v = f32::cast_from(x[ibase + c]);
                psum += v;
                psq += v * v;
                c += step;
            }
            let (tot_sum, tot_sq) = island! {
                rocm | metal => {
                    let ws = plane_sum(psum);
                    let wq = plane_sum(psq);
                    let nwarps = CUBE_DIM / PLANE_DIM;
                    if UNIT_POS % PLANE_DIM == 0 {
                        let wid = (UNIT_POS / PLANE_DIM) as usize;
                        s_sum[wid] = ws;
                        s_sq[wid] = wq;
                    }
                    sync_cube();
                    let lane = UNIT_POS % PLANE_DIM;
                    let mut vs = 0.0f32;
                    let mut vq = 0.0f32;
                    if lane < nwarps {
                        vs = s_sum[lane as usize];
                        vq = s_sq[lane as usize];
                    }
                    (plane_sum(vs), plane_sum(vq))
                }
                default => {
                    s_sum[t] = psum;
                    s_sq[t] = psq;
                    sync_cube();
                    let mut stride = CUBE_DIM / 2;
                    while stride > 0 {
                        if UNIT_POS < stride {
                            let o = (UNIT_POS + stride) as usize;
                            s_sum[t] += s_sum[o];
                            s_sq[t] += s_sq[o];
                        }
                        sync_cube();
                        stride /= 2;
                    }
                    (s_sum[0], s_sq[0])
                }
            };
            let inv_n = 1.0f32 / (d as f32);
            let mean = tot_sum * inv_n;
            let mut var = tot_sq * inv_n - mean * mean;
            if var < 0.0f32 {
                var = 0.0f32;
            }
            let inv_std = 1.0f32 / (var + eps_v).sqrt();
            let osub = obase + sub * d;
            let mut c2 = t;
            while c2 < d {
                let v = (f32::cast_from(x[ibase + c2]) - mean) * inv_std;
                out[osub + c2] =
                    F::cast_from(v * f32::cast_from(gamma[c2]) + f32::cast_from(beta[c2]));
                c2 += step;
            }
            sync_cube();
        }
    }
}

/// Shared memory bytes used by [`vision_patch_merge_norm_blk`] (`s_sum[nt] + s_sq[nt]` in `f32`).
#[inline]
pub const fn vision_patch_merge_norm_blk_shared_bytes(nt: usize) -> usize {
    2 * nt * std::mem::size_of::<f32>()
}

/// Launch descriptor for [`vision_patch_merge_norm_blk`].
pub fn vision_patch_merge_norm_blk_spec(nt: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_patch_merge_norm_blk",
        nt as u32,
        vision_patch_merge_norm_blk_shared_bytes(nt),
    )
}

/// Validate [`vision_patch_merge_norm_blk`] against `profile`.
pub fn vision_patch_merge_norm_blk_validate(
    profile: &TargetProfile,
    nt: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_patch_merge_norm_blk_spec(nt))
}

/// Target-validated host launch for [`vision_patch_merge_norm`] / [`vision_patch_merge_norm_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_patch_merge_norm_run<R: Runtime>(
    client: &ComputeClient<R>,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    grid: VisionGridThw,
    d: usize,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    eps: f32,
) -> Result<Vec<f32>, LaunchValidationError> {
    let profile = TargetProfile::from_runtime(client);
    let num_merged = grid.merged_tokens(merge_size);
    let merged_d = merge_size * merge_size * d;
    let meta = [
        num_merged as u32,
        grid.h as u32,
        grid.w as u32,
        d as u32,
        merge_size as u32,
        raster_input as u32,
        postshuffle_norm as u32,
    ];
    let xh = client.create_from_slice(f32::as_bytes(x));
    let gh = client.create_from_slice(f32::as_bytes(gamma));
    let bh = client.create_from_slice(f32::as_bytes(beta));
    let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; num_merged * merged_d]));
    let eh = client.create_from_slice(f32::as_bytes(&[eps]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_patch_merge_norm", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let g = (num_merged as u32).div_ceil(block).max(1);
        unsafe {
            vision_patch_merge_norm::launch_unchecked::<f32, R>(
                client,
                Grid::Static(g, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(xh.clone(), x.len()),
                ArrayArg::from_raw_parts(gh.clone(), gamma.len()),
                ArrayArg::from_raw_parts(bh.clone(), beta.len()),
                ArrayArg::from_raw_parts(oh.clone(), num_merged * merged_d),
                ArrayArg::from_raw_parts(eh.clone(), 1),
                ArrayArg::from_raw_parts(mh.clone(), meta.len()),
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        vision_patch_merge_norm_blk_validate(&profile, nt)?;
        unsafe {
            vision_patch_merge_norm_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(num_merged as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(xh.clone(), x.len()),
                ArrayArg::from_raw_parts(gh.clone(), gamma.len()),
                ArrayArg::from_raw_parts(bh.clone(), beta.len()),
                ArrayArg::from_raw_parts(oh.clone(), num_merged * merged_d),
                ArrayArg::from_raw_parts(eh.clone(), 1),
                ArrayArg::from_raw_parts(mh.clone(), meta.len()),
                nt,
                profile.target,
            );
        }
    }
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// CPU reference oracle for [`vision_patch_merge_norm`].
#[allow(clippy::too_many_arguments)]
pub fn vision_patch_merge_norm_ref(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    grid: VisionGridThw,
    d: usize,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    eps: f32,
) -> Vec<f32> {
    let m = merge_size;
    let unit = m * m;
    let merged_d = unit * d;
    let mh = grid.h / m;
    let mw = grid.w / m;
    let num_merged = grid.t * mh * mw;
    let mut out = vec![0.0f32; num_merged * merged_d];

    for out_row in 0..num_merged {
        let per_frame = mh * mw;
        let ti = out_row / per_frame;
        let rem = out_row % per_frame;
        let br = rem / mw;
        let bc = rem % mw;
        let obase = out_row * merged_d;

        if postshuffle_norm {
            let mut buf = Vec::with_capacity(merged_d);
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub % m;
                let in_tok = if raster_input {
                    (ti * grid.h + br * m + ir) * grid.w + (bc * m + ic)
                } else {
                    out_row * unit + sub
                };
                buf.extend_from_slice(&x[in_tok * d..(in_tok + 1) * d]);
            }
            let mean = buf.iter().sum::<f32>() / merged_d as f32;
            let var = buf.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / merged_d as f32;
            let inv_std = 1.0f32 / (var + eps).sqrt();
            for k in 0..merged_d {
                out[obase + k] = (buf[k] - mean) * inv_std * gamma[k] + beta[k];
            }
        } else {
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub % m;
                let in_tok = if raster_input {
                    (ti * grid.h + br * m + ir) * grid.w + (bc * m + ic)
                } else {
                    out_row * unit + sub
                };
                let row = &x[in_tok * d..(in_tok + 1) * d];
                let mean = row.iter().sum::<f32>() / d as f32;
                let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                let inv_std = 1.0f32 / (var + eps).sqrt();
                for c in 0..d {
                    out[obase + sub * d + c] = (row[c] - mean) * inv_std * gamma[c] + beta[c];
                }
            }
        }
    }
    out
}
