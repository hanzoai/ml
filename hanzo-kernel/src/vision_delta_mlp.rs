//! Fused Sparse Dirty-Token ViT Norm + MLP (`Up/Gate -> GELU/SiLU -> Down`) + Residual Scatter
//! DSL kernels for Delta-Vision Transformers.
//!
//! Completes the full per-layer GPU `DeltaViT` encoder alongside
//! [`crate::vision_tile_diff`], [`crate::vision_delta_mrope`], [`crate::vision_delta_sdpa`], and
//! [`crate::vision_delta`]:
//!
//! - **[`vision_delta_ln_up_act_blk`]**: For ONLY the `N_dirty` dirty tokens (`dirty_idx` with
//!   `tile_unit = 1` or `4`, or compact `x_dirty`), fuses **LayerNorm or RMSNorm + K-tiled Up-Proj
//!   (and optional SwiGLU Gate-Proj) + Exact/Fast GELU or SiLU** into a single GPU dispatch with
//!   zero intermediate `x_norm` DRAM traffic:
//!   - Stage 1: warp/simdgroup cooperative `plane_sum` norm reduction on CUDA/ROCm/Metal (zero
//!     extra reduction SRAM, wave32 & wave64 safe) and portable shared-mem tree on Vulkan/WGSL.
//!   - Stage 2: bank-conflict-free transposed shared-memory outer-product GEMM (`TK = 32`,
//!     100% stride-1 coalesced 128-byte loads) fusing `(x - mean) * inv_std * gamma + beta`
//!     directly into the `global -> shared` tile load; for SwiGLU, `W_up` and `W_gate` share the
//!     same normalized `s_x` tile in one pass with `2` barriers per K-tile.
//! - **[`vision_delta_down_scatter_blk`]**: Computes **K-tiled Down-Proj (`d_ff -> d_model`) +
//!   optional bias + Residual Add** for ONLY the `N_dirty` dirty tokens and writes compact output
//!   or scatters directly in-place into `hidden_full[dirty_idx[i], :]`, preserving all clean
//!   tokens bit-exact (`0.00e0` drift).
//! - **18-Target & WebGPU Min-Spec Safe**: Strictly **`7` explicit storage bindings** (`<= 8`
//!   WebGPU-safe) and **`6,464 B`–`13,952 B`** (`6.3–13.6 KiB`, strictly `< 16 KiB` WebGPU ceiling)
//!   shared memory across all 18 [`crate::target::TargetProfile`]s!
#![allow(unstable_name_collisions)]

use crate::prelude::*;

#[path = "vision_delta_mlp_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "vision_delta_mlp_tests.rs"]
mod vision_delta_mlp_tests;

/// K-dimension tile width (32 floats = 128 B = 1 full warp / cache line).
pub const VISION_DELTA_MLP_TK: usize = 32;

/// Metadata header length for [`vision_delta_ln_up_act`] / [`vision_delta_ln_up_act_blk`].
pub const VISION_DELTA_LN_UP_META_LEN: usize = 10;

/// Metadata header length for [`vision_delta_down_scatter`] / [`vision_delta_down_scatter_blk`].
pub const VISION_DELTA_DOWN_META_LEN: usize = 6;

/// Normalization law fused into [`vision_delta_ln_up_act_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaMlpNormMode {
    /// LayerNorm: `(x - mean(x)) / sqrt(var(x) + eps) * gamma + beta` (`beta` optional via flag).
    LayerNorm = 0,
    /// RMSNorm: `x / sqrt(mean(x^2) + eps) * gamma`.
    RmsNorm = 1,
}

/// Activation / gating mode fused into [`vision_delta_ln_up_act_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaMlpActMode {
    /// Exact Gaussian Error Linear Unit: `0.5 * u * (1 + erf(u / sqrt(2)))`.
    GeluExact = 0,
    /// Fast tanh GELU (`Qwen3-VL` / `Zen 6 Nano` ViT `gelu_pytorch_tanh`).
    GeluTanh = 1,
    /// Standalone SiLU: `u / (1 + exp(-u))`.
    Silu = 2,
    /// Fused SwiGLU (`Zen 7` ViT): `gate * silu(up)`, where `w_up_gate = [W_up; W_gate]`.
    SwiGlu = 3,
}

impl VisionDeltaMlpActMode {
    /// True when this mode uses a fused dual-branch `[W_up; W_gate]` weight matrix.
    #[inline]
    pub const fn is_gated(self) -> bool {
        matches!(self, Self::SwiGlu)
    }
}

/// Token addressing mode for [`vision_delta_ln_up_act_blk`] and [`vision_delta_down_scatter_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaMlpIoMode {
    /// Compact dirty buffers: `x` and `hidden_io` have shape `[n_dirty_tokens, d_model]`.
    Compact = 0,
    /// Persistent full-frame buffers `[n_full, d_model]`: `ln_up_act` gathers strictly dirty
    /// tokens into compact `[n_dirty_tokens, d_ff]`; `down_scatter` adds and scatters strictly
    /// dirty tokens back in-place into `hidden_io[dirty_idx[slot] * tile_unit + sub, :]`,
    /// leaving all clean tokens untouched (`0.00e0` drift).
    ScatterFull = 1,
}

/// Host configuration for fused sparse Delta-ViT Norm + MLP + Residual Scatter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionDeltaMlpConfig {
    pub d_model: usize,
    pub d_ff: usize,
    /// Tokens per entry in `dirty_idx` (`1` for token indices, `4` for `2x2` macro-tiles).
    pub tile_unit: usize,
    pub eps: f32,
    /// Residual multiplier in `down_scatter` (`1.0` = `hidden += down`, `0.0` = overwrite).
    pub residual_scale: f32,
    pub norm_mode: VisionDeltaMlpNormMode,
    pub act_mode: VisionDeltaMlpActMode,
    pub io_mode: VisionDeltaMlpIoMode,
    pub has_norm_bias: bool,
    pub has_up_bias: bool,
    pub has_down_bias: bool,
}

impl VisionDeltaMlpConfig {
    /// Canonical Zen 6 Nano (`0.8B`/`2B`) / Qwen3-VL ViT MLP (`d_model=768, d_ff=3072`,
    /// LayerNorm + fast tanh GELU, `2x2` macro-tile `tile_unit=4`).
    pub fn zen6_nano_vit(io_mode: VisionDeltaMlpIoMode) -> Self {
        Self {
            d_model: 768,
            d_ff: 3072,
            tile_unit: 4,
            eps: 1e-6,
            residual_scale: 1.0,
            norm_mode: VisionDeltaMlpNormMode::LayerNorm,
            act_mode: VisionDeltaMlpActMode::GeluTanh,
            io_mode,
            has_norm_bias: true,
            has_up_bias: true,
            has_down_bias: true,
        }
    }

    /// Canonical Zen 7 (`35B-A3B`) ViT MLP (`d_model=1024, d_ff=4096`, RMSNorm + SwiGLU,
    /// `2x2` macro-tile `tile_unit=4`).
    pub fn zen7_vit(io_mode: VisionDeltaMlpIoMode) -> Self {
        Self {
            d_model: 1024,
            d_ff: 4096,
            tile_unit: 4,
            eps: 1e-6,
            residual_scale: 1.0,
            norm_mode: VisionDeltaMlpNormMode::RmsNorm,
            act_mode: VisionDeltaMlpActMode::SwiGlu,
            io_mode,
            has_norm_bias: false,
            has_up_bias: false,
            has_down_bias: false,
        }
    }

    /// Pack 1D norm & projection bias vectors into a single `norm_bias` buffer (keeps explicit
    /// bindings at `7`, strictly WebGPU-safe). Returns `(packed, norm_beta_off, proj_bias_off)`.
    pub fn pack_norm_bias(
        &self,
        gamma: &[f32],
        beta: Option<&[f32]>,
        b_up_gate: Option<&[f32]>,
    ) -> (Vec<f32>, usize, usize) {
        assert_eq!(gamma.len(), self.d_model, "gamma len mismatch");
        let use_norm_beta = self.has_norm_bias && self.norm_mode == VisionDeltaMlpNormMode::LayerNorm;
        let expected_proj_bias = if self.act_mode.is_gated() {
            2 * self.d_ff
        } else {
            self.d_ff
        };
        let mut packed = Vec::with_capacity(
            self.d_model
                + if use_norm_beta { self.d_model } else { 0 }
                + if self.has_up_bias { expected_proj_bias } else { 0 },
        );
        packed.extend_from_slice(gamma);
        let norm_beta_off = packed.len();
        if use_norm_beta {
            let b = beta.expect("has_norm_bias=true requires beta slice");
            assert_eq!(b.len(), self.d_model, "beta len mismatch");
            packed.extend_from_slice(b);
        }
        let proj_bias_off = packed.len();
        if self.has_up_bias {
            let pb = b_up_gate.expect("has_up_bias=true requires b_up_gate slice");
            assert_eq!(pb.len(), expected_proj_bias, "b_up_gate len mismatch");
            packed.extend_from_slice(pb);
        }
        (packed, norm_beta_off, proj_bias_off)
    }

    /// Pack metadata header for [`vision_delta_ln_up_act`] / [`vision_delta_ln_up_act_blk`].
    pub fn pack_ln_up_meta(
        &self,
        n_dirty_items: usize,
        norm_beta_off: usize,
        proj_bias_off: usize,
    ) -> [u32; VISION_DELTA_LN_UP_META_LEN] {
        let use_norm_beta = self.has_norm_bias && self.norm_mode == VisionDeltaMlpNormMode::LayerNorm;
        let flags = (use_norm_beta as u32) | ((self.has_up_bias as u32) << 1);
        [
            n_dirty_items as u32,
            self.d_model as u32,
            self.d_ff as u32,
            self.tile_unit.max(1) as u32,
            self.norm_mode as u32,
            self.act_mode as u32,
            self.io_mode as u32,
            flags,
            norm_beta_off as u32,
            proj_bias_off as u32,
        ]
    }

    /// Pack metadata header for [`vision_delta_down_scatter`] / [`vision_delta_down_scatter_blk`].
    pub fn pack_down_meta(&self, n_dirty_items: usize) -> [u32; VISION_DELTA_DOWN_META_LEN] {
        let has_res = self.residual_scale != 0.0f32;
        let flags = (self.has_down_bias as u32) | ((has_res as u32) << 1);
        [
            n_dirty_items as u32,
            self.d_model as u32,
            self.d_ff as u32,
            self.tile_unit.max(1) as u32,
            self.io_mode as u32,
            flags,
        ]
    }
}

/// Device-side activation epilogue shared by portable and cooperative MLP kernels.
#[device]
fn mlp_apply_act(u: f32, g: f32, act_mode: u32, #[comptime] gated: bool) -> f32 {
    if gated {
        let silu_u = u / (f32::new(1.0f32) + (-u).exp());
        g * silu_u
    } else if act_mode == 0u32 {
        // Exact GELU: 0.5 * u * (1 + erf(u / sqrt(2)))
        f32::new(0.5f32) * u * (f32::new(1.0f32) + (u * f32::new(0.70710678f32)).erf())
    } else if act_mode == 1u32 {
        // Fast tanh GELU with safe clamp preventing exp overflow in tanh on any GPU
        let mut inner =
            f32::new(0.79788456f32) * (u + f32::new(0.044715f32) * u * u * u);
        if inner > f32::new(15.0f32) {
            inner = f32::new(15.0f32);
        }
        if inner < f32::new(-15.0f32) {
            inner = f32::new(-15.0f32);
        }
        f32::new(0.5f32) * u * (f32::new(1.0f32) + inner.tanh())
    } else {
        // Standalone SiLU
        u / (f32::new(1.0f32) + (-u).exp())
    }
}

/// Portable 1-thread-per-dirty-token fused Norm + Up/(Gate) + Act kernel (CPU + fallback).
///
/// Bindings (`7` explicit storage buffers, `0 B` shared memory -> WebGPU-safe across all 18 targets):
/// - `x`: `[n_dirty_tokens, d_model]` (`Compact`) or `[n_full, d_model]` (`ScatterFull`)
/// - `norm_bias`: packed `[gamma, (beta), (b_up), (b_gate)]`
/// - `w_up_gate`: `[d_ff, d_model]` (`gated = false`) or `[2 * d_ff, d_model]` (`gated = true`)
/// - `dirty_idx`: `[n_dirty_items]`
/// - `out`: `[n_dirty_tokens, d_ff]`
/// - `params`: `[eps]` (`f32`)
/// - `meta`: `[n_dirty_items, d_model, d_ff, tile_unit, norm_mode, act_mode, io_mode, flags, norm_beta_off, proj_bias_off]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_ln_up_act<F: Float>(
    x: &Array<F>,
    norm_bias: &Array<F>,
    w_up_gate: &Array<F>,
    dirty_idx: &Array<u32>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] gated: bool,
) {
    let n_dirty_items = meta[0] as usize;
    let d_model = meta[1] as usize;
    let d_ff = meta[2] as usize;
    let tile_unit = meta[3] as usize;
    let norm_mode = meta[4];
    let act_mode = meta[5];
    let io_mode = meta[6];
    let flags = meta[7];
    let norm_beta_off = meta[8] as usize;
    let proj_bias_off = meta[9] as usize;
    let has_norm_bias = flags & 1u32;
    let has_proj_bias = (flags >> 1u32) & 1u32;
    let eps = params[0];

    let n_dirty_tokens = n_dirty_items * tile_unit;
    let q_slot = ABSOLUTE_POS;
    if q_slot < n_dirty_tokens {
        let src_tok = if io_mode == 1u32 {
            let tile_slot = q_slot / tile_unit;
            let sub = q_slot - tile_slot * tile_unit;
            (dirty_idx[tile_slot] as usize) * tile_unit + sub
        } else {
            q_slot
        };
        let xbase = src_tok * d_model;
        let obase = q_slot * d_ff;

        let mut sum = f32::new(0.0f32);
        let mut sq = f32::new(0.0f32);
        for k in 0..d_model {
            let v = f32::cast_from(x[xbase + k]);
            sum += v;
            sq += v * v;
        }
        let inv_d = f32::new(1.0f32) / f32::cast_from(d_model as u32);
        let mut mean = f32::new(0.0f32);
        if norm_mode == 0u32 {
            mean = sum * inv_d;
        }
        let mut var = sq * inv_d - mean * mean;
        if var < f32::new(0.0f32) {
            var = f32::new(0.0f32);
        }
        let inv_std = f32::new(1.0f32) / (var + eps).sqrt();

        for n in 0..d_ff {
            let w_up_row = n * d_model;
            let w_gate_row = (d_ff + n) * d_model;
            let mut acc_u = f32::new(0.0f32);
            let mut acc_g = f32::new(0.0f32);
            if has_proj_bias == 1u32 {
                acc_u = f32::cast_from(norm_bias[proj_bias_off + n]);
                if gated {
                    acc_g = f32::cast_from(norm_bias[proj_bias_off + d_ff + n]);
                }
            }
            for k in 0..d_model {
                let raw = f32::cast_from(x[xbase + k]);
                let mut xn = (raw - mean) * inv_std * f32::cast_from(norm_bias[k]);
                if has_norm_bias == 1u32 {
                    xn += f32::cast_from(norm_bias[norm_beta_off + k]);
                }
                acc_u += xn * f32::cast_from(w_up_gate[w_up_row + k]);
                if gated {
                    acc_g += xn * f32::cast_from(w_up_gate[w_gate_row + k]);
                }
            }
            out[obase + n] = F::cast_from(mlp_apply_act(acc_u, acc_g, act_mode, gated));
        }
    }
}

/// Cooperative register-tiled GPU kernel fusing **LayerNorm/RMSNorm + Linear Up-Proj (and optional
/// SwiGLU Gate-Proj) + Exact/Fast GELU or SiLU** strictly for dirty tokens.
///
/// Grid: `Grid::Static(n_dirty_tokens.div_ceil(bm), d_ff.div_ceil(bn), 1)` (`CUBE_POS_X = m_tile`
/// varies fastest so concurrent workgroups share the same `W[n_tile]` slice in L2/SLC!).
///
/// - `cuda | rocm | metal` island: warp-cooperative `plane_sum` norm stats (zero extra SRAM),
///   bank-conflict-free transposed `s_x[32, bm+1]` and `s_w[32, eff_bn+1]`, `4x` K-unrolled
///   register-blocked outer-product GEMM.
/// - `default` island (Vulkan / DX12 / WebGPU): portable shared-mem tree norm reduction + the
///   same bank-conflict-free K-tiled outer-product GEMM (`7,104 B` at `bm=16, bn=32/16, nt=64`,
///   strictly `< 16 KiB` WebGPU min-spec!).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_ln_up_act_blk<F: Float>(
    x: &Array<F>,
    norm_bias: &Array<F>,
    w_up_gate: &Array<F>,
    dirty_idx: &Array<u32>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] bm: usize,
    #[comptime] bn: usize,
    #[comptime] nt: usize,
    #[comptime] gated: bool,
    #[comptime] tgt: Target,
) {
    let m_base = CUBE_POS_X as usize * bm;
    let n_base = CUBE_POS_Y as usize * bn;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;

    let n_dirty_items = meta[0] as usize;
    let d_model = meta[1] as usize;
    let d_ff = meta[2] as usize;
    let tile_unit = meta[3] as usize;
    let norm_mode = meta[4];
    let act_mode = meta[5];
    let io_mode = meta[6];
    let flags = meta[7];
    let norm_beta_off = meta[8] as usize;
    let proj_bias_off = meta[9] as usize;
    let has_norm_bias = flags & 1u32;
    let has_proj_bias = (flags >> 1u32) & 1u32;
    let eps = params[0];
    let n_dirty_tokens = n_dirty_items * tile_unit;

    let eff_bn = comptime!(if gated { 2 * bn } else { bn });
    let sx_stride = comptime!(bm + 1);
    let sw_stride = comptime!(eff_bn + 1);
    let tm = comptime!(8usize);
    let tn = comptime!(nt / 8);
    let rm = comptime!(bm / 8);
    let rn = comptime!(bn / tn);
    let rm_rn = comptime!(rm * rn);
    let gate_acc_len = comptime!(if gated { rm * rn } else { 1 });
    let load_rows = comptime!(nt / 32);
    let m_load_iters = comptime!(bm / load_rows);
    let n_load_iters = comptime!(bn / load_rows);

    let mut s_tok = SharedMemory::<u32>::new(bm);
    let mut s_mean = SharedMemory::<f32>::new(bm);
    let mut s_inv = SharedMemory::<f32>::new(bm);
    let mut s_x = SharedMemory::<f32>::new(comptime!(32 * (bm + 1)));
    let mut s_w = SharedMemory::<f32>::new(comptime!(32 * (eff_bn + 1)));

    // Cache resolved source token indices for all `bm` rows once per workgroup
    if t < bm {
        let q_slot = m_base + t;
        let mut src_tok = 0u32;
        if q_slot < n_dirty_tokens {
            if io_mode == 1u32 {
                let tile_slot = q_slot / tile_unit;
                let sub = q_slot - tile_slot * tile_unit;
                src_tok = ((dirty_idx[tile_slot] as usize) * tile_unit + sub) as u32;
            } else {
                src_tok = q_slot as u32;
            }
        }
        s_tok[t] = src_tok;
    }
    sync_cube();

    // Stage 1: Cooperative LayerNorm / RMSNorm statistics across the `bm` dirty tokens
    island! {
        cuda | rocm | metal => {
            let plane = PLANE_DIM as usize;
            let lane = (UNIT_POS % PLANE_DIM) as usize;
            let wid = (UNIT_POS / PLANE_DIM) as usize;
            let n_warps = (CUBE_DIM / PLANE_DIM) as usize;
            let mut lm = wid;
            while lm < bm {
                if m_base + lm < n_dirty_tokens {
                    let base = (s_tok[lm] as usize) * d_model;
                    let mut psum = f32::new(0.0f32);
                    let mut psq = f32::new(0.0f32);
                    let mut k = lane;
                    while k < d_model {
                        let v = f32::cast_from(x[base + k]);
                        psum += v;
                        psq += v * v;
                        k += plane;
                    }
                    let tot_sum = plane_sum(psum);
                    let tot_sq = plane_sum(psq);
                    if lane == 0usize {
                        let inv_d = f32::new(1.0f32) / f32::cast_from(d_model as u32);
                        let mut mean = f32::new(0.0f32);
                        if norm_mode == 0u32 {
                            mean = tot_sum * inv_d;
                        }
                        let mut var = tot_sq * inv_d - mean * mean;
                        if var < f32::new(0.0f32) {
                            var = f32::new(0.0f32);
                        }
                        s_mean[lm] = mean;
                        s_inv[lm] = f32::new(1.0f32) / (var + eps).sqrt();
                    }
                }
                lm += n_warps;
            }
            sync_cube();
        }
        default => {
            let mut s_rsum = SharedMemory::<f32>::new(nt);
            let mut s_rsq = SharedMemory::<f32>::new(nt);
            for lm in 0..bm {
                let mut psum = f32::new(0.0f32);
                let mut psq = f32::new(0.0f32);
                if m_base + lm < n_dirty_tokens {
                    let base = (s_tok[lm] as usize) * d_model;
                    let mut k = t;
                    while k < d_model {
                        let v = f32::cast_from(x[base + k]);
                        psum += v;
                        psq += v * v;
                        k += step;
                    }
                }
                s_rsum[t] = psum;
                s_rsq[t] = psq;
                sync_cube();
                let mut stride = CUBE_DIM / 2;
                while stride > 0 {
                    if UNIT_POS < stride {
                        let o = (UNIT_POS + stride) as usize;
                        let vs = s_rsum[o];
                        let vq = s_rsq[o];
                        s_rsum[t] += vs;
                        s_rsq[t] += vq;
                    }
                    sync_cube();
                    stride /= 2;
                }
                if t == 0usize {
                    let inv_d = f32::new(1.0f32) / f32::cast_from(d_model as u32);
                    let mut mean = f32::new(0.0f32);
                    if norm_mode == 0u32 {
                        mean = s_rsum[0] * inv_d;
                    }
                    let mut var = s_rsq[0] * inv_d - mean * mean;
                    if var < f32::new(0.0f32) {
                        var = f32::new(0.0f32);
                    }
                    s_mean[lm] = mean;
                    s_inv[lm] = f32::new(1.0f32) / (var + eps).sqrt();
                }
                sync_cube();
            }
        }
    }

    // Stage 2: K-tiled bank-conflict-free outer-product GEMM fusing norm on tile load
    let mut acc_up = Array::<f32>::new(rm_rn);
    let mut acc_gate = Array::<f32>::new(gate_acc_len);
    #[unroll]
    for idx in 0..rm_rn {
        acc_up[idx] = f32::new(0.0f32);
        if gated {
            acc_gate[idx] = f32::new(0.0f32);
        }
    }

    let load_k = t % 32usize;
    let load_row = t / 32usize;
    let ty = t / tn;
    let tx = t % tn;
    let full_m = m_base + bm <= n_dirty_tokens;
    let full_n = n_base + bn <= d_ff;

    let mut k_base = 0usize;
    while k_base < d_model {
        let k_idx = k_base + load_k;
        let full_k = k_base + 32usize <= d_model;
        let mut g_k = f32::new(0.0f32);
        let mut b_k = f32::new(0.0f32);
        if full_k || k_idx < d_model {
            g_k = f32::cast_from(norm_bias[k_idx]);
            if has_norm_bias == 1u32 {
                b_k = f32::cast_from(norm_bias[norm_beta_off + k_idx]);
            }
        }

        // Coalesced load + inline normalization into s_x[load_k, lm]
        if full_m && full_k {
            #[unroll]
            for r in 0..m_load_iters {
                let lm = load_row + r * load_rows;
                let tok = s_tok[lm] as usize;
                let raw = f32::cast_from(x[tok * d_model + k_idx]);
                s_x[load_k * sx_stride + lm] = (raw - s_mean[lm]) * s_inv[lm] * g_k + b_k;
            }
        } else {
            #[unroll]
            for r in 0..m_load_iters {
                let lm = load_row + r * load_rows;
                let mut xv = f32::new(0.0f32);
                if m_base + lm < n_dirty_tokens && k_idx < d_model {
                    let tok = s_tok[lm] as usize;
                    let raw = f32::cast_from(x[tok * d_model + k_idx]);
                    xv = (raw - s_mean[lm]) * s_inv[lm] * g_k + b_k;
                }
                s_x[load_k * sx_stride + lm] = xv;
            }
        }

        // Coalesced load W_up (and W_gate when gated=true) into s_w[load_k, ln]
        if full_n && full_k {
            #[unroll]
            for r in 0..n_load_iters {
                let ln = load_row + r * load_rows;
                let n_idx = n_base + ln;
                s_w[load_k * sw_stride + ln] = f32::cast_from(w_up_gate[n_idx * d_model + k_idx]);
                if gated {
                    s_w[load_k * sw_stride + bn + ln] =
                        f32::cast_from(w_up_gate[(d_ff + n_idx) * d_model + k_idx]);
                }
            }
        } else {
            #[unroll]
            for r in 0..n_load_iters {
                let ln = load_row + r * load_rows;
                let n_idx = n_base + ln;
                let mut wu = f32::new(0.0f32);
                if n_idx < d_ff && k_idx < d_model {
                    wu = f32::cast_from(w_up_gate[n_idx * d_model + k_idx]);
                }
                s_w[load_k * sw_stride + ln] = wu;
                if gated {
                    let mut wg = f32::new(0.0f32);
                    if n_idx < d_ff && k_idx < d_model {
                        wg = f32::cast_from(w_up_gate[(d_ff + n_idx) * d_model + k_idx]);
                    }
                    s_w[load_k * sw_stride + bn + ln] = wg;
                }
            }
        }
        sync_cube();

        // 4x K-unrolled register-blocked outer-product accumulate
        for kk_blk in 0..8usize {
            #[unroll]
            for sub in 0..4usize {
                let kk = kk_blk * 4usize + sub;
                let x_off = kk * sx_stride;
                let w_off = kk * sw_stride;
                let mut a = Array::<f32>::new(rm);
                let mut bu = Array::<f32>::new(rn);
                #[unroll]
                for mi in 0..rm {
                    a[mi] = s_x[x_off + ty + mi * tm];
                }
                #[unroll]
                for ni in 0..rn {
                    bu[ni] = s_w[w_off + tx + ni * tn];
                }
                #[unroll]
                for mi in 0..rm {
                    let av = a[mi];
                    #[unroll]
                    for ni in 0..rn {
                        acc_up[mi * rn + ni] += av * bu[ni];
                    }
                }
                if gated {
                    let mut bg = Array::<f32>::new(rn);
                    #[unroll]
                    for ni in 0..rn {
                        bg[ni] = s_w[w_off + bn + tx + ni * tn];
                    }
                    #[unroll]
                    for mi in 0..rm {
                        let av = a[mi];
                        #[unroll]
                        for ni in 0..rn {
                            acc_gate[mi * rn + ni] += av * bg[ni];
                        }
                    }
                }
            }
        }
        sync_cube();
        k_base += 32usize;
    }

    // Stage 3: Bias + GELU/SiLU/SwiGLU epilogue & compact write
    let mut b_up_reg = Array::<f32>::new(rn);
    let mut b_gate_reg = Array::<f32>::new(rn);
    #[unroll]
    for ni in 0..rn {
        let n_idx = n_base + tx + ni * tn;
        let mut bu = f32::new(0.0f32);
        let mut bg = f32::new(0.0f32);
        if has_proj_bias == 1u32 && n_idx < d_ff {
            bu = f32::cast_from(norm_bias[proj_bias_off + n_idx]);
            if gated {
                bg = f32::cast_from(norm_bias[proj_bias_off + d_ff + n_idx]);
            }
        }
        b_up_reg[ni] = bu;
        b_gate_reg[ni] = bg;
    }

    #[unroll]
    for mi in 0..rm {
        let q_slot = m_base + ty + mi * tm;
        if q_slot < n_dirty_tokens {
            let obase = q_slot * d_ff;
            #[unroll]
            for ni in 0..rn {
                let n_idx = n_base + tx + ni * tn;
                if n_idx < d_ff {
                    let u = acc_up[mi * rn + ni] + b_up_reg[ni];
                    let mut g = f32::new(0.0f32);
                    if gated {
                        g = acc_gate[mi * rn + ni] + b_gate_reg[ni];
                    }
                    out[obase + n_idx] = F::cast_from(mlp_apply_act(u, g, act_mode, gated));
                }
            }
        }
    }
}

/// Portable 1-thread-per-(dirty_token, channel) Down-Proj + Bias + Residual Scatter kernel (CPU).
///
/// Bindings (`7` explicit storage buffers, `0 B` shared memory -> WebGPU-safe across all 18 targets):
/// - `h`: compact `[n_dirty_tokens, d_ff]`
/// - `w_down`: `[d_model, d_ff]`
/// - `b_down`: `[d_model]` (read iff `has_bias == 1`)
/// - `dirty_idx`: `[n_dirty_items]`
/// - `hidden_io`: `[n_dirty_tokens, d_model]` (`Compact`) or `[n_full, d_model]` (`ScatterFull`)
/// - `params`: `[residual_scale]` (`f32`)
/// - `meta`: `[n_dirty_items, d_model, d_ff, tile_unit, io_mode, flags]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_down_scatter<F: Float>(
    h: &Array<F>,
    w_down: &Array<F>,
    b_down: &Array<F>,
    dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
) {
    let n_dirty_items = meta[0] as usize;
    let d_model = meta[1] as usize;
    let d_ff = meta[2] as usize;
    let tile_unit = meta[3] as usize;
    let io_mode = meta[4];
    let flags = meta[5];
    let has_bias = flags & 1u32;
    let has_res = (flags >> 1u32) & 1u32;
    let res_scale = params[0];

    let n_dirty_tokens = n_dirty_items * tile_unit;
    let idx = ABSOLUTE_POS;
    if idx < n_dirty_tokens * d_model {
        let q_slot = idx / d_model;
        let c = idx - q_slot * d_model;
        let out_tok = if io_mode == 1u32 {
            let tile_slot = q_slot / tile_unit;
            let sub = q_slot - tile_slot * tile_unit;
            (dirty_idx[tile_slot] as usize) * tile_unit + sub
        } else {
            q_slot
        };
        let hbase = q_slot * d_ff;
        let wbase = c * d_ff;
        let mut acc = f32::new(0.0f32);
        if has_bias == 1u32 {
            acc = f32::cast_from(b_down[c]);
        }
        for k in 0..d_ff {
            acc += f32::cast_from(h[hbase + k]) * f32::cast_from(w_down[wbase + k]);
        }
        let dst = out_tok * d_model + c;
        if has_res == 1u32 {
            acc += res_scale * f32::cast_from(hidden_io[dst]);
        }
        hidden_io[dst] = F::cast_from(acc);
    }
}

/// Cooperative register-tiled GPU kernel computing **Down-Proj (`d_ff -> d_model`) + optional bias
/// + Residual Add + Compact Write or In-Place Full-Frame Scatter** strictly for dirty tokens.
///
/// Grid: `Grid::Static(n_dirty_tokens.div_ceil(bm), d_model.div_ceil(bn), 1)`.
/// Clean tokens in `hidden_io` are never read or written (`0.00e0` guaranteed drift).
/// Strictly `7` explicit bindings and `6,464 B`–`12,672 B` shared memory (`< 16 KiB` WebGPU-safe).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_down_scatter_blk<F: Float>(
    h: &Array<F>,
    w_down: &Array<F>,
    b_down: &Array<F>,
    dirty_idx: &Array<u32>,
    hidden_io: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] bm: usize,
    #[comptime] bn: usize,
    #[comptime] nt: usize,
) {
    let m_base = CUBE_POS_X as usize * bm;
    let n_base = CUBE_POS_Y as usize * bn;
    let t = UNIT_POS as usize;

    let n_dirty_items = meta[0] as usize;
    let d_model = meta[1] as usize;
    let d_ff = meta[2] as usize;
    let tile_unit = meta[3] as usize;
    let io_mode = meta[4];
    let flags = meta[5];
    let has_bias = flags & 1u32;
    let has_res = (flags >> 1u32) & 1u32;
    let res_scale = params[0];
    let n_dirty_tokens = n_dirty_items * tile_unit;

    let sh_stride = comptime!(bm + 1);
    let sw_stride = comptime!(bn + 1);
    let tm = comptime!(8usize);
    let tn = comptime!(nt / 8);
    let rm = comptime!(bm / 8);
    let rn = comptime!(bn / tn);
    let rm_rn = comptime!(rm * rn);
    let load_rows = comptime!(nt / 32);
    let m_load_iters = comptime!(bm / load_rows);
    let n_load_iters = comptime!(bn / load_rows);

    let mut s_tok = SharedMemory::<u32>::new(bm);
    let mut s_h = SharedMemory::<f32>::new(comptime!(32 * (bm + 1)));
    let mut s_w = SharedMemory::<f32>::new(comptime!(32 * (bn + 1)));

    if t < bm {
        let q_slot = m_base + t;
        let mut out_tok = 0u32;
        if q_slot < n_dirty_tokens {
            if io_mode == 1u32 {
                let tile_slot = q_slot / tile_unit;
                let sub = q_slot - tile_slot * tile_unit;
                out_tok = ((dirty_idx[tile_slot] as usize) * tile_unit + sub) as u32;
            } else {
                out_tok = q_slot as u32;
            }
        }
        s_tok[t] = out_tok;
    }
    sync_cube();

    let mut acc = Array::<f32>::new(rm_rn);
    #[unroll]
    for idx in 0..rm_rn {
        acc[idx] = f32::new(0.0f32);
    }

    let load_k = t % 32usize;
    let load_row = t / 32usize;
    let ty = t / tn;
    let tx = t % tn;
    let full_m = m_base + bm <= n_dirty_tokens;
    let full_n = n_base + bn <= d_model;

    let mut k_base = 0usize;
    while k_base < d_ff {
        let k_idx = k_base + load_k;
        let full_k = k_base + 32usize <= d_ff;
        if full_m && full_k {
            #[unroll]
            for r in 0..m_load_iters {
                let lm = load_row + r * load_rows;
                s_h[load_k * sh_stride + lm] = f32::cast_from(h[(m_base + lm) * d_ff + k_idx]);
            }
        } else {
            #[unroll]
            for r in 0..m_load_iters {
                let lm = load_row + r * load_rows;
                let mut hv = f32::new(0.0f32);
                if m_base + lm < n_dirty_tokens && k_idx < d_ff {
                    hv = f32::cast_from(h[(m_base + lm) * d_ff + k_idx]);
                }
                s_h[load_k * sh_stride + lm] = hv;
            }
        }
        if full_n && full_k {
            #[unroll]
            for r in 0..n_load_iters {
                let ln = load_row + r * load_rows;
                let n_idx = n_base + ln;
                s_w[load_k * sw_stride + ln] = f32::cast_from(w_down[n_idx * d_ff + k_idx]);
            }
        } else {
            #[unroll]
            for r in 0..n_load_iters {
                let ln = load_row + r * load_rows;
                let n_idx = n_base + ln;
                let mut wv = f32::new(0.0f32);
                if n_idx < d_model && k_idx < d_ff {
                    wv = f32::cast_from(w_down[n_idx * d_ff + k_idx]);
                }
                s_w[load_k * sw_stride + ln] = wv;
            }
        }
        sync_cube();

        for kk_blk in 0..8usize {
            #[unroll]
            for sub in 0..4usize {
                let kk = kk_blk * 4usize + sub;
                let h_off = kk * sh_stride;
                let w_off = kk * sw_stride;
                let mut a = Array::<f32>::new(rm);
                let mut b = Array::<f32>::new(rn);
                #[unroll]
                for mi in 0..rm {
                    a[mi] = s_h[h_off + ty + mi * tm];
                }
                #[unroll]
                for ni in 0..rn {
                    b[ni] = s_w[w_off + tx + ni * tn];
                }
                #[unroll]
                for mi in 0..rm {
                    let av = a[mi];
                    #[unroll]
                    for ni in 0..rn {
                        acc[mi * rn + ni] += av * b[ni];
                    }
                }
            }
        }
        sync_cube();
        k_base += 32usize;
    }

    let mut b_reg = Array::<f32>::new(rn);
    #[unroll]
    for ni in 0..rn {
        let n_idx = n_base + tx + ni * tn;
        let mut bv = f32::new(0.0f32);
        if has_bias == 1u32 && n_idx < d_model {
            bv = f32::cast_from(b_down[n_idx]);
        }
        b_reg[ni] = bv;
    }

    #[unroll]
    for mi in 0..rm {
        let lm = ty + mi * tm;
        let q_slot = m_base + lm;
        if q_slot < n_dirty_tokens {
            let obase = (s_tok[lm] as usize) * d_model;
            #[unroll]
            for ni in 0..rn {
                let n_idx = n_base + tx + ni * tn;
                if n_idx < d_model {
                    let mut val = acc[mi * rn + ni] + b_reg[ni];
                    if has_res == 1u32 {
                        val += res_scale * f32::cast_from(hidden_io[obase + n_idx]);
                    }
                    hidden_io[obase + n_idx] = F::cast_from(val);
                }
            }
        }
    }
}

/// Shared memory bytes used by [`vision_delta_ln_up_act_blk`].
///
/// Strictly `< 16 KiB` (`16,384 B`) across ALL 18 [`crate::target::TargetProfile`]s:
/// - `CUDA / ROCm / Metal`: `6,592 B` (`16x32`), `10,688 B` (`16x64`), `12,928 B` (`32x64`/`32x32` SwiGLU).
/// - `Vulkan / DX12 / WebGPU`: `7,104 B` (`16x32`/`16x16` SwiGLU, `nt=64`), `13,952 B` (`32x64`, `nt=128`).
#[inline]
pub const fn vision_delta_ln_up_act_blk_shared_bytes(
    bm: usize,
    bn: usize,
    nt: usize,
    gated: bool,
    tgt: Target,
) -> usize {
    let eff_bn = if gated { 2 * bn } else { bn };
    let base_elems = 3 * bm + 32 * (bm + 1) + 32 * (eff_bn + 1);
    let red_elems = match tgt {
        Target::Cuda | Target::Rocm | Target::Metal => 0,
        Target::Vulkan | Target::WebGpu | Target::Cpu => 2 * nt,
    };
    (base_elems + red_elems) * std::mem::size_of::<f32>()
}

/// Shared memory bytes used by [`vision_delta_down_scatter_blk`].
///
/// Strictly `< 16 KiB` (`16,384 B`) across ALL 18 [`crate::target::TargetProfile`]s:
/// `6,464 B` (`16x32`), `10,560 B` (`16x64`), `12,672 B` (`32x64`).
#[inline]
pub const fn vision_delta_down_scatter_blk_shared_bytes(bm: usize, bn: usize) -> usize {
    (bm + 32 * (bm + 1) + 32 * (bn + 1)) * std::mem::size_of::<f32>()
}
