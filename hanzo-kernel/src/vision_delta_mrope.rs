//! Sparse Dirty-Tile 3D M-RoPE GPU DSL kernels for Delta-Vision Transformers.
//!
//! Completes the 100% GPU-resident Delta-Vision pipeline alongside
//! [`crate::vision_tile_diff::vision_tile_diff_mask`] ->
//! [`crate::vision_tile_diff::vision_dirty_mask_compact`] ->
//! [`crate::vision_delta::vision_delta_gather_merge`]:
//!
//! Applies interleaved 3D M-RoPE `(t, h, w)` (plus `Sectioned3D` and `PerAxis2D`) rotary
//! embeddings **strictly to the `N_dirty` compacted dirty macro-tiles** (`dirty_indices:
//! [n_dirty]`, `m × m = 4` patches per tile) directly on GPU using each tile's true original
//! spatial `(t, h, w)` coordinates — bit-exact (`max_abs_err < 1e-5`) against full-frame
//! [`crate::vision::vision_mrope_qk`] while skipping 85–95% of unchanged desktop tokens and
//! eliminating full-frame `cos`/`sin` table allocation & DRAM reads!
//!
//! - **Cooperative workgroup-per-dirty-tile (`vision_delta_mrope_qk_blk`)**:
//!   - Stage 1: computes exact `cos`/`sin` for the dirty macro-tile's `4 × (d/2)` frequency pairs
//!     once into `2,048 B` (`2.0 KiB`) shared memory (`s_cos`, `s_sin`) — `32×` fewer trig SFU
//!     calls when shared across `16 Q + 16 K` heads.
//!   - Stage 2: rotates all `4 × (n_q_heads + n_kv_heads) × (d/2)` pairs in stride-1 coalesced
//!     memory order across both **Compact** (`[n_dirty * 4, heads, d]`) and **In-Place Full-Frame
//!     Scatter** (`[total_tokens, heads, d]`, merged or raster) layouts.
//! - **WebGPU min-spec safe**: strictly `7` explicit storage bindings (`max_bindings = 8` safe)
//!   and `2,048 B` shared memory (`< 16 KiB` ceiling) across all 18 [`TargetProfile`]s.

use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::{VisionGridThw, VisionMRoPEConfig, VisionRopeMode};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

#[cfg(test)]
#[path = "vision_delta_mrope_tests.rs"]
mod vision_delta_mrope_tests;

/// Default maximum `head_dim` supported by [`vision_delta_mrope_qk_blk`] (`max_d2 = 64`).
pub const VISION_DELTA_MROPE_MAX_D: usize = 128;

/// Default maximum sub-patches per macro-tile (`2 × 2 = 4`).
pub const VISION_DELTA_MROPE_MAX_UNIT: usize = 4;

/// Header length before per-frequency axis tags `slot_axis[0..d/2]` in `meta`.
pub const VISION_DELTA_MROPE_META_HEADER: usize = 10;

/// Token addressing layout for [`vision_delta_mrope_qk`] / [`vision_delta_mrope_qk_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaMRoPEIoMode {
    /// Compacted dirty buffers: `q/q_out: [n_dirty * m*m, n_q_heads, d]`,
    /// `k/k_out: [n_dirty * m*m, n_kv_heads, d]`. Patch `(slot, sub)` lives at `slot * m*m + sub`
    /// while rotating with `dirty_indices[slot]`'s true `(t, h, w)` coordinates.
    Compact = 0,
    /// Full-frame persistent GPU cache in Qwen3.5-VL / Zen 7 `m × m` merged-tile order:
    /// reads & writes strictly at `full_tok = dirty_indices[slot] * m*m + sub`.
    ScatterFullMerged = 1,
    /// Full-frame persistent GPU cache in raster `(t, h, w)` order:
    /// reads & writes strictly at `full_tok = (ti * h + br*m + ir) * w + (bc*m + ic)`.
    ScatterFullRaster = 2,
}

/// Compact resolution-independent rotary frequency & axis bank derived from [`VisionMRoPEConfig`].
///
/// Size is only `d/2` floats (`128 B` at `head_dim = 64`, `256 B` at `head_dim = 128`) — uploaded
/// once per model and reused across any frame resolution, burst length, or dirty tile set.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionDeltaMRoPEFreqBank {
    pub head_dim: usize,
    pub spatial_merge_size: usize,
    pub interleaved_pairs: bool,
    /// `0` = T, `1` = H, `2` = W for each rotary pair `j in 0..head_dim/2`.
    pub slot_axis: Vec<u32>,
    /// Inverse frequencies `inv_freq[j]` (`f32`) matching [`VisionMRoPEConfig::build_tables`].
    pub inv_freq: Vec<f32>,
}

impl VisionDeltaMRoPEFreqBank {
    /// Build exact frequency & axis tables matching [`VisionMRoPEConfig::build_tables`].
    pub fn from_config(cfg: &VisionMRoPEConfig) -> Self {
        let half = cfg.head_dim / 2;
        assert_eq!(cfg.head_dim % 2, 0, "head_dim {} must be even", cfg.head_dim);
        assert_eq!(
            cfg.mrope_section[0] + cfg.mrope_section[1] + cfg.mrope_section[2],
            half,
            "mrope_section {:?} must sum to head_dim/2 ({half})",
            cfg.mrope_section
        );
        let mut slot_axis = vec![0u32; half];
        let mut inv_freq = vec![0.0f32; half];

        match cfg.mode {
            VisionRopeMode::Interleaved3D => {
                let mut rem = cfg.mrope_section;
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
                    slot_axis[j] = picked as u32;
                    inv_freq[j] = 1.0f32 / cfg.theta.powf(2.0 * j as f32 / cfg.head_dim as f32);
                }
            }
            VisionRopeMode::Sectioned3D => {
                let [st, sh, _sw] = cfg.mrope_section;
                for j in 0..half {
                    slot_axis[j] = if j < st {
                        0
                    } else if j < st + sh {
                        1
                    } else {
                        2
                    };
                    inv_freq[j] = 1.0f32 / cfg.theta.powf(2.0 * j as f32 / cfg.head_dim as f32);
                }
            }
            VisionRopeMode::PerAxis2D => {
                let [st, sh, sw] = cfg.mrope_section;
                for j in 0..st {
                    slot_axis[j] = 0;
                    inv_freq[j] = 1.0f32 / cfg.theta.powf(j as f32 / st.max(1) as f32);
                }
                for j in 0..sh {
                    slot_axis[st + j] = 1;
                    inv_freq[st + j] = 1.0f32 / cfg.theta.powf(j as f32 / sh.max(1) as f32);
                }
                for j in 0..sw {
                    slot_axis[st + sh + j] = 2;
                    inv_freq[st + sh + j] = 1.0f32 / cfg.theta.powf(j as f32 / sw.max(1) as f32);
                }
            }
        }

        Self {
            head_dim: cfg.head_dim,
            spatial_merge_size: cfg.spatial_merge_size.max(1),
            interleaved_pairs: cfg.interleaved_pairs,
            slot_axis,
            inv_freq,
        }
    }

    /// Build `meta: [10 + d/2]` (`u32`) encoding grid geometry, IO mode, temporal offset, and
    /// per-pair axis tags for [`vision_delta_mrope_qk`] / [`vision_delta_mrope_qk_blk`].
    #[allow(clippy::too_many_arguments)]
    pub fn pack_meta(
        &self,
        n_dirty: usize,
        grid: VisionGridThw,
        n_q_heads: usize,
        n_kv_heads: usize,
        io_mode: VisionDeltaMRoPEIoMode,
        t_offset: usize,
    ) -> Vec<u32> {
        let mut meta = Vec::with_capacity(VISION_DELTA_MROPE_META_HEADER + self.slot_axis.len());
        meta.extend_from_slice(&[
            n_dirty as u32,
            grid.h as u32,
            grid.w as u32,
            n_q_heads as u32,
            n_kv_heads as u32,
            self.head_dim as u32,
            self.spatial_merge_size as u32,
            self.interleaved_pairs as u32,
            io_mode as u32,
            t_offset as u32,
        ]);
        meta.extend_from_slice(&self.slot_axis);
        meta
    }
}

/// Portable 1-thread-per-(dirty_patch, head) sparse 3D M-RoPE kernel (CPU + general fallback).
///
/// Bindings (`7` explicit storage buffers -> WebGPU `max_bindings = 8` safe):
/// - `q`, `k`: input Q/K projections (compact `[n_dirty * m*m, heads, d]` or full-frame)
/// - `dirty_indices`: `[n_dirty]` (`u32` macro-tile indices in `0..n_merged`)
/// - `inv_freq`: `[d/2]` (`f32`)
/// - `q_out`, `k_out`: rotated Q/K outputs (same addressing layout as `q`/`k`)
/// - `meta`: `[n_dirty, h, w, n_q_heads, n_kv_heads, d, merge_size, interleaved_pairs, io_mode, t_offset, slot_axis[0..d/2]...]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_mrope_qk<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    dirty_indices: &Array<u32>,
    inv_freq: &Array<f32>,
    q_out: &mut Array<F>,
    k_out: &mut Array<F>,
    meta: &Array<u32>,
) {
    let n_dirty = meta[0] as usize;
    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let n_q_heads = meta[3] as usize;
    let n_kv_heads = meta[4] as usize;
    let d = meta[5] as usize;
    let m = meta[6] as usize;
    let interleaved = meta[7];
    let io_mode = meta[8];
    let t_offset = meta[9] as usize;

    let unit = m * m;
    let total_heads = n_q_heads + n_kv_heads;
    let row = ABSOLUTE_POS;
    if row < n_dirty * unit * total_heads {
        let head = row % total_heads;
        let p_idx = row / total_heads;
        let slot = p_idx / unit;
        let sub = p_idx - slot * unit;

        let tile_idx = dirty_indices[slot] as usize;
        let mh = h / m;
        let mw = w / m;
        let per_frame = mh * mw;
        let ti = tile_idx / per_frame;
        let rem = tile_idx - ti * per_frame;
        let br = rem / mw;
        let bc = rem - br * mw;
        let ir = sub / m;
        let ic = sub - ir * m;

        let tf = f32::cast_from((t_offset + ti) as u32);
        let hf = f32::cast_from((br * m + ir) as u32);
        let wf = f32::cast_from((bc * m + ic) as u32);
        let tok = if io_mode == 0u32 {
            slot * unit + sub
        } else if io_mode == 1u32 {
            tile_idx * unit + sub
        } else {
            (ti * h + br * m + ir) * w + (bc * m + ic)
        };

        let d2 = d / 2;
        if head < n_q_heads {
            let qb = (tok * n_q_heads + head) * d;
            for j in 0..d2 {
                let ax = meta[10usize + j];
                let mut pos = wf;
                if ax == 0u32 {
                    pos = tf;
                } else if ax == 1u32 {
                    pos = hf;
                }
                let angle = pos * inv_freq[j];
                let c = angle.cos();
                let s = angle.sin();
                if interleaved == 1u32 {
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
                let ax = meta[10usize + j];
                let mut pos = wf;
                if ax == 0u32 {
                    pos = tf;
                } else if ax == 1u32 {
                    pos = hf;
                }
                let angle = pos * inv_freq[j];
                let c = angle.cos();
                let s = angle.sin();
                if interleaved == 1u32 {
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

/// Cooperative workgroup-per-dirty-tile sparse 3D M-RoPE GPU kernel
/// (`Grid::Static(n_dirty, 1, 1)`).
///
/// Stage 1 computes each dirty macro-tile's `unit × (d/2)` rotary `(cos, sin)` pairs once into
/// `2,048 B` (`2.0 KiB`) shared memory (`s_cos`, `s_sin`) using the tile's exact original
/// `(t, h, w)` coordinates. Stage 2 rotates all Q and K heads in stride-1 coalesced order.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_mrope_qk_blk<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    dirty_indices: &Array<u32>,
    inv_freq: &Array<f32>,
    q_out: &mut Array<F>,
    k_out: &mut Array<F>,
    meta: &Array<u32>,
    #[comptime] max_unit: usize,
    #[comptime] max_d2: usize,
) {
    let slot = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;

    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let n_q_heads = meta[3] as usize;
    let n_kv_heads = meta[4] as usize;
    let d = meta[5] as usize;
    let m = meta[6] as usize;
    let interleaved = meta[7];
    let io_mode = meta[8];
    let t_offset = meta[9] as usize;

    let d2 = d / 2;
    let unit = m * m;
    let tile_idx = dirty_indices[slot] as usize;
    let mh = h / m;
    let mw = w / m;
    let per_frame = mh * mw;
    let ti = tile_idx / per_frame;
    let rem = tile_idx - ti * per_frame;
    let br = rem / mw;
    let bc = rem - br * mw;

    let mut s_cos = SharedMemory::<f32>::new(max_unit * max_d2);
    let mut s_sin = SharedMemory::<f32>::new(max_unit * max_d2);

    // Stage 1: Compute exact (cos, sin) for all sub-patches of this dirty macro-tile once in SRAM.
    let total_cs = unit * d2;
    let mut p = t;
    while p < total_cs {
        let sub = p / d2;
        let j = p - sub * d2;
        let ir = sub / m;
        let ic = sub - ir * m;
        let ax = meta[10usize + j];
        let mut pos = f32::cast_from((bc * m + ic) as u32);
        if ax == 0u32 {
            pos = f32::cast_from((t_offset + ti) as u32);
        } else if ax == 1u32 {
            pos = f32::cast_from((br * m + ir) as u32);
        }
        let angle = pos * inv_freq[j];
        s_cos[p] = angle.cos();
        s_sin[p] = angle.sin();
        p += step;
    }
    sync_cube();

    // Stage 2: Coalesced stride-1 rotation across all (sub, head, j) pairs of the dirty macro-tile.
    let total_heads = n_q_heads + n_kv_heads;
    let work = unit * total_heads * d2;
    let mut idx = t;
    while idx < work {
        let j = idx % d2;
        let rem_h = idx / d2;
        let head = rem_h % total_heads;
        let sub = rem_h / total_heads;
        let c = s_cos[sub * d2 + j];
        let s = s_sin[sub * d2 + j];
        let tok = if io_mode == 0u32 {
            slot * unit + sub
        } else if io_mode == 1u32 {
            tile_idx * unit + sub
        } else {
            let ir = sub / m;
            let ic = sub - ir * m;
            (ti * h + br * m + ir) * w + (bc * m + ic)
        };
        if head < n_q_heads {
            let qb = (tok * n_q_heads + head) * d;
            if interleaved == 1u32 {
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
        } else {
            let kv = head - n_q_heads;
            let kb = (tok * n_kv_heads + kv) * d;
            if interleaved == 1u32 {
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
        idx += step;
    }
}

/// Shared memory bytes used by [`vision_delta_mrope_qk_blk`] (`s_cos` + `s_sin` in `f32`).
/// At `max_unit = 4, max_d2 = 64`: `2 * 4 * 64 * 4 = 2,048 B` (`2.0 KiB`, < 13% of 16 KiB WebGPU).
#[inline]
pub const fn vision_delta_mrope_qk_blk_shared_bytes(max_unit: usize, max_d2: usize) -> usize {
    2 * max_unit * max_d2 * std::mem::size_of::<f32>()
}

/// Launch descriptor for [`vision_delta_mrope_qk_blk`].
pub fn vision_delta_mrope_qk_blk_spec(nt: usize, max_unit: usize, max_d2: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_mrope_qk_blk",
        nt as u32,
        vision_delta_mrope_qk_blk_shared_bytes(max_unit, max_d2),
    )
}

/// Validate [`vision_delta_mrope_qk_blk`] against `profile`.
pub fn vision_delta_mrope_qk_blk_validate(
    profile: &TargetProfile,
    nt: usize,
    max_unit: usize,
    max_d2: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_mrope_qk_blk_spec(nt, max_unit, max_d2))
}

/// Target-validated launch schedule for [`vision_delta_mrope_qk_blk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaMRoPETargetPlan {
    pub delta_mrope_spec: LaunchSpec,
}

/// Compute and validate the optimal sparse dirty-tile 3D M-RoPE schedule on any of the 18
/// [`TargetProfile`]s.
pub fn plan_vision_delta_mrope_for_profile(
    profile: &TargetProfile,
    max_d: usize,
) -> Result<VisionDeltaMRoPETargetPlan, LaunchValidationError> {
    let nt = profile.recommended_norm_nt(128);
    let spec = vision_delta_mrope_qk_blk_spec(nt, VISION_DELTA_MROPE_MAX_UNIT, max_d / 2);
    profile.validate_launch(&spec)?;
    Ok(VisionDeltaMRoPETargetPlan {
        delta_mrope_spec: spec,
    })
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_mrope_qk`] /
/// [`vision_delta_mrope_qk_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_mrope_qk_handles<R: Runtime>(
    client: &ComputeClient<R>,
    q_handle: &cubecl::server::Handle,
    q_len: usize,
    k_handle: &cubecl::server::Handle,
    k_len: usize,
    dirty_indices_handle: &cubecl::server::Handle,
    n_dirty: usize,
    inv_freq_handle: &cubecl::server::Handle,
    inv_freq_len: usize,
    q_out_handle: &cubecl::server::Handle,
    k_out_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    meta_len: usize,
    merge_size: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    let unit = merge_size * merge_size;
    let use_blk = profile.target != Target::Cpu
        && unit <= VISION_DELTA_MROPE_MAX_UNIT
        && inv_freq_len <= VISION_DELTA_MROPE_MAX_D / 2;
    if !use_blk {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_mrope_qk", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (n_dirty * unit * (n_q_heads + n_kv_heads)) as u32;
        let grid = rows.div_ceil(block).max(1);
        unsafe {
            vision_delta_mrope_qk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(grid, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_handle.clone(), k_len),
                ArrayArg::from_raw_parts(dirty_indices_handle.clone(), n_dirty),
                ArrayArg::from_raw_parts(inv_freq_handle.clone(), inv_freq_len),
                ArrayArg::from_raw_parts(q_out_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_out_handle.clone(), k_len),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len),
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        let max_d2 = VISION_DELTA_MROPE_MAX_D / 2;
        vision_delta_mrope_qk_blk_validate(&profile, nt, VISION_DELTA_MROPE_MAX_UNIT, max_d2)?;
        unsafe {
            vision_delta_mrope_qk_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_dirty as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_handle.clone(), k_len),
                ArrayArg::from_raw_parts(dirty_indices_handle.clone(), n_dirty),
                ArrayArg::from_raw_parts(inv_freq_handle.clone(), inv_freq_len),
                ArrayArg::from_raw_parts(q_out_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_out_handle.clone(), k_len),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len),
                VISION_DELTA_MROPE_MAX_UNIT,
                max_d2,
            );
        }
    }
    Ok(())
}

/// Target-validated host slice launcher for sparse dirty-tile 3D M-RoPE.
///
/// For `ScatterFull*` modes, pass the existing rotated `initial_q_out`/`initial_k_out` cache (or
/// `None` to zero-initialize); only tokens belonging to `dirty_indices` are overwritten.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_mrope_qk_run<R: Runtime>(
    client: &ComputeClient<R>,
    q: &[f32],
    k: &[f32],
    dirty_indices: &[u32],
    initial_q_out: Option<&[f32]>,
    initial_k_out: Option<&[f32]>,
    grid: VisionGridThw,
    n_q_heads: usize,
    n_kv_heads: usize,
    cfg: &VisionMRoPEConfig,
    io_mode: VisionDeltaMRoPEIoMode,
    t_offset: usize,
) -> Result<(Vec<f32>, Vec<f32>), LaunchValidationError> {
    let init_q = initial_q_out
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0.0f32; q.len()]);
    let init_k = initial_k_out
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0.0f32; k.len()]);
    if dirty_indices.is_empty() {
        return Ok((init_q, init_k));
    }
    let bank = VisionDeltaMRoPEFreqBank::from_config(cfg);
    let meta = bank.pack_meta(
        dirty_indices.len(),
        grid,
        n_q_heads,
        n_kv_heads,
        io_mode,
        t_offset,
    );
    let qh = client.create_from_slice(f32::as_bytes(q));
    let kh = client.create_from_slice(f32::as_bytes(k));
    let dh = client.create_from_slice(u32::as_bytes(dirty_indices));
    let ifh = client.create_from_slice(f32::as_bytes(&bank.inv_freq));
    let qoh = client.create_from_slice(f32::as_bytes(&init_q));
    let koh = client.create_from_slice(f32::as_bytes(&init_k));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_delta_mrope_qk_handles::<R>(
        client,
        &qh,
        q.len(),
        &kh,
        k.len(),
        &dh,
        dirty_indices.len(),
        &ifh,
        bank.inv_freq.len(),
        &qoh,
        &koh,
        &mh,
        meta.len(),
        bank.spatial_merge_size,
        n_q_heads,
        n_kv_heads,
    )?;
    let qo = f32::from_bytes(&client.read_one_unchecked(qoh)).to_vec();
    let ko = f32::from_bytes(&client.read_one_unchecked(koh)).to_vec();
    Ok((qo, ko))
}

/// Exact CPU `f32` reference oracle for [`vision_delta_mrope_qk`] / [`vision_delta_mrope_qk_blk`].
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_mrope_qk_ref(
    q: &[f32],
    k: &[f32],
    dirty_indices: &[u32],
    initial_q_out: Option<&[f32]>,
    initial_k_out: Option<&[f32]>,
    grid: VisionGridThw,
    n_q_heads: usize,
    n_kv_heads: usize,
    cfg: &VisionMRoPEConfig,
    io_mode: VisionDeltaMRoPEIoMode,
    t_offset: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut qo = initial_q_out
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0.0f32; q.len()]);
    let mut ko = initial_k_out
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0.0f32; k.len()]);
    if dirty_indices.is_empty() {
        return (qo, ko);
    }
    let bank = VisionDeltaMRoPEFreqBank::from_config(cfg);
    let d = bank.head_dim;
    let d2 = d / 2;
    let m = bank.spatial_merge_size;
    let unit = m * m;
    let mh = grid.h / m;
    let mw = grid.w / m;
    let per_frame = mh * mw;

    for (slot, &raw_tile) in dirty_indices.iter().enumerate() {
        let tile_idx = raw_tile as usize;
        let ti = tile_idx / per_frame;
        let rem = tile_idx % per_frame;
        let br = rem / mw;
        let bc = rem % mw;
        for sub in 0..unit {
            let ir = sub / m;
            let ic = sub % m;
            let tf = (t_offset + ti) as f32;
            let hf = (br * m + ir) as f32;
            let wf = (bc * m + ic) as f32;
            let tok = match io_mode {
                VisionDeltaMRoPEIoMode::Compact => slot * unit + sub,
                VisionDeltaMRoPEIoMode::ScatterFullMerged => tile_idx * unit + sub,
                VisionDeltaMRoPEIoMode::ScatterFullRaster => {
                    (ti * grid.h + br * m + ir) * grid.w + (bc * m + ic)
                }
            };
            for j in 0..d2 {
                let pos = match bank.slot_axis[j] {
                    0 => tf,
                    1 => hf,
                    _ => wf,
                };
                let angle = pos * bank.inv_freq[j];
                let (c, s) = (angle.cos(), angle.sin());
                for head in 0..n_q_heads {
                    let qb = (tok * n_q_heads + head) * d;
                    let (i0, i1) = if bank.interleaved_pairs {
                        (qb + 2 * j, qb + 2 * j + 1)
                    } else {
                        (qb + j, qb + j + d2)
                    };
                    qo[i0] = q[i0] * c - q[i1] * s;
                    qo[i1] = q[i0] * s + q[i1] * c;
                }
                for kv in 0..n_kv_heads {
                    let kb = (tok * n_kv_heads + kv) * d;
                    let (i0, i1) = if bank.interleaved_pairs {
                        (kb + 2 * j, kb + 2 * j + 1)
                    } else {
                        (kb + j, kb + j + d2)
                    };
                    ko[i0] = k[i0] * c - k[i1] * s;
                    ko[i1] = k[i0] * s + k[i1] * c;
                }
            }
        }
    }
    (qo, ko)
}

fn build_vision_delta_mrope_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    max_unit: usize,
    max_d2: usize,
    nt: usize,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let q = builder.input_array(ty_f).into();
    let k = builder.input_array(ty_f).into();
    let dirty_indices = builder.input_array(ty_u32).into();
    let inv_freq = builder.input_array(ty_f32).into();
    let q_out = builder.output_array(ty_f).into();
    let k_out = builder.output_array(ty_f).into();
    let meta = builder.input_array(ty_u32).into();
    vision_delta_mrope_qk_blk::expand::<F>(
        &mut builder.scope,
        q,
        k,
        dirty_indices,
        inv_freq,
        q_out,
        k_out,
        meta,
        max_unit,
        max_d2,
    );
    let entry = format!(
        "vision_delta_mrope_qk_blk_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`vision_delta_mrope_qk_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_mrope_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_mrope_blk_def::<F>(
            new_cuda_builder(),
            VISION_DELTA_MROPE_MAX_UNIT,
            max_d / 2,
            nt,
        ),
        arch,
    )
}

/// Lower [`vision_delta_mrope_qk_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_mrope_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_mrope_blk_def::<F>(
            new_hip_builder(arch),
            VISION_DELTA_MROPE_MAX_UNIT,
            max_d / 2,
            nt,
        ),
        arch,
    )
}

/// Lower [`vision_delta_mrope_qk_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_mrope_metal<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_mrope_blk_def::<F>(
        new_metal_builder(),
        VISION_DELTA_MROPE_MAX_UNIT,
        max_d / 2,
        nt,
    ))
}

/// Lower [`vision_delta_mrope_qk_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_mrope_wgsl<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_mrope_blk_def::<F>(
        new_wgsl_builder(),
        VISION_DELTA_MROPE_MAX_UNIT,
        max_d / 2,
        nt,
    ))
}
