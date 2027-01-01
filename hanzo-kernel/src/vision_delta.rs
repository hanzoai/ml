//! Delta-Vision Sparse Dirty-Tile Gather + Fused RMSNorm/LayerNorm + 2×2 Spatial Merge DSL kernel.
//!
//! For high-FPS desktop/UI and video vision streams, ~90% of `2×2` macro-tiles are unchanged between
//! consecutive frames. Instead of re-normalizing and re-merging all `n_merged` tiles every frame,
//! [`vision_delta_gather_merge`] / [`vision_delta_gather_merge_blk`] takes a compact list of dirty
//! macro-tile indices `dirty_indices: [n_dirty]`, gathers each dirty tile's 4 spatial sub-patches
//! directly from `patches: [n_patches, d_in]` on GPU, fuses RMSNorm (or zero-bias LayerNorm) +
//! `2×2` spatial merge concatenation, and scatters the result in-place into persistent
//! `cache[tile_idx]` (`[n_merged, d_out]`) with **zero host-device round-trip**.
//!
//! Lowers from one Rust source across all 18 [`TargetProfile`]s: CUDA (`sm_80`/`sm_90`/`sm_121`),
//! ROCm/HIP (`gfx1151` Strix Halo / RDNA3 / RDNA4 / `gfx942` CDNA), Apple Metal MSL, Vulkan SPIR-V
//! (Intel Arc / RADV / PS5), WGPU/WGSL (Xbox DX12 / Windows DX12 / WebGPU), and CPU.

use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::VisionGridThw;
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

#[cfg(test)]
#[path = "vision_delta_tests.rs"]
mod vision_delta_tests;
#[cfg(all(test, feature = "metal"))]
pub(crate) use vision_delta_tests::verify_and_bench_vision_delta_metal;

/// Normalization law fused into [`vision_delta_gather_merge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaNormMode {
    /// RMSNorm: `x / sqrt(mean(x^2) + eps) * gamma` (canonical default for delta-vision).
    RmsNorm = 0,
    /// Zero-bias LayerNorm: `(x - mean(x)) / sqrt(var(x) + eps) * gamma` (parity with
    /// [`crate::vision::vision_patch_merge_norm`] when `beta == 0`).
    LayerNormZeroBias = 1,
}

/// Portable 1-thread-per-dirty-tile delta gather + fused RMSNorm/LayerNorm + `m×m` spatial merge
/// + in-place scatter into `cache[tile_idx]` (CPU + GPU).
///
/// Layouts:
/// - `patches: [n_patches, d_in]`
/// - `gamma: [d_in]` when `postshuffle == 0`, or `[m*m*d_in]` when `postshuffle == 1`
/// - `dirty_indices: [n_dirty]` (`u32` macro-tile indices in `0..n_merged`)
/// - `cache: [n_merged, m*m*d_in]` (updated strictly at `cache[dirty_indices[slot]]`)
/// - `eps: [1]` (`f32`)
/// - `meta: [n_dirty, h, w, d_in, merge_size, raster_input, postshuffle_norm, norm_mode]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_gather_merge<F: Float>(
    patches: &Array<F>,
    gamma: &Array<F>,
    dirty_indices: &Array<u32>,
    cache: &mut Array<F>,
    eps: &Array<f32>,
    meta: &Array<u32>,
) {
    let n_dirty = meta[0] as usize;
    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let d_in = meta[3] as usize;
    let m = meta[4] as usize;
    let raster = meta[5];
    let postshuffle = meta[6];
    let norm_mode = meta[7];
    let slot = ABSOLUTE_POS;
    if slot < n_dirty {
        let tile_idx = dirty_indices[slot] as usize;
        let unit = m * m;
        let d_out = unit * d_in;
        let mh = h / m;
        let mw = w / m;
        let per_frame = mh * mw;
        let ti = tile_idx / per_frame;
        let rem = tile_idx - ti * per_frame;
        let br = rem / mw;
        let bc = rem - br * mw;
        let obase = tile_idx * d_out;
        let eps_v = eps[0];

        if postshuffle == 1 {
            let mut sum = 0.0f32;
            let mut sq_sum = 0.0f32;
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub - ir * m;
                let in_tok = if raster == 1 {
                    (ti * h + br * m + ir) * w + (bc * m + ic)
                } else {
                    tile_idx * unit + sub
                };
                let ibase = in_tok * d_in;
                for c in 0..d_in {
                    let v = f32::cast_from(patches[ibase + c]);
                    sum += v;
                    sq_sum += v * v;
                }
            }
            let inv_n = 1.0f32 / (d_out as f32);
            let mut mean = 0.0f32;
            if norm_mode == 1 {
                mean = sum * inv_n;
            }
            let mut second = sq_sum * inv_n - mean * mean;
            if second < 0.0f32 {
                second = 0.0f32;
            }
            let inv_scale = 1.0f32 / (second + eps_v).sqrt();
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub - ir * m;
                let in_tok = if raster == 1 {
                    (ti * h + br * m + ir) * w + (bc * m + ic)
                } else {
                    tile_idx * unit + sub
                };
                let ibase = in_tok * d_in;
                let osub = sub * d_in;
                for c in 0..d_in {
                    let k = osub + c;
                    let v = (f32::cast_from(patches[ibase + c]) - mean) * inv_scale;
                    cache[obase + k] = F::cast_from(v * f32::cast_from(gamma[k]));
                }
            }
        } else {
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub - ir * m;
                let in_tok = if raster == 1 {
                    (ti * h + br * m + ir) * w + (bc * m + ic)
                } else {
                    tile_idx * unit + sub
                };
                let ibase = in_tok * d_in;
                let mut sum = 0.0f32;
                let mut sq_sum = 0.0f32;
                for c in 0..d_in {
                    let v = f32::cast_from(patches[ibase + c]);
                    sum += v;
                    sq_sum += v * v;
                }
                let inv_n = 1.0f32 / (d_in as f32);
                let mut mean = 0.0f32;
                if norm_mode == 1 {
                    mean = sum * inv_n;
                }
                let mut second = sq_sum * inv_n - mean * mean;
                if second < 0.0f32 {
                    second = 0.0f32;
                }
                let inv_scale = 1.0f32 / (second + eps_v).sqrt();
                let osub = obase + sub * d_in;
                for c in 0..d_in {
                    let v = (f32::cast_from(patches[ibase + c]) - mean) * inv_scale;
                    cache[osub + c] = F::cast_from(v * f32::cast_from(gamma[c]));
                }
            }
        }
    }
}

/// Cooperative workgroup-per-dirty-tile delta gather + fused RMSNorm/LayerNorm + `2×2` spatial
/// merge + in-place GPU cache scatter (`Grid::Static(n_dirty, 1, 1)`).
///
/// Uses `2 * nt * 4` bytes of shared memory (`1,024 B` at `nt = 128`, fitting every target from
/// `16 KiB` WebGPU min-spec up through `64 KiB` ROCm/CUDA) with `island!` `plane_sum` warp/SIMD
/// reduction on Apple Metal & AMD ROCm and portable shared-memory tree reduction elsewhere.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_gather_merge_blk<F: Float>(
    patches: &Array<F>,
    gamma: &Array<F>,
    dirty_indices: &Array<u32>,
    cache: &mut Array<F>,
    eps: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] nt: usize,
    #[comptime] tgt: Target,
) {
    let slot = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let d_in = meta[3] as usize;
    let m = meta[4] as usize;
    let raster = meta[5];
    let postshuffle = meta[6];
    let norm_mode = meta[7];

    let tile_idx = dirty_indices[slot] as usize;
    let unit = m * m;
    let d_out = unit * d_in;
    let mh = h / m;
    let mw = w / m;
    let per_frame = mh * mw;
    let ti = tile_idx / per_frame;
    let rem = tile_idx - ti * per_frame;
    let br = rem / mw;
    let bc = rem - br * mw;
    let obase = tile_idx * d_out;
    let eps_v = eps[0];
    let mut s_sum = SharedMemory::<f32>::new(nt);
    let mut s_sq = SharedMemory::<f32>::new(nt);

    if postshuffle == 1 {
        let mut psum = 0.0f32;
        let mut psq = 0.0f32;
        let mut idx = t;
        while idx < d_out {
            let sub = idx / d_in;
            let c = idx - sub * d_in;
            let ir = sub / m;
            let ic = sub - ir * m;
            let in_tok = if raster == 1 {
                (ti * h + br * m + ir) * w + (bc * m + ic)
            } else {
                tile_idx * unit + sub
            };
            let v = f32::cast_from(patches[in_tok * d_in + c]);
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
        let inv_n = 1.0f32 / (d_out as f32);
        let mut mean = 0.0f32;
        if norm_mode == 1 {
            mean = tot_sum * inv_n;
        }
        let mut second = tot_sq * inv_n - mean * mean;
        if second < 0.0f32 {
            second = 0.0f32;
        }
        let inv_scale = 1.0f32 / (second + eps_v).sqrt();
        let mut idx2 = t;
        while idx2 < d_out {
            let sub = idx2 / d_in;
            let c = idx2 - sub * d_in;
            let ir = sub / m;
            let ic = sub - ir * m;
            let in_tok = if raster == 1 {
                (ti * h + br * m + ir) * w + (bc * m + ic)
            } else {
                tile_idx * unit + sub
            };
            let v = (f32::cast_from(patches[in_tok * d_in + c]) - mean) * inv_scale;
            cache[obase + idx2] = F::cast_from(v * f32::cast_from(gamma[idx2]));
            idx2 += step;
        }
    } else {
        for sub in 0..unit {
            let ir = sub / m;
            let ic = sub - ir * m;
            let in_tok = if raster == 1 {
                (ti * h + br * m + ir) * w + (bc * m + ic)
            } else {
                tile_idx * unit + sub
            };
            let ibase = in_tok * d_in;
            let mut psum = 0.0f32;
            let mut psq = 0.0f32;
            let mut c = t;
            while c < d_in {
                let v = f32::cast_from(patches[ibase + c]);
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
            let inv_n = 1.0f32 / (d_in as f32);
            let mut mean = 0.0f32;
            if norm_mode == 1 {
                mean = tot_sum * inv_n;
            }
            let mut second = tot_sq * inv_n - mean * mean;
            if second < 0.0f32 {
                second = 0.0f32;
            }
            let inv_scale = 1.0f32 / (second + eps_v).sqrt();
            let osub = obase + sub * d_in;
            let mut c2 = t;
            while c2 < d_in {
                let v = (f32::cast_from(patches[ibase + c2]) - mean) * inv_scale;
                cache[osub + c2] = F::cast_from(v * f32::cast_from(gamma[c2]));
                c2 += step;
            }
            sync_cube();
        }
    }
}

/// Shared memory bytes used by [`vision_delta_gather_merge_blk`] (`s_sum[nt] + s_sq[nt]` in `f32`).
#[inline]
pub const fn vision_delta_gather_merge_blk_shared_bytes(nt: usize) -> usize {
    2 * nt * std::mem::size_of::<f32>()
}

/// Launch descriptor for [`vision_delta_gather_merge_blk`].
pub fn vision_delta_gather_merge_blk_spec(nt: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_gather_merge_blk",
        nt as u32,
        vision_delta_gather_merge_blk_shared_bytes(nt),
    )
}

/// Validate [`vision_delta_gather_merge_blk`] against `profile`.
pub fn vision_delta_gather_merge_blk_validate(
    profile: &TargetProfile,
    nt: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_gather_merge_blk_spec(nt))
}

/// Target-validated launch plan for [`vision_delta_gather_merge_blk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaTargetPlan {
    pub delta_gather_merge_spec: LaunchSpec,
}

/// Compute and validate the optimal launch schedule for [`vision_delta_gather_merge_blk`] on any
/// of the 18 [`TargetProfile`]s.
pub fn plan_vision_delta_for_profile(
    profile: &TargetProfile,
) -> Result<VisionDeltaTargetPlan, LaunchValidationError> {
    let nt = profile.recommended_norm_nt(128);
    let spec = vision_delta_gather_merge_blk_spec(nt);
    profile.validate_launch(&spec)?;
    Ok(VisionDeltaTargetPlan {
        delta_gather_merge_spec: spec,
    })
}

/// Zero-round-trip GPU-resident launcher: updates persistent `cache_handle` in-place for only the
/// `n_dirty` tiles listed in `dirty_indices_handle`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_gather_merge_handles<R: Runtime>(
    client: &ComputeClient<R>,
    patches_handle: &cubecl::server::Handle,
    patches_len: usize,
    gamma_handle: &cubecl::server::Handle,
    gamma_len: usize,
    dirty_indices_handle: &cubecl::server::Handle,
    n_dirty: usize,
    cache_handle: &cubecl::server::Handle,
    cache_len: usize,
    eps_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
) -> Result<(), LaunchValidationError> {
    if n_dirty == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_gather_merge", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let g = (n_dirty as u32).div_ceil(block).max(1);
        unsafe {
            vision_delta_gather_merge::launch_unchecked::<f32, R>(
                client,
                Grid::Static(g, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(patches_handle.clone(), patches_len),
                ArrayArg::from_raw_parts(gamma_handle.clone(), gamma_len),
                ArrayArg::from_raw_parts(dirty_indices_handle.clone(), n_dirty),
                ArrayArg::from_raw_parts(cache_handle.clone(), cache_len),
                ArrayArg::from_raw_parts(eps_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 8),
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        vision_delta_gather_merge_blk_validate(&profile, nt)?;
        unsafe {
            vision_delta_gather_merge_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_dirty as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(patches_handle.clone(), patches_len),
                ArrayArg::from_raw_parts(gamma_handle.clone(), gamma_len),
                ArrayArg::from_raw_parts(dirty_indices_handle.clone(), n_dirty),
                ArrayArg::from_raw_parts(cache_handle.clone(), cache_len),
                ArrayArg::from_raw_parts(eps_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 8),
                nt,
                profile.target,
            );
        }
    }
    Ok(())
}

/// Target-validated slice launcher for [`vision_delta_gather_merge`] /
/// [`vision_delta_gather_merge_blk`]. Uploads `initial_cache`, updates only `dirty_indices`
/// in-place on device, and returns the resulting `[n_merged, m*m*d_in]` buffer.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_gather_merge_run<R: Runtime>(
    client: &ComputeClient<R>,
    patches: &[f32],
    gamma: &[f32],
    dirty_indices: &[u32],
    initial_cache: &[f32],
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    norm_mode: VisionDeltaNormMode,
    eps: f32,
) -> Result<Vec<f32>, LaunchValidationError> {
    if dirty_indices.is_empty() {
        return Ok(initial_cache.to_vec());
    }
    let meta = [
        dirty_indices.len() as u32,
        grid.h as u32,
        grid.w as u32,
        d_in as u32,
        merge_size as u32,
        raster_input as u32,
        postshuffle_norm as u32,
        norm_mode as u32,
    ];
    let ph = client.create_from_slice(f32::as_bytes(patches));
    let gh = client.create_from_slice(f32::as_bytes(gamma));
    let dh = client.create_from_slice(u32::as_bytes(dirty_indices));
    let ch = client.create_from_slice(f32::as_bytes(initial_cache));
    let eh = client.create_from_slice(f32::as_bytes(&[eps]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));
    try_vision_delta_gather_merge_handles::<R>(
        client,
        &ph,
        patches.len(),
        &gh,
        gamma.len(),
        &dh,
        dirty_indices.len(),
        &ch,
        initial_cache.len(),
        &eh,
        &mh,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(ch)).to_vec())
}

/// Exact CPU `f32` reference oracle for [`vision_delta_gather_merge`].
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_gather_merge_ref(
    patches: &[f32],
    gamma: &[f32],
    dirty_indices: &[u32],
    initial_cache: &[f32],
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    norm_mode: VisionDeltaNormMode,
    eps: f32,
) -> Vec<f32> {
    let m = merge_size;
    let unit = m * m;
    let d_out = unit * d_in;
    let mh = grid.h / m;
    let mw = grid.w / m;
    let per_frame = mh * mw;
    let mut cache = initial_cache.to_vec();

    for &raw_tile in dirty_indices {
        let tile_idx = raw_tile as usize;
        let ti = tile_idx / per_frame;
        let rem = tile_idx % per_frame;
        let br = rem / mw;
        let bc = rem % mw;
        let obase = tile_idx * d_out;

        if postshuffle_norm {
            let mut buf = Vec::with_capacity(d_out);
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub % m;
                let in_tok = if raster_input {
                    (ti * grid.h + br * m + ir) * grid.w + (bc * m + ic)
                } else {
                    tile_idx * unit + sub
                };
                buf.extend_from_slice(&patches[in_tok * d_in..(in_tok + 1) * d_in]);
            }
            let mean = match norm_mode {
                VisionDeltaNormMode::RmsNorm => 0.0f32,
                VisionDeltaNormMode::LayerNormZeroBias => buf.iter().sum::<f32>() / d_out as f32,
            };
            let second = buf.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d_out as f32;
            let inv_scale = 1.0f32 / (second + eps).sqrt();
            for k in 0..d_out {
                cache[obase + k] = (buf[k] - mean) * inv_scale * gamma[k];
            }
        } else {
            for sub in 0..unit {
                let ir = sub / m;
                let ic = sub % m;
                let in_tok = if raster_input {
                    (ti * grid.h + br * m + ir) * grid.w + (bc * m + ic)
                } else {
                    tile_idx * unit + sub
                };
                let row = &patches[in_tok * d_in..(in_tok + 1) * d_in];
                let mean = match norm_mode {
                    VisionDeltaNormMode::RmsNorm => 0.0f32,
                    VisionDeltaNormMode::LayerNormZeroBias => row.iter().sum::<f32>() / d_in as f32,
                };
                let second =
                    row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d_in as f32;
                let inv_scale = 1.0f32 / (second + eps).sqrt();
                for c in 0..d_in {
                    cache[obase + sub * d_in + c] = (row[c] - mean) * inv_scale * gamma[c];
                }
            }
        }
    }
    cache
}

fn build_vision_delta_gather_merge_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    nt: usize,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let patches = builder.input_array(ty_f).into();
    let gamma = builder.input_array(ty_f).into();
    let dirty_indices = builder.input_array(ty_u32).into();
    let cache = builder.output_array(ty_f).into();
    let eps = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_delta_gather_merge_blk::expand::<F>(
        &mut builder.scope,
        patches,
        gamma,
        dirty_indices,
        cache,
        eps,
        meta,
        nt,
        tgt,
    );
    let entry = format!(
        "vision_delta_gather_merge_blk_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`vision_delta_gather_merge_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_gather_merge_blk_def::<F>(new_cuda_builder(), nt, Target::Cuda),
        arch,
    )
}

/// Lower [`vision_delta_gather_merge_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_gather_merge_blk_def::<F>(new_hip_builder(arch), nt, Target::Rocm),
        arch,
    )
}

/// Lower [`vision_delta_gather_merge_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_metal<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_gather_merge_blk_def::<F>(
        new_metal_builder(),
        nt,
        Target::Metal,
    ))
}

/// Lower [`vision_delta_gather_merge_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_wgsl<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_gather_merge_blk_def::<F>(
        new_wgsl_builder(),
        nt,
        Target::WebGpu,
    ))
}
