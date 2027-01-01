//! Fused On-GPU Macro-Tile Frame Diff, Dirty Mask & Compaction DSL kernels.
//!
//! Eliminates CPU pixel round-trips for 20+ Hz desktop/UI and video vision streaming (Skydive /
//! Zen 7 Delta-Vision). Given GPU-resident consecutive frame patch buffers
//! `prev_patches: [n_patches, d_in]` and `curr_patches: [n_patches, d_in]` (grouped into
//! `m×m` merged macro-tiles, typically `2×2` = 4 patches per tile) plus `l1_threshold: f32`:
//!
//! 1. [`vision_tile_diff_mask`] / [`vision_tile_diff_mask_blk`]: computes each macro-tile's exact
//!    mean L1 absolute difference on GPU (using `island!` `plane_sum` on Metal/ROCm and portable
//!    shared-memory tree reduction elsewhere) and writes `tile_l1: [n_tiles]` (`f32`) and
//!    `dirty_mask: [n_tiles]` (`u32`: `1` if `mean_l1 > l1_threshold`, else `0`).
//! 2. [`vision_dirty_mask_compact`] / [`vision_dirty_mask_compact_blk`]: compacts `dirty_mask`
//!    directly on GPU into `dirty_indices: [n_dirty]` + `dirty_count[0]`, chaining straight into
//!    [`crate::vision_delta::try_vision_delta_gather_merge_handles`] without transferring pixel
//!    buffers back to the host.
//!
//! Lowers from one Rust source across all 18 [`TargetProfile`]s: CUDA (`sm_80`/`sm_90`/`sm_121`),
//! ROCm/HIP (`gfx1151` Strix Halo / RDNA3 / RDNA4 / `gfx942` CDNA), Apple Metal MSL, Vulkan SPIR-V
//! (Intel Arc / RADV / PS5), WGPU/WGSL (Xbox DX12 / Windows DX12 / WebGPU), and CPU.

use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::VisionGridThw;
use crate::vision_delta::{try_vision_delta_gather_merge_handles, VisionDeltaNormMode};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

#[cfg(test)]
#[path = "vision_tile_diff_tests.rs"]
mod vision_tile_diff_tests;

/// Portable 1-thread-per-macro-tile L1 frame diff & dirty mask kernel (CPU + GPU fallback).
///
/// Layouts:
/// - `prev_patches`, `curr_patches`: `[n_patches, d_in]`
/// - `tile_l1`: `[n_tiles]` (`f32` mean L1 difference per macro-tile)
/// - `dirty_mask`: `[n_tiles]` (`u32`: `1` if `tile_l1[i] > l1_threshold`, else `0`)
/// - `params`: `[l1_threshold]` (`f32`)
/// - `meta`: `[n_tiles, h, w, d_in, merge_size, raster_input]` (`u32`)
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_tile_diff_mask<F: Float>(
    prev_patches: &Array<F>,
    curr_patches: &Array<F>,
    tile_l1: &mut Array<f32>,
    dirty_mask: &mut Array<u32>,
    params: &Array<f32>,
    meta: &Array<u32>,
) {
    let n_tiles = meta[0] as usize;
    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let d_in = meta[3] as usize;
    let m = meta[4] as usize;
    let raster = meta[5];
    let thresh = params[0];
    let tile_idx = ABSOLUTE_POS;

    if tile_idx < n_tiles {
        let unit = m * m;
        let d_out = unit * d_in;
        let mh = h / m;
        let mw = w / m;
        let per_frame = mh * mw;
        let ti = tile_idx / per_frame;
        let rem = tile_idx - ti * per_frame;
        let br = rem / mw;
        let bc = rem - br * mw;

        let mut acc = 0.0f32;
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
                let d = f32::cast_from(curr_patches[ibase + c])
                    - f32::cast_from(prev_patches[ibase + c]);
                acc += d.abs();
            }
        }
        let mean_l1 = acc / (d_out as f32);
        tile_l1[tile_idx] = mean_l1;
        let mut flag = 0u32;
        if mean_l1 > thresh {
            flag = 1u32;
        }
        dirty_mask[tile_idx] = flag;
    }
}

/// Cooperative workgroup-per-macro-tile L1 frame diff & dirty mask kernel (`Grid::Static(n_tiles, 1, 1)`).
///
/// Uses coalesced per-sub-patch loads and `nt * 4` bytes of shared memory (`512 B` at `nt = 128`,
/// < 3.2% of WebGPU's `16 KiB` minimum ceiling), with `island!` `plane_sum` reduction on Apple
/// Metal & AMD ROCm and portable shared-memory tree reduction on CUDA / Vulkan / WGSL.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_tile_diff_mask_blk<F: Float>(
    prev_patches: &Array<F>,
    curr_patches: &Array<F>,
    tile_l1: &mut Array<f32>,
    dirty_mask: &mut Array<u32>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] nt: usize,
    #[comptime] tgt: Target,
) {
    let tile_idx = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let h = meta[1] as usize;
    let w = meta[2] as usize;
    let d_in = meta[3] as usize;
    let m = meta[4] as usize;
    let raster = meta[5];
    let thresh = params[0];

    let unit = m * m;
    let d_out = unit * d_in;
    let mh = h / m;
    let mw = w / m;
    let per_frame = mh * mw;
    let ti = tile_idx / per_frame;
    let rem = tile_idx - ti * per_frame;
    let br = rem / mw;
    let bc = rem - br * mw;

    let mut s_sum = SharedMemory::<f32>::new(nt);
    let mut p0 = 0.0f32;
    let mut p1 = 0.0f32;
    let mut p2 = 0.0f32;
    let mut p3 = 0.0f32;
    let step2 = step * 2;
    let step3 = step * 3;
    let step4 = step * 4;
    for sub in 0..unit {
        let ir = sub / m;
        let ic = sub - ir * m;
        let in_tok = if raster == 1 {
            (ti * h + br * m + ir) * w + (bc * m + ic)
        } else {
            tile_idx * unit + sub
        };
        let ibase = in_tok * d_in;
        let mut c = t;
        while c + step3 < d_in {
            let d0 = f32::cast_from(curr_patches[ibase + c])
                - f32::cast_from(prev_patches[ibase + c]);
            let d1 = f32::cast_from(curr_patches[ibase + c + step])
                - f32::cast_from(prev_patches[ibase + c + step]);
            let d2 = f32::cast_from(curr_patches[ibase + c + step2])
                - f32::cast_from(prev_patches[ibase + c + step2]);
            let d3 = f32::cast_from(curr_patches[ibase + c + step3])
                - f32::cast_from(prev_patches[ibase + c + step3]);
            p0 += d0.abs();
            p1 += d1.abs();
            p2 += d2.abs();
            p3 += d3.abs();
            c += step4;
        }
        while c < d_in {
            let d = f32::cast_from(curr_patches[ibase + c])
                - f32::cast_from(prev_patches[ibase + c]);
            p0 += d.abs();
            c += step;
        }
    }
    let psum = (p0 + p1) + (p2 + p3);

    let tot_l1 = island! {
        rocm | metal => {
            let ws = plane_sum(psum);
            let nwarps = CUBE_DIM / PLANE_DIM;
            if UNIT_POS % PLANE_DIM == 0 {
                let wid = (UNIT_POS / PLANE_DIM) as usize;
                s_sum[wid] = ws;
            }
            sync_cube();
            let lane = UNIT_POS % PLANE_DIM;
            let mut vs = 0.0f32;
            if lane < nwarps {
                vs = s_sum[lane as usize];
            }
            plane_sum(vs)
        }
        default => {
            s_sum[t] = psum;
            sync_cube();
            let mut stride = CUBE_DIM / 2;
            while stride > 0 {
                if UNIT_POS < stride {
                    let o = (UNIT_POS + stride) as usize;
                    s_sum[t] += s_sum[o];
                }
                sync_cube();
                stride /= 2;
            }
            s_sum[0]
        }
    };

    if t == 0usize {
        let mean_l1 = tot_l1 / (d_out as f32);
        tile_l1[tile_idx] = mean_l1;
        let mut flag = 0u32;
        if mean_l1 > thresh {
            flag = 1u32;
        }
        dirty_mask[tile_idx] = flag;
    }
}

/// Portable CPU/serial compaction of `dirty_mask: [n_tiles]` into compact `dirty_indices` +
/// `dirty_count[0]`, preserving ascending tile order.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_dirty_mask_compact(
    dirty_mask: &Array<u32>,
    dirty_indices: &mut Array<u32>,
    dirty_count: &mut Array<u32>,
    meta: &Array<u32>,
) {
    if ABSOLUTE_POS == 0usize {
        let n_tiles = meta[0] as usize;
        let mut count = 0usize;
        for i in 0..n_tiles {
            if dirty_mask[i] != 0u32 {
                dirty_indices[count] = i as u32;
                count += 1usize;
            }
        }
        dirty_count[0] = count as u32;
    }
}

/// Single-workgroup self-resetting GPU compaction of `dirty_mask: [n_tiles]` into
/// `dirty_indices: [n_dirty]` and `dirty_count[0]`.
///
/// Uses a 4-byte `SharedMemory<Atomic<u32>>` counter (no host pre-zeroing required, 100%
/// barrier-coherent on CUDA, ROCm, Metal, Vulkan, and WGSL) so it can chain back-to-back with
/// [`vision_tile_diff_mask_blk`] and [`crate::vision_delta::vision_delta_gather_merge_blk`]
/// inside a single GPU command stream.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_dirty_mask_compact_blk(
    dirty_mask: &Array<u32>,
    dirty_indices: &mut Array<u32>,
    dirty_count: &mut Array<u32>,
    meta: &Array<u32>,
) {
    let n_tiles = meta[0] as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let counter = SharedMemory::<Atomic<u32>>::new(1usize);
    if t == 0usize {
        counter[0].store(0u32);
    }
    sync_cube();

    let mut idx = t;
    while idx < n_tiles {
        if dirty_mask[idx] != 0u32 {
            let slot = counter[0].fetch_add(1u32) as usize;
            dirty_indices[slot] = idx as u32;
        }
        idx += step;
    }
    sync_cube();

    if t == 0usize {
        dirty_count[0] = counter[0].load();
    }
}

/// Shared memory bytes used by [`vision_tile_diff_mask_blk`] (`s_sum[nt]` in `f32`).
#[inline]
pub const fn vision_tile_diff_mask_blk_shared_bytes(nt: usize) -> usize {
    nt * std::mem::size_of::<f32>()
}

/// Shared memory bytes used by [`vision_dirty_mask_compact_blk`] (1 `Atomic<u32>` = 4 bytes).
#[inline]
pub const fn vision_dirty_mask_compact_blk_shared_bytes() -> usize {
    std::mem::size_of::<u32>()
}

/// Launch descriptor for [`vision_tile_diff_mask_blk`].
pub fn vision_tile_diff_mask_blk_spec(nt: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_tile_diff_mask_blk",
        nt as u32,
        vision_tile_diff_mask_blk_shared_bytes(nt),
    )
}

/// Launch descriptor for [`vision_dirty_mask_compact_blk`].
pub fn vision_dirty_mask_compact_blk_spec(nt: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_dirty_mask_compact_blk",
        nt as u32,
        vision_dirty_mask_compact_blk_shared_bytes(),
    )
}

/// Validate [`vision_tile_diff_mask_blk`] against `profile`.
pub fn vision_tile_diff_mask_blk_validate(
    profile: &TargetProfile,
    nt: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_tile_diff_mask_blk_spec(nt))
}

/// Target-validated launch plan for [`vision_tile_diff_mask_blk`] and
/// [`vision_dirty_mask_compact_blk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionTileDiffTargetPlan {
    pub tile_diff_spec: LaunchSpec,
    pub compact_spec: LaunchSpec,
}

/// Compute and validate the optimal macro-tile diff & compaction schedule on any of the 18
/// [`TargetProfile`]s.
pub fn plan_tile_diff_for_profile(
    profile: &TargetProfile,
) -> Result<VisionTileDiffTargetPlan, LaunchValidationError> {
    let nt = profile.recommended_norm_nt(128);
    let tile_diff_spec = vision_tile_diff_mask_blk_spec(nt);
    let compact_spec = vision_dirty_mask_compact_blk_spec(nt);
    profile.validate_launch(&tile_diff_spec)?;
    profile.validate_launch(&compact_spec)?;
    Ok(VisionTileDiffTargetPlan {
        tile_diff_spec,
        compact_spec,
    })
}

/// Zero-round-trip GPU-resident launcher for [`vision_tile_diff_mask`] /
/// [`vision_tile_diff_mask_blk`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_tile_diff_mask_handles<R: Runtime>(
    client: &ComputeClient<R>,
    prev_patches_handle: &cubecl::server::Handle,
    curr_patches_handle: &cubecl::server::Handle,
    patches_len: usize,
    tile_l1_handle: &cubecl::server::Handle,
    dirty_mask_handle: &cubecl::server::Handle,
    n_tiles: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
) -> Result<(), LaunchValidationError> {
    if n_tiles == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_tile_diff_mask", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let g = (n_tiles as u32).div_ceil(block).max(1);
        unsafe {
            vision_tile_diff_mask::launch_unchecked::<f32, R>(
                client,
                Grid::Static(g, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(prev_patches_handle.clone(), patches_len),
                ArrayArg::from_raw_parts(curr_patches_handle.clone(), patches_len),
                ArrayArg::from_raw_parts(tile_l1_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_mask_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 6),
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        vision_tile_diff_mask_blk_validate(&profile, nt)?;
        unsafe {
            vision_tile_diff_mask_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_tiles as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(prev_patches_handle.clone(), patches_len),
                ArrayArg::from_raw_parts(curr_patches_handle.clone(), patches_len),
                ArrayArg::from_raw_parts(tile_l1_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_mask_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 6),
                nt,
                profile.target,
            );
        }
    }
    Ok(())
}

/// Zero-round-trip GPU-resident launcher for [`vision_dirty_mask_compact`] /
/// [`vision_dirty_mask_compact_blk`].
pub fn try_vision_dirty_mask_compact_handles<R: Runtime>(
    client: &ComputeClient<R>,
    dirty_mask_handle: &cubecl::server::Handle,
    dirty_indices_handle: &cubecl::server::Handle,
    dirty_count_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    n_tiles: usize,
) -> Result<(), LaunchValidationError> {
    if n_tiles == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let mut spec = LaunchSpec::new_1d("vision_dirty_mask_compact", 1, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        unsafe {
            vision_dirty_mask_compact::launch_unchecked::<R>(
                client,
                Grid::Static(1, 1, 1),
                Block::new_1d(1),
                ArrayArg::from_raw_parts(dirty_mask_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_indices_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_count_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 6),
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        profile.validate_launch(&vision_dirty_mask_compact_blk_spec(nt))?;
        unsafe {
            vision_dirty_mask_compact_blk::launch_unchecked::<R>(
                client,
                Grid::Static(1, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(dirty_mask_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_indices_handle.clone(), n_tiles),
                ArrayArg::from_raw_parts(dirty_count_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 6),
            );
        }
    }
    Ok(())
}

/// GPU-resident chained launcher: runs [`vision_tile_diff_mask`] ->
/// [`vision_dirty_mask_compact`] -> [`crate::vision_delta::vision_delta_gather_merge`] directly
/// on GPU handles, updating `cache_handle` in-place for only the changed macro-tiles.
///
/// Only the 4-byte scalar `dirty_count[0]` is read back to size the delta-merge grid — `prev`,
/// `curr`, `dirty_indices`, and `cache` remain 100% GPU-resident with zero pixel round-trips.
/// Returns the number of dirty macro-tiles updated.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_tile_diff_and_delta_merge_handles<R: Runtime>(
    client: &ComputeClient<R>,
    prev_patches_handle: &cubecl::server::Handle,
    curr_patches_handle: &cubecl::server::Handle,
    patches_len: usize,
    gamma_handle: &cubecl::server::Handle,
    gamma_len: usize,
    tile_l1_handle: &cubecl::server::Handle,
    dirty_mask_handle: &cubecl::server::Handle,
    dirty_indices_handle: &cubecl::server::Handle,
    dirty_count_handle: &cubecl::server::Handle,
    cache_handle: &cubecl::server::Handle,
    cache_len: usize,
    diff_params_handle: &cubecl::server::Handle,
    diff_meta_handle: &cubecl::server::Handle,
    eps_handle: &cubecl::server::Handle,
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    norm_mode: VisionDeltaNormMode,
) -> Result<usize, LaunchValidationError> {
    let n_tiles = grid.merged_tokens(merge_size);
    if n_tiles == 0 {
        return Ok(0);
    }
    try_vision_tile_diff_mask_handles::<R>(
        client,
        prev_patches_handle,
        curr_patches_handle,
        patches_len,
        tile_l1_handle,
        dirty_mask_handle,
        n_tiles,
        diff_params_handle,
        diff_meta_handle,
    )?;
    try_vision_dirty_mask_compact_handles::<R>(
        client,
        dirty_mask_handle,
        dirty_indices_handle,
        dirty_count_handle,
        diff_meta_handle,
        n_tiles,
    )?;
    let n_dirty =
        u32::from_bytes(&client.read_one_unchecked(dirty_count_handle.clone()))[0] as usize;
    if n_dirty > 0 {
        let delta_meta = [
            n_dirty as u32,
            grid.h as u32,
            grid.w as u32,
            d_in as u32,
            merge_size as u32,
            raster_input as u32,
            postshuffle_norm as u32,
            norm_mode as u32,
        ];
        let dmh = client.create_from_slice(u32::as_bytes(&delta_meta));
        try_vision_delta_gather_merge_handles::<R>(
            client,
            curr_patches_handle,
            patches_len,
            gamma_handle,
            gamma_len,
            dirty_indices_handle,
            n_dirty,
            cache_handle,
            cache_len,
            eps_handle,
            &dmh,
        )?;
    }
    Ok(n_dirty)
}

/// Target-validated slice launcher for [`vision_tile_diff_mask`] / [`vision_tile_diff_mask_blk`].
/// Returns `(tile_l1, dirty_mask)` of length `grid.merged_tokens(merge_size)`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_tile_diff_mask_run<R: Runtime>(
    client: &ComputeClient<R>,
    prev_patches: &[f32],
    curr_patches: &[f32],
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    raster_input: bool,
    l1_threshold: f32,
) -> Result<(Vec<f32>, Vec<u32>), LaunchValidationError> {
    assert_eq!(prev_patches.len(), curr_patches.len());
    let n_tiles = grid.merged_tokens(merge_size);
    if n_tiles == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let meta = [
        n_tiles as u32,
        grid.h as u32,
        grid.w as u32,
        d_in as u32,
        merge_size as u32,
        raster_input as u32,
    ];
    let p_prev = client.create_from_slice(f32::as_bytes(prev_patches));
    let p_curr = client.create_from_slice(f32::as_bytes(curr_patches));
    let l1_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles]));
    let mask_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
    let params_h = client.create_from_slice(f32::as_bytes(&[l1_threshold]));
    let meta_h = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_tile_diff_mask_handles::<R>(
        client,
        &p_prev,
        &p_curr,
        curr_patches.len(),
        &l1_h,
        &mask_h,
        n_tiles,
        &params_h,
        &meta_h,
    )?;
    let tile_l1 = f32::from_bytes(&client.read_one_unchecked(l1_h)).to_vec();
    let dirty_mask = u32::from_bytes(&client.read_one_unchecked(mask_h)).to_vec();
    Ok((tile_l1, dirty_mask))
}

/// Target-validated slice wrapper chaining [`vision_tile_diff_mask`] ->
/// [`vision_dirty_mask_compact`] -> [`crate::vision_delta::vision_delta_gather_merge`].
/// Returns `(tile_l1, dirty_mask, updated_cache)`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_tile_diff_and_delta_merge_run<R: Runtime>(
    client: &ComputeClient<R>,
    prev_patches: &[f32],
    curr_patches: &[f32],
    gamma: &[f32],
    initial_cache: &[f32],
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    norm_mode: VisionDeltaNormMode,
    l1_threshold: f32,
    eps: f32,
) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>), LaunchValidationError> {
    assert_eq!(prev_patches.len(), curr_patches.len());
    let n_tiles = grid.merged_tokens(merge_size);
    if n_tiles == 0 {
        return Ok((Vec::new(), Vec::new(), initial_cache.to_vec()));
    }
    let meta = [
        n_tiles as u32,
        grid.h as u32,
        grid.w as u32,
        d_in as u32,
        merge_size as u32,
        raster_input as u32,
    ];
    let p_prev = client.create_from_slice(f32::as_bytes(prev_patches));
    let p_curr = client.create_from_slice(f32::as_bytes(curr_patches));
    let gh = client.create_from_slice(f32::as_bytes(gamma));
    let l1_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles]));
    let mask_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
    let idx_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
    let cnt_h = client.create_from_slice(u32::as_bytes(&[0u32]));
    let ch = client.create_from_slice(f32::as_bytes(initial_cache));
    let params_h = client.create_from_slice(f32::as_bytes(&[l1_threshold]));
    let meta_h = client.create_from_slice(u32::as_bytes(&meta));
    let eh = client.create_from_slice(f32::as_bytes(&[eps]));

    let _n_dirty = try_vision_tile_diff_and_delta_merge_handles::<R>(
        client,
        &p_prev,
        &p_curr,
        curr_patches.len(),
        &gh,
        gamma.len(),
        &l1_h,
        &mask_h,
        &idx_h,
        &cnt_h,
        &ch,
        initial_cache.len(),
        &params_h,
        &meta_h,
        &eh,
        grid,
        d_in,
        merge_size,
        raster_input,
        postshuffle_norm,
        norm_mode,
    )?;
    let tile_l1 = f32::from_bytes(&client.read_one_unchecked(l1_h)).to_vec();
    let dirty_mask = u32::from_bytes(&client.read_one_unchecked(mask_h)).to_vec();
    let cache = f32::from_bytes(&client.read_one_unchecked(ch)).to_vec();
    Ok((tile_l1, dirty_mask, cache))
}

/// Exact CPU `f32` reference oracle for [`vision_tile_diff_mask`].
pub fn vision_tile_diff_mask_ref(
    prev_patches: &[f32],
    curr_patches: &[f32],
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    raster_input: bool,
    l1_threshold: f32,
) -> (Vec<f32>, Vec<u32>) {
    assert_eq!(prev_patches.len(), curr_patches.len());
    let m = merge_size;
    let unit = m * m;
    let d_out = unit * d_in;
    let mh = grid.h / m;
    let mw = grid.w / m;
    let per_frame = mh * mw;
    let n_tiles = grid.merged_tokens(m);
    let mut tile_l1 = vec![0.0f32; n_tiles];
    let mut dirty_mask = vec![0u32; n_tiles];

    for tile_idx in 0..n_tiles {
        let ti = tile_idx / per_frame;
        let rem = tile_idx % per_frame;
        let br = rem / mw;
        let bc = rem % mw;
        let mut acc = 0.0f32;
        for sub in 0..unit {
            let ir = sub / m;
            let ic = sub % m;
            let in_tok = if raster_input {
                (ti * grid.h + br * m + ir) * grid.w + (bc * m + ic)
            } else {
                tile_idx * unit + sub
            };
            let ibase = in_tok * d_in;
            for c in 0..d_in {
                acc += (curr_patches[ibase + c] - prev_patches[ibase + c]).abs();
            }
        }
        let mean_l1 = acc / (d_out as f32);
        tile_l1[tile_idx] = mean_l1;
        dirty_mask[tile_idx] = u32::from(mean_l1 > l1_threshold);
    }
    (tile_l1, dirty_mask)
}

fn build_vision_tile_diff_mask_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    nt: usize,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let prev_patches = builder.input_array(ty_f).into();
    let curr_patches = builder.input_array(ty_f).into();
    let tile_l1 = builder.output_array(ty_f32).into();
    let dirty_mask = builder.output_array(ty_u32).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_tile_diff_mask_blk::expand::<F>(
        &mut builder.scope,
        prev_patches,
        curr_patches,
        tile_l1,
        dirty_mask,
        params,
        meta,
        nt,
        tgt,
    );
    let entry = format!("vision_tile_diff_mask_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_vision_dirty_mask_compact_blk_def(
    mut builder: KernelBuilder,
    nt: usize,
) -> KernelDefinition {
    let ty_u32 = u32::as_type(&builder.scope);
    let dirty_mask = builder.input_array(ty_u32).into();
    let dirty_indices = builder.output_array(ty_u32).into();
    let dirty_count = builder.output_array(ty_u32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_dirty_mask_compact_blk::expand(
        &mut builder.scope,
        dirty_mask,
        dirty_indices,
        dirty_count,
        meta,
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name("vision_dirty_mask_compact_blk");
    builder.build(settings)
}

/// Lower [`vision_tile_diff_mask_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_tile_diff_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_tile_diff_mask_blk_def::<F>(new_cuda_builder(), nt, Target::Cuda),
        arch,
    )
}

/// Lower [`vision_tile_diff_mask_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_tile_diff_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_tile_diff_mask_blk_def::<F>(new_hip_builder(arch), nt, Target::Rocm),
        arch,
    )
}

/// Lower [`vision_tile_diff_mask_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_tile_diff_metal<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_metal_definition(build_vision_tile_diff_mask_blk_def::<F>(
        new_metal_builder(),
        nt,
        Target::Metal,
    ))
}

/// Lower [`vision_tile_diff_mask_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_tile_diff_wgsl<F: Float + CubeElement>(nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_vision_tile_diff_mask_blk_def::<F>(
        new_wgsl_builder(),
        nt,
        Target::WebGpu,
    ))
}

/// Lower [`vision_dirty_mask_compact_blk`] to canonical CUDA C++.
pub fn lower_dirty_compact_cuda(arch: &CudaArchitecture, nt: usize) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_dirty_mask_compact_blk_def(new_cuda_builder(), nt),
        arch,
    )
}

/// Lower [`vision_dirty_mask_compact_blk`] to canonical ROCm / HIP C++.
pub fn lower_dirty_compact_hip(arch: &AMDArchitecture, nt: usize) -> Result<String, String> {
    compile_hip_definition(
        build_vision_dirty_mask_compact_blk_def(new_hip_builder(arch), nt),
        arch,
    )
}

/// Lower [`vision_dirty_mask_compact_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_dirty_compact_metal(nt: usize) -> Result<String, String> {
    compile_metal_definition(build_vision_dirty_mask_compact_blk_def(
        new_metal_builder(),
        nt,
    ))
}

/// Lower [`vision_dirty_mask_compact_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_dirty_compact_wgsl(nt: usize) -> Result<String, String> {
    compile_wgsl_definition(build_vision_dirty_mask_compact_blk_def(
        new_wgsl_builder(),
        nt,
    ))
}
