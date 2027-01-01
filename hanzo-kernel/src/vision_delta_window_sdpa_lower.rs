//! 18-target planner, GPU/host launchers, CPU `f32` exact 2D windowed oracle, and cross-backend
//! offline lowering for [`crate::vision_delta_window_sdpa`].

use super::{
    vision_delta_window_sdpa, vision_delta_window_sdpa_global_blk,
    vision_delta_window_sdpa_global_blk_shared_bytes, vision_delta_window_sdpa_tile4_blk,
    vision_delta_window_sdpa_tile4_blk_shared_bytes, VisionDeltaWindowSdpaConfig,
    VisionDeltaWindowSdpaIoMode, VISION_DELTA_WINDOW_SDPA_MAX_D,
    VISION_DELTA_WINDOW_SDPA_META_LEN,
};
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

/// Choose the smallest compiled `max_d` specialization (`64` or `128`) fitting `head_dim`.
/// Halves register pressure and SRAM for canonical Zen 6 Nano / Zen 7 `d_head = 64` ViTs.
#[inline]
pub const fn recommended_vision_delta_window_sdpa_max_d(head_dim: usize) -> usize {
    if head_dim <= 64 {
        64
    } else {
        VISION_DELTA_WINDOW_SDPA_MAX_D
    }
}

/// Recommended cooperative workgroup width `nt` for [`vision_delta_window_sdpa_tile4_blk`] on
/// `profile`.
///
/// - On wave32 `CUDA` / `Metal` / `ROCm RDNA3/4`: `64` (`2` warps/WG, `2,112 B` SRAM at
///   `max_d = 64`, 1 barrier, high occupancy across small & large 2D windows).
/// - On wave64 `ROCm CDNA` (`subgroup.max_width == 64`): `64` (`1` wave64/WG, zero cross-wave
///   contention).
/// - On `Vulkan` / `DX12` / `WebGPU` / `CPU`: `64` (`5,120 B`–`5,376 B` SRAM, strictly `< 16 KiB`).
pub fn recommended_vision_delta_window_sdpa_nt(profile: &TargetProfile) -> usize {
    match profile.target {
        Target::Cuda | Target::Metal => 64.min(profile.memory.max_workgroup_threads as usize).max(32),
        Target::Rocm => {
            let min_wave = profile.subgroup.max_width.max(32) as usize;
            64.max(min_wave).min(profile.memory.max_workgroup_threads as usize)
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => {
            profile.recommended_norm_nt(64).min(64).max(32)
        }
    }
}

/// Recommended cooperative workgroup width `nt` for [`vision_delta_window_sdpa_tile4_blk`]
/// tuned by window size in macro-tiles (`64` for local `8×8` windows; `128` on CUDA/Metal/ROCm
/// for large `16×16` or full-frame global windows `win_tiles >= 64` to maximize K/V warp
/// parallelism while staying strictly `< 16 KiB` SRAM).
pub fn recommended_vision_delta_window_sdpa_nt_for_window(
    profile: &TargetProfile,
    win_tiles: usize,
) -> usize {
    match profile.target {
        Target::Cuda | Target::Metal | Target::Rocm if win_tiles >= 64 => {
            let min_wave = profile.subgroup.max_width.max(32) as usize;
            128.max(min_wave)
                .min(profile.memory.max_workgroup_threads as usize)
        }
        _ => recommended_vision_delta_window_sdpa_nt(profile),
    }
}

/// Recommended workgroup width `nt` for [`vision_delta_window_sdpa_global_blk`] (`256` = `8`
/// wave32 / `4` wave64 warps on CUDA/Metal/ROCm for `8×` K/V DRAM reuse; `64` on Vulkan/WebGPU).
pub fn recommended_vision_delta_window_sdpa_global_nt(profile: &TargetProfile) -> usize {
    match profile.target {
        Target::Cuda | Target::Metal | Target::Rocm => {
            256.min(profile.memory.max_workgroup_threads as usize)
                .max(profile.subgroup.max_width.max(32) as usize)
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => {
            64.min(profile.memory.max_workgroup_threads as usize).max(32)
        }
    }
}

/// Number of `2×2` macro-tiles processed per workgroup by [`vision_delta_window_sdpa_global_blk`].
pub fn vision_delta_window_sdpa_global_tiles_per_wg(profile: &TargetProfile, nt: usize) -> usize {
    match profile.target {
        Target::Cuda | Target::Metal | Target::Rocm => {
            (nt / profile.subgroup.preferred_width.max(32) as usize).max(1)
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => (nt / 4).max(1),
    }
}

/// Launch descriptor for [`vision_delta_window_sdpa_global_blk`].
pub fn vision_delta_window_sdpa_global_blk_spec(nt: usize, max_d: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_window_sdpa_global_blk",
        nt as u32,
        vision_delta_window_sdpa_global_blk_shared_bytes(max_d),
    )
}

/// Validate [`vision_delta_window_sdpa_global_blk`] against `profile`.
pub fn vision_delta_window_sdpa_global_blk_validate(
    profile: &TargetProfile,
    nt: usize,
    max_d: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_window_sdpa_global_blk_spec(nt, max_d))
}

/// Launch descriptor for [`vision_delta_window_sdpa_tile4_blk`].
pub fn vision_delta_window_sdpa_tile4_blk_spec(
    nt: usize,
    max_d: usize,
    tgt: Target,
) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_window_sdpa_tile4_blk",
        nt as u32,
        vision_delta_window_sdpa_tile4_blk_shared_bytes(max_d, nt, tgt),
    )
}

/// Validate [`vision_delta_window_sdpa_tile4_blk`] against `profile`.
pub fn vision_delta_window_sdpa_tile4_blk_validate(
    profile: &TargetProfile,
    nt: usize,
    max_d: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_window_sdpa_tile4_blk_spec(
        nt,
        max_d,
        profile.target,
    ))
}

/// Target-validated launch schedule for 2D spatial window + shared-KV global sparse `DeltaViT`
/// SDPA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaWindowSdpaTargetPlan {
    pub tile4_window_sdpa_spec: LaunchSpec,
    pub global_shared_kv_sdpa_spec: LaunchSpec,
}

/// Compute and validate the optimal 2D window + shared-KV global sparse SDPA schedule on any of
/// the 18 [`TargetProfile`]s.
pub fn plan_vision_delta_window_sdpa_for_profile(
    profile: &TargetProfile,
    max_d: usize,
) -> Result<VisionDeltaWindowSdpaTargetPlan, LaunchValidationError> {
    let nt = recommended_vision_delta_window_sdpa_nt(profile);
    let gnt = recommended_vision_delta_window_sdpa_global_nt(profile);
    let tile4_window_sdpa_spec =
        vision_delta_window_sdpa_tile4_blk_spec(nt, max_d, profile.target);
    let global_shared_kv_sdpa_spec = vision_delta_window_sdpa_global_blk_spec(gnt, max_d);
    profile.validate_launch(&tile4_window_sdpa_spec)?;
    profile.validate_launch(&global_shared_kv_sdpa_spec)?;
    Ok(VisionDeltaWindowSdpaTargetPlan {
        tile4_window_sdpa_spec,
        global_shared_kv_sdpa_spec,
    })
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_window_sdpa`] (CPU) and
/// [`vision_delta_window_sdpa_tile4_blk`] (all GPU backends).
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_window_sdpa_handles<R: Runtime>(
    client: &ComputeClient<R>,
    q_handle: &cubecl::server::Handle,
    q_len: usize,
    k_handle: &cubecl::server::Handle,
    v_handle: &cubecl::server::Handle,
    kv_len: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    dirty_idx_len: usize,
    n_dirty_tiles: usize,
    out_handle: &cubecl::server::Handle,
    out_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    n_heads: usize,
    head_dim: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    let max_d = recommended_vision_delta_window_sdpa_max_d(head_dim);
    let safe_dirty_len = dirty_idx_len.max(1);

    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_window_sdpa", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (n_dirty_tiles * 4 * n_heads) as u32;
        unsafe {
            vision_delta_window_sdpa::launch_unchecked::<f32, R>(
                client,
                Grid::Static(rows.div_ceil(block).max(1), 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(v_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty_len),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_WINDOW_SDPA_META_LEN),
                max_d,
            );
        }
    } else {
        let nt = recommended_vision_delta_window_sdpa_nt(&profile);
        vision_delta_window_sdpa_tile4_blk_validate(&profile, nt, max_d)?;
        unsafe {
            vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_dirty_tiles as u32, n_heads as u32, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(v_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty_len),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_WINDOW_SDPA_META_LEN),
                max_d,
                nt,
                profile.target,
            );
        }
    }
    Ok(())
}

/// Zero-round-trip GPU-resident launcher for the multi-warp shared-KV global layer fast path
/// [`vision_delta_window_sdpa_global_blk`] (single-frame `grid_t == 1`, `8×` K/V DRAM reuse).
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_window_sdpa_global_handles<R: Runtime>(
    client: &ComputeClient<R>,
    q_handle: &cubecl::server::Handle,
    q_len: usize,
    k_handle: &cubecl::server::Handle,
    v_handle: &cubecl::server::Handle,
    kv_len: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    dirty_idx_len: usize,
    n_dirty_tiles: usize,
    out_handle: &cubecl::server::Handle,
    out_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    n_heads: usize,
    head_dim: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_tiles == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        return try_vision_delta_window_sdpa_handles::<R>(
            client,
            q_handle,
            q_len,
            k_handle,
            v_handle,
            kv_len,
            dirty_idx_handle,
            dirty_idx_len,
            n_dirty_tiles,
            out_handle,
            out_len,
            params_handle,
            meta_handle,
            n_heads,
            head_dim,
        );
    }
    let max_d = recommended_vision_delta_window_sdpa_max_d(head_dim);
    let nt = recommended_vision_delta_window_sdpa_global_nt(&profile);
    vision_delta_window_sdpa_global_blk_validate(&profile, nt, max_d)?;
    let tpw = vision_delta_window_sdpa_global_tiles_per_wg(&profile, nt);
    let gx = n_dirty_tiles.div_ceil(tpw).max(1) as u32;
    let safe_dirty_len = dirty_idx_len.max(1);
    unsafe {
        vision_delta_window_sdpa_global_blk::launch_unchecked::<f32, R>(
            client,
            Grid::Static(gx, n_heads as u32, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(q_handle.clone(), q_len),
            ArrayArg::from_raw_parts(k_handle.clone(), kv_len),
            ArrayArg::from_raw_parts(v_handle.clone(), kv_len),
            ArrayArg::from_raw_parts(dirty_idx_handle.clone(), safe_dirty_len),
            ArrayArg::from_raw_parts(out_handle.clone(), out_len),
            ArrayArg::from_raw_parts(params_handle.clone(), 1),
            ArrayArg::from_raw_parts(meta_handle.clone(), VISION_DELTA_WINDOW_SDPA_META_LEN),
            max_d,
            nt,
            profile.target,
        );
    }
    Ok(())
}

/// Target-validated host slice launcher for 2D spatial window-restricted sparse `DeltaViT` SDPA.
///
/// For `CompactQScatterOut` and `ScatterFull`, pass the existing persistent full-frame
/// `initial_out` cache (or `None` to zero-initialize); only macro-tiles referenced by `dirty_idx`
/// are overwritten (`0.00e0` clean-tile drift). For `AllTiles`, `dirty_idx` may be empty.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_window_sdpa_run<R: Runtime>(
    client: &ComputeClient<R>,
    q: &[f32],
    k_full: &[f32],
    v_full: &[f32],
    dirty_idx: &[u32],
    initial_out: Option<&[f32]>,
    grid: VisionGridThw,
    cfg: &VisionDeltaWindowSdpaConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    assert!(
        cfg.head_dim <= VISION_DELTA_WINDOW_SDPA_MAX_D,
        "vision_delta_window_sdpa: head_dim {} > {}",
        cfg.head_dim,
        VISION_DELTA_WINDOW_SDPA_MAX_D
    );
    assert!(
        grid.h % 2 == 0 && grid.w % 2 == 0,
        "vision_delta_window_sdpa requires even grid H/W, got ({},{},{})",
        grid.t,
        grid.h,
        grid.w
    );
    let n_tiles_total = grid.merged_tokens(2);
    let n_full = grid.tokens();
    let n_dirty_tiles = match cfg.io_mode {
        VisionDeltaWindowSdpaIoMode::AllTiles => n_tiles_total,
        _ => dirty_idx.len(),
    };
    let out_tokens = match cfg.io_mode {
        VisionDeltaWindowSdpaIoMode::Compact => n_dirty_tiles * 4,
        VisionDeltaWindowSdpaIoMode::CompactQScatterOut
        | VisionDeltaWindowSdpaIoMode::ScatterFull
        | VisionDeltaWindowSdpaIoMode::AllTiles => n_full,
    };
    let expected_out_len = out_tokens * cfg.n_heads * cfg.head_dim;
    let init_out = initial_out
        .map(|s| {
            assert_eq!(s.len(), expected_out_len);
            s.to_vec()
        })
        .unwrap_or_else(|| vec![0.0f32; expected_out_len]);
    if n_dirty_tiles == 0 {
        return Ok(init_out);
    }

    let meta = cfg.pack_meta_grid(n_dirty_tiles, grid);
    let dummy_idx = [0u32];
    let idx_slice = if dirty_idx.is_empty() {
        &dummy_idx[..]
    } else {
        dirty_idx
    };

    let qh = client.create_from_slice(f32::as_bytes(q));
    let kh = client.create_from_slice(f32::as_bytes(k_full));
    let vh = client.create_from_slice(f32::as_bytes(v_full));
    let dh = client.create_from_slice(u32::as_bytes(idx_slice));
    let oh = client.create_from_slice(f32::as_bytes(&init_out));
    let ph = client.create_from_slice(f32::as_bytes(&[cfg.scale]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_delta_window_sdpa_handles::<R>(
        client,
        &qh,
        q.len(),
        &kh,
        &vh,
        k_full.len(),
        &dh,
        idx_slice.len(),
        n_dirty_tiles,
        &oh,
        expected_out_len,
        &ph,
        &mh,
        cfg.n_heads,
        cfg.head_dim,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Exact two-pass CPU `f32` reference oracle for 2D spatial window-restricted sparse `DeltaViT`
/// FlashAttention across arbitrary `(grid_t, grid_h_tiles, grid_w_tiles)` and clamped edge
/// windows.
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_window_sdpa_ref(
    q: &[f32],
    k_full: &[f32],
    v_full: &[f32],
    dirty_idx: &[u32],
    initial_out: Option<&[f32]>,
    grid: VisionGridThw,
    cfg: &VisionDeltaWindowSdpaConfig,
) -> Vec<f32> {
    assert!(grid.h % 2 == 0 && grid.w % 2 == 0);
    let grid_h_tiles = grid.h / 2;
    let grid_w_tiles = grid.w / 2;
    let per_frame = grid_h_tiles * grid_w_tiles;
    let n_tiles_total = grid.t * per_frame;
    let n_full = n_tiles_total * 4;
    let d = cfg.head_dim;
    let groups = cfg.n_heads / cfg.n_kv_heads;
    let n_dirty_tiles = match cfg.io_mode {
        VisionDeltaWindowSdpaIoMode::AllTiles => n_tiles_total,
        _ => dirty_idx.len(),
    };
    let out_tokens = match cfg.io_mode {
        VisionDeltaWindowSdpaIoMode::Compact => n_dirty_tiles * 4,
        VisionDeltaWindowSdpaIoMode::CompactQScatterOut
        | VisionDeltaWindowSdpaIoMode::ScatterFull
        | VisionDeltaWindowSdpaIoMode::AllTiles => n_full,
    };
    let expected_out_len = out_tokens * cfg.n_heads * d;
    let mut out = initial_out
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0.0f32; expected_out_len]);

    let mut key_tokens = Vec::with_capacity(cfg.win_h_tiles * cfg.win_w_tiles * 4);
    for tile_slot in 0..n_dirty_tiles {
        let tile_id = match cfg.io_mode {
            VisionDeltaWindowSdpaIoMode::AllTiles => tile_slot,
            _ => dirty_idx[tile_slot] as usize,
        };
        let f = tile_id / per_frame;
        let rem = tile_id - f * per_frame;
        let ty = rem / grid_w_tiles;
        let tx = rem - ty * grid_w_tiles;

        let wy0 = (ty / cfg.win_h_tiles) * cfg.win_h_tiles;
        let wy1 = (wy0 + cfg.win_h_tiles).min(grid_h_tiles);
        let wx0 = (tx / cfg.win_w_tiles) * cfg.win_w_tiles;
        let wx1 = (wx0 + cfg.win_w_tiles).min(grid_w_tiles);

        key_tokens.clear();
        for wy in wy0..wy1 {
            let row_start = ((f * grid_h_tiles + wy) * grid_w_tiles + wx0) * 4;
            let row_end = row_start + (wx1 - wx0) * 4;
            key_tokens.extend(row_start..row_end);
        }

        for sub in 0..4usize {
            let q_slot = tile_slot * 4 + sub;
            let full_tok = tile_id * 4 + sub;
            let q_tok = match cfg.io_mode {
                VisionDeltaWindowSdpaIoMode::Compact
                | VisionDeltaWindowSdpaIoMode::CompactQScatterOut => q_slot,
                VisionDeltaWindowSdpaIoMode::ScatterFull
                | VisionDeltaWindowSdpaIoMode::AllTiles => full_tok,
            };
            let out_tok = match cfg.io_mode {
                VisionDeltaWindowSdpaIoMode::Compact => q_slot,
                VisionDeltaWindowSdpaIoMode::CompactQScatterOut
                | VisionDeltaWindowSdpaIoMode::ScatterFull
                | VisionDeltaWindowSdpaIoMode::AllTiles => full_tok,
            };

            for h in 0..cfg.n_heads {
                let kv_h = h / groups;
                let qbase = (q_tok * cfg.n_heads + h) * d;
                let obase = (out_tok * cfg.n_heads + h) * d;
                let mut scores = Vec::with_capacity(key_tokens.len());
                let mut max_s = f32::NEG_INFINITY;
                for &kk in &key_tokens {
                    let kbase = (kk * cfg.n_kv_heads + kv_h) * d;
                    let mut s = 0.0f32;
                    for dd in 0..d {
                        s += q[qbase + dd] * k_full[kbase + dd];
                    }
                    s *= cfg.scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for dd in 0..d {
                    let mut acc = 0.0f32;
                    for (idx, &kk) in key_tokens.iter().enumerate() {
                        let vbase = (kk * cfg.n_kv_heads + kv_h) * d;
                        acc += scores[idx] * inv * v_full[vbase + dd];
                    }
                    out[obase + dd] = acc;
                }
            }
        }
    }
    out
}

fn build_vision_delta_window_sdpa_tile4_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    max_d: usize,
    nt: usize,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let q = builder.input_array(ty_f).into();
    let k = builder.input_array(ty_f).into();
    let v = builder.input_array(ty_f).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_delta_window_sdpa_tile4_blk::expand::<F>(
        &mut builder.scope,
        q,
        k,
        v,
        dirty_idx,
        out,
        params,
        meta,
        max_d,
        nt,
        tgt,
    );
    let entry = format!(
        "vision_delta_window_sdpa_tile4_blk_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_vision_delta_window_sdpa_global_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    max_d: usize,
    nt: usize,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let q = builder.input_array(ty_f).into();
    let k = builder.input_array(ty_f).into();
    let v = builder.input_array(ty_f).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_delta_window_sdpa_global_blk::expand::<F>(
        &mut builder.scope,
        q,
        k,
        v,
        dirty_idx,
        out,
        params,
        meta,
        max_d,
        nt,
        tgt,
    );
    let entry = format!(
        "vision_delta_window_sdpa_global_blk_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`vision_delta_window_sdpa_global_blk`] to canonical CUDA C++ (`sm_80`/`sm_90`/`sm_121`).
pub fn lower_vision_delta_window_sdpa_global_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_window_sdpa_global_blk_def::<F>(
            new_cuda_builder(),
            max_d,
            nt,
            Target::Cuda,
        ),
        arch,
    )
}

/// Lower [`vision_delta_window_sdpa_global_blk`] to canonical ROCm / HIP C++ (`GFX11`/`12`/`94`).
pub fn lower_vision_delta_window_sdpa_global_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_window_sdpa_global_blk_def::<F>(
            new_hip_builder(arch),
            max_d,
            nt,
            Target::Rocm,
        ),
        arch,
    )
}

/// Lower [`vision_delta_window_sdpa_global_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_window_sdpa_global_metal<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_window_sdpa_global_blk_def::<F>(
        new_metal_builder(),
        max_d,
        nt,
        Target::Metal,
    ))
}

/// Lower [`vision_delta_window_sdpa_global_blk`] to canonical WGSL (`--features wgpu`/`metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_window_sdpa_global_wgsl<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_window_sdpa_global_blk_def::<F>(
        new_wgsl_builder(),
        max_d,
        nt,
        Target::WebGpu,
    ))
}

/// Lower [`vision_delta_window_sdpa_tile4_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_window_sdpa_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_window_sdpa_tile4_blk_def::<F>(
            new_cuda_builder(),
            max_d,
            nt,
            Target::Cuda,
        ),
        arch,
    )
}

/// Lower [`vision_delta_window_sdpa_tile4_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_window_sdpa_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_window_sdpa_tile4_blk_def::<F>(
            new_hip_builder(arch),
            max_d,
            nt,
            Target::Rocm,
        ),
        arch,
    )
}

/// Lower [`vision_delta_window_sdpa_tile4_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_window_sdpa_metal<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_window_sdpa_tile4_blk_def::<F>(
        new_metal_builder(),
        max_d,
        nt,
        Target::Metal,
    ))
}

/// Lower [`vision_delta_window_sdpa_tile4_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_window_sdpa_wgsl<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_window_sdpa_tile4_blk_def::<F>(
        new_wgsl_builder(),
        max_d,
        nt,
        Target::WebGpu,
    ))
}
