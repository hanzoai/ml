//! 18-target planner, GPU/host launchers, CPU `f32` oracles, and cross-backend offline lowering
//! for [`crate::vision_delta_sdpa`].

use super::{
    vision_delta_kv_scatter, vision_delta_sdpa, vision_delta_sdpa_blk,
    vision_delta_sdpa_blk_shared_bytes, vision_delta_sdpa_tile4_blk, VisionDeltaSdpaConfig,
    VisionDeltaSdpaIoMode, VISION_DELTA_SDPA_MAX_D,
};
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision_lower::{compile_cuda_definition, new_cuda_builder};
#[cfg(feature = "metal")]
use crate::vision_lower::{compile_metal_definition, new_metal_builder};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use crate::vision_lower::{compile_wgsl_definition, new_wgsl_builder};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Recommended cooperative workgroup width `nt` for [`vision_delta_sdpa_blk`] /
/// [`vision_delta_sdpa_tile4_blk`] on `profile`.
pub fn recommended_vision_delta_sdpa_nt(profile: &TargetProfile) -> usize {
    match profile.target {
        Target::Cuda | Target::Rocm | Target::Metal => profile.recommended_norm_nt(128),
        Target::Vulkan | Target::WebGpu | Target::Cpu => {
            profile.recommended_norm_nt(64).min(64).max(32)
        }
    }
}

/// Launch descriptor for [`vision_delta_sdpa_blk`].
pub fn vision_delta_sdpa_blk_spec(nt: usize, max_d: usize, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_sdpa_blk",
        nt as u32,
        vision_delta_sdpa_blk_shared_bytes(max_d, nt, tgt),
    )
}

/// Launch descriptor for [`vision_delta_sdpa_tile4_blk`].
pub fn vision_delta_sdpa_tile4_blk_spec(nt: usize, max_d: usize, tgt: Target) -> LaunchSpec {
    LaunchSpec::new_1d(
        "vision_delta_sdpa_tile4_blk",
        nt as u32,
        vision_delta_sdpa_blk_shared_bytes(max_d, nt, tgt),
    )
}

/// Launch descriptor for [`vision_delta_kv_scatter`].
pub fn vision_delta_kv_scatter_spec(block: u32) -> LaunchSpec {
    let mut spec = LaunchSpec::new_1d("vision_delta_kv_scatter", block, 0);
    spec.requires_coop_block = false;
    spec
}

/// Validate [`vision_delta_sdpa_blk`] against `profile`.
pub fn vision_delta_sdpa_blk_validate(
    profile: &TargetProfile,
    nt: usize,
    max_d: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&vision_delta_sdpa_blk_spec(nt, max_d, profile.target))
}

/// Target-validated launch schedule for sparse Delta-Vision FlashAttention + KV cache scatter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionDeltaSdpaTargetPlan {
    pub delta_sdpa_spec: LaunchSpec,
    pub tile4_sdpa_spec: LaunchSpec,
    pub kv_scatter_spec: LaunchSpec,
}

/// Compute and validate the optimal sparse Delta-Vision SDPA schedule on any of the 18
/// [`TargetProfile`]s.
pub fn plan_vision_delta_sdpa_for_profile(
    profile: &TargetProfile,
    max_d: usize,
) -> Result<VisionDeltaSdpaTargetPlan, LaunchValidationError> {
    let nt = recommended_vision_delta_sdpa_nt(profile);
    let delta_sdpa_spec = vision_delta_sdpa_blk_spec(nt, max_d, profile.target);
    let tile4_sdpa_spec = vision_delta_sdpa_tile4_blk_spec(nt, max_d, profile.target);
    let kv_scatter_spec = vision_delta_kv_scatter_spec(profile.recommended_rope_block());
    profile.validate_launch(&delta_sdpa_spec)?;
    profile.validate_launch(&tile4_sdpa_spec)?;
    profile.validate_launch(&kv_scatter_spec)?;
    Ok(VisionDeltaSdpaTargetPlan {
        delta_sdpa_spec,
        tile4_sdpa_spec,
        kv_scatter_spec,
    })
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_kv_scatter`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_kv_scatter_handles<R: Runtime>(
    client: &ComputeClient<R>,
    k_dirty_handle: &cubecl::server::Handle,
    v_dirty_handle: &cubecl::server::Handle,
    dirty_kv_len: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    n_dirty_items: usize,
    k_full_handle: &cubecl::server::Handle,
    v_full_handle: &cubecl::server::Handle,
    full_kv_len: usize,
    meta_handle: &cubecl::server::Handle,
    n_kv_heads: usize,
    d: usize,
    tile_unit: usize,
) -> Result<(), LaunchValidationError> {
    if n_dirty_items == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    let block = profile.recommended_rope_block();
    profile.validate_launch(&vision_delta_kv_scatter_spec(block))?;
    let total = (n_dirty_items * tile_unit * n_kv_heads * d) as u32;
    let grid = total.div_ceil(block).max(1);
    unsafe {
        vision_delta_kv_scatter::launch_unchecked::<f32, R>(
            client,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(k_dirty_handle.clone(), dirty_kv_len),
            ArrayArg::from_raw_parts(v_dirty_handle.clone(), dirty_kv_len),
            ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items),
            ArrayArg::from_raw_parts(k_full_handle.clone(), full_kv_len),
            ArrayArg::from_raw_parts(v_full_handle.clone(), full_kv_len),
            ArrayArg::from_raw_parts(meta_handle.clone(), 4),
        );
    }
    Ok(())
}

/// Target-validated host slice launcher for [`vision_delta_kv_scatter`].
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_kv_scatter_run<R: Runtime>(
    client: &ComputeClient<R>,
    k_dirty: &[f32],
    v_dirty: &[f32],
    dirty_idx: &[u32],
    k_full_init: &[f32],
    v_full_init: &[f32],
    n_kv_heads: usize,
    d: usize,
    tile_unit: usize,
) -> Result<(Vec<f32>, Vec<f32>), LaunchValidationError> {
    let unit = tile_unit.max(1);
    if dirty_idx.is_empty() {
        return Ok((k_full_init.to_vec(), v_full_init.to_vec()));
    }
    let meta = [dirty_idx.len() as u32, n_kv_heads as u32, d as u32, unit as u32];
    let kdh = client.create_from_slice(f32::as_bytes(k_dirty));
    let vdh = client.create_from_slice(f32::as_bytes(v_dirty));
    let dih = client.create_from_slice(u32::as_bytes(dirty_idx));
    let kfh = client.create_from_slice(f32::as_bytes(k_full_init));
    let vfh = client.create_from_slice(f32::as_bytes(v_full_init));
    let mh = client.create_from_slice(u32::as_bytes(&meta));
    try_vision_delta_kv_scatter_handles::<R>(
        client,
        &kdh,
        &vdh,
        k_dirty.len(),
        &dih,
        dirty_idx.len(),
        &kfh,
        &vfh,
        k_full_init.len(),
        &mh,
        n_kv_heads,
        d,
        unit,
    )?;
    let kf = f32::from_bytes(&client.read_one_unchecked(kfh)).to_vec();
    let vf = f32::from_bytes(&client.read_one_unchecked(vfh)).to_vec();
    Ok((kf, vf))
}

/// Exact CPU `f32` reference oracle for [`vision_delta_kv_scatter`].
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_kv_scatter_ref(
    k_dirty: &[f32],
    v_dirty: &[f32],
    dirty_idx: &[u32],
    k_full_init: &[f32],
    v_full_init: &[f32],
    n_kv_heads: usize,
    d: usize,
    tile_unit: usize,
) -> (Vec<f32>, Vec<f32>) {
    let unit = tile_unit.max(1);
    let row_elems = n_kv_heads * d;
    let mut kf = k_full_init.to_vec();
    let mut vf = v_full_init.to_vec();
    for (tile_slot, &raw) in dirty_idx.iter().enumerate() {
        for sub in 0..unit {
            let src = (tile_slot * unit + sub) * row_elems;
            let dst = ((raw as usize) * unit + sub) * row_elems;
            kf[dst..dst + row_elems].copy_from_slice(&k_dirty[src..src + row_elems]);
            vf[dst..dst + row_elems].copy_from_slice(&v_dirty[src..src + row_elems]);
        }
    }
    (kf, vf)
}

/// Zero-round-trip GPU-resident launcher for [`vision_delta_sdpa`] / [`vision_delta_sdpa_blk`] /
/// [`vision_delta_sdpa_tile4_blk`].
///
/// Set `use_tile4 = true` when `tile_unit == 4`, `causal == false`, `window_radius == 0`, and all
/// `cu_seqlens` entries are multiples of `4` to unlock the 4-query shared-K/V fast path on
/// CUDA / ROCm / Metal.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_sdpa_handles<R: Runtime>(
    client: &ComputeClient<R>,
    q_handle: &cubecl::server::Handle,
    q_len: usize,
    k_handle: &cubecl::server::Handle,
    v_handle: &cubecl::server::Handle,
    kv_len: usize,
    dirty_idx_handle: &cubecl::server::Handle,
    n_dirty_items: usize,
    out_handle: &cubecl::server::Handle,
    out_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    meta_len: usize,
    n_heads: usize,
    tile_unit: usize,
    use_tile4: bool,
) -> Result<(), LaunchValidationError> {
    if n_dirty_items == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    let unit = tile_unit.max(1);
    let n_dirty_tokens = n_dirty_items * unit;
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("vision_delta_sdpa", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let rows = (n_dirty_tokens * n_heads) as u32;
        unsafe {
            vision_delta_sdpa::launch_unchecked::<f32, R>(
                client,
                Grid::Static(rows.div_ceil(block).max(1), 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(v_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len),
                VISION_DELTA_SDPA_MAX_D,
            );
        }
    } else if use_tile4
        && unit == 4
        && matches!(profile.target, Target::Cuda | Target::Rocm | Target::Metal)
    {
        let nt = recommended_vision_delta_sdpa_nt(&profile);
        profile.validate_launch(&vision_delta_sdpa_tile4_blk_spec(
            nt,
            VISION_DELTA_SDPA_MAX_D,
            profile.target,
        ))?;
        unsafe {
            vision_delta_sdpa_tile4_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_dirty_items as u32, n_heads as u32, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(v_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len),
                VISION_DELTA_SDPA_MAX_D,
                nt,
            );
        }
    } else {
        let nt = recommended_vision_delta_sdpa_nt(&profile);
        vision_delta_sdpa_blk_validate(&profile, nt, VISION_DELTA_SDPA_MAX_D)?;
        unsafe {
            vision_delta_sdpa_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_dirty_tokens as u32, n_heads as u32, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(q_handle.clone(), q_len),
                ArrayArg::from_raw_parts(k_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(v_handle.clone(), kv_len),
                ArrayArg::from_raw_parts(dirty_idx_handle.clone(), n_dirty_items),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), meta_len),
                VISION_DELTA_SDPA_MAX_D,
                nt,
                profile.target,
            );
        }
    }
    Ok(())
}

/// Target-validated host slice launcher for sparse dirty-query / full-cached-KV FlashAttention.
///
/// For `CompactQScatterOut` and `ScatterFull`, pass the existing full-frame `initial_out` cache
/// (or `None` to zero-initialize); only tokens referenced by `dirty_idx` are overwritten.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_delta_sdpa_run<R: Runtime>(
    client: &ComputeClient<R>,
    q: &[f32],
    k_full: &[f32],
    v_full: &[f32],
    dirty_idx: &[u32],
    cu_seqlens: &[u32],
    initial_out: Option<&[f32]>,
    n_full: usize,
    cfg: &VisionDeltaSdpaConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    assert!(
        cfg.head_dim <= VISION_DELTA_SDPA_MAX_D,
        "vision_delta_sdpa: head_dim {} > {}",
        cfg.head_dim,
        VISION_DELTA_SDPA_MAX_D
    );
    let unit = cfg.tile_unit.max(1);
    let out_tokens = match cfg.io_mode {
        VisionDeltaSdpaIoMode::Compact => dirty_idx.len() * unit,
        VisionDeltaSdpaIoMode::CompactQScatterOut | VisionDeltaSdpaIoMode::ScatterFull => n_full,
    };
    let expected_out_len = out_tokens * cfg.n_heads * cfg.head_dim;
    let init_out = initial_out
        .map(|s| {
            assert_eq!(s.len(), expected_out_len);
            s.to_vec()
        })
        .unwrap_or_else(|| vec![0.0f32; expected_out_len]);
    if dirty_idx.is_empty() {
        return Ok(init_out);
    }

    let aligned_cu = cu_seqlens.iter().all(|&x| x % 4 == 0);
    let use_tile4 = unit == 4 && !cfg.causal && cfg.window_radius == 0 && aligned_cu;
    let meta = cfg.pack_meta(dirty_idx.len(), n_full, cu_seqlens);
    let qh = client.create_from_slice(f32::as_bytes(q));
    let kh = client.create_from_slice(f32::as_bytes(k_full));
    let vh = client.create_from_slice(f32::as_bytes(v_full));
    let dh = client.create_from_slice(u32::as_bytes(dirty_idx));
    let oh = client.create_from_slice(f32::as_bytes(&init_out));
    let ph = client.create_from_slice(f32::as_bytes(&[cfg.scale]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_vision_delta_sdpa_handles::<R>(
        client,
        &qh,
        q.len(),
        &kh,
        &vh,
        k_full.len(),
        &dh,
        dirty_idx.len(),
        &oh,
        expected_out_len,
        &ph,
        &mh,
        meta.len(),
        cfg.n_heads,
        unit,
        use_tile4,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Exact two-pass CPU `f32` reference oracle for [`vision_delta_sdpa`] / [`vision_delta_sdpa_blk`].
#[allow(clippy::too_many_arguments)]
pub fn vision_delta_sdpa_ref(
    q: &[f32],
    k_full: &[f32],
    v_full: &[f32],
    dirty_idx: &[u32],
    cu_seqlens: &[u32],
    initial_out: Option<&[f32]>,
    n_full: usize,
    cfg: &VisionDeltaSdpaConfig,
) -> Vec<f32> {
    let unit = cfg.tile_unit.max(1);
    let d = cfg.head_dim;
    let groups = cfg.n_heads / cfg.n_kv_heads;
    let out_tokens = match cfg.io_mode {
        VisionDeltaSdpaIoMode::Compact => dirty_idx.len() * unit,
        VisionDeltaSdpaIoMode::CompactQScatterOut | VisionDeltaSdpaIoMode::ScatterFull => n_full,
    };
    let expected_out_len = out_tokens * cfg.n_heads * d;
    let mut out = initial_out
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0.0f32; expected_out_len]);
    let num_seqs = cu_seqlens.len().saturating_sub(1);

    for (tile_slot, &raw) in dirty_idx.iter().enumerate() {
        for sub in 0..unit {
            let q_slot = tile_slot * unit + sub;
            let full_tok = (raw as usize) * unit + sub;
            let (mut seg_start, mut seg_end) = if num_seqs > 0 {
                let mut lo = 0usize;
                let mut hi = num_seqs;
                while lo + 1 < hi {
                    let mid = (lo + hi) / 2;
                    if cu_seqlens[mid] as usize <= full_tok {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (cu_seqlens[lo] as usize, cu_seqlens[lo + 1] as usize)
            } else {
                (0usize, n_full)
            };
            if cfg.window_radius > 0 {
                seg_start = seg_start.max(full_tok.saturating_sub(cfg.window_radius));
                seg_end = seg_end.min(full_tok + cfg.window_radius + 1);
            }
            if cfg.causal {
                seg_end = seg_end.min(full_tok + 1);
            }

            let q_tok = match cfg.io_mode {
                VisionDeltaSdpaIoMode::ScatterFull => full_tok,
                VisionDeltaSdpaIoMode::Compact | VisionDeltaSdpaIoMode::CompactQScatterOut => {
                    q_slot
                }
            };
            let out_tok = match cfg.io_mode {
                VisionDeltaSdpaIoMode::Compact => q_slot,
                VisionDeltaSdpaIoMode::CompactQScatterOut | VisionDeltaSdpaIoMode::ScatterFull => {
                    full_tok
                }
            };

            for h in 0..cfg.n_heads {
                let kv_h = h / groups;
                let qbase = (q_tok * cfg.n_heads + h) * d;
                let obase = (out_tok * cfg.n_heads + h) * d;
                if seg_end <= seg_start {
                    out[obase..obase + d].fill(0.0f32);
                    continue;
                }
                let mut scores = Vec::with_capacity(seg_end - seg_start);
                let mut max_s = f32::NEG_INFINITY;
                for kk in seg_start..seg_end {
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
                    for (idx, kk) in (seg_start..seg_end).enumerate() {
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

fn build_vision_delta_sdpa_blk_def<F: Float + CubeElement>(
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
    vision_delta_sdpa_blk::expand::<F>(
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
    let entry = format!("vision_delta_sdpa_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_vision_delta_sdpa_tile4_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    max_d: usize,
    nt: usize,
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
    vision_delta_sdpa_tile4_blk::expand::<F>(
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
    );
    let entry = format!("vision_delta_sdpa_tile4_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_vision_delta_kv_scatter_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    block: u32,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let k_dirty = builder.input_array(ty_f).into();
    let v_dirty = builder.input_array(ty_f).into();
    let dirty_idx = builder.input_array(ty_u32).into();
    let k_full = builder.output_array(ty_f).into();
    let v_full = builder.output_array(ty_f).into();
    let meta = builder.input_array(ty_u32).into();
    vision_delta_kv_scatter::expand::<F>(
        &mut builder.scope,
        k_dirty,
        v_dirty,
        dirty_idx,
        k_full,
        v_full,
        meta,
    );
    let entry = format!("vision_delta_kv_scatter_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(block))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`vision_delta_sdpa_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_sdpa_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_sdpa_blk_def::<F>(new_cuda_builder(), max_d, nt, Target::Cuda),
        arch,
    )
}

/// Lower [`vision_delta_sdpa_tile4_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_sdpa_tile4_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_sdpa_tile4_blk_def::<F>(new_cuda_builder(), max_d, nt),
        arch,
    )
}

/// Lower [`vision_delta_sdpa_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_sdpa_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_sdpa_blk_def::<F>(new_hip_builder(arch), max_d, nt, Target::Rocm),
        arch,
    )
}

/// Lower [`vision_delta_sdpa_tile4_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_sdpa_tile4_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_sdpa_tile4_blk_def::<F>(new_hip_builder(arch), max_d, nt),
        arch,
    )
}

/// Lower [`vision_delta_sdpa_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_sdpa_metal<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_sdpa_blk_def::<F>(
        new_metal_builder(),
        max_d,
        nt,
        Target::Metal,
    ))
}

/// Lower [`vision_delta_sdpa_tile4_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_sdpa_tile4_metal<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_sdpa_tile4_blk_def::<F>(
        new_metal_builder(),
        max_d,
        nt,
    ))
}

/// Lower [`vision_delta_sdpa_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_sdpa_wgsl<F: Float + CubeElement>(
    max_d: usize,
    nt: usize,
) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_sdpa_blk_def::<F>(
        new_wgsl_builder(),
        max_d,
        nt,
        Target::WebGpu,
    ))
}

/// Lower [`vision_delta_kv_scatter`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_vision_delta_kv_scatter_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    block: u32,
) -> Result<String, String> {
    compile_cuda_definition(
        build_vision_delta_kv_scatter_def::<F>(new_cuda_builder(), block),
        arch,
    )
}

/// Lower [`vision_delta_kv_scatter`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_vision_delta_kv_scatter_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    block: u32,
) -> Result<String, String> {
    compile_hip_definition(
        build_vision_delta_kv_scatter_def::<F>(new_hip_builder(arch), block),
        arch,
    )
}

/// Lower [`vision_delta_kv_scatter`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_delta_kv_scatter_metal<F: Float + CubeElement>(
    block: u32,
) -> Result<String, String> {
    compile_metal_definition(build_vision_delta_kv_scatter_def::<F>(
        new_metal_builder(),
        block,
    ))
}

/// Lower [`vision_delta_kv_scatter`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_delta_kv_scatter_wgsl<F: Float + CubeElement>(
    block: u32,
) -> Result<String, String> {
    compile_wgsl_definition(build_vision_delta_kv_scatter_def::<F>(
        new_wgsl_builder(),
        block,
    ))
}
