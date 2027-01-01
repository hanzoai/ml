//! 18-target planner, GPU/host launchers, CPU f32 oracle, room-acoustic ERLE/retention metrics,
//! and cross-backend offline lowering for [`crate::audio_aec`].

use super::{
    audio_aec_nlms, audio_aec_nlms_blk, audio_aec_nlms_blk_shared_bytes, AudioAecConfig,
    AudioAecDtdMode, AUDIO_AEC_DEFAULT_MAX_HOP, AUDIO_AEC_DEFAULT_MAX_TAPS,
    AUDIO_AEC_STATS_STRIDE,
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

/// Choose the optimal power-of-two workgroup width `nt` for [`audio_aec_nlms_blk`] on `profile`.
///
/// Selects a single hardware subgroup (`32` on Metal / CUDA / ROCm RDNA, `64` on ROCm CDNA) when
/// subgroup shuffles are available — unlocking the zero-barrier inner loop — and `64` on portable
/// Vulkan/WGSL/WebGPU targets.
pub fn recommended_audio_aec_nt(profile: &TargetProfile) -> usize {
    if matches!(profile.target, Target::Cuda | Target::Rocm | Target::Metal)
        && profile.subgroup.supports_shuffle
    {
        let plane = (profile.subgroup.preferred_width as usize).clamp(32, 64);
        plane.min(profile.memory.max_workgroup_threads as usize)
    } else {
        profile.recommended_norm_nt(64).min(64).max(1)
    }
}

/// Launch descriptor for [`audio_aec_nlms_blk`].
pub fn audio_aec_nlms_blk_spec(nt: usize, max_taps: usize, max_hop: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "audio_aec_nlms_blk",
        nt as u32,
        audio_aec_nlms_blk_shared_bytes(max_taps, max_hop, nt),
    )
}

/// Validate [`audio_aec_nlms_blk`] against `profile`.
pub fn audio_aec_nlms_blk_validate(
    profile: &TargetProfile,
    nt: usize,
    max_taps: usize,
    max_hop: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&audio_aec_nlms_blk_spec(nt, max_taps, max_hop))
}

/// Target-validated launch plan for [`audio_aec_nlms_blk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioAecTargetPlan {
    pub aec_spec: LaunchSpec,
}

/// Compute and validate the optimal batched NLMS AEC + DTD launch schedule on any of the 18
/// [`TargetProfile`]s.
pub fn plan_audio_aec_for_profile(
    profile: &TargetProfile,
    max_taps: usize,
    max_hop: usize,
) -> Result<AudioAecTargetPlan, LaunchValidationError> {
    let nt = recommended_audio_aec_nt(profile);
    let aec_spec = audio_aec_nlms_blk_spec(nt, max_taps, max_hop);
    profile.validate_launch(&aec_spec)?;
    Ok(AudioAecTargetPlan { aec_spec })
}

/// Pack host [`AudioAecConfig`] scalar parameters into the 6-element `params` buffer.
pub fn pack_aec_params(cfg: &AudioAecConfig) -> [f32; 6] {
    [
        cfg.mu,
        cfg.eps,
        cfg.dtd_threshold,
        cfg.leakage,
        cfg.far_energy_thresh,
        cfg.dtd_hangover_samples as f32,
    ]
}

/// Pack stream/stride/offset/DTD metadata into the 9-element `meta` buffer.
#[allow(clippy::too_many_arguments)]
pub fn pack_aec_meta(
    n_streams: usize,
    n_samples: usize,
    n_taps: usize,
    far_stride: usize,
    far_offset: usize,
    io_stride: usize,
    io_offset: usize,
    cfg: &AudioAecConfig,
) -> [u32; 9] {
    [
        n_streams as u32,
        n_samples as u32,
        n_taps as u32,
        far_stride as u32,
        far_offset as u32,
        io_stride as u32,
        io_offset as u32,
        cfg.dtd_mode as u32,
        cfg.force_freeze as u32,
    ]
}

/// Echo Return Loss Enhancement (`ERLE`, dB) between echo-corrupted mic `mic_echo` and residual
/// `err_out`: `10 * log10(E[mic_echo^2] / E[err_out^2])`.
pub fn compute_erle_db(mic_echo: &[f32], err_out: &[f32]) -> f32 {
    assert_eq!(mic_echo.len(), err_out.len());
    let p_mic: f64 = mic_echo.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let p_err: f64 = err_out.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (10.0 * (p_mic / p_err.max(1e-12)).log10()) as f32
}

/// Double-talk speech retention fraction `[0.0, 1.0]` combining waveform fidelity
/// (`1 - ||e - s_near||^2 / ||s_near||^2`) and normalized cosine correlation.
/// Returns `(energy_retention, cosine_similarity)`.
pub fn compute_speech_retention(near_clean: &[f32], aec_out: &[f32]) -> (f32, f32) {
    assert_eq!(near_clean.len(), aec_out.len());
    let mut s_sq = 0.0f64;
    let mut o_sq = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (&s, &o) in near_clean.iter().zip(aec_out) {
        let sf = s as f64;
        let of = o as f64;
        s_sq += sf * sf;
        o_sq += of * of;
        let d = of - sf;
        diff_sq += d * d;
        dot += sf * of;
    }
    let energy_ret = (1.0 - diff_sq / s_sq.max(1e-12)).clamp(0.0, 1.0) as f32;
    let cosine = (dot / (s_sq.sqrt() * o_sq.sqrt()).max(1e-12)).clamp(-1.0, 1.0) as f32;
    (energy_ret, cosine)
}

/// GPU-resident launcher for [`audio_aec_nlms`] / [`audio_aec_nlms_blk`]
/// (`max_taps = 256, max_hop = 256`). Updates `weights_handle` in-place on device.
#[allow(clippy::too_many_arguments)]
pub fn try_audio_aec_nlms_handles<R: Runtime>(
    client: &ComputeClient<R>,
    far_end_handle: &cubecl::server::Handle,
    far_end_len: usize,
    near_mic_handle: &cubecl::server::Handle,
    near_mic_len: usize,
    weights_handle: &cubecl::server::Handle,
    weights_len: usize,
    out_err_handle: &cubecl::server::Handle,
    out_err_len: usize,
    stats_out_handle: &cubecl::server::Handle,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    n_streams: usize,
) -> Result<(), LaunchValidationError> {
    if n_streams == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("audio_aec_nlms", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let g = (n_streams as u32).div_ceil(block).max(1);
        unsafe {
            audio_aec_nlms::launch_unchecked::<f32, R>(
                client,
                Grid::Static(g, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(far_end_handle.clone(), far_end_len),
                ArrayArg::from_raw_parts(near_mic_handle.clone(), near_mic_len),
                ArrayArg::from_raw_parts(weights_handle.clone(), weights_len),
                ArrayArg::from_raw_parts(out_err_handle.clone(), out_err_len),
                ArrayArg::from_raw_parts(
                    stats_out_handle.clone(),
                    n_streams * AUDIO_AEC_STATS_STRIDE,
                ),
                ArrayArg::from_raw_parts(params_handle.clone(), 6),
                ArrayArg::from_raw_parts(meta_handle.clone(), 9),
                AUDIO_AEC_DEFAULT_MAX_TAPS,
                AUDIO_AEC_DEFAULT_MAX_HOP,
            );
        }
    } else {
        let nt = recommended_audio_aec_nt(&profile);
        audio_aec_nlms_blk_validate(
            &profile,
            nt,
            AUDIO_AEC_DEFAULT_MAX_TAPS,
            AUDIO_AEC_DEFAULT_MAX_HOP,
        )?;
        unsafe {
            audio_aec_nlms_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_streams as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(far_end_handle.clone(), far_end_len),
                ArrayArg::from_raw_parts(near_mic_handle.clone(), near_mic_len),
                ArrayArg::from_raw_parts(weights_handle.clone(), weights_len),
                ArrayArg::from_raw_parts(out_err_handle.clone(), out_err_len),
                ArrayArg::from_raw_parts(
                    stats_out_handle.clone(),
                    n_streams * AUDIO_AEC_STATS_STRIDE,
                ),
                ArrayArg::from_raw_parts(params_handle.clone(), 6),
                ArrayArg::from_raw_parts(meta_handle.clone(), 9),
                AUDIO_AEC_DEFAULT_MAX_TAPS,
                AUDIO_AEC_DEFAULT_MAX_HOP,
                nt,
                profile.target,
            );
        }
    }
    Ok(())
}

/// Target-validated host slice launcher for batched NLMS AEC + DTD.
///
/// Updates `weights: &mut [f32]` (`[n_streams, cfg.n_taps]`) in-place via device execution and
/// returns `(out_err, stats_out)`. Supports both single-hop buffers (`far_stride = far_offset +
/// n_samples`, `io_stride = n_samples`, `io_offset = 0`) and strided windows inside larger
/// streaming buffers.
#[allow(clippy::too_many_arguments)]
pub fn try_audio_aec_nlms_run<R: Runtime>(
    client: &ComputeClient<R>,
    far_end: &[f32],
    near_mic: &[f32],
    weights: &mut [f32],
    n_streams: usize,
    n_samples: usize,
    far_stride: usize,
    far_offset: usize,
    io_stride: usize,
    io_offset: usize,
    cfg: &AudioAecConfig,
) -> Result<(Vec<f32>, Vec<f32>), LaunchValidationError> {
    assert!(cfg.n_taps > 0 && cfg.n_taps <= AUDIO_AEC_DEFAULT_MAX_TAPS);
    assert_eq!(weights.len(), n_streams * cfg.n_taps);
    assert_eq!(far_end.len(), n_streams * far_stride);
    assert_eq!(near_mic.len(), n_streams * io_stride);
    assert!(far_offset + n_samples <= far_stride);
    assert!(io_offset + n_samples <= io_stride);
    if n_streams == 0 || n_samples == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let params = pack_aec_params(cfg);
    let meta = pack_aec_meta(
        n_streams, n_samples, cfg.n_taps, far_stride, far_offset, io_stride, io_offset, cfg,
    );
    let fh = client.create_from_slice(f32::as_bytes(far_end));
    let nh = client.create_from_slice(f32::as_bytes(near_mic));
    let wh = client.create_from_slice(f32::as_bytes(weights));
    let eh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; near_mic.len()]));
    let sh = client.create_from_slice(f32::as_bytes(&vec![
        0.0f32;
        n_streams * AUDIO_AEC_STATS_STRIDE
    ]));
    let ph = client.create_from_slice(f32::as_bytes(&params));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_audio_aec_nlms_handles::<R>(
        client,
        &fh,
        far_end.len(),
        &nh,
        near_mic.len(),
        &wh,
        weights.len(),
        &eh,
        near_mic.len(),
        &sh,
        &ph,
        &mh,
        n_streams,
    )?;

    let w_bytes = client.read_one_unchecked(wh);
    weights.copy_from_slice(f32::from_bytes(&w_bytes));
    let out_err = f32::from_bytes(&client.read_one_unchecked(eh)).to_vec();
    let stats = f32::from_bytes(&client.read_one_unchecked(sh)).to_vec();
    Ok((out_err, stats))
}

/// Exact CPU `f32` reference oracle for [`audio_aec_nlms`] / [`audio_aec_nlms_blk`].
#[allow(clippy::too_many_arguments)]
pub fn audio_aec_nlms_ref(
    far_end: &[f32],
    near_mic: &[f32],
    weights: &mut [f32],
    n_streams: usize,
    n_samples: usize,
    far_stride: usize,
    far_offset: usize,
    io_stride: usize,
    io_offset: usize,
    cfg: &AudioAecConfig,
) -> (Vec<f32>, Vec<f32>) {
    let n_taps = cfg.n_taps;
    assert_eq!(weights.len(), n_streams * n_taps);
    assert_eq!(far_end.len(), n_streams * far_stride);
    assert_eq!(near_mic.len(), n_streams * io_stride);
    let mut out_err = vec![0.0f32; near_mic.len()];
    let mut stats_out = vec![0.0f32; n_streams * AUDIO_AEC_STATS_STRIDE];
    if n_streams == 0 || n_samples == 0 {
        return (out_err, stats_out);
    }

    let leak = 1.0f32 - cfg.leakage;
    let inv_taps = 1.0f32 / (n_taps as f32);
    let dtd_thresh_sq = cfg.dtd_threshold * cfg.dtd_threshold;

    for s in 0..n_streams {
        let fbase = s * far_stride;
        let ibase = s * io_stride;
        let wbase = s * n_taps;
        let w = &mut weights[wbase..wbase + n_taps];

        let mut ema_d = 0.0f32;
        let mut hang_rem = 0u32;
        let mut near_acc = 0.0f32;
        let mut err_acc = 0.0f32;
        let mut far_acc = 0.0f32;
        let mut echo_acc = 0.0f32;
        let mut frozen_cnt = 0u32;

        let mut chunk_start = 0usize;
        while chunk_start < n_samples {
            let chunk_len = (n_samples - chunk_start).min(AUDIO_AEC_DEFAULT_MAX_HOP);
            if chunk_start == 0 {
                let d_sum: f32 = (0..chunk_len)
                    .map(|m| {
                        let dv = near_mic[ibase + io_offset + m];
                        dv * dv
                    })
                    .sum();
                ema_d = d_sum / (chunk_len as f32);
            }
            for m in 0..chunk_len {
                let n = chunk_start + m;
                let fpos = far_offset + n;
                let d = near_mic[ibase + io_offset + n];
                let x_cur = far_end[fbase + fpos];

                let mut y_hat = 0.0f32;
                let mut x_en = 0.0f32;
                let mut x_max = 0.0f32;
                for (k, &wk) in w.iter().enumerate() {
                    let xv = if fpos >= k {
                        far_end[fbase + fpos - k]
                    } else {
                        0.0f32
                    };
                    y_hat += wk * xv;
                    x_en += xv * xv;
                    x_max = x_max.max(xv.abs());
                }
                let e = d - y_hat;
                out_err[ibase + io_offset + n] = e;

                ema_d = 0.975 * ema_d + 0.025 * (d * d);
                let mut trig = false;
                if matches!(
                    cfg.dtd_mode,
                    AudioAecDtdMode::Geigel | AudioAecDtdMode::HybridGeigelEnergy
                ) && d.abs() > cfg.dtd_threshold * x_max + 1e-6
                {
                    trig = true;
                }
                if matches!(
                    cfg.dtd_mode,
                    AudioAecDtdMode::EnergyRatio | AudioAecDtdMode::HybridGeigelEnergy
                ) && ema_d > dtd_thresh_sq * (x_en * inv_taps) + 1e-8
                {
                    trig = true;
                }
                let dtd_frozen = if trig {
                    hang_rem = cfg.dtd_hangover_samples;
                    true
                } else if hang_rem > 0 {
                    hang_rem -= 1;
                    true
                } else {
                    false
                };

                if cfg.force_freeze || dtd_frozen {
                    frozen_cnt += 1;
                } else if x_en > cfg.far_energy_thresh {
                    let step_sc = (cfg.mu * e) / (x_en + cfg.eps);
                    for (k, wk) in w.iter_mut().enumerate() {
                        let xv = if fpos >= k {
                            far_end[fbase + fpos - k]
                        } else {
                            0.0f32
                        };
                        *wk = leak * *wk + step_sc * xv;
                    }
                }

                near_acc += d * d;
                err_acc += e * e;
                far_acc += x_cur * x_cur;
                echo_acc += y_hat * y_hat;
            }
            chunk_start += chunk_len;
        }

        let w_norm: f32 = w.iter().map(|&v| v * v).sum();
        let inv_n = 1.0f32 / (n_samples as f32);
        let near_pow = near_acc * inv_n;
        let err_pow = err_acc * inv_n;
        let freeze_ratio = (frozen_cnt as f32) * inv_n;
        let sbase = s * AUDIO_AEC_STATS_STRIDE;
        stats_out[sbase] = 10.0 * (near_pow / err_pow.max(1e-10)).max(1e-6).log10();
        stats_out[sbase + 1] = freeze_ratio;
        stats_out[sbase + 2] = if freeze_ratio >= 0.25 { 1.0 } else { 0.0 };
        stats_out[sbase + 3] = near_pow;
        stats_out[sbase + 4] = err_pow;
        stats_out[sbase + 5] = far_acc * inv_n;
        stats_out[sbase + 6] = echo_acc * inv_n;
        stats_out[sbase + 7] = w_norm;
    }

    (out_err, stats_out)
}

fn build_audio_aec_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    max_taps: usize,
    max_hop: usize,
    nt: usize,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let far_end = builder.input_array(ty_f).into();
    let near_mic = builder.input_array(ty_f).into();
    let weights = builder.output_array(ty_f).into();
    let out_err = builder.output_array(ty_f).into();
    let stats_out = builder.output_array(ty_f32).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    audio_aec_nlms_blk::expand::<F>(
        &mut builder.scope,
        far_end,
        near_mic,
        weights,
        out_err,
        stats_out,
        params,
        meta,
        max_taps,
        max_hop,
        nt,
        tgt,
    );
    let entry = format!("audio_aec_nlms_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`audio_aec_nlms_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_audio_aec_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    max_taps: usize,
    max_hop: usize,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_audio_aec_blk_def::<F>(new_cuda_builder(), max_taps, max_hop, nt, Target::Cuda),
        arch,
    )
}

/// Lower [`audio_aec_nlms_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_audio_aec_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_taps: usize,
    max_hop: usize,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_audio_aec_blk_def::<F>(new_hip_builder(arch), max_taps, max_hop, nt, Target::Rocm),
        arch,
    )
}

/// Lower [`audio_aec_nlms_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_audio_aec_metal<F: Float + CubeElement>(
    max_taps: usize,
    max_hop: usize,
    nt: usize,
) -> Result<String, String> {
    compile_metal_definition(build_audio_aec_blk_def::<F>(
        new_metal_builder(),
        max_taps,
        max_hop,
        nt,
        Target::Metal,
    ))
}

/// Lower [`audio_aec_nlms_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_audio_aec_wgsl<F: Float + CubeElement>(
    max_taps: usize,
    max_hop: usize,
    nt: usize,
) -> Result<String, String> {
    compile_wgsl_definition(build_audio_aec_blk_def::<F>(
        new_wgsl_builder(),
        max_taps,
        max_hop,
        nt,
        Target::WebGpu,
    ))
}
