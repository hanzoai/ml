//! Host DSP framing/WOLA utilities, 18-target planning, GPU/host launchers, CPU f32 oracle,
//! and cross-backend offline lowering for [`crate::audio_denoise`].

use super::{
    audio_spectral_denoise_vad, audio_spectral_denoise_vad_blk,
    audio_spectral_denoise_vad_blk_shared_bytes, AudioDenoiseConfig, AudioDenoiseGainMode,
    AUDIO_VAD_STRIDE,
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

/// Center-pad and slice a 1D PCM waveform into `[n_frames, n_fft]` frames (`n_frames = n_samples / hop`).
pub fn frame_pcm(pcm: &[f32], n_fft: usize, hop: usize) -> Vec<f32> {
    if pcm.is_empty() || hop == 0 {
        return Vec::new();
    }
    let n_frames = pcm.len() / hop;
    let half = n_fft / 2;
    let mut frames = vec![0.0f32; n_frames * n_fft];
    for f in 0..n_frames {
        let base = f * n_fft;
        for k in 0..n_fft {
            let raw = f * hop + k;
            if raw >= half {
                let pos = raw - half;
                if pos < pcm.len() {
                    frames[base + k] = pcm[pos];
                }
            }
        }
    }
    frames
}

/// Weighted overlap-add (WOLA) reconstruction from denoised `[n_frames, n_fft]` frames back to PCM.
pub fn overlap_add_frames(
    denoised_frames: &[f32],
    window: &[f32],
    n_fft: usize,
    hop: usize,
    n_samples: usize,
) -> Vec<f32> {
    let n_frames = denoised_frames.len() / n_fft;
    let half = n_fft / 2;
    let mut out = vec![0.0f32; n_samples];
    let mut norm = vec![0.0f32; n_samples];
    for f in 0..n_frames {
        let base = f * n_fft;
        for k in 0..n_fft {
            let raw = f * hop + k;
            if raw >= half {
                let pos = raw - half;
                if pos < n_samples {
                    let w = window[k];
                    out[pos] += denoised_frames[base + k] * w;
                    norm[pos] += w * w;
                }
            }
        }
    }
    for i in 0..n_samples {
        if norm[i] > 1e-8 {
            out[i] /= norm[i];
        }
    }
    out
}

/// Estimate tracked noise-floor PSD `[n_bins]` by averaging Hann-windowed STFT power across
/// `n_noise_frames` noise-only frames.
pub fn estimate_noise_psd_from_frames(
    frames: &[f32],
    window: &[f32],
    n_fft: usize,
    n_noise_frames: usize,
) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let avail = (frames.len() / n_fft).min(n_noise_frames).max(1);
    let two_pi = 2.0f32 * std::f32::consts::PI;
    let cos_tbl: Vec<f32> = (0..n_fft)
        .map(|k| (two_pi * (k as f32) / (n_fft as f32)).cos())
        .collect();
    let sin_tbl: Vec<f32> = (0..n_fft)
        .map(|k| (two_pi * (k as f32) / (n_fft as f32)).sin())
        .collect();
    let mut psd = vec![0.0f32; n_bins];
    let mut xw = vec![0.0f32; n_fft];
    for f in 0..avail {
        let base = f * n_fft;
        for k in 0..n_fft {
            xw[k] = frames[base + k] * window[k];
        }
        for b in 0..n_bins {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let mut idx = 0usize;
            for &s in &xw {
                re += s * cos_tbl[idx];
                im -= s * sin_tbl[idx];
                idx += b;
                if idx >= n_fft {
                    idx -= n_fft;
                }
            }
            psd[b] += re * re + im * im;
        }
    }
    let inv = 1.0f32 / (avail as f32);
    for p in &mut psd {
        *p = (*p * inv).max(1e-10);
    }
    psd
}

/// Global signal-to-noise ratio (dB) between reference `clean` and `test` waveforms.
pub fn compute_snr_db(clean: &[f32], test: &[f32]) -> f32 {
    assert_eq!(clean.len(), test.len());
    let sig: f64 = clean.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let err: f64 = clean
        .iter()
        .zip(test)
        .map(|(&c, &t)| {
            let d = (t as f64) - (c as f64);
            d * d
        })
        .sum();
    (10.0 * (sig / err.max(1e-12)).log10()) as f32
}

/// Launch descriptor for [`audio_spectral_denoise_vad_blk`].
pub fn audio_spectral_denoise_vad_blk_spec(nt: usize, max_fft: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "audio_spectral_denoise_vad_blk",
        nt as u32,
        audio_spectral_denoise_vad_blk_shared_bytes(max_fft, nt),
    )
}

/// Validate [`audio_spectral_denoise_vad_blk`] against `profile`.
pub fn audio_spectral_denoise_vad_blk_validate(
    profile: &TargetProfile,
    nt: usize,
    max_fft: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&audio_spectral_denoise_vad_blk_spec(nt, max_fft))
}

/// Target-validated launch schedule for [`audio_spectral_denoise_vad_blk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioDenoiseTargetPlan {
    pub denoise_vad_spec: LaunchSpec,
}

/// Compute and validate the optimal spectral denoiser + VAD launch schedule on any of the 18
/// [`TargetProfile`]s.
pub fn plan_audio_denoise_for_profile(
    profile: &TargetProfile,
    max_fft: usize,
) -> Result<AudioDenoiseTargetPlan, LaunchValidationError> {
    let nt = profile.recommended_norm_nt(128);
    let denoise_vad_spec = audio_spectral_denoise_vad_blk_spec(nt, max_fft);
    profile.validate_launch(&denoise_vad_spec)?;
    Ok(AudioDenoiseTargetPlan { denoise_vad_spec })
}

/// Pack host [`AudioDenoiseConfig`] parameters into the 7-element `params` uniform slice.
pub fn pack_denoise_params(cfg: &AudioDenoiseConfig) -> [f32; 7] {
    let xi_h1 = 10.0f32.powf(cfg.snr_prior_db / 10.0);
    let xi_h1_ratio = xi_h1 / (1.0 + xi_h1);
    let ln_1_xi_h1 = (1.0 + xi_h1).ln();
    [
        cfg.g_min,
        cfg.over_sub,
        xi_h1_ratio,
        ln_1_xi_h1,
        cfg.vad_threshold,
        cfg.eps,
        cfg.sample_rate as f32,
    ]
}

/// GPU-resident launcher for [`audio_spectral_denoise_vad`] / [`audio_spectral_denoise_vad_blk`]
/// (`max_fft = 512`).
#[allow(clippy::too_many_arguments)]
pub fn try_audio_spectral_denoise_vad_handles<R: Runtime>(
    client: &ComputeClient<R>,
    frames_handle: &cubecl::server::Handle,
    frames_len: usize,
    window_handle: &cubecl::server::Handle,
    window_len: usize,
    noise_psd_handle: &cubecl::server::Handle,
    noise_psd_len: usize,
    denoised_handle: &cubecl::server::Handle,
    vad_out_handle: &cubecl::server::Handle,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    n_frames: usize,
) -> Result<(), LaunchValidationError> {
    const MAX_FFT: usize = 512;
    if n_frames == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("audio_spectral_denoise_vad", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let g = (n_frames as u32).div_ceil(block).max(1);
        unsafe {
            audio_spectral_denoise_vad::launch_unchecked::<f32, R>(
                client,
                Grid::Static(g, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(frames_handle.clone(), frames_len),
                ArrayArg::from_raw_parts(window_handle.clone(), window_len),
                ArrayArg::from_raw_parts(noise_psd_handle.clone(), noise_psd_len),
                ArrayArg::from_raw_parts(denoised_handle.clone(), frames_len),
                ArrayArg::from_raw_parts(vad_out_handle.clone(), n_frames * AUDIO_VAD_STRIDE),
                ArrayArg::from_raw_parts(params_handle.clone(), 7),
                ArrayArg::from_raw_parts(meta_handle.clone(), 4),
                MAX_FFT,
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        audio_spectral_denoise_vad_blk_validate(&profile, nt, MAX_FFT)?;
        unsafe {
            audio_spectral_denoise_vad_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_frames as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(frames_handle.clone(), frames_len),
                ArrayArg::from_raw_parts(window_handle.clone(), window_len),
                ArrayArg::from_raw_parts(noise_psd_handle.clone(), noise_psd_len),
                ArrayArg::from_raw_parts(denoised_handle.clone(), frames_len),
                ArrayArg::from_raw_parts(vad_out_handle.clone(), n_frames * AUDIO_VAD_STRIDE),
                ArrayArg::from_raw_parts(params_handle.clone(), 7),
                ArrayArg::from_raw_parts(meta_handle.clone(), 4),
                MAX_FFT,
                nt,
                profile.target,
            );
        }
    }
    Ok(())
}

/// Target-validated host slice launcher for [`audio_spectral_denoise_vad`].
/// Pass `frames_per_stream = 0` to broadcast a single `noise_psd: [n_bins]` across all frames,
/// or `frames_per_stream > 0` for multi-caller batched streams (`noise_psd: [n_streams, n_bins]`).
/// Returns `(denoised_frames, vad_out)`.
pub fn try_audio_spectral_denoise_vad_run<R: Runtime>(
    client: &ComputeClient<R>,
    frames: &[f32],
    window: &[f32],
    noise_psd: &[f32],
    cfg: &AudioDenoiseConfig,
    frames_per_stream: usize,
) -> Result<(Vec<f32>, Vec<f32>), LaunchValidationError> {
    assert!(cfg.n_fft > 0 && cfg.n_fft <= 512);
    assert_eq!(frames.len() % cfg.n_fft, 0);
    assert_eq!(window.len(), cfg.n_fft);
    let n_frames = frames.len() / cfg.n_fft;
    if n_frames == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_bins = cfg.n_bins();
    if frames_per_stream == 0 {
        assert_eq!(noise_psd.len(), n_bins);
    } else {
        let n_streams = n_frames.div_ceil(frames_per_stream);
        assert!(noise_psd.len() >= n_streams * n_bins);
    }
    let params = pack_denoise_params(cfg);
    let meta = [
        n_frames as u32,
        cfg.n_fft as u32,
        cfg.gain_mode as u32,
        frames_per_stream as u32,
    ];
    let fh = client.create_from_slice(f32::as_bytes(frames));
    let wh = client.create_from_slice(f32::as_bytes(window));
    let nh = client.create_from_slice(f32::as_bytes(noise_psd));
    let dh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; frames.len()]));
    let vh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_frames * AUDIO_VAD_STRIDE]));
    let ph = client.create_from_slice(f32::as_bytes(&params));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_audio_spectral_denoise_vad_handles::<R>(
        client,
        &fh,
        frames.len(),
        &wh,
        window.len(),
        &nh,
        noise_psd.len(),
        &dh,
        &vh,
        &ph,
        &mh,
        n_frames,
    )?;
    let denoised = f32::from_bytes(&client.read_one_unchecked(dh)).to_vec();
    let vad = f32::from_bytes(&client.read_one_unchecked(vh)).to_vec();
    Ok((denoised, vad))
}

fn exp_int_e1_ref(v_in: f32) -> f32 {
    let v = v_in.max(1e-6);
    if v <= 1.0 {
        -v.ln()
            - 0.57721566
            + v * (0.99999193
                + v * (-0.24991055 + v * (0.05519968 + v * (-0.00976004 + v * 0.00107857))))
    } else if v < 30.0 {
        let num = v * v + 2.334733 * v + 0.250621;
        let den = v * v + 3.330657 * v + 1.681534;
        ((-v).exp() / v) * (num / den)
    } else {
        0.0
    }
}

/// Exact CPU `f32` reference oracle for [`audio_spectral_denoise_vad`].
pub fn audio_spectral_denoise_vad_ref(
    frames: &[f32],
    window: &[f32],
    noise_psd: &[f32],
    cfg: &AudioDenoiseConfig,
    frames_per_stream: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n_fft = cfg.n_fft;
    let n_bins = cfg.n_bins();
    let n_frames = frames.len() / n_fft;
    if n_frames == 0 {
        return (Vec::new(), Vec::new());
    }
    let params = pack_denoise_params(cfg);
    let [g_min, over_sub, xi_h1_ratio, ln_1_xi_h1, vad_thresh, eps, sr] = params;
    let ln_g_min = g_min.ln();
    let two_pi = 2.0f32 * std::f32::consts::PI;
    let cos_tbl: Vec<f32> = (0..n_fft)
        .map(|k| (two_pi * (k as f32) / (n_fft as f32)).cos())
        .collect();
    let sin_tbl: Vec<f32> = (0..n_fft)
        .map(|k| (two_pi * (k as f32) / (n_fft as f32)).sin())
        .collect();

    let mut denoised = vec![0.0f32; frames.len()];
    let mut vad_out = vec![0.0f32; n_frames * AUDIO_VAD_STRIDE];
    let mut xw = vec![0.0f32; n_fft];
    let mut re_buf = vec![0.0f32; n_bins];
    let mut im_buf = vec![0.0f32; n_bins];
    let is_even = n_fft % 2 == 0;
    let last_double = if is_even { n_bins - 1 } else { n_bins };
    let inv_n = 1.0f32 / (n_fft as f32);

    for frame in 0..n_frames {
        let fbase = frame * n_fft;
        let stream = if frames_per_stream > 0 {
            frame / frames_per_stream
        } else {
            0
        };
        let nbase = stream * n_bins;
        for k in 0..n_fft {
            xw[k] = frames[fbase + k] * window[k];
        }

        let (mut b0_p, mut b0_n) = (0.0f32, 0.0f32);
        let (mut b1_p, mut b1_n, mut b1_llr, mut b1_c) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut b2_p, mut b2_n, mut b2_llr, mut b2_c) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut b3_p, mut b3_n, mut b3_llr, mut b3_c) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut sp_gain = 0.0f32;

        for b in 0..n_bins {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let mut idx = 0usize;
            for &s in &xw {
                re += s * cos_tbl[idx];
                im -= s * sin_tbl[idx];
                idx += b;
                if idx >= n_fft {
                    idx -= n_fft;
                }
            }
            let pwr = re * re + im * im;
            let n_psd = noise_psd[nbase + b].max(eps);
            let gamma = pwr / n_psd;
            let llr = (gamma * xi_h1_ratio - ln_1_xi_h1).clamp(-4.0, 12.0);
            let p_bin = 1.0f32 / (1.0f32 + (-llr).exp());
            let xi = (gamma - over_sub).max(1e-4);
            let ratio = xi / (1.0 + xi);
            let g = match cfg.gain_mode {
                AudioDenoiseGainMode::Wiener => ratio,
                AudioDenoiseGainMode::MmseLsa => ratio * (0.5 * exp_int_e1_ref(ratio * gamma)).exp(),
                AudioDenoiseGainMode::OmLsa => {
                    let g_lsa =
                        (ratio * (0.5 * exp_int_e1_ref(ratio * gamma)).exp()).clamp(g_min, 1.0);
                    (p_bin * g_lsa.ln() + (1.0 - p_bin) * ln_g_min).exp()
                }
            }
            .clamp(g_min, 1.0);
            re_buf[b] = re * g;
            im_buf[b] = im * g;

            let freq = (b as f32) * sr / (n_fft as f32);
            if freq < 300.0 {
                b0_p += pwr;
                b0_n += n_psd;
            } else if freq < 1000.0 {
                b1_p += pwr;
                b1_n += n_psd;
                b1_llr += llr;
                b1_c += 1.0;
                sp_gain += g;
            } else if freq < 3400.0 {
                b2_p += pwr;
                b2_n += n_psd;
                b2_llr += llr;
                b2_c += 1.0;
                sp_gain += g;
            } else {
                b3_p += pwr;
                b3_n += n_psd;
                b3_llr += llr;
                b3_c += 1.0;
            }
        }

        for n in 0..n_fft {
            let mut acc = re_buf[0];
            let mut idx = n;
            for b in 1..last_double {
                acc += 2.0 * (re_buf[b] * cos_tbl[idx] - im_buf[b] * sin_tbl[idx]);
                idx += n;
                if idx >= n_fft {
                    idx -= n_fft;
                }
            }
            if is_even {
                acc += if n % 2 == 0 {
                    re_buf[n_bins - 1]
                } else {
                    -re_buf[n_bins - 1]
                };
            }
            denoised[fbase + n] = acc * inv_n;
        }

        let snr = |p: f32, n: f32| 10.0 * (p / n.max(eps)).max(1e-6).log10();
        let p1 = 1.0 / (1.0 + (-(b1_llr / b1_c.max(1.0))).exp());
        let p2 = 1.0 / (1.0 + (-(b2_llr / b2_c.max(1.0))).exp());
        let p3 = 1.0 / (1.0 + (-(b3_llr / b3_c.max(1.0))).exp());
        let speech_prob = 0.45 * p1 + 0.45 * p2 + 0.10 * p3;
        let vbase = frame * AUDIO_VAD_STRIDE;
        vad_out[vbase] = speech_prob;
        vad_out[vbase + 1] = if speech_prob >= vad_thresh { 1.0 } else { 0.0 };
        vad_out[vbase + 2] = snr(b1_p + b2_p, b1_n + b2_n);
        vad_out[vbase + 3] = sp_gain / (b1_c + b2_c).max(1.0);
        vad_out[vbase + 4] = snr(b0_p, b0_n);
        vad_out[vbase + 5] = snr(b1_p, b1_n);
        vad_out[vbase + 6] = snr(b2_p, b2_n);
        vad_out[vbase + 7] = snr(b3_p, b3_n);
    }
    (denoised, vad_out)
}

fn build_audio_denoise_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    max_fft: usize,
    nt: usize,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let frames = builder.input_array(ty_f).into();
    let window = builder.input_array(ty_f).into();
    let noise_psd = builder.input_array(ty_f).into();
    let denoised_frames = builder.output_array(ty_f).into();
    let vad_out = builder.output_array(ty_f32).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    audio_spectral_denoise_vad_blk::expand::<F>(
        &mut builder.scope,
        frames,
        window,
        noise_psd,
        denoised_frames,
        vad_out,
        params,
        meta,
        max_fft,
        nt,
        tgt,
    );
    let entry = format!(
        "audio_spectral_denoise_vad_blk_f_{}",
        elem_entry_suffix::<F>()
    );
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`audio_spectral_denoise_vad_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_audio_denoise_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    max_fft: usize,
    nt: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_audio_denoise_blk_def::<F>(new_cuda_builder(), max_fft, nt, Target::Cuda),
        arch,
    )
}

/// Lower [`audio_spectral_denoise_vad_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_audio_denoise_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_fft: usize,
    nt: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_audio_denoise_blk_def::<F>(new_hip_builder(arch), max_fft, nt, Target::Rocm),
        arch,
    )
}

/// Lower [`audio_spectral_denoise_vad_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_audio_denoise_metal<F: Float + CubeElement>(
    max_fft: usize,
    nt: usize,
) -> Result<String, String> {
    compile_metal_definition(build_audio_denoise_blk_def::<F>(
        new_metal_builder(),
        max_fft,
        nt,
        Target::Metal,
    ))
}

/// Lower [`audio_spectral_denoise_vad_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_audio_denoise_wgsl<F: Float + CubeElement>(
    max_fft: usize,
    nt: usize,
) -> Result<String, String> {
    compile_wgsl_definition(build_audio_denoise_blk_def::<F>(
        new_wgsl_builder(),
        max_fft,
        nt,
        Target::WebGpu,
    ))
}
