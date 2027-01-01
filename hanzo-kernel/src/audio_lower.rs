//! Cross-backend offline DSL lowering, 18-target planning/validation, and Metal/CPU parity tests
//! for the fused Audio STFT + Mel Filterbank + Log10/Ln/dB kernel ([`crate::audio`]).
//!
//! Lowers [`audio_stft_mel_db_blk`] across all 18 [`TargetProfile`]s:
//! - **CUDA C++** (`sm_80` / `sm_90` / `sm_121` DGX Spark)
//! - **ROCm / HIP C++** (`gfx1151` Strix Halo / RDNA3 / RDNA4 / `gfx942` CDNA)
//! - **Metal MSL** (Apple Silicon M-series, `--features metal`)
//! - **WGSL** (Vulkan SPIR-V / DX12 Xbox & Desktop / WebGPU, `--features wgpu` / `--features metal`)

pub use crate::audio::*;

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

/// Target-validated launch schedule for [`audio_stft_mel_db_blk`] on a [`TargetProfile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioTargetPlan {
    pub stft_mel_spec: LaunchSpec,
}

/// Compute and validate the optimal audio front-end launch schedule on any of the 18 [`TargetProfile`]s.
pub fn plan_audio_for_profile(
    profile: &TargetProfile,
    max_fft: usize,
) -> Result<AudioTargetPlan, LaunchValidationError> {
    let nt = profile.recommended_norm_nt(128);
    let stft_mel_spec = audio_stft_mel_db_blk_spec(nt, max_fft);
    profile.validate_launch(&stft_mel_spec)?;
    Ok(AudioTargetPlan { stft_mel_spec })
}

fn build_audio_stft_mel_db_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    nt: usize,
    max_fft: usize,
) -> KernelDefinition {
    let max_bins = max_fft / 2 + 1;
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let pcm = builder.input_array(ty_f).into();
    let window = builder.input_array(ty_f).into();
    let mel_fb = builder.input_array(ty_f).into();
    let out = builder.output_array(ty_f).into();
    let params = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    audio_stft_mel_db_blk::expand::<F>(
        &mut builder.scope,
        pcm,
        window,
        mel_fb,
        out,
        params,
        meta,
        max_fft,
        max_bins,
    );
    let entry = format!("audio_stft_mel_db_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower [`audio_stft_mel_db_blk`] to canonical CUDA C++ (`sm_80` / `sm_90` / `sm_121`).
pub fn lower_audio_cuda<F: Float + CubeElement>(
    arch: &CudaArchitecture,
    nt: usize,
    max_fft: usize,
) -> Result<String, String> {
    compile_cuda_definition(
        build_audio_stft_mel_db_blk_def::<F>(new_cuda_builder(), nt, max_fft),
        arch,
    )
}

/// Lower [`audio_stft_mel_db_blk`] to canonical ROCm / HIP C++ (`GFX11`/`GFX12`/`GFX94`).
pub fn lower_audio_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    nt: usize,
    max_fft: usize,
) -> Result<String, String> {
    compile_hip_definition(
        build_audio_stft_mel_db_blk_def::<F>(new_hip_builder(arch), nt, max_fft),
        arch,
    )
}

/// Lower [`audio_stft_mel_db_blk`] to canonical Apple Metal MSL (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_audio_metal<F: Float + CubeElement>(
    nt: usize,
    max_fft: usize,
) -> Result<String, String> {
    compile_metal_definition(build_audio_stft_mel_db_blk_def::<F>(
        new_metal_builder(),
        nt,
        max_fft,
    ))
}

/// Lower [`audio_stft_mel_db_blk`] to canonical WGSL (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_audio_wgsl<F: Float + CubeElement>(
    nt: usize,
    max_fft: usize,
) -> Result<String, String> {
    compile_wgsl_definition(build_audio_stft_mel_db_blk_def::<F>(
        new_wgsl_builder(),
        nt,
        max_fft,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
    use crate::vision_lower::all_target_profiles;

    /// Deterministic 16 kHz speech-like multi-formant harmonic + soft ambient waveform.
    fn synthetic_speech_pcm(n_samples: usize, sample_rate: usize) -> Vec<f32> {
        let mut s = 0xCAFE_BABE_1234_5678u64;
        let sr = sample_rate as f32;
        (0..n_samples)
            .map(|i| {
                let t = i as f32 / sr;
                let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
                let voice = 0.40 * (2.0 * std::f32::consts::PI * 165.0 * t).sin()
                    + 0.28 * (2.0 * std::f32::consts::PI * 495.0 * t).sin()
                    + 0.18 * (2.0 * std::f32::consts::PI * 1180.0 * t).sin()
                    + 0.12 * (2.0 * std::f32::consts::PI * 2450.0 * t).sin()
                    + 0.06 * (2.0 * std::f32::consts::PI * 4800.0 * t).sin();
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let ambient = ((s % 2000) as f32 / 1000.0 - 1.0) * 0.015;
                env * voice + ambient
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn all_18_target_profiles_plan_and_validate_audio_stft_mel() {
        let profiles = all_target_profiles();
        assert_eq!(profiles.len(), 18);
        for max_fft in [400usize, 512usize] {
            assert!(audio_stft_mel_db_blk_shared_bytes(max_fft) <= WEBGPU_MIN_SHARED_MEM_BYTES);
            for p in &profiles {
                let plan = plan_audio_for_profile(p, max_fft).unwrap_or_else(|e| {
                    panic!(
                        "audio plan failed for {:?} ({:?}) max_fft={max_fft}: {e}",
                        p.api, p.device_class
                    )
                });
                assert!(plan.stft_mel_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
                if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                    assert!(plan.stft_mel_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
                }
            }
        }
    }

    #[test]
    fn mel_filterbank_and_hann_window_invariants() {
        let w80 = AudioMelConfig::whisper_80();
        let win400 = w80.build_hann_window();
        assert_eq!(win400.len(), 400);
        assert!(win400[0].abs() < 1e-6);
        assert!((win400[200] - 1.0).abs() < 1e-6);

        let fb80 = w80.build_mel_filterbank();
        assert_eq!(fb80.len(), 80 * 201);
        assert!(fb80.iter().all(|&v| v >= 0.0 && v.is_finite()));
        for m in 0..80 {
            let row_sum: f32 = fb80[m * 201..(m + 1) * 201].iter().sum();
            assert!(row_sum > 0.0, "empty mel filter {m}");
        }

        let cohere = AudioMelConfig::cohere_transcribe_2_nano();
        let win512 = cohere.build_hann_window();
        assert_eq!(win512.len(), 512);
        assert!(win512[..56].iter().all(|&v| v == 0.0));
        assert!(win512[456..].iter().all(|&v| v == 0.0));
        assert!((win512[256] - 1.0).abs() < 1e-6);
        assert_eq!(cohere.n_frames(16_000), 100);
        assert_eq!(cohere.n_bins(), 257);
    }

    #[test]
    fn offline_cuda_and_hip_lowering_audio_stft_mel() {
        for ver in [80u32, 90, 121] {
            let arch = CudaArchitecture { version: ver };
            let cuda = lower_audio_cuda::<f32>(&arch, 128, 512).expect("cuda audio");
            assert!(cuda.contains("#include <cuda_runtime.h>"));
            assert!(cuda.contains("audio_stft_mel_db_blk_f_f32"));
        }
        for arch in [
            AMDArchitecture::GFX11,
            AMDArchitecture::GFX12,
            AMDArchitecture::GFX94,
        ] {
            let hip = lower_audio_hip::<f32>(&arch, 128, 512).expect("hip audio");
            assert!(hip.contains("#include <hip/hip_runtime.h>"));
            assert!(hip.contains("audio_stft_mel_db_blk_f_f32"));
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn offline_metal_msl_lowering_audio_stft_mel() {
        let msl = lower_audio_metal::<f32>(128, 512).expect("metal msl audio");
        assert!(msl.contains("[[kernel]]"));
        assert!(msl.contains("audio_stft_mel_db_blk_f_f32"));
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    #[test]
    fn offline_wgsl_lowering_audio_stft_mel() {
        let wgsl = lower_audio_wgsl::<f32>(64, 512).expect("wgsl audio");
        assert!(wgsl.contains("@compute"));
        assert!(wgsl.contains("audio_stft_mel_db_blk_f_f32"));
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn audio_stft_mel_cpu_parity_presets() {
        use cubecl::cpu::{CpuDevice, CpuRuntime};
        let c = CpuRuntime::client(&CpuDevice::default());
        let pcm = synthetic_speech_pcm(1_600, 16_000);
        let mut db_cfg = AudioMelConfig::whisper_80();
        db_cfg.log_mode = AudioLogMode::Db10Log10;
        db_cfg.power = 1;

        for (name, cfg) in [
            ("whisper_80", AudioMelConfig::whisper_80()),
            ("qwen3_asr_128", AudioMelConfig::qwen3_asr_128()),
            ("cohere_2_nano", AudioMelConfig::cohere_transcribe_2_nano()),
            ("tiny_asr_80", AudioMelConfig::tiny_asr_80()),
            ("db_mag", db_cfg),
        ] {
            let win = cfg.build_hann_window();
            let fb = cfg.build_mel_filterbank();
            let got = try_audio_stft_mel_db_run::<CpuRuntime>(&c, &pcm, &win, &fb, &cfg)
                .expect("audio cpu run");
            let want = audio_stft_mel_db_ref(&pcm, &win, &fb, &cfg);
            let err = max_abs_diff(&got, &want);
            assert!(err < 1e-4, "audio cpu preset {name} max_abs_err={err}");
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn audio_stft_mel_metal_parity_and_bench_1sec_16khz() {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        use std::time::Instant;

        let _guard = crate::vision_lower::METAL_BENCH_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let client = WgpuRuntime::client(&WgpuDevice::default());
        let pcm = synthetic_speech_pcm(16_000, 16_000);

        // 1. Whisper / TinyASR 1-second 16 kHz -> [100, 80] log10 mel spectrogram
        let whisper_cfg = AudioMelConfig::whisper_80();
        let w_win = whisper_cfg.build_hann_window();
        let w_fb = whisper_cfg.build_mel_filterbank();
        assert_eq!(whisper_cfg.n_frames(pcm.len()), 100);
        let got_w =
            try_audio_stft_mel_db_run::<WgpuRuntime>(&client, &pcm, &w_win, &w_fb, &whisper_cfg)
                .expect("whisper metal");
        assert_eq!(got_w.len(), 100 * 80);
        let ref_w = audio_stft_mel_db_ref(&pcm, &w_win, &w_fb, &whisper_cfg);
        let whisper_err = max_abs_diff(&got_w, &ref_w);
        assert!(
            whisper_err < 1e-4,
            "Whisper [100, 80] Metal parity failed: max_abs_err={whisper_err}"
        );

        // 2. Cohere Transcribe 2 Nano 1-second 16 kHz -> [100, 128] ln mel spectrogram (n_fft=512)
        let cohere_cfg = AudioMelConfig::cohere_transcribe_2_nano();
        let c_win = cohere_cfg.build_hann_window();
        let c_fb = cohere_cfg.build_mel_filterbank();
        let got_c =
            try_audio_stft_mel_db_run::<WgpuRuntime>(&client, &pcm, &c_win, &c_fb, &cohere_cfg)
                .expect("cohere metal");
        assert_eq!(got_c.len(), 100 * 128);
        let ref_c = audio_stft_mel_db_ref(&pcm, &c_win, &c_fb, &cohere_cfg);
        let cohere_err = max_abs_diff(&got_c, &ref_c);
        assert!(
            cohere_err < 1e-4,
            "Cohere [100, 128] Metal parity failed: max_abs_err={cohere_err}"
        );

        // 3. Qwen3-ASR / Whisper-v3 1-second 16 kHz -> [100, 128] log10 mel spectrogram (n_fft=400)
        //    with Whisper-v3/Qwen3-ASR canonical 80 dB dynamic-range floor (max - 8.0).
        let qwen_cfg = AudioMelConfig::qwen3_asr_128();
        let q_win = qwen_cfg.build_hann_window();
        let q_fb = qwen_cfg.build_mel_filterbank();
        let got_q =
            try_audio_stft_mel_db_run::<WgpuRuntime>(&client, &pcm, &q_win, &q_fb, &qwen_cfg)
                .expect("qwen3-asr metal");
        assert_eq!(got_q.len(), 100 * 128);
        let ref_q = audio_stft_mel_db_ref(&pcm, &q_win, &q_fb, &qwen_cfg);
        let q_peak_g = got_q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let q_peak_r = ref_q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let got_q_dr: Vec<f32> = got_q.iter().map(|&v| v.max(q_peak_g - 8.0)).collect();
        let ref_q_dr: Vec<f32> = ref_q.iter().map(|&v| v.max(q_peak_r - 8.0)).collect();
        let qwen_err = max_abs_diff(&got_q_dr, &ref_q_dr);
        assert!(
            qwen_err < 1e-4,
            "Qwen3-ASR [100, 128] Metal parity failed: max_abs_err={qwen_err}"
        );

        // 4. Spectral tone localization: 1000 Hz tone peaks in the mel bin centered near 1000 Hz.
        let tone: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let tone_mel =
            try_audio_stft_mel_db_run::<WgpuRuntime>(&client, &tone, &w_win, &w_fb, &whisper_cfg)
                .expect("tone metal");
        let mid_frame = &tone_mel[50 * 80..51 * 80];
        let peak_bin = mid_frame
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        assert!(
            (24..=28).contains(&peak_bin),
            "1000 Hz peak landed in unexpected mel bin {peak_bin}"
        );

        // 5. Real Metal GPU steady-state latency benchmark (GPU-resident handles, 1-sec 16 kHz)
        let profile = TargetProfile::from_runtime(&client);
        let nt = profile.recommended_norm_nt(128);
        audio_stft_mel_db_blk_validate(&profile, nt, 512).expect("validate audio blk");
        let bench_cfg = |cfg: &AudioMelConfig, win: &[f32], fb: &[f32]| -> f64 {
            let n_frames = cfg.n_frames(pcm.len());
            let out_len = n_frames * cfg.n_mels;
            let meta = [
                pcm.len() as u32,
                n_frames as u32,
                cfg.n_fft as u32,
                cfg.hop_length as u32,
                cfg.n_mels as u32,
                cfg.center_pad as u32,
                cfg.pad_mode as u32,
                cfg.power,
                cfg.log_mode as u32,
            ];
            let ph = client.create_from_slice(f32::as_bytes(&pcm));
            let wh = client.create_from_slice(f32::as_bytes(win));
            let fh = client.create_from_slice(f32::as_bytes(fb));
            let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
            let prh = client.create_from_slice(f32::as_bytes(&[cfg.log_floor]));
            let mh = client.create_from_slice(u32::as_bytes(&meta));
            let launch = || unsafe {
                audio_stft_mel_db_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client,
                    Grid::Static(n_frames as u32, 1, 1),
                    Block::new_1d(nt as u32),
                    ArrayArg::from_raw_parts(ph.clone(), pcm.len()),
                    ArrayArg::from_raw_parts(wh.clone(), win.len()),
                    ArrayArg::from_raw_parts(fh.clone(), fb.len()),
                    ArrayArg::from_raw_parts(oh.clone(), out_len),
                    ArrayArg::from_raw_parts(prh.clone(), 1),
                    ArrayArg::from_raw_parts(mh.clone(), meta.len()),
                    512,
                    257,
                );
            };
            for _ in 0..15 {
                launch();
            }
            cubecl::future::block_on(client.sync()).expect("sync warmup");
            let iters = 40usize;
            let mut samples = [0.0f64; 3];
            for s in &mut samples {
                let t0 = Instant::now();
                for _ in 0..iters {
                    launch();
                }
                cubecl::future::block_on(client.sync()).expect("sync bench");
                *s = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[1]
        };

        let whisper_us = bench_cfg(&whisper_cfg, &w_win, &w_fb);
        let cohere_us = bench_cfg(&cohere_cfg, &c_win, &c_fb);
        let qwen_us = bench_cfg(&qwen_cfg, &q_win, &q_fb);
        println!(
            "[Metal M4 Max] audio_stft_mel_db 1s 16kHz Whisper [100, 80] (n_fft=400, log10): max_abs_err={:.3e}, latency={:.1} us",
            whisper_err, whisper_us
        );
        println!(
            "[Metal M4 Max] audio_stft_mel_db 1s 16kHz Cohere [100, 128] (n_fft=512, ln): max_abs_err={:.3e}, latency={:.1} us",
            cohere_err, cohere_us
        );
        println!(
            "[Metal M4 Max] audio_stft_mel_db 1s 16kHz Qwen3-ASR [100, 128] (n_fft=400, log10): max_abs_err={:.3e}, latency={:.1} us",
            qwen_err, qwen_us
        );
    }
}
