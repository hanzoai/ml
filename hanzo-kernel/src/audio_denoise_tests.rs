//! Parity tests, 18-target validation, offline lowering smoke checks, synthetic fan-noise SNR
//! verification, and live Metal M4 Max 1-stream & 32-stream microbenchmarks for
//! [`crate::audio_denoise`].

use super::*;
#[cfg(feature = "metal")]
use crate::target::TargetProfile;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision_lower::all_target_profiles;
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Synthesize a 16 kHz clean speech burst + realistic stationary server/PC fan noise (tonal
/// blade-pass hum at 120/240/360 Hz + colored broadband airflow hiss).
/// Layout: `0.00–0.25s` fan-only, `0.25–0.85s` voiced speech + fan, `0.85–1.00s` fan-only.
fn synthetic_speech_and_fan_noise(n_samples: usize, sample_rate: usize) -> (Vec<f32>, Vec<f32>) {
    let sr = sample_rate as f32;
    let mut s = 0x5EED_FA11_900D_1234u64;
    let mut lp = 0.0f32;
    let mut clean = Vec::with_capacity(n_samples);
    let mut noisy = Vec::with_capacity(n_samples);
    let two_pi = 2.0 * std::f32::consts::PI;

    for i in 0..n_samples {
        let t = (i as f32) / sr;
        // Speech envelope: silent during [0, 0.25) and [0.85, 1.0), active voiced burst in middle.
        let speech_env = if (0.25..0.85).contains(&t) {
            let local = (t - 0.25) / 0.60;
            let fade = (local * 12.0).min(1.0).min(((1.0 - local) * 12.0).min(1.0));
            fade * (0.65 + 0.35 * (two_pi * 4.5 * t).sin())
        } else {
            0.0
        };
        let voice = speech_env
            * (0.34 * (two_pi * 175.0 * t).sin()
                + 0.30 * (two_pi * 350.0 * t).sin()
                + 0.26 * (two_pi * 525.0 * t).sin()
                + 0.22 * (two_pi * 875.0 * t).sin()
                + 0.20 * (two_pi * 1225.0 * t).sin()
                + 0.16 * (two_pi * 1925.0 * t).sin()
                + 0.12 * (two_pi * 2625.0 * t).sin()
                + 0.07 * (two_pi * 3850.0 * t).sin());

        // Stationary fan noise: tonal motor/blade hum (120/240/360 Hz) + colored airflow hiss.
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let white = (s % 4096) as f32 / 2048.0 - 1.0;
        lp = 0.68 * lp + 0.32 * white;
        let fan_tonal = 0.24 * (two_pi * 120.0 * t).sin()
            + 0.14 * (two_pi * 240.0 * t + 0.4).sin()
            + 0.07 * (two_pi * 360.0 * t + 1.1).sin();
        let fan_airflow = 0.22 * lp + 0.06 * white;
        let fan = fan_tonal + fan_airflow;

        clean.push(voice);
        noisy.push(voice + fan);
    }
    (clean, noisy)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn all_18_target_profiles_plan_and_validate_audio_denoise() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for max_fft in [400usize, 512usize] {
        for p in &profiles {
            let plan = plan_audio_denoise_for_profile(p, max_fft).unwrap_or_else(|e| {
                panic!(
                    "audio_denoise plan failed for {:?} ({:?}) max_fft={max_fft}: {e}",
                    p.api, p.device_class
                )
            });
            assert!(
                plan.denoise_vad_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                "shared memory {} B must stay strictly < 16 KiB WebGPU ceiling",
                plan.denoise_vad_spec.shared_bytes
            );
            assert!(plan.denoise_vad_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(plan.denoise_vad_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
            }
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_audio_denoise() {
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        let cuda = lower_audio_denoise_cuda::<f32>(&arch, 512, 128).expect("cuda audio_denoise");
        assert!(cuda.contains("#include <cuda_runtime.h>"));
        assert!(cuda.contains("audio_spectral_denoise_vad_blk_f_f32"));
    }
    for arch in [
        AMDArchitecture::GFX11,
        AMDArchitecture::GFX12,
        AMDArchitecture::GFX94,
    ] {
        let hip = lower_audio_denoise_hip::<f32>(&arch, 512, 128).expect("hip audio_denoise");
        assert!(hip.contains("#include <hip/hip_runtime.h>"));
        assert!(hip.contains("audio_spectral_denoise_vad_blk_f_f32"));
        assert!(hip.contains("__shfl_xor("));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_audio_denoise() {
    let msl = lower_audio_denoise_metal::<f32>(512, 128).expect("metal msl audio_denoise");
    assert!(msl.contains("[[kernel]]"));
    assert!(msl.contains("audio_spectral_denoise_vad_blk_f_f32"));
    assert!(msl.contains("simd_sum("));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_audio_denoise() {
    let wgsl = lower_audio_denoise_wgsl::<f32>(512, 64).expect("wgsl audio_denoise");
    assert!(wgsl.contains("@compute"));
    assert!(wgsl.contains("audio_spectral_denoise_vad_blk_f_f32"));
}

#[cfg(feature = "cpu")]
#[test]
fn audio_denoise_cpu_parity_all_modes_and_snr() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    let (clean, noisy) = synthetic_speech_and_fan_noise(16_000, 16_000);
    let in_snr = compute_snr_db(&clean, &noisy);

    for (name, cfg) in [
        ("mmse_lsa_512", AudioDenoiseConfig::voice_16k_mmse_lsa()),
        ("wiener_512", AudioDenoiseConfig::voice_16k_wiener()),
        ("om_lsa_512", AudioDenoiseConfig::voice_16k_om_lsa()),
        ("whisper_400", AudioDenoiseConfig::whisper_16k_mmse_lsa()),
    ] {
        let win = cfg.build_hann_window();
        let all_frames = frame_pcm(&noisy, cfg.n_fft, cfg.hop_length);
        let noise_psd = estimate_noise_psd_from_frames(&all_frames, &win, cfg.n_fft, 20);
        // Subsample 20 frames (10 fan-only + 10 speech+fan) for fast CPU parity.
        let mut sub_frames = Vec::with_capacity(20 * cfg.n_fft);
        sub_frames.extend_from_slice(&all_frames[0..10 * cfg.n_fft]);
        sub_frames.extend_from_slice(&all_frames[40 * cfg.n_fft..50 * cfg.n_fft]);

        let (got_d, got_v) = try_audio_spectral_denoise_vad_run::<CpuRuntime>(
            &c,
            &sub_frames,
            &win,
            &noise_psd,
            &cfg,
            0,
        )
        .expect("audio_denoise cpu");
        let (ref_d, ref_v) = audio_spectral_denoise_vad_ref(&sub_frames, &win, &noise_psd, &cfg, 0);
        let d_err = max_abs_diff(&got_d, &ref_d);
        let v_err = max_abs_diff(&got_v, &ref_v);
        assert!(d_err < 1e-4, "cpu {name} denoised max_abs_err={d_err}");
        assert!(v_err < 1e-4, "cpu {name} vad max_abs_err={v_err}");

        // Verify VAD separates fan-only frames (0..10) from speech+fan frames (10..20).
        let noise_prob: f32 = (0..10)
            .map(|f| AudioVadFrame::from_slice(&got_v[f * AUDIO_VAD_STRIDE..]).speech_prob)
            .sum::<f32>()
            / 10.0;
        let speech_prob: f32 = (10..20)
            .map(|f| AudioVadFrame::from_slice(&got_v[f * AUDIO_VAD_STRIDE..]).speech_prob)
            .sum::<f32>()
            / 10.0;
        assert!(
            noise_prob < 0.30 && speech_prob > 0.60,
            "cpu {name} VAD failed separation: noise_prob={noise_prob:.3}, speech_prob={speech_prob:.3}"
        );
    }

    // Verify full 1s WOLA reconstruction improves SNR cleanly on synthetic fan noise.
    let cfg = AudioDenoiseConfig::voice_16k_om_lsa();
    let win = cfg.build_hann_window();
    let all_frames = frame_pcm(&noisy, cfg.n_fft, cfg.hop_length);
    let noise_psd = estimate_noise_psd_from_frames(&all_frames, &win, cfg.n_fft, 20);
    let (ref_d, _) = audio_spectral_denoise_vad_ref(&all_frames, &win, &noise_psd, &cfg, 0);
    let restored = overlap_add_frames(&ref_d, &win, cfg.n_fft, cfg.hop_length, clean.len());
    let out_snr = compute_snr_db(&clean, &restored);
    assert!(
        out_snr - in_snr > 5.0,
        "expected > 5 dB SNR improvement on fan noise, got in={in_snr:.2} dB -> out={out_snr:.2} dB"
    );
}

#[cfg(feature = "metal")]
#[test]
fn audio_denoise_metal_parity_snr_and_bench_1stream_and_32stream() {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let nt = profile.recommended_norm_nt(128);
    audio_spectral_denoise_vad_blk_validate(&profile, nt, 512).expect("validate denoise blk");

    let (clean, noisy) = synthetic_speech_and_fan_noise(16_000, 16_000);
    let input_snr_db = compute_snr_db(&clean, &noisy);

    // 1. Live Metal GPU parity across all modes (pow2 FFT/IFFT n_fft=512 AND non-pow2 n_fft=400)
    let mut worst_denoise_err = 0.0f32;
    let mut worst_vad_err = 0.0f32;
    let mut mmse_out_snr_db = 0.0f32;
    let mut omlsa_out_snr_db = 0.0f32;
    let mut wiener_out_snr_db = 0.0f32;
    let mut fan_only_vad_acc = 0.0f32;
    let mut speech_vad_acc = 0.0f32;

    for (name, cfg) in [
        ("mmse_lsa_512", AudioDenoiseConfig::voice_16k_mmse_lsa()),
        ("wiener_512", AudioDenoiseConfig::voice_16k_wiener()),
        ("om_lsa_512", AudioDenoiseConfig::voice_16k_om_lsa()),
        ("whisper_400", AudioDenoiseConfig::whisper_16k_mmse_lsa()),
    ] {
        let win = cfg.build_hann_window();
        let frames = frame_pcm(&noisy, cfg.n_fft, cfg.hop_length);
        assert_eq!(frames.len() / cfg.n_fft, 100);
        let noise_psd = estimate_noise_psd_from_frames(&frames, &win, cfg.n_fft, 20);

        let (got_d, got_v) = try_audio_spectral_denoise_vad_run::<WgpuRuntime>(
            &client, &frames, &win, &noise_psd, &cfg, 0,
        )
        .expect("audio_denoise metal");
        let (ref_d, ref_v) = audio_spectral_denoise_vad_ref(&frames, &win, &noise_psd, &cfg, 0);
        let d_err = max_abs_diff(&got_d, &ref_d);
        let v_err = max_abs_diff(&got_v, &ref_v);
        worst_denoise_err = worst_denoise_err.max(d_err);
        worst_vad_err = worst_vad_err.max(v_err);
        assert!(
            d_err < 1e-4,
            "Metal {name} denoised_frames parity failed: max_abs_err={d_err}"
        );
        assert!(
            v_err < 1e-4,
            "Metal {name} vad_out parity failed: max_abs_err={v_err}"
        );

        let restored = overlap_add_frames(&got_d, &win, cfg.n_fft, cfg.hop_length, clean.len());
        let out_snr = compute_snr_db(&clean, &restored);
        match name {
            "mmse_lsa_512" => {
                mmse_out_snr_db = out_snr;
                let fan_ok = (0..22)
                    .chain(88..100)
                    .filter(|&f| !AudioVadFrame::from_slice(&got_v[f * AUDIO_VAD_STRIDE..]).vad_active)
                    .count();
                let sp_ok = (28..82)
                    .filter(|&f| AudioVadFrame::from_slice(&got_v[f * AUDIO_VAD_STRIDE..]).vad_active)
                    .count();
                fan_only_vad_acc = fan_ok as f32 / 34.0;
                speech_vad_acc = sp_ok as f32 / 54.0;
            }
            "wiener_512" => wiener_out_snr_db = out_snr,
            "om_lsa_512" => omlsa_out_snr_db = out_snr,
            _ => {}
        }
    }

    let mmse_gain_db = mmse_out_snr_db - input_snr_db;
    let omlsa_gain_db = omlsa_out_snr_db - input_snr_db;
    let wiener_gain_db = wiener_out_snr_db - input_snr_db;
    assert!(
        mmse_gain_db > 5.0 && omlsa_gain_db > 6.0 && wiener_gain_db > 5.0,
        "expected strong fan-noise SNR improvement (>5 dB), got mmse=+{mmse_gain_db:.2} dB, omlsa=+{omlsa_gain_db:.2} dB, wiener=+{wiener_gain_db:.2} dB"
    );
    assert!(
        fan_only_vad_acc >= 0.90 && speech_vad_acc >= 0.90,
        "expected >=90% VAD accuracy on fan-only ({fan_only_vad_acc:.2}) and speech ({speech_vad_acc:.2})"
    );

    // 2. Verify multi-stream batched per-stream noise_psd indexing (4 streams x 100 frames)
    let cfg = AudioDenoiseConfig::voice_16k_mmse_lsa();
    let win = cfg.build_hann_window();
    let frames_1s = frame_pcm(&noisy, cfg.n_fft, cfg.hop_length);
    let noise_1s = estimate_noise_psd_from_frames(&frames_1s, &win, cfg.n_fft, 20);
    let mut frames_4s = Vec::with_capacity(frames_1s.len() * 4);
    let mut noise_4s = Vec::with_capacity(noise_1s.len() * 4);
    for st in 0..4usize {
        let scale = 1.0f32 + 0.15 * (st as f32);
        frames_4s.extend(frames_1s.iter().map(|&x| x * scale));
        noise_4s.extend(noise_1s.iter().map(|&p| p * scale * scale));
    }
    let (got_4d, got_4v) = try_audio_spectral_denoise_vad_run::<WgpuRuntime>(
        &client, &frames_4s, &win, &noise_4s, &cfg, 100,
    )
    .expect("batched 4-stream metal");
    let (ref_4d, ref_4v) =
        audio_spectral_denoise_vad_ref(&frames_4s, &win, &noise_4s, &cfg, 100);
    assert!(max_abs_diff(&got_4d, &ref_4d) < 1e-4);
    assert!(max_abs_diff(&got_4v, &ref_4v) < 1e-4);

    // 3. Live M4 Max GPU microbenchmarks:
    //    - 1s single-stream (100 frames, n_fft=512, 16 kHz)
    //    - 32-stream batched (3,200 frames = 32s audio, n_fft=512, 16 kHz)
    let bench_streams = |n_streams: usize| -> f64 {
        let n_frames = n_streams * 100;
        let mut batched_frames = Vec::with_capacity(frames_1s.len() * n_streams);
        let mut batched_noise = Vec::with_capacity(noise_1s.len() * n_streams);
        for _ in 0..n_streams {
            batched_frames.extend_from_slice(&frames_1s);
            batched_noise.extend_from_slice(&noise_1s);
        }
        let params = pack_denoise_params(&cfg);
        let meta = [n_frames as u32, cfg.n_fft as u32, cfg.gain_mode as u32, 100u32];
        let fh = client.create_from_slice(f32::as_bytes(&batched_frames));
        let wh = client.create_from_slice(f32::as_bytes(&win));
        let nh = client.create_from_slice(f32::as_bytes(&batched_noise));
        let dh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; batched_frames.len()]));
        let vh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_frames * AUDIO_VAD_STRIDE]));
        let ph = client.create_from_slice(f32::as_bytes(&params));
        let mh = client.create_from_slice(u32::as_bytes(&meta));

        let launch = || unsafe {
            audio_spectral_denoise_vad_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client,
                Grid::Static(n_frames as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(fh.clone(), batched_frames.len()),
                ArrayArg::from_raw_parts(wh.clone(), win.len()),
                ArrayArg::from_raw_parts(nh.clone(), batched_noise.len()),
                ArrayArg::from_raw_parts(dh.clone(), batched_frames.len()),
                ArrayArg::from_raw_parts(vh.clone(), n_frames * AUDIO_VAD_STRIDE),
                ArrayArg::from_raw_parts(ph.clone(), 7),
                ArrayArg::from_raw_parts(mh.clone(), 4),
                512,
                nt,
                profile.target,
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

    let us_1s = bench_streams(1);
    let rt_1s = 1_000_000.0 / us_1s.max(1e-6);
    let us_32s = bench_streams(32);
    let rt_32s = 32_000_000.0 / us_32s.max(1e-6);

    println!(
        "[Metal M4 Max] audio_spectral_denoise_vad parity (4 modes, n_fft=512 & 400): denoised max_abs_err={:.3e}, vad max_abs_err={:.3e}",
        worst_denoise_err, worst_vad_err
    );
    println!(
        "[Metal M4 Max] audio_spectral_denoise_vad fan-noise SNR (1s 16kHz): input={:.2} dB -> MMSE-LSA={:.2} dB (+{:.2} dB), OM-LSA={:.2} dB (+{:.2} dB), Wiener={:.2} dB (+{:.2} dB) | VAD acc: fan-only={:.1}%, speech={:.1}%",
        input_snr_db,
        mmse_out_snr_db,
        mmse_gain_db,
        omlsa_out_snr_db,
        omlsa_gain_db,
        wiener_out_snr_db,
        wiener_gain_db,
        fan_only_vad_acc * 100.0,
        speech_vad_acc * 100.0
    );
    println!(
        "[Metal M4 Max] audio_spectral_denoise_vad bench (n_fft=512, MMSE-LSA + 4-band VAD, shmem={} B): 1s (100 frames)={:.1} us ({:.0}x RT), 32-stream (3,200 frames / 32s audio)={:.1} us ({:.0}x RT)",
        audio_spectral_denoise_vad_blk_shared_bytes(512, nt),
        us_1s,
        rt_1s,
        us_32s,
        rt_32s
    );
}
