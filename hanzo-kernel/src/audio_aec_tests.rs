//! 18-target validation, offline CUDA/HIP/MSL/WGSL lowering, CPU parity, 12 ms RIR ERLE proof
//! (`>= +30 dB`), double-talk speech retention (`>= 95%`), and live Metal M4 Max 1-stream &
//! 64-stream batched GPU microbenchmarks for [`crate::audio_aec`].

use super::*;
#[cfg(feature = "metal")]
use crate::target::TargetProfile;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision_lower::all_target_profiles;
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

/// Build a realistic 12 ms (`192`-sample @ `16 kHz`) room impulse response embedded in `n_taps`
/// (`256` = `16 ms`): direct path at `2.5 ms` (`40` samples) + decaying early wall/desk
/// reflections through `12.0 ms`, scaled to realistic `ERL = 8.0 dB` (`||h||_2^2 = 0.1585`).
fn simulated_room_ir_12ms(n_taps: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; n_taps];
    let direct = 40usize; // 2.5 ms
    let tail_end = 192usize.min(n_taps); // 12.0 ms @ 16 kHz
    let mut rng = 0xD15C_A011_1234_5678u64;
    h[direct] = 1.0;
    for (k, slot) in h.iter_mut().enumerate().take(tail_end).skip(direct + 1) {
        let dt = (k - direct) as f32;
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u = (rng % 4096) as f32 / 2048.0 - 1.0;
        // Sparse strong early reflections + dense diffuse exponential decay.
        let early = if k == 64 {
            -0.48
        } else if k == 96 {
            0.32
        } else if k == 138 {
            -0.22
        } else if k == 176 {
            0.14
        } else {
            0.0
        };
        *slot = early + 0.16 * u * (-dt / 44.0).exp();
    }
    // Normalize to realistic room Echo Return Loss (ERL = 8.0 dB -> ||h||_2^2 = 10^(-0.8)).
    let target_en = 10.0f32.powf(-0.8);
    let cur_en: f32 = h.iter().map(|&v| v * v).sum();
    let gain = (target_en / cur_en.max(1e-12)).sqrt();
    for v in &mut h {
        *v *= gain;
    }
    h
}

/// Synthesize a full-duplex `2.0 s` (`32,000` samples @ `16 kHz`, `200` 10 ms hops) scenario:
/// - `0.00–1.00 s` (hops `0..100`): Far-end single-talk only (echo adaptation & convergence).
/// - `1.00–1.60 s` (hops `100..160`): Double-talk (far-end echo + simultaneous near-end speech).
/// - `1.60–2.00 s` (hops `160..200`): Far-end single-talk again (verifies weights stayed locked).
///
/// Returns `(far_end, near_speech_clean, echo_only, mic_capture)`.
fn synthesize_full_duplex_scenario(
    n_samples: usize,
    sample_rate: usize,
    rir: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let sr = sample_rate as f32;
    let two_pi = 2.0 * std::f32::consts::PI;
    let mut s = 0xCAFE_BABE_1600_2560u64;
    let mut lp = 0.0f32;

    // Far-end loudspeaker: spectrally rich speech-like excitation (modulated harmonics + colored
    // fricative/breath band so all 256 taps receive strong persistent excitation).
    let mut far = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let t = (i as f32) / sr;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let white = (s % 8192) as f32 / 4096.0 - 1.0;
        lp = 0.35 * lp + 0.65 * white;
        let env = 0.72 + 0.28 * (two_pi * 3.1 * t).sin();
        let voiced = 0.20 * (two_pi * 190.0 * t).sin()
            + 0.16 * (two_pi * 570.0 * t + 0.3).sin()
            + 0.12 * (two_pi * 1140.0 * t + 1.1).sin();
        far.push(env * (0.45 * lp + voiced));
    }

    // Room echo = causal linear convolution far * rir.
    let mut echo = vec![0.0f32; n_samples];
    for n in 0..n_samples {
        let mut acc = 0.0f32;
        let max_k = rir.len().min(n + 1);
        for k in 0..max_k {
            acc += rir[k] * far[n - k];
        }
        echo[n] = acc;
    }

    // Near-end speaker talking during double-talk window [1.00 s, 1.60 s).
    let mut near_speech = vec![0.0f32; n_samples];
    for (i, slot) in near_speech.iter_mut().enumerate() {
        let t = (i as f32) / sr;
        if (1.00..1.60).contains(&t) {
            let local = (t - 1.00) / 0.60;
            let fade = (local * 20.0).min(1.0).min(((1.0 - local) * 20.0).min(1.0));
            let env = fade * (0.75 + 0.25 * (two_pi * 4.2 * t).sin());
            *slot = env
                * (0.36 * (two_pi * 235.0 * t).sin()
                    + 0.30 * (two_pi * 470.0 * t + 0.4).sin()
                    + 0.24 * (two_pi * 940.0 * t + 0.9).sin()
                    + 0.18 * (two_pi * 1645.0 * t + 1.5).sin()
                    + 0.11 * (two_pi * 2585.0 * t + 2.1).sin());
        }
    }

    let mic: Vec<f32> = echo
        .iter()
        .zip(&near_speech)
        .map(|(&e, &sp)| e + sp)
        .collect();
    (far, near_speech, echo, mic)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn all_18_target_profiles_plan_and_validate_audio_aec() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for p in &profiles {
        let plan = plan_audio_aec_for_profile(
            p,
            AUDIO_AEC_DEFAULT_MAX_TAPS,
            AUDIO_AEC_DEFAULT_MAX_HOP,
        )
        .unwrap_or_else(|e| {
            panic!(
                "audio_aec plan failed for {:?} ({:?}): {e}",
                p.api, p.device_class
            )
        });
        assert!(
            plan.aec_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
            "audio_aec shared memory {} B must stay strictly < 16 KiB WebGPU ceiling",
            plan.aec_spec.shared_bytes
        );
        assert!(plan.aec_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
        if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
            assert!(plan.aec_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_audio_aec() {
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        let cuda = lower_audio_aec_cuda::<f32>(
            &arch,
            AUDIO_AEC_DEFAULT_MAX_TAPS,
            AUDIO_AEC_DEFAULT_MAX_HOP,
            32,
        )
        .expect("cuda audio_aec");
        assert!(cuda.contains("#include <cuda_runtime.h>"));
        assert!(cuda.contains("audio_aec_nlms_blk_f_f32"));
    }
    for (arch, nt) in [
        (AMDArchitecture::GFX11, 32usize),
        (AMDArchitecture::GFX12, 32usize),
        (AMDArchitecture::GFX94, 64usize),
    ] {
        let hip = lower_audio_aec_hip::<f32>(
            &arch,
            AUDIO_AEC_DEFAULT_MAX_TAPS,
            AUDIO_AEC_DEFAULT_MAX_HOP,
            nt,
        )
        .expect("hip audio_aec");
        assert!(hip.contains("#include <hip/hip_runtime.h>"));
        assert!(hip.contains("audio_aec_nlms_blk_f_f32"));
        assert!(hip.contains("__shfl_xor("));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_audio_aec() {
    let msl = lower_audio_aec_metal::<f32>(
        AUDIO_AEC_DEFAULT_MAX_TAPS,
        AUDIO_AEC_DEFAULT_MAX_HOP,
        32,
    )
    .expect("metal msl audio_aec");
    assert!(msl.contains("[[kernel]]"));
    assert!(msl.contains("audio_aec_nlms_blk_f_f32"));
    assert!(msl.contains("simd_sum("));
    assert!(msl.contains("simd_max("));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_audio_aec() {
    let wgsl = lower_audio_aec_wgsl::<f32>(
        AUDIO_AEC_DEFAULT_MAX_TAPS,
        AUDIO_AEC_DEFAULT_MAX_HOP,
        64,
    )
    .expect("wgsl audio_aec");
    assert!(wgsl.contains("@compute"));
    assert!(wgsl.contains("audio_aec_nlms_blk_f_f32"));
}

#[cfg(feature = "cpu")]
#[test]
fn audio_aec_cpu_parity_all_dtd_modes_erle_and_double_talk() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    let rir = simulated_room_ir_12ms(256);
    let (far, near_speech, echo, mic) = synthesize_full_duplex_scenario(32_000, 16_000, &rir);

    // 1. Exact CPU DSL vs CPU reference oracle parity across all 4 DTD modes (2-stream batch).
    for mode in [
        AudioAecDtdMode::Off,
        AudioAecDtdMode::Geigel,
        AudioAecDtdMode::EnergyRatio,
        AudioAecDtdMode::HybridGeigelEnergy,
    ] {
        let mut cfg = AudioAecConfig::voice_16k_256tap();
        cfg.dtd_mode = mode;
        let hop = cfg.hop_length;
        let stride = cfg.n_taps - 1 + hop;
        // Stream 0: single-talk slice; Stream 1: double-talk slice.
        let mut b_far = Vec::with_capacity(2 * stride);
        let mut b_mic = Vec::with_capacity(2 * hop);
        let s0_off = 4000usize;
        let s1_off = 18000usize;
        b_far.extend_from_slice(&far[s0_off - (cfg.n_taps - 1)..s0_off + hop]);
        b_far.extend_from_slice(&far[s1_off - (cfg.n_taps - 1)..s1_off + hop]);
        b_mic.extend_from_slice(&mic[s0_off..s0_off + hop]);
        b_mic.extend_from_slice(&mic[s1_off..s1_off + hop]);

        let mut w_got = vec![0.0f32; 2 * cfg.n_taps];
        let mut w_ref = vec![0.0f32; 2 * cfg.n_taps];
        let (e_got, st_got) = try_audio_aec_nlms_run::<CpuRuntime>(
            &c,
            &b_far,
            &b_mic,
            &mut w_got,
            2,
            hop,
            stride,
            cfg.n_taps - 1,
            hop,
            0,
            &cfg,
        )
        .expect("audio_aec cpu");
        let (e_ref, st_ref) = audio_aec_nlms_ref(
            &b_far,
            &b_mic,
            &mut w_ref,
            2,
            hop,
            stride,
            cfg.n_taps - 1,
            hop,
            0,
            &cfg,
        );
        assert!(
            max_abs_diff(&e_got, &e_ref) < 1e-5,
            "cpu {mode:?} err parity failed"
        );
        assert!(
            max_abs_diff(&w_got, &w_ref) < 1e-5,
            "cpu {mode:?} weights parity failed"
        );
        assert!(
            max_abs_diff(&st_got, &st_ref) < 1e-4,
            "cpu {mode:?} stats parity failed"
        );
    }

    // 2. Full 2.0 s hop-by-hop 12 ms RIR ERLE + Double-Talk retention verification on CPU oracle.
    let cfg = AudioAecConfig::voice_16k_256tap();
    let mut w = vec![0.0f32; cfg.n_taps];
    let mut out_all = vec![0.0f32; mic.len()];
    let mut dt_freeze_avg = 0.0f32;
    let hop = cfg.hop_length;
    for h in 0..(mic.len() / hop) {
        let off = h * hop;
        let (e_hop, st) = audio_aec_nlms_ref(
            &far,
            &mic,
            &mut w,
            1,
            hop,
            far.len(),
            off,
            mic.len(),
            off,
            &cfg,
        );
        out_all[off..off + hop].copy_from_slice(&e_hop[off..off + hop]);
        if (105..155).contains(&h) {
            dt_freeze_avg += AudioAecStats::from_slice(&st).dtd_freeze_ratio / 50.0;
        }
    }
    let erle_conv = compute_erle_db(&echo[12_800..16_000], &out_all[12_800..16_000]);
    let (ret_en, ret_cos) =
        compute_speech_retention(&near_speech[16_800..24_800], &out_all[16_800..24_800]);
    let erle_post_dt = compute_erle_db(&echo[26_400..32_000], &out_all[26_400..32_000]);
    let w_err_l2: f32 = w
        .iter()
        .zip(&rir)
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    let rir_l2: f32 = rir.iter().map(|&b| b * b).sum::<f32>().sqrt();
    assert!(
        erle_conv >= 30.0,
        "expected >= +30 dB ERLE on 12 ms RIR, got {erle_conv:.2} dB"
    );
    assert!(
        ret_en >= 0.95 && ret_cos >= 0.98,
        "expected >= 95% double-talk speech retention, got energy={:.2}%, cos={:.4} (erle_conv={:.2} dB, erle_post_dt={:.2} dB, dt_freeze={:.3}, w_err/rir={:.3})",
        ret_en * 100.0,
        ret_cos,
        erle_conv,
        erle_post_dt,
        dt_freeze_avg,
        w_err_l2 / rir_l2.max(1e-12)
    );
    assert!(
        erle_post_dt >= 30.0 && dt_freeze_avg >= 0.80,
        "expected weights preserved post-double-talk (erle={erle_post_dt:.2} dB, freeze={dt_freeze_avg:.2})"
    );

    // 3. Ablation: turning DTD Off during identical double-talk degrades retention vs Hybrid DTD.
    let mut cfg_no_dtd = cfg;
    cfg_no_dtd.dtd_mode = AudioAecDtdMode::Off;
    let mut w_nodtd = vec![0.0f32; cfg.n_taps];
    let mut out_nodtd = vec![0.0f32; mic.len()];
    for h in 0..(mic.len() / hop) {
        let off = h * hop;
        let (e_hop, _) = audio_aec_nlms_ref(
            &far,
            &mic,
            &mut w_nodtd,
            1,
            hop,
            far.len(),
            off,
            mic.len(),
            off,
            &cfg_no_dtd,
        );
        out_nodtd[off..off + hop].copy_from_slice(&e_hop[off..off + hop]);
    }
    let (ret_nodtd, _) =
        compute_speech_retention(&near_speech[16_800..24_800], &out_nodtd[16_800..24_800]);
    assert!(
        ret_en > ret_nodtd + 0.10,
        "Hybrid DTD ({:.2}%) must beat DTD-Off ({:.2}%) by > 10 pp during double-talk",
        ret_en * 100.0,
        ret_nodtd * 100.0
    );
}

#[cfg(feature = "metal")]
#[test]
fn audio_aec_metal_parity_erle_double_talk_and_bench_1stream_and_64stream() {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let nt = recommended_audio_aec_nt(&profile);
    audio_aec_nlms_blk_validate(
        &profile,
        nt,
        AUDIO_AEC_DEFAULT_MAX_TAPS,
        AUDIO_AEC_DEFAULT_MAX_HOP,
    )
    .expect("validate aec blk");

    let rir = simulated_room_ir_12ms(256);
    let (far, near_speech, echo, mic) = synthesize_full_duplex_scenario(32_000, 16_000, &rir);
    let cfg = AudioAecConfig::voice_16k_256tap();
    let hop = cfg.hop_length;
    let n_hops = mic.len() / hop;

    // 1. Live Metal GPU-resident 200-hop (2.0 s) streaming AEC run vs CPU f32 oracle!
    //    Audio buffers and weights[1, 256] stay 100% GPU-resident across all 200 10 ms hops!
    let fh = client.create_from_slice(f32::as_bytes(&far));
    let nh = client.create_from_slice(f32::as_bytes(&mic));
    let wh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; cfg.n_taps]));
    let eh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; mic.len()]));
    let sh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; AUDIO_AEC_STATS_STRIDE]));
    let ph = client.create_from_slice(f32::as_bytes(&pack_aec_params(&cfg)));

    let mut w_ref = vec![0.0f32; cfg.n_taps];
    let mut ref_all = vec![0.0f32; mic.len()];
    for h in 0..n_hops {
        let off = h * hop;
        let meta = pack_aec_meta(1, hop, cfg.n_taps, far.len(), off, mic.len(), off, &cfg);
        let mh = client.create_from_slice(u32::as_bytes(&meta));
        try_audio_aec_nlms_handles::<WgpuRuntime>(
            &client,
            &fh,
            far.len(),
            &nh,
            mic.len(),
            &wh,
            cfg.n_taps,
            &eh,
            mic.len(),
            &sh,
            &ph,
            &mh,
            1,
        )
        .expect("metal aec hop");

        let (e_ref, _) =
            audio_aec_nlms_ref(&far, &mic, &mut w_ref, 1, hop, far.len(), off, mic.len(), off, &cfg);
        ref_all[off..off + hop].copy_from_slice(&e_ref[off..off + hop]);
    }
    let gpu_all = f32::from_bytes(&client.read_one_unchecked(eh)).to_vec();
    let gpu_w = f32::from_bytes(&client.read_one_unchecked(wh)).to_vec();
    let gpu_last_stats = AudioAecStats::from_slice(f32::from_bytes(&client.read_one_unchecked(sh)));

    let err_parity = max_abs_diff(&gpu_all, &ref_all);
    let w_parity = max_abs_diff(&gpu_w, &w_ref);
    assert!(
        err_parity < 1e-4,
        "Metal AEC output parity exceeded 1e-4: {err_parity:.3e}"
    );
    assert!(
        w_parity < 1e-4,
        "Metal AEC weight parity exceeded 1e-4: {w_parity:.3e}"
    );

    // 2. Acoustic proof on live Metal GPU outputs:
    //    - ERLE on steady-state single-talk [0.80s, 1.00s) >= +30 dB
    //    - Double-talk speech retention on [1.05s, 1.55s) >= 95%
    //    - Post-double-talk ERLE on [1.65s, 2.00s) >= +30 dB (proves DTD freeze prevented divergence)
    let erle_conv_db = compute_erle_db(&echo[12_800..16_000], &gpu_all[12_800..16_000]);
    let (dt_energy_ret, dt_cosine) =
        compute_speech_retention(&near_speech[16_800..24_800], &gpu_all[16_800..24_800]);
    let erle_post_dt_db = compute_erle_db(&echo[26_400..32_000], &gpu_all[26_400..32_000]);
    assert!(
        erle_conv_db >= 30.0,
        "Metal 12 ms RIR ERLE < 30 dB: {erle_conv_db:.2} dB"
    );
    assert!(
        dt_energy_ret >= 0.95 && dt_cosine >= 0.98,
        "Metal double-talk speech retention < 95%: energy={:.2}%, cos={:.4}",
        dt_energy_ret * 100.0,
        dt_cosine
    );
    assert!(
        erle_post_dt_db >= 30.0,
        "Metal post-double-talk ERLE < 30 dB: {erle_post_dt_db:.2} dB"
    );

    // 3. Multi-stream batched parity check (8 concurrent streams with distinct phases & scales).
    let n_check = 8usize;
    let stride = cfg.n_taps - 1 + hop;
    let mut b_far = Vec::with_capacity(n_check * stride);
    let mut b_mic = Vec::with_capacity(n_check * hop);
    for st in 0..n_check {
        let base = 2000 + st * 2200;
        let sc = 0.8 + 0.08 * (st as f32);
        b_far.extend(far[base - (cfg.n_taps - 1)..base + hop].iter().map(|&v| v * sc));
        b_mic.extend(mic[base..base + hop].iter().map(|&v| v * sc));
    }
    let mut bw_got = vec![0.0f32; n_check * cfg.n_taps];
    let mut bw_ref = vec![0.0f32; n_check * cfg.n_taps];
    let (be_got, bs_got) = try_audio_aec_nlms_run::<WgpuRuntime>(
        &client,
        &b_far,
        &b_mic,
        &mut bw_got,
        n_check,
        hop,
        stride,
        cfg.n_taps - 1,
        hop,
        0,
        &cfg,
    )
    .expect("metal aec 8-stream");
    let (be_ref, bs_ref) = audio_aec_nlms_ref(
        &b_far,
        &b_mic,
        &mut bw_ref,
        n_check,
        hop,
        stride,
        cfg.n_taps - 1,
        hop,
        0,
        &cfg,
    );
    let batch_err = max_abs_diff(&be_got, &be_ref)
        .max(max_abs_diff(&bw_got, &bw_ref))
        .max(max_abs_diff(&bs_got, &bs_ref));
    assert!(
        batch_err < 1e-4,
        "Metal 8-stream batched parity exceeded 1e-4: {batch_err:.3e}"
    );

    // 4. Live M4 Max GPU microbenchmarks: 1-stream & 64-stream batched 10 ms hop (160 samples, 256 taps).
    let bench_streams = |n_streams: usize| -> f64 {
        let mut s_far = Vec::with_capacity(n_streams * stride);
        let mut s_mic = Vec::with_capacity(n_streams * hop);
        for st in 0..n_streams {
            let base = 4000 + (st % 32) * 320;
            s_far.extend_from_slice(&far[base - (cfg.n_taps - 1)..base + hop]);
            s_mic.extend_from_slice(&mic[base..base + hop]);
        }
        let s_w = vec![0.0f32; n_streams * cfg.n_taps];
        let s_e = vec![0.0f32; n_streams * hop];
        let s_st = vec![0.0f32; n_streams * AUDIO_AEC_STATS_STRIDE];
        let meta = pack_aec_meta(n_streams, hop, cfg.n_taps, stride, cfg.n_taps - 1, hop, 0, &cfg);

        let bfh = client.create_from_slice(f32::as_bytes(&s_far));
        let bnh = client.create_from_slice(f32::as_bytes(&s_mic));
        let bwh = client.create_from_slice(f32::as_bytes(&s_w));
        let beh = client.create_from_slice(f32::as_bytes(&s_e));
        let bsh = client.create_from_slice(f32::as_bytes(&s_st));
        let bph = client.create_from_slice(f32::as_bytes(&pack_aec_params(&cfg)));
        let bmh = client.create_from_slice(u32::as_bytes(&meta));

        let launch = || unsafe {
            audio_aec_nlms_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client,
                Grid::Static(n_streams as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(bfh.clone(), s_far.len()),
                ArrayArg::from_raw_parts(bnh.clone(), s_mic.len()),
                ArrayArg::from_raw_parts(bwh.clone(), s_w.len()),
                ArrayArg::from_raw_parts(beh.clone(), s_e.len()),
                ArrayArg::from_raw_parts(bsh.clone(), s_st.len()),
                ArrayArg::from_raw_parts(bph.clone(), 6),
                ArrayArg::from_raw_parts(bmh.clone(), 9),
                AUDIO_AEC_DEFAULT_MAX_TAPS,
                AUDIO_AEC_DEFAULT_MAX_HOP,
                nt,
                profile.target,
            );
        };
        for _ in 0..20 {
            launch();
        }
        cubecl::future::block_on(client.sync()).expect("sync warmup");
        let iters = 100usize;
        let mut samples = [0.0f64; 3];
        for sample in &mut samples {
            let t0 = Instant::now();
            for _ in 0..iters {
                launch();
            }
            cubecl::future::block_on(client.sync()).expect("sync bench");
            *sample = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[1]
    };

    let us_1 = bench_streams(1);
    let rt_1 = 10_000.0 / us_1.max(1e-6); // 10 ms hop = 10,000 us audio
    let us_64 = bench_streams(64);
    let rt_64 = 640_000.0 / us_64.max(1e-6); // 64 streams x 10 ms = 640,000 us audio

    println!(
        "[Metal M4 Max] audio_aec_nlms parity (200 hops GPU-resident + 8-stream batch): out_err max_abs_err={:.3e}, weights max_abs_err={:.3e}, batch_max_err={:.3e}",
        err_parity, w_parity, batch_err
    );
    println!(
        "[Metal M4 Max] audio_aec_nlms acoustics (12 ms RIR, 256 taps, Hybrid DTD): steady ERLE=+{:.2} dB, post-DT ERLE=+{:.2} dB, double-talk retention={:.2}% (cos={:.4}), last_hop_erle=+{:.2} dB",
        erle_conv_db,
        erle_post_dt_db,
        dt_energy_ret * 100.0,
        dt_cosine,
        gpu_last_stats.erle_db
    );
    println!(
        "[Metal M4 Max] audio_aec_nlms bench (10 ms hop=160, L=256, nt={}, shmem={} B): 1-stream={:.1} us ({:.0}x RT), 64-stream (640 ms audio)={:.1} us ({:.0}x RT)",
        nt,
        audio_aec_nlms_blk_shared_bytes(AUDIO_AEC_DEFAULT_MAX_TAPS, AUDIO_AEC_DEFAULT_MAX_HOP, nt),
        us_1,
        rt_1,
        us_64,
        rt_64
    );
}
