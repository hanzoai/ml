//! End-to-end zero-host-sync chained GPU pipeline verification & live M4 Max Metal benchmarks.
//!
//! - **Benchmark A (5-Stage `DeltaViT` Vision Stream Chain)**:
//!   `vision_tile_diff_mask_blk` -> `vision_dirty_mask_compact_blk` ->
//!   `vision_delta_mrope_qk_blk` -> `vision_delta_sdpa_tile4_blk` ->
//!   `vision_delta_gather_merge_blk`
//!   Zero CPU pixel/token roundtrips between stages; compares Full-Frame ViT (`100%`) against
//!   Sparse `DeltaViT` (`5%` and `10%` dirty) across `640x360` (400 tiles / 1,600 patches),
//!   `1080p` (2,040 tiles / 8,160 patches), and `4x720p` (3,680 tiles / 14,720 patches).
//! - **Benchmark B (3-Stage Full-Duplex Voice DSP Chain)**:
//!   `audio_aec_nlms_blk` -> `audio_spectral_denoise_vad_blk` -> `audio_stft_mel_db_blk`
//!   Zero CPU roundtrips between stages; measures `1`, `32`, and `64` concurrent `16 kHz` streams
//!   from raw far-end + mic PCM straight to echo-cancelled, denoised, VAD-gated 128-mel outputs.

use crate::audio::{audio_stft_mel_db_ref, try_audio_stft_mel_db_handles, AudioMelConfig};
use crate::audio_aec::{
    audio_aec_nlms_ref, pack_aec_meta, pack_aec_params, try_audio_aec_nlms_handles,
    AudioAecConfig, AUDIO_AEC_STATS_STRIDE,
};
use crate::audio_denoise::{
    audio_spectral_denoise_vad_ref, estimate_noise_psd_from_frames, pack_denoise_params,
    try_audio_spectral_denoise_vad_handles, AudioDenoiseConfig, AUDIO_VAD_STRIDE,
};
use crate::prelude::*;
use crate::vision::{
    vision_mrope_qk_ref, vision_patch_merge_norm_ref, vision_varlen_sdpa_ref, VisionGridThw,
    VisionMRoPEConfig,
};
use crate::vision_delta::{try_vision_delta_gather_merge_handles, VisionDeltaNormMode};
use crate::vision_delta_mrope::{
    try_vision_delta_mrope_qk_handles, VisionDeltaMRoPEFreqBank, VisionDeltaMRoPEIoMode,
};
use crate::vision_delta_sdpa::{
    try_vision_delta_sdpa_handles, VisionDeltaSdpaConfig, VisionDeltaSdpaIoMode,
};
use crate::vision_tile_diff::{
    try_vision_dirty_mask_compact_handles, try_vision_tile_diff_mask_handles,
    vision_tile_diff_mask_ref,
};

fn seeded_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn select_dirty_tiles(n_tiles: usize, pct: usize) -> Vec<u32> {
    let count = (n_tiles * pct / 100).max(1);
    let step = (n_tiles / count).max(1);
    (0..count).map(|i| ((i * step) % n_tiles) as u32).collect()
}

fn mutate_merged_tiles(base: &[f32], dirty: &[u32], stride: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut out = base.to_vec();
    let delta = seeded_f32(dirty.len() * stride, seed);
    for (slot, &tile) in dirty.iter().enumerate() {
        let (dst, src) = ((tile as usize) * stride, slot * stride);
        for c in 0..stride {
            let d = delta[src + c];
            out[dst + c] = base[dst + c] + (if d >= 0.0 { d + 0.35 } else { d - 0.35 }) * amp;
        }
    }
    out
}

fn gather_tiles_f32(buf: &[f32], dirty: &[u32], stride: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(dirty.len() * stride);
    for &tile in dirty {
        let st = (tile as usize) * stride;
        out.extend_from_slice(&buf[st..st + stride]);
    }
    out
}

#[cfg(feature = "metal")]
#[inline]
unsafe fn arg<R: Runtime>(h: &cubecl::server::Handle, len: usize) -> ArrayArg<R> {
    ArrayArg::from_raw_parts(h.clone(), len)
}

struct DeltaVitParity {
    l1_err: f32,
    mask_err: usize,
    q_rot_err: f32,
    k_rot_err: f32,
    sdpa_dirty_err: f32,
    merge_dirty_err: f32,
    clean_drift: f32,
}

fn verify_deltavit_5stage<R: Runtime>(
    client: &ComputeClient<R>,
    grid: VisionGridThw,
    nh: usize,
    nkv: usize,
    d: usize,
) -> DeltaVitParity {
    let (m, unit, d_in) = (2usize, 4usize, nh * d);
    let (n_tiles, n_patches, d_out) = (grid.merged_tokens(m), grid.tokens(), 4 * d_in);
    let dirty = select_dirty_tiles(n_tiles, 10);
    let n_dirty = dirty.len();

    let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], m, 10_000.0);
    let tables = rope_cfg.build_tables(&[grid]);
    let bank = VisionDeltaMRoPEFreqBank::from_config(&rope_cfg);
    let scale = 1.0f32 / (d as f32).sqrt();

    let prev = seeded_f32(n_patches * d_in, 0x1010_0001);
    let q_f0 = seeded_f32(n_patches * nh * d, 0x2020_0002);
    let k_f0 = seeded_f32(n_patches * nkv * d, 0x3030_0003);
    let v_f0 = seeded_f32(n_patches * nkv * d, 0x4040_0004);
    let gamma = seeded_f32(d_in, 0x5050_0005);
    let zero_beta = vec![0.0f32; d_in];

    let (qr0, kr0) =
        vision_mrope_qk_ref(&q_f0, &k_f0, &tables.cos, &tables.sin, n_patches, nh, nkv, d, false);
    let attn0 =
        vision_varlen_sdpa_ref(&qr0, &kr0, &v_f0, &tables.cu_seqlens, n_patches, nh, nkv, d, scale, false);
    let mrg0 = vision_patch_merge_norm_ref(&attn0, &gamma, &zero_beta, grid, d_in, m, false, false, 1e-6);

    let curr = mutate_merged_tiles(&prev, &dirty, unit * d_in, 0.5, 0x6060_0006);
    let q_f1 = mutate_merged_tiles(&q_f0, &dirty, unit * nh * d, 0.4, 0x7070_0007);
    let k_f1 = mutate_merged_tiles(&k_f0, &dirty, unit * nkv * d, 0.4, 0x8080_0008);
    let v_f1 = mutate_merged_tiles(&v_f0, &dirty, unit * nkv * d, 0.4, 0x9090_0009);

    let prev_h = client.create_from_slice(f32::as_bytes(&prev));
    let curr_h = client.create_from_slice(f32::as_bytes(&curr));
    let l1_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles]));
    let mask_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
    let idx_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
    let cnt_h = client.create_from_slice(u32::as_bytes(&[0u32]));
    let diff_p_h = client.create_from_slice(f32::as_bytes(&[0.05f32]));
    let diff_m = [n_tiles as u32, grid.h as u32, grid.w as u32, d_in as u32, 2u32, 0u32];
    let diff_mh = client.create_from_slice(u32::as_bytes(&diff_m));

    let q_raw_h = client.create_from_slice(f32::as_bytes(&q_f1));
    let k_raw_h = client.create_from_slice(f32::as_bytes(&k_f1));
    let v_h = client.create_from_slice(f32::as_bytes(&v_f1));
    let qr_h = client.create_from_slice(f32::as_bytes(&qr0));
    let kr_h = client.create_from_slice(f32::as_bytes(&kr0));
    let attn_h = client.create_from_slice(f32::as_bytes(&attn0));
    let mrg_h = client.create_from_slice(f32::as_bytes(&mrg0));
    let g_h = client.create_from_slice(f32::as_bytes(&gamma));
    let if_h = client.create_from_slice(f32::as_bytes(&bank.inv_freq));
    let sc_h = client.create_from_slice(f32::as_bytes(&[scale]));
    let eps_h = client.create_from_slice(f32::as_bytes(&[1e-6f32]));

    let mr_m = bank.pack_meta(n_dirty, grid, nh, nkv, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
    let mr_mh = client.create_from_slice(u32::as_bytes(&mr_m));
    let mut sdpa_cfg =
        VisionDeltaSdpaConfig::vit_bidirectional(nh, nkv, d, VisionDeltaSdpaIoMode::ScatterFull);
    sdpa_cfg.tile_unit = unit;
    let sd_m = sdpa_cfg.pack_meta(n_dirty, n_patches, &tables.cu_seqlens);
    let sd_mh = client.create_from_slice(u32::as_bytes(&sd_m));
    let mg_m = [
        n_dirty as u32, grid.h as u32, grid.w as u32, d_in as u32, 2u32, 0u32, 0u32,
        VisionDeltaNormMode::LayerNormZeroBias as u32,
    ];
    let mg_mh = client.create_from_slice(u32::as_bytes(&mg_m));

    // All 5 stages back-to-back with ZERO host sync or pixel/token copy between stages
    try_vision_tile_diff_mask_handles::<R>(
        client, &prev_h, &curr_h, curr.len(), &l1_h, &mask_h, n_tiles, &diff_p_h, &diff_mh,
    ).expect("s1 diff");
    try_vision_dirty_mask_compact_handles::<R>(client, &mask_h, &idx_h, &cnt_h, &diff_mh, n_tiles)
        .expect("s2 compact");
    try_vision_delta_mrope_qk_handles::<R>(
        client, &q_raw_h, q_f1.len(), &k_raw_h, k_f1.len(), &idx_h, n_dirty, &if_h,
        bank.inv_freq.len(), &qr_h, &kr_h, &mr_mh, mr_m.len(), m, nh, nkv,
    ).expect("s3 mrope");
    try_vision_delta_sdpa_handles::<R>(
        client, &qr_h, q_f1.len(), &kr_h, &v_h, k_f1.len(), &idx_h, n_dirty, &attn_h,
        attn0.len(), &sc_h, &sd_mh, sd_m.len(), nh, unit, true,
    ).expect("s4 sdpa");
    try_vision_delta_gather_merge_handles::<R>(
        client, &attn_h, attn0.len(), &g_h, gamma.len(), &idx_h, n_dirty, &mrg_h, mrg0.len(),
        &eps_h, &mg_mh,
    ).expect("s5 merge");

    let got_l1 = f32::from_bytes(&client.read_one_unchecked(l1_h)).to_vec();
    let got_mask = u32::from_bytes(&client.read_one_unchecked(mask_h)).to_vec();
    assert_eq!(u32::from_bytes(&client.read_one_unchecked(cnt_h))[0] as usize, n_dirty);
    let got_qr = f32::from_bytes(&client.read_one_unchecked(qr_h)).to_vec();
    let got_kr = f32::from_bytes(&client.read_one_unchecked(kr_h)).to_vec();
    let got_attn = f32::from_bytes(&client.read_one_unchecked(attn_h)).to_vec();
    let got_mrg = f32::from_bytes(&client.read_one_unchecked(mrg_h)).to_vec();

    let (ref_l1, ref_mask) = vision_tile_diff_mask_ref(&prev, &curr, grid, d_in, m, false, 0.05);
    let (ref_qr, ref_kr) =
        vision_mrope_qk_ref(&q_f1, &k_f1, &tables.cos, &tables.sin, n_patches, nh, nkv, d, false);
    let ref_attn = vision_varlen_sdpa_ref(
        &ref_qr, &ref_kr, &v_f1, &tables.cu_seqlens, n_patches, nh, nkv, d, scale, false,
    );
    let ref_mrg =
        vision_patch_merge_norm_ref(&ref_attn, &gamma, &zero_beta, grid, d_in, m, false, false, 1e-6);

    let mut clean_drift = 0.0f32;
    for t in 0..n_tiles {
        if ref_mask[t] == 0 {
            let st = t * d_out;
            clean_drift = clean_drift.max(max_abs_diff(&got_mrg[st..st + d_out], &mrg0[st..st + d_out]));
        }
    }
    DeltaVitParity {
        l1_err: max_abs_diff(&got_l1, &ref_l1),
        mask_err: got_mask.iter().zip(&ref_mask).filter(|(a, b)| a != b).count(),
        q_rot_err: max_abs_diff(&got_qr, &ref_qr),
        k_rot_err: max_abs_diff(&got_kr, &ref_kr),
        sdpa_dirty_err: max_abs_diff(
            &gather_tiles_f32(&got_attn, &dirty, unit * d_in),
            &gather_tiles_f32(&ref_attn, &dirty, unit * d_in),
        ),
        merge_dirty_err: max_abs_diff(
            &gather_tiles_f32(&got_mrg, &dirty, d_out),
            &gather_tiles_f32(&ref_mrg, &dirty, d_out),
        ),
        clean_drift,
    }
}

struct VoiceParity {
    aec_err: f32,
    denoise_err: f32,
    vad_err: f32,
    mel_err: f32,
}

fn verify_duplex_voice_3stage<R: Runtime>(client: &ComputeClient<R>, n_streams: usize) -> VoiceParity {
    let aec_cfg = AudioAecConfig::voice_16k_256tap();
    let den_cfg = AudioDenoiseConfig::voice_16k_mmse_lsa();
    let mut mel_cfg = AudioMelConfig::cohere_transcribe_2_nano();
    mel_cfg.hop_length = den_cfg.n_fft;
    mel_cfg.center_pad = false;

    let (n_fft, hop, hist) = (den_cfg.n_fft, aec_cfg.hop_length, aec_cfg.n_taps - 1);
    let (far_stride, io_stride, io_offset) = (hist + hop, n_fft, n_fft - hop);
    let far = seeded_f32(n_streams * far_stride, 0xAC01_0001);
    let mic = seeded_f32(n_streams * io_stride, 0xAC02_0002);
    let w0: Vec<f32> = seeded_f32(n_streams * aec_cfg.n_taps, 0xAC03_0003).into_iter().map(|v| v * 0.05).collect();
    let err0: Vec<f32> = seeded_f32(n_streams * io_stride, 0xAC04_0004).into_iter().map(|v| v * 0.2).collect();

    let den_win = den_cfg.build_hann_window();
    let mel_win = mel_cfg.build_hann_window();
    let mel_fb = mel_cfg.build_mel_filterbank();
    let base_psd = estimate_noise_psd_from_frames(&err0, &den_win, n_fft, n_streams);
    let psd: Vec<f32> = (0..n_streams).flat_map(|_| base_psd.iter().copied()).collect();

    let aec_m = pack_aec_meta(n_streams, hop, aec_cfg.n_taps, far_stride, hist, io_stride, io_offset, &aec_cfg);
    let den_m = [n_streams as u32, n_fft as u32, den_cfg.gain_mode as u32, 1u32];
    let mel_m = [
        (n_streams * n_fft) as u32, n_streams as u32, mel_cfg.n_fft as u32, mel_cfg.hop_length as u32,
        mel_cfg.n_mels as u32, 0u32, mel_cfg.pad_mode as u32, mel_cfg.power, mel_cfg.log_mode as u32,
    ];

    let far_h = client.create_from_slice(f32::as_bytes(&far));
    let mic_h = client.create_from_slice(f32::as_bytes(&mic));
    let w_h = client.create_from_slice(f32::as_bytes(&w0));
    let err_h = client.create_from_slice(f32::as_bytes(&err0));
    let st_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_streams * AUDIO_AEC_STATS_STRIDE]));
    let ap_h = client.create_from_slice(f32::as_bytes(&pack_aec_params(&aec_cfg)));
    let am_h = client.create_from_slice(u32::as_bytes(&aec_m));
    let dw_h = client.create_from_slice(f32::as_bytes(&den_win));
    let psd_h = client.create_from_slice(f32::as_bytes(&psd));
    let den_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_streams * n_fft]));
    let vad_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_streams * AUDIO_VAD_STRIDE]));
    let dp_h = client.create_from_slice(f32::as_bytes(&pack_denoise_params(&den_cfg)));
    let dm_h = client.create_from_slice(u32::as_bytes(&den_m));
    let mw_h = client.create_from_slice(f32::as_bytes(&mel_win));
    let fb_h = client.create_from_slice(f32::as_bytes(&mel_fb));
    let mel_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_streams * mel_cfg.n_mels]));
    let mp_h = client.create_from_slice(f32::as_bytes(&[mel_cfg.log_floor]));
    let mm_h = client.create_from_slice(u32::as_bytes(&mel_m));

    try_audio_aec_nlms_handles::<R>(
        client, &far_h, far.len(), &mic_h, mic.len(), &w_h, w0.len(), &err_h, err0.len(), &st_h,
        &ap_h, &am_h, n_streams,
    ).expect("s1 aec");
    try_audio_spectral_denoise_vad_handles::<R>(
        client, &err_h, err0.len(), &dw_h, n_fft, &psd_h, psd.len(), &den_h, &vad_h, &dp_h, &dm_h,
        n_streams,
    ).expect("s2 denoise");
    try_audio_stft_mel_db_handles::<R>(
        client, &den_h, err0.len(), &mw_h, n_fft, &fb_h, mel_fb.len(), &mel_h,
        n_streams * mel_cfg.n_mels, &mp_h, &mm_h, n_streams,
    ).expect("s3 mel");

    let got_err = f32::from_bytes(&client.read_one_unchecked(err_h)).to_vec();
    let got_den = f32::from_bytes(&client.read_one_unchecked(den_h)).to_vec();
    let got_vad = f32::from_bytes(&client.read_one_unchecked(vad_h)).to_vec();
    let got_mel = f32::from_bytes(&client.read_one_unchecked(mel_h)).to_vec();

    let mut ref_w = w0;
    let (aec_only, _) = audio_aec_nlms_ref(
        &far, &mic, &mut ref_w, n_streams, hop, far_stride, hist, io_stride, io_offset, &aec_cfg,
    );
    let mut ref_frames = err0;
    for s in 0..n_streams {
        let base = s * io_stride + io_offset;
        ref_frames[base..base + hop].copy_from_slice(&aec_only[base..base + hop]);
    }
    let (ref_den, ref_vad) = audio_spectral_denoise_vad_ref(&ref_frames, &den_win, &psd, &den_cfg, 1);
    let ref_mel = audio_stft_mel_db_ref(&ref_den, &mel_win, &mel_fb, &mel_cfg);

    VoiceParity {
        aec_err: max_abs_diff(&got_err, &ref_frames),
        denoise_err: max_abs_diff(&got_den, &ref_den),
        vad_err: max_abs_diff(&got_vad, &ref_vad),
        mel_err: max_abs_diff(&got_mel, &ref_mel),
    }
}

#[cfg(feature = "cpu")]
#[test]
fn pipeline_chain_deltavit_5stage_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    let r = verify_deltavit_5stage::<CpuRuntime>(&c, VisionGridThw::new(2, 8, 12), 8, 4, 64);
    assert!(r.l1_err < 1e-5 && r.mask_err == 0 && r.q_rot_err < 1e-5 && r.k_rot_err < 1e-5);
    assert!(r.sdpa_dirty_err < 1e-5 && r.merge_dirty_err < 1e-4 && r.clean_drift == 0.0);
}

#[cfg(feature = "cpu")]
#[test]
fn pipeline_chain_duplex_voice_3stage_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    let r = verify_duplex_voice_3stage::<CpuRuntime>(&c, 4);
    assert!(r.aec_err < 1e-5 && r.denoise_err < 1e-4 && r.vad_err < 1e-4 && r.mel_err < 1e-3);
}

#[cfg(feature = "metal")]
fn measure_metal_us(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    f: &dyn Fn(),
    warmup: usize,
    iters: usize,
) -> f64 {
    use std::time::Instant;
    for _ in 0..warmup {
        f();
    }
    cubecl::future::block_on(client.sync()).expect("sync warmup");
    let mut samples = [0.0f64; 3];
    for s in &mut samples {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        cubecl::future::block_on(client.sync()).expect("sync bench");
        *s = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[1]
}

#[cfg(feature = "metal")]
#[test]
fn pipeline_chain_deltavit_5stage_metal_bench() {
    use crate::target::TargetProfile;
    use crate::vision::{
        vision_mrope_qk, vision_patch_merge_norm_blk, vision_varlen_sdpa_blk,
        vision_varlen_sdpa_blk_validate,
    };
    use crate::vision_delta::{vision_delta_gather_merge_blk, vision_delta_gather_merge_blk_validate};
    use crate::vision_delta_mrope::{
        vision_delta_mrope_qk_blk, vision_delta_mrope_qk_blk_validate, VISION_DELTA_MROPE_MAX_D,
        VISION_DELTA_MROPE_MAX_UNIT,
    };
    use crate::vision_delta_sdpa::{
        recommended_vision_delta_sdpa_nt, vision_delta_sdpa_blk_validate,
        vision_delta_sdpa_tile4_blk, VISION_DELTA_SDPA_MAX_D,
    };
    use crate::vision_tile_diff::{
        vision_dirty_mask_compact_blk, vision_tile_diff_mask_blk, vision_tile_diff_mask_blk_validate,
    };
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let (nt, rope_blk) = (profile.recommended_norm_nt(128), profile.recommended_rope_block());
    let (full_sdpa_nt, delta_sdpa_nt) = (
        profile.recommended_sdpa_blk_nt(128),
        recommended_vision_delta_sdpa_nt(&profile),
    );
    vision_tile_diff_mask_blk_validate(&profile, nt).unwrap();
    vision_delta_mrope_qk_blk_validate(&profile, nt, VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2).unwrap();
    vision_delta_sdpa_blk_validate(&profile, delta_sdpa_nt, VISION_DELTA_SDPA_MAX_D).unwrap();
    vision_delta_gather_merge_blk_validate(&profile, nt).unwrap();
    vision_varlen_sdpa_blk_validate(&profile, full_sdpa_nt).unwrap();

    let r = verify_deltavit_5stage::<WgpuRuntime>(&client, VisionGridThw::new(2, 16, 20), 16, 16, 64);
    assert!(r.l1_err < 1e-4 && r.mask_err == 0 && r.q_rot_err < 1e-5 && r.k_rot_err < 1e-5);
    assert!(r.sdpa_dirty_err < 1e-4 && r.merge_dirty_err < 1e-4 && r.clean_drift == 0.0);

    println!("\n[Metal M4 Max] Benchmark A — 5-Stage Zero-Host-Sync DeltaViT Chain Parity (2x16x20, 16H, d=64): l1={:.2e}, mask_err={}, q_rot={:.2e}, k_rot={:.2e}, sdpa_dirty={:.2e}, merge_dirty={:.2e}, clean_drift={:.2e}",
        r.l1_err, r.mask_err, r.q_rot_err, r.k_rot_err, r.sdpa_dirty_err, r.merge_dirty_err, r.clean_drift);
    println!("| Stream Geometry | Mode | Diff (us) | Compact (us) | M-RoPE (us) | SDPA (us) | Merge (us) | Chained Total (us) | Effective GPU Hz | Speedup |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");

    let (nh, nkv, d, d_in, d_out) = (16usize, 16usize, 64usize, 1024usize, 4096usize);
    let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0);
    let bank = VisionDeltaMRoPEFreqBank::from_config(&rope_cfg);
    let scale = 1.0f32 / (d as f32).sqrt();

    let scenarios = [
        ("640x360 (400 tiles / 1,600p)", VisionGridThw::new(1, 32, 50), 3usize, 10usize, 6usize, 20usize),
        ("1080p (2,040 tiles / 8,160p)", VisionGridThw::new(1, 68, 120), 1usize, 3usize, 4usize, 12usize),
        ("4x720p (3,680 tiles / 14,720p)", VisionGridThw::new(4, 46, 80), 1usize, 3usize, 4usize, 12usize),
    ];

    for (label, grid, full_w, full_it, sp_w, sp_it) in scenarios {
        let (n_tiles, n_patches) = (grid.merged_tokens(2), grid.tokens());
        let tables = rope_cfg.build_tables(&[grid]);
        let (p_len, c_len) = (n_patches * d_in, n_tiles * d_out);

        let prev = vec![0.20f32; p_len];
        let q_h = client.create_from_slice(f32::as_bytes(&vec![0.15f32; p_len]));
        let k_h = client.create_from_slice(f32::as_bytes(&vec![-0.12f32; p_len]));
        let v_h = client.create_from_slice(f32::as_bytes(&vec![0.18f32; p_len]));
        let qr_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len]));
        let kr_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len]));
        let at_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len]));
        let mg_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; c_len]));
        let g_h = client.create_from_slice(f32::as_bytes(&vec![1.0f32; d_in]));
        let b_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; d_in]));
        let cos_h = client.create_from_slice(f32::as_bytes(&tables.cos));
        let sin_h = client.create_from_slice(f32::as_bytes(&tables.sin));
        let cu_h = client.create_from_slice(u32::as_bytes(&tables.cu_seqlens));
        let if_h = client.create_from_slice(f32::as_bytes(&bank.inv_freq));
        let sc_h = client.create_from_slice(f32::as_bytes(&[scale]));
        let ep_h = client.create_from_slice(f32::as_bytes(&[1e-6f32]));
        let dp_h = client.create_from_slice(f32::as_bytes(&[0.05f32]));

        let fmm = [n_patches as u32, nh as u32, nkv as u32, d as u32, 0u32];
        let fsm = [n_patches as u32, nh as u32, nkv as u32, d as u32, (tables.cu_seqlens.len() - 1) as u32, 0u32];
        let fpm = [n_tiles as u32, grid.h as u32, grid.w as u32, d_in as u32, 2u32, 0u32, 0u32];
        let (fmm_h, fsm_h, fpm_h) = (
            client.create_from_slice(u32::as_bytes(&fmm)),
            client.create_from_slice(u32::as_bytes(&fsm)),
            client.create_from_slice(u32::as_bytes(&fpm)),
        );
        let full_rg = ((n_patches * (nh + nkv)) as u32).div_ceil(rope_blk).max(1);

        let full_mrope = || unsafe {
            vision_mrope_qk::launch_unchecked::<f32, WgpuRuntime>(
                &client, Grid::Static(full_rg, 1, 1), Block::new_1d(rope_blk),
                arg(&q_h, p_len), arg(&k_h, p_len), arg(&cos_h, tables.cos.len()),
                arg(&sin_h, tables.sin.len()), arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&fmm_h, fmm.len()),
            );
        };
        let full_sdpa = || unsafe {
            vision_varlen_sdpa_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client, Grid::Static(n_patches as u32, nh as u32, 1), Block::new_1d(full_sdpa_nt as u32),
                arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&v_h, p_len), arg(&cu_h, tables.cu_seqlens.len()),
                arg(&at_h, p_len), arg(&sc_h, 1), arg(&fsm_h, fsm.len()), VISION_DELTA_SDPA_MAX_D, full_sdpa_nt,
            );
        };
        let full_merge = || unsafe {
            vision_patch_merge_norm_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client, Grid::Static(n_tiles as u32, 1, 1), Block::new_1d(nt as u32),
                arg(&at_h, p_len), arg(&g_h, d_in), arg(&b_h, d_in), arg(&mg_h, c_len),
                arg(&ep_h, 1), arg(&fpm_h, fpm.len()), nt, profile.target,
            );
        };

        let fm_us = measure_metal_us(&client, &full_mrope, 4, 10);
        let fs_us = measure_metal_us(&client, &full_sdpa, full_w, full_it);
        let fp_us = measure_metal_us(&client, &full_merge, 4, 10);
        let full_us = measure_metal_us(&client, &|| { full_mrope(); full_sdpa(); full_merge(); }, full_w, full_it);
        println!(
            "| {label} | Full ViT (100%) | - | - | {fm_us:.1} | {fs_us:.1} | {fp_us:.1} | {full_us:.1} | {:.1} Hz | 1.00x |",
            (grid.t as f64) * 1e6 / full_us.max(1e-6)
        );

        let prev_h = client.create_from_slice(f32::as_bytes(&prev));
        let l1_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles]));
        let mask_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
        let idx_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
        let cnt_h = client.create_from_slice(u32::as_bytes(&[0u32]));
        let diff_m = [n_tiles as u32, grid.h as u32, grid.w as u32, d_in as u32, 2u32, 0u32];
        let diff_mh = client.create_from_slice(u32::as_bytes(&diff_m));

        for pct in [10usize, 5usize] {
            let dirty = select_dirty_tiles(n_tiles, pct);
            let nd = dirty.len();
            let mut curr = prev.clone();
            for &tile in &dirty {
                let st = (tile as usize) * 4 * d_in;
                curr[st..st + 4 * d_in].fill(0.85f32);
            }
            let curr_h = client.create_from_slice(f32::as_bytes(&curr));
            let mr_m = bank.pack_meta(nd, grid, nh, nkv, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
            let mut sd_cfg = VisionDeltaSdpaConfig::vit_bidirectional(nh, nkv, d, VisionDeltaSdpaIoMode::ScatterFull);
            sd_cfg.tile_unit = 4;
            let sd_m = sd_cfg.pack_meta(nd, n_patches, &tables.cu_seqlens);
            let mg_m = [nd as u32, grid.h as u32, grid.w as u32, d_in as u32, 2u32, 0u32, 0u32, VisionDeltaNormMode::RmsNorm as u32];
            let (mr_mh, sd_mh, mg_mh) = (
                client.create_from_slice(u32::as_bytes(&mr_m)),
                client.create_from_slice(u32::as_bytes(&sd_m)),
                client.create_from_slice(u32::as_bytes(&mg_m)),
            );

            let s1 = || unsafe {
                vision_tile_diff_mask_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(n_tiles as u32, 1, 1), Block::new_1d(nt as u32),
                    arg(&prev_h, p_len), arg(&curr_h, p_len), arg(&l1_h, n_tiles), arg(&mask_h, n_tiles),
                    arg(&dp_h, 1), arg(&diff_mh, diff_m.len()), nt, profile.target,
                );
            };
            let s2 = || unsafe {
                vision_dirty_mask_compact_blk::launch_unchecked::<WgpuRuntime>(
                    &client, Grid::Static(1, 1, 1), Block::new_1d(nt as u32),
                    arg(&mask_h, n_tiles), arg(&idx_h, n_tiles), arg(&cnt_h, 1), arg(&diff_mh, diff_m.len()),
                );
            };
            let s3 = || unsafe {
                vision_delta_mrope_qk_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(nd as u32, 1, 1), Block::new_1d(nt as u32),
                    arg(&q_h, p_len), arg(&k_h, p_len), arg(&idx_h, nd), arg(&if_h, bank.inv_freq.len()),
                    arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&mr_mh, mr_m.len()),
                    VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2,
                );
            };
            let s4 = || unsafe {
                vision_delta_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(nd as u32, nh as u32, 1), Block::new_1d(delta_sdpa_nt as u32),
                    arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&v_h, p_len), arg(&idx_h, nd),
                    arg(&at_h, p_len), arg(&sc_h, 1), arg(&sd_mh, sd_m.len()),
                    VISION_DELTA_SDPA_MAX_D, delta_sdpa_nt,
                );
            };
            let s5 = || unsafe {
                vision_delta_gather_merge_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(nd as u32, 1, 1), Block::new_1d(nt as u32),
                    arg(&at_h, p_len), arg(&g_h, d_in), arg(&idx_h, nd), arg(&mg_h, c_len),
                    arg(&ep_h, 1), arg(&mg_mh, mg_m.len()), nt, profile.target,
                );
            };

            s1();
            s2();
            assert_eq!(u32::from_bytes(&client.read_one_unchecked(cnt_h.clone()))[0] as usize, nd);

            let d1 = measure_metal_us(&client, &s1, sp_w, sp_it);
            let d2 = measure_metal_us(&client, &s2, sp_w, sp_it);
            let d3 = measure_metal_us(&client, &s3, sp_w, sp_it);
            let d4 = measure_metal_us(&client, &s4, sp_w, sp_it);
            let d5 = measure_metal_us(&client, &s5, sp_w, sp_it);
            let ch_us = measure_metal_us(&client, &|| { s1(); s2(); s3(); s4(); s5(); }, sp_w, sp_it);
            let hz = (grid.t as f64) * 1e6 / ch_us.max(1e-6);
            let spd = full_us / ch_us.max(1e-6);
            assert!(spd > 8.0, "{label} {pct}% dirty expected > 8x speedup, got {spd:.2}x");
            println!(
                "| {label} | DeltaViT ({pct}% = {nd}t) | {d1:.1} | {d2:.1} | {d3:.1} | {d4:.1} | {d5:.1} | {ch_us:.1} | {hz:.1} Hz | {spd:.2}x |"
            );
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn pipeline_chain_duplex_voice_3stage_metal_bench() {
    use crate::audio::{audio_stft_mel_db_blk, audio_stft_mel_db_blk_validate};
    use crate::audio_aec::{
        audio_aec_nlms_blk, audio_aec_nlms_blk_validate, recommended_audio_aec_nt,
        AUDIO_AEC_DEFAULT_MAX_HOP, AUDIO_AEC_DEFAULT_MAX_TAPS,
    };
    use crate::audio_denoise::{audio_spectral_denoise_vad_blk, audio_spectral_denoise_vad_blk_validate};
    use crate::target::TargetProfile;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let (aec_nt, fft_nt) = (recommended_audio_aec_nt(&profile), profile.recommended_norm_nt(128));
    audio_aec_nlms_blk_validate(&profile, aec_nt, AUDIO_AEC_DEFAULT_MAX_TAPS, AUDIO_AEC_DEFAULT_MAX_HOP).unwrap();
    audio_spectral_denoise_vad_blk_validate(&profile, fft_nt, 512).unwrap();
    audio_stft_mel_db_blk_validate(&profile, fft_nt, 512).unwrap();

    let r = verify_duplex_voice_3stage::<WgpuRuntime>(&client, 4);
    assert!(r.aec_err < 1e-4 && r.denoise_err < 1e-3 && r.vad_err < 1e-3 && r.mel_err < 1e-3);

    let aec_cfg = AudioAecConfig::voice_16k_256tap();
    let den_cfg = AudioDenoiseConfig::voice_16k_mmse_lsa();
    let mut mel_cfg = AudioMelConfig::cohere_transcribe_2_nano();
    mel_cfg.hop_length = den_cfg.n_fft;
    mel_cfg.center_pad = false;

    let (n_fft, n_bins, hop, hist) = (den_cfg.n_fft, den_cfg.n_bins(), aec_cfg.hop_length, aec_cfg.n_taps - 1);
    let (far_stride, io_stride, io_offset) = (hist + hop, n_fft, n_fft - hop);
    let (dw_h, mw_h, fb_h, ap_h, dp_h, mp_h) = (
        client.create_from_slice(f32::as_bytes(&den_cfg.build_hann_window())),
        client.create_from_slice(f32::as_bytes(&mel_cfg.build_hann_window())),
        client.create_from_slice(f32::as_bytes(&mel_cfg.build_mel_filterbank())),
        client.create_from_slice(f32::as_bytes(&pack_aec_params(&aec_cfg))),
        client.create_from_slice(f32::as_bytes(&pack_denoise_params(&den_cfg))),
        client.create_from_slice(f32::as_bytes(&[mel_cfg.log_floor])),
    );
    let fb_len = mel_cfg.n_mels * mel_cfg.n_bins();

    println!("\n[Metal M4 Max] Benchmark B — 3-Stage Zero-Host-Sync Full-Duplex Voice DSP Chain Parity (16 kHz, 256-tap NLMS -> 512-FFT MMSE-LSA+VAD -> 128-Mel): aec={:.2e}, denoise={:.2e}, vad={:.2e}, mel={:.2e}",
        r.aec_err, r.denoise_err, r.vad_err, r.mel_err);
    println!("| Streams (10ms tick @ 16kHz) | AEC NLMS (us) | Denoise+VAD (us) | STFT+128-Mel (us) | Chained Total (us) | Per-Stream (us) | Aggregate Real-Time |");
    println!("|---|---:|---:|---:|---:|---:|---:|");

    for ns in [1usize, 32usize, 64usize] {
        let (far_len, fr_len, w_len, psd_len, mel_len) =
            (ns * far_stride, ns * io_stride, ns * aec_cfg.n_taps, ns * n_bins, ns * mel_cfg.n_mels);
        let far_h = client.create_from_slice(f32::as_bytes(&vec![0.12f32; far_len]));
        let mic_h = client.create_from_slice(f32::as_bytes(&vec![0.18f32; fr_len]));
        let w_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; w_len]));
        let err_h = client.create_from_slice(f32::as_bytes(&vec![0.05f32; fr_len]));
        let st_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; ns * AUDIO_AEC_STATS_STRIDE]));
        let psd_h = client.create_from_slice(f32::as_bytes(&vec![0.01f32; psd_len]));
        let den_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; fr_len]));
        let vad_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; ns * AUDIO_VAD_STRIDE]));
        let mel_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; mel_len]));

        let am = pack_aec_meta(ns, hop, aec_cfg.n_taps, far_stride, hist, io_stride, io_offset, &aec_cfg);
        let dm = [ns as u32, n_fft as u32, den_cfg.gain_mode as u32, 1u32];
        let mm = [
            fr_len as u32, ns as u32, mel_cfg.n_fft as u32, mel_cfg.hop_length as u32,
            mel_cfg.n_mels as u32, 0u32, mel_cfg.pad_mode as u32, mel_cfg.power, mel_cfg.log_mode as u32,
        ];
        let (am_h, dm_h, mm_h) = (
            client.create_from_slice(u32::as_bytes(&am)),
            client.create_from_slice(u32::as_bytes(&dm)),
            client.create_from_slice(u32::as_bytes(&mm)),
        );

        let s1 = || unsafe {
            audio_aec_nlms_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client, Grid::Static(ns as u32, 1, 1), Block::new_1d(aec_nt as u32),
                arg(&far_h, far_len), arg(&mic_h, fr_len), arg(&w_h, w_len), arg(&err_h, fr_len),
                arg(&st_h, ns * AUDIO_AEC_STATS_STRIDE), arg(&ap_h, 6), arg(&am_h, 9),
                AUDIO_AEC_DEFAULT_MAX_TAPS, AUDIO_AEC_DEFAULT_MAX_HOP, aec_nt, profile.target,
            );
        };
        let s2 = || unsafe {
            audio_spectral_denoise_vad_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client, Grid::Static(ns as u32, 1, 1), Block::new_1d(fft_nt as u32),
                arg(&err_h, fr_len), arg(&dw_h, n_fft), arg(&psd_h, psd_len), arg(&den_h, fr_len),
                arg(&vad_h, ns * AUDIO_VAD_STRIDE), arg(&dp_h, 7), arg(&dm_h, 4), 512, fft_nt, profile.target,
            );
        };
        let s3 = || unsafe {
            audio_stft_mel_db_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client, Grid::Static(ns as u32, 1, 1), Block::new_1d(fft_nt as u32),
                arg(&den_h, fr_len), arg(&mw_h, n_fft), arg(&fb_h, fb_len), arg(&mel_h, mel_len),
                arg(&mp_h, 1), arg(&mm_h, 9), 512, 257,
            );
        };

        let t1 = measure_metal_us(&client, &s1, 10, 40);
        let t2 = measure_metal_us(&client, &s2, 10, 40);
        let t3 = measure_metal_us(&client, &s3, 10, 40);
        let ch_us = measure_metal_us(&client, &|| { s1(); s2(); s3(); }, 10, 40);
        assert!(ch_us < 10_000.0, "{ns}-stream chain ({ch_us:.1} us) exceeded 10 ms budget");
        println!(
            "| {ns} stream(s) ({:.0} ms audio) | {t1:.1} | {t2:.1} | {t3:.1} | {ch_us:.1} | {:.2} | {:.1}x RT |",
            (ns as f64) * 10.0, ch_us / (ns as f64), (ns as f64) * 10_000.0 / ch_us.max(1e-6)
        );
    }
}
