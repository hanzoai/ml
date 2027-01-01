//! Fused GPU Audio STFT + Mel Filterbank + Log10/Ln/dB Compression DSL kernels & host DSP builders.
//!
//! Single-dispatch Rust GPU DSL powering ASR audio front-ends (`16 kHz`, `n_fft = 400 / 512`,
//! `hop = 160`, `n_mels = 80 / 128`) for **Whisper**, **Cohere Transcribe 2 Nano**, **TinyASR**,
//! and **Qwen3-ASR** across CUDA, ROCm/HIP, Metal, Vulkan SPIR-V, WGPU/DX12/WebGPU, and CPU:
//! - Stage 1 (workgroup-parallel): frame gather with zero or reflect center padding + Hann window
//!   into `SharedMemory` (`s_win[max_fft]`), plus parallel `cos`/`sin` twiddle table generation
//!   (`s_cos[max_fft]`, `s_sin[max_fft]`).
//! - Stage 2 (workgroup-parallel): modulo-free real-to-complex STFT power (`|X|^2`) or magnitude
//!   (`|X|`) spectrum across all `n_bins = n_fft / 2 + 1` frequency bins (`s_mag[max_bins]`).
//! - Stage 3 (workgroup-parallel): fused Mel filterbank matmul (`[n_mels, n_bins] @ s_mag`) +
//!   floor clamp + `log10` / `ln` / `10*log10` (dB) compression -> `out[frame, mel]`.
//!
//! Shared memory for `max_fft = 512` (`max_bins = 257`) is `7,172 B` (~7.0 KiB) — less than half
//! of WebGPU's `16 KiB` minimum ceiling and < 22% of the `32 KiB` Metal/Vulkan/DX12/Console ceiling.

use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use std::f64::consts::PI;

/// Mel frequency scale formula used to construct triangular filterbanks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MelScale {
    /// Piecewise linear (< 1 kHz) + logarithmic (>= 1 kHz) Slaney scale (Whisper / librosa / Qwen3-ASR).
    Slaney,
    /// HTK formula `2595 * log10(1 + f / 700)` (NeMo / Kaldi / TinyASR).
    Htk,
}

/// Logarithmic amplitude compression fused at the tail of [`audio_stft_mel_db`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AudioLogMode {
    /// `log10(max(mel, floor))` (Whisper / Qwen3-ASR).
    Log10 = 0,
    /// `ln(max(mel, floor))` (Cohere Transcribe 2 Nano / NeMo / TinyASR).
    Ln = 1,
    /// `10 * log10(max(mel, floor))` decibel scale.
    Db10Log10 = 2,
}

/// Boundary padding mode when `center_pad = true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AudioPadMode {
    /// Zero-pad outside `[0, n_samples)`.
    Zero = 0,
    /// PyTorch/Whisper-compatible non-repeating reflect padding.
    Reflect = 1,
}

/// Host configuration for fused STFT + Mel filterbank + log-compression audio front-ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioMelConfig {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub f_min: f32,
    pub f_max: f32,
    pub mel_scale: MelScale,
    pub slaney_norm: bool,
    pub center_pad: bool,
    pub pad_mode: AudioPadMode,
    /// `2` for power spectrogram `|X|^2` (standard ASR), `1` for magnitude `|X|`.
    pub power: u32,
    pub log_mode: AudioLogMode,
    pub log_floor: f32,
}

impl AudioMelConfig {
    /// Whisper v1/v2 / TinyASR-compatible 80-mel `16 kHz` config (`n_fft=400, hop=160, log10`).
    pub const fn whisper_80() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 400,
            win_length: 400,
            hop_length: 160,
            n_mels: 80,
            f_min: 0.0,
            f_max: 8_000.0,
            mel_scale: MelScale::Slaney,
            slaney_norm: true,
            center_pad: true,
            pad_mode: AudioPadMode::Reflect,
            power: 2,
            log_mode: AudioLogMode::Log10,
            log_floor: 1e-10,
        }
    }

    /// Whisper v3 / Qwen3-ASR 128-mel `16 kHz` config (`n_fft=400, hop=160, log10`).
    pub const fn qwen3_asr_128() -> Self {
        let mut cfg = Self::whisper_80();
        cfg.n_mels = 128;
        cfg
    }

    /// Cohere Transcribe 2 Nano / NeMo 128-mel `16 kHz` config (`n_fft=512, win=400, hop=160, ln`).
    pub const fn cohere_transcribe_2_nano() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 128,
            f_min: 0.0,
            f_max: 8_000.0,
            mel_scale: MelScale::Slaney,
            slaney_norm: true,
            center_pad: true,
            pad_mode: AudioPadMode::Reflect,
            power: 2,
            log_mode: AudioLogMode::Ln,
            log_floor: 1e-5,
        }
    }

    /// TinyASR 80-mel `16 kHz` HTK-Mel config (`n_fft=512, win=400, hop=160, ln`).
    pub const fn tiny_asr_80() -> Self {
        let mut cfg = Self::cohere_transcribe_2_nano();
        cfg.n_mels = 80;
        cfg.mel_scale = MelScale::Htk;
        cfg.slaney_norm = false;
        cfg
    }

    /// Number of one-sided STFT frequency bins (`n_fft / 2 + 1`).
    pub const fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Number of output frames for an input waveform of `n_samples`.
    /// For `center_pad = true` and `16,000` samples @ `hop = 160`, yields exact `100` frames.
    pub const fn n_frames(&self, n_samples: usize) -> usize {
        if self.hop_length == 0 {
            return 0;
        }
        if self.center_pad {
            n_samples / self.hop_length
        } else if n_samples >= self.n_fft {
            (n_samples - self.n_fft) / self.hop_length + 1
        } else {
            0
        }
    }

    /// Build periodic Hann window of length `win_length`, centered inside an `n_fft` buffer.
    pub fn build_hann_window(&self) -> Vec<f32> {
        assert!(
            self.win_length <= self.n_fft && self.win_length > 0,
            "win_length ({}) must be in 1..=n_fft ({})",
            self.win_length,
            self.n_fft
        );
        let mut win = vec![0.0f32; self.n_fft];
        let left = (self.n_fft - self.win_length) / 2;
        for i in 0..self.win_length {
            let phase = 2.0 * PI * (i as f64) / (self.win_length as f64);
            win[left + i] = (0.5 * (1.0 - phase.cos())) as f32;
        }
        win
    }

    /// Build row-major `[n_mels, n_bins]` triangular Mel filterbank matrix in `f32`.
    pub fn build_mel_filterbank(&self) -> Vec<f32> {
        let n_bins = self.n_bins();
        let sr = self.sample_rate as f64;
        let fft_freqs: Vec<f64> = (0..n_bins)
            .map(|b| (b as f64) * sr / (self.n_fft as f64))
            .collect();

        let m_min = hz_to_mel(self.f_min as f64, self.mel_scale);
        let m_max = hz_to_mel(self.f_max as f64, self.mel_scale);
        let n_pts = self.n_mels + 2;
        let f_pts: Vec<f64> = (0..n_pts)
            .map(|i| {
                let mel = m_min + (m_max - m_min) * (i as f64) / ((n_pts - 1) as f64);
                mel_to_hz(mel, self.mel_scale)
            })
            .collect();

        let mut fb = vec![0.0f32; self.n_mels * n_bins];
        for m in 0..self.n_mels {
            let f_left = f_pts[m];
            let f_center = f_pts[m + 1];
            let f_right = f_pts[m + 2];
            let enorm = if self.slaney_norm && (f_right - f_left) > 0.0 {
                2.0 / (f_right - f_left)
            } else {
                1.0
            };
            let left_den = (f_center - f_left).max(1e-12);
            let right_den = (f_right - f_center).max(1e-12);
            for b in 0..n_bins {
                let f = fft_freqs[b];
                let lower = (f - f_left) / left_den;
                let upper = (f_right - f) / right_den;
                let w = lower.min(upper).max(0.0) * enorm;
                fb[m * n_bins + b] = w as f32;
            }
        }
        fb
    }
}

fn hz_to_mel(hz: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 2595.0 * (1.0 + hz / 700.0).log10(),
        MelScale::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            let logstep = 6.4_f64.ln() / 27.0;
            if hz < min_log_hz {
                hz / f_sp
            } else {
                min_log_mel + (hz / min_log_hz).ln() / logstep
            }
        }
    }
}

fn mel_to_hz(mel: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0),
        MelScale::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            let logstep = 6.4_f64.ln() / 27.0;
            if mel < min_log_mel {
                f_sp * mel
            } else {
                min_log_hz * (logstep * (mel - min_log_mel)).exp()
            }
        }
    }
}

/// Portable 1-thread-per-frame fused Hann STFT + Mel filterbank + log10/ln/dB compression (CPU + GPU).
///
/// `meta = [n_samples, n_frames, n_fft, hop_length, n_mels, center_pad, pad_mode, power_mode, log_mode]`,
/// `params = [log_floor]`.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn audio_stft_mel_db<F: Float>(
    pcm: &Array<F>,
    window: &Array<F>,
    mel_fb: &Array<F>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_fft: usize,
    #[comptime] max_bins: usize,
) {
    let n_samples = meta[0] as usize;
    let n_frames = meta[1] as usize;
    let n_fft = meta[2] as usize;
    let hop = meta[3] as usize;
    let n_mels = meta[4] as usize;
    let center_pad = meta[5];
    let pad_mode = meta[6];
    let power_mode = meta[7];
    let log_mode = meta[8];
    let floor_val = params[0];
    let frame = ABSOLUTE_POS;
    if frame < n_frames {
        let n_bins = n_fft / 2 + 1;
        let mut half_fft = 0usize;
        if center_pad == 1 {
            half_fft = n_fft / 2;
        }
        let n_fft_f = f32::cast_from(n_fft as u32);
        let last_sample = n_samples - 1;

        let mut win_buf = Array::<f32>::new(max_fft);
        let mut cos_tbl = Array::<f32>::new(max_fft);
        let mut sin_tbl = Array::<f32>::new(max_fft);
        let mut mag_buf = Array::<f32>::new(max_bins);

        for k in 0..n_fft {
            let angle = 6.283185307179586f32 * f32::cast_from(k as u32) / n_fft_f;
            cos_tbl[k] = angle.cos();
            sin_tbl[k] = angle.sin();
            let raw = frame * hop + k;
            let mut sample = 0.0f32;
            if raw < half_fft {
                if pad_mode == 1 {
                    let mut r = half_fft - raw;
                    if r > last_sample {
                        r = last_sample;
                    }
                    sample = f32::cast_from(pcm[r]);
                }
            } else {
                let pos = raw - half_fft;
                if pos < n_samples {
                    sample = f32::cast_from(pcm[pos]);
                } else if pad_mode == 1 {
                    let over = pos - last_sample;
                    let mut r = 0usize;
                    if over < n_samples {
                        r = last_sample - over;
                    }
                    sample = f32::cast_from(pcm[r]);
                }
            }
            win_buf[k] = sample * f32::cast_from(window[k]);
        }

        for b in 0..n_bins {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let mut idx = 0usize;
            for n in 0..n_fft {
                let xw = win_buf[n];
                re += xw * cos_tbl[idx];
                im -= xw * sin_tbl[idx];
                idx += b;
                if idx >= n_fft {
                    idx -= n_fft;
                }
            }
            let pwr = re * re + im * im;
            mag_buf[b] = if power_mode == 1 { pwr.sqrt() } else { pwr };
        }

        let obase = frame * n_mels;
        for m in 0..n_mels {
            let mbase = m * n_bins;
            let mut acc = 0.0f32;
            for b in 0..n_bins {
                acc += f32::cast_from(mel_fb[mbase + b]) * mag_buf[b];
            }
            let mut v = acc;
            if v < floor_val {
                v = floor_val;
            }
            let ln_v = v.ln();
            let mut out_v = ln_v;
            if log_mode == 0 {
                out_v = ln_v * 0.4342944819032518f32;
            } else if log_mode == 2 {
                out_v = ln_v * 4.342944819032518f32;
            }
            out[obase + m] = F::cast_from(out_v);
        }
    }
}

/// Cooperative workgroup-per-frame fused GPU STFT + Mel filterbank + log10/ln/dB compression.
///
/// One cube (`CUBE_POS = frame`) processes one audio frame in 3 shared-memory stages:
/// 1. Parallel windowed frame gather + `cos`/`sin` twiddle table fill (`s_win`, `s_cos`, `s_sin`).
/// 2. Parallel STFT bin spectrum (`s_mag[0..n_bins]`) with modulo-free index recurrence.
/// 3. Parallel Mel filterbank dot product + floor + log10/ln/dB store (`out[frame, 0..n_mels]`).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn audio_stft_mel_db_blk<F: Float>(
    pcm: &Array<F>,
    window: &Array<F>,
    mel_fb: &Array<F>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_fft: usize,
    #[comptime] max_bins: usize,
) {
    let frame = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let n_samples = meta[0] as usize;
    let n_fft = meta[2] as usize;
    let hop = meta[3] as usize;
    let n_mels = meta[4] as usize;
    let center_pad = meta[5];
    let pad_mode = meta[6];
    let power_mode = meta[7];
    let log_mode = meta[8];
    let floor_val = params[0];

    let n_bins = n_fft / 2 + 1;
    let mut half_fft = 0usize;
    if center_pad == 1 {
        half_fft = n_fft / 2;
    }
    let n_fft_f = f32::cast_from(n_fft as u32);
    let last_sample = n_samples - 1;

    let mut s_win = SharedMemory::<f32>::new(max_fft);
    let mut s_cos = SharedMemory::<f32>::new(max_fft);
    let mut s_sin = SharedMemory::<f32>::new(max_fft);
    let mut s_mag = SharedMemory::<f32>::new(max_bins);

    // Stage 1: Coalesced frame gather + Hann windowing + twiddle table population.
    let mut k = t;
    while k < n_fft {
        let angle = 6.283185307179586f32 * f32::cast_from(k as u32) / n_fft_f;
        s_cos[k] = angle.cos();
        s_sin[k] = angle.sin();
        let raw = frame * hop + k;
        let mut sample = 0.0f32;
        if raw < half_fft {
            if pad_mode == 1 {
                let mut r = half_fft - raw;
                if r > last_sample {
                    r = last_sample;
                }
                sample = f32::cast_from(pcm[r]);
            }
        } else {
            let pos = raw - half_fft;
            if pos < n_samples {
                sample = f32::cast_from(pcm[pos]);
            } else if pad_mode == 1 {
                let over = pos - last_sample;
                let mut r = 0usize;
                if over < n_samples {
                    r = last_sample - over;
                }
                sample = f32::cast_from(pcm[r]);
            }
        }
        s_win[k] = sample * f32::cast_from(window[k]);
        k += step;
    }
    sync_cube();

    // Stage 2: Workgroup-parallel STFT spectrum over frequency bins 0..n_bins.
    let mut b = t;
    while b < n_bins {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        let mut idx = 0usize;
        for n in 0..n_fft {
            let xw = s_win[n];
            re += xw * s_cos[idx];
            im -= xw * s_sin[idx];
            idx += b;
            if idx >= n_fft {
                idx -= n_fft;
            }
        }
        let pwr = re * re + im * im;
        s_mag[b] = if power_mode == 1 { pwr.sqrt() } else { pwr };
        b += step;
    }
    sync_cube();

    // Stage 3: Workgroup-parallel Mel filterbank matmul + floor + log10/ln/dB store.
    let obase = frame * n_mels;
    let mut m = t;
    while m < n_mels {
        let mbase = m * n_bins;
        let mut acc = 0.0f32;
        for bb in 0..n_bins {
            acc += f32::cast_from(mel_fb[mbase + bb]) * s_mag[bb];
        }
        let mut v = acc;
        if v < floor_val {
            v = floor_val;
        }
        let ln_v = v.ln();
        let mut out_v = ln_v;
        if log_mode == 0 {
            out_v = ln_v * 0.4342944819032518f32;
        } else if log_mode == 2 {
            out_v = ln_v * 4.342944819032518f32;
        }
        out[obase + m] = F::cast_from(out_v);
        m += step;
    }
}

/// Shared memory bytes used by [`audio_stft_mel_db_blk`] (`(3 * max_fft + max_bins) * 4`).
/// At `max_fft = 512`, `max_bins = 257` -> `7,172 B` (< `16 KiB` WebGPU min-spec).
#[inline]
pub const fn audio_stft_mel_db_blk_shared_bytes(max_fft: usize) -> usize {
    let max_bins = max_fft / 2 + 1;
    (3 * max_fft + max_bins) * std::mem::size_of::<f32>()
}

/// Launch descriptor for [`audio_stft_mel_db_blk`].
pub fn audio_stft_mel_db_blk_spec(nt: usize, max_fft: usize) -> LaunchSpec {
    LaunchSpec::new_1d(
        "audio_stft_mel_db_blk",
        nt as u32,
        audio_stft_mel_db_blk_shared_bytes(max_fft),
    )
}

/// Validate [`audio_stft_mel_db_blk`] against `profile`.
pub fn audio_stft_mel_db_blk_validate(
    profile: &TargetProfile,
    nt: usize,
    max_fft: usize,
) -> Result<(), LaunchValidationError> {
    profile.validate_launch(&audio_stft_mel_db_blk_spec(nt, max_fft))
}

/// GPU-resident launcher for [`audio_stft_mel_db`] / [`audio_stft_mel_db_blk`] (`max_fft = 512`).
#[allow(clippy::too_many_arguments)]
pub fn try_audio_stft_mel_db_handles<R: Runtime>(
    client: &ComputeClient<R>,
    pcm_handle: &cubecl::server::Handle,
    pcm_len: usize,
    window_handle: &cubecl::server::Handle,
    window_len: usize,
    mel_fb_handle: &cubecl::server::Handle,
    mel_fb_len: usize,
    out_handle: &cubecl::server::Handle,
    out_len: usize,
    params_handle: &cubecl::server::Handle,
    meta_handle: &cubecl::server::Handle,
    n_frames: usize,
) -> Result<(), LaunchValidationError> {
    const MAX_FFT: usize = 512;
    const MAX_BINS: usize = MAX_FFT / 2 + 1;
    if n_frames == 0 {
        return Ok(());
    }
    let profile = TargetProfile::from_runtime(client);
    if profile.target == Target::Cpu {
        let block = profile.recommended_rope_block();
        let mut spec = LaunchSpec::new_1d("audio_stft_mel_db", block, 0);
        spec.requires_coop_block = false;
        profile.validate_launch(&spec)?;
        let g = (n_frames as u32).div_ceil(block).max(1);
        unsafe {
            audio_stft_mel_db::launch_unchecked::<f32, R>(
                client,
                Grid::Static(g, 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(pcm_handle.clone(), pcm_len),
                ArrayArg::from_raw_parts(window_handle.clone(), window_len),
                ArrayArg::from_raw_parts(mel_fb_handle.clone(), mel_fb_len),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 9),
                MAX_FFT,
                MAX_BINS,
            );
        }
    } else {
        let nt = profile.recommended_norm_nt(128);
        audio_stft_mel_db_blk_validate(&profile, nt, MAX_FFT)?;
        unsafe {
            audio_stft_mel_db_blk::launch_unchecked::<f32, R>(
                client,
                Grid::Static(n_frames as u32, 1, 1),
                Block::new_1d(nt as u32),
                ArrayArg::from_raw_parts(pcm_handle.clone(), pcm_len),
                ArrayArg::from_raw_parts(window_handle.clone(), window_len),
                ArrayArg::from_raw_parts(mel_fb_handle.clone(), mel_fb_len),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                ArrayArg::from_raw_parts(params_handle.clone(), 1),
                ArrayArg::from_raw_parts(meta_handle.clone(), 9),
                MAX_FFT,
                MAX_BINS,
            );
        }
    }
    Ok(())
}

/// Target-validated host slice launcher for [`audio_stft_mel_db`] / [`audio_stft_mel_db_blk`].
/// Returns row-major `[n_frames, cfg.n_mels]` log-mel spectrogram.
pub fn try_audio_stft_mel_db_run<R: Runtime>(
    client: &ComputeClient<R>,
    pcm: &[f32],
    window: &[f32],
    mel_fb: &[f32],
    cfg: &AudioMelConfig,
) -> Result<Vec<f32>, LaunchValidationError> {
    assert!(!pcm.is_empty(), "pcm waveform must be non-empty");
    assert!(
        cfg.n_fft <= 512,
        "audio_stft_mel_db_run supports n_fft <= 512 (got {})",
        cfg.n_fft
    );
    assert_eq!(window.len(), cfg.n_fft);
    assert_eq!(mel_fb.len(), cfg.n_mels * cfg.n_bins());

    let n_frames = cfg.n_frames(pcm.len());
    if n_frames == 0 {
        return Ok(Vec::new());
    }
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
    let ph = client.create_from_slice(f32::as_bytes(pcm));
    let wh = client.create_from_slice(f32::as_bytes(window));
    let fh = client.create_from_slice(f32::as_bytes(mel_fb));
    let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let prh = client.create_from_slice(f32::as_bytes(&[cfg.log_floor]));
    let mh = client.create_from_slice(u32::as_bytes(&meta));

    try_audio_stft_mel_db_handles::<R>(
        client,
        &ph,
        pcm.len(),
        &wh,
        window.len(),
        &fh,
        mel_fb.len(),
        &oh,
        out_len,
        &prh,
        &mh,
        n_frames,
    )?;
    Ok(f32::from_bytes(&client.read_one_unchecked(oh)).to_vec())
}

/// Exact CPU `f32` reference oracle for [`audio_stft_mel_db`].
pub fn audio_stft_mel_db_ref(
    pcm: &[f32],
    window: &[f32],
    mel_fb: &[f32],
    cfg: &AudioMelConfig,
) -> Vec<f32> {
    let n_samples = pcm.len();
    let n_frames = cfg.n_frames(n_samples);
    if n_frames == 0 || n_samples == 0 {
        return Vec::new();
    }
    let n_fft = cfg.n_fft;
    let n_bins = cfg.n_bins();
    let hop = cfg.hop_length;
    let half_fft = if cfg.center_pad { n_fft / 2 } else { 0 };
    let last_sample = n_samples - 1;
    let two_pi = 2.0f32 * std::f32::consts::PI;
    let cos_tbl: Vec<f32> = (0..n_fft)
        .map(|k| (two_pi * (k as f32) / (n_fft as f32)).cos())
        .collect();
    let sin_tbl: Vec<f32> = (0..n_fft)
        .map(|k| (two_pi * (k as f32) / (n_fft as f32)).sin())
        .collect();

    let mut out = vec![0.0f32; n_frames * cfg.n_mels];
    let mut win_buf = vec![0.0f32; n_fft];
    let mut mag_buf = vec![0.0f32; n_bins];

    for frame in 0..n_frames {
        for k in 0..n_fft {
            let raw = frame * hop + k;
            let sample = if raw < half_fft {
                match cfg.pad_mode {
                    AudioPadMode::Zero => 0.0f32,
                    AudioPadMode::Reflect => pcm[(half_fft - raw).min(last_sample)],
                }
            } else {
                let pos = raw - half_fft;
                if pos < n_samples {
                    pcm[pos]
                } else {
                    match cfg.pad_mode {
                        AudioPadMode::Zero => 0.0f32,
                        AudioPadMode::Reflect => {
                            let over = pos - last_sample;
                            let r = if over < n_samples {
                                last_sample - over
                            } else {
                                0
                            };
                            pcm[r]
                        }
                    }
                }
            };
            win_buf[k] = sample * window[k];
        }

        for b in 0..n_bins {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let mut idx = 0usize;
            for &xw in &win_buf {
                re += xw * cos_tbl[idx];
                im -= xw * sin_tbl[idx];
                idx += b;
                if idx >= n_fft {
                    idx -= n_fft;
                }
            }
            let pwr = re * re + im * im;
            mag_buf[b] = if cfg.power == 1 { pwr.sqrt() } else { pwr };
        }

        for m in 0..cfg.n_mels {
            let mbase = m * n_bins;
            let mut acc = 0.0f32;
            for b in 0..n_bins {
                acc += mel_fb[mbase + b] * mag_buf[b];
            }
            let clamped = acc.max(cfg.log_floor);
            let compressed = match cfg.log_mode {
                AudioLogMode::Log10 => clamped.log10(),
                AudioLogMode::Ln => clamped.ln(),
                AudioLogMode::Db10Log10 => 10.0 * clamped.log10(),
            };
            out[frame * cfg.n_mels + m] = compressed;
        }
    }
    out
}
