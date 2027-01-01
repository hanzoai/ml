//! Fused On-GPU Spectral Fan-Noise Suppressor & Multi-Band Speech-Presence VAD DSL kernels.
//!
//! Single-dispatch Rust GPU DSL built for high-density multi-caller full-duplex voice serving
//! (DGX Spark / Strix Halo / Apple Silicon / WebGPU / Console) across all 18 [`TargetProfile`]s:
//! - Stage 1 (workgroup-parallel): Hann windowing of batched audio frames `[n_frames, n_fft]` and
//!   trig twiddle table population in shared memory (`s_win`, `s_cos`, `s_sin`).
//! - Stage 2 (workgroup-parallel): O(N log N) cooperative radix-2 DIT FFT for power-of-2 `n_fft`
//!   (e.g., `256` / `512`, standard 16–32 ms voice frames) with exact general-N DFT fallback (e.g.,
//!   `400` for Whisper 25 ms frames).
//! - Stage 3 (workgroup-parallel): per-bin Wiener, Ephraim–Malah MMSE-LSA, or Cohen OM-LSA
//!   spectral gain against tracked `noise_psd` (shared or per-stream) with floor `g_min`, fused
//!   with 4-band Sohn/Gerkmann-Hendriks GLRT speech-presence probability (SPP) and band SNR energy
//!   reduced via `island!` (`plane_sum` on Metal/ROCm, shared-memory tree reduction elsewhere).
//! - Stage 4 (workgroup-parallel): O(N log N) DIF inverse FFT (or exact general-N IDFT) writing
//!   denoised time-domain frames `[n_frames, n_fft]` ready for WOLA synthesis.
//!
//! Shared memory at `max_fft = 512, nt = 128` is `12,352 B` (`12.06 KiB`) — strictly under the
//! `16 KiB` WebGPU minimum specification (`WEBGPU_MIN_SHARED_MEM_BYTES`).

use crate::prelude::*;
use std::f64::consts::PI;

#[path = "audio_denoise_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "audio_denoise_tests.rs"]
mod audio_denoise_tests;

/// Number of `f32` metrics emitted per frame into `vad_out: [n_frames, AUDIO_VAD_STRIDE]`.
pub const AUDIO_VAD_STRIDE: usize = 8;

/// Spectral suppression gain law fused into [`audio_spectral_denoise_vad`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AudioDenoiseGainMode {
    /// Parametric Wiener filter: `max(xi / (xi + 1), g_min)`.
    Wiener = 0,
    /// Ephraim–Malah MMSE Log-Spectral Amplitude (LSA): `clamp((xi/(1+xi)) * exp(0.5*E1(v)), g_min, 1)`.
    MmseLsa = 1,
    /// Cohen Optimally-Modified LSA (OM-LSA): `G_lsa^p_bin * g_min^(1 - p_bin)`.
    OmLsa = 2,
}

/// Decoded per-frame VAD and multi-band SNR diagnostics emitted by [`audio_spectral_denoise_vad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioVadFrame {
    pub speech_prob: f32,
    pub vad_active: bool,
    pub frame_snr_db: f32,
    pub mean_speech_gain: f32,
    pub band0_low_snr_db: f32,
    pub band1_f0_f1_snr_db: f32,
    pub band2_f2_f3_snr_db: f32,
    pub band3_high_snr_db: f32,
}

impl AudioVadFrame {
    /// Unpack one frame slice (`len >= AUDIO_VAD_STRIDE`) from `vad_out`.
    pub fn from_slice(s: &[f32]) -> Self {
        Self {
            speech_prob: s[0],
            vad_active: s[1] >= 0.5,
            frame_snr_db: s[2],
            mean_speech_gain: s[3],
            band0_low_snr_db: s[4],
            band1_f0_f1_snr_db: s[5],
            band2_f2_f3_snr_db: s[6],
            band3_high_snr_db: s[7],
        }
    }
}

/// Host configuration for [`audio_spectral_denoise_vad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioDenoiseConfig {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub g_min: f32,
    pub over_sub: f32,
    pub snr_prior_db: f32,
    pub vad_threshold: f32,
    pub eps: f32,
    pub gain_mode: AudioDenoiseGainMode,
}

impl AudioDenoiseConfig {
    /// Canonical 16 kHz voice-serving MMSE-LSA config (`n_fft=512, hop=160` -> 100 frames/s).
    pub const fn voice_16k_mmse_lsa() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            hop_length: 160,
            g_min: 0.06,
            over_sub: 1.0,
            snr_prior_db: 10.0,
            vad_threshold: 0.50,
            eps: 1e-10,
            gain_mode: AudioDenoiseGainMode::MmseLsa,
        }
    }

    /// Canonical 16 kHz Wiener fan-noise suppressor config (`n_fft=512, hop=160`).
    pub const fn voice_16k_wiener() -> Self {
        Self {
            over_sub: 1.5,
            gain_mode: AudioDenoiseGainMode::Wiener,
            ..Self::voice_16k_mmse_lsa()
        }
    }

    /// Canonical 16 kHz Cohen OM-LSA suppressor config (`n_fft=512, hop=160`).
    pub const fn voice_16k_om_lsa() -> Self {
        Self {
            g_min: 0.05,
            over_sub: 1.0,
            gain_mode: AudioDenoiseGainMode::OmLsa,
            ..Self::voice_16k_mmse_lsa()
        }
    }

    /// Whisper-compatible 25 ms (`n_fft=400, hop=160`) MMSE-LSA config exercising non-pow2 DFT/IDFT.
    pub const fn whisper_16k_mmse_lsa() -> Self {
        Self {
            n_fft: 400,
            ..Self::voice_16k_mmse_lsa()
        }
    }

    /// One-sided STFT bin count (`n_fft / 2 + 1`).
    pub const fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Periodic Hann analysis/synthesis window of length `n_fft`.
    pub fn build_hann_window(&self) -> Vec<f32> {
        (0..self.n_fft)
            .map(|i| {
                let phase = 2.0 * PI * (i as f64) / (self.n_fft as f64);
                (0.5 * (1.0 - phase.cos())) as f32
            })
            .collect()
    }
}

/// Bit-reverse `bits` low bits of `x` (used for radix-2 Cooley-Tukey FFT/IFFT).
#[device]
fn bit_reverse_u32(x: u32, bits: u32) -> u32 {
    let mut v = x;
    let mut rev = 0u32;
    let mut i = 0u32;
    while i < bits {
        rev = (rev << 1u32) | (v & 1u32);
        v >>= 1u32;
        i += 1u32;
    }
    rev
}

/// Abramowitz & Stegun (5.1.53 / 5.1.56) exponential integral `E1(v)` for MMSE-LSA gain.
#[device]
fn exp_int_e1(v_in: f32) -> f32 {
    let mut v = v_in;
    if v < 1e-6f32 {
        v = 1e-6f32;
    }
    let mut res = 0.0f32;
    if v <= 1.0f32 {
        res = -v.ln()
            - 0.57721566f32
            + v * (0.99999193f32
                + v * (-0.24991055f32
                    + v * (0.05519968f32 + v * (-0.00976004f32 + v * 0.00107857f32))));
    } else if v < 30.0f32 {
        let num = v * v + 2.334733f32 * v + 0.250621f32;
        let den = v * v + 3.330657f32 * v + 1.681534f32;
        res = ((-v).exp() / v) * (num / den);
    }
    res
}

/// Compute spectral suppression gain `G[b]` (Wiener / MMSE-LSA / OM-LSA) for one frequency bin.
#[device]
fn compute_bin_gain(
    gamma: f32,
    over_sub: f32,
    g_min: f32,
    ln_g_min: f32,
    p_bin: f32,
    gain_mode: u32,
) -> f32 {
    let mut xi = gamma - over_sub;
    if xi < 1e-4f32 {
        xi = 1e-4f32;
    }
    let ratio = xi / (1.0f32 + xi);
    let mut g = ratio;
    if gain_mode != 0u32 {
        let e1 = exp_int_e1(ratio * gamma);
        let g_lsa = ratio * (0.5f32 * e1).exp();
        if gain_mode == 2u32 {
            let mut clamped_lsa = g_lsa;
            if clamped_lsa < g_min {
                clamped_lsa = g_min;
            }
            if clamped_lsa > 1.0f32 {
                clamped_lsa = 1.0f32;
            }
            g = (p_bin * clamped_lsa.ln() + (1.0f32 - p_bin) * ln_g_min).exp();
        } else {
            g = g_lsa;
        }
    }
    if g < g_min {
        g = g_min;
    }
    if g > 1.0f32 {
        g = 1.0f32;
    }
    g
}

/// Compute `10 * log10(max(pow / max(noi, eps), 1e-6))` safely on device.
#[device]
fn ratio_to_snr_db(pow: f32, noi: f32, eps: f32) -> f32 {
    let mut denom = noi;
    if denom < eps {
        denom = eps;
    }
    let mut ratio = pow / denom;
    if ratio < 1e-6f32 {
        ratio = 1e-6f32;
    }
    ratio.ln() * 4.342944819032518f32
}

/// 4-way subgroup `plane_sum` workgroup reduction (`rocm | metal` island arm).
#[device]
fn reduce4_plane(
    s_red: &mut SharedMemory<f32>,
    s_out: &mut SharedMemory<f32>,
    out_off: usize,
    #[comptime] nt: usize,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
) {
    let w0 = plane_sum(v0);
    let w1 = plane_sum(v1);
    let w2 = plane_sum(v2);
    let w3 = plane_sum(v3);
    let nwarps = CUBE_DIM / PLANE_DIM;
    if UNIT_POS % PLANE_DIM == 0 {
        let wid = (UNIT_POS / PLANE_DIM) as usize;
        s_red[wid] = w0;
        s_red[nt + wid] = w1;
        s_red[2 * nt + wid] = w2;
        s_red[3 * nt + wid] = w3;
    }
    sync_cube();
    let lane = UNIT_POS % PLANE_DIM;
    let mut r0 = 0.0f32;
    let mut r1 = 0.0f32;
    let mut r2 = 0.0f32;
    let mut r3 = 0.0f32;
    if lane < nwarps {
        let l = lane as usize;
        r0 = s_red[l];
        r1 = s_red[nt + l];
        r2 = s_red[2 * nt + l];
        r3 = s_red[3 * nt + l];
    }
    let t0 = plane_sum(r0);
    let t1 = plane_sum(r1);
    let t2 = plane_sum(r2);
    let t3 = plane_sum(r3);
    if UNIT_POS == 0 {
        s_out[out_off] = t0;
        s_out[out_off + 1] = t1;
        s_out[out_off + 2] = t2;
        s_out[out_off + 3] = t3;
    }
    sync_cube();
}

/// 4-way portable shared-memory tree reduction (`default` island arm: CUDA / Vulkan / WGSL).
#[device]
fn reduce4_tree(
    s_red: &mut SharedMemory<f32>,
    s_out: &mut SharedMemory<f32>,
    out_off: usize,
    #[comptime] nt: usize,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
) {
    let t = UNIT_POS as usize;
    s_red[t] = v0;
    s_red[nt + t] = v1;
    s_red[2 * nt + t] = v2;
    s_red[3 * nt + t] = v3;
    sync_cube();
    let mut stride = CUBE_DIM / 2;
    while stride > 0 {
        if UNIT_POS < stride {
            let o = (UNIT_POS + stride) as usize;
            s_red[t] += s_red[o];
            s_red[nt + t] += s_red[nt + o];
            s_red[2 * nt + t] += s_red[2 * nt + o];
            s_red[3 * nt + t] += s_red[3 * nt + o];
        }
        sync_cube();
        stride /= 2;
    }
    if UNIT_POS == 0 {
        s_out[out_off] = s_red[0];
        s_out[out_off + 1] = s_red[nt];
        s_out[out_off + 2] = s_red[2 * nt];
        s_out[out_off + 3] = s_red[3 * nt];
    }
    sync_cube();
}

/// Portable 1-thread-per-frame spectral fan-noise suppressor + multi-band VAD (CPU + fallback).
///
/// Bindings (7 explicit buffers -> WebGPU `max_bindings = 8` safe):
/// - `frames`: `[n_frames, n_fft]`
/// - `window`: `[n_fft]`
/// - `noise_psd`: `[n_bins]` (when `frames_per_stream == 0`) or `[n_streams, n_bins]`
/// - `denoised_frames`: `[n_frames, n_fft]`
/// - `vad_out`: `[n_frames, 8]`
/// - `params`: `[g_min, over_sub, xi_h1_ratio, ln_1_xi_h1, vad_threshold, eps, sample_rate_hz]`
/// - `meta`: `[n_frames, n_fft, gain_mode, frames_per_stream]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn audio_spectral_denoise_vad<F: Float>(
    frames: &Array<F>,
    window: &Array<F>,
    noise_psd: &Array<F>,
    denoised_frames: &mut Array<F>,
    vad_out: &mut Array<f32>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_fft: usize,
) {
    let n_frames = meta[0] as usize;
    let n_fft_u32 = meta[1];
    let n_fft = n_fft_u32 as usize;
    let gain_mode = meta[2];
    let fps = meta[3] as usize;

    let g_min = params[0];
    let over_sub = params[1];
    let xi_h1_ratio = params[2];
    let ln_1_xi_h1 = params[3];
    let vad_thresh = params[4];
    let eps = params[5];
    let sr = params[6];

    let frame = ABSOLUTE_POS;
    if frame < n_frames {
        let n_bins = n_fft / 2 + 1;
        let n_fft_f = f32::cast_from(n_fft_u32);
        let fbase = frame * n_fft;
        let mut stream = 0usize;
        if fps > 0usize {
            stream = frame / fps;
        }
        let nbase = stream * n_bins;
        let ln_g_min = g_min.ln();

        let mut win_buf = Array::<f32>::new(max_fft);
        let mut cos_tbl = Array::<f32>::new(max_fft);
        let mut sin_tbl = Array::<f32>::new(max_fft);
        let mut re_buf = Array::<f32>::new(max_fft);
        let mut im_buf = Array::<f32>::new(max_fft);

        for k in 0..n_fft {
            let angle = 6.283185307179586f32 * f32::cast_from(k as u32) / n_fft_f;
            cos_tbl[k] = angle.cos();
            sin_tbl[k] = angle.sin();
            win_buf[k] = f32::cast_from(frames[fbase + k]) * f32::cast_from(window[k]);
        }

        let mut b0_pow = 0.0f32;
        let mut b0_noi = 0.0f32;
        let mut b1_pow = 0.0f32;
        let mut b1_noi = 0.0f32;
        let mut b1_llr = 0.0f32;
        let mut b1_cnt = 0.0f32;
        let mut b2_pow = 0.0f32;
        let mut b2_noi = 0.0f32;
        let mut b2_llr = 0.0f32;
        let mut b2_cnt = 0.0f32;
        let mut b3_pow = 0.0f32;
        let mut b3_noi = 0.0f32;
        let mut b3_llr = 0.0f32;
        let mut b3_cnt = 0.0f32;
        let mut sp_gain = 0.0f32;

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
            let mut n_psd = f32::cast_from(noise_psd[nbase + b]);
            if n_psd < eps {
                n_psd = eps;
            }
            let gamma = pwr / n_psd;
            let mut llr = gamma * xi_h1_ratio - ln_1_xi_h1;
            if llr < -4.0f32 {
                llr = -4.0f32;
            }
            if llr > 12.0f32 {
                llr = 12.0f32;
            }
            let p_bin = 1.0f32 / (1.0f32 + (-llr).exp());
            let g = compute_bin_gain(gamma, over_sub, g_min, ln_g_min, p_bin, gain_mode);
            re_buf[b] = re * g;
            im_buf[b] = im * g;

            let freq = f32::cast_from(b as u32) * sr / n_fft_f;
            if freq < 300.0f32 {
                b0_pow += pwr;
                b0_noi += n_psd;
            } else if freq < 1000.0f32 {
                b1_pow += pwr;
                b1_noi += n_psd;
                b1_llr += llr;
                b1_cnt += 1.0f32;
                sp_gain += g;
            } else if freq < 3400.0f32 {
                b2_pow += pwr;
                b2_noi += n_psd;
                b2_llr += llr;
                b2_cnt += 1.0f32;
                sp_gain += g;
            } else {
                b3_pow += pwr;
                b3_noi += n_psd;
                b3_llr += llr;
                b3_cnt += 1.0f32;
            }
        }

        let inv_n = 1.0f32 / n_fft_f;
        let is_even = (n_fft_u32 & 1u32) == 0u32;
        let mut last_double = n_bins;
        if is_even {
            last_double = n_bins - 1;
        }
        for n in 0..n_fft {
            let mut acc = re_buf[0];
            let mut idx = n;
            for b in 1..last_double {
                acc += 2.0f32 * (re_buf[b] * cos_tbl[idx] - im_buf[b] * sin_tbl[idx]);
                idx += n;
                if idx >= n_fft {
                    idx -= n_fft;
                }
            }
            if is_even {
                let nyq = re_buf[n_bins - 1];
                if ((n as u32) & 1u32) == 0u32 {
                    acc += nyq;
                } else {
                    acc -= nyq;
                }
            }
            denoised_frames[fbase + n] = F::cast_from(acc * inv_n);
        }

        let mut c1 = b1_cnt;
        let mut c2 = b2_cnt;
        let mut c3 = b3_cnt;
        if c1 < 1.0f32 {
            c1 = 1.0f32;
        }
        if c2 < 1.0f32 {
            c2 = 1.0f32;
        }
        if c3 < 1.0f32 {
            c3 = 1.0f32;
        }
        let mut sp_cnt = b1_cnt + b2_cnt;
        if sp_cnt < 1.0f32 {
            sp_cnt = 1.0f32;
        }
        let p1 = 1.0f32 / (1.0f32 + (-(b1_llr / c1)).exp());
        let p2 = 1.0f32 / (1.0f32 + (-(b2_llr / c2)).exp());
        let p3 = 1.0f32 / (1.0f32 + (-(b3_llr / c3)).exp());
        let speech_prob = 0.45f32 * p1 + 0.45f32 * p2 + 0.10f32 * p3;
        let mut vad_flag = 0.0f32;
        if speech_prob >= vad_thresh {
            vad_flag = 1.0f32;
        }
        let vbase = frame * 8usize;
        vad_out[vbase] = speech_prob;
        vad_out[vbase + 1] = vad_flag;
        vad_out[vbase + 2] = ratio_to_snr_db(b1_pow + b2_pow, b1_noi + b2_noi, eps);
        vad_out[vbase + 3] = sp_gain / sp_cnt;
        vad_out[vbase + 4] = ratio_to_snr_db(b0_pow, b0_noi, eps);
        vad_out[vbase + 5] = ratio_to_snr_db(b1_pow, b1_noi, eps);
        vad_out[vbase + 6] = ratio_to_snr_db(b2_pow, b2_noi, eps);
        vad_out[vbase + 7] = ratio_to_snr_db(b3_pow, b3_noi, eps);
    }
}

/// Cooperative workgroup-per-frame fused GPU spectral fan-noise suppressor + multi-band VAD
/// (`Grid::Static(n_frames, 1, 1)`).
///
/// Uses O(N log N) radix-2 DIT FFT + DIF IFFT in shared memory when `n_fft` is a power of 2
/// (`128`/`256`/`512`) and exact general-N DFT/IDFT otherwise (e.g., `400`). Shared memory is
/// `12,352 B` at `max_fft = 512, nt = 128` (< `16 KiB` WebGPU minimum ceiling).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn audio_spectral_denoise_vad_blk<F: Float>(
    frames: &Array<F>,
    window: &Array<F>,
    noise_psd: &Array<F>,
    denoised_frames: &mut Array<F>,
    vad_out: &mut Array<f32>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_fft: usize,
    #[comptime] nt: usize,
    #[comptime] tgt: Target,
) {
    let frame = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let n_fft_u32 = meta[1];
    let n_fft = n_fft_u32 as usize;
    let gain_mode = meta[2];
    let fps = meta[3] as usize;

    let g_min = params[0];
    let over_sub = params[1];
    let xi_h1_ratio = params[2];
    let ln_1_xi_h1 = params[3];
    let vad_thresh = params[4];
    let eps = params[5];
    let sr = params[6];

    let n_bins = n_fft / 2 + 1;
    let n_fft_f = f32::cast_from(n_fft_u32);
    let fbase = frame * n_fft;
    let mut stream = 0usize;
    if fps > 0usize {
        stream = frame / fps;
    }
    let nbase = stream * n_bins;
    let ln_g_min = g_min.ln();

    let is_pow2 = (n_fft_u32 & (n_fft_u32 - 1u32)) == 0u32;
    let mut log2_n = 0u32;
    if is_pow2 {
        let mut tmp = n_fft_u32;
        while tmp > 1u32 {
            tmp >>= 1u32;
            log2_n += 1u32;
        }
    }

    let mut s_win = SharedMemory::<f32>::new(max_fft);
    let mut s_re = SharedMemory::<f32>::new(max_fft);
    let mut s_im = SharedMemory::<f32>::new(max_fft);
    let mut s_cos = SharedMemory::<f32>::new(max_fft);
    let mut s_sin = SharedMemory::<f32>::new(max_fft);
    let mut s_red = SharedMemory::<f32>::new(4 * nt);
    let mut s_out = SharedMemory::<f32>::new(16usize);

    // Stage 1: Hann-windowed frame load + twiddle table population.
    let mut k = t;
    while k < n_fft {
        let angle = 6.283185307179586f32 * f32::cast_from(k as u32) / n_fft_f;
        s_cos[k] = angle.cos();
        s_sin[k] = angle.sin();
        s_win[k] = f32::cast_from(frames[fbase + k]) * f32::cast_from(window[k]);
        k += step;
    }
    sync_cube();

    // Stage 2: Forward STFT (radix-2 DIT FFT for pow2 n_fft, exact general-N DFT otherwise).
    if is_pow2 {
        let mut k2 = t;
        while k2 < n_fft {
            let rev = bit_reverse_u32(k2 as u32, log2_n) as usize;
            s_re[rev] = s_win[k2];
            s_im[rev] = 0.0f32;
            k2 += step;
        }
        sync_cube();

        let half_n = n_fft / 2;
        let mut stage = 0u32;
        while stage < log2_n {
            let half_m = (1u32 << stage) as usize;
            let m = half_m * 2;
            let tw_stride = n_fft / m;
            let mask = (half_m as u32) - 1u32;
            let mut bf = t;
            while bf < half_n {
                let bf_u = bf as u32;
                let j = (bf_u & mask) as usize;
                let grp = (bf_u >> stage) as usize;
                let i0 = grp * m + j;
                let i1 = i0 + half_m;
                let tw_idx = j * tw_stride;
                let wr = s_cos[tw_idx];
                let wi = -s_sin[tw_idx];
                let ar = s_re[i0];
                let ai = s_im[i0];
                let br = s_re[i1];
                let bi = s_im[i1];
                let tr = br * wr - bi * wi;
                let ti = br * wi + bi * wr;
                s_re[i0] = ar + tr;
                s_im[i0] = ai + ti;
                s_re[i1] = ar - tr;
                s_im[i1] = ai - ti;
                bf += step;
            }
            sync_cube();
            stage += 1u32;
        }
    } else {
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
            s_re[b] = re;
            s_im[b] = im;
            b += step;
        }
        sync_cube();
    }

    // Stage 3: Wiener / MMSE-LSA / OM-LSA spectral gain + 4-band SPP/SNR accumulation.
    let mut b0_pow = 0.0f32;
    let mut b0_noi = 0.0f32;
    let mut b1_pow = 0.0f32;
    let mut b1_noi = 0.0f32;
    let mut b1_llr = 0.0f32;
    let mut b1_cnt = 0.0f32;
    let mut b2_pow = 0.0f32;
    let mut b2_noi = 0.0f32;
    let mut b2_llr = 0.0f32;
    let mut b2_cnt = 0.0f32;
    let mut b3_pow = 0.0f32;
    let mut b3_noi = 0.0f32;
    let mut b3_llr = 0.0f32;
    let mut b3_cnt = 0.0f32;
    let mut sp_gain = 0.0f32;

    let mut b = t;
    while b < n_bins {
        let re = s_re[b];
        let im = s_im[b];
        let pwr = re * re + im * im;
        let mut n_psd = f32::cast_from(noise_psd[nbase + b]);
        if n_psd < eps {
            n_psd = eps;
        }
        let gamma = pwr / n_psd;
        let mut llr = gamma * xi_h1_ratio - ln_1_xi_h1;
        if llr < -4.0f32 {
            llr = -4.0f32;
        }
        if llr > 12.0f32 {
            llr = 12.0f32;
        }
        let p_bin = 1.0f32 / (1.0f32 + (-llr).exp());
        let g = compute_bin_gain(gamma, over_sub, g_min, ln_g_min, p_bin, gain_mode);
        let cre = re * g;
        let cim = im * g;
        s_re[b] = cre;
        s_im[b] = cim;
        if is_pow2 {
            if b == 0usize || b == n_bins - 1usize {
                s_im[b] = 0.0f32;
            } else {
                s_re[n_fft - b] = cre;
                s_im[n_fft - b] = -cim;
            }
        }

        let freq = f32::cast_from(b as u32) * sr / n_fft_f;
        if freq < 300.0f32 {
            b0_pow += pwr;
            b0_noi += n_psd;
        } else if freq < 1000.0f32 {
            b1_pow += pwr;
            b1_noi += n_psd;
            b1_llr += llr;
            b1_cnt += 1.0f32;
            sp_gain += g;
        } else if freq < 3400.0f32 {
            b2_pow += pwr;
            b2_noi += n_psd;
            b2_llr += llr;
            b2_cnt += 1.0f32;
            sp_gain += g;
        } else {
            b3_pow += pwr;
            b3_noi += n_psd;
            b3_llr += llr;
            b3_cnt += 1.0f32;
        }
        b += step;
    }
    sync_cube();

    island! {
        rocm | metal => {
            reduce4_plane(&mut s_red, &mut s_out, 0, nt, b0_pow, b0_noi, b1_pow, b1_noi);
            reduce4_plane(&mut s_red, &mut s_out, 4, nt, b2_pow, b2_noi, b3_pow, b3_noi);
            reduce4_plane(&mut s_red, &mut s_out, 8, nt, b1_llr, b2_llr, b3_llr, sp_gain);
            reduce4_plane(&mut s_red, &mut s_out, 12, nt, b1_cnt, b2_cnt, b3_cnt, 0.0f32);
        }
        default => {
            reduce4_tree(&mut s_red, &mut s_out, 0, nt, b0_pow, b0_noi, b1_pow, b1_noi);
            reduce4_tree(&mut s_red, &mut s_out, 4, nt, b2_pow, b2_noi, b3_pow, b3_noi);
            reduce4_tree(&mut s_red, &mut s_out, 8, nt, b1_llr, b2_llr, b3_llr, sp_gain);
            reduce4_tree(&mut s_red, &mut s_out, 12, nt, b1_cnt, b2_cnt, b3_cnt, 0.0f32);
        }
    };

    if t == 0usize {
        let tb0_pow = s_out[0];
        let tb0_noi = s_out[1];
        let tb1_pow = s_out[2];
        let tb1_noi = s_out[3];
        let tb2_pow = s_out[4];
        let tb2_noi = s_out[5];
        let tb3_pow = s_out[6];
        let tb3_noi = s_out[7];
        let tb1_llr = s_out[8];
        let tb2_llr = s_out[9];
        let tb3_llr = s_out[10];
        let tsp_gain = s_out[11];
        let mut tc1 = s_out[12];
        let mut tc2 = s_out[13];
        let mut tc3 = s_out[14];
        if tc1 < 1.0f32 {
            tc1 = 1.0f32;
        }
        if tc2 < 1.0f32 {
            tc2 = 1.0f32;
        }
        if tc3 < 1.0f32 {
            tc3 = 1.0f32;
        }
        let p1 = 1.0f32 / (1.0f32 + (-(tb1_llr / tc1)).exp());
        let p2 = 1.0f32 / (1.0f32 + (-(tb2_llr / tc2)).exp());
        let p3 = 1.0f32 / (1.0f32 + (-(tb3_llr / tc3)).exp());
        let speech_prob = 0.45f32 * p1 + 0.45f32 * p2 + 0.10f32 * p3;
        let mut vad_flag = 0.0f32;
        if speech_prob >= vad_thresh {
            vad_flag = 1.0f32;
        }
        let mut sp_cnt = s_out[12] + s_out[13];
        if sp_cnt < 1.0f32 {
            sp_cnt = 1.0f32;
        }
        let vbase = frame * 8usize;
        vad_out[vbase] = speech_prob;
        vad_out[vbase + 1] = vad_flag;
        vad_out[vbase + 2] = ratio_to_snr_db(tb1_pow + tb2_pow, tb1_noi + tb2_noi, eps);
        vad_out[vbase + 3] = tsp_gain / sp_cnt;
        vad_out[vbase + 4] = ratio_to_snr_db(tb0_pow, tb0_noi, eps);
        vad_out[vbase + 5] = ratio_to_snr_db(tb1_pow, tb1_noi, eps);
        vad_out[vbase + 6] = ratio_to_snr_db(tb2_pow, tb2_noi, eps);
        vad_out[vbase + 7] = ratio_to_snr_db(tb3_pow, tb3_noi, eps);
    }

    // Stage 4: Inverse STFT (radix-2 DIF IFFT for pow2 n_fft, exact general-N IDFT otherwise).
    let inv_n = 1.0f32 / n_fft_f;
    if is_pow2 {
        let half_n = n_fft / 2;
        let mut s_rem = log2_n;
        while s_rem > 0u32 {
            let shift = s_rem - 1u32;
            let half_m = (1u32 << shift) as usize;
            let m = half_m * 2;
            let tw_stride = n_fft / m;
            let mask = (half_m as u32) - 1u32;
            let mut bf = t;
            while bf < half_n {
                let bf_u = bf as u32;
                let j = (bf_u & mask) as usize;
                let grp = (bf_u >> shift) as usize;
                let i0 = grp * m + j;
                let i1 = i0 + half_m;
                let tw_idx = j * tw_stride;
                let wr = s_cos[tw_idx];
                let wi = s_sin[tw_idx];
                let ar = s_re[i0];
                let ai = s_im[i0];
                let br = s_re[i1];
                let bi = s_im[i1];
                let dr = ar - br;
                let di = ai - bi;
                s_re[i0] = ar + br;
                s_im[i0] = ai + bi;
                s_re[i1] = dr * wr - di * wi;
                s_im[i1] = dr * wi + di * wr;
                bf += step;
            }
            sync_cube();
            s_rem -= 1u32;
        }
        let mut k3 = t;
        while k3 < n_fft {
            let rev = bit_reverse_u32(k3 as u32, log2_n) as usize;
            denoised_frames[fbase + k3] = F::cast_from(s_re[rev] * inv_n);
            k3 += step;
        }
    } else {
        let is_even = (n_fft_u32 & 1u32) == 0u32;
        let mut last_double = n_bins;
        if is_even {
            last_double = n_bins - 1;
        }
        let mut n = t;
        while n < n_fft {
            let mut acc = s_re[0];
            let mut idx = n;
            for b2 in 1..last_double {
                acc += 2.0f32 * (s_re[b2] * s_cos[idx] - s_im[b2] * s_sin[idx]);
                idx += n;
                if idx >= n_fft {
                    idx -= n_fft;
                }
            }
            if is_even {
                let nyq = s_re[n_bins - 1];
                if ((n as u32) & 1u32) == 0u32 {
                    acc += nyq;
                } else {
                    acc -= nyq;
                }
            }
            denoised_frames[fbase + n] = F::cast_from(acc * inv_n);
            n += step;
        }
    }
}

/// Shared memory bytes used by [`audio_spectral_denoise_vad_blk`].
/// At `max_fft = 512, nt = 128`: `(5 * 512 + 4 * 128 + 16) * 4 = 12,352 B` (< `16 KiB` WebGPU).
#[inline]
pub const fn audio_spectral_denoise_vad_blk_shared_bytes(max_fft: usize, nt: usize) -> usize {
    (5 * max_fft + 4 * nt + 16) * std::mem::size_of::<f32>()
}
