//! Batched On-GPU 256-Tap NLMS Adaptive Echo Canceller + Double-Talk Detector (DTD) DSL kernels.
//!
//! Completes the 100% GPU-resident full-duplex voice front-end alongside
//! [`crate::audio_denoise::audio_spectral_denoise_vad`] and
//! [`crate::audio::audio_stft_mel_db`] (`NLMS AEC -> Spectral Denoise + VAD -> Mel STFT`) across
//! all 18 [`crate::target::TargetProfile`]s (Apple Metal M-series, NVIDIA CUDA `sm_80`/`sm_90`/
//! `sm_121`, AMD ROCm/HIP `gfx1151` Strix Halo / RDNA3 / RDNA4 / `gfx942` CDNA, Vulkan SPIR-V,
//! Intel Arc, PS5/Xbox DX12, WebGPU min-spec, and CPU):
//!
//! - **Batched over `S` concurrent voice streams** (`Grid::Static(n_streams, 1, 1)`), each
//!   processing a `10 ms` hop (`160` samples @ `16 kHz`) through an `L = 256`-tap (`16.0 ms` tail)
//!   Normalized Least-Mean-Squares (NLMS) adaptive FIR filter with step size `mu`, regularization
//!   `eps`, optional leakage, and Geigel / Energy-Ratio / Hybrid double-talk weight freeze.
//! - **In-place GPU weight updates**: loads `weights[s, 0..L]` once into SRAM, runs sample-exact
//!   NLMS + DTD across the entire hop with zero global DRAM round-trips inside the sample loop,
//!   writes echo-cancelled microphone frames `out_err[s, 0..n_samples]`, stores updated
//!   `weights[s, 0..L]` back in-place, and emits 8 per-stream diagnostics (`stats_out[s, 0..8]`).
//! - **Zero-barrier single-plane fast path**: on Metal / CUDA / ROCm RDNA (`nt = 32`) and ROCm
//!   CDNA (`nt = 64`), `CUBE_DIM <= PLANE_DIM`, so all per-sample dot/energy/max reductions run
//!   directly via hardware `plane_sum` / `plane_max` (`simd_sum`/`simd_max`, `__shfl_xor`) with
//!   **zero `sync_cube()` barriers inside the 160-sample inner loop**!
//! - **WebGPU min-spec safe**: strictly `7` explicit storage bindings (`max_bindings = 8` safe)
//!   and `4,480 B`–`5,632 B` (`4.38–5.50 KiB`) shared memory at `max_taps = 256, max_hop = 256`
//!   (< `16 KiB` WebGPU ceiling).

use crate::prelude::*;

#[path = "audio_aec_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "audio_aec_tests.rs"]
mod audio_aec_tests;

/// Number of `f32` diagnostic metrics emitted per stream into `stats_out: [n_streams, 8]`.
pub const AUDIO_AEC_STATS_STRIDE: usize = 8;

/// Default maximum adaptive filter taps (`256` = `16.0 ms` acoustic tail at `16 kHz`).
pub const AUDIO_AEC_DEFAULT_MAX_TAPS: usize = 256;

/// Default maximum chunk hop staged in shared memory (`256` >= `160` 10 ms hop @ `16 kHz`).
pub const AUDIO_AEC_DEFAULT_MAX_HOP: usize = 256;

/// Double-talk detector (DTD) freeze law fused into [`audio_aec_nlms`] / [`audio_aec_nlms_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AudioAecDtdMode {
    /// Disable automatic DTD (only freezes when far-end energy is silent or `freeze_flag != 0`).
    Off = 0,
    /// Classic Geigel peak-amplitude DTD: freeze when `|d[n]| > c * max_k |x[n-k]|` (+ hangover).
    Geigel = 1,
    /// Smoothed energy-ratio DTD: freeze when `ema(d^2) > c^2 * mean(x[n-k]^2)` (+ hangover).
    EnergyRatio = 2,
    /// Hybrid Geigel + Energy-Ratio DTD (canonical default for full-duplex room acoustics).
    HybridGeigelEnergy = 3,
}

/// Decoded per-stream telemetry written by [`audio_aec_nlms`] / [`audio_aec_nlms_blk`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioAecStats {
    pub erle_db: f32,
    pub dtd_freeze_ratio: f32,
    pub dtd_active: bool,
    pub near_power: f32,
    pub err_power: f32,
    pub far_power: f32,
    pub echo_power: f32,
    pub weight_norm_sq: f32,
}

impl AudioAecStats {
    /// Unpack one stream slice (`len >= AUDIO_AEC_STATS_STRIDE`) from `stats_out`.
    pub fn from_slice(s: &[f32]) -> Self {
        Self {
            erle_db: s[0],
            dtd_freeze_ratio: s[1],
            dtd_active: s[2] >= 0.5,
            near_power: s[3],
            err_power: s[4],
            far_power: s[5],
            echo_power: s[6],
            weight_norm_sq: s[7],
        }
    }
}

/// Host configuration for batched on-GPU NLMS acoustic echo cancellation + DTD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioAecConfig {
    pub sample_rate: usize,
    pub hop_length: usize,
    pub n_taps: usize,
    /// Normalized LMS step size `mu` (stable in `(0, 2)`; canonical `0.5..0.75`).
    pub mu: f32,
    /// Regularization floor `eps` added to `||x||_2^2` in NLMS denominator.
    pub eps: f32,
    /// Amplitude ratio threshold `c` for Geigel (`|d| > c * max|x|`) and Energy-Ratio
    /// (`ema(d^2) > c^2 * mean(x^2)`). Canonical `0.707` (`-3 dB` ERL margin).
    pub dtd_threshold: f32,
    /// Optional leaky-NLMS factor (`0.0` = pure NLMS with zero steady-state bias).
    pub leakage: f32,
    /// Minimum far-end tap-window energy `||x||_2^2` required before adapting weights.
    pub far_energy_thresh: f32,
    /// DTD freeze hangover duration in samples (bridges speech zero-crossings cleanly).
    pub dtd_hangover_samples: u32,
    pub dtd_mode: AudioAecDtdMode,
    /// Global manual freeze override (`true` freezes weight updates for all streams).
    pub force_freeze: bool,
}

impl AudioAecConfig {
    /// Canonical `16 kHz` 10 ms hop (`160` samples), `256`-tap (`16 ms`) NLMS + Hybrid DTD config.
    /// Uses ITU-T G.168 `-6 dB` (`0.50`) Geigel / Energy-Ratio threshold with `8 ms` (`128`-sample)
    /// hangover bridging low-pitch vocal glottal cycles.
    pub const fn voice_16k_256tap() -> Self {
        Self {
            sample_rate: 16_000,
            hop_length: 160,
            n_taps: 256,
            mu: 0.35,
            eps: 1e-4,
            dtd_threshold: 0.50,
            leakage: 0.0,
            far_energy_thresh: 1e-4,
            dtd_hangover_samples: 128,
            dtd_mode: AudioAecDtdMode::HybridGeigelEnergy,
            force_freeze: false,
        }
    }

    /// Geigel-only DTD preset (`16 kHz`, `160`-sample hop, `256` taps).
    pub const fn voice_16k_geigel() -> Self {
        Self {
            dtd_mode: AudioAecDtdMode::Geigel,
            ..Self::voice_16k_256tap()
        }
    }

    /// Energy-ratio-only DTD preset (`16 kHz`, `160`-sample hop, `256` taps).
    pub const fn voice_16k_energy_ratio() -> Self {
        Self {
            dtd_mode: AudioAecDtdMode::EnergyRatio,
            ..Self::voice_16k_256tap()
        }
    }
}

/// Safe `10 * log10(max(num / max(den, eps), 1e-6))` helper on device.
#[device]
fn aec_ratio_db(num: f32, den: f32, eps: f32) -> f32 {
    let mut denom = den;
    if denom < eps {
        denom = eps;
    }
    let mut ratio = num / denom;
    if ratio < 1e-6f32 {
        ratio = 1e-6f32;
    }
    ratio.ln() * 4.342944819032518f32
}

/// Single-scalar subgroup reduction (`cuda | rocm | metal` island arm).
#[device]
fn aec_reduce1_plane(s_red: &mut SharedMemory<f32>, #[comptime] nt: usize, v: f32) -> f32 {
    if nt <= 32usize {
        plane_sum(v)
    } else if CUBE_DIM <= PLANE_DIM {
        plane_sum(v)
    } else {
        let wv = plane_sum(v);
        let nwarps = CUBE_DIM / PLANE_DIM;
        if UNIT_POS % PLANE_DIM == 0 {
            s_red[(UNIT_POS / PLANE_DIM) as usize] = wv;
        }
        sync_cube();
        let lane = UNIT_POS % PLANE_DIM;
        let mut r = 0.0f32;
        if lane < nwarps {
            r = s_red[lane as usize];
        }
        let out = plane_sum(r);
        sync_cube();
        out
    }
}

/// Single-scalar portable shared-memory tree reduction (`default` island arm).
#[device]
fn aec_reduce1_tree(s_red: &mut SharedMemory<f32>, v: f32) -> f32 {
    let t = UNIT_POS as usize;
    s_red[t] = v;
    sync_cube();
    let mut stride = CUBE_DIM / 2;
    while stride > 0 {
        if UNIT_POS < stride {
            let o = (UNIT_POS + stride) as usize;
            s_red[t] += s_red[o];
        }
        sync_cube();
        stride /= 2;
    }
    let tot = s_red[0];
    sync_cube();
    tot
}

/// Fused 3-way subgroup reduction `(sum(dot), sum(x^2), max(|x|))` (`cuda | rocm | metal`).
///
/// When `nt <= 32` (comptime on Metal/CUDA/RDNA) or `CUBE_DIM <= PLANE_DIM` (CDNA wave64),
/// executes in 3 hardware subgroup shuffles with **zero `sync_cube()` barriers and zero
/// shared-memory accesses**.
#[device]
fn aec_reduce3_plane(
    s_red: &mut SharedMemory<f32>,
    #[comptime] nt: usize,
    p_dot: f32,
    p_en: f32,
    p_max: f32,
) -> (f32, f32, f32) {
    if nt <= 32usize {
        (plane_sum(p_dot), plane_sum(p_en), plane_max(p_max))
    } else if CUBE_DIM <= PLANE_DIM {
        (plane_sum(p_dot), plane_sum(p_en), plane_max(p_max))
    } else {
        let w_dot = plane_sum(p_dot);
        let w_en = plane_sum(p_en);
        let w_max = plane_max(p_max);
        let nwarps = CUBE_DIM / PLANE_DIM;
        if UNIT_POS % PLANE_DIM == 0 {
            let wid = (UNIT_POS / PLANE_DIM) as usize;
            s_red[wid] = w_dot;
            s_red[nt + wid] = w_en;
            s_red[2 * nt + wid] = w_max;
        }
        sync_cube();
        let lane = UNIT_POS % PLANE_DIM;
        let mut v_dot = 0.0f32;
        let mut v_en = 0.0f32;
        let mut v_max = 0.0f32;
        if lane < nwarps {
            let l = lane as usize;
            v_dot = s_red[l];
            v_en = s_red[nt + l];
            v_max = s_red[2 * nt + l];
        }
        let r_dot = plane_sum(v_dot);
        let r_en = plane_sum(v_en);
        let r_max = plane_max(v_max);
        sync_cube();
        (r_dot, r_en, r_max)
    }
}

/// Fused 3-way portable shared-memory tree reduction (`default` island arm: Vulkan / WGSL).
#[device]
fn aec_reduce3_tree(
    s_red: &mut SharedMemory<f32>,
    #[comptime] nt: usize,
    p_dot: f32,
    p_en: f32,
    p_max: f32,
) -> (f32, f32, f32) {
    let t = UNIT_POS as usize;
    s_red[t] = p_dot;
    s_red[nt + t] = p_en;
    s_red[2 * nt + t] = p_max;
    sync_cube();
    let mut stride = CUBE_DIM / 2;
    while stride > 0 {
        if UNIT_POS < stride {
            let o = (UNIT_POS + stride) as usize;
            s_red[t] += s_red[o];
            s_red[nt + t] += s_red[nt + o];
            let mx_o = s_red[2 * nt + o];
            if mx_o > s_red[2 * nt + t] {
                s_red[2 * nt + t] = mx_o;
            }
        }
        sync_cube();
        stride /= 2;
    }
    let r_dot = s_red[0];
    let r_en = s_red[nt];
    let r_max = s_red[2 * nt];
    sync_cube();
    (r_dot, r_en, r_max)
}

/// Evaluate whether double-talk is active on the current sample and return `(trigger, next_hang)`.
#[device]
fn aec_eval_dtd(
    d_abs: f32,
    ema_d: f32,
    x_energy: f32,
    x_max: f32,
    inv_taps: f32,
    dtd_thresh: f32,
    dtd_thresh_sq: f32,
    dtd_mode: u32,
    hang_init: u32,
    hang_rem: u32,
) -> (u32, u32) {
    let mut trig = u32::new(0i64);
    if dtd_mode == 1u32 || dtd_mode == 3u32 {
        if d_abs > dtd_thresh * x_max + 1e-6f32 {
            trig = u32::new(1i64);
        }
    }
    if dtd_mode == 2u32 || dtd_mode == 3u32 {
        let p_x = x_energy * inv_taps;
        if ema_d > dtd_thresh_sq * p_x + 1e-8f32 {
            trig = u32::new(1i64);
        }
    }
    let mut next_hang = hang_rem;
    let mut frozen = u32::new(0i64);
    if trig != 0u32 {
        frozen = u32::new(1i64);
        next_hang = hang_init;
    } else if next_hang > 0u32 {
        frozen = u32::new(1i64);
        next_hang -= 1u32;
    }
    (frozen, next_hang)
}

/// Portable 1-thread-per-stream batched NLMS Acoustic Echo Canceller + DTD (CPU + fallback).
///
/// Bindings (`7` explicit storage buffers -> WebGPU `max_bindings = 8` safe):
/// - `far_end`: `[n_streams, far_stride]`
/// - `near_mic`: `[n_streams, io_stride]`
/// - `weights`: `[n_streams, n_taps]` (updated in-place!)
/// - `out_err`: `[n_streams, io_stride]`
/// - `stats_out`: `[n_streams, 8]`
/// - `params`: `[mu, eps, dtd_threshold, leakage, far_energy_thresh, dtd_hangover_samples]`
/// - `meta`: `[n_streams, n_samples, n_taps, far_stride, far_offset, io_stride, io_offset, dtd_mode, freeze_flag]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn audio_aec_nlms<F: Float>(
    far_end: &Array<F>,
    near_mic: &Array<F>,
    weights: &mut Array<F>,
    out_err: &mut Array<F>,
    stats_out: &mut Array<f32>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_taps: usize,
    #[comptime] max_hop: usize,
) {
    let n_streams = meta[0] as usize;
    let n_samples = meta[1] as usize;
    let n_taps = meta[2] as usize;
    let far_stride = meta[3] as usize;
    let far_offset = meta[4] as usize;
    let io_stride = meta[5] as usize;
    let io_offset = meta[6] as usize;
    let dtd_mode = meta[7];
    let freeze_flag = meta[8];

    let mu = params[0];
    let eps = params[1];
    let dtd_thresh = params[2];
    let leak = 1.0f32 - params[3];
    let far_en_thresh = params[4];
    let hang_init = u32::cast_from(params[5]);

    let s = ABSOLUTE_POS;
    if s < n_streams {
        let fbase = s * far_stride;
        let ibase = s * io_stride;
        let wbase = s * n_taps;
        let hist = n_taps - 1usize;
        let inv_taps = 1.0f32 / f32::cast_from(n_taps as u32);
        let dtd_thresh_sq = dtd_thresh * dtd_thresh;

        let mut w_loc = Array::<f32>::new(max_taps);
        for k in 0..n_taps {
            w_loc[k] = f32::cast_from(weights[wbase + k]);
        }

        let mut ema_d = 0.0f32;
        let mut hang_rem = u32::new(0i64);
        let mut near_acc = 0.0f32;
        let mut err_acc = 0.0f32;
        let mut far_acc = 0.0f32;
        let mut echo_acc = 0.0f32;
        let mut frozen_cnt = u32::new(0i64);

        let mut chunk_start = 0usize;
        while chunk_start < n_samples {
            let mut chunk_len = n_samples - chunk_start;
            if chunk_len > max_hop {
                chunk_len = max_hop;
            }
            if chunk_start == 0usize {
                let mut d_sum = 0.0f32;
                for m in 0..chunk_len {
                    let dv = f32::cast_from(near_mic[ibase + io_offset + m]);
                    d_sum += dv * dv;
                }
                ema_d = d_sum / f32::cast_from(chunk_len as u32);
            }
            for m in 0..chunk_len {
                let n = chunk_start + m;
                let fpos = far_offset + n;
                let d = f32::cast_from(near_mic[ibase + io_offset + n]);
                let x_cur = f32::cast_from(far_end[fbase + fpos]);

                let mut y_hat = 0.0f32;
                let mut x_en = 0.0f32;
                let mut x_max = 0.0f32;
                for k in 0..n_taps {
                    let mut xv = 0.0f32;
                    if fpos >= k {
                        xv = f32::cast_from(far_end[fbase + fpos - k]);
                    }
                    y_hat += w_loc[k] * xv;
                    x_en += xv * xv;
                    let xa = xv.abs();
                    if xa > x_max {
                        x_max = xa;
                    }
                }
                let e = d - y_hat;
                out_err[ibase + io_offset + n] = F::cast_from(e);

                ema_d = 0.975f32 * ema_d + 0.025f32 * (d * d);
                let (dtd_frozen, next_hang) = aec_eval_dtd(
                    d.abs(),
                    ema_d,
                    x_en,
                    x_max,
                    inv_taps,
                    dtd_thresh,
                    dtd_thresh_sq,
                    dtd_mode,
                    hang_init,
                    hang_rem,
                );
                hang_rem = next_hang;

                let mut adapt = u32::new(1i64);
                if freeze_flag != 0u32 || dtd_frozen != 0u32 {
                    adapt = u32::new(0i64);
                    frozen_cnt += 1u32;
                } else if x_en <= far_en_thresh {
                    adapt = u32::new(0i64);
                }
                if adapt != 0u32 {
                    let step_sc = (mu * e) / (x_en + eps);
                    for k in 0..n_taps {
                        let mut xv = 0.0f32;
                        if fpos >= k {
                            xv = f32::cast_from(far_end[fbase + fpos - k]);
                        }
                        w_loc[k] = leak * w_loc[k] + step_sc * xv;
                    }
                }

                near_acc += d * d;
                err_acc += e * e;
                far_acc += x_cur * x_cur;
                echo_acc += y_hat * y_hat;
            }
            chunk_start += chunk_len;
        }
        let _ = hist;

        let mut w_norm = 0.0f32;
        for k in 0..n_taps {
            let wv = w_loc[k];
            weights[wbase + k] = F::cast_from(wv);
            w_norm += wv * wv;
        }
        let inv_n = 1.0f32 / f32::cast_from(n_samples as u32);
        let near_pow = near_acc * inv_n;
        let err_pow = err_acc * inv_n;
        let freeze_ratio = f32::cast_from(frozen_cnt) * inv_n;
        let mut dtd_act = 0.0f32;
        if freeze_ratio >= 0.25f32 {
            dtd_act = 1.0f32;
        }
        let sbase = s * 8usize;
        stats_out[sbase] = aec_ratio_db(near_pow, err_pow, 1e-10f32);
        stats_out[sbase + 1] = freeze_ratio;
        stats_out[sbase + 2] = dtd_act;
        stats_out[sbase + 3] = near_pow;
        stats_out[sbase + 4] = err_pow;
        stats_out[sbase + 5] = far_acc * inv_n;
        stats_out[sbase + 6] = echo_acc * inv_n;
        stats_out[sbase + 7] = w_norm;
    }
}

/// Cooperative workgroup-per-stream batched 256-tap NLMS AEC + DTD GPU kernel
/// (`Grid::Static(n_streams, 1, 1)`).
///
/// Stages far-end window `s_x[max_taps + max_hop]`, near-end chunk `s_d[max_hop]`, and
/// echo-cancelled chunk `s_e[max_hop]` in shared memory while keeping adaptive weights in
/// thread-private registers (`4,480 B` at `max_taps=256, max_hop=256, nt=32`, strictly `< 16 KiB`
/// WebGPU ceiling across all 18 targets).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn audio_aec_nlms_blk<F: Float>(
    far_end: &Array<F>,
    near_mic: &Array<F>,
    weights: &mut Array<F>,
    out_err: &mut Array<F>,
    stats_out: &mut Array<f32>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_taps: usize,
    #[comptime] max_hop: usize,
    #[comptime] nt: usize,
    #[comptime] tgt: Target,
) {
    let s = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let step = CUBE_DIM as usize;

    let n_samples = meta[1] as usize;
    let n_taps = meta[2] as usize;
    let far_stride = meta[3] as usize;
    let far_offset = meta[4] as usize;
    let io_stride = meta[5] as usize;
    let io_offset = meta[6] as usize;
    let dtd_mode = meta[7];
    let freeze_flag = meta[8];

    let mu = params[0];
    let eps = params[1];
    let dtd_thresh = params[2];
    let leak = 1.0f32 - params[3];
    let far_en_thresh = params[4];
    let hang_init = u32::cast_from(params[5]);

    let fbase = s * far_stride;
    let ibase = s * io_stride;
    let wbase = s * n_taps;
    let hist = n_taps - 1usize;
    let inv_taps = 1.0f32 / f32::cast_from(n_taps as u32);
    let dtd_thresh_sq = dtd_thresh * dtd_thresh;

    let taps_per_thread = comptime!((max_taps + nt - 1) / nt);
    let mut w_reg = Array::<f32>::new(taps_per_thread);
    let mut x_reg = Array::<f32>::new(taps_per_thread);
    let mut s_x = SharedMemory::<f32>::new(max_taps + max_hop);
    let mut s_d = SharedMemory::<f32>::new(max_hop);
    let mut s_e = SharedMemory::<f32>::new(max_hop);
    let mut s_red = SharedMemory::<f32>::new(3 * nt);

    // Stage 0: Load adaptive weights into thread-private register array (0 SRAM weight traffic).
    #[unroll]
    for j in 0..taps_per_thread {
        let kw = t + j * nt;
        let mut wv = 0.0f32;
        if kw < n_taps {
            wv = f32::cast_from(weights[wbase + kw]);
        }
        w_reg[j] = wv;
    }

    let mut ema_d = 0.0f32;
    let mut hang_rem = u32::new(0i64);
    let mut near_acc = 0.0f32;
    let mut err_acc = 0.0f32;
    let mut far_acc = 0.0f32;
    let mut echo_acc = 0.0f32;
    let mut frozen_cnt = u32::new(0i64);

    let mut chunk_start = 0usize;
    while chunk_start < n_samples {
        let mut chunk_len = n_samples - chunk_start;
        if chunk_len > max_hop {
            chunk_len = max_hop;
        }
        let x_win_len = hist + chunk_len;
        let f_chunk_start = far_offset + chunk_start;

        // Stage 1: Coalesced load of far-end lookback+chunk into s_x and near-mic into s_d.
        let mut ix = t;
        while ix < x_win_len {
            let mut xv = 0.0f32;
            if f_chunk_start + ix >= hist {
                let src = f_chunk_start + ix - hist;
                xv = f32::cast_from(far_end[fbase + src]);
            }
            s_x[ix] = xv;
            ix += step;
        }
        let mut p_d_sq = 0.0f32;
        let mut id = t;
        while id < chunk_len {
            let dv = f32::cast_from(near_mic[ibase + io_offset + chunk_start + id]);
            s_d[id] = dv;
            p_d_sq += dv * dv;
            id += step;
        }
        sync_cube();

        if chunk_start == 0usize {
            let tot_d_sq = island! {
                cuda | rocm | metal => { aec_reduce1_plane(&mut s_red, nt, p_d_sq) }
                default => { aec_reduce1_tree(&mut s_red, p_d_sq) }
            };
            ema_d = tot_d_sq / f32::cast_from(chunk_len as u32);
        }

        // Stage 2: Comptime-unrolled register-resident 256-tap NLMS + DTD (1 s_x read/tap/sample).
        for m in 0..chunk_len {
            let x_pos = hist + m;
            let mut p_dot = 0.0f32;
            let mut p_en = 0.0f32;
            let mut p_max = 0.0f32;
            #[unroll]
            for j in 0..taps_per_thread {
                let k = t + j * nt;
                let mut xv = 0.0f32;
                if k < n_taps {
                    xv = s_x[x_pos - k];
                }
                x_reg[j] = xv;
                p_dot += w_reg[j] * xv;
                p_en += xv * xv;
                let xa = xv.abs();
                if xa > p_max {
                    p_max = xa;
                }
            }
            let (y_hat, x_en, x_max) = island! {
                cuda | rocm | metal => {
                    aec_reduce3_plane(&mut s_red, nt, p_dot, p_en, p_max)
                }
                default => {
                    aec_reduce3_tree(&mut s_red, nt, p_dot, p_en, p_max)
                }
            };

            let d = s_d[m];
            let e = d - y_hat;
            ema_d = 0.975f32 * ema_d + 0.025f32 * (d * d);
            let (dtd_frozen, next_hang) = aec_eval_dtd(
                d.abs(),
                ema_d,
                x_en,
                x_max,
                inv_taps,
                dtd_thresh,
                dtd_thresh_sq,
                dtd_mode,
                hang_init,
                hang_rem,
            );
            hang_rem = next_hang;

            let mut adapt = u32::new(1i64);
            if freeze_flag != 0u32 || dtd_frozen != 0u32 {
                adapt = u32::new(0i64);
            } else if x_en <= far_en_thresh {
                adapt = u32::new(0i64);
            }
            if adapt != 0u32 {
                let step_sc = (mu * e) / (x_en + eps);
                #[unroll]
                for j in 0..taps_per_thread {
                    w_reg[j] = leak * w_reg[j] + step_sc * x_reg[j];
                }
            }

            if t == 0usize {
                s_e[m] = e;
                let x_cur = s_x[x_pos];
                near_acc += d * d;
                err_acc += e * e;
                far_acc += x_cur * x_cur;
                echo_acc += y_hat * y_hat;
                if freeze_flag != 0u32 || dtd_frozen != 0u32 {
                    frozen_cnt += 1u32;
                }
            }
        }

        // Stage 3: Coalesced store of echo-cancelled chunk.
        sync_cube();
        let mut oe = t;
        while oe < chunk_len {
            out_err[ibase + io_offset + chunk_start + oe] = F::cast_from(s_e[oe]);
            oe += step;
        }
        sync_cube();
        chunk_start += chunk_len;
    }

    // Stage 4: Coalesced in-place write-back of updated weights[s, 0..n_taps] + telemetry.
    let mut p_wnorm = 0.0f32;
    #[unroll]
    for j in 0..taps_per_thread {
        let ks = t + j * nt;
        if ks < n_taps {
            let wv = w_reg[j];
            weights[wbase + ks] = F::cast_from(wv);
            p_wnorm += wv * wv;
        }
    }
    let w_norm = island! {
        cuda | rocm | metal => { aec_reduce1_plane(&mut s_red, nt, p_wnorm) }
        default => { aec_reduce1_tree(&mut s_red, p_wnorm) }
    };

    if t == 0usize {
        let inv_n = 1.0f32 / f32::cast_from(n_samples as u32);
        let near_pow = near_acc * inv_n;
        let err_pow = err_acc * inv_n;
        let freeze_ratio = f32::cast_from(frozen_cnt) * inv_n;
        let mut dtd_act = 0.0f32;
        if freeze_ratio >= 0.25f32 {
            dtd_act = 1.0f32;
        }
        let sbase = s * 8usize;
        stats_out[sbase] = aec_ratio_db(near_pow, err_pow, 1e-10f32);
        stats_out[sbase + 1] = freeze_ratio;
        stats_out[sbase + 2] = dtd_act;
        stats_out[sbase + 3] = near_pow;
        stats_out[sbase + 4] = err_pow;
        stats_out[sbase + 5] = far_acc * inv_n;
        stats_out[sbase + 6] = echo_acc * inv_n;
        stats_out[sbase + 7] = w_norm;
    }
}

/// Shared memory bytes used by [`audio_aec_nlms_blk`].
/// Weights stay in thread-private registers (`w_reg`); shared memory holds only `s_x`, `s_d`,
/// `s_e`, and `s_red`:
/// - `nt = 32`: `4,480 B` (`4.38 KiB`)
/// - `nt = 64`: `4,864 B` (`4.75 KiB`)
/// - `nt = 128`: `5,632 B` (`5.50 KiB`)
/// Strictly `< 16 KiB` WebGPU minimum ceiling across all 18 targets.
#[inline]
pub const fn audio_aec_nlms_blk_shared_bytes(
    max_taps: usize,
    max_hop: usize,
    nt: usize,
) -> usize {
    (max_taps + 3 * max_hop + 3 * nt) * std::mem::size_of::<f32>()
}
