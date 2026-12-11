//! Fused GPU DSL kernels for World Modeling, V-JEPA 2 + Reversible Conditional Decoding,
//! Active Inference, and Sparse Belief Graph Separator Message Passing.
//!
//! ONE Rust source per op, lowered via `hanzo-kernel`'s DSL (`#[kernel]`, `#[device]`, `island!`)
//! to CUDA, ROCm, Vulkan, Metal, WebGPU, and CPU. Kernel source names only `crate::prelude::*`.
//!
//! Kernels provided:
//!   1. [`fused_ensemble_dynamics_step`] — full M-member residual MLP ensemble + Law-of-Total-Variance
//!      reduction into `(ens_mean, aleatoric_var, epistemic_var, total_var)` in ONE dispatch.
//!   2. [`fused_particle_rollout`] — persistent on-device H-step × P-particle × M-member rollout with
//!      deterministic PCG + Box-Muller sampling and zero intermediate host round-trips.
//!   3. [`fused_efe_active_inference`] — multi-step Expected Free Energy across all candidate policies
//!      in ONE pass (`risk + ambiguity == extrinsic - info_gain`), hard host-owned safety masks,
//!      refusal sentinel when all policies are masked, and posterior `Q(pi)`.
//!   4. [`fused_vjepa_predict_and_decode`] — V-JEPA 2 masked latent predictor (RMSNorm + SwiGLU
//!      residual) + masked L2/cosine JEPA energy vs EMA target + 2-stage stop-gradient reversible
//!      conditional decoder `D_psi(x | z_hat)` with exact log-det-Jacobian.
//!   5. [`fused_sparse_graph_separator_step`] — batched linear-Gaussian separator forward & backward
//!      cavity precision/eta message passing + diagonal Gaussian KL surprise priority scoring.

use crate::prelude::*;
use std::time::Instant;

// ================================================================================================
// Shared device primitives (strictly DSL-native, zero external runtime names)
// ================================================================================================

#[device]
fn silu_f32(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[device]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    let mut v = x;
    if v < lo {
        v = lo;
    }
    if v > hi {
        v = hi;
    }
    v
}

#[device]
fn pcg_hash_u32(v: u32) -> u32 {
    let state = v * 747796405u32 + 2891336453u32;
    let shift = (state >> 28u32) + 4u32;
    let word = ((state >> shift) ^ state) * 277803737u32;
    (word >> 22u32) ^ word
}

/// Deterministic standard-normal sample `N(0, 1)` from `(seed, key)` via PCG + Box-Muller.
#[device]
fn box_muller_f32(seed: u32, key: u32) -> f32 {
    let h1 = pcg_hash_u32(seed ^ (key * 1664525u32 + 1013904223u32));
    let h2 = pcg_hash_u32(h1 ^ 0x9E3779B9u32);
    // (h >> 8) is exact in f32 mantissa; adding 0.5 guarantees u in (0, 1) strictly.
    let u1 = (f32::cast_from(h1 >> 8u32) + 0.5f32) * 5.9604645e-8f32;
    let u2 = (f32::cast_from(h2 >> 8u32) + 0.5f32) * 5.9604645e-8f32;
    let r = (-2.0f32 * u1.ln()).sqrt();
    let theta = 6.2831855f32 * u2;
    r * theta.cos()
}

/// Exact 1D Gaussian KL divergence `KL(N(mu1, 1/prec1) || N(mu0, 1/prec0))` in nats.
#[device]
fn gaussian_kl_1d(prec1: f32, mu1: f32, prec0: f32, mu0: f32) -> f32 {
    let dm = mu1 - mu0;
    let mut v = 0.5f32 * (prec0 / prec1 + prec0 * dm * dm - 1.0f32 + (prec1 / prec0).ln());
    if v < 0.0f32 {
        v = 0.0f32;
    }
    v
}

// Host-side CPU mirror of the device PRNG & math primitives (for bit-exact CPU oracles).
#[inline]
fn silu_cpu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn clamp_cpu(x: f32, lo: f32, hi: f32) -> f32 {
    x.clamp(lo, hi)
}

#[inline]
fn pcg_hash_cpu(v: u32) -> u32 {
    let state = v.wrapping_mul(747796405u32).wrapping_add(2891336453u32);
    let shift = (state >> 28) + 4;
    let word = ((state >> shift) ^ state).wrapping_mul(277803737u32);
    (word >> 22) ^ word
}

#[inline]
fn box_muller_cpu(seed: u32, key: u32) -> f32 {
    let h1 = pcg_hash_cpu(seed ^ key.wrapping_mul(1664525u32).wrapping_add(1013904223u32));
    let h2 = pcg_hash_cpu(h1 ^ 0x9E3779B9u32);
    let u1 = ((h1 >> 8) as f32 + 0.5f32) * 5.9604645e-8f32;
    let u2 = ((h2 >> 8) as f32 + 0.5f32) * 5.9604645e-8f32;
    let r = (-2.0f32 * u1.ln()).sqrt();
    let theta = 6.2831855f32 * u2;
    r * theta.cos()
}

#[inline]
fn gaussian_kl_1d_cpu(prec1: f32, mu1: f32, prec0: f32, mu0: f32) -> f32 {
    let dm = mu1 - mu0;
    let v = 0.5f32 * (prec0 / prec1 + prec0 * dm * dm - 1.0f32 + (prec1 / prec0).ln());
    v.max(0.0f32)
}

/// Measured latency percentiles & throughput statistics for a kernel benchmark.
#[derive(Clone, Debug)]
pub struct BenchStats {
    pub p50_us: f64,
    pub p95_us: f64,
    pub kernel_only_us: f64,
    pub ops_per_sec: f64,
    pub effective_gbps: f64,
    pub bytes_moved: usize,
}

fn compute_bench_stats(
    samples_us: &mut [f64],
    kernel_only_us: f64,
    ops_per_dispatch: f64,
    bytes_moved: usize,
) -> BenchStats {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len().max(1);
    let p50_us = samples_us[n / 2];
    let p95_idx = ((n as f64) * 0.95).ceil() as usize;
    let p95_us = samples_us[p95_idx.min(n - 1)];
    let sec = (p50_us * 1e-6).max(1e-12);
    let ops_per_sec = ops_per_dispatch / sec;
    let effective_gbps = (bytes_moved as f64) / (kernel_only_us * 1e-6).max(1e-12) / 1e9;
    BenchStats {
        p50_us,
        p95_us,
        kernel_only_us,
        ops_per_sec,
        effective_gbps,
        bytes_moved,
    }
}

// ================================================================================================
// 1. Fused Ensemble Dynamics Step (`fused_ensemble_dynamics_step`)
// ================================================================================================

/// Packed memory layout for an M-member residual dynamics MLP ensemble.
///
/// Per member contiguous layout:
///   `[w1(H*IN), b1(H), ln_w(H), w2(H*H), b2(H), w3(2D*H), b3(2D)]`
#[derive(Clone, Copy, Debug)]
pub struct EnsembleLayout {
    pub m_ens: usize,
    pub state_dim: usize,
    pub action_dim: usize,
    pub hidden_dim: usize,
}

impl EnsembleLayout {
    pub const fn in_dim(&self) -> usize {
        self.state_dim + self.action_dim
    }
    pub const fn off_w1(&self) -> usize {
        0
    }
    pub const fn off_b1(&self) -> usize {
        self.hidden_dim * self.in_dim()
    }
    pub const fn off_ln_w(&self) -> usize {
        self.off_b1() + self.hidden_dim
    }
    pub const fn off_w2(&self) -> usize {
        self.off_ln_w() + self.hidden_dim
    }
    pub const fn off_b2(&self) -> usize {
        self.off_w2() + self.hidden_dim * self.hidden_dim
    }
    pub const fn off_w3(&self) -> usize {
        self.off_b2() + self.hidden_dim
    }
    pub const fn off_b3(&self) -> usize {
        self.off_w3() + 2 * self.state_dim * self.hidden_dim
    }
    pub const fn member_stride(&self) -> usize {
        self.off_b3() + 2 * self.state_dim
    }
    pub const fn total_weights(&self) -> usize {
        self.m_ens * self.member_stride()
    }
}

/// Fuses an entire `M`-member residual MLP ensemble:
///   `Linear1 -> RMSNorm -> SiLU -> Linear2 -> SiLU -> Linear3 -> (delta_mu, log_var)`
///   `mu = z + delta_mu`, `var = exp(clamp(log_var, log_var_min, log_var_max))`
/// and reduces across all `M` members into `(ens_mean, aleatoric_var, epistemic_var, total_var)`
/// in a SINGLE GPU kernel dispatch.
///
/// GPU targets execute one cooperative thread block (`hidden_dim` threads) per batch element;
/// `default` (CPU oracle) executes one thread per batch element with identical math.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn fused_ensemble_dynamics_step<F: Float>(
    z: &Array<F>,                 // [B, state_dim]
    a: &Array<F>,                 // [B, action_dim]
    weights: &Array<F>,           // [M * member_stride]
    cfg: &Array<f32>,             // [eps, log_var_min, log_var_max]
    meta: &Array<u32>,            // [B]
    ens_mean: &mut Array<F>,      // [B, state_dim]
    aleatoric_var: &mut Array<F>, // [B, state_dim]
    epistemic_var: &mut Array<F>, // [B, state_dim]
    total_var: &mut Array<F>,     // [B, state_dim]
    #[comptime] m_ens: usize,
    #[comptime] state_dim: usize,
    #[comptime] action_dim: usize,
    #[comptime] hidden_dim: usize,
    #[comptime] tgt: Target,
) {
    let batch = meta[0] as usize;
    let b = CUBE_POS as usize;
    if b < batch {
        let in_dim = state_dim + action_dim;
        let off_b1 = hidden_dim * in_dim;
        let off_ln_w = off_b1 + hidden_dim;
        let off_w2 = off_ln_w + hidden_dim;
        let off_b2 = off_w2 + hidden_dim * hidden_dim;
        let off_w3 = off_b2 + hidden_dim;
        let off_b3 = off_w3 + 2 * state_dim * hidden_dim;
        let m_stride = off_b3 + 2 * state_dim;

        let eps = cfg[0];
        let lv_min = cfg[1];
        let lv_max = cfg[2];
        let inv_h = 1.0f32 / f32::cast_from(hidden_dim as u32);
        let inv_m = 1.0f32 / f32::cast_from(m_ens as u32);

        island! {
            cuda | rocm | metal | vulkan | webgpu => {
                let t = UNIT_POS as usize;
                let mut smem_x = SharedMemory::<f32>::new(in_dim);
                let mut smem_h1 = SharedMemory::<f32>::new(hidden_dim);
                let mut smem_h2 = SharedMemory::<f32>::new(hidden_dim);
                let mut smem_red = SharedMemory::<f32>::new(hidden_dim);
                let mut smem_mu = SharedMemory::<f32>::new(m_ens * state_dim);
                let mut smem_var = SharedMemory::<f32>::new(m_ens * state_dim);

                if t < state_dim {
                    smem_x[t] = f32::cast_from(z[b * state_dim + t]);
                }
                if t < action_dim {
                    smem_x[state_dim + t] = f32::cast_from(a[b * action_dim + t]);
                }
                sync_cube();

                for m in 0..m_ens {
                    let mb = m * m_stride;
                    // Linear1: neuron t in 0..hidden_dim
                    let mut acc1 = f32::cast_from(weights[mb + off_b1 + t]);
                    let w1_row = mb + t * in_dim;
                    for k in 0..in_dim {
                        acc1 += f32::cast_from(weights[w1_row + k]) * smem_x[k];
                    }
                    smem_h1[t] = acc1;
                    smem_red[t] = acc1 * acc1;
                    sync_cube();

                    // Block sum-of-squares tree reduction for RMSNorm
                    let mut stride = CUBE_DIM / 2;
                    while stride > 0 {
                        if UNIT_POS < stride {
                            let v = smem_red[(UNIT_POS + stride) as usize];
                            smem_red[t] += v;
                        }
                        sync_cube();
                        stride /= 2;
                    }
                    let denom = (smem_red[0] * inv_h + eps).sqrt();
                    let normed = (smem_h1[t] / denom) * f32::cast_from(weights[mb + off_ln_w + t]);
                    smem_h1[t] = silu_f32(normed);
                    sync_cube();

                    // Linear2 + SiLU: neuron t in 0..hidden_dim
                    let mut acc2 = f32::cast_from(weights[mb + off_b2 + t]);
                    let w2_row = mb + off_w2 + t * hidden_dim;
                    for j in 0..hidden_dim {
                        acc2 += f32::cast_from(weights[w2_row + j]) * smem_h1[j];
                    }
                    smem_h2[t] = silu_f32(acc2);
                    sync_cube();

                    // Linear3 -> (delta_mu, log_var) + residual + clamp + exp
                    if t < 2 * state_dim {
                        let mut acc3 = f32::cast_from(weights[mb + off_b3 + t]);
                        let w3_row = mb + off_w3 + t * hidden_dim;
                        for i in 0..hidden_dim {
                            acc3 += f32::cast_from(weights[w3_row + i]) * smem_h2[i];
                        }
                        if t < state_dim {
                            smem_mu[m * state_dim + t] = smem_x[t] + acc3;
                        } else {
                            let d = t - state_dim;
                            let lv = clamp_f32(acc3, lv_min, lv_max);
                            smem_var[m * state_dim + d] = lv.exp();
                        }
                    }
                    sync_cube();
                }

                // Ensemble reduction (Law of Total Variance) across M members
                if t < state_dim {
                    let mut sum_mu = 0.0f32;
                    let mut sum_var = 0.0f32;
                    for m in 0..m_ens {
                        sum_mu += smem_mu[m * state_dim + t];
                        sum_var += smem_var[m * state_dim + t];
                    }
                    let mean = sum_mu * inv_m;
                    let alea = sum_var * inv_m;
                    let mut sum_sq = 0.0f32;
                    for m in 0..m_ens {
                        let diff = smem_mu[m * state_dim + t] - mean;
                        sum_sq += diff * diff;
                    }
                    let epis = sum_sq * inv_m;
                    let out_idx = b * state_dim + t;
                    ens_mean[out_idx] = F::cast_from(mean);
                    aleatoric_var[out_idx] = F::cast_from(alea);
                    epistemic_var[out_idx] = F::cast_from(epis);
                    total_var[out_idx] = F::cast_from(alea + epis);
                }
            }
            default => {
                let mut x_buf = Array::<f32>::new(in_dim);
                let mut h1_buf = Array::<f32>::new(hidden_dim);
                let mut h2_buf = Array::<f32>::new(hidden_dim);
                let mut mu_buf = Array::<f32>::new(m_ens * state_dim);
                let mut var_buf = Array::<f32>::new(m_ens * state_dim);

                for d in 0..state_dim {
                    x_buf[d] = f32::cast_from(z[b * state_dim + d]);
                }
                for k in 0..action_dim {
                    x_buf[state_dim + k] = f32::cast_from(a[b * action_dim + k]);
                }

                for m in 0..m_ens {
                    let mb = m * m_stride;
                    let mut ss = 0.0f32;
                    for j in 0..hidden_dim {
                        let mut acc1 = f32::cast_from(weights[mb + off_b1 + j]);
                        let w1_row = mb + j * in_dim;
                        for k in 0..in_dim {
                            acc1 += f32::cast_from(weights[w1_row + k]) * x_buf[k];
                        }
                        h1_buf[j] = acc1;
                        ss += acc1 * acc1;
                    }
                    let denom = (ss * inv_h + eps).sqrt();
                    for j in 0..hidden_dim {
                        let normed = (h1_buf[j] / denom) * f32::cast_from(weights[mb + off_ln_w + j]);
                        h1_buf[j] = silu_f32(normed);
                    }
                    for i in 0..hidden_dim {
                        let mut acc2 = f32::cast_from(weights[mb + off_b2 + i]);
                        let w2_row = mb + off_w2 + i * hidden_dim;
                        for j in 0..hidden_dim {
                            acc2 += f32::cast_from(weights[w2_row + j]) * h1_buf[j];
                        }
                        h2_buf[i] = silu_f32(acc2);
                    }
                    for d in 0..state_dim {
                        let mut acc_mu = f32::cast_from(weights[mb + off_b3 + d]);
                        let w3_mu = mb + off_w3 + d * hidden_dim;
                        let mut acc_lv = f32::cast_from(weights[mb + off_b3 + state_dim + d]);
                        let w3_lv = mb + off_w3 + (state_dim + d) * hidden_dim;
                        for i in 0..hidden_dim {
                            let hv = h2_buf[i];
                            acc_mu += f32::cast_from(weights[w3_mu + i]) * hv;
                            acc_lv += f32::cast_from(weights[w3_lv + i]) * hv;
                        }
                        mu_buf[m * state_dim + d] = x_buf[d] + acc_mu;
                        var_buf[m * state_dim + d] = clamp_f32(acc_lv, lv_min, lv_max).exp();
                    }
                }

                for d in 0..state_dim {
                    let mut sum_mu = 0.0f32;
                    let mut sum_var = 0.0f32;
                    for m in 0..m_ens {
                        sum_mu += mu_buf[m * state_dim + d];
                        sum_var += var_buf[m * state_dim + d];
                    }
                    let mean = sum_mu * inv_m;
                    let alea = sum_var * inv_m;
                    let mut sum_sq = 0.0f32;
                    for m in 0..m_ens {
                        let diff = mu_buf[m * state_dim + d] - mean;
                        sum_sq += diff * diff;
                    }
                    let epis = sum_sq * inv_m;
                    let out_idx = b * state_dim + d;
                    ens_mean[out_idx] = F::cast_from(mean);
                    aleatoric_var[out_idx] = F::cast_from(alea);
                    epistemic_var[out_idx] = F::cast_from(epis);
                    total_var[out_idx] = F::cast_from(alea + epis);
                }
            }
        }
    }
}

/// Output tuple of [`fused_ensemble_dynamics_step`].
#[derive(Clone, Debug)]
pub struct EnsembleStepOutput {
    pub ens_mean: Vec<f32>,
    pub aleatoric_var: Vec<f32>,
    pub epistemic_var: Vec<f32>,
    pub total_var: Vec<f32>,
}

/// Pure-Rust CPU oracle for [`fused_ensemble_dynamics_step`].
pub fn fused_ensemble_dynamics_step_ref(
    z: &[f32],
    a: &[f32],
    weights: &[f32],
    batch: usize,
    layout: EnsembleLayout,
    eps: f32,
    lv_min: f32,
    lv_max: f32,
) -> EnsembleStepOutput {
    let m_ens = layout.m_ens;
    let d_s = layout.state_dim;
    let d_a = layout.action_dim;
    let h = layout.hidden_dim;
    let in_dim = layout.in_dim();
    let m_stride = layout.member_stride();
    let off_b1 = layout.off_b1();
    let off_ln_w = layout.off_ln_w();
    let off_w2 = layout.off_w2();
    let off_b2 = layout.off_b2();
    let off_w3 = layout.off_w3();
    let off_b3 = layout.off_b3();

    let mut ens_mean = vec![0.0f32; batch * d_s];
    let mut aleatoric_var = vec![0.0f32; batch * d_s];
    let mut epistemic_var = vec![0.0f32; batch * d_s];
    let mut total_var = vec![0.0f32; batch * d_s];

    let mut x_buf = vec![0.0f32; in_dim];
    let mut h1_buf = vec![0.0f32; h];
    let mut h2_buf = vec![0.0f32; h];
    let mut mu_buf = vec![0.0f32; m_ens * d_s];
    let mut var_buf = vec![0.0f32; m_ens * d_s];

    for b in 0..batch {
        x_buf[..d_s].copy_from_slice(&z[b * d_s..(b + 1) * d_s]);
        x_buf[d_s..].copy_from_slice(&a[b * d_a..(b + 1) * d_a]);

        for m in 0..m_ens {
            let mb = m * m_stride;
            let mut ss = 0.0f32;
            for j in 0..h {
                let mut acc1 = weights[mb + off_b1 + j];
                let w1_row = mb + j * in_dim;
                for k in 0..in_dim {
                    acc1 += weights[w1_row + k] * x_buf[k];
                }
                h1_buf[j] = acc1;
                ss += acc1 * acc1;
            }
            let denom = (ss / h as f32 + eps).sqrt();
            for j in 0..h {
                let normed = (h1_buf[j] / denom) * weights[mb + off_ln_w + j];
                h1_buf[j] = silu_cpu(normed);
            }
            for i in 0..h {
                let mut acc2 = weights[mb + off_b2 + i];
                let w2_row = mb + off_w2 + i * h;
                for j in 0..h {
                    acc2 += weights[w2_row + j] * h1_buf[j];
                }
                h2_buf[i] = silu_cpu(acc2);
            }
            for d in 0..d_s {
                let mut acc_mu = weights[mb + off_b3 + d];
                let w3_mu = mb + off_w3 + d * h;
                let mut acc_lv = weights[mb + off_b3 + d_s + d];
                let w3_lv = mb + off_w3 + (d_s + d) * h;
                for i in 0..h {
                    let hv = h2_buf[i];
                    acc_mu += weights[w3_mu + i] * hv;
                    acc_lv += weights[w3_lv + i] * hv;
                }
                mu_buf[m * d_s + d] = x_buf[d] + acc_mu;
                var_buf[m * d_s + d] = clamp_cpu(acc_lv, lv_min, lv_max).exp();
            }
        }

        for d in 0..d_s {
            let mean: f32 = (0..m_ens).map(|m| mu_buf[m * d_s + d]).sum::<f32>() / m_ens as f32;
            let alea: f32 = (0..m_ens).map(|m| var_buf[m * d_s + d]).sum::<f32>() / m_ens as f32;
            let epis: f32 = (0..m_ens)
                .map(|m| {
                    let diff = mu_buf[m * d_s + d] - mean;
                    diff * diff
                })
                .sum::<f32>()
                / m_ens as f32;
            let idx = b * d_s + d;
            ens_mean[idx] = mean;
            aleatoric_var[idx] = alea;
            epistemic_var[idx] = epis;
            total_var[idx] = alea + epis;
        }
    }

    EnsembleStepOutput {
        ens_mean,
        aleatoric_var,
        epistemic_var,
        total_var,
    }
}

/// Host launch + benchmark for [`fused_ensemble_dynamics_step`].
#[allow(clippy::too_many_arguments)]
pub fn fused_ensemble_dynamics_step_bench<R: Runtime>(
    client: &ComputeClient<R>,
    z: &[f32],
    a: &[f32],
    weights: &[f32],
    batch: usize,
    layout: EnsembleLayout,
    eps: f32,
    lv_min: f32,
    lv_max: f32,
    warmup: usize,
    samples: usize,
    pipe_iters: usize,
) -> (EnsembleStepOutput, BenchStats) {
    let tgt = Target::of(client);
    let block_x = match tgt {
        Target::Cpu => 1u32,
        _ => layout.hidden_dim as u32,
    };
    let out_len = batch * layout.state_dim;
    let zh = client.create_from_slice(f32::as_bytes(z));
    let ah = client.create_from_slice(f32::as_bytes(a));
    let wh = client.create_from_slice(f32::as_bytes(weights));
    let cfgh = client.create_from_slice(f32::as_bytes(&[eps, lv_min, lv_max]));
    let metah = client.create_from_slice(u32::as_bytes(&[batch as u32]));
    let meanh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let aleah = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let epish = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let toth = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));

    let launch = |c: &ComputeClient<R>| unsafe {
        fused_ensemble_dynamics_step::launch_unchecked::<f32, R>(
            c,
            Grid::Static(batch as u32, 1, 1),
            Block::new_1d(block_x),
            ArrayArg::from_raw_parts(zh.clone(), z.len()),
            ArrayArg::from_raw_parts(ah.clone(), a.len()),
            ArrayArg::from_raw_parts(wh.clone(), weights.len()),
            ArrayArg::from_raw_parts(cfgh.clone(), 3),
            ArrayArg::from_raw_parts(metah.clone(), 1),
            ArrayArg::from_raw_parts(meanh.clone(), out_len),
            ArrayArg::from_raw_parts(aleah.clone(), out_len),
            ArrayArg::from_raw_parts(epish.clone(), out_len),
            ArrayArg::from_raw_parts(toth.clone(), out_len),
            layout.m_ens,
            layout.state_dim,
            layout.action_dim,
            layout.hidden_dim,
            tgt,
        );
    };

    for _ in 0..warmup {
        launch(client);
    }
    let _ = client.read_one_unchecked(toth.clone());

    let mut lat_us = Vec::with_capacity(samples.max(1));
    for _ in 0..samples.max(1) {
        let t0 = Instant::now();
        launch(client);
        let _ = client.read_one_unchecked(toth.clone());
        lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let t_pipe = Instant::now();
    for _ in 0..pipe_iters.max(1) {
        launch(client);
    }
    let tot_bytes = client.read_one_unchecked(toth);
    let kernel_only_us = t_pipe.elapsed().as_secs_f64() * 1e6 / pipe_iters.max(1) as f64;

    let out = EnsembleStepOutput {
        ens_mean: f32::from_bytes(&client.read_one_unchecked(meanh)).to_vec(),
        aleatoric_var: f32::from_bytes(&client.read_one_unchecked(aleah)).to_vec(),
        epistemic_var: f32::from_bytes(&client.read_one_unchecked(epish)).to_vec(),
        total_var: f32::from_bytes(&tot_bytes).to_vec(),
    };

    // Logical bytes: read z + a + weights (shared across batch) + write 4 output tensors
    let bytes_moved = (z.len() + a.len() + weights.len() + 4 * out_len) * 4;
    let stats = compute_bench_stats(&mut lat_us, kernel_only_us, batch as f64, bytes_moved);
    (out, stats)
}

// ================================================================================================
// 2. Fused Persistent Particle Rollout (`fused_particle_rollout`)
// ================================================================================================

/// Persistent GPU rollout kernel executing `H` horizon steps × `P` particles × `M` ensemble members
/// in ONE kernel dispatch with deterministic PCG + Box-Muller Gaussian sampling, accumulating
/// per-step `(traj_mean, traj_aleatoric, traj_epistemic)` entirely on-device with ZERO host syncs.
///
/// GPU targets execute `n_particles * m_ens` cooperative threads per batch element (every `(p, m)`
/// pair evaluates its residual MLP in parallel, then synchronizes once per step for trajectory
/// statistics and TS1 particle sampling). `default` (CPU oracle) runs 1 thread per batch item.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn fused_particle_rollout<F: Float>(
    z0: &Array<F>,                 // [B, state_dim]
    actions: &Array<F>,            // [B, H_steps, action_dim]
    weights: &Array<F>,            // [M * member_stride]
    cfg: &Array<f32>,              // [eps, log_var_min, log_var_max]
    meta: &Array<u32>,             // [B, H_steps, seed]
    traj_mean: &mut Array<F>,      // [B, H_steps, state_dim]
    traj_aleatoric: &mut Array<F>, // [B, H_steps, state_dim]
    traj_epistemic: &mut Array<F>, // [B, H_steps, state_dim]
    #[comptime] m_ens: usize,
    #[comptime] n_particles: usize,
    #[comptime] state_dim: usize,
    #[comptime] action_dim: usize,
    #[comptime] hidden_dim: usize,
    #[comptime] tgt: Target,
) {
    let batch = meta[0] as usize;
    let h_steps = meta[1] as usize;
    let seed = meta[2];
    let b = CUBE_POS as usize;
    if b < batch {
        let in_dim = state_dim + action_dim;
        let off_b1 = hidden_dim * in_dim;
        let off_ln_w = off_b1 + hidden_dim;
        let off_w2 = off_ln_w + hidden_dim;
        let off_b2 = off_w2 + hidden_dim * hidden_dim;
        let off_w3 = off_b2 + hidden_dim;
        let off_b3 = off_w3 + 2 * state_dim * hidden_dim;
        let m_stride = off_b3 + 2 * state_dim;

        let eps = cfg[0];
        let lv_min = cfg[1];
        let lv_max = cfg[2];
        let inv_h = 1.0f32 / f32::cast_from(hidden_dim as u32);
        let pm = n_particles * m_ens;
        let inv_pm = 1.0f32 / f32::cast_from(pm as u32);

        island! {
            cuda | rocm | metal | vulkan | webgpu => {
                let t = UNIT_POS as usize;
                // Group threads by ensemble member m so every warp broadcasts identical MLP weights
                // across all particles p in lockstep (1x weight load per warp instead of Mx).
                let m = t / n_particles;
                let p = t % n_particles;
                let mb = m * m_stride;

                let mut smem_z = SharedMemory::<f32>::new(n_particles * state_dim);
                let mut smem_mu = SharedMemory::<f32>::new(pm * state_dim);
                let mut smem_var = SharedMemory::<f32>::new(pm * state_dim);
                let mut h1_buf = Array::<f32>::new(hidden_dim);
                let mut out3 = Array::<f32>::new(2 * state_dim);

                // Broadcast initial state z0[b] to all P particles
                let mut init_idx = t;
                while init_idx < n_particles * state_dim {
                    let d = init_idx % state_dim;
                    smem_z[init_idx] = f32::cast_from(z0[b * state_dim + d]);
                    init_idx += pm;
                }
                sync_cube();

                let mut step = 0usize;
                while step < h_steps {
                    let a_base = (b * h_steps + step) * action_dim;
                    let zp_base = p * state_dim;

                    // Linear1 + RMSNorm + SiLU for member m on particle p
                    let mut ss = 0.0f32;
                    for j in 0..hidden_dim {
                        let mut acc1 = f32::cast_from(weights[mb + off_b1 + j]);
                        let w1_row = mb + j * in_dim;
                        #[unroll]
                        for d in 0..state_dim {
                            acc1 += f32::cast_from(weights[w1_row + d]) * smem_z[zp_base + d];
                        }
                        #[unroll]
                        for k in 0..action_dim {
                            acc1 += f32::cast_from(weights[w1_row + state_dim + k])
                                * f32::cast_from(actions[a_base + k]);
                        }
                        h1_buf[j] = acc1;
                        ss += acc1 * acc1;
                    }
                    let denom = (ss * inv_h + eps).sqrt();
                    for j in 0..hidden_dim {
                        let normed = (h1_buf[j] / denom) * f32::cast_from(weights[mb + off_ln_w + j]);
                        h1_buf[j] = silu_f32(normed);
                    }

                    // Streamed Linear2 -> SiLU -> Linear3 (avoids second H-element register array)
                    #[unroll]
                    for r in 0..(2 * state_dim) {
                        out3[r] = f32::cast_from(weights[mb + off_b3 + r]);
                    }
                    for i in 0..hidden_dim {
                        let mut acc2 = f32::cast_from(weights[mb + off_b2 + i]);
                        let w2_row = mb + off_w2 + i * hidden_dim;
                        for j in 0..hidden_dim {
                            acc2 += f32::cast_from(weights[w2_row + j]) * h1_buf[j];
                        }
                        let h2_i = silu_f32(acc2);
                        #[unroll]
                        for r in 0..(2 * state_dim) {
                            out3[r] += f32::cast_from(weights[mb + off_w3 + r * hidden_dim + i]) * h2_i;
                        }
                    }

                    let pm_base = t * state_dim;
                    #[unroll]
                    for d in 0..state_dim {
                        smem_mu[pm_base + d] = smem_z[zp_base + d] + out3[d];
                        smem_var[pm_base + d] =
                            clamp_f32(out3[state_dim + d], lv_min, lv_max).exp();
                    }
                    sync_cube();

                    // Exact Law-of-Total-Variance reduction over all P*M predictions for step
                    if t < state_dim {
                        let d = t;
                        let mut sum_mu = 0.0f32;
                        let mut sum_var = 0.0f32;
                        for k in 0..pm {
                            sum_mu += smem_mu[k * state_dim + d];
                            sum_var += smem_var[k * state_dim + d];
                        }
                        let mean = sum_mu * inv_pm;
                        let alea = sum_var * inv_pm;
                        let mut sum_sq = 0.0f32;
                        for k in 0..pm {
                            let diff = smem_mu[k * state_dim + d] - mean;
                            sum_sq += diff * diff;
                        }
                        let epis = sum_sq * inv_pm;
                        let out_idx = (b * h_steps + step) * state_dim + d;
                        traj_mean[out_idx] = F::cast_from(mean);
                        traj_aleatoric[out_idx] = F::cast_from(alea);
                        traj_epistemic[out_idx] = F::cast_from(epis);
                    }

                    // Advance each particle state via deterministic TS1 member + Box-Muller sample
                    if t < n_particles {
                        let mp = (t + step) % m_ens;
                        let src_base = (mp * n_particles + t) * state_dim;
                        let dst_base = t * state_dim;
                        #[unroll]
                        for d in 0..state_dim {
                            let mu_v = smem_mu[src_base + d];
                            let var_v = smem_var[src_base + d];
                            let key = (((b * h_steps + step) * n_particles + t) * state_dim + d) as u32;
                            let noise = box_muller_f32(seed, key);
                            smem_z[dst_base + d] = mu_v + var_v.sqrt() * noise;
                        }
                    }
                    sync_cube();

                    step += 1;
                }
            }
            default => {
                let mut z_cur = Array::<f32>::new(n_particles * state_dim);
                let mut mu_all = Array::<f32>::new(pm * state_dim);
                let mut var_all = Array::<f32>::new(pm * state_dim);
                let mut h1_buf = Array::<f32>::new(hidden_dim);
                let mut out3 = Array::<f32>::new(2 * state_dim);

                for p in 0..n_particles {
                    for d in 0..state_dim {
                        z_cur[p * state_dim + d] = f32::cast_from(z0[b * state_dim + d]);
                    }
                }

                let mut step = 0usize;
                while step < h_steps {
                    let a_base = (b * h_steps + step) * action_dim;
                    for p in 0..n_particles {
                        let zp_base = p * state_dim;
                        for m in 0..m_ens {
                            let mb = m * m_stride;
                            let mut ss = 0.0f32;
                            for j in 0..hidden_dim {
                                let mut acc1 = f32::cast_from(weights[mb + off_b1 + j]);
                                let w1_row = mb + j * in_dim;
                                for d in 0..state_dim {
                                    acc1 += f32::cast_from(weights[w1_row + d]) * z_cur[zp_base + d];
                                }
                                for k in 0..action_dim {
                                    acc1 += f32::cast_from(weights[w1_row + state_dim + k])
                                        * f32::cast_from(actions[a_base + k]);
                                }
                                h1_buf[j] = acc1;
                                ss += acc1 * acc1;
                            }
                            let denom = (ss * inv_h + eps).sqrt();
                            for j in 0..hidden_dim {
                                let normed = (h1_buf[j] / denom) * f32::cast_from(weights[mb + off_ln_w + j]);
                                h1_buf[j] = silu_f32(normed);
                            }
                            for r in 0..(2 * state_dim) {
                                out3[r] = f32::cast_from(weights[mb + off_b3 + r]);
                            }
                            for i in 0..hidden_dim {
                                let mut acc2 = f32::cast_from(weights[mb + off_b2 + i]);
                                let w2_row = mb + off_w2 + i * hidden_dim;
                                for j in 0..hidden_dim {
                                    acc2 += f32::cast_from(weights[w2_row + j]) * h1_buf[j];
                                }
                                let h2_i = silu_f32(acc2);
                                for r in 0..(2 * state_dim) {
                                    out3[r] += f32::cast_from(weights[mb + off_w3 + r * hidden_dim + i]) * h2_i;
                                }
                            }
                            let pm_base = (p * m_ens + m) * state_dim;
                            for d in 0..state_dim {
                                mu_all[pm_base + d] = z_cur[zp_base + d] + out3[d];
                                var_all[pm_base + d] =
                                    clamp_f32(out3[state_dim + d], lv_min, lv_max).exp();
                            }
                        }
                    }

                    for d in 0..state_dim {
                        let mut sum_mu = 0.0f32;
                        let mut sum_var = 0.0f32;
                        for k in 0..pm {
                            sum_mu += mu_all[k * state_dim + d];
                            sum_var += var_all[k * state_dim + d];
                        }
                        let mean = sum_mu * inv_pm;
                        let alea = sum_var * inv_pm;
                        let mut sum_sq = 0.0f32;
                        for k in 0..pm {
                            let diff = mu_all[k * state_dim + d] - mean;
                            sum_sq += diff * diff;
                        }
                        let epis = sum_sq * inv_pm;
                        let out_idx = (b * h_steps + step) * state_dim + d;
                        traj_mean[out_idx] = F::cast_from(mean);
                        traj_aleatoric[out_idx] = F::cast_from(alea);
                        traj_epistemic[out_idx] = F::cast_from(epis);
                    }

                    for p in 0..n_particles {
                        let mp = (p + step) % m_ens;
                        let src_base = (p * m_ens + mp) * state_dim;
                        let dst_base = p * state_dim;
                        for d in 0..state_dim {
                            let mu_v = mu_all[src_base + d];
                            let var_v = var_all[src_base + d];
                            let key = (((b * h_steps + step) * n_particles + p) * state_dim + d) as u32;
                            let noise = box_muller_f32(seed, key);
                            z_cur[dst_base + d] = mu_v + var_v.sqrt() * noise;
                        }
                    }
                    step += 1;
                }
            }
        }
    }
}

/// Output tuple of [`fused_particle_rollout`].
#[derive(Clone, Debug)]
pub struct ParticleRolloutOutput {
    pub traj_mean: Vec<f32>,
    pub traj_aleatoric: Vec<f32>,
    pub traj_epistemic: Vec<f32>,
}

/// Pure-Rust CPU oracle for [`fused_particle_rollout`].
#[allow(clippy::too_many_arguments)]
pub fn fused_particle_rollout_ref(
    z0: &[f32],
    actions: &[f32],
    weights: &[f32],
    batch: usize,
    h_steps: usize,
    n_particles: usize,
    layout: EnsembleLayout,
    eps: f32,
    lv_min: f32,
    lv_max: f32,
    seed: u32,
) -> ParticleRolloutOutput {
    let m_ens = layout.m_ens;
    let d_s = layout.state_dim;
    let d_a = layout.action_dim;
    let h = layout.hidden_dim;
    let in_dim = layout.in_dim();
    let m_stride = layout.member_stride();
    let off_b1 = layout.off_b1();
    let off_ln_w = layout.off_ln_w();
    let off_w2 = layout.off_w2();
    let off_b2 = layout.off_b2();
    let off_w3 = layout.off_w3();
    let off_b3 = layout.off_b3();
    let pm = n_particles * m_ens;

    let mut traj_mean = vec![0.0f32; batch * h_steps * d_s];
    let mut traj_aleatoric = vec![0.0f32; batch * h_steps * d_s];
    let mut traj_epistemic = vec![0.0f32; batch * h_steps * d_s];

    let mut z_cur = vec![0.0f32; n_particles * d_s];
    let mut mu_all = vec![0.0f32; pm * d_s];
    let mut var_all = vec![0.0f32; pm * d_s];
    let mut h1_buf = vec![0.0f32; h];
    let mut out3 = vec![0.0f32; 2 * d_s];

    for b in 0..batch {
        for p in 0..n_particles {
            z_cur[p * d_s..(p + 1) * d_s].copy_from_slice(&z0[b * d_s..(b + 1) * d_s]);
        }
        for step in 0..h_steps {
            let a_base = (b * h_steps + step) * d_a;
            for p in 0..n_particles {
                let zp_base = p * d_s;
                for m in 0..m_ens {
                    let mb = m * m_stride;
                    let mut ss = 0.0f32;
                    for j in 0..h {
                        let mut acc1 = weights[mb + off_b1 + j];
                        let w1_row = mb + j * in_dim;
                        for d in 0..d_s {
                            acc1 += weights[w1_row + d] * z_cur[zp_base + d];
                        }
                        for k in 0..d_a {
                            acc1 += weights[w1_row + d_s + k] * actions[a_base + k];
                        }
                        h1_buf[j] = acc1;
                        ss += acc1 * acc1;
                    }
                    let denom = (ss / h as f32 + eps).sqrt();
                    for j in 0..h {
                        h1_buf[j] = silu_cpu((h1_buf[j] / denom) * weights[mb + off_ln_w + j]);
                    }
                    for r in 0..(2 * d_s) {
                        out3[r] = weights[mb + off_b3 + r];
                    }
                    for i in 0..h {
                        let mut acc2 = weights[mb + off_b2 + i];
                        let w2_row = mb + off_w2 + i * h;
                        for j in 0..h {
                            acc2 += weights[w2_row + j] * h1_buf[j];
                        }
                        let h2_i = silu_cpu(acc2);
                        for r in 0..(2 * d_s) {
                            out3[r] += weights[mb + off_w3 + r * h + i] * h2_i;
                        }
                    }
                    let pm_base = (p * m_ens + m) * d_s;
                    for d in 0..d_s {
                        mu_all[pm_base + d] = z_cur[zp_base + d] + out3[d];
                        var_all[pm_base + d] = clamp_cpu(out3[d_s + d], lv_min, lv_max).exp();
                    }
                }
            }

            for d in 0..d_s {
                let mean: f32 = (0..pm).map(|k| mu_all[k * d_s + d]).sum::<f32>() / pm as f32;
                let alea: f32 = (0..pm).map(|k| var_all[k * d_s + d]).sum::<f32>() / pm as f32;
                let epis: f32 = (0..pm)
                    .map(|k| {
                        let diff = mu_all[k * d_s + d] - mean;
                        diff * diff
                    })
                    .sum::<f32>()
                    / pm as f32;
                let out_idx = (b * h_steps + step) * d_s + d;
                traj_mean[out_idx] = mean;
                traj_aleatoric[out_idx] = alea;
                traj_epistemic[out_idx] = epis;
            }

            for p in 0..n_particles {
                let mp = (p + step) % m_ens;
                let src_base = (p * m_ens + mp) * d_s;
                let dst_base = p * d_s;
                for d in 0..d_s {
                    let mu_v = mu_all[src_base + d];
                    let var_v = var_all[src_base + d];
                    let key = (((b * h_steps + step) * n_particles + p) * d_s + d) as u32;
                    let noise = box_muller_cpu(seed, key);
                    z_cur[dst_base + d] = mu_v + var_v.sqrt() * noise;
                }
            }
        }
    }

    ParticleRolloutOutput {
        traj_mean,
        traj_aleatoric,
        traj_epistemic,
    }
}

/// Host launch + benchmark for [`fused_particle_rollout`].
#[allow(clippy::too_many_arguments)]
pub fn fused_particle_rollout_bench<R: Runtime>(
    client: &ComputeClient<R>,
    z0: &[f32],
    actions: &[f32],
    weights: &[f32],
    batch: usize,
    h_steps: usize,
    n_particles: usize,
    layout: EnsembleLayout,
    eps: f32,
    lv_min: f32,
    lv_max: f32,
    seed: u32,
    warmup: usize,
    samples: usize,
    pipe_iters: usize,
) -> (ParticleRolloutOutput, BenchStats) {
    let tgt = Target::of(client);
    let block_x = match tgt {
        Target::Cpu => 1u32,
        _ => (n_particles * layout.m_ens) as u32,
    };
    let out_len = batch * h_steps * layout.state_dim;
    let z0h = client.create_from_slice(f32::as_bytes(z0));
    let ah = client.create_from_slice(f32::as_bytes(actions));
    let wh = client.create_from_slice(f32::as_bytes(weights));
    let cfgh = client.create_from_slice(f32::as_bytes(&[eps, lv_min, lv_max]));
    let metah = client.create_from_slice(u32::as_bytes(&[batch as u32, h_steps as u32, seed]));
    let meanh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let aleah = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));
    let epish = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_len]));

    let launch = |c: &ComputeClient<R>| unsafe {
        fused_particle_rollout::launch_unchecked::<f32, R>(
            c,
            Grid::Static(batch as u32, 1, 1),
            Block::new_1d(block_x),
            ArrayArg::from_raw_parts(z0h.clone(), z0.len()),
            ArrayArg::from_raw_parts(ah.clone(), actions.len()),
            ArrayArg::from_raw_parts(wh.clone(), weights.len()),
            ArrayArg::from_raw_parts(cfgh.clone(), 3),
            ArrayArg::from_raw_parts(metah.clone(), 3),
            ArrayArg::from_raw_parts(meanh.clone(), out_len),
            ArrayArg::from_raw_parts(aleah.clone(), out_len),
            ArrayArg::from_raw_parts(epish.clone(), out_len),
            layout.m_ens,
            n_particles,
            layout.state_dim,
            layout.action_dim,
            layout.hidden_dim,
            tgt,
        );
    };

    for _ in 0..warmup {
        launch(client);
    }
    let _ = client.read_one_unchecked(epish.clone());

    let mut lat_us = Vec::with_capacity(samples.max(1));
    for _ in 0..samples.max(1) {
        let t0 = Instant::now();
        launch(client);
        let _ = client.read_one_unchecked(epish.clone());
        lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let t_pipe = Instant::now();
    for _ in 0..pipe_iters.max(1) {
        launch(client);
    }
    let epis_bytes = client.read_one_unchecked(epish);
    let kernel_only_us = t_pipe.elapsed().as_secs_f64() * 1e6 / pipe_iters.max(1) as f64;

    let out = ParticleRolloutOutput {
        traj_mean: f32::from_bytes(&client.read_one_unchecked(meanh)).to_vec(),
        traj_aleatoric: f32::from_bytes(&client.read_one_unchecked(aleah)).to_vec(),
        traj_epistemic: f32::from_bytes(&epis_bytes).to_vec(),
    };

    // Effective bytes across the H_steps persistent rollout (weights streamed per step + I/O)
    let bytes_moved = (z0.len() + actions.len() + weights.len() * h_steps + 3 * out_len) * 4;
    let stats = compute_bench_stats(&mut lat_us, kernel_only_us, batch as f64, bytes_moved);
    (out, stats)
}

// ================================================================================================
// 3. Fused Expected Free Energy Active Inference (`fused_efe_active_inference`)
// ================================================================================================

/// Sentinel written to `out_selected[b]` when ALL candidate policies for batch item `b` are
/// disallowed by the host-owned hard safety mask (or have zero habit prior).
pub const EFE_REFUSAL_SENTINEL: u32 = 0xFFFF_FFFFu32;

/// Fuses multi-step Expected Free Energy (EFE) evaluation across all candidate policies in ONE pass:
///
///   `G(pi) = sum_t [ KL(Q(o_t|pi) || C(o)) + E_{Q(s_t|pi)} H(A[:, s_t]) ]`
///          `= risk + ambiguity == extrinsic_cost - epistemic_info_gain`
///
/// Applies hard host-owned safety masks (`safety_mask == 0 => exact 0.0` probability, never
/// entering softmax normalization). When ALL policies for a batch item are masked/inadmissible,
/// sets `out_refused[b] = 1`, `out_selected[b] = EFE_REFUSAL_SENTINEL`, and `out_q_pi[b, *] = 0.0`.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn fused_efe_active_inference<F: Float>(
    belief_q: &Array<F>,         // [B, n_states]
    mat_a: &Array<F>,            // [n_actions, n_outcomes, n_states]
    mat_b: &Array<F>,            // [n_actions, n_states, n_states]
    pref_c: &Array<F>,           // [B, n_outcomes] (strictly positive preferences)
    policies: &Array<u32>,       // [B, n_policies, horizon]
    habits: &Array<F>,           // [B, n_policies]
    safety_mask: &Array<u32>,    // [B, n_policies] (1 = allowed, 0 = hard-masked)
    precision: &Array<F>,        // [B]
    meta: &Array<u32>,           // [B]
    out_q_pi: &mut Array<F>,     // [B, n_policies]
    out_terms: &mut Array<F>,    // [B, n_policies, 5]: [risk, amb, ext, ig, efe]
    out_selected: &mut Array<u32>, // [B]
    out_refused: &mut Array<u32>,  // [B]
    #[comptime] n_policies: usize,
    #[comptime] horizon: usize,
    #[comptime] n_states: usize,
    #[comptime] n_outcomes: usize,
    #[comptime] tgt: Target,
) {
    let batch = meta[0] as usize;
    let b = CUBE_POS as usize;
    if b < batch {
        let prec = f32::cast_from(precision[b]);
        let q_base = b * n_states;
        let c_base = b * n_outcomes;
        let p_base = b * n_policies;

        island! {
            cuda | rocm | metal | vulkan | webgpu => {
                let pi = UNIT_POS as usize;
                let mut smem_logit = SharedMemory::<f32>::new(n_policies);
                let mut smem_valid = SharedMemory::<u32>::new(n_policies);
                let mut smem_prob = SharedMemory::<f32>::new(n_policies);

                let mut state = Array::<f32>::new(n_states);
                let mut next_s = Array::<f32>::new(n_states);
                let mut qo = Array::<f32>::new(n_outcomes);

                for s in 0..n_states {
                    state[s] = f32::cast_from(belief_q[q_base + s]);
                }

                let mut risk_tot = 0.0f32;
                let mut amb_tot = 0.0f32;
                let mut ext_tot = 0.0f32;
                let mut ig_tot = 0.0f32;

                let pol_off = (p_base + pi) * horizon;
                for h in 0..horizon {
                    let act = policies[pol_off + h] as usize;
                    let b_act = act * n_states * n_states;
                    let a_act = act * n_outcomes * n_states;

                    // Transition prediction: next_s = B[act] @ state
                    for sp in 0..n_states {
                        let mut acc = 0.0f32;
                        let row = b_act + sp * n_states;
                        for s in 0..n_states {
                            acc += f32::cast_from(mat_b[row + s]) * state[s];
                        }
                        next_s[sp] = acc;
                    }
                    for s in 0..n_states {
                        state[s] = next_s[s];
                    }

                    // Predictive outcome marginal: qo = A[act] @ state
                    for o in 0..n_outcomes {
                        let mut acc = 0.0f32;
                        let row = a_act + o * n_states;
                        for s in 0..n_states {
                            acc += f32::cast_from(mat_a[row + s]) * state[s];
                        }
                        qo[o] = acc;
                    }

                    // Ambiguity: E_{Q(s)} [ H(A[act, :, s]) ]
                    let mut amb = 0.0f32;
                    for s in 0..n_states {
                        let mut h_col = 0.0f32;
                        for o in 0..n_outcomes {
                            let a_os = f32::cast_from(mat_a[a_act + o * n_states + s]);
                            if a_os > 0.0f32 {
                                h_col -= a_os * a_os.ln();
                            }
                        }
                        amb += state[s] * h_col;
                    }

                    // Risk, extrinsic cost, outcome entropy, epistemic information gain
                    let mut risk = 0.0f32;
                    let mut ext = 0.0f32;
                    let mut h_o = 0.0f32;
                    for o in 0..n_outcomes {
                        let qov = qo[o];
                        let ln_c = f32::cast_from(pref_c[c_base + o]).ln();
                        ext -= qov * ln_c;
                        if qov > 0.0f32 {
                            let ln_q = qov.ln();
                            risk += qov * (ln_q - ln_c);
                            h_o -= qov * ln_q;
                        }
                    }
                    let mut ig = h_o - amb;
                    if ig < 0.0f32 {
                        ig = 0.0f32;
                    }

                    risk_tot += risk;
                    amb_tot += amb;
                    ext_tot += ext;
                    ig_tot += ig;
                }

                let efe = risk_tot + amb_tot;
                let t_off = (p_base + pi) * 5;
                out_terms[t_off] = F::cast_from(risk_tot);
                out_terms[t_off + 1] = F::cast_from(amb_tot);
                out_terms[t_off + 2] = F::cast_from(ext_tot);
                out_terms[t_off + 3] = F::cast_from(ig_tot);
                out_terms[t_off + 4] = F::cast_from(efe);

                // Hard host-owned safety mask before softmax
                let hab = f32::cast_from(habits[p_base + pi]);
                let allowed = safety_mask[p_base + pi] != 0u32 && hab > 0.0f32;
                if allowed {
                    smem_valid[pi] = 1u32;
                    smem_logit[pi] = hab.ln() - prec * efe;
                } else {
                    smem_valid[pi] = 0u32;
                    smem_logit[pi] = f32::new(-3.4e38f32);
                }
                sync_cube();

                // Deterministic masked softmax + refusal sentinel + first-argmax tie breaking
                if pi == 0 {
                    let mut n_valid: u32 = 0u32;
                    let mut max_logit = f32::new(-3.4e38f32);
                    for k in 0..n_policies {
                        if smem_valid[k] != 0u32 {
                            let lg = smem_logit[k];
                            if n_valid == 0u32 || lg > max_logit {
                                max_logit = lg;
                            }
                            n_valid += 1u32;
                        }
                    }

                    if n_valid == 0u32 {
                        for k in 0..n_policies {
                            smem_prob[k] = 0.0f32;
                        }
                        out_selected[b] = 0xFFFF_FFFFu32;
                        out_refused[b] = 1u32;
                    } else {
                        let mut norm = 0.0f32;
                        for k in 0..n_policies {
                            if smem_valid[k] != 0u32 {
                                let w = (smem_logit[k] - max_logit).exp();
                                smem_prob[k] = w;
                                norm += w;
                            } else {
                                smem_prob[k] = 0.0f32;
                            }
                        }
                        let mut best_idx: u32 = 0u32;
                        let mut best_p = f32::new(-1.0f32);
                        for k in 0..n_policies {
                            if smem_valid[k] != 0u32 {
                                let pk = smem_prob[k] / norm;
                                smem_prob[k] = pk;
                                if pk > best_p {
                                    best_p = pk;
                                    best_idx = k as u32;
                                }
                            } else {
                                smem_prob[k] = 0.0f32;
                            }
                        }
                        out_selected[b] = best_idx;
                        out_refused[b] = 0u32;
                    }
                }
                sync_cube();

                out_q_pi[p_base + pi] = F::cast_from(smem_prob[pi]);
            }
            default => {
                let mut state = Array::<f32>::new(n_states);
                let mut next_s = Array::<f32>::new(n_states);
                let mut qo = Array::<f32>::new(n_outcomes);
                let mut logits = Array::<f32>::new(n_policies);
                let mut valid = Array::<u32>::new(n_policies);
                let mut probs = Array::<f32>::new(n_policies);

                let mut n_valid: u32 = 0u32;
                let mut max_logit = f32::new(-3.4e38f32);

                for pi in 0..n_policies {
                    for s in 0..n_states {
                        state[s] = f32::cast_from(belief_q[q_base + s]);
                    }
                    let mut risk_tot = 0.0f32;
                    let mut amb_tot = 0.0f32;
                    let mut ext_tot = 0.0f32;
                    let mut ig_tot = 0.0f32;

                    let pol_off = (p_base + pi) * horizon;
                    for h in 0..horizon {
                        let act = policies[pol_off + h] as usize;
                        let b_act = act * n_states * n_states;
                        let a_act = act * n_outcomes * n_states;

                        for sp in 0..n_states {
                            let mut acc = 0.0f32;
                            let row = b_act + sp * n_states;
                            for s in 0..n_states {
                                acc += f32::cast_from(mat_b[row + s]) * state[s];
                            }
                            next_s[sp] = acc;
                        }
                        for s in 0..n_states {
                            state[s] = next_s[s];
                        }

                        for o in 0..n_outcomes {
                            let mut acc = 0.0f32;
                            let row = a_act + o * n_states;
                            for s in 0..n_states {
                                acc += f32::cast_from(mat_a[row + s]) * state[s];
                            }
                            qo[o] = acc;
                        }

                        let mut amb = 0.0f32;
                        for s in 0..n_states {
                            let mut h_col = 0.0f32;
                            for o in 0..n_outcomes {
                                let a_os = f32::cast_from(mat_a[a_act + o * n_states + s]);
                                if a_os > 0.0f32 {
                                    h_col -= a_os * a_os.ln();
                                }
                            }
                            amb += state[s] * h_col;
                        }

                        let mut risk = 0.0f32;
                        let mut ext = 0.0f32;
                        let mut h_o = 0.0f32;
                        for o in 0..n_outcomes {
                            let qov = qo[o];
                            let ln_c = f32::cast_from(pref_c[c_base + o]).ln();
                            ext -= qov * ln_c;
                            if qov > 0.0f32 {
                                let ln_q = qov.ln();
                                risk += qov * (ln_q - ln_c);
                                h_o -= qov * ln_q;
                            }
                        }
                        let mut ig = h_o - amb;
                        if ig < 0.0f32 {
                            ig = 0.0f32;
                        }

                        risk_tot += risk;
                        amb_tot += amb;
                        ext_tot += ext;
                        ig_tot += ig;
                    }

                    let efe = risk_tot + amb_tot;
                    let t_off = (p_base + pi) * 5;
                    out_terms[t_off] = F::cast_from(risk_tot);
                    out_terms[t_off + 1] = F::cast_from(amb_tot);
                    out_terms[t_off + 2] = F::cast_from(ext_tot);
                    out_terms[t_off + 3] = F::cast_from(ig_tot);
                    out_terms[t_off + 4] = F::cast_from(efe);

                    let hab = f32::cast_from(habits[p_base + pi]);
                    if safety_mask[p_base + pi] != 0u32 && hab > 0.0f32 {
                        let lg = hab.ln() - prec * efe;
                        valid[pi] = 1u32;
                        logits[pi] = lg;
                        if n_valid == 0u32 || lg > max_logit {
                            max_logit = lg;
                        }
                        n_valid += 1u32;
                    } else {
                        valid[pi] = 0u32;
                        logits[pi] = f32::new(-3.4e38f32);
                    }
                }

                if n_valid == 0u32 {
                    for pi in 0..n_policies {
                        out_q_pi[p_base + pi] = F::new(0.0f32);
                    }
                    out_selected[b] = 0xFFFF_FFFFu32;
                    out_refused[b] = 1u32;
                } else {
                    let mut norm = 0.0f32;
                    for pi in 0..n_policies {
                        if valid[pi] != 0u32 {
                            let w = (logits[pi] - max_logit).exp();
                            probs[pi] = w;
                            norm += w;
                        } else {
                            probs[pi] = 0.0f32;
                        }
                    }
                    let mut best_idx: u32 = 0u32;
                    let mut best_p = f32::new(-1.0f32);
                    for pi in 0..n_policies {
                        if valid[pi] != 0u32 {
                            let pk = probs[pi] / norm;
                            out_q_pi[p_base + pi] = F::cast_from(pk);
                            if pk > best_p {
                                best_p = pk;
                                best_idx = pi as u32;
                            }
                        } else {
                            out_q_pi[p_base + pi] = F::new(0.0f32);
                        }
                    }
                    out_selected[b] = best_idx;
                    out_refused[b] = 0u32;
                }
            }
        }
    }
}

/// Output tuple of [`fused_efe_active_inference`].
#[derive(Clone, Debug)]
pub struct EfeOutput {
    pub q_pi: Vec<f32>,
    pub terms: Vec<f32>, // [B, n_policies, 5]
    pub selected: Vec<u32>,
    pub refused: Vec<u32>,
}

/// Pure-Rust CPU oracle for [`fused_efe_active_inference`].
#[allow(clippy::too_many_arguments)]
pub fn fused_efe_active_inference_ref(
    belief_q: &[f32],
    mat_a: &[f32],
    mat_b: &[f32],
    pref_c: &[f32],
    policies: &[u32],
    habits: &[f32],
    safety_mask: &[u32],
    precision: &[f32],
    batch: usize,
    n_policies: usize,
    horizon: usize,
    n_states: usize,
    n_outcomes: usize,
) -> EfeOutput {
    let mut q_pi = vec![0.0f32; batch * n_policies];
    let mut terms = vec![0.0f32; batch * n_policies * 5];
    let mut selected = vec![0u32; batch];
    let mut refused = vec![0u32; batch];

    let mut state = vec![0.0f32; n_states];
    let mut next_s = vec![0.0f32; n_states];
    let mut qo = vec![0.0f32; n_outcomes];
    let mut logits = vec![0.0f32; n_policies];
    let mut valid = vec![false; n_policies];

    for b in 0..batch {
        let prec = precision[b];
        let q_base = b * n_states;
        let c_base = b * n_outcomes;
        let p_base = b * n_policies;
        let mut n_valid = 0usize;
        let mut max_logit = f32::NEG_INFINITY;

        for pi in 0..n_policies {
            state.copy_from_slice(&belief_q[q_base..q_base + n_states]);
            let (mut risk_tot, mut amb_tot, mut ext_tot, mut ig_tot) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let pol_off = (p_base + pi) * horizon;

            for h in 0..horizon {
                let act = policies[pol_off + h] as usize;
                let b_act = act * n_states * n_states;
                let a_act = act * n_outcomes * n_states;

                for sp in 0..n_states {
                    let row = b_act + sp * n_states;
                    next_s[sp] = (0..n_states).map(|s| mat_b[row + s] * state[s]).sum();
                }
                state.copy_from_slice(&next_s);

                for o in 0..n_outcomes {
                    let row = a_act + o * n_states;
                    qo[o] = (0..n_states).map(|s| mat_a[row + s] * state[s]).sum();
                }

                let mut amb = 0.0f32;
                for s in 0..n_states {
                    let mut h_col = 0.0f32;
                    for o in 0..n_outcomes {
                        let a_os = mat_a[a_act + o * n_states + s];
                        if a_os > 0.0f32 {
                            h_col -= a_os * a_os.ln();
                        }
                    }
                    amb += state[s] * h_col;
                }

                let (mut risk, mut ext, mut h_o) = (0.0f32, 0.0f32, 0.0f32);
                for o in 0..n_outcomes {
                    let qov = qo[o];
                    let ln_c = pref_c[c_base + o].ln();
                    ext -= qov * ln_c;
                    if qov > 0.0f32 {
                        let ln_q = qov.ln();
                        risk += qov * (ln_q - ln_c);
                        h_o -= qov * ln_q;
                    }
                }
                let ig = (h_o - amb).max(0.0f32);
                risk_tot += risk;
                amb_tot += amb;
                ext_tot += ext;
                ig_tot += ig;
            }

            let efe = risk_tot + amb_tot;
            let t_off = (p_base + pi) * 5;
            terms[t_off] = risk_tot;
            terms[t_off + 1] = amb_tot;
            terms[t_off + 2] = ext_tot;
            terms[t_off + 3] = ig_tot;
            terms[t_off + 4] = efe;

            let hab = habits[p_base + pi];
            if safety_mask[p_base + pi] != 0 && hab > 0.0f32 {
                let lg = hab.ln() - prec * efe;
                valid[pi] = true;
                logits[pi] = lg;
                if lg > max_logit {
                    max_logit = lg;
                }
                n_valid += 1;
            } else {
                valid[pi] = false;
                logits[pi] = f32::NEG_INFINITY;
            }
        }

        if n_valid == 0 {
            selected[b] = EFE_REFUSAL_SENTINEL;
            refused[b] = 1;
        } else {
            let mut norm = 0.0f32;
            for pi in 0..n_policies {
                if valid[pi] {
                    let w = (logits[pi] - max_logit).exp();
                    q_pi[p_base + pi] = w;
                    norm += w;
                } else {
                    q_pi[p_base + pi] = 0.0f32;
                }
            }
            let mut best_idx = 0u32;
            let mut best_p = -1.0f32;
            for pi in 0..n_policies {
                if valid[pi] {
                    let pk = q_pi[p_base + pi] / norm;
                    q_pi[p_base + pi] = pk;
                    if pk > best_p {
                        best_p = pk;
                        best_idx = pi as u32;
                    }
                } else {
                    q_pi[p_base + pi] = 0.0f32;
                }
            }
            selected[b] = best_idx;
            refused[b] = 0;
        }
    }

    EfeOutput {
        q_pi,
        terms,
        selected,
        refused,
    }
}

/// Host launch + benchmark for [`fused_efe_active_inference`].
#[allow(clippy::too_many_arguments)]
pub fn fused_efe_active_inference_bench<R: Runtime>(
    client: &ComputeClient<R>,
    belief_q: &[f32],
    mat_a: &[f32],
    mat_b: &[f32],
    pref_c: &[f32],
    policies: &[u32],
    habits: &[f32],
    safety_mask: &[u32],
    precision: &[f32],
    batch: usize,
    n_policies: usize,
    horizon: usize,
    n_states: usize,
    n_outcomes: usize,
    warmup: usize,
    samples: usize,
    pipe_iters: usize,
) -> (EfeOutput, BenchStats) {
    let tgt = Target::of(client);
    let block_x = match tgt {
        Target::Cpu => 1u32,
        _ => n_policies as u32,
    };
    let qh = client.create_from_slice(f32::as_bytes(belief_q));
    let ah = client.create_from_slice(f32::as_bytes(mat_a));
    let bh = client.create_from_slice(f32::as_bytes(mat_b));
    let ch = client.create_from_slice(f32::as_bytes(pref_c));
    let polh = client.create_from_slice(u32::as_bytes(policies));
    let habh = client.create_from_slice(f32::as_bytes(habits));
    let mskh = client.create_from_slice(u32::as_bytes(safety_mask));
    let prch = client.create_from_slice(f32::as_bytes(precision));
    let metah = client.create_from_slice(u32::as_bytes(&[batch as u32]));
    let out_q_len = batch * n_policies;
    let out_t_len = batch * n_policies * 5;
    let oqh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_q_len]));
    let oth = client.create_from_slice(f32::as_bytes(&vec![0.0f32; out_t_len]));
    let osh = client.create_from_slice(u32::as_bytes(&vec![0u32; batch]));
    let orh = client.create_from_slice(u32::as_bytes(&vec![0u32; batch]));

    let launch = |c: &ComputeClient<R>| unsafe {
        fused_efe_active_inference::launch_unchecked::<f32, R>(
            c,
            Grid::Static(batch as u32, 1, 1),
            Block::new_1d(block_x),
            ArrayArg::from_raw_parts(qh.clone(), belief_q.len()),
            ArrayArg::from_raw_parts(ah.clone(), mat_a.len()),
            ArrayArg::from_raw_parts(bh.clone(), mat_b.len()),
            ArrayArg::from_raw_parts(ch.clone(), pref_c.len()),
            ArrayArg::from_raw_parts(polh.clone(), policies.len()),
            ArrayArg::from_raw_parts(habh.clone(), habits.len()),
            ArrayArg::from_raw_parts(mskh.clone(), safety_mask.len()),
            ArrayArg::from_raw_parts(prch.clone(), precision.len()),
            ArrayArg::from_raw_parts(metah.clone(), 1),
            ArrayArg::from_raw_parts(oqh.clone(), out_q_len),
            ArrayArg::from_raw_parts(oth.clone(), out_t_len),
            ArrayArg::from_raw_parts(osh.clone(), batch),
            ArrayArg::from_raw_parts(orh.clone(), batch),
            n_policies,
            horizon,
            n_states,
            n_outcomes,
            tgt,
        );
    };

    for _ in 0..warmup {
        launch(client);
    }
    let _ = client.read_one_unchecked(orh.clone());

    let mut lat_us = Vec::with_capacity(samples.max(1));
    for _ in 0..samples.max(1) {
        let t0 = Instant::now();
        launch(client);
        let _ = client.read_one_unchecked(orh.clone());
        lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let t_pipe = Instant::now();
    for _ in 0..pipe_iters.max(1) {
        launch(client);
    }
    let ref_bytes = client.read_one_unchecked(orh);
    let kernel_only_us = t_pipe.elapsed().as_secs_f64() * 1e6 / pipe_iters.max(1) as f64;

    let out = EfeOutput {
        q_pi: f32::from_bytes(&client.read_one_unchecked(oqh)).to_vec(),
        terms: f32::from_bytes(&client.read_one_unchecked(oth)).to_vec(),
        selected: u32::from_bytes(&client.read_one_unchecked(osh)).to_vec(),
        refused: u32::from_bytes(&ref_bytes).to_vec(),
    };

    let bytes_moved = (belief_q.len()
        + mat_a.len()
        + mat_b.len()
        + pref_c.len()
        + policies.len()
        + habits.len()
        + safety_mask.len()
        + precision.len()
        + out_q_len
        + out_t_len
        + 2 * batch)
        * 4;
    let stats = compute_bench_stats(
        &mut lat_us,
        kernel_only_us,
        (batch * n_policies) as f64,
        bytes_moved,
    );
    (out, stats)
}

// ================================================================================================
// 4. Fused V-JEPA 2 Predictor + Reversible Conditional Decoder (`fused_vjepa_predict_and_decode`)
// ================================================================================================

/// Packed memory layout for [`fused_vjepa_predict_and_decode`].
#[derive(Clone, Copy, Debug)]
pub struct VjepaLayout {
    pub d_lat: usize,
    pub d_ff: usize,
    pub d_out: usize, // even; d_half = d_out / 2
}

impl VjepaLayout {
    pub const fn d_half(&self) -> usize {
        self.d_out / 2
    }
    pub const fn pred_off_norm(&self) -> usize {
        0
    }
    pub const fn pred_off_w_gate(&self) -> usize {
        self.d_lat
    }
    pub const fn pred_off_w_up(&self) -> usize {
        self.pred_off_w_gate() + self.d_ff * self.d_lat
    }
    pub const fn pred_off_w_down(&self) -> usize {
        self.pred_off_w_up() + self.d_ff * self.d_lat
    }
    pub const fn pred_total_weights(&self) -> usize {
        self.pred_off_w_down() + self.d_lat * self.d_ff
    }

    pub const fn dec_stage_stride(&self) -> usize {
        let dh = self.d_half();
        2 * dh * (dh + self.d_lat + 1)
    }
    pub const fn dec_total_weights(&self) -> usize {
        2 * self.dec_stage_stride()
    }
}

/// Fuses V-JEPA 2 masked latent prediction (RMSNorm + SwiGLU residual predictor predicting target
/// latent `z_hat_{t+k}` + masked L2 and cosine JEPA energy against EMA target `z_ema_{t+k}`) AND a
/// 2-stage stop-gradient **reversible conditional affine-coupling decoder** `D_psi(x | z_hat)`
/// reconstructing structured telemetry/visual grid frames + exact `log|det J|` in ONE GPU pass.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn fused_vjepa_predict_and_decode<F: Float>(
    z_ctx: &Array<F>,       // [N, d_lat]
    pos_cond: &Array<F>,    // [N, d_lat]
    z_ema: &Array<F>,       // [N, d_lat]
    u_base: &Array<F>,      // [N, d_out]
    pred_w: &Array<F>,      // packed predictor weights
    dec_w: &Array<F>,       // packed 2-stage reversible coupling weights
    pred_mask: &Array<u32>, // [N] (1 = target masked -> compute JEPA energy, 0 = visible)
    cfg: &Array<f32>,       // [eps, scale_clamp]
    meta: &Array<u32>,      // [N]
    z_pred: &mut Array<F>,  // [N, d_lat]
    x_recon: &mut Array<F>, // [N, d_out]
    metrics: &mut Array<F>, // [N, 3]: [jepa_l2, jepa_cos, log_det_j]
    #[comptime] d_lat: usize,
    #[comptime] d_ff: usize,
    #[comptime] d_out: usize,
    #[comptime] tgt: Target,
) {
    let n_tokens = meta[0] as usize;
    let n = CUBE_POS as usize;
    if n < n_tokens {
        let d_half = d_out / 2;
        let off_wg = d_lat;
        let off_wu = off_wg + d_ff * d_lat;
        let off_wd = off_wu + d_ff * d_lat;

        let dec_sy_len = d_half * d_half;
        let dec_sz_len = d_half * d_lat;
        let dec_half_stride = dec_sy_len + dec_sz_len + d_half;
        let dec_stage_stride = 2 * dec_half_stride;

        let eps = cfg[0];
        let s_clamp = cfg[1];
        let inv_dlat = 1.0f32 / f32::cast_from(d_lat as u32);
        let z_base = n * d_lat;
        let u_off = n * d_out;
        let is_masked = pred_mask[n] != 0u32;

        island! {
            cuda | rocm | metal | vulkan | webgpu => {
                let t = UNIT_POS as usize;
                let mut smem_x = SharedMemory::<f32>::new(d_lat);
                let mut smem_red = SharedMemory::<f32>::new(d_ff);
                let mut smem_h = SharedMemory::<f32>::new(d_ff);
                let mut smem_zhat = SharedMemory::<f32>::new(d_lat);
                let mut smem_y1 = SharedMemory::<f32>::new(d_half);
                let mut smem_y2 = SharedMemory::<f32>::new(d_half);
                let mut smem_s1 = SharedMemory::<f32>::new(d_half);
                let mut smem_s2 = SharedMemory::<f32>::new(d_half);

                // Step 1: x = z_ctx + pos_cond, prep RMSNorm sum-of-squares
                if t < d_lat {
                    let xv = f32::cast_from(z_ctx[z_base + t]) + f32::cast_from(pos_cond[z_base + t]);
                    smem_x[t] = xv;
                    smem_red[t] = xv * xv;
                } else {
                    smem_red[t] = 0.0f32;
                }
                if t < d_half {
                    smem_y1[t] = f32::cast_from(u_base[u_off + t]);
                    smem_y2[t] = f32::cast_from(u_base[u_off + d_half + t]);
                }
                sync_cube();

                let mut stride = CUBE_DIM / 2;
                while stride > 0 {
                    if UNIT_POS < stride {
                        let v = smem_red[(UNIT_POS + stride) as usize];
                        smem_red[t] += v;
                    }
                    sync_cube();
                    stride /= 2;
                }
                let denom = (smem_red[0] * inv_dlat + eps).sqrt();
                if t < d_lat {
                    smem_x[t] = (smem_x[t] / denom) * f32::cast_from(pred_w[t]);
                }
                sync_cube();

                // Step 2: SwiGLU hidden across all d_ff threads in parallel
                let wg_row = off_wg + t * d_lat;
                let wu_row = off_wu + t * d_lat;
                let mut g_acc = 0.0f32;
                let mut u_acc = 0.0f32;
                for k in 0..d_lat {
                    let xk = smem_x[k];
                    g_acc += f32::cast_from(pred_w[wg_row + k]) * xk;
                    u_acc += f32::cast_from(pred_w[wu_row + k]) * xk;
                }
                smem_h[t] = silu_f32(g_acc) * u_acc;
                sync_cube();

                // Step 3: Down projection + residual z_hat
                if t < d_lat {
                    let wd_row = off_wd + t * d_ff;
                    let mut d_acc = 0.0f32;
                    for j in 0..d_ff {
                        d_acc += f32::cast_from(pred_w[wd_row + j]) * smem_h[j];
                    }
                    let zh = f32::cast_from(z_ctx[z_base + t]) + d_acc;
                    smem_zhat[t] = zh;
                    z_pred[z_base + t] = F::cast_from(zh);
                }
                sync_cube();

                // Step 4: Reversible Conditional Decoder Stage 1: y2' = y2 * exp(s1(y1, z_hat)) + t1(y1, z_hat)
                if t < d_half {
                    let s1_y_row = t * d_half;
                    let s1_z_row = dec_sy_len + t * d_lat;
                    let s1_b = dec_sy_len + dec_sz_len + t;
                    let t1_y_row = dec_half_stride + t * d_half;
                    let t1_z_row = dec_half_stride + dec_sy_len + t * d_lat;
                    let t1_b = dec_half_stride + dec_sy_len + dec_sz_len + t;

                    let mut s1 = f32::cast_from(dec_w[s1_b]);
                    let mut t1 = f32::cast_from(dec_w[t1_b]);
                    for k in 0..d_half {
                        let yk = smem_y1[k];
                        s1 += f32::cast_from(dec_w[s1_y_row + k]) * yk;
                        t1 += f32::cast_from(dec_w[t1_y_row + k]) * yk;
                    }
                    for k in 0..d_lat {
                        let zk = smem_zhat[k];
                        s1 += f32::cast_from(dec_w[s1_z_row + k]) * zk;
                        t1 += f32::cast_from(dec_w[t1_z_row + k]) * zk;
                    }
                    let s1c = clamp_f32(s1, -s_clamp, s_clamp);
                    smem_s1[t] = s1c;
                    smem_y2[t] = smem_y2[t] * s1c.exp() + t1;
                }
                sync_cube();

                // Step 5: Reversible Conditional Decoder Stage 2: y1' = y1 * exp(s2(y2', z_hat)) + t2(y2', z_hat)
                if t < d_half {
                    let st2 = dec_stage_stride;
                    let s2_y_row = st2 + t * d_half;
                    let s2_z_row = st2 + dec_sy_len + t * d_lat;
                    let s2_b = st2 + dec_sy_len + dec_sz_len + t;
                    let t2_y_row = st2 + dec_half_stride + t * d_half;
                    let t2_z_row = st2 + dec_half_stride + dec_sy_len + t * d_lat;
                    let t2_b = st2 + dec_half_stride + dec_sy_len + dec_sz_len + t;

                    let mut s2 = f32::cast_from(dec_w[s2_b]);
                    let mut t2 = f32::cast_from(dec_w[t2_b]);
                    for k in 0..d_half {
                        let yk = smem_y2[k];
                        s2 += f32::cast_from(dec_w[s2_y_row + k]) * yk;
                        t2 += f32::cast_from(dec_w[t2_y_row + k]) * yk;
                    }
                    for k in 0..d_lat {
                        let zk = smem_zhat[k];
                        s2 += f32::cast_from(dec_w[s2_z_row + k]) * zk;
                        t2 += f32::cast_from(dec_w[t2_z_row + k]) * zk;
                    }
                    let s2c = clamp_f32(s2, -s_clamp, s_clamp);
                    smem_s2[t] = s2c;
                    let y1_new = smem_y1[t] * s2c.exp() + t2;
                    x_recon[u_off + t] = F::cast_from(y1_new);
                    x_recon[u_off + d_half + t] = F::cast_from(smem_y2[t]);
                }
                sync_cube();

                // Step 6: JEPA L2/Cosine energy + exact log|det J|
                if t == 0 {
                    let mut l2 = 0.0f32;
                    let mut cos_e = 0.0f32;
                    if is_masked {
                        let mut dot_p = 0.0f32;
                        let mut n1 = 0.0f32;
                        let mut n2 = 0.0f32;
                        let mut sq = 0.0f32;
                        for k in 0..d_lat {
                            let a_v = smem_zhat[k];
                            let b_v = f32::cast_from(z_ema[z_base + k]);
                            let diff = a_v - b_v;
                            sq += diff * diff;
                            dot_p += a_v * b_v;
                            n1 += a_v * a_v;
                            n2 += b_v * b_v;
                        }
                        l2 = sq * inv_dlat;
                        cos_e = 1.0f32 - dot_p / ((n1 + eps).sqrt() * (n2 + eps).sqrt());
                    }
                    let mut log_det = 0.0f32;
                    for k in 0..d_half {
                        log_det += smem_s1[k] + smem_s2[k];
                    }
                    let m_off = n * 3;
                    metrics[m_off] = F::cast_from(l2);
                    metrics[m_off + 1] = F::cast_from(cos_e);
                    metrics[m_off + 2] = F::cast_from(log_det);
                }
            }
            default => {
                let mut x_buf = Array::<f32>::new(d_lat);
                let mut h_buf = Array::<f32>::new(d_ff);
                let mut zhat = Array::<f32>::new(d_lat);
                let mut y1 = Array::<f32>::new(d_half);
                let mut y2 = Array::<f32>::new(d_half);

                let mut ss = 0.0f32;
                for k in 0..d_lat {
                    let xv = f32::cast_from(z_ctx[z_base + k]) + f32::cast_from(pos_cond[z_base + k]);
                    x_buf[k] = xv;
                    ss += xv * xv;
                }
                let denom = (ss * inv_dlat + eps).sqrt();
                for k in 0..d_lat {
                    x_buf[k] = (x_buf[k] / denom) * f32::cast_from(pred_w[k]);
                }

                for j in 0..d_ff {
                    let wg_row = off_wg + j * d_lat;
                    let wu_row = off_wu + j * d_lat;
                    let mut g_acc = 0.0f32;
                    let mut u_acc = 0.0f32;
                    for k in 0..d_lat {
                        let xk = x_buf[k];
                        g_acc += f32::cast_from(pred_w[wg_row + k]) * xk;
                        u_acc += f32::cast_from(pred_w[wu_row + k]) * xk;
                    }
                    h_buf[j] = silu_f32(g_acc) * u_acc;
                }

                for k in 0..d_lat {
                    let wd_row = off_wd + k * d_ff;
                    let mut d_acc = 0.0f32;
                    for j in 0..d_ff {
                        d_acc += f32::cast_from(pred_w[wd_row + j]) * h_buf[j];
                    }
                    let zh = f32::cast_from(z_ctx[z_base + k]) + d_acc;
                    zhat[k] = zh;
                    z_pred[z_base + k] = F::cast_from(zh);
                }

                for k in 0..d_half {
                    y1[k] = f32::cast_from(u_base[u_off + k]);
                    y2[k] = f32::cast_from(u_base[u_off + d_half + k]);
                }

                let mut log_det = 0.0f32;
                // Stage 1
                for k in 0..d_half {
                    let s1_y_row = k * d_half;
                    let s1_z_row = dec_sy_len + k * d_lat;
                    let s1_b = dec_sy_len + dec_sz_len + k;
                    let t1_y_row = dec_half_stride + k * d_half;
                    let t1_z_row = dec_half_stride + dec_sy_len + k * d_lat;
                    let t1_b = dec_half_stride + dec_sy_len + dec_sz_len + k;

                    let mut s1 = f32::cast_from(dec_w[s1_b]);
                    let mut t1 = f32::cast_from(dec_w[t1_b]);
                    for j in 0..d_half {
                        let yj = y1[j];
                        s1 += f32::cast_from(dec_w[s1_y_row + j]) * yj;
                        t1 += f32::cast_from(dec_w[t1_y_row + j]) * yj;
                    }
                    for j in 0..d_lat {
                        let zj = zhat[j];
                        s1 += f32::cast_from(dec_w[s1_z_row + j]) * zj;
                        t1 += f32::cast_from(dec_w[t1_z_row + j]) * zj;
                    }
                    let s1c = clamp_f32(s1, -s_clamp, s_clamp);
                    log_det += s1c;
                    y2[k] = y2[k] * s1c.exp() + t1;
                }
                // Stage 2
                let st2 = dec_stage_stride;
                for k in 0..d_half {
                    let s2_y_row = st2 + k * d_half;
                    let s2_z_row = st2 + dec_sy_len + k * d_lat;
                    let s2_b = st2 + dec_sy_len + dec_sz_len + k;
                    let t2_y_row = st2 + dec_half_stride + k * d_half;
                    let t2_z_row = st2 + dec_half_stride + dec_sy_len + k * d_lat;
                    let t2_b = st2 + dec_half_stride + dec_sy_len + dec_sz_len + k;

                    let mut s2 = f32::cast_from(dec_w[s2_b]);
                    let mut t2 = f32::cast_from(dec_w[t2_b]);
                    for j in 0..d_half {
                        let yj = y2[j];
                        s2 += f32::cast_from(dec_w[s2_y_row + j]) * yj;
                        t2 += f32::cast_from(dec_w[t2_y_row + j]) * yj;
                    }
                    for j in 0..d_lat {
                        let zj = zhat[j];
                        s2 += f32::cast_from(dec_w[s2_z_row + j]) * zj;
                        t2 += f32::cast_from(dec_w[t2_z_row + j]) * zj;
                    }
                    let s2c = clamp_f32(s2, -s_clamp, s_clamp);
                    log_det += s2c;
                    let y1_new = y1[k] * s2c.exp() + t2;
                    x_recon[u_off + k] = F::cast_from(y1_new);
                    x_recon[u_off + d_half + k] = F::cast_from(y2[k]);
                }

                let mut l2 = 0.0f32;
                let mut cos_e = 0.0f32;
                if is_masked {
                    let mut dot_p = 0.0f32;
                    let mut n1 = 0.0f32;
                    let mut n2 = 0.0f32;
                    let mut sq = 0.0f32;
                    for k in 0..d_lat {
                        let a_v = zhat[k];
                        let b_v = f32::cast_from(z_ema[z_base + k]);
                        let diff = a_v - b_v;
                        sq += diff * diff;
                        dot_p += a_v * b_v;
                        n1 += a_v * a_v;
                        n2 += b_v * b_v;
                    }
                    l2 = sq * inv_dlat;
                    cos_e = 1.0f32 - dot_p / ((n1 + eps).sqrt() * (n2 + eps).sqrt());
                }
                let m_off = n * 3;
                metrics[m_off] = F::cast_from(l2);
                metrics[m_off + 1] = F::cast_from(cos_e);
                metrics[m_off + 2] = F::cast_from(log_det);
            }
        }
    }
}

/// Output tuple of [`fused_vjepa_predict_and_decode`].
#[derive(Clone, Debug)]
pub struct VjepaDecodeOutput {
    pub z_pred: Vec<f32>,
    pub x_recon: Vec<f32>,
    pub metrics: Vec<f32>, // [N, 3]: [jepa_l2, jepa_cos, log_det_j]
}

/// Pure-Rust CPU oracle for [`fused_vjepa_predict_and_decode`].
#[allow(clippy::too_many_arguments)]
pub fn fused_vjepa_predict_and_decode_ref(
    z_ctx: &[f32],
    pos_cond: &[f32],
    z_ema: &[f32],
    u_base: &[f32],
    pred_w: &[f32],
    dec_w: &[f32],
    pred_mask: &[u32],
    n_tokens: usize,
    layout: VjepaLayout,
    eps: f32,
    s_clamp: f32,
) -> VjepaDecodeOutput {
    let d_lat = layout.d_lat;
    let d_ff = layout.d_ff;
    let d_out = layout.d_out;
    let d_half = layout.d_half();
    let off_wg = layout.pred_off_w_gate();
    let off_wu = layout.pred_off_w_up();
    let off_wd = layout.pred_off_w_down();
    let dec_sy_len = d_half * d_half;
    let dec_sz_len = d_half * d_lat;
    let dec_half_stride = dec_sy_len + dec_sz_len + d_half;
    let dec_stage_stride = 2 * dec_half_stride;

    let mut z_pred = vec![0.0f32; n_tokens * d_lat];
    let mut x_recon = vec![0.0f32; n_tokens * d_out];
    let mut metrics = vec![0.0f32; n_tokens * 3];

    let mut x_buf = vec![0.0f32; d_lat];
    let mut h_buf = vec![0.0f32; d_ff];
    let mut y1 = vec![0.0f32; d_half];
    let mut y2 = vec![0.0f32; d_half];

    for n in 0..n_tokens {
        let zb = n * d_lat;
        let ub = n * d_out;
        let mut ss = 0.0f32;
        for k in 0..d_lat {
            let xv = z_ctx[zb + k] + pos_cond[zb + k];
            x_buf[k] = xv;
            ss += xv * xv;
        }
        let denom = (ss / d_lat as f32 + eps).sqrt();
        for k in 0..d_lat {
            x_buf[k] = (x_buf[k] / denom) * pred_w[k];
        }
        for j in 0..d_ff {
            let wg = off_wg + j * d_lat;
            let wu = off_wu + j * d_lat;
            let (mut g_acc, mut u_acc) = (0.0f32, 0.0f32);
            for k in 0..d_lat {
                g_acc += pred_w[wg + k] * x_buf[k];
                u_acc += pred_w[wu + k] * x_buf[k];
            }
            h_buf[j] = silu_cpu(g_acc) * u_acc;
        }
        for k in 0..d_lat {
            let wd = off_wd + k * d_ff;
            let d_acc: f32 = (0..d_ff).map(|j| pred_w[wd + j] * h_buf[j]).sum();
            z_pred[zb + k] = z_ctx[zb + k] + d_acc;
        }
        let zhat = &z_pred[zb..zb + d_lat];

        y1.copy_from_slice(&u_base[ub..ub + d_half]);
        y2.copy_from_slice(&u_base[ub + d_half..ub + d_out]);

        let mut log_det = 0.0f32;
        for k in 0..d_half {
            let s1_y = k * d_half;
            let s1_z = dec_sy_len + k * d_lat;
            let s1_b = dec_sy_len + dec_sz_len + k;
            let t1_y = dec_half_stride + k * d_half;
            let t1_z = dec_half_stride + dec_sy_len + k * d_lat;
            let t1_b = dec_half_stride + dec_sy_len + dec_sz_len + k;
            let mut s1 = dec_w[s1_b];
            let mut t1 = dec_w[t1_b];
            for j in 0..d_half {
                s1 += dec_w[s1_y + j] * y1[j];
                t1 += dec_w[t1_y + j] * y1[j];
            }
            for j in 0..d_lat {
                s1 += dec_w[s1_z + j] * zhat[j];
                t1 += dec_w[t1_z + j] * zhat[j];
            }
            let s1c = clamp_cpu(s1, -s_clamp, s_clamp);
            log_det += s1c;
            y2[k] = y2[k] * s1c.exp() + t1;
        }
        let st2 = dec_stage_stride;
        for k in 0..d_half {
            let s2_y = st2 + k * d_half;
            let s2_z = st2 + dec_sy_len + k * d_lat;
            let s2_b = st2 + dec_sy_len + dec_sz_len + k;
            let t2_y = st2 + dec_half_stride + k * d_half;
            let t2_z = st2 + dec_half_stride + dec_sy_len + k * d_lat;
            let t2_b = st2 + dec_half_stride + dec_sy_len + dec_sz_len + k;
            let mut s2 = dec_w[s2_b];
            let mut t2 = dec_w[t2_b];
            for j in 0..d_half {
                s2 += dec_w[s2_y + j] * y2[j];
                t2 += dec_w[t2_y + j] * y2[j];
            }
            for j in 0..d_lat {
                s2 += dec_w[s2_z + j] * zhat[j];
                t2 += dec_w[t2_z + j] * zhat[j];
            }
            let s2c = clamp_cpu(s2, -s_clamp, s_clamp);
            log_det += s2c;
            x_recon[ub + k] = y1[k] * s2c.exp() + t2;
            x_recon[ub + d_half + k] = y2[k];
        }

        let (mut l2, mut cos_e) = (0.0f32, 0.0f32);
        if pred_mask[n] != 0 {
            let (mut dot_p, mut n1, mut n2, mut sq) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..d_lat {
                let a_v = zhat[k];
                let b_v = z_ema[zb + k];
                let diff = a_v - b_v;
                sq += diff * diff;
                dot_p += a_v * b_v;
                n1 += a_v * a_v;
                n2 += b_v * b_v;
            }
            l2 = sq / d_lat as f32;
            cos_e = 1.0f32 - dot_p / ((n1 + eps).sqrt() * (n2 + eps).sqrt());
        }
        metrics[n * 3] = l2;
        metrics[n * 3 + 1] = cos_e;
        metrics[n * 3 + 2] = log_det;
    }

    VjepaDecodeOutput {
        z_pred,
        x_recon,
        metrics,
    }
}

/// Analytical inverse `D_psi^{-1}(x_recon | z_hat)` proving the reversible conditional decoder is
/// an exact lossless bijection (`invert(decode(u | z)) == u`).
pub fn vjepa_reversible_decoder_invert_cpu(
    x_recon: &[f32],
    z_hat: &[f32],
    dec_w: &[f32],
    n_tokens: usize,
    layout: VjepaLayout,
    s_clamp: f32,
) -> Vec<f32> {
    let d_lat = layout.d_lat;
    let d_out = layout.d_out;
    let d_half = layout.d_half();
    let dec_sy_len = d_half * d_half;
    let dec_sz_len = d_half * d_lat;
    let dec_half_stride = dec_sy_len + dec_sz_len + d_half;
    let dec_stage_stride = 2 * dec_half_stride;

    let mut u_rec = vec![0.0f32; n_tokens * d_out];
    for n in 0..n_tokens {
        let ub = n * d_out;
        let zb = n * d_lat;
        let z = &z_hat[zb..zb + d_lat];
        let y1_2 = &x_recon[ub..ub + d_half];
        let y2_1 = &x_recon[ub + d_half..ub + d_out];

        // Invert Stage 2: y1 = (y1_2 - t2(y2_1, z)) * exp(-s2(y2_1, z))
        let mut y1 = vec![0.0f32; d_half];
        let st2 = dec_stage_stride;
        for k in 0..d_half {
            let s2_y = st2 + k * d_half;
            let s2_z = st2 + dec_sy_len + k * d_lat;
            let s2_b = st2 + dec_sy_len + dec_sz_len + k;
            let t2_y = st2 + dec_half_stride + k * d_half;
            let t2_z = st2 + dec_half_stride + dec_sy_len + k * d_lat;
            let t2_b = st2 + dec_half_stride + dec_sy_len + dec_sz_len + k;
            let mut s2 = dec_w[s2_b];
            let mut t2 = dec_w[t2_b];
            for j in 0..d_half {
                s2 += dec_w[s2_y + j] * y2_1[j];
                t2 += dec_w[t2_y + j] * y2_1[j];
            }
            for j in 0..d_lat {
                s2 += dec_w[s2_z + j] * z[j];
                t2 += dec_w[t2_z + j] * z[j];
            }
            let s2c = clamp_cpu(s2, -s_clamp, s_clamp);
            y1[k] = (y1_2[k] - t2) * (-s2c).exp();
        }
        // Invert Stage 1: y2 = (y2_1 - t1(y1, z)) * exp(-s1(y1, z))
        let mut y2 = vec![0.0f32; d_half];
        for k in 0..d_half {
            let s1_y = k * d_half;
            let s1_z = dec_sy_len + k * d_lat;
            let s1_b = dec_sy_len + dec_sz_len + k;
            let t1_y = dec_half_stride + k * d_half;
            let t1_z = dec_half_stride + dec_sy_len + k * d_lat;
            let t1_b = dec_half_stride + dec_sy_len + dec_sz_len + k;
            let mut s1 = dec_w[s1_b];
            let mut t1 = dec_w[t1_b];
            for j in 0..d_half {
                s1 += dec_w[s1_y + j] * y1[j];
                t1 += dec_w[t1_y + j] * y1[j];
            }
            for j in 0..d_lat {
                s1 += dec_w[s1_z + j] * z[j];
                t1 += dec_w[t1_z + j] * z[j];
            }
            let s1c = clamp_cpu(s1, -s_clamp, s_clamp);
            y2[k] = (y2_1[k] - t1) * (-s1c).exp();
        }
        u_rec[ub..ub + d_half].copy_from_slice(&y1);
        u_rec[ub + d_half..ub + d_out].copy_from_slice(&y2);
    }
    u_rec
}

/// Host launch + benchmark for [`fused_vjepa_predict_and_decode`].
#[allow(clippy::too_many_arguments)]
pub fn fused_vjepa_predict_and_decode_bench<R: Runtime>(
    client: &ComputeClient<R>,
    z_ctx: &[f32],
    pos_cond: &[f32],
    z_ema: &[f32],
    u_base: &[f32],
    pred_w: &[f32],
    dec_w: &[f32],
    pred_mask: &[u32],
    n_tokens: usize,
    layout: VjepaLayout,
    eps: f32,
    s_clamp: f32,
    warmup: usize,
    samples: usize,
    pipe_iters: usize,
) -> (VjepaDecodeOutput, BenchStats) {
    let tgt = Target::of(client);
    let block_x = match tgt {
        Target::Cpu => 1u32,
        _ => layout.d_ff as u32,
    };
    let zch = client.create_from_slice(f32::as_bytes(z_ctx));
    let pch = client.create_from_slice(f32::as_bytes(pos_cond));
    let zeh = client.create_from_slice(f32::as_bytes(z_ema));
    let ubh = client.create_from_slice(f32::as_bytes(u_base));
    let pwh = client.create_from_slice(f32::as_bytes(pred_w));
    let dwh = client.create_from_slice(f32::as_bytes(dec_w));
    let mskh = client.create_from_slice(u32::as_bytes(pred_mask));
    let cfgh = client.create_from_slice(f32::as_bytes(&[eps, s_clamp]));
    let metah = client.create_from_slice(u32::as_bytes(&[n_tokens as u32]));
    let zp_len = n_tokens * layout.d_lat;
    let xr_len = n_tokens * layout.d_out;
    let mt_len = n_tokens * 3;
    let zph = client.create_from_slice(f32::as_bytes(&vec![0.0f32; zp_len]));
    let xrh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; xr_len]));
    let mth = client.create_from_slice(f32::as_bytes(&vec![0.0f32; mt_len]));

    let launch = |c: &ComputeClient<R>| unsafe {
        fused_vjepa_predict_and_decode::launch_unchecked::<f32, R>(
            c,
            Grid::Static(n_tokens as u32, 1, 1),
            Block::new_1d(block_x),
            ArrayArg::from_raw_parts(zch.clone(), z_ctx.len()),
            ArrayArg::from_raw_parts(pch.clone(), pos_cond.len()),
            ArrayArg::from_raw_parts(zeh.clone(), z_ema.len()),
            ArrayArg::from_raw_parts(ubh.clone(), u_base.len()),
            ArrayArg::from_raw_parts(pwh.clone(), pred_w.len()),
            ArrayArg::from_raw_parts(dwh.clone(), dec_w.len()),
            ArrayArg::from_raw_parts(mskh.clone(), pred_mask.len()),
            ArrayArg::from_raw_parts(cfgh.clone(), 2),
            ArrayArg::from_raw_parts(metah.clone(), 1),
            ArrayArg::from_raw_parts(zph.clone(), zp_len),
            ArrayArg::from_raw_parts(xrh.clone(), xr_len),
            ArrayArg::from_raw_parts(mth.clone(), mt_len),
            layout.d_lat,
            layout.d_ff,
            layout.d_out,
            tgt,
        );
    };

    for _ in 0..warmup {
        launch(client);
    }
    let _ = client.read_one_unchecked(mth.clone());

    let mut lat_us = Vec::with_capacity(samples.max(1));
    for _ in 0..samples.max(1) {
        let t0 = Instant::now();
        launch(client);
        let _ = client.read_one_unchecked(mth.clone());
        lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let t_pipe = Instant::now();
    for _ in 0..pipe_iters.max(1) {
        launch(client);
    }
    let mt_bytes = client.read_one_unchecked(mth);
    let kernel_only_us = t_pipe.elapsed().as_secs_f64() * 1e6 / pipe_iters.max(1) as f64;

    let out = VjepaDecodeOutput {
        z_pred: f32::from_bytes(&client.read_one_unchecked(zph)).to_vec(),
        x_recon: f32::from_bytes(&client.read_one_unchecked(xrh)).to_vec(),
        metrics: f32::from_bytes(&mt_bytes).to_vec(),
    };

    let bytes_moved = (z_ctx.len()
        + pos_cond.len()
        + z_ema.len()
        + u_base.len()
        + pred_w.len()
        + dec_w.len()
        + pred_mask.len()
        + zp_len
        + xr_len
        + mt_len)
        * 4;
    let stats = compute_bench_stats(&mut lat_us, kernel_only_us, n_tokens as f64, bytes_moved);
    (out, stats)
}

// ================================================================================================
// 5. Fused Sparse Belief Graph Separator Step (`fused_sparse_graph_separator_step`)
// ================================================================================================

/// Fuses batched linear-Gaussian separator message passing (`fwd` and `bwd` cavity precision/eta
/// updates across directed factor edges `u -> v`: `x_v = alpha * x_u + beta + N(0, 1/tau)`) AND
/// exact closed-form diagonal Gaussian KL surprise priority scoring in ONE GPU kernel.
///
/// Purely data-parallel across `(batch, edge)` with zero barriers — lowers identically to CUDA,
/// ROCm, Vulkan, Metal, WebGPU, and CPU.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn fused_sparse_graph_separator_step<F: Float>(
    node_prec: &Array<F>,       // [B, N_nodes, D]
    node_eta: &Array<F>,        // [B, N_nodes, D]
    edge_src: &Array<u32>,      // [E_edges]
    edge_dst: &Array<u32>,      // [E_edges]
    factor_params: &Array<F>,   // [B, E_edges, 3 * D] -> [alpha(D), beta(D), tau(D)]
    msg_fwd_in: &Array<F>,      // [B, E_edges, 2 * D] -> [prec(D), eta(D)]
    msg_bwd_in: &Array<F>,      // [B, E_edges, 2 * D] -> [prec(D), eta(D)]
    cfg: &Array<f32>,           // [eps_prec, damping]
    meta: &Array<u32>,          // [B, N_nodes, E_edges]
    msg_fwd_out: &mut Array<F>, // [B, E_edges, 2 * D]
    msg_bwd_out: &mut Array<F>, // [B, E_edges, 2 * D]
    surprise_kl: &mut Array<F>, // [B, E_edges]
    #[comptime] dim: usize,
) {
    let gid = ABSOLUTE_POS;
    let batch = meta[0] as usize;
    let n_nodes = meta[1] as usize;
    let e_edges = meta[2] as usize;
    let total = batch * e_edges;
    if gid < total {
        let b = gid / e_edges;
        let e = gid % e_edges;
        let u = edge_src[e] as usize;
        let v = edge_dst[e] as usize;

        let eps_prec = cfg[0];
        let damp = cfg[1];
        let keep = 1.0f32 - damp;

        let u_base = (b * n_nodes + u) * dim;
        let v_base = (b * n_nodes + v) * dim;
        let fp_base = gid * (3 * dim);
        let m_base = gid * (2 * dim);

        let mut kl_total = 0.0f32;
        for d in 0..dim {
            let prec_u = f32::cast_from(node_prec[u_base + d]);
            let eta_u = f32::cast_from(node_eta[u_base + d]);
            let prec_v = f32::cast_from(node_prec[v_base + d]);
            let eta_v = f32::cast_from(node_eta[v_base + d]);

            let alpha = f32::cast_from(factor_params[fp_base + d]);
            let beta = f32::cast_from(factor_params[fp_base + dim + d]);
            let tau = f32::cast_from(factor_params[fp_base + 2 * dim + d]);

            let old_fp = f32::cast_from(msg_fwd_in[m_base + d]);
            let old_fe = f32::cast_from(msg_fwd_in[m_base + dim + d]);
            let old_bp = f32::cast_from(msg_bwd_in[m_base + d]);
            let old_be = f32::cast_from(msg_bwd_in[m_base + dim + d]);

            // 1. Forward cavity at u -> new forward message u -> v
            let mut cav_pu = prec_u - old_bp;
            if cav_pu < eps_prec {
                cav_pu = eps_prec;
            }
            let cav_eu = eta_u - old_be;
            let mu_cav_u = cav_eu / cav_pu;
            let var_fwd = (alpha * alpha) / cav_pu + 1.0f32 / tau;
            let raw_fp = 1.0f32 / var_fwd;
            let raw_fe = raw_fp * (alpha * mu_cav_u + beta);

            let new_fp = keep * old_fp + damp * raw_fp;
            let new_fe = keep * old_fe + damp * raw_fe;

            // 2. Backward cavity at v -> new backward message v -> u
            let mut cav_pv = prec_v - old_fp;
            if cav_pv < eps_prec {
                cav_pv = eps_prec;
            }
            let cav_ev = eta_v - old_fe;
            let mu_cav_v = cav_ev / cav_pv;
            let p_eff = (cav_pv * tau) / (cav_pv + tau);
            let raw_bp = (alpha * alpha) * p_eff;
            let raw_be = alpha * p_eff * (mu_cav_v - beta);

            let new_bp = keep * old_bp + damp * raw_bp;
            let new_be = keep * old_be + damp * raw_be;

            msg_fwd_out[m_base + d] = F::cast_from(new_fp);
            msg_fwd_out[m_base + dim + d] = F::cast_from(new_fe);
            msg_bwd_out[m_base + d] = F::cast_from(new_bp);
            msg_bwd_out[m_base + dim + d] = F::cast_from(new_be);

            // 3. Diagonal Gaussian KL surprise priority: KL(Q_new_v || Q_old_v) + KL(Q_new_u || Q_old_u)
            let mut p0_v = prec_v;
            if p0_v < eps_prec {
                p0_v = eps_prec;
            }
            let mut p1_v = cav_pv + new_fp;
            if p1_v < eps_prec {
                p1_v = eps_prec;
            }
            let mu0_v = eta_v / p0_v;
            let mu1_v = (cav_ev + new_fe) / p1_v;
            kl_total += gaussian_kl_1d(p1_v, mu1_v, p0_v, mu0_v);

            let mut p0_u = prec_u;
            if p0_u < eps_prec {
                p0_u = eps_prec;
            }
            let mut p1_u = cav_pu + new_bp;
            if p1_u < eps_prec {
                p1_u = eps_prec;
            }
            let mu0_u = eta_u / p0_u;
            let mu1_u = (cav_eu + new_be) / p1_u;
            kl_total += gaussian_kl_1d(p1_u, mu1_u, p0_u, mu0_u);
        }

        surprise_kl[gid] = F::cast_from(kl_total);
    }
}

/// Output tuple of [`fused_sparse_graph_separator_step`].
#[derive(Clone, Debug)]
pub struct SeparatorStepOutput {
    pub msg_fwd_out: Vec<f32>,
    pub msg_bwd_out: Vec<f32>,
    pub surprise_kl: Vec<f32>,
}

/// Pure-Rust CPU oracle for [`fused_sparse_graph_separator_step`].
#[allow(clippy::too_many_arguments)]
pub fn fused_sparse_graph_separator_step_ref(
    node_prec: &[f32],
    node_eta: &[f32],
    edge_src: &[u32],
    edge_dst: &[u32],
    factor_params: &[f32],
    msg_fwd_in: &[f32],
    msg_bwd_in: &[f32],
    batch: usize,
    n_nodes: usize,
    e_edges: usize,
    dim: usize,
    eps_prec: f32,
    damp: f32,
) -> SeparatorStepOutput {
    let total = batch * e_edges;
    let keep = 1.0f32 - damp;
    let mut msg_fwd_out = vec![0.0f32; total * 2 * dim];
    let mut msg_bwd_out = vec![0.0f32; total * 2 * dim];
    let mut surprise_kl = vec![0.0f32; total];

    for gid in 0..total {
        let b = gid / e_edges;
        let e = gid % e_edges;
        let u = edge_src[e] as usize;
        let v = edge_dst[e] as usize;
        let u_base = (b * n_nodes + u) * dim;
        let v_base = (b * n_nodes + v) * dim;
        let fp_base = gid * (3 * dim);
        let m_base = gid * (2 * dim);

        let mut kl_total = 0.0f32;
        for d in 0..dim {
            let prec_u = node_prec[u_base + d];
            let eta_u = node_eta[u_base + d];
            let prec_v = node_prec[v_base + d];
            let eta_v = node_eta[v_base + d];

            let alpha = factor_params[fp_base + d];
            let beta = factor_params[fp_base + dim + d];
            let tau = factor_params[fp_base + 2 * dim + d];

            let old_fp = msg_fwd_in[m_base + d];
            let old_fe = msg_fwd_in[m_base + dim + d];
            let old_bp = msg_bwd_in[m_base + d];
            let old_be = msg_bwd_in[m_base + dim + d];

            let cav_pu = (prec_u - old_bp).max(eps_prec);
            let cav_eu = eta_u - old_be;
            let mu_cav_u = cav_eu / cav_pu;
            let var_fwd = (alpha * alpha) / cav_pu + 1.0f32 / tau;
            let raw_fp = 1.0f32 / var_fwd;
            let raw_fe = raw_fp * (alpha * mu_cav_u + beta);
            let new_fp = keep * old_fp + damp * raw_fp;
            let new_fe = keep * old_fe + damp * raw_fe;

            let cav_pv = (prec_v - old_fp).max(eps_prec);
            let cav_ev = eta_v - old_fe;
            let mu_cav_v = cav_ev / cav_pv;
            let p_eff = (cav_pv * tau) / (cav_pv + tau);
            let raw_bp = (alpha * alpha) * p_eff;
            let raw_be = alpha * p_eff * (mu_cav_v - beta);
            let new_bp = keep * old_bp + damp * raw_bp;
            let new_be = keep * old_be + damp * raw_be;

            msg_fwd_out[m_base + d] = new_fp;
            msg_fwd_out[m_base + dim + d] = new_fe;
            msg_bwd_out[m_base + d] = new_bp;
            msg_bwd_out[m_base + dim + d] = new_be;

            let p0_v = prec_v.max(eps_prec);
            let p1_v = (cav_pv + new_fp).max(eps_prec);
            kl_total += gaussian_kl_1d_cpu(p1_v, (cav_ev + new_fe) / p1_v, p0_v, eta_v / p0_v);

            let p0_u = prec_u.max(eps_prec);
            let p1_u = (cav_pu + new_bp).max(eps_prec);
            kl_total += gaussian_kl_1d_cpu(p1_u, (cav_eu + new_be) / p1_u, p0_u, eta_u / p0_u);
        }
        surprise_kl[gid] = kl_total;
    }

    SeparatorStepOutput {
        msg_fwd_out,
        msg_bwd_out,
        surprise_kl,
    }
}

/// Host launch + benchmark for [`fused_sparse_graph_separator_step`].
#[allow(clippy::too_many_arguments)]
pub fn fused_sparse_graph_separator_step_bench<R: Runtime>(
    client: &ComputeClient<R>,
    node_prec: &[f32],
    node_eta: &[f32],
    edge_src: &[u32],
    edge_dst: &[u32],
    factor_params: &[f32],
    msg_fwd_in: &[f32],
    msg_bwd_in: &[f32],
    batch: usize,
    n_nodes: usize,
    e_edges: usize,
    dim: usize,
    eps_prec: f32,
    damp: f32,
    warmup: usize,
    samples: usize,
    pipe_iters: usize,
) -> (SeparatorStepOutput, BenchStats) {
    let total = batch * e_edges;
    let msg_len = total * 2 * dim;
    let block = 64u32;
    let grid = (total as u32).div_ceil(block);

    let nph = client.create_from_slice(f32::as_bytes(node_prec));
    let neh = client.create_from_slice(f32::as_bytes(node_eta));
    let esh = client.create_from_slice(u32::as_bytes(edge_src));
    let edh = client.create_from_slice(u32::as_bytes(edge_dst));
    let fph = client.create_from_slice(f32::as_bytes(factor_params));
    let mfih = client.create_from_slice(f32::as_bytes(msg_fwd_in));
    let mbih = client.create_from_slice(f32::as_bytes(msg_bwd_in));
    let cfgh = client.create_from_slice(f32::as_bytes(&[eps_prec, damp]));
    let metah = client.create_from_slice(u32::as_bytes(&[
        batch as u32,
        n_nodes as u32,
        e_edges as u32,
    ]));
    let mfoh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; msg_len]));
    let mboh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; msg_len]));
    let klh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; total]));

    let launch = |c: &ComputeClient<R>| unsafe {
        fused_sparse_graph_separator_step::launch_unchecked::<f32, R>(
            c,
            Grid::Static(grid, 1, 1),
            Block::new_1d(block),
            ArrayArg::from_raw_parts(nph.clone(), node_prec.len()),
            ArrayArg::from_raw_parts(neh.clone(), node_eta.len()),
            ArrayArg::from_raw_parts(esh.clone(), edge_src.len()),
            ArrayArg::from_raw_parts(edh.clone(), edge_dst.len()),
            ArrayArg::from_raw_parts(fph.clone(), factor_params.len()),
            ArrayArg::from_raw_parts(mfih.clone(), msg_fwd_in.len()),
            ArrayArg::from_raw_parts(mbih.clone(), msg_bwd_in.len()),
            ArrayArg::from_raw_parts(cfgh.clone(), 2),
            ArrayArg::from_raw_parts(metah.clone(), 3),
            ArrayArg::from_raw_parts(mfoh.clone(), msg_len),
            ArrayArg::from_raw_parts(mboh.clone(), msg_len),
            ArrayArg::from_raw_parts(klh.clone(), total),
            dim,
        );
    };

    for _ in 0..warmup {
        launch(client);
    }
    let _ = client.read_one_unchecked(klh.clone());

    let mut lat_us = Vec::with_capacity(samples.max(1));
    for _ in 0..samples.max(1) {
        let t0 = Instant::now();
        launch(client);
        let _ = client.read_one_unchecked(klh.clone());
        lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let t_pipe = Instant::now();
    for _ in 0..pipe_iters.max(1) {
        launch(client);
    }
    let kl_bytes = client.read_one_unchecked(klh);
    let kernel_only_us = t_pipe.elapsed().as_secs_f64() * 1e6 / pipe_iters.max(1) as f64;

    let out = SeparatorStepOutput {
        msg_fwd_out: f32::from_bytes(&client.read_one_unchecked(mfoh)).to_vec(),
        msg_bwd_out: f32::from_bytes(&client.read_one_unchecked(mboh)).to_vec(),
        surprise_kl: f32::from_bytes(&kl_bytes).to_vec(),
    };

    let bytes_moved = (node_prec.len()
        + node_eta.len()
        + edge_src.len()
        + edge_dst.len()
        + factor_params.len()
        + msg_fwd_in.len()
        + msg_bwd_in.len()
        + 2 * msg_len
        + total)
        * 4;
    let stats = compute_bench_stats(&mut lat_us, kernel_only_us, total as f64, bytes_moved);
    (out, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversible_decoder_is_exact_bijection_on_cpu_oracle() {
        let layout = VjepaLayout {
            d_lat: 32,
            d_ff: 64,
            d_out: 16,
        };
        let n_tokens = 12;
        let mut s = 0x517CC1B7_27220A95u64;
        let mut next = |amp: f32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 20001) as f32 / 10000.0 - 1.0) * amp
        };
        let z_ctx: Vec<f32> = (0..n_tokens * layout.d_lat).map(|_| next(0.8)).collect();
        let pos_cond: Vec<f32> = (0..n_tokens * layout.d_lat).map(|_| next(0.3)).collect();
        let z_ema: Vec<f32> = (0..n_tokens * layout.d_lat).map(|_| next(0.8)).collect();
        let u_base: Vec<f32> = (0..n_tokens * layout.d_out).map(|_| next(1.0)).collect();
        let pred_w: Vec<f32> = (0..layout.pred_total_weights()).map(|_| next(0.15)).collect();
        let dec_w: Vec<f32> = (0..layout.dec_total_weights()).map(|_| next(0.12)).collect();
        let mask: Vec<u32> = (0..n_tokens).map(|i| (i % 2) as u32).collect();

        let out = fused_vjepa_predict_and_decode_ref(
            &z_ctx, &pos_cond, &z_ema, &u_base, &pred_w, &dec_w, &mask, n_tokens, layout, 1e-5, 2.0,
        );
        let u_inv = vjepa_reversible_decoder_invert_cpu(
            &out.x_recon,
            &out.z_pred,
            &dec_w,
            n_tokens,
            layout,
            2.0,
        );
        let max_err = u_base
            .iter()
            .zip(&u_inv)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "reversible conditional decoder inversion error too large: {max_err:.2e}"
        );
    }

    #[test]
    fn efe_oracle_decomposition_and_all_masked_refusal() {
        let (b, p, h, s, o, a) = (2usize, 8usize, 3usize, 4usize, 4usize, 2usize);
        let belief_q = vec![0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25];
        let mut mat_a = vec![0.0f32; a * o * s];
        let mut mat_b = vec![0.0f32; a * s * s];
        for act in 0..a {
            for st in 0..s {
                let mut sum_a = 0.0f32;
                let mut sum_b = 0.0f32;
                for i in 0..o {
                    let v = if i == (st + act) % o { 0.7 } else { 0.1 };
                    mat_a[act * o * s + i * s + st] = v;
                    sum_a += v;
                }
                for i in 0..o {
                    mat_a[act * o * s + i * s + st] /= sum_a;
                }
                for sp in 0..s {
                    let v = if sp == (st + act + 1) % s { 0.75 } else { 0.0833333 };
                    mat_b[act * s * s + sp * s + st] = v;
                    sum_b += v;
                }
                for sp in 0..s {
                    mat_b[act * s * s + sp * s + st] /= sum_b;
                }
            }
        }
        let pref_c = vec![0.5, 0.25, 0.15, 0.10, 0.10, 0.20, 0.30, 0.40];
        let policies: Vec<u32> = (0..b * p * h).map(|i| ((i / h + i) % a) as u32).collect();
        let habits = vec![1.0f32 / p as f32; b * p];
        // Batch 0: half masked; Batch 1: ALL masked -> must refuse
        let mut mask = vec![0u32; b * p];
        for pi in 0..p {
            mask[pi] = if pi % 2 == 0 { 1 } else { 0 };
        }
        let precision = vec![2.0f32; b];

        let out = fused_efe_active_inference_ref(
            &belief_q, &mat_a, &mat_b, &pref_c, &policies, &habits, &mask, &precision, b, p, h, s,
            o,
        );
        // Check exact EFE identity: risk + ambiguity == extrinsic - info_gain
        for idx in 0..b * p {
            let t = &out.terms[idx * 5..(idx + 1) * 5];
            let lhs = t[0] + t[1];
            let rhs = t[2] - t[3];
            assert!((lhs - rhs).abs() < 1e-5, "EFE identity mismatch: {lhs} vs {rhs}");
            assert!((lhs - t[4]).abs() < 1e-6);
        }
        // Batch 0: masked policies have exact 0.0 probability
        assert_eq!(out.refused[0], 0);
        for pi in 0..p {
            if mask[pi] == 0 {
                assert_eq!(out.q_pi[pi], 0.0f32);
            }
        }
        // Batch 1: all masked -> refusal sentinel + exact zero probs
        assert_eq!(out.refused[1], 1);
        assert_eq!(out.selected[1], EFE_REFUSAL_SENTINEL);
        for pi in 0..p {
            assert_eq!(out.q_pi[p + pi], 0.0f32);
        }
    }
}
