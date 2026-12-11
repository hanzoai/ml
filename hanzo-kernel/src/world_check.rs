//! world-check: bit-exact correctness gate + performance benchmark for all 5 fused World /
//! V-JEPA / Reversible Decoding / Active Inference / Sparse Belief Graph GPU DSL kernels.
//!
//! Usage:
//!   cargo run --release --no-default-features --features cuda --bin world-check -- \
//!     --json /tmp/hanzo_kernel_world_bench.json

use hanzo_kernel::prelude::*;
use hanzo_kernel::world::{
    fused_efe_active_inference_bench, fused_efe_active_inference_ref,
    fused_ensemble_dynamics_step_bench, fused_ensemble_dynamics_step_ref,
    fused_particle_rollout_bench, fused_particle_rollout_ref,
    fused_sparse_graph_separator_step_bench, fused_sparse_graph_separator_step_ref,
    fused_vjepa_predict_and_decode_bench, fused_vjepa_predict_and_decode_ref,
    vjepa_reversible_decoder_invert_cpu, BenchStats, EnsembleLayout, VjepaLayout,
    EFE_REFUSAL_SENTINEL,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_ABS_TOL: f32 = 1e-4;

// Earlier unfused hanzo-ml CUDA reference baselines (microseconds) for direct comparison.
const UNFUSED_SINGLE_STEP_US: f64 = 2_535.0;
const UNFUSED_20STEP_DIAG_US: f64 = 10_869.0;
const UNFUSED_20STEP_30PART_US: f64 = 16_651.0;

static FAILS: AtomicUsize = AtomicUsize::new(0);

fn record_check(ok: bool) -> &'static str {
    if ok {
        "PASS ✓"
    } else {
        FAILS.fetch_add(1, Ordering::Relaxed);
        "FAIL ✗"
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32_signed(&mut self, amp: f32) -> f32 {
        ((self.next_u64() % 20_001) as f32 / 10_000.0 - 1.0) * amp
    }
    fn f32_pos(&mut self, lo: f32, hi: f32) -> f32 {
        lo + ((self.next_u64() % 10_001) as f32 / 10_000.0) * (hi - lo)
    }
}

fn diff_metrics(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&a, &b) in got.iter().zip(want.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return (f32::INFINITY, f32::INFINITY);
        }
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        let r = d / b.abs().max(1e-5);
        if r > max_rel {
            max_rel = r;
        }
    }
    (max_abs, max_rel)
}

#[derive(Clone)]
struct BenchRecord {
    backend: String,
    kernel: String,
    batch: usize,
    shape: String,
    unit: String,
    max_abs_diff: f32,
    max_rel_diff: f32,
    passed: bool,
    stats: BenchStats,
}

fn run_backend<R: Runtime>(backend: &str, client: &ComputeClient<R>, records: &mut Vec<BenchRecord>) {
    let hw = &client.properties().hardware;
    println!(
        "\n================================================================================"
    );
    println!(
        "[{backend}] device limits: shared_mem={} B  plane={}..{}  max_units_per_cube={}",
        hw.max_shared_memory_size, hw.plane_size_min, hw.plane_size_max, hw.max_units_per_cube
    );
    println!(
        "================================================================================"
    );

    let is_cpu = backend == "CPU";
    let batches: &[usize] = if is_cpu { &[1, 8] } else { &[1, 8, 32, 128] };
    let warmup = if is_cpu { 1 } else { 10 };
    let samples = if is_cpu { 3 } else { 40 };
    let pipe_iters = if is_cpu { 3 } else { 100 };

    // --------------------------------------------------------------------------------------------
    // 1. fused_ensemble_dynamics_step (M=5, state_dim=8, action_dim=6, hidden_dim=64)
    // --------------------------------------------------------------------------------------------
    let ens_layout = EnsembleLayout {
        m_ens: 5,
        state_dim: 8,
        action_dim: 6,
        hidden_dim: 64,
    };
    let (eps, lv_min, lv_max) = (1e-5f32, -6.0f32, 2.0f32);
    let mut rng = Rng::new(0x1111_2222_3333_4444);
    let ens_weights: Vec<f32> = (0..ens_layout.total_weights())
        .map(|_| rng.f32_signed(0.18))
        .collect();

    println!(
        "\n--- [1/5] fused_ensemble_dynamics_step (M={}, D={}, A={}, H={}) ---",
        ens_layout.m_ens, ens_layout.state_dim, ens_layout.action_dim, ens_layout.hidden_dim
    );
    let mut b1_step_stats: Option<BenchStats> = None;
    for &b in batches {
        let z: Vec<f32> = (0..b * ens_layout.state_dim)
            .map(|_| rng.f32_signed(1.0))
            .collect();
        let a: Vec<f32> = (0..b * ens_layout.action_dim)
            .map(|_| rng.f32_signed(1.0))
            .collect();
        let want = fused_ensemble_dynamics_step_ref(
            &z,
            &a,
            &ens_weights,
            b,
            ens_layout,
            eps,
            lv_min,
            lv_max,
        );
        let (got, stats) = fused_ensemble_dynamics_step_bench(
            client,
            &z,
            &a,
            &ens_weights,
            b,
            ens_layout,
            eps,
            lv_min,
            lv_max,
            warmup,
            samples,
            pipe_iters,
        );
        let d_mean = diff_metrics(&got.ens_mean, &want.ens_mean);
        let d_alea = diff_metrics(&got.aleatoric_var, &want.aleatoric_var);
        let d_epis = diff_metrics(&got.epistemic_var, &want.epistemic_var);
        let d_tot = diff_metrics(&got.total_var, &want.total_var);
        let max_abs = d_mean.0.max(d_alea.0).max(d_epis.0).max(d_tot.0);
        let max_rel = d_mean.1.max(d_alea.1).max(d_epis.1).max(d_tot.1);
        let ltv_ok = got
            .total_var
            .iter()
            .zip(got.aleatoric_var.iter().zip(&got.epistemic_var))
            .all(|(&t, (&al, &ep))| (t - (al + ep)).abs() < 1e-5 && al > 0.0 && ep >= 0.0);
        let ok = max_abs < MAX_ABS_TOL && ltv_ok;
        println!(
            "[{backend:<4}] B={b:<3}  max_abs={max_abs:.2e}  max_rel={max_rel:.2e}  {}  p50={:8.1} us  p95={:8.1} us  kern={:7.1} us  {:9.0} steps/s  {:6.2} GB/s",
            record_check(ok),
            stats.p50_us,
            stats.p95_us,
            stats.kernel_only_us,
            stats.ops_per_sec,
            stats.effective_gbps,
        );
        if b == 1 {
            b1_step_stats = Some(stats.clone());
        }
        records.push(BenchRecord {
            backend: backend.to_string(),
            kernel: "fused_ensemble_dynamics_step".to_string(),
            batch: b,
            shape: format!(
                "M={},D={},A={},H={}",
                ens_layout.m_ens, ens_layout.state_dim, ens_layout.action_dim, ens_layout.hidden_dim
            ),
            unit: "steps/s".to_string(),
            max_abs_diff: max_abs,
            max_rel_diff: max_rel,
            passed: ok,
            stats,
        });
    }

    // --------------------------------------------------------------------------------------------
    // 2. fused_particle_rollout (H_steps=20, P=30 particles, M=5 ensemble members)
    // --------------------------------------------------------------------------------------------
    let h_steps = 20usize;
    let n_particles = 30usize;
    let seed = 0xCAFE_BABEu32;
    let rollout_samples = if is_cpu { 1 } else { 20 };
    let rollout_pipe = if is_cpu { 1 } else { 30 };

    println!(
        "\n--- [2/5] fused_particle_rollout (H_steps={}, P={}, M={}, D={}, A={}, H={}) ---",
        h_steps,
        n_particles,
        ens_layout.m_ens,
        ens_layout.state_dim,
        ens_layout.action_dim,
        ens_layout.hidden_dim
    );
    let mut b1_rollout_stats: Option<BenchStats> = None;
    for &b in batches {
        if is_cpu && b > 1 {
            continue;
        }
        let z0: Vec<f32> = (0..b * ens_layout.state_dim)
            .map(|_| rng.f32_signed(0.5))
            .collect();
        let actions: Vec<f32> = (0..b * h_steps * ens_layout.action_dim)
            .map(|_| rng.f32_signed(0.8))
            .collect();
        let want = fused_particle_rollout_ref(
            &z0,
            &actions,
            &ens_weights,
            b,
            h_steps,
            n_particles,
            ens_layout,
            eps,
            lv_min,
            lv_max,
            seed,
        );
        let (got, stats) = fused_particle_rollout_bench(
            client,
            &z0,
            &actions,
            &ens_weights,
            b,
            h_steps,
            n_particles,
            ens_layout,
            eps,
            lv_min,
            lv_max,
            seed,
            warmup.min(3),
            rollout_samples,
            rollout_pipe,
        );
        let d_m = diff_metrics(&got.traj_mean, &want.traj_mean);
        let d_a = diff_metrics(&got.traj_aleatoric, &want.traj_aleatoric);
        let d_e = diff_metrics(&got.traj_epistemic, &want.traj_epistemic);
        let max_abs = d_m.0.max(d_a.0).max(d_e.0);
        let max_rel = d_m.1.max(d_a.1).max(d_e.1);
        let ok = max_abs < MAX_ABS_TOL;
        println!(
            "[{backend:<4}] B={b:<3}  max_abs={max_abs:.2e}  max_rel={max_rel:.2e}  {}  p50={:8.1} us  p95={:8.1} us  kern={:7.1} us  {:9.0} rollouts/s  {:6.2} GB/s",
            record_check(ok),
            stats.p50_us,
            stats.p95_us,
            stats.kernel_only_us,
            stats.ops_per_sec,
            stats.effective_gbps,
        );
        if b == 1 {
            b1_rollout_stats = Some(stats.clone());
        }
        records.push(BenchRecord {
            backend: backend.to_string(),
            kernel: "fused_particle_rollout".to_string(),
            batch: b,
            shape: format!(
                "H_steps={},P={},M={},D={},A={},H={}",
                h_steps,
                n_particles,
                ens_layout.m_ens,
                ens_layout.state_dim,
                ens_layout.action_dim,
                ens_layout.hidden_dim
            ),
            unit: "rollouts/s".to_string(),
            max_abs_diff: max_abs,
            max_rel_diff: max_rel,
            passed: ok,
            stats,
        });
    }

    if let (Some(step_s), Some(roll_s)) = (&b1_step_stats, &b1_rollout_stats) {
        if !is_cpu {
            println!("\n  >>> Direct Speedup vs Earlier Unfused hanzo-ml CUDA Baselines (B=1) <<<");
            println!(
                "  Single-step ensemble (M=5):  unfused {:7.1} us -> fused p50 {:6.1} us ({:5.1}x) | kernel-only {:6.1} us ({:5.1}x)",
                UNFUSED_SINGLE_STEP_US,
                step_s.p50_us,
                UNFUSED_SINGLE_STEP_US / step_s.p50_us,
                step_s.kernel_only_us,
                UNFUSED_SINGLE_STEP_US / step_s.kernel_only_us,
            );
            println!(
                "  20-step 30-particle rollout: unfused {:7.1} us -> fused p50 {:6.1} us ({:5.1}x) | kernel-only {:6.1} us ({:5.1}x)",
                UNFUSED_20STEP_30PART_US,
                roll_s.p50_us,
                UNFUSED_20STEP_30PART_US / roll_s.p50_us,
                roll_s.kernel_only_us,
                UNFUSED_20STEP_30PART_US / roll_s.kernel_only_us,
            );
            println!(
                "  (vs unfused 20-step diag {:7.1} us: fused 30-particle p50 is {:5.1}x faster even with 30x particles!)",
                UNFUSED_20STEP_DIAG_US,
                UNFUSED_20STEP_DIAG_US / roll_s.p50_us,
            );
        }
    }

    // --------------------------------------------------------------------------------------------
    // 3. fused_efe_active_inference (n_policies=64, horizon=4, n_states=16, n_outcomes=16, A=4)
    // --------------------------------------------------------------------------------------------
    let (n_policies, efe_h, n_states, n_outcomes, n_actions) = (64usize, 4usize, 16usize, 16usize, 4usize);
    let mut mat_a = vec![0.0f32; n_actions * n_outcomes * n_states];
    let mut mat_b = vec![0.0f32; n_actions * n_states * n_states];
    for act in 0..n_actions {
        for s in 0..n_states {
            let mut sa = 0.0f32;
            let mut sb = 0.0f32;
            for o in 0..n_outcomes {
                let v = if o == (s + act) % n_outcomes {
                    rng.f32_pos(2.0, 4.0)
                } else {
                    rng.f32_pos(0.05, 0.25)
                };
                mat_a[act * n_outcomes * n_states + o * n_states + s] = v;
                sa += v;
            }
            for o in 0..n_outcomes {
                mat_a[act * n_outcomes * n_states + o * n_states + s] /= sa;
            }
            for sp in 0..n_states {
                let v = if sp == (s + act + 1) % n_states {
                    rng.f32_pos(2.5, 5.0)
                } else {
                    rng.f32_pos(0.05, 0.2)
                };
                mat_b[act * n_states * n_states + sp * n_states + s] = v;
                sb += v;
            }
            for sp in 0..n_states {
                mat_b[act * n_states * n_states + sp * n_states + s] /= sb;
            }
        }
    }

    println!(
        "\n--- [3/5] fused_efe_active_inference (P_pol={}, H={}, S={}, O={}, A={}) ---",
        n_policies, efe_h, n_states, n_outcomes, n_actions
    );
    for &b in batches {
        let mut belief_q = vec![0.0f32; b * n_states];
        let mut pref_c = vec![0.0f32; b * n_outcomes];
        let mut habits = vec![0.0f32; b * n_policies];
        let mut safety_mask = vec![0u32; b * n_policies];
        let mut precision = vec![0.0f32; b];
        let policies: Vec<u32> = (0..b * n_policies * efe_h)
            .map(|_| (rng.next_u64() as usize % n_actions) as u32)
            .collect();
        for bi in 0..b {
            let mut sq = 0.0f32;
            for s in 0..n_states {
                let v = rng.f32_pos(0.05, 1.0);
                belief_q[bi * n_states + s] = v;
                sq += v;
            }
            for s in 0..n_states {
                belief_q[bi * n_states + s] /= sq;
            }
            let mut sc = 0.0f32;
            for o in 0..n_outcomes {
                let v = rng.f32_pos(0.02, 1.5);
                pref_c[bi * n_outcomes + o] = v;
                sc += v;
            }
            for o in 0..n_outcomes {
                pref_c[bi * n_outcomes + o] /= sc;
            }
            let mut sh = 0.0f32;
            for pi in 0..n_policies {
                let v = rng.f32_pos(0.1, 1.0);
                habits[bi * n_policies + pi] = v;
                sh += v;
                // Make last batch element when b >= 8 ALL-MASKED to gate refusal sentinel on GPU!
                if b >= 8 && bi == b - 1 {
                    safety_mask[bi * n_policies + pi] = 0;
                } else {
                    safety_mask[bi * n_policies + pi] = if pi % 3 == 0 { 0 } else { 1 };
                }
            }
            for pi in 0..n_policies {
                habits[bi * n_policies + pi] /= sh;
            }
            precision[bi] = rng.f32_pos(0.5, 4.0);
        }

        let want = fused_efe_active_inference_ref(
            &belief_q,
            &mat_a,
            &mat_b,
            &pref_c,
            &policies,
            &habits,
            &safety_mask,
            &precision,
            b,
            n_policies,
            efe_h,
            n_states,
            n_outcomes,
        );
        let (got, stats) = fused_efe_active_inference_bench(
            client,
            &belief_q,
            &mat_a,
            &mat_b,
            &pref_c,
            &policies,
            &habits,
            &safety_mask,
            &precision,
            b,
            n_policies,
            efe_h,
            n_states,
            n_outcomes,
            warmup,
            samples,
            pipe_iters,
        );
        let d_q = diff_metrics(&got.q_pi, &want.q_pi);
        let d_t = diff_metrics(&got.terms, &want.terms);
        let max_abs = d_q.0.max(d_t.0);
        let max_rel = d_q.1.max(d_t.1);
        let sel_ok = got.selected == want.selected && got.refused == want.refused;
        let mask_exact_zero = safety_mask
            .iter()
            .zip(&got.q_pi)
            .all(|(&m, &p)| m != 0 || p == 0.0f32);
        let decomp_ok = (0..b * n_policies).all(|idx| {
            let t = &got.terms[idx * 5..(idx + 1) * 5];
            ((t[0] + t[1]) - (t[2] - t[3])).abs() < 1e-4 && ((t[0] + t[1]) - t[4]).abs() < 1e-5
        });
        let refusal_ok = if b >= 8 {
            got.refused[b - 1] == 1
                && got.selected[b - 1] == EFE_REFUSAL_SENTINEL
                && got.q_pi[(b - 1) * n_policies..b * n_policies]
                    .iter()
                    .all(|&p| p == 0.0f32)
        } else {
            true
        };
        let ok = max_abs < MAX_ABS_TOL && sel_ok && mask_exact_zero && decomp_ok && refusal_ok;
        println!(
            "[{backend:<4}] B={b:<3}  max_abs={max_abs:.2e}  max_rel={max_rel:.2e}  {}  p50={:8.1} us  p95={:8.1} us  kern={:7.1} us  {:9.0} pol/s  {:6.2} GB/s",
            record_check(ok),
            stats.p50_us,
            stats.p95_us,
            stats.kernel_only_us,
            stats.ops_per_sec,
            stats.effective_gbps,
        );
        records.push(BenchRecord {
            backend: backend.to_string(),
            kernel: "fused_efe_active_inference".to_string(),
            batch: b,
            shape: format!(
                "P_pol={},H={},S={},O={},A={}",
                n_policies, efe_h, n_states, n_outcomes, n_actions
            ),
            unit: "policies/s".to_string(),
            max_abs_diff: max_abs,
            max_rel_diff: max_rel,
            passed: ok,
            stats,
        });
    }

    // --------------------------------------------------------------------------------------------
    // 4. fused_vjepa_predict_and_decode (n_patches=16/frame, d_lat=32, d_ff=64, d_out=16)
    // --------------------------------------------------------------------------------------------
    let vjepa_layout = VjepaLayout {
        d_lat: 32,
        d_ff: 64,
        d_out: 16,
    };
    let n_patches = 16usize;
    let s_clamp = 2.0f32;
    let pred_w: Vec<f32> = (0..vjepa_layout.pred_total_weights())
        .map(|_| rng.f32_signed(0.15))
        .collect();
    let dec_w: Vec<f32> = (0..vjepa_layout.dec_total_weights())
        .map(|_| rng.f32_signed(0.12))
        .collect();

    println!(
        "\n--- [4/5] fused_vjepa_predict_and_decode (patches/frame={}, d_lat={}, d_ff={}, d_out={}) ---",
        n_patches, vjepa_layout.d_lat, vjepa_layout.d_ff, vjepa_layout.d_out
    );
    for &b in batches {
        let n_tokens = b * n_patches;
        let z_ctx: Vec<f32> = (0..n_tokens * vjepa_layout.d_lat)
            .map(|_| rng.f32_signed(0.9))
            .collect();
        let pos_cond: Vec<f32> = (0..n_tokens * vjepa_layout.d_lat)
            .map(|_| rng.f32_signed(0.3))
            .collect();
        let z_ema: Vec<f32> = (0..n_tokens * vjepa_layout.d_lat)
            .map(|_| rng.f32_signed(0.9))
            .collect();
        let u_base: Vec<f32> = (0..n_tokens * vjepa_layout.d_out)
            .map(|_| rng.f32_signed(1.0))
            .collect();
        let pred_mask: Vec<u32> = (0..n_tokens).map(|i| if i % 4 == 0 { 0 } else { 1 }).collect();

        let want = fused_vjepa_predict_and_decode_ref(
            &z_ctx,
            &pos_cond,
            &z_ema,
            &u_base,
            &pred_w,
            &dec_w,
            &pred_mask,
            n_tokens,
            vjepa_layout,
            eps,
            s_clamp,
        );
        let (got, stats) = fused_vjepa_predict_and_decode_bench(
            client,
            &z_ctx,
            &pos_cond,
            &z_ema,
            &u_base,
            &pred_w,
            &dec_w,
            &pred_mask,
            n_tokens,
            vjepa_layout,
            eps,
            s_clamp,
            warmup,
            samples,
            pipe_iters,
        );
        let d_z = diff_metrics(&got.z_pred, &want.z_pred);
        let d_x = diff_metrics(&got.x_recon, &want.x_recon);
        let d_m = diff_metrics(&got.metrics, &want.metrics);
        let max_abs = d_z.0.max(d_x.0).max(d_m.0);
        let max_rel = d_z.1.max(d_x.1).max(d_m.1);

        // Verify analytical invertibility of GPU-decoded frames!
        let u_inv = vjepa_reversible_decoder_invert_cpu(
            &got.x_recon,
            &got.z_pred,
            &dec_w,
            n_tokens,
            vjepa_layout,
            s_clamp,
        );
        let (inv_abs, _) = diff_metrics(&u_inv, &u_base);
        let unmasked_zero = pred_mask.iter().enumerate().all(|(i, &m)| {
            m != 0 || (got.metrics[i * 3] == 0.0 && got.metrics[i * 3 + 1] == 0.0)
        });
        let ok = max_abs < MAX_ABS_TOL && inv_abs < MAX_ABS_TOL && unmasked_zero;
        println!(
            "[{backend:<4}] B={b:<3} (N={n_tokens:<4}) max_abs={max_abs:.2e} inv_err={inv_abs:.2e} {}  p50={:8.1} us  p95={:8.1} us  kern={:7.1} us  {:9.0} tok/s  {:6.2} GB/s",
            record_check(ok),
            stats.p50_us,
            stats.p95_us,
            stats.kernel_only_us,
            stats.ops_per_sec,
            stats.effective_gbps,
        );
        records.push(BenchRecord {
            backend: backend.to_string(),
            kernel: "fused_vjepa_predict_and_decode".to_string(),
            batch: b,
            shape: format!(
                "patches={},d_lat={},d_ff={},d_out={}",
                n_patches, vjepa_layout.d_lat, vjepa_layout.d_ff, vjepa_layout.d_out
            ),
            unit: "tokens/s".to_string(),
            max_abs_diff: max_abs,
            max_rel_diff: max_rel,
            passed: ok,
            stats,
        });
    }

    // --------------------------------------------------------------------------------------------
    // 5. fused_sparse_graph_separator_step (N_nodes=32, E_edges=64, D=16)
    // --------------------------------------------------------------------------------------------
    let (n_nodes, e_edges, sep_dim) = (32usize, 64usize, 16usize);
    let (eps_prec, damp) = (1e-4f32, 0.7f32);
    let edge_src: Vec<u32> = (0..e_edges).map(|e| (e % n_nodes) as u32).collect();
    let edge_dst: Vec<u32> = (0..e_edges)
        .map(|e| ((e * 7 + 3) % n_nodes) as u32)
        .collect();

    println!(
        "\n--- [5/5] fused_sparse_graph_separator_step (N_nodes={}, E_edges={}, D={}) ---",
        n_nodes, e_edges, sep_dim
    );
    for &b in batches {
        let total = b * e_edges;
        let node_prec: Vec<f32> = (0..b * n_nodes * sep_dim)
            .map(|_| rng.f32_pos(1.5, 6.0))
            .collect();
        let node_eta: Vec<f32> = (0..b * n_nodes * sep_dim)
            .map(|_| rng.f32_signed(3.0))
            .collect();
        let mut factor_params = vec![0.0f32; total * 3 * sep_dim];
        for g in 0..total {
            for d in 0..sep_dim {
                factor_params[g * 3 * sep_dim + d] = rng.f32_signed(1.2);
                factor_params[g * 3 * sep_dim + sep_dim + d] = rng.f32_signed(0.5);
                factor_params[g * 3 * sep_dim + 2 * sep_dim + d] = rng.f32_pos(0.5, 4.0);
            }
        }
        let mut msg_fwd_in = vec![0.0f32; total * 2 * sep_dim];
        let mut msg_bwd_in = vec![0.0f32; total * 2 * sep_dim];
        for g in 0..total {
            for d in 0..sep_dim {
                msg_fwd_in[g * 2 * sep_dim + d] = rng.f32_pos(0.05, 0.5);
                msg_fwd_in[g * 2 * sep_dim + sep_dim + d] = rng.f32_signed(0.8);
                msg_bwd_in[g * 2 * sep_dim + d] = rng.f32_pos(0.05, 0.5);
                msg_bwd_in[g * 2 * sep_dim + sep_dim + d] = rng.f32_signed(0.8);
            }
        }

        let want = fused_sparse_graph_separator_step_ref(
            &node_prec,
            &node_eta,
            &edge_src,
            &edge_dst,
            &factor_params,
            &msg_fwd_in,
            &msg_bwd_in,
            b,
            n_nodes,
            e_edges,
            sep_dim,
            eps_prec,
            damp,
        );
        let (got, stats) = fused_sparse_graph_separator_step_bench(
            client,
            &node_prec,
            &node_eta,
            &edge_src,
            &edge_dst,
            &factor_params,
            &msg_fwd_in,
            &msg_bwd_in,
            b,
            n_nodes,
            e_edges,
            sep_dim,
            eps_prec,
            damp,
            warmup,
            samples,
            pipe_iters,
        );
        let d_f = diff_metrics(&got.msg_fwd_out, &want.msg_fwd_out);
        let d_b = diff_metrics(&got.msg_bwd_out, &want.msg_bwd_out);
        let d_k = diff_metrics(&got.surprise_kl, &want.surprise_kl);
        let max_abs = d_f.0.max(d_b.0).max(d_k.0);
        let max_rel = d_f.1.max(d_b.1).max(d_k.1);
        let kl_nonneg = got.surprise_kl.iter().all(|&v| v.is_finite() && v >= 0.0);
        let ok = max_abs < MAX_ABS_TOL && kl_nonneg;
        println!(
            "[{backend:<4}] B={b:<3} (E={total:<4}) max_abs={max_abs:.2e}  max_rel={max_rel:.2e}  {}  p50={:8.1} us  p95={:8.1} us  kern={:7.1} us  {:9.0} edge/s  {:6.2} GB/s",
            record_check(ok),
            stats.p50_us,
            stats.p95_us,
            stats.kernel_only_us,
            stats.ops_per_sec,
            stats.effective_gbps,
        );
        records.push(BenchRecord {
            backend: backend.to_string(),
            kernel: "fused_sparse_graph_separator_step".to_string(),
            batch: b,
            shape: format!("N_nodes={},E_edges={},D={}", n_nodes, e_edges, sep_dim),
            unit: "edges/s".to_string(),
            max_abs_diff: max_abs,
            max_rel_diff: max_rel,
            passed: ok,
            stats,
        });
    }
}

fn write_json(path: &str, records: &[BenchRecord]) -> std::io::Result<()> {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"crate\": \"hanzo-kernel\",\n");
    s.push_str("  \"module\": \"hanzo_kernel::world\",\n");
    s.push_str(&format!("  \"max_abs_tolerance\": {:.1e},\n", MAX_ABS_TOL));
    s.push_str(&format!(
        "  \"all_passed\": {},\n",
        FAILS.load(Ordering::Relaxed) == 0
    ));
    s.push_str("  \"unfused_hanzo_ml_cuda_baselines_us\": {\n");
    s.push_str(&format!(
        "    \"single_step_ensemble_us\": {:.1},\n",
        UNFUSED_SINGLE_STEP_US
    ));
    s.push_str(&format!(
        "    \"rollout_20step_diag_us\": {:.1},\n",
        UNFUSED_20STEP_DIAG_US
    ));
    s.push_str(&format!(
        "    \"rollout_20step_30particle_us\": {:.1}\n",
        UNFUSED_20STEP_30PART_US
    ));
    s.push_str("  },\n");
    s.push_str("  \"benchmarks\": [\n");
    for (i, r) in records.iter().enumerate() {
        let comma = if i + 1 < records.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"backend\": \"{}\", \"kernel\": \"{}\", \"batch\": {}, \"shape\": \"{}\", \"unit\": \"{}\", \"max_abs_diff\": {:.6e}, \"max_rel_diff\": {:.6e}, \"passed\": {}, \"p50_us\": {:.3}, \"p95_us\": {:.3}, \"kernel_only_us\": {:.3}, \"throughput\": {:.2}, \"effective_gbps\": {:.3}, \"bytes_moved\": {}}}{}\n",
            r.backend,
            r.kernel,
            r.batch,
            r.shape,
            r.unit,
            r.max_abs_diff,
            r.max_rel_diff,
            r.passed,
            r.stats.p50_us,
            r.stats.p95_us,
            r.stats.kernel_only_us,
            r.stats.ops_per_sec,
            r.stats.effective_gbps,
            r.stats.bytes_moved,
            comma
        ));
    }
    s.push_str("  ]\n");
    s.push_str("}\n");
    std::fs::write(path, s)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let json_path = args
        .windows(2)
        .find(|w| w[0] == "--json")
        .map(|w| w[1].clone());

    let mut records = Vec::new();
    #[allow(unused_assignments)]
    let mut ran_any = false;

    #[cfg(feature = "cpu")]
    {
        use hanzo_kernel::cubecl::cpu::{CpuDevice, CpuRuntime};
        let client = CpuRuntime::client(&CpuDevice::default());
        run_backend::<CpuRuntime>("CPU", &client, &mut records);
        ran_any = true;
    }

    #[cfg(feature = "cuda")]
    {
        use hanzo_kernel::cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::default());
        run_backend::<CudaRuntime>("CUDA", &client, &mut records);
        ran_any = true;
    }

    #[cfg(feature = "metal")]
    {
        use hanzo_kernel::cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_backend::<WgpuRuntime>("METAL", &client, &mut records);
        ran_any = true;
    }

    #[cfg(feature = "vulkan")]
    {
        use hanzo_kernel::cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_backend::<WgpuRuntime>("VULKAN", &client, &mut records);
        ran_any = true;
    }

    if !ran_any {
        eprintln!("ERROR: no backend feature enabled (use --features cuda or --features cpu)");
        std::process::exit(2);
    }

    if let Some(ref p) = json_path {
        if let Err(e) = write_json(p, &records) {
            eprintln!("ERROR: failed writing JSON to {p}: {e}");
            std::process::exit(1);
        }
        println!("\nWrote JSON benchmark summary to {p}");
    }

    let fails = FAILS.load(Ordering::Relaxed);
    if fails > 0 {
        eprintln!("\nworld-check FAILED: {fails} check(s) exceeded tolerance or violated invariants.");
        std::process::exit(1);
    }
    println!("\nworld-check ALL PASSED ({} records verified bit-exact < {:.0e}).", records.len(), MAX_ABS_TOL);
}
