//! Unit and live integration tests for `tune` (cache, evolutionary search, physics-pruned
//! hot-path schedule spaces, `hw_fp` invalidation, and CPU/Metal oracle numeric parity).

use std::path::PathBuf;

use crate::discovery::{
    BackendKind, CpuPhysicsProbe, DeviceCapabilities, HwDiscovery, MeasuredPhysics,
    StaticPhysicsProbe, KERNEL_REV,
};
use crate::tune::cache::{append_device_file, read_device_file};
use crate::tune::{
    Config, Evaluator, Evolution, Rng, ScheduleFamily, ScheduleSpace, ShapeClass, Space, Tuned,
    Tuner, Variant, Verdict,
};

fn tmp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "hanzo-kernel-tune-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn select_caches_and_reloads_from_disk() {
    let dir = tmp_dir("select");
    let variants = || {
        vec![
            Variant::new("slow", |_it| (10u32, 9.0)),
            Variant::new("fast", |_it| (20u32, 1.0)),
            Variant::new("mid", |_it| (30u32, 5.0)),
        ]
    };

    let t1 = Tuner::new(&dir);
    let p = t1.select("cpu", "op", "s1", variants());
    assert!(!p.from_cache);
    assert_eq!(p.benched, 3);
    assert_eq!(p.winner, "fast");
    assert_eq!(p.output, 20);
    assert_eq!(p.timings.first().unwrap().0, "fast");

    let p = t1.select("cpu", "op", "s1", variants());
    assert!(p.from_cache);
    assert_eq!(p.benched, 0);
    assert_eq!(p.winner, "fast");
    assert_eq!(p.output, 20);

    let t2 = Tuner::new(&dir);
    assert_eq!(t2.cached_winner("cpu", "op", "s1").as_deref(), Some("fast"));
    let p = t2.select("cpu", "op", "s1", variants());
    assert!(p.from_cache);
    assert_eq!(p.benched, 0);
    assert_eq!(p.winner, "fast");

    let p = t2.select("cpu", "op", "s2", variants());
    assert!(!p.from_cache);
    assert_eq!(p.benched, 3);

    let shrunk = vec![
        Variant::new("slow", |_it| (10u32, 9.0)),
        Variant::new("mid", |_it| (30u32, 2.0)),
    ];
    let p = t2.select("cpu", "op", "s1", shrunk);
    assert!(!p.from_cache);
    assert_eq!(p.winner, "mid");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn disk_format_round_trips() {
    let dir = tmp_dir("disk");
    let t = Tuner::new(&dir);
    let file = t.device_file("CpuRuntime");
    append_device_file(&file, "rms_norm", "rows=8,n=4", "b64_r1");
    append_device_file(&file, "matvec", "rows=8,k=64", "b128_v2");
    append_device_file(&file, "rms_norm", "rows=8,n=4", "b256_r1");

    let mut got = read_device_file(&file);
    got.sort();
    assert_eq!(
        got,
        vec![
            (
                "matvec".to_string(),
                "rows=8,k=64".to_string(),
                "b128_v2".to_string()
            ),
            (
                "rms_norm".to_string(),
                "rows=8,n=4".to_string(),
                "b256_r1".to_string()
            ),
        ]
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn device_file_path_is_xdg_shaped() {
    let t = Tuner::new("/x/y");
    let want = PathBuf::from("/x/y")
        .join("hanzo-kernel")
        .join("autotune")
        .join("Cuda__Runtime.tsv");
    assert_eq!(t.device_file("Cuda::Runtime"), want);
}

struct Deceptive<'a> {
    space: &'a Space,
}
impl<'a> Evaluator for Deceptive<'a> {
    fn static_check(&self, _c: &Config) -> Verdict {
        Verdict::Pass
    }
    fn measure(&self, c: &Config, _iters: usize) -> f64 {
        let a = c.get(self.space, "a") as f64;
        let b = c.get(self.space, "b") as f64;
        let cc = c.get(self.space, "c") as f64;
        let g = ((a - 7.0).powi(2) + (b - 2.0).powi(2) + (cc - 5.0).powi(2)) / 3.5;
        let l = ((a - 2.0).powi(2) + (b - 7.0).powi(2) + (cc - 4.0).powi(2)) / 18.0;
        10.0 - 10.0 * (-g).exp() - 6.0 * (-l).exp()
    }
}

fn grid3() -> Space {
    Space::new()
        .param("a", 0..=9)
        .param("b", 0..=9)
        .param("c", 0..=9)
}

fn brute_argmin(space: &Space, eval: &Deceptive, keep: impl Fn(&Config) -> bool) -> (Config, f64) {
    let mut best: Option<(Config, f64)> = None;
    for a in 0..=9 {
        for b in 0..=9 {
            for c in 0..=9 {
                let cfg = space.config(&[("a", a), ("b", b), ("c", c)]);
                if !keep(&cfg) {
                    continue;
                }
                let ms = eval.measure(&cfg, 1);
                let better = match &best {
                    None => true,
                    Some((bc, bms)) => {
                        ms < *bms || (ms == *bms && cfg.name(space) < bc.name(space))
                    }
                };
                if better {
                    best = Some((cfg, ms));
                }
            }
        }
    }
    best.unwrap()
}

#[test]
fn evo_converges_on_deceptive_landscape_and_is_deterministic() {
    let space = grid3();
    let eval = Deceptive { space: &space };
    let (opt, opt_ms) = brute_argmin(&space, &eval, |_| true);
    assert_eq!(opt.name(&space), "a=7,b=2,c=5");
    let local_ms = eval.measure(&space.config(&[("a", 2), ("b", 7), ("c", 4)]), 1);

    let evo = Evolution::new()
        .population(28)
        .generations(22)
        .tournament(3)
        .mutation(0.35)
        .elitism(2);

    let r = evo.hunt(&space, &eval, 0xC0FFEE);
    assert_eq!(r.best_name, "a=7,b=2,c=5");
    assert!((r.best_ms - opt_ms).abs() < 1e-9);
    assert!(r.best_ms < local_ms - 1.0);
    assert!(r.evaluated < 700);
    assert_eq!(r.rejected.len(), 0);

    let r2 = evo.hunt(&space, &eval, 0xC0FFEE);
    assert_eq!(r.best_name, r2.best_name);
    assert_eq!(r.evaluated, r2.evaluated);
    assert_eq!(r.measured, r2.measured);

    let seeds: [u64; 10] = [1, 42, 7777, 0xABCDEF, 0xC0FFEE, 2, 3, 99, 12345, 0xDEADBEEF];
    let hits = seeds
        .iter()
        .filter(|&&s| evo.hunt(&space, &eval, s).best_name == "a=7,b=2,c=5")
        .count();
    assert!(hits >= 8, "only {hits}/10 seeds reached global optimum");
}

#[test]
fn evo_respects_the_deny_list() {
    let space = grid3().deny([("a", 7)]);
    let eval = Deceptive { space: &space };

    assert!(!space.feasible(&space.config(&[("a", 7), ("b", 2), ("c", 5)])));
    assert!(space.denied(&space.config(&[("a", 7), ("b", 0), ("c", 0)])));
    assert!(space.feasible(&space.config(&[("a", 6), ("b", 2), ("c", 5)])));

    let mut rng = Rng::new(5);
    for _ in 0..1000 {
        let c = space.random(&mut rng, 256).unwrap();
        assert_ne!(c.get(&space, "a"), 7);
    }

    let (_opt, opt_ms) = brute_argmin(&space, &eval, |c| c.get(&space, "a") != 7);
    let local_ms = eval.measure(&space.config(&[("a", 2), ("b", 7), ("c", 4)]), 1);
    let evo = Evolution::new()
        .population(28)
        .generations(22)
        .tournament(3)
        .mutation(0.35)
        .elitism(2);
    let r = evo.hunt(&space, &eval, 99);
    assert!(space.feasible(&r.best) && r.best.get(&space, "a") != 7);
    assert!(r.best_ms < local_ms - 0.1);
    assert!(r.best_ms <= opt_ms + 2.0);
    for (name, _) in r.measured.iter() {
        let c = space.parse(name).unwrap();
        assert_ne!(c.get(&space, "a"), 7, "measured a denied config: {name}");
    }
}

struct Gated<'a> {
    space: &'a Space,
    measured: std::cell::RefCell<usize>,
}
impl<'a> Evaluator for Gated<'a> {
    fn static_check(&self, c: &Config) -> Verdict {
        let sum = c.get(self.space, "a") + c.get(self.space, "b") + c.get(self.space, "c");
        if sum > 20 {
            Verdict::Reject(format!("synthetic spill: sum={sum} > 20"))
        } else {
            Verdict::Pass
        }
    }
    fn measure(&self, c: &Config, _iters: usize) -> f64 {
        let sum = c.get(self.space, "a") + c.get(self.space, "b") + c.get(self.space, "c");
        assert!(sum <= 20);
        *self.measured.borrow_mut() += 1;
        -(sum as f64)
    }
}

#[test]
fn evo_multi_fidelity_gates_the_gpu_tier() {
    let space = grid3();
    let eval = Gated {
        space: &space,
        measured: std::cell::RefCell::new(0),
    };
    let evo = Evolution::new()
        .population(24)
        .generations(15)
        .mutation(0.35);
    let r = evo.hunt(&space, &eval, 2024);

    assert!(!r.rejected.is_empty());
    assert!(r.rejected.iter().all(|(_, why)| why.contains("spill")));
    assert_eq!(r.best_ms, -20.0);
    assert_eq!(*eval.measured.borrow(), r.measured.len());
    assert_eq!(r.measured.len() + r.rejected.len(), r.evaluated);
}

#[test]
fn space_name_parse_round_trips() {
    let space = Space::new()
        .param("NWARP", [2, 4, 8])
        .param("RM", [1, 2, 4]);
    let c = space.config(&[("NWARP", 4), ("RM", 2)]);
    assert_eq!(c.name(&space), "NWARP=4,RM=2");
    assert_eq!(space.parse("NWARP=4,RM=2").as_ref(), Some(&c));
    assert!(space.parse("NWARP=4").is_none());
    assert!(space.parse("NWARP=3,RM=2").is_none());
    assert!(space.parse("BOGUS=1,RM=2").is_none());
}

#[test]
fn space_enumerate_lists_only_feasible() {
    let space = Space::new()
        .param("a", [1, 2, 3])
        .param("b", [1, 2, 3])
        .constraint(|c, s| c.get(s, "a") + c.get(s, "b") <= 4)
        .deny([("a", 2)]);
    let all = space.enumerate();
    assert!(all.iter().all(|c| space.feasible(c)));
    assert!(all.iter().all(|c| c.get(&space, "a") != 2));
    assert_eq!(all.len(), 4);
}

struct Bowl<'a> {
    space: &'a Space,
    calls: std::cell::RefCell<usize>,
}
impl<'a> Evaluator for Bowl<'a> {
    fn static_check(&self, _c: &Config) -> Verdict {
        Verdict::Pass
    }
    fn measure(&self, c: &Config, _iters: usize) -> f64 {
        *self.calls.borrow_mut() += 1;
        (c.get(self.space, "a") + c.get(self.space, "b")) as f64
    }
}

#[test]
fn tuner_evolve_caches_and_skips_the_hunt() {
    let dir = tmp_dir("evolve");
    let space = Space::new().param("a", 0..=4).param("b", 0..=4);
    let eval = Bowl {
        space: &space,
        calls: std::cell::RefCell::new(0),
    };
    let evo = Evolution::new().population(8).generations(5);

    let t1 = Tuner::new(&dir);
    let r1 = t1.evolve("cpu", "coopmat", "k1", &space, &eval, &evo, 7);
    assert!(!r1.from_cache);
    assert!(r1.report.is_some());
    assert_eq!(r1.winner, "a=0,b=0");
    let after_first = *eval.calls.borrow();
    assert!(after_first > 0);

    let r2 = t1.evolve("cpu", "coopmat", "k1", &space, &eval, &evo, 7);
    assert!(r2.from_cache);
    assert!(r2.report.is_none());
    assert_eq!(r2.winner, r1.winner);
    assert_eq!(*eval.calls.borrow(), after_first);

    let t2 = Tuner::new(&dir);
    let r3 = t2.evolve("cpu", "coopmat", "k1", &space, &eval, &evo, 7);
    assert!(r3.from_cache);
    assert_eq!(r3.winner, r1.winner);
    assert_eq!(*eval.calls.borrow(), after_first);

    std::fs::remove_dir_all(&dir).ok();
}

// ================================================================================================
// Wave-7 Physics-Pruned Hot-Path Autotuner Tests
// ================================================================================================

#[test]
fn all_15_hot_path_schedule_families_prune_cleanly_across_all_5_backends() {
    let targets = [
        (
            DeviceCapabilities::nvidia_blackwell_gb10(),
            MeasuredPhysics::new(273.0, 250.0, 15.0, None),
        ),
        (
            DeviceCapabilities::amd_strix_halo_gfx1151(),
            MeasuredPhysics::new(256.0, 59.0, 22.0, None),
        ),
        (
            DeviceCapabilities::apple_metal("Apple7", "Apple M1 Max", 32, 64 << 30),
            MeasuredPhysics::new(400.0, 10.4, 25.0, None),
        ),
        (
            DeviceCapabilities::vulkan_1_3(false),
            MeasuredPhysics::new(256.0, 40.0, 40.0, None),
        ),
        (
            DeviceCapabilities::cpu_preset("avx512", false),
            MeasuredPhysics::new(100.0, 4.0, 1.0, None),
        ),
    ];

    for (caps, phys) in &targets {
        for family in ScheduleFamily::ALL {
            let space = ScheduleSpace::for_family(family);
            let raw = space.space.enumerate();
            let pruned = space.pruned_candidates(caps, phys);
            assert!(
                !pruned.is_empty(),
                "{family:?} on {:?} ({}) pruned to empty from {} raw configs",
                caps.backend,
                caps.isa_arch,
                raw.len()
            );
            assert!(pruned.len() <= raw.len());
            for c in &pruned {
                assert!(c.tile.shared_mem_bytes <= caps.shared_mem_per_block_bytes);
                if c.tile.requires_tensor_core {
                    assert!(caps.tensor_isa.any_matrix_unit());
                }
            }
        }
    }
    assert_eq!(BackendKind::ALL.len(), 5);
}

#[test]
fn physics_pruned_tuner_keys_by_hw_fp_reloads_from_disk_and_invalidates_on_rev_bump() {
    let dir = tmp_dir("hwfp-tuner");
    let probe_v1 = StaticPhysicsProbe {
        caps: DeviceCapabilities::apple_metal("Apple7", "Apple M1 Max", 32, 64 << 30),
        physics: MeasuredPhysics::new(400.0, 10.4, 25.0, None),
    };
    let d1 = HwDiscovery::discover_with_cache(&probe_v1, &dir);
    let space = ScheduleSpace::for_family(ScheduleFamily::Pq2Prefill);
    let pruned = space.pruned_candidates(&d1.capabilities, &d1.physics);
    assert!(!pruned.is_empty());

    let shape = ShapeClass::Prefill {
        tokens: 256,
        k: 2048,
        n: 2048,
    };

    // Build variants matching the first two pruned schedule names plus one LDS-overflowing dummy.
    let v_a: &'static str = Box::leak(pruned[0].name.clone().into_boxed_str());
    let v_b: &'static str = if pruned.len() > 1 {
        Box::leak(pruned[1].name.clone().into_boxed_str())
    } else {
        v_a
    };
    let make_variants = || {
        let mut vs = vec![
            Variant::new(v_a, |_it| (101u32, 2.5)),
            Variant::new("BM=128,BN=128,BK=128,WARPS=16,TC=1", |_it| (999u32, 0.1)),
        ];
        if v_b != v_a {
            vs.push(Variant::new(v_b, |_it| (202u32, 1.2)));
        }
        vs
    };

    let t1 = Tuner::new(&dir);
    let p1 = t1.select_pruned_for_hw(&d1, space.op_name, &shape, &space, make_variants());
    assert!(!p1.from_cache);
    // The infeasible BM=128 dummy (0.1ms) was pruned by physics before timing!
    assert_ne!(p1.winner, "BM=128,BN=128,BK=128,WARPS=16,TC=1");
    assert_eq!(p1.benched, if v_b != v_a { 2 } else { 1 });

    // Cache hit -> benched == 0.
    let p2 = t1.select_pruned_for_hw(&d1, space.op_name, &shape, &space, make_variants());
    assert!(p2.from_cache);
    assert_eq!(p2.benched, 0);
    assert_eq!(p2.winner, p1.winner);

    // Fresh Tuner reloads from disk using hw_fp TSV file -> benched == 0.
    let t2 = Tuner::new(&dir);
    assert_eq!(
        t2.cached_winner_for_hw(&d1.hw_fp, space.op_name, &shape)
            .as_deref(),
        Some(p1.winner.as_str())
    );
    let p3 = t2.select_pruned_for_hw(&d1, space.op_name, &shape, &space, make_variants());
    assert!(p3.from_cache);
    assert_eq!(p3.benched, 0);

    // Bump kernel_rev -> new hw_fp -> automatic cache invalidation -> re-tunes cleanly.
    let probe_v2 = StaticPhysicsProbe {
        caps: probe_v1
            .caps
            .clone()
            .with_kernel_rev(format!("{}-v2", KERNEL_REV)),
        physics: probe_v1.physics.clone(),
    };
    let d2 = HwDiscovery::discover_with_cache(&probe_v2, &dir);
    assert_ne!(d2.hw_fp, d1.hw_fp);
    let p4 = t2.select_pruned_for_hw(&d2, space.op_name, &shape, &space, make_variants());
    assert!(!p4.from_cache);
    assert!(p4.benched >= 1);

    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "cpu")]
#[test]
fn hw_fp_tuned_rms_norm_matches_cpu_oracle_and_reloads_from_disk() {
    use crate::norm::{rms_norm_ref, rms_norm_tuned_bench};
    use crate::prelude::Runtime;
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let dir = tmp_dir("oracle-cpu");
    let disc = HwDiscovery::discover_with_cache(&CpuPhysicsProbe::default(), &dir);
    let client = CpuRuntime::client(&CpuDevice::default());

    let (rows, dim, eps) = (8usize, 32usize, 1e-5f32);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.03)
        .collect();
    let w: Vec<f32> = (0..dim).map(|i| 0.75 + (i % 13) as f32 * 0.04).collect();
    let want = rms_norm_ref(&x, &w, rows, dim, eps);
    let shape = ShapeClass::Norm { rows, dim };

    let build = || {
        Tuned::new("rms_norm", shape.cache_key())
            .variant("b64_r1", |it| {
                rms_norm_tuned_bench::<CpuRuntime>(&client, &x, &w, rows, dim, eps, 1, 64, it)
            })
            .variant("b128_r1", |it| {
                rms_norm_tuned_bench::<CpuRuntime>(&client, &x, &w, rows, dim, eps, 1, 128, it)
            })
            .variant("b64_r2", |it| {
                rms_norm_tuned_bench::<CpuRuntime>(&client, &x, &w, rows, dim, eps, 2, 64, it)
            })
            .prune_to(&["b64_r1", "b128_r1"])
    };

    let t1 = Tuner::new(&dir);
    let p1 = build().pick_with_hw(&t1, &disc);
    assert!(!p1.from_cache);
    assert_eq!(p1.benched, 2);
    let max_diff = p1
        .output
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "CPU oracle parity failed: {max_diff}");

    let p2 = build().pick_with_hw(&t1, &disc);
    assert!(p2.from_cache);
    assert_eq!(p2.benched, 0);

    let t2 = Tuner::new(&dir);
    let p3 = build().pick_with_hw(&t2, &disc);
    assert!(p3.from_cache);
    assert_eq!(p3.benched, 0);
    assert_eq!(p3.winner, p1.winner);

    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "metal")]
#[test]
fn live_metal_hw_fp_tuned_rms_norm_matches_cpu_oracle_and_caches() {
    use crate::discovery::MetalPhysicsProbe;
    use crate::norm::{rms_norm_ref, rms_norm_tuned_bench};
    use crate::prelude::Runtime;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let dir = tmp_dir("oracle-metal");
    let disc = HwDiscovery::discover_with_cache(&MetalPhysicsProbe::default(), &dir);
    let client = WgpuRuntime::client(&WgpuDevice::default());

    let (rows, dim, eps) = (64usize, 128usize, 1e-5f32);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.025)
        .collect();
    let w: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 11) as f32 * 0.05).collect();
    let want = rms_norm_ref(&x, &w, rows, dim, eps);
    let shape = ShapeClass::Norm { rows, dim };

    let build = || {
        Tuned::new("rms_norm", shape.cache_key())
            .variant("b64_r1", |it| {
                rms_norm_tuned_bench::<WgpuRuntime>(&client, &x, &w, rows, dim, eps, 1, 64, it)
            })
            .variant("b128_r1", |it| {
                rms_norm_tuned_bench::<WgpuRuntime>(&client, &x, &w, rows, dim, eps, 1, 128, it)
            })
            .variant("b256_r1", |it| {
                rms_norm_tuned_bench::<WgpuRuntime>(&client, &x, &w, rows, dim, eps, 1, 256, it)
            })
    };

    let t1 = Tuner::new(&dir);
    let p1 = build().pick_with_hw(&t1, &disc);
    assert!(!p1.from_cache);
    assert_eq!(p1.benched, 3);
    let max_diff = p1
        .output
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Metal vs CPU oracle parity failed: {max_diff}"
    );

    let p2 = build().pick_with_hw(&t1, &disc);
    assert!(p2.from_cache);
    assert_eq!(p2.benched, 0);

    let t2 = Tuner::new(&dir);
    let p3 = build().pick_with_hw(&t2, &disc);
    assert!(p3.from_cache);
    assert_eq!(p3.benched, 0);
    assert_eq!(p3.winner, p1.winner);

    eprintln!(
        "[tune LIVE Metal] hw_fp={} winner={} max_diff={:.2e} timings={:?}",
        &disc.hw_fp[..16],
        p1.winner,
        max_diff,
        p1.timings
    );

    std::fs::remove_dir_all(&dir).ok();
}
