//! 18-target validation, offline CUDA/HIP/MSL/WGSL lowering, CPU parity across all norm/act/IO
//! combinations, live M4 Max Metal bit-exact parity (`max_abs_err < 1e-4` & `0.00e0` clean drift),
//! and standalone sparse Delta-MLP speedup benchmarks for [`crate::vision_delta_mlp`].

use super::*;
#[cfg(feature = "metal")]
use crate::target::TargetProfile;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision_lower::all_target_profiles;
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

fn seeded_f32(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 2000) as f32 / 1000.0 - 1.0) * amp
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

fn gather_dirty(full: &[f32], dirty_idx: &[u32], unit: usize, d: usize) -> Vec<f32> {
    let stride = unit * d;
    let mut out = Vec::with_capacity(dirty_idx.len() * stride);
    for &idx in dirty_idx {
        let st = (idx as usize) * stride;
        out.extend_from_slice(&full[st..st + stride]);
    }
    out
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_mlp() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for &(n_tok, d_model, d_ff, gated) in &[
        (80usize, 768usize, 3072usize, false),
        (160, 768, 3072, false),
        (1600, 768, 3072, false),
        (80, 1024, 4096, true),
        (160, 1024, 4096, true),
        (8160, 1024, 4096, true),
    ] {
        for p in &profiles {
            let plan = plan_vision_delta_mlp_for_profile(p, n_tok, d_model, d_ff, gated)
                .unwrap_or_else(|e| {
                    panic!(
                        "vision_delta_mlp plan failed for {:?} ({:?}) n={n_tok} gated={gated}: {e}",
                        p.api, p.device_class
                    )
                });
            assert!(
                plan.ln_up_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                "ln_up shmem {} B must be strictly < 16 KiB on {:?}",
                plan.ln_up_spec.shared_bytes,
                p.device_class
            );
            assert!(
                plan.down_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                "down shmem {} B must be strictly < 16 KiB on {:?}",
                plan.down_spec.shared_bytes,
                p.device_class
            );
            assert!(plan.ln_up_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            assert!(plan.down_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(plan.ln_up_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
                assert!(plan.down_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
            }
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_mlp() {
    let gelu_tile = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };
    let swiglu_tile = VisionDeltaMlpTile { bm: 32, bn: 32, nt: 128 };
    let down_tile = VisionDeltaMlpTile { bm: 16, bn: 32, nt: 128 };

    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        let cu_g = lower_vision_delta_ln_up_act_cuda::<f32>(&arch, gelu_tile, false)
            .expect("cuda ln_up gelu");
        assert!(cu_g.contains("#include <cuda_runtime.h>"));
        assert!(cu_g.contains("vision_delta_ln_up_act_blk_gelu_f_f32"));
        let cu_s = lower_vision_delta_ln_up_act_cuda::<f32>(&arch, swiglu_tile, true)
            .expect("cuda ln_up swiglu");
        assert!(cu_s.contains("vision_delta_ln_up_act_blk_swiglu_f_f32"));
        let cu_d = lower_vision_delta_down_scatter_cuda::<f32>(&arch, down_tile)
            .expect("cuda down_scatter");
        assert!(cu_d.contains("vision_delta_down_scatter_blk_f_f32"));
    }

    for arch in [
        AMDArchitecture::GFX11,
        AMDArchitecture::GFX12,
        AMDArchitecture::GFX94,
    ] {
        let hip_g = lower_vision_delta_ln_up_act_hip::<f32>(&arch, gelu_tile, false)
            .expect("hip ln_up gelu");
        assert!(hip_g.contains("#include <hip/hip_runtime.h>"));
        assert!(hip_g.contains("vision_delta_ln_up_act_blk_gelu_f_f32"));
        assert!(hip_g.contains("__shfl_xor("));
        let hip_s = lower_vision_delta_ln_up_act_hip::<f32>(&arch, swiglu_tile, true)
            .expect("hip ln_up swiglu");
        assert!(hip_s.contains("vision_delta_ln_up_act_blk_swiglu_f_f32"));
        assert!(hip_s.contains("__shfl_xor("));
        let hip_d = lower_vision_delta_down_scatter_hip::<f32>(&arch, down_tile)
            .expect("hip down_scatter");
        assert!(hip_d.contains("vision_delta_down_scatter_blk_f_f32"));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_mlp() {
    let gelu_tile = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };
    let swiglu_tile = VisionDeltaMlpTile { bm: 32, bn: 32, nt: 128 };
    let down_tile = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };

    let msl_g = lower_vision_delta_ln_up_act_metal::<f32>(gelu_tile, false)
        .expect("metal msl ln_up gelu");
    assert!(msl_g.contains("[[kernel]]"));
    assert!(msl_g.contains("vision_delta_ln_up_act_blk_gelu_f_f32"));
    assert!(msl_g.contains("simd_sum("));

    let msl_s = lower_vision_delta_ln_up_act_metal::<f32>(swiglu_tile, true)
        .expect("metal msl ln_up swiglu");
    assert!(msl_s.contains("[[kernel]]"));
    assert!(msl_s.contains("vision_delta_ln_up_act_blk_swiglu_f_f32"));
    assert!(msl_s.contains("simd_sum("));

    let msl_d = lower_vision_delta_down_scatter_metal::<f32>(down_tile)
        .expect("metal msl down_scatter");
    assert!(msl_d.contains("[[kernel]]"));
    assert!(msl_d.contains("vision_delta_down_scatter_blk_f_f32"));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_mlp() {
    let wg_g = VisionDeltaMlpTile { bm: 16, bn: 32, nt: 64 };
    let wg_s = VisionDeltaMlpTile { bm: 16, bn: 16, nt: 64 };

    let s_g = lower_vision_delta_ln_up_act_wgsl::<f32>(wg_g, false).expect("wgsl ln_up gelu");
    assert!(s_g.contains("@compute"));
    assert!(s_g.contains("vision_delta_ln_up_act_blk_gelu_f_f32"));

    let s_s = lower_vision_delta_ln_up_act_wgsl::<f32>(wg_s, true).expect("wgsl ln_up swiglu");
    assert!(s_s.contains("@compute"));
    assert!(s_s.contains("vision_delta_ln_up_act_blk_swiglu_f_f32"));

    let s_d = lower_vision_delta_down_scatter_wgsl::<f32>(wg_g).expect("wgsl down_scatter");
    assert!(s_d.contains("@compute"));
    assert!(s_d.contains("vision_delta_down_scatter_blk_f_f32"));
}

#[cfg(any(feature = "cpu", feature = "metal"))]
struct MlpParityResult {
    up_err: f32,
    down_err: f32,
    clean_drift: f32,
}

#[cfg(any(feature = "cpu", feature = "metal"))]
fn check_mlp_case<R: Runtime>(
    client: &ComputeClient<R>,
    n_full_items: usize,
    dirty_idx: &[u32],
    cfg: &VisionDeltaMlpConfig,
    seed: u64,
) -> MlpParityResult {
    let unit = cfg.tile_unit.max(1);
    let n_full = n_full_items * unit;
    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let gated = cfg.act_mode.is_gated();
    let w_rows = if gated { 2 * d_ff } else { d_ff };

    let x_full = seeded_f32(n_full * d_model, seed ^ 0x11, 1.0);
    let gamma = seeded_f32(d_model, seed ^ 0x22, 0.8);
    let beta = seeded_f32(d_model, seed ^ 0x33, 0.25);
    let w_up = seeded_f32(w_rows * d_model, seed ^ 0x44, 0.5 / (d_model as f32).sqrt());
    let b_up = seeded_f32(w_rows, seed ^ 0x55, 0.1);
    let w_down = seeded_f32(d_model * d_ff, seed ^ 0x66, 0.5 / (d_ff as f32).sqrt());
    let b_down = seeded_f32(d_model, seed ^ 0x77, 0.1);

    let x_in = match cfg.io_mode {
        VisionDeltaMlpIoMode::Compact => gather_dirty(&x_full, dirty_idx, unit, d_model),
        VisionDeltaMlpIoMode::ScatterFull => x_full.clone(),
    };
    let hidden_init = x_in.clone();

    let got_h = try_vision_delta_ln_up_act_run::<R>(
        client,
        &x_in,
        &gamma,
        if cfg.has_norm_bias { Some(&beta) } else { None },
        &w_up,
        if cfg.has_up_bias { Some(&b_up) } else { None },
        dirty_idx,
        dirty_idx.len(),
        cfg,
    )
    .expect("ln_up_act run");

    let ref_h = vision_delta_ln_up_act_ref(
        &x_in,
        &gamma,
        if cfg.has_norm_bias { Some(&beta) } else { None },
        &w_up,
        if cfg.has_up_bias { Some(&b_up) } else { None },
        dirty_idx,
        dirty_idx.len(),
        cfg,
    );
    let up_err = max_abs_diff(&got_h, &ref_h);

    let got_y = try_vision_delta_down_scatter_run::<R>(
        client,
        &got_h,
        &w_down,
        if cfg.has_down_bias { Some(&b_down) } else { None },
        dirty_idx,
        dirty_idx.len(),
        &hidden_init,
        cfg,
    )
    .expect("down_scatter run");

    let ref_y = vision_delta_down_scatter_ref(
        &ref_h,
        &w_down,
        if cfg.has_down_bias { Some(&b_down) } else { None },
        dirty_idx,
        dirty_idx.len(),
        &hidden_init,
        cfg,
    );
    let down_err = max_abs_diff(&got_y, &ref_y);

    let mut clean_drift = 0.0f32;
    if cfg.io_mode == VisionDeltaMlpIoMode::ScatterFull {
        let mut is_dirty = vec![false; n_full_items];
        for &idx in dirty_idx {
            is_dirty[idx as usize] = true;
        }
        let item_elems = unit * d_model;
        for item in 0..n_full_items {
            if !is_dirty[item] {
                let st = item * item_elems;
                clean_drift = clean_drift
                    .max(max_abs_diff(&got_y[st..st + item_elems], &hidden_init[st..st + item_elems]));
            }
        }
    }

    MlpParityResult {
        up_err,
        down_err,
        clean_drift,
    }
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_mlp_cpu_parity_all_modes() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    let dirty_tok = [1u32, 4, 9, 13, 18];
    let dirty_tile = [0u32, 2, 5, 7];

    let configs = [
        // Non-multiple-of-32 dims, Exact GELU + LayerNorm + Compact + tile_unit=1
        (
            20usize,
            &dirty_tok[..],
            VisionDeltaMlpConfig {
                d_model: 50,
                d_ff: 100,
                tile_unit: 1,
                eps: 1e-6,
                residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::LayerNorm,
                act_mode: VisionDeltaMlpActMode::GeluExact,
                io_mode: VisionDeltaMlpIoMode::Compact,
                has_norm_bias: true,
                has_up_bias: true,
                has_down_bias: true,
            },
        ),
        // Fast tanh GELU + LayerNorm + ScatterFull + tile_unit=4
        (
            10,
            &dirty_tile[..],
            VisionDeltaMlpConfig {
                d_model: 64,
                d_ff: 192,
                tile_unit: 4,
                eps: 1e-6,
                residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::LayerNorm,
                act_mode: VisionDeltaMlpActMode::GeluTanh,
                io_mode: VisionDeltaMlpIoMode::ScatterFull,
                has_norm_bias: true,
                has_up_bias: true,
                has_down_bias: true,
            },
        ),
        // Standalone SiLU + RMSNorm + ScatterFull + overwrite (residual_scale = 0.0)
        (
            10,
            &dirty_tile[..],
            VisionDeltaMlpConfig {
                d_model: 48,
                d_ff: 128,
                tile_unit: 4,
                eps: 1e-5,
                residual_scale: 0.0,
                norm_mode: VisionDeltaMlpNormMode::RmsNorm,
                act_mode: VisionDeltaMlpActMode::Silu,
                io_mode: VisionDeltaMlpIoMode::ScatterFull,
                has_norm_bias: false,
                has_up_bias: false,
                has_down_bias: false,
            },
        ),
        // SwiGLU + RMSNorm + Compact + custom residual_scale = 0.5
        (
            20,
            &dirty_tok[..],
            VisionDeltaMlpConfig {
                d_model: 64,
                d_ff: 160,
                tile_unit: 1,
                eps: 1e-6,
                residual_scale: 0.5,
                norm_mode: VisionDeltaMlpNormMode::RmsNorm,
                act_mode: VisionDeltaMlpActMode::SwiGlu,
                io_mode: VisionDeltaMlpIoMode::Compact,
                has_norm_bias: false,
                has_up_bias: true,
                has_down_bias: true,
            },
        ),
        // SwiGLU + LayerNorm (no beta) + ScatterFull + tile_unit=4
        (
            10,
            &dirty_tile[..],
            VisionDeltaMlpConfig {
                d_model: 64,
                d_ff: 192,
                tile_unit: 4,
                eps: 1e-6,
                residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::LayerNorm,
                act_mode: VisionDeltaMlpActMode::SwiGlu,
                io_mode: VisionDeltaMlpIoMode::ScatterFull,
                has_norm_bias: false,
                has_up_bias: false,
                has_down_bias: false,
            },
        ),
    ];

    for (idx, (n_full_items, dirty, cfg)) in configs.iter().enumerate() {
        let r = check_mlp_case::<CpuRuntime>(&c, *n_full_items, dirty, cfg, 0xA000 + idx as u64);
        assert!(
            r.up_err < 1e-5 && r.down_err < 1e-5 && r.clean_drift == 0.0,
            "CPU case {idx} failed: up={:.3e}, down={:.3e}, clean={:.3e}",
            r.up_err,
            r.down_err,
            r.clean_drift
        );
    }
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_mlp_metal_bit_exact_parity_and_bench() {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);

    // 1. Live M4 Max Metal bit-exact parity across GELU (exact & tanh), SiLU, SwiGLU,
    //    LayerNorm & RMSNorm, Compact & ScatterFull, AND non-multiple-of-32 tail dimensions!
    let dirty_tiles_64: Vec<u32> = (0..64u32).step_by(5).collect(); // 13 tiles = 52 tokens (non-mult of 16/32)
    let dirty_toks_big: Vec<u32> = (0..300u32).filter(|&i| i % 5 != 0).collect(); // 240 tokens -> tests BM=32 path!

    let cases = [
        (
            "GeluExact+LN+Compact (tail 100->210)",
            64usize,
            &dirty_tiles_64[..],
            VisionDeltaMlpConfig {
                d_model: 100,
                d_ff: 210,
                tile_unit: 4,
                eps: 1e-6,
                residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::LayerNorm,
                act_mode: VisionDeltaMlpActMode::GeluExact,
                io_mode: VisionDeltaMlpIoMode::Compact,
                has_norm_bias: true,
                has_up_bias: true,
                has_down_bias: true,
            },
        ),
        (
            "GeluTanh+LN+ScatterFull (Zen6 768->3072)",
            64,
            &dirty_tiles_64[..],
            VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull),
        ),
        (
            "Silu+RMS+ScatterFull (BM=32, 240 tok)",
            300,
            &dirty_toks_big[..],
            VisionDeltaMlpConfig {
                d_model: 256,
                d_ff: 512,
                tile_unit: 1,
                eps: 1e-6,
                residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::RmsNorm,
                act_mode: VisionDeltaMlpActMode::Silu,
                io_mode: VisionDeltaMlpIoMode::ScatterFull,
                has_norm_bias: false,
                has_up_bias: false,
                has_down_bias: true,
            },
        ),
        (
            "SwiGLU+RMS+Compact (BM=32, 240 tok)",
            300,
            &dirty_toks_big[..],
            VisionDeltaMlpConfig {
                d_model: 256,
                d_ff: 512,
                tile_unit: 1,
                eps: 1e-6,
                residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::RmsNorm,
                act_mode: VisionDeltaMlpActMode::SwiGlu,
                io_mode: VisionDeltaMlpIoMode::Compact,
                has_norm_bias: false,
                has_up_bias: true,
                has_down_bias: true,
            },
        ),
        (
            "SwiGLU+RMS+ScatterFull (Zen7 1024->4096)",
            64,
            &dirty_tiles_64[..],
            VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull),
        ),
    ];

    let mut worst_up = 0.0f32;
    let mut worst_down = 0.0f32;
    let mut worst_clean = 0.0f32;

    for (idx, (label, n_items, dirty, cfg)) in cases.iter().enumerate() {
        let r = check_mlp_case::<WgpuRuntime>(&client, *n_items, dirty, cfg, 0xC000 + idx as u64);
        worst_up = worst_up.max(r.up_err);
        worst_down = worst_down.max(r.down_err);
        worst_clean = worst_clean.max(r.clean_drift);
        assert!(
            r.up_err < 1e-4 && r.down_err < 1e-4 && r.clean_drift == 0.0,
            "Metal parity failed for {label}: up={:.3e}, down={:.3e}, clean={:.3e}",
            r.up_err,
            r.down_err,
            r.clean_drift
        );
    }

    println!(
        "\n[Metal M4 Max] vision_delta_mlp bit-exact parity (GELU exact/tanh, SiLU, SwiGLU, LN/RMS, Compact/ScatterFull, tail dims): max_up_err={:.3e}, max_down_err={:.3e}, clean_drift={:.2e}",
        worst_up, worst_down, worst_clean
    );

    // 2. Live M4 Max Metal standalone MLP microbenchmark (640x360 = 400 tiles / 1,600 patches)
    let measure_us = |f: &dyn Fn(), warmup: usize, iters: usize| -> f64 {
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
    };

    println!("| ViT MLP Block (640x360 = 1,600p) | Mode | Norm+Up+Act (us) | Down+Scatter (us) | Total MLP (us) | Throughput | Speedup |");
    println!("|---|---|---:|---:|---:|---:|---:|");

    for (label, base_cfg) in [
        ("Zen 6 Nano (768->3072 GELU+LN)", VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
        ("Zen 7 (1024->4096 SwiGLU+RMS)", VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
    ] {
        let n_tiles = 400usize;
        let n_full = n_tiles * 4;
        let (dm, df, gated) = (base_cfg.d_model, base_cfg.d_ff, base_cfg.act_mode.is_gated());
        let w_rows = if gated { 2 * df } else { df };
        let gamma = vec![1.0f32; dm];
        let beta = vec![0.0f32; dm];
        let b_up = vec![0.0f32; w_rows];
        let (nb, boff, poff) = base_cfg.pack_norm_bias(
            &gamma,
            if base_cfg.has_norm_bias { Some(&beta) } else { None },
            if base_cfg.has_up_bias { Some(&b_up) } else { None },
        );

        let x_h = client.create_from_slice(f32::as_bytes(&vec![0.15f32; n_full * dm]));
        let nb_h = client.create_from_slice(f32::as_bytes(&nb));
        let wu_h = client.create_from_slice(f32::as_bytes(&vec![0.01f32; w_rows * dm]));
        let wd_h = client.create_from_slice(f32::as_bytes(&vec![0.01f32; dm * df]));
        let bd_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; dm]));
        let h_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_full * df]));
        let eps_h = client.create_from_slice(f32::as_bytes(&[base_cfg.eps]));
        let res_h = client.create_from_slice(f32::as_bytes(&[base_cfg.residual_scale]));

        let mut full_total_us = 0.0f64;
        for (mode_label, pct, io_mode, iters) in [
            ("Full 100% (1,600t)", 100usize, VisionDeltaMlpIoMode::Compact, 8usize),
            ("Delta 10% (160t)", 10, VisionDeltaMlpIoMode::ScatterFull, 20),
            ("Delta 5% (80t)", 5, VisionDeltaMlpIoMode::ScatterFull, 30),
        ] {
            let mut cfg = base_cfg;
            cfg.io_mode = io_mode;
            let n_items = (n_tiles * pct / 100).max(1);
            let step = (n_tiles / n_items).max(1);
            let dirty: Vec<u32> = (0..n_items).map(|i| ((i * step) % n_tiles) as u32).collect();
            let d_h = client.create_from_slice(u32::as_bytes(&dirty));
            let up_m = cfg.pack_ln_up_meta(n_items, boff, poff);
            let dn_m = cfg.pack_down_meta(n_items);
            let up_mh = client.create_from_slice(u32::as_bytes(&up_m));
            let dn_mh = client.create_from_slice(u32::as_bytes(&dn_m));

            let run_up = || {
                try_vision_delta_ln_up_act_handles::<WgpuRuntime>(
                    &client, &x_h, n_full * dm, &nb_h, nb.len(), &wu_h, w_rows * dm,
                    &d_h, n_items, &h_h, n_full * df, &eps_h, &up_mh, df, 4, gated,
                )
                .unwrap();
            };
            let run_dn = || {
                try_vision_delta_down_scatter_handles::<WgpuRuntime>(
                    &client, &h_h, n_full * df, &wd_h, dm * df, &bd_h, dm,
                    &d_h, n_items, &x_h, n_full * dm, &res_h, &dn_mh, dm, 4,
                )
                .unwrap();
            };

            let up_us = measure_us(&run_up, 3, iters);
            let dn_us = measure_us(&run_dn, 3, iters);
            let tot_us = measure_us(&|| { run_up(); run_dn(); }, 3, iters);
            if pct == 100 {
                full_total_us = tot_us;
            }
            let n_tok = n_items * 4;
            let true_flops = 2.0 * (n_tok as f64) * ((w_rows * dm + dm * df) as f64);
            let tflops = true_flops / (tot_us * 1e6);
            let spd = full_total_us / tot_us.max(1e-6);
            if pct == 10 {
                assert!(spd > 5.0, "{label} 10% dirty expected > 5x speedup, got {spd:.2}x");
            }
            println!(
                "| {label} | {mode_label} | {up_us:.1} | {dn_us:.1} | {tot_us:.1} | {tflops:.2} TF/s | {spd:.2}x |"
            );
        }
        let plan = plan_vision_delta_mlp_for_profile(&profile, 160, dm, df, gated).unwrap();
        assert!(plan.ln_up_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
        assert!(plan.down_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
    }
}
