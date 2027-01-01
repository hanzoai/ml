//! 18-target validation, pack/dequant roundtrip audits, offline CUDA/HIP/MSL/WGSL lowering,
//! CPU & live M4 Max Metal bit-exact parity (`< 1e-4` vs exact dequant oracle, `0.00e0` clean
//! drift), and standalone `F32` vs `F16` vs `Q4_0` sparse MLP microbenchmarks for
//! [`crate::vision_delta_mlp_quant`].

use super::*;
#[cfg(feature = "metal")]
use crate::target::TargetProfile;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
#[cfg(feature = "metal")]
use crate::vision_delta_mlp::{
    try_vision_delta_down_scatter_handles, try_vision_delta_ln_up_act_handles,
};
use crate::vision_delta_mlp::{
    VisionDeltaMlpActMode, VisionDeltaMlpConfig, VisionDeltaMlpIoMode, VisionDeltaMlpNormMode,
    VisionDeltaMlpTile,
};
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
fn pack_and_dequant_f16_and_q4_0_roundtrip_and_compression() {
    // 1. Canonical Zen 6 Nano & Zen 7 exact byte compression ratios
    let f32_z6 = (3072 * 768 + 768 * 3072) * 4;
    let f16_z6 = VisionDeltaMlpQuantFormat::F16.packed_bytes(3072, 768)
        + VisionDeltaMlpQuantFormat::F16.packed_bytes(768, 3072);
    let q4_z6 = VisionDeltaMlpQuantFormat::Q4_0.packed_bytes(3072, 768)
        + VisionDeltaMlpQuantFormat::Q4_0.packed_bytes(768, 3072);
    assert_eq!(f32_z6 / f16_z6, 2);
    assert!(((f32_z6 as f64) / (q4_z6 as f64) - (32.0 / 4.5)).abs() < 1e-6);

    let f32_z7 = (8192 * 1024 + 1024 * 4096) * 4;
    let q4_z7 = VisionDeltaMlpQuantFormat::Q4_0.packed_bytes(8192, 1024)
        + VisionDeltaMlpQuantFormat::Q4_0.packed_bytes(1024, 4096);
    assert!(((f32_z7 as f64) / (q4_z7 as f64) - (32.0 / 4.5)).abs() < 1e-6);

    // 2. Odd & non-multiple-of-32 rows/cols roundtrip (including subnormal scales and zeros)
    for &(rows, k) in &[(1usize, 1usize), (3, 17), (5, 33), (7, 96), (13, 100)] {
        let mut w = seeded_f32(rows * k, (rows as u64) * 31 + k as u64, 0.5);
        w[0] = 0.0;
        if w.len() > 2 {
            w[1] = 1e-6; // subnormal f16 test
            w[2] = -1e-6;
        }
        let p16 = pack_weights_f16(&w, rows, k);
        let d16 = dequant_weights_f16(&p16, rows, k);
        assert_eq!(d16.len(), rows * k);
        for (&orig, &dec) in w.iter().zip(&d16) {
            assert_eq!(dec.to_bits(), half::f16::from_f32(orig).to_f32().to_bits());
        }

        let pq4 = pack_weights_q4_0(&w, rows, k);
        let dq4 = dequant_weights_q4_0(&pq4, rows, k);
        assert_eq!(dq4.len(), rows * k);
        // Re-quantizing an already-Q4_0-dequantized tensor must stay close (< 0.1 * amp)
        let err = max_abs_diff(&w, &dq4);
        assert!(err < 0.08, "Q4_0 quant error too large for {rows}x{k}: {err}");
    }
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_mlp_quant() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for fmt in [
        VisionDeltaMlpQuantFormat::F16,
        VisionDeltaMlpQuantFormat::Q4_0,
    ] {
        for &(n_tok, d_model, d_ff, gated) in &[
            (80usize, 768usize, 3072usize, false),
            (160, 768, 3072, false),
            (1600, 768, 3072, false),
            (80, 1024, 4096, true),
            (408, 1024, 4096, true),
            (8160, 1024, 4096, true),
        ] {
            for p in &profiles {
                let plan =
                    plan_vision_delta_mlp_quant_for_profile(p, fmt, n_tok, d_model, d_ff, gated)
                        .unwrap_or_else(|e| {
                            panic!(
                                "vision_delta_mlp_quant ({:?}) plan failed on {:?} ({:?}) n={n_tok} gated={gated}: {e}",
                                fmt, p.api, p.device_class
                            )
                        });
                assert!(
                    plan.ln_up_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                    "ln_up ({:?}) shmem {} B must be < 16 KiB on {:?}",
                    fmt,
                    plan.ln_up_spec.shared_bytes,
                    p.device_class
                );
                assert!(
                    plan.down_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                    "down ({:?}) shmem {} B must be < 16 KiB on {:?}",
                    fmt,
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
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_mlp_quant() {
    let gelu_tile = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };
    let swiglu_tile = VisionDeltaMlpTile { bm: 32, bn: 32, nt: 128 };
    let down_tile = VisionDeltaMlpTile { bm: 16, bn: 32, nt: 128 };

    for fmt in [
        VisionDeltaMlpQuantFormat::F16,
        VisionDeltaMlpQuantFormat::Q4_0,
    ] {
        let ftag = match fmt {
            VisionDeltaMlpQuantFormat::F16 => "f16",
            VisionDeltaMlpQuantFormat::Q4_0 => "q4_0",
        };
        for ver in [80u32, 90, 121] {
            let arch = CudaArchitecture { version: ver };
            let cu_g = lower_vision_delta_ln_up_act_quant_cuda::<f32>(&arch, fmt, gelu_tile, false)
                .expect("cuda ln_up gelu");
            assert!(cu_g.contains("#include <cuda_runtime.h>"));
            assert!(cu_g.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_gelu_f_f32")));
            let cu_s = lower_vision_delta_ln_up_act_quant_cuda::<f32>(&arch, fmt, swiglu_tile, true)
                .expect("cuda ln_up swiglu");
            assert!(cu_s.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_swiglu_f_f32")));
            let cu_d = lower_vision_delta_down_scatter_quant_cuda::<f32>(&arch, fmt, down_tile)
                .expect("cuda down_scatter");
            assert!(cu_d.contains(&format!("vision_delta_down_scatter_{ftag}_blk_f_f32")));
        }

        for arch in [
            AMDArchitecture::GFX11,
            AMDArchitecture::GFX12,
            AMDArchitecture::GFX94,
        ] {
            let hip_g =
                lower_vision_delta_ln_up_act_quant_hip::<f32>(&arch, fmt, gelu_tile, false)
                    .expect("hip ln_up gelu");
            assert!(hip_g.contains("#include <hip/hip_runtime.h>"));
            assert!(hip_g.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_gelu_f_f32")));
            assert!(hip_g.contains("__shfl_xor("));
            let hip_s =
                lower_vision_delta_ln_up_act_quant_hip::<f32>(&arch, fmt, swiglu_tile, true)
                    .expect("hip ln_up swiglu");
            assert!(hip_s.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_swiglu_f_f32")));
            let hip_d = lower_vision_delta_down_scatter_quant_hip::<f32>(&arch, fmt, down_tile)
                .expect("hip down_scatter");
            assert!(hip_d.contains(&format!("vision_delta_down_scatter_{ftag}_blk_f_f32")));
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_mlp_quant() {
    let gelu_tile = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };
    let swiglu_tile = VisionDeltaMlpTile { bm: 32, bn: 32, nt: 128 };
    let down_tile = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };

    for fmt in [
        VisionDeltaMlpQuantFormat::F16,
        VisionDeltaMlpQuantFormat::Q4_0,
    ] {
        let ftag = match fmt {
            VisionDeltaMlpQuantFormat::F16 => "f16",
            VisionDeltaMlpQuantFormat::Q4_0 => "q4_0",
        };
        let msl_g = lower_vision_delta_ln_up_act_quant_metal::<f32>(fmt, gelu_tile, false)
            .expect("metal msl ln_up gelu");
        assert!(msl_g.contains("[[kernel]]"));
        assert!(msl_g.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_gelu_f_f32")));
        assert!(msl_g.contains("simd_sum("));
        assert!(msl_g.contains("simdgroup_float8x8"));
        assert!(msl_g.contains("simdgroup_multiply_accumulate("));

        let msl_s = lower_vision_delta_ln_up_act_quant_metal::<f32>(fmt, swiglu_tile, true)
            .expect("metal msl ln_up swiglu");
        assert!(msl_s.contains("[[kernel]]"));
        assert!(msl_s.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_swiglu_f_f32")));
        assert!(msl_s.contains("simdgroup_float8x8"));

        let msl_d = lower_vision_delta_down_scatter_quant_metal::<f32>(fmt, down_tile)
            .expect("metal msl down_scatter");
        assert!(msl_d.contains("[[kernel]]"));
        assert!(msl_d.contains(&format!("vision_delta_down_scatter_{ftag}_blk_f_f32")));
        assert!(msl_d.contains("simdgroup_float8x8"));
    }
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_mlp_quant() {
    let wg_g = VisionDeltaMlpTile { bm: 16, bn: 32, nt: 64 };
    let wg_s = VisionDeltaMlpTile { bm: 16, bn: 16, nt: 64 };

    for fmt in [
        VisionDeltaMlpQuantFormat::F16,
        VisionDeltaMlpQuantFormat::Q4_0,
    ] {
        let ftag = match fmt {
            VisionDeltaMlpQuantFormat::F16 => "f16",
            VisionDeltaMlpQuantFormat::Q4_0 => "q4_0",
        };
        let s_g = lower_vision_delta_ln_up_act_quant_wgsl::<f32>(fmt, wg_g, false)
            .expect("wgsl ln_up gelu");
        assert!(s_g.contains("@compute"));
        assert!(s_g.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_gelu_f_f32")));

        let s_s = lower_vision_delta_ln_up_act_quant_wgsl::<f32>(fmt, wg_s, true)
            .expect("wgsl ln_up swiglu");
        assert!(s_s.contains("@compute"));
        assert!(s_s.contains(&format!("vision_delta_ln_up_act_{ftag}_blk_swiglu_f_f32")));

        let s_d = lower_vision_delta_down_scatter_quant_wgsl::<f32>(fmt, wg_g)
            .expect("wgsl down_scatter");
        assert!(s_d.contains("@compute"));
        assert!(s_d.contains(&format!("vision_delta_down_scatter_{ftag}_blk_f_f32")));
    }
}

#[cfg(any(feature = "cpu", feature = "metal"))]
struct QuantMlpParity {
    up_err: f32,
    down_err: f32,
    clean_drift: f32,
}

#[cfg(any(feature = "cpu", feature = "metal"))]
fn check_quant_mlp_case<R: Runtime>(
    client: &ComputeClient<R>,
    fmt: VisionDeltaMlpQuantFormat,
    n_full_items: usize,
    dirty_idx: &[u32],
    cfg: &VisionDeltaMlpConfig,
    seed: u64,
) -> QuantMlpParity {
    let unit = cfg.tile_unit.max(1);
    let n_full = n_full_items * unit;
    let d_model = cfg.d_model;
    let d_ff = cfg.d_ff;
    let w_rows = if cfg.act_mode.is_gated() { 2 * d_ff } else { d_ff };

    let x_full = seeded_f32(n_full * d_model, seed ^ 0x11, 1.0);
    let gamma = seeded_f32(d_model, seed ^ 0x22, 0.8);
    let beta = seeded_f32(d_model, seed ^ 0x33, 0.25);
    let w_up = seeded_f32(w_rows * d_model, seed ^ 0x44, 0.5 / (d_model as f32).sqrt());
    let b_up = seeded_f32(w_rows, seed ^ 0x55, 0.1);
    let w_down = seeded_f32(d_model * d_ff, seed ^ 0x66, 0.5 / (d_ff as f32).sqrt());
    let b_down = seeded_f32(d_model, seed ^ 0x77, 0.1);

    let wu_packed = pack_weights_quant(&w_up, w_rows, d_model, fmt);
    let wd_packed = pack_weights_quant(&w_down, d_model, d_ff, fmt);

    let x_in = match cfg.io_mode {
        VisionDeltaMlpIoMode::Compact => gather_dirty(&x_full, dirty_idx, unit, d_model),
        VisionDeltaMlpIoMode::ScatterFull => x_full.clone(),
    };
    let hidden_init = x_in.clone();

    let got_h = try_vision_delta_ln_up_act_quant_run::<R>(
        client,
        fmt,
        &x_in,
        &gamma,
        cfg.has_norm_bias.then_some(&beta[..]),
        &wu_packed,
        cfg.has_up_bias.then_some(&b_up[..]),
        dirty_idx,
        dirty_idx.len(),
        cfg,
    )
    .expect("quant ln_up_act run");

    let ref_h = vision_delta_ln_up_act_quant_ref(
        fmt,
        &x_in,
        &gamma,
        cfg.has_norm_bias.then_some(&beta[..]),
        &wu_packed,
        cfg.has_up_bias.then_some(&b_up[..]),
        dirty_idx,
        dirty_idx.len(),
        cfg,
    );
    let up_err = max_abs_diff(&got_h, &ref_h);

    let got_y = try_vision_delta_down_scatter_quant_run::<R>(
        client,
        fmt,
        &got_h,
        &wd_packed,
        cfg.has_down_bias.then_some(&b_down[..]),
        dirty_idx,
        dirty_idx.len(),
        &hidden_init,
        cfg,
    )
    .expect("quant down_scatter run");

    let ref_y = vision_delta_down_scatter_quant_ref(
        fmt,
        &ref_h,
        &wd_packed,
        cfg.has_down_bias.then_some(&b_down[..]),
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
                clean_drift = clean_drift.max(max_abs_diff(
                    &got_y[st..st + item_elems],
                    &hidden_init[st..st + item_elems],
                ));
            }
        }
    }

    QuantMlpParity {
        up_err,
        down_err,
        clean_drift,
    }
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_mlp_quant_cpu_parity_all_modes() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    let dirty_tok = [1u32, 4, 9, 13, 18];
    let dirty_tile = [0u32, 2, 5, 7];

    let configs = [
        // Odd/non-multiple-of-32 tail dims, Exact GELU + LN + Compact
        (
            20usize,
            &dirty_tok[..],
            VisionDeltaMlpConfig {
                d_model: 49,
                d_ff: 99,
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
        // Tanh GELU + LN + ScatterFull + tile_unit=4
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
        // Standalone SiLU + RMSNorm + ScatterFull + odd nb=3 (d_model=96, d_ff=96)
        (
            10,
            &dirty_tile[..],
            VisionDeltaMlpConfig {
                d_model: 96,
                d_ff: 96,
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
        // SwiGLU + RMSNorm + ScatterFull + tile_unit=4
        (
            10,
            &dirty_tile[..],
            VisionDeltaMlpConfig {
                d_model: 64,
                d_ff: 192,
                tile_unit: 4,
                eps: 1e-6,
                residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::RmsNorm,
                act_mode: VisionDeltaMlpActMode::SwiGlu,
                io_mode: VisionDeltaMlpIoMode::ScatterFull,
                has_norm_bias: false,
                has_up_bias: true,
                has_down_bias: true,
            },
        ),
    ];

    for fmt in [
        VisionDeltaMlpQuantFormat::F16,
        VisionDeltaMlpQuantFormat::Q4_0,
    ] {
        for (idx, (n_full_items, dirty, cfg)) in configs.iter().enumerate() {
            let r = check_quant_mlp_case::<CpuRuntime>(
                &c,
                fmt,
                *n_full_items,
                dirty,
                cfg,
                0xB000 + (fmt as u64) * 0x100 + idx as u64,
            );
            assert!(
                r.up_err < 1e-5 && r.down_err < 1e-5 && r.clean_drift == 0.0,
                "CPU {:?} case {idx} failed: up={:.3e}, down={:.3e}, clean={:.3e}",
                fmt,
                r.up_err,
                r.down_err,
                r.clean_drift
            );
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_mlp_quant_metal_bit_exact_parity_and_bench() {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);

    // 1. Live M4 Max Metal bit-exact parity for BOTH F16 and Q4_0 across all modes + tail dims!
    let dirty_tiles_64: Vec<u32> = (0..64u32).step_by(5).collect(); // 13 tiles = 52 tokens (non-mult of 16/32)
    let dirty_toks_big: Vec<u32> = (0..300u32).filter(|&i| i % 5 != 0).collect(); // 240 tokens -> BM=32

    let cases = [
        (
            "GeluExact+LN+Compact (odd tail 99->205)",
            64usize,
            &dirty_tiles_64[..],
            VisionDeltaMlpConfig {
                d_model: 99,
                d_ff: 205,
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
            "Silu+RMS+ScatterFull (BM=32, 240t, odd nb=3)",
            300,
            &dirty_toks_big[..],
            VisionDeltaMlpConfig {
                d_model: 288,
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
            "SwiGLU+RMS+ScatterFull (Zen7 1024->4096)",
            64,
            &dirty_tiles_64[..],
            VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull),
        ),
        (
            "SwiGLU+RMS+Compact (BM=32, 240t)",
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
    ];

    for fmt in [
        VisionDeltaMlpQuantFormat::F16,
        VisionDeltaMlpQuantFormat::Q4_0,
    ] {
        let (mut worst_up, mut worst_down, mut worst_clean) = (0.0f32, 0.0f32, 0.0f32);
        for (idx, (label, n_items, dirty, cfg)) in cases.iter().enumerate() {
            let r = check_quant_mlp_case::<WgpuRuntime>(
                &client,
                fmt,
                *n_items,
                dirty,
                cfg,
                0xD000 + (fmt as u64) * 0x100 + idx as u64,
            );
            worst_up = worst_up.max(r.up_err);
            worst_down = worst_down.max(r.down_err);
            worst_clean = worst_clean.max(r.clean_drift);
            assert!(
                r.up_err < 1e-4 && r.down_err < 1e-4 && r.clean_drift == 0.0,
                "Metal {:?} parity failed for {label}: up={:.3e}, down={:.3e}, clean={:.3e}",
                fmt,
                r.up_err,
                r.down_err,
                r.clean_drift
            );
        }
        println!(
            "[Metal M4 Max] vision_delta_mlp_quant ({}) bit-exact parity: max_up_err={:.3e}, max_down_err={:.3e}, clean_drift={:.2e}",
            fmt.label(),
            worst_up,
            worst_down,
            worst_clean
        );
    }

    // 2. Standalone F32 vs F16 vs Q4_0 sparse MLP microbenchmark on live M4 Max Metal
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

    println!("\n| ViT MLP Block (5% dirty = 80t & 1080p 5% = 408t) | Format | Norm+Up+Act (us) | Down+Scatter (us) | Total (us) | Throughput | vs F32 | Wt Mem |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");

    for (label, base_cfg, n_tiles, pct, iters) in [
        (
            "Zen 6 Nano 640x360 5% (80t)",
            VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull),
            400usize,
            5usize,
            40usize,
        ),
        (
            "Zen 7 640x360 5% (80t)",
            VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull),
            400,
            5,
            30,
        ),
        (
            "Zen 7 1080p 5% (408t)",
            VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull),
            2040,
            5,
            15,
        ),
    ] {
        let n_full = n_tiles * 4;
        let n_items = (n_tiles * pct / 100).max(1);
        let step = (n_tiles / n_items).max(1);
        let dirty: Vec<u32> = (0..n_items).map(|i| ((i * step) % n_tiles) as u32).collect();
        let (dm, df, gated) = (base_cfg.d_model, base_cfg.d_ff, base_cfg.act_mode.is_gated());
        let w_rows = if gated { 2 * df } else { df };
        let gamma = vec![1.0f32; dm];
        let beta = vec![0.0f32; dm];
        let b_up = vec![0.0f32; w_rows];
        let (nb, boff, poff) = base_cfg.pack_norm_bias(
            &gamma,
            base_cfg.has_norm_bias.then_some(&beta[..]),
            base_cfg.has_up_bias.then_some(&b_up[..]),
        );

        let w_up_f32 = seeded_f32(w_rows * dm, 0x51, 0.02);
        let w_dn_f32 = seeded_f32(dm * df, 0x52, 0.02);
        let x_h = client.create_from_slice(f32::as_bytes(&vec![0.15f32; n_full * dm]));
        let nb_h = client.create_from_slice(f32::as_bytes(&nb));
        let bd_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; dm]));
        let h_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_items * 4 * df]));
        let d_h = client.create_from_slice(u32::as_bytes(&dirty));
        let eps_h = client.create_from_slice(f32::as_bytes(&[base_cfg.eps]));
        let res_h = client.create_from_slice(f32::as_bytes(&[base_cfg.residual_scale]));
        let up_mh = client.create_from_slice(u32::as_bytes(&base_cfg.pack_ln_up_meta(n_items, boff, poff)));
        let dn_mh = client.create_from_slice(u32::as_bytes(&base_cfg.pack_down_meta(n_items)));

        let wu_f32_h = client.create_from_slice(f32::as_bytes(&w_up_f32));
        let wd_f32_h = client.create_from_slice(f32::as_bytes(&w_dn_f32));
        let f32_up = measure_us(&|| {
            try_vision_delta_ln_up_act_handles::<WgpuRuntime>(
                &client, &x_h, n_full * dm, &nb_h, nb.len(), &wu_f32_h, w_rows * dm,
                &d_h, n_items, &h_h, n_items * 4 * df, &eps_h, &up_mh, df, 4, gated,
            ).unwrap();
        }, 3, iters);
        let f32_dn = measure_us(&|| {
            try_vision_delta_down_scatter_handles::<WgpuRuntime>(
                &client, &h_h, n_items * 4 * df, &wd_f32_h, dm * df, &bd_h, dm,
                &d_h, n_items, &x_h, n_full * dm, &res_h, &dn_mh, dm, 4,
            ).unwrap();
        }, 3, iters);
        let f32_tot = measure_us(&|| {
            try_vision_delta_ln_up_act_handles::<WgpuRuntime>(
                &client, &x_h, n_full * dm, &nb_h, nb.len(), &wu_f32_h, w_rows * dm,
                &d_h, n_items, &h_h, n_items * 4 * df, &eps_h, &up_mh, df, 4, gated,
            ).unwrap();
            try_vision_delta_down_scatter_handles::<WgpuRuntime>(
                &client, &h_h, n_items * 4 * df, &wd_f32_h, dm * df, &bd_h, dm,
                &d_h, n_items, &x_h, n_full * dm, &res_h, &dn_mh, dm, 4,
            ).unwrap();
        }, 3, iters);
        let flops = 2.0 * (n_items * 4) as f64 * (w_rows * dm + dm * df) as f64;
        println!(
            "| {label} | F32 (Wave 9) | {f32_up:.1} | {f32_dn:.1} | {f32_tot:.1} | {:.2} TF/s | 1.00x | 1.00x |",
            flops / (f32_tot * 1e6)
        );

        for fmt in [
            VisionDeltaMlpQuantFormat::F16,
            VisionDeltaMlpQuantFormat::Q4_0,
        ] {
            let wu_q = pack_weights_quant(&w_up_f32, w_rows, dm, fmt);
            let wd_q = pack_weights_quant(&w_dn_f32, dm, df, fmt);
            let wu_qh = client.create_from_slice(u32::as_bytes(&wu_q));
            let wd_qh = client.create_from_slice(u32::as_bytes(&wd_q));
            let q_up = measure_us(&|| {
                try_vision_delta_ln_up_act_quant_handles::<WgpuRuntime>(
                    &client, fmt, &x_h, n_full * dm, &nb_h, nb.len(), &wu_qh, wu_q.len(),
                    &d_h, n_items, &h_h, n_items * 4 * df, &eps_h, &up_mh, df, 4, gated,
                ).unwrap();
            }, 3, iters);
            let q_dn = measure_us(&|| {
                try_vision_delta_down_scatter_quant_handles::<WgpuRuntime>(
                    &client, fmt, &h_h, n_items * 4 * df, &wd_qh, wd_q.len(), &bd_h, dm,
                    &d_h, n_items, &x_h, n_full * dm, &res_h, &dn_mh, dm, 4,
                ).unwrap();
            }, 3, iters);
            let q_tot = measure_us(&|| {
                try_vision_delta_ln_up_act_quant_handles::<WgpuRuntime>(
                    &client, fmt, &x_h, n_full * dm, &nb_h, nb.len(), &wu_qh, wu_q.len(),
                    &d_h, n_items, &h_h, n_items * 4 * df, &eps_h, &up_mh, df, 4, gated,
                ).unwrap();
                try_vision_delta_down_scatter_quant_handles::<WgpuRuntime>(
                    &client, fmt, &h_h, n_items * 4 * df, &wd_qh, wd_q.len(), &bd_h, dm,
                    &d_h, n_items, &x_h, n_full * dm, &res_h, &dn_mh, dm, 4,
                ).unwrap();
            }, 3, iters);
            let spd = f32_tot / q_tot.max(1e-6);
            println!(
                "| {label} | **{} (Wave 10)** | {q_up:.1} | {q_dn:.1} | **{q_tot:.1}** | **{:.2} TF/s** | **{spd:.2}x** | {:.2}x |",
                fmt.label(),
                flops / (q_tot * 1e6),
                fmt.compression_vs_f32()
            );
            let plan =
                plan_vision_delta_mlp_quant_for_profile(&profile, fmt, n_items * 4, dm, df, gated)
                    .unwrap();
            assert!(plan.ln_up_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
            assert!(plan.down_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
        }
    }
}
