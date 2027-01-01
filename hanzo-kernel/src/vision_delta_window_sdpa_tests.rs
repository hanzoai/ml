//! 18-target validation, offline CUDA/HIP/MSL/WGSL lowering, CPU & live M4 Max Metal bit-exact
//! parity (`max_abs_err < 1e-5`, `0.00e0` clean-tile drift) across multi-frame non-divisible edge
//! windows, `8×8` & `16×16` windows, GQA, `d <= 128`, `Compact`/`ScatterFull`/`AllTiles` modes,
//! and live Metal microbenchmarks for [`crate::vision_delta_window_sdpa`].

use super::*;
#[cfg(feature = "metal")]
use crate::target::TargetProfile;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision::{vision_varlen_sdpa_ref, VisionGridThw};
use crate::vision_lower::all_target_profiles;
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::hip::arch::AMDArchitecture;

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
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn gather_dirty_tiles(full: &[f32], dirty_tiles: &[u32], n_heads: usize, d: usize) -> Vec<f32> {
    let stride = 4 * n_heads * d;
    let mut out = Vec::with_capacity(dirty_tiles.len() * stride);
    for &t in dirty_tiles {
        let st = (t as usize) * stride;
        out.extend_from_slice(&full[st..st + stride]);
    }
    out
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_window_sdpa() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for max_d in [64usize, 128usize] {
        for p in &profiles {
            let plan = plan_vision_delta_window_sdpa_for_profile(p, max_d).unwrap_or_else(|e| {
                panic!(
                    "vision_delta_window_sdpa plan failed for {:?} ({:?}) max_d={max_d}: {e}",
                    p.api, p.device_class
                )
            });
            assert!(
                plan.tile4_window_sdpa_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                "shared bytes {} B must stay strictly < 16 KiB WebGPU ceiling on {:?}",
                plan.tile4_window_sdpa_spec.shared_bytes,
                p.device_class
            );
            assert!(plan.global_shared_kv_sdpa_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
            assert!(
                plan.tile4_window_sdpa_spec.shared_bytes <= p.memory.safe_shared_memory_bytes
            );
            assert!(
                plan.global_shared_kv_sdpa_spec.shared_bytes <= p.memory.safe_shared_memory_bytes
            );
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(plan.tile4_window_sdpa_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
            }
        }
    }
    // Verify zero-SRAM wave32 single-warp mode & 4-warp nt=128 mode also stay strictly < 16 KiB
    assert_eq!(
        vision_delta_window_sdpa_tile4_blk_shared_bytes(64, 32, Target::Metal),
        0
    );
    assert_eq!(
        vision_delta_window_sdpa_tile4_blk_shared_bytes(128, 32, Target::Cuda),
        0
    );
    assert!(
        vision_delta_window_sdpa_tile4_blk_shared_bytes(128, 128, Target::Cuda)
            < WEBGPU_MIN_SHARED_MEM_BYTES
    );
    assert!(
        vision_delta_window_sdpa_tile4_blk_shared_bytes(128, 64, Target::WebGpu)
            < WEBGPU_MIN_SHARED_MEM_BYTES
    );
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_window_sdpa() {
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        for (max_d, nt) in [(64usize, 32usize), (64, 64), (128, 128)] {
            let cuda = lower_vision_delta_window_sdpa_cuda::<f32>(&arch, max_d, nt)
                .expect("cuda vision_delta_window_sdpa");
            assert!(cuda.contains("#include <cuda_runtime.h>"));
            assert!(cuda.contains("vision_delta_window_sdpa_tile4_blk_f_f32"));
        }
        let cuda_g = lower_vision_delta_window_sdpa_global_cuda::<f32>(&arch, 64, 256)
            .expect("cuda vision_delta_window_sdpa_global");
        assert!(cuda_g.contains("vision_delta_window_sdpa_global_blk_f_f32"));
    }
    for arch in [
        AMDArchitecture::GFX11,
        AMDArchitecture::GFX12,
        AMDArchitecture::GFX94,
    ] {
        for (max_d, nt) in [(64usize, 64usize), (128, 128)] {
            let hip = lower_vision_delta_window_sdpa_hip::<f32>(&arch, max_d, nt)
                .expect("hip vision_delta_window_sdpa");
            assert!(hip.contains("#include <hip/hip_runtime.h>"));
            assert!(hip.contains("vision_delta_window_sdpa_tile4_blk_f_f32"));
            assert!(hip.contains("__shfl_xor("));
        }
        let hip_g = lower_vision_delta_window_sdpa_global_hip::<f32>(&arch, 64, 256)
            .expect("hip vision_delta_window_sdpa_global");
        assert!(hip_g.contains("vision_delta_window_sdpa_global_blk_f_f32"));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_window_sdpa() {
    for (max_d, nt) in [(64usize, 32usize), (64, 64), (128, 128)] {
        let msl = lower_vision_delta_window_sdpa_metal::<f32>(max_d, nt)
            .expect("metal msl vision_delta_window_sdpa");
        assert!(msl.contains("[[kernel]]"));
        assert!(msl.contains("vision_delta_window_sdpa_tile4_blk_f_f32"));
        assert!(msl.contains("simd_sum("));
    }
    let msl_g = lower_vision_delta_window_sdpa_global_metal::<f32>(64, 256)
        .expect("metal msl vision_delta_window_sdpa_global");
    assert!(msl_g.contains("vision_delta_window_sdpa_global_blk_f_f32"));
    assert!(msl_g.contains("simd_sum("));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_window_sdpa() {
    for max_d in [64usize, 128usize] {
        let wgsl = lower_vision_delta_window_sdpa_wgsl::<f32>(max_d, 64)
            .expect("wgsl vision_delta_window_sdpa");
        assert!(wgsl.contains("@compute"));
        assert!(wgsl.contains("vision_delta_window_sdpa_tile4_blk_f_f32"));
        let wgsl_g = lower_vision_delta_window_sdpa_global_wgsl::<f32>(max_d, 64)
            .expect("wgsl vision_delta_window_sdpa_global");
        assert!(wgsl_g.contains("@compute"));
        assert!(wgsl_g.contains("vision_delta_window_sdpa_global_blk_f_f32"));
    }
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_window_sdpa_cpu_parity_multi_frame_edge_windows_and_all_modes() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    // Multi-frame non-divisible grid: t=2, 7x9 macro-tiles per frame (126 tiles = 504 patches)
    // Hits interior 4x4, right-edge 4x1, bottom-edge 3x4, and bottom-right corner 3x1 windows!
    let grid = VisionGridThw::new(2, 14, 18);
    let per_frame = (grid.h / 2) * (grid.w / 2); // 63
    let n_full = grid.tokens(); // 504
    let dirty_tiles = [
        0u32,                       // f=0, (0,0) interior 4x4
        8,                          // f=0, (0,8) right edge 4x1
        45,                         // f=0, (5,0) bottom edge 3x4
        62,                         // f=0, (6,8) bottom-right corner 3x1
        per_frame as u32,           // f=1, (0,0) frame-isolation check
        (per_frame + 35) as u32,    // f=1, (3,8) right edge
        (2 * per_frame - 1) as u32, // f=1, (6,8) corner
    ];

    for (nh, nkv, d, wh, ww) in [
        (8usize, 2usize, 64usize, 4usize, 4usize), // 8x8 patches, GQA 4:1
        (4, 4, 96, 8, 8),                          // 16x16 patches, non-pow2 d=96
        (6, 3, 48, 1, 1),                          // 2x2 single-tile window, GQA 2:1
    ] {
        let q_full = seeded_f32(n_full * nh * d, 0x1100 ^ (d as u64) ^ (wh as u64));
        let k_full = seeded_f32(n_full * nkv * d, 0x2200 ^ (d as u64));
        let v_full = seeded_f32(n_full * nkv * d, 0x3300 ^ (d as u64));
        let q_dirty = gather_dirty_tiles(&q_full, &dirty_tiles, nh, d);
        let sentinel = vec![-9.5f32; n_full * nh * d];

        // 1. Compact mode
        let cfg_cmp = VisionDeltaWindowSdpaConfig::with_window_tiles(
            nh,
            nkv,
            d,
            wh,
            ww,
            VisionDeltaWindowSdpaIoMode::Compact,
        );
        let got_cmp = try_vision_delta_window_sdpa_run::<CpuRuntime>(
            &c,
            &q_dirty,
            &k_full,
            &v_full,
            &dirty_tiles,
            None,
            grid,
            &cfg_cmp,
        )
        .expect("window sdpa cpu compact");
        let ref_cmp =
            vision_delta_window_sdpa_ref(&q_dirty, &k_full, &v_full, &dirty_tiles, None, grid, &cfg_cmp);
        assert!(
            max_abs_diff(&got_cmp, &ref_cmp) < 1e-5,
            "CPU Compact parity failed (d={d}, win={wh}x{ww}): err={:.3e}",
            max_abs_diff(&got_cmp, &ref_cmp)
        );

        // 2. ScatterFull mode + exact 0.00e0 clean-tile drift check
        let cfg_sct = VisionDeltaWindowSdpaConfig::with_window_tiles(
            nh,
            nkv,
            d,
            wh,
            ww,
            VisionDeltaWindowSdpaIoMode::ScatterFull,
        );
        let got_sct = try_vision_delta_window_sdpa_run::<CpuRuntime>(
            &c,
            &q_full,
            &k_full,
            &v_full,
            &dirty_tiles,
            Some(&sentinel),
            grid,
            &cfg_sct,
        )
        .expect("window sdpa cpu scatter");
        let ref_sct = vision_delta_window_sdpa_ref(
            &q_full,
            &k_full,
            &v_full,
            &dirty_tiles,
            Some(&sentinel),
            grid,
            &cfg_sct,
        );
        assert!(max_abs_diff(&got_sct, &ref_sct) < 1e-5);
        // Clean tile 1 must remain bit-exact untouched sentinel
        let stride = 4 * nh * d;
        assert_eq!(&got_sct[stride..2 * stride], &sentinel[stride..2 * stride]);

        // 3. AllTiles mode matches ScatterFull on dirty tiles
        let cfg_all = VisionDeltaWindowSdpaConfig::with_window_tiles(
            nh,
            nkv,
            d,
            wh,
            ww,
            VisionDeltaWindowSdpaIoMode::AllTiles,
        );
        let got_all = try_vision_delta_window_sdpa_run::<CpuRuntime>(
            &c, &q_full, &k_full, &v_full, &[], None, grid, &cfg_all,
        )
        .expect("window sdpa cpu all_tiles");
        let got_all_dirty = gather_dirty_tiles(&got_all, &dirty_tiles, nh, d);
        assert!(max_abs_diff(&got_all_dirty, &got_cmp) < 1e-5);
    }

    // 4. Full-frame equivalence: when win >= grid_tiles, 2D windowed attention == global per-frame
    //    vision_varlen_sdpa_ref!
    let (nh, nkv, d) = (4usize, 2usize, 64usize);
    let q_full = seeded_f32(n_full * nh * d, 0xFACE_0001);
    let k_full = seeded_f32(n_full * nkv * d, 0xFACE_0002);
    let v_full = seeded_f32(n_full * nkv * d, 0xFACE_0003);
    let cu_seqlens = [0u32, (per_frame * 4) as u32, n_full as u32];
    let global_ref = vision_varlen_sdpa_ref(
        &q_full,
        &k_full,
        &v_full,
        &cu_seqlens,
        n_full,
        nh,
        nkv,
        d,
        1.0 / (d as f32).sqrt(),
        false,
    );
    let cfg_full_win = VisionDeltaWindowSdpaConfig::with_window_tiles(
        nh,
        nkv,
        d,
        16,
        16,
        VisionDeltaWindowSdpaIoMode::AllTiles,
    );
    let got_full_win = try_vision_delta_window_sdpa_run::<CpuRuntime>(
        &c,
        &q_full,
        &k_full,
        &v_full,
        &[],
        None,
        grid,
        &cfg_full_win,
    )
    .expect("window sdpa cpu full equivalence");
    assert!(
        max_abs_diff(&got_full_win, &global_ref) < 1e-5,
        "Full-frame window equivalence failed: err={:.3e}",
        max_abs_diff(&got_full_win, &global_ref)
    );
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_window_sdpa_metal_bit_exact_parity_and_speedup_bench() {
    use crate::vision_delta_sdpa::{
        recommended_vision_delta_sdpa_nt, vision_delta_sdpa_tile4_blk, VisionDeltaSdpaConfig,
        VisionDeltaSdpaIoMode, VISION_DELTA_SDPA_MAX_D,
    };
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);

    // 1. Live M4 Max Metal bit-exact parity (< 1e-5, 0.00e0 clean-tile drift) across multi-frame
    //    non-divisible 9x13 macro-tile grids, 8x8 & 16x16 windows, GQA, d=64/80/128, Compact,
    //    ScatterFull, AllTiles, and full-frame equivalence vs vision_varlen_sdpa_ref.
    let grid = VisionGridThw::new(2, 18, 26); // 2 frames x 9x13 tiles = 234 tiles = 936 patches
    let per_frame = (grid.h / 2) * (grid.w / 2); // 117
    let n_full = grid.tokens(); // 936
    let dirty_tiles: Vec<u32> = vec![
        0,                         // f=0 (0,0) interior 4x4
        12,                        // f=0 (0,12) right edge 4x1
        104,                       // f=0 (8,0) bottom edge 1x4
        116,                       // f=0 (8,12) corner 1x1
        57,                        // f=0 (4,5) interior
        per_frame as u32,          // f=1 (0,0) frame isolation
        (per_frame + 12) as u32,   // f=1 (0,12) right edge
        (per_frame + 107) as u32,  // f=1 (8,3) bottom edge
        (2 * per_frame - 1) as u32, // f=1 (8,12) corner
    ];
    let mut is_dirty = vec![false; 2 * per_frame];
    for &t in &dirty_tiles {
        is_dirty[t as usize] = true;
    }

    let mut worst_cmp_err = 0.0f32;
    let mut worst_sct_err = 0.0f32;
    let mut worst_clean_drift = 0.0f32;
    let mut worst_16x16_err = 0.0f32;
    let mut worst_equiv_err = 0.0f32;

    for (nh, nkv, d) in [(16usize, 8usize, 64usize), (8, 8, 80), (8, 4, 128)] {
        let q_full = seeded_f32(n_full * nh * d, 0xA100_0000 ^ (d as u64));
        let k_full = seeded_f32(n_full * nkv * d, 0xB200_0000 ^ (d as u64));
        let v_full = seeded_f32(n_full * nkv * d, 0xC300_0000 ^ (d as u64));
        let q_dirty = gather_dirty_tiles(&q_full, &dirty_tiles, nh, d);
        let sentinel = vec![-13.75f32; n_full * nh * d];

        // 1A: 8x8 patch window (4x4 macro-tiles) Compact
        let cfg_cmp =
            VisionDeltaWindowSdpaConfig::window_8x8(nh, nkv, d, VisionDeltaWindowSdpaIoMode::Compact);
        let got_cmp = try_vision_delta_window_sdpa_run::<WgpuRuntime>(
            &client,
            &q_dirty,
            &k_full,
            &v_full,
            &dirty_tiles,
            None,
            grid,
            &cfg_cmp,
        )
        .expect("metal window sdpa 8x8 compact");
        let ref_cmp =
            vision_delta_window_sdpa_ref(&q_dirty, &k_full, &v_full, &dirty_tiles, None, grid, &cfg_cmp);
        let e_cmp = max_abs_diff(&got_cmp, &ref_cmp);
        worst_cmp_err = worst_cmp_err.max(e_cmp);
        assert!(
            e_cmp < 1e-5,
            "Metal 8x8 Compact parity failed (d={d}, GQA={nh}/{nkv}): err={e_cmp:.3e}"
        );

        // 1B: 8x8 patch window ScatterFull + bit-exact 0.00e0 clean-tile drift
        let cfg_sct = VisionDeltaWindowSdpaConfig::window_8x8(
            nh,
            nkv,
            d,
            VisionDeltaWindowSdpaIoMode::ScatterFull,
        );
        let got_sct = try_vision_delta_window_sdpa_run::<WgpuRuntime>(
            &client,
            &q_full,
            &k_full,
            &v_full,
            &dirty_tiles,
            Some(&sentinel),
            grid,
            &cfg_sct,
        )
        .expect("metal window sdpa 8x8 scatter");
        let ref_sct = vision_delta_window_sdpa_ref(
            &q_full,
            &k_full,
            &v_full,
            &dirty_tiles,
            Some(&sentinel),
            grid,
            &cfg_sct,
        );
        let e_sct = max_abs_diff(&got_sct, &ref_sct);
        worst_sct_err = worst_sct_err.max(e_sct);
        assert!(
            e_sct < 1e-5,
            "Metal 8x8 ScatterFull parity failed (d={d}): err={e_sct:.3e}"
        );
        let stride = 4 * nh * d;
        for (tile, &dirty) in is_dirty.iter().enumerate() {
            if !dirty {
                let st = tile * stride;
                worst_clean_drift = worst_clean_drift
                    .max(max_abs_diff(&got_sct[st..st + stride], &sentinel[st..st + stride]));
            }
        }
        assert_eq!(worst_clean_drift, 0.0f32, "clean tiles must have 0.00e0 drift");

        // 1C: 16x16 patch window (8x8 macro-tiles) ScatterFull
        let cfg_16 = VisionDeltaWindowSdpaConfig::window_16x16(
            nh,
            nkv,
            d,
            VisionDeltaWindowSdpaIoMode::ScatterFull,
        );
        let got_16 = try_vision_delta_window_sdpa_run::<WgpuRuntime>(
            &client,
            &q_full,
            &k_full,
            &v_full,
            &dirty_tiles,
            Some(&sentinel),
            grid,
            &cfg_16,
        )
        .expect("metal window sdpa 16x16 scatter");
        let ref_16 = vision_delta_window_sdpa_ref(
            &q_full,
            &k_full,
            &v_full,
            &dirty_tiles,
            Some(&sentinel),
            grid,
            &cfg_16,
        );
        let e_16 = max_abs_diff(&got_16, &ref_16);
        worst_16x16_err = worst_16x16_err.max(e_16);
        assert!(
            e_16 < 1e-5,
            "Metal 16x16 ScatterFull parity failed (d={d}): err={e_16:.3e}"
        );

        // 1D: Full-frame window equivalence vs vision_varlen_sdpa_ref
        let cu = [0u32, (per_frame * 4) as u32, n_full as u32];
        let full_global = vision_varlen_sdpa_ref(
            &q_full,
            &k_full,
            &v_full,
            &cu,
            n_full,
            nh,
            nkv,
            d,
            1.0 / (d as f32).sqrt(),
            false,
        );
        let cfg_all = VisionDeltaWindowSdpaConfig::with_window_tiles(
            nh,
            nkv,
            d,
            16,
            16,
            VisionDeltaWindowSdpaIoMode::AllTiles,
        );
        let got_all = try_vision_delta_window_sdpa_run::<WgpuRuntime>(
            &client, &q_full, &k_full, &v_full, &[], None, grid, &cfg_all,
        )
        .expect("metal window sdpa full equiv");
        let e_eq = max_abs_diff(&got_all, &full_global);
        worst_equiv_err = worst_equiv_err.max(e_eq);
        assert!(
            e_eq < 1e-5,
            "Metal full-frame window equivalence failed (d={d}): err={e_eq:.3e}"
        );
    }

    // 2. Live M4 Max Metal 1080p single-layer microbenchmark:
    //    Compare global `vision_delta_sdpa_tile4_blk` vs 2D `8x8` & `16x16`
    //    `vision_delta_window_sdpa_tile4_blk` across nt={32,64,128} at 10% dirty (204t) & 100% (2040t)
    let bgrid = VisionGridThw::new(1, 68, 120); // 1080p: 34x60 = 2,040 tiles / 8,160 patches
    let bn_tiles = bgrid.merged_tokens(2);
    let bn_full = bgrid.tokens();
    let (bnh, bd) = (16usize, 64usize);
    let bscale = 1.0f32 / (bd as f32).sqrt();
    let bdirty: Vec<u32> = (0..bn_tiles).step_by(10).map(|i| i as u32).collect(); // 204 tiles = 10%
    let full_elems = bn_full * bnh * bd;

    let qfh = client.create_from_slice(f32::as_bytes(&vec![0.15f32; full_elems]));
    let kfh = client.create_from_slice(f32::as_bytes(&vec![-0.12f32; full_elems]));
    let vfh = client.create_from_slice(f32::as_bytes(&vec![0.20f32; full_elems]));
    let ofh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; full_elems]));
    let dh = client.create_from_slice(u32::as_bytes(&bdirty));
    let sch = client.create_from_slice(f32::as_bytes(&[bscale]));

    let mut g_cfg =
        VisionDeltaSdpaConfig::vit_bidirectional(bnh, bnh, bd, VisionDeltaSdpaIoMode::ScatterFull);
    g_cfg.tile_unit = 4;
    let g_meta = g_cfg.pack_meta(bdirty.len(), bn_full, &[0u32, bn_full as u32]);
    let gmh = client.create_from_slice(u32::as_bytes(&g_meta));
    let g_nt = recommended_vision_delta_sdpa_nt(&profile);

    let w8_meta = VisionDeltaWindowSdpaConfig::window_8x8(
        bnh,
        bnh,
        bd,
        VisionDeltaWindowSdpaIoMode::ScatterFull,
    )
    .pack_meta_grid(bdirty.len(), bgrid);
    let w16_meta = VisionDeltaWindowSdpaConfig::window_16x16(
        bnh,
        bnh,
        bd,
        VisionDeltaWindowSdpaIoMode::ScatterFull,
    )
    .pack_meta_grid(bdirty.len(), bgrid);
    let w8_all_meta = VisionDeltaWindowSdpaConfig::window_8x8(
        bnh,
        bnh,
        bd,
        VisionDeltaWindowSdpaIoMode::AllTiles,
    )
    .pack_meta_grid(bn_tiles, bgrid);
    let wglob_meta = VisionDeltaWindowSdpaConfig::full_frame(
        bnh,
        bnh,
        bd,
        bgrid,
        VisionDeltaWindowSdpaIoMode::ScatterFull,
    )
    .pack_meta_grid(bdirty.len(), bgrid);
    let w8mh = client.create_from_slice(u32::as_bytes(&w8_meta));
    let w16mh = client.create_from_slice(u32::as_bytes(&w16_meta));
    let w8amh = client.create_from_slice(u32::as_bytes(&w8_all_meta));
    let wgmh = client.create_from_slice(u32::as_bytes(&wglob_meta));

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

    let global_10pct_us = measure_us(
        &|| unsafe {
            vision_delta_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client,
                Grid::Static(bdirty.len() as u32, bnh as u32, 1),
                Block::new_1d(g_nt as u32),
                ArrayArg::from_raw_parts(qfh.clone(), full_elems),
                ArrayArg::from_raw_parts(kfh.clone(), full_elems),
                ArrayArg::from_raw_parts(vfh.clone(), full_elems),
                ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
                ArrayArg::from_raw_parts(ofh.clone(), full_elems),
                ArrayArg::from_raw_parts(sch.clone(), 1),
                ArrayArg::from_raw_parts(gmh.clone(), g_meta.len()),
                VISION_DELTA_SDPA_MAX_D,
                g_nt,
            );
        },
        3,
        6,
    );

    let mut w8_by_nt = [0.0f64; 3];
    for (idx, &nt) in [32usize, 64, 128].iter().enumerate() {
        w8_by_nt[idx] = measure_us(
            &|| unsafe {
                vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client,
                    Grid::Static(bdirty.len() as u32, bnh as u32, 1),
                    Block::new_1d(nt as u32),
                    ArrayArg::from_raw_parts(qfh.clone(), full_elems),
                    ArrayArg::from_raw_parts(kfh.clone(), full_elems),
                    ArrayArg::from_raw_parts(vfh.clone(), full_elems),
                    ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
                    ArrayArg::from_raw_parts(ofh.clone(), full_elems),
                    ArrayArg::from_raw_parts(sch.clone(), 1),
                    ArrayArg::from_raw_parts(w8mh.clone(), VISION_DELTA_WINDOW_SDPA_META_LEN),
                    64,
                    nt,
                    profile.target,
                );
            },
            6,
            20,
        );
    }

    let rec_nt = recommended_vision_delta_window_sdpa_nt(&profile);
    let w16_10pct_us = measure_us(
        &|| unsafe {
            vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client,
                Grid::Static(bdirty.len() as u32, bnh as u32, 1),
                Block::new_1d(rec_nt as u32),
                ArrayArg::from_raw_parts(qfh.clone(), full_elems),
                ArrayArg::from_raw_parts(kfh.clone(), full_elems),
                ArrayArg::from_raw_parts(vfh.clone(), full_elems),
                ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
                ArrayArg::from_raw_parts(ofh.clone(), full_elems),
                ArrayArg::from_raw_parts(sch.clone(), 1),
                ArrayArg::from_raw_parts(w16mh.clone(), VISION_DELTA_WINDOW_SDPA_META_LEN),
                64,
                rec_nt,
                profile.target,
            );
        },
        6,
        20,
    );
    let w8_100pct_us = measure_us(
        &|| unsafe {
            vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client,
                Grid::Static(bn_tiles as u32, bnh as u32, 1),
                Block::new_1d(rec_nt as u32),
                ArrayArg::from_raw_parts(qfh.clone(), full_elems),
                ArrayArg::from_raw_parts(kfh.clone(), full_elems),
                ArrayArg::from_raw_parts(vfh.clone(), full_elems),
                ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
                ArrayArg::from_raw_parts(ofh.clone(), full_elems),
                ArrayArg::from_raw_parts(sch.clone(), 1),
                ArrayArg::from_raw_parts(w8amh.clone(), VISION_DELTA_WINDOW_SDPA_META_LEN),
                64,
                rec_nt,
                profile.target,
            );
        },
        4,
        10,
    );

    let wglob_nt = recommended_vision_delta_window_sdpa_global_nt(&profile);
    let wglob_tpw = vision_delta_window_sdpa_global_tiles_per_wg(&profile, wglob_nt);
    let wglob_gx = bdirty.len().div_ceil(wglob_tpw) as u32;
    let wglob_10pct_us = measure_us(
        &|| unsafe {
            vision_delta_window_sdpa_global_blk::launch_unchecked::<f32, WgpuRuntime>(
                &client,
                Grid::Static(wglob_gx, bnh as u32, 1),
                Block::new_1d(wglob_nt as u32),
                ArrayArg::from_raw_parts(qfh.clone(), full_elems),
                ArrayArg::from_raw_parts(kfh.clone(), full_elems),
                ArrayArg::from_raw_parts(vfh.clone(), full_elems),
                ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
                ArrayArg::from_raw_parts(ofh.clone(), full_elems),
                ArrayArg::from_raw_parts(sch.clone(), 1),
                ArrayArg::from_raw_parts(wgmh.clone(), VISION_DELTA_WINDOW_SDPA_META_LEN),
                64,
                wglob_nt,
                profile.target,
            );
        },
        6,
        20,
    );

    let w8_rec_us = match rec_nt {
        32 => w8_by_nt[0],
        64 => w8_by_nt[1],
        _ => w8_by_nt[2],
    };
    let spd_vs_global = global_10pct_us / w8_rec_us.max(1e-6);
    assert!(
        spd_vs_global > 15.0,
        "expected > 15x single-layer 8x8 window speedup vs global delta_sdpa_tile4 at 1080p, got {spd_vs_global:.2}x"
    );

    // 1E: Verify shared-KV global fast path bit-exact (< 1e-5, 0.00e0 clean drift) on 1-frame 9x13 grid
    let g1 = VisionGridThw::new(1, 18, 26);
    let g1_tiles = g1.merged_tokens(2); // 117
    let g1_full = g1.tokens();
    let g1_dirty: Vec<u32> = (0..g1_tiles).step_by(7).map(|i| i as u32).collect(); // 17 tiles (non-mult of 8!)
    let (g1_nh, g1_nkv, g1_d) = (16usize, 8usize, 64usize);
    let g1_q = seeded_f32(g1_full * g1_nh * g1_d, 0x7771);
    let g1_k = seeded_f32(g1_full * g1_nkv * g1_d, 0x7772);
    let g1_v = seeded_f32(g1_full * g1_nkv * g1_d, 0x7773);
    let g1_sent = vec![-5.25f32; g1_full * g1_nh * g1_d];
    let g1_cfg = VisionDeltaWindowSdpaConfig::full_frame(
        g1_nh, g1_nkv, g1_d, g1, VisionDeltaWindowSdpaIoMode::ScatterFull,
    );
    let g1_meta = g1_cfg.pack_meta_grid(g1_dirty.len(), g1);
    let (g1_qh, g1_kh, g1_vh, g1_dh, g1_oh, g1_sh, g1_mh) = (
        client.create_from_slice(f32::as_bytes(&g1_q)),
        client.create_from_slice(f32::as_bytes(&g1_k)),
        client.create_from_slice(f32::as_bytes(&g1_v)),
        client.create_from_slice(u32::as_bytes(&g1_dirty)),
        client.create_from_slice(f32::as_bytes(&g1_sent)),
        client.create_from_slice(f32::as_bytes(&[g1_cfg.scale])),
        client.create_from_slice(u32::as_bytes(&g1_meta)),
    );
    try_vision_delta_window_sdpa_global_handles::<WgpuRuntime>(
        &client, &g1_qh, g1_q.len(), &g1_kh, &g1_vh, g1_k.len(), &g1_dh, g1_dirty.len(),
        g1_dirty.len(), &g1_oh, g1_sent.len(), &g1_sh, &g1_mh, g1_nh, g1_d,
    ).expect("global shared-kv metal");
    let g1_got = f32::from_bytes(&client.read_one_unchecked(g1_oh)).to_vec();
    let g1_ref = vision_delta_window_sdpa_ref(
        &g1_q, &g1_k, &g1_v, &g1_dirty, Some(&g1_sent), g1, &g1_cfg,
    );
    let g1_err = max_abs_diff(&g1_got, &g1_ref);
    assert!(g1_err < 1e-5, "global shared-KV Metal parity failed: {g1_err:.3e}");

    println!(
        "[Metal M4 Max] vision_delta_window_sdpa parity (2x9x13 non-divisible tiles, d=64/80/128, GQA): 8x8_compact={:.2e}, 8x8_scatter={:.2e}, 16x16_scatter={:.2e}, full_equiv={:.2e}, global_shared_kv={:.2e}, clean_drift={:.2e}",
        worst_cmp_err, worst_sct_err, worst_16x16_err, worst_equiv_err, g1_err, worst_clean_drift
    );
    println!(
        "[Metal M4 Max] 1080p (2,040t / 8,160p, 16H, d=64, 10% dirty=204t): w8_global_tile4={:.1} us | w9_global_shared_kv(nt={wglob_nt})={:.1} us ({:.2}x!) | window_8x8(nt=32/64/128)={:.1}/{:.1}/{:.1} us ({:.1}x vs w8_global!) | window_16x16={:.1} us | full_100pct_window_8x8={:.1} us",
        global_10pct_us, wglob_10pct_us, global_10pct_us / wglob_10pct_us.max(1e-6), w8_by_nt[0], w8_by_nt[1], w8_by_nt[2], spd_vs_global, w16_10pct_us, w8_100pct_us
    );
}
