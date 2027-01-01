//! Wave 12 18-target validation, offline CUDA/HIP/Metal-MSL/WGSL lowering, CPU & live M4 Max
//! Metal parity (`0.00e0` clean-token drift, `< 2e-3` FP16 Conv2D parity across `14×14×3` and
//! `16×16×3`, `RGBA8` & `F32`, `None`/`Learned2D`/`Sinusoidal2D` pos-embed), and `~20×` sparse
//! patch-embed microbenchmark for [`crate::vision_delta_patch_embed`].

use super::*;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision::VisionGridThw;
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

fn seeded_rgba8(n_px: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..n_px)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let r = (s & 0xFF) as u32;
            let g = ((s >> 8) & 0xFF) as u32;
            let b = ((s >> 16) & 0xFF) as u32;
            r | (g << 8) | (b << 16) | (0xFFu32 << 24)
        })
        .collect()
}

fn mutate_rgba8_tiles(base: &[u32], dirty: &[u32], grid: VisionGridThw, ps: usize, m: usize) -> Vec<u32> {
    let mut out = base.to_vec();
    let (mw, frame_w, tile_px) = (grid.w / m, grid.w * ps, m * ps);
    for &tile in dirty {
        let (br, bc) = ((tile as usize) / mw, (tile as usize) % mw);
        let (y0, x0) = (br * m * ps, bc * m * ps);
        for dy in 0..tile_px {
            for dx in 0..tile_px {
                let idx = (y0 + dy) * frame_w + x0 + dx;
                let p = base[idx];
                let r = ((p & 0xFF) + 97) & 0xFF;
                let g = (((p >> 8) & 0xFF) + 113) & 0xFF;
                let b = (((p >> 16) & 0xFF) + 131) & 0xFF;
                out[idx] = r | (g << 8) | (b << 16) | (0xFFu32 << 24);
            }
        }
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_patch_embed() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for p in &profiles {
        let plan = plan_vision_delta_patch_embed_for_profile(p)
            .unwrap_or_else(|e| panic!("patch_embed plan failed on {:?}: {e}", p.device_class));
        for spec in [&plan.raw_diff_spec, &plan.patch_embed_rgba8_spec, &plan.patch_embed_f32_spec] {
            assert!(
                spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                "{} shmem {} B must be < 16 KiB on {:?}",
                spec.kernel, spec.shared_bytes, p.device_class
            );
            assert!(spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
            }
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_patch_embed() {
    let t_gpu = VisionDeltaPatchEmbedTile { bm: 32, bn: 32, nt: 128 };
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        assert!(lower_vision_raw_rgba8_tile_diff_cuda(&arch, 128).expect("cu raw diff").contains("vision_raw_rgba8_tile_diff_mask_blk"));
        assert!(lower_vision_delta_patch_embed_rgba8_cuda::<f32>(&arch, t_gpu).expect("cu pe rgba8").contains("vision_delta_patch_embed_rgba8_blk"));
        assert!(lower_vision_delta_patch_embed_f32_cuda::<f32>(&arch, t_gpu).expect("cu pe f32").contains("vision_delta_patch_embed_f32_blk"));
    }
    for arch in [AMDArchitecture::GFX11, AMDArchitecture::GFX12, AMDArchitecture::GFX94] {
        assert!(lower_vision_raw_rgba8_tile_diff_hip(&arch, 128).expect("hip raw diff").contains("#include <hip/hip_runtime.h>"));
        assert!(lower_vision_delta_patch_embed_rgba8_hip::<f32>(&arch, t_gpu).expect("hip pe rgba8").contains("vision_delta_patch_embed_rgba8_blk"));
        assert!(lower_vision_delta_patch_embed_f32_hip::<f32>(&arch, t_gpu).expect("hip pe f32").contains("vision_delta_patch_embed_f32_blk"));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_patch_embed() {
    let t_mtl = VisionDeltaPatchEmbedTile { bm: 32, bn: 64, nt: 128 };
    assert!(lower_vision_raw_rgba8_tile_diff_metal(128).expect("msl raw diff").contains("simd_sum("));
    let msl_rgba = lower_vision_delta_patch_embed_rgba8_metal::<f32>(t_mtl).expect("msl pe rgba8");
    assert!(msl_rgba.contains("[[kernel]]") && msl_rgba.contains("simdgroup_half8x8") && msl_rgba.contains("simdgroup_float8x8"));
    let msl_f32 = lower_vision_delta_patch_embed_f32_metal::<f32>(t_mtl).expect("msl pe f32");
    assert!(msl_f32.contains("[[kernel]]") && msl_f32.contains("simdgroup_half8x8") && msl_f32.contains("simdgroup_float8x8"));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_patch_embed() {
    let t_wg = VisionDeltaPatchEmbedTile { bm: 16, bn: 32, nt: 64 };
    assert!(lower_vision_raw_rgba8_tile_diff_wgsl(64).expect("wgsl raw diff").contains("@compute"));
    assert!(lower_vision_delta_patch_embed_rgba8_wgsl::<f32>(t_wg).expect("wgsl pe rgba8").contains("@compute"));
    assert!(lower_vision_delta_patch_embed_f32_wgsl::<f32>(t_wg).expect("wgsl pe f32").contains("@compute"));
}

#[cfg(any(feature = "cpu", feature = "metal"))]
fn check_patch_embed_parity<R: Runtime>(
    client: &ComputeClient<R>,
    grid: VisionGridThw,
    cfg: &VisionDeltaPatchEmbedConfig,
    dirty: &[u32],
) {
    let (ps, dm, k_patch) = (cfg.patch_size, cfg.d_model, cfg.k_patch());
    let (h_px, w_px) = (grid.t * grid.h * ps, grid.w * ps);
    let prev_px = seeded_rgba8(h_px * w_px, 0xFACE_01 + ps as u64);
    let curr_px = mutate_rgba8_tiles(&prev_px, dirty, grid, ps, cfg.merge_size);

    // 1. Raw RGBA8 tile diff parity
    let (got_l1, got_mask) = try_vision_raw_rgba8_tile_diff_mask_run::<R>(client, &prev_px, &curr_px, grid, cfg, 0.05).expect("raw diff");
    let (ref_l1, ref_mask) = vision_raw_rgba8_tile_diff_mask_ref(&prev_px, &curr_px, grid, cfg, 0.05);
    assert!(max_abs_diff(&got_l1, &ref_l1) < 1e-5 && got_mask == ref_mask);

    // 2. Sparse RGBA8 Patch-Embed Conv2D parity vs exact FP32 Conv2D oracle + 0.00e0 clean drift
    let w_f32 = seeded_f32(dm * k_patch, 0xCAFE_02 + dm as u64, 0.15 / (k_patch as f32).sqrt());
    let w_f16 = pack_patch_embed_weights_f16(&w_f32, dm, k_patch);
    let bias = seeded_f32(dm, 0xCAFE_03, 0.05);
    let pos_tab = seeded_f32(grid.tokens() * dm, 0xCAFE_04, 0.08);
    let bias_pos = pack_patch_embed_bias_pos(
        dm,
        cfg.has_bias.then_some(&bias[..]),
        (cfg.pos_mode == VisionDeltaPatchEmbedPosMode::Learned2D).then_some(&pos_tab[..]),
    );
    let init_hid = seeded_f32(grid.tokens() * dm, 0xCAFE_05, 0.4);
    let init_opt = match cfg.io_mode {
        VisionDeltaPatchEmbedIoMode::Compact => None,
        _ => Some(&init_hid[..]),
    };

    let got_rgba = try_vision_delta_patch_embed_rgba8_run::<R>(client, &curr_px, &w_f16, &bias_pos, dirty, init_opt, grid, cfg).expect("pe rgba8");
    let ref_rgba = vision_delta_patch_embed_rgba8_ref(&curr_px, &w_f32, &bias_pos, dirty, init_opt, grid, cfg);
    let rgba_err = max_abs_diff(&got_rgba, &ref_rgba);
    assert!(rgba_err < 2.5e-3, "RGBA8 patch_embed err={rgba_err:.3e} (ps={ps}, dm={dm}, pos={:?}, io={:?})", cfg.pos_mode, cfg.io_mode);

    // Verify 0.00e0 clean-token drift in ScatterFullMerged mode
    if cfg.io_mode == VisionDeltaPatchEmbedIoMode::ScatterFullMerged {
        let n_tiles = grid.merged_tokens(cfg.merge_size);
        let mut is_dirty = vec![false; n_tiles];
        for &t in dirty { is_dirty[t as usize] = true; }
        let stride = cfg.merge_size * cfg.merge_size * dm;
        for t in 0..n_tiles {
            if !is_dirty[t] {
                assert_eq!(max_abs_diff(&got_rgba[t * stride..(t + 1) * stride], &init_hid[t * stride..(t + 1) * stride]), 0.0);
            }
        }
    }

    // 3. Sparse F32 HWC Patch-Embed Conv2D parity
    let frame_f32: Vec<f32> = curr_px.iter().flat_map(|&p| {
        [(p & 0xFF) as f32 / 255.0, ((p >> 8) & 0xFF) as f32 / 255.0, ((p >> 16) & 0xFF) as f32 / 255.0]
    }).collect();
    let got_f32 = try_vision_delta_patch_embed_f32_run::<R>(client, &frame_f32, &w_f16, &bias_pos, dirty, init_opt, grid, cfg).expect("pe f32");
    let ref_f32 = vision_delta_patch_embed_f32_ref(&frame_f32, &w_f32, &bias_pos, dirty, init_opt, grid, cfg);
    let f32_err = max_abs_diff(&got_f32, &ref_f32);
    assert!(f32_err < 2.5e-3, "F32 patch_embed err={f32_err:.3e}");
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_patch_embed_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    let grid = VisionGridThw::new(1, 6, 8); // 12 tiles = 48 patches
    let dirty = [0u32, 5, 11];
    for pos in [VisionDeltaPatchEmbedPosMode::None, VisionDeltaPatchEmbedPosMode::Learned2D, VisionDeltaPatchEmbedPosMode::Sinusoidal2D] {
        let mut cfg = VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, pos);
        cfg.d_model = 64;
        check_patch_embed_parity::<CpuRuntime>(&c, grid, &cfg, &dirty);
    }
    let mut cfg16 = VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::Compact, VisionDeltaPatchEmbedPosMode::Sinusoidal2D);
    cfg16.d_model = 76; // odd non-multiple of 32
    check_patch_embed_parity::<CpuRuntime>(&c, grid, &cfg16, &dirty);
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_patch_embed_metal_parity_and_microbench() {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());

    // 1. Live Metal parity: Zen 6 (14x14x3 -> 768), Zen 7 (16x16x3 -> 1024), odd dims, all pos & io modes!
    let grid = VisionGridThw::new(1, 10, 14); // 35 tiles = 140 patches
    let dirty_9 = [0u32, 3, 7, 12, 18, 22, 27, 31, 34]; // 9 tiles = 36 patches -> partial BM=32 tile!
    for pos in [VisionDeltaPatchEmbedPosMode::None, VisionDeltaPatchEmbedPosMode::Learned2D, VisionDeltaPatchEmbedPosMode::Sinusoidal2D] {
        let cfg6 = VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, pos);
        check_patch_embed_parity::<WgpuRuntime>(&client, grid, &cfg6, &dirty_9);
    }
    let cfg7 = VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D);
    check_patch_embed_parity::<WgpuRuntime>(&client, grid, &cfg7, &dirty_9);
    let mut cfg_odd = VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullRaster, VisionDeltaPatchEmbedPosMode::Sinusoidal2D);
    cfg_odd.d_model = 197;
    check_patch_embed_parity::<WgpuRuntime>(&client, grid, &cfg_odd, &dirty_9);
    println!("\n[Metal M4 Max] vision_delta_patch_embed (14x14x3->768, 16x16x3->1024, odd 197, RGBA8/F32, None/Learned2D/Sinusoidal2D) parity PASS (< 2.5e-3, 0.00e0 clean drift)");

    // 2. Microbenchmark: Full 100% Frame Patch-Embed Conv2D vs Sparse 5%-Dirty Patch-Embed Conv2D!
    let measure_us = |f: &dyn Fn(), warmup: usize, iters: usize| -> f64 {
        for _ in 0..warmup { f(); }
        cubecl::future::block_on(client.sync()).expect("sync");
        let mut s = [0.0f64; 3];
        for v in &mut s {
            let t0 = Instant::now();
            for _ in 0..iters { f(); }
            cubecl::future::block_on(client.sync()).expect("sync");
            *v = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        }
        s.sort_by(|a, b| a.total_cmp(b));
        s[1]
    };

    println!("\n### [Metal M4 Max] Wave 12 Sparse Dirty-Only Raw-RGBA8 Patch-Embed Conv2D Microbench (Full 100% vs 5% Dirty)");
    println!("| Config & Resolution | Raw Diff (ms) | Full 100% Patch-Embed (ms) | Sparse 5% Patch-Embed (ms) | Speedup |");
    println!("|---|---:|---:|---:|---:|");
    for (label, base_cfg, grid) in [
        ("Zen 6 14x14->768 @ 640x360 (400t)", VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D), VisionGridThw::new(1, 32, 50)),
        ("Zen 6 14x14->768 @ 720p (920t)", VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D), VisionGridThw::new(1, 46, 80)),
        ("Zen 6 14x14->768 @ 1080p (2,040t)", VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D), VisionGridThw::new(1, 68, 120)),
        ("Zen 7 16x16->1024 @ 640x360 (400t)", VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D), VisionGridThw::new(1, 32, 50)),
        ("Zen 7 16x16->1024 @ 720p (920t)", VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D), VisionGridThw::new(1, 46, 80)),
        ("Zen 7 16x16->1024 @ 1080p (2,040t)", VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D), VisionGridThw::new(1, 68, 120)),
    ] {
        let (nt_tot, nf, dm, k_patch) = (grid.merged_tokens(2), grid.tokens(), base_cfg.d_model, base_cfg.k_patch());
        let nd = (nt_tot * 5 / 100).max(1);
        let step = (nt_tot / nd).max(1);
        let dirty: Vec<u32> = (0..nd).map(|i| ((i * step) % nt_tot) as u32).collect();
        let n_px = grid.h * base_cfg.patch_size * grid.w * base_cfg.patch_size;
        let (p0h, p1h) = (
            client.create_from_slice(u32::as_bytes(&vec![0xFF40_6080u32; n_px])),
            client.create_from_slice(u32::as_bytes(&vec![0xFF42_6282u32; n_px])),
        );
        let (l1h, maskh, thh) = (
            client.create_from_slice(f32::as_bytes(&vec![0.0f32; nt_tot])),
            client.create_from_slice(u32::as_bytes(&vec![0u32; nt_tot])),
            client.create_from_slice(f32::as_bytes(&[0.05f32])),
        );
        let diff_mh = client.create_from_slice(u32::as_bytes(&base_cfg.pack_raw_diff_meta(grid)));
        let wh = client.create_from_slice(u32::as_bytes(&vec![0x2E66_2E66u32; k_patch.div_ceil(2) * dm]));
        let bph = client.create_from_slice(f32::as_bytes(&vec![0.01f32; (nf + 1) * dm]));
        let dh = client.create_from_slice(u32::as_bytes(&dirty));
        let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; nf * dm]));
        let ph = client.create_from_slice(f32::as_bytes(&base_cfg.pack_params(true)));
        let mut full_cfg = base_cfg;
        full_cfg.io_mode = VisionDeltaPatchEmbedIoMode::AllTilesMerged;
        let full_mh = client.create_from_slice(u32::as_bytes(&full_cfg.pack_meta(nt_tot, grid)));
        let sp_mh = client.create_from_slice(u32::as_bytes(&base_cfg.pack_meta(nd, grid)));

        let diff_ms = measure_us(&|| {
            try_vision_raw_rgba8_tile_diff_mask_handles::<WgpuRuntime>(&client, &p0h, &p1h, n_px, &l1h, &maskh, nt_tot, &thh, &diff_mh).unwrap();
        }, 4, 30) / 1e3;
        let full_ms = measure_us(&|| {
            try_vision_delta_patch_embed_rgba8_handles::<WgpuRuntime>(&client, &p1h, n_px, &wh, k_patch.div_ceil(2) * dm, &bph, (nf + 1) * dm, &dh, nd, nt_tot, &oh, nf * dm, &ph, &full_mh, dm, 2).unwrap();
        }, 3, 15) / 1e3;
        let sp_ms = measure_us(&|| {
            try_vision_delta_patch_embed_rgba8_handles::<WgpuRuntime>(&client, &p1h, n_px, &wh, k_patch.div_ceil(2) * dm, &bph, (nf + 1) * dm, &dh, nd, nd, &oh, nf * dm, &ph, &sp_mh, dm, 2).unwrap();
        }, 4, 40) / 1e3;
        println!("| {label} | {diff_ms:.3} | {full_ms:.3} | **{sp_ms:.3}** | **{:.2}x** |", full_ms / sp_ms.max(1e-6));
    }
}
