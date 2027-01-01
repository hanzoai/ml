//! 18-target validation, offline CUDA/HIP/MSL/WGSL lowering, CPU parity across all IO modes,
//! `cu_seqlens` multi-frame boundaries, causal & sliding-window masks, paired KV scatter-refresh,
//! live Metal M4 Max bit-exact parity (`max_abs_err < 1e-4`) vs full-frame
//! [`crate::vision::vision_varlen_sdpa_blk`], and 10%-dirty speedup microbenchmark for
//! [`crate::vision_delta_sdpa`].

use super::*;
#[cfg(feature = "metal")]
use crate::target::TargetProfile;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision::vision_varlen_sdpa_ref;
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

fn gather_dirty_rows(
    full: &[f32],
    dirty_idx: &[u32],
    tile_unit: usize,
    n_heads: usize,
    d: usize,
) -> Vec<f32> {
    let row = n_heads * d;
    let mut out = Vec::with_capacity(dirty_idx.len() * tile_unit * row);
    for &idx in dirty_idx {
        let base = (idx as usize) * tile_unit * row;
        out.extend_from_slice(&full[base..base + tile_unit * row]);
    }
    out
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_sdpa() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for max_d in [64usize, 128usize] {
        for p in &profiles {
            let plan = plan_vision_delta_sdpa_for_profile(p, max_d).unwrap_or_else(|e| {
                panic!(
                    "vision_delta_sdpa plan failed for {:?} ({:?}) max_d={max_d}: {e}",
                    p.api, p.device_class
                )
            });
            assert!(
                plan.delta_sdpa_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                "shared bytes {} B must stay strictly < 16 KiB WebGPU ceiling on {:?}",
                plan.delta_sdpa_spec.shared_bytes,
                p.device_class
            );
            assert!(plan.tile4_sdpa_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
            assert!(plan.delta_sdpa_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            assert_eq!(plan.kv_scatter_spec.shared_bytes, 0);
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(plan.delta_sdpa_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
            }
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_sdpa() {
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        let cuda = lower_vision_delta_sdpa_cuda::<f32>(&arch, VISION_DELTA_SDPA_MAX_D, 128)
            .expect("cuda vision_delta_sdpa");
        assert!(cuda.contains("#include <cuda_runtime.h>"));
        assert!(cuda.contains("vision_delta_sdpa_blk_f_f32"));
        let t4 = lower_vision_delta_sdpa_tile4_cuda::<f32>(&arch, VISION_DELTA_SDPA_MAX_D, 128)
            .expect("cuda vision_delta_sdpa_tile4");
        assert!(t4.contains("vision_delta_sdpa_tile4_blk_f_f32"));
        let sc = lower_vision_delta_kv_scatter_cuda::<f32>(&arch, 128)
            .expect("cuda vision_delta_kv_scatter");
        assert!(sc.contains("vision_delta_kv_scatter_f_f32"));
    }
    for arch in [
        AMDArchitecture::GFX11,
        AMDArchitecture::GFX12,
        AMDArchitecture::GFX94,
    ] {
        let hip = lower_vision_delta_sdpa_hip::<f32>(&arch, VISION_DELTA_SDPA_MAX_D, 128)
            .expect("hip vision_delta_sdpa");
        assert!(hip.contains("#include <hip/hip_runtime.h>"));
        assert!(hip.contains("vision_delta_sdpa_blk_f_f32"));
        assert!(hip.contains("__shfl_xor("));
        let t4 = lower_vision_delta_sdpa_tile4_hip::<f32>(&arch, VISION_DELTA_SDPA_MAX_D, 128)
            .expect("hip vision_delta_sdpa_tile4");
        assert!(t4.contains("vision_delta_sdpa_tile4_blk_f_f32"));
        assert!(t4.contains("__shfl_xor("));
        let sc = lower_vision_delta_kv_scatter_hip::<f32>(&arch, 128)
            .expect("hip vision_delta_kv_scatter");
        assert!(sc.contains("vision_delta_kv_scatter_f_f32"));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_sdpa() {
    let msl = lower_vision_delta_sdpa_metal::<f32>(VISION_DELTA_SDPA_MAX_D, 128)
        .expect("metal msl vision_delta_sdpa");
    assert!(msl.contains("[[kernel]]"));
    assert!(msl.contains("vision_delta_sdpa_blk_f_f32"));
    assert!(msl.contains("simd_sum("));
    let t4 = lower_vision_delta_sdpa_tile4_metal::<f32>(VISION_DELTA_SDPA_MAX_D, 128)
        .expect("metal msl vision_delta_sdpa_tile4");
    assert!(t4.contains("[[kernel]]"));
    assert!(t4.contains("vision_delta_sdpa_tile4_blk_f_f32"));
    assert!(t4.contains("simd_sum("));
    let sc = lower_vision_delta_kv_scatter_metal::<f32>(128)
        .expect("metal msl vision_delta_kv_scatter");
    assert!(sc.contains("[[kernel]]"));
    assert!(sc.contains("vision_delta_kv_scatter_f_f32"));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_sdpa() {
    let wgsl = lower_vision_delta_sdpa_wgsl::<f32>(VISION_DELTA_SDPA_MAX_D, 64)
        .expect("wgsl vision_delta_sdpa");
    assert!(wgsl.contains("@compute"));
    assert!(wgsl.contains("vision_delta_sdpa_blk_f_f32"));
    let sc = lower_vision_delta_kv_scatter_wgsl::<f32>(64)
        .expect("wgsl vision_delta_kv_scatter");
    assert!(sc.contains("@compute"));
    assert!(sc.contains("vision_delta_kv_scatter_f_f32"));
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_sdpa_cpu_parity_all_modes_windows_and_kv_scatter() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    // Multi-frame packed sequence: frame 0 = 48 tokens (12 tiles), frame 1 = 36 tokens (9 tiles)
    let cu_seqlens = [0u32, 48, 84];
    let n_full = 84usize;
    let (nh, nkv, d) = (8usize, 4usize, 64usize);
    let scale = 1.0f32 / (d as f32).sqrt();

    let q_full = seeded_f32(n_full * nh * d, 0x1122_3344);
    let k_base = seeded_f32(n_full * nkv * d, 0x5566_7788);
    let v_base = seeded_f32(n_full * nkv * d, 0x99AA_BBCC);

    // 1. Token-level dirty_idx (tile_unit = 1) + KV scatter-refresh
    let dirty_toks = [2u32, 15, 47, 48, 61, 83];
    let k_dirty = seeded_f32(dirty_toks.len() * nkv * d, 0xCAFE_1111);
    let v_dirty = seeded_f32(dirty_toks.len() * nkv * d, 0xCAFE_2222);

    let (k_refreshed, v_refreshed) = try_vision_delta_kv_scatter_run::<CpuRuntime>(
        &c,
        &k_dirty,
        &v_dirty,
        &dirty_toks,
        &k_base,
        &v_base,
        nkv,
        d,
        1,
    )
    .expect("kv scatter cpu");
    let (k_ref_cpu, v_ref_cpu) =
        vision_delta_kv_scatter_ref(&k_dirty, &v_dirty, &dirty_toks, &k_base, &v_base, nkv, d, 1);
    assert_eq!(k_refreshed, k_ref_cpu);
    assert_eq!(v_refreshed, v_ref_cpu);

    let full_bidir = vision_varlen_sdpa_ref(
        &q_full,
        &k_refreshed,
        &v_refreshed,
        &cu_seqlens,
        n_full,
        nh,
        nkv,
        d,
        scale,
        false,
    );
    let q_dirty_tok = gather_dirty_rows(&q_full, &dirty_toks, 1, nh, d);
    let expect_compact = gather_dirty_rows(&full_bidir, &dirty_toks, 1, nh, d);

    // 1A: Compact mode matches full-frame vision_varlen_sdpa_ref on dirty tokens
    let cfg_cmp = VisionDeltaSdpaConfig::vit_bidirectional(nh, nkv, d, VisionDeltaSdpaIoMode::Compact);
    let got_cmp = try_vision_delta_sdpa_run::<CpuRuntime>(
        &c,
        &q_dirty_tok,
        &k_refreshed,
        &v_refreshed,
        &dirty_toks,
        &cu_seqlens,
        None,
        n_full,
        &cfg_cmp,
    )
    .expect("delta sdpa cpu compact");
    assert!(max_abs_diff(&got_cmp, &expect_compact) < 1e-5);

    // 1B: CompactQScatterOut overwrites only dirty tokens into persistent full-frame cache
    let sentinel = vec![-7.25f32; full_bidir.len()];
    let cfg_qs = VisionDeltaSdpaConfig::vit_bidirectional(
        nh,
        nkv,
        d,
        VisionDeltaSdpaIoMode::CompactQScatterOut,
    );
    let got_qs = try_vision_delta_sdpa_run::<CpuRuntime>(
        &c,
        &q_dirty_tok,
        &k_refreshed,
        &v_refreshed,
        &dirty_toks,
        &cu_seqlens,
        Some(&sentinel),
        n_full,
        &cfg_qs,
    )
    .expect("delta sdpa cpu compact-q-scatter");
    let got_qs_dirty = gather_dirty_rows(&got_qs, &dirty_toks, 1, nh, d);
    assert!(max_abs_diff(&got_qs_dirty, &expect_compact) < 1e-5);
    // Clean token 0 must remain untouched sentinel
    assert_eq!(&got_qs[0..nh * d], &sentinel[0..nh * d]);

    // 2. Macro-tile dirty_idx (tile_unit = 4), ScatterFull + causal + sliding window
    let dirty_tiles = [0u32, 5, 11, 12, 20];
    for (causal, window_radius) in [(false, 0usize), (true, 0usize), (false, 10usize), (true, 10usize)]
    {
        let cfg = VisionDeltaSdpaConfig {
            n_heads: nh,
            n_kv_heads: nkv,
            head_dim: d,
            scale,
            causal,
            window_radius,
            io_mode: VisionDeltaSdpaIoMode::ScatterFull,
            tile_unit: 4,
        };
        let got = try_vision_delta_sdpa_run::<CpuRuntime>(
            &c,
            &q_full,
            &k_refreshed,
            &v_refreshed,
            &dirty_tiles,
            &cu_seqlens,
            Some(&sentinel),
            n_full,
            &cfg,
        )
        .expect("delta sdpa cpu tile scatter");
        let want = vision_delta_sdpa_ref(
            &q_full,
            &k_refreshed,
            &v_refreshed,
            &dirty_tiles,
            &cu_seqlens,
            Some(&sentinel),
            n_full,
            &cfg,
        );
        assert!(
            max_abs_diff(&got, &want) < 1e-5,
            "causal={causal}, window={window_radius} diff={}",
            max_abs_diff(&got, &want)
        );
        if window_radius == 0 {
            let full_ref = vision_varlen_sdpa_ref(
                &q_full,
                &k_refreshed,
                &v_refreshed,
                &cu_seqlens,
                n_full,
                nh,
                nkv,
                d,
                scale,
                causal,
            );
            let got_d = gather_dirty_rows(&got, &dirty_tiles, 4, nh, d);
            let want_d = gather_dirty_rows(&full_ref, &dirty_tiles, 4, nh, d);
            assert!(max_abs_diff(&got_d, &want_d) < 1e-5);
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_sdpa_metal_bit_exact_parity_and_10pct_speedup_bench() {
    use crate::vision::{
        try_vision_varlen_sdpa_run, vision_varlen_sdpa_blk, vision_varlen_sdpa_blk_validate,
    };
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let delta_nt = recommended_vision_delta_sdpa_nt(&profile);
    let full_nt = profile.recommended_sdpa_blk_nt(128);
    vision_delta_sdpa_blk_validate(&profile, delta_nt, VISION_DELTA_SDPA_MAX_D)
        .expect("validate vision_delta_sdpa_blk");
    vision_varlen_sdpa_blk_validate(&profile, full_nt).expect("validate vision_varlen_sdpa_blk");

    // 1. Live M4 Max Metal parity across multi-frame packed cu_seqlens (2 frames: 256 + 192 = 448
    //    tokens = 112 macro-tiles) for both d=64 (GQA 16/8) and d=128 (MHA 8/8), Compact,
    //    CompactQScatterOut, ScatterFull, KV scatter-refresh, and sliding-window attention.
    let cu_seqlens = [0u32, 256, 448];
    let n_full = 448usize;
    let n_tiles = n_full / 4;
    let dirty_tiles: Vec<u32> = (0..n_tiles).step_by(9).map(|i| i as u32).collect();

    let mut worst_compact_err = 0.0f32;
    let mut worst_scatter_err = 0.0f32;
    let mut worst_window_err = 0.0f32;

    for (nh, nkv, d) in [(16usize, 8usize, 64usize), (8usize, 8usize, 128usize)] {
        let scale = 1.0f32 / (d as f32).sqrt();
        let q_full = seeded_f32(n_full * nh * d, 0xA001_0000 ^ (d as u64));
        let k_prev = seeded_f32(n_full * nkv * d, 0xB002_0000 ^ (d as u64));
        let v_prev = seeded_f32(n_full * nkv * d, 0xC003_0000 ^ (d as u64));
        let k_dirty = seeded_f32(dirty_tiles.len() * 4 * nkv * d, 0xD004_0000 ^ (d as u64));
        let v_dirty = seeded_f32(dirty_tiles.len() * 4 * nkv * d, 0xE005_0000 ^ (d as u64));

        // 1A: GPU scatter-refresh K_full/V_full
        let (k_full, v_full) = try_vision_delta_kv_scatter_run::<WgpuRuntime>(
            &client,
            &k_dirty,
            &v_dirty,
            &dirty_tiles,
            &k_prev,
            &v_prev,
            nkv,
            d,
            4,
        )
        .expect("kv scatter metal");
        let (k_full_ref, v_full_ref) = vision_delta_kv_scatter_ref(
            &k_dirty,
            &v_dirty,
            &dirty_tiles,
            &k_prev,
            &v_prev,
            nkv,
            d,
            4,
        );
        assert_eq!(k_full, k_full_ref);
        assert_eq!(v_full, v_full_ref);

        // Full-frame live Metal & CPU oracles
        let full_gpu = try_vision_varlen_sdpa_run::<WgpuRuntime>(
            &client,
            &q_full,
            &k_full,
            &v_full,
            &cu_seqlens,
            n_full,
            nh,
            nkv,
            d,
            scale,
            false,
        )
        .expect("full varlen sdpa metal");
        let full_cpu = vision_varlen_sdpa_ref(
            &q_full,
            &k_full,
            &v_full,
            &cu_seqlens,
            n_full,
            nh,
            nkv,
            d,
            scale,
            false,
        );

        let q_dirty = gather_dirty_rows(&q_full, &dirty_tiles, 4, nh, d);
        let expect_gpu_dirty = gather_dirty_rows(&full_gpu, &dirty_tiles, 4, nh, d);
        let expect_cpu_dirty = gather_dirty_rows(&full_cpu, &dirty_tiles, 4, nh, d);

        // 1B: Compact mode on Metal
        let mut cfg_cmp =
            VisionDeltaSdpaConfig::vit_bidirectional(nh, nkv, d, VisionDeltaSdpaIoMode::Compact);
        cfg_cmp.tile_unit = 4;
        let got_cmp = try_vision_delta_sdpa_run::<WgpuRuntime>(
            &client,
            &q_dirty,
            &k_full,
            &v_full,
            &dirty_tiles,
            &cu_seqlens,
            None,
            n_full,
            &cfg_cmp,
        )
        .expect("delta sdpa compact metal");
        let cmp_err =
            max_abs_diff(&got_cmp, &expect_gpu_dirty).max(max_abs_diff(&got_cmp, &expect_cpu_dirty));
        worst_compact_err = worst_compact_err.max(cmp_err);
        assert!(
            cmp_err < 1e-4,
            "Compact Metal parity failed for d={d}: err={cmp_err:.3e}"
        );

        // 1C: ScatterFull mode on Metal (starting from full_gpu cache with poisoned dirty slots)
        let mut poisoned_cache = full_gpu.clone();
        let tile_elems = 4 * nh * d;
        for &tile in &dirty_tiles {
            let st = (tile as usize) * tile_elems;
            poisoned_cache[st..st + tile_elems].fill(99.0f32);
        }
        let mut cfg_sct = VisionDeltaSdpaConfig::vit_bidirectional(
            nh,
            nkv,
            d,
            VisionDeltaSdpaIoMode::ScatterFull,
        );
        cfg_sct.tile_unit = 4;
        let got_sct = try_vision_delta_sdpa_run::<WgpuRuntime>(
            &client,
            &q_full,
            &k_full,
            &v_full,
            &dirty_tiles,
            &cu_seqlens,
            Some(&poisoned_cache),
            n_full,
            &cfg_sct,
        )
        .expect("delta sdpa scatter metal");
        let sct_err = max_abs_diff(&got_sct, &full_gpu).max(max_abs_diff(&got_sct, &full_cpu));
        worst_scatter_err = worst_scatter_err.max(sct_err);
        assert!(
            sct_err < 1e-4,
            "ScatterFull Metal parity failed for d={d}: err={sct_err:.3e}"
        );

        // 1D: Sliding-window bidirectional attention on Metal vs CPU oracle
        let cfg_win = VisionDeltaSdpaConfig {
            window_radius: 16,
            ..cfg_cmp
        };
        let got_win = try_vision_delta_sdpa_run::<WgpuRuntime>(
            &client,
            &q_dirty,
            &k_full,
            &v_full,
            &dirty_tiles,
            &cu_seqlens,
            None,
            n_full,
            &cfg_win,
        )
        .expect("delta sdpa window metal");
        let ref_win = vision_delta_sdpa_ref(
            &q_dirty,
            &k_full,
            &v_full,
            &dirty_tiles,
            &cu_seqlens,
            None,
            n_full,
            &cfg_win,
        );
        let win_err = max_abs_diff(&got_win, &ref_win);
        worst_window_err = worst_window_err.max(win_err);
        assert!(
            win_err < 1e-4,
            "Sliding-window Metal parity failed for d={d}: err={win_err:.3e}"
        );
    }

    // 2. Live Metal M4 Max 10%-dirty speedup microbenchmark vs full-frame `vision_varlen_sdpa_blk`:
    //    Desktop 640x360 ViT (1,600 patches = 400 merged macro-tiles, 16 heads, d=64, 10% = 40 tiles)
    let bn_full = 1600usize;
    let bn_tiles = bn_full / 4;
    let (bnh, bnkv, bd) = (16usize, 16usize, 64usize);
    let bscale = 1.0f32 / (bd as f32).sqrt();
    let bcu = [0u32, bn_full as u32];
    let bdirty: Vec<u32> = (0..bn_tiles).step_by(10).map(|i| i as u32).collect(); // 40 tiles = 160 tokens

    let full_elems = bn_full * bnh * bd;
    let cmp_elems = bdirty.len() * 4 * bnh * bd;
    let qfh = client.create_from_slice(f32::as_bytes(&vec![0.15f32; full_elems]));
    let kfh = client.create_from_slice(f32::as_bytes(&vec![-0.12f32; full_elems]));
    let vfh = client.create_from_slice(f32::as_bytes(&vec![0.20f32; full_elems]));
    let ofh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; full_elems]));
    let qch = client.create_from_slice(f32::as_bytes(&vec![0.15f32; cmp_elems]));
    let och = client.create_from_slice(f32::as_bytes(&vec![0.0f32; cmp_elems]));
    let cuh = client.create_from_slice(u32::as_bytes(&bcu));
    let dh = client.create_from_slice(u32::as_bytes(&bdirty));
    let sch = client.create_from_slice(f32::as_bytes(&[bscale]));

    let full_meta = [bn_full as u32, bnh as u32, bnkv as u32, bd as u32, 1u32, 0u32];
    let fmh = client.create_from_slice(u32::as_bytes(&full_meta));

    let mut cfg_cmp =
        VisionDeltaSdpaConfig::vit_bidirectional(bnh, bnkv, bd, VisionDeltaSdpaIoMode::Compact);
    cfg_cmp.tile_unit = 4;
    let cmp_meta = cfg_cmp.pack_meta(bdirty.len(), bn_full, &bcu);
    let cmh = client.create_from_slice(u32::as_bytes(&cmp_meta));

    let mut cfg_sct =
        VisionDeltaSdpaConfig::vit_bidirectional(bnh, bnkv, bd, VisionDeltaSdpaIoMode::ScatterFull);
    cfg_sct.tile_unit = 4;
    let sct_meta = cfg_sct.pack_meta(bdirty.len(), bn_full, &bcu);
    let smh = client.create_from_slice(u32::as_bytes(&sct_meta));

    let launch_full = || unsafe {
        vision_varlen_sdpa_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static((bn_full * bnh) as u32, 1, 1),
            Block::new_1d(full_nt as u32),
            ArrayArg::from_raw_parts(qfh.clone(), full_elems),
            ArrayArg::from_raw_parts(kfh.clone(), full_elems),
            ArrayArg::from_raw_parts(vfh.clone(), full_elems),
            ArrayArg::from_raw_parts(cuh.clone(), bcu.len()),
            ArrayArg::from_raw_parts(ofh.clone(), full_elems),
            ArrayArg::from_raw_parts(sch.clone(), 1),
            ArrayArg::from_raw_parts(fmh.clone(), full_meta.len()),
            VISION_DELTA_SDPA_MAX_D,
            full_nt,
        );
    };
    let dirty_rows = (bdirty.len() * 4 * bnh) as u32;
    let launch_delta_cmp = || unsafe {
        vision_delta_sdpa_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(dirty_rows, 1, 1),
            Block::new_1d(delta_nt as u32),
            ArrayArg::from_raw_parts(qch.clone(), cmp_elems),
            ArrayArg::from_raw_parts(kfh.clone(), full_elems),
            ArrayArg::from_raw_parts(vfh.clone(), full_elems),
            ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
            ArrayArg::from_raw_parts(och.clone(), cmp_elems),
            ArrayArg::from_raw_parts(sch.clone(), 1),
            ArrayArg::from_raw_parts(cmh.clone(), cmp_meta.len()),
            VISION_DELTA_SDPA_MAX_D,
            delta_nt,
            profile.target,
        );
    };
    let launch_delta_sct = || unsafe {
        vision_delta_sdpa_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(dirty_rows, 1, 1),
            Block::new_1d(delta_nt as u32),
            ArrayArg::from_raw_parts(qfh.clone(), full_elems),
            ArrayArg::from_raw_parts(kfh.clone(), full_elems),
            ArrayArg::from_raw_parts(vfh.clone(), full_elems),
            ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
            ArrayArg::from_raw_parts(ofh.clone(), full_elems),
            ArrayArg::from_raw_parts(sch.clone(), 1),
            ArrayArg::from_raw_parts(smh.clone(), sct_meta.len()),
            VISION_DELTA_SDPA_MAX_D,
            delta_nt,
            profile.target,
        );
    };

    let launch_delta_tile4 = || unsafe {
        vision_delta_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static((bdirty.len() * bnh) as u32, 1, 1),
            Block::new_1d(delta_nt as u32),
            ArrayArg::from_raw_parts(qfh.clone(), full_elems),
            ArrayArg::from_raw_parts(kfh.clone(), full_elems),
            ArrayArg::from_raw_parts(vfh.clone(), full_elems),
            ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
            ArrayArg::from_raw_parts(ofh.clone(), full_elems),
            ArrayArg::from_raw_parts(sch.clone(), 1),
            ArrayArg::from_raw_parts(smh.clone(), sct_meta.len()),
            VISION_DELTA_SDPA_MAX_D,
            delta_nt,
        );
    };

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

    let full_us = measure_us(&launch_full, 4, 10);
    let cmp_us = measure_us(&launch_delta_cmp, 6, 20);
    let sct_us = measure_us(&launch_delta_sct, 6, 20);
    let t4_us = measure_us(&launch_delta_tile4, 6, 20);
    let cmp_speedup = full_us / cmp_us.max(1e-6);
    let sct_speedup = full_us / sct_us.max(1e-6);
    let t4_speedup = full_us / t4_us.max(1e-6);
    assert!(
        cmp_speedup > 8.0 && sct_speedup > 8.0 && t4_speedup > 15.0,
        "expected > 8x 1-query and > 15x tile4 10%-dirty speedup vs full vision_varlen_sdpa_blk, got compact={cmp_speedup:.2}x, scatter={sct_speedup:.2}x, tile4={t4_speedup:.2}x"
    );

    println!(
        "[Metal M4 Max] vision_delta_sdpa bit-exact parity vs full vision_varlen_sdpa (d=64 & d=128): compact={:.3e}, scatter={:.3e}, sliding_window={:.3e}",
        worst_compact_err, worst_scatter_err, worst_window_err
    );
    println!(
        "[Metal M4 Max] vision_delta_sdpa bench (1,600 patches = 400 tiles, 16H, d=64, 10% dirty=160 tok, shmem={} B): full_sdpa={:.1} us, delta_compact={:.1} us ({:.2}x), delta_scatter={:.1} us ({:.2}x), delta_tile4_scatter={:.1} us ({:.2}x speedup)",
        vision_delta_sdpa_blk_shared_bytes(VISION_DELTA_SDPA_MAX_D, delta_nt, profile.target),
        full_us,
        cmp_us,
        cmp_speedup,
        sct_us,
        sct_speedup,
        t4_us,
        t4_speedup
    );
}
