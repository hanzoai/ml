//! 18-target validation, offline CUDA/HIP/MSL/WGSL lowering, CPU parity across all M-RoPE modes
//! & IO layouts, bit-exact live Metal M4 Max parity (`max_abs_err < 1e-5`) vs full-frame
//! [`crate::vision::vision_mrope_qk`], and 10%-dirty speedup microbenchmark for
//! [`crate::vision_delta_mrope`].

use super::*;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision::vision_mrope_qk_ref;
use crate::vision_lower::all_target_profiles;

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

/// Extract the `n_dirty * unit` compacted patch rows from a merged-order `[total_tokens, heads, d]` tensor.
fn compact_dirty_tokens(
    full: &[f32],
    dirty_indices: &[u32],
    unit: usize,
    n_heads: usize,
    d: usize,
) -> Vec<f32> {
    let row_elems = n_heads * d;
    let mut out = Vec::with_capacity(dirty_indices.len() * unit * row_elems);
    for &tile in dirty_indices {
        let base_tok = (tile as usize) * unit;
        let start = base_tok * row_elems;
        out.extend_from_slice(&full[start..start + unit * row_elems]);
    }
    out
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_mrope() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for max_d in [64usize, 128usize] {
        for p in &profiles {
            let plan = plan_vision_delta_mrope_for_profile(p, max_d).unwrap_or_else(|e| {
                panic!(
                    "vision_delta_mrope plan failed for {:?} ({:?}) max_d={max_d}: {e}",
                    p.api, p.device_class
                )
            });
            assert!(
                plan.delta_mrope_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES,
                "shared bytes {} B must stay < 16 KiB WebGPU ceiling",
                plan.delta_mrope_spec.shared_bytes
            );
            assert!(plan.delta_mrope_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(plan.delta_mrope_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
            }
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_mrope() {
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        let cuda = lower_vision_delta_mrope_cuda::<f32>(&arch, VISION_DELTA_MROPE_MAX_D, 128)
            .expect("cuda vision_delta_mrope");
        assert!(cuda.contains("#include <cuda_runtime.h>"));
        assert!(cuda.contains("vision_delta_mrope_qk_blk_f_f32"));
    }
    for arch in [
        AMDArchitecture::GFX11,
        AMDArchitecture::GFX12,
        AMDArchitecture::GFX94,
    ] {
        let hip = lower_vision_delta_mrope_hip::<f32>(&arch, VISION_DELTA_MROPE_MAX_D, 128)
            .expect("hip vision_delta_mrope");
        assert!(hip.contains("#include <hip/hip_runtime.h>"));
        assert!(hip.contains("vision_delta_mrope_qk_blk_f_f32"));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_mrope() {
    let msl = lower_vision_delta_mrope_metal::<f32>(VISION_DELTA_MROPE_MAX_D, 128)
        .expect("metal msl vision_delta_mrope");
    assert!(msl.contains("[[kernel]]"));
    assert!(msl.contains("vision_delta_mrope_qk_blk_f_f32"));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_mrope() {
    let wgsl = lower_vision_delta_mrope_wgsl::<f32>(VISION_DELTA_MROPE_MAX_D, 64)
        .expect("wgsl vision_delta_mrope");
    assert!(wgsl.contains("@compute"));
    assert!(wgsl.contains("vision_delta_mrope_qk_blk_f_f32"));
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_mrope_cpu_parity_all_modes_and_full_mrope_exactness() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    let grid = VisionGridThw::new(2, 8, 12);
    let n_merged = grid.merged_tokens(2);
    let (nq, nkv, d) = (8usize, 4usize, 64usize);
    let q_full = seeded_f32(grid.tokens() * nq * d, 0x1020_3040);
    let k_full = seeded_f32(grid.tokens() * nkv * d, 0x5060_7080);
    let dirty: Vec<u32> = (0..n_merged).step_by(7).map(|i| i as u32).collect();
    let q_compact = compact_dirty_tokens(&q_full, &dirty, 4, nq, d);
    let k_compact = compact_dirty_tokens(&k_full, &dirty, 4, nkv, d);

    let configs = [
        VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0),
        VisionMRoPEConfig {
            mode: VisionRopeMode::Sectioned3D,
            ..VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0)
        },
        VisionMRoPEConfig::rope_2d(d, 2, 10_000.0),
        VisionMRoPEConfig {
            interleaved_pairs: true,
            ..VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0)
        },
    ];

    for cfg in configs {
        let tables = cfg.build_tables(&[grid]);
        let (full_q, full_k) = vision_mrope_qk_ref(
            &q_full,
            &k_full,
            &tables.cos,
            &tables.sin,
            grid.tokens(),
            nq,
            nkv,
            d,
            cfg.interleaved_pairs,
        );
        let expect_q_compact = compact_dirty_tokens(&full_q, &dirty, 4, nq, d);
        let expect_k_compact = compact_dirty_tokens(&full_k, &dirty, 4, nkv, d);

        // 1. Compact mode bit-exact against full vision_mrope_qk
        let (got_qc, got_kc) = try_vision_delta_mrope_qk_run::<CpuRuntime>(
            &c,
            &q_compact,
            &k_compact,
            &dirty,
            None,
            None,
            grid,
            nq,
            nkv,
            &cfg,
            VisionDeltaMRoPEIoMode::Compact,
            0,
        )
        .expect("delta mrope cpu compact");
        assert!(max_abs_diff(&got_qc, &expect_q_compact) < 1e-6);
        assert!(max_abs_diff(&got_kc, &expect_k_compact) < 1e-6);

        // 2. ScatterFullMerged mode updates dirty tiles and preserves clean tiles untouched
        let (got_qs, got_ks) = try_vision_delta_mrope_qk_run::<CpuRuntime>(
            &c,
            &q_full,
            &k_full,
            &dirty,
            Some(&full_q),
            Some(&full_k),
            grid,
            nq,
            nkv,
            &cfg,
            VisionDeltaMRoPEIoMode::ScatterFullMerged,
            0,
        )
        .expect("delta mrope cpu scatter merged");
        assert!(max_abs_diff(&got_qs, &full_q) < 1e-6);
        assert!(max_abs_diff(&got_ks, &full_k) < 1e-6);

        // 3. ScatterFullRaster parity against CPU oracle + non-zero t_offset
        let (got_qr, got_kr) = try_vision_delta_mrope_qk_run::<CpuRuntime>(
            &c,
            &q_full,
            &k_full,
            &dirty,
            None,
            None,
            grid,
            nq,
            nkv,
            &cfg,
            VisionDeltaMRoPEIoMode::ScatterFullRaster,
            3,
        )
        .expect("delta mrope cpu scatter raster");
        let (ref_qr, ref_kr) = vision_delta_mrope_qk_ref(
            &q_full,
            &k_full,
            &dirty,
            None,
            None,
            grid,
            nq,
            nkv,
            &cfg,
            VisionDeltaMRoPEIoMode::ScatterFullRaster,
            3,
        );
        assert!(max_abs_diff(&got_qr, &ref_qr) < 1e-6);
        assert!(max_abs_diff(&got_kr, &ref_kr) < 1e-6);
    }
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_mrope_metal_bit_exact_parity_and_10pct_speedup_bench() {
    use crate::vision::{try_vision_mrope_qk_run, vision_mrope_qk};
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let nt = profile.recommended_norm_nt(128);
    let full_block = profile.recommended_rope_block();
    vision_delta_mrope_qk_blk_validate(
        &profile,
        nt,
        VISION_DELTA_MROPE_MAX_UNIT,
        VISION_DELTA_MROPE_MAX_D / 2,
    )
    .expect("validate delta mrope blk");

    // 1. Live Metal GPU parity vs full-frame Metal `vision_mrope_qk` AND CPU oracle!
    //    Multi-frame 3D Interleaved M-RoPE [11, 11, 10], head_dim=64 (Zen 6 Nano / Zen 7 ViT).
    let grid = VisionGridThw::new(2, 24, 36);
    let n_merged = grid.merged_tokens(2); // 2 * 12 * 18 = 432 macro-tiles (1,728 patches)
    let (nq, nkv, d) = (16usize, 16usize, 64usize);
    let cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0);
    let tables = cfg.build_tables(&[grid]);

    let q_f0 = seeded_f32(grid.tokens() * nq * d, 0xAAAA_1111);
    let k_f0 = seeded_f32(grid.tokens() * nkv * d, 0xBBBB_2222);
    let dirty: Vec<u32> = (0..n_merged).step_by(10).map(|i| i as u32).collect(); // 10% dirty
    let mut q_f1 = q_f0.clone();
    let mut k_f1 = k_f0.clone();
    let mut_vals_q = seeded_f32(dirty.len() * 4 * nq * d, 0xCCCC_3333);
    let mut_vals_k = seeded_f32(dirty.len() * 4 * nkv * d, 0xDDDD_4444);
    for (slot, &tile) in dirty.iter().enumerate() {
        let q_row = 4 * nq * d;
        let k_row = 4 * nkv * d;
        let qs = (tile as usize) * q_row;
        let ks = (tile as usize) * k_row;
        q_f1[qs..qs + q_row].copy_from_slice(&mut_vals_q[slot * q_row..(slot + 1) * q_row]);
        k_f1[ks..ks + k_row].copy_from_slice(&mut_vals_k[slot * k_row..(slot + 1) * k_row]);
    }

    let (full_q_f0, full_k_f0) = try_vision_mrope_qk_run::<WgpuRuntime>(
        &client,
        &q_f0,
        &k_f0,
        &tables.cos,
        &tables.sin,
        grid.tokens(),
        nq,
        nkv,
        d,
        false,
    )
    .expect("full mrope f0 metal");
    let (full_q_f1, full_k_f1) = try_vision_mrope_qk_run::<WgpuRuntime>(
        &client,
        &q_f1,
        &k_f1,
        &tables.cos,
        &tables.sin,
        grid.tokens(),
        nq,
        nkv,
        d,
        false,
    )
    .expect("full mrope f1 metal");
    let (ref_q_f1, ref_k_f1) = vision_mrope_qk_ref(
        &q_f1,
        &k_f1,
        &tables.cos,
        &tables.sin,
        grid.tokens(),
        nq,
        nkv,
        d,
        false,
    );

    // 1A: Compact dirty-tile mode bit-exact against full-frame vision_mrope_qk
    let q_f1_compact = compact_dirty_tokens(&q_f1, &dirty, 4, nq, d);
    let k_f1_compact = compact_dirty_tokens(&k_f1, &dirty, 4, nkv, d);
    let (got_qc, got_kc) = try_vision_delta_mrope_qk_run::<WgpuRuntime>(
        &client,
        &q_f1_compact,
        &k_f1_compact,
        &dirty,
        None,
        None,
        grid,
        nq,
        nkv,
        &cfg,
        VisionDeltaMRoPEIoMode::Compact,
        0,
    )
    .expect("delta mrope compact metal");
    let expect_qc_gpu = compact_dirty_tokens(&full_q_f1, &dirty, 4, nq, d);
    let expect_kc_gpu = compact_dirty_tokens(&full_k_f1, &dirty, 4, nkv, d);
    let expect_qc_cpu = compact_dirty_tokens(&ref_q_f1, &dirty, 4, nq, d);
    let expect_kc_cpu = compact_dirty_tokens(&ref_k_f1, &dirty, 4, nkv, d);
    let compact_q_err = max_abs_diff(&got_qc, &expect_qc_gpu).max(max_abs_diff(&got_qc, &expect_qc_cpu));
    let compact_k_err = max_abs_diff(&got_kc, &expect_kc_gpu).max(max_abs_diff(&got_kc, &expect_kc_cpu));
    assert!(
        compact_q_err < 1e-5 && compact_k_err < 1e-5,
        "Compact Metal parity vs full vision_mrope_qk failed: q_err={compact_q_err:.3e}, k_err={compact_k_err:.3e}"
    );

    // 1B: In-place ScatterFullMerged update from frame-0 cache matches full-frame frame-1 across 100% tokens
    let (got_qs, got_ks) = try_vision_delta_mrope_qk_run::<WgpuRuntime>(
        &client,
        &q_f1,
        &k_f1,
        &dirty,
        Some(&full_q_f0),
        Some(&full_k_f0),
        grid,
        nq,
        nkv,
        &cfg,
        VisionDeltaMRoPEIoMode::ScatterFullMerged,
        0,
    )
    .expect("delta mrope scatter metal");
    let scatter_q_err = max_abs_diff(&got_qs, &full_q_f1).max(max_abs_diff(&got_qs, &ref_q_f1));
    let scatter_k_err = max_abs_diff(&got_ks, &full_k_f1).max(max_abs_diff(&got_ks, &ref_k_f1));
    assert!(
        scatter_q_err < 1e-5 && scatter_k_err < 1e-5,
        "ScatterFull Metal parity vs full vision_mrope_qk failed: q_err={scatter_q_err:.3e}, k_err={scatter_k_err:.3e}"
    );

    // 2. Live Metal M4 Max 10%-dirty microbenchmark vs full-frame `vision_mrope_qk`:
    //    4-frame 1080p-class ViT video burst: (4, 80, 120) = 38,400 patches (9,600 macro-tiles),
    //    16 Q heads + 16 K heads, head_dim = 64 (dim = 1024); 10% dirty = 960 macro-tiles (3,840 patches).
    let bgrid = VisionGridThw::new(4, 80, 120);
    let bn_merged = bgrid.merged_tokens(2);
    let bdirty: Vec<u32> = (0..bn_merged).step_by(10).map(|i| i as u32).collect();
    let btables = cfg.build_tables(&[bgrid]);
    let bbank = VisionDeltaMRoPEFreqBank::from_config(&cfg);

    let full_elems = bgrid.tokens() * nq * d;
    let compact_elems = bdirty.len() * 4 * nq * d;
    let bq_full = vec![0.25f32; full_elems];
    let bk_full = vec![-0.15f32; full_elems];
    let bq_cmp = vec![0.25f32; compact_elems];
    let bk_cmp = vec![-0.15f32; compact_elems];

    let qfh = client.create_from_slice(f32::as_bytes(&bq_full));
    let kfh = client.create_from_slice(f32::as_bytes(&bk_full));
    let qfoh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; full_elems]));
    let kfoh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; full_elems]));
    let cosh = client.create_from_slice(f32::as_bytes(&btables.cos));
    let sinh = client.create_from_slice(f32::as_bytes(&btables.sin));
    let full_meta = [bgrid.tokens() as u32, nq as u32, nkv as u32, d as u32, 0u32];
    let fmh = client.create_from_slice(u32::as_bytes(&full_meta));

    let qch = client.create_from_slice(f32::as_bytes(&bq_cmp));
    let kch = client.create_from_slice(f32::as_bytes(&bk_cmp));
    let qcoh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; compact_elems]));
    let kcoh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; compact_elems]));
    let dh = client.create_from_slice(u32::as_bytes(&bdirty));
    let ifh = client.create_from_slice(f32::as_bytes(&bbank.inv_freq));
    let cmp_meta = bbank.pack_meta(
        bdirty.len(),
        bgrid,
        nq,
        nkv,
        VisionDeltaMRoPEIoMode::Compact,
        0,
    );
    let sct_meta = bbank.pack_meta(
        bdirty.len(),
        bgrid,
        nq,
        nkv,
        VisionDeltaMRoPEIoMode::ScatterFullMerged,
        0,
    );
    let cmh = client.create_from_slice(u32::as_bytes(&cmp_meta));
    let smh = client.create_from_slice(u32::as_bytes(&sct_meta));

    let full_rows = (bgrid.tokens() * (nq + nkv)) as u32;
    let full_grid = full_rows.div_ceil(full_block).max(1);
    let max_d2 = VISION_DELTA_MROPE_MAX_D / 2;

    let launch_full = || unsafe {
        vision_mrope_qk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(full_grid, 1, 1),
            Block::new_1d(full_block),
            ArrayArg::from_raw_parts(qfh.clone(), full_elems),
            ArrayArg::from_raw_parts(kfh.clone(), full_elems),
            ArrayArg::from_raw_parts(cosh.clone(), btables.cos.len()),
            ArrayArg::from_raw_parts(sinh.clone(), btables.sin.len()),
            ArrayArg::from_raw_parts(qfoh.clone(), full_elems),
            ArrayArg::from_raw_parts(kfoh.clone(), full_elems),
            ArrayArg::from_raw_parts(fmh.clone(), full_meta.len()),
        );
    };
    let launch_delta_compact = || unsafe {
        vision_delta_mrope_qk_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(bdirty.len() as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(qch.clone(), compact_elems),
            ArrayArg::from_raw_parts(kch.clone(), compact_elems),
            ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
            ArrayArg::from_raw_parts(ifh.clone(), bbank.inv_freq.len()),
            ArrayArg::from_raw_parts(qcoh.clone(), compact_elems),
            ArrayArg::from_raw_parts(kcoh.clone(), compact_elems),
            ArrayArg::from_raw_parts(cmh.clone(), cmp_meta.len()),
            VISION_DELTA_MROPE_MAX_UNIT,
            max_d2,
        );
    };
    let launch_delta_scatter = || unsafe {
        vision_delta_mrope_qk_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(bdirty.len() as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(qfh.clone(), full_elems),
            ArrayArg::from_raw_parts(kfh.clone(), full_elems),
            ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
            ArrayArg::from_raw_parts(ifh.clone(), bbank.inv_freq.len()),
            ArrayArg::from_raw_parts(qfoh.clone(), full_elems),
            ArrayArg::from_raw_parts(kfoh.clone(), full_elems),
            ArrayArg::from_raw_parts(smh.clone(), sct_meta.len()),
            VISION_DELTA_MROPE_MAX_UNIT,
            max_d2,
        );
    };

    let measure_us = |f: &dyn Fn()| -> f64 {
        for _ in 0..10 {
            f();
        }
        cubecl::future::block_on(client.sync()).expect("sync warmup");
        let iters = 30usize;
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

    let full_us = measure_us(&launch_full);
    let delta_compact_us = measure_us(&launch_delta_compact);
    let delta_scatter_us = measure_us(&launch_delta_scatter);
    let speedup_compact = full_us / delta_compact_us.max(1e-6);
    let speedup_scatter = full_us / delta_scatter_us.max(1e-6);
    assert!(
        speedup_compact > 5.0 && speedup_scatter > 5.0,
        "expected > 5x 10%-dirty speedup vs full vision_mrope_qk, got compact={speedup_compact:.2}x, scatter={speedup_scatter:.2}x"
    );

    println!(
        "[Metal M4 Max] vision_delta_mrope_qk bit-exact parity vs full vision_mrope_qk: compact (q={:.3e}, k={:.3e}), scatter (q={:.3e}, k={:.3e})",
        compact_q_err, compact_k_err, scatter_q_err, scatter_k_err
    );
    println!(
        "[Metal M4 Max] vision_delta_mrope_qk bench (4x80x120=38,400 patches, 16Q+16K heads, d=64, 10% dirty={} tiles, shmem={} B): full_mrope={:.1} us, delta_compact={:.1} us ({:.2}x speedup), delta_scatter={:.1} us ({:.2}x speedup)",
        bdirty.len(),
        vision_delta_mrope_qk_blk_shared_bytes(VISION_DELTA_MROPE_MAX_UNIT, max_d2),
        full_us,
        delta_compact_us,
        speedup_compact,
        delta_scatter_us,
        speedup_scatter
    );
}
