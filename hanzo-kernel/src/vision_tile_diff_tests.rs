//! Parity tests, 18-target validation, offline lowering smoke checks, and live Metal M4 Max
//! chained microbenchmarks for [`crate::vision_tile_diff`].

use super::*;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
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

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn mutate_tiles_for_diff(
    prev: &[f32],
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    raster_input: bool,
    dirty_tiles: &[u32],
    sub_noise: f32,
    dirty_amp: f32,
    seed: u64,
) -> Vec<f32> {
    let mut curr = prev.to_vec();
    let unit = merge_size * merge_size;
    let mh = grid.h / merge_size;
    let mw = grid.w / merge_size;
    let per_frame = mh * mw;
    // Add tiny below-threshold quantization/dither jitter on all patches so clean tiles test
    // nonzero sub-threshold L1 values as well as exact zero diffs when sub_noise == 0.
    if sub_noise > 0.0 {
        let jitter = seeded_f32(curr.len(), seed ^ 0x1337_BEEF);
        for (dst, &j) in curr.iter_mut().zip(&jitter) {
            *dst += j * sub_noise;
        }
    }
    let deltas = seeded_f32(dirty_tiles.len() * unit * d_in, seed);
    let mut cursor = 0usize;
    for &raw in dirty_tiles {
        let tile_idx = raw as usize;
        let ti = tile_idx / per_frame;
        let rem = tile_idx % per_frame;
        let br = rem / mw;
        let bc = rem % mw;
        for sub in 0..unit {
            let ir = sub / merge_size;
            let ic = sub % merge_size;
            let tok = if raster_input {
                (ti * grid.h + br * merge_size + ir) * grid.w + (bc * merge_size + ic)
            } else {
                tile_idx * unit + sub
            };
            let base = tok * d_in;
            for c in 0..d_in {
                let d = deltas[cursor + c];
                let signed = if d >= 0.0 { d + 0.35 } else { d - 0.35 };
                curr[base + c] = prev[base + c] + signed * dirty_amp;
            }
            cursor += d_in;
        }
    }
    curr
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_tile_diff() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for p in &profiles {
        let plan = plan_tile_diff_for_profile(p).unwrap_or_else(|e| {
            panic!(
                "tile_diff plan failed for {:?} ({:?}): {e}",
                p.api, p.device_class
            )
        });
        assert!(plan.tile_diff_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
        assert!(plan.compact_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
        assert!(plan.tile_diff_spec.shared_bytes <= WEBGPU_MIN_SHARED_MEM_BYTES);
        assert!(plan.compact_spec.shared_bytes <= WEBGPU_MIN_SHARED_MEM_BYTES);
        if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
            assert!(plan.tile_diff_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_vision_tile_diff() {
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        let cuda = lower_tile_diff_cuda::<f32>(&arch, 128).expect("cuda tile_diff");
        assert!(cuda.contains("#include <cuda_runtime.h>"));
        assert!(cuda.contains("vision_tile_diff_mask_blk_f_f32"));
        let cmp = lower_dirty_compact_cuda(&arch, 128).expect("cuda compact");
        assert!(cmp.contains("vision_dirty_mask_compact_blk"));
    }
    for arch in [
        AMDArchitecture::GFX11,
        AMDArchitecture::GFX12,
        AMDArchitecture::GFX94,
    ] {
        let hip = lower_tile_diff_hip::<f32>(&arch, 128).expect("hip tile_diff");
        assert!(hip.contains("#include <hip/hip_runtime.h>"));
        assert!(hip.contains("vision_tile_diff_mask_blk_f_f32"));
        assert!(hip.contains("__shfl_xor("));
        let cmp = lower_dirty_compact_hip(&arch, 128).expect("hip compact");
        assert!(cmp.contains("vision_dirty_mask_compact_blk"));
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_tile_diff() {
    let msl = lower_tile_diff_metal::<f32>(128).expect("metal msl tile_diff");
    assert!(msl.contains("[[kernel]]"));
    assert!(msl.contains("vision_tile_diff_mask_blk_f_f32"));
    assert!(msl.contains("simd_sum("));
    let cmp = lower_dirty_compact_metal(128).expect("metal msl compact");
    assert!(cmp.contains("[[kernel]]"));
    assert!(cmp.contains("vision_dirty_mask_compact_blk"));
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_tile_diff() {
    let wgsl = lower_tile_diff_wgsl::<f32>(64).expect("wgsl tile_diff");
    assert!(wgsl.contains("@compute"));
    assert!(wgsl.contains("vision_tile_diff_mask_blk_f_f32"));
    let cmp = lower_dirty_compact_wgsl(64).expect("wgsl compact");
    assert!(cmp.contains("@compute"));
    assert!(cmp.contains("vision_dirty_mask_compact_blk"));
}

#[cfg(feature = "cpu")]
#[test]
fn vision_tile_diff_cpu_parity_and_chained_merge() {
    use crate::vision::vision_patch_merge_norm_ref;
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    let c = CpuRuntime::client(&CpuDevice::default());
    let grid = VisionGridThw::new(2, 8, 12);
    let d_in = 64usize;
    let n_tiles = grid.merged_tokens(2);
    let dirty: Vec<u32> = (0..n_tiles).step_by(7).map(|i| i as u32).collect();
    let prev = seeded_f32(grid.tokens() * d_in, 0x1020_3040);
    let gamma = seeded_f32(d_in, 0x55AA_33CC);
    let zero_beta = vec![0.0f32; d_in];

    for raster in [true, false] {
        let curr = mutate_tiles_for_diff(
            &prev,
            grid,
            d_in,
            2,
            raster,
            &dirty,
            0.005,
            0.5,
            0x9988_7766,
        );
        let (got_l1, got_mask) = try_vision_tile_diff_mask_run::<CpuRuntime>(
            &c, &prev, &curr, grid, d_in, 2, raster, 0.05,
        )
        .expect("tile_diff cpu");
        let (ref_l1, ref_mask) =
            vision_tile_diff_mask_ref(&prev, &curr, grid, d_in, 2, raster, 0.05);
        assert!(max_abs_diff_f32(&got_l1, &ref_l1) < 1e-5);
        assert_eq!(got_mask, ref_mask);
        let n_flagged: usize = got_mask.iter().map(|&m| m as usize).sum();
        assert_eq!(n_flagged, dirty.len());

        // Chained diff + compact + delta_gather_merge matches full-frame vision_patch_merge_norm
        // when unchanged tiles are bit-identical (`sub_noise = 0.0`).
        let curr_exact = mutate_tiles_for_diff(
            &prev,
            grid,
            d_in,
            2,
            raster,
            &dirty,
            0.0,
            0.5,
            0xCAFE_0123,
        );
        let cache0 = vision_patch_merge_norm_ref(
            &prev, &gamma, &zero_beta, grid, d_in, 2, raster, false, 1e-6,
        );
        let (ch_l1, ch_mask, ch_cache) = try_vision_tile_diff_and_delta_merge_run::<CpuRuntime>(
            &c,
            &prev,
            &curr_exact,
            &gamma,
            &cache0,
            grid,
            d_in,
            2,
            raster,
            false,
            VisionDeltaNormMode::LayerNormZeroBias,
            0.05,
            1e-6,
        )
        .expect("chained cpu");
        let (ex_l1, ex_mask) =
            vision_tile_diff_mask_ref(&prev, &curr_exact, grid, d_in, 2, raster, 0.05);
        assert!(max_abs_diff_f32(&ch_l1, &ex_l1) < 1e-5);
        assert_eq!(ch_mask, ex_mask);
        let full_ref = vision_patch_merge_norm_ref(
            &curr_exact,
            &gamma,
            &zero_beta,
            grid,
            d_in,
            2,
            raster,
            false,
            1e-6,
        );
        assert!(max_abs_diff_f32(&ch_cache, &full_ref) < 1e-4);
    }
}

#[cfg(feature = "metal")]
#[test]
fn vision_tile_diff_metal_parity_and_chained_bench() {
    use crate::vision::{
        try_vision_patch_merge_norm_run, vision_patch_merge_norm_blk, vision_patch_merge_norm_ref,
    };
    use crate::vision_delta::{
        vision_delta_gather_merge_blk, vision_delta_gather_merge_blk_validate,
    };
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let nt = profile.recommended_norm_nt(128);
    vision_tile_diff_mask_blk_validate(&profile, nt).expect("validate tile_diff blk");
    vision_delta_gather_merge_blk_validate(&profile, nt).expect("validate delta blk");

    // 1. Live Metal GPU parity on 32x48 patches (384 2x2 macro-tiles, d_in=128, 10% dirty)
    let grid = VisionGridThw::new(1, 32, 48);
    let n_tiles = grid.merged_tokens(2);
    let d_in = 128usize;
    let dirty: Vec<u32> = (0..n_tiles).step_by(10).map(|i| i as u32).collect();
    let prev = seeded_f32(grid.tokens() * d_in, 0xD1FF_A001);
    let curr_noisy = mutate_tiles_for_diff(
        &prev,
        grid,
        d_in,
        2,
        true,
        &dirty,
        0.004,
        0.45,
        0xD1FF_B002,
    );
    let (got_l1, got_mask) = try_vision_tile_diff_mask_run::<WgpuRuntime>(
        &client,
        &prev,
        &curr_noisy,
        grid,
        d_in,
        2,
        true,
        0.05,
    )
    .expect("tile_diff metal");
    let (ref_l1, ref_mask) =
        vision_tile_diff_mask_ref(&prev, &curr_noisy, grid, d_in, 2, true, 0.05);
    let l1_max_abs_err = max_abs_diff_f32(&got_l1, &ref_l1);
    let mask_mismatches = got_mask
        .iter()
        .zip(&ref_mask)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        l1_max_abs_err < 1e-4,
        "vision_tile_diff_mask Metal parity failed: max_abs_err={l1_max_abs_err}"
    );
    assert_eq!(
        mask_mismatches, 0,
        "vision_tile_diff_mask Metal dirty_mask mismatches={mask_mismatches}"
    );
    assert_eq!(
        got_mask.iter().map(|&m| m as usize).sum::<usize>(),
        dirty.len()
    );

    // 2. End-to-end GPU-resident chained parity:
    //    vision_tile_diff_mask -> vision_dirty_mask_compact -> vision_delta_gather_merge
    //    vs full-frame vision_patch_merge_norm (beta=0)
    let curr_exact = mutate_tiles_for_diff(
        &prev,
        grid,
        d_in,
        2,
        true,
        &dirty,
        0.0,
        0.45,
        0xD1FF_C003,
    );
    let gamma = seeded_f32(d_in, 0x3344_5566);
    let zero_beta = vec![0.0f32; d_in];
    let cache_f0 = try_vision_patch_merge_norm_run::<WgpuRuntime>(
        &client, &prev, &gamma, &zero_beta, grid, d_in, 2, true, false, 1e-6,
    )
    .expect("patch_merge frame0 metal");
    let (ch_l1, ch_mask, ch_cache) = try_vision_tile_diff_and_delta_merge_run::<WgpuRuntime>(
        &client,
        &prev,
        &curr_exact,
        &gamma,
        &cache_f0,
        grid,
        d_in,
        2,
        true,
        false,
        VisionDeltaNormMode::LayerNormZeroBias,
        0.05,
        1e-6,
    )
    .expect("chained diff+merge metal");
    let full_cpu = vision_patch_merge_norm_ref(
        &curr_exact,
        &gamma,
        &zero_beta,
        grid,
        d_in,
        2,
        true,
        false,
        1e-6,
    );
    let (ref_ex_l1, ref_ex_mask) =
        vision_tile_diff_mask_ref(&prev, &curr_exact, grid, d_in, 2, true, 0.05);
    let chained_cache_err = max_abs_diff_f32(&ch_cache, &full_cpu);
    assert!(max_abs_diff_f32(&ch_l1, &ref_ex_l1) < 1e-4);
    assert_eq!(ch_mask, ref_ex_mask);
    assert!(
        chained_cache_err < 1e-4,
        "chained diff+delta_merge vs full vision_patch_merge_norm err={chained_cache_err}"
    );

    // 3. Live M4 Max GPU microbenchmark on 4x80x120 (9,600 macro-tiles, d_in=1024, 10% dirty=960)
    let bgrid = VisionGridThw::new(4, 80, 120);
    let bn_tiles = bgrid.merged_tokens(2);
    let bd_in = 1024usize;
    let bd_out = 4 * bd_in;
    let bdirty: Vec<u32> = (0..bn_tiles).step_by(10).map(|i| i as u32).collect();
    let bprev = vec![0.25f32; bgrid.tokens() * bd_in];
    let mut bcurr = bprev.clone();
    let mw = bgrid.w / 2;
    let mh = bgrid.h / 2;
    let per_frame = mh * mw;
    for &tile in &bdirty {
        let tile_idx = tile as usize;
        let ti = tile_idx / per_frame;
        let rem = tile_idx % per_frame;
        let br = rem / mw;
        let bc = rem % mw;
        for ir in 0..2 {
            for ic in 0..2 {
                let tok = (ti * bgrid.h + br * 2 + ir) * bgrid.w + (bc * 2 + ic);
                let base = tok * bd_in;
                bcurr[base..base + bd_in].fill(0.75f32);
            }
        }
    }
    let bgamma = vec![1.0f32; bd_in];
    let bbeta = vec![0.0f32; bd_in];
    let bcache = vec![0.0f32; bn_tiles * bd_out];

    let prev_h = client.create_from_slice(f32::as_bytes(&bprev));
    let curr_h = client.create_from_slice(f32::as_bytes(&bcurr));
    let gh = client.create_from_slice(f32::as_bytes(&bgamma));
    let bh = client.create_from_slice(f32::as_bytes(&bbeta));
    let ch = client.create_from_slice(f32::as_bytes(&bcache));
    let l1_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; bn_tiles]));
    let mask_h = client.create_from_slice(u32::as_bytes(&vec![0u32; bn_tiles]));
    let idx_h = client.create_from_slice(u32::as_bytes(&vec![0u32; bn_tiles]));
    let cnt_h = client.create_from_slice(u32::as_bytes(&[0u32]));
    let diff_params_h = client.create_from_slice(f32::as_bytes(&[0.05f32]));
    let eh = client.create_from_slice(f32::as_bytes(&[1e-6f32]));

    let diff_meta = [
        bn_tiles as u32,
        bgrid.h as u32,
        bgrid.w as u32,
        bd_in as u32,
        2u32,
        1u32,
    ];
    let full_meta = [
        bn_tiles as u32,
        bgrid.h as u32,
        bgrid.w as u32,
        bd_in as u32,
        2u32,
        1u32,
        0u32,
    ];
    let delta_rms_meta = [
        bdirty.len() as u32,
        bgrid.h as u32,
        bgrid.w as u32,
        bd_in as u32,
        2u32,
        1u32,
        0u32,
        VisionDeltaNormMode::RmsNorm as u32,
    ];
    let diff_mh = client.create_from_slice(u32::as_bytes(&diff_meta));
    let full_mh = client.create_from_slice(u32::as_bytes(&full_meta));
    let delta_mh = client.create_from_slice(u32::as_bytes(&delta_rms_meta));

    let launch_diff = || unsafe {
        vision_tile_diff_mask_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(bn_tiles as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(prev_h.clone(), bprev.len()),
            ArrayArg::from_raw_parts(curr_h.clone(), bcurr.len()),
            ArrayArg::from_raw_parts(l1_h.clone(), bn_tiles),
            ArrayArg::from_raw_parts(mask_h.clone(), bn_tiles),
            ArrayArg::from_raw_parts(diff_params_h.clone(), 1),
            ArrayArg::from_raw_parts(diff_mh.clone(), diff_meta.len()),
            nt,
            profile.target,
        );
    };
    let launch_compact = || unsafe {
        vision_dirty_mask_compact_blk::launch_unchecked::<WgpuRuntime>(
            &client,
            Grid::Static(1, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(mask_h.clone(), bn_tiles),
            ArrayArg::from_raw_parts(idx_h.clone(), bn_tiles),
            ArrayArg::from_raw_parts(cnt_h.clone(), 1),
            ArrayArg::from_raw_parts(diff_mh.clone(), diff_meta.len()),
        );
    };
    let launch_delta = || unsafe {
        vision_delta_gather_merge_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(bdirty.len() as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(curr_h.clone(), bcurr.len()),
            ArrayArg::from_raw_parts(gh.clone(), bgamma.len()),
            ArrayArg::from_raw_parts(idx_h.clone(), bdirty.len()),
            ArrayArg::from_raw_parts(ch.clone(), bcache.len()),
            ArrayArg::from_raw_parts(eh.clone(), 1),
            ArrayArg::from_raw_parts(delta_mh.clone(), delta_rms_meta.len()),
            nt,
            profile.target,
        );
    };
    let launch_full = || unsafe {
        vision_patch_merge_norm_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(bn_tiles as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(curr_h.clone(), bcurr.len()),
            ArrayArg::from_raw_parts(gh.clone(), bgamma.len()),
            ArrayArg::from_raw_parts(bh.clone(), bbeta.len()),
            ArrayArg::from_raw_parts(ch.clone(), bcache.len()),
            ArrayArg::from_raw_parts(eh.clone(), 1),
            ArrayArg::from_raw_parts(full_mh.clone(), full_meta.len()),
            nt,
            profile.target,
        );
    };

    // Verify compacted count matches 960 before benchmarking.
    launch_diff();
    launch_compact();
    let compacted_cnt = u32::from_bytes(&client.read_one_unchecked(cnt_h.clone()))[0] as usize;
    assert_eq!(compacted_cnt, bdirty.len());

    let warmup = 10usize;
    let iters = 30usize;
    let measure_us = |f: &dyn Fn()| -> f64 {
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

    let diff_only_us = measure_us(&launch_diff);
    let delta_only_us = measure_us(&launch_delta);
    let chained_us = measure_us(&|| {
        launch_diff();
        launch_compact();
        launch_delta();
    });
    let full_frame_us = measure_us(&launch_full);
    let delta_speedup = full_frame_us / delta_only_us.max(1e-6);
    let chained_ratio = full_frame_us / chained_us.max(1e-6);

    println!(
        "[Metal M4 Max] vision_tile_diff_mask parity: tile_l1 max_abs_err={:.3e}, dirty_mask mismatches={}, chained_cache max_abs_err={:.3e}",
        l1_max_abs_err, mask_mismatches, chained_cache_err
    );
    println!(
        "[Metal M4 Max] vision_tile_diff_mask bench (4x80x120, {} macro-tiles, d_in=1024, 10% dirty={}): diff_only={:.1} us, delta_only={:.1} us ({:.2}x vs full), chained(diff+compact+delta_merge)={:.1} us, full_vision_patch_merge_norm={:.1} us ({:.2}x chained vs full)",
        bn_tiles,
        bdirty.len(),
        diff_only_us,
        delta_only_us,
        delta_speedup,
        chained_us,
        full_frame_us,
        chained_ratio
    );
}
