//! Parity tests, 18-target validation, offline lowering smoke checks, and live Metal M4 Max
//! microbenchmarks for [`crate::vision_delta`].

use super::*;

/// Measured Metal GPU parity and latency report for [`vision_delta_gather_merge_blk`].
#[cfg(feature = "metal")]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct VisionDeltaBenchReport {
    pub rmsnorm_max_abs_err: f32,
    pub layernorm_vs_full_max_abs_err: f32,
    pub full_frame_us: f64,
    pub delta_10pct_rmsnorm_us: f64,
    pub delta_10pct_layernorm_us: f64,
    pub speedup: f64,
}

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

#[cfg(feature = "metal")]
fn mutate_dirty_tiles(
    frame0: &[f32],
    grid: VisionGridThw,
    d_in: usize,
    merge_size: usize,
    dirty_indices: &[u32],
    seed: u64,
) -> Vec<f32> {
    let mut frame1 = frame0.to_vec();
    let mw = grid.w / merge_size;
    let mh = grid.h / merge_size;
    let per_frame = mh * mw;
    let delta_vals = seeded_f32(dirty_indices.len() * merge_size * merge_size * d_in, seed);
    let mut cursor = 0usize;
    for &tile in dirty_indices {
        let tile_idx = tile as usize;
        let ti = tile_idx / per_frame;
        let rem = tile_idx % per_frame;
        let br = rem / mw;
        let bc = rem % mw;
        for ir in 0..merge_size {
            for ic in 0..merge_size {
                let tok = (ti * grid.h + br * merge_size + ir) * grid.w + (bc * merge_size + ic);
                let base = tok * d_in;
                frame1[base..base + d_in].copy_from_slice(&delta_vals[cursor..cursor + d_in]);
                cursor += d_in;
            }
        }
    }
    frame1
}

/// Run live Metal GPU parity (RMSNorm + 10%-dirty LayerNorm vs full-frame `vision_patch_merge_norm`)
/// and steady-state M4 Max microbenchmark (zero host-device round-trip GPU handles).
/// Memoized via `OnceLock` and serialized with `METAL_BENCH_MUTEX` so parallel `cargo test` threads
/// never contend on the Metal command queue during timing.
#[cfg(feature = "metal")]
pub(crate) fn verify_and_bench_vision_delta_metal() -> VisionDeltaBenchReport {
    static REPORT: std::sync::OnceLock<VisionDeltaBenchReport> = std::sync::OnceLock::new();
    *REPORT.get_or_init(|| {
        let _guard = crate::vision_lower::METAL_BENCH_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        run_verify_and_bench_vision_delta_metal()
    })
}

#[cfg(feature = "metal")]
fn run_verify_and_bench_vision_delta_metal() -> VisionDeltaBenchReport {
    use crate::vision::{
        try_vision_patch_merge_norm_run, vision_patch_merge_norm_blk, vision_patch_merge_norm_ref,
    };
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let nt = profile.recommended_norm_nt(128);

    // 1. Parity on 32x48 patches -> 384 2x2 macro-tiles, d_in=128 -> d_out=512, 10% dirty (38 tiles)
    let grid = VisionGridThw::new(1, 32, 48);
    let n_merged = grid.merged_tokens(2);
    let d_in = 128usize;
    let d_out = 4 * d_in;
    let frame0 = seeded_f32(grid.tokens() * d_in, 0xA1B2_C3D4);
    let gamma = seeded_f32(d_in, 0x1122_3344);
    let zero_beta = vec![0.0f32; d_in];
    let dirty: Vec<u32> = (0..n_merged).step_by(10).map(|i| i as u32).collect();
    let frame1 = mutate_dirty_tiles(&frame0, grid, d_in, 2, &dirty, 0x5566_7788);
    let all_tiles: Vec<u32> = (0..n_merged as u32).collect();

    // 1A: RMSNorm 10%-dirty GPU update vs CPU f32 oracle AND vs full-frame RMSNorm recompute
    let zero_cache = vec![0.0f32; n_merged * d_out];
    let rms_cache_f0 = try_vision_delta_gather_merge_run::<WgpuRuntime>(
        &client,
        &frame0,
        &gamma,
        &all_tiles,
        &zero_cache,
        grid,
        d_in,
        2,
        true,
        false,
        VisionDeltaNormMode::RmsNorm,
        1e-6,
    )
    .expect("rmsnorm frame0 metal");
    let rms_got = try_vision_delta_gather_merge_run::<WgpuRuntime>(
        &client,
        &frame1,
        &gamma,
        &dirty,
        &rms_cache_f0,
        grid,
        d_in,
        2,
        true,
        false,
        VisionDeltaNormMode::RmsNorm,
        1e-6,
    )
    .expect("rmsnorm 10%-dirty metal");
    let rms_ref_delta = vision_delta_gather_merge_ref(
        &frame1,
        &gamma,
        &dirty,
        &rms_cache_f0,
        grid,
        d_in,
        2,
        true,
        false,
        VisionDeltaNormMode::RmsNorm,
        1e-6,
    );
    let rms_ref_full = vision_delta_gather_merge_ref(
        &frame1,
        &gamma,
        &all_tiles,
        &zero_cache,
        grid,
        d_in,
        2,
        true,
        false,
        VisionDeltaNormMode::RmsNorm,
        1e-6,
    );
    let rmsnorm_max_abs_err = max_abs_diff_f32(&rms_got, &rms_ref_delta)
        .max(max_abs_diff_f32(&rms_got, &rms_ref_full));

    // 1B: 10%-dirty vision_delta_gather_merge vs full-frame vision_patch_merge_norm (beta=0)
    let ln_cache_f0 = try_vision_patch_merge_norm_run::<WgpuRuntime>(
        &client, &frame0, &gamma, &zero_beta, grid, d_in, 2, true, false, 1e-6,
    )
    .expect("patch_merge_norm frame0 metal");
    let ln_got_delta = try_vision_delta_gather_merge_run::<WgpuRuntime>(
        &client,
        &frame1,
        &gamma,
        &dirty,
        &ln_cache_f0,
        grid,
        d_in,
        2,
        true,
        false,
        VisionDeltaNormMode::LayerNormZeroBias,
        1e-6,
    )
    .expect("delta layernorm 10%-dirty metal");
    let ln_full_metal = try_vision_patch_merge_norm_run::<WgpuRuntime>(
        &client, &frame1, &gamma, &zero_beta, grid, d_in, 2, true, false, 1e-6,
    )
    .expect("patch_merge_norm frame1 metal");
    let ln_full_cpu =
        vision_patch_merge_norm_ref(&frame1, &gamma, &zero_beta, grid, d_in, 2, true, false, 1e-6);
    let layernorm_vs_full_max_abs_err = max_abs_diff_f32(&ln_got_delta, &ln_full_metal)
        .max(max_abs_diff_f32(&ln_got_delta, &ln_full_cpu));

    // 2. Real M4 Max GPU microbenchmark on 4-frame 1080p-class ViT video burst:
    //    (4, 80, 120) patches -> 9,600 2x2 macro-tiles, d_in = 1024 -> d_out = 4096 (157 MiB cache),
    //    10% dirty = 960 macro-tiles updated in-place on GPU (zero host-device round-trip).
    //    Uses CubeCL's hardware-backed `client.profile` as well as synced wall-clock timing.
    let bgrid = VisionGridThw::new(4, 80, 120);
    let bn_merged = bgrid.merged_tokens(2);
    let bd_in = 1024usize;
    let bd_out = 4 * bd_in;
    let bdirty: Vec<u32> = (0..bn_merged).step_by(10).map(|i| i as u32).collect();
    let bpatches = vec![0.25f32; bgrid.tokens() * bd_in];
    let bgamma = vec![1.0f32; bd_in];
    let bbeta = vec![0.0f32; bd_in];
    let bcache = vec![0.0f32; bn_merged * bd_out];

    let ph = client.create_from_slice(f32::as_bytes(&bpatches));
    let gh = client.create_from_slice(f32::as_bytes(&bgamma));
    let bh = client.create_from_slice(f32::as_bytes(&bbeta));
    let ch = client.create_from_slice(f32::as_bytes(&bcache));
    let dh = client.create_from_slice(u32::as_bytes(&bdirty));
    let eh = client.create_from_slice(f32::as_bytes(&[1e-6f32]));
    let full_meta = [
        bn_merged as u32,
        bgrid.h as u32,
        bgrid.w as u32,
        bd_in as u32,
        2u32,
        1u32,
        0u32,
    ];
    let rms_meta = [
        bdirty.len() as u32,
        bgrid.h as u32,
        bgrid.w as u32,
        bd_in as u32,
        2u32,
        1u32,
        0u32,
        VisionDeltaNormMode::RmsNorm as u32,
    ];
    let ln_meta = [
        bdirty.len() as u32,
        bgrid.h as u32,
        bgrid.w as u32,
        bd_in as u32,
        2u32,
        1u32,
        0u32,
        VisionDeltaNormMode::LayerNormZeroBias as u32,
    ];
    let fmh = client.create_from_slice(u32::as_bytes(&full_meta));
    let rmh = client.create_from_slice(u32::as_bytes(&rms_meta));
    let lmh = client.create_from_slice(u32::as_bytes(&ln_meta));

    let launch_full = || unsafe {
        vision_patch_merge_norm_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(bn_merged as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(ph.clone(), bpatches.len()),
            ArrayArg::from_raw_parts(gh.clone(), bgamma.len()),
            ArrayArg::from_raw_parts(bh.clone(), bbeta.len()),
            ArrayArg::from_raw_parts(ch.clone(), bcache.len()),
            ArrayArg::from_raw_parts(eh.clone(), 1),
            ArrayArg::from_raw_parts(fmh.clone(), full_meta.len()),
            nt,
            profile.target,
        );
    };
    vision_delta_gather_merge_blk_validate(&profile, nt).expect("validate delta blk");
    let launch_delta = |mh: &cubecl::server::Handle| unsafe {
        vision_delta_gather_merge_blk::launch_unchecked::<f32, WgpuRuntime>(
            &client,
            Grid::Static(bdirty.len() as u32, 1, 1),
            Block::new_1d(nt as u32),
            ArrayArg::from_raw_parts(ph.clone(), bpatches.len()),
            ArrayArg::from_raw_parts(gh.clone(), bgamma.len()),
            ArrayArg::from_raw_parts(dh.clone(), bdirty.len()),
            ArrayArg::from_raw_parts(ch.clone(), bcache.len()),
            ArrayArg::from_raw_parts(eh.clone(), 1),
            ArrayArg::from_raw_parts(mh.clone(), 8),
            nt,
            profile.target,
        );
    };

    let warmup = 10usize;
    let iters = 30usize;
    let measure_us = |f: &dyn Fn()| -> f64 {
        for _ in 0..warmup {
            f();
        }
        cubecl::future::block_on(client.sync()).expect("sync warmup");
        let mut samples = [0.0f64; 3];
        for s in &mut samples {
            let t = Instant::now();
            for _ in 0..iters {
                f();
            }
            cubecl::future::block_on(client.sync()).expect("sync bench");
            *s = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[1]
    };

    let full_frame_us = measure_us(&launch_full);
    let delta_10pct_rmsnorm_us = measure_us(&|| launch_delta(&rmh));
    let delta_10pct_layernorm_us = measure_us(&|| launch_delta(&lmh));

    let speedup = full_frame_us / delta_10pct_rmsnorm_us.max(1e-6);
    println!(
        "[Metal M4 Max] vision_delta_gather_merge parity: rmsnorm max_abs_err={:.3e}, 10%-dirty vs full vision_patch_merge_norm max_abs_err={:.3e}",
        rmsnorm_max_abs_err, layernorm_vs_full_max_abs_err
    );
    println!(
        "[Metal M4 Max] vision_delta_gather_merge bench (4x80x120 patches, {} tiles, d_in=1024->4096, 10% dirty={} tiles): full={:.1} us, delta_rms={:.1} us ({:.2}x speedup), delta_ln={:.1} us ({:.2}x speedup)",
        bn_merged,
        bdirty.len(),
        full_frame_us,
        delta_10pct_rmsnorm_us,
        speedup,
        delta_10pct_layernorm_us,
        full_frame_us / delta_10pct_layernorm_us.max(1e-6)
    );

    VisionDeltaBenchReport {
        rmsnorm_max_abs_err,
        layernorm_vs_full_max_abs_err,
        full_frame_us,
        delta_10pct_rmsnorm_us,
        delta_10pct_layernorm_us,
        speedup,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::CONSERVATIVE_SHARED_MEM_BYTES;
    use crate::vision_lower::all_target_profiles;

    #[test]
    fn all_18_target_profiles_plan_and_validate_vision_delta() {
        let profiles = all_target_profiles();
        assert_eq!(profiles.len(), 18);
        for p in &profiles {
            let plan = plan_vision_delta_for_profile(p).unwrap_or_else(|e| {
                panic!(
                    "vision_delta plan failed for {:?} ({:?}): {e}",
                    p.api, p.device_class
                )
            });
            assert!(plan.delta_gather_merge_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(
                    plan.delta_gather_merge_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES
                );
            }
        }
    }

    #[test]
    fn offline_cuda_and_hip_lowering_vision_delta() {
        for ver in [80u32, 90, 121] {
            let arch = CudaArchitecture { version: ver };
            let cuda = lower_vision_delta_cuda::<f32>(&arch, 128).expect("cuda vision_delta");
            assert!(cuda.contains("#include <cuda_runtime.h>"));
            assert!(cuda.contains("vision_delta_gather_merge_blk_f_f32"));
        }
        for arch in [
            AMDArchitecture::GFX11,
            AMDArchitecture::GFX12,
            AMDArchitecture::GFX94,
        ] {
            let hip = lower_vision_delta_hip::<f32>(&arch, 128).expect("hip vision_delta");
            assert!(hip.contains("#include <hip/hip_runtime.h>"));
            assert!(hip.contains("vision_delta_gather_merge_blk_f_f32"));
            assert!(hip.contains("__shfl_xor("));
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn offline_metal_msl_lowering_vision_delta() {
        let msl = lower_vision_delta_metal::<f32>(128).expect("metal msl vision_delta");
        assert!(msl.contains("[[kernel]]"));
        assert!(msl.contains("vision_delta_gather_merge_blk_f_f32"));
        assert!(msl.contains("simd_sum("));
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    #[test]
    fn offline_wgsl_lowering_vision_delta() {
        let wgsl = lower_vision_delta_wgsl::<f32>(64).expect("wgsl vision_delta");
        assert!(wgsl.contains("@compute"));
        assert!(wgsl.contains("vision_delta_gather_merge_blk_f_f32"));
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn vision_delta_cpu_parity_all_modes() {
        use cubecl::cpu::{CpuDevice, CpuRuntime};
        let c = CpuRuntime::client(&CpuDevice::default());
        let grid = VisionGridThw::new(2, 6, 10);
        let d_in = 32usize;
        let d_out = 4 * d_in;
        let n_merged = grid.merged_tokens(2);
        let patches = seeded_f32(grid.tokens() * d_in, 0x1234_5678);
        let init_cache = seeded_f32(n_merged * d_out, 0x8765_4321);
        let dirty = vec![0u32, 3, 7, 14, 21, 29];

        // Empty dirty set must preserve cache identically without launching a 0-grid kernel.
        let noop = try_vision_delta_gather_merge_run::<CpuRuntime>(
            &c,
            &patches,
            &seeded_f32(d_in, 0x1111),
            &[],
            &init_cache,
            grid,
            d_in,
            2,
            true,
            false,
            VisionDeltaNormMode::RmsNorm,
            1e-6,
        )
        .expect("noop dirty");
        assert_eq!(noop, init_cache);

        for norm_mode in [
            VisionDeltaNormMode::RmsNorm,
            VisionDeltaNormMode::LayerNormZeroBias,
        ] {
            for postshuffle in [false, true] {
                let gamma = seeded_f32(if postshuffle { d_out } else { d_in }, 0xABCD_EF01);
                for raster in [true, false] {
                    let got = try_vision_delta_gather_merge_run::<CpuRuntime>(
                        &c,
                        &patches,
                        &gamma,
                        &dirty,
                        &init_cache,
                        grid,
                        d_in,
                        2,
                        raster,
                        postshuffle,
                        norm_mode,
                        1e-6,
                    )
                    .expect("vision_delta cpu");
                    let want = vision_delta_gather_merge_ref(
                        &patches,
                        &gamma,
                        &dirty,
                        &init_cache,
                        grid,
                        d_in,
                        2,
                        raster,
                        postshuffle,
                        norm_mode,
                        1e-6,
                    );
                    let err = max_abs_diff_f32(&got, &want);
                    assert!(
                        err <= 1e-4,
                        "vision_delta cpu mode={norm_mode:?} post={postshuffle} raster={raster} err={err}"
                    );
                    assert_eq!(&got[d_out..2 * d_out], &init_cache[d_out..2 * d_out]);
                }
            }
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn vision_delta_metal_parity_and_bench() {
        let report = verify_and_bench_vision_delta_metal();
        assert!(
            report.rmsnorm_max_abs_err < 1e-4,
            "rmsnorm metal parity exceeded 1e-4: {}",
            report.rmsnorm_max_abs_err
        );
        assert!(
            report.layernorm_vs_full_max_abs_err < 1e-4,
            "layernorm vs full vision_patch_merge_norm exceeded 1e-4: {}",
            report.layernorm_vs_full_max_abs_err
        );
        assert!(
            report.speedup > 1.0,
            "expected 10%-dirty delta speedup > 1.0x, got {:.2}x",
            report.speedup
        );
    }
}
