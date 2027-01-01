//! Wave 12 18-target validation, offline CUDA/HIP/Metal-MSL/WGSL lowering, CPU & live M4 Max
//! Metal parity (`cosine >= 0.9995`, `max_abs_err < 1.5e-2`, `clean_drift = 0.00e0`), and
//! standalone `Q8_0` KV-Pack + Global-KV SDPA microbenchmarks for [`crate::vision_delta_q8_kv`].

use super::*;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision::VisionGridThw;
#[cfg(feature = "metal")]
use crate::vision_delta_sdpa_f16::try_vision_delta_sdpa_global_f16_handles;
#[cfg(feature = "metal")]
use crate::vision_delta_window_sdpa::try_vision_delta_window_sdpa_global_handles;
use crate::vision_delta_window_sdpa::{
    vision_delta_window_sdpa_ref, VisionDeltaWindowSdpaConfig, VisionDeltaWindowSdpaIoMode,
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
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 { 1.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

#[test]
fn pack_kv_q8_roundtrip_and_compression() {
    let kv = seeded_f32(252 * 16 * 64, 0xA8_001, 1.5);
    let packed = pack_kv_q8(&kv, 252, 16, 64);
    assert_eq!(packed.len(), kv_q8_total_words(252, 16, 64));
    let (q_ratio, tot_ratio) = kv_q8_compression_vs_f32(64);
    assert!((q_ratio - 4.0).abs() < 1e-9 && tot_ratio > 3.76);
    let deq = dequant_kv_q8(&packed, 252, 16, 64);
    assert_eq!(deq.len(), kv.len());
    assert!(cosine_sim(&kv, &deq) >= 0.9999);
    assert!(max_abs_diff(&kv, &deq) < 1.5e-2);

    // Odd head_dim tail check
    let kv_odd = seeded_f32(12 * 4 * 37, 0xB8_002, 0.9);
    let p_odd = pack_kv_q8(&kv_odd, 12, 4, 37);
    let d_odd = dequant_kv_q8(&p_odd, 12, 4, 37);
    assert!(cosine_sim(&kv_odd, &d_odd) >= 0.9998);
    assert!(max_abs_diff(&kv_odd, &d_odd) < 1.0e-2);
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_q8_kv() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for p in &profiles {
        for max_d in [64usize, 128usize] {
            let plan = plan_vision_delta_q8_kv_for_profile(p, max_d)
                .unwrap_or_else(|e| panic!("q8_kv plan failed on {:?} max_d={max_d}: {e}", p.device_class));
            for spec in [&plan.kv_pack_q8_spec, &plan.mrope_qkv_q8_spec, &plan.global_sdpa_q8_spec] {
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
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_q8_kv() {
    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        let cu_p = lower_vision_delta_kv_pack_q8_cuda::<f32>(&arch, 128).expect("cu q8 pack");
        assert!(cu_p.contains("#include <cuda_runtime.h>") && cu_p.contains("vision_delta_kv_pack_q8_blk"));
        assert!(lower_vision_delta_mrope_qkv_q8_cuda::<f32>(&arch, 128).expect("cu mrope q8").contains("vision_delta_mrope_qkv_q8_blk"));
        for max_d in [64usize, 128usize] {
            let cu_s = lower_vision_delta_sdpa_global_q8_kv_cuda::<f32>(&arch, max_d, 256).expect("cu q8 sdpa");
            assert!(cu_s.contains("vision_delta_sdpa_global_q8_kv_blk"));
        }
    }
    for arch in [AMDArchitecture::GFX11, AMDArchitecture::GFX12, AMDArchitecture::GFX94] {
        let hip_p = lower_vision_delta_kv_pack_q8_hip::<f32>(&arch, 64).expect("hip q8 pack");
        assert!(hip_p.contains("#include <hip/hip_runtime.h>") && hip_p.contains("vision_delta_kv_pack_q8_blk"));
        assert!(lower_vision_delta_mrope_qkv_q8_hip::<f32>(&arch, 64).expect("hip mrope q8").contains("vision_delta_mrope_qkv_q8_blk"));
        for max_d in [64usize, 128usize] {
            let hip_s = lower_vision_delta_sdpa_global_q8_kv_hip::<f32>(&arch, max_d, 256).expect("hip q8 sdpa");
            assert!(hip_s.contains("vision_delta_sdpa_global_q8_kv_blk"));
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_q8_kv() {
    let msl_p = lower_vision_delta_kv_pack_q8_metal::<f32>(128).expect("msl q8 pack");
    assert!(msl_p.contains("[[kernel]]") && msl_p.contains("simd_max(") && msl_p.contains("simd_shuffle_xor("));
    let msl_m = lower_vision_delta_mrope_qkv_q8_metal::<f32>(128).expect("msl mrope q8");
    assert!(msl_m.contains("[[kernel]]") && msl_m.contains("vision_delta_mrope_qkv_q8_blk"));
    for max_d in [64usize, 128usize] {
        let msl_s = lower_vision_delta_sdpa_global_q8_kv_metal::<f32>(max_d, 128).expect("msl q8 sdpa");
        assert!(msl_s.contains("[[kernel]]"));
        assert!(msl_s.contains("simdgroup_half8x8"), "Q8 SDPA Metal MSL must emit simdgroup_half8x8!");
        assert!(msl_s.contains("simdgroup_float8x8"), "Q8 SDPA Metal MSL must accumulate in simdgroup_float8x8!");
        assert!(msl_s.contains("simdgroup_multiply_accumulate("));
        assert!(msl_s.contains("simd_max(") && msl_s.contains("simd_sum("));
    }
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_q8_kv() {
    let wg_p = lower_vision_delta_kv_pack_q8_wgsl::<f32>(64).expect("wgsl q8 pack");
    assert!(wg_p.contains("@compute"));
    assert!(lower_vision_delta_mrope_qkv_q8_wgsl::<f32>(64).expect("wgsl mrope q8").contains("@compute"));
    for max_d in [64usize, 128usize] {
        let wg_s = lower_vision_delta_sdpa_global_q8_kv_wgsl::<f32>(max_d, 64).expect("wgsl q8 sdpa");
        assert!(wg_s.contains("@compute"));
    }
}

#[cfg(any(feature = "cpu", feature = "metal"))]
fn check_kv_pack_q8_parity<R: Runtime>(client: &ComputeClient<R>, d: usize) {
    let (n_tiles, unit, n_kv_heads) = (36usize, 4usize, 4usize);
    let n_full = n_tiles * unit;
    let dirty = [0u32, 3, 11, 24, 35];
    let k0 = seeded_f32(n_full * n_kv_heads * d, 0x101 + d as u64, 0.9);
    let v0 = seeded_f32(n_full * n_kv_heads * d, 0x202 + d as u64, 0.9);
    let k0_q8 = pack_kv_q8(&k0, n_full, n_kv_heads, d);
    let v0_q8 = pack_kv_q8(&v0, n_full, n_kv_heads, d);

    // FullInScatterFull mode
    let k1 = seeded_f32(n_full * n_kv_heads * d, 0x303 + d as u64, 1.1);
    let v1 = seeded_f32(n_full * n_kv_heads * d, 0x404 + d as u64, 1.1);
    let (gk, gv) = try_vision_delta_kv_pack_q8_run::<R>(
        client, &k1, &v1, &dirty, &k0_q8, &v0_q8, n_full, n_kv_heads, d, unit,
        VisionDeltaQ8KvPackIoMode::FullInScatterFull,
    ).expect("pack q8 run");
    let (rk, rv) = vision_delta_kv_pack_q8_ref(
        &k1, &v1, &dirty, &k0_q8, &v0_q8, n_full, n_kv_heads, d, unit,
        VisionDeltaQ8KvPackIoMode::FullInScatterFull,
    );
    let (gk_f, rk_f) = (dequant_kv_q8(&gk, n_full, n_kv_heads, d), dequant_kv_q8(&rk, n_full, n_kv_heads, d));
    let (gv_f, rv_f) = (dequant_kv_q8(&gv, n_full, n_kv_heads, d), dequant_kv_q8(&rv, n_full, n_kv_heads, d));
    assert!(max_abs_diff(&gk_f, &rk_f) < 1e-4 && max_abs_diff(&gv_f, &rv_f) < 1e-4);

    // Check clean tokens untouched bit-exact (0.00e0 drift)
    let mut is_dirty = vec![false; n_tiles];
    for &t in &dirty { is_dirty[t as usize] = true; }
    let (dq, ds) = (kv_q8_d_qwords(d), kv_q8_d_swords(d));
    let soff = n_full * n_kv_heads * dq;
    for t in 0..n_tiles {
        if !is_dirty[t] {
            for sub in 0..unit {
                let tok = t * unit + sub;
                for h in 0..n_kv_heads {
                    let row = tok * n_kv_heads + h;
                    assert_eq!(&gk[row * dq..(row + 1) * dq], &k0_q8[row * dq..(row + 1) * dq]);
                    assert_eq!(&gv[row * dq..(row + 1) * dq], &v0_q8[row * dq..(row + 1) * dq]);
                    assert_eq!(&gk[soff + row * ds..soff + (row + 1) * ds], &k0_q8[soff + row * ds..soff + (row + 1) * ds]);
                    assert_eq!(&gv[soff + row * ds..soff + (row + 1) * ds], &v0_q8[soff + row * ds..soff + (row + 1) * ds]);
                }
            }
        }
    }

    // CompactInScatterFull mode
    let k_c = seeded_f32(dirty.len() * unit * n_kv_heads * d, 0x505 + d as u64, 0.8);
    let v_c = seeded_f32(dirty.len() * unit * n_kv_heads * d, 0x606 + d as u64, 0.8);
    let (gkc, gvc) = try_vision_delta_kv_pack_q8_run::<R>(
        client, &k_c, &v_c, &dirty, &k0_q8, &v0_q8, n_full, n_kv_heads, d, unit,
        VisionDeltaQ8KvPackIoMode::CompactInScatterFull,
    ).expect("pack q8 compact");
    let (rkc, rvc) = vision_delta_kv_pack_q8_ref(
        &k_c, &v_c, &dirty, &k0_q8, &v0_q8, n_full, n_kv_heads, d, unit,
        VisionDeltaQ8KvPackIoMode::CompactInScatterFull,
    );
    assert!(max_abs_diff(&dequant_kv_q8(&gkc, n_full, n_kv_heads, d), &dequant_kv_q8(&rkc, n_full, n_kv_heads, d)) < 1e-4);
    assert!(max_abs_diff(&dequant_kv_q8(&gvc, n_full, n_kv_heads, d), &dequant_kv_q8(&rvc, n_full, n_kv_heads, d)) < 1e-4);
}

#[cfg(any(feature = "cpu", feature = "metal"))]
fn check_sdpa_global_q8_parity<R: Runtime>(
    client: &ComputeClient<R>,
    grid: VisionGridThw,
    nh: usize,
    nkv: usize,
    d: usize,
    dirty: &[u32],
) -> (f64, f32, f32, f32) {
    let n_full = grid.tokens();
    let q = seeded_f32(n_full * nh * d, 0x11A0 + d as u64, 0.7);
    let k = seeded_f32(n_full * nkv * d, 0x22B0 + d as u64, 0.7);
    let v = seeded_f32(n_full * nkv * d, 0x33C0 + d as u64, 0.7);
    let init_out = seeded_f32(n_full * nh * d, 0x44D0 + d as u64, 0.5);
    let k_q8 = pack_kv_q8(&k, n_full, nkv, d);
    let v_q8 = pack_kv_q8(&v, n_full, nkv, d);
    let cfg = VisionDeltaWindowSdpaConfig::full_frame(nh, nkv, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull);

    let got = try_vision_delta_sdpa_global_q8_kv_run::<R>(client, &q, &k_q8, &v_q8, dirty, Some(&init_out), grid, &cfg)
        .expect("sdpa global q8 run");
    let ref_fp32 = vision_delta_window_sdpa_ref(&q, &k, &v, dirty, Some(&init_out), grid, &cfg);
    let ref_q8 = vision_delta_sdpa_global_q8_kv_ref(&q, &k_q8, &v_q8, dirty, Some(&init_out), grid, &cfg);

    let n_tiles = grid.merged_tokens(2);
    let mut is_dirty = vec![false; n_tiles];
    for &t in dirty { is_dirty[t as usize] = true; }
    let tile_stride = 4 * nh * d;
    let (mut dirty_got, mut dirty_ref_fp32) = (Vec::new(), Vec::new());
    let (mut max_fp32_err, mut max_q8_err, mut clean_drift) = (0.0f32, 0.0f32, 0.0f32);
    for t in 0..n_tiles {
        let st = t * tile_stride;
        if is_dirty[t] {
            dirty_got.extend_from_slice(&got[st..st + tile_stride]);
            dirty_ref_fp32.extend_from_slice(&ref_fp32[st..st + tile_stride]);
            max_fp32_err = max_fp32_err.max(max_abs_diff(&got[st..st + tile_stride], &ref_fp32[st..st + tile_stride]));
            max_q8_err = max_q8_err.max(max_abs_diff(&got[st..st + tile_stride], &ref_q8[st..st + tile_stride]));
        } else {
            clean_drift = clean_drift.max(max_abs_diff(&got[st..st + tile_stride], &init_out[st..st + tile_stride]));
        }
    }
    let cos = cosine_sim(&dirty_got, &dirty_ref_fp32);
    assert!(
        cos >= 0.9995 && max_fp32_err < 1.5e-2 && max_q8_err < 2e-3 && clean_drift == 0.0,
        "Q8 global SDPA (d={d}, nh={nh}, nkv={nkv}) failed: cos={cos:.6}, fp32_err={max_fp32_err:.3e}, q8_err={max_q8_err:.3e}, clean={clean_drift:.2e}"
    );
    (cos, max_fp32_err, max_q8_err, clean_drift)
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_q8_kv_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    check_kv_pack_q8_parity::<CpuRuntime>(&c, 64);
    check_kv_pack_q8_parity::<CpuRuntime>(&c, 96);
    let grid = VisionGridThw::new(1, 14, 18); // 63 tiles = 252 tokens (ragged!)
    let dirty = [0u32, 7, 19, 31, 45, 62];
    check_sdpa_global_q8_parity::<CpuRuntime>(&c, grid, 4, 2, 64, &dirty);
    check_sdpa_global_q8_parity::<CpuRuntime>(&c, grid, 4, 4, 96, &dirty);
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_q8_kv_metal_parity_and_microbench() {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());

    // 1. Live Metal parity for dirty-only Q8 KV packer (d=32, 64, 96, 128)
    for d in [32usize, 64, 96, 128] {
        check_kv_pack_q8_parity::<WgpuRuntime>(&client, d);
    }

    // 2. Live Metal parity for Global Q8_0 SDPA (ragged 252p & partial multi-WG 52t, GQA & MHA, d=32,64,96,128)
    let ragged_grid = VisionGridThw::new(1, 14, 18); // 63 tiles = 252 tokens (252 % 32 == 28!)
    let dirty_19: Vec<u32> = (0..63u32).step_by(3).take(19).collect();
    let dirty_52: Vec<u32> = (0..63u32).filter(|&i| i % 6 != 0).collect(); // 52 tiles = 208 queries -> 7 WGs with partial tail!
    let (c32, e32, q32, cd32) = check_sdpa_global_q8_parity::<WgpuRuntime>(&client, ragged_grid, 4, 2, 32, &dirty_19);
    let (c64, e64, q64, cd64) = check_sdpa_global_q8_parity::<WgpuRuntime>(&client, ragged_grid, 12, 12, 64, &dirty_19);
    let (c64w, e64w, q64w, cd64w) = check_sdpa_global_q8_parity::<WgpuRuntime>(&client, ragged_grid, 12, 12, 64, &dirty_52);
    let (c96, e96, q96, cd96) = check_sdpa_global_q8_parity::<WgpuRuntime>(&client, ragged_grid, 4, 4, 96, &dirty_19);
    let (c128, e128, q128, cd128) = check_sdpa_global_q8_parity::<WgpuRuntime>(&client, ragged_grid, 4, 2, 128, &dirty_19);
    println!(
        "\n[Metal M4 Max] vision_delta_sdpa_global_q8_kv parity vs FP32 oracle (ragged 252p): d32=(cos={c32:.6}, err={e32:.2e}, q8={q32:.2e}), d64=(cos={c64:.6}, err={e64:.2e}, q8={q64:.2e}), d64_52t=(cos={c64w:.6}, err={e64w:.2e}, q8={q64w:.2e}), d96=(cos={c96:.6}, err={e96:.2e}, q8={q96:.2e}), d128=(cos={c128:.6}, err={e128:.2e}, q8={q128:.2e}), clean_drift={:.2e}",
        cd32.max(cd64).max(cd64w).max(cd96).max(cd128)
    );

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

    // 3. Standalone Global SDPA Microbench: Wave 9/10 F32 vs Wave 11 F16-TC vs Wave 12 Q8_0-KV-TC!
    println!("\n### [Metal M4 Max] Wave 12 Q8_0 Global-KV SDPA Microbench (5% dirty): F32 vs Wave 11 F16-KV vs Wave 12 Q8_0-KV");
    println!("| Shape (5% dirty) | Pack Q8 (ms) | W9 F32 (ms) | W11 F16-KV (ms) | W12 Q8_0-KV (ms) | vs F32 | vs W11 | Eff. TF/s |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (label, grid, nh, d, iters) in [
        ("Zen 6 640x360 (20t/1,600p, 12H)", VisionGridThw::new(1, 32, 50), 12usize, 64usize, 20usize),
        ("Zen 6 720p (46t/3,680p, 12H)", VisionGridThw::new(1, 46, 80), 12, 64, 10),
        ("Zen 6 1080p (102t/8,160p, 12H)", VisionGridThw::new(1, 68, 120), 12, 64, 6),
        ("Zen 7 640x360 (20t/1,600p, 16H)", VisionGridThw::new(1, 32, 50), 16, 64, 20),
        ("Zen 7 720p (46t/3,680p, 16H)", VisionGridThw::new(1, 46, 80), 16, 64, 10),
        ("Zen 7 1080p (102t/8,160p, 16H)", VisionGridThw::new(1, 68, 120), 16, 64, 6),
    ] {
        let (nt_tot, nf) = (grid.merged_tokens(2), grid.tokens());
        let nd = (nt_tot * 5 / 100).max(1);
        let step = (nt_tot / nd).max(1);
        let dirty: Vec<u32> = (0..nd).map(|i| ((i * step) % nt_tot) as u32).collect();
        let (len, q8_w) = (nf * nh * d, kv_q8_total_words(nf, nh, d));
        let qh = client.create_from_slice(f32::as_bytes(&vec![0.1f32; len]));
        let kh = client.create_from_slice(f32::as_bytes(&vec![0.1f32; len]));
        let vh = client.create_from_slice(f32::as_bytes(&vec![0.1f32; len]));
        let kf16 = client.create_from_slice(u32::as_bytes(&vec![0x2E66_2E66u32; len / 2]));
        let vf16 = client.create_from_slice(u32::as_bytes(&vec![0x2E66_2E66u32; len / 2]));
        let kq8 = client.create_from_slice(u32::as_bytes(&vec![0x2020_2020u32; q8_w]));
        let vq8 = client.create_from_slice(u32::as_bytes(&vec![0x2020_2020u32; q8_w]));
        let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; len]));
        let dh = client.create_from_slice(u32::as_bytes(&dirty));
        let sh = client.create_from_slice(f32::as_bytes(&[1.0f32 / (d as f32).sqrt()]));
        let gm = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
        let gmh = client.create_from_slice(u32::as_bytes(&gm));
        let pm = pack_kv_q8_meta(nd, nf, nh, d, 4, VisionDeltaQ8KvPackIoMode::FullInScatterFull);
        let pmh = client.create_from_slice(u32::as_bytes(&pm));

        let pack_ms = measure_us(&|| {
            try_vision_delta_kv_pack_q8_handles::<WgpuRuntime>(&client, &kh, &vh, len, &dh, nd, nd, &kq8, &vq8, q8_w, &pmh, nh, 4).unwrap();
        }, 5, 50) / 1e3;
        let f32_ms = measure_us(&|| {
            try_vision_delta_window_sdpa_global_handles::<WgpuRuntime>(&client, &qh, len, &kh, &vh, len, &dh, nd, nd, &oh, len, &sh, &gmh, nh, d).unwrap();
        }, 2, iters) / 1e3;
        let f16_ms = measure_us(&|| {
            try_vision_delta_sdpa_global_f16_handles::<WgpuRuntime>(&client, &qh, len, &kf16, &vf16, len / 2, &dh, nd, nd, &oh, len, &sh, &gmh, nh, d).unwrap();
        }, 2, iters) / 1e3;
        let q8_ms = measure_us(&|| {
            try_vision_delta_sdpa_global_q8_kv_handles::<WgpuRuntime>(&client, &qh, len, &kq8, &vq8, q8_w, &dh, nd, nd, &oh, len, &sh, &gmh, nh, d).unwrap();
        }, 2, iters) / 1e3;
        let flops = 4.0 * (nd * 4) as f64 * nf as f64 * nh as f64 * d as f64;
        println!(
            "| {label} | {pack_ms:.3} | {f32_ms:.3} | {f16_ms:.3} | **{q8_ms:.3}** | **{:.2}x** | **{:.2}x** | {:.2} |",
            f32_ms / q8_ms.max(1e-6), f16_ms / q8_ms.max(1e-6), flops / (q8_ms * 1e9)
        );
    }
}
