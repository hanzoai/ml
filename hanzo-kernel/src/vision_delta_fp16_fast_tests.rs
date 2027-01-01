//! Wave 11 18-target validation, offline CUDA/HIP/Metal-MSL/WGSL lowering (`simdgroup_half8x8`
//! verification!), CPU & live M4 Max Metal parity (`< 2e-3` FP16 mixed-precision parity, `0.00e0`
//! clean-token drift), and standalone Global SDPA + MLP Tensor-Core microbenchmarks for
//! [`crate::vision_delta_fp16_fast`].

use super::*;
#[cfg(feature = "metal")]
use crate::target::TargetProfile;
use crate::target::{CONSERVATIVE_SHARED_MEM_BYTES, WEBGPU_MIN_SHARED_MEM_BYTES};
use crate::vision::{VisionGridThw, VisionMRoPEConfig};
#[cfg(feature = "metal")]
use crate::vision_delta_mlp::{
    try_vision_delta_down_scatter_handles, try_vision_delta_ln_up_act_handles,
};
use crate::vision_delta_mlp::{
    VisionDeltaMlpActMode, VisionDeltaMlpConfig, VisionDeltaMlpIoMode, VisionDeltaMlpNormMode,
    VisionDeltaMlpTile,
};
use crate::vision_delta_mlp_quant::{
    pack_weights_quant, vision_delta_down_scatter_quant_ref, vision_delta_ln_up_act_quant_ref,
    VisionDeltaMlpQuantFormat,
};
#[cfg(feature = "metal")]
use crate::vision_delta_mlp_quant::{
    try_vision_delta_down_scatter_quant_handles, try_vision_delta_ln_up_act_quant_handles,
};
use crate::vision_delta_mrope::{VisionDeltaMRoPEFreqBank, VisionDeltaMRoPEIoMode};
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

#[test]
fn pack_kv_f16_roundtrip_and_compression() {
    let kv = seeded_f32(252 * 16 * 64, 0xA11CE, 1.5);
    let packed = pack_kv_f16(&kv, 252, 16, 64);
    assert_eq!(packed.len() * 4 * 2, kv.len() * 4);
    let deq = dequant_kv_f16(&packed, 252, 16, 64);
    assert_eq!(deq.len(), kv.len());
    for (&o, &d) in kv.iter().zip(&deq) {
        assert_eq!(d.to_bits(), half::f16::from_f32(o).to_f32().to_bits());
    }
    // Odd head_dim tail check
    let kv_odd = seeded_f32(12 * 4 * 33, 0xB0B, 0.8);
    let p_odd = pack_kv_f16(&kv_odd, 12, 4, 33);
    let d_odd = dequant_kv_f16(&p_odd, 12, 4, 33);
    assert!(max_abs_diff(&kv_odd, &d_odd) < 1e-3);
}

#[test]
fn all_18_target_profiles_plan_and_validate_vision_delta_fp16_fast() {
    let profiles = all_target_profiles();
    assert_eq!(profiles.len(), 18);
    for p in &profiles {
        for max_d in [64usize, 128usize] {
            let sdpa_plan = plan_vision_delta_sdpa_f16_for_profile(p, max_d)
                .unwrap_or_else(|e| panic!("sdpa_f16 plan failed on {:?} max_d={max_d}: {e}", p.device_class));
            for spec in [
                &sdpa_plan.mrope_qkv_f16_spec,
                &sdpa_plan.window_sdpa_f16_spec,
                &sdpa_plan.global_sdpa_f16_spec,
            ] {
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
        for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
            for &(n_tok, dm, df, gated) in &[
                (80usize, 768usize, 3072usize, false),
                (408, 768, 3072, false),
                (80, 1024, 4096, true),
                (184, 1024, 4096, true),
                (408, 1024, 4096, true),
            ] {
                let mlp_plan = plan_vision_delta_mlp_fp16_tc_for_profile(p, fmt, n_tok, dm, df, gated)
                    .unwrap_or_else(|e| panic!("mlp_tc {:?} failed on {:?}: {e}", fmt, p.device_class));
                assert!(mlp_plan.ln_up_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
                assert!(mlp_plan.down_spec.shared_bytes < WEBGPU_MIN_SHARED_MEM_BYTES);
                assert!(mlp_plan.ln_up_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
                assert!(mlp_plan.down_spec.shared_bytes <= p.memory.safe_shared_memory_bytes);
            }
        }
    }
}

#[test]
fn offline_cuda_and_hip_lowering_vision_delta_fp16_fast() {
    let gelu_t = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };
    let swig_t = VisionDeltaMlpTile { bm: 32, bn: 32, nt: 128 };
    let down_t = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };

    for ver in [80u32, 90, 121] {
        let arch = CudaArchitecture { version: ver };
        assert!(lower_vision_delta_mrope_qkv_f16_cuda::<f32>(&arch, 128).expect("cu mrope").contains("vision_delta_mrope_qkv_f16_blk"));
        assert!(lower_vision_delta_sdpa_global_f16_cuda::<f32>(&arch, 64, 256).expect("cu glob").contains("vision_delta_sdpa_global_f16_blk"));
        assert!(lower_vision_delta_window_sdpa_f16_cuda::<f32>(&arch, 64, 64).expect("cu win").contains("vision_delta_window_sdpa_f16_blk"));
        for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
            assert!(lower_vision_delta_ln_up_act_tc_cuda::<f32>(&arch, fmt, gelu_t, false).expect("cu up g").contains("#include <cuda_runtime.h>"));
            assert!(lower_vision_delta_ln_up_act_tc_cuda::<f32>(&arch, fmt, swig_t, true).expect("cu up s").contains("_tc_blk_swiglu_"));
            assert!(lower_vision_delta_down_scatter_tc_cuda::<f32>(&arch, fmt, down_t).expect("cu dn").contains("_tc_blk_f_f32"));
        }
    }
    for arch in [AMDArchitecture::GFX11, AMDArchitecture::GFX12, AMDArchitecture::GFX94] {
        assert!(lower_vision_delta_mrope_qkv_f16_hip::<f32>(&arch, 128).expect("hip mrope").contains("#include <hip/hip_runtime.h>"));
        assert!(lower_vision_delta_sdpa_global_f16_hip::<f32>(&arch, 64, 256).expect("hip glob").contains("vision_delta_sdpa_global_f16_blk"));
        assert!(lower_vision_delta_window_sdpa_f16_hip::<f32>(&arch, 64, 64).expect("hip win").contains("vision_delta_window_sdpa_f16_blk"));
        for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
            assert!(lower_vision_delta_ln_up_act_tc_hip::<f32>(&arch, fmt, gelu_t, false).expect("hip up g").contains("__shfl_xor("));
            assert!(lower_vision_delta_ln_up_act_tc_hip::<f32>(&arch, fmt, swig_t, true).expect("hip up s").contains("_tc_blk_swiglu_"));
            assert!(lower_vision_delta_down_scatter_tc_hip::<f32>(&arch, fmt, down_t).expect("hip dn").contains("_tc_blk_f_f32"));
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn offline_metal_msl_lowering_vision_delta_fp16_fast() {
    let msl_mr = lower_vision_delta_mrope_qkv_f16_metal::<f32>(128).expect("msl mrope");
    assert!(msl_mr.contains("[[kernel]]") && msl_mr.contains("vision_delta_mrope_qkv_f16_blk"));

    for (max_d, nt) in [(64usize, 128usize), (64usize, 256usize), (128usize, 128usize)] {
        let msl_g = lower_vision_delta_sdpa_global_f16_metal::<f32>(max_d, nt).expect("msl glob f16");
        assert!(msl_g.contains("[[kernel]]"));
        assert!(msl_g.contains("simdgroup_half8x8"), "global SDPA Metal MSL must emit simdgroup_half8x8!");
        assert!(msl_g.contains("simdgroup_float8x8"), "global SDPA Metal MSL must accumulate in simdgroup_float8x8!");
        assert!(msl_g.contains("simdgroup_multiply_accumulate("));
        assert!(msl_g.contains("simd_max(") && msl_g.contains("simd_sum("));
    }
    let msl_w = lower_vision_delta_window_sdpa_f16_metal::<f32>(64, 64).expect("msl win f16");
    assert!(msl_w.contains("[[kernel]]") && msl_w.contains("simd_sum("));

    let bm32_g = VisionDeltaMlpTile { bm: 32, bn: 64, nt: 128 };
    let bm32_s = VisionDeltaMlpTile { bm: 32, bn: 32, nt: 128 };
    for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
        let msl_u = lower_vision_delta_ln_up_act_tc_metal::<f32>(fmt, bm32_g, false).expect("msl up g");
        assert!(msl_u.contains("simdgroup_half8x8"), "MLP up {:?} must emit simdgroup_half8x8!", fmt);
        assert!(msl_u.contains("simdgroup_float8x8") && msl_u.contains("simdgroup_multiply_accumulate("));

        let msl_s = lower_vision_delta_ln_up_act_tc_metal::<f32>(fmt, bm32_s, true).expect("msl up s");
        assert!(msl_s.contains("simdgroup_half8x8") && msl_s.contains("simdgroup_float8x8"));

        let msl_d = lower_vision_delta_down_scatter_tc_metal::<f32>(fmt, bm32_g).expect("msl dn");
        assert!(msl_d.contains("simdgroup_half8x8") && msl_d.contains("simdgroup_float8x8"));
    }
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[test]
fn offline_wgsl_lowering_vision_delta_fp16_fast() {
    assert!(lower_vision_delta_mrope_qkv_f16_wgsl::<f32>(64).expect("wgsl mrope").contains("@compute"));
    assert!(lower_vision_delta_sdpa_global_f16_wgsl::<f32>(64, 64).expect("wgsl glob").contains("@compute"));
    assert!(lower_vision_delta_window_sdpa_f16_wgsl::<f32>(64, 64).expect("wgsl win").contains("@compute"));
    let wg_g = VisionDeltaMlpTile { bm: 16, bn: 32, nt: 64 };
    let wg_s = VisionDeltaMlpTile { bm: 16, bn: 16, nt: 64 };
    for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
        assert!(lower_vision_delta_ln_up_act_tc_wgsl::<f32>(fmt, wg_g, false).expect("wgsl up g").contains("@compute"));
        assert!(lower_vision_delta_ln_up_act_tc_wgsl::<f32>(fmt, wg_s, true).expect("wgsl up s").contains("@compute"));
        assert!(lower_vision_delta_down_scatter_tc_wgsl::<f32>(fmt, wg_g).expect("wgsl dn").contains("@compute"));
    }
}

#[cfg(any(feature = "cpu", feature = "metal"))]
fn check_sdpa_f16_parity<R: Runtime>(
    client: &ComputeClient<R>,
    grid: VisionGridThw,
    nh: usize,
    nkv: usize,
    d: usize,
    dirty: &[u32],
    is_global: bool,
    tol: f32,
) -> (f32, f32) {
    let n_full = grid.tokens();
    let q = seeded_f32(n_full * nh * d, 0x1100 + d as u64, 0.7);
    let k = seeded_f32(n_full * nkv * d, 0x2200 + d as u64, 0.7);
    let v = seeded_f32(n_full * nkv * d, 0x3300 + d as u64, 0.7);
    let init_out = seeded_f32(n_full * nh * d, 0x4400 + d as u64, 0.5);
    let k_f16 = pack_kv_f16(&k, n_full, nkv, d);
    let v_f16 = pack_kv_f16(&v, n_full, nkv, d);
    let cfg = if is_global {
        VisionDeltaWindowSdpaConfig::full_frame(nh, nkv, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull)
    } else {
        VisionDeltaWindowSdpaConfig::window_8x8(nh, nkv, d, VisionDeltaWindowSdpaIoMode::ScatterFull)
    };
    let got = try_vision_delta_sdpa_f16_run::<R>(client, &q, &k_f16, &v_f16, dirty, Some(&init_out), grid, &cfg, is_global)
        .expect("sdpa f16 run");
    let ref_f32 = vision_delta_window_sdpa_ref(&q, &k, &v, dirty, Some(&init_out), grid, &cfg);
    let n_tiles = grid.merged_tokens(2);
    let mut is_dirty = vec![false; n_tiles];
    for &t in dirty { is_dirty[t as usize] = true; }
    let (mut d_err, mut c_drift) = (0.0f32, 0.0f32);
    let tile_stride = 4 * nh * d;
    for t in 0..n_tiles {
        let st = t * tile_stride;
        let diff = max_abs_diff(&got[st..st + tile_stride], &ref_f32[st..st + tile_stride]);
        if is_dirty[t] { d_err = d_err.max(diff); } else { c_drift = c_drift.max(diff); }
    }
    assert!(d_err < tol && c_drift == 0.0, "sdpa f16 (global={is_global}, d={d}) failed: dirty_err={d_err:.3e}, clean_drift={c_drift:.2e}");
    (d_err, c_drift)
}

#[cfg(any(feature = "cpu", feature = "metal"))]
fn check_mrope_qkv_f16_parity<R: Runtime>(client: &ComputeClient<R>, interleaved: bool) {
    let grid = VisionGridThw::new(1, 14, 18);
    let (nh, d, m) = (4usize, 64usize, 2usize);
    let n_full = grid.tokens();
    let dirty = [0u32, 5, 13, 27, 42, 62];
    let mut rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], m, 10_000.0);
    rope_cfg.interleaved_pairs = interleaved;
    let bank = VisionDeltaMRoPEFreqBank::from_config(&rope_cfg);
    let x = seeded_f32(n_full * nh * d, 0x5555, 0.8);
    let init_q = seeded_f32(n_full * nh * d, 0x6666, 0.3);
    let init_k = pack_kv_f16(&seeded_f32(n_full * nh * d, 0x7777, 0.3), n_full, nh, d);
    let init_v = pack_kv_f16(&seeded_f32(n_full * nh * d, 0x8888, 0.3), n_full, nh, d);
    let (ref_q, ref_k, ref_v) = vision_delta_mrope_qkv_f16_ref(
        &x, &dirty, Some(&init_q), Some(&init_k), Some(&init_v), grid, nh, nh, &rope_cfg, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0,
    );
    let meta = bank.pack_meta(dirty.len(), grid, nh, nh, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
    let xh = client.create_from_slice(f32::as_bytes(&x));
    let dh = client.create_from_slice(u32::as_bytes(&dirty));
    let ifh = client.create_from_slice(f32::as_bytes(&bank.inv_freq));
    let qh = client.create_from_slice(f32::as_bytes(&init_q));
    let kh = client.create_from_slice(u32::as_bytes(&init_k));
    let vh = client.create_from_slice(u32::as_bytes(&init_v));
    let mh = client.create_from_slice(u32::as_bytes(&meta));
    try_vision_delta_mrope_qkv_f16_handles::<R>(
        client, &xh, x.len(), &dh, dirty.len(), &ifh, bank.inv_freq.len(), &qh, &kh, &vh, init_k.len(), &mh, meta.len(), m, nh,
    ).expect("mrope_qkv_f16");
    let got_q = f32::from_bytes(&client.read_one_unchecked(qh)).to_vec();
    let got_k = u32::from_bytes(&client.read_one_unchecked(kh)).to_vec();
    let got_v = u32::from_bytes(&client.read_one_unchecked(vh)).to_vec();
    assert!(max_abs_diff(&got_q, &ref_q) < 1e-5);
    assert!(max_abs_diff(&dequant_kv_f16(&got_k, n_full, nh, d), &dequant_kv_f16(&ref_k, n_full, nh, d)) < 2e-3);
    assert_eq!(got_v, ref_v, "packed V_f16 must be bit-exact IEEE-754 RNE!");
}

#[cfg(feature = "cpu")]
#[test]
fn vision_delta_fp16_fast_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    check_mrope_qkv_f16_parity::<CpuRuntime>(&c, false);
    check_mrope_qkv_f16_parity::<CpuRuntime>(&c, true);
    let grid = VisionGridThw::new(1, 14, 18);
    let dirty = [0u32, 7, 19, 31, 45, 62];
    check_sdpa_f16_parity::<CpuRuntime>(&c, grid, 4, 2, 64, &dirty, true, 1e-3);
    check_sdpa_f16_parity::<CpuRuntime>(&c, grid, 4, 4, 64, &dirty, false, 1e-3);
    // MLP TC CPU parity
    for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
        let cfg = VisionDeltaMlpConfig {
            d_model: 64, d_ff: 128, tile_unit: 4, eps: 1e-6, residual_scale: 1.0,
            norm_mode: VisionDeltaMlpNormMode::RmsNorm, act_mode: VisionDeltaMlpActMode::SwiGlu,
            io_mode: VisionDeltaMlpIoMode::ScatterFull, has_norm_bias: false, has_up_bias: true, has_down_bias: true,
        };
        let x = seeded_f32(10 * 4 * 64, 0x91, 0.7);
        let g = seeded_f32(64, 0x92, 0.8);
        let wu = pack_weights_quant(&seeded_f32(256 * 64, 0x93, 0.05), 256, 64, fmt);
        let bu = seeded_f32(256, 0x94, 0.05);
        let wd = pack_weights_quant(&seeded_f32(64 * 128, 0x95, 0.05), 64, 128, fmt);
        let bd = seeded_f32(64, 0x96, 0.05);
        let d_idx = [1u32, 4, 8];
        let gh = try_vision_delta_ln_up_act_tc_run::<CpuRuntime>(&c, fmt, &x, &g, None, &wu, Some(&bu), &d_idx, d_idx.len(), &cfg).unwrap();
        let rh = vision_delta_ln_up_act_quant_ref(fmt, &x, &g, None, &wu, Some(&bu), &d_idx, d_idx.len(), &cfg);
        assert!(max_abs_diff(&gh, &rh) < 1e-5);
        let gy = try_vision_delta_down_scatter_tc_run::<CpuRuntime>(&c, fmt, &gh, &wd, Some(&bd), &d_idx, d_idx.len(), &x, &cfg).unwrap();
        let ry = vision_delta_down_scatter_quant_ref(fmt, &rh, &wd, Some(&bd), &d_idx, d_idx.len(), &x, &cfg);
        assert!(max_abs_diff(&gy, &ry) < 1e-5);
    }
}

#[cfg(feature = "metal")]
#[test]
fn vision_delta_fp16_fast_metal_parity_and_microbench() {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use std::time::Instant;

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);

    // 1. Live M4 Max Metal parity across M-RoPE QKV F16, Global F16-TC SDPA (d=32,64,96,128 + ragged n_full=252), Window F16 SDPA, and F16/Q4_0 TC MLP!
    check_mrope_qkv_f16_parity::<WgpuRuntime>(&client, false);
    check_mrope_qkv_f16_parity::<WgpuRuntime>(&client, true);

    let ragged_grid = VisionGridThw::new(1, 14, 18); // 63 tiles = 252 patches (252 % 32 == 28!)
    let dirty_19: Vec<u32> = (0..63u32).step_by(3).take(19).collect(); // 19 tiles (nt=128)
    let dirty_53: Vec<u32> = (0..63u32).filter(|&i| i % 6 != 0).collect(); // 52 tiles -> triggers nt=256 (16 tiles/WG) with partial 4th WG!
    let (e32, c32) = check_sdpa_f16_parity::<WgpuRuntime>(&client, ragged_grid, 4, 2, 32, &dirty_19, true, 1.5e-3);
    let (e64, c64) = check_sdpa_f16_parity::<WgpuRuntime>(&client, ragged_grid, 12, 12, 64, &dirty_19, true, 1.5e-3);
    let (e64_256, c64_256) = check_sdpa_f16_parity::<WgpuRuntime>(&client, ragged_grid, 12, 12, 64, &dirty_53, true, 1.5e-3);
    let (e96, c96) = check_sdpa_f16_parity::<WgpuRuntime>(&client, ragged_grid, 4, 4, 96, &dirty_19, true, 1.5e-3);
    let (e128, c128) = check_sdpa_f16_parity::<WgpuRuntime>(&client, ragged_grid, 4, 2, 128, &dirty_19, true, 1.5e-3);
    let (ew64, cw64) = check_sdpa_f16_parity::<WgpuRuntime>(&client, ragged_grid, 12, 12, 64, &dirty_19, false, 1e-3);
    println!(
        "[Metal M4 Max] vision_delta_sdpa_f16 parity (ragged 252p): d32={e32:.2e}, d64_128={e64:.2e}, d64_256={e64_256:.2e}, d96={e96:.2e}, d128={e128:.2e}, win64={ew64:.2e}, clean_drift={:.2e}",
        c32.max(c64).max(c64_256).max(c96).max(c128).max(cw64)
    );

    // MLP simdgroup_half8x8 parity (both BM=64 & BM=16/32 tail cases, GELU & SwiGLU, F16 & Q4_0)
    let dirty_25: Vec<u32> = (0..100u32).step_by(4).collect(); // 25 tiles = 100 tokens -> triggers BM=64 with partial 2nd tile (36 tokens)!
    for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
        for (label, cfg) in [
            ("Zen6 GELU BM64", VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
            ("Zen7 SwiGLU BM64", VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
            ("Odd tail 99->205", VisionDeltaMlpConfig {
                d_model: 99, d_ff: 205, tile_unit: 4, eps: 1e-6, residual_scale: 1.0,
                norm_mode: VisionDeltaMlpNormMode::LayerNorm, act_mode: VisionDeltaMlpActMode::GeluExact,
                io_mode: VisionDeltaMlpIoMode::ScatterFull, has_norm_bias: true, has_up_bias: true, has_down_bias: true,
            }),
        ] {
            let (dm, df, gated) = (cfg.d_model, cfg.d_ff, cfg.act_mode.is_gated());
            let w_rows = if gated { 2 * df } else { df };
            let x = seeded_f32(100 * 4 * dm, 0xE1, 0.5);
            let g = seeded_f32(dm, 0xE2, 0.8);
            let be = seeded_f32(dm, 0xE3, 0.1);
            let wu = pack_weights_quant(&seeded_f32(w_rows * dm, 0xE4, 0.35 / (dm as f32).sqrt()), w_rows, dm, fmt);
            let bu = seeded_f32(w_rows, 0xE5, 0.05);
            let wd = pack_weights_quant(&seeded_f32(dm * df, 0xE6, 0.35 / (df as f32).sqrt()), dm, df, fmt);
            let bd = seeded_f32(dm, 0xE7, 0.05);
            let gh = try_vision_delta_ln_up_act_tc_run::<WgpuRuntime>(&client, fmt, &x, &g, cfg.has_norm_bias.then_some(&be[..]), &wu, cfg.has_up_bias.then_some(&bu[..]), &dirty_25, dirty_25.len(), &cfg).unwrap();
            let rh = vision_delta_ln_up_act_quant_ref(fmt, &x, &g, cfg.has_norm_bias.then_some(&be[..]), &wu, cfg.has_up_bias.then_some(&bu[..]), &dirty_25, dirty_25.len(), &cfg);
            let up_err = max_abs_diff(&gh, &rh);
            let gy = try_vision_delta_down_scatter_tc_run::<WgpuRuntime>(&client, fmt, &gh, &wd, cfg.has_down_bias.then_some(&bd[..]), &dirty_25, dirty_25.len(), &x, &cfg).unwrap();
            let ry = vision_delta_down_scatter_quant_ref(fmt, &rh, &wd, cfg.has_down_bias.then_some(&bd[..]), &dirty_25, dirty_25.len(), &x, &cfg);
            let mut clean_drift = 0.0f32;
            for t in 0..100usize {
                if t % 4 != 0 {
                    let st = t * 4 * dm;
                    clean_drift = clean_drift.max(max_abs_diff(&gy[st..st + 4 * dm], &x[st..st + 4 * dm]));
                }
            }
            let dn_err = max_abs_diff(&gy, &ry);
            assert!(up_err < 2e-3 && dn_err < 2e-3 && clean_drift == 0.0, "Metal TC {:?} {label} failed: up={up_err:.2e}, dn={dn_err:.2e}, clean={clean_drift:.2e}", fmt);
        }
        println!("[Metal M4 Max] vision_delta_mlp_tc ({}, simdgroup_half8x8) parity PASS (< 2e-3, 0.00e0 clean drift)", fmt.label());
    }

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

    // 2. Microbenchmark A: Global SDPA (Wave 9/10 F32 vs Wave 11 F16 simdgroup_half8x8)
    println!("\n### [Metal M4 Max] Wave 11 Global SDPA Microbench: Wave 9/10 F32 vs Wave 11 Packed-F16 `simdgroup_half8x8`");
    println!("| Shape (5% dirty) | Wave 9/10 F32 (ms) | Wave 11 F16-TC (ms) | Speedup | Eff. TFLOP/s |");
    println!("|---|---:|---:|---:|---:|");
    for (label, grid, nh, d, iters) in [
        ("Zen 6 640x360 (20t/1,600p, 12H)", VisionGridThw::new(1, 32, 50), 12usize, 64usize, 20usize),
        ("Zen 6 1080p (102t/8,160p, 12H)", VisionGridThw::new(1, 68, 120), 12, 64, 5),
        ("Zen 7 640x360 (20t/1,600p, 16H)", VisionGridThw::new(1, 32, 50), 16, 64, 20),
        ("Zen 7 1080p (102t/8,160p, 16H)", VisionGridThw::new(1, 68, 120), 16, 64, 5),
    ] {
        let (nt_tot, nf) = (grid.merged_tokens(2), grid.tokens());
        let nd = (nt_tot * 5 / 100).max(1);
        let step = (nt_tot / nd).max(1);
        let dirty: Vec<u32> = (0..nd).map(|i| ((i * step) % nt_tot) as u32).collect();
        let len = nf * nh * d;
        let qh = client.create_from_slice(f32::as_bytes(&vec![0.1f32; len]));
        let kh = client.create_from_slice(f32::as_bytes(&vec![0.1f32; len]));
        let vh = client.create_from_slice(f32::as_bytes(&vec![0.1f32; len]));
        let kf16 = client.create_from_slice(u32::as_bytes(&vec![0x2E66_2E66u32; len / 2]));
        let vf16 = client.create_from_slice(u32::as_bytes(&vec![0x2E66_2E66u32; len / 2]));
        let oh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; len]));
        let dh = client.create_from_slice(u32::as_bytes(&dirty));
        let sh = client.create_from_slice(f32::as_bytes(&[1.0f32 / (d as f32).sqrt()]));
        let gm = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
        let gmh = client.create_from_slice(u32::as_bytes(&gm));

        let f32_ms = measure_us(&|| {
            try_vision_delta_window_sdpa_global_handles::<WgpuRuntime>(&client, &qh, len, &kh, &vh, len, &dh, nd, nd, &oh, len, &sh, &gmh, nh, d).unwrap();
        }, 2, iters) / 1e3;
        let f16_ms = measure_us(&|| {
            try_vision_delta_sdpa_global_f16_handles::<WgpuRuntime>(&client, &qh, len, &kf16, &vf16, len / 2, &dh, nd, nd, &oh, len, &sh, &gmh, nh, d).unwrap();
        }, 2, iters) / 1e3;
        let flops = 4.0 * (nd * 4) as f64 * nf as f64 * nh as f64 * d as f64;
        println!("| {label} | {f32_ms:.3} | **{f16_ms:.3}** | **{:.2}x** | {:.2} TF/s |", f32_ms / f16_ms.max(1e-6), flops / (f16_ms * 1e9));
        let _ = plan_vision_delta_sdpa_f16_for_profile(&profile, 64).unwrap();
    }

    // 3. Microbenchmark B: Sparse MLP (Wave 9 F32 vs Wave 10 float8x8 vs Wave 11 half8x8 TC)
    println!("\n### [Metal M4 Max] Wave 11 Sparse MLP Microbench: Wave 9 `F32` vs Wave 10 `float8x8` vs Wave 11 `simdgroup_half8x8`");
    println!("| Shape (5% dirty) | Variant | Up+Act (us) | Down+Scat (us) | Total (us) | TFLOP/s | vs W9 | vs W10 |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for (label, cfg, n_tiles, iters) in [
        ("Zen 6 640x360 (80t)", VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull), 400usize, 30usize),
        ("Zen 7 640x360 (80t)", VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull), 400, 20),
        ("Zen 7 1080p (408t)", VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull), 2040, 12),
    ] {
        let (nf, nd) = (n_tiles * 4, (n_tiles * 5 / 100).max(1));
        let step = (n_tiles / nd).max(1);
        let dirty: Vec<u32> = (0..nd).map(|i| ((i * step) % n_tiles) as u32).collect();
        let (dm, df, gated) = (cfg.d_model, cfg.d_ff, cfg.act_mode.is_gated());
        let w_rows = if gated { 2 * df } else { df };
        let (gamma, beta, b_up) = (vec![1.0f32; dm], vec![0.0f32; dm], vec![0.0f32; w_rows]);
        let (nb, boff, poff) = cfg.pack_norm_bias(&gamma, cfg.has_norm_bias.then_some(&beta[..]), cfg.has_up_bias.then_some(&b_up[..]));
        let (wu_f32, wd_f32) = (seeded_f32(w_rows * dm, 0x51, 0.02), seeded_f32(dm * df, 0x52, 0.02));
        let xh = client.create_from_slice(f32::as_bytes(&vec![0.15f32; nf * dm]));
        let nbh = client.create_from_slice(f32::as_bytes(&nb));
        let bdh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; dm]));
        let hh = client.create_from_slice(f32::as_bytes(&vec![0.0f32; nd * 4 * df]));
        let dh = client.create_from_slice(u32::as_bytes(&dirty));
        let eph = client.create_from_slice(f32::as_bytes(&[cfg.eps]));
        let rsh = client.create_from_slice(f32::as_bytes(&[cfg.residual_scale]));
        let upm = client.create_from_slice(u32::as_bytes(&cfg.pack_ln_up_meta(nd, boff, poff)));
        let dnm = client.create_from_slice(u32::as_bytes(&cfg.pack_down_meta(nd)));
        let wu32 = client.create_from_slice(f32::as_bytes(&wu_f32));
        let wd32 = client.create_from_slice(f32::as_bytes(&wd_f32));
        let flops = 2.0 * (nd * 4) as f64 * (w_rows * dm + dm * df) as f64;

        let w9_u = measure_us(&|| try_vision_delta_ln_up_act_handles::<WgpuRuntime>(&client, &xh, nf * dm, &nbh, nb.len(), &wu32, w_rows * dm, &dh, nd, &hh, nd * 4 * df, &eph, &upm, df, 4, gated).unwrap(), 2, iters);
        let w9_d = measure_us(&|| try_vision_delta_down_scatter_handles::<WgpuRuntime>(&client, &hh, nd * 4 * df, &wd32, dm * df, &bdh, dm, &dh, nd, &xh, nf * dm, &rsh, &dnm, dm, 4).unwrap(), 2, iters);
        let w9 = w9_u + w9_d;
        println!("| {label} | Wave 9 F32 | {w9_u:.1} | {w9_d:.1} | {w9:.1} | {:.2} | 1.00x | - |", flops / (w9 * 1e6));

        for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
            let (wuq, wdq) = (pack_weights_quant(&wu_f32, w_rows, dm, fmt), pack_weights_quant(&wd_f32, dm, df, fmt));
            let (wuh, wdh) = (client.create_from_slice(u32::as_bytes(&wuq)), client.create_from_slice(u32::as_bytes(&wdq)));
            let w10_u = measure_us(&|| try_vision_delta_ln_up_act_quant_handles::<WgpuRuntime>(&client, fmt, &xh, nf * dm, &nbh, nb.len(), &wuh, wuq.len(), &dh, nd, &hh, nd * 4 * df, &eph, &upm, df, 4, gated).unwrap(), 2, iters);
            let w10_d = measure_us(&|| try_vision_delta_down_scatter_quant_handles::<WgpuRuntime>(&client, fmt, &hh, nd * 4 * df, &wdh, wdq.len(), &bdh, dm, &dh, nd, &xh, nf * dm, &rsh, &dnm, dm, 4).unwrap(), 2, iters);
            let w10 = w10_u + w10_d;
            println!("| {label} | Wave 10 {} (f8x8) | {w10_u:.1} | {w10_d:.1} | {w10:.1} | {:.2} | {:.2}x | 1.00x |", fmt.label(), flops / (w10 * 1e6), w9 / w10);

            let w11_u = measure_us(&|| try_vision_delta_ln_up_act_tc_handles::<WgpuRuntime>(&client, fmt, &xh, nf * dm, &nbh, nb.len(), &wuh, wuq.len(), &dh, nd, &hh, nd * 4 * df, &eph, &upm, df, 4, gated).unwrap(), 2, iters);
            let w11_d = measure_us(&|| try_vision_delta_down_scatter_tc_handles::<WgpuRuntime>(&client, fmt, &hh, nd * 4 * df, &wdh, wdq.len(), &bdh, dm, &dh, nd, &xh, nf * dm, &rsh, &dnm, dm, 4).unwrap(), 2, iters);
            let w11 = w11_u + w11_d;
            println!("| {label} | **Wave 11 {}-TC (h8x8)** | **{w11_u:.1}** | **{w11_d:.1}** | **{w11:.1}** | **{:.2}** | **{:.2}x** | **{:.2}x** |", fmt.label(), flops / (w11 * 1e6), w9 / w11, w10 / w11);
        }
    }
}
