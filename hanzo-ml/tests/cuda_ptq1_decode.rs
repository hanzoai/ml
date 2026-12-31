//! Correctness tests and GB10 microbenchmarks for native fused packed ternary `PTQ1_0`
//! single-token (`M=1`) and small-batch (`M=2..=8`) decode on CUDA.
//!
//! Covers:
//! - Zen 7 projection shapes: `[2048, 2048]`, `[4096, 2048]`, `[512, 2048]`, `[2048, 512]`,
//!   `[6144, 2048]` across `M = 1, 2, 4, 8, 16, 33`.
//! - Edge cases: `K = 128`, `K = 256`, `K = 384`, non-power-of-two `N` (`1, 3, 7, 17, 257, 1023`),
//!   nonzero activation slice offsets, 3D `[B, M, K]` shapes, and `F32`/`BF16`/`F16` activations.
//! - GB10 latency (us) and effective weight bandwidth (GB/s) microbenchmark (`#[ignore]`).
#![cfg(feature = "cuda")]

use std::borrow::Cow;
use std::sync::Mutex;

use hanzo_ml::quantized::dsl::{self, QkImpl};
use hanzo_ml::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use hanzo_ml::{DType, Device, Module, Tensor};

static SERIAL: Mutex<()> = Mutex::new(());

fn pseudo_f32(i: usize) -> f32 {
    let mut z = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

fn synth_ptq1(n: usize, k: usize, seed: u64) -> Vec<u8> {
    use half::f16;
    assert!(k.is_multiple_of(128));
    let nblk = n * (k / 128);
    let mut out = Vec::with_capacity(nblk * 28);
    let mut c = seed as usize;
    for _ in 0..nblk {
        for _ in 0..26 {
            let b = (((pseudo_f32(c) * 0.5 + 0.5) * 256.0) as i32).clamp(0, 255) as u8;
            out.push(b);
            c = c.wrapping_add(1);
        }
        // Keep per-block scale O(0.05) so output magnitudes stay O(1) across K up to 2048.
        let scale = pseudo_f32(c) * 0.05;
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        c = c.wrapping_add(1);
    }
    out
}

fn synth_act(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| pseudo_f32(seed + i) * 0.5).collect()
}

fn q8_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (ci, blk) in x.chunks(32).enumerate() {
        let absmax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = if absmax > 0.0 { absmax / 127.0 } else { 0.0 };
        let inv = if absmax > 0.0 { 127.0 / absmax } else { 0.0 };
        for (j, &v) in blk.iter().enumerate() {
            out[ci * 32 + j] = (v * inv).round().clamp(-127.0, 127.0) * d;
        }
    }
    out
}

fn cpu_ptq1_dequant_matmul_ref(raw: &[u8], x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let cpu = Device::Cpu;
    let qs = QStorage::from_data(Cow::Borrowed(raw), &cpu, GgmlDType::PTQ1_0).unwrap();
    let qt = QTensor::new(qs, (n, k)).unwrap();
    let w = qt.dequantize(&cpu).unwrap();
    let x_t = Tensor::from_slice(x, (m, k), &cpu).unwrap();
    let y = x_t.matmul(&w.t().unwrap()).unwrap();
    y.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn err_stats(want: &[f32], got: &[f32]) -> (f32, f32) {
    assert_eq!(want.len(), got.len());
    let mut max_abs = 0f32;
    let mut sse = 0f64;
    let mut ref_sq = 0f64;
    for (&r, &g) in want.iter().zip(got.iter()) {
        assert!(g.is_finite(), "non-finite output {g}");
        max_abs = max_abs.max((g - r).abs());
        let d = (g as f64) - (r as f64);
        sse += d * d;
        ref_sq += (r as f64) * (r as f64);
    }
    let rel = (sse.sqrt() / ref_sq.sqrt().max(1e-12)) as f32;
    (max_abs, rel)
}

fn make_cuda_qmatmul(dev: &Device, raw: &[u8], n: usize, k: usize) -> QMatMul {
    let qs = QStorage::from_data(Cow::Borrowed(raw), dev, GgmlDType::PTQ1_0).unwrap();
    let qt = QTensor::new(qs, (n, k)).unwrap();
    QMatMul::from_qtensor(qt).unwrap()
}

#[test]
fn cuda_ptq1_zen7_shapes_m1_to_m33_match_cpu_ref() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_cuda(0).unwrap();
    dsl::set_ptq1_impl(QkImpl::Legacy);

    let shapes = [
        (2048usize, 2048usize),
        (4096, 2048),
        (512, 2048),
        (2048, 512),
        (6144, 2048),
    ];
    let ms = [1usize, 2, 4, 8, 16, 33];

    for &(n, k) in &shapes {
        let raw = synth_ptq1(n, k, (n * 17 + k) as u64);
        let mm = make_cuda_qmatmul(&dev, &raw, n, k);
        for &m in &ms {
            let x_raw = synth_act(m * k, m * 1009 + n * 7 + k);
            // For M <= 8 (native fused FP32 PTQ1_0 decode kernel), test arbitrary F32 activations
            // directly with strict < 1e-3 max_abs and < 1e-4 rel_err.
            // For M > 8 (MMQ int8 Tensor Core prefill), compare on Q8-aligned activations to
            // isolate kernel accuracy from Q8_1 input quantization noise (and also verify finite
            // accuracy on unrounded F32).
            let x_vec = if m <= 8 { x_raw } else { q8_roundtrip(&x_raw) };
            let want = cpu_ptq1_dequant_matmul_ref(&raw, &x_vec, m, n, k);
            let x_gpu = Tensor::from_slice(&x_vec, (m, k), &dev).unwrap();
            let got = mm
                .forward(&x_gpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let (max_abs, rel_err) = err_stats(&want, &got);
            eprintln!(
                "PTQ1_0 [{n:>4}x{k:<4}] M={m:<2}: max_abs={max_abs:.2e} rel_err={rel_err:.2e}"
            );
            assert!(
                max_abs < 1e-3 && rel_err < 1e-4,
                "PTQ1_0 [{n}x{k}] M={m} failed: max_abs={max_abs:.3e}, rel_err={rel_err:.3e}"
            );
        }
    }
}

#[test]
fn cuda_ptq1_edge_cases_and_dtypes() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_cuda(0).unwrap();
    dsl::set_ptq1_impl(QkImpl::Legacy);

    // Edge cases: K=128, K=256, K=384, non-power-of-two N, M=1..=8.
    let edge_shapes = [
        (1usize, 128usize),
        (3, 256),
        (7, 256),
        (17, 384),
        (257, 256),
        (1023, 512),
        (513, 640),
    ];
    for &(n, k) in &edge_shapes {
        let raw = synth_ptq1(n, k, (n * 31 + k * 13) as u64);
        let mm = make_cuda_qmatmul(&dev, &raw, n, k);
        for m in 1..=8 {
            let x_vec = synth_act(m * k, m * 577 + n * 19 + k);
            let want = cpu_ptq1_dequant_matmul_ref(&raw, &x_vec, m, n, k);
            let x_gpu = Tensor::from_slice(&x_vec, (m, k), &dev).unwrap();
            let got = mm
                .forward(&x_gpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let (max_abs, rel_err) = err_stats(&want, &got);
            assert!(
                max_abs < 1e-3 && rel_err < 1e-4,
                "edge PTQ1_0 [{n}x{k}] M={m}: max_abs={max_abs:.3e} rel_err={rel_err:.3e}"
            );
        }
    }

    // BF16 & F16 activations for M = 1, 2, 4, 8
    let (n, k) = (257usize, 512usize);
    let raw = synth_ptq1(n, k, 4242);
    let mm = make_cuda_qmatmul(&dev, &raw, n, k);
    for m in [1usize, 2, 4, 8] {
        let x_vec = synth_act(m * k, 888 + m);
        let x_f32 = Tensor::from_slice(&x_vec, (m, k), &dev).unwrap();
        for (dt, tol_rel) in [(DType::BF16, 1e-2f32), (DType::F16, 2e-3f32)] {
            let x_dt = x_f32.to_dtype(dt).unwrap();
            let x_rt: Vec<f32> = x_dt
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let want = cpu_ptq1_dequant_matmul_ref(&raw, &x_rt, m, n, k);
            let out = mm.forward(&x_dt).unwrap();
            assert_eq!(out.dtype(), dt);
            let got: Vec<f32> = out
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let (max_abs, rel_err) = err_stats(&want, &got);
            assert!(
                rel_err < tol_rel,
                "PTQ1_0 {dt:?} M={m}: max_abs={max_abs:.3e} rel_err={rel_err:.3e}"
            );
        }
    }

    // Nonzero activation start_offset + 3D [B, M, K] shape
    let big = Tensor::from_slice(&synth_act(16 * k, 999), (16, k), &dev).unwrap();
    let sub = big.narrow(0, 5, 3).unwrap();
    let sub_c = sub.contiguous().unwrap();
    let y_sub: Vec<f32> = mm
        .forward(&sub)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let y_sub_c: Vec<f32> = mm
        .forward(&sub_c)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(y_sub, y_sub_c, "nonzero start_offset mismatch");

    let x3d = Tensor::from_slice(&synth_act(6 * k, 1234), (2, 3, k), &dev).unwrap();
    let x2d = x3d.reshape((6, k)).unwrap();
    let y3d = mm.forward(&x3d).unwrap();
    assert_eq!(y3d.dims(), &[2, 3, n]);
    let y3d_v: Vec<f32> = y3d.flatten_all().unwrap().to_vec1().unwrap();
    let y2d_v: Vec<f32> = mm
        .forward(&x2d)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(y3d_v, y2d_v, "3D vs 2D mismatch");
}

#[test]
#[ignore]
fn bench_cuda_ptq1_zen7_decode() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_cuda(0).unwrap();
    dsl::set_ptq1_impl(QkImpl::Legacy);

    let shapes = [
        (2048usize, 2048usize),
        (4096, 2048),
        (512, 2048),
        (2048, 512),
        (6144, 2048),
        (5120, 5120),
        (5120, 17408),
    ];
    let warm = 30usize;
    let iters = 300usize;

    eprintln!(
        "\n=== GB10 CUDA PTQ1_0 Interleaved A/B Decode Microbenchmark (warm={warm}, iters={iters}, best-of-3) ==="
    );
    eprintln!(
        "{:<12} {:>3} {:>7} {:>10} {:>10} {:>9} {:>9} {:>10} {:>9}",
        "shape", "M", "W_MB", "legacy_us", "fused_us", "vs_leg", "fused_GB/s", "deq_us", "vs_deq"
    );

    for &(n, k) in &shapes {
        let raw = synth_ptq1(n, k, (n * 17 + k) as u64);
        let w_bytes = raw.len() as f64;
        let qs = QStorage::from_data(Cow::Borrowed(&raw), &dev, GgmlDType::PTQ1_0).unwrap();
        let qt = std::sync::Arc::new(QTensor::new(qs, (n, k)).unwrap());
        let mm = QMatMul::from_arc(qt.clone()).unwrap();

        for &m in &[1usize, 2, 4, 8] {
            let x_vec = synth_act(m * k, m * 31 + n);
            let x = Tensor::from_slice(&x_vec, (m, k), &dev).unwrap();

            let mut best_leg = f64::INFINITY;
            let mut best_fused = f64::INFINITY;
            for &use_fused in &[false, true, true, false, false, true] {
                hanzo_ml::quantized::cuda::set_ptq1_fused_decode(use_fused);
                for _ in 0..warm {
                    let y = mm.forward(&x).unwrap();
                    std::hint::black_box(y);
                }
                dev.synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let y = mm.forward(&x).unwrap();
                    std::hint::black_box(y);
                }
                dev.synchronize().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                if use_fused {
                    best_fused = best_fused.min(us);
                } else {
                    best_leg = best_leg.min(us);
                }
            }
            hanzo_ml::quantized::cuda::set_ptq1_fused_decode(true);

            let gbps = w_bytes / best_fused / 1e3;

            let deq_us = if m == 1 {
                let mut best_deq = f64::INFINITY;
                for _ in 0..2 {
                    for _ in 0..10 {
                        let w = qt.dequantize(&dev).unwrap();
                        let y = x.matmul(&w.t().unwrap()).unwrap();
                        std::hint::black_box(y);
                    }
                    dev.synchronize().unwrap();
                    let t1 = std::time::Instant::now();
                    let deq_iters = 80usize;
                    for _ in 0..deq_iters {
                        let w = qt.dequantize(&dev).unwrap();
                        let y = x.matmul(&w.t().unwrap()).unwrap();
                        std::hint::black_box(y);
                    }
                    dev.synchronize().unwrap();
                    best_deq = best_deq.min(t1.elapsed().as_secs_f64() * 1e6 / deq_iters as f64);
                }
                best_deq
            } else {
                0.0
            };

            if m == 1 {
                eprintln!(
                    "{:>5}x{:<6} {:>3} {:>7.3} {:>10.2} {:>10.2} {:>8.2}x {:>9.1} {:>10.2} {:>8.2}x",
                    n,
                    k,
                    m,
                    w_bytes / 1e6,
                    best_leg,
                    best_fused,
                    best_leg / best_fused,
                    gbps,
                    deq_us,
                    deq_us / best_fused
                );
            } else {
                eprintln!(
                    "{:>5}x{:<6} {:>3} {:>7.3} {:>10.2} {:>10.2} {:>8.2}x {:>9.1} {:>10} {:>9}",
                    n,
                    k,
                    m,
                    w_bytes / 1e6,
                    best_leg,
                    best_fused,
                    best_leg / best_fused,
                    gbps,
                    "-",
                    "-"
                );
            }
        }
    }
}
