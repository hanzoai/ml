//! Live Apple Silicon Metal parity and speedup verification for the native Steel
//! `simdgroup_float8x8` tiled prefill GEMM kernels (`PQ2_0` and `PTQ1_0`).
//!
//! Verifies:
//! 1. Numerical parity vs independent CPU `QTensor::dequantize` + f64 reference GEMM across
//!    arbitrary `M > 4` (`5, 8, 9, 16, 17, 33, 64, 65, 512`), tail `N` (`1, 7, 63, 65, 257`),
//!    and all three native dtypes (`F32`, `F16`, `BF16`).
//! 2. Bit-identical outputs for nonzero activation byte offsets (`.narrow`) and 3D batched inputs.
//! 3. Dispatch telemetry proving the tiled Steel kernels execute by default and toggle cleanly.
//! 4. Live M1/Apple Silicon timing comparing Steel tiled prefill vs legacy `kernel_mul_mm` and
//!    CubeCL DSL at `M = 16, 64, 512`.
#![cfg(feature = "metal")]

use hanzo_ml::quantized::dsl::{self, QkImpl};
use hanzo_ml::quantized::metal::set_metal_pq2_steel_prefill;
use hanzo_ml::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use hanzo_ml::{DType, Device, Module, Tensor};
use std::borrow::Cow;
use std::sync::Mutex;
use std::time::Instant;

static SERIAL: Mutex<()> = Mutex::new(());

fn synth_raw(dtype: GgmlDType, n: usize, k: usize, seed: u64) -> Vec<u8> {
    match dtype {
        GgmlDType::PQ2_0 => {
            let (codes, d) = hanzo_kernel::ternary::pq2_0_synth(n, k, seed);
            hanzo_kernel::ternary::pq2_0_gguf_bytes(&codes, &d, n, k)
        }
        GgmlDType::PTQ1_0 => {
            let (codes, d) = hanzo_kernel::ternary::ptq1_0_synth(n, k, seed);
            hanzo_kernel::ternary::ptq1_0_gguf_bytes(&codes, &d, n, k)
        }
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn synth_act(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((((i * 7919 + seed * 31) % 2003) as f32) / 1001.5) - 1.0)
        .collect()
}

fn dequant_gemm_oracle(
    dtype: GgmlDType,
    raw: &[u8],
    x: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let q = QTensor::new(
        QStorage::from_data(Cow::Borrowed(raw), &Device::Cpu, dtype).unwrap(),
        (n, k),
    )
    .unwrap();
    let w = q
        .dequantize(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wc = &w[c * k..(c + 1) * k];
            let acc: f64 = xr.iter().zip(wc).map(|(&a, &b)| a as f64 * b as f64).sum();
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn scale_rel(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len());
    let max_ref = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    want.iter()
        .zip(got)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / max_ref
}

fn build_mm(dev: &Device, dtype: GgmlDType, raw: &[u8], n: usize, k: usize) -> QMatMul {
    let q = QTensor::new(
        QStorage::from_data(Cow::Borrowed(raw), dev, dtype).unwrap(),
        (n, k),
    )
    .unwrap();
    QMatMul::from_qtensor(q).unwrap()
}

#[test]
fn metal_pq2_and_ptq1_tiled_prefill_parity_all_shapes_and_dtypes() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(dev) = Device::new_metal(0) else {
        eprintln!("no Metal device available; skipping");
        return;
    };

    dsl::clear_op_overrides();
    set_metal_pq2_steel_prefill(true);

    // Covers M in {5, 8, 9, 16, 17, 33, 64, 65, 512} across BM=16/32/64 and tail N/K.
    const CASES: &[(usize, usize, usize)] = &[
        (5, 1, 128),
        (5, 65, 256),
        (8, 129, 256),
        (9, 7, 384),
        (16, 63, 256),
        (17, 257, 512),
        (33, 193, 256),
        (64, 130, 384),
        (65, 321, 256),
        (512, 129, 256),
    ];

    for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
        for &(m, n, k) in CASES {
            let raw = synth_raw(dtype, n, k, (m * 97 + n * 13 + k) as u64);
            let mm = build_mm(&dev, dtype, &raw, n, k);
            let x_f32_vec = synth_act(m * k, m + n);
            let x_f32 = Tensor::from_vec(x_f32_vec.clone(), (m, k), &dev).unwrap();

            for act_dt in [DType::F32, DType::F16, DType::BF16] {
                let x = x_f32.to_dtype(act_dt).unwrap();
                let y = mm.forward(&x).unwrap();
                assert_eq!(
                    y.dtype(),
                    act_dt,
                    "{dtype:?} m={m} n={n} k={k}: output dtype must match input {act_dt:?}"
                );
                assert_eq!(y.dims(), &[m, n]);

                let x_rounded: Vec<f32> = x
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap();
                let want = dequant_gemm_oracle(dtype, &raw, &x_rounded, m, n, k);
                let got: Vec<f32> = y
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap();

                let rel = scale_rel(&want, &got);
                let tol = match act_dt {
                    DType::F32 => 5e-4,
                    DType::F16 => 2e-3,
                    DType::BF16 => 6e-3,
                    _ => unreachable!(),
                };
                assert!(
                    rel <= tol,
                    "{dtype:?} {act_dt:?} m={m} n={n} k={k}: rel={rel:.3e} > tol={tol:.1e}"
                );
            }
        }
    }
}

#[test]
fn metal_pq2_and_ptq1_tiled_prefill_offset_batch_and_dispatch_proof() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(dev) = Device::new_metal(0) else {
        return;
    };

    dsl::clear_op_overrides();
    set_metal_pq2_steel_prefill(true);
    dsl::reset_stats();

    let (n, k) = (257usize, 512usize);
    for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
        let raw = synth_raw(dtype, n, k, 777);
        let mm = build_mm(&dev, dtype, &raw, n, k);

        // Nonzero activation offset (row slice [7..24, k] into [32, k]) across F32/F16/BF16.
        let big = Tensor::from_vec(synth_act(32 * k, 11), (32, k), &dev).unwrap();
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let big_dt = big.to_dtype(dt).unwrap();
            let view = big_dt.narrow(0, 7, 17).unwrap();
            assert!(view.layout().start_offset() > 0);
            let fresh = view.contiguous().unwrap();
            let y_view = mm
                .forward(&view)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let y_fresh = mm
                .forward(&fresh)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(y_view, y_fresh, "{dtype:?} {dt:?} offset view mismatch");
        }

        // 3D batched [2, 17, k] -> [2, 17, n] matches flattened [34, k] -> [34, n].
        let x3 = Tensor::from_vec(synth_act(34 * k, 23), (2, 17, k), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let x2 = x3.reshape((34, k)).unwrap();
        let y3 = mm.forward(&x3).unwrap();
        assert_eq!(y3.dims(), &[2, 17, n]);
        let y3_v = y3
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let y2_v = mm
            .forward(&x2)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(y3_v, y2_v, "{dtype:?} 3D batch mismatch");
    }

    let st = dsl::stats();
    let has = |prefix: &str| st.dispatches.iter().any(|d| d.1.starts_with(prefix));
    assert!(
        has("pq2_0_prefill_mm_16x64x32_f32")
            && has("pq2_0_prefill_mm_16x64x32_f16")
            && has("pq2_0_prefill_mm_16x64x32_bf16")
            && has("pq2_0_prefill_mm_32x64x32_bf16"),
        "expected PQ2_0 Steel prefill dispatches, got:\n{}",
        dsl::report()
    );
    assert!(
        has("ptq1_0_prefill_mm_16x64x32_f32")
            && has("ptq1_0_prefill_mm_16x64x32_f16")
            && has("ptq1_0_prefill_mm_16x64x32_bf16")
            && has("ptq1_0_prefill_mm_32x64x32_bf16"),
        "expected PTQ1_0 Steel prefill dispatches, got:\n{}",
        dsl::report()
    );
}

fn time_mm(dev: &Device, mm: &QMatMul, x: &Tensor, iters: usize) -> f64 {
    for _ in 0..3 {
        let _ = mm.forward(x).unwrap();
    }
    dev.synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = mm.forward(x).unwrap();
    }
    dev.synchronize().unwrap();
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

#[test]
fn metal_pq2_and_ptq1_tiled_prefill_speedup_m64_and_m512() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(dev) = Device::new_metal(0) else {
        return;
    };

    let (n, k) = (9216usize, 2560usize);
    eprintln!("=== Live Apple Silicon Metal Tiled Prefill Speedup (N={n}, K={k}) ===");
    eprintln!("dtype   M     act   legacy_us  dsl_us   steel_us  vs_leg  vs_dsl  steel_TF");

    for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
        let raw = synth_raw(dtype, n, k, 42);
        let mm = build_mm(&dev, dtype, &raw, n, k);

        for &m in &[16usize, 64, 512] {
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            let iters = if m >= 512 { 10 } else { 15 };
            let x32 = Tensor::from_vec(synth_act(m * k, m), (m, k), &dev).unwrap();

            for act_dt in [DType::F32, DType::BF16] {
                let x = x32.to_dtype(act_dt).unwrap();

                let mut leg_us = f64::INFINITY;
                let mut dsl_us = f64::INFINITY;
                let mut steel_us = f64::INFINITY;
                for _pass in 0..2 {
                    // 1. Legacy kernel_mul_mm (Steel disabled, Legacy selected)
                    set_metal_pq2_steel_prefill(false);
                    match dtype {
                        GgmlDType::PQ2_0 => dsl::set_pq2_impl(QkImpl::Legacy),
                        GgmlDType::PTQ1_0 => dsl::set_ptq1_impl(QkImpl::Legacy),
                        _ => unreachable!(),
                    }
                    leg_us = leg_us.min(time_mm(&dev, &mm, &x, iters));

                    // 2. CubeCL DSL kernel (Steel disabled, DSL selected)
                    match dtype {
                        GgmlDType::PQ2_0 => dsl::set_pq2_impl(QkImpl::Dsl),
                        GgmlDType::PTQ1_0 => dsl::set_ptq1_impl(QkImpl::Dsl),
                        _ => unreachable!(),
                    }
                    dsl_us = dsl_us.min(time_mm(&dev, &mm, &x, iters));

                    // 3. Default native Metal Steel simdgroup_float8x8 tiled prefill
                    dsl::clear_op_overrides();
                    set_metal_pq2_steel_prefill(true);
                    steel_us = steel_us.min(time_mm(&dev, &mm, &x, iters));
                }
                let steel_tf = flops / (steel_us * 1e-6) / 1e12;
                let dname = if dtype == GgmlDType::PQ2_0 {
                    "PQ2_0 "
                } else {
                    "PTQ1_0"
                };
                let aname = if act_dt == DType::BF16 {
                    "bf16"
                } else {
                    "f32 "
                };
                eprintln!(
                    "{dname}  {m:<4}  {aname}  {leg_us:9.1}  {dsl_us:7.1}  {steel_us:8.1}  {:5.2}x  {:5.2}x  {:7.2}",
                    leg_us / steel_us,
                    dsl_us / steel_us,
                    steel_tf
                );
            }

            // Also verify native F16 Steel timing (no legacy/DSL F16 path exists)
            let x16 = x32.to_dtype(DType::F16).unwrap();
            dsl::clear_op_overrides();
            set_metal_pq2_steel_prefill(true);
            let f16_us = time_mm(&dev, &mm, &x16, iters);
            let f16_tf = flops / (f16_us * 1e-6) / 1e12;
            let dname = if dtype == GgmlDType::PQ2_0 {
                "PQ2_0 "
            } else {
                "PTQ1_0"
            };
            eprintln!(
                "{dname}  {m:<4}  f16         n/a      n/a  {f16_us:8.1}     n/a     n/a  {:7.2}",
                f16_tf
            );
        }
    }

    dsl::clear_op_overrides();
    set_metal_pq2_steel_prefill(true);
}
