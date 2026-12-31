//! Small-m decode on the device: up to `MMV_ROWS` activation rows through the matvec cores.
//!
//! A batched decode step hands the quant matvec and the dense gemv several activation rows at
//! once, and the weight is read once for all of them. Each row must come out bit-identical to
//! the same row run alone, so batching never changes a sequence's logits, and the rows together
//! must match the CPU reference within the q8_1 activation-quantization gate.
#![cfg(feature = "rocm")]

use hanzo_ml::quantized::{ggml_file::qtensor_from_ggml, GgmlDType, QMatMul, QTensor};
use hanzo_ml::rocm_backend::MMV_ROWS;
use hanzo_ml::{DType, Device, Module, Result, RocmQuantType, Tensor};

/// Deterministic bytes and values: an LCG, so a failure reproduces without a seed file.
struct Lcg(u64);
impl Lcg {
    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }
    fn unit(&mut self) -> f32 {
        (self.next_u8() as f32 - 127.5) / 64.0
    }
}

/// Every weight type the unified matvec cores wire (the qdequant test's list).
const WIRED: [GgmlDType; 26] = [
    GgmlDType::Q8_0,
    GgmlDType::Q4_0,
    GgmlDType::Q4K,
    GgmlDType::Q6K,
    GgmlDType::IQ4_XS,
    GgmlDType::TQ2_0,
    GgmlDType::Q2K,
    GgmlDType::Q3K,
    GgmlDType::Q5K,
    GgmlDType::Q4_1,
    GgmlDType::Q5_0,
    GgmlDType::Q5_1,
    GgmlDType::IQ2_XXS,
    GgmlDType::IQ2_XS,
    GgmlDType::IQ2_S,
    GgmlDType::IQ3_XXS,
    GgmlDType::IQ3_S,
    GgmlDType::IQ4_NL,
    GgmlDType::TQ1_0,
    GgmlDType::IQ1_S,
    GgmlDType::IQ1_M,
    GgmlDType::MXFP4,
    GgmlDType::ROCMFP4,
    GgmlDType::ROCMFP4_FAST,
    GgmlDType::PQ2_0,
    GgmlDType::PTQ1_0,
];

fn f32s(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

/// Same bits, or both NaN (random scale bytes decode to NaN on both paths alike).
fn identical(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// `w` applied to the first `m` rows of `x` at once equals `w` applied to each row alone. Returns
/// the first mismatch, if any.
fn rows_batch_as_alone(w: &QMatMul, x: &Tensor, what: &str) -> Result<Option<String>> {
    for m in 2..=MMV_ROWS {
        let together = f32s(&w.forward(&x.narrow(0, 0, m)?)?)?;
        let n = together.len() / m;
        for r in 0..m {
            let alone = f32s(&w.forward(&x.narrow(0, r, 1)?)?)?;
            for (j, (t, a)) in together[r * n..(r + 1) * n].iter().zip(&alone).enumerate() {
                if !identical(*t, *a) {
                    return Ok(Some(format!(
                        "{what} m={m} row {r} out {j}: batched {t} vs alone {a}"
                    )));
                }
            }
        }
    }
    Ok(None)
}

#[test]
fn every_wired_type_batches_rows_bit_identically() -> Result<()> {
    let gpu = Device::new_rocm(0)?;
    let (n, k) = (40usize, 1024usize);
    let mut rng = Lcg(0x5ca1_ab1e);
    let x: Vec<f32> = (0..MMV_ROWS * k).map(|_| rng.unit()).collect();
    let x = Tensor::from_vec(x, (MMV_ROWS, k), &gpu)?;
    let mut failures = Vec::new();
    for dtype in WIRED {
        let qt = RocmQuantType::from_ggml(dtype).expect("wired");
        let raw: Vec<u8> = (0..n * k / qt.block_elems() * qt.block_bytes())
            .map(|_| rng.next_u8())
            .collect();
        let w = QMatMul::from_qtensor(qtensor_from_ggml(dtype, &raw, vec![n, k], &gpu)?)?;
        for act in [DType::F32, DType::BF16, DType::F16] {
            failures.extend(rows_batch_as_alone(
                &w,
                &x.to_dtype(act)?,
                &format!("{dtype:?} {act:?}"),
            )?);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn small_m_matches_the_cpu() -> Result<()> {
    let gpu = Device::new_rocm(0)?;
    let (n, k) = (300usize, 2048usize);
    let mut rng = Lcg(0x0b5e_55ed);
    let w: Vec<f32> = (0..n * k).map(|_| rng.unit()).collect();
    let w = Tensor::from_vec(w, (n, k), &Device::Cpu)?;
    let x: Vec<f32> = (0..MMV_ROWS * k).map(|_| rng.unit()).collect();
    let x = Tensor::from_vec(x, (MMV_ROWS, k), &Device::Cpu)?;
    for dtype in [
        GgmlDType::Q4K,
        GgmlDType::Q6K,
        GgmlDType::Q5K,
        GgmlDType::Q8_0,
    ] {
        let q = QTensor::quantize(&w, dtype)?;
        let reference = q.dequantize(&Device::Cpu)?;
        let raw = q.data()?.to_vec();
        let wq = QMatMul::from_qtensor(qtensor_from_ggml(dtype, &raw, vec![n, k], &gpu)?)?;
        for m in [2, 3, MMV_ROWS] {
            let xm = x.narrow(0, 0, m)?;
            let want = f32s(&xm.matmul(&reference.t()?)?)?;
            let got = f32s(&wq.forward(&xm.to_device(&gpu)?)?)?;
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let err = got
                .iter()
                .zip(&want)
                .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            println!("{dtype:?} m={m}: max|d|/max|ref| {:.2e}", err / scale);
            assert!(
                err <= 1e-2 * scale,
                "{dtype:?} m={m}: {err} vs scale {scale}"
            );
        }
    }
    Ok(())
}

#[test]
fn dense_gemv_batches_rows_bit_identically_and_matches_the_cpu() -> Result<()> {
    let gpu = Device::new_rocm(0)?;
    let (n, k) = (128usize, 2048usize);
    let mut rng = Lcg(0xde75e);
    let w: Vec<f32> = (0..n * k).map(|_| rng.unit()).collect();
    let w = Tensor::from_vec(w, (n, k), &Device::Cpu)?;
    let x: Vec<f32> = (0..MMV_ROWS * k).map(|_| rng.unit()).collect();
    let x = Tensor::from_vec(x, (MMV_ROWS, k), &Device::Cpu)?;
    for dt in [DType::F32, DType::F16] {
        let wg = QMatMul::Tensor(w.to_dtype(dt)?.to_device(&gpu)?);
        let xg = x.to_dtype(dt)?.to_device(&gpu)?;
        if let Some(failure) = rows_batch_as_alone(&wg, &xg, &format!("dense {dt:?}"))? {
            panic!("{failure}");
        }
        let want = f32s(
            &x.to_dtype(dt)?
                .to_dtype(DType::F32)?
                .matmul(&w.to_dtype(dt)?.to_dtype(DType::F32)?.t()?)?,
        )?;
        let got = f32s(&wg.forward(&xg)?)?;
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let err = got
            .iter()
            .zip(&want)
            .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
        println!(
            "dense {dt:?} m={MMV_ROWS}: max|d|/max|ref| {:.2e}",
            err / scale
        );
        assert!(err <= 1e-3 * scale, "dense {dt:?}: {err} vs scale {scale}");
    }
    Ok(())
}
