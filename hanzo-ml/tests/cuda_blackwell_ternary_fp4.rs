//! End-to-end CUDA qualification for native Blackwell SM120a/SM121a packed ternary
//! (`PQ2_0` 2.125 bpw & `PTQ1_0` 1.750 bpw) -> register-local FP4 block-scaled Tensor Core MMA
//! (`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`) inside `hanzo-ml::quantized::fast_mmq`.
#![cfg(feature = "cuda")]

use std::borrow::Cow;

use hanzo_ml::quantized::fast_mmq;
use hanzo_ml::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use hanzo_ml::{DType, Device, Module, Tensor};

fn act(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 7919) % 2003) as f32 / 1001.5) - 1.0)
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-30)
}

#[test]
fn cuda_blackwell_ternary_fp4_mma_pq2_and_ptq1() {
    let dev = Device::new_cuda(0).expect("CUDA device 0");
    if !fast_mmq::blackwell_ternary_fp4_compiled() {
        eprintln!("Skipping Blackwell SM120a/SM121a FP4 MMA test: not compiled for this GPU arch");
        return;
    }

    let shapes = [(64usize, 256usize, 512usize), (128, 512, 1024)];
    for &(m, n, k) in &shapes {
        let xv = act(m * k);
        let x32 = Tensor::from_vec(xv.clone(), (m, k), &dev).unwrap();
        let xbf16 = x32.to_dtype(DType::BF16).unwrap();

        // 1. PQ2_0 (2.125 bpw)
        let (codes, d) = hanzo_kernel::ternary::pq2_0_synth(n, k, (m * 17 + n * 3 + k) as u64);
        let raw_pq2 = hanzo_kernel::ternary::pq2_0_gguf_bytes(&codes, &d, n, k);
        let qt_pq2 = QTensor::new(
            QStorage::from_data(Cow::Borrowed(&raw_pq2), &dev, GgmlDType::PQ2_0).unwrap(),
            (n, k),
        )
        .unwrap();
        let mm_pq2 = QMatMul::from_qtensor(qt_pq2).unwrap();
        let want_pq2 = hanzo_kernel::ternary::pq2_0_gguf_gemm_ref(&raw_pq2, &xv, m, n, k);

        fast_mmq::set_blackwell_ternary_fp4(Some(true));
        let got_pq2_f32: Vec<f32> = mm_pq2
            .forward(&x32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let got_pq2_bf16: Vec<f32> = mm_pq2
            .forward(&xbf16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        fast_mmq::set_blackwell_ternary_fp4(None);

        let cos_pq2_f32 = cosine(&want_pq2, &got_pq2_f32);
        let cos_pq2_bf16 = cosine(&want_pq2, &got_pq2_bf16);
        eprintln!(
            "Blackwell FP4 MMA PQ2_0  ({m}x{n}x{k}): cos_f32={cos_pq2_f32:.6} cos_bf16={cos_pq2_bf16:.6}"
        );
        assert!(cos_pq2_f32 > 0.990, "PQ2_0 f32 cos={cos_pq2_f32}");
        assert!(cos_pq2_bf16 > 0.990, "PQ2_0 bf16 cos={cos_pq2_bf16}");

        // 2. PTQ1_0 (1.750 bpw)
        let (tcodes, td) = hanzo_kernel::ternary::ptq1_0_synth(n, k, (m * 29 + n * 5 + k) as u64);
        let raw_ptq1 = hanzo_kernel::ternary::ptq1_0_gguf_bytes(&tcodes, &td, n, k);
        let qt_ptq1 = QTensor::new(
            QStorage::from_data(Cow::Borrowed(&raw_ptq1), &dev, GgmlDType::PTQ1_0).unwrap(),
            (n, k),
        )
        .unwrap();
        let mm_ptq1 = QMatMul::from_qtensor(qt_ptq1).unwrap();
        let want_ptq1 = hanzo_kernel::ternary::ptq1_0_gguf_gemm_ref(&raw_ptq1, &xv, m, n, k);

        fast_mmq::set_blackwell_ternary_fp4(Some(true));
        let got_ptq1_f32: Vec<f32> = mm_ptq1
            .forward(&x32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let got_ptq1_bf16: Vec<f32> = mm_ptq1
            .forward(&xbf16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        fast_mmq::set_blackwell_ternary_fp4(None);

        let cos_ptq1_f32 = cosine(&want_ptq1, &got_ptq1_f32);
        let cos_ptq1_bf16 = cosine(&want_ptq1, &got_ptq1_bf16);
        eprintln!(
            "Blackwell FP4 MMA PTQ1_0 ({m}x{n}x{k}): cos_f32={cos_ptq1_f32:.6} cos_bf16={cos_ptq1_bf16:.6}"
        );
        assert!(cos_ptq1_f32 > 0.990, "PTQ1_0 f32 cos={cos_ptq1_f32}");
        assert!(cos_ptq1_bf16 > 0.990, "PTQ1_0 bf16 cos={cos_ptq1_bf16}");
    }
}
