use hanzo_ml::{
    bail,
    quantized::{self, GgmlDType},
    test_device,
    test_utils::to_vec2_round,
    DType, Device, IndexOp, Module, Result, Tensor, Var,
};
use quantized::{k_quants, GgmlType};
use rand::prelude::*;
use std::borrow::Cow;

const GGML_TEST_SIZE: usize = 32 * 128;

const GGML_MAX_QUANTIZATION_TOTAL_ERROR: f32 = 0.002;
const GGML_MAX_QUANTIZATION_TOTAL_ERROR_2BITS: f32 = 0.0075;
const GGML_MAX_QUANTIZATION_TOTAL_ERROR_3BITS: f32 = 0.0040;
const GGML_MAX_DOT_PRODUCT_ERROR: f32 = 0.02;

fn test_matmul(
    device: &Device,
    (b, m, n, k): (usize, usize, usize, usize),
    dtype: GgmlDType,
) -> Result<()> {
    if (device.is_cuda() || device.is_metal())
        && (dtype == GgmlDType::Q8_1 || dtype == GgmlDType::Q8K)
    {
        return Ok(());
    }

    let lhs = (0..(m * k))
        .map(|v| v as f32 / (m * k) as f32)
        .collect::<Vec<_>>();
    let rhs = (0..(k * n))
        .map(|v| v as f32 / (n * k) as f32)
        .collect::<Vec<_>>();

    let lhs = Tensor::from_slice(&lhs, (m, k), device)?;
    let rhs = Tensor::from_slice(&rhs, (k, n), device)?;
    let mm = lhs.matmul(&rhs)?;
    let qtensor = quantized::QTensor::quantize(&rhs.t()?, dtype)?;
    let matmul = quantized::QMatMul::from_qtensor(qtensor)?;
    let res = matmul.forward(&lhs)?;

    let error: f32 = ((&mm - &res)?.abs()? / &mm.abs()?)?
        .sum_all()?
        .to_scalar()?;
    let error = error / (b * m * n) as f32;
    assert!(
        error <= 0.02,
        "Error {error} is too big. \nExpected:\n {mm} \nFound:\n {res}\n for {dtype:?}"
    );

    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn test_matmul_mm() -> Result<()> {
    let dtype = GgmlDType::Q8_0;
    let device = Device::new_metal(0)?;

    let m = 32;
    let n = 32;
    let k = 32;
    let lhs = (0..(m * k))
        .map(|v| v as f32 / (m * k) as f32)
        .collect::<Vec<_>>();
    let rhs = (0..(k * n))
        .map(|v| v as f32 / (n * k) as f32)
        .collect::<Vec<_>>();

    let lhs = Tensor::from_slice(&lhs, (m, k), &device)?;
    let rhs = Tensor::from_slice(&rhs, (1, 1, k, n), &device)?.repeat((5, 20, 1, 1))?;
    let mm = lhs.broadcast_matmul(&rhs)?;
    let qtensor = quantized::QTensor::quantize(&lhs.t()?, dtype)?;
    let matmul = quantized::QMatMul::from_qtensor(qtensor)?;
    let res = matmul.forward(&rhs)?;

    let error: f32 = ((&mm - &res)?.abs()? / &mm.abs()?)?
        .sum_all()?
        .to_scalar()?;

    let error = error / res.elem_count() as f32;
    assert!(
        error <= 0.001,
        "Error {error} is too big. \nExpected:\n {mm} \nFound:\n {res}\n for {dtype:?}"
    );

    Ok(())
}

fn quantized_matmul(device: &Device) -> Result<()> {
    let (m, k, n) = (3, 64, 4);
    let lhs_s = (0..(m * k)).map(|v| v as f32).collect::<Vec<_>>();
    let lhs = Tensor::from_slice(&lhs_s, (m, k), device)?;
    let mut dst = vec![42.; 3 * 4];
    let mut rhs_t = vec![k_quants::BlockQ4_0::zeros(); 8];
    let rhs = (0..(k * n)).map(|v| v as f32).collect::<Vec<_>>();
    k_quants::BlockQ4_0::from_float(&rhs, &mut rhs_t);
    k_quants::matmul((m, k, n), &lhs_s, &rhs_t, &mut dst)?;
    assert_eq!(
        dst.iter().map(|x| x.round()).collect::<Vec<_>>(),
        &[
            85120.0, 214562.0, 345455.0, 474748.0, 213475.0, 604465.0, 1000686.0, 1388317.0,
            341876.0, 994283.0, 1655709.0, 2301518.0
        ]
    );
    let tensor_rhs = Tensor::from_slice(&rhs, (n, k), device)?.t()?;
    let mm = lhs.matmul(&tensor_rhs)?;
    assert_eq!(
        mm.to_vec2::<f32>()?,
        &[
            [85344.0, 214368.0, 343392.0, 472416.0],
            [214368.0, 605536.0, 996704.0, 1387872.0],
            [343392.0, 996704.0, 1650016.0, 2303328.0]
        ]
    );

    let qtensor = quantized::QTensor::quantize(&tensor_rhs.t()?, GgmlDType::Q4_0)?;
    let matmul = quantized::QMatMul::from_qtensor(qtensor)?;
    let res = matmul.forward(&lhs)?;
    match device {
        Device::Metal(_) => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [84946.0, 214126.0, 344757.0, 473798.0],
                [213458.0, 604350.0, 1000469.0, 1387990.0],
                [341970.0, 994574.0, 1656181.0, 2302182.0]
            ]
        ),
        Device::Cuda(_) => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [84866.0, 214045.0, 344676.0, 473707.0],
                [213425.0, 604313.0, 1000431.0, 1387960.0],
                [342030.0, 994630.0, 1656248.0, 2302250.0]
            ]
        ),
        Device::Cpu => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [85120.0, 214562.0, 345455.0, 474748.0],
                [213475.0, 604465.0, 1000686.0, 1388317.0],
                [341876.0, 994283.0, 1655709.0, 2301518.0]
            ]
        ),
        // Vulkan/wgpu dequantize-then-f32-matmul: closest to the CPU reference. These arms exist for
        // match exhaustiveness when the feature is enabled; the test harness never dispatches the
        // quantized_matmul case onto these devices (no _vulkan/_wgpu test variant), so they compile
        // but do not execute.
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [84866.0, 214045.0, 344676.0, 473707.0],
                [213425.0, 604313.0, 1000431.0, 1387960.0],
                [342030.0, 994630.0, 1656248.0, 2302250.0]
            ]
        ),
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => {}
        #[cfg(feature = "wgpu")]
        Device::Wgpu(_) => {}
    }
    test_matmul(device, (1, 3, 4, 256), GgmlDType::Q4_0)?;
    Ok(())
}

fn quantized_matmul_neg(device: &Device) -> Result<()> {
    let (m, k, n) = (3, 64, 4);
    let lhs_s = (0..(m * k))
        .map(|v| v as f32 - (m * k) as f32 / 2.0)
        .collect::<Vec<_>>();
    let lhs = Tensor::from_slice(&lhs_s, (m, k), device)?;
    let mut dst = vec![42.; 3 * 4];
    let mut rhs_t = vec![k_quants::BlockQ4_0::zeros(); 8];
    let rhs = (0..k * n)
        .map(|v| v as f32 - (k * n) as f32 / 3.0)
        .collect::<Vec<_>>();
    let tensor_rhs = Tensor::from_slice(&rhs, (n, k), device)?.t()?;
    k_quants::BlockQ4_0::from_float(&rhs, &mut rhs_t);
    k_quants::matmul((m, k, n), &lhs_s, &rhs_t, &mut dst)?;
    assert_eq!(
        dst.iter().map(|x| x.round()).collect::<Vec<_>>(),
        &[
            243524.0, -19596.0, -285051.0, -549815.0, 23777.0, 21651.0, 19398.0, 18367.0,
            -196472.0, 63012.0, 324585.0, 587902.0
        ]
    );
    let mm = lhs.matmul(&tensor_rhs)?;
    assert_eq!(
        to_vec2_round(&mm, 0)?,
        &[
            [244064.0, -20128.0, -284320.0, -548512.0],
            [23563.0, 21515.0, 19467.0, 17419.0],
            [-196939.0, 63157.0, 323253.0, 583349.0]
        ]
    );

    let qtensor = quantized::QTensor::quantize(&tensor_rhs.t()?, GgmlDType::Q4_0)?;
    let matmul = quantized::QMatMul::from_qtensor(qtensor)?;
    let res = matmul.forward(&lhs)?;
    match device {
        // Three rows sit under the batch-8 switch, so these are the batched matvec's numbers, not
        // the prefill GEMM's. Same values on M1 Max and M4 Max, and each entry lands as close to
        // the CPU row below as the GEMM's did -- the two kernels just sum a row in a different
        // order. Re-measure this table if the switch in `quantized::metal::fwd` moves.
        Device::Metal(_) => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [243666.0, -19714.0, -285433.0, -550453.0],
                [23782.0, 21654.0, 19400.0, 18369.0],
                [-196102.0, 63022.0, 324233.0, 587191.0]
            ]
        ),
        Device::Cuda(_) => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [243740.0, -19762.0, -285476.0, -550498.0],
                [23774.0, 21645.0, 19395.0, 18364.0],
                [-196045.0, 63030.0, 324120.0, 587079.0]
            ]
        ),
        Device::Cpu => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [243524.0, -19596.0, -285051.0, -549815.0],
                [23777.0, 21651.0, 19398.0, 18367.0],
                [-196472.0, 63012.0, 324585.0, 587902.0]
            ]
        ),
        // See note above: exhaustiveness-only arms for the vulkan/wgpu features; not executed.
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => assert_eq!(
            to_vec2_round(&res, 0)?,
            &[
                [84866.0, 214045.0, 344676.0, 473707.0],
                [213425.0, 604313.0, 1000431.0, 1387960.0],
                [342030.0, 994630.0, 1656248.0, 2302250.0]
            ]
        ),
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => {}
        #[cfg(feature = "wgpu")]
        Device::Wgpu(_) => {}
    }
    let lhs2 = Tensor::stack(&[&lhs, &lhs], 0)?;
    let res2 = matmul.forward(&lhs2)?;
    let res2 = res2.i(1)?;
    let diff = (&res - res2)?.abs()?.mean_all()?.to_vec0::<f32>()? / res.elem_count() as f32;
    if device.is_cuda() {
        assert!(diff < 0.1);
    } else {
        assert!(diff < 0.96);
    }
    Ok(())
}

fn qmm_batch(dev: &Device) -> Result<()> {
    let (lhs, rhs, _mm) = get_random_tensors(2, 256, 6, dev)?;
    let rhs = quantized::QTensor::quantize(&rhs, GgmlDType::Q2K)?;
    let rhs = quantized::QMatMul::from_qtensor(rhs)?;
    let mm = rhs.forward(&lhs)?;
    assert_eq!(mm.shape().dims(), [2, 6]);
    let lhs2 = Tensor::cat(&[&lhs, &lhs], 0)?;
    let mm2 = rhs.forward(&lhs2)?;
    assert_eq!(mm2.shape().dims(), [4, 6]);
    let diff2 = (mm2.i(2..)? - &mm)?.abs()?.sum_all()?.to_vec0::<f32>()?;
    assert_eq!(diff2, 0.0);
    let lhs3 = Tensor::cat(&[&lhs2, &lhs], 0)?;
    let mm3 = rhs.forward(&lhs3)?;
    assert_eq!(mm3.shape().dims(), [6, 6]);
    let diff3 = (mm3.i(2..4)? - &mm)?.abs()?.sum_all()?.to_vec0::<f32>()?;
    assert_eq!(diff3, 0.0);
    let diff3 = (mm3.i(4..)? - &mm)?.abs()?.sum_all()?.to_vec0::<f32>()?;
    assert_eq!(diff3, 0.0);
    let lhs4 = Tensor::cat(&[&lhs3, &lhs3], 0)?;
    let mm4 = rhs.forward(&lhs4)?;
    assert_eq!(mm4.shape().dims(), [12, 6]);
    let diff4 = (mm4.i(..6)? - &mm3)?.abs()?.sum_all()?.to_vec0::<f32>()?;
    // Crossing a batch of 8 changes which kernel runs, on both GPUs: CUDA swaps MMVQ for MMQ,
    // Metal swaps the batched matvec for the prefill GEMM. The pairs reduce a row in a different
    // order, so mm4's first six rows round differently from mm3's six even though the rows going
    // in are the same. Below the switch the rows agree exactly -- that is what diff2 and diff3
    // above measure, on every device. The CPU runs one kernel at every batch and stays exact here.
    if dev.is_cuda() || dev.is_metal() {
        assert!(0. < diff4 && diff4 < 0.5)
    } else {
        assert_eq!(diff4, 0.0)
    };
    let diff4 = (mm4.i(6..)? - &mm4.i(..6)?)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff4, 0.0);
    Ok(())
}

test_device!(quantized_matmul, qmm_cpu, qmm_cuda, qmm_metal);
test_device!(quantized_matmul_neg, qmm_n_cpu, qmm_n_cuda, qmm_n_metal);
test_device!(qmm_batch, qmm_b_cpu, qmm_b_cuda, qmm_b_metal);

fn embedding_weight(device: &Device) -> Result<Tensor> {
    let values = (0..(8 * 256))
        .map(|i| {
            let x = i as f32;
            (x * 0.003).sin() * 0.5 + (x * 0.007).cos() * 0.25
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, (8, 256), device)
}

fn assert_embedding_close(dtype: GgmlDType, a: &Tensor, b: &Tensor, tol: f32) -> Result<()> {
    let a = a.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let b = b.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    for (idx, (a, b)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{dtype:?} embedding mismatch at {idx}: {a} != {b}"
        );
    }
    Ok(())
}

fn run_quantized_embedding(device: &Device, dtype: GgmlDType, tol: f32) -> Result<()> {
    let w = embedding_weight(device)?;
    let ids = Tensor::from_vec(vec![3u32, 1, 3, 7], (2, 2), device)?;
    let q = quantized::QTensor::quantize(&w, dtype)?;
    let got = q.embedding(&ids)?;
    let expected = q
        .dequantize(device)?
        .index_select(&ids.flatten_all()?, 0)?
        .reshape((2, 2, 256))?;
    assert_embedding_close(dtype, &got, &expected, tol)
}

#[test]
fn quantized_embedding_cpu() -> Result<()> {
    let device = Device::Cpu;
    for dtype in [
        GgmlDType::F32,
        GgmlDType::F16,
        GgmlDType::BF16,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_0,
        GgmlDType::Q8_1,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8K,
    ] {
        run_quantized_embedding(&device, dtype, 1e-6)?;
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn quantized_embedding_metal() -> Result<()> {
    let device = Device::new_metal(0)?;
    for dtype in [
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_0,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
    ] {
        run_quantized_embedding(&device, dtype, 1e-3)?;
    }
    Ok(())
}

fn quantize_q4_0(device: &Device) -> Result<()> {
    let src = (0..32 * 4).map(|v| v as f32).collect::<Vec<_>>();

    let src = Tensor::from_slice(&src, (32 * 4,), device)?;
    let quant = quantized::QTensor::quantize(&src, GgmlDType::Q4_0)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);
    assert_eq!(
        dst.to_vec1::<f32>()?,
        &[
            -0.0, -0.0, 3.875, 3.875, 3.875, 3.875, 7.75, 7.75, 7.75, 7.75, 11.625, 11.625, 11.625,
            11.625, 15.5, 15.5, 15.5, 15.5, 19.375, 19.375, 19.375, 19.375, 23.25, 23.25, 23.25,
            23.25, 27.125, 27.125, 27.125, 27.125, 31.0, 31.0, 31.5, 31.5, 31.5, 31.5, 39.375,
            39.375, 39.375, 39.375, 39.375, 39.375, 39.375, 39.375, 47.25, 47.25, 47.25, 47.25,
            47.25, 47.25, 47.25, 47.25, 55.125, 55.125, 55.125, 55.125, 55.125, 55.125, 55.125,
            55.125, 63.0, 63.0, 63.0, 63.0, 59.375, 59.375, 71.25, 71.25, 71.25, 71.25, 71.25,
            71.25, 71.25, 71.25, 71.25, 71.25, 71.25, 71.25, 83.125, 83.125, 83.125, 83.125,
            83.125, 83.125, 83.125, 83.125, 83.125, 83.125, 83.125, 83.125, 95.0, 95.0, 95.0, 95.0,
            95.0, 95.0, 95.25, 95.25, 95.25, 95.25, 95.25, 95.25, 95.25, 95.25, 111.125, 111.125,
            111.125, 111.125, 111.125, 111.125, 111.125, 111.125, 111.125, 111.125, 111.125,
            111.125, 111.125, 111.125, 111.125, 111.125, 127.0, 127.0, 127.0, 127.0, 127.0, 127.0,
            127.0, 127.0
        ]
    );
    ggml_quantization_error_test(GgmlDType::Q4_0, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

fn quantize_q4_1(device: &Device) -> Result<()> {
    let src = (0..32 * 4).map(|v| v as f32).collect::<Vec<_>>();
    let src = Tensor::from_slice(&src, (32 * 4,), device)?;
    let quant = quantized::QTensor::quantize(&src, GgmlDType::Q4_1)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);
    assert_eq!(
        round_vector(&dst.to_vec1::<f32>()?),
        &[
            0.0, 0.0, 2.066, 2.066, 4.133, 4.133, 6.199, 6.199, 8.266, 8.266, 10.332, 10.332,
            12.398, 12.398, 14.465, 14.465, 16.531, 16.531, 18.598, 18.598, 20.664, 20.664, 22.73,
            22.73, 24.797, 24.797, 26.863, 26.863, 28.93, 28.93, 30.996, 30.996, 32.0, 32.0,
            34.066, 34.066, 36.133, 36.133, 38.199, 38.199, 40.266, 40.266, 42.332, 42.332, 44.398,
            44.398, 46.465, 46.465, 48.531, 48.531, 50.598, 50.598, 52.664, 52.664, 54.73, 54.73,
            56.797, 56.797, 58.863, 58.863, 60.93, 60.93, 62.996, 62.996, 64.0, 64.0, 66.066,
            66.066, 68.133, 68.133, 70.199, 70.199, 72.266, 72.266, 74.332, 74.332, 76.398, 76.398,
            78.465, 78.465, 80.531, 80.531, 82.598, 82.598, 84.664, 84.664, 86.73, 86.73, 88.797,
            88.797, 90.863, 90.863, 92.93, 92.93, 94.996, 94.996, 96.0, 96.0, 98.066, 98.066,
            100.133, 100.133, 102.199, 102.199, 104.266, 104.266, 106.332, 106.332, 108.398,
            108.398, 110.465, 110.465, 112.531, 112.531, 114.598, 114.598, 116.664, 116.664,
            118.73, 118.73, 120.797, 120.797, 122.863, 122.863, 124.93, 124.93, 126.996, 126.996
        ]
    );
    ggml_quantization_error_test(GgmlDType::Q4_1, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

fn quantize_q5_0(device: &Device) -> Result<()> {
    let src = (0..32 * 4).map(|v| v as f32).collect::<Vec<_>>();
    let src = Tensor::from_slice(&src, (32 * 4,), device)?;
    let quant = quantized::QTensor::quantize(&src, GgmlDType::Q5_0)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);
    assert_eq!(
        round_vector(&dst.to_vec1::<f32>()?),
        &[
            -0.0, 1.938, 1.938, 3.875, 3.875, 5.813, 5.813, 7.75, 7.75, 9.688, 9.688, 11.625,
            11.625, 13.563, 13.563, 15.5, 15.5, 17.438, 17.438, 19.375, 19.375, 21.313, 21.313,
            23.25, 23.25, 25.188, 25.188, 27.125, 27.125, 29.063, 29.063, 31.0, 31.5, 31.5, 35.438,
            35.438, 35.438, 35.438, 39.375, 39.375, 39.375, 39.375, 43.313, 43.313, 43.313, 43.313,
            47.25, 47.25, 47.25, 47.25, 51.188, 51.188, 51.188, 51.188, 55.125, 55.125, 55.125,
            55.125, 59.063, 59.063, 59.063, 59.063, 63.0, 63.0, 65.313, 65.313, 65.313, 65.313,
            65.313, 71.25, 71.25, 71.25, 71.25, 71.25, 71.25, 77.188, 77.188, 77.188, 77.188,
            77.188, 77.188, 83.125, 83.125, 83.125, 83.125, 83.125, 83.125, 89.063, 89.063, 89.063,
            89.063, 89.063, 89.063, 95.0, 95.0, 95.0, 95.25, 95.25, 95.25, 95.25, 103.188, 103.188,
            103.188, 103.188, 103.188, 103.188, 103.188, 103.188, 111.125, 111.125, 111.125,
            111.125, 111.125, 111.125, 111.125, 111.125, 119.063, 119.063, 119.063, 119.063,
            119.063, 119.063, 119.063, 119.063, 127.0, 127.0, 127.0, 127.0
        ]
    );
    ggml_quantization_error_test(GgmlDType::Q5_0, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

fn quantize_q5_1(device: &Device) -> Result<()> {
    let src = (0..32 * 4).map(|v| v as f32).collect::<Vec<_>>();
    let src = Tensor::from_slice(&src, (32 * 4,), device)?;
    let quant = quantized::QTensor::quantize(&src, GgmlDType::Q5_1)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);
    assert_eq!(
        round_vector(&dst.to_vec1::<f32>()?),
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0,
            30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0,
            44.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0,
            58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0, 70.0, 71.0,
            72.0, 73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0, 80.0, 81.0, 82.0, 83.0, 84.0, 85.0,
            86.0, 87.0, 88.0, 89.0, 90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0,
            100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0,
            112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0, 119.0, 120.0, 121.0, 122.0, 123.0,
            124.0, 125.0, 126.0, 127.0
        ]
    );
    ggml_quantization_error_test(GgmlDType::Q5_1, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

fn get_test_vector2(bound: f32, size: usize, device: &Device) -> Result<Tensor> {
    assert!(
        size.is_multiple_of(crate::quantized::k_quants::QK_K),
        "size must be a multiple of {}",
        crate::quantized::k_quants::QK_K
    );

    let src = (0..size)
        .map(|v| (v as f32 - size as f32 / 2.) * bound / (size as f32 / 2.))
        .collect::<Vec<_>>();
    assert_eq!([src[0], src[size / 2]], [-bound, 0.0]);
    Tensor::from_vec(src, (size,), device)
}

/// Round a vector
fn round_vector(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|x| (1000. * x).round() / 1000.)
        .collect::<Vec<_>>()
}

fn compare_with_error(values: &[f32], expected: &[f32], tolerance: f32) {
    for (i, (value, expected_value)) in values.iter().zip(expected.iter()).enumerate() {
        let difference = (value - expected_value).abs();

        assert!(
            difference < tolerance,
            "Error at index {i}: value = {value}, expected = {expected_value}. Difference = {difference} exceeds tolerance = {tolerance}."
        );
    }
}

/// Creates a vector similar to the ones used in GGML unit tests:
/// https://github.com/ggerganov/llama.cpp/blob/master/tests/test-quantize-fns.cpp#L26-L30
fn create_ggml_like_vector(offset: f32) -> Vec<f32> {
    (0..GGML_TEST_SIZE)
        .map(|i| 0.1 + 2.0 * (i as f32 + offset).cos())
        .collect()
}

/// Calculates the root mean square error between two vectors
fn calculate_rmse(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let sum = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    sum / a.len() as f32
}

/// Similar to the GGML quantization unit test:
/// https://github.com/ggerganov/llama.cpp/blob/master/tests/test-quantize-fns.cpp#L43-L50
fn ggml_quantization_error_test(dtype: GgmlDType, device: &Device, max_error: f32) -> Result<()> {
    let src = create_ggml_like_vector(0.0);
    let src = Tensor::from_slice(&src, (GGML_TEST_SIZE,), device)?;
    let quant = quantized::QTensor::quantize(&src, dtype)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);
    let error = calculate_rmse(&src.to_vec1::<f32>()?, &dst.to_vec1::<f32>()?);
    if error > max_error {
        bail!(
            "Quantization error {} exceeds max error {}",
            error,
            max_error
        );
    }
    Ok(())
}

#[test]
fn imatrix_quantize_q6k() -> Result<()> {
    let cpu = &Device::Cpu;

    let mut row_counts = 0f64;
    let mut ncall = 0f64;
    let mut values = Tensor::zeros((768,), DType::F32, cpu)?;

    for _ in 0..10 {
        let lhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (1024, 512), cpu)?)?;
        let rhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (512, 768), cpu)?)?;
        let res = lhs.matmul(&rhs)?;

        // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L180-L186
        values = (values + res.sqr()?.sum(0)?)?;
        row_counts += res.dim(0)? as f64;
        ncall += 1.;
    }

    // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L275
    let out = ((values / row_counts)? * ncall)?;
    let imatrix = out.to_vec1::<f32>()?;

    let xs = Tensor::randn(0f32, 1f32, (1024, 768), cpu)?;

    let quant1 = quantized::QTensor::quantize(&xs, GgmlDType::Q6K)?;
    let quant2 = quantized::QTensor::quantize_imatrix(&xs, &imatrix, GgmlDType::Q6K)?;

    let dequant1 = quant1.dequantize(cpu)?;
    let dequant2 = quant2.dequantize(cpu)?;

    let err1 = (dequant1 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    let err2 = (dequant2 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    assert!(err2 < err1, "err2 {err2} > err1 {err1}");

    Ok(())
}

#[test]
fn imatrix_quantize_q5k() -> Result<()> {
    let cpu = &Device::Cpu;

    let mut row_counts = 0f64;
    let mut ncall = 0f64;
    let mut values = Tensor::zeros((768,), DType::F32, cpu)?;

    for _ in 0..10 {
        let lhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (1024, 512), cpu)?)?;
        let rhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (512, 768), cpu)?)?;
        let res = lhs.matmul(&rhs)?;

        // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L180-L186
        values = (values + res.sqr()?.sum(0)?)?;
        row_counts += res.dim(0)? as f64;
        ncall += 1.;
    }

    // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L275
    let out = ((values / row_counts)? * ncall)?;
    let imatrix = out.to_vec1::<f32>()?;

    let xs = Tensor::randn(0f32, 1f32, (1024, 768), cpu)?;

    let quant1 = quantized::QTensor::quantize(&xs, GgmlDType::Q5K)?;
    let quant2 = quantized::QTensor::quantize_imatrix(&xs, &imatrix, GgmlDType::Q5K)?;

    let dequant1 = quant1.dequantize(cpu)?;
    let dequant2 = quant2.dequantize(cpu)?;

    let err1 = (dequant1 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    let err2 = (dequant2 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    assert!(err2 < err1, "err2 {err2} > err1 {err1}");

    Ok(())
}

#[test]
fn imatrix_quantize_q4k() -> Result<()> {
    // let data =
    //     quantized::imatrix_file::load_imatrix("../Llama-3.2-3B-Instruct.imatrix").unwrap();
    // for (name, weights) in &data {
    //     println!("{name}, {} elems", weights.len());
    // }
    // dbg!(&data["blk.0.attn_q.weight"].len());

    let cpu = &Device::Cpu;

    let mut row_counts = 0f64;
    let mut ncall = 0f64;
    let mut values = Tensor::zeros((768,), DType::F32, cpu)?;

    for _ in 0..10 {
        let lhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (1024, 512), cpu)?)?;
        let rhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (512, 768), cpu)?)?;
        let res = lhs.matmul(&rhs)?;

        // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L180-L186
        values = (values + res.sqr()?.sum(0)?)?;
        row_counts += res.dim(0)? as f64;
        ncall += 1.;
    }

    // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L275
    let out = ((values / row_counts)? * ncall)?;
    let imatrix = out.to_vec1::<f32>()?;

    let xs = Tensor::randn(0f32, 1f32, (1024, 768), cpu)?;

    let quant1 = quantized::QTensor::quantize(&xs, GgmlDType::Q4K)?;
    let quant2 = quantized::QTensor::quantize_imatrix(&xs, &imatrix, GgmlDType::Q4K)?;

    let dequant1 = quant1.dequantize(cpu)?;
    let dequant2 = quant2.dequantize(cpu)?;

    let err1 = (dequant1 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    let err2 = (dequant2 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    assert!(err2 < err1, "err2 {err2} > err1 {err1}");

    Ok(())
}

#[test]
fn imatrix_quantize_q3k() -> Result<()> {
    let cpu = &Device::Cpu;

    let mut row_counts = 0f64;
    let mut ncall = 0f64;
    let mut values = Tensor::zeros((768,), DType::F32, cpu)?;

    for _ in 0..10 {
        let lhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (1024, 512), cpu)?)?;
        let rhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (512, 768), cpu)?)?;
        let res = lhs.matmul(&rhs)?;

        // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L180-L186
        values = (values + res.sqr()?.sum(0)?)?;
        row_counts += res.dim(0)? as f64;
        ncall += 1.;
    }

    // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L275
    let out = ((values / row_counts)? * ncall)?;
    let imatrix = out.to_vec1::<f32>()?;

    let xs = Tensor::randn(0f32, 1f32, (1024, 768), cpu)?;

    let quant1 = quantized::QTensor::quantize(&xs, GgmlDType::Q3K)?;
    let quant2 = quantized::QTensor::quantize_imatrix(&xs, &imatrix, GgmlDType::Q3K)?;

    let dequant1 = quant1.dequantize(cpu)?;
    let dequant2 = quant2.dequantize(cpu)?;

    let err1 = (dequant1 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    let err2 = (dequant2 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    assert!(err2 < err1, "err2 {err2} > err1 {err1}");

    Ok(())
}

#[test]
fn imatrix_quantize_q2k() -> Result<()> {
    let cpu = &Device::Cpu;

    let mut row_counts = 0f64;
    let mut ncall = 0f64;
    let mut values = Tensor::zeros((768,), DType::F32, cpu)?;

    for _ in 0..10 {
        let lhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (1024, 512), cpu)?)?;
        let rhs = Var::from_tensor(&Tensor::randn(0f32, 1f32, (512, 768), cpu)?)?;
        let res = lhs.matmul(&rhs)?;

        // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L180-L186
        values = (values + res.sqr()?.sum(0)?)?;
        row_counts += res.dim(0)? as f64;
        ncall += 1.;
    }

    // https://github.com/ggerganov/llama.cpp/blob/678d7994f4da0af3d29046be99950ac999ee9762/examples/imatrix/imatrix.cpp#L275
    let out = ((values / row_counts)? * ncall)?;
    let imatrix = out.to_vec1::<f32>()?;

    let xs = Tensor::randn(0f32, 1f32, (1024, 768), cpu)?;

    let quant1 = quantized::QTensor::quantize(&xs, GgmlDType::Q2K)?;
    let quant2 = quantized::QTensor::quantize_imatrix(&xs, &imatrix, GgmlDType::Q2K)?;

    let dequant1 = quant1.dequantize(cpu)?;
    let dequant2 = quant2.dequantize(cpu)?;

    let err1 = (dequant1 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    let err2 = (dequant2 - &xs)?.abs()?.mean_all()?.to_scalar::<f32>()?;
    assert!(err2 < err1, "err2 {err2} > err1 {err1}");

    Ok(())
}

fn quantize_q2k(device: &Device) -> Result<()> {
    let dtype = GgmlDType::Q2K;

    let src = get_test_vector2(0.5, 1024, device)?;
    let quant = quantized::QTensor::quantize(&src, dtype)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src = src.to_vec1::<f32>()?;
    let dst = dst.to_vec1::<f32>()?;
    compare_with_error(dst.as_slice(), src.as_slice(), 0.1);

    // Test some specific values
    assert_eq!(
        [src[0], src[128], src[256], src[512], src[800], src[1023]],
        [-0.5, -0.375, -0.25, 0.0, 0.28125, 0.49902344]
    );
    let dst = round_vector(&dst);
    assert_eq!(
        [dst[0], dst[128], dst[256], dst[512], dst[800], dst[1023]],
        [-0.499, -0.366, -0.249, 0.0, 0.295, 0.492]
    );

    let src_big = get_test_vector2(128.0, 1024, device)?;
    let quant_big = quantized::QTensor::quantize(&src_big, dtype)?;
    let dst_big = quant_big.dequantize(device)?;
    let dst_big_f16 = quant_big.dequantize_f16(device)?;
    let diff = (dst_big.to_dtype(DType::F16)? - dst_big_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src_big = src_big.to_vec1::<f32>()?;
    let dst_big = dst_big.to_vec1::<f32>()?;
    compare_with_error(dst_big.as_slice(), src_big.as_slice(), 6.0);

    ggml_quantization_error_test(dtype, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR_2BITS)?;
    Ok(())
}

fn quantize_q3k(device: &Device) -> Result<()> {
    let dtype = GgmlDType::Q3K;
    let src = get_test_vector2(0.5, 1024, device)?;
    let quant = quantized::QTensor::quantize(&src, dtype)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src = src.to_vec1::<f32>()?;
    let dst = dst.to_vec1::<f32>()?;
    compare_with_error(dst.as_slice(), src.as_slice(), 0.03);

    // Test some specific values
    assert_eq!(
        [src[0], src[128], src[256], src[512], src[800], src[1023]],
        [-0.5, -0.375, -0.25, 0.0, 0.28125, 0.49902344]
    );
    let dst = round_vector(&dst);
    assert_eq!(
        [dst[0], dst[128], dst[256], dst[512], dst[800], dst[1023]],
        [-0.493, -0.37, -0.243, -0.0, 0.292, 0.492]
    );

    let src_big = get_test_vector2(128.0, 1024, device)?;
    let quant_big = quantized::QTensor::quantize(&src_big, dtype)?;
    let dst_big = quant_big.dequantize(device)?;
    let dst_big_f16 = quant_big.dequantize_f16(device)?;
    let diff = (dst_big.to_dtype(DType::F16)? - dst_big_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src_big = src_big.to_vec1::<f32>()?;
    let dst_big = dst_big.to_vec1::<f32>()?;
    compare_with_error(dst_big.as_slice(), src_big.as_slice(), 3.5);

    ggml_quantization_error_test(dtype, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR_3BITS)?;
    Ok(())
}

fn quantize_q4k(device: &Device) -> Result<()> {
    let dtype = GgmlDType::Q4K;
    let src = get_test_vector2(0.5, 1024, device)?;
    let quant = quantized::QTensor::quantize(&src, dtype)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src = src.to_vec1::<f32>()?;
    let dst = dst.to_vec1::<f32>()?;
    compare_with_error(dst.as_slice(), src.as_slice(), 0.017);

    // Test some specific values
    assert_eq!(
        [src[0], src[128], src[256], src[512], src[800], src[1023]],
        [-0.5, -0.375, -0.25, 0.0, 0.28125, 0.49902344]
    );
    let dst = round_vector(&dst);
    assert_eq!(
        [dst[0], dst[128], dst[256], dst[512], dst[800], dst[1023]],
        [-0.5, -0.373, -0.25, 0.0, 0.288, 0.498]
    );

    let src_big = get_test_vector2(128.0, 1024, device)?;
    let quant_big = quantized::QTensor::quantize(&src_big, dtype)?;
    let dst_big = quant_big.dequantize(device)?;
    let dst_big_f16 = quant_big.dequantize_f16(device)?;
    let diff = (dst_big.to_dtype(DType::F16)? - dst_big_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src_big = src_big.to_vec1::<f32>()?;
    let dst_big = dst_big.to_vec1::<f32>()?;
    compare_with_error(dst_big.as_slice(), src_big.as_slice(), 4.5);

    ggml_quantization_error_test(dtype, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

fn quantize_q5k(device: &Device) -> Result<()> {
    let dtype = GgmlDType::Q5K;
    let src = get_test_vector2(0.5, 1024, device)?;
    let quant = quantized::QTensor::quantize(&src, dtype)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src = src.to_vec1::<f32>()?;
    let dst = dst.to_vec1::<f32>()?;
    compare_with_error(dst.as_slice(), src.as_slice(), 0.009);

    // Test some specific values
    assert_eq!(
        [src[0], src[128], src[256], src[512], src[800], src[1023]],
        [-0.5, -0.375, -0.25, 0.0, 0.28125, 0.49902344]
    );
    let dst = round_vector(&dst);
    assert_eq!(
        [dst[0], dst[128], dst[256], dst[512], dst[800], dst[1023]],
        [-0.5, -0.373, -0.25, 0.0, 0.279, 0.499]
    );

    let src_big = get_test_vector2(128.0, 1024, device)?;
    let quant_big = quantized::QTensor::quantize(&src_big, dtype)?;
    let dst_big = quant_big.dequantize(device)?;
    let dst_big_f16 = quant_big.dequantize_f16(device)?;
    let diff = (dst_big.to_dtype(DType::F16)? - dst_big_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src_big = src_big.to_vec1::<f32>()?;
    let dst_big = dst_big.to_vec1::<f32>()?;
    compare_with_error(dst_big.as_slice(), src_big.as_slice(), 2.5);

    ggml_quantization_error_test(dtype, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

fn quantize_q6k(device: &Device) -> Result<()> {
    let dtype = GgmlDType::Q6K;
    let src = get_test_vector2(0.5, 1024, device)?;
    let quant = quantized::QTensor::quantize(&src, dtype)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src = src.to_vec1::<f32>()?;
    let dst = dst.to_vec1::<f32>()?;
    compare_with_error(dst.as_slice(), src.as_slice(), 0.008);

    // Test some specific values
    assert_eq!(
        [src[0], src[128], src[256], src[512], src[800], src[1023]],
        [-0.5, -0.375, -0.25, 0.0, 0.28125, 0.49902344]
    );
    let dst = round_vector(&dst);
    assert_eq!(
        [dst[0], dst[128], dst[256], dst[512], dst[800], dst[1023]],
        [-0.497, -0.372, -0.25, -0.0, 0.284, 0.5]
    );

    let src_big = get_test_vector2(128.0, 1024, device)?;
    let quant_big = quantized::QTensor::quantize(&src_big, dtype)?;
    let dst_big = quant_big.dequantize(device)?;
    let dst_big_f16 = quant_big.dequantize_f16(device)?;
    let diff = (dst_big.to_dtype(DType::F16)? - dst_big_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src_big = src_big.to_vec1::<f32>()?;
    let dst_big = dst_big.to_vec1::<f32>()?;
    compare_with_error(dst_big.as_slice(), src_big.as_slice(), 2.0);

    ggml_quantization_error_test(dtype, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

fn quantize_q8k(device: &Device) -> Result<()> {
    let dtype = GgmlDType::Q8K;
    let src = get_test_vector2(0.5, 1024, device)?;
    let quant = quantized::QTensor::quantize(&src, dtype)?;
    let dst = quant.dequantize(device)?;
    let dst_f16 = quant.dequantize_f16(device)?;
    let diff = (dst.to_dtype(DType::F16)? - dst_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src = src.to_vec1::<f32>()?;
    let dst = dst.to_vec1::<f32>()?;
    compare_with_error(dst.as_slice(), src.as_slice(), 0.008);

    // Test some specific values
    assert_eq!(
        [src[0], src[128], src[256], src[512], src[800], src[1023]],
        [-0.5, -0.375, -0.25, 0.0, 0.28125, 0.49902344]
    );
    let dst = round_vector(&dst);
    assert_eq!(
        [dst[0], dst[128], dst[256], dst[512], dst[800], dst[1023]],
        [-0.5, -0.374, -0.25, -0.0, 0.283, 0.499]
    );

    let src_big = get_test_vector2(128.0, 1024, device)?;
    let quant_big = quantized::QTensor::quantize(&src_big, dtype)?;
    let dst_big = quant_big.dequantize(device)?;
    let dst_big_f16 = quant_big.dequantize_f16(device)?;
    let diff = (dst_big.to_dtype(DType::F16)? - dst_big_f16)?
        .to_dtype(DType::F32)?
        .abs()?
        .sum_all()?
        .to_vec0::<f32>()?;
    assert_eq!(diff, 0.);

    let src_big = src_big.to_vec1::<f32>()?;
    let dst_big = dst_big.to_vec1::<f32>()?;
    compare_with_error(dst_big.as_slice(), src_big.as_slice(), 0.6);

    ggml_quantization_error_test(dtype, device, GGML_MAX_QUANTIZATION_TOTAL_ERROR)?;
    Ok(())
}

/// Q8_K scales a block by `-127/max` (ggml-quants.c `quantize_row_q8_K_ref`), mapping the
/// largest-magnitude element to -127 and its negation to +127. A block holding both `+a` and
/// `-a` therefore round-trips symmetrically. Scaling by `-128/max` instead sends one extreme
/// to +128, which saturates to 127 and pulls that element toward zero.
#[test]
fn quantize_q8k_symmetric_extremes() -> Result<()> {
    let device = Device::Cpu;
    // One QK_K block carrying both signs at full magnitude; the rest stays small so that
    // `max` is the first extreme encountered.
    let mut src = vec![0.25f32; k_quants::QK_K];
    src[0] = 1.0;
    src[1] = -1.0;

    let src_t = Tensor::from_slice(&src, (k_quants::QK_K,), &device)?;
    let quant = quantized::QTensor::quantize(&src_t, GgmlDType::Q8K)?;
    let dst = quant.dequantize(&device)?.to_vec1::<f32>()?;

    assert_eq!(
        dst[0], -dst[1],
        "+a and -a must dequantize symmetrically, got {} and {}",
        dst[0], dst[1]
    );
    assert_eq!([dst[0], dst[1]], [1.0, -1.0]);
    Ok(())
}

test_device!(
    quantize_q4_0,
    quantize_q4_0_cpu,
    quantize_q4_0_cuda,
    quantize_q4_0_metal
);
test_device!(
    quantize_q4_1,
    quantize_q4_1_cpu,
    quantize_q4_1_cuda,
    quantize_q4_1_metal
);
test_device!(
    quantize_q5_0,
    quantize_q5_0_cpu,
    quantize_q5_0_cuda,
    quantize_q5_0_metal
);
test_device!(
    quantize_q5_1,
    quantize_q5_1_cpu,
    quantize_q5_1_cuda,
    quantize_q5_1_metal
);
test_device!(
    quantize_q2k,
    quantize_q2k_cpu,
    quantize_q2k_cuda,
    quantize_q2k_metal
);
test_device!(
    quantize_q3k,
    quantize_q3k_cpu,
    quantize_q3k_cuda,
    quantize_q3k_metal
);
test_device!(
    quantize_q4k,
    quantize_q4k_cpu,
    quantize_q4k_cuda,
    quantize_q4k_metal
);
test_device!(
    quantize_q5k,
    quantize_q5k_cpu,
    quantize_q5k_cuda,
    quantize_q5k_metal
);
test_device!(
    quantize_q6k,
    quantize_q6k_cpu,
    quantize_q6k_cuda,
    quantize_q6k_metal
);
test_device!(
    quantize_q8k,
    quantize_q8k_cpu,
    quantize_q8k_cuda,
    quantize_q8k_metal
);

/// Very simple dot product implementation
fn vec_dot_reference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Returns the error achieved by the GGML matmul unit test.
fn ggml_reference_matmul_error(dtype: GgmlDType) -> Result<f32> {
    let err = match dtype {
        GgmlDType::F32 => 0.000000,
        GgmlDType::F16 => 0.000010,
        GgmlDType::BF16 => 0.000200,
        GgmlDType::Q2K => 0.004086,
        // ggml reports 0.016148. Q3K dots against a Q8_K-quantized activation, whose -127/max
        // scale is one step coarser than the -128/max it replaced, and our Q3K weight quantizer
        // rounds differently from ggml's; together they land at 0.016686 here.
        GgmlDType::Q3K => 0.017,
        GgmlDType::Q4K => 0.002425,
        GgmlDType::Q5K => 0.000740,
        GgmlDType::Q6K => 0.000952,
        GgmlDType::Q4_0 => 0.001143,
        GgmlDType::Q4_1 => 0.008,
        GgmlDType::Q5_0 => 0.001353,
        GgmlDType::Q5_1 => 0.00149,
        GgmlDType::Q8_0 => 0.000092,
        GgmlDType::Q8_1 => 0.000092,

        // Not from the ggml repo.
        GgmlDType::Q8K => 0.00065,
        // Codebook / fractional / microscaling types (IQ*, TQ*, MXFP4, NVFP4): not exercised by this
        // ggml-matmul-error reference test (decode-only; covered by the per-backend numeric oracles).
        other => crate::bail!("no ggml reference matmul error for {other:?}"),
    };
    Ok(err)
}

/// Similar to the GGML matmul unit test:
/// https://github.com/ggerganov/llama.cpp/blob/master/tests/test-quantize-fns.cpp#L76-L91
fn ggml_matmul_error_test<T: GgmlType>() -> Result<()> {
    let a = create_ggml_like_vector(0.0);
    let b = create_ggml_like_vector(1.0);
    ggml_matmul_error_test_::<T>(a.as_slice(), b.as_slice(), 1.0)?;
    // Another example that is more likely to trigger the overflow reported in #1526
    let a = (0..GGML_TEST_SIZE)
        .map(|i| i as f32 / GGML_TEST_SIZE as f32)
        .collect::<Vec<_>>();
    let b = (0..GGML_TEST_SIZE)
        .map(|i| i as f32 / GGML_TEST_SIZE as f32)
        .collect::<Vec<_>>();
    ggml_matmul_error_test_::<T>(a.as_slice(), b.as_slice(), 2.0)?;
    Ok(())
}

fn ggml_matmul_error_test_<T: GgmlType>(a: &[f32], b: &[f32], err_m: f32) -> Result<()> {
    let length = a.len();

    let mut a_quant = vec![T::zeros(); length / T::BLCK_SIZE];
    let mut b_quant = vec![T::VecDotType::zeros(); length / T::VecDotType::BLCK_SIZE];
    T::from_float(a, &mut a_quant);
    T::VecDotType::from_float(b, &mut b_quant);

    let result = T::vec_dot(length, &a_quant, &b_quant);
    let result_unopt = T::vec_dot_unopt(length, &a_quant, &b_quant);

    if (result - result_unopt).abs() / length as f32 > 1e-6 {
        bail!(
            "the opt and unopt vec-dot returned different values, opt: {result} vs unopt: {result_unopt}"
        )
    }

    let mut dst = vec![0.0f32; 1];
    crate::k_quants::matmul((1, length, 1), b, &a_quant, &mut dst)?;
    let result_matmul = dst[0];

    if (result_matmul - result).abs() / length as f32 > 1e-6 {
        bail!(
            "calling matmul vs calling vec-dot directly returned different values, matmul: {result_matmul} vs vec-dot: {result}"
        )
    }

    let reference_result = vec_dot_reference(a, b);

    let verify_result = |result: f32, source: &str| {
        let error = (result - reference_result).abs() / length as f32;
        let ggml_error = ggml_reference_matmul_error(T::DTYPE)? * err_m;
        if !error.is_finite() || error > GGML_MAX_DOT_PRODUCT_ERROR {
            bail!("Dot product with dtype {:?} error {error} exceeds max error {GGML_MAX_DOT_PRODUCT_ERROR}. Source: {source}", T::DTYPE);
        }
        // We diverge slightly due to different rounding behavior / f16 to f32 conversions in GGML
        // => we use a slightly higher error threshold
        const ERROR_LENIENCY: f32 = 0.00001;
        if error - ERROR_LENIENCY > ggml_error {
            bail!(
                "Dot product with dtype {:?} error {error} exceeds ggml reference error {ggml_error}. Source: {source}",
                T::DTYPE,
            );
        }
        Ok(())
    };

    verify_result(result, "vec-dot")?;
    verify_result(result_matmul, "matmul")?;
    Ok(())
}

#[test]
fn quantized_mm() -> Result<()> {
    ggml_matmul_error_test::<f32>()?;
    ggml_matmul_error_test::<half::f16>()?;
    //ggml_matmul_error_test::<half::bf16>()?; TODO: Fails on ubuntu and windows. Check CpuBF16 impl
    ggml_matmul_error_test::<k_quants::BlockQ4_0>()?;
    ggml_matmul_error_test::<k_quants::BlockQ4_1>()?;
    ggml_matmul_error_test::<k_quants::BlockQ5_0>()?;
    ggml_matmul_error_test::<k_quants::BlockQ5_1>()?;
    ggml_matmul_error_test::<k_quants::BlockQ8_0>()?;
    ggml_matmul_error_test::<k_quants::BlockQ8_1>()?;
    Ok(())
}

/// generates random tensors of size `m x k` and `n x k` and calculates their expected matrix multiplication result.
fn get_random_tensors(
    m: usize,
    k: usize,
    n: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let mut rng = StdRng::seed_from_u64(314159265358979);

    let lhs = (0..m * k)
        .map(|_| rng.random::<f32>() - 0.5)
        .collect::<Vec<_>>();
    let rhs = (0..n * k)
        .map(|_| rng.random::<f32>() - 0.5)
        .collect::<Vec<_>>();

    let lhs = Tensor::from_vec(lhs, (m, k), device)?;
    let rhs = Tensor::from_vec(rhs, (n, k), device)?;

    let mm = lhs.matmul(&rhs.t()?)?;
    Ok((lhs, rhs, mm))
}

#[macro_export]
macro_rules! quantized_matmul {
    // TODO: Switch to generating the two last arguments automatically once concat_idents is
    // stable. https://github.com/rust-lang/rust/issues/29599
    ($fn_name: ident, $fn_name_cpu: ident, $fn_name_cuda: ident, $fn_name_metal: ident, $dtype: expr) => {
        fn $fn_name(device: &Device) -> Result<()> {
            test_matmul(device, (1, 3, 4, 256), $dtype)?;
            Ok(())
        }

        test_device!($fn_name, $fn_name_cpu, $fn_name_cuda, $fn_name_metal);
    };
}

quantized_matmul!(
    quantized_matmul_q4_0_bis,
    quantized_matmul_q4_0_cpu,
    quantized_matmul_q4_0_cuda,
    quantized_matmul_q4_0_metal,
    GgmlDType::Q4_0
);
quantized_matmul!(
    quantized_matmul_q4_1_bis,
    quantized_matmul_q4_1_cpu,
    quantized_matmul_q4_1_cuda,
    quantized_matmul_q4_1_metal,
    GgmlDType::Q4_1
);
quantized_matmul!(
    quantized_matmul_q5_0_bis,
    quantized_matmul_q5_0_cpu,
    quantized_matmul_q5_0_cuda,
    quantized_matmul_q5_0_metal,
    GgmlDType::Q5_0
);
quantized_matmul!(
    quantized_matmul_q5_1_bis,
    quantized_matmul_q5_1_cpu,
    quantized_matmul_q5_1_cuda,
    quantized_matmul_q5_1_metal,
    GgmlDType::Q5_1
);
quantized_matmul!(
    quantized_matmul_q8_0_bis,
    quantized_matmul_q8_0_cpu,
    quantized_matmul_q8_0_cuda,
    quantized_matmul_q8_0_metal,
    GgmlDType::Q8_0
);

#[test]
fn quantized_matmul_q4_0_repacked_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 4, 4, 256), GgmlDType::Q4_0)
}

#[test]
fn quantized_matmul_q8_0_repacked_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 4, 4, 256), GgmlDType::Q8_0)
}

/// The Q8_0 tiles answer as the generic Q8_0 matmul for every row count (a partial row group is
/// zero past m) and every column count (12-column tiles and the 4-column rest).
#[test]
fn quantized_matmul_q8_0_tiles_match_generic_cpu() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(7);
    for (m, n, k) in [
        (2, 4, 32),
        (3, 12, 64),
        (4, 8, 32),
        (5, 16, 96),
        (7, 20, 256),
        (13, 48, 768),
        (99, 36, 768),
    ] {
        let lhs: Vec<f32> = (0..m * k).map(|_| rng.random::<f32>() - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.random::<f32>() - 0.5).collect();
        let mut blocks = vec![k_quants::BlockQ8_0::zeros(); n * k / 32];
        k_quants::BlockQ8_0::from_float(&w, &mut blocks);
        let mut want = vec![0f32; m * n];
        k_quants::matmul((m, k, n), &lhs, &blocks, &mut want)?;
        let w = Tensor::from_vec(w, (n, k), &Device::Cpu)?;
        let q =
            quantized::QMatMul::from_qtensor(quantized::QTensor::quantize(&w, GgmlDType::Q8_0)?)?;
        let got = q
            .forward(&Tensor::from_vec(lhs, (m, k), &Device::Cpu)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let scale = want.iter().fold(0f32, |a, x| a.max(x.abs()));
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            if (a - b).abs() > 1e-5 * scale {
                bail!("({m}, {n}, {k}) at {i}: generic {a}, tiled {b}")
            }
        }
    }
    Ok(())
}

#[test]
fn quantized_matmul_q6k_repacked_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 4, 8, 256), GgmlDType::Q6K)
}

#[test]
fn quantized_matmul_q5k_repacked_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 4, 8, 256), GgmlDType::Q5K)
}

#[test]
fn quantized_matmul_q4k_repacked_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 4, 8, 256), GgmlDType::Q4K)
}

#[test]
fn quantized_matmul_q4k_repacked_gemv_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 1, 8, 256), GgmlDType::Q4K)
}

#[test]
fn quantized_matmul_q4_0_repacked_gemv_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 1, 4, 256), GgmlDType::Q4_0)
}

#[test]
fn quantized_matmul_q5k_repacked_gemv_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 1, 8, 256), GgmlDType::Q5K)
}

#[test]
fn quantized_matmul_q6k_repacked_gemv_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 1, 8, 256), GgmlDType::Q6K)
}

#[test]
fn quantized_matmul_q8_0_repacked_gemv_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 1, 4, 256), GgmlDType::Q8_0)
}

#[test]
fn quantized_matmul_q4k_repack_fallback_cpu() -> Result<()> {
    test_matmul(&Device::Cpu, (1, 3, 8, 256), GgmlDType::Q4K)
}

quantized_matmul!(
    quantized_matmul_q8_1_bis,
    quantized_matmul_q8_1_cpu,
    quantized_matmul_q8_1_cuda,
    quantized_matmul_q8_1_metal,
    GgmlDType::Q8_1
);
quantized_matmul!(
    quantized_matmul_q2k_bis,
    quantized_matmul_q2k_cpu,
    quantized_matmul_q2k_cuda,
    quantized_matmul_q2k_metal,
    GgmlDType::Q2K
);
quantized_matmul!(
    quantized_matmul_q3k_bis,
    quantized_matmul_q3k_cpu,
    quantized_matmul_q3k_cuda,
    quantized_matmul_q3k_metal,
    GgmlDType::Q3K
);
quantized_matmul!(
    quantized_matmul_q4k_bis,
    quantized_matmul_q4k_cpu,
    quantized_matmul_q4k_cuda,
    quantized_matmul_q4k_metal,
    GgmlDType::Q4K
);
quantized_matmul!(
    quantized_matmul_q5k_bis,
    quantized_matmul_q5k_cpu,
    quantized_matmul_q5k_cuda,
    quantized_matmul_q5k_metal,
    GgmlDType::Q5K
);
quantized_matmul!(
    quantized_matmul_q6k_bis,
    quantized_matmul_q6k_cpu,
    quantized_matmul_q6k_cuda,
    quantized_matmul_q6k_metal,
    GgmlDType::Q6K
);
// Not implemented on metal
quantized_matmul!(
    quantized_matmul_q8k_bis,
    quantized_matmul_q8k_cpu,
    quantized_matmul_q8k_cuda,
    quantized_matmul_q8k_metal,
    GgmlDType::Q8K
);

#[test]
fn quantized_matmul_q2k() -> Result<()> {
    use k_quants::BlockQ2K;

    let cpu = &Device::Cpu;
    let (m, k, n) = (11, 512, 21);
    let (lhs, rhs, mm) = get_random_tensors(m, k, n, cpu)?;
    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.262, 1.513, -0.208, 1.702]);

    let rhs = quantized::QTensor::quantize(&rhs, GgmlDType::Q2K)?;
    let rhs = quantized::QMatMul::from_qtensor(rhs)?;
    let mm = rhs.forward(&lhs)?;

    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [0.887, 0.428, 0.219, 1.669]);

    ggml_matmul_error_test::<BlockQ2K>()?;

    Ok(())
}

#[test]
fn quantized_matmul_q3k() -> Result<()> {
    use k_quants::BlockQ3K;

    let cpu = &Device::Cpu;
    let (m, k, n) = (11, 512, 21);
    let (lhs, rhs, mm) = get_random_tensors(m, k, n, cpu)?;
    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.262, 1.513, -0.208, 1.702]);

    let rhs = quantized::QTensor::quantize(&rhs, GgmlDType::Q3K)?;
    let rhs = quantized::QMatMul::from_qtensor(rhs)?;
    let mm = rhs.forward(&lhs)?;

    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.001, 1.425, -0.311, 1.493]);

    ggml_matmul_error_test::<BlockQ3K>()?;

    Ok(())
}

#[test]
fn quantized_matmul_q4k() -> Result<()> {
    use k_quants::BlockQ4K;

    let cpu = &Device::Cpu;
    let (m, k, n) = (11, 512, 21);
    let (lhs, rhs, mm) = get_random_tensors(m, k, n, cpu)?;
    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.262, 1.513, -0.208, 1.702]);

    let rhs = quantized::QTensor::quantize(&rhs, GgmlDType::Q4K)?;
    let rhs = quantized::QMatMul::from_qtensor(rhs)?;
    let mm = rhs.forward(&lhs)?;

    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.094, 1.442, -0.196, 1.587]);

    ggml_matmul_error_test::<BlockQ4K>()?;

    Ok(())
}

#[test]
fn quantized_matmul_q5k() -> Result<()> {
    use k_quants::BlockQ5K;

    let cpu = &Device::Cpu;
    let (m, k, n) = (11, 512, 21);
    let (lhs, rhs, mm) = get_random_tensors(m, k, n, cpu)?;
    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.262, 1.513, -0.208, 1.702]);

    let rhs = quantized::QTensor::quantize(&rhs, GgmlDType::Q5K)?;
    let rhs = quantized::QMatMul::from_qtensor(rhs)?;
    let mm = rhs.forward(&lhs)?;

    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.161, 1.498, -0.175, 1.739]);

    //Expected: 0.000740408897
    ggml_matmul_error_test::<BlockQ5K>()?;

    Ok(())
}

#[test]
fn quantized_matmul_q6k() -> Result<()> {
    use k_quants::BlockQ6K;

    let cpu = &Device::Cpu;
    let (m, k, n) = (11, 512, 21);
    let (lhs, rhs, mm) = get_random_tensors(m, k, n, cpu)?;
    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.262, 1.513, -0.208, 1.702]);

    let rhs = quantized::QTensor::quantize(&rhs, GgmlDType::Q6K)?;
    let rhs = quantized::QMatMul::from_qtensor(rhs)?;
    let mm = rhs.forward(&lhs)?;

    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.293, 1.497, -0.159, 1.737]);

    ggml_matmul_error_test::<BlockQ6K>()?;
    Ok(())
}

#[test]
fn quantized_matmul_q8k() -> Result<()> {
    use k_quants::BlockQ8K;

    let cpu = &Device::Cpu;
    let (m, k, n) = (11, 512, 21);
    let (lhs, rhs, mm) = get_random_tensors(m, k, n, cpu)?;
    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.262, 1.513, -0.208, 1.702]);

    let rhs = quantized::QTensor::quantize(&rhs, GgmlDType::Q8K)?;
    let rhs = quantized::QMatMul::from_qtensor(rhs)?;
    let mm = rhs.forward(&lhs)?;

    assert_eq!(mm.dims(), [m, n]);
    let dst = mm.flatten_all()?.to_vec1::<f32>()?;
    let dst = round_vector(&[dst[0], dst[m * n / 3], dst[m * n * 2 / 3], dst[m * n - 1]]);
    assert_eq!(dst, [1.241, 1.52, -0.2, 1.7]);

    ggml_matmul_error_test::<BlockQ8K>()?;
    Ok(())
}

// ===========================================================================
// IQ2_XXS CPU indexed-MoE: the weight-superblock vs activation-q8-block mismatch.
//
// An i-quant super-block is 256 weights but its `VecDotType` is Q8_0 (32-elem),
// so each weight super-block dots against EIGHT Q8_0 activation blocks. The CPU
// `k_quants::matmul`/`matmul_f16` used a single block count for both the weight
// slice and the quantized-activation allocation; for i-quants that under-sized
// the activation 8x and `vec_dot_dequant_q8_0` ran off the end of `ys`
// (panic at quantized/quant_format.rs:58). K-quants/q8_0 were unaffected because
// their VecDotType block size equals their own block size.
// ===========================================================================

/// Build a packed GGUF byte bank of `e * n * (k/256)` codebook i-quant blocks
/// (`block_bytes` each, leading f16 `d`). Any byte pattern is a valid block; the
/// per-block f16 scale's high byte is pinned small/positive so no block
/// dequantizes to inf/nan.
fn iquant_byte_bank(e: usize, n: usize, k: usize, block_bytes: usize) -> Vec<u8> {
    assert_eq!(k % 256, 0, "codebook i-quant block spans 256 weights");
    let nblocks = e * n * (k / 256);
    let mut data = vec![0u8; nblocks * block_bytes];
    let mut s: u32 = 0x1234_5678;
    for (i, b) in data.iter_mut().enumerate() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (s >> 16) as u8;
        if i % block_bytes == 1 {
            // f16 `d` high byte: exp ~2^-4, sign 0 -> d in [0.0625, 0.0664], never inf/nan.
            *b = 0x2C;
        }
    }
    data
}

/// Codebook i-quant types whose 256-elem super-block dots against Q8_0 (32-elem) vec-dot blocks:
/// `(dtype, on-disk block bytes)`. Every one exercises the `matmul` weight/activation block-count
/// split; before the fix each panicked at quant_format.rs:58 on CPU.
const IQUANT_TYPES: &[(GgmlDType, usize)] = &[
    (GgmlDType::IQ2_XXS, 66),
    (GgmlDType::IQ2_XS, 74),
    (GgmlDType::IQ2_S, 82),
    (GgmlDType::IQ3_XXS, 98),
    (GgmlDType::IQ3_S, 110),
    (GgmlDType::IQ1_S, 50),
];

/// Max-abs error between two equal-shaped tensors, and the reference's max-abs magnitude.
fn max_abs_err(got: &Tensor, want: &Tensor) -> Result<(f32, f32)> {
    let err = (got - want)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    let scale = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    Ok((err, scale))
}

#[test]
fn iquant_indexed_moe_cpu() -> Result<()> {
    use hanzo_ml::quantized::{QStorage, QTensor};
    use std::borrow::Cow;
    let dev = &Device::Cpu;
    // [E, n, k] expert bank; k = 256 -> one 256-elem super-block / 8 Q8_0 activation blocks per row.
    let (e, n, k) = (4usize, 128usize, 256usize);
    let (t, topk) = (3usize, 2usize);

    let x_vec: Vec<f32> = (0..t * topk * k)
        .map(|i| (i as f32 * 0.013).sin() * 0.5)
        .collect();
    let x = Tensor::from_vec(x_vec, (t, topk, k), dev)?;
    let ids_vec: Vec<u32> = (0..t * topk).map(|i| (i * 3 % e) as u32).collect();
    let ids = Tensor::from_vec(ids_vec.clone(), (t, topk), dev)?;

    for &(dtype, block_bytes) in IQUANT_TYPES {
        let bank = iquant_byte_bank(e, n, k, block_bytes);
        let qs = QStorage::from_data(Cow::Owned(bank), dev, dtype)?;
        let w = QTensor::new(qs, (e, n, k))?;

        // Pre-fix: panics at quantized/quant_format.rs:58 (vec_dot ys index out of bounds).
        let y = w.indexed_moe_forward(&x, &ids)?;
        assert_eq!(y.dims(), &[t, topk, n], "{dtype:?}");

        // Reference: dequantize the bank, Q8_0-roundtrip the activation rows (matching the quantized
        // matmul's own activation handling), then a dense matmul per routed slot W[ids[s]] @ x[s].
        let w_dense = w.dequantize(dev)?.reshape((e, n, k))?;
        let x_flat = x.reshape((t * topk, k))?;
        let x_q8 = QTensor::quantize(&x_flat, GgmlDType::Q8_0)?.dequantize(dev)?;
        let mut rows = Vec::with_capacity(t * topk);
        for (s, &eid) in ids_vec.iter().enumerate() {
            let w_e = w_dense.i(eid as usize)?; // [n, k]
            let x_row = x_q8.i(s)?.reshape((1, k))?; // [1, k]
            rows.push(x_row.matmul(&w_e.t()?)?); // [1, n]
        }
        let reference = Tensor::cat(&rows, 0)?.reshape((t, topk, n))?;

        let (err, scale) = max_abs_err(&y, &reference)?;
        assert!(
            err <= 1e-3 * scale.max(1e-6) + 1e-4,
            "{dtype:?} MoE != dequantize reference: max_abs_err {err}, ref scale {scale}"
        );
    }
    Ok(())
}

#[test]
fn iq2xxs_dense_matmul_cpu() -> Result<()> {
    use hanzo_ml::quantized::{QMatMul, QStorage, QTensor};
    use std::borrow::Cow;
    let dev = &Device::Cpu;
    // k = 512 = two 256-elem super-blocks per row -> vec_dot iterates bx>=1, the exact case that
    // overran `ys` before the fix. m = 4 rows of activation.
    let (m, n, k) = (4usize, 7usize, 512usize);
    let bank = iquant_byte_bank(1, n, k, 66); // IQ2_XXS = 66 B/block
    let qs = QStorage::from_data(Cow::Owned(bank), dev, GgmlDType::IQ2_XXS)?;
    let w = QTensor::new(qs, (n, k))?;
    let w_dense = w.dequantize(dev)?; // [n, k]
    let qm = QMatMul::from_qtensor(w)?;

    let x_vec: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.007).cos() * 0.3).collect();
    let x = Tensor::from_vec(x_vec, (m, k), dev)?;
    let x_q8 = QTensor::quantize(&x, GgmlDType::Q8_0)?.dequantize(dev)?;
    let reference = x_q8.matmul(&w_dense.t()?)?; // [m, n]

    // f32 activation -> k_quants::matmul.
    let y32 = qm.forward(&x)?;
    assert_eq!(y32.dims(), &[m, n]);
    let (err, scale) = max_abs_err(&y32, &reference)?;
    assert!(
        err <= 1e-3 * scale.max(1e-6) + 1e-4,
        "IQ2_XXS f32 matmul != reference: max_abs_err {err}, ref scale {scale}"
    );

    // f16 activation -> k_quants::matmul_f16 (f16 output rounding -> looser bound).
    let y16 = qm.forward(&x.to_dtype(DType::F16)?)?.to_dtype(DType::F32)?;
    let (err16, scale16) = max_abs_err(&y16, &reference)?;
    assert!(
        err16 <= 5e-3 * scale16.max(1e-6) + 5e-3,
        "IQ2_XXS f16 matmul != reference: max_abs_err {err16}, ref scale {scale16}"
    );
    Ok(())
}

fn from_data_dequant_matches_canonical_when_caller_passes_cow_owned(device: &Device) -> Result<()> {
    let cpu = Device::Cpu;
    let n = 1024usize;
    let src_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin()).collect();
    let src = Tensor::from_vec(src_data, (n,), &cpu)?;
    let qt_canonical = quantized::QTensor::quantize(&src, GgmlDType::Q4_0)?;
    let canonical_dequant = qt_canonical.dequantize(&cpu)?.to_vec1::<f32>()?;

    let bytes_owned: Vec<u8> = qt_canonical.data()?.to_vec();
    let storage = quantized::QStorage::from_data(Cow::Owned(bytes_owned), device, GgmlDType::Q4_0)?;
    let qt_via_from_data = quantized::QTensor::new(storage, (n,))?;
    let observed_dequant = qt_via_from_data.dequantize(device)?.to_vec1::<f32>()?;

    let max_diff = canonical_dequant
        .iter()
        .zip(observed_dequant.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "QStorage::from_data dequant mismatch on {device:?} (max |Δ| = {max_diff})"
    );
    Ok(())
}

test_device!(
    from_data_dequant_matches_canonical_when_caller_passes_cow_owned,
    from_data_dequant_matches_canonical_when_caller_passes_cow_owned_cpu,
    from_data_dequant_matches_canonical_when_caller_passes_cow_owned_cuda,
    from_data_dequant_matches_canonical_when_caller_passes_cow_owned_metal
);

// Repacked aarch64 kernels must agree with the dequantized reference across the m tiers
// that select different paths: 1 (gemv), 4/512 (tiled), 3 (per-row gemv), 23 (tiled + gemv tail).
#[test]
fn qmatmul_repack_matches_reference_across_m() -> Result<()> {
    let dev = Device::Cpu;
    let (k, n) = (512, 256);
    for dtype in [
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8_0,
    ] {
        let weight = Tensor::rand(-1f32, 1f32, (n, k), &dev)?;
        let qtensor = quantized::QTensor::quantize(&weight, dtype)?;
        let wref = qtensor.dequantize(&dev)?;
        let matmul = quantized::QMatMul::from_qtensor(qtensor)?;
        for m in [1usize, 3, 4, 8, 23, 512] {
            let lhs = Tensor::rand(-1f32, 1f32, (m, k), &dev)?;
            let got = matmul.forward(&lhs)?;
            let want = lhs.matmul(&wref.t()?)?;
            let diff = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let scale = want.abs()?.max_all()?.to_scalar::<f32>()?.max(1.0);
            assert!(
                diff / scale < 5e-2,
                "{dtype:?} m={m}: rel diff {} too large",
                diff / scale
            );
        }
    }
    Ok(())
}

// Indexed (MoE) gemv must match dequantize + per-pair matmul for stacked expert weights.
// aarch64 only: x86 has no indexed path yet and falls back to dequantize-and-gather.
#[cfg(target_arch = "aarch64")]
#[test]
fn indexed_gemv_matches_reference() -> Result<()> {
    let dev = Device::Cpu;
    let (n_experts, n_out, k) = (8usize, 64usize, 512usize);
    for dtype in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
        let w = Tensor::rand(-1f32, 1f32, (n_experts, n_out, k), &dev)?;
        let qt = quantized::QTensor::quantize(&w, dtype)?;
        let wref = qt.dequantize(&dev)?;
        // 24x4 = 96 pairs exercises the bucketed per-expert matmul path; skewed ids
        // land some experts with dozens of rows and others with none
        for (batch, topk, x_t) in [(3usize, 4usize, 1usize), (2, 2, 2), (24, 4, 1)] {
            let x = Tensor::rand(-1f32, 1f32, (batch, x_t, k), &dev)?;
            let ids_v: Vec<u32> = (0..batch * topk)
                .map(|i| ((i * i * 3 + 1) % n_experts) as u32)
                .collect();
            let ids = Tensor::from_vec(ids_v.clone(), (batch, topk), &dev)?;
            let got = qt.indexed_gemv(&x, &ids)?.expect("indexed path supported");
            for b in 0..batch {
                for t in 0..topk {
                    let e = ids_v[b * topk + t] as usize;
                    let xr = x
                        .narrow(0, b, 1)?
                        .narrow(1, t.min(x_t - 1), 1)?
                        .squeeze(0)?;
                    let we = wref.narrow(0, e, 1)?.squeeze(0)?;
                    let want = xr.matmul(&we.t()?)?.squeeze(0)?;
                    let g = got
                        .narrow(0, b, 1)?
                        .narrow(1, t, 1)?
                        .squeeze(0)?
                        .squeeze(0)?;
                    let diff = (&g - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    let scale = want.abs()?.max_all()?.to_scalar::<f32>()?.max(1.0);
                    assert!(
                        diff / scale < 5e-2,
                        "{dtype:?} b={b} t={t}: rel diff {}",
                        diff / scale
                    );
                }
            }
        }
    }
    Ok(())
}

// QTensor::indexed_moe_forward on CPU must route through the cached repacked NEON dotprod/i8mm
// `indexed_gemv` path on aarch64 and match dequantize + matmul across F32/F16/BF16, decode (t=1),
// prefill (t>1), and non-contiguous inputs.
#[test]
fn indexed_moe_forward_cpu_q4k_matches_reference() -> Result<()> {
    let dev = Device::Cpu;
    let (n_experts, n_out, k) = (8usize, 64usize, 512usize);
    for dtype in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
        let w = Tensor::rand(-1f32, 1f32, (n_experts, n_out, k), &dev)?;
        let qt = quantized::QTensor::quantize(&w, dtype)?;
        let wref = qt.dequantize(&dev)?;
        for (act_dtype, tol) in [
            (DType::F32, 5e-2f32),
            (DType::F16, 6e-2f32),
            (DType::BF16, 8e-2f32),
        ] {
            for (batch, topk, x_t) in [(1usize, 4usize, 1usize), (1, 4, 4), (10, 4, 1)] {
                let x = Tensor::rand(-1f32, 1f32, (batch, x_t, k), &dev)?.to_dtype(act_dtype)?;
                let ids_v: Vec<u32> = (0..batch * topk)
                    .map(|i| ((i * 5 + 3) % n_experts) as u32)
                    .collect();
                let ids = Tensor::from_vec(ids_v.clone(), (batch, topk), &dev)?;
                let got = qt.indexed_moe_forward(&x, &ids)?;
                assert_eq!(got.dtype(), act_dtype);
                let got_f32 = got.to_dtype(DType::F32)?;
                let x_f32 = x.to_dtype(DType::F32)?;
                for b in 0..batch {
                    for t in 0..topk {
                        let e = ids_v[b * topk + t] as usize;
                        let xr = x_f32
                            .narrow(0, b, 1)?
                            .narrow(1, t.min(x_t - 1), 1)?
                            .squeeze(0)?;
                        let we = wref.narrow(0, e, 1)?.squeeze(0)?;
                        let want = xr.matmul(&we.t()?)?.squeeze(0)?;
                        let g = got_f32
                            .narrow(0, b, 1)?
                            .narrow(1, t, 1)?
                            .squeeze(0)?
                            .squeeze(0)?;
                        let diff = (&g - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?.max(1.0);
                        assert!(
                            diff / scale < tol,
                            "{dtype:?} act={act_dtype:?} b={b} t={t}: rel diff {}",
                            diff / scale
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

// QTensor::cpu_fwd for DType::F16 must use the multi-threaded repacked Q4_K path and match F32.
#[test]
fn q4k_f16_cpu_matmul_matches_f32() -> Result<()> {
    let dev = Device::Cpu;
    let (m, k, n) = (1usize, 512usize, 128usize);
    let w = Tensor::rand(-1f32, 1f32, (n, k), &dev)?;
    let qt = quantized::QTensor::quantize(&w, GgmlDType::Q4K)?;
    let qm = quantized::QMatMul::from_qtensor(qt)?;
    let x_f32 = Tensor::rand(-1f32, 1f32, (m, k), &dev)?;
    let x_f16 = x_f32.to_dtype(DType::F16)?;
    let y_f32 = qm.forward(&x_f32)?;
    let y_f16 = qm.forward(&x_f16)?;
    assert_eq!(y_f16.dtype(), DType::F16);
    let diff = (&y_f16.to_dtype(DType::F32)? - &y_f32)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let scale = y_f32.abs()?.max_all()?.to_scalar::<f32>()?.max(1.0);
    assert!(
        diff / scale < 2e-2,
        "q4k f16 vs f32 rel diff {}",
        diff / scale
    );
    Ok(())
}

#[test]
fn bf16_lhs_matmul_matches_f32() -> Result<()> {
    let dev = Device::Cpu;
    let (n, k) = (64usize, 512usize);
    for m in [1usize, 4, 9] {
        let w = Tensor::rand(-1f32, 1f32, (n, k), &dev)?;
        let qt = quantized::QTensor::quantize(&w, GgmlDType::Q4K)?;
        let mm = quantized::QMatMul::from_qtensor(qt)?;
        let x = Tensor::rand(-1f32, 1f32, (1, m, k), &dev)?;
        let y32 = mm.forward(&x)?;
        let ybf = mm
            .forward(&x.to_dtype(DType::BF16)?)?
            .to_dtype(DType::F32)?;
        let diff = (&y32 - &ybf)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let scale = y32.abs()?.max_all()?.to_scalar::<f32>()?.max(1.0);
        assert!(diff / scale < 3e-2, "m={m}: rel diff {}", diff / scale);
    }
    Ok(())
}

/// A view quantizes its own elements: each half of a tensor narrowed along its rows gives the
/// blocks that half gives on its own.
#[test]
fn quantize_reads_a_view_not_its_storage() -> Result<()> {
    let dev = &Device::Cpu;
    let w = Tensor::randn(0f32, 1.0, (8, 64), dev)?;
    for (start, rows) in [(0, 4), (4, 4), (2, 3)] {
        let view = quantized::QTensor::quantize(&w.narrow(0, start, rows)?, GgmlDType::Q8_0)?;
        let alone = quantized::QTensor::quantize(
            &w.narrow(0, start, rows)?.copy()?.force_contiguous()?,
            GgmlDType::Q8_0,
        )?;
        let (a, b) = (view.dequantize(dev)?, alone.dequantize(dev)?);
        assert_eq!(a.to_vec2::<f32>()?, b.to_vec2::<f32>()?);
        let gap = (a - w.narrow(0, start, rows)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(gap < 0.05, "{start}: {gap}");
    }
    Ok(())
}

#[test]
fn cpu_seed_set_and_get_reproducible() -> Result<()> {
    let dev = Device::Cpu;
    dev.set_seed(1337)?;
    assert_eq!(dev.get_current_seed()?, 1337);
    let a1 = Tensor::randn(0f32, 1.0, (4, 16), &dev)?.to_vec2::<f32>()?;
    let u1 = Tensor::rand(-1f32, 1.0, (4, 16), &dev)?.to_vec2::<f32>()?;

    dev.set_seed(1337)?;
    let a2 = Tensor::randn(0f32, 1.0, (4, 16), &dev)?.to_vec2::<f32>()?;
    let u2 = Tensor::rand(-1f32, 1.0, (4, 16), &dev)?.to_vec2::<f32>()?;
    assert_eq!(a1, a2);
    assert_eq!(u1, u2);
    Ok(())
}

#[test]
fn q1_0_q2_0_pq2_0_ptq1_0_roundtrip_and_simd_vec_dot() -> Result<()> {
    use half::f16;
    use quantized::{BlockPQ2_0, BlockPTQ1_0, BlockQ1_0, BlockQ2_0};

    assert_eq!(GgmlDType::Q2_0.to_u32(), 42);
    assert_eq!(GgmlDType::from_u32(42)?, GgmlDType::Q2_0);
    assert_eq!(GgmlDType::Q2_0.block_size(), 64);
    assert_eq!(GgmlDType::Q2_0.type_size(), 18);
    assert_eq!(std::mem::size_of::<BlockQ2_0>(), 18);

    let scale = f16::from_f32(0.25).to_f32();
    let exact_q1: Vec<f32> = (0..128)
        .map(|i| if (i * 5 + 1) % 2 == 0 { scale } else { -scale })
        .collect();
    let mut b_q1 = [BlockQ1_0::zeros(); 1];
    BlockQ1_0::from_float(&exact_q1, &mut b_q1);
    let mut d_q1 = vec![0.0f32; 128];
    BlockQ1_0::to_float(&b_q1, &mut d_q1);
    assert_eq!(d_q1, exact_q1);

    let exact_q2: Vec<f32> = (0..64)
        .map(|i| (((i * 3 + 1) % 3) - 1) as f32 * scale)
        .collect();
    let mut b_q2 = [BlockQ2_0::zeros(); 1];
    BlockQ2_0::from_float(&exact_q2, &mut b_q2);
    let mut d_q2 = vec![0.0f32; 64];
    BlockQ2_0::to_float(&b_q2, &mut d_q2);
    assert_eq!(d_q2, exact_q2);

    let mut b_q2_code3 = BlockQ2_0 {
        d: f16::from_f32(scale),
        qs: [0xE4u8; 16],
    };
    b_q2_code3.qs[0] = 0b11_10_01_00;
    let mut d_q2_code3 = vec![0.0f32; 64];
    BlockQ2_0::to_float(&[b_q2_code3], &mut d_q2_code3);
    assert_eq!(&d_q2_code3[..4], &[-scale, 0.0, scale, 2.0 * scale]);

    let exact_pq2: Vec<f32> = (0..128)
        .map(|i| (((i * 7 + 2) % 3) - 1) as f32 * scale)
        .collect();
    let mut b_pq2 = [BlockPQ2_0::zeros(); 1];
    BlockPQ2_0::from_float(&exact_pq2, &mut b_pq2);
    let mut d_pq2 = vec![0.0f32; 128];
    BlockPQ2_0::to_float(&b_pq2, &mut d_pq2);
    assert_eq!(d_pq2, exact_pq2);

    let exact_ptq1: Vec<f32> = (0..128)
        .map(|i| (((i * 11 + 2) % 3) - 1) as f32 * scale)
        .collect();
    let mut b_ptq1 = [BlockPTQ1_0::zeros(); 1];
    BlockPTQ1_0::from_float(&exact_ptq1, &mut b_ptq1);
    let mut d_ptq1 = vec![0.0f32; 128];
    BlockPTQ1_0::to_float(&b_ptq1, &mut d_ptq1);
    assert_eq!(d_ptq1, exact_ptq1);

    let k = 512usize;
    let x_vals: Vec<f32> = (0..k)
        .map(|i| ((i * 37 + 13) % 101) as f32 * 0.03 - 1.5)
        .collect();
    let y_vals: Vec<f32> = (0..k)
        .map(|i| ((i * 53 + 7) % 97) as f32 * 0.025 - 1.2)
        .collect();
    let mut y_q8 = vec![k_quants::BlockQ8_0::zeros(); k / 32];
    k_quants::BlockQ8_0::from_float(&y_vals, &mut y_q8);
    let mut y_deq = vec![0.0f32; k];
    k_quants::BlockQ8_0::to_float(&y_q8, &mut y_deq);

    fn check_vec_dot<T: GgmlType>(k: usize, x: &[f32], y_q8: &[T::VecDotType], y_deq: &[f32]) {
        let mut xb = vec![T::zeros(); k / T::BLCK_SIZE];
        T::from_float(x, &mut xb);
        let mut x_deq = vec![0.0f32; k];
        T::to_float(&xb, &mut x_deq);
        let want: f32 = x_deq.iter().zip(y_deq.iter()).map(|(a, b)| a * b).sum();
        let got = T::vec_dot(k, &xb, y_q8);
        let tol = 1e-4 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "{:?} vec_dot mismatch: got={got} want={want}",
            T::DTYPE
        );
    }

    check_vec_dot::<BlockQ1_0>(k, &x_vals, &y_q8, &y_deq);
    check_vec_dot::<BlockQ2_0>(k, &x_vals, &y_q8, &y_deq);
    check_vec_dot::<BlockPQ2_0>(k, &x_vals, &y_q8, &y_deq);
    check_vec_dot::<BlockPTQ1_0>(k, &x_vals, &y_q8, &y_deq);

    let mut raw_ptq1 = Vec::with_capacity(16);
    for blk_idx in 0..16usize {
        let mut qs = [0u8; 24];
        for j in 0..24 {
            qs[j] = ((blk_idx * 16 + j) & 0xFF) as u8;
        }
        let qh = [
            ((blk_idx * 17) & 0xFF) as u8,
            ((blk_idx * 29 + 3) & 0xFF) as u8,
        ];
        raw_ptq1.push(BlockPTQ1_0 {
            qs,
            qh,
            d: f16::from_f32(0.125),
        });
    }
    let y_wide: Vec<f32> = (0..2048)
        .map(|i| ((i * 19 + 5) % 89) as f32 * 0.02 - 0.9)
        .collect();
    let mut y_wide_q8 = vec![k_quants::BlockQ8_0::zeros(); 2048 / 32];
    k_quants::BlockQ8_0::from_float(&y_wide, &mut y_wide_q8);
    let mut y_wide_deq = vec![0.0f32; 2048];
    k_quants::BlockQ8_0::to_float(&y_wide_q8, &mut y_wide_deq);
    let mut raw_ptq1_deq = vec![0.0f32; 2048];
    BlockPTQ1_0::to_float(&raw_ptq1, &mut raw_ptq1_deq);
    let want_raw: f32 = raw_ptq1_deq
        .iter()
        .zip(y_wide_deq.iter())
        .map(|(a, b)| a * b)
        .sum();
    let got_raw = BlockPTQ1_0::vec_dot(2048, &raw_ptq1, &y_wide_q8);
    assert!(
        (got_raw - want_raw).abs() <= 1e-4 * want_raw.abs().max(1.0),
        "PTQ1_0 all-256-bytes vec_dot mismatch: got={got_raw} want={want_raw}"
    );

    let dev = Device::Cpu;
    for dtype in [
        GgmlDType::Q1_0,
        GgmlDType::Q2_0,
        GgmlDType::PQ2_0,
        GgmlDType::PTQ1_0,
    ] {
        let w = Tensor::from_slice(&x_vals, (4, 128), &dev)?;
        let qt = quantized::QTensor::quantize(&w, dtype)?;
        let w_ref = qt.dequantize(&dev)?;
        let qmm = quantized::QMatMul::from_qtensor(qt)?;
        for m in [1usize, 4, 9] {
            let lhs_v: Vec<f32> = (0..m * 128)
                .map(|i| ((i * 23 + 3) % 71) as f32 * 0.03 - 1.0)
                .collect();
            let lhs = Tensor::from_vec(lhs_v, (m, 128), &dev)?;
            let got = qmm.forward(&lhs)?;
            let want = lhs.matmul(&w_ref.t()?)?;
            let diff = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let ref_max = want.abs()?.max_all()?.to_scalar::<f32>()?.max(1.0);
            assert!(
                diff / ref_max < 2e-2,
                "{dtype:?} m={m} QMatMul rel diff {} too large",
                diff / ref_max
            );
        }
    }
    Ok(())
}

#[test]
fn cpu_hadamard_fwht_matches_sylvester_matrix() -> Result<()> {
    let dev = Device::Cpu;
    for b in [64usize, 128, 512, 1024, 4096] {
        let width = if b <= 1024 { b * 2 } else { b };
        let rows = if b == 4096 { 3usize } else { 5usize };

        let scale = 1.0f32 / (b as f32).sqrt();
        let mut h_data = vec![0.0f32; b * b];
        for i in 0..b {
            for j in 0..b {
                h_data[i * b + j] = if (i & j).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                };
            }
        }
        let h_b = Tensor::from_vec(h_data, (b, b), &dev)?;

        let signs_v: Vec<f32> = (0..width)
            .map(|i| if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let signs = Tensor::from_vec(signs_v, width, &dev)?;

        let x_v: Vec<f32> = (0..rows * width)
            .map(|i| ((i * 19 + 11) % 97) as f32 * 0.02 - 0.9)
            .collect();
        let x = Tensor::from_vec(x_v, (rows, width), &dev)?;

        let ref_fwd = x
            .broadcast_mul(&signs)?
            .reshape((rows * (width / b), b))?
            .matmul(&h_b)?
            .reshape((rows, width))?;

        let got_fwd = x.hadamard_fwht(b, Some(&signs))?;
        assert_eq!(got_fwd.dtype(), DType::F32);
        let diff_fwd = (&got_fwd - &ref_fwd)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff_fwd < 1e-5, "B={b} fwd max diff {diff_fwd}");

        let rec = got_fwd.hadamard_fwht(b, None)?.broadcast_mul(&signs)?;
        let diff_rec = (&rec - &x)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_rec < 1e-5, "B={b} inv max diff {diff_rec}");

        let rec_fn = quantized::hadamard_fwht(&got_fwd, Some(&signs), b, true)?;
        let diff_rec_fn = (&rec_fn - &x)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff_rec_fn < 1e-5,
            "B={b} quantized::hadamard_fwht inv max diff {diff_rec_fn}"
        );

        for dt in [DType::F16, DType::BF16] {
            let x_half = x.to_dtype(dt)?;
            let x_half_f32 = x_half.to_dtype(DType::F32)?;
            let ref_half = x_half_f32
                .broadcast_mul(&signs)?
                .reshape((rows * (width / b), b))?
                .matmul(&h_b)?
                .reshape((rows, width))?;
            let got_half = x_half.hadamard_fwht(b, Some(&signs))?;
            assert_eq!(got_half.dtype(), DType::F32);
            let diff_half = (&got_half - &ref_half)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff_half < 1e-5, "B={b} {dt:?}->F32 max diff {diff_half}");
        }
    }
    Ok(())
}

#[test]
fn q4k_repack_tile_and_decode_parity_across_m() -> Result<()> {
    let dev = Device::Cpu;
    let n = 64usize;
    let k = 512usize;
    let w_vals: Vec<f32> = (0..n * k)
        .map(|i| ((i * 41 + 17) % 127) as f32 * 0.025 - 1.55)
        .collect();
    let w = Tensor::from_vec(w_vals, (n, k), &dev)?;

    for dtype in [GgmlDType::Q4K, GgmlDType::Q8_0] {
        let qt = quantized::QTensor::quantize(&w, dtype)?;
        let w_deq = qt.dequantize(&dev)?;
        let qmm = quantized::QMatMul::from_qtensor(qt)?;

        for m in [1usize, 3, 4, 16] {
            let lhs_vals: Vec<f32> = (0..m * k)
                .map(|i| ((i * 29 + 7) % 113) as f32 * 0.02 - 1.1)
                .collect();
            let lhs_q_deq = match dtype {
                GgmlDType::Q4K => {
                    let mut q = vec![k_quants::BlockQ8K::zeros(); m * (k / k_quants::QK_K)];
                    for r in 0..m {
                        k_quants::BlockQ8K::from_float(
                            &lhs_vals[r * k..(r + 1) * k],
                            &mut q[r * (k / k_quants::QK_K)..(r + 1) * (k / k_quants::QK_K)],
                        );
                    }
                    let mut d = vec![0.0f32; m * k];
                    k_quants::BlockQ8K::to_float(&q, &mut d);
                    d
                }
                _ => {
                    let mut q = vec![k_quants::BlockQ8_0::zeros(); m * (k / k_quants::QK8_0)];
                    for r in 0..m {
                        k_quants::BlockQ8_0::from_float(
                            &lhs_vals[r * k..(r + 1) * k],
                            &mut q[r * (k / k_quants::QK8_0)..(r + 1) * (k / k_quants::QK8_0)],
                        );
                    }
                    let mut d = vec![0.0f32; m * k];
                    k_quants::BlockQ8_0::to_float(&q, &mut d);
                    d
                }
            };
            let lhs = Tensor::from_vec(lhs_vals, (m, k), &dev)?;
            let lhs_q_ref = Tensor::from_vec(lhs_q_deq, (m, k), &dev)?;
            let got = qmm.forward(&lhs)?;
            let want_exact_q = lhs_q_ref.matmul(&w_deq.t()?)?;
            let max_diff = (&got - &want_exact_q)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let max_ref = want_exact_q.abs()?.max_all()?.to_scalar::<f32>()?.max(1.0);
            assert!(
                max_diff / max_ref < 5e-4,
                "{dtype:?} m={m} QMatMul vs dequant(Q8)*dequant(W) rel diff {} >= 5e-4",
                max_diff / max_ref
            );
        }
    }
    Ok(())
}

// The batched CPU matmul must produce exactly the same values as running the input one row at a
// time: both paths call the same `vec_dot` kernels per output element, only the loop order differs.
// `n` is kept away from the repacked-kernel shapes (multiples of 4/8/16) so that this exercises the
// generic `k_quants::matmul` on every architecture, and `CustomOp1` is applied directly so that the
// float weight types are not dequantized by `QMatMul`.
#[test]
fn qmatmul_batched_rows_match_single_row_cpu() -> Result<()> {
    let dev = Device::Cpu;
    let (n, k) = (23usize, 512usize);
    for dtype in [
        GgmlDType::F32,
        GgmlDType::F16,
        GgmlDType::BF16,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_0,
        GgmlDType::Q8_1,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8K,
    ] {
        let w = Tensor::rand(-1f32, 1f32, (n, k), &dev)?;
        let qtensor = quantized::QTensor::quantize(&w, dtype)?;
        for m in [2usize, 3, 4, 7, 8, 9, 16, 17, 33, 64] {
            let lhs = Tensor::rand(-1f32, 1f32, (m, k), &dev)?;
            let batched = lhs.apply_op1_no_bwd(&qtensor)?.to_vec2::<f32>()?;
            for (row_idx, batched_row) in batched.iter().enumerate() {
                let row = lhs.narrow(0, row_idx, 1)?;
                let single = row.apply_op1_no_bwd(&qtensor)?.to_vec2::<f32>()?;
                assert_eq!(
                    batched_row, &single[0],
                    "{dtype:?} m={m}: row {row_idx} differs from the single-row result"
                );
            }
        }
    }
    Ok(())
}

// `k_quants::matmul` is a safe fn that writes `dst` through a raw pointer from the pool threads, so
// an undersized `dst` has to be rejected up front rather than written out of bounds.
#[test]
#[should_panic(expected = "dst too small")]
fn qmatmul_cpu_rejects_undersized_dst() {
    let (m, k, n) = (2, 32, 4);
    let lhs = vec![1f32; m * k];
    let rhs = vec![1f32; k * n];
    let mut rhs_t = vec![k_quants::BlockQ4_0::zeros(); n * k / 32];
    k_quants::BlockQ4_0::from_float(&rhs, &mut rhs_t);
    let mut dst = vec![0f32; n];
    let _ = k_quants::matmul((m, k, n), &lhs, &rhs_t, &mut dst);
}

// Timing harness for the CPU quantized matmul prefill path, not a correctness test. Run with:
// cargo test -p hanzo-ml --release --test quantized_tests -- --ignored --nocapture bench_qmatmul_prefill_cpu
#[test]
#[ignore]
fn bench_qmatmul_prefill_cpu() -> Result<()> {
    let dev = Device::Cpu;
    // (dtype, n, k, batch sizes). n = 2040 and n = 8184 are not multiples of 16, which keeps Q4K
    // and Q8_0 on the generic path on x86 even when the repacked kernels are available; the
    // 8184 x 8192 weights (38 MB / 71 MB) do not fit in a typical LLC.
    let cases: [(GgmlDType, usize, usize, &[usize]); 8] = [
        (GgmlDType::Q4K, 2048, 2048, &[1, 32, 128, 512]),
        (GgmlDType::Q8_0, 2048, 2048, &[1, 32, 128, 512]),
        (GgmlDType::Q4K, 2040, 2048, &[1, 32, 128, 512]),
        (GgmlDType::Q4_0, 2048, 2048, &[1, 32, 128, 512]),
        (GgmlDType::Q5K, 2048, 2048, &[1, 32, 128, 512]),
        (GgmlDType::Q2K, 2048, 2048, &[1, 32, 128, 512]),
        (GgmlDType::Q4K, 8184, 8192, &[1, 32, 128]),
        (GgmlDType::Q8_0, 8184, 8192, &[1, 32, 128]),
    ];
    for (dtype, n, k, ms) in cases {
        let w = Tensor::rand(-1f32, 1f32, (n, k), &dev)?;
        let matmul = quantized::QMatMul::from_qtensor(quantized::QTensor::quantize(&w, dtype)?)?;
        for &m in ms {
            let lhs = Tensor::rand(-1f32, 1f32, (m, k), &dev)?;
            for _ in 0..3 {
                std::hint::black_box(matmul.forward(&lhs)?);
            }
            let iters = (4096 / m).clamp(4, 200);
            let start = std::time::Instant::now();
            for _ in 0..iters {
                std::hint::black_box(matmul.forward(&lhs)?);
            }
            let secs = start.elapsed().as_secs_f64() / iters as f64;
            println!(
                "{dtype:?} n={n} k={k} m={m:>4}: {:>9.3} ms/call {:>9.0} rows/s",
                secs * 1e3,
                m as f64 / secs
            );
        }
    }
    Ok(())
}
