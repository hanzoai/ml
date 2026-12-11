#![cfg(feature = "rocm")]

use hanzo_ml::{DType, Device, Result, Tensor, D};

fn rocm_dev() -> Option<Device> {
    Device::new_rocm(0).ok()
}

#[test]
fn rocm_argmax_argmin_returns_u32_and_matches_cpu_all_dtypes() -> Result<()> {
    let Some(dev) = rocm_dev() else {
        eprintln!("[rocm_reduce_parity] skip: no ROCm device");
        return Ok(());
    };

    // Multi-row float/int tensors including non-power-of-two lengths and ties.
    let data: Vec<f32> = (0..4 * 37)
        .map(|i| {
            let row = i / 37;
            let col = i % 37;
            let base = ((col * 17 + row * 13) % 29) as f32 - 10.0;
            if col == 5 + row * 7 {
                42.0
            } else if col == 25 + row {
                42.0 // tie with earlier index; lowest index must win
            } else if col == 3 + row * 5 {
                -50.0
            } else {
                base
            }
        })
        .collect();

    for dtype in [DType::F32, DType::F16, DType::BF16, DType::F64] {
        let cpu_t = Tensor::from_vec(data.clone(), (4, 37), &Device::Cpu)?.to_dtype(dtype)?;
        let gpu_t = cpu_t.to_device(&dev)?;

        let cpu_argmax = cpu_t.argmax(D::Minus1)?;
        let gpu_argmax = gpu_t.argmax(D::Minus1)?;
        assert_eq!(
            gpu_argmax.dtype(),
            DType::U32,
            "argmax({dtype:?}) must return DType::U32, got {:?}",
            gpu_argmax.dtype()
        );
        assert_eq!(
            gpu_argmax.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            cpu_argmax.to_vec1::<u32>()?,
            "argmax({dtype:?}) mismatch vs CPU"
        );

        let cpu_argmin = cpu_t.argmin(D::Minus1)?;
        let gpu_argmin = gpu_t.argmin(D::Minus1)?;
        assert_eq!(
            gpu_argmin.dtype(),
            DType::U32,
            "argmin({dtype:?}) must return DType::U32, got {:?}",
            gpu_argmin.dtype()
        );
        assert_eq!(
            gpu_argmin.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            cpu_argmin.to_vec1::<u32>()?,
            "argmin({dtype:?}) mismatch vs CPU"
        );

        // Non-last axis reduction (dim = 0)
        let cpu_am0 = cpu_t.argmax(0)?;
        let gpu_am0 = gpu_t.argmax(0)?;
        assert_eq!(gpu_am0.dtype(), DType::U32);
        assert_eq!(
            gpu_am0.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            cpu_am0.to_vec1::<u32>()?,
            "argmax(dim=0, {dtype:?}) mismatch vs CPU"
        );
    }

    // Integer dtypes (U8/U32/I64): U8 especially caught buffer-size mismatch (1-byte alloc vs 4-byte u32 write).
    let u8_data: Vec<u8> = (0..4 * 37)
        .map(|i| {
            let row = i / 37;
            let col = i % 37;
            if col == 11 + row * 4 {
                250
            } else if col == 2 + row * 3 {
                1
            } else {
                ((col * 7 + row * 5) % 100 + 10) as u8
            }
        })
        .collect();
    let cpu_u8 = Tensor::from_vec(u8_data, (4, 37), &Device::Cpu)?;
    for dtype in [DType::U8, DType::U32, DType::I64] {
        let c = cpu_u8.to_dtype(dtype)?;
        let g = c.to_device(&dev)?;
        let c_am = c.argmax(D::Minus1)?;
        let g_am = g.argmax(D::Minus1)?;
        assert_eq!(g_am.dtype(), DType::U32);
        assert_eq!(
            g_am.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            c_am.to_vec1::<u32>()?,
            "argmax({dtype:?}) mismatch"
        );
        let c_an = c.argmin(D::Minus1)?;
        let g_an = g.argmin(D::Minus1)?;
        assert_eq!(g_an.dtype(), DType::U32);
        assert_eq!(
            g_an.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            c_an.to_vec1::<u32>()?,
            "argmin({dtype:?}) mismatch"
        );
    }

    Ok(())
}

#[test]
fn rocm_argmax_large_vocab_248320_matches_cpu() -> Result<()> {
    let Some(dev) = rocm_dev() else {
        eprintln!("[rocm_reduce_parity] skip: no ROCm device");
        return Ok(());
    };

    const VOCAB: usize = 248_320;
    let targets = [1340usize, 76_938, 0, VOCAB - 1];
    let mut vals = vec![-1.5f32; targets.len() * VOCAB];
    for (row, &tok) in targets.iter().enumerate() {
        vals[row * VOCAB + tok] = 31.75;
    }

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let cpu_t = Tensor::from_vec(vals.clone(), (targets.len(), VOCAB), &Device::Cpu)?
            .to_dtype(dtype)?;
        let gpu_t = cpu_t.to_device(&dev)?;
        let gpu_am = gpu_t.argmax(D::Minus1)?;
        assert_eq!(
            gpu_am.dtype(),
            DType::U32,
            "large vocab argmax({dtype:?}) returned {:?}",
            gpu_am.dtype()
        );
        let got = gpu_am.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
        let want: Vec<u32> = targets.iter().map(|&t| t as u32).collect();
        assert_eq!(got, want, "large vocab argmax({dtype:?}) mismatch");
    }

    Ok(())
}
