//! hanzo-nn ops on the Vulkan device against the CPU. Skips when no Vulkan GPU is present.
#![cfg(feature = "vulkan")]

use hanzo_ml::{Device, Tensor};

#[test]
fn sigmoid_matches_cpu() -> hanzo_ml::Result<()> {
    let dev = match Device::new_vulkan(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no Vulkan GPU ({e}); skipping");
            return Ok(());
        }
    };
    let x: Vec<f32> = (0..3000).map(|i| (i as f32 - 1500.0) / 97.0).collect();
    // A transposed view, so the kernel reads a strided input made contiguous first.
    let on = |d: &Device| -> hanzo_ml::Result<Vec<f32>> {
        let t = Tensor::from_vec(x.clone(), (1000, 3), d)?.t()?;
        hanzo_nn::ops::sigmoid(&t)?.flatten_all()?.to_vec1::<f32>()
    };
    let (want, got) = (on(&Device::Cpu)?, on(&dev)?);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(err < 1e-6, "sigmoid off by {err}");
    Ok(())
}

#[test]
fn rope_i_matches_cpu() -> hanzo_ml::Result<()> {
    let dev = match Device::new_vulkan(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no Vulkan GPU ({e}); skipping");
            return Ok(());
        }
    };
    for (b, h, t, d) in [(1usize, 4usize, 1usize, 64usize), (2, 4, 5, 32)] {
        let hd = d / 2;
        let src_v: Vec<f32> = (0..b * h * t * d)
            .map(|i| ((i as f32 * 0.31).sin()) * 1.25)
            .collect();
        let cos2d_v: Vec<f32> = (0..(t + 2) * hd)
            .map(|i| (i as f32 * 0.17).cos())
            .collect();
        let sin2d_v: Vec<f32> = (0..(t + 2) * hd)
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let cos3d_v: Vec<f32> = (0..b * t * hd)
            .map(|i| (i as f32 * 0.29 + 0.2).cos())
            .collect();
        let sin3d_v: Vec<f32> = (0..b * t * hd)
            .map(|i| (i as f32 * 0.29 + 0.2).sin())
            .collect();

        for (dtype, tol) in [
            (hanzo_ml::DType::F32, 1e-5f32),
            (hanzo_ml::DType::F16, 5e-3f32),
            (hanzo_ml::DType::BF16, 3e-2f32),
        ] {
            // 2D shared cos/sin (with non-zero start_offset via narrow)
            let run_2d = |d_dev: &Device| -> hanzo_ml::Result<Vec<f32>> {
                let xs =
                    Tensor::from_vec(src_v.clone(), (b, h, t, d), d_dev)?.to_dtype(dtype)?;
                let cos = Tensor::from_vec(cos2d_v.clone(), (t + 2, hd), d_dev)?
                    .narrow(0, 1, t)?
                    .to_dtype(dtype)?;
                let sin = Tensor::from_vec(sin2d_v.clone(), (t + 2, hd), d_dev)?
                    .narrow(0, 1, t)?
                    .to_dtype(dtype)?;
                hanzo_nn::rotary_emb::rope_i(&xs, &cos, &sin)?
                    .to_dtype(hanzo_ml::DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            let (want, got) = (run_2d(&Device::Cpu)?, run_2d(&dev)?);
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                err <= tol,
                "vulkan rope_i 2D {dtype:?} ({b},{h},{t},{d}) off by {err} > {tol}"
            );

            // 3D per-batch cos/sin
            let run_3d = |d_dev: &Device| -> hanzo_ml::Result<Vec<f32>> {
                let xs =
                    Tensor::from_vec(src_v.clone(), (b, h, t, d), d_dev)?.to_dtype(dtype)?;
                let cos =
                    Tensor::from_vec(cos3d_v.clone(), (b, t, hd), d_dev)?.to_dtype(dtype)?;
                let sin =
                    Tensor::from_vec(sin3d_v.clone(), (b, t, hd), d_dev)?.to_dtype(dtype)?;
                hanzo_nn::rotary_emb::rope_i(&xs, &cos, &sin)?
                    .to_dtype(hanzo_ml::DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            let (want, got) = (run_3d(&Device::Cpu)?, run_3d(&dev)?);
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                err <= tol,
                "vulkan rope_i 3D {dtype:?} ({b},{h},{t},{d}) off by {err} > {tol}"
            );
        }
    }
    Ok(())
}
