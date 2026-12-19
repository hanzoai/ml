//! Interleaved rotary embeddings. The device test is opt-in and must run
//! against a real adapter. CPU tests never initialize a Vulkan device.
use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::rotary_emb::rope_i;

#[test]
fn rotates_adjacent_pairs() -> Result<()> {
    let x = Tensor::from_vec(vec![1f32, 2., 3., 4.], (1, 1, 1, 4), &Device::Cpu)?;
    let c = Tensor::new(&[[0f32, -1.]], &Device::Cpu)?;
    let s = Tensor::new(&[[1f32, 0.]], &Device::Cpu)?;
    for ty in [DType::F32, DType::F16, DType::BF16, DType::F64] {
        let y = rope_i(&x.to_dtype(ty)?, &c.to_dtype(ty)?, &s.to_dtype(ty)?)?;
        assert_eq!(y.dtype(), ty);
        assert_eq!(
            y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            [-2., 1., -3., -4.]
        );
    }
    Ok(())
}

fn check_views(
    device: &Device,
    t: usize,
    batched_cos: bool,
    batched_sin: bool,
    extra_rows: (usize, usize),
) -> Result<()> {
    let (b, h, d) = (2, 3, 10);
    let values: Vec<f32> = (0..(b + 1) * h * t * d)
        .map(|i| ((i * 3 % 23) as f32 - 11.) / 8.)
        .collect();
    let table = |dev: &Device, batched: bool, rows: usize, prefix: usize, cosine: bool| {
        let n = if batched { b } else { 1 };
        let vals: Vec<f32> = (0..(n + prefix) * rows * (d / 2))
            .map(|i| {
                let angle = (i as f32 + 1.) * 0.17;
                if cosine {
                    angle.cos()
                } else {
                    angle.sin()
                }
            })
            .collect();
        let slice = Tensor::from_vec(vals, (n + prefix, rows, d / 2), dev)?.narrow(0, prefix, n)?;
        if batched {
            Ok(slice)
        } else {
            slice.squeeze(0)
        }
    };
    let inputs = |dev: &Device| -> Result<_> {
        let x = Tensor::from_vec(values.clone(), (b + 1, h, t, d), dev)?.narrow(0, 1, b)?;
        Ok((
            x,
            table(dev, batched_cos, t + extra_rows.0, 2, true)?,
            table(dev, batched_sin, t + extra_rows.1, 3, false)?,
        ))
    };

    // The DSL oracle accepts one table row per input row. Expand only in
    // this reference, never in the serving path.
    let (x, c, s) = inputs(&Device::Cpu)?;
    let expand = |table: &Tensor, batched: bool| -> Result<Vec<f32>> {
        let mut rows = Vec::new();
        for batch in 0..b {
            let local = if batched {
                table.get(batch)?
            } else {
                table.clone()
            };
            let cache = local.narrow(0, 0, t)?.flatten_all()?.to_vec1::<f32>()?;
            for _ in 0..h {
                rows.extend_from_slice(&cache);
            }
        }
        Ok(rows)
    };
    let expected = hanzo_kernel::rope::rope_ref(
        &x.flatten_all()?.to_vec1::<f32>()?,
        &expand(&c, batched_cos)?,
        &expand(&s, batched_sin)?,
        b * h * t,
        d,
        true,
    );
    let (x, c, s) = inputs(device)?;
    if device.is_cpu() {
        let fallback = hanzo_nn::rotary_emb::rope_i_slow(&x, &c, &s)?;
        let v = fallback.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(v.len(), expected.len());
        for (&a, &e) in v.iter().zip(&expected) {
            assert!((a - e).abs() < 1e-5, "tensor path got {a}, expected {e}");
        }
    }
    let actual = rope_i(&x, &c, &s)?;
    assert_eq!(actual.dims(), &[b, h, t, d]);
    assert!(actual.device().same_device(device));
    let actual = actual.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(expected.len(), b * h * t * d);
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() < 1e-5, "element {i}: got {a}, expected {e}");
    }
    Ok(())
}

fn check_all(device: &Device) -> Result<()> {
    for t in [1, 5] {
        for (c, s) in [(false, false), (true, true), (true, false), (false, true)] {
            for extra in [(0, 0), (1, 0), (0, 1), (1, 2)] {
                check_views(device, t, c, s, extra)?;
            }
        }
    }
    let xs = Tensor::zeros((2, 3, 5, 8), DType::F32, device)?;
    let short = Tensor::zeros((4, 4), DType::F32, device)?;
    assert!(rope_i(&xs, &short, &short).is_err());
    let wrong_batch = Tensor::zeros((3, 5, 4), DType::F32, device)?;
    assert!(rope_i(&xs, &wrong_batch, &wrong_batch).is_err());
    let uint = Tensor::zeros((5, 4), DType::U32, device)?;
    assert!(rope_i(&xs, &uint, &uint).is_err());
    let fp = Tensor::zeros((5, 4), DType::F32, device)?;
    assert!(rope_i(&xs, &fp, &uint).is_err());
    let odd = Tensor::zeros((2, 3, 5, 9), DType::F32, device)?;
    assert!(rope_i(&odd, &fp, &fp).is_err());
    let empty = xs.narrow(0, 0, 0)?;
    assert_eq!(rope_i(&empty, &fp, &fp)?.dims(), empty.dims());
    Ok(())
}

#[test]
fn cpu_interleaved_views() -> Result<()> {
    check_all(&Device::Cpu)
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan adapter"]
fn vulkan_interleaved_matches_cpu() -> Result<()> {
    check_all(&Device::new_vulkan(0)?)
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a real rocm adapter"]
fn rocm_interleaved_matches_cpu() -> Result<()> {
    check_all(&Device::new_rocm(0)?)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real cuda adapter"]
fn cuda_interleaved_matches_cpu() -> Result<()> {
    check_all(&Device::new_cuda(0)?)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires a real metal adapter"]
fn metal_interleaved_matches_cpu() -> Result<()> {
    check_all(&Device::new_metal(0)?)
}
