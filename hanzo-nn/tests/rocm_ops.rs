//! hanzo-nn's custom ops on a ROCm device against their formulas.
#![cfg(feature = "rocm")]

use hanzo_ml::{DType, Device, Result, Tensor, Var};

fn flat_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// `ops::sigmoid` is one kernel on ROCm, computed in f32 and rounded once to the tensor's dtype.
#[test]
fn sigmoid_matches_the_formula_in_every_float_dtype() -> Result<()> {
    let gpu = Device::new_rocm(0)?;
    let x: Vec<f32> = (0..4099)
        .map(|i| ((i * 7919) % 2001) as f32 / 125.0 - 8.0)
        .collect();
    for (dtype, bound) in [
        (DType::F32, 1e-6),
        (DType::F64, 1e-6),
        (DType::F16, 1e-3),
        (DType::BF16, 1e-2),
    ] {
        let xg = Tensor::from_vec(x.clone(), x.len(), &gpu)?.to_dtype(dtype)?;
        // The kernel sees the input rounded to its dtype.
        let seen = xg.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let got = hanzo_nn::ops::sigmoid(&xg)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let worst = got
            .iter()
            .zip(&seen)
            .map(|(g, v)| (*g as f64 - 1.0 / (1.0 + (-*v as f64).exp())).abs())
            .fold(0f64, f64::max);
        println!("sigmoid {dtype:?}: {worst:.2e}");
        assert!(worst < bound, "sigmoid {dtype:?} off by {worst}");
    }
    // A strided view goes through the same kernel.
    let m = Tensor::from_vec(x[..4096].to_vec(), (64, 64), &gpu)?;
    let got = hanzo_nn::ops::sigmoid(&m.t()?)?;
    let want = hanzo_nn::ops::sigmoid(&m.t()?.to_device(&Device::Cpu)?)?;
    let diff = (got.to_device(&Device::Cpu)? - want)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(diff < 1e-6, "transposed sigmoid off by {diff}");
    Ok(())
}

#[test]
fn sigmoid_fwd_and_bwd_matches_cpu() -> Result<()> {
    let cpu = &Device::Cpu;
    let gpu = &Device::new_rocm(0)?;
    let x: Vec<f32> = (0..1024)
        .map(|i| ((i * 7919) % 2001) as f32 / 160.0 - 6.0)
        .collect();
    let w: Vec<f32> = (0..1024)
        .map(|i| ((i * 3571) % 997) as f32 / 500.0 - 1.0)
        .collect();
    for (dtype, tol) in [
        (DType::F32, 1e-5f32),
        (DType::F64, 1e-5f32),
        (DType::F16, 1e-2f32),
        (DType::BF16, 2e-2f32),
    ] {
        let x_cpu = Tensor::from_vec(x.clone(), (32, 32), cpu)?.to_dtype(dtype)?;
        let w_cpu = Tensor::from_vec(w.clone(), (32, 32), cpu)?.to_dtype(dtype)?;
        let v_cpu = Var::from_tensor(&x_cpu)?;
        let y_cpu = hanzo_nn::ops::sigmoid(v_cpu.as_tensor())?;
        let g_cpu = (&y_cpu * &w_cpu)?.sum_all()?.backward()?;

        let v_gpu = Var::from_tensor(&x_cpu.to_device(gpu)?)?;
        let w_gpu = w_cpu.to_device(gpu)?;
        let y_gpu = hanzo_nn::ops::sigmoid(v_gpu.as_tensor())?;
        let g_gpu = (&y_gpu * &w_gpu)?.sum_all()?.backward()?;

        let fwd_diff = max_abs_diff(&flat_f32(&y_cpu)?, &flat_f32(&y_gpu)?);
        let bwd_diff = max_abs_diff(
            &flat_f32(g_cpu.get(&v_cpu).unwrap())?,
            &flat_f32(g_gpu.get(&v_gpu).unwrap())?,
        );
        println!(
            "sigmoid {dtype:?}: fwd_max_abs_diff={fwd_diff:.3e} bwd_max_abs_diff={bwd_diff:.3e}"
        );
        assert!(fwd_diff < tol, "sigmoid {dtype:?} fwd off by {fwd_diff}");
        assert!(bwd_diff < tol, "sigmoid {dtype:?} bwd off by {bwd_diff}");
    }
    Ok(())
}

#[test]
fn cross_entropy_fwd_and_bwd_matches_cpu() -> Result<()> {
    let cpu = &Device::Cpu;
    let gpu = &Device::new_rocm(0)?;
    let (batch, classes) = (16usize, 64usize);
    let mut logits_data: Vec<f32> = (0..batch * classes)
        .map(|i| ((i * 7919 + 17) % 1009) as f32 / 150.0 - 3.3)
        .collect();
    // Inject a max-logit tie on row 3 to exercise ReduceOp::Max backward `eq` tie handling.
    logits_data[3 * classes + 5] = 4.25;
    logits_data[3 * classes + 19] = 4.25;
    let targets_u32: Vec<u32> = (0..batch)
        .map(|b| ((b * 13 + 7) % classes) as u32)
        .collect();

    for (dtype, tol) in [
        (DType::F32, 1e-5f32),
        (DType::F64, 1e-5f32),
        (DType::F16, 2e-2f32),
        (DType::BF16, 5e-2f32),
    ] {
        let l_cpu =
            Tensor::from_vec(logits_data.clone(), (batch, classes), cpu)?.to_dtype(dtype)?;
        let t_cpu = Tensor::from_vec(targets_u32.clone(), batch, cpu)?;
        let v_cpu = Var::from_tensor(&l_cpu)?;
        let loss_cpu = hanzo_nn::loss::cross_entropy(v_cpu.as_tensor(), &t_cpu)?;
        let g_cpu = loss_cpu.backward()?;

        let v_gpu = Var::from_tensor(&l_cpu.to_device(gpu)?)?;
        let t_gpu = t_cpu.to_device(gpu)?;
        let loss_gpu = hanzo_nn::loss::cross_entropy(v_gpu.as_tensor(), &t_gpu)?;
        let g_gpu = loss_gpu.backward()?;

        let fwd_diff = max_abs_diff(&flat_f32(&loss_cpu)?, &flat_f32(&loss_gpu)?);
        let bwd_diff = max_abs_diff(
            &flat_f32(g_cpu.get(&v_cpu).unwrap())?,
            &flat_f32(g_gpu.get(&v_gpu).unwrap())?,
        );
        println!(
            "cross_entropy {dtype:?}: fwd_max_abs_diff={fwd_diff:.3e} bwd_max_abs_diff={bwd_diff:.3e}"
        );
        assert!(
            fwd_diff < tol,
            "cross_entropy {dtype:?} fwd off by {fwd_diff}"
        );
        assert!(
            bwd_diff < tol,
            "cross_entropy {dtype:?} bwd off by {bwd_diff}"
        );
    }
    Ok(())
}
