//! What backprop needs on ROCm beyond the forward pass: `cmp` (the masks behind the relu, abs,
//! maximum and minimum gradients) and `index_add` (the gradient of `index_select`), checked
//! against the CPU as the oracle.
//!
//! The CPU half runs everywhere and pins the fixture to hand-computed values, so a wrong oracle
//! cannot quietly agree with a wrong kernel. The ROCm half (feature `rocm`) runs the same cases on
//! the GPU for every dtype the kernels cover and demands bit-identical results: every value is a
//! small integer that each dtype here, bf16 included, represents exactly.

use hanzo_ml::{DType, Device, Result, Tensor, Var};

// Every dtype the ROCm cmp and index_add kernels cover.
const DTYPES: [DType; 7] = [
    DType::F32,
    DType::F64,
    DType::U8,
    DType::U32,
    DType::I64,
    DType::BF16,
    DType::F16,
];

fn flat(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

/// Every case, as (name, flattened result).
fn cases(device: &Device, dtype: DType) -> Result<Vec<(&'static str, Vec<f32>)>> {
    let cpu = &Device::Cpu;
    let put = |t: Tensor| t.to_dtype(dtype)?.to_device(device);
    let a = put(Tensor::new(&[[0f32, 1., 2.], [3., 4., 5.]], cpu)?)?;
    let b = put(Tensor::new(&[[2f32, 1., 0.], [3., 5., 4.]], cpu)?)?;
    let row = put(Tensor::new(&[[2f32, 4., 1.]], cpu)?)?;
    let src = put(Tensor::arange(0f32, 9., cpu)?.reshape((3, 3))?)?;
    let base = put(Tensor::arange(0f32, 12., cpu)?.reshape((3, 4))?)?;
    let ones0 = Tensor::ones((4, 3), dtype, device)?;
    let ones1 = Tensor::ones((3, 4), dtype, device)?;
    let ids = Tensor::new(&[3u32, 0, 3], cpu)?;
    let ids0 = ids.to_device(device)?;
    let ids8 = ids.to_dtype(DType::U8)?.to_device(device)?;
    let ids64 = ids.to_dtype(DType::I64)?.to_device(device)?;
    let ids1 = Tensor::new(&[1u32, 1, 3], cpu)?.to_device(device)?;
    Ok(vec![
        ("eq", flat(&a.eq(&b)?)?),
        ("ne", flat(&a.ne(&b)?)?),
        ("lt", flat(&a.lt(&b)?)?),
        ("le", flat(&a.le(&b)?)?),
        ("gt", flat(&a.gt(&b)?)?),
        ("ge", flat(&a.ge(&b)?)?),
        ("lt_strided", flat(&a.t()?.lt(&b.t()?)?)?),
        ("ge_broadcast", flat(&a.broadcast_ge(&row)?)?),
        ("index_add_dim0", flat(&ones0.index_add(&ids0, &src, 0)?)?),
        ("index_add_u8", flat(&ones0.index_add(&ids8, &src, 0)?)?),
        ("index_add_i64", flat(&ones0.index_add(&ids64, &src, 0)?)?),
        ("index_add_dim1", flat(&ones1.index_add(&ids1, &src, 1)?)?),
        ("index_add_t", flat(&base.t()?.index_add(&ids0, &src, 0)?)?),
    ])
}

fn case<'a>(cases: &'a [(&'static str, Vec<f32>)], name: &str) -> &'a [f32] {
    &cases.iter().find(|(n, _)| *n == name).unwrap().1
}

// Row 0 takes source row 1; row 3 takes source rows 0 and 2.
#[rustfmt::skip]
const INDEX_ADD_DIM0: [f32; 12] = [
    4.0, 5.0, 6.0,
    1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
    7.0, 9.0, 11.0,
];

#[rustfmt::skip]
const INDEX_ADD_DIM1: [f32; 12] = [
    1.0, 2.0, 1.0, 3.0,
    1.0, 8.0, 1.0, 6.0,
    1.0, 14.0, 1.0, 9.0,
];

#[rustfmt::skip]
const INDEX_ADD_T: [f32; 12] = [
    3.0, 8.0, 13.0,
    1.0, 5.0, 9.0,
    2.0, 6.0, 10.0,
    9.0, 15.0, 21.0,
];

#[test]
fn cpu_oracle_is_pinned() -> Result<()> {
    for dtype in DTYPES {
        let c = cases(&Device::Cpu, dtype)?;
        let pin = |name: &str, want: &[f32]| assert_eq!(case(&c, name), want, "{dtype:?} {name}");
        pin("eq", &[0., 1., 0., 1., 0., 0.]);
        pin("ne", &[1., 0., 1., 0., 1., 1.]);
        pin("lt", &[1., 0., 0., 0., 1., 0.]);
        pin("le", &[1., 1., 0., 1., 1., 0.]);
        pin("gt", &[0., 0., 1., 0., 0., 1.]);
        pin("ge", &[0., 1., 1., 1., 0., 1.]);
        pin("lt_strided", &[1., 0., 0., 1., 0., 0.]);
        pin("ge_broadcast", &[0., 0., 1., 1., 1., 1.]);
        pin("index_add_dim0", &INDEX_ADD_DIM0);
        pin("index_add_u8", &INDEX_ADD_DIM0);
        pin("index_add_i64", &INDEX_ADD_DIM0);
        pin("index_add_dim1", &INDEX_ADD_DIM1);
        pin("index_add_t", &INDEX_ADD_T);
    }
    Ok(())
}

/// The gradient of `(relu(w[ids]) * c).sum()` with respect to `w`: relu's backward is a `ge` mask
/// and `index_select`'s is an `index_add`.
fn grad(device: &Device, dtype: DType) -> Result<Vec<f32>> {
    let cpu = &Device::Cpu;
    let put = |t: Tensor| t.to_dtype(dtype)?.to_device(device);
    let w = Var::from_tensor(&put(Tensor::arange(-6f32, 6., cpu)?.reshape((4, 3))?)?)?;
    let c = put(Tensor::arange(1f32, 10., cpu)?.reshape((3, 3))?)?;
    let ids = Tensor::new(&[3u32, 0, 3], cpu)?.to_device(device)?;
    let loss = (w.index_select(&ids, 0)?.relu()? * c)?.sum_all()?;
    flat(loss.backward()?.get(&w).unwrap())
}

#[test]
fn cpu_grad_is_pinned() -> Result<()> {
    for dtype in [DType::F32, DType::BF16] {
        let want = [0., 0., 0., 0., 0., 0., 0., 0., 0., 8., 10., 12.];
        assert_eq!(grad(&Device::Cpu, dtype)?, want, "{dtype:?}");
    }
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_matches_cpu() -> Result<()> {
    let rocm = Device::new_rocm(0)?;
    for dtype in DTYPES {
        let want = cases(&Device::Cpu, dtype)?;
        let got = cases(&rocm, dtype)?;
        for ((name, want), (_, got)) in want.iter().zip(got.iter()) {
            assert_eq!(got, want, "{dtype:?} {name}");
        }
    }
    for dtype in [DType::F32, DType::BF16] {
        let want = grad(&Device::Cpu, dtype)?;
        assert_eq!(grad(&rocm, dtype)?, want, "{dtype:?} grad");
    }
    Ok(())
}

#[cfg(feature = "rocm")]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_tanh_fwd_and_bwd_matches_cpu() -> Result<()> {
    let cpu = &Device::Cpu;
    let rocm = &Device::new_rocm(0)?;
    let data: Vec<f32> = (0..1024)
        .map(|i| ((i * 7919) % 2001) as f32 / 250.0 - 4.0)
        .collect();
    let weight: Vec<f32> = (0..1024)
        .map(|i| ((i * 104729) % 1001) as f32 / 500.0 - 1.0)
        .collect();

    for (dtype, tol) in [
        (DType::F32, 1e-5f32),
        (DType::F64, 1e-5f32),
        (DType::F16, 1e-2f32),
        (DType::BF16, 2e-2f32),
    ] {
        let x_cpu = Tensor::from_vec(data.clone(), (32, 32), cpu)?.to_dtype(dtype)?;
        let w_cpu = Tensor::from_vec(weight.clone(), (32, 32), cpu)?.to_dtype(dtype)?;
        let v_cpu = Var::from_tensor(&x_cpu)?;
        let y_cpu = v_cpu.as_tensor().tanh()?;
        let g_cpu = (&y_cpu * &w_cpu)?.sum_all()?.backward()?;
        let dx_cpu = g_cpu.get(&v_cpu).unwrap();

        let x_gpu = x_cpu.to_device(rocm)?;
        let w_gpu = w_cpu.to_device(rocm)?;
        let v_gpu = Var::from_tensor(&x_gpu)?;
        let y_gpu = v_gpu.as_tensor().tanh()?;
        let g_gpu = (&y_gpu * &w_gpu)?.sum_all()?.backward()?;
        let dx_gpu = g_gpu.get(&v_gpu).unwrap();

        let fwd_diff = max_abs_diff(&flat(&y_cpu)?, &flat(&y_gpu)?);
        let bwd_diff = max_abs_diff(&flat(dx_cpu)?, &flat(dx_gpu)?);
        println!("tanh {dtype:?}: fwd_max_abs_diff={fwd_diff:.3e} bwd_max_abs_diff={bwd_diff:.3e}");
        assert!(fwd_diff < tol, "tanh {dtype:?} fwd off by {fwd_diff}");
        assert!(bwd_diff < tol, "tanh {dtype:?} bwd off by {bwd_diff}");
    }

    // Strided (transposed) input parity.
    let x_cpu = Tensor::from_vec(data, (32, 32), cpu)?;
    let x_gpu = x_cpu.to_device(rocm)?;
    let y_cpu = x_cpu.t()?.tanh()?;
    let y_gpu = x_gpu.t()?.tanh()?;
    let strided_diff = max_abs_diff(&flat(&y_cpu)?, &flat(&y_gpu)?);
    println!("tanh F32 strided: fwd_max_abs_diff={strided_diff:.3e}");
    assert!(strided_diff < 1e-5, "strided tanh off by {strided_diff}");
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_maximum_minimum_fwd_and_bwd_matches_cpu() -> Result<()> {
    let cpu = &Device::Cpu;
    let rocm = &Device::new_rocm(0)?;
    // Include strict inequalities AND exact ties (every 7th element) to exercise cmp + 0.5 tie-split.
    let lhs_data: Vec<f32> = (0..512)
        .map(|i| ((i * 37) % 101) as f32 / 10.0 - 5.0)
        .collect();
    let rhs_data: Vec<f32> = (0..512)
        .map(|i| {
            if i % 7 == 0 {
                lhs_data[i]
            } else {
                ((i * 53 + 11) % 101) as f32 / 10.0 - 5.0
            }
        })
        .collect();
    let weight_data: Vec<f32> = (0..512)
        .map(|i| ((i * 29 + 3) % 97) as f32 / 40.0 - 1.2)
        .collect();

    for (dtype, tol) in [
        (DType::F32, 1e-5f32),
        (DType::F64, 1e-5f32),
        (DType::F16, 1e-2f32),
        (DType::BF16, 2e-2f32),
    ] {
        let a_cpu = Tensor::from_vec(lhs_data.clone(), (16, 32), cpu)?.to_dtype(dtype)?;
        let b_cpu = Tensor::from_vec(rhs_data.clone(), (16, 32), cpu)?.to_dtype(dtype)?;
        let w_cpu = Tensor::from_vec(weight_data.clone(), (16, 32), cpu)?.to_dtype(dtype)?;

        let va_cpu = Var::from_tensor(&a_cpu)?;
        let vb_cpu = Var::from_tensor(&b_cpu)?;
        let max_cpu = va_cpu.as_tensor().maximum(vb_cpu.as_tensor())?;
        let min_cpu = va_cpu.as_tensor().minimum(vb_cpu.as_tensor())?;
        let loss_cpu = ((&max_cpu * &w_cpu)? + (&min_cpu * (&w_cpu * 0.5)?)?)?.sum_all()?;
        let g_cpu = loss_cpu.backward()?;

        let va_gpu = Var::from_tensor(&a_cpu.to_device(rocm)?)?;
        let vb_gpu = Var::from_tensor(&b_cpu.to_device(rocm)?)?;
        let w_gpu = w_cpu.to_device(rocm)?;
        let max_gpu = va_gpu.as_tensor().maximum(vb_gpu.as_tensor())?;
        let min_gpu = va_gpu.as_tensor().minimum(vb_gpu.as_tensor())?;
        let loss_gpu = ((&max_gpu * &w_gpu)? + (&min_gpu * (&w_gpu * 0.5)?)?)?.sum_all()?;
        let g_gpu = loss_gpu.backward()?;

        let max_fwd = max_abs_diff(&flat(&max_cpu)?, &flat(&max_gpu)?);
        let min_fwd = max_abs_diff(&flat(&min_cpu)?, &flat(&min_gpu)?);
        let da_diff = max_abs_diff(
            &flat(g_cpu.get(&va_cpu).unwrap())?,
            &flat(g_gpu.get(&va_gpu).unwrap())?,
        );
        let db_diff = max_abs_diff(
            &flat(g_cpu.get(&vb_cpu).unwrap())?,
            &flat(g_gpu.get(&vb_gpu).unwrap())?,
        );
        println!(
            "maximum/minimum {dtype:?}: max_fwd={max_fwd:.3e} min_fwd={min_fwd:.3e} da={da_diff:.3e} db={db_diff:.3e}"
        );
        assert!(max_fwd < tol, "maximum {dtype:?} fwd off by {max_fwd}");
        assert!(min_fwd < tol, "minimum {dtype:?} fwd off by {min_fwd}");
        assert!(
            da_diff < tol,
            "maximum/minimum {dtype:?} da off by {da_diff}"
        );
        assert!(
            db_diff < tol,
            "maximum/minimum {dtype:?} db off by {db_diff}"
        );
    }
    Ok(())
}
