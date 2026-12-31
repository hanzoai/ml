use hanzo_ml::{Device, Result, Tensor};

#[cfg(any(feature = "wgpu", feature = "metal"))]
fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let diff = (g - w).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={g} want={w} diff={diff} > tol={tol}"
        );
    }
}

#[test]
fn wgpu_metal_cpu_nn_lowering_parity() -> Result<()> {
    let cpu = Device::Cpu;
    let x_cpu = Tensor::from_vec(
        vec![1.0f32, -2.0, 3.5, 0.25, -1.5, 2.0, 0.5, -0.75],
        (2, 4),
        &cpu,
    )?;
    let alpha_cpu = Tensor::from_vec(vec![1.2f32, 0.8, -0.5, 1.5], (4,), &cpu)?;
    let beta_cpu = Tensor::from_vec(vec![0.1f32, -0.2, 0.3, 0.0], (4,), &cpu)?;
    let ln_ref = hanzo_nn::ops::layer_norm(&x_cpu, &alpha_cpu, &beta_cpu, 1e-5)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(ln_ref.len(), 8);

    // RoPE inputs: [b=1, h=2, t=2, d=4] and [b=1, t=2, h=2, d=4]
    let src_cpu = Tensor::from_vec(
        (0..16).map(|i| (i as f32 - 7.0) * 0.25).collect::<Vec<_>>(),
        (1, 2, 2, 4),
        &cpu,
    )?;
    let cos_cpu = Tensor::from_vec(vec![0.9f32, 0.7, 0.6, 0.8], (2, 2), &cpu)?;
    let sin_cpu = Tensor::from_vec(vec![0.4f32, 0.7, 0.8, 0.6], (2, 2), &cpu)?;
    let rope_i_ref = hanzo_nn::rotary_emb::rope_i(&src_cpu, &cos_cpu, &sin_cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let rope_thd_ref = hanzo_nn::rotary_emb::rope_thd(&src_cpu, &cos_cpu, &sin_cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(rope_i_ref.len(), 16);
    assert_eq!(rope_thd_ref.len(), 16);

    #[cfg(feature = "wgpu")]
    if let Ok(wgpu_dev) = Device::new_wgpu(0) {
        if let Device::Wgpu(wd) = &wgpu_dev {
            assert!(
                wd.safe_workgroup_storage_bytes() <= 32 * 1024,
                "wgpu safe shared mem exceeded 32 KiB: {}",
                wd.safe_workgroup_storage_bytes()
            );
            assert!(wd.max_compute_invocations_per_workgroup() >= 64);
        }

        let x_w = x_cpu.to_device(&wgpu_dev)?;
        let a_w = alpha_cpu.to_device(&wgpu_dev)?;
        let b_w = beta_cpu.to_device(&wgpu_dev)?;
        let ln_w = hanzo_nn::ops::layer_norm(&x_w, &a_w, &b_w, 1e-5)?
            .to_device(&cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_close(&ln_w, &ln_ref, 1e-4, "wgpu layer_norm");

        let s_w = src_cpu.to_device(&wgpu_dev)?;
        let c_w = cos_cpu.to_device(&wgpu_dev)?;
        let sn_w = sin_cpu.to_device(&wgpu_dev)?;
        let ri_w = hanzo_nn::rotary_emb::rope_i(&s_w, &c_w, &sn_w)?
            .to_device(&cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_close(&ri_w, &rope_i_ref, 1e-5, "wgpu rope_i");

        let rt_w = hanzo_nn::rotary_emb::rope_thd(&s_w, &c_w, &sn_w)?
            .to_device(&cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_close(&rt_w, &rope_thd_ref, 1e-5, "wgpu rope_thd");

        // GQA SDPA parity: q [1, 4, 2, 32], k/v [1, 2, 2, 32]
        let q_cpu = Tensor::from_vec(
            (0..(4 * 2 * 32))
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect::<Vec<_>>(),
            (1, 4, 2, 32),
            &cpu,
        )?;
        let k_cpu = Tensor::from_vec(
            (0..(2 * 2 * 32))
                .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
                .collect::<Vec<_>>(),
            (1, 2, 2, 32),
            &cpu,
        )?;
        let v_cpu = Tensor::from_vec(
            (0..(2 * 2 * 32))
                .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
                .collect::<Vec<_>>(),
            (1, 2, 2, 32),
            &cpu,
        )?;
        let scale = 1.0f32 / (32.0f32).sqrt();
        // Explicit CPU reference for causal GQA (each KV head repeated contiguously: [h0, h0, h1, h1]).
        let k_rep = k_cpu
            .unsqueeze(2)?
            .repeat((1, 1, 2, 1, 1))?
            .reshape((1, 4, 2, 32))?;
        let v_rep = v_cpu
            .unsqueeze(2)?
            .repeat((1, 1, 2, 1, 1))?
            .reshape((1, 4, 2, 32))?;
        let scores = (q_cpu.matmul(&k_rep.transpose(2, 3)?)? * (scale as f64))?;
        let mask = Tensor::from_vec(
            vec![0.0f32, f32::NEG_INFINITY, 0.0, 0.0],
            (1, 1, 2, 2),
            &cpu,
        )?;
        let probs = hanzo_nn::ops::softmax_last_dim(&scores.broadcast_add(&mask)?)?;
        let sdpa_ref = probs.matmul(&v_rep)?.flatten_all()?.to_vec1::<f32>()?;

        let sdpa_w = hanzo_nn::ops::sdpa(
            &q_cpu.to_device(&wgpu_dev)?,
            &k_cpu.to_device(&wgpu_dev)?,
            &v_cpu.to_device(&wgpu_dev)?,
            None,
            true,
            scale,
            1.0,
        )?
        .to_device(&cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_close(&sdpa_w, &sdpa_ref, 1e-4, "wgpu sdpa gqa causal");
    }

    #[cfg(feature = "metal")]
    if let Ok(metal_dev) = Device::new_metal(0) {
        let ln_m = hanzo_nn::ops::layer_norm(
            &x_cpu.to_device(&metal_dev)?,
            &alpha_cpu.to_device(&metal_dev)?,
            &beta_cpu.to_device(&metal_dev)?,
            1e-5,
        )?
        .to_device(&cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_close(&ln_m, &ln_ref, 1e-4, "metal layer_norm");

        let ri_m = hanzo_nn::rotary_emb::rope_i(
            &src_cpu.to_device(&metal_dev)?,
            &cos_cpu.to_device(&metal_dev)?,
            &sin_cpu.to_device(&metal_dev)?,
        )?
        .to_device(&cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_close(&ri_m, &rope_i_ref, 1e-5, "metal rope_i");

        let rt_m = hanzo_nn::rotary_emb::rope_thd(
            &src_cpu.to_device(&metal_dev)?,
            &cos_cpu.to_device(&metal_dev)?,
            &sin_cpu.to_device(&metal_dev)?,
        )?
        .to_device(&cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_close(&rt_m, &rope_thd_ref, 1e-5, "metal rope_thd");
    }

    Ok(())
}

#[test]
fn wgpu_metal_cpu_nn_throughput_bench() -> Result<()> {
    use std::time::Instant;

    let cpu = Device::Cpu;
    let warmup = 2usize;
    let iters = 10usize;

    let bench_device = |tag: &str, dev: &Device| -> Result<()> {
        // 1) LayerNorm: [256, 1024]
        let x = Tensor::randn(0.0f32, 1.0, (256, 1024), dev)?;
        let a = Tensor::ones((1024,), hanzo_ml::DType::F32, dev)?;
        let b = Tensor::zeros((1024,), hanzo_ml::DType::F32, dev)?;
        for _ in 0..warmup {
            let _ = hanzo_nn::ops::layer_norm(&x, &a, &b, 1e-5)?;
        }
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = hanzo_nn::ops::layer_norm(&x, &a, &b, 1e-5)?;
        }
        dev.synchronize()?;
        let ln_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // 2) RoPE interleaved & THD: [1, 16, 256, 64]
        let src = Tensor::randn(0.0f32, 1.0, (1, 16, 256, 64), dev)?;
        let cos = Tensor::ones((256, 32), hanzo_ml::DType::F32, dev)?;
        let sin = Tensor::zeros((256, 32), hanzo_ml::DType::F32, dev)?;
        for _ in 0..warmup {
            let _ = hanzo_nn::rotary_emb::rope_i(&src, &cos, &sin)?;
        }
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = hanzo_nn::rotary_emb::rope_i(&src, &cos, &sin)?;
        }
        dev.synchronize()?;
        let ri_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let src_thd = Tensor::randn(0.0f32, 1.0, (1, 256, 16, 64), dev)?;
        for _ in 0..warmup {
            let _ = hanzo_nn::rotary_emb::rope_thd(&src_thd, &cos, &sin)?;
        }
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = hanzo_nn::rotary_emb::rope_thd(&src_thd, &cos, &sin)?;
        }
        dev.synchronize()?;
        let rthd_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // 3) GQA causal SDPA: q [1, 16, 256, 64], k/v [1, 4, 256, 64]
        let q = Tensor::randn(0.0f32, 1.0, (1, 16, 256, 64), dev)?;
        let k = Tensor::randn(0.0f32, 1.0, (1, 4, 256, 64), dev)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, 4, 256, 64), dev)?;
        let scale = 1.0f32 / 8.0f32;
        let run_sdpa = || -> Result<Tensor> {
            if matches!(dev, Device::Cpu) {
                let k_rep = k
                    .unsqueeze(2)?
                    .repeat((1, 1, 4, 1, 1))?
                    .reshape((1, 16, 256, 64))?;
                let v_rep = v
                    .unsqueeze(2)?
                    .repeat((1, 1, 4, 1, 1))?
                    .reshape((1, 16, 256, 64))?;
                let scores = (q.matmul(&k_rep.transpose(2, 3)?)? * (scale as f64))?;
                let probs = hanzo_nn::ops::softmax_last_dim(&scores)?;
                probs.matmul(&v_rep)
            } else {
                hanzo_nn::ops::sdpa(&q, &k, &v, None, true, scale, 1.0)
            }
        };
        for _ in 0..warmup {
            let _ = run_sdpa()?;
        }
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = run_sdpa()?;
        }
        dev.synchronize()?;
        let sdpa_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        eprintln!(
            "[{tag:<6}] layer_norm(256x1024)={ln_us:8.1} us | rope_i={ri_us:8.1} us | rope_thd={rthd_us:8.1} us | sdpa_gqa(16/4,256x64)={sdpa_us:8.1} us"
        );
        Ok(())
    };

    bench_device("cpu", &cpu)?;

    #[cfg(feature = "metal")]
    if let Ok(metal_dev) = Device::new_metal(0) {
        bench_device("metal", &metal_dev)?;
    }

    #[cfg(feature = "wgpu")]
    if let Ok(wgpu_dev) = Device::new_wgpu(0) {
        bench_device("wgpu", &wgpu_dev)?;
    }

    Ok(())
}
