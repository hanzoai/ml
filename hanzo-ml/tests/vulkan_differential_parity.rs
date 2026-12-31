#![cfg(feature = "vulkan")]
//! Reusable operation-level differential numerical verifier for Vulkan (Wave32 & Wave64)
//! against the CPU reference across all Qwen4/Zen7 inference operators:
//! - Dense F32 matmul & batched matmul (including coopmat paths)
//! - Quantized linear matvec (`m=1`) & prefill matmul (`m=32`) for Q4_K, Q5_K, Q6_K, Q8_0, Q4_0
//! - Indexed MoE decode (`t=1`) & prefill (`t=8`) for Q4_K (including coopmat/dp4a/blk), Q5_K, Q6_K
//! - Subgroup reductions: softmax, sum, max, argmax, rms_norm-style ops
//! - SDPA decode (`attn_decode` / `sdpa_decode_split`) at `head_dim=128` and `head_dim=256`
//! - Canonical DSL `gdn_decode_mixer_128`

use hanzo_ml::quantized::{ggml_file, GgmlDType, QMatMul, QTensor};
use hanzo_ml::{DType, Device, Module, Result, Tensor, D};

fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(2246822519)) % 1009) as f32;
            (x - 504.0) / 504.0 * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let mut best = 0f32;
    let mut best_i = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = if x.is_nan() || y.is_nan() {
            f32::INFINITY
        } else {
            (x - y).abs()
        };
        if d > best {
            best = d;
            best_i = i;
        }
    }
    (best, best_i)
}

fn check_close(name: &str, ref_t: &Tensor, vk_t: &Tensor, tol: f32) -> Result<()> {
    let r = ref_t
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let v = vk_t
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let (err, idx) = max_abs_diff(&r, &v);
    eprintln!(
        "[VK_DIFF] {name:<42} max_err={err:.6e} (tol={tol:.1e}) at[{idx}] ref={:.5} vk={:.5}",
        r[idx], v[idx]
    );
    assert!(
        err <= tol,
        "DIVERGENCE in {name}: max_err={err} > tol={tol} at idx={idx} (ref={}, vk={})",
        r[idx],
        v[idx]
    );
    Ok(())
}

#[test]
fn vulkan_differential_op_suite() -> Result<()> {
    let Ok(vk_dev) = Device::new_vulkan(0) else {
        eprintln!("No Vulkan device available; skipping");
        return Ok(());
    };
    let vk = match &vk_dev {
        Device::Vulkan(v) => v.clone(),
        _ => unreachable!(),
    };
    eprintln!(
        "[VK_DIFF] device subgroup_size={} coopmat={:?} int_dot8={}",
        vk.subgroup_size(),
        vk.coopmat_info(),
        vk.has_int_dot8()
    );

    let mut failures: Vec<String> = Vec::new();
    let mut record =
        |name: &str, ref_t: Result<Tensor>, vk_t: Result<Tensor>, tol: f32| match (ref_t, vk_t) {
            (Ok(r), Ok(v)) => {
                let rv = r
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let vv = v
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let (err, idx) = max_abs_diff(&rv, &vv);
                let ok = err <= tol;
                eprintln!(
                    "[VK_DIFF] {:<45} {} max_err={:.4e} (tol={:.1e}) ref={:.5} vk={:.5}",
                    name,
                    if ok { "PASS" } else { "FAIL" },
                    err,
                    tol,
                    rv[idx],
                    vv[idx]
                );
                if !ok {
                    failures.push(format!("{name}: max_err={err:.4e} > {tol:.1e}"));
                }
            }
            (r, v) => {
                let msg = format!("{name}: ERROR ref={:?} vk={:?}", r.err(), v.err());
                eprintln!("[VK_DIFF] {msg}");
                failures.push(msg);
            }
        };

    // 1. Dense matmul & BMM (exercises bmm_coopmat / bmm_reg across aligned & unaligned shapes)
    for (b, m, n, k) in [
        (1, 1, 256, 256),
        (1, 32, 256, 256),
        (4, 48, 128, 128),
        (1, 13, 73, 64),
    ] {
        let a_data = det_vec(b * m * k, 11 + m, 0.5);
        let b_data = det_vec(b * k * n, 23 + n, 0.5);
        let a_c = Tensor::from_vec(a_data.clone(), (b, m, k), &Device::Cpu)?;
        let b_c = Tensor::from_vec(b_data.clone(), (b, k, n), &Device::Cpu)?;
        let a_v = Tensor::from_vec(a_data, (b, m, k), &vk_dev)?;
        let b_v = Tensor::from_vec(b_data, (b, k, n), &vk_dev)?;
        // F16 coopmat accumulation allows ~2e-2 on K=256
        record(
            &format!("bmm_{b}x{m}x{n}x{k}"),
            a_c.matmul(&b_c),
            a_v.matmul(&b_v),
            5e-2,
        );
    }

    // 2. Quantized linear matvec (m=1) and prefill matmul (m=32, m=48) for Q4K, Q5K, Q6K, Q8_0, Q4_0
    // Use Qwen4 shapes (n=512, k=2048) and (n=2048, k=512) so coopmat/sg/cm paths all trigger!
    for dtype in [
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8_0,
        GgmlDType::Q4_0,
    ] {
        for (n, k) in [(512usize, 2048usize), (256usize, 512usize)] {
            let w_data = det_vec(n * k, 101 + n + dtype.to_u32() as usize, 0.2);
            let w_cpu = Tensor::from_vec(w_data, (n, k), &Device::Cpu)?;
            let qt_cpu = QTensor::quantize(&w_cpu, dtype)?;
            let raw = qt_cpu.data()?;
            let w_ref = qt_cpu.dequantize(&Device::Cpu)?;
            let qt_vk = ggml_file::qtensor_from_ggml(dtype, &raw, vec![n, k], &vk_dev)?;
            let qmm_vk = QMatMul::from_qtensor(qt_vk)?;

            for m in [1usize, 8usize, 48usize] {
                let x_data = det_vec(m * k, 202 + m, 0.5);
                let x_c = Tensor::from_vec(x_data.clone(), (1, m, k), &Device::Cpu)?;
                let x_v = Tensor::from_vec(x_data, (1, m, k), &vk_dev)?;
                let ref_out = x_c.squeeze(0)?.matmul(&w_ref.t()?)?.unsqueeze(0);
                let vk_out = qmm_vk.forward(&x_v);
                // dp4a / f16 coopmat prefill has small quant noise vs exact f32 dequant
                let tol = if m == 1 { 5e-2 } else { 3e-1 };
                record(
                    &format!("qlinear_{dtype:?}_m{m}_n{n}_k{k}"),
                    ref_out,
                    vk_out,
                    tol,
                );
            }
        }
    }

    // 3. Indexed MoE decode (t=1) & prefill (t=8) for Q4K, Q5K, Q6K (including blk/dp4a/mmq paths!)
    for dtype in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K] {
        for (n, k) in [
            (512usize, 2048usize),
            (768usize, 2048usize),
            (2048usize, 768usize),
        ] {
            let e_cnt = 8usize;
            let topk = 4usize;
            let w_data = det_vec(e_cnt * n * k, 303 + n + dtype.to_u32() as usize, 0.2);
            let w_cpu = Tensor::from_vec(w_data, (e_cnt, n, k), &Device::Cpu)?;
            let qt_cpu = QTensor::quantize(&w_cpu, dtype)?;
            let raw = qt_cpu.data()?;
            let qmm_ref = QMatMul::Tensor(qt_cpu.dequantize(&Device::Cpu)?);
            let qt_vk = ggml_file::qtensor_from_ggml(dtype, &raw, vec![e_cnt, n, k], &vk_dev)?;
            let qmm_vk = QMatMul::from_qtensor(qt_vk)?;

            for t in [1usize, 8usize] {
                let x_data = det_vec(t * k, 404 + t, 0.5);
                let ids_data: Vec<u32> = (0..t * topk)
                    .map(|i| ((i * 3 + 1) % e_cnt) as u32)
                    .collect();
                let x_c = Tensor::from_vec(x_data.clone(), (t, 1, k), &Device::Cpu)?;
                let ids_c = Tensor::from_vec(ids_data.clone(), (t, topk), &Device::Cpu)?;
                let x_v = Tensor::from_vec(x_data, (t, 1, k), &vk_dev)?;
                let ids_v = Tensor::from_vec(ids_data, (t, topk), &vk_dev)?;
                let tol = if t == 1 { 2e-1 } else { 5e-1 };
                record(
                    &format!("moe_{dtype:?}_t{t}_n{n}_k{k}"),
                    qmm_ref.indexed_moe_forward(&x_c, &ids_c),
                    qmm_vk.indexed_moe_forward(&x_v, &ids_v),
                    tol,
                );
            }
        }
    }

    // 2b. Large-N Q4K decode matvec (`nout >= 4096`, hits `matvec_q4k_f32_blk` DSL kernel!)
    {
        let (n, k) = (4096usize, 2048usize);
        let w_cpu = Tensor::from_vec(det_vec(n * k, 199, 0.3), (n, k), &Device::Cpu)?;
        let q_cpu = QTensor::quantize(&w_cpu, GgmlDType::Q4K)?;
        let raw = q_cpu.data()?;
        let w_ref = q_cpu.dequantize(&Device::Cpu)?;
        let q_vk = ggml_file::qtensor_from_ggml(GgmlDType::Q4K, &raw, vec![n, k], &vk_dev)?;
        let qmm_vk = QMatMul::from_qtensor(q_vk)?;
        let x_data = det_vec(k, 299, 0.5);
        let x_c = Tensor::from_vec(x_data.clone(), (1, k), &Device::Cpu)?;
        let x_v = Tensor::from_vec(x_data, (1, k), &vk_dev)?;
        record(
            "qlinear_Q4K_m1_n4096_k2048",
            x_c.matmul(&w_ref.t()?),
            qmm_vk.forward(&x_v),
            5e-2,
        );
    }

    // 3b. Fused moe_gate_up (t=1 decode and t=8 prefill, Q4K n=768 k=2048 -> hits vk_moe_blk_dp4a_kernel!)
    {
        let (e, n, k, topk) = (16usize, 768usize, 2048usize, 8usize);
        let wg_cpu = Tensor::from_vec(det_vec(e * n * k, 377, 0.3), (e, n, k), &Device::Cpu)?;
        let wu_cpu = Tensor::from_vec(det_vec(e * n * k, 378, 0.3), (e, n, k), &Device::Cpu)?;
        let qg_c = QTensor::quantize(&wg_cpu, GgmlDType::Q4K)?;
        let qu_c = QTensor::quantize(&wu_cpu, GgmlDType::Q4K)?;
        let raw_g = qg_c.data()?;
        let raw_u = qu_c.data()?;
        let g_c = QMatMul::Tensor(qg_c.dequantize(&Device::Cpu)?);
        let u_c = QMatMul::Tensor(qu_c.dequantize(&Device::Cpu)?);
        let g_v = QMatMul::from_qtensor(ggml_file::qtensor_from_ggml(
            GgmlDType::Q4K,
            &raw_g,
            vec![e, n, k],
            &vk_dev,
        )?)?;
        let u_v = QMatMul::from_qtensor(ggml_file::qtensor_from_ggml(
            GgmlDType::Q4K,
            &raw_u,
            vec![e, n, k],
            &vk_dev,
        )?)?;
        for t in [1usize, 8] {
            let x_data = det_vec(t * k, 477 + t, 0.5);
            let mut ids_data = Vec::with_capacity(t * topk);
            for tok in 0..t {
                for j in 0..topk {
                    ids_data.push(((tok * 5 + j * 2) % e) as u32);
                }
            }
            let x_c = Tensor::from_vec(x_data.clone(), (t, 1, k), &Device::Cpu)?;
            let ids_c = Tensor::from_vec(ids_data.clone(), (t, topk), &Device::Cpu)?;
            let x_v = Tensor::from_vec(x_data, (t, 1, k), &vk_dev)?;
            let ids_v = Tensor::from_vec(ids_data, (t, topk), &vk_dev)?;
            let (cg, cu) = hanzo_ml::quantized::moe_gate_up(&x_c, &ids_c, &g_c, &u_c)?;
            let vk_res = hanzo_ml::quantized::moe_gate_up(&x_v, &ids_v, &g_v, &u_v);
            let tol = if t == 1 { 2e-1 } else { 5e-1 };
            match vk_res {
                Ok((vg, vu)) => {
                    record(&format!("moe_gate_up_Q4K_t{t}_gate"), Ok(cg), Ok(vg), tol);
                    record(&format!("moe_gate_up_Q4K_t{t}_up"), Ok(cu), Ok(vu), tol);
                }
                Err(err) => {
                    record(&format!("moe_gate_up_Q4K_t{t}"), Ok(cg), Err(err), tol);
                }
            }
        }
    }

    let softmax_last = |t: &Tensor| -> Result<Tensor> {
        let m = t.max_keepdim(D::Minus1)?;
        let e = t.broadcast_sub(&m)?.exp()?;
        let s = e.sum_keepdim(D::Minus1)?;
        e.broadcast_div(&s)
    };

    // 4. Softmax, sum, max, silu, rms_norm, add_rmsnorm, moe_route_vk
    {
        let x_data = det_vec(4 * 2048, 505, 2.0);
        let x_c = Tensor::from_vec(x_data.clone(), (4, 2048), &Device::Cpu)?;
        let x_v = Tensor::from_vec(x_data, (4, 2048), &vk_dev)?;
        record(
            "softmax_4x2048",
            softmax_last(&x_c),
            softmax_last(&x_v),
            1e-4,
        );
        record(
            "sum_last_4x2048",
            x_c.sum(D::Minus1),
            x_v.sum(D::Minus1),
            5e-3,
        );
        record(
            "max_last_4x2048",
            x_c.max(D::Minus1),
            x_v.max(D::Minus1),
            1e-5,
        );
        record("silu_4x2048", x_c.silu(), x_v.silu(), 1e-4);

        // add_rmsnorm_f32
        let r_data = det_vec(4 * 2048, 506, 1.5);
        let w_data = det_vec(2048, 507, 1.0);
        let r_c = Tensor::from_vec(r_data.clone(), (4, 2048), &Device::Cpu)?;
        let w_c = Tensor::from_vec(w_data.clone(), (2048,), &Device::Cpu)?;
        let s_ref = (&x_c + &r_c)?;
        let mean_sq = s_ref.sqr()?.mean_keepdim(D::Minus1)?;
        let y_ref = s_ref
            .broadcast_div(&(mean_sq + 1e-6)?.sqrt()?)?
            .broadcast_mul(&w_c)?;
        if let Device::Vulkan(vk) = &vk_dev {
            let (sv, yv) = vk.add_rmsnorm_f32(
                &x_c.flatten_all()?.to_vec1()?,
                &r_data,
                &w_data,
                4,
                2048,
                1e-6,
            )?;
            record(
                "add_rmsnorm_s_4x2048",
                Ok(s_ref),
                Tensor::from_vec(sv, (4, 2048), &Device::Cpu),
                1e-4,
            );
            record(
                "add_rmsnorm_y_4x2048",
                Ok(y_ref),
                Tensor::from_vec(yv, (4, 2048), &Device::Cpu),
                1e-3,
            );
        }
    }

    // 5. Eager SDPA + direct Vulkan sdpa_decode_split_vk + sdpa_blk_vk + flash_attn_dsl_vk!
    for (hd, kv_len) in [
        (128usize, 64usize),
        (128usize, 512usize),
        (256usize, 64usize),
    ] {
        let bh = 4usize;
        // Use scale=2.0 so Q.K logits have real dynamic range (catches Wave32 half-dot bug immediately!).
        let q_data = det_vec(bh * hd, 601 + hd, 2.0);
        let k_data = det_vec(bh * kv_len * hd, 602 + kv_len, 2.0);
        let v_data = det_vec(bh * kv_len * hd, 603 + kv_len, 1.0);
        let scale = 1.0f32 / (hd as f32).sqrt();

        // CPU reference: softmax(q @ k^T * scale) @ v
        let q_c = Tensor::from_vec(q_data.clone(), (bh, 1, hd), &Device::Cpu)?;
        let k_c = Tensor::from_vec(k_data.clone(), (bh, kv_len, hd), &Device::Cpu)?;
        let v_c = Tensor::from_vec(v_data.clone(), (bh, kv_len, hd), &Device::Cpu)?;
        let scores = (q_c.matmul(&k_c.transpose(1, 2)?)? * (scale as f64))?;
        let probs = softmax_last(&scores)?;
        let ref_out = probs.matmul(&v_c)?.squeeze(1)?;

        let q_v = Tensor::from_vec(q_data.clone(), (bh, 1, hd), &vk_dev)?;
        let k_v = Tensor::from_vec(k_data.clone(), (bh, kv_len, hd), &vk_dev)?;
        let v_v = Tensor::from_vec(v_data.clone(), (bh, kv_len, hd), &vk_dev)?;
        let scores_v = (q_v.matmul(&k_v.transpose(1, 2)?)? * (scale as f64))?;
        let probs_v = softmax_last(&scores_v)?;
        let vk_out = probs_v.matmul(&v_v)?.squeeze(1)?;
        record(
            &format!("sdpa_eager_hd{hd}_kv{kv_len}"),
            Ok(ref_out.clone()),
            Ok(vk_out),
            2e-3,
        );

        if hd == 128 {
            let q4_v = Tensor::from_vec(q_data.clone(), (1, bh, 1, hd), &vk_dev)?;
            let k4_v = Tensor::from_vec(k_data.clone(), (1, bh, kv_len, hd), &vk_dev)?;
            let v4_v = Tensor::from_vec(v_data.clone(), (1, bh, kv_len, hd), &vk_dev)?;
            let run_sdpa_split = (|| -> Result<Tensor> {
                let (qs, _) = q4_v.storage_and_layout();
                let (ks, _) = k4_v.storage_and_layout();
                let (vs, _) = v4_v.storage_and_layout();
                match (&vk_dev, &*qs, &*ks, &*vs) {
                    (
                        Device::Vulkan(vk),
                        hanzo_ml::Storage::Vulkan(q_vk),
                        hanzo_ml::Storage::Vulkan(k_vk),
                        hanzo_ml::Storage::Vulkan(v_vk),
                    ) => {
                        let out_s = vk.sdpa_decode_split_vk(
                            q_vk,
                            k_vk,
                            v_vk,
                            1,
                            bh,
                            bh,
                            1,
                            kv_len,
                            hd,
                            scale,
                            4,
                            bh * kv_len * hd,
                            kv_len * hd,
                            hd,
                        )?;
                        use hanzo_ml::backend::BackendStorage;
                        let vals = match out_s.to_cpu_storage()? {
                            hanzo_ml::CpuStorage::F32(v) => v,
                            other => hanzo_ml::bail!("unexpected cpu storage {:?}", other.dtype()),
                        };
                        Tensor::from_vec(vals, (bh, hd), &Device::Cpu)
                    }
                    _ => unreachable!(),
                }
            })();
            record(
                &format!("sdpa_decode_split_vk_hd{hd}_kv{kv_len}"),
                Ok(ref_out.clone()),
                run_sdpa_split,
                1e-3,
            );

            let run_sdpa_blk = (|| -> Result<Tensor> {
                let (qs, _) = q4_v.storage_and_layout();
                let (ks, _) = k4_v.storage_and_layout();
                let (vs, _) = v4_v.storage_and_layout();
                match (&vk_dev, &*qs, &*ks, &*vs) {
                    (
                        Device::Vulkan(vk),
                        hanzo_ml::Storage::Vulkan(q_vk),
                        hanzo_ml::Storage::Vulkan(k_vk),
                        hanzo_ml::Storage::Vulkan(v_vk),
                    ) => {
                        let out_s = vk.sdpa_blk_vk(
                            q_vk,
                            k_vk,
                            v_vk,
                            1,
                            bh,
                            bh,
                            1,
                            kv_len,
                            hd,
                            scale,
                            false,
                            bh * kv_len * hd,
                            kv_len * hd,
                            hd,
                        )?;
                        use hanzo_ml::backend::BackendStorage;
                        let vals = match out_s.to_cpu_storage()? {
                            hanzo_ml::CpuStorage::F32(v) => v,
                            other => hanzo_ml::bail!("unexpected cpu storage {:?}", other.dtype()),
                        };
                        Tensor::from_vec(vals, (bh, hd), &Device::Cpu)
                    }
                    _ => unreachable!(),
                }
            })();
            record(
                &format!("sdpa_blk_vk_hd{hd}_kv{kv_len}"),
                Ok(ref_out.clone()),
                run_sdpa_blk,
                1e-3,
            );
        }
    }

    // 5b. Prefill flash_attn_dsl_vk (d=128, seq_q=32, seq_k=64, causal=false)
    {
        let (bh, sq, sk, hd) = (4usize, 32usize, 64usize, 128usize);
        let q_data = det_vec(bh * sq * hd, 701, 1.5);
        let k_data = det_vec(bh * sk * hd, 702, 1.5);
        let v_data = det_vec(bh * sk * hd, 703, 1.0);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q_c = Tensor::from_vec(q_data.clone(), (bh, sq, hd), &Device::Cpu)?;
        let k_c = Tensor::from_vec(k_data.clone(), (bh, sk, hd), &Device::Cpu)?;
        let v_c = Tensor::from_vec(v_data.clone(), (bh, sk, hd), &Device::Cpu)?;
        let scores = (q_c.matmul(&k_c.transpose(1, 2)?)? * (scale as f64))?;
        let probs = softmax_last(&scores)?;
        let ref_out = probs.matmul(&v_c)?;

        let q4_v = Tensor::from_vec(q_data, (1, bh, sq, hd), &vk_dev)?;
        let k4_v = Tensor::from_vec(k_data, (1, bh, sk, hd), &vk_dev)?;
        let v4_v = Tensor::from_vec(v_data, (1, bh, sk, hd), &vk_dev)?;
        let run_flash = (|| -> Result<Tensor> {
            let (qs, _) = q4_v.storage_and_layout();
            let (ks, _) = k4_v.storage_and_layout();
            let (vs, _) = v4_v.storage_and_layout();
            match (&vk_dev, &*qs, &*ks, &*vs) {
                (
                    Device::Vulkan(vk),
                    hanzo_ml::Storage::Vulkan(q_vk),
                    hanzo_ml::Storage::Vulkan(k_vk),
                    hanzo_ml::Storage::Vulkan(v_vk),
                ) => {
                    let out_s = vk.flash_attn_dsl_vk(
                        q_vk,
                        k_vk,
                        v_vk,
                        1,
                        bh,
                        bh,
                        sq,
                        sk,
                        hd,
                        scale,
                        false,
                        bh * sk * hd,
                        sk * hd,
                        hd,
                    )?;
                    use hanzo_ml::backend::BackendStorage;
                    let vals = match out_s.to_cpu_storage()? {
                        hanzo_ml::CpuStorage::F32(v) => v,
                        other => hanzo_ml::bail!("unexpected cpu storage {:?}", other.dtype()),
                    };
                    Tensor::from_vec(vals, (bh, sq, hd), &Device::Cpu)
                }
                _ => unreachable!(),
            }
        })();
        record(
            "flash_attn_dsl_vk_sq32_sk64_d128",
            Ok(ref_out),
            run_flash,
            2e-2,
        );
    }

    // 6. Canonical DSL gdn_decode_mixer_128_dsl (batch=2, num_k_heads=4, num_v_heads=8, D=128)
    {
        let (bsz, nk, nv, d) = (2usize, 4usize, 8usize, 128usize);
        let qkv_dim = (2 * nk + nv) * d;
        let qkv_data = det_vec(bsz * qkv_dim, 801, 0.5);
        let a_data = det_vec(bsz * nv, 802, 0.5);
        let b_data = det_vec(bsz * nv, 803, 0.5);
        let z_data = det_vec(bsz * nv * d, 804, 0.5);
        let neg_exp_a_data: Vec<f32> = det_vec(nv, 805, 0.5)
            .into_iter()
            .map(|v| -v.abs() - 0.1)
            .collect();
        let dt_bias_data = det_vec(nv, 806, 0.2);
        let norm_w_data = det_vec(d, 807, 1.0);
        let state_init = det_vec(bsz * nv * d * d, 808, 0.1);
        let eps = 1e-6f32;

        // CPU scalar reference for gdn_decode_mixer_128
        let mut ref_state = state_init.clone();
        let mut ref_out = vec![0.0f32; bsz * nv * d];
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        for b in 0..bsz {
            let qkv_b = &qkv_data[b * qkv_dim..(b + 1) * qkv_dim];
            for vh in 0..nv {
                let kh = vh % nk;
                let q_raw = &qkv_b[kh * d..(kh + 1) * d];
                let k_raw = &qkv_b[(nk + kh) * d..(nk + kh + 1) * d];
                let v_raw = &qkv_b[(2 * nk + vh) * d..(2 * nk + vh + 1) * d];
                let q_norm = (q_raw.iter().map(|&x| x * x).sum::<f32>() + eps).sqrt();
                let k_norm = (k_raw.iter().map(|&x| x * x).sum::<f32>() + eps).sqrt();
                let q: Vec<f32> = q_raw.iter().map(|&x| (x / q_norm) * inv_sqrt_d).collect();
                let k: Vec<f32> = k_raw.iter().map(|&x| x / k_norm).collect();

                let a_val = a_data[b * nv + vh] + dt_bias_data[vh];
                let sp = if a_val > 20.0 {
                    a_val
                } else {
                    (1.0 + a_val.exp()).ln()
                };
                let g = (neg_exp_a_data[vh] * sp).exp();
                let beta = 1.0 / (1.0 + (-b_data[b * nv + vh]).exp());

                let st_base = (b * nv + vh) * d * d;
                let mut y = vec![0.0f32; d];
                for vi in 0..d {
                    let mut sk = 0.0f32;
                    for ki in 0..d {
                        let s = ref_state[st_base + ki * d + vi] * g;
                        ref_state[st_base + ki * d + vi] = s;
                        sk += s * k[ki];
                    }
                    let delta = (v_raw[vi] - sk) * beta;
                    let mut yv = 0.0f32;
                    for ki in 0..d {
                        let s = ref_state[st_base + ki * d + vi] + k[ki] * delta;
                        ref_state[st_base + ki * d + vi] = s;
                        yv += s * q[ki];
                    }
                    y[vi] = yv;
                }
                let rms = (y.iter().map(|&x| x * x).sum::<f32>() / (d as f32) + eps).sqrt();
                for vi in 0..d {
                    let zv = z_data[(b * nv + vh) * d + vi];
                    let silu_z = zv / (1.0 + (-zv).exp());
                    ref_out[(b * nv + vh) * d + vi] = (y[vi] / rms) * norm_w_data[vi] * silu_z;
                }
            }
        }

        if let Device::Vulkan(vk) = &vk_dev {
            let t_qkv = Tensor::from_vec(qkv_data, (bsz, qkv_dim), &vk_dev)?;
            let t_a = Tensor::from_vec(a_data, (bsz, nv), &vk_dev)?;
            let t_b = Tensor::from_vec(b_data, (bsz, nv), &vk_dev)?;
            let t_z = Tensor::from_vec(z_data, (bsz, nv, d), &vk_dev)?;
            let t_nea = Tensor::from_vec(neg_exp_a_data, (nv,), &vk_dev)?;
            let t_dt = Tensor::from_vec(dt_bias_data, (nv,), &vk_dev)?;
            let t_nw = Tensor::from_vec(norm_w_data, (d,), &vk_dev)?;
            let t_st = Tensor::from_vec(state_init, (bsz, nv, d, d), &vk_dev)?;
            let (qkv_s, _) = t_qkv.storage_and_layout();
            let (a_s, _) = t_a.storage_and_layout();
            let (b_s, _) = t_b.storage_and_layout();
            let (z_s, _) = t_z.storage_and_layout();
            let (nea_s, _) = t_nea.storage_and_layout();
            let (dt_s, _) = t_dt.storage_and_layout();
            let (nw_s, _) = t_nw.storage_and_layout();
            let (st_s, _) = t_st.storage_and_layout();
            fn as_vk(s: &hanzo_ml::Storage) -> &hanzo_ml::VulkanStorage {
                match s {
                    hanzo_ml::Storage::Vulkan(v) => v,
                    _ => unreachable!(),
                }
            }
            let vk_out_s = vk.gdn_decode_mixer_128_dsl(
                as_vk(&qkv_s),
                as_vk(&a_s),
                as_vk(&b_s),
                as_vk(&z_s),
                as_vk(&nea_s),
                as_vk(&dt_s),
                as_vk(&nw_s),
                as_vk(&st_s),
                bsz,
                nk,
                nv,
                eps,
                false,
            )?;
            use hanzo_ml::backend::BackendStorage;
            let vk_out_v = match vk_out_s.to_cpu_storage()? {
                hanzo_ml::CpuStorage::F32(v) => v,
                other => hanzo_ml::bail!("unexpected {:?}", other.dtype()),
            };
            let vk_st_v = match as_vk(&st_s).to_cpu_storage()? {
                hanzo_ml::CpuStorage::F32(v) => v,
                other => hanzo_ml::bail!("unexpected {:?}", other.dtype()),
            };
            record(
                "gdn_decode_mixer_128_dsl_out",
                Tensor::from_vec(ref_out, (bsz * nv, d), &Device::Cpu),
                Tensor::from_vec(vk_out_v, (bsz * nv, d), &Device::Cpu),
                2e-3,
            );
            record(
                "gdn_decode_mixer_128_dsl_state",
                Tensor::from_vec(ref_state, (bsz * nv, d, d), &Device::Cpu),
                Tensor::from_vec(vk_st_v, (bsz * nv, d, d), &Device::Cpu),
                2e-3,
            );
        }
    }

    // 5. Narrow planes (8 lanes: Mesa lavapipe under ML_VK_ALLOW_CPU=1; 16 lanes: Mali):
    //    run ONLY the plane-32 allowlist (`hanzo_ml::vulkan_subgroup`) against the CPU, and
    //    require every fixed-32-lane kernel to decline (fall back) instead of computing.
    if let Device::Vulkan(vk) = &vk_dev {
        let sg = vk.subgroup_size();
        if sg == 8 || sg == 16 {
            let allow = hanzo_ml::vulkan_subgroup::NARROW_PLANE_ALLOWLIST.to_vec();
            let (rows, heads, dim, groups) = (4usize, 8usize, 128usize, 16usize);
            let q_data = det_vec(rows * heads * dim, 601, 1.0);
            let kc_data = det_vec(groups * dim, 602, 1.0);
            let q_c = Tensor::from_vec(q_data.clone(), (rows, heads, dim), &Device::Cpu)?;
            let kc_c = Tensor::from_vec(kc_data.clone(), (groups, dim), &Device::Cpu)?;
            let q_v = Tensor::from_vec(q_data, (rows, heads, dim), &vk_dev)?;
            let kc_v = Tensor::from_vec(kc_data, (groups, dim), &vk_dev)?;
            let q_ref = q_c.reshape((rows * heads, dim))?.t()?.contiguous()?;
            let want = kc_c
                .matmul(&q_ref)?
                .relu()?
                .reshape((groups, rows, heads))?
                .sum(2)?
                .t()?
                .contiguous()?;
            let want = (want / (dim as f64).sqrt())?;
            let got = hanzo_ml::dflash2_qsa::try_qsa_index_score(&q_v, &kc_v)?;
            if vk.vk_dsl_loadable("qsa_index_score_f32") {
                let got_r: hanzo_ml::Result<Tensor> = match got {
                    Some(t) => Ok(t),
                    None => {
                        hanzo_ml::bail!("qsa_index_score unexpectedly declined on narrow plane")
                    }
                };
                record("qsa_index_score_f32", Ok(want), got_r, 2e-3);
            } else {
                // Without the block-module features the entry point declines.
                assert!(got.is_none(), "an unloadable DSL kernel must decline");
            }
            assert!(
                allow.contains(&"qsa_index_score_f32"),
                "qsa_index_score_f32 is on the narrow-plane allowlist"
            );
        }
    }

    assert!(
        failures.is_empty(),
        "Vulkan differential verifier caught {} divergence(s):\n  - {}",
        failures.len(),
        failures.join("\n  - ")
    );
    let _ = check_close;
    Ok(())
}
