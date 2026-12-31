#![cfg(feature = "cuda")]

use hanzo_ml::quantized::{
    moe_down_weighted_combine, moe_gate_up, moe_gate_up_silu, GgmlDType, QMatMul, QStorage, QTensor,
};
use hanzo_ml::zen6::try_moe_weighted_combine;
use hanzo_ml::{DType, Device, Result, Shape, Tensor};
use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

fn rand_f32(seed: &mut u64, scale: f32) -> f32 {
    let u = ((lcg(seed) >> 40) as f32) / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

fn rand_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rand_f32(seed, scale)).collect()
}

/// Build a `[num_experts, n, k]` quantized weight tensor on `dev`.
/// Quantizes `min(num_experts, 16)` unique experts on CPU and tiles/rotates rows across
/// `num_experts` so large 256-expert Zen7 banks build in <0.5s with full VRAM footprint.
fn build_moe_qmatmul(
    num_experts: usize,
    n: usize,
    k: usize,
    dtype: GgmlDType,
    dev: &Device,
    seed: &mut u64,
) -> Result<QMatMul> {
    let unique = num_experts.min(16);
    // Xavier/Kaiming-scaled weights (~1/sqrt(k)) matching real LLM MoE weight distributions.
    let w_scale = 1.0f32 / (k as f32).sqrt();
    let data = rand_vec(seed, unique * n * k, w_scale);
    let cpu_t = Tensor::from_vec(data, (unique, n, k), &Device::Cpu)?;
    let q_small = QTensor::quantize(&cpu_t, dtype)?;
    if unique == num_experts {
        let raw = q_small.data()?;
        let storage = QStorage::from_data(Cow::Borrowed(&raw), dev, dtype)?;
        let qt = QTensor::new(storage, Shape::from((num_experts, n, k)))?;
        return QMatMul::from_arc(Arc::new(qt));
    }

    let raw_small = q_small.data()?;
    let row_bytes = (k / dtype.block_size()) * dtype.type_size();
    let expert_bytes = n * row_bytes;
    assert_eq!(raw_small.len(), unique * expert_bytes);

    let mut full = vec![0u8; num_experts * expert_bytes];
    for e in 0..num_experts {
        let src_e = e % unique;
        let row_rot = (e * 17) % n;
        let src = &raw_small[src_e * expert_bytes..(src_e + 1) * expert_bytes];
        let dst = &mut full[e * expert_bytes..(e + 1) * expert_bytes];
        let split = row_rot * row_bytes;
        dst[..expert_bytes - split].copy_from_slice(&src[split..]);
        dst[expert_bytes - split..].copy_from_slice(&src[..split]);
    }
    let storage = QStorage::from_data(Cow::Owned(full), dev, dtype)?;
    let qt = QTensor::new(storage, Shape::from((num_experts, n, k)))?;
    QMatMul::from_arc(Arc::new(qt))
}

/// Generate distinct-per-token routing ids `[batch, topk]` and normalized routing weights `[batch, topk]`.
/// When `clustered` is true, concentrates routing on a hot subset of experts to stress multi-row
/// expert deduplication (`count > 8` at `batch = 16`).
fn build_routing(
    batch: usize,
    num_experts: usize,
    topk: usize,
    clustered: bool,
    dev: &Device,
    seed: &mut u64,
) -> Result<(Tensor, Tensor)> {
    let mut ids_vec = Vec::with_capacity(batch * topk);
    let mut w_vec = Vec::with_capacity(batch * topk);
    let pool = if clustered {
        (topk + 4).min(num_experts)
    } else {
        num_experts
    };
    for _ in 0..batch {
        let mut chosen = Vec::with_capacity(topk);
        while chosen.len() < topk {
            let e = (lcg(seed) as usize) % pool;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        let mut raw_w: Vec<f32> = (0..topk)
            .map(|_| 0.1 + ((lcg(seed) >> 40) as f32) / ((1u32 << 24) as f32))
            .collect();
        let sum: f32 = raw_w.iter().sum();
        for w in &mut raw_w {
            *w /= sum;
        }
        for e in chosen {
            ids_vec.push(e as u32);
        }
        w_vec.extend_from_slice(&raw_w);
    }
    let ids = Tensor::from_vec(ids_vec, (batch, topk), dev)?;
    let weights = Tensor::from_vec(w_vec, (batch, topk), dev)?;
    Ok((ids, weights))
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let af = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bf = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(af.len(), bf.len(), "tensor length mismatch");
    let mut max_d = 0.0f32;
    for (x, y) in af.iter().zip(bf.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: {x} vs {y}"
        );
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
    }
    Ok(max_d)
}

fn reference_unfused_moe(
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    gate: &QMatMul,
    up: &QMatMul,
    down: &QMatMul,
) -> Result<(Tensor, Tensor)> {
    let out_dtype = x.dtype();
    let batch = x.dim(0)?;
    let topk = ids.dim(1)?;
    let g = gate.indexed_moe_forward(x, ids)?;
    let u = up.indexed_moe_forward(x, ids)?;
    let act = g.silu()?.mul(&u)?;
    let d = down.indexed_moe_forward(&act, ids)?;
    let w = weights.reshape((batch, topk, 1))?.to_dtype(DType::F32)?;
    let out = d.to_dtype(DType::F32)?.broadcast_mul(&w)?.sum(1)?;
    let out = if out_dtype == DType::F32 {
        out
    } else {
        out.to_dtype(out_dtype)?
    };
    Ok((act, out))
}

/// Baseline as currently executed by hanzo-engine:
/// `moe_gate_up` + `silu` + `mul` + `down.indexed_moe_forward` + `try_moe_weighted_combine`.
fn baseline_engine_moe(
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    gate: &QMatMul,
    up: &QMatMul,
    down: &QMatMul,
) -> Result<Tensor> {
    let (g, u) = moe_gate_up(x, ids, gate, up)?;
    let act = g.silu()?.mul(&u)?;
    let d = down.indexed_moe_forward(&act, ids)?;
    if let Some(combined) = try_moe_weighted_combine(&d, weights, None)? {
        Ok(combined)
    } else {
        let out_dtype = x.dtype();
        let batch = x.dim(0)?;
        let topk = ids.dim(1)?;
        let w = weights.reshape((batch, topk, 1))?.to_dtype(DType::F32)?;
        let out = d.to_dtype(DType::F32)?.broadcast_mul(&w)?.sum(1)?;
        if out_dtype == DType::F32 {
            Ok(out)
        } else {
            out.to_dtype(out_dtype)
        }
    }
}

fn check_parity_case(
    label: &str,
    batch: usize,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    topk: usize,
    qdtype: GgmlDType,
    act_dtype: DType,
    clustered: bool,
    dev: &Device,
    seed: &mut u64,
) -> Result<()> {
    let gate = build_moe_qmatmul(num_experts, inter, hidden, qdtype, dev, seed)?;
    let up = build_moe_qmatmul(num_experts, inter, hidden, qdtype, dev, seed)?;
    let down = build_moe_qmatmul(num_experts, hidden, inter, qdtype, dev, seed)?;

    let x_f32 = Tensor::from_vec(rand_vec(seed, batch * hidden, 0.5), (batch, 1, hidden), dev)?;
    let x = if act_dtype == DType::F32 {
        x_f32
    } else {
        x_f32.to_dtype(act_dtype)?
    };
    let (ids, weights) = build_routing(batch, num_experts, topk, clustered, dev, seed)?;

    // Reference unfused path
    let (ref_act, ref_out) = reference_unfused_moe(&x, &ids, &weights, &gate, &up, &down)?;

    // Fused gate_up_silu
    use hanzo_ml::quantized::{
        moe_down_weighted_combine_with_dispatch, moe_gate_up_silu_with_dispatch, MoeDispatch,
    };
    let (fused_act, gate_dispatch) = moe_gate_up_silu_with_dispatch(&x, &ids, &gate, &up)?;
    let expected = if batch <= 16 {
        MoeDispatch::FusedCuda
    } else {
        MoeDispatch::Fallback
    };
    assert_eq!(gate_dispatch, expected);
    assert_eq!(fused_act.dims(), &[batch, topk, inter]);
    assert_eq!(fused_act.dtype(), act_dtype);

    // Fused down_weighted_combine on identical reference activation (isolates down parity)
    let (fused_down_iso, down_dispatch) =
        moe_down_weighted_combine_with_dispatch(&ref_act, &ids, &weights, &down)?;
    assert_eq!(down_dispatch, expected);
    assert_eq!(fused_down_iso.dims(), &[batch, hidden]);
    assert_eq!(fused_down_iso.dtype(), act_dtype);

    // Full end-to-end fused block (gate_up_silu -> down_weighted_combine)
    let fused_out = moe_down_weighted_combine(&fused_act, &ids, &weights, &down)?;
    assert_eq!(fused_out.dims(), &[batch, hidden]);
    assert_eq!(fused_out.dtype(), act_dtype);

    let act_diff = max_abs_diff(&fused_act, &ref_act)?;
    let down_diff = max_abs_diff(&fused_down_iso, &ref_out)?;
    let e2e_diff = max_abs_diff(&fused_out, &ref_out)?;

    let tol = match act_dtype {
        DType::F32 => 1e-4f32,
        DType::BF16 => 5e-3f32,
        DType::F16 => 2e-3f32,
        _ => unreachable!(),
    };

    println!(
        "[PARITY] {label:<44} | act_diff={act_diff:.3e} down_diff={down_diff:.3e} e2e_diff={e2e_diff:.3e} (tol={tol:.0e})"
    );
    assert!(
        act_diff < tol,
        "{label}: gate_up_silu max_diff {act_diff} >= {tol}"
    );
    assert!(
        down_diff < tol,
        "{label}: down_weighted_combine max_diff {down_diff} >= {tol}"
    );
    assert!(
        e2e_diff < tol,
        "{label}: e2e fused MoE max_diff {e2e_diff} >= {tol}"
    );
    Ok(())
}

#[test]
fn moe_fused_swiglu_and_down_parity_small_and_zen7() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut seed = 0x507a_f05e_u64;

    // 1. Small exact-check shapes across all 3 quant types, F32 + BF16 + F16, M=1 & M=16 (uniform + clustered)
    for &qdtype in &[GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
        for &act_dtype in &[DType::F32, DType::BF16, DType::F16] {
            for &(batch, clustered) in &[(1, false), (16, false), (16, true)] {
                let tag = format!(
                    "small {:?} {:?} M={batch}{}",
                    qdtype,
                    act_dtype,
                    if clustered { " clustered" } else { "" }
                );
                check_parity_case(
                    &tag, batch, 512, 256, 16, 4, qdtype, act_dtype, clustered, &dev, &mut seed,
                )?;
            }
        }
    }

    // 2. Non-divisible-by-4 output rows edge case (n=258 for gate/up, n=514 for down; k divisible by 256)
    {
        let (batch, hidden, inter, num_experts, topk) = (16, 512, 258, 16, 4);
        let gate = build_moe_qmatmul(num_experts, inter, hidden, GgmlDType::Q4K, &dev, &mut seed)?;
        let up = build_moe_qmatmul(num_experts, inter, hidden, GgmlDType::Q4K, &dev, &mut seed)?;
        let x = Tensor::from_vec(
            rand_vec(&mut seed, batch * hidden, 0.5),
            (batch, 1, hidden),
            &dev,
        )?;
        let (ids, weights) = build_routing(batch, num_experts, topk, true, &dev, &mut seed)?;
        let ref_act = gate
            .indexed_moe_forward(&x, &ids)?
            .silu()?
            .mul(&up.indexed_moe_forward(&x, &ids)?)?;
        let fused_act = moe_gate_up_silu(&x, &ids, &gate, &up)?;
        let act_diff = max_abs_diff(&fused_act, &ref_act)?;
        println!("[PARITY] odd_n gate_up_silu Q4K F32 M=16 clustered    | act_diff={act_diff:.3e} (tol=1e-4)");
        assert!(act_diff < 1e-4);

        let down = build_moe_qmatmul(num_experts, 514, 256, GgmlDType::Q4K, &dev, &mut seed)?;
        let act256 = Tensor::from_vec(
            rand_vec(&mut seed, batch * topk * 256, 0.5),
            (batch, topk, 256),
            &dev,
        )?;
        let ref_d = down.indexed_moe_forward(&act256, &ids)?;
        let w = weights.reshape((batch, topk, 1))?;
        let ref_out = ref_d.broadcast_mul(&w)?.sum(1)?;
        let fused_out = moe_down_weighted_combine(&act256, &ids, &weights, &down)?;
        let dn_diff = max_abs_diff(&fused_out, &ref_out)?;
        println!("[PARITY] odd_n down_combine Q4K F32 M=16 clustered    | down_diff={dn_diff:.3e} (tol=1e-4)");
        assert!(dn_diff < 1e-4);
    }

    // 3. Zen7 exact MoE dimensions: hidden=2048, inter=1024, experts=256, topk=8
    for &qdtype in &[GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
        for &act_dtype in &[DType::F32, DType::BF16] {
            for &(batch, clustered) in &[(1, false), (16, false), (16, true)] {
                let tag = format!(
                    "Zen7 {:?} {:?} M={batch}{}",
                    qdtype,
                    act_dtype,
                    if clustered { " clustered" } else { "" }
                );
                check_parity_case(
                    &tag, batch, 2048, 1024, 256, 8, qdtype, act_dtype, clustered, &dev, &mut seed,
                )?;
            }
        }
    }

    Ok(())
}

#[test]
fn moe_fused_cpu_fallback_parity() -> Result<()> {
    let dev = Device::Cpu;
    let mut seed = 0x1234_5678_u64;
    let (batch, hidden, inter, num_experts, topk) = (2, 256, 256, 4, 2);

    let gate = build_moe_qmatmul(num_experts, inter, hidden, GgmlDType::Q4K, &dev, &mut seed)?;
    let up = build_moe_qmatmul(num_experts, inter, hidden, GgmlDType::Q4K, &dev, &mut seed)?;
    let down = build_moe_qmatmul(num_experts, hidden, inter, GgmlDType::Q4K, &dev, &mut seed)?;

    let x = Tensor::from_vec(
        rand_vec(&mut seed, batch * hidden, 0.5),
        (batch, 1, hidden),
        &dev,
    )?;
    let (ids, weights) = build_routing(batch, num_experts, topk, false, &dev, &mut seed)?;

    let (ref_act, ref_out) = reference_unfused_moe(&x, &ids, &weights, &gate, &up, &down)?;
    let fused_act = moe_gate_up_silu(&x, &ids, &gate, &up)?;
    let fused_out = moe_down_weighted_combine(&fused_act, &ids, &weights, &down)?;

    assert!(max_abs_diff(&fused_act, &ref_act)? < 1e-6);
    assert!(max_abs_diff(&fused_out, &ref_out)? < 1e-6);
    Ok(())
}

fn bench_median_us<F>(dev: &Device, trials: usize, iters_per_trial: usize, mut f: F) -> Result<f64>
where
    F: FnMut(usize) -> Result<()>,
{
    let mut samples = Vec::with_capacity(trials);
    for t in 0..trials {
        dev.synchronize()?;
        let start = Instant::now();
        for i in 0..iters_per_trial {
            f(t * iters_per_trial + i)?;
        }
        dev.synchronize()?;
        samples.push(start.elapsed().as_secs_f64() * 1e6 / iters_per_trial as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(samples[trials / 2])
}

#[test]
fn moe_fused_zen7_gb10_benchmark() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut seed = 0xbeef_cafe_u64;
    let (hidden, inter, num_experts, topk) = (2048, 1024, 256, 8);
    let layers = 40.0f64;

    println!("\n=== Zen7 MoE GB10 CUDA Benchmark (hidden={hidden}, inter={inter}, experts={num_experts}, topk={topk}) ===");

    for &qdtype in &[GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
        let gate = build_moe_qmatmul(num_experts, inter, hidden, qdtype, &dev, &mut seed)?;
        let up = build_moe_qmatmul(num_experts, inter, hidden, qdtype, &dev, &mut seed)?;
        let down = build_moe_qmatmul(num_experts, hidden, inter, qdtype, &dev, &mut seed)?;

        for &(batch, clustered, label) in &[
            (1, false, "M=1 decode"),
            (16, false, "M=16 verify (uniform)"),
            (16, true, "M=16 verify (clustered)"),
        ] {
            let x = Tensor::from_vec(
                rand_vec(&mut seed, batch * hidden, 0.5),
                (batch, 1, hidden),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            // For M=1 decode, rotate across 8 distinct routing tables (64 distinct experts = 216 MB >> 24 MB L2)
            // so timings reflect realistic 40-layer DRAM streaming rather than artificial L2 reuse.
            let ring_len = if batch == 1 { 8 } else { 1 };
            let mut routings = Vec::with_capacity(ring_len);
            for _ in 0..ring_len {
                routings.push(build_routing(
                    batch,
                    num_experts,
                    topk,
                    clustered,
                    &dev,
                    &mut seed,
                )?);
            }

            let warmup = 8usize;
            let trials = 5usize;
            let iters = if batch == 1 { 16usize } else { 5usize };

            // Warmup + time BEFORE (current engine baseline: moe_gate_up + silu + mul + down + weighted_combine)
            for i in 0..warmup {
                let (ref ids, ref weights) = routings[i % ring_len];
                let _ = baseline_engine_moe(&x, ids, weights, &gate, &up, &down)?;
            }
            let before_us = bench_median_us(&dev, trials, iters, |i| {
                let (ref ids, ref weights) = routings[i % ring_len];
                let _ = baseline_engine_moe(&x, ids, weights, &gate, &up, &down)?;
                Ok(())
            })?;

            // Warmup + time BEFORE-unfused (separate indexed_moe_forward for gate, up, down + silu + mul + combine)
            for i in 0..warmup {
                let (ref ids, ref weights) = routings[i % ring_len];
                let _ = reference_unfused_moe(&x, ids, weights, &gate, &up, &down)?;
            }
            let unfused_us = bench_median_us(&dev, trials, iters, |i| {
                let (ref ids, ref weights) = routings[i % ring_len];
                let _ = reference_unfused_moe(&x, ids, weights, &gate, &up, &down)?;
                Ok(())
            })?;

            // Warmup + time AFTER (fused moe_gate_up_silu + moe_down_weighted_combine)
            for i in 0..warmup {
                let (ref ids, ref weights) = routings[i % ring_len];
                let act = moe_gate_up_silu(&x, ids, &gate, &up)?;
                let _ = moe_down_weighted_combine(&act, ids, weights, &down)?;
            }
            let after_us = bench_median_us(&dev, trials, iters, |i| {
                let (ref ids, ref weights) = routings[i % ring_len];
                let act = moe_gate_up_silu(&x, ids, &gate, &up)?;
                let _ = moe_down_weighted_combine(&act, ids, weights, &down)?;
                Ok(())
            })?;

            // Sub-op breakdown of AFTER (rotating across the same routing ring)
            let mut acts = Vec::with_capacity(ring_len);
            for i in 0..ring_len {
                let (ref ids, _) = routings[i];
                acts.push(moe_gate_up_silu(&x, ids, &gate, &up)?);
            }
            let gu_us = bench_median_us(&dev, trials, iters, |i| {
                let (ref ids, _) = routings[i % ring_len];
                let _ = moe_gate_up_silu(&x, ids, &gate, &up)?;
                Ok(())
            })?;
            let dn_us = bench_median_us(&dev, trials, iters, |i| {
                let (ref ids, ref weights) = routings[i % ring_len];
                let _ = moe_down_weighted_combine(&acts[i % ring_len], ids, weights, &down)?;
                Ok(())
            })?;

            let speedup_vs_engine = before_us / after_us;
            let speedup_vs_unfused = unfused_us / after_us;
            println!(
                "[BENCH] {:?} BF16 {label:<24} | unfused={unfused_us:7.1} us/L ({:5.2} ms/40L) | engine_before={before_us:7.1} us/L ({:5.2} ms/40L) | fused_after={after_us:7.1} us/L ({:5.2} ms/40L) [gu={gu_us:6.1} dn={dn_us:6.1}] | {speedup_vs_engine:.2}x vs engine ({speedup_vs_unfused:.2}x vs unfused)",
                qdtype,
                unfused_us * layers / 1000.0,
                before_us * layers / 1000.0,
                after_us * layers / 1000.0,
            );
        }
    }
    Ok(())
}
