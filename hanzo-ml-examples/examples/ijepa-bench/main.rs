//! Native Rust benchmark for Jin 1 (I-JEPA encoder, masked-target predictor,
//! Saccade-JEPA action-conditioned head, and VICReg anti-collapse loss).
//!
//! Run on CPU:
//!   cargo run --release -p hanzo-ml-examples --example ijepa-bench -- --cpu
//!
//! Run on Apple Silicon Metal:
//!   cargo run --release -p hanzo-ml-examples --features metal --example ijepa-bench

use std::collections::HashMap;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use hanzo_ml::{DType, Device, Tensor};
use hanzo_nn::{VarBuilder, VarMap};
use hanzo_transformers::models::ijepa::{
    vicreg_loss, Config, IJepaModel, IJepaPredictor, PredictorConfig, SaccadeConfig,
    SaccadePredictor,
};

#[derive(Parser, Debug)]
#[command(name = "ijepa-bench")]
struct Args {
    /// Run on CPU rather than GPU (Metal/CUDA).
    #[arg(long)]
    cpu: bool,

    /// Floating-point precision: f32, f16, or bf16.
    #[arg(long, default_value = "f32")]
    dtype: String,

    /// Image batch size for ViT encoder & predictor benchmarks.
    #[arg(long, default_value_t = 1)]
    batch: usize,

    /// Warmup iterations before timing.
    #[arg(long, default_value_t = 3)]
    warmup: usize,

    /// Timed iterations for Base/Predictor/Saccade/VICReg benchmarks.
    #[arg(long, default_value_t = 10)]
    iters: usize,

    /// Timed iterations for ViT-Huge/14 benchmarks.
    #[arg(long, default_value_t = 5)]
    huge_iters: usize,
}

fn parse_dtype(s: &str) -> Result<DType> {
    match s.to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Ok(DType::F32),
        "f16" | "fp16" => Ok(DType::F16),
        "bf16" => Ok(DType::BF16),
        other => anyhow::bail!("unsupported dtype '{other}' (expected f32, f16, or bf16)"),
    }
}

/// Convert a `VarMap` into detached immutable tensors so inference benchmarks
/// match safetensors checkpoints and exercise fused non-autograd GPU kernels
/// (e.g., Metal `hanzo_nn::ops::sdpa`).
fn detached_vb(varmap: &VarMap, dtype: DType, dev: &Device) -> Result<VarBuilder<'static>> {
    let data = varmap.data().lock().unwrap();
    let map: HashMap<String, Tensor> = data
        .iter()
        .map(|(k, v)| (k.clone(), v.as_detached_tensor()))
        .collect();
    Ok(VarBuilder::from_tensors(map, dtype, dev))
}

struct BenchStats {
    median_ms: f64,
    mean_ms: f64,
}

fn bench<F>(dev: &Device, warmup: usize, iters: usize, mut f: F) -> Result<BenchStats>
where
    F: FnMut() -> hanzo_ml::Result<()>,
{
    for _ in 0..warmup {
        f()?;
    }
    dev.synchronize()?;

    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        dev.synchronize()?;
        samples_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = samples_ms[samples_ms.len() / 2];
    let mean_ms = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
    Ok(BenchStats { median_ms, mean_ms })
}

fn print_row(name: &str, stats: &BenchStats, throughput_label: &str) {
    println!(
        "| {:<42} | {:>9.2} ms | {:>9.2} ms | {:<24} |",
        name, stats.median_ms, stats.mean_ms, throughput_label
    );
}

fn bench_vit_suite(
    tag: &str,
    enc_cfg: &Config,
    pred_cfg: &PredictorConfig,
    batch: usize,
    dtype: DType,
    dev: &Device,
    warmup: usize,
    iters: usize,
) -> Result<()> {
    // Initialize random weights in VarMap, then detach so inference kernels are active.
    let vm = VarMap::new();
    {
        let vb_init = VarBuilder::from_varmap(&vm, dtype, dev);
        let _ = IJepaModel::new(enc_cfg, vb_init.pp("enc"))?;
        let _ = IJepaPredictor::new(pred_cfg, vb_init.pp("pred"))?;
    }
    let vb = detached_vb(&vm, dtype, dev)?;
    let encoder = IJepaModel::new(enc_cfg, vb.pp("enc"))?;
    let predictor = IJepaPredictor::new(pred_cfg, vb.pp("pred"))?;

    let pixels = Tensor::randn(
        0f32,
        1f32,
        (batch, 3, enc_cfg.image_size, enc_cfg.image_size),
        dev,
    )?
    .to_dtype(dtype)?;
    let n_patches = enc_cfg.num_patches();
    let n_ctx = 64usize;
    let n_tgt = 64usize;
    let ctx_idx = Tensor::arange(0u32, n_ctx as u32, dev)?;
    let tgt_idx = Tensor::arange(n_ctx as u32, (n_ctx + n_tgt) as u32, dev)?;

    // 1. Full ViT encoder forward (256 patches)
    let st_full = bench(dev, warmup, iters, || {
        let _out = encoder.forward(&pixels)?;
        Ok(())
    })?;
    let patches_per_s = (batch * n_patches) as f64 / (st_full.median_ms * 1e-3);
    let imgs_per_s = batch as f64 / (st_full.median_ms * 1e-3);
    print_row(
        &format!("{tag} Encoder full (256p)"),
        &st_full,
        &format!("{imgs_per_s:.1} img/s ({patches_per_s:.0} p/s)"),
    );

    // 2. Sparse context encoder forward (64 visible patches)
    let st_ctx = bench(dev, warmup, iters, || {
        let _out = encoder.forward_masked(&pixels, &ctx_idx)?;
        Ok(())
    })?;
    let ctx_latents = encoder.forward_masked(&pixels, &ctx_idx)?;
    dev.synchronize()?;
    let ctx_p_s = (batch * n_ctx) as f64 / (st_ctx.median_ms * 1e-3);
    print_row(
        &format!("{tag} Encoder masked (64p)"),
        &st_ctx,
        &format!(
            "{:.1} img/s ({ctx_p_s:.0} p/s)",
            batch as f64 / (st_ctx.median_ms * 1e-3)
        ),
    );

    // 3. Narrow ViT predictor rollout (64 ctx -> 64 tgt)
    let st_pred = bench(dev, warmup, iters, || {
        let _out = predictor.forward(&ctx_latents, &ctx_idx, &tgt_idx)?;
        Ok(())
    })?;
    let pred_p_s = (batch * n_tgt) as f64 / (st_pred.median_ms * 1e-3);
    print_row(
        &format!("{tag} Predictor (64->64p)"),
        &st_pred,
        &format!("{pred_p_s:.0} tgt-p/s"),
    );

    // 4. End-to-end masked context + predictor rollout
    let st_e2e = bench(dev, warmup, iters, || {
        let ctx = encoder.forward_masked(&pixels, &ctx_idx)?;
        let _pred = predictor.forward(&ctx, &ctx_idx, &tgt_idx)?;
        Ok(())
    })?;
    print_row(
        &format!("{tag} Context + Predictor step"),
        &st_e2e,
        &format!("{:.1} steps/s", 1e3 / st_e2e.median_ms),
    );

    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dtype = parse_dtype(&args.dtype)?;
    let dev = hanzo_ml_examples::device(args.cpu)?;

    println!(
        "Jin 1 (I-JEPA + Saccade-JEPA + VICReg) Benchmark | device={dev:?} | dtype={dtype:?} | batch={}",
        args.batch
    );
    println!(
        "| {:<42} | {:>12} | {:>12} | {:<24} |",
        "Workload", "Median", "Mean", "Throughput"
    );
    println!("|{:-<44}|{:-<14}|{:-<14}|{:-<26}|", "", "", "", "");

    bench_vit_suite(
        "ViT-B/14",
        &Config::vit_base_patch14_224(),
        &PredictorConfig::for_vit_base_patch14_224(),
        args.batch,
        dtype,
        &dev,
        args.warmup,
        args.iters,
    )?;

    bench_vit_suite(
        "ViT-H/14",
        &Config::vit_huge_patch14_224(),
        &PredictorConfig::for_vit_huge_patch14_224(),
        args.batch,
        dtype,
        &dev,
        args.warmup.min(2),
        args.huge_iters,
    )?;

    // SaccadePredictor (latent_dim=1280, batch=64, 6-DoF affine + 8 Fourier bands)
    let sac_cfg = SaccadeConfig::for_latent_dim(1280);
    let sac_vm = VarMap::new();
    {
        let vb_init = VarBuilder::from_varmap(&sac_vm, dtype, &dev);
        let _ = SaccadePredictor::new(&sac_cfg, vb_init)?;
    }
    let sac_vb = detached_vb(&sac_vm, dtype, &dev)?;
    let saccade = SaccadePredictor::new(&sac_cfg, sac_vb)?;
    let sac_batch = 64usize;
    let z_t = Tensor::randn(0f32, 1f32, (sac_batch, 1280), &dev)?.to_dtype(dtype)?;
    let fwd_act = Tensor::randn(0f32, 0.25f32, (sac_batch, 6), &dev)?.to_dtype(dtype)?;
    let inv_act = fwd_act.neg()?;

    let st_sac_fwd = bench(&dev, args.warmup, args.iters, || {
        let _z = saccade.forward(&z_t, &fwd_act)?;
        Ok(())
    })?;
    print_row(
        "SaccadePredictor fwd (B=64, D=1280)",
        &st_sac_fwd,
        &format!(
            "{:.0} latents/s",
            sac_batch as f64 / (st_sac_fwd.median_ms * 1e-3)
        ),
    );

    let st_sac_cyc = bench(&dev, args.warmup, args.iters, || {
        let (_z, _loss) = saccade.cycle_consistency_loss(&z_t, &fwd_act, &inv_act)?;
        Ok(())
    })?;
    print_row(
        "SaccadePredictor cycle (B=64, D=1280)",
        &st_sac_cyc,
        &format!("{:.1} steps/s", 1e3 / st_sac_cyc.median_ms),
    );

    // VICReg loss (N=64, D=1280)
    let z_b = Tensor::randn(0f32, 1f32, (sac_batch, 1280), &dev)?.to_dtype(dtype)?;
    let st_vicreg = bench(&dev, args.warmup, args.iters, || {
        let _l = vicreg_loss(&z_t, &z_b, 25.0, 25.0, 1.0, 1e-4)?;
        Ok(())
    })?;
    print_row(
        "VICReg loss (N=64, D=1280)",
        &st_vicreg,
        &format!("{:.1} steps/s", 1e3 / st_vicreg.median_ms),
    );

    Ok(())
}
