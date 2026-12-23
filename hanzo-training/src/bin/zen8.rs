//! Pure-Rust Zen 8 CLI (`hanzo-zen8`).

use anyhow::Result;
use clap::{Parser, Subcommand};
use hanzo_ml::{DType, Device, Tensor};
use hanzo_nn::{AdamW, Linear, Optimizer, ParamsAdamW};
use hanzo_training::zen8::{
    emit_progress, qad_forward_kl_ce_loss, read_safetensors_header, DualModeQadLinear,
    MemorySnapshot, QadConfig, QadLossConfig, StepWatchdog, TitansTttBlock, TokenClass, TttConfig,
    FAST_WEIGHT_SCHEMA,
};
use serde_json::json;
use std::fs::File;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "hanzo-zen8")]
#[command(about = "Zen 8 pure-Rust TTT upcycle, NVFP4/MLX4 QAD, and zero-mmap safetensors inspector")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print schema metadata, default configs, and live process memory snapshot.
    Info,
    /// Inspect a safetensors header strictly via zero-mmap positional `read_at`.
    InspectSafetensors {
        #[arg(long)]
        path: PathBuf,
    },
    /// Run a CPU smoke step covering TTT step-0 identity, outer update, and QAD STE KL drop.
    Smoke {
        #[arg(long, default_value_t = 8)]
        qad_steps: usize,
        #[arg(long, default_value_t = 30.0)]
        step_timeout_s: f64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "fast_weight_schema": FAST_WEIGHT_SCHEMA,
                    "ttt_default": TttConfig::default(),
                    "qad_default": QadConfig::default(),
                    "memory": MemorySnapshot::capture(),
                }))?
            );
        }
        Commands::InspectSafetensors { path } => {
            let file = File::open(&path)?;
            let header = read_safetensors_header(&file)?;
            let mut tensors = Vec::with_capacity(header.tensors.len());
            for (name, info) in &header.tensors {
                tensors.push(json!({
                    "name": name,
                    "dtype": info.dtype.as_header_str(),
                    "shape": info.shape,
                    "bytes": info.data_end - info.data_start,
                }));
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "path": path,
                    "base_offset": header.base_offset,
                    "metadata": header.metadata,
                    "tensor_count": tensors.len(),
                    "tensors": tensors,
                    "memory": MemorySnapshot::capture(),
                }))?
            );
        }
        Commands::Smoke {
            qad_steps,
            step_timeout_s,
        } => {
            let dev = Device::Cpu;
            let timeout = (step_timeout_s > 0.0).then(|| Duration::from_secs_f64(step_timeout_s));
            let mut watchdog = StepWatchdog::new(timeout);

            // 1. TTT step-0 identity + gamma_ttt update.
            watchdog.begin_step();
            let ttt = TitansTttBlock::new(
                8,
                TttConfig {
                    num_heads: 2,
                    mem_head_dim: 4,
                    mem_ff_dim: 8,
                    chunk_size: 4,
                    max_inner_lr: 0.8,
                    max_grad_norm: 2.0,
                },
                &dev,
            )?;
            let u = Tensor::from_vec((0..64).map(|i| (i as f32 * 0.2).sin()).collect::<Vec<_>>(), (1, 8, 8), &dev)?;
            let (d0, st0, _) = ttt.forward(&u, None, true)?;
            let step0_norm = hanzo_training::zen8::tensor_l2_norm(&d0)?;
            let target = Tensor::ones((1, 8, 8), DType::F32, &dev)?;
            let mut ttt_opt = AdamW::new(
                ttt.trainable_vars(),
                ParamsAdamW {
                    lr: 0.05,
                    weight_decay: 0.0,
                    ..ParamsAdamW::default()
                },
            )?;
            let grads = d0.sub(&target)?.sqr()?.mean_all()?.backward()?;
            ttt_opt.step(&grads)?;
            let (step_dur, total_dur) = watchdog.check("smoke-ttt", 1, qad_steps + 1)?;
            emit_progress(
                "smoke-ttt",
                1,
                qad_steps + 1,
                step_dur.as_secs_f64(),
                total_dur.as_secs_f64(),
                &format!("step0_norm={step0_norm:.6} tokens={}", st0.tokens_ingested),
                MemorySnapshot::capture(),
            );

            // 2. QAD STE KL drop.
            let w = Tensor::from_vec(
                (0..128).map(|i| (i as f32 * 0.37).sin() * 0.8).collect::<Vec<_>>(),
                (8, 16),
                &dev,
            )?;
            let mut qad = DualModeQadLinear::from_linear(
                "layers.0.self_attn.o_proj",
                &Linear::new(w, None),
                QadConfig::default(),
            )?;
            let x = Tensor::from_vec(
                (0..64).map(|i| (i as f32 * 0.53).cos() * 0.9).collect::<Vec<_>>(),
                (1, 4, 16),
                &dev,
            )?;
            qad.use_teacher_weights = true;
            let t_logits = qad.forward(&x)?.detach();
            qad.use_teacher_weights = false;
            let mut qad_opt = AdamW::new(
                qad.trainable_vars(),
                ParamsAdamW {
                    lr: 0.005,
                    weight_decay: 0.0,
                    ..ParamsAdamW::default()
                },
            )?;
            let classes = vec![vec![
                TokenClass::Default,
                TokenClass::Think,
                TokenClass::ToolJson,
                TokenClass::FinalAnswer,
            ]];
            let kl_cfg = QadLossConfig {
                ce_weight: 0.0,
                ..QadLossConfig::default()
            };
            let mut kl_before = 0.0f32;
            for step in 1..=qad_steps {
                watchdog.begin_step();
                let s = qad.forward(&x)?;
                let out = qad_forward_kl_ce_loss(&s, &t_logits, None, Some(&classes), kl_cfg)?;
                let kl = out.weighted_kl.detach().to_scalar::<f32>()?;
                if step == 1 {
                    kl_before = kl;
                }
                let grads = out.loss.backward()?;
                qad_opt.step(&grads)?;
                let (step_dur, total_dur) = watchdog.check("smoke-qad", step + 1, qad_steps + 1)?;
                emit_progress(
                    "smoke-qad",
                    step + 1,
                    qad_steps + 1,
                    step_dur.as_secs_f64(),
                    total_dur.as_secs_f64(),
                    &format!("kl={kl:.5}"),
                    MemorySnapshot::capture(),
                );
            }
            let s_after = qad.forward(&x)?;
            let kl_after = qad_forward_kl_ce_loss(&s_after, &t_logits, None, Some(&classes), kl_cfg)?
                .weighted_kl
                .detach()
                .to_scalar::<f32>()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ttt_step0_norm": step0_norm,
                    "ttt_gamma_after_step1": ttt.gamma_value()?,
                    "qad_kl_before": kl_before,
                    "qad_kl_after": kl_after,
                    "qad_l2_delta": qad.l2_delta_from_teacher()?,
                    "qad_snr_db": qad.quantization_snr_db()?,
                    "memory": MemorySnapshot::capture(),
                }))?
            );
        }
    }
    Ok(())
}
