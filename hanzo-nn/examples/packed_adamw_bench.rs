//! Deterministic synthetic convergence smoke benchmark, not LLM parity evidence.
//! cargo run -p hanzo-nn --release --example packed_adamw_bench
use hanzo_ml::{Device, Result, Var};
use hanzo_nn::{AdamW, FirstMoment, Optimizer, PackedAdamW, ParamsAdamW, ParamsPackedAdamW};
use std::time::Instant;

fn run<O: Optimizer>(mut opt: O, w: &Var, steps: usize) -> Result<(f32, f64)> {
    let start = Instant::now();
    for _ in 0..steps {
        let loss = w.sqr()?.mean_all()?;
        opt.backward_step(&loss)?;
    }
    let secs = start.elapsed().as_secs_f64();
    Ok((w.sqr()?.mean_all()?.to_scalar::<f32>()?, secs))
}

fn main() -> Result<()> {
    let n = 4096;
    let steps = 1000;
    let hyper = ParamsAdamW {
        lr: 0.005,
        weight_decay: 0.,
        ..Default::default()
    };
    for seed in 0..5 {
        // Deterministic varied-sign and varied-magnitude initial conditions.
        let init: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i * 7919 + seed * 104729) % 65521) as f32 / 32760.5 - 1.;
                x * 10f32.powf((i % 7) as f32 / 3. - 1.)
            })
            .collect();
        let dense_w = Var::from_slice(&init, n, &Device::Cpu)?;
        let dense = AdamW::new(vec![dense_w.clone()], hyper.clone())?;
        let (baseline, sec) = run(dense, &dense_w, steps)?;
        println!(
            "seed={seed} mode=fp32 loss={baseline:.8e} seconds={sec:.4} state_bytes={}",
            n * 8
        );
        for first in [FirstMoment::Int4, FirstMoment::Ternary] {
            let w = Var::from_slice(&init, n, &Device::Cpu)?;
            let opt = PackedAdamW::new(
                vec![w.clone()],
                ParamsPackedAdamW {
                    adamw: hyper.clone(),
                    first,
                },
            )?;
            let bytes = opt.state_bytes();
            let (loss, sec) = run(opt, &w, steps)?;
            println!("seed={seed} mode={first:?} loss={loss:.8e} seconds={sec:.4} state_bytes={bytes} loss_delta={:.8e}", loss - baseline);
        }
    }
    Ok(())
}
