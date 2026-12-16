//! Falsifiable parity gate for the I-JEPA encoder against `transformers.IJepaModel`.
//!
//! `ijepa_tiny_matches_hf` (committed, no network) loads a tiny 2-layer I-JEPA whose
//! weights + reference output came from the real Hugging Face `IJepaModel`, and asserts
//! per-patch **absolute** parity to 1e-4 fp32 on CPU. With O(1) activations and only two
//! layers this isolates arithmetic/layout/naming correctness from accumulation depth —
//! it matches to ~7e-7, i.e. exactly.
//!
//! `ijepa_real_vith14_matches_hf` (`#[ignore]`, needs the 2.5GB checkpoint) runs the real
//! `facebook/ijepa_vith14_1k` ViT-H/14. Its `last_hidden_state` reaches magnitude ~21, so
//! the meaningful gate for a 32-layer fp32 comparison across two different GEMM backends
//! (torch/oneDNN vs the `gemm` crate) is **relative** max error < 1e-4 and cosine ≈ 1;
//! the absolute max diff (~1.7e-3, i.e. 8e-5 relative) is backend accumulation, not a bug.
//! Run with:
//!   IJEPA_REAL_WEIGHTS=.../model.safetensors IJEPA_REAL_IO=.../real_io.safetensors \
//!     cargo test -p hanzo-transformers --test ijepa -- --ignored --nocapture

use std::collections::HashMap;
use std::fmt;

use hanzo_ml::{DType, Device, Result, Tensor, Var};
use hanzo_nn::{VarBuilder, VarMap};
use hanzo_transformers::models::ijepa::{
    ema_update_params, vicreg_loss, Config, IJepaModel, IJepaPredictor, PredictorConfig,
    SaccadeConfig, SaccadePredictor,
};
use hanzo_transformers::utils::bidirectional_sdpa;

const TINY_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/ijepa_tiny.safetensors"
);

fn tiny_config() -> Config {
    Config {
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 64,
        hidden_act: hanzo_nn::Activation::Gelu,
        layer_norm_eps: 1e-6,
        image_size: 28,
        patch_size: 14,
        num_channels: 3,
        qkv_bias: true,
    }
}

struct Metrics {
    max_abs: f32,
    mean_abs: f32,
    rel: f32,
    cosine: f32,
}

impl fmt::Display for Metrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "max_abs={:.3e} mean_abs={:.3e} rel={:.3e} cosine={:.9}",
            self.max_abs, self.mean_abs, self.rel, self.cosine
        )
    }
}

fn compare(out: &Tensor, reference: &Tensor) -> Result<Metrics> {
    let a = out.flatten_all()?.to_vec1::<f32>()?;
    let b = reference.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(a.len(), b.len(), "shape mismatch in comparison");
    let mut max_abs = 0f32;
    let mut sum_abs = 0f64;
    let mut max_ref = 0f32;
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        max_abs = max_abs.max(d);
        sum_abs += d as f64;
        max_ref = max_ref.max(y.abs());
        dot += (x * y) as f64;
        na += (x * x) as f64;
        nb += (y * y) as f64;
    }
    Ok(Metrics {
        max_abs,
        mean_abs: (sum_abs / a.len() as f64) as f32,
        rel: max_abs / max_ref.max(f32::MIN_POSITIVE),
        cosine: (dot / (na.sqrt() * nb.sqrt())) as f32,
    })
}

/// Runs the encoder against the stored HF reference and returns
/// (per-patch metrics, mean-pooled metrics).
fn run(
    weights: &str,
    io: &HashMap<String, Tensor>,
    cfg: &Config,
    device: &Device,
) -> Result<(Metrics, Metrics)> {
    let pixel_values = io
        .get("__io.pixel_values")
        .expect("pixel_values in fixture");
    let ref_lhs = io
        .get("__io.ref_last_hidden_state")
        .expect("ref_last_hidden_state in fixture");
    let ref_pooled = io.get("__io.ref_pooled").expect("ref_pooled in fixture");

    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, device)? };
    let model = IJepaModel::new(cfg, vb)?;

    let out = model.forward(pixel_values)?;
    assert_eq!(out.dims(), ref_lhs.dims(), "last_hidden_state shape != HF");
    let lhs = compare(&out, ref_lhs)?;

    let pooled = model.forward_pooled(pixel_values)?;
    let pooled_m = compare(&pooled, ref_pooled)?;
    Ok((lhs, pooled_m))
}

#[test]
fn ijepa_tiny_matches_hf() -> Result<()> {
    let device = Device::Cpu;
    let io = hanzo_ml::safetensors::load(TINY_FIXTURE, &device)?;
    let (lhs, pooled) = run(TINY_FIXTURE, &io, &tiny_config(), &device)?;
    println!("tiny per-patch: {lhs}");
    println!("tiny pooled:    {pooled}");
    // O(1) activations, 2 layers -> exact match well inside the absolute 1e-4 gate.
    assert!(
        lhs.max_abs < 1e-4,
        "per-patch max_abs {:.3e} >= 1e-4",
        lhs.max_abs
    );
    assert!(
        pooled.max_abs < 1e-4,
        "pooled max_abs {:.3e} >= 1e-4",
        pooled.max_abs
    );
    Ok(())
}

#[test]
#[ignore = "requires the 2.5GB facebook/ijepa_vith14_1k checkpoint via IJEPA_REAL_* env vars"]
fn ijepa_real_vith14_matches_hf() -> Result<()> {
    let weights = std::env::var("IJEPA_REAL_WEIGHTS").expect("set IJEPA_REAL_WEIGHTS");
    let io_path = std::env::var("IJEPA_REAL_IO").expect("set IJEPA_REAL_IO");
    let device = Device::Cpu;
    let io = hanzo_ml::safetensors::load(&io_path, &device)?;
    let (lhs, pooled) = run(&weights, &io, &Config::vit_huge_patch14_224(), &device)?;
    println!("vith14 per-patch: {lhs}");
    println!("vith14 pooled:    {pooled}");
    // 32 layers, activations up to ~21: gate on relative error + cosine (cross-backend fp32).
    assert!(
        lhs.rel < 1e-4,
        "per-patch relative error {:.3e} >= 1e-4",
        lhs.rel
    );
    assert!(
        lhs.cosine > 0.99999,
        "per-patch cosine {:.9} <= 0.99999",
        lhs.cosine
    );
    assert!(
        pooled.rel < 1e-4,
        "pooled relative error {:.3e} >= 1e-4",
        pooled.rel
    );
    Ok(())
}

fn test_devices() -> Result<Vec<Device>> {
    #[allow(unused_mut)]
    let mut devs = vec![Device::Cpu];
    #[cfg(feature = "metal")]
    {
        if let Ok(metal) = Device::new_metal(0) {
            devs.push(metal);
        }
    }
    Ok(devs)
}

fn assert_all_finite(t: &Tensor, label: &str) -> Result<()> {
    let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "{label} contains non-finite values"
    );
    Ok(())
}

/// Small SDPA-aligned ViT config (`head_dim = 64` so Metal hits fused `hanzo_nn::ops::sdpa`).
fn sdpa_small_encoder_cfg() -> Config {
    Config {
        hidden_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 2, // head_dim = 64
        intermediate_size: 256,
        hidden_act: hanzo_nn::Activation::Gelu,
        layer_norm_eps: 1e-6,
        image_size: 56,
        patch_size: 14, // 4x4 = 16 patches
        num_channels: 3,
        qkv_bias: true,
    }
}

fn sdpa_small_predictor_cfg() -> PredictorConfig {
    PredictorConfig {
        encoder_hidden_size: 128,
        predictor_hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2, // head_dim = 32 (Metal SDPA supported)
        intermediate_size: 128,
        hidden_act: hanzo_nn::Activation::Gelu,
        layer_norm_eps: 1e-6,
        num_patches: 16,
        qkv_bias: true,
    }
}

#[test]
fn ijepa_forward_and_masked_context() -> Result<()> {
    let cfg = sdpa_small_encoder_cfg();
    assert_eq!(cfg.num_patches(), 16);

    for dev in test_devices()? {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let model = IJepaModel::new(&cfg, vb)?;
        let pixels = Tensor::randn(0f32, 1f32, (2, 3, 56, 56), &dev)?;

        let full = model.forward(&pixels)?;
        assert_eq!(full.dims(), &[2, 16, 128]);
        assert_all_finite(&full, "ijepa full forward")?;

        let pooled = model.forward_pooled(&pixels)?;
        assert_eq!(pooled.dims(), &[2, 128]);
        assert_all_finite(&pooled, "ijepa pooled forward")?;

        // 1D shared context indices across the batch.
        let ctx_1d = Tensor::from_slice(&[0u32, 1, 2, 4, 5, 6], 6, &dev)?;
        let ctx_out_1d = model.forward_masked(&pixels, &ctx_1d)?;
        assert_eq!(ctx_out_1d.dims(), &[2, 6, 128]);
        assert_all_finite(&ctx_out_1d, "ijepa masked 1d")?;

        // 2D per-sample context indices.
        let ctx_2d =
            Tensor::from_slice(&[0u32, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15], (2, 6), &dev)?;
        let ctx_out_2d = model.forward_masked(&pixels, &ctx_2d)?;
        assert_eq!(ctx_out_2d.dims(), &[2, 6, 128]);
        assert_all_finite(&ctx_out_2d, "ijepa masked 2d")?;
    }
    Ok(())
}

#[test]
fn ijepa_predictor_masked_rollout() -> Result<()> {
    let enc_cfg = sdpa_small_encoder_cfg();
    let pred_cfg = sdpa_small_predictor_cfg();

    for dev in test_devices()? {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let encoder = IJepaModel::new(&enc_cfg, vb.pp("encoder_root"))?;
        let predictor = IJepaPredictor::new(&pred_cfg, vb.pp("predictor"))?;

        let pixels = Tensor::randn(0f32, 1f32, (2, 3, 56, 56), &dev)?;

        // 1D shared context & target masks.
        let ctx_idx = Tensor::from_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7], 8, &dev)?;
        let tgt_idx_a = Tensor::from_slice(&[8u32, 9, 10, 11], 4, &dev)?;
        let tgt_idx_b = Tensor::from_slice(&[12u32, 13, 14, 15], 4, &dev)?;

        let ctx_latents = encoder.forward_masked(&pixels, &ctx_idx)?;
        assert_eq!(ctx_latents.dims(), &[2, 8, 128]);

        let pred_a = predictor.forward(&ctx_latents, &ctx_idx, &tgt_idx_a)?;
        let pred_b = predictor.forward(&ctx_latents, &ctx_idx, &tgt_idx_b)?;
        assert_eq!(pred_a.dims(), &[2, 4, 128]);
        assert_eq!(pred_b.dims(), &[2, 4, 128]);
        assert_all_finite(&pred_a, "predictor 1d rollout a")?;
        assert_all_finite(&pred_b, "predictor 1d rollout b")?;

        // Distinct target positions must produce distinct latent predictions.
        let diff = (&pred_a - &pred_b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff > 1e-4,
            "predictor ignored target positional embeddings (diff={diff})"
        );

        // 2D per-sample context & target indices.
        let ctx_2d = Tensor::from_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7], (2, 4), &dev)?;
        let tgt_2d = Tensor::from_slice(&[8u32, 9, 10, 11, 12, 13], (2, 3), &dev)?;
        let ctx_latents_2d = encoder.forward_masked(&pixels, &ctx_2d)?;
        let pred_2d = predictor.forward(&ctx_latents_2d, &ctx_2d, &tgt_2d)?;
        assert_eq!(pred_2d.dims(), &[2, 3, 128]);
        assert_all_finite(&pred_2d, "predictor 2d rollout")?;
    }
    Ok(())
}

#[test]
fn saccade_predictor_forward_and_cycle_consistency() -> Result<()> {
    let cfg = SaccadeConfig {
        latent_dim: 64,
        action_dim: 6,
        num_fourier_bands: 4,
        hidden_dim: 64,
        num_layers: 2,
        layer_norm_eps: 1e-6,
    };
    assert_eq!(cfg.pose_dim(), 6 * (1 + 2 * 4));

    for dev in test_devices()? {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let saccade = SaccadePredictor::new(&cfg, vb.pp("saccade"))?;

        let z_t = Tensor::randn(0f32, 1f32, (4, 64), &dev)?;
        let fwd_action = Tensor::randn(0f32, 0.25f32, (4, 6), &dev)?;
        let inv_action = fwd_action.neg()?;

        let (z_next, cycle_loss) =
            saccade.cycle_consistency_loss(&z_t, &fwd_action, &inv_action)?;
        assert_eq!(z_next.dims(), &[4, 64]);
        assert_all_finite(&z_next, "saccade z_next")?;

        let cyc_val = cycle_loss.to_scalar::<f32>()?;
        assert!(
            cyc_val.is_finite() && cyc_val >= 0.0,
            "invalid cycle loss: {cyc_val}"
        );

        // Verify autograd backprop flows through SaccadePredictor cycle loss into weights.
        let grads = cycle_loss.backward()?;
        let has_nonzero_grad = varmap.all_vars().iter().any(|v| {
            grads
                .get(v)
                .and_then(|g| g.abs().ok())
                .and_then(|g| g.max_all().ok())
                .and_then(|m| m.to_scalar::<f32>().ok())
                .map(|m| m > 0.0)
                .unwrap_or(false)
        });
        assert!(
            has_nonzero_grad,
            "expected non-zero gradients through SaccadePredictor cycle loss"
        );
    }
    Ok(())
}

/// Deterministic orthogonal matrix of shape `(n, d)` (`n >= d`, `n` a power of two) whose
/// columns have zero mean, exact sample std = 1, and zero off-diagonal sample covariance.
fn isotropic_embeddings(n: usize, d: usize, dev: &Device) -> Result<Tensor> {
    assert!(n.is_power_of_two() && n > d);
    // Walsh-Hadamard columns 1..=d (skipping the all-ones column 0) are pairwise orthogonal
    // and zero-mean with entries in {-1, +1}. Scale by sqrt((n - 1) / n) so sample std = 1.
    let scale = ((n - 1) as f32 / n as f32).sqrt();
    let mut data = Vec::with_capacity(n * d);
    for r in 0..n {
        for c in 1..=d {
            let sign = if (r & c).count_ones() % 2 == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            data.push(sign * scale);
        }
    }
    Tensor::from_vec(data, (n, d), dev)
}

#[test]
fn vicreg_loss_detects_collapse_vs_isotropic() -> Result<()> {
    let eps = 1e-4;
    for dev in test_devices()? {
        // 1. Collapsed constant embeddings: variance loss ~ 1 - sqrt(eps) ~ 0.99.
        let collapsed = Tensor::full(2.5f32, (32, 16), &dev)?;
        let loss_c = vicreg_loss(&collapsed, &collapsed, 25.0, 25.0, 1.0, eps)?;
        let inv_c = loss_c.invariance.to_scalar::<f32>()?;
        let var_c = loss_c.variance.to_scalar::<f32>()?;
        let cov_c = loss_c.covariance.to_scalar::<f32>()?;
        assert!(
            inv_c < 1e-6,
            "collapsed invariance expected ~0, got {inv_c}"
        );
        assert!(
            var_c > 0.95,
            "collapsed variance loss must detect collapse (>0.95), got {var_c}"
        );
        assert!(
            cov_c < 1e-6,
            "collapsed covariance expected ~0, got {cov_c}"
        );

        // 2. Correlated embeddings (all columns identical to a zero-mean unit-std column):
        //    variance loss ~ 0, covariance loss high (> 10).
        let base_col: Vec<f32> = (0..32)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 } * (31.0f32 / 32.0).sqrt())
            .collect();
        let col = Tensor::from_vec(base_col, (32, 1), &dev)?;
        let correlated = col.broadcast_as((32, 16))?.contiguous()?;
        let loss_corr = vicreg_loss(&correlated, &correlated, 25.0, 25.0, 1.0, eps)?;
        let var_corr = loss_corr.variance.to_scalar::<f32>()?;
        let cov_corr = loss_corr.covariance.to_scalar::<f32>()?;
        assert!(
            var_corr < 1e-3,
            "unit-std correlated variance expected ~0, got {var_corr}"
        );
        assert!(
            cov_corr > 10.0,
            "redundant correlated dims must produce high cov loss (>10), got {cov_corr}"
        );

        // 3. Isotropic uncorrelated unit-variance embeddings: both var & cov ~ 0.
        let iso = isotropic_embeddings(32, 16, &dev)?;
        let loss_iso = vicreg_loss(&iso, &iso, 25.0, 25.0, 1.0, eps)?;
        let inv_iso = loss_iso.invariance.to_scalar::<f32>()?;
        let var_iso = loss_iso.variance.to_scalar::<f32>()?;
        let cov_iso = loss_iso.covariance.to_scalar::<f32>()?;
        assert!(
            inv_iso < 1e-6,
            "isotropic invariance expected ~0, got {inv_iso}"
        );
        assert!(
            var_iso < 1e-4,
            "isotropic variance expected ~0, got {var_iso}"
        );
        assert!(
            cov_iso < 1e-4,
            "isotropic covariance expected ~0, got {cov_iso}"
        );

        // 4. 3D (B, T, D) input + autograd check.
        let z_var = Var::from_tensor(&iso.reshape((4, 8, 16))?)?;
        let z_tgt = (&iso.reshape((4, 8, 16))? + 0.1)?;
        let loss_3d = vicreg_loss(z_var.as_tensor(), &z_tgt, 25.0, 25.0, 1.0, eps)?;
        let grads = loss_3d.total.backward()?;
        let g = grads
            .get(&z_var)
            .expect("gradient must flow into vicreg_loss input");
        assert_all_finite(g, "vicreg_loss grad")?;
    }
    Ok(())
}

#[test]
fn ema_update_params_interpolates_correctly() -> Result<()> {
    for dev in test_devices()? {
        let t0 = Var::from_tensor(&Tensor::full(1.0f32, (4, 8), &dev)?)?;
        let o0 = Var::from_tensor(&Tensor::full(5.0f32, (4, 8), &dev)?)?;

        ema_update_params(std::slice::from_ref(&t0), std::slice::from_ref(&o0), 0.75)?;
        let vals = t0.as_tensor().flatten_all()?.to_vec1::<f32>()?;
        for v in vals {
            assert!(
                (v - 2.0).abs() < 1e-5,
                "expected 0.75*1 + 0.25*5 = 2.0, got {v}"
            );
        }

        // Reject invalid momentum & mismatched slices.
        assert!(
            ema_update_params(std::slice::from_ref(&t0), std::slice::from_ref(&o0), 1.5).is_err()
        );
        assert!(ema_update_params(std::slice::from_ref(&t0), &[], 0.99).is_err());
    }
    Ok(())
}

#[test]
fn bidirectional_sdpa_matches_reference_attention() -> Result<()> {
    for dev in test_devices()? {
        for head_dim in [64usize, 80] {
            let (b, h, l) = (2, 4, 32);
            let q = Tensor::randn(0f32, 0.5f32, (b, h, l, head_dim), &dev)?;
            let k = Tensor::randn(0f32, 0.5f32, (b, h, l, head_dim), &dev)?;
            let v = Tensor::randn(0f32, 0.5f32, (b, h, l, head_dim), &dev)?;
            let scale = 1.0 / (head_dim as f32).sqrt();

            let fast = bidirectional_sdpa(&q, &k, &v, scale)?;
            let scores = (q.matmul(&k.t()?)? * (scale as f64))?;
            let ref_out = hanzo_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?;

            let m = compare(&fast, &ref_out)?;
            assert!(
                m.max_abs < 1e-4,
                "bidirectional_sdpa mismatch on {dev:?} head_dim={head_dim}: {m}"
            );
        }
    }
    Ok(())
}

#[test]
fn ijepa_fused_inference_matches_autograd_path() -> Result<()> {
    let enc_cfg = sdpa_small_encoder_cfg();
    let pred_cfg = sdpa_small_predictor_cfg();

    for dev in test_devices()? {
        let varmap = VarMap::new();
        let vb_train = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let enc_train = IJepaModel::new(&enc_cfg, vb_train.pp("enc"))?;
        let pred_train = IJepaPredictor::new(&pred_cfg, vb_train.pp("pred"))?;

        // Detach weights so `track_op() == false`, exercising fused Metal SDPA during inference.
        let detached: HashMap<String, Tensor> = varmap
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_detached_tensor()))
            .collect();
        let vb_infer = VarBuilder::from_tensors(detached, DType::F32, &dev);
        let enc_infer = IJepaModel::new(&enc_cfg, vb_infer.pp("enc"))?;
        let pred_infer = IJepaPredictor::new(&pred_cfg, vb_infer.pp("pred"))?;

        let pixels = Tensor::randn(0f32, 1f32, (2, 3, 56, 56), &dev)?;
        let ctx_idx = Tensor::from_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7], 8, &dev)?;
        let tgt_idx = Tensor::from_slice(&[8u32, 9, 10, 11], 4, &dev)?;

        let ctx_t = enc_train.forward_masked(&pixels, &ctx_idx)?;
        let ctx_i = enc_infer.forward_masked(&pixels, &ctx_idx)?;
        let enc_m = compare(&ctx_i, &ctx_t)?;
        assert!(
            enc_m.max_abs < 1e-4,
            "encoder fused vs autograd mismatch on {dev:?}: {enc_m}"
        );

        let out_t = pred_train.forward(&ctx_t, &ctx_idx, &tgt_idx)?;
        let out_i = pred_infer.forward(&ctx_i, &ctx_idx, &tgt_idx)?;
        let pred_m = compare(&out_i, &out_t)?;
        assert!(
            pred_m.max_abs < 1e-4,
            "predictor fused vs autograd mismatch on {dev:?}: {pred_m}"
        );
    }
    Ok(())
}
