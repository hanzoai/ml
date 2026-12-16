//! Integration tests for native LLaDA / Jin 1 masked diffusion language model.

use std::collections::HashMap;

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::VarBuilder;
use hanzo_transformers::models::llada::{CacheMode, Config, GenParams, LLaDA, Model, Remasking};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn rand_tensor(shape: &[usize], scale: f32, rng: &mut StdRng, device: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng.random_range(-scale..scale)).collect();
    Tensor::from_vec(data, shape, device)
}

/// Build a tiny deterministic LLaDA model using the exact Hugging Face
/// `GSAI-ML/LLaDA-8B-Instruct` / `GSAI-ML/LLaDA-1.5` tensor key layout
/// (`model.transformer.{wte, blocks.N.*, ln_f, ff_out}`).
fn build_tiny_model(cfg: &Config, seed: u64, bias_token: Option<u32>) -> Result<LLaDA> {
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tensors = HashMap::new();

    let emb = cfg.effective_embedding_size();
    let d = cfg.d_model;
    let kv_dim = cfg.effective_n_kv_heads() * cfg.head_dim();
    let mlp = cfg.effective_mlp_hidden_size();

    tensors.insert(
        "model.transformer.wte.weight".to_string(),
        rand_tensor(&[emb, d], 0.25, &mut rng, &device)?,
    );

    for i in 0..cfg.n_layers {
        let p = format!("model.transformer.blocks.{i}");
        tensors.insert(
            format!("{p}.attn_norm.weight"),
            Tensor::ones((d,), DType::F32, &device)?,
        );
        tensors.insert(
            format!("{p}.q_proj.weight"),
            rand_tensor(&[d, d], 0.2, &mut rng, &device)?,
        );
        tensors.insert(
            format!("{p}.k_proj.weight"),
            rand_tensor(&[kv_dim, d], 0.2, &mut rng, &device)?,
        );
        tensors.insert(
            format!("{p}.v_proj.weight"),
            rand_tensor(&[kv_dim, d], 0.2, &mut rng, &device)?,
        );
        tensors.insert(
            format!("{p}.attn_out.weight"),
            rand_tensor(&[d, d], 0.2, &mut rng, &device)?,
        );
        tensors.insert(
            format!("{p}.ff_norm.weight"),
            Tensor::ones((d,), DType::F32, &device)?,
        );
        tensors.insert(
            format!("{p}.ff_proj.weight"),
            rand_tensor(&[mlp, d], 0.2, &mut rng, &device)?,
        );
        tensors.insert(
            format!("{p}.up_proj.weight"),
            rand_tensor(&[mlp, d], 0.2, &mut rng, &device)?,
        );
        tensors.insert(
            format!("{p}.ff_out.weight"),
            rand_tensor(&[d, mlp], 0.2, &mut rng, &device)?,
        );
    }

    tensors.insert(
        "model.transformer.ln_f.weight".to_string(),
        Tensor::ones((d,), DType::F32, &device)?,
    );

    let mut head_data: Vec<f32> = (0..emb * d)
        .map(|_| rng.random_range(-0.15f32..0.15f32))
        .collect();
    if let Some(target_tok) = bias_token {
        // Make ln_f output align strongly with the target token row by setting
        // the target row to large positive values and aligning wte + ln_f.
        // Because RMSNorm preserves sign of positive vectors, also boost ln_f
        // and the target row strongly so the target token dominates argmax.
        let mut ln_f_pos = vec![1.0f32; d];
        for (idx, val) in ln_f_pos.iter_mut().enumerate() {
            *val = if idx % 2 == 0 { 2.0 } else { 0.5 };
        }
        tensors.insert(
            "model.transformer.ln_f.weight".to_string(),
            Tensor::from_vec(ln_f_pos, (d,), &device)?,
        );
        // Zero out all other rows slightly and make target row strongly positive
        // along all dimensions; also ensure hidden states stay predominantly positive
        // by biasing wte rows positively so RMSNorm(h) has positive dot product.
        let wte_pos: Vec<f32> = (0..emb * d)
            .map(|_| rng.random_range(0.4f32..0.6f32))
            .collect();
        tensors.insert(
            "model.transformer.wte.weight".to_string(),
            Tensor::from_vec(wte_pos, (emb, d), &device)?,
        );
        for v in &mut head_data {
            *v *= 0.01;
        }
        let row_start = (target_tok as usize) * d;
        for val in &mut head_data[row_start..row_start + d] {
            *val = 4.0;
        }
    }
    tensors.insert(
        "model.transformer.ff_out.weight".to_string(),
        Tensor::from_vec(head_data, (emb, d), &device)?,
    );

    let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
    Model::new(cfg, vb)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let va = a.flatten_all()?.to_vec1::<f32>()?;
    let vb = b.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(va.len(), vb.len(), "tensor element count mismatch");
    Ok(va
        .iter()
        .zip(vb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

#[test]
fn config_parses_real_llada_8b_instruct_and_1_5_schema() -> Result<()> {
    // Exact config.json schema from GSAI-ML/LLaDA-8B-Instruct and GSAI-ML/LLaDA-1.5.
    let hf_json = r#"{
        "activation_type": "silu",
        "alibi": false,
        "architectures": ["LLaDAModelLM"],
        "attention_dropout": 0.0,
        "block_group_size": 1,
        "block_type": "llama",
        "d_model": 4096,
        "embedding_size": 126464,
        "eos_token_id": 126081,
        "include_bias": false,
        "include_qkv_bias": false,
        "layer_norm_type": "rms",
        "mask_token_id": 126336,
        "max_sequence_length": 4096,
        "mlp_hidden_size": 12288,
        "mlp_ratio": 4,
        "model_type": "llada",
        "n_heads": 32,
        "n_kv_heads": 32,
        "n_layers": 32,
        "pad_token_id": 126081,
        "rms_norm_eps": 1e-05,
        "rope": true,
        "rope_full_precision": true,
        "rope_theta": 500000.0,
        "scale_logits": false,
        "use_cache": false,
        "vocab_size": 126464,
        "weight_tying": false
    }"#;

    let parsed: Config = serde_json::from_str(hf_json).expect("parse LLaDA-8B/1.5 config.json");
    let preset = Config::llada_8b();
    let jin1 = Config::jin1_8b();

    assert_eq!(parsed.d_model, preset.d_model);
    assert_eq!(parsed.n_heads, preset.n_heads);
    assert_eq!(parsed.effective_n_kv_heads(), preset.effective_n_kv_heads());
    assert_eq!(parsed.n_layers, preset.n_layers);
    assert_eq!(
        parsed.effective_mlp_hidden_size(),
        preset.effective_mlp_hidden_size()
    );
    assert_eq!(parsed.vocab_size, preset.vocab_size);
    assert_eq!(
        parsed.effective_embedding_size(),
        preset.effective_embedding_size()
    );
    assert_eq!(parsed.max_sequence_length, preset.max_sequence_length);
    assert_eq!(parsed.mask_token_id, 126_336);
    assert_eq!(parsed.eos_token_id, 126_081);
    assert!((parsed.rms_norm_eps - 1e-5).abs() < 1e-12);
    assert!((parsed.rope_theta - 500_000.0).abs() < 1e-6);
    assert_eq!(jin1.d_model, parsed.d_model);

    // Minimal config verifying serde defaults (n_kv_heads, mask_token_id, eos_token_id).
    let minimal_json = r#"{
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 4,
        "vocab_size": 32000
    }"#;
    let minimal: Config = serde_json::from_str(minimal_json).expect("parse minimal config");
    assert_eq!(minimal.effective_n_kv_heads(), 8);
    assert_eq!(minimal.effective_embedding_size(), 32_000);
    assert_eq!(minimal.effective_mlp_hidden_size(), 2048);
    assert_eq!(minimal.mask_token_id, 126_336);
    assert_eq!(minimal.eos_token_id, 126_081);
    Ok(())
}

#[test]
fn bidirectional_attention_perturbing_later_token_changes_earlier_logits() -> Result<()> {
    let cfg = Config::tiny_for_test();
    let model = build_tiny_model(&cfg, 7, None)?;
    let device = Device::Cpu;

    let seq_a = Tensor::from_slice(&[5u32, 12, 23, 34, 45, 56], (1, 6), &device)?;
    let seq_b = Tensor::from_slice(&[5u32, 12, 23, 34, 45, 99], (1, 6), &device)?;

    let logits_a = model.forward(&seq_a)?;
    let logits_b = model.forward(&seq_b)?;
    assert_eq!(logits_a.dims(), &[1, 6, cfg.vocab_size]);

    // In a causal decoder, position 0 cannot depend on position 5.
    // In LLaDA's bidirectional transformer, changing position 5 MUST change position 0.
    let pos0_a = logits_a.narrow(1, 0, 1)?;
    let pos0_b = logits_b.narrow(1, 0, 1)?;
    let diff = max_abs_diff(&pos0_a, &pos0_b)?;
    assert!(
        diff > 1e-4,
        "expected non-causal bidirectional influence from token 5 to token 0, got max_abs_diff={diff:.3e}"
    );
    Ok(())
}

#[test]
fn prefix_cache_matches_uncached_forward_and_generates_deterministically() -> Result<()> {
    let cfg = Config::tiny_for_test();
    let model = build_tiny_model(&cfg, 19, None)?;
    let device = Device::Cpu;

    // Sequence of length 10: prefix [0..6), active block [6..10).
    let tokens = [3u32, 11, 22, 33, 44, 55, 255, 255, 255, 255];
    let full_input = Tensor::from_slice(&tokens, (1, 10), &device)?;
    let block_input = Tensor::from_slice(&tokens[6..10], (1, 4), &device)?;

    // Reference uncached forward on [0..10).
    let ref_logits = model.forward(&full_input)?;
    let ref_block = ref_logits.narrow(1, 6, 4)?;

    // Prefix cache prefill + cached active-block forward with rope_offset = 6.
    let mut cache = model.new_kv_cache();
    let prefill_logits =
        model.forward_prefill_cache(&full_input, 6, 10, CacheMode::Prefix, &mut cache)?;
    assert_eq!(cache.prefix_len(), 6);
    assert_eq!(cache.suffix_len(), 0);
    assert_eq!(cache.block_range(), (6, 10));
    assert_eq!(prefill_logits.dims(), &[1, 10, cfg.vocab_size]);

    let cached_block = model.forward_block_cached(&block_input, 6, &cache)?;
    assert_eq!(cached_block.dims(), &[1, 4, cfg.vocab_size]);

    // All values must be finite and match uncached bidirectional forward closely.
    let vals = cached_block.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "non-finite logits in Prefix cache"
    );
    let diff = max_abs_diff(&ref_block, &cached_block)?;
    assert!(
        diff < 1e-5,
        "Prefix cached active-block logits diverged from uncached reference: max_abs_diff={diff:.3e}"
    );

    // End-to-end deterministic greedy generation under CacheMode::None and CacheMode::Prefix.
    let prompt = [4u32, 8, 15, 16];
    let params_none = GenParams {
        gen_length: 8,
        steps: 8,
        block_length: 4,
        temperature: 0.0,
        remasking: Remasking::LowConfidence,
        cache_mode: CacheMode::None,
        confidence_threshold: None,
        stop_on_eos_block: false,
        ..Default::default()
    };
    let (out_none_1, stats_none) = model.generate(&prompt, &params_none)?;
    let (out_none_2, _) = model.generate(&prompt, &params_none)?;
    assert_eq!(out_none_1, out_none_2);
    assert_eq!(out_none_1.len(), 8);
    assert_eq!(stats_none.cache_mode, CacheMode::None);
    assert_eq!(stats_none.steps_executed, 8);
    assert!(out_none_1
        .iter()
        .all(|&t| t != cfg.mask_token_id && (t as usize) < cfg.vocab_size));

    let params_prefix = GenParams {
        cache_mode: CacheMode::Prefix,
        ..params_none
    };
    let (out_prefix_1, stats_prefix) = model.generate(&prompt, &params_prefix)?;
    let (out_prefix_2, _) = model.generate(&prompt, &params_prefix)?;
    assert_eq!(out_prefix_1, out_prefix_2);
    assert_eq!(out_prefix_1.len(), 8);
    assert_eq!(stats_prefix.cache_mode, CacheMode::Prefix);
    assert_eq!(stats_prefix.steps_executed, 8);
    assert!(out_prefix_1
        .iter()
        .all(|&t| t != cfg.mask_token_id && (t as usize) < cfg.vocab_size));
    Ok(())
}

#[test]
fn dual_cache_prefix_active_suffix_invariants_across_blocks() -> Result<()> {
    let cfg = Config::tiny_for_test();
    let model = build_tiny_model(&cfg, 29, None)?;
    let device = Device::Cpu;

    // Total length = 16: prompt [0..4), block 0 [4..8), block 1 [8..12), block 2 [12..16).
    let tokens = [
        1u32, 2, 3, 4, 10, 20, 30, 40, 255, 255, 255, 255, 255, 255, 255, 255,
    ];
    let full_input = Tensor::from_slice(&tokens, (1, 16), &device)?;
    let ref_full = model.forward(&full_input)?;

    let mut cache = model.new_kv_cache();
    let n_kv = cfg.effective_n_kv_heads();
    let head_dim = cfg.head_dim();

    for (block_start, block_end) in [(4usize, 8usize), (8, 12), (12, 16)] {
        let block_len = block_end - block_start;
        let expected_suffix = 16 - block_end;

        model.forward_prefill_cache(
            &full_input,
            block_start,
            block_end,
            CacheMode::Dual,
            &mut cache,
        )?;

        assert_eq!(cache.prefix_len(), block_start);
        assert_eq!(cache.suffix_len(), expected_suffix);
        assert_eq!(cache.block_range(), (block_start, block_end));
        assert_eq!(cache.total_len(), 16);

        for layer in 0..cfg.n_layers {
            let (pk, pv) = cache
                .layer_prefix(layer)
                .expect("prefix KV populated for every layer");
            assert_eq!(pk.dims(), &[1, n_kv, block_start, head_dim]);
            assert_eq!(pv.dims(), &[1, n_kv, block_start, head_dim]);

            if expected_suffix > 0 {
                let (sk, sv) = cache
                    .layer_suffix(layer)
                    .expect("suffix KV populated for non-final block");
                assert_eq!(sk.dims(), &[1, n_kv, expected_suffix, head_dim]);
                assert_eq!(sv.dims(), &[1, n_kv, expected_suffix, head_dim]);
            } else {
                assert!(cache.layer_suffix(layer).is_none());
            }
        }

        // Exact equivalence between Dual cached forward and full uncached forward
        // on the same unchanged block tokens.
        let block_input =
            Tensor::from_slice(&tokens[block_start..block_end], (1, block_len), &device)?;
        let cached_logits = model.forward_block_cached(&block_input, block_start, &cache)?;
        let ref_slice = ref_full.narrow(1, block_start, block_len)?;
        assert_eq!(cached_logits.dims(), &[1, block_len, cfg.vocab_size]);
        let diff = max_abs_diff(&ref_slice, &cached_logits)?;
        assert!(
            diff < 1e-5,
            "Dual cache mismatch at block [{block_start}..{block_end}): max_abs_diff={diff:.3e}"
        );
    }

    // End-to-end multi-block Dual generation.
    let (out, stats) = model.generate(
        &[1u32, 2, 3, 4],
        &GenParams {
            gen_length: 12,
            steps: 12,
            block_length: 4,
            temperature: 0.0,
            cache_mode: CacheMode::Dual,
            stop_on_eos_block: false,
            ..Default::default()
        },
    )?;
    assert_eq!(out.len(), 12);
    assert_eq!(stats.cache_mode, CacheMode::Dual);
    assert_eq!(stats.steps_executed, 12);
    assert!(out
        .iter()
        .all(|&t| t != cfg.mask_token_id && (t as usize) < cfg.vocab_size));
    Ok(())
}

#[test]
fn confidence_threshold_parallel_unmasking_reduces_steps() -> Result<()> {
    let cfg = Config::tiny_for_test();
    // Low threshold (0.01) on a 256-vocab model with sharp predictions unmasks multiple
    // tokens per step and finishes each block in fewer steps than steps_per_block.
    let model = build_tiny_model(&cfg, 41, Some(42))?;

    let (tokens, stats) = model.generate(
        &[1u32, 2, 3, 4],
        &GenParams {
            gen_length: 16,
            steps: 16,
            block_length: 4,
            temperature: 0.0,
            cache_mode: CacheMode::Dual,
            confidence_threshold: Some(0.01),
            stop_on_eos_block: false,
            ..Default::default()
        },
    )?;

    assert_eq!(tokens.len(), 16);
    assert_eq!(stats.tokens_generated, 16);
    assert_eq!(stats.max_steps, 16);
    assert!(
        stats.steps_executed < stats.max_steps,
        "expected confidence threshold to skip steps: executed={} max={}",
        stats.steps_executed,
        stats.max_steps
    );
    assert!(
        stats.tokens_per_step > 1.0,
        "expected tokens_per_step > 1.0, got {}",
        stats.tokens_per_step
    );
    assert!(tokens.iter().all(|&t| t != cfg.mask_token_id));
    Ok(())
}

#[test]
fn early_eos_block_stop_halts_before_remaining_blocks() -> Result<()> {
    let cfg = Config::tiny_for_test();
    // Bias head toward eos_token_id so block 0 reliably commits EOS.
    let model = build_tiny_model(&cfg, 53, Some(cfg.eos_token_id))?;
    let prompt = [7u32, 8, 9, 10];

    for mode in [CacheMode::None, CacheMode::Prefix, CacheMode::Dual] {
        let (tokens, stats) = model.generate(
            &prompt,
            &GenParams {
                gen_length: 16,
                steps: 16,
                block_length: 4,
                temperature: 0.0,
                cache_mode: mode,
                confidence_threshold: None,
                stop_on_eos_block: true,
                ..Default::default()
            },
        )?;

        assert!(
            stats.early_stopped,
            "expected early_stopped=true for cache_mode={mode:?}"
        );
        assert_eq!(
            tokens.len(),
            4,
            "expected halt after block 0 (4 tokens) for cache_mode={mode:?}, got {}",
            tokens.len()
        );
        assert_eq!(stats.tokens_generated, 4);
        assert!(
            stats.steps_executed <= 4 && stats.steps_executed < stats.max_steps,
            "expected <= 4 steps executed, got {} (max {})",
            stats.steps_executed,
            stats.max_steps
        );
        assert!(tokens.contains(&cfg.eos_token_id));
        assert!(!tokens.contains(&cfg.mask_token_id));
    }

    // With stop_on_eos_block = false, all 4 blocks (16 tokens) must be generated.
    let (full_tokens, full_stats) = model.generate(
        &prompt,
        &GenParams {
            gen_length: 16,
            steps: 16,
            block_length: 4,
            temperature: 0.0,
            cache_mode: CacheMode::Dual,
            stop_on_eos_block: false,
            ..Default::default()
        },
    )?;
    assert!(!full_stats.early_stopped);
    assert_eq!(full_tokens.len(), 16);
    assert_eq!(full_stats.steps_executed, 16);
    Ok(())
}

#[test]
fn gumbel_max_temperature_sampling_is_reproducible_with_seed() -> Result<()> {
    let cfg = Config::tiny_for_test();
    let model = build_tiny_model(&cfg, 97, None)?;
    let prompt = [1u32, 3, 5, 7];

    let params_seed_42 = GenParams {
        gen_length: 12,
        steps: 12,
        block_length: 4,
        temperature: 0.85,
        remasking: Remasking::LowConfidence,
        cache_mode: CacheMode::Dual,
        confidence_threshold: None,
        stop_on_eos_block: false,
        seed: Some(42),
        ..Default::default()
    };

    let (run_a, stats_a) = model.generate(&prompt, &params_seed_42)?;
    let (run_b, stats_b) = model.generate(&prompt, &params_seed_42)?;
    assert_eq!(
        run_a, run_b,
        "same seed must produce identical Gumbel-max output"
    );
    assert_eq!(stats_a, stats_b);
    assert_eq!(run_a.len(), 12);
    assert!(run_a
        .iter()
        .all(|&t| t != cfg.mask_token_id && (t as usize) < cfg.vocab_size));

    let params_seed_1337 = GenParams {
        seed: Some(1337),
        ..params_seed_42
    };
    let (run_c, _) = model.generate(&prompt, &params_seed_1337)?;
    assert_ne!(
        run_a, run_c,
        "different seeds at temperature=0.85 should produce distinct samples"
    );
    Ok(())
}
