//! Zen 7 — Composable Orthogonal Programmable Intelligence Architecture.
//!
//! Built directly from the orthogonal building blocks in [`crate::models::zen::blocks`] and
//! [`hanzo_ml::zen7`]:
//!
//! $$W_{\text{Zen7}} = Q(W_{\text{base}}) + \Delta W_{\text{residual}} + \Delta W_{\text{memory}}$$
//!
//! - **Immutable shared foundation:** Multi-stream Hyper-Connections (`N = 4`), hybrid
//!   Gated DeltaNet (`3/4` layers) + Gated Full Attention with QK-Norm & partial NeoX RoPE
//!   (`1/4` layers), Sparse MoE + sigmoid-gated shared expert, and Per-Layer Embedding (PLE)
//!   n-gram residual injection.
//! - **Orthogonal compressed residuals ([`Zen7ResidualBundle`]):** Zero-materialization low-rank
//!   + sparse behavioral and capability deltas (`mount_residual_bundle` / `unmount_residual_bundle`)
//!   that preserve bit-exact `0.0` baseline outputs when unmounted.
//! - **Orthogonal programmable memory ([`SparseMemoryOverlay`]):** MVCC sparse 3-gram overrides
//!   mounted on the PLE block without modifying foundation weights.
//! - **Orthogonal adaptive recurrence ([`LoopRecurrenceMixer`]):** Re-entrant loop-in-middle
//!   execution over `[core_start..core_end]` with exact `passes = 1` single-pass parity.

use std::sync::Arc;

use hanzo_ml::zen::hyper;
use hanzo_ml::zen::memory::SparseMemoryOverlay;
use hanzo_ml::{Device, Module, Result, Tensor};
use hanzo_nn::{embedding, linear_no_bias, Embedding, Linear, VarBuilder};

pub use crate::models::zen::blocks::{
    AttentionKvCache, GatedDeltaNetBlock, GatedDeltaNetCache, GatedFullAttentionBlock,
    HyperConnectionBranch, HyperStreamMixer, LoopRecurrenceMixer, PartialRotaryEmbedding,
    PleConvCache, PleNgramMemoryBlock, ResidualTarget, SparseMoeWithSharedBlock,
    Zen7ResidualBundle,
};

/// Architectural configuration for [`Zen7Model`].
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_streams: usize,
    pub hc_rank: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub full_attention_interval: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub ple_layer_idx: usize,
    pub ple_num_rows: usize,
    pub ple_num_heads: usize,
    pub ple_head_width: usize,
    pub ple_conv_kernel: usize,
    pub ple_order: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
}

impl Config {
    /// Canonical Zen 7 35B-A3B hyperparameter preset.
    pub fn zen7_35b_a3b() -> Self {
        Self {
            vocab_size: 248_320,
            hidden_size: 2048,
            num_hidden_layers: 40,
            num_streams: 4,
            hc_rank: 64,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            rot_dim: 64,
            full_attention_interval: 4,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            norm_topk_prob: true,
            ple_layer_idx: 1,
            ple_num_rows: 80_000_960,
            ple_num_heads: 8,
            ple_head_width: 32,
            ple_conv_kernel: 4,
            ple_order: 2,
            max_position_embeddings: 262_144,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    /// Tiny synthetic configuration exercising every orthogonal Zen 7 axis (GDN + FullAttention +
    /// PLE + 4-stream Hyper-Connections + Sparse MoE + Shared Expert) for fast unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 4,
            num_streams: 4,
            hc_rank: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            rot_dim: 4,
            full_attention_interval: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_conv_kernel_dim: 3,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 8,
            shared_expert_intermediate_size: 8,
            norm_topk_prob: true,
            ple_layer_idx: 1,
            ple_num_rows: 64,
            ple_num_heads: 2,
            ple_head_width: 4,
            ple_conv_kernel: 3,
            ple_order: 2,
            max_position_embeddings: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    /// Returns `true` when decoder layer `layer_idx` uses full gated attention (`false` = GDN).
    pub fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        self.full_attention_interval > 0
            && (layer_idx + 1).is_multiple_of(self.full_attention_interval)
    }
}

/// Hybrid state cache for [`Zen7Model`] holding per-layer GDN/attention caches + PLE conv state.
#[derive(Clone, Debug)]
pub struct Zen7Cache {
    pub gdn: Vec<Option<GatedDeltaNetCache>>,
    pub attn: Vec<Option<AttentionKvCache>>,
    pub ple: PleConvCache,
}

impl Zen7Cache {
    pub fn new(cfg: &Config) -> Self {
        let mut gdn = Vec::with_capacity(cfg.num_hidden_layers);
        let mut attn = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention_layer(i) {
                gdn.push(None);
                attn.push(Some(AttentionKvCache::default()));
            } else {
                gdn.push(Some(GatedDeltaNetCache::default()));
                attn.push(None);
            }
        }
        Self {
            gdn,
            attn,
            ple: PleConvCache::default(),
        }
    }

    pub fn reset(&mut self) {
        for g in self.gdn.iter_mut().flatten() {
            g.reset();
        }
        for a in self.attn.iter_mut().flatten() {
            a.reset();
        }
        self.ple.reset();
    }
}

/// Per-request orthogonal forward controls for [`Zen7Model`].
#[derive(Clone, Debug)]
pub struct Zen7ForwardOptions<'a> {
    /// Number of loop-in-middle recurrence passes (`1` = exact single-pass stock forward).
    pub recurrence_passes: usize,
    /// Optional per-request residual override (takes precedence over mounted default bundle).
    pub residual_override: Option<&'a Zen7ResidualBundle>,
}

impl Default for Zen7ForwardOptions<'_> {
    fn default() -> Self {
        Self {
            recurrence_passes: 1,
            residual_override: None,
        }
    }
}

#[derive(Clone, Debug)]
enum TokenMixer {
    Linear(GatedDeltaNetBlock),
    Full(GatedFullAttentionBlock),
}

/// Single composable Zen 7 decoder layer.
#[derive(Clone, Debug)]
pub struct Zen7Layer {
    layer_idx: usize,
    attn_hc: HyperConnectionBranch,
    mixer: TokenMixer,
    mlp_hc: HyperConnectionBranch,
    moe: SparseMoeWithSharedBlock,
}

impl Zen7Layer {
    fn new(
        cfg: &Config,
        layer_idx: usize,
        rotary: Arc<PartialRotaryEmbedding>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let attn_hc = HyperConnectionBranch::new(
            cfg.num_streams,
            cfg.hidden_size,
            cfg.hc_rank,
            cfg.rms_norm_eps,
            vb.pp("attn_hyper_connection"),
        )?;
        let mixer = if cfg.is_full_attention_layer(layer_idx) {
            TokenMixer::Full(GatedFullAttentionBlock::new(
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                rotary,
                vb.pp("self_attn"),
            )?)
        } else {
            TokenMixer::Linear(GatedDeltaNetBlock::new(
                cfg.hidden_size,
                cfg.linear_num_key_heads,
                cfg.linear_num_value_heads,
                cfg.linear_key_head_dim,
                cfg.linear_value_head_dim,
                cfg.linear_conv_kernel_dim,
                cfg.rms_norm_eps,
                vb.pp("linear_attn"),
            )?)
        };
        let mlp_hc = HyperConnectionBranch::new(
            cfg.num_streams,
            cfg.hidden_size,
            cfg.hc_rank,
            cfg.rms_norm_eps,
            vb.pp("mlp_hyper_connection"),
        )?;
        let moe = SparseMoeWithSharedBlock::new(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.shared_expert_intermediate_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.norm_topk_prob,
            vb.pp("mlp"),
        )?;
        Ok(Self {
            layer_idx,
            attn_hc,
            mixer,
            mlp_hc,
            moe,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
        cache: &mut Zen7Cache,
        router_bias: Option<&Tensor>,
        residuals: Option<&Zen7ResidualBundle>,
    ) -> Result<Tensor> {
        let idx = self.layer_idx;
        let x = self.attn_hc.apply(x, |u| match &self.mixer {
            TokenMixer::Linear(gdn) => {
                let c = cache.gdn[idx]
                    .as_mut()
                    .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing GDN cache at {idx}")))?;
                gdn.forward(u, c, idx, residuals)
            }
            TokenMixer::Full(attn) => {
                let c = cache.attn[idx]
                    .as_mut()
                    .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing KV cache at {idx}")))?;
                attn.forward(u, cos_sin, c, idx, residuals)
            }
        })?;
        self.mlp_hc
            .apply(&x, |v| self.moe.forward(v, router_bias, idx, residuals))
    }
}

/// Full composable Zen 7 model.
#[derive(Clone, Debug)]
pub struct Zen7Model {
    cfg: Config,
    embed_tokens: Embedding,
    ple: PleNgramMemoryBlock,
    layers: Vec<Zen7Layer>,
    head_mixer: HyperStreamMixer,
    lm_head: Linear,
    rotary: Arc<PartialRotaryEmbedding>,
    residuals: Option<Zen7ResidualBundle>,
    loop_mixer: Option<LoopRecurrenceMixer>,
}

impl Zen7Model {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let dev = vb.device().clone();
        let rotary = Arc::new(PartialRotaryEmbedding::new(
            cfg.rot_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            &dev,
        )?);
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("model.embed_tokens"))?;
        let ple = PleNgramMemoryBlock::new(
            cfg.ple_num_rows,
            cfg.ple_num_heads,
            cfg.ple_head_width,
            cfg.num_streams,
            cfg.hidden_size,
            cfg.ple_conv_kernel,
            cfg.ple_order,
            cfg.rms_norm_eps,
            vb.pp("model.ple"),
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_layers = vb.pp("model.layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(Zen7Layer::new(
                cfg,
                i,
                Arc::clone(&rotary),
                vb_layers.pp(i),
            )?);
        }
        let head_mixer = HyperStreamMixer::new(
            cfg.num_streams,
            cfg.hidden_size,
            cfg.hc_rank,
            cfg.rms_norm_eps,
            vb.pp("model.head_mixer"),
        )?;
        let lm_head = linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?;
        Ok(Self {
            cfg: cfg.clone(),
            embed_tokens,
            ple,
            layers,
            head_mixer,
            lm_head,
            rotary,
            residuals: None,
            loop_mixer: None,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn new_cache(&self) -> Zen7Cache {
        Zen7Cache::new(&self.cfg)
    }

    /// Mount a zero-materialization behavioral or capability [`Zen7ResidualBundle`].
    pub fn mount_residual_bundle(&mut self, bundle: Zen7ResidualBundle) {
        self.residuals = Some(bundle);
    }

    /// Unmount the active residual bundle, restoring bit-exact foundation behavior (`0.0` diff).
    pub fn unmount_residual_bundle(&mut self) {
        self.residuals = None;
    }

    /// Mount a live MVCC [`SparseMemoryOverlay`] onto the PLE block.
    pub fn mount_memory_overlay(&mut self, overlay: Arc<SparseMemoryOverlay>) {
        self.ple.mount_overlay(overlay);
    }

    /// Unmount the PLE memory overlay, restoring bit-exact immutable 2-gram tables.
    pub fn unmount_memory_overlay(&mut self) {
        self.ple.unmount_overlay();
    }

    /// Attach a loop-in-middle [`LoopRecurrenceMixer`] over `[core_start..core_end]`.
    pub fn attach_loop_mixer(&mut self, mixer: LoopRecurrenceMixer) {
        self.loop_mixer = Some(mixer);
    }

    /// Standard single-pass forward returning logits `[batch, seq_len, vocab_size]`.
    pub fn forward(
        &self,
        input_ids: &Tensor,
        seqlen_offsets: &[usize],
        cache: &mut Zen7Cache,
    ) -> Result<Tensor> {
        self.forward_with_options(
            input_ids,
            seqlen_offsets,
            cache,
            &Zen7ForwardOptions::default(),
        )
    }

    /// Full orthogonal forward with per-request recurrence depth and residual bundle selection.
    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        seqlen_offsets: &[usize],
        cache: &mut Zen7Cache,
        opts: &Zen7ForwardOptions<'_>,
    ) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        if seqlen_offsets.len() != b {
            hanzo_ml::bail!(
                "Zen7Model: {} seqlen_offsets for batch size {b}",
                seqlen_offsets.len()
            );
        }
        let active_residuals = opts.residual_override.or(self.residuals.as_ref());
        let e = self.embed_tokens.forward(input_ids)?;
        let ple_e = self.ple.embed(input_ids)?;
        let cos_sin = self.rotary.cos_sin_for_offsets(seqlen_offsets, s)?;
        let mut x = hyper::expand_streams(&e, self.cfg.num_streams)?;

        let passes = opts.recurrence_passes.max(1);
        let active_loop = self.loop_mixer.as_ref().filter(|_| passes > 1);

        let mut i = 0usize;
        while i < self.layers.len() {
            if i == self.cfg.ple_layer_idx {
                let delta = self.ple.forward(&x, &ple_e, &mut cache.ple)?;
                x = (x + delta)?;
            }
            if let Some(lm) = active_loop {
                if i == lm.core_start {
                    let eff_passes = passes.min(lm.max_passes);
                    let anchor = x.clone();
                    let mut h = anchor.clone();
                    for p in 0..eff_passes {
                        let mut cur = lm.mix_pass(p, &anchor, &h)?;
                        let bias = lm.router_bias_for_pass(p)?;
                        for l in lm.core_start..lm.core_end {
                            cur = self.layers[l].forward(
                                &cur,
                                &cos_sin,
                                cache,
                                bias.as_ref(),
                                active_residuals,
                            )?;
                        }
                        h = cur;
                    }
                    x = h;
                    i = lm.core_end;
                    continue;
                }
            }
            x = self.layers[i].forward(&x, &cos_sin, cache, None, active_residuals)?;
            i += 1;
        }

        let h = self.head_mixer.forward(&x)?;
        self.lm_head.forward(&h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::zen::residual::LowRankSparseResidual;
    use hanzo_ml::{DType, Var};
    use hanzo_nn::VarMap;

    fn build_tiny_zen7(dev: &Device) -> Result<(Zen7Model, VarMap)> {
        let cfg = Config::tiny_for_test();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, dev);
        let model = Zen7Model::new(&cfg, vb)?;
        // Deterministically initialize all parameters to non-trivial bounded values.
        let mut data = vm.data().lock().unwrap();
        let mut keys: Vec<String> = data.keys().cloned().collect();
        keys.sort();
        for (ki, key) in keys.into_iter().enumerate() {
            let var = data.get_mut(&key).unwrap();
            let n = var.elem_count();
            let shape = var.shape().clone();
            let vals: Vec<f32> = (0..n)
                .map(|i| {
                    let h = ((i * 17 + ki * 31 + 7) % 97) as f32 / 97.0 - 0.5;
                    if key.contains("norm") {
                        1.0 + h * 0.2
                    } else if key.ends_with("A_log") {
                        -0.5 + h * 0.3
                    } else {
                        h * 0.25
                    }
                })
                .collect();
            let t = Tensor::from_vec(vals, shape, dev)?;
            var.set(&t)?;
        }
        drop(data);
        Ok((model, vm))
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()
    }

    #[test]
    fn zen7_batch_parity_pure_base_batch1_vs_batch2_and_batch4() -> Result<()> {
        let dev = Device::Cpu;
        let (model, _vm) = build_tiny_zen7(&dev)?;
        let p0 = [3u32, 7, 2, 12, 5, 9];
        let p1 = [6u32, 1, 14, 5, 11, 2];
        let p2 = [4u32, 10, 3, 8, 1, 15];
        let p3 = [9u32, 2, 13, 4, 6, 7];

        let mut single_outs = Vec::new();
        for p in [&p0, &p1, &p2, &p3] {
            let mut c = model.new_cache();
            let ids = Tensor::from_vec(p.to_vec(), (1, p.len()), &dev)?;
            single_outs.push(model.forward(&ids, &[0], &mut c)?);
        }

        // Batch = 2
        let mut flat2 = Vec::new();
        flat2.extend_from_slice(&p0);
        flat2.extend_from_slice(&p1);
        let ids2 = Tensor::from_vec(flat2, (2, p0.len()), &dev)?;
        let mut c2 = model.new_cache();
        let out2 = model.forward(&ids2, &[0, 0], &mut c2)?;
        for b in 0..2 {
            let d = max_abs_diff(&out2.narrow(0, b, 1)?, &single_outs[b])?;
            assert!(d < 1e-5, "batch=2 row {b} diverged from batch=1: {d}");
        }

        // Batch = 4
        let mut flat4 = Vec::new();
        for p in [&p0, &p1, &p2, &p3] {
            flat4.extend_from_slice(p);
        }
        let ids4 = Tensor::from_vec(flat4, (4, p0.len()), &dev)?;
        let mut c4 = model.new_cache();
        let out4 = model.forward(&ids4, &[0, 0, 0, 0], &mut c4)?;
        for b in 0..4 {
            let d = max_abs_diff(&out4.narrow(0, b, 1)?, &single_outs[b])?;
            assert!(d < 1e-5, "batch=4 row {b} diverged from batch=1: {d}");
        }
        Ok(())
    }

    #[test]
    fn zen7_compressed_residual_mount_unmount_and_autograd() -> Result<()> {
        let dev = Device::Cpu;
        let (mut model, _vm) = build_tiny_zen7(&dev)?;
        let cfg = model.config().clone();
        let ids = Tensor::from_vec(vec![2u32, 8, 4, 11], (1, 4), &dev)?;

        let mut c = model.new_cache();
        let base_logits = model.forward(&ids, &[0], &mut c)?;

        // Trainable low-rank residual on layer 2 linear_attn.out_proj + sparse outlier.
        let u_var = Var::from_tensor(&Tensor::full(0.15f32, (cfg.hidden_size, 2), &dev)?)?;
        let v_var = Var::from_tensor(&Tensor::full(
            0.12f32,
            (2, cfg.linear_num_value_heads * cfg.linear_value_head_dim),
            &dev,
        )?)?;
        let res = LowRankSparseResidual::low_rank(
            u_var.as_tensor().clone(),
            v_var.as_tensor().clone(),
            1.0,
        )?
        .with_sparse(vec![0, 3], vec![1, 2], vec![0.2, -0.15])?;
        let mut bundle = Zen7ResidualBundle::new();
        bundle.insert(2, ResidualTarget::LinearAttnOut, res);
        model.mount_residual_bundle(bundle);

        let mut c_delta = model.new_cache();
        let delta_logits = model.forward(&ids, &[0], &mut c_delta)?;
        assert!(
            max_abs_diff(&delta_logits, &base_logits)? > 1e-4,
            "mounted residual must alter Zen7 logits"
        );

        // Verify autograd flows cleanly into the residual factors without mutating base weights.
        let loss = delta_logits.sqr()?.mean_all()?;
        let grads = loss.backward()?;
        let gu = grads.get(u_var.as_tensor()).expect("grad for U");
        let gv = grads.get(v_var.as_tensor()).expect("grad for V");
        assert!(gu.abs()?.max_all()?.to_scalar::<f32>()? > 1e-6);
        assert!(gv.abs()?.max_all()?.to_scalar::<f32>()? > 1e-6);

        // Unmount must restore bit-exact 0.0 difference.
        model.unmount_residual_bundle();
        let mut c_after = model.new_cache();
        let after_logits = model.forward(&ids, &[0], &mut c_after)?;
        assert_eq!(max_abs_diff(&after_logits, &base_logits)?, 0.0);
        Ok(())
    }

    #[test]
    fn zen7_loop_recurrence_exact_single_pass_parity() -> Result<()> {
        let dev = Device::Cpu;
        let (mut model, _vm) = build_tiny_zen7(&dev)?;
        let ids = Tensor::from_vec(vec![1u32, 5, 9, 3], (1, 4), &dev)?;

        let mut c0 = model.new_cache();
        let stock = model.forward(&ids, &[0], &mut c0)?;

        let mixer =
            LoopRecurrenceMixer::new(1, 3, 3, Tensor::from_vec(vec![0.0f32, 0.5], 2, &dev)?, None)?;
        model.attach_loop_mixer(mixer);

        // passes=1 must match stock bit-for-bit.
        let mut c1 = model.new_cache();
        let p1 = model.forward_with_options(
            &ids,
            &[0],
            &mut c1,
            &Zen7ForwardOptions {
                recurrence_passes: 1,
                residual_override: None,
            },
        )?;
        assert_eq!(max_abs_diff(&p1, &stock)?, 0.0);

        // passes=2 runs the looped span twice and produces distinct refined logits.
        let mut c2 = model.new_cache();
        let p2 = model.forward_with_options(
            &ids,
            &[0],
            &mut c2,
            &Zen7ForwardOptions {
                recurrence_passes: 2,
                residual_override: None,
            },
        )?;
        assert!(max_abs_diff(&p2, &stock)? > 1e-4);
        Ok(())
    }

    #[test]
    fn zen7_ple_memory_overlay_mount_unmount_and_all_generations_registered() -> Result<()> {
        use crate::models::zen::{self, ZenGeneration};

        assert_eq!(zen::zen1::GENERATION, ZenGeneration::Zen1);
        assert_eq!(zen::zen2::GENERATION, ZenGeneration::Zen2);
        assert_eq!(zen::zen3::GENERATION, ZenGeneration::Zen3);
        assert_eq!(zen::zen4::GENERATION, ZenGeneration::Zen4);
        assert_eq!(zen::zen5::GENERATION, ZenGeneration::Zen5);
        assert_eq!(zen::zen6::GENERATION, ZenGeneration::Zen6);
        assert_eq!(zen::zen7::GENERATION, ZenGeneration::Zen7);

        let dev = Device::Cpu;
        let (mut model, _vm) = build_tiny_zen7(&dev)?;
        let cfg = model.config().clone();
        let ids = Tensor::from_vec(vec![3u32, 7, 2, 12], (1, 4), &dev)?;

        let mut c0 = model.new_cache();
        let base_logits = model.forward(&ids, &[0], &mut c0)?;

        // Mount an MVCC SparseMemoryOverlay overriding all 64 table rows with +0.5.
        let mut ov =
            SparseMemoryOverlay::new(cfg.ple_head_width, cfg.ple_num_rows, DType::F32, &dev)?;
        let val = Tensor::full(0.5f32, cfg.ple_head_width, &dev)?;
        for r in 0..cfg.ple_num_rows as u32 {
            ov.write_row(r, &val)?;
        }
        model.mount_memory_overlay(Arc::new(ov));

        let mut c_ov = model.new_cache();
        let ov_logits = model.forward(&ids, &[0], &mut c_ov)?;
        assert!(
            max_abs_diff(&ov_logits, &base_logits)? > 1e-4,
            "mounted PLE overlay must alter Zen7 logits"
        );

        model.unmount_memory_overlay();
        let mut c_un = model.new_cache();
        let un_logits = model.forward(&ids, &[0], &mut c_un)?;
        assert_eq!(max_abs_diff(&un_logits, &base_logits)?, 0.0);
        Ok(())
    }
}
