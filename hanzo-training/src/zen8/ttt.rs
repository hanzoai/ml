//! Nonlinear Titans / TTT-MLP fast-weight block and persistent fixed-size state.
//!
//! Port of `Zen8TitansTTTBlock` and `Zen8FastWeightState` from `lab/zen8/zen8_ttt_upcycle.py`.
//! Uses analytic closed-form inner gradients (no nested autograd), momentum + forgetting +
//! Titans surprise gating, and a zero-initialized `gamma_ttt` residual gate so step 0 is
//! bit-for-bit identical to the frozen backbone.

use super::assert_zero_lora_names;
use super::expert_stream::{read_exact_at, read_safetensors_header, write_safetensors_file};
use hanzo_ml::{DType, Device, Result, Tensor, Var};
use hanzo_nn::ops::{sigmoid, silu};
use hanzo_nn::{Init, LayerNorm, Linear, Module, VarBuilder, VarMap};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

pub const FAST_WEIGHT_SCHEMA: &str = "zen8.fast_weight_state/v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TttConfig {
    pub num_heads: usize,
    pub mem_head_dim: usize,
    pub mem_ff_dim: usize,
    pub chunk_size: usize,
    pub max_inner_lr: f64,
    pub max_grad_norm: f64,
}

impl Default for TttConfig {
    fn default() -> Self {
        Self {
            num_heads: 8,
            mem_head_dim: 128,
            mem_ff_dim: 256,
            chunk_size: 32,
            max_inner_lr: 1.0,
            max_grad_norm: 2.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TttTelemetry {
    pub mean_inner_loss: f64,
    pub mean_surprise: f64,
    pub abs_gamma: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastWeightReceipt {
    pub schema: String,
    pub path: String,
    pub size_bytes: u64,
    pub num_layers: usize,
    pub tokens_ingested: usize,
}

/// Persistent fast-weight MLP + Titans momentum buffers for one TTT layer.
#[derive(Debug, Clone)]
pub struct LayerFastWeightState {
    pub w1: Tensor,
    pub b1: Tensor,
    pub w2: Tensor,
    pub b2: Tensor,
    pub m1: Tensor,
    pub mb1: Tensor,
    pub m2: Tensor,
    pub mb2: Tensor,
    pub tokens_ingested: usize,
    pub mean_surprise: f64,
}

impl LayerFastWeightState {
    pub fn detach(&self) -> Self {
        Self {
            w1: self.w1.detach(),
            b1: self.b1.detach(),
            w2: self.w2.detach(),
            b2: self.b2.detach(),
            m1: self.m1.detach(),
            mb1: self.mb1.detach(),
            m2: self.m2.detach(),
            mb2: self.mb2.detach(),
            tokens_ingested: self.tokens_ingested,
            mean_surprise: self.mean_surprise,
        }
    }

    pub fn nbytes(&self) -> usize {
        [
            &self.w1, &self.b1, &self.w2, &self.b2, &self.m1, &self.mb1, &self.m2, &self.mb2,
        ]
        .iter()
        .map(|t| t.elem_count() * t.dtype().size_in_bytes())
        .sum()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LayerMeta {
    tokens_ingested: usize,
    mean_surprise: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FastWeightMeta {
    schema: String,
    layers: BTreeMap<String, LayerMeta>,
}

/// Fixed-size cross-session fast-weight state across all Zen 8 TTT layers.
#[derive(Debug, Clone)]
pub struct Zen8FastWeightState {
    pub schema: String,
    pub layers: BTreeMap<usize, LayerFastWeightState>,
}

impl Zen8FastWeightState {
    pub fn new(layers: BTreeMap<usize, LayerFastWeightState>) -> Self {
        Self {
            schema: FAST_WEIGHT_SCHEMA.to_string(),
            layers,
        }
    }

    pub fn detach(&self) -> Self {
        Self {
            schema: self.schema.clone(),
            layers: self.layers.iter().map(|(&k, v)| (k, v.detach())).collect(),
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.layers.values().map(LayerFastWeightState::nbytes).sum()
    }

    pub fn total_tokens_ingested(&self) -> usize {
        self.layers
            .values()
            .map(|st| st.tokens_ingested)
            .max()
            .unwrap_or(0)
    }

    /// Serialize fast-weight state to safetensors with `zen8_meta` header (zero mmap).
    pub fn save(&self, path: &Path) -> Result<FastWeightReceipt> {
        let mut tensors = BTreeMap::new();
        let mut meta_layers = BTreeMap::new();
        for (&li, st) in &self.layers {
            let prefix = format!("layer_{li}");
            tensors.insert(format!("{prefix}.w1"), st.w1.to_dtype(DType::F32)?);
            tensors.insert(format!("{prefix}.b1"), st.b1.to_dtype(DType::F32)?);
            tensors.insert(format!("{prefix}.w2"), st.w2.to_dtype(DType::F32)?);
            tensors.insert(format!("{prefix}.b2"), st.b2.to_dtype(DType::F32)?);
            tensors.insert(format!("{prefix}.m1"), st.m1.to_dtype(DType::F32)?);
            tensors.insert(format!("{prefix}.mb1"), st.mb1.to_dtype(DType::F32)?);
            tensors.insert(format!("{prefix}.m2"), st.m2.to_dtype(DType::F32)?);
            tensors.insert(format!("{prefix}.mb2"), st.mb2.to_dtype(DType::F32)?);
            meta_layers.insert(
                li.to_string(),
                LayerMeta {
                    tokens_ingested: st.tokens_ingested,
                    mean_surprise: st.mean_surprise,
                },
            );
        }
        let meta = FastWeightMeta {
            schema: self.schema.clone(),
            layers: meta_layers,
        };
        let mut header_meta = BTreeMap::new();
        header_meta.insert(
            "zen8_meta".to_string(),
            serde_json::to_string(&meta).map_err(hanzo_ml::Error::wrap)?,
        );
        let size_bytes = write_safetensors_file(path, &tensors, Some(&header_meta))?;
        Ok(FastWeightReceipt {
            schema: self.schema.clone(),
            path: path.display().to_string(),
            size_bytes,
            num_layers: self.layers.len(),
            tokens_ingested: self.total_tokens_ingested(),
        })
    }

    /// Load fast-weight state via zero-mmap `read_exact_at`.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let file = File::open(path)?;
        let header = read_safetensors_header(&file)?;
        let meta: FastWeightMeta = match header.metadata.get("zen8_meta") {
            Some(raw) => serde_json::from_str(raw).map_err(hanzo_ml::Error::wrap)?,
            None => FastWeightMeta {
                schema: FAST_WEIGHT_SCHEMA.to_string(),
                layers: BTreeMap::new(),
            },
        };
        if meta.schema != FAST_WEIGHT_SCHEMA {
            hanzo_ml::bail!(
                "unexpected fast-weight state schema {:?} (expected {FAST_WEIGHT_SCHEMA:?})",
                meta.schema
            );
        }

        let mut layer_ids = std::collections::BTreeSet::new();
        for key in header.tensors.keys() {
            let Some(prefix) = key.split('.').next() else {
                continue;
            };
            let Some(id_str) = prefix.strip_prefix("layer_") else {
                hanzo_ml::bail!("unexpected tensor key {key:?} in fast-weight state");
            };
            let li: usize = id_str.parse().map_err(|_| {
                hanzo_ml::Error::Msg(format!("invalid layer index in tensor key {key:?}"))
            })?;
            layer_ids.insert(li);
        }

        let load_tensor = |key: &str| -> Result<Tensor> {
            let info = header.tensors.get(key).ok_or_else(|| {
                hanzo_ml::Error::Msg(format!("missing tensor {key:?} in fast-weight state"))
            })?;
            let nbytes = (info.data_end - info.data_start) as usize;
            let mut buf = vec![0u8; nbytes];
            read_exact_at(&file, &mut buf, header.base_offset + info.data_start)?;
            Tensor::from_raw_buffer(&buf, info.dtype.to_hanzo_dtype(), &info.shape, device)
        };

        let mut layers = BTreeMap::new();
        for li in layer_ids {
            let p = format!("layer_{li}");
            let lm = meta.layers.get(&li.to_string());
            layers.insert(
                li,
                LayerFastWeightState {
                    w1: load_tensor(&format!("{p}.w1"))?,
                    b1: load_tensor(&format!("{p}.b1"))?,
                    w2: load_tensor(&format!("{p}.w2"))?,
                    b2: load_tensor(&format!("{p}.b2"))?,
                    m1: load_tensor(&format!("{p}.m1"))?,
                    mb1: load_tensor(&format!("{p}.mb1"))?,
                    m2: load_tensor(&format!("{p}.m2"))?,
                    mb2: load_tensor(&format!("{p}.mb2"))?,
                    tokens_ingested: lm.map(|m| m.tokens_ingested).unwrap_or(0),
                    mean_surprise: lm.map(|m| m.mean_surprise).unwrap_or(0.0),
                },
            );
        }
        Ok(Self {
            schema: meta.schema,
            layers,
        })
    }
}

/// Exact derivative `d/dz [z * sigmoid(z)] = sigmoid(z) * (1 + z * (1 - sigmoid(z)))`.
fn silu_grad(z: &Tensor) -> Result<Tensor> {
    let sig = sigmoid(z)?;
    let one_minus_sig = sig.affine(-1.0, 1.0)?;
    let term = z.mul(&one_minus_sig)?.affine(1.0, 1.0)?;
    sig.mul(&term)
}

/// Numerically stable differentiable `softplus(x) = log(1 + exp(x))`.
fn softplus(x: &Tensor) -> Result<Tensor> {
    let pos = x.relu()?;
    let neg_abs = x.abs()?.neg()?;
    let tail = neg_abs.exp()?.affine(1.0, 1.0)?.log()?;
    pos.add(&tail)
}

/// L2-normalize along the last dimension with `eps` stabilization.
fn l2_normalize_last(x: &Tensor, eps: f64) -> Result<Tensor> {
    let norm = x.sqr()?.sum_keepdim(x.rank() - 1)?.affine(1.0, eps)?.sqrt()?;
    x.broadcast_div(&norm)
}

/// Deterministic orthogonal matrix `(rows, cols)` via modified Gram-Schmidt (row/col orthonormal).
fn deterministic_orthogonal(rows: usize, cols: usize, seed: u64, device: &Device) -> Result<Tensor> {
    let k = rows.min(cols);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    };
    let n_vecs = k;
    let dim = rows.max(cols);
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(n_vecs);
    for i in 0..n_vecs {
        let mut v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
        for prev in &basis {
            let dot: f32 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
            for (a, b) in v.iter_mut().zip(prev.iter()) {
                *a -= dot * *b;
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f32>().sqrt();
        if norm < 1e-6 {
            v = vec![0.0; dim];
            v[i % dim] = 1.0;
        } else {
            for a in &mut v {
                *a /= norm;
            }
        }
        basis.push(v);
    }

    let mut data = vec![0.0f32; rows * cols];
    if rows <= cols {
        for (r, vec) in basis.iter().enumerate() {
            data[r * cols..(r + 1) * cols].copy_from_slice(vec);
        }
    } else {
        for (c, vec) in basis.iter().enumerate() {
            for r in 0..rows {
                data[r * cols + c] = vec[r];
            }
        }
    }
    Tensor::from_vec(data, (rows, cols), device)
}

/// Deterministic pseudo-normal tensor `[len]` scaled by `std` (Box-Muller, zero extra deps).
fn deterministic_normal(shape: &[usize], std: f32, seed: u64, device: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut state = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 11) as f64) + 1.0) / (((1u64 << 53) as f64) + 2.0)
    };
    let mut data = Vec::with_capacity(n);
    while data.len() < n {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        data.push((r * theta.cos()) as f32 * std);
        if data.len() < n {
            data.push((r * theta.sin()) as f32 * std);
        }
    }
    Tensor::from_vec(data, shape, device)
}

/// Parallel nonlinear Titans / TTT-MLP fast-weight block.
pub struct TitansTttBlock {
    pub hidden_size: usize,
    pub cfg: TttConfig,
    varmap: VarMap,
    in_norm: LayerNorm,
    out_norm: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    controller: Linear,
    w1_0: Tensor,
    b1_0: Tensor,
    w2_0: Tensor,
    b2_0: Tensor,
    gamma_ttt: Tensor,
}

impl TitansTttBlock {
    pub fn new(hidden_size: usize, cfg: TttConfig, device: &Device) -> Result<Self> {
        if cfg.num_heads == 0 || cfg.mem_head_dim == 0 || cfg.mem_ff_dim == 0 || cfg.chunk_size == 0
        {
            hanzo_ml::bail!("TttConfig dimensions and chunk_size must all be > 0");
        }
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let inner_dim = cfg.num_heads * cfg.mem_head_dim;

        let mk_ln = |name: &str| -> Result<LayerNorm> {
            let sub = vb.pp(name);
            let w = sub.get_with_hints(hidden_size, "weight", Init::Const(1.0))?;
            let b = sub.get_with_hints(hidden_size, "bias", Init::Const(0.0))?;
            Ok(LayerNorm::new(w, b, 1e-5))
        };
        let in_norm = mk_ln("in_norm")?;
        let out_norm = mk_ln("out_norm")?;

        let k_init = deterministic_orthogonal(inner_dim, hidden_size, 101, device)?;
        let v_init = deterministic_orthogonal(inner_dim, hidden_size, 202, device)?;
        let o_init = v_init.t()?.contiguous()?;

        let q_w = vb.get_with_hints((inner_dim, hidden_size), "q_proj.weight", Init::Const(0.0))?;
        let k_w = vb.get_with_hints((inner_dim, hidden_size), "k_proj.weight", Init::Const(0.0))?;
        let v_w = vb.get_with_hints((inner_dim, hidden_size), "v_proj.weight", Init::Const(0.0))?;
        let o_w = vb.get_with_hints((hidden_size, inner_dim), "o_proj.weight", Init::Const(0.0))?;

        let ctrl_w = vb.get_with_hints(
            (4 * cfg.num_heads, hidden_size),
            "controller.weight",
            Init::Const(0.0),
        )?;
        let mut ctrl_b_vals = vec![0.0f32; 4 * cfg.num_heads];
        for h in 0..cfg.num_heads {
            ctrl_b_vals[h] = -0.6;
            ctrl_b_vals[cfg.num_heads + h] = 0.6;
            ctrl_b_vals[2 * cfg.num_heads + h] = -3.9;
            ctrl_b_vals[3 * cfg.num_heads + h] = -2.0;
        }
        let ctrl_b = vb.get_with_hints(4 * cfg.num_heads, "controller.bias", Init::Const(0.0))?;

        let s1 = 1.0 / (cfg.mem_head_dim as f32).sqrt();
        let s2 = 0.5 / (cfg.mem_ff_dim as f32).sqrt();
        let w1_shape = [1, cfg.num_heads, cfg.mem_head_dim, cfg.mem_ff_dim];
        let b1_shape = [1, cfg.num_heads, 1, cfg.mem_ff_dim];
        let w2_shape = [1, cfg.num_heads, cfg.mem_ff_dim, cfg.mem_head_dim];
        let b2_shape = [1, cfg.num_heads, 1, cfg.mem_head_dim];

        let w1_0 = vb.get_with_hints(&w1_shape, "w1_0", Init::Const(0.0))?;
        let b1_0 = vb.get_with_hints(&b1_shape, "b1_0", Init::Const(0.0))?;
        let w2_0 = vb.get_with_hints(&w2_shape, "w2_0", Init::Const(0.0))?;
        let b2_0 = vb.get_with_hints(&b2_shape, "b2_0", Init::Const(0.0))?;
        // Zero-init residual mixer guarantees exact bit-for-bit step-0 identity (`tanh(0) == 0`).
        let gamma_ttt = vb.get_with_hints(1, "gamma_ttt", Init::Const(0.0))?;

        {
            let data = varmap.data().lock().expect("varmap lock");
            data["q_proj.weight"].set(&k_init)?;
            data["k_proj.weight"].set(&k_init)?;
            data["v_proj.weight"].set(&v_init)?;
            data["o_proj.weight"].set(&o_init)?;
            data["controller.bias"].set(&Tensor::from_vec(ctrl_b_vals, 4 * cfg.num_heads, device)?)?;
            data["w1_0"].set(&deterministic_normal(&w1_shape, s1, 303, device)?)?;
            data["w2_0"].set(&deterministic_normal(&w2_shape, s2, 404, device)?)?;
            let names: Vec<&str> = data.keys().map(String::as_str).collect();
            assert_zero_lora_names(names)?;
        }

        Ok(Self {
            hidden_size,
            cfg,
            varmap,
            in_norm,
            out_norm,
            q_proj: Linear::new(q_w, None),
            k_proj: Linear::new(k_w, None),
            v_proj: Linear::new(v_w, None),
            o_proj: Linear::new(o_w, None),
            controller: Linear::new(ctrl_w, Some(ctrl_b)),
            w1_0,
            b1_0,
            w2_0,
            b2_0,
            gamma_ttt,
        })
    }

    pub fn trainable_vars(&self) -> Vec<Var> {
        self.varmap.all_vars()
    }

    pub fn named_var(&self, name: &str) -> Option<Var> {
        self.varmap
            .data()
            .lock()
            .expect("varmap lock")
            .get(name)
            .cloned()
    }

    pub fn gamma_value(&self) -> Result<f32> {
        Ok(self.gamma_ttt.detach().to_vec1::<f32>()?[0])
    }

    pub fn set_gamma(&self, value: f32) -> Result<()> {
        let var = self
            .named_var("gamma_ttt")
            .ok_or_else(|| hanzo_ml::Error::Msg("missing gamma_ttt var".to_string()))?;
        var.set(&Tensor::from_vec(vec![value], 1, self.gamma_ttt.device())?)
    }

    /// Create initial fast-weight state expanded from meta-learned `W_0` (preserving grad link).
    pub fn init_fast_state(&self, batch_size: usize) -> Result<LayerFastWeightState> {
        let h = self.cfg.num_heads;
        let d = self.cfg.mem_head_dim;
        let f = self.cfg.mem_ff_dim;
        let w1 = self.w1_0.expand((batch_size, h, d, f))?.contiguous()?;
        let b1 = self.b1_0.expand((batch_size, h, 1, f))?.contiguous()?;
        let w2 = self.w2_0.expand((batch_size, h, f, d))?.contiguous()?;
        let b2 = self.b2_0.expand((batch_size, h, 1, d))?.contiguous()?;
        let dev = w1.device();
        Ok(LayerFastWeightState {
            m1: Tensor::zeros((batch_size, h, d, f), DType::F32, dev)?,
            mb1: Tensor::zeros((batch_size, h, 1, f), DType::F32, dev)?,
            m2: Tensor::zeros((batch_size, h, f, d), DType::F32, dev)?,
            mb2: Tensor::zeros((batch_size, h, 1, d), DType::F32, dev)?,
            w1,
            b1,
            w2,
            b2,
            tokens_ingested: 0,
            mean_surprise: 0.0,
        })
    }

    /// Residual 2-layer MLP fast-weight forward: `f(x; W) = x + SiLU(x @ W1 + b1) @ W2 + b2`.
    fn mlp_read(
        x: &Tensor,
        w1: &Tensor,
        b1: &Tensor,
        w2: &Tensor,
        b2: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let z = x.matmul(w1)?.broadcast_add(b1)?;
        let h = silu(&z)?;
        let out = x.add(&h.matmul(w2)?.broadcast_add(b2)?)?;
        Ok((out, z, h))
    }

    /// Run chunked causal Titans/TTT-MLP forward pass with analytic inner gradient updates.
    pub fn forward(
        &self,
        u: &Tensor,
        fast_state: Option<&LayerFastWeightState>,
        update_fast_weights: bool,
    ) -> Result<(Tensor, LayerFastWeightState, TttTelemetry)> {
        let orig_dtype = u.dtype();
        let (bsz, seqlen, hidden) = u.dims3()?;
        if hidden != self.hidden_size {
            hanzo_ml::bail!(
                "TitansTttBlock expected hidden_size={}, got {hidden}",
                self.hidden_size
            );
        }
        let h = self.cfg.num_heads;
        let d = self.cfg.mem_head_dim;

        let u_fp32 = self.in_norm.forward(&u.to_dtype(DType::F32)?)?;
        let to_heads = |x: Tensor| -> Result<Tensor> {
            x.reshape((bsz, seqlen, h, d))?.transpose(1, 2)?.contiguous()
        };
        let q = l2_normalize_last(&to_heads(self.q_proj.forward(&u_fp32)?)?, 1e-6)?;
        let k = l2_normalize_last(&to_heads(self.k_proj.forward(&u_fp32)?)?, 1e-6)?;
        let v = to_heads(self.v_proj.forward(&u_fp32)?)?;

        let ctrl = self.controller.forward(&u_fp32)?; // [B, S, 4*H]
        let theta_all = sigmoid(&ctrl.narrow(2, 0, h)?)?
            .transpose(1, 2)?
            .affine(self.cfg.max_inner_lr, 0.0)?
            .contiguous()?;
        let eta_all = sigmoid(&ctrl.narrow(2, h, h)?)?.transpose(1, 2)?.contiguous()?;
        let alpha_all = sigmoid(&ctrl.narrow(2, 2 * h, h)?)?
            .transpose(1, 2)?
            .affine(0.25, 0.0)?
            .contiguous()?;
        let tau_all = softplus(&ctrl.narrow(2, 3 * h, h)?)?
            .transpose(1, 2)?
            .contiguous()?;

        let owned_init;
        let st = match fast_state {
            Some(s) => s,
            None => {
                owned_init = self.init_fast_state(bsz)?;
                &owned_init
            }
        };
        let mut w1 = st.w1.to_dtype(DType::F32)?;
        let mut b1 = st.b1.to_dtype(DType::F32)?;
        let mut w2 = st.w2.to_dtype(DType::F32)?;
        let mut b2 = st.b2.to_dtype(DType::F32)?;
        let mut m1 = st.m1.to_dtype(DType::F32)?;
        let mut mb1 = st.mb1.to_dtype(DType::F32)?;
        let mut m2 = st.m2.to_dtype(DType::F32)?;
        let mut mb2 = st.mb2.to_dtype(DType::F32)?;

        let mut out_chunks = Vec::with_capacity(seqlen.div_ceil(self.cfg.chunk_size));
        let mut inner_losses = Vec::new();
        let mut surprises = Vec::new();
        let max_gn = self.cfg.max_grad_norm;

        for start in (0..seqlen).step_by(self.cfg.chunk_size) {
            let c_len = (seqlen - start).min(self.cfg.chunk_size);
            let q_c = q.narrow(2, start, c_len)?;
            let k_c = k.narrow(2, start, c_len)?;
            let v_c = v.narrow(2, start, c_len)?;

            // Strictly causal readout using W_{c-1} before observing chunk targets.
            let (y_c, _, _) = Self::mlp_read(&q_c, &w1, &b1, &w2, &b2)?;
            out_chunks.push(y_c);

            if update_fast_weights && c_len >= 2 {
                let n_pairs = c_len - 1;
                let k_in = k_c.narrow(2, 0, n_pairs)?;
                let v_tgt = v_c.narrow(2, 1, n_pairs)?;
                let (v_hat, z_c, h_c) = Self::mlp_read(&k_in, &w1, &b1, &w2, &b2)?;
                let diff = v_hat.sub(&v_tgt)?;
                let inner_loss = diff.sqr()?.mean_all()?.affine(0.5, 0.0)?;
                inner_losses.push(inner_loss.detach().to_scalar::<f32>()? as f64);

                // Analytic closed-form inner gradient w.r.t. (W1, b1, W2, b2).
                let d_vhat = diff.affine(1.0 / n_pairs as f64, 0.0)?;
                let g_w2 = h_c.transpose(2, 3)?.contiguous()?.matmul(&d_vhat)?;
                let g_b2 = d_vhat.sum_keepdim(2)?;
                let d_h = d_vhat.matmul(&w2.transpose(2, 3)?.contiguous()?)?;
                let d_z = d_h.mul(&silu_grad(&z_c)?)?;
                let g_w1 = k_in.transpose(2, 3)?.contiguous()?.matmul(&d_z)?;
                let g_b1 = d_z.sum_keepdim(2)?;

                // Per-(batch, head) gradient norm & smooth clipping.
                let sum_sq = g_w1
                    .sqr()?
                    .sum_keepdim((2, 3))?
                    .add(&g_w2.sqr()?.sum_keepdim((2, 3))?)?
                    .add(&g_b1.sqr()?.sum_keepdim((2, 3))?)?
                    .add(&g_b2.sqr()?.sum_keepdim((2, 3))?)?;
                let gnorm = sum_sq.affine(1.0, 1e-8)?.sqrt()?; // [B, H, 1, 1]
                let denom = gnorm.clamp(max_gn as f32, f32::INFINITY)?;
                let clip_scale = denom.recip()?.affine(max_gn, 0.0)?;

                let mean_ctrl = |all: &Tensor| -> Result<Tensor> {
                    all.narrow(2, start, c_len)?
                        .mean_keepdim(2)?
                        .unsqueeze(3)
                };
                let theta_c = mean_ctrl(&theta_all)?;
                let eta_c = mean_ctrl(&eta_all)?;
                let alpha_c = mean_ctrl(&alpha_all)?;
                let tau_c = mean_ctrl(&tau_all)?;

                let surprise = sigmoid(&gnorm.sub(&tau_c)?.affine(4.0, 0.0)?)?;
                surprises.push(surprise.detach().mean_all()?.to_scalar::<f32>()? as f64);
                let step = theta_c.mul(&surprise)?.mul(&clip_scale)?;

                m1 = eta_c.broadcast_mul(&m1)?.sub(&step.broadcast_mul(&g_w1)?)?;
                mb1 = eta_c.broadcast_mul(&mb1)?.sub(&step.broadcast_mul(&g_b1)?)?;
                m2 = eta_c.broadcast_mul(&m2)?.sub(&step.broadcast_mul(&g_w2)?)?;
                mb2 = eta_c.broadcast_mul(&mb2)?.sub(&step.broadcast_mul(&g_b2)?)?;

                let decay = alpha_c.affine(-1.0, 1.0)?;
                w1 = decay.broadcast_mul(&w1)?.add(&m1)?;
                b1 = decay.broadcast_mul(&b1)?.add(&mb1)?;
                w2 = decay.broadcast_mul(&w2)?.add(&m2)?;
                b2 = decay.broadcast_mul(&b2)?.add(&mb2)?;
            }
        }

        let refs: Vec<&Tensor> = out_chunks.iter().collect();
        let y = Tensor::cat(&refs, 2)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bsz, seqlen, h * d))?;
        let y = self.out_norm.forward(&self.o_proj.forward(&y)?)?;
        let gate = self.gamma_ttt.tanh()?;
        let delta_y = y.broadcast_mul(&gate)?.to_dtype(orig_dtype)?;

        let mean_surprise = if surprises.is_empty() {
            st.mean_surprise
        } else {
            surprises.iter().sum::<f64>() / surprises.len() as f64
        };
        let new_state = LayerFastWeightState {
            w1,
            b1,
            w2,
            b2,
            m1,
            mb1,
            m2,
            mb2,
            tokens_ingested: st.tokens_ingested + if update_fast_weights { seqlen } else { 0 },
            mean_surprise,
        };
        let telemetry = TttTelemetry {
            mean_inner_loss: if inner_losses.is_empty() {
                0.0
            } else {
                inner_losses.iter().sum::<f64>() / inner_losses.len() as f64
            },
            mean_surprise,
            abs_gamma: gate.detach().abs()?.to_vec1::<f32>()?[0] as f64,
        };
        Ok((delta_y, new_state, telemetry))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zen8::tensor_l2_norm;
    use hanzo_nn::{AdamW, Optimizer, ParamsAdamW};
    use tempfile::tempdir;

    fn tiny_cfg() -> TttConfig {
        TttConfig {
            num_heads: 2,
            mem_head_dim: 4,
            mem_ff_dim: 8,
            chunk_size: 4,
            max_inner_lr: 0.8,
            max_grad_norm: 2.0,
        }
    }

    #[test]
    fn ttt_zero_init_identity_and_outer_gradient_update() -> Result<()> {
        let dev = Device::Cpu;
        let block = TitansTttBlock::new(8, tiny_cfg(), &dev)?;
        let u = deterministic_normal(&[1, 8, 8], 1.0, 999, &dev)?;
        let target = deterministic_normal(&[1, 8, 8], 0.5, 777, &dev)?;

        // Step 0: gamma_ttt == 0 guarantees exact zero residual output.
        let (delta0, st0, tel0) = block.forward(&u, None, true)?;
        assert_eq!(tensor_l2_norm(&delta0)?, 0.0);
        assert_eq!(tel0.abs_gamma, 0.0);
        assert_eq!(st0.tokens_ingested, 8);
        assert!(tel0.mean_inner_loss.is_finite() && tel0.mean_inner_loss > 0.0);

        // Step 0 outer backward produces non-zero gradient into gamma_ttt and updates it via AdamW.
        let vars = block.trainable_vars();
        let mut opt = AdamW::new(
            vars.clone(),
            ParamsAdamW {
                lr: 0.1,
                weight_decay: 0.0,
                ..ParamsAdamW::default()
            },
        )?;
        let loss0 = delta0.sub(&target)?.sqr()?.mean_all()?;
        let grads0 = loss0.backward()?;
        let g_var = block.named_var("gamma_ttt").unwrap();
        let gamma_grad = grads0.get(&g_var).expect("gamma_ttt gradient missing");
        let gamma_gnorm = tensor_l2_norm(gamma_grad)?;
        assert!(gamma_gnorm.is_finite() && gamma_gnorm > 0.0);
        opt.step(&grads0)?;
        assert!(block.gamma_value()?.abs() > 0.0);

        // Step 1: with gamma_ttt != 0, outer gradients flow into W1_0, W2_0, controller, and Q/K/V/O.
        let (delta1, st1, tel1) = block.forward(&u, None, true)?;
        assert!(tensor_l2_norm(&delta1)? > 0.0);
        assert!(tel1.abs_gamma > 0.0);
        let loss1 = delta1.sub(&target)?.sqr()?.mean_all()?;
        let grads1 = loss1.backward()?;
        for key in [
            "w1_0",
            "w2_0",
            "controller.bias",
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
        ] {
            let v = block.named_var(key).unwrap();
            let g = grads1.get(&v).unwrap_or_else(|| panic!("missing grad for {key}"));
            let n = tensor_l2_norm(g)?;
            assert!(n.is_finite() && n > 0.0, "expected non-zero grad for {key}, got {n}");
        }

        // Strict causality: mutating chunk 2 tokens must not change chunk 0 output.
        let mut u_mut_vals = u.to_vec3::<f32>()?;
        for v in &mut u_mut_vals[0][4] {
            *v += 5.0;
        }
        let u_mut = Tensor::new(u_mut_vals, &dev)?;
        let (delta_mut, _, _) = block.forward(&u_mut, None, true)?;
        let c0_orig = delta1.narrow(1, 0, 4)?;
        let c0_mut = delta_mut.narrow(1, 0, 4)?;
        assert!(tensor_l2_norm(&c0_orig.sub(&c0_mut)?)? < 1e-6);

        // Fast-weight state serialize/load round-trip (zero mmap).
        let dir = tempdir()?;
        let ckpt = dir.path().join("fast_state.safetensors");
        let mut map = BTreeMap::new();
        map.insert(8usize, st1.detach());
        let state = Zen8FastWeightState::new(map);
        let receipt = state.save(&ckpt)?;
        assert_eq!(receipt.num_layers, 1);
        assert_eq!(receipt.tokens_ingested, 8);

        let loaded = Zen8FastWeightState::load(&ckpt, &dev)?;
        assert_eq!(loaded.total_tokens_ingested(), 8);
        assert_eq!(loaded.layers[&8].tokens_ingested, 8);
        assert!(
            tensor_l2_norm(&loaded.layers[&8].w1.sub(&st1.w1.detach())?)? == 0.0,
            "w1 round-trip must be bit-exact"
        );
        assert!(
            tensor_l2_norm(&loaded.layers[&8].m2.sub(&st1.m2.detach())?)? == 0.0,
            "m2 round-trip must be bit-exact"
        );
        #[cfg(target_os = "linux")]
        {
            let maps = std::fs::read_to_string("/proc/self/maps")?;
            assert!(
                !maps.lines().any(|l| l.contains("fast_state.safetensors")),
                "unexpected mmap VMA for fast-weight checkpoint"
            );
        }

        // Read-only query preserves tokens_ingested.
        let (_, st_ro, _) = block.forward(&u, Some(&loaded.layers[&8]), false)?;
        assert_eq!(st_ro.tokens_ingested, 8);
        Ok(())
    }
}
