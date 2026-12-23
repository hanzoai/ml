//! Dual-mode Quantization-Aware Distillation (NVFP4 / MLX4) with Straight-Through Estimator.
//!
//! Reuses `hanzo_ml::quantized::dsv4_qat::{e2m1_nearest, e4m3_nearest}` for the canonical
//! E2M1 and E4M3FN grids (round-to-nearest-even) and implements:
//! - [`DualModeQadLinear`]: frozen teacher snapshot + FP32 trainable master weights with
//!   STE fake-quantized forward (`w + (q - w.detach())`) and zero-LoRA guard.
//! - [`qad_forward_kl_ce_loss`]: token-class weighted Forward KL (`KL(p_teacher || p_student) * T^2`)
//!   combined with an optional masked cross-entropy anchor loss.

use super::{assert_zero_lora_names, has_non_finite};
use hanzo_ml::quantized::dsv4_qat::{e2m1_nearest, e4m3_nearest};
use hanzo_ml::{DType, Result, Tensor, Var};
use hanzo_nn::ops::log_softmax;
use hanzo_nn::Linear;
use serde::{Deserialize, Serialize};

const NVFP4_MAX_VAL: f32 = 6.0;
const FP8_E4M3_MAX_VAL: f32 = 448.0;
const FP8_E4M3_MIN_SUBNORMAL: f32 = 1.0 / 512.0; // 2^-9

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantProfile {
    Nvfp4,
    Mlx4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleDtype {
    Fp8E4m3,
    Bf16,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QadConfig {
    pub profile: QuantProfile,
    pub block_size: usize,
    pub group_size: usize,
    pub symmetric: bool,
    pub scale_dtype: ScaleDtype,
}

impl Default for QadConfig {
    fn default() -> Self {
        Self {
            profile: QuantProfile::Nvfp4,
            block_size: 16,
            group_size: 64,
            symmetric: false,
            scale_dtype: ScaleDtype::Fp8E4m3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TokenClass {
    Default = 0,
    Think = 1,
    ToolJson = 2,
    FinalAnswer = 3,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QadLossConfig {
    pub temperature: f64,
    pub kl_weight: f64,
    pub ce_weight: f64,
    pub default_token_weight: f32,
    pub think_token_weight: f32,
    pub tool_json_token_weight: f32,
    pub final_answer_token_weight: f32,
}

impl Default for QadLossConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            kl_weight: 1.0,
            ce_weight: 0.25,
            default_token_weight: 1.0,
            think_token_weight: 3.0,
            tool_json_token_weight: 4.0,
            final_answer_token_weight: 3.5,
        }
    }
}

pub struct QadLossOutput {
    pub loss: Tensor,
    pub weighted_kl: Tensor,
    pub unweighted_kl: Tensor,
    pub ce_loss: Tensor,
    pub mean_token_weight: f64,
}

/// Round `f32` to IEEE BF16 (round-to-nearest, ties-to-even) and back to `f32`.
#[inline]
fn round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

fn validate_weight_for_quant(w: &Tensor, group_size: usize, name: &str) -> Result<(usize, usize)> {
    if !w.dtype().is_float() {
        hanzo_ml::bail!("{name}: expected floating-point tensor, got {:?}", w.dtype());
    }
    if w.elem_count() == 0 {
        hanzo_ml::bail!("{name}: tensor must be non-empty");
    }
    if group_size == 0 {
        hanzo_ml::bail!("{name}: block/group size must be >= 1");
    }
    if has_non_finite(w)? {
        hanzo_ml::bail!("{name}: input tensor contains NaN or Inf");
    }
    let dims = w.dims();
    if dims.is_empty() {
        Ok((1, 1))
    } else {
        let cols = dims[dims.len() - 1];
        let rows = w.elem_count() / cols;
        Ok((rows, cols))
    }
}

fn apply_ste(w: &Tensor, q_f32: Vec<f32>) -> Result<Tensor> {
    let orig_dtype = w.dtype();
    let q = Tensor::from_vec(q_f32, w.shape(), w.device())?.to_dtype(orig_dtype)?;
    let delta = q.sub(&w.detach())?;
    w.add(&delta)
}

/// Differentiable NVFP4 E2M1 block fake-quantizer with Straight-Through Estimator.
pub fn nvfp4_e2m1_fake_quant(
    w: &Tensor,
    block_size: usize,
    scale_dtype: ScaleDtype,
) -> Result<Tensor> {
    let (rows, cols) = validate_weight_for_quant(w, block_size, "nvfp4_e2m1_fake_quant")?;
    let vals = w.detach().to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let eps = 1e-12f32;
    let global_amax = vals.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let tensor_scale = (global_amax / (NVFP4_MAX_VAL * 240.0)).max(eps);

    let mut out = vec![0.0f32; vals.len()];
    for r in 0..rows {
        let row_in = &vals[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        for start in (0..cols).step_by(block_size) {
            let end = (start + block_size).min(cols);
            let block_amax = row_in[start..end]
                .iter()
                .fold(0.0f32, |acc, &v| acc.max(v.abs()));
            if block_amax <= 0.0 {
                continue;
            }
            let raw_scale = block_amax / NVFP4_MAX_VAL;
            let eff_scale = match scale_dtype {
                ScaleDtype::Fp8E4m3 => {
                    if global_amax == 0.0 {
                        0.0
                    } else {
                        let local = (raw_scale / tensor_scale).clamp(0.0, FP8_E4M3_MAX_VAL);
                        let s = e4m3_nearest(local) * tensor_scale;
                        if s <= 0.0 {
                            (FP8_E4M3_MIN_SUBNORMAL * tensor_scale).max(eps)
                        } else {
                            s
                        }
                    }
                }
                ScaleDtype::Bf16 => {
                    let s = round_bf16(raw_scale);
                    if s <= 0.0 {
                        raw_scale.max(eps)
                    } else {
                        s
                    }
                }
            };
            let safe_scale = eff_scale.max(eps);
            for i in start..end {
                let scaled = (row_in[i] / safe_scale).clamp(-NVFP4_MAX_VAL, NVFP4_MAX_VAL);
                row_out[i] = e2m1_nearest(scaled) * eff_scale;
            }
        }
    }
    apply_ste(w, out)
}

/// Differentiable 4-bit group fake-quantizer (MLX4 affine `[0..15]` default or symmetric `[-7..7]`).
pub fn int4_group_fake_quant(w: &Tensor, group_size: usize, symmetric: bool) -> Result<Tensor> {
    let (rows, cols) = validate_weight_for_quant(w, group_size, "int4_group_fake_quant")?;
    let vals = w.detach().to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut out = vec![0.0f32; vals.len()];

    for r in 0..rows {
        let row_in = &vals[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        for start in (0..cols).step_by(group_size) {
            let end = (start + group_size).min(cols);
            let slice = &row_in[start..end];
            if symmetric {
                let amax = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                if amax <= 0.0 {
                    continue;
                }
                let scale = amax / 7.0;
                for i in start..end {
                    let q = (row_in[i] / scale).round().clamp(-7.0, 7.0);
                    row_out[i] = q * scale;
                }
            } else {
                // Edge padding preserves min/max identically to `slice`.
                let g_min = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let g_max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let span = g_max - g_min;
                if span <= 0.0 {
                    row_out[start..end].fill(g_min);
                    continue;
                }
                let scale = span / 15.0;
                for i in start..end {
                    let q = ((row_in[i] - g_min) / scale).round().clamp(0.0, 15.0);
                    row_out[i] = q * scale + g_min;
                }
            }
        }
    }
    apply_ste(w, out)
}

pub fn apply_profile_fake_quant(w: &Tensor, cfg: QadConfig) -> Result<Tensor> {
    match cfg.profile {
        QuantProfile::Nvfp4 => nvfp4_e2m1_fake_quant(w, cfg.block_size, cfg.scale_dtype),
        QuantProfile::Mlx4 => int4_group_fake_quant(w, cfg.group_size, cfg.symmetric),
    }
}

/// Signal-to-noise ratio in dB between original `weights` and `quantized`.
pub fn quantization_snr_db(weights: &Tensor, quantized: &Tensor) -> Result<f64> {
    let w = weights.detach().to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let q = quantized.detach().to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if w.len() != q.len() {
        hanzo_ml::bail!("quantization_snr_db length mismatch: {} vs {}", w.len(), q.len());
    }
    let eps = 1e-12f64;
    let signal: f64 = w.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let noise: f64 = w
        .iter()
        .zip(q.iter())
        .map(|(&a, &b)| {
            let d = a as f64 - b as f64;
            d * d
        })
        .sum();
    if signal <= eps {
        return Ok(if noise > eps { 0.0 } else { 120.0 });
    }
    if noise <= eps {
        return Ok(120.0);
    }
    Ok(10.0 * (signal / noise).log10())
}

fn matmul_linear(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let wt = w.t()?;
    let y = match *x.dims() {
        [b1, b2, m, k] => x
            .contiguous()?
            .reshape((b1 * b2 * m, k))?
            .matmul(&wt)?
            .reshape((b1, b2, m, ()))?,
        [b, m, k] => x
            .contiguous()?
            .reshape((b * m, k))?
            .matmul(&wt)?
            .reshape((b, m, ()))?,
        _ => x.matmul(&wt)?,
    };
    match bias {
        Some(b) => y.broadcast_add(b),
        None => Ok(y),
    }
}

/// Shared BF16 teacher snapshot + STE fake-quantized FP32 master student linear layer.
pub struct DualModeQadLinear {
    pub name: String,
    pub cfg: QadConfig,
    teacher_weight: Tensor,
    teacher_bias: Option<Tensor>,
    weight: Var,
    bias: Option<Var>,
    pub use_teacher_weights: bool,
}

impl DualModeQadLinear {
    /// Wrap a `hanzo_nn::Linear`, snapshotting a frozen teacher copy and failing closed on LoRA names.
    pub fn from_linear(name: impl Into<String>, linear: &Linear, cfg: QadConfig) -> Result<Self> {
        let name = name.into();
        assert_zero_lora_names([name.as_str()])?;
        let teacher_weight = linear.weight().detach().to_dtype(DType::BF16)?;
        let teacher_bias = match linear.bias() {
            Some(b) => Some(b.detach().to_dtype(DType::BF16)?),
            None => None,
        };
        let master_w = Var::from_tensor(&linear.weight().detach().to_dtype(DType::F32)?)?;
        let master_b = match linear.bias() {
            Some(b) => Some(Var::from_tensor(&b.detach().to_dtype(DType::F32)?)?),
            None => None,
        };
        Ok(Self {
            name,
            cfg,
            teacher_weight,
            teacher_bias,
            weight: master_w,
            bias: master_b,
            use_teacher_weights: false,
        })
    }

    pub fn trainable_vars(&self) -> Vec<Var> {
        let mut vars = vec![self.weight.clone()];
        if let Some(b) = &self.bias {
            vars.push(b.clone());
        }
        vars
    }

    pub fn master_weight(&self) -> &Var {
        &self.weight
    }

    pub fn teacher_weight(&self) -> &Tensor {
        &self.teacher_weight
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let act_dtype = x.dtype();
        if self.use_teacher_weights {
            let tw = self.teacher_weight.to_dtype(act_dtype)?;
            let tb = match &self.teacher_bias {
                Some(b) => Some(b.to_dtype(act_dtype)?),
                None => None,
            };
            return matmul_linear(x, &tw, tb.as_ref());
        }
        let qw = apply_profile_fake_quant(self.weight.as_tensor(), self.cfg)?.to_dtype(act_dtype)?;
        let b = match &self.bias {
            Some(v) => Some(v.as_tensor().to_dtype(act_dtype)?),
            None => None,
        };
        matmul_linear(x, &qw, b.as_ref())
    }

    pub fn quantization_snr_db(&self) -> Result<f64> {
        let qw = apply_profile_fake_quant(self.weight.as_tensor(), self.cfg)?;
        quantization_snr_db(self.weight.as_tensor(), &qw)
    }

    pub fn l2_delta_from_teacher(&self) -> Result<f64> {
        let diff_w = self
            .weight
            .as_detached_tensor()
            .sub(&self.teacher_weight.to_dtype(DType::F32)?)?;
        let mut sq: f64 = diff_w
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum();
        if let (Some(b), Some(tb)) = (&self.bias, &self.teacher_bias) {
            let diff_b = b
                .as_detached_tensor()
                .sub(&tb.to_dtype(DType::F32)?)?;
            sq += diff_b
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>();
        }
        Ok(sq.sqrt())
    }
}

/// Token-class weighted Forward KL (`KL(p_teacher || p_student) * T^2`) + optional masked CE anchor.
///
/// `student_logits` and `teacher_logits` must have shape `[B, S, V]`.
/// `labels`: optional `[B, S]` with `-100` for masked positions.
/// `token_classes`: optional `[B, S]` values in `0..=3` matching [`TokenClass`].
pub fn qad_forward_kl_ce_loss(
    student_logits: &Tensor,
    teacher_logits: &Tensor,
    labels: Option<&[Vec<i64>]>,
    token_classes: Option<&[Vec<TokenClass>]>,
    cfg: QadLossConfig,
) -> Result<QadLossOutput> {
    if cfg.temperature <= 0.0 || !cfg.temperature.is_finite() {
        hanzo_ml::bail!("QAD temperature must be finite and > 0, got {}", cfg.temperature);
    }
    let (bsz, seq_len, vocab) = student_logits.dims3()?;
    if teacher_logits.dims() != [bsz, seq_len, vocab] {
        hanzo_ml::bail!(
            "QAD logit shape mismatch: student {:?} vs teacher {:?}",
            student_logits.dims(),
            teacher_logits.dims()
        );
    }
    if has_non_finite(student_logits)? || has_non_finite(teacher_logits)? {
        hanzo_ml::bail!("QAD logits contain NaN or Inf");
    }

    let dev = student_logits.device();
    let inv_t = 1.0 / cfg.temperature;
    let t_sq = cfg.temperature * cfg.temperature;

    let log_p_teacher = log_softmax(
        &teacher_logits.detach().to_dtype(DType::F32)?.affine(inv_t, 0.0)?,
        2,
    )?;
    let log_p_student = log_softmax(
        &student_logits.to_dtype(DType::F32)?.affine(inv_t, 0.0)?,
        2,
    )?;
    let p_teacher = log_p_teacher.exp()?;
    let kl_per_token = p_teacher
        .mul(&log_p_teacher.sub(&log_p_student)?)?
        .sum(2)?
        .clamp(0.0f32, f32::INFINITY)?
        .affine(t_sq, 0.0)?; // [B, S]

    let mut weights_flat = vec![1.0f32; bsz * seq_len];
    let mut valid_flat = vec![1.0f32; bsz * seq_len];
    if let Some(cls_rows) = token_classes {
        if cls_rows.len() != bsz || cls_rows.iter().any(|r| r.len() != seq_len) {
            hanzo_ml::bail!("token_classes shape must match [B, S] = [{bsz}, {seq_len}]");
        }
        for (b, row) in cls_rows.iter().enumerate() {
            for (s, &cls) in row.iter().enumerate() {
                weights_flat[b * seq_len + s] = match cls {
                    TokenClass::Default => cfg.default_token_weight,
                    TokenClass::Think => cfg.think_token_weight,
                    TokenClass::ToolJson => cfg.tool_json_token_weight,
                    TokenClass::FinalAnswer => cfg.final_answer_token_weight,
                };
            }
        }
    }
    if let Some(lbl_rows) = labels {
        if lbl_rows.len() != bsz || lbl_rows.iter().any(|r| r.len() != seq_len) {
            hanzo_ml::bail!("labels shape must match [B, S] = [{bsz}, {seq_len}]");
        }
        for (b, row) in lbl_rows.iter().enumerate() {
            for (s, &lbl) in row.iter().enumerate() {
                if lbl < 0 {
                    valid_flat[b * seq_len + s] = 0.0;
                }
            }
        }
    }

    let valid_count: f32 = valid_flat.iter().sum();
    if valid_count <= 0.0 {
        hanzo_ml::bail!("QAD loss has zero valid tokens");
    }
    let eff_flat: Vec<f32> = weights_flat
        .iter()
        .zip(valid_flat.iter())
        .map(|(&w, &v)| w * v)
        .collect();
    let eff_sum: f32 = eff_flat.iter().sum();

    let valid_mask = Tensor::from_vec(valid_flat, (bsz, seq_len), dev)?;
    let eff_mask = Tensor::from_vec(eff_flat, (bsz, seq_len), dev)?;
    let weighted_kl = kl_per_token
        .mul(&eff_mask)?
        .sum_all()?
        .affine(1.0 / (eff_sum.max(1e-8) as f64), 0.0)?;
    let unweighted_kl = kl_per_token
        .mul(&valid_mask)?
        .sum_all()?
        .affine(1.0 / (valid_count.max(1e-8) as f64), 0.0)?;

    let ce_loss = if let Some(lbl_rows) = labels {
        if cfg.ce_weight > 0.0 {
            let log_p_ce = log_softmax(&student_logits.to_dtype(DType::F32)?, 2)?
                .reshape((bsz * seq_len, vocab))?;
            let mut active_rows = Vec::new();
            let mut targets = Vec::new();
            for (b, row) in lbl_rows.iter().enumerate() {
                for (s, &lbl) in row.iter().enumerate() {
                    if lbl >= 0 {
                        if lbl as usize >= vocab {
                            hanzo_ml::bail!("label {lbl} out of vocab range [0, {vocab})");
                        }
                        active_rows.push((b * seq_len + s) as u32);
                        targets.push(lbl as u32);
                    }
                }
            }
            if active_rows.is_empty() {
                Tensor::zeros((), DType::F32, dev)?
            } else {
                let row_idx = Tensor::from_vec(active_rows, targets.len(), dev)?;
                let tgt_idx = Tensor::from_vec(targets, row_idx.elem_count(), dev)?;
                let selected = log_p_ce.index_select(&row_idx, 0)?;
                hanzo_nn::loss::nll(&selected, &tgt_idx)?
            }
        } else {
            Tensor::zeros((), DType::F32, dev)?
        }
    } else {
        Tensor::zeros((), DType::F32, dev)?
    };

    let loss = weighted_kl
        .affine(cfg.kl_weight, 0.0)?
        .add(&ce_loss.affine(cfg.ce_weight, 0.0)?)?;
    Ok(QadLossOutput {
        loss,
        weighted_kl,
        unweighted_kl,
        ce_loss,
        mean_token_weight: (eff_sum / valid_count.max(1e-8)) as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zen8::tensor_l2_norm;
    use hanzo_ml::Device;
    use hanzo_nn::{AdamW, Optimizer, ParamsAdamW};

    #[test]
    fn nvfp4_and_mlx4_ste_gradients_are_exact_passthrough() -> Result<()> {
        let dev = Device::Cpu;
        let init: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.09).collect();
        let w = Var::from_tensor(&Tensor::from_vec(init, (4, 16), &dev)?)?;
        let probe: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let probe_t = Tensor::from_vec(probe.clone(), (4, 16), &dev)?;

        // NVFP4 E2M1 block-16 (FP8 E4M3 and BF16 scales).
        for scale_dt in [ScaleDtype::Fp8E4m3, ScaleDtype::Bf16] {
            let q = nvfp4_e2m1_fake_quant(w.as_tensor(), 16, scale_dt)?;
            let snr = quantization_snr_db(w.as_tensor(), &q)?;
            assert!(snr.is_finite() && snr > 10.0, "unexpected NVFP4 SNR: {snr}");
            let loss = q.mul(&probe_t)?.sum_all()?;
            let grads = loss.backward()?;
            let gw = grads.get(w.as_tensor()).expect("STE grad missing");
            let diff = tensor_l2_norm(&gw.sub(&probe_t)?)?;
            assert!(diff < 1e-6, "NVFP4 STE grad mismatch: {diff}");
        }

        // MLX4 asymmetric and symmetric group-64.
        for sym in [false, true] {
            let q = int4_group_fake_quant(w.as_tensor(), 64, sym)?;
            let snr = quantization_snr_db(w.as_tensor(), &q)?;
            assert!(snr.is_finite() && snr > 10.0, "unexpected MLX4 SNR: {snr}");
            let loss = q.mul(&probe_t)?.sum_all()?;
            let grads = loss.backward()?;
            let gw = grads.get(w.as_tensor()).expect("STE grad missing");
            let diff = tensor_l2_norm(&gw.sub(&probe_t)?)?;
            assert!(diff < 1e-6, "MLX4 STE grad mismatch: {diff}");
        }
        Ok(())
    }

    #[test]
    fn dual_mode_qad_linear_zero_lora_and_kl_drop() -> Result<()> {
        let dev = Device::Cpu;
        let w_vals: Vec<f32> = (0..128).map(|i| ((i as f32 * 0.37).sin()) * 0.8).collect();
        let lin = Linear::new(Tensor::from_vec(w_vals, (8, 16), &dev)?, None);

        // Zero-LoRA guard rejects adapter names fail-closed.
        assert!(DualModeQadLinear::from_linear(
            "layers.0.self_attn.q_proj.lora_B",
            &lin,
            QadConfig::default(),
        )
        .is_err());

        let mut layer = DualModeQadLinear::from_linear(
            "layers.0.self_attn.o_proj",
            &lin,
            QadConfig::default(),
        )?;
        let x_vals: Vec<f32> = (0..64).map(|i| ((i as f32 * 0.53).cos()) * 0.9).collect();
        let x = Tensor::from_vec(x_vals, (1, 4, 16), &dev)?;

        layer.use_teacher_weights = true;
        let t_logits = layer.forward(&x)?.detach();
        layer.use_teacher_weights = false;
        let s_before = layer.forward(&x)?;
        assert!(
            tensor_l2_norm(&s_before.sub(&t_logits.to_dtype(DType::F32)?)?)? > 0.0,
            "quantized student must differ from BF16 teacher"
        );

        let labels = vec![vec![0i64, 2, 5, 7]];
        let classes = vec![vec![
            TokenClass::Default,
            TokenClass::Think,
            TokenClass::ToolJson,
            TokenClass::FinalAnswer,
        ]];
        let loss_cfg = QadLossConfig::default();
        let out0 = qad_forward_kl_ce_loss(&s_before, &t_logits, Some(&labels), Some(&classes), loss_cfg)?;
        let kl0 = out0.weighted_kl.detach().to_scalar::<f32>()?;
        assert!(out0.mean_token_weight > 2.0);
        assert!(out0.ce_loss.detach().to_scalar::<f32>()? > 0.0);

        // Optimize pure Forward KL (ce_weight = 0) so student converges onto teacher logits
        // rather than fighting mismatched synthetic CE labels.
        let kl_cfg = QadLossConfig {
            ce_weight: 0.0,
            ..loss_cfg
        };
        let mut opt = AdamW::new(
            layer.trainable_vars(),
            ParamsAdamW {
                lr: 0.005,
                weight_decay: 0.0,
                ..ParamsAdamW::default()
            },
        )?;
        for _ in 0..16 {
            let s = layer.forward(&x)?;
            let out = qad_forward_kl_ce_loss(&s, &t_logits, Some(&labels), Some(&classes), kl_cfg)?;
            let grads = out.loss.backward()?;
            opt.step(&grads)?;
        }
        let s_after = layer.forward(&x)?;
        let last_kl = qad_forward_kl_ce_loss(&s_after, &t_logits, Some(&labels), Some(&classes), kl_cfg)?
            .weighted_kl
            .detach()
            .to_scalar::<f32>()?;
        assert!(last_kl < kl0, "expected QAD KL drop: {kl0} -> {last_kl}");
        assert!(layer.l2_delta_from_teacher()? > 0.0);
        Ok(())
    }
}
