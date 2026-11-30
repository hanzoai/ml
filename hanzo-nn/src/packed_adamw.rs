//! Experimental CPU reference for AdamW with packed persistent moments.
//!
//! No dense moment buffers are retained. First moments use symmetric INT4 or
//! ternary codes; second moments use unsigned INT4 in square-root space.
//! This is an optimizer-state codec, not a ternary-weight training algorithm.
use crate::optim::{Optimizer, ParamsAdamW};
use hanzo_ml::{backprop::GradStore, DType, Result, Tensor, Var};

const BLOCK: usize = 128;
const MAGIC: &[u8] = b"HAW4\x01";

/// First-moment storage. Ternary is experimental and requires separate qualification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstMoment {
    Int4,
    Ternary,
}

/// Configuration for the CPU reference. AdamW's hyperparameters are unchanged.
#[derive(Clone, Debug)]
pub struct ParamsPackedAdamW {
    pub adamw: ParamsAdamW,
    pub first: FirstMoment,
}

impl Default for ParamsPackedAdamW {
    fn default() -> Self {
        Self {
            adamw: ParamsAdamW::default(),
            first: FirstMoment::Int4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Signed4,
    Positive4,
    Ternary,
}

impl Format {
    fn bits(self) -> usize {
        match self {
            Self::Ternary => 2,
            _ => 4,
        }
    }

    fn zero(self) -> u8 {
        match self {
            Self::Signed4 => 7,
            Self::Positive4 => 0,
            Self::Ternary => 1,
        }
    }

    fn max_code(self) -> u8 {
        match self {
            Self::Signed4 => 14,
            Self::Positive4 => 15,
            Self::Ternary => 2,
        }
    }
}

#[derive(Debug)]
struct Moment {
    len: usize,
    format: Format,
    codes: Vec<u8>,
    scales: Vec<f32>,
}

impl Moment {
    fn new(len: usize, format: Format) -> Self {
        let per_byte = 8 / format.bits();
        let zero = (0..per_byte).fold(0, |byte, i| {
            byte | (format.zero() << (i * format.bits()))
        });
        Self {
            len,
            format,
            codes: vec![zero; len.div_ceil(per_byte)],
            scales: vec![0.; len.div_ceil(BLOCK)],
        }
    }

    fn code(&self, i: usize) -> u8 {
        let bits = self.format.bits();
        let per_byte = 8 / bits;
        (self.codes[i / per_byte] >> ((i % per_byte) * bits)) & ((1 << bits) - 1)
    }

    fn set_code(&mut self, i: usize, code: u8) {
        let bits = self.format.bits();
        let per_byte = 8 / bits;
        let shift = (i % per_byte) * bits;
        let mask = ((1u8 << bits) - 1) << shift;
        let byte = &mut self.codes[i / per_byte];
        *byte = (*byte & !mask) | (code << shift);
    }

    fn get(&self, i: usize) -> f32 {
        let scale = self.scales[i / BLOCK];
        let code = self.code(i) as f32;
        match self.format {
            Format::Signed4 => ((code - 7.) / 7.) * scale,
            Format::Ternary => (code - 1.) * scale,
            Format::Positive4 => {
                let root = (code / 15.) * scale;
                root * root
            }
        }
    }

    // The scale is the block maximum, not a possibly underflowing step size.
    // Positive values never round to zero, avoiding a zero adaptive denominator.
    fn write_block(&mut self, start: usize, values: &[f32]) {
        let max = values.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let scale = if self.format == Format::Positive4 {
            max.sqrt()
        } else {
            max
        };
        self.scales[start / BLOCK] = scale;
        for (j, &value) in values.iter().enumerate() {
            let code = if scale == 0. {
                self.format.zero()
            } else {
                match self.format {
                    Format::Signed4 => ((value / scale * 7.).round() + 7.) as u8,
                    Format::Ternary => ((value / scale).round() + 1.) as u8,
                    Format::Positive4 if value == 0. => 0,
                    Format::Positive4 => {
                        (value.sqrt() / scale * 15.).round().clamp(1., 15.) as u8
                    }
                }
            };
            self.set_code(start + j, code);
        }
    }

    fn bytes(&self) -> usize {
        self.codes.len() + self.scales.len() * 4
    }

    fn append(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.codes);
        for scale in &self.scales {
            out.extend_from_slice(&scale.to_le_bytes());
        }
    }

    fn read(&mut self, input: &mut &[u8]) -> Result<()> {
        let n = self.codes.len();
        self.codes.copy_from_slice(take(input, n)?);
        for scale in &mut self.scales {
            *scale = f32::from_le_bytes(take(input, 4)?.try_into().unwrap());
            if !scale.is_finite() || *scale < 0. {
                hanzo_ml::bail!("invalid packed AdamW scale")
            }
        }
        for i in 0..self.len {
            if self.code(i) > self.format.max_code() || !self.get(i).is_finite() {
                hanzo_ml::bail!("invalid packed AdamW code or decoded moment")
            }
        }
        Ok(())
    }
}

fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    if input.len() < n {
        hanzo_ml::bail!("truncated packed AdamW checkpoint")
    }
    let (head, rest) = input.split_at(n);
    *input = rest;
    Ok(head)
}

fn read_u64(input: &mut &[u8]) -> Result<u64> {
    Ok(u64::from_le_bytes(take(input, 8)?.try_into().unwrap()))
}

fn validate(p: &ParamsAdamW) -> Result<()> {
    if !p.lr.is_finite()
        || p.lr < 0.
        || !(0. ..1.).contains(&p.beta1)
        || !(0. ..1.).contains(&p.beta2)
        || !p.eps.is_finite()
        || p.eps <= 0.
        || !p.weight_decay.is_finite()
        || p.weight_decay < 0.
    {
        hanzo_ml::bail!("invalid packed AdamW hyperparameters")
    }
    Ok(())
}

#[derive(Debug)]
struct Parameter {
    var: Var,
    m: Moment,
    v: Moment,
}

/// Opt-in CPU/F32 reference; rejects other devices and dtypes instead of silently
/// copying GPU state to the host. Full parameter/gradient staging is temporary.
/// The ordinary AdamW implementation and dispatch are unchanged.
#[derive(Debug)]
pub struct PackedAdamW {
    params: ParamsPackedAdamW,
    vars: Vec<Parameter>,
    step: u64,
}

impl Optimizer for PackedAdamW {
    type Config = ParamsPackedAdamW;

    fn new(vars: Vec<Var>, params: Self::Config) -> Result<Self> {
        validate(&params.adamw)?;
        let format = match params.first {
            FirstMoment::Int4 => Format::Signed4,
            FirstMoment::Ternary => Format::Ternary,
        };
        let mut packed = Vec::new();
        for var in vars {
            if !var.dtype().is_float() {
                continue;
            }
            if var.dtype() != DType::F32 || !var.device().is_cpu() {
                hanzo_ml::bail!("PackedAdamW reference requires CPU F32 parameters")
            }
            let n = var.elem_count();
            packed.push(Parameter {
                var,
                m: Moment::new(n, format),
                v: Moment::new(n, Format::Positive4),
            });
        }
        Ok(Self {
            params,
            vars: packed,
            step: 0,
        })
    }

    fn learning_rate(&self) -> f64 {
        self.params.adamw.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.params.adamw.lr = lr;
    }

    fn step(&mut self, grads: &GradStore) -> Result<()> {
        self.step_scaled(grads, 1.)
    }
}

impl PackedAdamW {
    /// Logical packed payload only: codes and block scales; excludes allocator,
    /// parameter tensors, gradients, temporary buffers and checkpoint headers.
    pub fn state_bytes(&self) -> usize {
        self.vars.iter().map(|p| p.m.bytes() + p.v.bytes()).sum()
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// AdamW update using decoded previous moments and unquantized new moments.
    /// Quantization happens only after computing the current weight update.
    pub fn step_scaled(&mut self, grads: &GradStore, grad_scale: f64) -> Result<()> {
        let p = &self.params.adamw;
        validate(p)?;
        if !grad_scale.is_finite() || grad_scale < 0. {
            hanzo_ml::bail!("invalid packed AdamW gradient scale")
        }
        let Some(t) = self.step.checked_add(1) else {
            hanzo_ml::bail!("packed AdamW step overflow")
        };
        let c1 = 1. / (1. - p.beta1.powf(t as f64));
        let c2 = 1. / (1. - p.beta2.powf(t as f64));
        // Validate all gradient inputs before applying any updates.
        for param in &self.vars {
            if let Some(g) = grads.get(&param.var) {
                if g.dims() != param.var.dims()
                    || g.dtype() != DType::F32
                    || !g.device().is_cpu()
                {
                    hanzo_ml::bail!("packed AdamW gradient shape, dtype or device mismatch")
                }
                for x in g.flatten_all()?.to_vec1::<f32>()? {
                    if !x.is_finite() || !(x as f64 * grad_scale).is_finite() {
                        hanzo_ml::bail!("nonfinite packed AdamW gradient")
                    }
                }
            }
        }
        for param in &mut self.vars {
            let Some(g) = grads.get(&param.var) else {
                continue;
            };
            let g = g.flatten_all()?.to_vec1::<f32>()?;
            let mut weights = param.var.flatten_all()?.to_vec1::<f32>()?;
            let mut next_m = Moment::new(weights.len(), param.m.format);
            let mut next_v = Moment::new(weights.len(), param.v.format);
            let mut m_block = [0f32; BLOCK];
            let mut v_block = [0f32; BLOCK];
            for start in (0..weights.len()).step_by(BLOCK) {
                let n = BLOCK.min(weights.len() - start);
                for j in 0..n {
                    let i = start + j;
                    let grad = g[i] as f64 * grad_scale;
                    let m = (p.beta1 * param.m.get(i) as f64
                        + (1. - p.beta1) * grad) as f32;
                    let v = (p.beta2 * param.v.get(i) as f64
                        + (1. - p.beta2) * grad * grad) as f32;
                    let w = (weights[i] as f64 * (1. - p.lr * p.weight_decay)
                        - p.lr * (m as f64 * c1) / ((v as f64 * c2).sqrt() + p.eps))
                        as f32;
                    if !m.is_finite() || !v.is_finite() || !w.is_finite() {
                        hanzo_ml::bail!("nonfinite packed AdamW update")
                    }
                    m_block[j] = m;
                    v_block[j] = v;
                    weights[i] = w;
                }
                next_m.write_block(start, &m_block[..n]);
                next_v.write_block(start, &v_block[..n]);
            }
            let updated = Tensor::from_slice(&weights, param.var.shape(), param.var.device())?;
            param.var.set(&updated)?;
            param.m = next_m;
            param.v = next_v;
        }
        self.step = t;
        Ok(())
    }

    /// Versioned little-endian packed state. Save model weights separately.
    /// Restore with identical parameter ordering/shapes and hyperparameters.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(match self.params.first {
            FirstMoment::Int4 => 4,
            FirstMoment::Ternary => 2,
        });
        out.extend_from_slice(&self.step.to_le_bytes());
        out.extend_from_slice(&(self.vars.len() as u64).to_le_bytes());
        for p in &self.vars {
            out.extend_from_slice(&(p.var.dims().len() as u64).to_le_bytes());
            for &dim in p.var.dims() {
                out.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            p.m.append(&mut out);
            p.v.append(&mut out);
        }
        out
    }

    /// Validate the entire checkpoint before replacing any optimizer state.
    /// Caller is responsible for model weights, parameter identity/order and
    /// the same hyperparameters/scheduler state.
    pub fn restore(&mut self, mut input: &[u8]) -> Result<()> {
        if take(&mut input, MAGIC.len())? != MAGIC {
            hanzo_ml::bail!("invalid packed AdamW checkpoint version")
        }
        let mode = match self.params.first {
            FirstMoment::Int4 => 4,
            FirstMoment::Ternary => 2,
        };
        if take(&mut input, 1)?[0] != mode {
            hanzo_ml::bail!("packed AdamW checkpoint mode mismatch")
        }
        let step = read_u64(&mut input)?;
        if read_u64(&mut input)? != self.vars.len() as u64 {
            hanzo_ml::bail!("packed AdamW checkpoint parameter count mismatch")
        }
        let mut states = Vec::with_capacity(self.vars.len());
        for p in &self.vars {
            if read_u64(&mut input)? != p.var.dims().len() as u64 {
                hanzo_ml::bail!("packed AdamW checkpoint rank mismatch")
            }
            for &dim in p.var.dims() {
                if read_u64(&mut input)? != dim as u64 {
                    hanzo_ml::bail!("packed AdamW checkpoint shape mismatch")
                }
            }
            let mut m = Moment::new(p.m.len, p.m.format);
            let mut v = Moment::new(p.v.len, p.v.format);
            m.read(&mut input)?;
            v.read(&mut input)?;
            states.push((m, v));
        }
        if !input.is_empty() {
            hanzo_ml::bail!("trailing packed AdamW checkpoint data")
        }
        for (p, (m, v)) in self.vars.iter_mut().zip(states) {
            p.m = m;
            p.v = v;
        }
        self.step = step;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AdamW;
    use hanzo_ml::Device;

    #[test]
    fn storage_and_tail() -> Result<()> {
        let n = 1025;
        let w = Var::zeros(n, DType::F32, &Device::Cpu)?;
        let opt = PackedAdamW::new(vec![w.clone()], ParamsPackedAdamW::default())?;
        assert_eq!(opt.state_bytes(), 2 * (513 + 9 * 4));
        let ternary = PackedAdamW::new(
            vec![w],
            ParamsPackedAdamW {
                first: FirstMoment::Ternary,
                ..Default::default()
            },
        )?;
        assert_eq!(ternary.state_bytes(), 257 + 513 + 9 * 8);
        let mut m = Moment::new(129, Format::Signed4);
        m.write_block(0, &[-2.; BLOCK]);
        m.write_block(128, &[0.5]);
        assert_eq!(m.get(0), -2.);
        assert_eq!(m.get(128), 0.5);
        Ok(())
    }

    #[test]
    fn second_moment_preserves_positive_codes() {
        let mut v = Moment::new(3, Format::Positive4);
        v.write_block(0, &[0., 1e-12, 1.]);
        assert_eq!(v.get(0), 0.);
        assert!(v.get(1) > 0.);
        assert_eq!(v.get(2), 1.);
    }

    #[test]
    fn first_step_matches_dense_and_checkpoint_resumes() -> Result<()> {
        let init = [1f32, -2., 0.5];
        let a = Var::from_slice(&init, 3, &Device::Cpu)?;
        let b = Var::from_slice(&init, 3, &Device::Cpu)?;
        let mut dense = AdamW::new(vec![a.clone()], ParamsAdamW::default())?;
        let mut packed = PackedAdamW::new(vec![b.clone()], ParamsPackedAdamW::default())?;
        dense.backward_step(&a.sqr()?.sum_all()?)?;
        packed.backward_step(&b.sqr()?.sum_all()?)?;
        for (x, y) in a.to_vec1::<f32>()?.iter().zip(b.to_vec1::<f32>()?) {
            assert!((x - y).abs() < 1e-6);
        }
        for _ in 0..8 {
            packed.backward_step(&b.sqr()?.sum_all()?)?;
        }
        let bytes = packed.checkpoint();
        let c = Var::from_slice(&b.to_vec1::<f32>()?, 3, &Device::Cpu)?;
        let mut resumed = PackedAdamW::new(vec![c.clone()], ParamsPackedAdamW::default())?;
        resumed.restore(&bytes)?;
        assert_eq!(resumed.checkpoint(), bytes);
        assert!(resumed.restore(&bytes[..bytes.len() - 1]).is_err());
        assert_eq!(resumed.checkpoint(), bytes);
        packed.backward_step(&b.sqr()?.sum_all()?)?;
        resumed.backward_step(&c.sqr()?.sum_all()?)?;
        assert_eq!(b.to_vec1::<f32>()?, c.to_vec1::<f32>()?);
        assert_eq!(packed.checkpoint(), resumed.checkpoint());
        Ok(())
    }
}
