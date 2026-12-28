//! Differentiable recurrent building blocks. Inputs are already selected,
//! causal rows for one head. These unfused ops preserve device placement.
use crate::{DType, Result, Tensor};

/// One decode query [1,D], two nonempty key banks [N,D], values [N,V].
/// Each bank may have a different N. Both contribute to one normalizer.
/// This correctness path concatenates selected rows, never the full KV cache.
pub fn attend(
    q: &Tensor,
    global: (&Tensor, &Tensor),
    local: (&Tensor, &Tensor),
    scale: f64,
) -> Result<Tensor> {
    let (gk, gv) = global;
    let (lk, lv) = local;
    let (n, d) = q.dims2()?;
    let (g, w) = gv.dims2()?;
    let (l, v) = lv.dims2()?;
    if n != 1
        || d == 0
        || w == 0
        || g == 0
        || l == 0
        || w != v
        || gk.dims2()? != (g, d)
        || lk.dims2()? != (l, d)
        || !scale.is_finite()
        || scale <= 0.
    {
        crate::bail!("invalid recurrent attention shapes or scale")
    }
    let k = Tensor::cat(&[gk, lk], 0)?.to_dtype(DType::F32)?;
    let values = Tensor::cat(&[gv, lv], 0)?.to_dtype(DType::F32)?;
    let scores = q.to_dtype(DType::F32)?.matmul(&k.t()?)?.affine(scale, 0.)?;
    let weights = scores.broadcast_sub(&scores.max_keepdim(1)?)?.exp()?;
    weights
        .broadcast_div(&weights.sum_keepdim(1)?)?
        .matmul(&values)?
        .to_dtype(q.dtype())
}

/// Token rows [N,H], one projection [H] and bias [1] per extra pass.
/// Return the blended state and the [N,1] gate for monitoring.
pub fn blend(
    x: &Tensor,
    y: &Tensor,
    projection: &Tensor,
    bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (n, h) = x.dims2()?;
    if h == 0 || n == 0 || x.dims() != y.dims() || projection.dims() != [h] || bias.dims() != [1] {
        crate::bail!("invalid recurrent gate shapes")
    }
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let rms = x.sqr()?.mean_keepdim(1)?.affine(1., 1e-6)?.sqrt()?;
    let score = x
        .broadcast_div(&rms)?
        .broadcast_mul(&projection.to_dtype(DType::F32)?)?
        .sum_keepdim(1)?
        .broadcast_add(&bias.to_dtype(DType::F32)?)?;
    let gate = score.affine(0.5, 0.)?.tanh()?.affine(0.5, 0.5)?;
    let delta = y.to_dtype(DType::F32)?.sub(&x)?;
    Ok((x.add(&delta.broadcast_mul(&gate)?)?.to_dtype(dtype)?, gate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Var};
    #[test]
    fn joint_normalizer() -> Result<()> {
        let d = &Device::Cpu;
        let q = Tensor::new(&[[1f32]], d)?;
        let k = Tensor::new(&[[1f32], [1.]], d)?;
        let v = Tensor::new(&[[4f32], [7.]], d)?;
        let out = attend(&q, (&q, &q), (&k, &v), 1.)?;
        assert!((out.to_vec2::<f32>()?[0][0] - 4.).abs() < 1e-5);
        Ok(())
    }
    #[test]
    fn gate_gradients() -> Result<()> {
        let d = &Device::Cpu;
        let x = Tensor::new(&[[1f32], [-1.]], d)?;
        let y = Tensor::new(&[[3f32], [3.]], d)?;
        let p = Var::from_slice(&[0f32], 1, d)?;
        let b = Var::from_slice(&[0f32], 1, d)?;
        let (z, _) = blend(&x, &y, &p, &b)?;
        assert_eq!(z.to_vec2::<f32>()?, vec![vec![2.], vec![1.]]);
        let grads = z.sum_all()?.backward()?;
        assert!((grads.get(&p).unwrap().to_vec1::<f32>()?[0] + 0.5).abs() < 1e-5);
        assert!((grads.get(&b).unwrap().to_vec1::<f32>()?[0] - 1.5).abs() < 1e-5);
        Ok(())
    }
}
