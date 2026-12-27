//! CPU numerical reference for recurrent decode. Never dispatch this from device
//! tensors: the caller supplies only selected rows. One query head per call.
//! The two banks may intentionally contain the same absolute token position.

#[derive(Debug, PartialEq, Eq)]
pub enum LoopError {
    Shape,
    NonFinite,
    Empty,
}

/// One softmax over both banks, with online maximum rescaling. No materialized
/// logits, no per-bank normalization. Caller supplies causal, unmasked rows.
pub fn joint_attention<'a>(
    query: &[f32],
    scale: f32,
    global: impl Iterator<Item = (&'a [f32], &'a [f32])>,
    local: impl Iterator<Item = (&'a [f32], &'a [f32])>,
    out: &mut [f32],
) -> Result<(), LoopError> {
    if query.is_empty() || out.is_empty() || !scale.is_finite() || scale <= 0.0 {
        return Err(LoopError::Shape);
    }
    let mut peak = f64::NEG_INFINITY;
    let mut mass = 0.0;
    let mut acc = vec![0f64; out.len()];
    for (k, v) in global.chain(local) {
        if k.len() != query.len() || v.len() != out.len() {
            return Err(LoopError::Shape);
        }
        let score = query
            .iter()
            .zip(k)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
            * f64::from(scale);
        if !score.is_finite() || !v.iter().all(|x| x.is_finite()) {
            return Err(LoopError::NonFinite);
        }
        let m = peak.max(score);
        let old = (peak - m).exp();
        let new = (score - m).exp();
        for (a, &x) in acc.iter_mut().zip(v) {
            *a = *a * old + new * f64::from(x)
        }
        mass = mass * old + new;
        peak = m;
    }
    if mass == 0.0 {
        return Err(LoopError::Empty);
    }
    for (y, a) in out.iter_mut().zip(acc) {
        *y = (a / mass) as f32
    }
    Ok(())
}

/// Blend one token stream with its candidate using a pass-specific projection
/// of the RMS-normalized input. Returns the gate for calibration telemetry.
pub fn token_gate(
    input: &[f32],
    candidate: &[f32],
    projection: &[f32],
    bias: f32,
    out: &mut [f32],
) -> Result<f32, LoopError> {
    if input.is_empty()
        || [candidate.len(), projection.len(), out.len()]
            .iter()
            .any(|&n| n != input.len())
    {
        return Err(LoopError::Shape);
    }
    if !bias.is_finite()
        || !input
            .iter()
            .chain(candidate)
            .chain(projection)
            .all(|x| x.is_finite())
    {
        return Err(LoopError::NonFinite);
    }
    let rms = (input.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / input.len() as f64
        + 1e-6)
        .sqrt();
    let logit = f64::from(bias)
        + input
            .iter()
            .zip(projection)
            .map(|(&x, &w)| f64::from(x) * f64::from(w))
            .sum::<f64>()
            / rms;
    let g = 1.0 / (1.0 + (-logit).exp());
    for ((z, &x), &y) in out.iter_mut().zip(input).zip(candidate) {
        *z = ((1.0 - g) * f64::from(x) + g * f64::from(y)) as f32
    }
    Ok(g as f32)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unequal_banks() {
        let mut y = [0.];
        let a = (&[0.][..], &[1.][..]);
        let b = (&[2f32.ln()][..], &[5.][..]);
        joint_attention(&[1.], 1., [a, a].into_iter(), [b].into_iter(), &mut y).unwrap();
        assert!((y[0] - 3.).abs() < 1e-5);
    }
    #[test]
    fn extreme_scores() {
        let mut y = [0.];
        let a = (&[10000.][..], &[7.][..]);
        joint_attention(&[10000.], 1., [a].into_iter(), std::iter::empty(), &mut y).unwrap();
        assert_eq!(y, [7.])
    }
    #[test]
    fn bad_rows() {
        let mut y = [9.];
        assert_eq!(
            joint_attention(&[1.], 1., std::iter::empty(), std::iter::empty(), &mut y),
            Err(LoopError::Empty)
        );
        assert_eq!(
            token_gate(&[1.], &[f32::NAN], &[1.], 0., &mut y),
            Err(LoopError::NonFinite)
        );
        assert_eq!(y, [9.])
    }
    #[test]
    fn conditioned() {
        let mut y = [0.];
        for x in [-1., 0., 1.] {
            let g = token_gate(&[x], &[3.], &[2.], 0., &mut y).unwrap();
            assert_eq!(g.partial_cmp(&0.5), x.partial_cmp(&0.));
            if x == 0. {
                assert_eq!(y, [1.5])
            }
        }
    }
}
