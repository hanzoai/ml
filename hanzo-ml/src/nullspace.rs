//! Differentiable Null-Space Orthogonal Projection (`project_nullspace`).
//!
//! Projects a candidate weight or gradient delta `Δ ∈ R^{[..., m, n]}` orthogonally onto the
//! null space of an orthonormal anchor basis `U`:
//!
//! - [`NullspaceSide::Right`] (`U ∈ R^{n × r}` or `R^{[..., n, r]}`):
//!   `Δ_proj = Δ - (Δ U) U^T`  satisfying `Δ_proj U = 0`.
//! - [`NullspaceSide::Left`] (`U ∈ R^{m × r}` or `R^{[..., m, r]}`):
//!   `Δ_proj = Δ - U (U^T Δ)`  satisfying `U^T Δ_proj = 0`.
//!
//! Implemented using pure backend-independent `Tensor` matrix operations (`matmul`, `t`, `sub`)
//! that execute natively on CPU and GPU backends with exact reverse-mode autograd into both
//! `delta` and `basis`.

use crate::{Result, Shape, Tensor};

/// Side on which the orthonormal anchor basis `U` acts in [`project_nullspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NullspaceSide {
    /// Right projection: `Δ_proj = Δ - (Δ U) U^T` with `Δ: [..., m, n]` and `U: [n, r]` or `[..., n, r]`.
    Right,
    /// Left projection: `Δ_proj = Δ - U (U^T Δ)` with `Δ: [..., m, n]` and `U: [m, r]` or `[..., m, r]`.
    Left,
}

/// Exact analytical reverse-mode gradients for [`project_nullspace`].
#[derive(Clone, Debug)]
pub struct NullspaceGrads {
    /// Gradient w.r.t. `delta`, same shape as `delta`.
    pub d_delta: Tensor,
    /// Gradient w.r.t. `basis`, same shape as `basis`.
    pub d_basis: Tensor,
}

struct ValidatedShapes {
    batch_dims: Vec<usize>,
    m: usize,
    n: usize,
    r: usize,
    shared_basis: bool,
}

fn validate_nullspace_inputs(
    op: &str,
    delta: &Tensor,
    basis: &Tensor,
    side: NullspaceSide,
) -> Result<ValidatedShapes> {
    if delta.rank() < 2 {
        crate::bail!(
            "{op}: delta must have rank >= 2 ([..., m, n]), got shape {:?}",
            delta.dims()
        );
    }
    if !delta.dtype().is_float() {
        crate::bail!(
            "{op}: delta must have a floating-point dtype, got {:?}",
            delta.dtype()
        );
    }
    if basis.dtype() != delta.dtype() {
        crate::bail!(
            "{op}: dtype mismatch between delta ({:?}) and basis ({:?})",
            delta.dtype(),
            basis.dtype()
        );
    }
    if !delta.device().same_device(basis.device()) {
        crate::bail!(
            "{op}: device mismatch between delta ({:?}) and basis ({:?})",
            delta.device(),
            basis.device()
        );
    }
    if basis.rank() != 2 && basis.rank() != delta.rank() {
        crate::bail!(
            "{op}: basis must have rank 2 or match delta rank {}, got shape {:?}",
            delta.rank(),
            basis.dims()
        );
    }

    let d_dims = delta.dims();
    let d_rank = d_dims.len();
    let batch_dims = d_dims[..d_rank - 2].to_vec();
    let m = d_dims[d_rank - 2];
    let n = d_dims[d_rank - 1];

    let b_dims = basis.dims();
    let b_rank = b_dims.len();
    let shared_basis = b_rank == 2 && d_rank > 2;
    if !shared_basis && b_dims[..b_rank - 2] != batch_dims[..] {
        crate::bail!(
            "{op}: leading batch dims mismatch between delta {:?} and basis {:?}",
            d_dims,
            b_dims
        );
    }

    let u_rows = b_dims[b_rank - 2];
    let r = b_dims[b_rank - 1];
    let expected_rows = match side {
        NullspaceSide::Right => n,
        NullspaceSide::Left => m,
    };
    if u_rows != expected_rows {
        crate::bail!(
            "{op}: basis row dim {u_rows} does not match expected dim {expected_rows} for {side:?} projection (delta={d_dims:?}, basis={b_dims:?})"
        );
    }
    if r > expected_rows {
        crate::bail!(
            "{op}: anchor rank r={r} cannot exceed ambient dimension {expected_rows} for orthonormal basis"
        );
    }

    Ok(ValidatedShapes {
        batch_dims,
        m,
        n,
        r,
        shared_basis,
    })
}

/// Orthogonally project `delta` (`[..., m, n]`) onto the null space of orthonormal anchor basis
/// `basis` (`U`).
///
/// - [`NullspaceSide::Right`]: `Δ_proj = Δ - (Δ U) U^T`, where `U` has shape `[n, r]` (shared
///   across all leading batch dimensions) or `[..., n, r]` (per-batch).
/// - [`NullspaceSide::Left`]: `Δ_proj = Δ - U (U^T Δ)`, where `U` has shape `[m, r]` (shared) or
///   `[..., m, r]` (per-batch).
///
/// Edge cases:
/// - `r == 0`: returns `delta` unchanged (exact identity map with exact gradient `d_delta = d_out`).
/// - `r == n` (Right) / `r == m` (Left): full-rank orthonormal basis projects `delta` to zero.
///
/// Executes purely via backend-independent `Tensor` ops and participates directly in `hanzo-ml`'s
/// autograd graph for both `delta` and `basis`.
pub fn project_nullspace(delta: &Tensor, basis: &Tensor, side: NullspaceSide) -> Result<Tensor> {
    let info = validate_nullspace_inputs("project_nullspace", delta, basis, side)?;
    if info.r == 0 || delta.elem_count() == 0 {
        return Ok(delta.clone());
    }

    let delta_c = delta.contiguous()?;
    let basis_c = basis.contiguous()?;

    match side {
        NullspaceSide::Right => {
            if info.shared_basis {
                let batch_total: usize = info.batch_dims.iter().product();
                let d_2d = delta_c.reshape((batch_total * info.m, info.n))?;
                let du = d_2d.matmul(&basis_c)?;
                let proj_2d = du.matmul(&basis_c.t()?)?;
                let proj = proj_2d.reshape(delta.shape())?;
                delta_c.sub(&proj)
            } else {
                let du = delta_c.matmul(&basis_c)?;
                let proj = du.matmul(&basis_c.t()?)?;
                delta_c.sub(&proj)
            }
        }
        NullspaceSide::Left => {
            let u = if info.shared_basis {
                let mut target = info.batch_dims.clone();
                target.push(info.m);
                target.push(info.r);
                basis_c.broadcast_as(Shape::from(target))?.contiguous()?
            } else {
                basis_c
            };
            let ut_d = u.t()?.matmul(&delta_c)?;
            let proj = u.matmul(&ut_d)?;
            delta_c.sub(&proj)
        }
    }
}

/// Convenience wrapper for right-side null-space projection `Δ - (Δ U) U^T`.
pub fn project_nullspace_right(delta: &Tensor, basis: &Tensor) -> Result<Tensor> {
    project_nullspace(delta, basis, NullspaceSide::Right)
}

/// Convenience wrapper for left-side null-space projection `Δ - U (U^T Δ)`.
pub fn project_nullspace_left(delta: &Tensor, basis: &Tensor) -> Result<Tensor> {
    project_nullspace(delta, basis, NullspaceSide::Left)
}

/// Standalone exact analytical reverse-mode adjoint for [`project_nullspace`].
///
/// Given upstream gradient `d_out` (`[..., m, n]`):
/// - Right (`Δ - Δ U U^T`):
///   - `d_delta = d_out - (d_out U) U^T`
///   - `d_basis = -(Δ^T (d_out U) + d_out^T (Δ U))` (summed over batch dims when `U` is shared 2D)
/// - Left (`Δ - U U^T Δ`):
///   - `d_delta = d_out - U (U^T d_out)`
///   - `d_basis = -(d_out (Δ^T U) + Δ (d_out^T U))` (summed over batch dims when `U` is shared 2D)
pub fn project_nullspace_bwd(
    delta: &Tensor,
    basis: &Tensor,
    d_out: &Tensor,
    side: NullspaceSide,
) -> Result<NullspaceGrads> {
    let info = validate_nullspace_inputs("project_nullspace_bwd", delta, basis, side)?;
    if d_out.dims() != delta.dims() {
        crate::bail!(
            "project_nullspace_bwd: d_out shape {:?} does not match delta shape {:?}",
            d_out.dims(),
            delta.dims()
        );
    }
    if d_out.dtype() != delta.dtype() || !d_out.device().same_device(delta.device()) {
        crate::bail!("project_nullspace_bwd: d_out dtype/device must match delta");
    }

    let delta_d = delta.detach().contiguous()?;
    let basis_d = basis.detach().contiguous()?;
    let d_out_d = d_out.detach().contiguous()?;

    if info.r == 0 || delta.elem_count() == 0 {
        return Ok(NullspaceGrads {
            d_delta: d_out_d,
            d_basis: basis_d.zeros_like()?,
        });
    }

    let d_delta = project_nullspace(&d_out_d, &basis_d, side)?;
    let d_basis = match side {
        NullspaceSide::Right => {
            if info.shared_basis {
                let batch_total: usize = info.batch_dims.iter().product();
                let d_2d = delta_d.reshape((batch_total * info.m, info.n))?;
                let g_2d = d_out_d.reshape((batch_total * info.m, info.n))?;
                let du = d_2d.matmul(&basis_d)?;
                let gu = g_2d.matmul(&basis_d)?;
                let term1 = d_2d.t()?.matmul(&gu)?;
                let term2 = g_2d.t()?.matmul(&du)?;
                (term1 + term2)?.neg()?
            } else {
                let du = delta_d.matmul(&basis_d)?;
                let gu = d_out_d.matmul(&basis_d)?;
                let term1 = delta_d.t()?.matmul(&gu)?;
                let term2 = d_out_d.t()?.matmul(&du)?;
                (term1 + term2)?.neg()?
            }
        }
        NullspaceSide::Left => {
            let u = if info.shared_basis {
                let mut target = info.batch_dims.clone();
                target.push(info.m);
                target.push(info.r);
                basis_d.broadcast_as(Shape::from(target))?.contiguous()?
            } else {
                basis_d
            };
            let dtu = delta_d.t()?.matmul(&u)?;
            let gtu = d_out_d.t()?.matmul(&u)?;
            let term1 = d_out_d.matmul(&dtu)?;
            let term2 = delta_d.matmul(&gtu)?;
            let raw = (term1 + term2)?.neg()?;
            if info.shared_basis {
                let sum_dims: Vec<usize> = (0..info.batch_dims.len()).collect();
                raw.sum(sum_dims.as_slice())?
            } else {
                raw
            }
        }
    };

    Ok(NullspaceGrads { d_delta, d_basis })
}
