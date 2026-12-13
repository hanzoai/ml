//! When a fused kernel must step aside for autograd.
//!
//! The `try_*` fused kernels (hyper-connections, GDN, MoE routing, PLE, FWHT) are forward-only:
//! their outputs carry no backprop op, so a loss built through them cannot reach any variable
//! upstream. A kernel therefore declines (`Ok(None)`, and the caller runs its primitive-op
//! fallback, which is differentiable) when [`blocked`] says an input is part of a graph, or when
//! a [`live`] scope is open on this thread. Frozen inference tensors are untracked, so serving
//! keeps every fast path. Kernels over quantized weights (grouped MoE, `try_moe_shared_q4k`) are
//! reached only through a `QuantMethod`, which training wraps and feeds detached inputs.

use std::cell::Cell;

use crate::Tensor;

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Keeps fused kernels off on this thread until dropped. Scopes nest.
#[must_use = "the scope ends when the guard is dropped"]
pub struct Live(());

/// Opens a scope in which every fused kernel declines, whatever its inputs.
pub fn live() -> Live {
    DEPTH.with(|d| d.set(d.get() + 1));
    Live(())
}

impl Drop for Live {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

/// True when a fused kernel over `inputs` must decline: a [`live`] scope is open, or an input
/// is a variable or derives from one.
#[inline]
pub fn blocked(inputs: &[&Tensor]) -> bool {
    DEPTH.with(|d| d.get() > 0) || inputs.iter().any(|t| t.track_op())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Device, Var};

    #[test]
    fn variables_and_scopes_block() -> crate::Result<()> {
        let dev = Device::Cpu;
        let plain = Tensor::zeros(2, DType::F32, &dev)?;
        let var = Var::zeros(2, DType::F32, &dev)?;
        let derived = (var.as_tensor() * 2.0)?;
        assert!(!blocked(&[&plain]));
        assert!(blocked(&[&plain, var.as_tensor()]));
        assert!(blocked(&[&derived]));
        {
            let _g = live();
            let _h = live();
            assert!(blocked(&[&plain]));
        }
        assert!(!blocked(&[&plain]));
        Ok(())
    }

    #[test]
    fn fused_hyper_ops_decline_on_a_graph() -> crate::Result<()> {
        let dev = Device::Cpu;
        let x = Var::ones((1, 1, 2, 4), DType::F32, &dev)?;
        let w = Tensor::ones((2, 4), DType::F32, &dev)?;
        assert!(crate::zen6::try_hyper_rms_norm(x.as_tensor(), &w, 1e-6)?.is_none());
        Ok(())
    }
}
