//! Native Apple Silicon Metal tiled `simdgroup_float8x8` prefill GEMM dispatch for
//! `PQ2_0` and `PTQ1_0` (`M > 4`, `F32` / `F16` / `BF16` activations).

use super::QMetalStorage;
use crate::backend::BackendStorage;
use crate::quantized::dsl::{self, QkImpl};
use crate::{DType, MetalError, MetalStorage, Result, Shape};
use hanzo_metal_kernels::{GgmlDType, TernaryPrefillDType};
use std::sync::atomic::{AtomicU8, Ordering};

const UNSET: u8 = u8::MAX;
static STEEL_PREFILL_ENABLED: AtomicU8 = AtomicU8::new(UNSET);

/// Minimum token count `M` routed to the tiled `simdgroup_float8x8` `PQ2_0` / `PTQ1_0` Metal
/// prefill kernel (`M > 4`, i.e. `M >= 5`).
pub const METAL_PQ2_PREFILL_MIN_M: usize = 5;

/// Whether the native Steel `simdgroup_float8x8` Metal prefill path is enabled (default `true`;
/// disable via `ML_METAL_PQ2_STEEL=0` or `set_metal_pq2_steel_prefill(false)` for A/B testing).
pub fn metal_pq2_steel_prefill_enabled() -> bool {
    match STEEL_PREFILL_ENABLED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = !matches!(
                crate::ml_env_var("ML_METAL_PQ2_STEEL", "HANZO_METAL_PQ2_STEEL").as_deref(),
                Ok("0") | Ok("false") | Ok("off")
            );
            STEEL_PREFILL_ENABLED.store(u8::from(on), Ordering::Relaxed);
            on
        }
    }
}

/// Override the native Steel `simdgroup_float8x8` Metal prefill toggle in-process (for A/B tests).
pub fn set_metal_pq2_steel_prefill(enabled: bool) {
    STEEL_PREFILL_ENABLED.store(u8::from(enabled), Ordering::Relaxed);
}

impl QMetalStorage {
    /// Dispatch the zero-materialization native Metal `simdgroup_float8x8` tiled prefill GEMM
    /// for `PQ2_0` / `PTQ1_0` weights (`[N, K]`) against contiguous `F32`/`F16`/`BF16` activations
    /// (`[..., M_batch, K]`, flattened to `[m_total, K]`).
    ///
    /// Returns `Ok(Some((dst_storage, dst_shape)))` when dispatched, or `Ok(None)` to fall back to
    /// the existing batched-matvec / DSL / legacy `kernel_mul_mm` path.
    pub(super) fn try_dispatch_pq2_ptq1_prefill(
        &self,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &crate::Layout,
        kdtype: GgmlDType,
    ) -> Result<Option<(MetalStorage, Shape)>> {
        if !metal_pq2_steel_prefill_enabled() {
            return Ok(None);
        }
        if !matches!(kdtype, GgmlDType::PQ2_0 | GgmlDType::PTQ1_0) || self_shape.rank() != 2 {
            return Ok(None);
        }
        let act_dtype = match storage.dtype() {
            DType::F32 => TernaryPrefillDType::F32,
            DType::F16 => TernaryPrefillDType::F16,
            DType::BF16 => TernaryPrefillDType::BF16,
            _ => return Ok(None),
        };

        // Honor explicit `ML_PQ2_IMPL=dsl` / `ML_PQ2_PREFILL_IMPL=dsl` (and `PTQ1`) overrides when
        // the activation dtype is supported by the CubeCL DSL path (`F32` / `BF16`).
        let explicit_dsl = match kdtype {
            GgmlDType::PQ2_0 => dsl::pq2_prefill_explicit_dsl(),
            GgmlDType::PTQ1_0 => dsl::ptq1_prefill_explicit_dsl(),
            _ => false,
        };
        if explicit_dsl && storage.dtype() != DType::F16 {
            return Ok(None);
        }

        let src_shape = layout.shape();
        let (n, k) = self_shape.dims2()?;
        let last_k = src_shape.dims()[src_shape.rank() - 1];
        if last_k != k || k == 0 || !k.is_multiple_of(128) || n == 0 {
            return Ok(None);
        }
        let m_total: usize = src_shape.dims()[..src_shape.rank() - 1].iter().product();
        if m_total < METAL_PQ2_PREFILL_MIN_M {
            return Ok(None);
        }

        let block_bytes = match kdtype {
            GgmlDType::PQ2_0 => 34usize,
            GgmlDType::PTQ1_0 => 28usize,
            _ => unreachable!(),
        };
        let min_weight_bytes = n * (k / 128) * block_bytes;
        if self.buffer.length() < min_weight_bytes {
            return Ok(None);
        }

        let mut dst_dims = src_shape.dims().to_vec();
        dst_dims[src_shape.rank() - 1] = n;
        let dst_shape = Shape::from(dst_dims);
        let out_dtype = storage.dtype();
        let device = storage.device().clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(dst_shape.elem_count(), out_dtype)
            .with_label("qmatmul_pq2_prefill")
            .build()?;

        let x_offset = layout.start_offset() * out_dtype.size_in_bytes();
        let kernel_name = {
            let encoder = device.command_encoder()?;
            hanzo_metal_kernels::call_pq2_ptq1_prefill_mm(
                device.device(),
                &encoder,
                device.kernels(),
                kdtype,
                act_dtype,
                m_total,
                n,
                k,
                &self.buffer,
                0,
                storage.buffer(),
                x_offset,
                &dst,
                0,
            )
            .map_err(MetalError::from)?
        };
        dsl::note_dispatch(QkImpl::Legacy, kernel_name, n, k);

        let dst_storage = MetalStorage::new(dst, device, dst_shape.elem_count(), out_dtype);
        Ok(Some((dst_storage, dst_shape)))
    }
}
