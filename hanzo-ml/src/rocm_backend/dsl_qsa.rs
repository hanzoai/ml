//! ROCm/HIP DSL dispatch for `qsa_sparse_prefill` (hipGraph-capture safe, zero blocking syncs).

use super::device::RocmDevice;
use super::dsl::rocm_storage_ptr;
use super::RocmStorage;
use crate::quantized::dsl::{self, QkImpl};
use crate::{DType, Result};

impl RocmDevice {
    /// Canonical DSL `qsa_sparse_prefill`: zero-sync fused QSA sparse attention (Eager or Paged KV).
    ///
    /// Uses pinned `dsl_const_u32_slice` metadata and `alloc_dsl_float` + `dispatch_dsl_raw` so
    /// launches remain strictly hipGraph-capture safe with zero host-device synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_prefill_dsl(
        &self,
        dtype: DType,
        q: (&RocmStorage, usize),
        k: (&RocmStorage, usize),
        v: (&RocmStorage, usize),
        top_groups: (&RocmStorage, usize),
        block_table: (&RocmStorage, usize),
        sparse_n: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_stride: usize,
        blocks: usize,
        ratio: usize,
        pos_start: usize,
        kv_layout: u32,
        block_size: usize,
        x_vec: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "qsa_sparse_prefill_f32",
            DType::F16 => "qsa_sparse_prefill_f16",
            DType::BF16 => "qsa_sparse_prefill_bf16",
            other => crate::bail!("rocm qsa_sparse_prefill_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(heads * sparse_n * head_dim, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            sparse_n as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            kv_stride as u32,
            blocks as u32,
            ratio as u32,
            pos_start as u32,
            kv_layout,
            block_size as u32,
            x_vec as u32,
        ])?;
        let qp = rocm_storage_ptr(q.0, q.1, dtype)?;
        let kp = rocm_storage_ptr(k.0, k.1, dtype)?;
        let vp = rocm_storage_ptr(v.0, v.1, dtype)?;
        let tgp = rocm_storage_ptr(top_groups.0, top_groups.1, DType::U32)?;
        let btp = rocm_storage_ptr(block_table.0, block_table.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[qp, kp, vp, tgp, btp, op, dims.as_ptr()],
                (heads as u32, sparse_n as u32, 1),
                (64, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, sparse_n, heads);
        Ok(out)
    }
}
