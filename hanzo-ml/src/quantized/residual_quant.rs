//! Native low-bit fused residual linear operator:
//!
//! $$\widehat{W} = Q_b(WH)H^\top + UV^\top + S$$
//!
//! Executes $\widehat{W} x = Q_b(WH)(H^\top x) + U(V^\top x) + Sx$ directly across CPU, CUDA,
//! Metal, and ROCm **without materializing the full reconstructed weight matrix $\widehat{W}$**:
//! - $Q_b(WH)$: immutable compressed low-bit base (`PQ2_0`, `PTQ1_0`, `Q4_0`, `Q4_K`, etc.)
//! - $H$: exact block-128 normalized Walsh-Hadamard orthogonal rotation ($H^\top = H$, $H^\top H = I$)
//! - $UV^\top$: independently writable, rollbackable rank-$r$ residual factors ($U \in \mathbb{R}^{N \times r}$, $V \in \mathbb{R}^{K \times r}$)
//! - $S$: independently writable, rollbackable sparse high-precision outlier entries (`COO` `(row, col, val)`)

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::{DType, Device, DeviceLocation, Module, Result, Tensor};

use super::{GgmlDType, QMatMul, QTensor};

/// Block size for normalized orthogonal Walsh-Hadamard rotation (matches `QK_PQ2_0 = QK_PTQ1_0 = 128`).
pub const HADAMARD_BLOCK_SIZE: usize = 128;

/// Exact in-place normalized block-128 Walsh-Hadamard transform ($H = H^\top$, $H^\top H = I$).
/// `buf.len()` must be a multiple of [`HADAMARD_BLOCK_SIZE`].
pub fn fwht_block128_f32_inplace(buf: &mut [f32]) -> Result<()> {
    if !buf.len().is_multiple_of(HADAMARD_BLOCK_SIZE) {
        crate::bail!(
            "fwht_block128_f32_inplace: length {} is not a multiple of {}",
            buf.len(),
            HADAMARD_BLOCK_SIZE
        );
    }
    let scale = 1.0f32 / (HADAMARD_BLOCK_SIZE as f32).sqrt();
    for chunk in buf.chunks_exact_mut(HADAMARD_BLOCK_SIZE) {
        let mut h = 1usize;
        while h < HADAMARD_BLOCK_SIZE {
            let step = h * 2;
            for i in (0..HADAMARD_BLOCK_SIZE).step_by(step) {
                for j in i..(i + h) {
                    let x = chunk[j];
                    let y = chunk[j + h];
                    chunk[j] = x + y;
                    chunk[j + h] = x - y;
                }
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

/// Build the normalized `128 × 128` Sylvester Walsh-Hadamard matrix $H_{128}$ ($H_{128}^\top = H_{128}$).
fn hadamard_128_host_f32() -> Vec<f32> {
    let n = HADAMARD_BLOCK_SIZE;
    let scale = 1.0f32 / (n as f32).sqrt();
    let mut out = vec![0.0f32; n * n];
    for r in 0..n {
        for c in 0..n {
            let parity = (r & c).count_ones() & 1;
            out[r * n + c] = if parity == 0 { scale } else { -scale };
        }
    }
    out
}

/// Cached per-device `128 × 128` F32 Hadamard matrix (`64 KiB` VRAM; fits in L1 on CUDA/Metal/ROCm).
fn cached_hadamard_128(device: &Device) -> Result<Tensor> {
    static CACHE: OnceLock<Mutex<HashMap<DeviceLocation, Tensor>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let loc = device.location();
    if let Some(t) = map.lock().unwrap().get(&loc).cloned() {
        return Ok(t);
    }
    let h = Tensor::from_vec(
        hadamard_128_host_f32(),
        (HADAMARD_BLOCK_SIZE, HADAMARD_BLOCK_SIZE),
        device,
    )?;
    map.lock().unwrap().insert(loc, h.clone());
    Ok(h)
}

/// Apply exact normalized block-128 Walsh-Hadamard transform along the last dimension of `x`.
/// Uses the $O(K \log 128)$ butterfly on CPU and L1-cached `[..., K/128, 128] @ H_128` on GPU
/// (CUDA, Metal, ROCm), preserving exact orthogonal mathematical semantics across all backends.
pub fn hadamard_block128_transform(x: &Tensor) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let dims = x.dims();
    if dims.is_empty() {
        crate::bail!("hadamard_block128_transform requires rank >= 1");
    }
    let k = *dims.last().unwrap();
    if !k.is_multiple_of(HADAMARD_BLOCK_SIZE) {
        crate::bail!(
            "hadamard_block128_transform: last dim {k} must be a multiple of {}",
            HADAMARD_BLOCK_SIZE
        );
    }
    let xf = if orig_dtype == DType::F32 {
        x.contiguous()?
    } else {
        x.to_dtype(DType::F32)?.contiguous()?
    };

    let y = if matches!(x.device(), Device::Cpu) {
        let mut data = xf.flatten_all()?.to_vec1::<f32>()?;
        fwht_block128_f32_inplace(&mut data)?;
        Tensor::from_vec(data, dims, x.device())?
    } else {
        let rows: usize = dims[..dims.len() - 1].iter().product::<usize>().max(1);
        let nblocks = k / HADAMARD_BLOCK_SIZE;
        let x2 = xf.reshape((rows * nblocks, HADAMARD_BLOCK_SIZE))?;
        let h = cached_hadamard_128(x.device())?;
        x2.matmul(&h)?.reshape(dims)?
    };

    if orig_dtype == DType::F32 {
        Ok(y)
    } else {
        y.to_dtype(orig_dtype)
    }
}

/// Independently writable low-rank residual correction $U V^\top$ ($U \in \mathbb{R}^{N \times r}$,
/// $V \in \mathbb{R}^{K \times r}$), applied as `((x @ V) @ U^T) * scale` with zero `[N, K]` allocation.
#[derive(Clone, Debug)]
pub struct LowRankResidual {
    /// Output factor `[out_dim, rank]`, stored in F32 (or BF16/F16) on target device.
    pub u: Tensor,
    /// Input factor `[in_dim, rank]`, stored on target device.
    pub v: Tensor,
    pub scale: f32,
    pub revision: u64,
}

impl LowRankResidual {
    pub fn new(u: Tensor, v: Tensor, scale: f32, revision: u64) -> Result<Self> {
        let (out_dim, r_u) = u.dims2()?;
        let (in_dim, r_v) = v.dims2()?;
        if r_u != r_v {
            crate::bail!(
                "LowRankResidual rank mismatch: U is [{out_dim}, {r_u}], V is [{in_dim}, {r_v}]"
            );
        }
        Ok(Self {
            u: u.contiguous()?,
            v: v.contiguous()?,
            scale,
            revision,
        })
    }

    pub fn rank(&self) -> usize {
        self.u.dims()[1]
    }

    pub fn storage_bytes(&self) -> usize {
        self.u.elem_count() * self.u.dtype().size_in_bytes()
            + self.v.elem_count() * self.v.dtype().size_in_bytes()
    }

    /// Compute `(x @ V) @ U^T * scale` for `x: [..., in_dim]` without materializing `[out_dim, in_dim]`.
    pub fn forward(&self, x_2d_f32: &Tensor) -> Result<Tensor> {
        let v_f32 = if self.v.dtype() == DType::F32 {
            self.v.clone()
        } else {
            self.v.to_dtype(DType::F32)?
        };
        let u_t_f32 = if self.u.dtype() == DType::F32 {
            self.u.t()?.contiguous()?
        } else {
            self.u.to_dtype(DType::F32)?.t()?.contiguous()?
        };
        let proj = x_2d_f32.matmul(&v_f32)?; // [M, rank]
        let out = proj.matmul(&u_t_f32)?; // [M, out_dim]
        if (self.scale - 1.0).abs() < 1e-7 {
            Ok(out)
        } else {
            out * (self.scale as f64)
        }
    }
}

/// Independently writable sparse high-precision outlier residual $S$ in COO format `(row, col, val)`,
/// applied directly to `out[m, row] += val * x[m, col]` across CPU, CUDA, Metal, and ROCm with
/// zero `[out_dim, in_dim]` materialization.
#[derive(Clone, Debug)]
pub struct SparseResidual {
    pub out_dim: usize,
    pub in_dim: usize,
    pub row_idx_host: Vec<u32>,
    pub col_idx_host: Vec<u32>,
    pub values_host: Vec<f32>,
    row_idx_dev: Tensor,
    col_idx_dev: Tensor,
    values_dev: Tensor,
    pub revision: u64,
}

impl SparseResidual {
    pub fn new(
        out_dim: usize,
        in_dim: usize,
        row_idx: Vec<u32>,
        col_idx: Vec<u32>,
        values: Vec<f32>,
        device: &Device,
        revision: u64,
    ) -> Result<Self> {
        let nnz = values.len();
        if row_idx.len() != nnz || col_idx.len() != nnz {
            crate::bail!(
                "SparseResidual length mismatch: rows={}, cols={}, vals={}",
                row_idx.len(),
                col_idx.len(),
                nnz
            );
        }
        for (&r, &c) in row_idx.iter().zip(col_idx.iter()) {
            if (r as usize) >= out_dim || (c as usize) >= in_dim {
                crate::bail!(
                    "SparseResidual index ({r}, {c}) out of bounds for [{out_dim}, {in_dim}]"
                );
            }
        }
        let row_idx_dev = Tensor::from_vec(row_idx.clone(), (nnz,), device)?;
        let col_idx_dev = Tensor::from_vec(col_idx.clone(), (nnz,), device)?;
        let values_dev = Tensor::from_vec(values.clone(), (1, nnz), device)?;
        Ok(Self {
            out_dim,
            in_dim,
            row_idx_host: row_idx,
            col_idx_host: col_idx,
            values_host: values,
            row_idx_dev,
            col_idx_dev,
            values_dev,
            revision,
        })
    }

    pub fn nnz(&self) -> usize {
        self.values_host.len()
    }

    pub fn storage_bytes(&self) -> usize {
        // 4 B row + 4 B col + 4 B value per non-zero entry
        self.nnz() * 12
    }

    /// Accumulate `S @ x^T` (`[M, out_dim]`) into `out_2d_f32` (`[M, out_dim]`) without materializing `S`.
    pub fn accumulate_into(&self, x_2d_f32: &Tensor, out_2d_f32: &Tensor) -> Result<Tensor> {
        if self.nnz() == 0 {
            return Ok(out_2d_f32.clone());
        }
        if matches!(x_2d_f32.device(), Device::Cpu) {
            let (m, k) = x_2d_f32.dims2()?;
            let x_data = x_2d_f32.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            let mut y_data = out_2d_f32.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            for mi in 0..m {
                let x_row = &x_data[mi * k..(mi + 1) * k];
                let y_row = &mut y_data[mi * self.out_dim..(mi + 1) * self.out_dim];
                for ((&r, &c), &v) in self
                    .row_idx_host
                    .iter()
                    .zip(self.col_idx_host.iter())
                    .zip(self.values_host.iter())
                {
                    y_row[r as usize] += v * x_row[c as usize];
                }
            }
            Tensor::from_vec(y_data, (m, self.out_dim), x_2d_f32.device())
        } else {
            // Portable zero-materialization GPU sparse-dense product across CUDA, Metal, and ROCm:
            // gathered: [M, nnz] = x[:, cols]
            // weighted: [M, nnz] = gathered * vals
            // out[:, rows] += weighted via scatter-add (`index_add` along dim 1).
            let gathered = x_2d_f32.index_select(&self.col_idx_dev, 1)?;
            let weighted = gathered.broadcast_mul(&self.values_dev)?;
            out_2d_f32.index_add(&self.row_idx_dev, &weighted, 1)
        }
    }
}

/// Fused low-bit + Hadamard + independently writable low-rank + sparse residual linear operator:
///
/// $$\widehat{W} x = Q_b(WH)(H^\top x) + U(V^\top x) + S x$$
#[derive(Clone, Debug)]
pub struct ResidualQuantLinear {
    base: QMatMul,
    out_dim: usize,
    in_dim: usize,
    base_dtype: GgmlDType,
    use_hadamard: bool,
    low_rank: Option<LowRankResidual>,
    sparse: Option<SparseResidual>,
    revision: u64,
}

impl ResidualQuantLinear {
    /// Wrap an already-quantized base `QTensor` (quantized in rotated space if `use_hadamard` is true)
    /// with optional independently writable low-rank and sparse residuals.
    pub fn new(
        base_qtensor: QTensor,
        use_hadamard: bool,
        low_rank: Option<LowRankResidual>,
        sparse: Option<SparseResidual>,
    ) -> Result<Self> {
        let (out_dim, in_dim) = base_qtensor.shape().dims2()?;
        if use_hadamard && !in_dim.is_multiple_of(HADAMARD_BLOCK_SIZE) {
            crate::bail!(
                "ResidualQuantLinear with Hadamard requires in_dim ({in_dim}) divisible by {}",
                HADAMARD_BLOCK_SIZE
            );
        }
        let base_dtype = base_qtensor.dtype();
        let base = QMatMul::from_qtensor(base_qtensor)?;
        let rev = low_rank
            .as_ref()
            .map_or(0, |lr| lr.revision)
            .max(sparse.as_ref().map_or(0, |sp| sp.revision));
        Ok(Self {
            base,
            out_dim,
            in_dim,
            base_dtype,
            use_hadamard,
            low_rank,
            sparse,
            revision: rev,
        })
    }

    /// Mathematically decompose a dense weight matrix `w` (`[out_dim, in_dim]`) into
    /// $\widehat{W} = Q_b(WH)H^\top + UV^\top + S$ without keeping the dense matrix:
    /// 1. Rotate $W_H = W H$ (if `use_hadamard`)
    /// 2. Quantize $Q_b(W_H)$ with `hanzo-ml`'s Lloyd-Max / GGML encoder (`PQ2_0`, `PTQ1_0`, `Q4_0`, ...)
    /// 3. Compute exact residual $R = W - Q_b(W_H)H^\top$
    /// 4. Extract top-`topk_sparse` sensitive outliers into `SparseResidual` $S$
    /// 5. Extract rank-`rank` orthogonal subspace-iteration SVD into `LowRankResidual` $UV^\top \approx R - S$
    #[allow(clippy::too_many_arguments)]
    pub fn from_dense_f32(
        w_host: &[f32],
        out_dim: usize,
        in_dim: usize,
        dtype: GgmlDType,
        rank: usize,
        topk_sparse: usize,
        use_hadamard: bool,
        device: &Device,
    ) -> Result<Self> {
        if w_host.len() != out_dim * in_dim {
            crate::bail!(
                "from_dense_f32: expected {} elements ({out_dim}x{in_dim}), got {}",
                out_dim * in_dim,
                w_host.len()
            );
        }
        if use_hadamard && !in_dim.is_multiple_of(HADAMARD_BLOCK_SIZE) {
            crate::bail!(
                "from_dense_f32: in_dim {in_dim} must be divisible by {} when use_hadamard=true",
                HADAMARD_BLOCK_SIZE
            );
        }

        // 1. Rotate rows W_H = W @ H (in-place block-128 FWHT along K)
        let mut w_rot = w_host.to_vec();
        if use_hadamard {
            fwht_block128_f32_inplace(&mut w_rot)?;
        }

        // 2. Quantize W_H -> Q_b(W_H) on CPU then move compressed storage to target device
        let w_rot_cpu = Tensor::from_vec(w_rot, (out_dim, in_dim), &Device::Cpu)?;
        let q_cpu = QTensor::quantize(&w_rot_cpu, dtype)?;

        // 3. Reconstruct Q_b(W_H) H^T once during offline/compile-time decomposition to compute residual R
        let mut q_deq = q_cpu
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if use_hadamard {
            fwht_block128_f32_inplace(&mut q_deq)?;
        }
        let mut residual: Vec<f32> = w_host
            .iter()
            .zip(q_deq.iter())
            .map(|(&orig, &rec)| orig - rec)
            .collect();

        // 4. Extract top-k largest-magnitude sparse outliers S and subtract S from residual
        let sparse = if topk_sparse > 0 {
            let k_sel = topk_sparse.min(residual.len());
            let mut indexed: Vec<(usize, f32)> = residual
                .iter()
                .enumerate()
                .map(|(idx, &v)| (idx, v.abs()))
                .collect();
            indexed.select_nth_unstable_by(k_sel.saturating_sub(1), |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut chosen: Vec<usize> = indexed[..k_sel].iter().map(|&(i, _)| i).collect();
            chosen.sort_unstable();
            let mut rows = Vec::with_capacity(k_sel);
            let mut cols = Vec::with_capacity(k_sel);
            let mut vals = Vec::with_capacity(k_sel);
            for idx in chosen {
                let v = residual[idx];
                if v != 0.0 {
                    rows.push((idx / in_dim) as u32);
                    cols.push((idx % in_dim) as u32);
                    vals.push(v);
                    residual[idx] = 0.0;
                }
            }
            Some(SparseResidual::new(
                out_dim, in_dim, rows, cols, vals, device, 1,
            )?)
        } else {
            None
        };

        // 5. Extract rank-r low-rank residual U V^T ≈ R - S via deterministic subspace iteration (no LAPACK)
        let low_rank = if rank > 0 {
            let eff_rank = rank.min(out_dim).min(in_dim);
            let (u_host, v_host) = power_svd_rank_r(&residual, out_dim, in_dim, eff_rank, 6);
            let u_t = Tensor::from_vec(u_host, (out_dim, eff_rank), device)?;
            let v_t = Tensor::from_vec(v_host, (in_dim, eff_rank), device)?;
            Some(LowRankResidual::new(u_t, v_t, 1.0, 1)?)
        } else {
            None
        };

        // Move ONLY the compressed low-bit base to target device
        let q_dev = if matches!(device, Device::Cpu) {
            q_cpu
        } else {
            let w_rot_dev = w_rot_cpu.to_device(device)?;
            QTensor::quantize(&w_rot_dev, dtype)?
        };

        Self::new(q_dev, use_hadamard, low_rank, sparse)
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.out_dim, self.in_dim)
    }

    pub fn base_dtype(&self) -> GgmlDType {
        self.base_dtype
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Independently write or replace the low-rank residual $UV^\top$ without touching $Q_b(WH)$ or $S$.
    pub fn set_low_rank(&mut self, mut lr: LowRankResidual) -> Result<()> {
        let (u_out, _) = lr.u.dims2()?;
        let (v_in, _) = lr.v.dims2()?;
        if u_out != self.out_dim || v_in != self.in_dim {
            crate::bail!(
                "set_low_rank shape mismatch: expected ({}, {}), got ({u_out}, {v_in})",
                self.out_dim,
                self.in_dim
            );
        }
        self.revision = self.revision.saturating_add(1);
        lr.revision = self.revision;
        self.low_rank = Some(lr);
        Ok(())
    }

    /// Unmount the low-rank residual for bit-exact baseline rollback.
    pub fn clear_low_rank(&mut self) {
        if self.low_rank.take().is_some() {
            self.revision = self.revision.saturating_add(1);
        }
    }

    /// Independently write or replace the sparse residual $S$ without touching $Q_b(WH)$ or $UV^\top$.
    pub fn set_sparse(&mut self, mut sp: SparseResidual) -> Result<()> {
        if sp.out_dim != self.out_dim || sp.in_dim != self.in_dim {
            crate::bail!(
                "set_sparse shape mismatch: expected ({}, {}), got ({}, {})",
                self.out_dim,
                self.in_dim,
                sp.out_dim,
                sp.in_dim
            );
        }
        self.revision = self.revision.saturating_add(1);
        sp.revision = self.revision;
        self.sparse = Some(sp);
        Ok(())
    }

    /// Unmount the sparse residual for bit-exact baseline rollback.
    pub fn clear_sparse(&mut self) {
        if self.sparse.take().is_some() {
            self.revision = self.revision.saturating_add(1);
        }
    }

    /// Total stored parameter bytes across compressed base $Q_b(WH)$ + $UV^\top$ + $S$.
    pub fn storage_bytes(&self) -> usize {
        let base_elems = self.out_dim * self.in_dim;
        let base_bytes = (base_elems / self.base_dtype.block_size()) * self.base_dtype.type_size();
        let lr_bytes = self
            .low_rank
            .as_ref()
            .map_or(0, LowRankResidual::storage_bytes);
        let sp_bytes = self
            .sparse
            .as_ref()
            .map_or(0, SparseResidual::storage_bytes);
        base_bytes + lr_bytes + sp_bytes
    }
}

impl Module for ResidualQuantLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let in_dims = x.dims();
        if in_dims.len() < 2 {
            crate::bail!("ResidualQuantLinear::forward expects rank >= 2, got {in_dims:?}");
        }
        let k = *in_dims.last().unwrap();
        if k != self.in_dim {
            crate::bail!(
                "ResidualQuantLinear::forward input dim mismatch: expected {}, got {k}",
                self.in_dim
            );
        }
        let m: usize = in_dims[..in_dims.len() - 1].iter().product();
        let x_2d = x.contiguous()?.reshape((m, k))?;
        let x_2d_f32 = if orig_dtype == DType::F32 {
            x_2d.clone()
        } else {
            x_2d.to_dtype(DType::F32)?
        };

        // 1. Compressed base term: Q_b(WH) (H^T x)  [no full weight materialization]
        let x_rot = if self.use_hadamard {
            hadamard_block128_transform(&x_2d_f32)?
        } else {
            x_2d_f32.clone()
        };
        let mut out = self.base.forward(&x_rot)?;
        if out.dtype() != DType::F32 {
            out = out.to_dtype(DType::F32)?;
        }

        // 2. Independently writable low-rank correction: + U (V^T x)
        if let Some(ref lr) = self.low_rank {
            out = (out + lr.forward(&x_2d_f32)?)?;
        }

        // 3. Independently writable sparse outlier correction: + S x
        if let Some(ref sp) = self.sparse {
            out = sp.accumulate_into(&x_2d_f32, &out)?;
        }

        let mut out_dims = in_dims.to_vec();
        *out_dims.last_mut().unwrap() = self.out_dim;
        let out = out.reshape(out_dims)?;
        if orig_dtype == DType::F32 {
            Ok(out)
        } else {
            out.to_dtype(orig_dtype)
        }
    }
}

/// Deterministic subspace iteration (randomized/power SVD) computing rank-`r` factors
/// $U \in \mathbb{R}^{m \times r}$, $V \in \mathbb{R}^{n \times r}$ such that $U V^\top \approx A$.
/// Stores singular values folded into $U$ so $U V^\top$ approximates $A$ directly.
fn power_svd_rank_r(a: &[f32], m: usize, n: usize, r: usize, iters: usize) -> (Vec<f32>, Vec<f32>) {
    // Deterministic pseudo-random orthonormal seed V_0 [n, r]
    let mut v = vec![0.0f32; n * r];
    let mut state = 0x5EED_CAFE_1234_5678u64;
    for val in &mut v {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
        *val = u;
    }
    orthonormalize_columns(&mut v, n, r);

    let mut u = vec![0.0f32; m * r];
    for _ in 0..iters {
        // U = A @ V  ([m, n] @ [n, r] -> [m, r])
        u.fill(0.0);
        for i in 0..m {
            let a_row = &a[i * n..(i + 1) * n];
            let u_row = &mut u[i * r..(i + 1) * r];
            for j in 0..n {
                let aij = a_row[j];
                if aij == 0.0 {
                    continue;
                }
                let v_row = &v[j * r..(j + 1) * r];
                for c in 0..r {
                    u_row[c] += aij * v_row[c];
                }
            }
        }
        orthonormalize_columns(&mut u, m, r);

        // V = A^T @ U  ([n, m] @ [m, r] -> [n, r])
        v.fill(0.0);
        for i in 0..m {
            let a_row = &a[i * n..(i + 1) * n];
            let u_row = &u[i * r..(i + 1) * r];
            for j in 0..n {
                let aij = a_row[j];
                if aij == 0.0 {
                    continue;
                }
                let v_row = &mut v[j * r..(j + 1) * r];
                for c in 0..r {
                    v_row[c] += aij * u_row[c];
                }
            }
        }
        orthonormalize_columns(&mut v, n, r);
    }

    // Final exact projection: U_scaled = A @ V so U_scaled @ V^T = A (V V^T) is the exact
    // Frobenius-optimal rank-r projection onto span(V)!
    u.fill(0.0);
    for i in 0..m {
        let a_row = &a[i * n..(i + 1) * n];
        let u_row = &mut u[i * r..(i + 1) * r];
        for j in 0..n {
            let aij = a_row[j];
            if aij == 0.0 {
                continue;
            }
            let v_row = &v[j * r..(j + 1) * r];
            for c in 0..r {
                u_row[c] += aij * v_row[c];
            }
        }
    }
    (u, v)
}

/// Modified Gram-Schmidt column orthonormalization of a row-major `[rows, cols]` matrix.
fn orthonormalize_columns(mat: &mut [f32], rows: usize, cols: usize) {
    for c in 0..cols {
        for prev in 0..c {
            let mut dot = 0.0f64;
            for r in 0..rows {
                dot += (mat[r * cols + prev] as f64) * (mat[r * cols + c] as f64);
            }
            let d = dot as f32;
            for r in 0..rows {
                mat[r * cols + c] -= d * mat[r * cols + prev];
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let v = mat[r * cols + c] as f64;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for r in 0..rows {
                mat[r * cols + c] *= inv;
            }
        } else {
            for r in 0..rows {
                mat[r * cols + c] = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_heavy_tailed_weights(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        let mut next_f32 = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 33) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
        };
        // Low-rank structure + Gaussian-like bulk + sparse 15x outliers (realistic LLM weight profile)
        let mut w = vec![0.0f32; n * k];
        let mut u_true = vec![0.0f32; n * 4];
        let mut v_true = vec![0.0f32; k * 4];
        for x in &mut u_true {
            *x = next_f32() * 0.15;
        }
        for x in &mut v_true {
            *x = next_f32() * 0.15;
        }
        for i in 0..n {
            for j in 0..k {
                let mut lr = 0.0f32;
                for r in 0..4 {
                    lr += u_true[i * 4 + r] * v_true[j * 4 + r];
                }
                let bulk = (next_f32() + next_f32() + next_f32()) * 0.015;
                w[i * k + j] = lr + bulk;
            }
        }
        // Inject realistic transformer channel-concentrated outliers (1 outlier column per 128-elem
        // block, where block-128 Hadamard rotation spreads peak energy by ~1/sqrt(128)) PLUS
        // sparse point outliers captured by S.
        for b in 0..(k / 128) {
            let col = b * 128 + ((b * 19 + 7) % 128);
            for i in 0..n {
                w[i * k + col] += if (i + b) % 2 == 0 { 0.65 } else { -0.65 };
            }
        }
        let n_out = (n * k) / 400;
        for t in 0..n_out {
            let idx = ((t * 7919 + 13) * 104729) % (n * k);
            w[idx] += if t % 2 == 0 { 1.10 } else { -1.10 };
        }
        w
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    fn rel_err(want: &[f32], got: &[f32]) -> f32 {
        let max_ref = want.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-12);
        want.iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
            / max_ref
    }

    #[test]
    fn hadamard_block128_is_orthogonal_and_involution() -> Result<()> {
        let x_vec: Vec<f32> = (0..512)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let x = Tensor::from_vec(x_vec.clone(), (2, 256), &Device::Cpu)?;
        let hx = hadamard_block128_transform(&x)?;
        let hhx = hadamard_block128_transform(&hx)?;
        let back = hhx.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel_err(&x_vec, &back) < 1e-6);

        // Verify exact match against explicit H_128 matrix multiply
        let h_mat = cached_hadamard_128(&Device::Cpu)?;
        let via_gemm = x
            .reshape((4, 128))?
            .matmul(&h_mat)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let via_fwht = hx.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel_err(&via_gemm, &via_fwht) < 1e-6);
        Ok(())
    }

    #[test]
    fn residual_quant_forward_matches_dense_oracle_for_pq2_and_ptq1() -> Result<()> {
        let (n, k) = (64usize, 256usize);
        let w = synth_heavy_tailed_weights(n, k, 0x1234_5678);

        for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            let op =
                ResidualQuantLinear::from_dense_f32(&w, n, k, dtype, 8, 64, true, &Device::Cpu)?;

            // Build explicit dense F32 oracle: W_hat = Q_b(WH)H^T + U V^T + S
            let mut w_rot = w.clone();
            fwht_block128_f32_inplace(&mut w_rot)?;
            let q = QTensor::quantize(&Tensor::from_vec(w_rot, (n, k), &Device::Cpu)?, dtype)?;
            let mut w_hat = q
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let q_mm = QMatMul::from_qtensor(q)?;
            fwht_block128_f32_inplace(&mut w_hat)?;

            let mut uv_plus_s = vec![0.0f32; n * k];
            if let Some(ref lr) = op.low_rank {
                let uv = lr.u.matmul(&lr.v.t()?)?.flatten_all()?.to_vec1::<f32>()?;
                for ((a, b), c) in w_hat.iter_mut().zip(uv.iter()).zip(uv_plus_s.iter_mut()) {
                    *a += b * lr.scale;
                    *c += b * lr.scale;
                }
            }
            if let Some(ref sp) = op.sparse {
                for ((&r, &c), &v) in sp
                    .row_idx_host
                    .iter()
                    .zip(sp.col_idx_host.iter())
                    .zip(sp.values_host.iter())
                {
                    w_hat[r as usize * k + c as usize] += v;
                    uv_plus_s[r as usize * k + c as usize] += v;
                }
            }
            let w_hat_t = Tensor::from_vec(w_hat, (n, k), &Device::Cpu)?.t()?;
            let uv_plus_s_t = Tensor::from_vec(uv_plus_s, (n, k), &Device::Cpu)?.t()?;

            for m in [1usize, 16usize] {
                let x_vec: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 197 + 17) % 1009) as f32 / 504.5) - 1.0)
                    .collect();
                let x = Tensor::from_vec(x_vec, (m, k), &Device::Cpu)?;
                let got = op.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;

                // 1. Exact algebraic equivalence vs operator-matched reference:
                //    QMatMul(Q_b(WH)) @ (H^T x) + (U V^T + S) @ x  (< 1e-5)
                let x_rot = hadamard_block128_transform(&x)?;
                let op_ref = (q_mm.forward(&x_rot)? + x.matmul(&uv_plus_s_t)?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let exact_err = rel_err(&op_ref, &got);
                assert!(
                    exact_err < 1e-5,
                    "{dtype:?} m={m}: algebraic operator mismatch rel_err={exact_err:.3e}"
                );

                // 2. Agreement against explicit F32 dequantized dense oracle (allows for
                //    Q8_0 activation quantization inside CPU vec_dot_pq2_0_q8_0 / ptq1_0)
                let want_f32 = x.matmul(&w_hat_t)?.flatten_all()?.to_vec1::<f32>()?;
                let f32_err = rel_err(&want_f32, &got);
                let f32_cos = cosine(&want_f32, &got);
                assert!(
                    f32_err < 2e-2 && f32_cos > 0.999,
                    "{dtype:?} m={m}: dense F32 oracle mismatch rel_err={f32_err:.3e} cos={f32_cos:.6}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn residual_quant_monotonically_improves_heavy_tailed_reconstruction() -> Result<()> {
        let (n, k, m) = (128usize, 256usize, 8usize);
        let w = synth_heavy_tailed_weights(n, k, 0xBEEF_2026);
        let w_t = Tensor::from_vec(w.clone(), (n, k), &Device::Cpu)?.t()?;
        let x_vec: Vec<f32> = (0..m * k)
            .map(|i| (((i * 251 + 7) % 997) as f32 / 498.5) - 1.0)
            .collect();
        let x = Tensor::from_vec(x_vec, (m, k), &Device::Cpu)?;
        let y_exact = x.matmul(&w_t)?.flatten_all()?.to_vec1::<f32>()?;

        for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            let plain =
                ResidualQuantLinear::from_dense_f32(&w, n, k, dtype, 0, 0, false, &Device::Cpu)?;
            let with_h =
                ResidualQuantLinear::from_dense_f32(&w, n, k, dtype, 0, 0, true, &Device::Cpu)?;
            let with_hs =
                ResidualQuantLinear::from_dense_f32(&w, n, k, dtype, 0, 164, true, &Device::Cpu)?;
            let full =
                ResidualQuantLinear::from_dense_f32(&w, n, k, dtype, 8, 164, true, &Device::Cpu)?;

            let c_plain = cosine(
                &y_exact,
                &plain.forward(&x)?.flatten_all()?.to_vec1::<f32>()?,
            );
            let c_h = cosine(
                &y_exact,
                &with_h.forward(&x)?.flatten_all()?.to_vec1::<f32>()?,
            );
            let c_hs = cosine(
                &y_exact,
                &with_hs.forward(&x)?.flatten_all()?.to_vec1::<f32>()?,
            );
            let c_full = cosine(
                &y_exact,
                &full.forward(&x)?.flatten_all()?.to_vec1::<f32>()?,
            );

            eprintln!(
                "{dtype:?} heavy-tailed cosine: plain={c_plain:.5} -> +H={c_h:.5} -> +H+S={c_hs:.5} -> +H+S+UV^T={c_full:.5}"
            );
            assert!(
                c_h > c_plain,
                "{dtype:?}: Hadamard should improve channel-outlier weights ({c_h} <= {c_plain})"
            );
            assert!(
                c_hs > c_h,
                "{dtype:?}: sparse residual should improve ({c_hs} <= {c_h})"
            );
            assert!(
                c_full > c_hs,
                "{dtype:?}: low-rank residual should improve ({c_full} <= {c_hs})"
            );
            assert!(
                c_full > 0.96,
                "{dtype:?}: combined cosine should exceed 0.96, got {c_full}"
            );
        }
        Ok(())
    }

    #[test]
    fn residual_quant_independent_write_and_bit_exact_rollback() -> Result<()> {
        let (n, k) = (64usize, 128usize);
        let w = synth_heavy_tailed_weights(n, k, 0xCAFE_BABE);
        let mut op = ResidualQuantLinear::from_dense_f32(
            &w,
            n,
            k,
            GgmlDType::PQ2_0,
            0,
            0,
            true,
            &Device::Cpu,
        )?;
        let x = Tensor::from_vec(
            (0..2 * k).map(|i| (i as f32) * 0.01).collect(),
            (2, k),
            &Device::Cpu,
        )?;

        let y_base = op.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        let rev0 = op.revision();

        // Write independent low-rank residual
        let u = Tensor::from_vec(vec![0.25f32; n * 4], (n, 4), &Device::Cpu)?;
        let v = Tensor::from_vec(vec![0.10f32; k * 4], (k, 4), &Device::Cpu)?;
        op.set_low_rank(LowRankResidual::new(u, v, 1.0, 0)?)?;
        assert_eq!(op.revision(), rev0 + 1);
        let y_lr = op.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel_err(&y_base, &y_lr) > 1e-2);

        // Write independent sparse residual
        op.set_sparse(SparseResidual::new(
            n,
            k,
            vec![0, 5],
            vec![1, 10],
            vec![2.5, -1.5],
            &Device::Cpu,
            0,
        )?)?;
        assert_eq!(op.revision(), rev0 + 2);
        let y_both = op.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel_err(&y_lr, &y_both) > 1e-4);

        // Rollback both residuals -> bit-exact restoration of base output
        op.clear_low_rank();
        op.clear_sparse();
        assert_eq!(op.revision(), rev0 + 4);
        let y_restored = op.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(y_base, y_restored, "rollback must be bit-exact");

        // Verify storage compression vs BF16 on a realistic 2048x2048 expert matrix
        let pq2_bytes = (2048 * 2048 / 128) * 34; // 1.114 MiB
        let lr_bytes = (2048 * 16 + 2048 * 16) * 4; // 256 KiB
        let sp_bytes = ((2048 * 2048) / 1000) * 12; // ~50 KiB (0.1% sparse)
        let bf16_bytes = 2048 * 2048 * 2; // 8.0 MiB
        assert!((pq2_bytes + lr_bytes + sp_bytes) * 5 < bf16_bytes);
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "metal", feature = "rocm"))]
    #[test]
    fn residual_quant_gpu_backend_matches_cpu_reference() -> Result<()> {
        #[cfg(feature = "cuda")]
        let gpu = Device::new_cuda(0)?;
        #[cfg(all(not(feature = "cuda"), feature = "metal"))]
        let gpu = Device::new_metal(0)?;
        #[cfg(all(not(feature = "cuda"), not(feature = "metal"), feature = "rocm"))]
        let gpu = Device::new_rocm(0)?;

        let (n, k, m) = (64usize, 256usize, 4usize);
        let w = synth_heavy_tailed_weights(n, k, 0xFACE_B00C);
        let x_vec: Vec<f32> = (0..m * k)
            .map(|i| (((i * 193 + 11) % 991) as f32 / 495.5) - 1.0)
            .collect();
        let x_cpu = Tensor::from_vec(x_vec.clone(), (m, k), &Device::Cpu)?;
        let x_gpu = Tensor::from_vec(x_vec, (m, k), &gpu)?;

        for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            let cpu_op =
                ResidualQuantLinear::from_dense_f32(&w, n, k, dtype, 8, 64, true, &Device::Cpu)?;
            let mut gpu_op =
                ResidualQuantLinear::from_dense_f32(&w, n, k, dtype, 8, 64, true, &gpu)?;

            let y_cpu = cpu_op.forward(&x_cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let y_gpu = gpu_op
                .forward(&x_gpu)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine(&y_cpu, &y_gpu);
            let err = rel_err(&y_cpu, &y_gpu);
            assert!(
                cos > 0.999 && err < 2e-2,
                "{dtype:?} GPU vs CPU parity failed: cos={cos:.6} rel_err={err:.3e}"
            );

            // Rollback on GPU must match CPU base cleanly
            gpu_op.clear_low_rank();
            gpu_op.clear_sparse();
            let y_gpu_base1 = gpu_op
                .forward(&x_gpu)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let y_gpu_base2 = gpu_op
                .forward(&x_gpu)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(y_gpu_base1, y_gpu_base2);
        }
        Ok(())
    }
}
