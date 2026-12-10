//! Backend-independent Qwen4 / Zen 7 Per-Layer Embeddings (PLE), device-side N-gram
//! rolling hashing, fused gated injection + dilated depthwise conv, and EngramEdit / MoDE
//! versioned sparse-memory overlays powered by canonical `hanzo-kernel` DSL artifacts across
//! CUDA, Metal, ROCm, and Vulkan (Wave32 + Wave64).

#![allow(unused_variables, unused_mut, unreachable_code, dead_code)]

#[allow(unused_imports)]
use crate::op::BackpropOp;
use crate::zen6::zen6_dsl_enabled;
#[allow(unused_imports)]
use crate::{DType, Device, Result, Shape, Storage, Tensor};
use std::collections::HashMap;

const OVERLAY_EMPTY_KEY: u32 = 0xffff_ffffu32;
const OVERLAY_MAX_PROBES: usize = 16;

fn ensure_contiguous_offset_zero(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() && t.layout().start_offset() == 0 {
        Ok(t.clone())
    } else {
        t.force_contiguous()
    }
}

fn ensure_contiguous_view(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

fn ensure_dtype(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

/// Versioned sparse-memory overlay (EngramEdit / MoDE primitive).
///
/// Stores sparse row overrides in a compact open-addressed GPU hash table with monotone
/// revision stamps so concurrent requests pinned at different revisions observe exact
/// snapshot isolation without mutating or copying the immutable base embedding table.
#[derive(Clone, Debug)]
pub struct SparseMemoryOverlay {
    width: usize,
    capacity: usize,
    dtype: DType,
    device: Device,
    revision: u32,
    keys_host: Vec<u32>,
    revs_host: Vec<u32>,
    /// Row edit history `(row_id -> [(rev, slot)])` for selective invalidation.
    history: HashMap<u32, Vec<(u32, usize)>>,
    keys_dev: Tensor,
    revs_dev: Tensor,
    vals_dev: Tensor,
}

impl SparseMemoryOverlay {
    /// Create an empty overlay with `capacity` slots (rounded up to power of 2, minimum 16).
    pub fn new(width: usize, capacity: usize, dtype: DType, device: &Device) -> Result<Self> {
        if width == 0 {
            crate::bail!("SparseMemoryOverlay: width must be > 0");
        }
        let cap = capacity.max(16).next_power_of_two();
        let keys_host = vec![OVERLAY_EMPTY_KEY; cap];
        let revs_host = vec![0u32; cap];
        let keys_dev = Tensor::from_vec(keys_host.clone(), (cap,), device)?;
        let revs_dev = Tensor::from_vec(revs_host.clone(), (cap,), device)?;
        let vals_dev = Tensor::zeros((cap, width), dtype, device)?;
        Ok(Self {
            width,
            capacity: cap,
            dtype,
            device: device.clone(),
            revision: 0,
            keys_host,
            revs_host,
            history: HashMap::new(),
            keys_dev,
            revs_dev,
            vals_dev,
        })
    }

    /// Current committed revision (pin a request to this value for snapshot isolation).
    #[inline]
    pub fn revision(&self) -> u32 {
        self.revision
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns row IDs written strictly after `since_rev` for selective cache invalidation.
    pub fn invalidated_rows_since(&self, since_rev: u32) -> Vec<u32> {
        let mut rows: Vec<u32> = self
            .history
            .iter()
            .filter_map(|(&row_id, edits)| {
                edits
                    .iter()
                    .any(|&(rev, _)| rev > since_rev)
                    .then_some(row_id)
            })
            .collect();
        rows.sort_unstable();
        rows
    }

    /// Append a versioned sparse row override (`vals` shaped `[width]`) without copying the
    /// immutable base table. Returns the newly committed revision number.
    pub fn write_row(&mut self, row_id: u32, vals: &Tensor) -> Result<u32> {
        if row_id == OVERLAY_EMPTY_KEY {
            crate::bail!("SparseMemoryOverlay: reserved sentinel row_id");
        }
        if vals.dims() != [self.width] {
            crate::bail!(
                "SparseMemoryOverlay::write_row: expected [{}], got {:?}",
                self.width,
                vals.dims()
            );
        }
        let next_rev = self
            .revision
            .checked_add(1)
            .ok_or_else(|| crate::Error::Msg("SparseMemoryOverlay: revision overflow".into()))?;
        let mask = (self.capacity as u32) - 1;
        let mut slot = (row_id.wrapping_mul(2654435761u32)) & mask;
        let mut chosen: Option<usize> = None;
        for _ in 0..OVERLAY_MAX_PROBES {
            if self.keys_host[slot as usize] == OVERLAY_EMPTY_KEY {
                chosen = Some(slot as usize);
                break;
            }
            slot = (slot + 1) & mask;
        }
        let Some(slot_idx) = chosen else {
            crate::bail!(
                "SparseMemoryOverlay: probe window ({OVERLAY_MAX_PROBES}) full for row_id={row_id} (capacity={})",
                self.capacity
            );
        };

        self.keys_host[slot_idx] = row_id;
        self.revs_host[slot_idx] = next_rev;
        self.revision = next_rev;
        self.history
            .entry(row_id)
            .or_default()
            .push((next_rev, slot_idx));

        // Update device metadata & target slot row.
        self.keys_dev = Tensor::from_vec(self.keys_host.clone(), (self.capacity,), &self.device)?;
        self.revs_dev = Tensor::from_vec(self.revs_host.clone(), (self.capacity,), &self.device)?;
        let row_t = vals
            .to_device(&self.device)?
            .to_dtype(self.dtype)?
            .unsqueeze(0)?;
        self.vals_dev = self
            .vals_dev
            .slice_scatter(&row_t, 0, slot_idx)?
            .contiguous()?;
        Ok(next_rev)
    }

    pub(crate) fn device_tensors(&self) -> (&Tensor, &Tensor, &Tensor) {
        (&self.keys_dev, &self.revs_dev, &self.vals_dev)
    }
}

/// Batched device-side N-gram rolling hash matching `hanzo-engine`'s `Hash::rows` bit-for-bit.
///
/// - `seq`: `[batch, (order - 1) + seq_len]` (`U32`, left-padded per sequence with `eos`)
/// - `mult_lo`, `mult_hi`: `[order]` (`U32`)
/// - `sizes`, `offsets`: `[(order - 1) * heads]` (`U32`)
/// - Returns `[batch, seq_len, (order - 1) * heads]` (`U32`).
#[allow(clippy::too_many_arguments)]
pub fn try_ple_ngram_hash(
    seq: &Tensor,
    mult_lo: &Tensor,
    mult_hi: &Tensor,
    sizes: &Tensor,
    offsets: &Tensor,
    order: usize,
    heads: usize,
    eos: u32,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    if order < 2 || heads == 0 {
        return Ok(None);
    }
    if seq.dtype() != DType::U32
        || mult_lo.dtype() != DType::U32
        || mult_hi.dtype() != DType::U32
        || sizes.dtype() != DType::U32
        || offsets.dtype() != DType::U32
    {
        return Ok(None);
    }
    let (batch, seq_stride) = match seq.dims() {
        &[b, s] => (b, s),
        _ => return Ok(None),
    };
    let span = order - 1;
    if batch == 0 || seq_stride <= span {
        return Ok(None);
    }
    let seq_len = seq_stride - span;
    let total_heads = span * heads;
    if mult_lo.dims() != [order]
        || mult_hi.dims() != [order]
        || sizes.dims() != [total_heads]
        || offsets.dims() != [total_heads]
    {
        return Ok(None);
    }
    let out_shape = (batch, seq_len, total_heads);
    match seq.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let sc = ensure_contiguous_view(seq)?;
            let mlc = ensure_contiguous_view(mult_lo)?;
            let mhc = ensure_contiguous_view(mult_hi)?;
            let szc = ensure_contiguous_view(sizes)?;
            let offc = ensure_contiguous_view(offsets)?;
            let (ss, sl) = sc.storage_and_layout();
            let (mls, mll) = mlc.storage_and_layout();
            let (mhs, mhl) = mhc.storage_and_layout();
            let (szs, szl) = szc.storage_and_layout();
            let (offs, offl) = offc.storage_and_layout();
            let (
                Storage::Cuda(ss),
                Storage::Cuda(mls),
                Storage::Cuda(mhs),
                Storage::Cuda(szs),
                Storage::Cuda(offs),
            ) = (&*ss, &*mls, &*mhs, &*szs, &*offs)
            else {
                return Ok(None);
            };
            let out = dev.ple_ngram_hash_dsl(
                (ss, sl.start_offset()),
                (mls, mll.start_offset()),
                (mhs, mhl.start_offset()),
                (szs, szl.start_offset()),
                (offs, offl.start_offset()),
                batch,
                seq_len,
                order,
                heads,
                eos,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let sc = ensure_contiguous_view(seq)?;
            let mlc = ensure_contiguous_view(mult_lo)?;
            let mhc = ensure_contiguous_view(mult_hi)?;
            let szc = ensure_contiguous_view(sizes)?;
            let offc = ensure_contiguous_view(offsets)?;
            let (ss, sl) = sc.storage_and_layout();
            let (mls, mll) = mlc.storage_and_layout();
            let (mhs, mhl) = mhc.storage_and_layout();
            let (szs, szl) = szc.storage_and_layout();
            let (offs, offl) = offc.storage_and_layout();
            let (
                Storage::Rocm(ss),
                Storage::Rocm(mls),
                Storage::Rocm(mhs),
                Storage::Rocm(szs),
                Storage::Rocm(offs),
            ) = (&*ss, &*mls, &*mhs, &*szs, &*offs)
            else {
                return Ok(None);
            };
            let out = dev.ple_ngram_hash_dsl(
                (ss, sl.start_offset()),
                (mls, mll.start_offset()),
                (mhs, mhl.start_offset()),
                (szs, szl.start_offset()),
                (offs, offl.start_offset()),
                batch,
                seq_len,
                order,
                heads,
                eos,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let sc = ensure_contiguous_view(seq)?;
            let mlc = ensure_contiguous_view(mult_lo)?;
            let mhc = ensure_contiguous_view(mult_hi)?;
            let szc = ensure_contiguous_view(sizes)?;
            let offc = ensure_contiguous_view(offsets)?;
            let out_elems = batch * seq_len * total_heads;
            let out_buf = dev.new_buffer(out_elems, DType::U32, "ple_ngram_hash_dsl_out")?;
            {
                let (ss, sl) = sc.storage_and_layout();
                let (mls, mll) = mlc.storage_and_layout();
                let (mhs, mhl) = mhc.storage_and_layout();
                let (szs, szl) = szc.storage_and_layout();
                let (offs, offl) = offc.storage_and_layout();
                let (
                    Storage::Metal(ss),
                    Storage::Metal(mls),
                    Storage::Metal(mhs),
                    Storage::Metal(szs),
                    Storage::Metal(offs),
                ) = (&*ss, &*mls, &*mhs, &*szs, &*offs)
                else {
                    return Ok(None);
                };
                dev.ple_ngram_hash_dsl(
                    (ss.buffer(), sl.start_offset() * 4),
                    (mls.buffer(), mll.start_offset() * 4),
                    (mhs.buffer(), mhl.start_offset() * 4),
                    (szs.buffer(), szl.start_offset() * 4),
                    (offs.buffer(), offl.start_offset() * 4),
                    (&out_buf, 0),
                    batch,
                    seq_len,
                    order,
                    heads,
                    eos,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), out_elems, DType::U32);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            let sc = ensure_contiguous_offset_zero(seq)?;
            let mlc = ensure_contiguous_offset_zero(mult_lo)?;
            let mhc = ensure_contiguous_offset_zero(mult_hi)?;
            let szc = ensure_contiguous_offset_zero(sizes)?;
            let offc = ensure_contiguous_offset_zero(offsets)?;
            let (ss, _) = sc.storage_and_layout();
            let (mls, _) = mlc.storage_and_layout();
            let (mhs, _) = mhc.storage_and_layout();
            let (szs, _) = szc.storage_and_layout();
            let (offs, _) = offc.storage_and_layout();
            let (
                Storage::Vulkan(ss),
                Storage::Vulkan(mls),
                Storage::Vulkan(mhs),
                Storage::Vulkan(szs),
                Storage::Vulkan(offs),
            ) = (&*ss, &*mls, &*mhs, &*szs, &*offs)
            else {
                return Ok(None);
            };
            let out =
                dev.ple_ngram_hash_dsl(ss, mls, mhs, szs, offs, batch, seq_len, order, heads, eos)?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused PLE per-stream RMSNorm(x) + RMSNorm(key) + signed-sqrt sigmoid gate + `gv` + post-gate
/// RMSNorm (`u = rms_norm(gv) * norm_conv`) in a single GPU launch.
///
/// - `x`, `key`: `[..., n_streams, hidden]` (`F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan)
/// - `value`: `[..., hidden]` (same leading dims & dtype as `x`)
/// - `norm_query`, `norm_key`, `norm_conv`: `[n_streams, hidden]` or `[n_streams * hidden]` (cast to `F32`)
/// - Returns `(gv, u)` matching `x.shape()` and `x.dtype()`.
#[allow(clippy::too_many_arguments)]
pub fn try_ple_gate_norm(
    x: &Tensor,
    key: &Tensor,
    value: &Tensor,
    norm_query: &Tensor,
    norm_key: &Tensor,
    norm_conv: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || key.dtype() != dtype
        || value.dtype() != dtype
        || key.shape() != x.shape()
    {
        return Ok(None);
    }
    let x_dims = x.dims();
    if x_dims.len() < 2 {
        return Ok(None);
    }
    let n_streams = x_dims[x_dims.len() - 2];
    let hidden = x_dims[x_dims.len() - 1];
    let tokens: usize = x_dims[..x_dims.len() - 2].iter().product::<usize>().max(1);
    if tokens == 0 || n_streams == 0 || hidden == 0 {
        return Ok(None);
    }
    if value.elem_count() != tokens * hidden
        || norm_query.elem_count() != n_streams * hidden
        || norm_key.elem_count() != n_streams * hidden
        || norm_conv.elem_count() != n_streams * hidden
    {
        return Ok(None);
    }
    let nq32 = ensure_dtype(norm_query, DType::F32)?;
    let nk32 = ensure_dtype(norm_key, DType::F32)?;
    let nc32 = ensure_dtype(norm_conv, DType::F32)?;
    let out_shape: Shape = x.shape().clone();
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let kc = ensure_contiguous_view(key)?;
            let vc = ensure_contiguous_view(value)?;
            let nqc = ensure_contiguous_view(&nq32)?;
            let nkc = ensure_contiguous_view(&nk32)?;
            let ncc = ensure_contiguous_view(&nc32)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (nqs, nql) = nqc.storage_and_layout();
            let (nks, nkl) = nkc.storage_and_layout();
            let (ncs, ncl) = ncc.storage_and_layout();
            let (
                Storage::Cuda(xs),
                Storage::Cuda(ks),
                Storage::Cuda(vs),
                Storage::Cuda(nqs),
                Storage::Cuda(nks),
                Storage::Cuda(ncs),
            ) = (&*xs, &*ks, &*vs, &*nqs, &*nks, &*ncs)
            else {
                return Ok(None);
            };
            let (gv, u) = dev.ple_gate_norm_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ks, kl.start_offset()),
                (vs, vl.start_offset()),
                (nqs, nql.start_offset()),
                (nks, nkl.start_offset()),
                (ncs, ncl.start_offset()),
                tokens,
                n_streams,
                hidden,
                eps,
            )?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Cuda(gv),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Cuda(u), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let kc = ensure_contiguous_view(key)?;
            let vc = ensure_contiguous_view(value)?;
            let nqc = ensure_contiguous_view(&nq32)?;
            let nkc = ensure_contiguous_view(&nk32)?;
            let ncc = ensure_contiguous_view(&nc32)?;
            let (xs, xl) = xc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (nqs, nql) = nqc.storage_and_layout();
            let (nks, nkl) = nkc.storage_and_layout();
            let (ncs, ncl) = ncc.storage_and_layout();
            let (
                Storage::Rocm(xs),
                Storage::Rocm(ks),
                Storage::Rocm(vs),
                Storage::Rocm(nqs),
                Storage::Rocm(nks),
                Storage::Rocm(ncs),
            ) = (&*xs, &*ks, &*vs, &*nqs, &*nks, &*ncs)
            else {
                return Ok(None);
            };
            let (gv, u) = dev.ple_gate_norm_dsl(
                dtype,
                (xs, xl.start_offset()),
                (ks, kl.start_offset()),
                (vs, vl.start_offset()),
                (nqs, nql.start_offset()),
                (nks, nkl.start_offset()),
                (ncs, ncl.start_offset()),
                tokens,
                n_streams,
                hidden,
                eps,
            )?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Rocm(gv),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Rocm(u), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let xc = ensure_contiguous_view(x)?;
            let kc = ensure_contiguous_view(key)?;
            let vc = ensure_contiguous_view(value)?;
            let nqc = ensure_contiguous_view(&nq32)?;
            let nkc = ensure_contiguous_view(&nk32)?;
            let ncc = ensure_contiguous_view(&nc32)?;
            let eb = dtype.size_in_bytes();
            let total = tokens * n_streams * hidden;
            let gv_buf = dev.new_buffer(total, dtype, "ple_gate_norm_gv_out")?;
            let u_buf = dev.new_buffer(total, dtype, "ple_gate_norm_u_out")?;
            {
                let (xs, xl) = xc.storage_and_layout();
                let (ks, kl) = kc.storage_and_layout();
                let (vs, vl) = vc.storage_and_layout();
                let (nqs, nql) = nqc.storage_and_layout();
                let (nks, nkl) = nkc.storage_and_layout();
                let (ncs, ncl) = ncc.storage_and_layout();
                let (
                    Storage::Metal(xs),
                    Storage::Metal(ks),
                    Storage::Metal(vs),
                    Storage::Metal(nqs),
                    Storage::Metal(nks),
                    Storage::Metal(ncs),
                ) = (&*xs, &*ks, &*vs, &*nqs, &*nks, &*ncs)
                else {
                    return Ok(None);
                };
                dev.ple_gate_norm_dsl(
                    dtype,
                    (xs.buffer(), xl.start_offset() * eb),
                    (ks.buffer(), kl.start_offset() * eb),
                    (vs.buffer(), vl.start_offset() * eb),
                    (nqs.buffer(), nql.start_offset() * 4),
                    (nks.buffer(), nkl.start_offset() * 4),
                    (ncs.buffer(), ncl.start_offset() * 4),
                    (&gv_buf, 0),
                    (&u_buf, 0),
                    tokens,
                    n_streams,
                    hidden,
                    eps,
                )?;
            }
            let gv_s = crate::MetalStorage::new(gv_buf, dev.clone(), total, dtype);
            let u_s = crate::MetalStorage::new(u_buf, dev.clone(), total, dtype);
            Ok(Some((
                Tensor::from_storage(
                    Storage::Metal(gv_s),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Metal(u_s), out_shape, BackpropOp::none(), false),
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let xc = ensure_contiguous_offset_zero(x)?;
            let kc = ensure_contiguous_offset_zero(key)?;
            let vc = ensure_contiguous_offset_zero(value)?;
            let nqc = ensure_contiguous_offset_zero(&nq32)?;
            let nkc = ensure_contiguous_offset_zero(&nk32)?;
            let ncc = ensure_contiguous_offset_zero(&nc32)?;
            let (xs, _) = xc.storage_and_layout();
            let (ks, _) = kc.storage_and_layout();
            let (vs, _) = vc.storage_and_layout();
            let (nqs, _) = nqc.storage_and_layout();
            let (nks, _) = nkc.storage_and_layout();
            let (ncs, _) = ncc.storage_and_layout();
            let (
                Storage::Vulkan(xs),
                Storage::Vulkan(ks),
                Storage::Vulkan(vs),
                Storage::Vulkan(nqs),
                Storage::Vulkan(nks),
                Storage::Vulkan(ncs),
            ) = (&*xs, &*ks, &*vs, &*nqs, &*nks, &*ncs)
            else {
                return Ok(None);
            };
            let (gv, u) =
                dev.ple_gate_norm_dsl(xs, ks, vs, nqs, nks, ncs, tokens, n_streams, hidden, eps)?;
            Ok(Some((
                Tensor::from_storage(
                    Storage::Vulkan(gv),
                    out_shape.clone(),
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(Storage::Vulkan(u), out_shape, BackpropOp::none(), false),
            )))
        }
        _ => Ok(None),
    }
}

/// Fused PLE causal depthwise dilated conv1d + SiLU + residual `gv` add + trailing state update
/// + optional per-step speculative conv-state trail recording.
///
/// - `u`, `gv`: `[batch, seq_len, channels]` (`F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan)
/// - `conv_w`: `[channels, kernel]` (cast to `u.dtype()` if needed)
/// - `state_in`: `[batch, channels, (kernel - 1) * dilation]` (cast to `u.dtype()` if needed)
/// - Returns `(delta_f32: [batch, seq_len, channels] F32, state_out: [batch, channels, rows], trail_opt: Option<[seq_len, batch, channels, rows]>)`.
#[allow(clippy::too_many_arguments)]
pub fn try_ple_dilated_conv_silu_add(
    u: &Tensor,
    gv: &Tensor,
    conv_w: &Tensor,
    state_in: &Tensor,
    dilation: usize,
    has_state: bool,
    record_trail: bool,
) -> Result<Option<(Tensor, Tensor, Option<Tensor>)>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = u.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) || gv.dtype() != dtype {
        return Ok(None);
    }
    let (batch, seq_len, channels) = match u.dims() {
        &[b, s, c] => (b, s, c),
        _ => return Ok(None),
    };
    let (w_ch, kernel) = match conv_w.dims() {
        &[c, k] => (c, k),
        _ => return Ok(None),
    };
    if batch == 0
        || seq_len == 0
        || channels == 0
        || w_ch != channels
        || kernel < 2
        || dilation == 0
        || gv.dims() != [batch, seq_len, channels]
    {
        return Ok(None);
    }
    let rows = (kernel - 1) * dilation;
    if state_in.dims() != [batch, channels, rows] {
        return Ok(None);
    }
    let wt = ensure_dtype(conv_w, dtype)?;
    let st = ensure_dtype(state_in, dtype)?;
    let delta_shape = (batch, seq_len, channels);
    let state_shape = (batch, channels, rows);
    let trail_shape = (seq_len, batch, channels, rows);
    match u.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let uc = ensure_contiguous_view(u)?;
            let gvc = ensure_contiguous_view(gv)?;
            let wc = ensure_contiguous_view(&wt)?;
            let sc = ensure_contiguous_view(&st)?;
            let (us, ul) = uc.storage_and_layout();
            let (gvs, gvl) = gvc.storage_and_layout();
            let (ws, wl) = wc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (Storage::Cuda(us), Storage::Cuda(gvs), Storage::Cuda(ws), Storage::Cuda(ss)) =
                (&*us, &*gvs, &*ws, &*ss)
            else {
                return Ok(None);
            };
            let (delta, state_out, trail_opt) = dev.ple_dilated_conv_silu_add_dsl(
                dtype,
                (us, ul.start_offset()),
                (gvs, gvl.start_offset()),
                (ws, wl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                seq_len,
                channels,
                kernel,
                dilation,
                has_state,
                record_trail,
            )?;
            let trail_t = trail_opt.map(|tr| {
                Tensor::from_storage(Storage::Cuda(tr), trail_shape, BackpropOp::none(), false)
            });
            Ok(Some((
                Tensor::from_storage(Storage::Cuda(delta), delta_shape, BackpropOp::none(), false),
                Tensor::from_storage(
                    Storage::Cuda(state_out),
                    state_shape,
                    BackpropOp::none(),
                    false,
                ),
                trail_t,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let uc = ensure_contiguous_view(u)?;
            let gvc = ensure_contiguous_view(gv)?;
            let wc = ensure_contiguous_view(&wt)?;
            let sc = ensure_contiguous_view(&st)?;
            let (us, ul) = uc.storage_and_layout();
            let (gvs, gvl) = gvc.storage_and_layout();
            let (ws, wl) = wc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (Storage::Rocm(us), Storage::Rocm(gvs), Storage::Rocm(ws), Storage::Rocm(ss)) =
                (&*us, &*gvs, &*ws, &*ss)
            else {
                return Ok(None);
            };
            let (delta, state_out, trail_opt) = dev.ple_dilated_conv_silu_add_dsl(
                dtype,
                (us, ul.start_offset()),
                (gvs, gvl.start_offset()),
                (ws, wl.start_offset()),
                (ss, sl.start_offset()),
                batch,
                seq_len,
                channels,
                kernel,
                dilation,
                has_state,
                record_trail,
            )?;
            let trail_t = trail_opt.map(|tr| {
                Tensor::from_storage(Storage::Rocm(tr), trail_shape, BackpropOp::none(), false)
            });
            Ok(Some((
                Tensor::from_storage(Storage::Rocm(delta), delta_shape, BackpropOp::none(), false),
                Tensor::from_storage(
                    Storage::Rocm(state_out),
                    state_shape,
                    BackpropOp::none(),
                    false,
                ),
                trail_t,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let uc = ensure_contiguous_view(u)?;
            let gvc = ensure_contiguous_view(gv)?;
            let wc = ensure_contiguous_view(&wt)?;
            let sc = ensure_contiguous_view(&st)?;
            let eb = dtype.size_in_bytes();
            let delta_elems = batch * seq_len * channels;
            let state_elems = batch * channels * rows;
            let trail_elems = if record_trail {
                seq_len * batch * channels * rows
            } else {
                1
            };
            let delta_buf = dev.new_buffer(delta_elems, DType::F32, "ple_conv_delta_out")?;
            let state_buf = dev.new_buffer(state_elems, dtype, "ple_conv_state_out")?;
            let trail_buf = dev.new_buffer(trail_elems, dtype, "ple_conv_trail_out")?;
            {
                let (us, ul) = uc.storage_and_layout();
                let (gvs, gvl) = gvc.storage_and_layout();
                let (ws, wl) = wc.storage_and_layout();
                let (ss, sl) = sc.storage_and_layout();
                let (
                    Storage::Metal(us),
                    Storage::Metal(gvs),
                    Storage::Metal(ws),
                    Storage::Metal(ss),
                ) = (&*us, &*gvs, &*ws, &*ss)
                else {
                    return Ok(None);
                };
                dev.ple_dilated_conv_silu_add_dsl(
                    dtype,
                    (us.buffer(), ul.start_offset() * eb),
                    (gvs.buffer(), gvl.start_offset() * eb),
                    (ws.buffer(), wl.start_offset() * eb),
                    (ss.buffer(), sl.start_offset() * eb),
                    (&state_buf, 0),
                    (&delta_buf, 0),
                    (&trail_buf, 0),
                    batch,
                    seq_len,
                    channels,
                    kernel,
                    dilation,
                    has_state,
                    record_trail,
                )?;
            }
            let delta_s = crate::MetalStorage::new(delta_buf, dev.clone(), delta_elems, DType::F32);
            let state_s = crate::MetalStorage::new(state_buf, dev.clone(), state_elems, dtype);
            let trail_t = if record_trail {
                let ts = crate::MetalStorage::new(trail_buf, dev.clone(), trail_elems, dtype);
                Some(Tensor::from_storage(
                    Storage::Metal(ts),
                    trail_shape,
                    BackpropOp::none(),
                    false,
                ))
            } else {
                None
            };
            Ok(Some((
                Tensor::from_storage(
                    Storage::Metal(delta_s),
                    delta_shape,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Metal(state_s),
                    state_shape,
                    BackpropOp::none(),
                    false,
                ),
                trail_t,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if dtype != DType::F32 {
                return Ok(None);
            }
            let uc = ensure_contiguous_offset_zero(u)?;
            let gvc = ensure_contiguous_offset_zero(gv)?;
            let wc = ensure_contiguous_offset_zero(&wt)?;
            let sc = ensure_contiguous_offset_zero(&st)?;
            let (us, _) = uc.storage_and_layout();
            let (gvs, _) = gvc.storage_and_layout();
            let (ws, _) = wc.storage_and_layout();
            let (ss, _) = sc.storage_and_layout();
            let (
                Storage::Vulkan(us),
                Storage::Vulkan(gvs),
                Storage::Vulkan(ws),
                Storage::Vulkan(ss),
            ) = (&*us, &*gvs, &*ws, &*ss)
            else {
                return Ok(None);
            };
            let (delta, state_out, trail_opt) = dev.ple_dilated_conv_silu_add_dsl(
                us,
                gvs,
                ws,
                ss,
                batch,
                seq_len,
                channels,
                kernel,
                dilation,
                has_state,
                record_trail,
            )?;
            let trail_t = trail_opt.map(|tr| {
                Tensor::from_storage(Storage::Vulkan(tr), trail_shape, BackpropOp::none(), false)
            });
            Ok(Some((
                Tensor::from_storage(
                    Storage::Vulkan(delta),
                    delta_shape,
                    BackpropOp::none(),
                    false,
                ),
                Tensor::from_storage(
                    Storage::Vulkan(state_out),
                    state_shape,
                    BackpropOp::none(),
                    false,
                ),
                trail_t,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused FP8 E4M3 PLE embedding gather + dequantization with optional EngramEdit / MoDE
/// versioned sparse-memory overlay (`pinned_rev` MVCC snapshot isolation).
///
/// - `row_ids`: `[...]` (`U32`, any shape; output shape is `[...row_ids.dims(), width]`)
/// - `base_fp8_u32`: `[base_rows * width / 4]` (`U32`, 4 packed OCP FP8 E4M3FN bytes per word; `width % 4 == 0`)
/// - `overlay`: `Option<(&SparseMemoryOverlay, u32)>` (overlay table + pinned snapshot revision)
/// - `scale`: global FP8 scale factor (`f32`)
/// - `out_dtype`: `F32`/`F16`/`BF16` on CUDA/Metal/ROCm; `F32` on Vulkan
#[allow(clippy::too_many_arguments)]
pub fn try_ple_fp8_gather_overlay(
    row_ids: &Tensor,
    base_fp8_u32: &Tensor,
    overlay: Option<(&SparseMemoryOverlay, u32)>,
    width: usize,
    scale: f32,
    out_dtype: DType,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    if row_ids.dtype() != DType::U32
        || base_fp8_u32.dtype() != DType::U32
        || !matches!(out_dtype, DType::F32 | DType::F16 | DType::BF16)
        || width == 0
        || !width.is_multiple_of(4)
    {
        return Ok(None);
    }
    let num_lookups = row_ids.elem_count();
    if num_lookups == 0 {
        return Ok(None);
    }
    if let Some((ov, _)) = overlay {
        if ov.width() != width || ov.dtype() != out_dtype {
            return Ok(None);
        }
    }
    let mut out_dims = row_ids.dims().to_vec();
    out_dims.push(width);
    let out_shape = Shape::from(out_dims);
    let dev_ref = row_ids.device();

    // Dummy 1-slot overlay tensors when no overlay is attached.
    let dummy_k;
    let dummy_r;
    let dummy_v;
    let (ok_t, or_t, ov_t, mask, pinned_rev, has_overlay) = match overlay {
        Some((ov, pin)) => {
            let (k, r, v) = ov.device_tensors();
            (k, r, v, (ov.capacity() as u32) - 1, pin, true)
        }
        None => {
            dummy_k = Tensor::from_vec(vec![OVERLAY_EMPTY_KEY], (1,), dev_ref)?;
            dummy_r = Tensor::from_vec(vec![0u32], (1,), dev_ref)?;
            dummy_v = Tensor::zeros((1, width), out_dtype, dev_ref)?;
            (&dummy_k, &dummy_r, &dummy_v, 0u32, 0u32, false)
        }
    };

    match dev_ref {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let rc = ensure_contiguous_view(row_ids)?;
            let bc = ensure_contiguous_view(base_fp8_u32)?;
            let okc = ensure_contiguous_view(ok_t)?;
            let orc = ensure_contiguous_view(or_t)?;
            let ovc = ensure_contiguous_view(ov_t)?;
            let (rs, rl) = rc.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (oks, okl) = okc.storage_and_layout();
            let (ors, orl) = orc.storage_and_layout();
            let (ovs, ovl) = ovc.storage_and_layout();
            let (
                Storage::Cuda(rs),
                Storage::Cuda(bs),
                Storage::Cuda(oks),
                Storage::Cuda(ors),
                Storage::Cuda(ovs),
            ) = (&*rs, &*bs, &*oks, &*ors, &*ovs)
            else {
                return Ok(None);
            };
            let out = dev.ple_fp8_gather_overlay_dsl(
                out_dtype,
                (rs, rl.start_offset()),
                (bs, bl.start_offset()),
                (oks, okl.start_offset()),
                (ors, orl.start_offset()),
                (ovs, ovl.start_offset()),
                num_lookups,
                width,
                scale,
                mask,
                pinned_rev,
                has_overlay,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let rc = ensure_contiguous_view(row_ids)?;
            let bc = ensure_contiguous_view(base_fp8_u32)?;
            let okc = ensure_contiguous_view(ok_t)?;
            let orc = ensure_contiguous_view(or_t)?;
            let ovc = ensure_contiguous_view(ov_t)?;
            let (rs, rl) = rc.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (oks, okl) = okc.storage_and_layout();
            let (ors, orl) = orc.storage_and_layout();
            let (ovs, ovl) = ovc.storage_and_layout();
            let (
                Storage::Rocm(rs),
                Storage::Rocm(bs),
                Storage::Rocm(oks),
                Storage::Rocm(ors),
                Storage::Rocm(ovs),
            ) = (&*rs, &*bs, &*oks, &*ors, &*ovs)
            else {
                return Ok(None);
            };
            let out = dev.ple_fp8_gather_overlay_dsl(
                out_dtype,
                (rs, rl.start_offset()),
                (bs, bl.start_offset()),
                (oks, okl.start_offset()),
                (ors, orl.start_offset()),
                (ovs, ovl.start_offset()),
                num_lookups,
                width,
                scale,
                mask,
                pinned_rev,
                has_overlay,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let rc = ensure_contiguous_view(row_ids)?;
            let bc = ensure_contiguous_view(base_fp8_u32)?;
            let okc = ensure_contiguous_view(ok_t)?;
            let orc = ensure_contiguous_view(or_t)?;
            let ovc = ensure_contiguous_view(ov_t)?;
            let eb = out_dtype.size_in_bytes();
            let total = num_lookups * width;
            let out_buf = dev.new_buffer(total, out_dtype, "ple_fp8_gather_overlay_out")?;
            {
                let (rs, rl) = rc.storage_and_layout();
                let (bs, bl) = bc.storage_and_layout();
                let (oks, okl) = okc.storage_and_layout();
                let (ors, orl) = orc.storage_and_layout();
                let (ovs, ovl) = ovc.storage_and_layout();
                let (
                    Storage::Metal(rs),
                    Storage::Metal(bs),
                    Storage::Metal(oks),
                    Storage::Metal(ors),
                    Storage::Metal(ovs),
                ) = (&*rs, &*bs, &*oks, &*ors, &*ovs)
                else {
                    return Ok(None);
                };
                dev.ple_fp8_gather_overlay_dsl(
                    out_dtype,
                    (rs.buffer(), rl.start_offset() * 4),
                    (bs.buffer(), bl.start_offset() * 4),
                    (oks.buffer(), okl.start_offset() * 4),
                    (ors.buffer(), orl.start_offset() * 4),
                    (ovs.buffer(), ovl.start_offset() * eb),
                    (&out_buf, 0),
                    num_lookups,
                    width,
                    scale,
                    mask,
                    pinned_rev,
                    has_overlay,
                )?;
            }
            let out_s = crate::MetalStorage::new(out_buf, dev.clone(), total, out_dtype);
            Ok(Some(Tensor::from_storage(
                Storage::Metal(out_s),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) => {
            if out_dtype != DType::F32 {
                return Ok(None);
            }
            let rc = ensure_contiguous_offset_zero(row_ids)?;
            let bc = ensure_contiguous_offset_zero(base_fp8_u32)?;
            let okc = ensure_contiguous_offset_zero(ok_t)?;
            let orc = ensure_contiguous_offset_zero(or_t)?;
            let ovc = ensure_contiguous_offset_zero(ov_t)?;
            let (rs, _) = rc.storage_and_layout();
            let (bs, _) = bc.storage_and_layout();
            let (oks, _) = okc.storage_and_layout();
            let (ors, _) = orc.storage_and_layout();
            let (ovs, _) = ovc.storage_and_layout();
            let (
                Storage::Vulkan(rs),
                Storage::Vulkan(bs),
                Storage::Vulkan(oks),
                Storage::Vulkan(ors),
                Storage::Vulkan(ovs),
            ) = (&*rs, &*bs, &*oks, &*ors, &*ovs)
            else {
                return Ok(None);
            };
            let out = dev.ple_fp8_gather_overlay_dsl(
                rs,
                bs,
                oks,
                ors,
                ovs,
                num_lookups,
                width,
                scale,
                mask,
                pinned_rev,
                has_overlay,
            )?;
            Ok(Some(Tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}
