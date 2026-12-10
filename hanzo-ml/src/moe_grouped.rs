//! Canonical DSL persistent grouped quantized MoE dispatch across CUDA, Metal, ROCm, and Vulkan.
//!
//! Pairs canonical GPU CSR binning ([`crate::zen6::try_moe_bin_ids`]) with persistent grouped
//! quantized MoE kernels from `hanzo-kernel/src/moe_grouped.rs`:
//!
//! - [`try_moe_afq_gate_up_silu`] / [`try_moe_afq_gate_up_silu_with_bins`]: Fused AFQ (2/3/4/6/8-bit,
//!   group size 32/64/128) `act(gate(x, e)) * up(x, e)` with `BM = 4` weight reuse and zero
//!   intermediate gate/up tensors or unpermute pass.
//! - [`try_moe_afq_down_weighted`]: Fused AFQ down projection + router weighted reduction + optional
//!   shared-expert residual in one pass (decode / small speculative batches).
//! - [`try_moe_afq_grouped_proj`] / [`try_moe_afq_grouped_proj_with_bins`]: Persistent CSR-grouped
//!   AFQ projection (`BM = 4` weight reuse) for prefill batches.
//! - [`try_moe_grouped_pq2_0`] / [`try_moe_grouped_pq2_0_with_bins`]: Persistent CSR-grouped ternary
//!   `PQ2_0` (34-byte GGUF blocks) MoE projection.
//! - [`try_moe_grouped_q4k`] / [`try_moe_grouped_q4k_with_bins`]: Persistent CSR-grouped GGUF `Q4_K`
//!   (144-byte superblocks) MoE projection across all backends.
//! - [`try_moe_mxfp4_grouped_proj`] / [`try_moe_mxfp4_grouped_proj_with_bins`]: Persistent
//!   CSR-grouped OCP MXFP4 (4-bit E2M1 + packed E8M0 block-32 scales) MoE projection.

#![allow(unused_variables, unused_mut, unreachable_code, dead_code)]

#[allow(unused_imports)]
use crate::op::BackpropOp;
use crate::zen6::zen6_dsl_enabled;
#[allow(unused_imports)]
use crate::{DType, Result, Shape, Storage, Tensor};

/// Pre-computed GPU CSR expert bins (`offsets: [E + 1] U32`, `rowids: [2 * T * topk] U32`).
/// Compute once per MoE layer with [`build_moe_csr_bins`] and pass to both `gate_up` and `down`.
#[derive(Clone)]
pub struct MoeCsrBins {
    pub offsets: Tensor,
    pub rowids: Tensor,
    pub num_experts: usize,
    pub num_tokens: usize,
    pub topk: usize,
}

/// Build GPU-resident CSR expert bins `(offsets, rowids)` from `expert_ids: [T, topk]` (`U32`)
/// using the canonical `moe_bin_count_prefix` + `moe_bin_scatter` DSL kernels.
pub fn build_moe_csr_bins(expert_ids: &Tensor, num_experts: usize) -> Result<Option<MoeCsrBins>> {
    let ids = if expert_ids.dtype() == DType::U32 {
        expert_ids.contiguous()?
    } else {
        expert_ids.to_dtype(DType::U32)?.contiguous()?
    };
    let (num_tokens, topk) = match *ids.dims() {
        [t, k] => (t, k),
        _ => return Ok(None),
    };
    let Some((_counts, offsets, _cursor, rowids)) =
        crate::zen6::try_moe_bin_ids(&ids, num_experts)?
    else {
        return Ok(None);
    };
    Ok(Some(MoeCsrBins {
        offsets,
        rowids,
        num_experts,
        num_tokens,
        topk,
    }))
}

fn valid_afq_params(k: usize, group_size: usize, bits: usize) -> bool {
    matches!(bits, 2 | 3 | 4 | 6 | 8)
        && matches!(group_size, 32 | 64 | 128)
        && k > 0
        && k.is_multiple_of(group_size)
        && (k * bits).is_multiple_of(32)
}

/// Persistent CSR-grouped fused AFQ `act(gate(x, e)) * up(x, e)` (`act_mode`: 0=SiLU, 1=GELU, 2=ReLU).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_afq_gate_up_silu(
    x: &Tensor,
    w_gate: &Tensor,
    s_gate: &Tensor,
    b_gate: &Tensor,
    w_up: &Tensor,
    s_up: &Tensor,
    b_up: &Tensor,
    expert_ids: &Tensor,
    num_experts: usize,
    group_size: usize,
    bits: usize,
    act_mode: u32,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let Some(bins) = build_moe_csr_bins(expert_ids, num_experts)? else {
        return Ok(None);
    };
    try_moe_afq_gate_up_silu_with_bins(
        x, w_gate, s_gate, b_gate, w_up, s_up, b_up, &bins, group_size, bits, act_mode,
    )
}

/// Persistent CSR-grouped fused AFQ `act(gate(x, e)) * up(x, e)` reusing pre-computed [`MoeCsrBins`].
#[allow(clippy::too_many_arguments)]
pub fn try_moe_afq_gate_up_silu_with_bins(
    x: &Tensor,
    w_gate: &Tensor,
    s_gate: &Tensor,
    b_gate: &Tensor,
    w_up: &Tensor,
    s_up: &Tensor,
    b_up: &Tensor,
    bins: &MoeCsrBins,
    group_size: usize,
    bits: usize,
    act_mode: u32,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() || act_mode > 2 {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || w_gate.dtype() != DType::U32
        || w_up.dtype() != DType::U32
        || s_gate.dtype() != dtype
        || b_gate.dtype() != dtype
        || s_up.dtype() != dtype
        || b_up.dtype() != dtype
    {
        return Ok(None);
    }
    let (num_tokens, k) = match *x.dims() {
        [t, kk] => (t, kk),
        [t, 1, kk] => (t, kk),
        _ => return Ok(None),
    };
    let (e_cnt, n, k_packed) = match *w_gate.dims() {
        [e, nn, kp] => (e, nn, kp),
        _ => return Ok(None),
    };
    if num_tokens != bins.num_tokens
        || e_cnt != bins.num_experts
        || n == 0
        || !valid_afq_params(k, group_size, bits)
        || k_packed != (k * bits) / 32
        || w_up.dims() != w_gate.dims()
        || s_gate.dims() != [e_cnt, n, k / group_size]
        || b_gate.dims() != [e_cnt, n, k / group_size]
        || s_up.dims() != [e_cnt, n, k / group_size]
        || b_up.dims() != [e_cnt, n, k / group_size]
    {
        return Ok(None);
    }
    let out_shape = Shape::from((num_tokens, bins.topk, n));
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let x_c = x.contiguous()?;
            let wg_c = w_gate.contiguous()?;
            let sg_c = s_gate.contiguous()?;
            let bg_c = b_gate.contiguous()?;
            let wu_c = w_up.contiguous()?;
            let su_c = s_up.contiguous()?;
            let bu_c = b_up.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (wgs, wgl) = wg_c.storage_and_layout();
            let (sgs, sgl) = sg_c.storage_and_layout();
            let (bgs, bgl) = bg_c.storage_and_layout();
            let (wus, wul) = wu_c.storage_and_layout();
            let (sus, sul) = su_c.storage_and_layout();
            let (bus, bul) = bu_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Cuda(xc),
                Storage::Cuda(wgc),
                Storage::Cuda(sgc),
                Storage::Cuda(bgc),
                Storage::Cuda(wuc),
                Storage::Cuda(suc),
                Storage::Cuda(buc),
                Storage::Cuda(offc),
                Storage::Cuda(rowc),
            ) = (
                &*xs, &*wgs, &*sgs, &*bgs, &*wus, &*sus, &*bus, &*offs, &*rows,
            )
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_gate_up_silu_dsl(
                dtype,
                (xc, xl.start_offset()),
                (wgc, wgl.start_offset()),
                (sgc, sgl.start_offset()),
                (bgc, bgl.start_offset()),
                (wuc, wul.start_offset()),
                (suc, sul.start_offset()),
                (buc, bul.start_offset()),
                (offc, offl.start_offset()),
                (rowc, rowl.start_offset()),
                e_cnt,
                n,
                k,
                num_tokens,
                bins.topk,
                group_size,
                bits,
                act_mode,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let x_c = x.contiguous()?;
            let wg_c = w_gate.contiguous()?;
            let sg_c = s_gate.contiguous()?;
            let bg_c = b_gate.contiguous()?;
            let wu_c = w_up.contiguous()?;
            let su_c = s_up.contiguous()?;
            let bu_c = b_up.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (wgs, wgl) = wg_c.storage_and_layout();
            let (sgs, sgl) = sg_c.storage_and_layout();
            let (bgs, bgl) = bg_c.storage_and_layout();
            let (wus, wul) = wu_c.storage_and_layout();
            let (sus, sul) = su_c.storage_and_layout();
            let (bus, bul) = bu_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Metal(xm),
                Storage::Metal(wgm),
                Storage::Metal(sgm),
                Storage::Metal(bgm),
                Storage::Metal(wum),
                Storage::Metal(sum),
                Storage::Metal(bum),
                Storage::Metal(offm),
                Storage::Metal(rowm),
            ) = (
                &*xs, &*wgs, &*sgs, &*bgs, &*wus, &*sus, &*bus, &*offs, &*rows,
            )
            else {
                return Ok(None);
            };
            let esz = dtype.size_in_bytes();
            let out = dev.moe_afq_gate_up_silu_dsl(
                dtype,
                (xm.buffer(), xl.start_offset() * esz),
                (wgm.buffer(), wgl.start_offset() * 4),
                (sgm.buffer(), sgl.start_offset() * esz),
                (bgm.buffer(), bgl.start_offset() * esz),
                (wum.buffer(), wul.start_offset() * 4),
                (sum.buffer(), sul.start_offset() * esz),
                (bum.buffer(), bul.start_offset() * esz),
                (offm.buffer(), offl.start_offset() * 4),
                (rowm.buffer(), rowl.start_offset() * 4),
                e_cnt,
                n,
                k,
                num_tokens,
                bins.topk,
                group_size,
                bits,
                act_mode,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let x_c = x.contiguous()?;
            let wg_c = w_gate.contiguous()?;
            let sg_c = s_gate.contiguous()?;
            let bg_c = b_gate.contiguous()?;
            let wu_c = w_up.contiguous()?;
            let su_c = s_up.contiguous()?;
            let bu_c = b_up.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (wgs, wgl) = wg_c.storage_and_layout();
            let (sgs, sgl) = sg_c.storage_and_layout();
            let (bgs, bgl) = bg_c.storage_and_layout();
            let (wus, wul) = wu_c.storage_and_layout();
            let (sus, sul) = su_c.storage_and_layout();
            let (bus, bul) = bu_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Rocm(xr),
                Storage::Rocm(wgr),
                Storage::Rocm(sgr),
                Storage::Rocm(bgr),
                Storage::Rocm(wur),
                Storage::Rocm(sur),
                Storage::Rocm(bur),
                Storage::Rocm(offr),
                Storage::Rocm(rowr),
            ) = (
                &*xs, &*wgs, &*sgs, &*bgs, &*wus, &*sus, &*bus, &*offs, &*rows,
            )
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_gate_up_silu_dsl(
                dtype,
                (xr, xl.start_offset()),
                (wgr, wgl.start_offset()),
                (sgr, sgl.start_offset()),
                (bgr, bgl.start_offset()),
                (wur, wul.start_offset()),
                (sur, sul.start_offset()),
                (bur, bul.start_offset()),
                (offr, offl.start_offset()),
                (rowr, rowl.start_offset()),
                e_cnt,
                n,
                k,
                num_tokens,
                bins.topk,
                group_size,
                bits,
                act_mode,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) if dtype == DType::F32 => {
            let x_c = x.contiguous()?;
            let wg_c = w_gate.contiguous()?;
            let sg_c = s_gate.contiguous()?;
            let bg_c = b_gate.contiguous()?;
            let wu_c = w_up.contiguous()?;
            let su_c = s_up.contiguous()?;
            let bu_c = b_up.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (wgs, wgl) = wg_c.storage_and_layout();
            let (sgs, sgl) = sg_c.storage_and_layout();
            let (bgs, bgl) = bg_c.storage_and_layout();
            let (wus, wul) = wu_c.storage_and_layout();
            let (sus, sul) = su_c.storage_and_layout();
            let (bus, bul) = bu_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            if xl.start_offset() != 0
                || wgl.start_offset() != 0
                || sgl.start_offset() != 0
                || bgl.start_offset() != 0
                || wul.start_offset() != 0
                || sul.start_offset() != 0
                || bul.start_offset() != 0
                || offl.start_offset() != 0
                || rowl.start_offset() != 0
            {
                return Ok(None);
            }
            let (
                Storage::Vulkan(xv),
                Storage::Vulkan(wgv),
                Storage::Vulkan(sgv),
                Storage::Vulkan(bgv),
                Storage::Vulkan(wuv),
                Storage::Vulkan(suv),
                Storage::Vulkan(buv),
                Storage::Vulkan(offv),
                Storage::Vulkan(rowv),
            ) = (
                &*xs, &*wgs, &*sgs, &*bgs, &*wus, &*sus, &*bus, &*offs, &*rows,
            )
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_gate_up_silu_dsl(
                xv, wgv, sgv, bgv, wuv, suv, buv, offv, rowv, e_cnt, n, k, num_tokens, bins.topk,
                group_size, bits, act_mode,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Fused AFQ down projection + router weighted combine (+ optional shared-expert residual).
/// `act: [T, topk, K]`, `expert_ids: [T, topk] U32`, `topk_weights: [T, topk] F32`,
/// `shared: Option<[T, N]>`. Returns `[T, N]`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_afq_down_weighted(
    act: &Tensor,
    w_down: &Tensor,
    s_down: &Tensor,
    b_down: &Tensor,
    expert_ids: &Tensor,
    topk_weights: &Tensor,
    shared: Option<&Tensor>,
    group_size: usize,
    bits: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = act.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || w_down.dtype() != DType::U32
        || s_down.dtype() != dtype
        || b_down.dtype() != dtype
    {
        return Ok(None);
    }
    let (num_tokens, topk, k) = match *act.dims() {
        [t, tk, kk] => (t, tk, kk),
        _ => return Ok(None),
    };
    let (e_cnt, n, k_packed) = match *w_down.dims() {
        [e, nn, kp] => (e, nn, kp),
        _ => return Ok(None),
    };
    if num_tokens == 0
        || topk == 0
        || e_cnt == 0
        || n == 0
        || !valid_afq_params(k, group_size, bits)
        || k_packed != (k * bits) / 32
        || s_down.dims() != [e_cnt, n, k / group_size]
        || b_down.dims() != [e_cnt, n, k / group_size]
        || expert_ids.dims() != [num_tokens, topk]
        || topk_weights.dims() != [num_tokens, topk]
    {
        return Ok(None);
    }
    if let Some(sh) = shared {
        if sh.dims() != [num_tokens, n] || sh.dtype() != dtype {
            return Ok(None);
        }
    }
    let ids_c = if expert_ids.dtype() == DType::U32 {
        expert_ids.contiguous()?
    } else {
        expert_ids.to_dtype(DType::U32)?.contiguous()?
    };
    let weights_c = if topk_weights.dtype() == DType::F32 {
        topk_weights.contiguous()?
    } else {
        topk_weights.to_dtype(DType::F32)?.contiguous()?
    };
    let out_shape = Shape::from((num_tokens, n));
    let has_shared = shared.is_some();
    match act.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let a_c = act.contiguous()?;
            let wd_c = w_down.contiguous()?;
            let sd_c = s_down.contiguous()?;
            let bd_c = b_down.contiguous()?;
            let sh_c = match shared {
                Some(sh) => sh.contiguous()?,
                None => a_c.clone(),
            };
            let (as_, al) = a_c.storage_and_layout();
            let (wds, wdl) = wd_c.storage_and_layout();
            let (sds, sdl) = sd_c.storage_and_layout();
            let (bds, bdl) = bd_c.storage_and_layout();
            let (ids, idl) = ids_c.storage_and_layout();
            let (ws, wl) = weights_c.storage_and_layout();
            let (shs, shl) = sh_c.storage_and_layout();
            let (
                Storage::Cuda(ac),
                Storage::Cuda(wdc),
                Storage::Cuda(sdc),
                Storage::Cuda(bdc),
                Storage::Cuda(idc),
                Storage::Cuda(wc),
                Storage::Cuda(shc),
            ) = (&*as_, &*wds, &*sds, &*bds, &*ids, &*ws, &*shs)
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_down_weighted_dsl(
                dtype,
                (ac, al.start_offset()),
                (wdc, wdl.start_offset()),
                (sdc, sdl.start_offset()),
                (bdc, bdl.start_offset()),
                (idc, idl.start_offset()),
                (wc, wl.start_offset()),
                (shc, shl.start_offset()),
                num_tokens,
                n,
                k,
                topk,
                group_size,
                bits,
                has_shared,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let a_c = act.contiguous()?;
            let wd_c = w_down.contiguous()?;
            let sd_c = s_down.contiguous()?;
            let bd_c = b_down.contiguous()?;
            let sh_c = match shared {
                Some(sh) => sh.contiguous()?,
                None => a_c.clone(),
            };
            let (as_, al) = a_c.storage_and_layout();
            let (wds, wdl) = wd_c.storage_and_layout();
            let (sds, sdl) = sd_c.storage_and_layout();
            let (bds, bdl) = bd_c.storage_and_layout();
            let (ids, idl) = ids_c.storage_and_layout();
            let (ws, wl) = weights_c.storage_and_layout();
            let (shs, shl) = sh_c.storage_and_layout();
            let (
                Storage::Metal(am),
                Storage::Metal(wdm),
                Storage::Metal(sdm),
                Storage::Metal(bdm),
                Storage::Metal(idm),
                Storage::Metal(wm),
                Storage::Metal(shm),
            ) = (&*as_, &*wds, &*sds, &*bds, &*ids, &*ws, &*shs)
            else {
                return Ok(None);
            };
            let esz = dtype.size_in_bytes();
            let out = dev.moe_afq_down_weighted_dsl(
                dtype,
                (am.buffer(), al.start_offset() * esz),
                (wdm.buffer(), wdl.start_offset() * 4),
                (sdm.buffer(), sdl.start_offset() * esz),
                (bdm.buffer(), bdl.start_offset() * esz),
                (idm.buffer(), idl.start_offset() * 4),
                (wm.buffer(), wl.start_offset() * 4),
                (shm.buffer(), shl.start_offset() * esz),
                num_tokens,
                n,
                k,
                topk,
                group_size,
                bits,
                has_shared,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let a_c = act.contiguous()?;
            let wd_c = w_down.contiguous()?;
            let sd_c = s_down.contiguous()?;
            let bd_c = b_down.contiguous()?;
            let sh_c = match shared {
                Some(sh) => sh.contiguous()?,
                None => a_c.clone(),
            };
            let (as_, al) = a_c.storage_and_layout();
            let (wds, wdl) = wd_c.storage_and_layout();
            let (sds, sdl) = sd_c.storage_and_layout();
            let (bds, bdl) = bd_c.storage_and_layout();
            let (ids, idl) = ids_c.storage_and_layout();
            let (ws, wl) = weights_c.storage_and_layout();
            let (shs, shl) = sh_c.storage_and_layout();
            let (
                Storage::Rocm(ar),
                Storage::Rocm(wdr),
                Storage::Rocm(sdr),
                Storage::Rocm(bdr),
                Storage::Rocm(idr),
                Storage::Rocm(wr),
                Storage::Rocm(shr),
            ) = (&*as_, &*wds, &*sds, &*bds, &*ids, &*ws, &*shs)
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_down_weighted_dsl(
                dtype,
                (ar, al.start_offset()),
                (wdr, wdl.start_offset()),
                (sdr, sdl.start_offset()),
                (bdr, bdl.start_offset()),
                (idr, idl.start_offset()),
                (wr, wl.start_offset()),
                (shr, shl.start_offset()),
                num_tokens,
                n,
                k,
                topk,
                group_size,
                bits,
                has_shared,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) if dtype == DType::F32 => {
            let a_c = act.contiguous()?;
            let wd_c = w_down.contiguous()?;
            let sd_c = s_down.contiguous()?;
            let bd_c = b_down.contiguous()?;
            let sh_c = match shared {
                Some(sh) => sh.contiguous()?,
                None => a_c.clone(),
            };
            let (as_, al) = a_c.storage_and_layout();
            let (wds, wdl) = wd_c.storage_and_layout();
            let (sds, sdl) = sd_c.storage_and_layout();
            let (bds, bdl) = bd_c.storage_and_layout();
            let (ids, idl) = ids_c.storage_and_layout();
            let (ws, wl) = weights_c.storage_and_layout();
            let (shs, shl) = sh_c.storage_and_layout();
            if al.start_offset() != 0
                || wdl.start_offset() != 0
                || sdl.start_offset() != 0
                || bdl.start_offset() != 0
                || idl.start_offset() != 0
                || wl.start_offset() != 0
                || shl.start_offset() != 0
            {
                return Ok(None);
            }
            let (
                Storage::Vulkan(av),
                Storage::Vulkan(wdv),
                Storage::Vulkan(sdv),
                Storage::Vulkan(bdv),
                Storage::Vulkan(idv),
                Storage::Vulkan(wv),
                Storage::Vulkan(shv),
            ) = (&*as_, &*wds, &*sds, &*bds, &*ids, &*ws, &*shs)
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_down_weighted_dsl(
                av, wdv, sdv, bdv, idv, wv, shv, num_tokens, n, k, topk, group_size, bits,
                has_shared,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Persistent CSR-grouped AFQ projection (`x: [T, K] | [T, 1, K] | [T, topk, K]`, output `[T, topk, N]`).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_afq_grouped_proj(
    x: &Tensor,
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    expert_ids: &Tensor,
    num_experts: usize,
    group_size: usize,
    bits: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let Some(bins) = build_moe_csr_bins(expert_ids, num_experts)? else {
        return Ok(None);
    };
    try_moe_afq_grouped_proj_with_bins(x, w_q, scales, biases, &bins, group_size, bits)
}

/// Persistent CSR-grouped AFQ projection reusing pre-computed [`MoeCsrBins`].
#[allow(clippy::too_many_arguments)]
pub fn try_moe_afq_grouped_proj_with_bins(
    x: &Tensor,
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bins: &MoeCsrBins,
    group_size: usize,
    bits: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || w_q.dtype() != DType::U32
        || scales.dtype() != dtype
        || biases.dtype() != dtype
    {
        return Ok(None);
    }
    let (num_tokens, x_has_slot, k) = match *x.dims() {
        [t, kk] => (t, false, kk),
        [t, 1, kk] => (t, false, kk),
        [t, tk, kk] if tk == bins.topk => (t, true, kk),
        _ => return Ok(None),
    };
    let (e_cnt, n, k_packed) = match *w_q.dims() {
        [e, nn, kp] => (e, nn, kp),
        _ => return Ok(None),
    };
    if num_tokens != bins.num_tokens
        || e_cnt != bins.num_experts
        || n == 0
        || !valid_afq_params(k, group_size, bits)
        || k_packed != (k * bits) / 32
        || scales.dims() != [e_cnt, n, k / group_size]
        || biases.dims() != [e_cnt, n, k / group_size]
    {
        return Ok(None);
    }
    let out_shape = Shape::from((num_tokens, bins.topk, n));
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let x_c = x.contiguous()?;
            let w_c = w_q.contiguous()?;
            let s_c = scales.contiguous()?;
            let b_c = biases.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (bs, bl) = b_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Cuda(xc),
                Storage::Cuda(wc),
                Storage::Cuda(sc),
                Storage::Cuda(bc),
                Storage::Cuda(offc),
                Storage::Cuda(rowc),
            ) = (&*xs, &*ws, &*ss, &*bs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_grouped_proj_dsl(
                dtype,
                (xc, xl.start_offset()),
                (wc, wl.start_offset()),
                (sc, sl.start_offset()),
                (bc, bl.start_offset()),
                (offc, offl.start_offset()),
                (rowc, rowl.start_offset()),
                e_cnt,
                n,
                k,
                num_tokens,
                bins.topk,
                group_size,
                bits,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let x_c = x.contiguous()?;
            let w_c = w_q.contiguous()?;
            let s_c = scales.contiguous()?;
            let b_c = biases.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (bs, bl) = b_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Metal(xm),
                Storage::Metal(wm),
                Storage::Metal(sm),
                Storage::Metal(bm),
                Storage::Metal(offm),
                Storage::Metal(rowm),
            ) = (&*xs, &*ws, &*ss, &*bs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let esz = dtype.size_in_bytes();
            let out = dev.moe_afq_grouped_proj_dsl(
                dtype,
                (xm.buffer(), xl.start_offset() * esz),
                (wm.buffer(), wl.start_offset() * 4),
                (sm.buffer(), sl.start_offset() * esz),
                (bm.buffer(), bl.start_offset() * esz),
                (offm.buffer(), offl.start_offset() * 4),
                (rowm.buffer(), rowl.start_offset() * 4),
                e_cnt,
                n,
                k,
                num_tokens,
                bins.topk,
                group_size,
                bits,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let x_c = x.contiguous()?;
            let w_c = w_q.contiguous()?;
            let s_c = scales.contiguous()?;
            let b_c = biases.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (bs, bl) = b_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Rocm(xr),
                Storage::Rocm(wr),
                Storage::Rocm(sr),
                Storage::Rocm(br),
                Storage::Rocm(offr),
                Storage::Rocm(rowr),
            ) = (&*xs, &*ws, &*ss, &*bs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_grouped_proj_dsl(
                dtype,
                (xr, xl.start_offset()),
                (wr, wl.start_offset()),
                (sr, sl.start_offset()),
                (br, bl.start_offset()),
                (offr, offl.start_offset()),
                (rowr, rowl.start_offset()),
                e_cnt,
                n,
                k,
                num_tokens,
                bins.topk,
                group_size,
                bits,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) if dtype == DType::F32 => {
            let x_c = x.contiguous()?;
            let w_c = w_q.contiguous()?;
            let s_c = scales.contiguous()?;
            let b_c = biases.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (bs, bl) = b_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            if xl.start_offset() != 0
                || wl.start_offset() != 0
                || sl.start_offset() != 0
                || bl.start_offset() != 0
                || offl.start_offset() != 0
                || rowl.start_offset() != 0
            {
                return Ok(None);
            }
            let (
                Storage::Vulkan(xv),
                Storage::Vulkan(wv),
                Storage::Vulkan(sv),
                Storage::Vulkan(bv),
                Storage::Vulkan(offv),
                Storage::Vulkan(rowv),
            ) = (&*xs, &*ws, &*ss, &*bs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_afq_grouped_proj_dsl(
                xv, wv, sv, bv, offv, rowv, e_cnt, n, k, num_tokens, bins.topk, group_size, bits,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Persistent CSR-grouped ternary `PQ2_0` MoE projection over verbatim GGUF 34-byte blocks (`U32`).
pub fn try_moe_grouped_pq2_0(
    wq_u32: &Tensor,
    x: &Tensor,
    expert_ids: &Tensor,
    num_experts: usize,
    n: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let Some(bins) = build_moe_csr_bins(expert_ids, num_experts)? else {
        return Ok(None);
    };
    try_moe_grouped_pq2_0_with_bins(wq_u32, x, &bins, n, k)
}

/// Persistent CSR-grouped ternary `PQ2_0` MoE projection reusing pre-computed [`MoeCsrBins`].
pub fn try_moe_grouped_pq2_0_with_bins(
    wq_u32: &Tensor,
    x: &Tensor,
    bins: &MoeCsrBins,
    n: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() || n == 0 || k == 0 || !k.is_multiple_of(128) {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) || wq_u32.dtype() != DType::U32 {
        return Ok(None);
    }
    let (num_tokens, x_has_slot, xk) = match *x.dims() {
        [t, kk] => (t, false, kk),
        [t, 1, kk] => (t, false, kk),
        [t, tk, kk] if tk == bins.topk => (t, true, kk),
        _ => return Ok(None),
    };
    let min_words = (34 * bins.num_experts * n * (k / 128)).div_ceil(4);
    if num_tokens != bins.num_tokens || xk != k || wq_u32.elem_count() < min_words {
        return Ok(None);
    }
    let out_shape = Shape::from((num_tokens, bins.topk, n));
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (Storage::Cuda(wc), Storage::Cuda(xc), Storage::Cuda(offc), Storage::Cuda(rowc)) =
                (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_grouped_pq2_0_dsl(
                dtype,
                (wc, wl.start_offset()),
                (xc, xl.start_offset()),
                (offc, offl.start_offset()),
                (rowc, rowl.start_offset()),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Metal(wm),
                Storage::Metal(xm),
                Storage::Metal(offm),
                Storage::Metal(rowm),
            ) = (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let esz = dtype.size_in_bytes();
            let out = dev.moe_grouped_pq2_0_dsl(
                dtype,
                (wm.buffer(), wl.start_offset() * 4),
                (xm.buffer(), xl.start_offset() * esz),
                (offm.buffer(), offl.start_offset() * 4),
                (rowm.buffer(), rowl.start_offset() * 4),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (Storage::Rocm(wr), Storage::Rocm(xr), Storage::Rocm(offr), Storage::Rocm(rowr)) =
                (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_grouped_pq2_0_dsl(
                dtype,
                (wr, wl.start_offset()),
                (xr, xl.start_offset()),
                (offr, offl.start_offset()),
                (rowr, rowl.start_offset()),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) if dtype == DType::F32 => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            if wl.start_offset() != 0
                || xl.start_offset() != 0
                || offl.start_offset() != 0
                || rowl.start_offset() != 0
            {
                return Ok(None);
            }
            let (
                Storage::Vulkan(wv),
                Storage::Vulkan(xv),
                Storage::Vulkan(offv),
                Storage::Vulkan(rowv),
            ) = (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_grouped_pq2_0_dsl(
                wv,
                xv,
                offv,
                rowv,
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Persistent CSR-grouped GGUF `Q4_K` MoE projection over verbatim 144-byte superblocks (`U32`).
pub fn try_moe_grouped_q4k(
    wq_u32: &Tensor,
    x: &Tensor,
    expert_ids: &Tensor,
    num_experts: usize,
    n: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let Some(bins) = build_moe_csr_bins(expert_ids, num_experts)? else {
        return Ok(None);
    };
    try_moe_grouped_q4k_with_bins(wq_u32, x, &bins, n, k)
}

/// Persistent CSR-grouped GGUF `Q4_K` MoE projection reusing pre-computed [`MoeCsrBins`].
pub fn try_moe_grouped_q4k_with_bins(
    wq_u32: &Tensor,
    x: &Tensor,
    bins: &MoeCsrBins,
    n: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() || n == 0 || k == 0 || !k.is_multiple_of(256) {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) || wq_u32.dtype() != DType::U32 {
        return Ok(None);
    }
    let (num_tokens, x_has_slot, xk) = match *x.dims() {
        [t, kk] => (t, false, kk),
        [t, 1, kk] => (t, false, kk),
        [t, tk, kk] if tk == bins.topk => (t, true, kk),
        _ => return Ok(None),
    };
    let min_words = 36 * bins.num_experts * n * (k / 256);
    if num_tokens != bins.num_tokens || xk != k || wq_u32.elem_count() < min_words {
        return Ok(None);
    }
    let out_shape = Shape::from((num_tokens, bins.topk, n));
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (Storage::Cuda(wc), Storage::Cuda(xc), Storage::Cuda(offc), Storage::Cuda(rowc)) =
                (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_grouped_q4k_dsl(
                dtype,
                (wc, wl.start_offset()),
                (xc, xl.start_offset()),
                (offc, offl.start_offset()),
                (rowc, rowl.start_offset()),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Metal(wm),
                Storage::Metal(xm),
                Storage::Metal(offm),
                Storage::Metal(rowm),
            ) = (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let esz = dtype.size_in_bytes();
            let out = dev.moe_grouped_q4k_dsl(
                dtype,
                (wm.buffer(), wl.start_offset() * 4),
                (xm.buffer(), xl.start_offset() * esz),
                (offm.buffer(), offl.start_offset() * 4),
                (rowm.buffer(), rowl.start_offset() * 4),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (Storage::Rocm(wr), Storage::Rocm(xr), Storage::Rocm(offr), Storage::Rocm(rowr)) =
                (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_grouped_q4k_dsl(
                dtype,
                (wr, wl.start_offset()),
                (xr, xl.start_offset()),
                (offr, offl.start_offset()),
                (rowr, rowl.start_offset()),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) if dtype == DType::F32 => {
            let w_c = wq_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            if wl.start_offset() != 0
                || xl.start_offset() != 0
                || offl.start_offset() != 0
                || rowl.start_offset() != 0
            {
                return Ok(None);
            }
            let (
                Storage::Vulkan(wv),
                Storage::Vulkan(xv),
                Storage::Vulkan(offv),
                Storage::Vulkan(rowv),
            ) = (&*ws, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_grouped_q4k_dsl(
                wv,
                xv,
                offv,
                rowv,
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Persistent CSR-grouped OCP MXFP4 (E2M1 + packed E8M0 block-32 scales) MoE projection.
pub fn try_moe_mxfp4_grouped_proj(
    w_fp4_u32: &Tensor,
    scales_e8m0_u32: &Tensor,
    x: &Tensor,
    expert_ids: &Tensor,
    num_experts: usize,
    n: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() {
        return Ok(None);
    }
    let Some(bins) = build_moe_csr_bins(expert_ids, num_experts)? else {
        return Ok(None);
    };
    try_moe_mxfp4_grouped_proj_with_bins(w_fp4_u32, scales_e8m0_u32, x, &bins, n, k)
}

/// Persistent CSR-grouped OCP MXFP4 MoE projection reusing pre-computed [`MoeCsrBins`].
pub fn try_moe_mxfp4_grouped_proj_with_bins(
    w_fp4_u32: &Tensor,
    scales_e8m0_u32: &Tensor,
    x: &Tensor,
    bins: &MoeCsrBins,
    n: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    if !zen6_dsl_enabled() || n == 0 || k == 0 || !k.is_multiple_of(32) {
        return Ok(None);
    }
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || w_fp4_u32.dtype() != DType::U32
        || scales_e8m0_u32.dtype() != DType::U32
    {
        return Ok(None);
    }
    let (num_tokens, x_has_slot, xk) = match *x.dims() {
        [t, kk] => (t, false, kk),
        [t, 1, kk] => (t, false, kk),
        [t, tk, kk] if tk == bins.topk => (t, true, kk),
        _ => return Ok(None),
    };
    let min_w = bins.num_experts * n * (k / 8);
    let min_s = (bins.num_experts * n * (k / 32)).div_ceil(4);
    if num_tokens != bins.num_tokens
        || xk != k
        || w_fp4_u32.elem_count() < min_w
        || scales_e8m0_u32.elem_count() < min_s
    {
        return Ok(None);
    }
    let out_shape = Shape::from((num_tokens, bins.topk, n));
    match x.device() {
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(dev) => {
            let w_c = w_fp4_u32.contiguous()?;
            let s_c = scales_e8m0_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Cuda(wc),
                Storage::Cuda(sc),
                Storage::Cuda(xc),
                Storage::Cuda(offc),
                Storage::Cuda(rowc),
            ) = (&*ws, &*ss, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_mxfp4_grouped_proj_dsl(
                dtype,
                (wc, wl.start_offset()),
                (sc, sl.start_offset()),
                (xc, xl.start_offset()),
                (offc, offl.start_offset()),
                (rowc, rowl.start_offset()),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Cuda(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "metal")]
        crate::Device::Metal(dev) => {
            let w_c = w_fp4_u32.contiguous()?;
            let s_c = scales_e8m0_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Metal(wm),
                Storage::Metal(sm),
                Storage::Metal(xm),
                Storage::Metal(offm),
                Storage::Metal(rowm),
            ) = (&*ws, &*ss, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let esz = dtype.size_in_bytes();
            let out = dev.moe_mxfp4_grouped_proj_dsl(
                dtype,
                (wm.buffer(), wl.start_offset() * 4),
                (sm.buffer(), sl.start_offset() * 4),
                (xm.buffer(), xl.start_offset() * esz),
                (offm.buffer(), offl.start_offset() * 4),
                (rowm.buffer(), rowl.start_offset() * 4),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(dev) => {
            let w_c = w_fp4_u32.contiguous()?;
            let s_c = scales_e8m0_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            let (
                Storage::Rocm(wr),
                Storage::Rocm(sr),
                Storage::Rocm(xr),
                Storage::Rocm(offr),
                Storage::Rocm(rowr),
            ) = (&*ws, &*ss, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_mxfp4_grouped_proj_dsl(
                dtype,
                (wr, wl.start_offset()),
                (sr, sl.start_offset()),
                (xr, xl.start_offset()),
                (offr, offl.start_offset()),
                (rowr, rowl.start_offset()),
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Rocm(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(dev) if dtype == DType::F32 => {
            let w_c = w_fp4_u32.contiguous()?;
            let s_c = scales_e8m0_u32.contiguous()?;
            let x_c = x.contiguous()?;
            let off_c = bins.offsets.contiguous()?;
            let row_c = bins.rowids.contiguous()?;
            let (ws, wl) = w_c.storage_and_layout();
            let (ss, sl) = s_c.storage_and_layout();
            let (xs, xl) = x_c.storage_and_layout();
            let (offs, offl) = off_c.storage_and_layout();
            let (rows, rowl) = row_c.storage_and_layout();
            if wl.start_offset() != 0
                || sl.start_offset() != 0
                || xl.start_offset() != 0
                || offl.start_offset() != 0
                || rowl.start_offset() != 0
            {
                return Ok(None);
            }
            let (
                Storage::Vulkan(wv),
                Storage::Vulkan(sv),
                Storage::Vulkan(xv),
                Storage::Vulkan(offv),
                Storage::Vulkan(rowv),
            ) = (&*ws, &*ss, &*xs, &*offs, &*rows)
            else {
                return Ok(None);
            };
            let out = dev.moe_mxfp4_grouped_proj_dsl(
                wv,
                sv,
                xv,
                offv,
                rowv,
                bins.num_experts,
                n,
                k,
                num_tokens,
                bins.topk,
                x_has_slot,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Vulkan(out),
                out_shape,
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}
