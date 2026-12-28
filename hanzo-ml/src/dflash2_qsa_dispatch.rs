//! Modular backend dispatch helpers for `dflash2_qsa` (keeps `dflash2_qsa.rs` diff minimal).

#[allow(unused_imports)]
use crate::op::BackpropOp;
#[allow(unused_imports)]
use crate::{DType, Result, Storage, Tensor};

#[cfg(feature = "rocm")]
fn ensure_contiguous_view(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

#[cfg(feature = "vulkan")]
fn ensure_contiguous_offset_zero(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() && t.layout().start_offset() == 0 {
        Ok(t.clone())
    } else {
        t.force_contiguous()
    }
}

/// Dispatch `qsa_sparse_prefill` on ROCm via `RocmDevice::qsa_sparse_prefill_dsl`.
#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_rocm_qsa_sparse_prefill(
    dev: &crate::RocmDevice,
    dtype: DType,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    top_groups: &Tensor,
    bt: &Tensor,
    sparse_n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    blocks: usize,
    ratio: usize,
    pos_start: usize,
    kv_layout: u32,
    bs_arg: usize,
    xv_arg: usize,
) -> Result<Option<Tensor>> {
    let qc = ensure_contiguous_view(q)?;
    let kc = ensure_contiguous_view(k)?;
    let vc = ensure_contiguous_view(v)?;
    let tgc = ensure_contiguous_view(top_groups)?;
    let btc = ensure_contiguous_view(bt)?;
    let (qs, ql) = qc.storage_and_layout();
    let (ks, kl) = kc.storage_and_layout();
    let (vs, vl) = vc.storage_and_layout();
    let (tgs, tgl) = tgc.storage_and_layout();
    let (bts, btl) = btc.storage_and_layout();
    let (
        Storage::Rocm(qs),
        Storage::Rocm(ks),
        Storage::Rocm(vs),
        Storage::Rocm(tgs),
        Storage::Rocm(bts),
    ) = (&*qs, &*ks, &*vs, &*tgs, &*bts)
    else {
        return Ok(None);
    };
    let out = dev.qsa_sparse_prefill_dsl(
        dtype,
        (qs, ql.start_offset()),
        (ks, kl.start_offset()),
        (vs, vl.start_offset()),
        (tgs, tgl.start_offset()),
        (bts, btl.start_offset()),
        sparse_n,
        heads,
        kv_heads,
        head_dim,
        kv_stride,
        blocks,
        ratio,
        pos_start,
        kv_layout,
        bs_arg,
        xv_arg,
    )?;
    Ok(Some(Tensor::from_storage(
        Storage::Rocm(out),
        (heads, sparse_n, head_dim),
        BackpropOp::none(),
        false,
    )))
}

/// Dispatch packed-`U32` FP8 E4M3 `qsa_gather_paged_kv_fp8` on Vulkan.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_vulkan_qsa_gather_fp8_u32(
    dev: &crate::VulkanDevice,
    cache_u32: &Tensor,
    scale_f32: &Tensor,
    block_table: &Tensor,
    tokens: &Tensor,
    layout_kind: u32,
    heads: usize,
    dim: usize,
    block_size: usize,
    x_vec: usize,
    n_tokens: usize,
    out_dtype: DType,
) -> Result<Option<Tensor>> {
    let cc = ensure_contiguous_offset_zero(cache_u32)?;
    let sc = ensure_contiguous_offset_zero(scale_f32)?;
    let btc = ensure_contiguous_offset_zero(block_table)?;
    let tkc = ensure_contiguous_offset_zero(tokens)?;
    let (cs, _) = cc.storage_and_layout();
    let (scs, _) = sc.storage_and_layout();
    let (bts, _) = btc.storage_and_layout();
    let (tks, _) = tkc.storage_and_layout();
    let (Storage::Vulkan(cs), Storage::Vulkan(scs), Storage::Vulkan(bts), Storage::Vulkan(tks)) =
        (&*cs, &*scs, &*bts, &*tks)
    else {
        return Ok(None);
    };
    let out = dev.qsa_gather_paged_kv_fp8_dsl(
        cs,
        scs,
        bts,
        tks,
        layout_kind,
        heads,
        dim,
        block_size,
        x_vec,
        n_tokens,
    )?;
    let out_t = Tensor::from_storage(
        Storage::Vulkan(out),
        (heads, n_tokens, dim),
        BackpropOp::none(),
        false,
    );
    let out_t = if out_dtype == DType::F32 {
        out_t
    } else {
        out_t.to_dtype(out_dtype)?
    };
    Ok(Some(out_t))
}

#[cfg(test)]
mod tests {
    use crate::dflash2_qsa::{try_qsa_gather_paged_kv, try_qsa_sparse_prefill};
    use crate::{DType, Device, Tensor};

    #[test]
    fn rocm_qsa_sparse_prefill_hip_artifacts_exist_and_well_formed() {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/rocm/dsl");
        for (stem, entry) in [
            ("qsa_sparse_prefill_f32", "qsa_sparse_prefill_f_f32"),
            ("qsa_sparse_prefill_f16", "qsa_sparse_prefill_f_"),
            ("qsa_sparse_prefill_bf16", "qsa_sparse_prefill_f_"),
        ] {
            let p = base.join(format!("{stem}.hip"));
            let src = std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("missing {}: {e}", p.display()));
            assert!(src.contains("#include <hip/hip_runtime.h>"), "{stem}");
            assert!(
                src.contains(&format!("__launch_bounds__(64) {entry}(")),
                "{stem} missing entry {entry}"
            );
            assert!(src.contains("static_meta[14]"), "{stem} missing info_st");
        }
    }

    #[test]
    fn cpu_fallback_returns_none_for_qsa_sparse_prefill_and_packed_fp8() -> crate::Result<()> {
        let dev = Device::Cpu;
        let q = Tensor::zeros((2, 2, 16), DType::F32, &dev)?;
        let k = Tensor::zeros((1, 2, 8, 16), DType::F32, &dev)?;
        let v = Tensor::zeros((1, 2, 8, 16), DType::F32, &dev)?;
        let tg = Tensor::zeros((2, 1), DType::U32, &dev)?;
        assert!(try_qsa_sparse_prefill(&q, &k, &v, &tg, None, 2, 8, 4, 4, 0, 1, 1)?.is_none());

        let cache = Tensor::zeros((64,), DType::U32, &dev)?;
        let bt = Tensor::zeros((2,), DType::U32, &dev)?;
        let toks = Tensor::zeros((2,), DType::U32, &dev)?;
        assert!(try_qsa_gather_paged_kv(
            &cache,
            &bt,
            &toks,
            1,
            2,
            16,
            8,
            1,
            None,
            Some(DType::F32)
        )?
        .is_none());
        Ok(())
    }
}
