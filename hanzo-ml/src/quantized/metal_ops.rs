use super::QMetalStorage;
use crate::backend::BackendStorage;
use crate::{DType, MetalStorage, Result, Shape};

impl QMetalStorage {
    /// One expert's quantized weights `[n, k]` times `x` `[m, k]` (contiguous f32), read straight out
    /// of the resident `[E, n, k]` bank at byte offset `weight_offset` -- no dequant, no copy.
    /// Returns `[m, n]` f32. Decode (m==1) uses the matvec kernel (same as `fwd_mv`); prefill (m>1)
    /// uses the matmul kernel (same as `fwd`), each just offset into the bank by `weight_offset`.
    fn moe_expert_matmul(
        &self,
        x: &MetalStorage,
        weight_offset: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<MetalStorage> {
        use crate::MetalError;
        let device = self.device.clone();
        let dst = device.new_buffer(m * n, DType::F32, "moe_expert_matmul")?;
        let dtype: hanzo_metal_kernels::GgmlDType = self.dtype.try_into()?;
        let encoder = device.command_encoder()?;
        if m == 1 {
            hanzo_metal_kernels::call_quantized_matmul_mv_t_offset(
                device.device(),
                &encoder,
                device.kernels(),
                dtype,
                (1, 1, n, k),
                x.buffer(),
                0,
                &self.buffer,
                weight_offset,
                0,
                &dst,
                false,
            )
            .map_err(MetalError::from)?;
        } else {
            // src0 = weight [n, k], src1 = x [m, k] (both 4D-padded, contiguous), as in `fwd`.
            let bs = self.dtype.block_size() as f32;
            let ts = self.dtype.type_size() as f32;
            let w_l = crate::Layout::contiguous(&[1, 1, n, k]);
            let w_stride = w_l
                .stride()
                .iter()
                .map(|x| (*x as f32 * (ts / bs)) as usize)
                .collect::<Vec<_>>();
            let x_l = crate::Layout::contiguous(&[1, 1, m, k]);
            let x_stride = x_l
                .stride()
                .iter()
                .map(|x| x * DType::F32.size_in_bytes())
                .collect::<Vec<_>>();
            hanzo_metal_kernels::call_quantized_matmul_mm_t_offset(
                device.device(),
                &encoder,
                device.kernels(),
                dtype,
                w_l.dims(),
                &w_stride,
                &self.buffer,
                weight_offset,
                x_l.dims(),
                &x_stride,
                x.buffer(),
                0,
                &[1, 1, m, n],
                0,
                &dst,
                false,
            )
            .map_err(MetalError::from)?;
        }
        drop(encoder); // dbc-validation: release CommandsGuard borrow of `device` before move
        Ok(MetalStorage::new(dst, device, m * n, DType::F32))
    }

    /// Keep-quantized indexed MoE forward, mirroring the CUDA fused path but on Metal's unified
    /// memory: the `[E, n, k]` GGUF expert bank stays quantized in `self.buffer` (no whole-bank
    /// dequant, the multi-GB f32 OOM), and each routed expert's matvec reads its slice by byte
    /// offset via the native quant matvec kernel. Slots are grouped by expert host-side (router ids
    /// are tiny), gathered, run, and scattered back -- cost scales with active experts, not E.
    pub fn indexed_moe_forward(
        &self,
        self_shape: &Shape,   // [num_experts, n, k]
        input: &MetalStorage, // [t, 1 (gate/up) or topk (down), k]
        input_l: &crate::Layout,
        ids: &MetalStorage, // [t, topk]
        ids_l: &crate::Layout,
    ) -> Result<(MetalStorage, Shape)> {
        // Fused ggml `mul_mv_id` (decode) / `mul_mm_id` (prefill): ONE dispatch computes every routed
        // (token, expert-slot) product, reading the expert id per row from the on-device `ids` buffer.
        // Replaces the per-expert host loop -- which did an `ids.to_vec1` device->host sync plus a
        // gather/matmul/scatter per expert, per projection, per layer. The [E, n, k] GGUF bank stays
        // quantized and resident in `self.buffer`; each expert block is `expert_bytes` apart.
        let device = self.device.clone();
        let (e_cnt, n, k) = self_shape.dims3()?;
        let (t, topk) = ids_l.shape().dims2()?;
        let s = input_l.shape().dim(1)?; // 1 (gate/up: shared input) or topk (down: per-slot)

        // Mirrors the CUDA indexed-MoE contract: inputs arrive contiguous at offset 0.
        if !input_l.is_contiguous() || input_l.start_offset() != 0 {
            crate::bail!("indexed_moe_forward: input must be contiguous at offset 0");
        }
        if !ids_l.is_contiguous() || ids_l.start_offset() != 0 {
            crate::bail!("indexed_moe_forward: ids must be contiguous at offset 0");
        }

        let block_size = self.dtype.block_size();
        let type_size = self.dtype.type_size();
        if !k.is_multiple_of(block_size) {
            crate::bail!("indexed_moe_forward: k {k} not a multiple of block size {block_size}");
        }
        let expert_bytes = n * (k / block_size) * type_size;
        // Metal setBuffer:offset: needs a 4-byte-aligned offset; holds for every GGML block size at
        // even n, which real weight dims always are. Fail loudly otherwise.
        if !expert_bytes.is_multiple_of(4) {
            crate::bail!(
                "indexed_moe_forward: expert stride {expert_bytes} bytes not 4-byte aligned"
            );
        }

        let kdtype: hanzo_metal_kernels::GgmlDType = self.dtype.try_into()?;
        // Decode and small speculative verification blocks (t <= 12, where E[tokens/expert] < 1.5)
        // stay in BF16 via mul_mv_id_bf16 (zero F32 cast, only t*topk active dispatches).
        // Larger prefill batches (t > 12) ride GPU-binned mul_mm_id (15x faster prefill).
        let use_bf16_mv = t <= 12
            && input.dtype() == DType::BF16
            && matches!(
                kdtype,
                hanzo_metal_kernels::GgmlDType::Q4K
                    | hanzo_metal_kernels::GgmlDType::Q6K
                    | hanzo_metal_kernels::GgmlDType::PQ2_0
                    | hanzo_metal_kernels::GgmlDType::PTQ1_0
                    | hanzo_metal_kernels::GgmlDType::Q1_0
                    | hanzo_metal_kernels::GgmlDType::Q2_0
            );

        let none = crate::op::BackpropOp::none();

        // Only cast ids when not already U32 (input_l/ids_l are already verified contiguous @ 0).
        let ids_u32_owned = if ids.dtype() == DType::U32 {
            None
        } else {
            let ids_t = crate::tensor::from_storage(
                crate::Storage::Metal(ids.clone()),
                ids_l.shape().clone(),
                none.clone(),
                false,
            );
            Some(ids_t.to_dtype(DType::U32)?.contiguous()?)
        };
        let ids_guard = ids_u32_owned.as_ref().map(|t| t.storage_and_layout());
        let ids_buf = match ids_guard.as_ref() {
            Some((store, _)) => match &**store {
                crate::Storage::Metal(st) => st.buffer(),
                _ => crate::bail!("indexed_moe_forward: ids not on metal after contiguous()"),
            },
            None => ids.buffer(),
        };

        if use_bf16_mv {
            let dst = device.new_buffer(t * topk * n, DType::BF16, "moe_mv_id_bf16")?;
            {
                let encoder = device.command_encoder()?;
                hanzo_metal_kernels::call_mul_mv_id_bf16(
                    device.device(),
                    &encoder,
                    device.kernels(),
                    kdtype,
                    e_cnt,
                    n,
                    k,
                    t,
                    topk,
                    s,
                    expert_bytes,
                    &self.buffer,
                    0,
                    input.buffer(),
                    0,
                    ids_buf,
                    0,
                    &dst,
                    0,
                )
                .map_err(crate::MetalError::from)?;
            }
            let out_storage = MetalStorage::new(dst, device, t * topk * n, DType::BF16);
            return Ok((out_storage, (t, topk, n).into()));
        }

        // src1: [t, s, k] contiguous f32, resident on the Metal device.
        let x_f32_owned = if input.dtype() == DType::F32 {
            None
        } else {
            let input_t = crate::tensor::from_storage(
                crate::Storage::Metal(input.clone()),
                input_l.shape().clone(),
                none,
                false,
            );
            Some(input_t.to_dtype(DType::F32)?.contiguous()?)
        };
        let x_guard = x_f32_owned.as_ref().map(|t| t.storage_and_layout());
        let x_buf = match x_guard.as_ref() {
            Some((store, _)) => match &**store {
                crate::Storage::Metal(st) => st.buffer(),
                _ => crate::bail!("indexed_moe_forward: x not on metal after contiguous()"),
            },
            None => input.buffer(),
        };

        let dst = device.new_buffer(t * topk * n, DType::F32, "moe_mv_id")?;

        if t > 12 {
            let counts = device.new_buffer(e_cnt.max(1), DType::U32, "moe_bin_counts")?;
            let offsets = device.new_buffer(e_cnt + 1, DType::U32, "moe_bin_offsets")?;
            let cursor = device.new_buffer(e_cnt.max(1), DType::U32, "moe_bin_cursor")?;
            let rowids = device.new_buffer((t * topk * 2).max(2), DType::U32, "moe_bin_rowids")?;
            if crate::zen6::zen6_dsl_enabled() && e_cnt > 0 && e_cnt <= 512 {
                device.moe_bin_ids_dsl(
                    (ids_buf, 0),
                    (&counts, 0),
                    (&offsets, 0),
                    (&cursor, 0),
                    (&rowids, 0),
                    t,
                    topk,
                    e_cnt,
                )?;
            } else {
                let encoder = device.command_encoder()?;
                hanzo_metal_kernels::call_moe_bin_ids(
                    device.device(),
                    &encoder,
                    device.kernels(),
                    e_cnt,
                    t,
                    topk,
                    ids_buf,
                    0,
                    &counts,
                    &offsets,
                    &cursor,
                    &rowids,
                )
                .map_err(crate::MetalError::from)?;
            }
            let encoder = device.command_encoder()?;
            hanzo_metal_kernels::call_mul_mm_id(
                device.device(),
                &encoder,
                device.kernels(),
                kdtype,
                e_cnt,
                n,
                k,
                t,
                topk,
                s,
                expert_bytes,
                &self.buffer,
                0,
                x_buf,
                0,
                &offsets,
                &rowids,
                &dst,
                0,
            )
            .map_err(crate::MetalError::from)?;
        } else {
            let encoder = device.command_encoder()?;
            hanzo_metal_kernels::call_mul_mv_id(
                device.device(),
                &encoder,
                device.kernels(),
                kdtype,
                e_cnt,
                n,
                k,
                t,
                topk,
                s,
                expert_bytes,
                &self.buffer,
                0,
                x_buf,
                0,
                ids_buf,
                0,
                &dst,
                0,
            )
            .map_err(crate::MetalError::from)?;
        }

        let out_storage = MetalStorage::new(dst, device, t * topk * n, DType::F32);
        Ok((out_storage, (t, topk, n).into()))
    }
}

pub fn hadamard_fwht(
    x: &crate::Tensor,
    signs: Option<&crate::Tensor>,
    block_size: usize,
    is_inverse: bool,
    out_dtype: DType,
) -> Result<crate::Tensor> {
    use crate::MetalError;

    let orig_shape = x.shape().clone();
    let Some(&width) = orig_shape.dims().last() else {
        crate::bail!("hadamard_fwht expects rank >= 1");
    };
    let elem_count = orig_shape.elem_count();
    let total_blocks = elem_count / block_size;
    let x = x.contiguous()?;
    if total_blocks == 0 {
        return x.to_dtype(out_dtype);
    }

    let signs_contig = match signs {
        Some(s) => {
            if s.elem_count() != width {
                crate::bail!(
                    "hadamard_fwht signs len {} != width {width}",
                    s.elem_count()
                );
            }
            let s_f32 = if s.dtype() == DType::F32 {
                s.contiguous()?
            } else {
                s.to_dtype(DType::F32)?.contiguous()?
            };
            Some(s_f32)
        }
        None => None,
    };

    let map_dtype = |dt: DType| -> Result<hanzo_metal_kernels::DType> {
        match dt {
            DType::F32 => Ok(hanzo_metal_kernels::DType::F32),
            DType::F16 => Ok(hanzo_metal_kernels::DType::F16),
            DType::BF16 => Ok(hanzo_metal_kernels::DType::BF16),
            other => crate::bail!("hadamard_fwht unsupported dtype {other:?}"),
        }
    };
    let in_kdt = map_dtype(x.dtype())?;
    let out_kdt = map_dtype(out_dtype)?;

    let (x_store, x_layout) = x.storage_and_layout();
    let crate::Storage::Metal(x_metal) = &*x_store else {
        crate::bail!("hadamard_fwht requires a Metal tensor");
    };
    let device = x_metal.device().clone();
    let x_offset = x_layout.start_offset() * x.dtype().size_in_bytes();

    let signs_guard = signs_contig.as_ref().map(|s| s.storage_and_layout());
    let signs_arg = if let Some((s_store, s_layout)) = signs_guard.as_ref() {
        let crate::Storage::Metal(s_metal) = &**s_store else {
            crate::bail!("hadamard_fwht signs must be on Metal");
        };
        Some((
            s_metal.buffer(),
            s_layout.start_offset() * DType::F32.size_in_bytes(),
        ))
    } else {
        None
    };

    let dst = device
        .new_buffer_builder()
        .with_size_for(elem_count, out_dtype)
        .with_label("hadamard_fwht")
        .build()?;
    {
        let encoder = device.command_encoder()?;
        hanzo_metal_kernels::call_hadamard_fwht(
            device.device(),
            &encoder,
            device.kernels(),
            in_kdt,
            out_kdt,
            x_metal.buffer(),
            x_offset,
            signs_arg,
            &dst,
            0,
            block_size,
            width,
            is_inverse,
            total_blocks,
        )
        .map_err(MetalError::from)?;
    }
    drop(signs_guard);
    drop(x_store);
    let out_storage = MetalStorage::new(dst, device, elem_count, out_dtype);
    Ok(crate::tensor::from_storage(
        crate::Storage::Metal(out_storage),
        orig_shape,
        crate::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(test)]
mod moe_metal_tests {
    use crate::quantized::{GgmlDType, QMatMul, QTensor};
    use crate::{DType, Device, Result, Tensor};

    #[test]
    fn metal_indexed_moe_bf16_verify_and_binned_prefill_match_cpu() -> Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (n_experts, n, k, topk) = (16usize, 128usize, 256usize, 4usize);

        for ggml_dt in [GgmlDType::Q4K, GgmlDType::Q6K] {
            let w_data: Vec<f32> = (0..n_experts * n * k)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.01)
                .collect();
            let w_cpu = Tensor::from_vec(w_data, (n_experts, n, k), &cpu)?;
            let qt_cpu = QTensor::quantize(&w_cpu, ggml_dt)?;
            let qt_metal = QTensor::quantize(&w_cpu.to_device(&metal)?, ggml_dt)?;
            let qmm_cpu = QMatMul::from_qtensor(qt_cpu)?;
            let qmm_metal = QMatMul::from_qtensor(qt_metal)?;

            for &(t, s, dt) in &[
                (8usize, 1usize, DType::BF16),
                (8usize, topk, DType::BF16),
                (64usize, 1usize, DType::BF16),
                (64usize, topk, DType::F32),
            ] {
                let x_data: Vec<f32> = (0..t * s * k)
                    .map(|i| (((i * 29 + 7) % 61) as f32 - 30.0) * 0.02)
                    .collect();
                let x_cpu = Tensor::from_vec(x_data, (t, s, k), &cpu)?;
                let x_metal = x_cpu.to_device(&metal)?.to_dtype(dt)?;

                let mut id_data = Vec::with_capacity(t * topk);
                for tok in 0..t {
                    for slot in 0..topk {
                        id_data.push(((tok * 3 + slot * 5) % n_experts) as u32);
                    }
                }
                let ids_cpu = Tensor::from_vec(id_data.clone(), (t, topk), &cpu)?;
                let ids_metal = Tensor::from_vec(id_data, (t, topk), &metal)?;

                let y_ref = qmm_cpu
                    .indexed_moe_forward(&x_cpu, &ids_cpu)?
                    .to_dtype(DType::F32)?;
                let y_got = qmm_metal
                    .indexed_moe_forward(&x_metal, &ids_metal)?
                    .to_device(&cpu)?
                    .to_dtype(DType::F32)?;

                let max_diff = (&y_ref - &y_got)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    max_diff < 5e-2,
                    "indexed_moe mismatch ggml={ggml_dt:?} t={t} s={s} dt={dt:?}: max_diff={max_diff}"
                );
            }
        }
        Ok(())
    }
}
