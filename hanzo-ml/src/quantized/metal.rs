use super::{GgmlDType, QStorage};
use crate::backend::BackendStorage;
use crate::{DType, Layout, MetalDevice, MetalStorage, Result, Shape, D};
use hanzo_metal_kernels::metal::Buffer;
use std::sync::{Arc, OnceLock};

/// Largest batch (`m`) routed to the batched matvec instead of the prefill GEMM in `fwd`. Below this
/// the matvec wins (weights stream once, reused across the m columns in cache); above it the GEMM's
/// tile-fill weight-reuse wins. MEASURED matvec/GEMM crossover on the K-quant decode weights (dbc M4
/// Max, Qwen3-1.7B-Q4_K_M): matvec 150 t/s at m=5, a TIE at m=9 (114 = 114 t/s), GEMM ahead by m=13.
/// Default 8 is the safe side of the tie. Do NOT raise this without re-measuring: above the crossover
/// the GEMM is faster; `ML_METAL_MATVEC_MAX` overrides it for that re-measurement.
fn metal_matvec_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        crate::ml_env_var("ML_METAL_MATVEC_MAX", "HANZO_METAL_MATVEC_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
    })
}

pub struct QMetalStorage {
    dtype: GgmlDType,
    device: MetalDevice,
    buffer: Arc<Buffer>,
}

impl QMetalStorage {
    pub fn zeros(device: &MetalDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        let size = elem_count * dtype.type_size() / dtype.block_size();
        let buffer = device
            .new_buffer_builder()
            .with_zeros(size)
            .with_label("qstorage_zeros")
            .build()?;
        Ok(Self {
            buffer,
            device: device.clone(),
            dtype,
        })
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    pub fn dequantize(&self, elem_count: usize) -> Result<MetalStorage> {
        use crate::quantized::k_quants::GgmlType;

        let buffer = self
            .device
            .new_buffer_builder()
            .with_size(self.buffer.length())
            .with_label("qstorage_dequantize_blit")
            .build()?;
        {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("blit_to_cpu");
            blit.copy_from_buffer(&self.buffer, 0, &buffer, 0, self.buffer.length());
        }
        self.device.flush_and_wait_current()?;
        let mut out = vec![0.0; elem_count];
        let block_len = elem_count / self.dtype.block_size();
        match self.dtype {
            GgmlDType::F32 => {
                let vec: Vec<f32> = read_to_vec(&buffer, block_len);
                f32::to_float(&vec, &mut out);
            }
            GgmlDType::F16 => {
                let vec: Vec<half::f16> = read_to_vec(&buffer, block_len);
                half::f16::to_float(&vec, &mut out);
            }
            GgmlDType::BF16 => {
                let vec: Vec<half::bf16> = read_to_vec(&buffer, block_len);
                half::bf16::to_float(&vec, &mut out);
            }
            GgmlDType::Q4_0 => {
                let vec: Vec<crate::quantized::BlockQ4_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q4_1 => {
                let vec: Vec<crate::quantized::BlockQ4_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q5_0 => {
                let vec: Vec<crate::quantized::BlockQ5_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q5_1 => {
                let vec: Vec<crate::quantized::BlockQ5_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q8_0 => {
                let vec: Vec<crate::quantized::BlockQ8_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ8_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q8_1 => {
                let vec: Vec<crate::quantized::BlockQ8_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ8_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q2K => {
                let vec: Vec<crate::quantized::BlockQ2K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ2K::to_float(&vec, &mut out);
            }
            GgmlDType::Q3K => {
                let vec: Vec<crate::quantized::BlockQ3K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ3K::to_float(&vec, &mut out);
            }
            GgmlDType::Q4K => {
                let vec: Vec<crate::quantized::BlockQ4K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4K::to_float(&vec, &mut out);
            }
            GgmlDType::Q5K => {
                let vec: Vec<crate::quantized::BlockQ5K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5K::to_float(&vec, &mut out);
            }
            GgmlDType::Q6K => {
                let vec: Vec<crate::quantized::BlockQ6K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ6K::to_float(&vec, &mut out);
            }
            GgmlDType::Q8K => {
                let vec: Vec<crate::quantized::BlockQ8K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ8K::to_float(&vec, &mut out);
            }
            GgmlDType::IQ4_NL => {
                let vec: Vec<crate::quantized::BlockIQ4nl> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ4nl::to_float(&vec, &mut out);
            }
            GgmlDType::IQ4_XS => {
                let vec: Vec<crate::quantized::BlockIQ4xs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ4xs::to_float(&vec, &mut out);
            }
            GgmlDType::MXFP4 => {
                let vec: Vec<crate::quantized::BlockMXFP4> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockMXFP4::to_float(&vec, &mut out);
            }
            // i-quant codebook family: CPU codebook decode of the resident block bytes (the exact
            // `to_float` the MSL matvec kernels reconstruct), backing ISQ / dequant-to-f32. The native
            // matvec/matmul path (fwd) keeps the weights quantized and never hits this.
            GgmlDType::IQ2_XXS => {
                let vec: Vec<crate::quantized::BlockIQ2xxs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ2xxs::to_float(&vec, &mut out);
            }
            GgmlDType::IQ2_XS => {
                let vec: Vec<crate::quantized::BlockIQ2xs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ2xs::to_float(&vec, &mut out);
            }
            GgmlDType::IQ2_S => {
                let vec: Vec<crate::quantized::BlockIQ2s> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ2s::to_float(&vec, &mut out);
            }
            GgmlDType::IQ3_XXS => {
                let vec: Vec<crate::quantized::BlockIQ3xxs> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ3xxs::to_float(&vec, &mut out);
            }
            GgmlDType::IQ3_S => {
                let vec: Vec<crate::quantized::BlockIQ3s> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ3s::to_float(&vec, &mut out);
            }
            GgmlDType::IQ1_S => {
                let vec: Vec<crate::quantized::BlockIQ1s> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ1s::to_float(&vec, &mut out);
            }
            GgmlDType::IQ1_M => {
                let vec: Vec<crate::quantized::BlockIQ1m> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockIQ1m::to_float(&vec, &mut out);
            }
            GgmlDType::PQ2_0 => {
                let vec: Vec<crate::quantized::BlockPQ2_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockPQ2_0::to_float(&vec, &mut out);
            }
            GgmlDType::PTQ1_0 => {
                let vec: Vec<crate::quantized::BlockPTQ1_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockPTQ1_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q1_0 => {
                let vec: Vec<crate::quantized::BlockQ1_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ1_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q2_0 => {
                let vec: Vec<crate::quantized::BlockQ2_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ2_0::to_float(&vec, &mut out);
            }
            // dbc-validation: dequant-to-float not wired for these newer ternary/FP4
            // codecs on the Metal readback path (GAP in source). Bail honestly rather
            // than silently mis-decode. Q8_0/Q4_K (the validated models) have arms above.
            other => crate::bail!(
                "dequantize-to-float on Metal not implemented for {:?}",
                other
            ),
        }

        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&out)
            .with_label("qstorage_dequantized")
            .build()?;
        Ok(MetalStorage::new(
            buffer,
            self.device.clone(),
            elem_count,
            DType::F32,
        ))
    }

    pub fn quantize(&mut self, src: &MetalStorage) -> Result<()> {
        // Quantization only happens on CPU for now.
        let src = src.to_cpu::<f32>()?;
        let elem_count = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        qcpu_storage.quantize(&src)?;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&qcpu_storage.data()?)
            .with_label("qstorage_quantized")
            .build()?;
        self.buffer = buffer;
        Ok(())
    }

    pub fn quantize_imatrix(
        &mut self,
        src: &MetalStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        // Quantization only happens on CPU for now.
        let src = src.to_cpu::<f32>()?;
        let elem_count = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        qcpu_storage.quantize_imatrix(&src, imatrix_weights, n_per_row)?;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&qcpu_storage.data()?)
            .with_label("qstorage_quantize_imatrix")
            .build()?;
        self.buffer = buffer;
        Ok(())
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        src: &crate::CpuStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        // Quantization only happens on CPU for now.
        let elem_count = src.as_slice::<f32>()?.len();
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut qcpu_storage {
            storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
        } else {
            unreachable!()
        }

        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&qcpu_storage.data()?)
            .with_label("qstorage_quantize_imatrix_onto")
            .build()?;
        self.buffer = buffer;
        Ok(())
    }

    pub fn quantize_onto(&mut self, src: &crate::CpuStorage) -> Result<()> {
        // Quantization only happens on CPU for now.
        let elem_count = src.as_slice::<f32>()?.len();
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut qcpu_storage {
            storage.from_float(src.as_slice::<f32>()?);
        } else {
            unreachable!()
        }

        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&qcpu_storage.data()?)
            .with_label("qstorage_quantize_onto")
            .build()?;
        self.buffer = buffer;
        Ok(())
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.buffer.length()
    }

    pub fn embedding(
        &self,
        rows: usize,
        hidden: usize,
        ids: &MetalStorage,
        ids_l: &Layout,
    ) -> Result<MetalStorage> {
        use crate::MetalError;

        if ids.dtype() != DType::U32 {
            crate::bail!("quantized embedding expects u32 ids, got {:?}", ids.dtype())
        }
        if !ids_l.is_contiguous() {
            crate::bail!("quantized embedding requires contiguous ids")
        }
        if !hidden.is_multiple_of(self.dtype.block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype.block_size()
            )
        }
        let expected_size = rows * hidden * self.dtype.type_size() / self.dtype.block_size();
        if self.storage_size_in_bytes() != expected_size {
            crate::bail!(
                "quantized tensor has {} bytes, expected {expected_size}",
                self.storage_size_in_bytes()
            )
        }
        let ids_len = ids_l.shape().elem_count();
        let device = self.device.clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(ids_len * hidden, DType::F32)
            .with_label("qembedding")
            .build()?;
        let encoder = device.command_encoder()?;
        hanzo_metal_kernels::call_quantized_get_rows(
            device.device(),
            &encoder,
            device.kernels(),
            self.dtype.try_into()?,
            hidden,
            hidden * self.dtype.type_size() / self.dtype.block_size(),
            ids_len,
            &self.buffer,
            ids.buffer(),
            ids_l.start_offset() * DType::U32.size_in_bytes(),
            &dst,
        )
        .map_err(MetalError::from)?;
        Ok(MetalStorage::new(
            dst,
            device.clone(),
            ids_len * hidden,
            DType::F32,
        ))
    }

    /// Dispatch a generated ternary DSL kernel (`PQ2_0` or `PTQ1_0`, `is_gemm` = decode vs prefill)
    /// when enabled and eligible; falls back cleanly to legacy (and counts every dispatch).
    #[allow(clippy::too_many_arguments)]
    fn try_dispatch_ternary_dsl(
        &self,
        device: &crate::MetalDevice,
        kdtype: hanzo_metal_kernels::GgmlDType,
        storage: &MetalStorage,
        layout: &crate::Layout,
        dst: &hanzo_metal_kernels::metal::Buffer,
        m_total: usize,
        n: usize,
        k: usize,
        src1_bf16: bool,
        is_gemm: bool,
    ) -> Result<bool> {
        use crate::quantized::dsl::{self, QkBackend, QkImpl, QkOp};
        use hanzo_metal_kernels::GgmlDType;
        let pq2_sel = dsl::select_impl(QkBackend::Metal, QkOp::Pq2 { m: m_total, n, k });
        let ptq1_sel = dsl::select_impl(QkBackend::Metal, QkOp::Ptq1 { m: m_total, n, k });
        let (selected, elig, legacy_name, ineligible_name) = match (kdtype, is_gemm, src1_bf16) {
            (GgmlDType::PQ2_0, false, false) => (
                pq2_sel,
                dsl::pq2_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mv_pq2_0_f32",
                "kernel_mul_mv_pq2_0_f32[dsl-ineligible]",
            ),
            (GgmlDType::PQ2_0, false, true) => (
                pq2_sel,
                dsl::pq2_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mv_pq2_0_bf16",
                "kernel_mul_mv_pq2_0_bf16[dsl-ineligible]",
            ),
            (GgmlDType::PQ2_0, true, false) => (
                pq2_sel,
                dsl::pq2_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mm_pq2_0_f32",
                "kernel_mul_mm_pq2_0_f32[dsl-ineligible]",
            ),
            (GgmlDType::PQ2_0, true, true) => (
                pq2_sel,
                dsl::pq2_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mm_pq2_0_bf16",
                "kernel_mul_mm_pq2_0_bf16[dsl-ineligible]",
            ),
            (GgmlDType::PTQ1_0, false, false) => (
                ptq1_sel,
                dsl::ptq1_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mv_ptq1_0_f32",
                "kernel_mul_mv_ptq1_0_f32[dsl-ineligible]",
            ),
            (GgmlDType::PTQ1_0, false, true) => (
                ptq1_sel,
                dsl::ptq1_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mv_ptq1_0_bf16",
                "kernel_mul_mv_ptq1_0_bf16[dsl-ineligible]",
            ),
            (GgmlDType::PTQ1_0, true, false) => (
                ptq1_sel,
                dsl::ptq1_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mm_ptq1_0_f32",
                "kernel_mul_mm_ptq1_0_f32[dsl-ineligible]",
            ),
            (GgmlDType::PTQ1_0, true, true) => (
                ptq1_sel,
                dsl::ptq1_dsl_eligible(n, k, self.buffer.length()),
                "kernel_mul_mm_ptq1_0_bf16",
                "kernel_mul_mm_ptq1_0_bf16[dsl-ineligible]",
            ),
            _ => return Ok(false),
        };
        if selected != QkImpl::Dsl {
            dsl::note_dispatch(QkImpl::Legacy, legacy_name, n, k);
            return Ok(false);
        }
        let Ok(nwords) = elig else {
            dsl::note_dispatch(QkImpl::Legacy, ineligible_name, n, k);
            return Ok(false);
        };
        let (artifact, meta_words, grid, block) = if !is_gemm {
            let (a, nsg, nr0) = match kdtype {
                GgmlDType::PTQ1_0 => dsl::ptq1_matvec_artifact(n, src1_bf16),
                _ => dsl::pq2_matvec_artifact(n, src1_bf16),
            };
            (
                a,
                [k as u32, n as u32, nwords as u32],
                objc2_metal::MTLSize {
                    width: n.div_ceil(nsg * nr0),
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 32,
                    height: nsg,
                    depth: 1,
                },
            )
        } else {
            let (a, bm) = match kdtype {
                GgmlDType::PTQ1_0 => dsl::ptq1_matmul_artifact(m_total, n, src1_bf16),
                _ => dsl::pq2_matmul_artifact(m_total, n, src1_bf16),
            };
            (
                a,
                [m_total as u32, n as u32, k as u32],
                objc2_metal::MTLSize {
                    width: m_total.div_ceil(bm),
                    height: n.div_ceil(64),
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            )
        };
        let meta = device.dsl_const_u32(&meta_words)?;
        let x_off = layout.start_offset() * storage.dtype().size_in_bytes();
        device.dispatch_dsl(
            artifact,
            &[
                (&self.buffer, 0),
                (storage.buffer(), x_off),
                (dst, 0),
                (&meta, 0),
            ],
            2,
            &[0u32; 8],
            grid,
            block,
        )?;
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(true)
    }

    fn fwd_mv(
        &self,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(MetalStorage, Shape)> {
        use crate::MetalError;

        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let (n, k) = self_shape.dims2()?;
        let mut dst_shape = src_shape.dims().to_vec();

        // We always use a single batch dimension and stack all the tensors in the batch on the
        // second dimension as the implementation in hanzo-metal-kernels doesn't handle batch
        // properly.
        let m = match dst_shape.len() {
            3 => dst_shape[0] * dst_shape[1],
            2 => dst_shape[0],
            n => crate::bail!("Invalid rank {n} for quantized matmul metal"),
        };
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self_shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        let device = storage.device().clone();
        let kdtype: hanzo_metal_kernels::GgmlDType = self.dtype.try_into()?;
        // bf16-native decode: when the activation arrives in bf16 and the weight is a K-quant with a
        // bf16 matvec, read/write bf16 directly (f32 accumulation) so the bf16<->f32 round-trip that
        // GgufMatMul wraps around the projection disappears. Any other activation stays f32.
        let src1_bf16 = storage.dtype() == DType::BF16
            && matches!(
                kdtype,
                hanzo_metal_kernels::GgmlDType::Q4K
                    | hanzo_metal_kernels::GgmlDType::Q6K
                    | hanzo_metal_kernels::GgmlDType::PQ2_0
                    | hanzo_metal_kernels::GgmlDType::PTQ1_0
                    | hanzo_metal_kernels::GgmlDType::Q1_0
                    | hanzo_metal_kernels::GgmlDType::Q2_0
            );
        let out_dtype = if src1_bf16 { DType::BF16 } else { DType::F32 };
        let dst = device
            .new_buffer_builder()
            .with_size_for(dst_shape.elem_count(), out_dtype)
            .with_label("qmatmul")
            .build()?;
        // PQ2_0 / PTQ1_0 decode (m == 1): generated DSL matvec when selected, else legacy hand kernel.
        if m == 1
            && self.try_dispatch_ternary_dsl(
                &device, kdtype, storage, layout, &dst, m, n, k, src1_bf16, false,
            )?
        {
            let dst_storage =
                crate::MetalStorage::new(dst, device.clone(), dst_shape.elem_count(), out_dtype);
            return Ok((dst_storage, dst_shape));
        }
        let encoder = device.command_encoder()?;
        // Single batched matvec: the m activation columns dispatch as one grid (grid height = ne11 = m),
        // so the weight row-block each threadgroup streams is reused across the m columns in cache --
        // the ggml small-batch decode path. Replaces a per-column dispatch loop that re-streamed the
        // full weights m times (which is why the >1-row path historically fell to the prefill GEMM).
        // m == 1 is the decode fast path, byte-identical to the loop's single iteration; the kernel
        // places column r1 at element offset r1*n (dst) / r1*k (activation), matching the old offsets.
        hanzo_metal_kernels::call_quantized_matmul_mv_t(
            device.device(),
            &encoder,
            device.kernels(),
            kdtype,
            (1, m, n, k),
            storage.buffer(),
            layout.start_offset() * storage.dtype().size_in_bytes(),
            &self.buffer,
            0,
            &dst,
            src1_bf16,
        )
        .map_err(MetalError::from)?;
        let dst_storage =
            crate::MetalStorage::new(dst, device.clone(), dst_shape.elem_count(), out_dtype);
        Ok((dst_storage, dst_shape))
    }

    pub fn fwd(
        &self,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(MetalStorage, Shape)> {
        use crate::MetalError;

        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let n = self_shape.dim(D::Minus2)?;
        let k = self_shape.dim(D::Minus1)?;
        let mut dst_shape = src_shape.dims().to_vec();

        if src_shape.rank() < self_shape.rank() {
            crate::bail!(
                "input rank ({}) must be >= weight rank ({})",
                src_shape.rank(),
                self_shape.rank()
            )
        }

        // Small batches (the spec-decode verify's gamma+1 tokens, short ragged prefills) run the batched
        // matvec: weights stream once and reuse across the m columns in cache, vs the prefill GEMM whose
        // K-quant tiling is built for ~512-row prefill and wastes most of the tile on a handful of rows
        // (~6x the per-matmul cost, measured on the spec-decode verify). Threshold = measured matvec/GEMM
        // crossover; ML_METAL_MATVEC_MAX overrides for re-measurement.
        //
        // ONLY the quantized weight families take this route. Their matvec kernels index src0/src1 in
        // block/element units, so `call_quantized_matmul_mv_t`'s zero byte-strides are correct and rows
        // grid fully. A dense F16/BF16/F32 weight instead hits `kernel_mul_mv_impl`, which reads those
        // (zero) byte strides AND grids only ne01/align rows -- silently wrong at m>1. Dense weights stay
        // on the prefill GEMM (correct). Full dense-matvec support (real strides + row grid) is a follow-up.
        let mv_kdtype: hanzo_metal_kernels::GgmlDType = self.dtype.try_into()?;
        let dense_weight = matches!(
            mv_kdtype,
            hanzo_metal_kernels::GgmlDType::F16
                | hanzo_metal_kernels::GgmlDType::BF16
                | hanzo_metal_kernels::GgmlDType::F32
        );
        if !dense_weight && src_shape.dim(D::Minus2)? <= metal_matvec_max() {
            return self.fwd_mv(self_shape, storage, layout);
        }

        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self_shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        let device = storage.device().clone();
        let kdtype: hanzo_metal_kernels::GgmlDType = self.dtype.try_into()?;
        // bf16-native prefill: a bf16 activation against a K-quant with a bf16 mm (Q4_K/Q6_K) reads
        // src1 and writes dst in bf16 directly, so the bf16<->f32 round-trip GgufMatMul wraps around
        // the projection disappears -- the multi-token twin of the bf16 decode matvec in `fwd_mv`.
        // Only the I/O dtype changes; the tile math is the same either way, so f32 models and
        // unsupported quants are unaffected.
        let src1_bf16 = storage.dtype() == DType::BF16
            && matches!(
                kdtype,
                hanzo_metal_kernels::GgmlDType::Q4K
                    | hanzo_metal_kernels::GgmlDType::Q6K
                    | hanzo_metal_kernels::GgmlDType::PQ2_0
                    | hanzo_metal_kernels::GgmlDType::PTQ1_0
                    | hanzo_metal_kernels::GgmlDType::Q1_0
                    | hanzo_metal_kernels::GgmlDType::Q2_0
            );
        let out_dtype = if src1_bf16 { DType::BF16 } else { DType::F32 };
        let dst = device
            .new_buffer_builder()
            .with_size_for(dst_shape.elem_count(), out_dtype)
            .with_label("qmatmul")
            .build()?;

        if !src1_bf16 {
            assert_eq!(storage.dtype(), DType::F32);
        }

        if self_shape.rank() == 2 {
            let m_total: usize = src_shape.dims()[..src_shape.rank() - 1].iter().product();
            if self.try_dispatch_ternary_dsl(
                &device, kdtype, storage, layout, &dst, m_total, n, k, src1_bf16, true,
            )? {
                let dst_storage = crate::MetalStorage::new(
                    dst,
                    device.clone(),
                    dst_shape.elem_count(),
                    out_dtype,
                );
                return Ok((dst_storage, dst_shape));
            }
        }

        let encoder = device.command_encoder()?;

        if self_shape.rank() > 4 {
            crate::bail!("weight rank ({}) must be <= 4", self_shape.rank())
        }
        let src0_l = crate::Layout::contiguous(
            [vec![1; 4 - self_shape.rank()], self_shape.dims().to_vec()].concat(),
        );
        let src0_stride = src0_l
            .stride()
            .iter()
            .map(|x| {
                (*x as f32 * (self.dtype.type_size() as f32 / self.dtype.block_size() as f32))
                    as usize
            })
            .collect::<Vec<_>>();

        if src_shape.rank() > 4 {
            crate::bail!("weight rank ({}) must be <= 4", src_shape.rank())
        }
        let src1_l = crate::Layout::contiguous(
            [vec![1; 4 - src_shape.rank()], src_shape.dims().to_vec()].concat(),
        );

        hanzo_metal_kernels::call_quantized_matmul_mm_t(
            device.device(),
            &encoder,
            device.kernels(),
            kdtype,
            src0_l.dims(),
            &src0_stride,
            &self.buffer,
            src1_l.dims(),
            &src1_l
                .stride()
                .iter()
                .map(|x| x * storage.dtype().size_in_bytes())
                .collect::<Vec<_>>(),
            storage.buffer(),
            src1_l.start_offset() * storage.dtype().size_in_bytes(),
            dst_shape.dims(),
            0,
            &dst,
            src1_bf16,
        )
        .map_err(MetalError::from)?;

        let dst_storage =
            crate::MetalStorage::new(dst, device.clone(), dst_shape.elem_count(), out_dtype);
        Ok((dst_storage, dst_shape))
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size(self.buffer.length())
            .with_label("qstorage_data_blit")
            .build()?;
        {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("blit_to_cpu");
            blit.copy_from_buffer(&self.buffer, 0, &buffer, 0, self.buffer.length());
        }
        self.device.flush_and_wait_current()?;
        Ok(read_to_vec::<u8>(&buffer, self.storage_size_in_bytes()))
    }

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

pub fn load_quantized<T: super::GgmlType + Send + Sync + 'static>(
    device: &MetalDevice,
    data: &[T],
) -> Result<QStorage> {
    let buffer = device
        .new_buffer_builder()
        .with_data(data)
        .with_label("qstorage_load_quantized")
        .build()?;
    let device = device.clone();
    Ok(QStorage::Metal(QMetalStorage {
        dtype: T::DTYPE,
        device,
        buffer,
    }))
}

fn read_to_vec<T: Clone>(buffer: &Buffer, n: usize) -> Vec<T> {
    let ptr = buffer.contents() as *const T;
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts(ptr, n) };
    slice.to_vec()
}

// Fallible: any ggml dtype without a Metal kernel returns an error rather than panicking. A
// panicking `From` is a footgun -- a caller that hits an unmapped quant (e.g. a future MXFP4/IQ4
// bank, or ISQ with an unexpected type) should surface a clean error, not abort the process.
impl TryFrom<GgmlDType> for hanzo_metal_kernels::GgmlDType {
    type Error = crate::Error;

    fn try_from(value: GgmlDType) -> Result<Self> {
        let dt = match value {
            GgmlDType::Q4_0 => hanzo_metal_kernels::GgmlDType::Q4_0,
            GgmlDType::Q4_1 => hanzo_metal_kernels::GgmlDType::Q4_1,
            GgmlDType::Q5_0 => hanzo_metal_kernels::GgmlDType::Q5_0,
            GgmlDType::Q5_1 => hanzo_metal_kernels::GgmlDType::Q5_1,
            GgmlDType::Q8_0 => hanzo_metal_kernels::GgmlDType::Q8_0,
            GgmlDType::Q8_1 => hanzo_metal_kernels::GgmlDType::Q8_1,
            GgmlDType::Q2K => hanzo_metal_kernels::GgmlDType::Q2K,
            GgmlDType::Q3K => hanzo_metal_kernels::GgmlDType::Q3K,
            GgmlDType::Q4K => hanzo_metal_kernels::GgmlDType::Q4K,
            GgmlDType::Q5K => hanzo_metal_kernels::GgmlDType::Q5K,
            GgmlDType::Q6K => hanzo_metal_kernels::GgmlDType::Q6K,
            GgmlDType::Q8K => hanzo_metal_kernels::GgmlDType::Q8K,
            GgmlDType::F16 => hanzo_metal_kernels::GgmlDType::F16,
            GgmlDType::F32 => hanzo_metal_kernels::GgmlDType::F32,
            GgmlDType::BF16 => hanzo_metal_kernels::GgmlDType::BF16,
            // i-quant codebook family -- native MSL matvec/matmul/mul_mv_id kernels.
            GgmlDType::IQ2_XXS => hanzo_metal_kernels::GgmlDType::IQ2_XXS,
            GgmlDType::IQ2_XS => hanzo_metal_kernels::GgmlDType::IQ2_XS,
            GgmlDType::IQ2_S => hanzo_metal_kernels::GgmlDType::IQ2_S,
            GgmlDType::IQ3_XXS => hanzo_metal_kernels::GgmlDType::IQ3_XXS,
            GgmlDType::IQ3_S => hanzo_metal_kernels::GgmlDType::IQ3_S,
            GgmlDType::IQ1_S => hanzo_metal_kernels::GgmlDType::IQ1_S,
            GgmlDType::IQ1_M => hanzo_metal_kernels::GgmlDType::IQ1_M,
            GgmlDType::IQ4_NL => hanzo_metal_kernels::GgmlDType::IQ4_NL,
            GgmlDType::IQ4_XS => hanzo_metal_kernels::GgmlDType::IQ4_XS,
            GgmlDType::PQ2_0 => hanzo_metal_kernels::GgmlDType::PQ2_0,
            GgmlDType::PTQ1_0 => hanzo_metal_kernels::GgmlDType::PTQ1_0,
            GgmlDType::Q1_0 => hanzo_metal_kernels::GgmlDType::Q1_0,
            GgmlDType::Q2_0 => hanzo_metal_kernels::GgmlDType::Q2_0,
            #[allow(unreachable_patterns)]
            other => crate::bail!("no Metal quantized kernel for dtype {other:?}"),
        };
        Ok(dt)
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
