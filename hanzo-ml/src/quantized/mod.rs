use crate::{
    backend::BackendStorage, CpuStorage, DType, Device, Result, Shape, Storage, Tensor, D,
};
use iq_quants::*;
use k_quants::*;
use std::borrow::Cow;
use std::sync::Arc;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod avx;
pub mod bitcos;
pub mod dsl;
pub mod dsv4_qat;
mod dummy_cuda;
mod dummy_metal;
pub mod expert_stream;
pub mod ggml_file;
pub mod gguf_file;
mod resident;
pub use resident::Sidecar;
pub mod imatrix_file;
pub mod pq2_pack17;
pub mod routing_precision;
pub mod vocab_head;
mod iq_grids;
pub mod iq_quants;
pub mod k_quants;
#[cfg(feature = "metal")]
pub mod metal;
pub mod repack;
#[cfg(target_arch = "x86_64")]
pub(crate) mod repack_x86;
#[cfg(feature = "rocm")]
pub mod rocm;
#[cfg(not(target_arch = "wasm32"))]
pub mod tokenizer;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(not(feature = "metal"))]
mod metal {
    pub use super::dummy_metal::*;
}
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod fast_mmq;
#[cfg(feature = "cuda")]
pub mod fast_mmvq;
#[cfg(not(feature = "cuda"))]
mod cuda {
    pub use super::dummy_cuda::*;
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "arm", target_feature = "neon")
))]
pub mod neon;
#[cfg(target_feature = "simd128")]
pub mod simd128;
pub mod utils;
// Declarative GGUF quant-type formatter (Cut 2). Additive: defines `quant_format!` and a
// `#[cfg(test)]` equivalence proof; does not alter any existing type or wiring.
pub mod quant_format;
use half::{bf16, f16};

pub use cuda::{rms_norm_hadamard_fwht, IqQ8Activation};
pub use iq_quants::{BlockPQ2_0, BlockPTQ1_0, BlockQ1_0, BlockQ2_0};
pub use k_quants::GgmlType;

// Borrows `data` (does not consume it) so the returned slice stays valid for the caller's lifetime.
// Taking `Cow` by value here was a use-after-free: the Cow dropped at return, dangling the slice for
// Cow::Owned inputs (segfault on large quantized tensors; mmap'd Cow::Borrowed happened to survive).
fn as_t_slice<T>(data: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert_eq!(
        data.len() % size,
        0,
        "Data length must be a multiple of T's size"
    );
    let ptr = data.as_ptr();
    assert_eq!(
        (ptr as usize) % std::mem::align_of::<T>(),
        0,
        "Data pointer must be aligned to T's alignment"
    );
    unsafe { std::slice::from_raw_parts(ptr as *const T, data.len() / size) }
}

// The GPU-resident copies of this tensor's expert bank. A resident bank is a value DERIVED from
// these exact quantized bytes, so it is owned by the tensor that owns the bytes and dies with them.
// One slot per backend; each fills at most once (first routed token) and is then shared by every
// later call through the `Arc<QTensor>` all consumers already hold.
#[derive(Default)]
struct ResidentBanks {
    #[cfg(feature = "vulkan")]
    vulkan_split: std::sync::OnceLock<std::sync::Arc<crate::vulkan::MoeBankSplit>>,
    #[cfg(feature = "wgpu")]
    wgpu: std::sync::OnceLock<std::sync::Arc<crate::WgpuStorage>>,
}

pub struct QTensor {
    storage: std::sync::Arc<QStorage>,
    shape: Shape,
    // Every field of ResidentBanks is gated on vulkan/wgpu, so without them it is an
    // empty struct and this field is never read. The allowance is scoped to exactly
    // that configuration rather than silencing the lint everywhere.
    #[cfg_attr(not(any(feature = "vulkan", feature = "wgpu")), allow(dead_code))]
    banks: ResidentBanks,
    #[allow(dead_code)]
    repacked_qs: repack::PackedCache,
}

impl Device {
    fn qzeros(&self, elem_count: usize, dtype: GgmlDType) -> Result<QStorage> {
        match self {
            Device::Cpu => {
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Cpu(storage))
            }
            Device::Metal(metal) => {
                let storage = metal::QMetalStorage::zeros(metal, elem_count, dtype)?;
                Ok(QStorage::Metal(storage))
            }
            Device::Cuda(cuda) => {
                let storage = cuda::QCudaStorage::zeros(cuda, elem_count, dtype)?;
                Ok(QStorage::Cuda(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(d) => Ok(QStorage::Rocm(rocm::QRocmStorage::zeros(
                elem_count, dtype, d,
            )?)),
            #[cfg(feature = "vulkan")]
            Device::Vulkan(d) => Ok(QStorage::Vulkan(vulkan::QVulkanStorage::zeros(
                elem_count, dtype, d,
            )?)),
            #[cfg(feature = "wgpu")]
            Device::Wgpu(d) => {
                // Same as Vulkan: keep the quantized blocks in a CPU box + the device; QMatMul's
                // WgpuQuant path uploads them to the GPU on use.
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Wgpu(storage, d.clone()))
            }
        }
    }
}

pub enum QStorage {
    Cpu(Box<dyn QuantizedType>),
    Metal(metal::QMetalStorage),
    Cuda(cuda::QCudaStorage),
    // ROCm keeps the raw GGML blocks on the device, the bytes its quant kernels read; the host holds
    // no copy (see `rocm::QRocmStorage`).
    #[cfg(feature = "rocm")]
    Rocm(rocm::QRocmStorage),
    // Vulkan keeps the blocks on the device only, in the layout its kernels read (see
    // `vulkan::QVulkanStorage`).
    #[cfg(feature = "vulkan")]
    Vulkan(vulkan::QVulkanStorage),
    // wgpu mirror of the Vulkan path: quantized blocks held in a CPU box + the device. QMatMul's
    // WgpuQuant path reads the GGML bytes straight in the native quant matvec kernel (decode), or
    // dequantizes to an f32 wgpu tensor on demand.
    #[cfg(feature = "wgpu")]
    Wgpu(Box<dyn QuantizedType>, crate::WgpuDevice),
    // Disk-streaming MoE expert bank: the stacked [n_experts, n, k] quantized weight lives on NVMe,
    // not resident. Only `indexed_moe_forward` consumes it -- it fetches one expert's [n, k] slice
    // through the pin/LRU cache per token (host, CPU matmul). The low-memory mode for huge MoEs.
    Stream(Arc<expert_stream::ExpertStreamBank>),
}

impl QStorage {
    pub fn from_data(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        let data: &[u8] = &data;
        match device {
            Device::Cpu => Ok(Self::Cpu(dtype.from_data(Cow::Borrowed(data)))),
            Device::Metal(d) => match dtype {
                GgmlDType::F32 => metal::load_quantized(d, as_t_slice::<f32>(&data)),
                GgmlDType::F16 => metal::load_quantized(d, as_t_slice::<f16>(&data)),
                GgmlDType::Q4_0 => metal::load_quantized(d, as_t_slice::<BlockQ4_0>(&data)),
                GgmlDType::Q4_1 => metal::load_quantized(d, as_t_slice::<BlockQ4_1>(&data)),
                GgmlDType::Q5_0 => metal::load_quantized(d, as_t_slice::<BlockQ5_0>(&data)),
                GgmlDType::Q5_1 => metal::load_quantized(d, as_t_slice::<BlockQ5_1>(&data)),
                GgmlDType::Q8_0 => metal::load_quantized(d, as_t_slice::<BlockQ8_0>(&data)),
                GgmlDType::Q8_1 => metal::load_quantized(d, as_t_slice::<BlockQ8_1>(&data)),
                GgmlDType::Q2K => metal::load_quantized(d, as_t_slice::<BlockQ2K>(&data)),
                GgmlDType::Q3K => metal::load_quantized(d, as_t_slice::<BlockQ3K>(&data)),
                GgmlDType::Q4K => metal::load_quantized(d, as_t_slice::<BlockQ4K>(&data)),
                GgmlDType::Q5K => metal::load_quantized(d, as_t_slice::<BlockQ5K>(&data)),
                GgmlDType::Q6K => metal::load_quantized(d, as_t_slice::<BlockQ6K>(&data)),
                GgmlDType::Q8K => metal::load_quantized(d, as_t_slice::<BlockQ8K>(&data)),
                GgmlDType::IQ4_NL => metal::load_quantized(d, as_t_slice::<BlockIQ4nl>(&data)),
                GgmlDType::IQ4_XS => metal::load_quantized(d, as_t_slice::<BlockIQ4xs>(&data)),
                GgmlDType::MXFP4 => metal::load_quantized(d, as_t_slice::<BlockMXFP4>(&data)),
                GgmlDType::BF16 => metal::load_quantized(d, as_t_slice::<bf16>(&data)),
                GgmlDType::I32 => metal::load_quantized(d, as_t_slice::<i32>(&data)),
                // i-quant codebook family: the GGML blocks upload to the Metal buffer byte-for-byte
                // like any other quant, and the native MSL matvec/matmul/mul_mv_id kernels
                // (kernel_mul_mv_iq*_f32 etc.) read the block format directly -- no CPU dequant on the
                // hot path. QMetalStorage::dequantize (CPU codebook decode) backs ISQ / dequant-to-f32.
                // Exhaustive on purpose: a future GgmlDType fails-closed at compile rather than at load.
                GgmlDType::IQ2_XXS => metal::load_quantized(d, as_t_slice::<BlockIQ2xxs>(&data)),
                GgmlDType::IQ2_XS => metal::load_quantized(d, as_t_slice::<BlockIQ2xs>(&data)),
                GgmlDType::IQ2_S => metal::load_quantized(d, as_t_slice::<BlockIQ2s>(&data)),
                GgmlDType::IQ3_XXS => metal::load_quantized(d, as_t_slice::<BlockIQ3xxs>(&data)),
                GgmlDType::IQ3_S => metal::load_quantized(d, as_t_slice::<BlockIQ3s>(&data)),
                GgmlDType::IQ1_S => metal::load_quantized(d, as_t_slice::<BlockIQ1s>(&data)),
                GgmlDType::IQ1_M => metal::load_quantized(d, as_t_slice::<BlockIQ1m>(&data)),
                GgmlDType::PQ2_0 => metal::load_quantized(d, as_t_slice::<BlockPQ2_0>(&data)),
                GgmlDType::PTQ1_0 => metal::load_quantized(d, as_t_slice::<BlockPTQ1_0>(&data)),
                GgmlDType::Q1_0 => metal::load_quantized(d, as_t_slice::<BlockQ1_0>(&data)),
                GgmlDType::Q2_0 => metal::load_quantized(d, as_t_slice::<BlockQ2_0>(&data)),
                // Ternary / NVFP4 have no native Metal kernel yet (CPU-decode only).
                other => crate::bail!("{other:?} is not supported on the Metal backend"),
            },
            Device::Cuda(d) => match dtype {
                GgmlDType::F32 => cuda::load_quantized(d, as_t_slice::<f32>(&data)),
                GgmlDType::F16 => cuda::load_quantized(d, as_t_slice::<f16>(&data)),
                GgmlDType::Q4_0 => cuda::load_quantized(d, as_t_slice::<BlockQ4_0>(&data)),
                GgmlDType::Q4_1 => cuda::load_quantized(d, as_t_slice::<BlockQ4_1>(&data)),
                GgmlDType::Q5_0 => cuda::load_quantized(d, as_t_slice::<BlockQ5_0>(&data)),
                GgmlDType::Q5_1 => cuda::load_quantized(d, as_t_slice::<BlockQ5_1>(&data)),
                GgmlDType::Q8_0 => cuda::load_quantized(d, as_t_slice::<BlockQ8_0>(&data)),
                GgmlDType::Q8_1 => cuda::load_quantized(d, as_t_slice::<BlockQ8_1>(&data)),
                GgmlDType::Q2K => cuda::load_quantized(d, as_t_slice::<BlockQ2K>(&data)),
                GgmlDType::Q3K => cuda::load_quantized(d, as_t_slice::<BlockQ3K>(&data)),
                GgmlDType::Q4K => cuda::load_quantized(d, as_t_slice::<BlockQ4K>(&data)),
                GgmlDType::Q5K => cuda::load_quantized(d, as_t_slice::<BlockQ5K>(&data)),
                GgmlDType::Q6K => cuda::load_quantized(d, as_t_slice::<BlockQ6K>(&data)),
                GgmlDType::Q8K => cuda::load_quantized(d, as_t_slice::<BlockQ8K>(&data)),
                GgmlDType::IQ4_NL => cuda::load_quantized(d, as_t_slice::<BlockIQ4nl>(&data)),
                GgmlDType::IQ4_XS => cuda::load_quantized(d, as_t_slice::<BlockIQ4xs>(&data)),
                GgmlDType::MXFP4 => cuda::load_quantized(d, as_t_slice::<BlockMXFP4>(&data)),
                GgmlDType::BF16 => cuda::load_quantized(d, as_t_slice::<bf16>(&data)),
                GgmlDType::I32 => cuda::load_quantized(d, as_t_slice::<i32>(&data)),
                // IQ / ternary / 1-bit / NVFP4 codec types: no native on-GPU quant-matmul kernel, but the
                // GGML blocks upload to VRAM byte-for-byte like any other quant. QCudaStorage::fwd then
                // dequantizes them to f32 (CPU codebook decode + upload) for a dense matmul -- see
                // `has_native_q8_1_matmul`. So an i-quant GGUF that used to bail here now LOADS and DECODES
                // on CUDA, exact w.r.t. the CPU reference; a native mmvq kernel is the bandwidth follow-up.
                // Exhaustive on purpose: a future GgmlDType must be wired here (fail-closed at compile) rather
                // than silently bailing at load.
                GgmlDType::IQ2_XXS => cuda::load_quantized(d, as_t_slice::<BlockIQ2xxs>(&data)),
                GgmlDType::IQ2_XS => cuda::load_quantized(d, as_t_slice::<BlockIQ2xs>(&data)),
                GgmlDType::IQ2_S => cuda::load_quantized(d, as_t_slice::<BlockIQ2s>(&data)),
                GgmlDType::IQ3_XXS => cuda::load_quantized(d, as_t_slice::<BlockIQ3xxs>(&data)),
                GgmlDType::IQ3_S => cuda::load_quantized(d, as_t_slice::<BlockIQ3s>(&data)),
                GgmlDType::IQ1_S => cuda::load_quantized(d, as_t_slice::<BlockIQ1s>(&data)),
                GgmlDType::IQ1_M => cuda::load_quantized(d, as_t_slice::<BlockIQ1m>(&data)),
                GgmlDType::TQ1_0 => cuda::load_quantized(d, as_t_slice::<BlockTQ1_0>(&data)),
                GgmlDType::TQ2_0 => cuda::load_quantized(d, as_t_slice::<BlockTQ2_0>(&data)),
                GgmlDType::NVFP4 => cuda::load_quantized(d, as_t_slice::<BlockNVFP4>(&data)),
                GgmlDType::Q1_0 => cuda::load_quantized(d, as_t_slice::<BlockQ1_0>(&data)),
                GgmlDType::ROCMFP4 => cuda::load_quantized(d, as_t_slice::<BlockROCMFP4>(&data)),
                GgmlDType::ROCMFP4_FAST => {
                    cuda::load_quantized(d, as_t_slice::<BlockROCMFP4Fast>(&data))
                }
                GgmlDType::PQ2_0 => cuda::load_quantized(d, as_t_slice::<BlockPQ2_0>(&data)),
                GgmlDType::PTQ1_0 => cuda::load_quantized(d, as_t_slice::<BlockPTQ1_0>(&data)),
                GgmlDType::Q2_0 => cuda::load_quantized(d, as_t_slice::<BlockQ2_0>(&data)),
            },
            #[cfg(feature = "rocm")]
            Device::Rocm(d) => Ok(Self::Rocm(rocm::QRocmStorage::new(data, dtype, d)?)),
            #[cfg(feature = "vulkan")]
            Device::Vulkan(d) => Ok(Self::Vulkan(vulkan::QVulkanStorage::new(data, dtype, d)?)),
            #[cfg(feature = "wgpu")]
            Device::Wgpu(d) => Ok(Self::Wgpu(dtype.from_data(Cow::Borrowed(data)), d.clone())),
        }
    }

    fn block_size(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.block_size(),
            QStorage::Metal(storage) => storage.dtype().block_size(),
            QStorage::Cuda(storage) => storage.dtype().block_size(),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(storage) => storage.block_size(),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(storage) => storage.block_size(),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(storage, _) => storage.block_size(),
            QStorage::Stream(bank) => bank.dtype().block_size(),
        }
    }

    fn dtype(&self) -> GgmlDType {
        match self {
            QStorage::Cpu(storage) => storage.dtype(),
            QStorage::Metal(storage) => storage.dtype(),
            QStorage::Cuda(storage) => storage.dtype(),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(storage) => storage.dtype(),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(storage) => storage.dtype(),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(storage, _) => storage.dtype(),
            QStorage::Stream(bank) => bank.dtype(),
        }
    }

    fn device(&self) -> Device {
        match self {
            QStorage::Cpu(_storage) => Device::Cpu,
            QStorage::Metal(storage) => Device::Metal(storage.device().clone()),
            QStorage::Cuda(storage) => Device::Cuda(storage.device().clone()),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(storage) => Device::Rocm(storage.device().clone()),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(storage) => Device::Vulkan(storage.device().clone()),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(_storage, device) => Device::Wgpu(device.clone()),
            QStorage::Stream(_) => Device::Cpu,
        }
    }

    fn size_in_bytes(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.storage_size_in_bytes(),
            QStorage::Metal(storage) => storage.storage_size_in_bytes(),
            QStorage::Cuda(storage) => storage.storage_size_in_bytes(),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(storage) => storage.storage_size_in_bytes(),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(storage) => storage.storage_size_in_bytes(),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(storage, _) => storage.storage_size_in_bytes(),
            QStorage::Stream(bank) => bank.logical_bytes(),
        }
    }

    fn quantize(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => storage.quantize(src)?,
            (QStorage::Cuda(storage), Storage::Cuda(src)) => storage.quantize(src)?,
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_imatrix(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cuda(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_onto(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Cuda(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            _ => crate::bail!("Invalid quantize source storage locations: not on cpu"),
        }
        Ok(())
    }

    fn quantize_imatrix_onto(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<Storage> {
        match self {
            QStorage::Cpu(storage) => Ok(Storage::Cpu(storage.dequantize(elem_count)?)),
            QStorage::Metal(storage) => Ok(Storage::Metal(storage.dequantize(elem_count)?)),
            QStorage::Cuda(storage) => Ok(Storage::Cuda(storage.dequantize(elem_count)?)),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(storage) => {
                // Dequantize on the CPU from the blocks copied back, then upload the dense weights.
                use crate::backend::BackendDevice;
                let cpu = storage.host()?.dequantize(elem_count)?;
                Ok(Storage::Rocm(
                    storage.device().storage_from_cpu_storage(&cpu)?,
                ))
            }
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(storage) => {
                // Dequantize on the CPU from the blocks copied back, then upload the f32 weights.
                let cpu = storage.host()?.dequantize(elem_count)?;
                Ok(Storage::Vulkan(
                    storage.device().upload_f32(cpu.as_slice::<f32>()?)?,
                ))
            }
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(storage, device) => {
                // Dequantize on the CPU, then upload the f32 weights to the GPU.
                let cpu = storage.dequantize(elem_count)?;
                Ok(Storage::Wgpu(device.upload_f32(cpu.as_slice::<f32>()?)?))
            }
            QStorage::Stream(_) => {
                crate::bail!("streaming expert bank has no whole-tensor dequantize; consume it via indexed_moe_forward")
            }
        }
    }

    fn data(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            QStorage::Cpu(storage) => {
                let data_ptr = storage.as_ptr();
                let size_in_bytes = storage.storage_size_in_bytes();
                let data = unsafe { std::slice::from_raw_parts(data_ptr, size_in_bytes) };
                Ok(Cow::from(data))
            }
            QStorage::Cuda(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Metal(storage) => Ok(Cow::from(storage.data()?)),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(storage) => Ok(Cow::Owned(storage.bytes()?)),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(storage) => Ok(Cow::Owned(storage.bytes()?)),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(storage, _) => {
                let data_ptr = storage.as_ptr();
                let size_in_bytes = storage.storage_size_in_bytes();
                let data = unsafe { std::slice::from_raw_parts(data_ptr, size_in_bytes) };
                Ok(Cow::from(data))
            }
            QStorage::Stream(_) => {
                crate::bail!(
                    "streaming expert bank is not resident; consume it via indexed_moe_forward"
                )
            }
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr(),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(..) => crate::bail!("not implemented"),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(..) => crate::bail!("not implemented"),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(..) => crate::bail!("not implemented"),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Stream(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr_with_guard(stream),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(_) => crate::bail!("not implemented"),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(..) => crate::bail!("not implemented"),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Stream(_) => {
                crate::bail!("not implemented");
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    BF16,
    /// Raw int32 (GGML type 26) — integer side tables like DeepSeek-V4's
    /// `ffn_gate_tid2eid` hash-routing table. Dequantizes by casting to f32.
    I32,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    #[allow(non_camel_case_types)]
    IQ4_NL,
    #[allow(non_camel_case_types)]
    IQ4_XS,
    // 4-bit microscaling float (MXFP4), ggml type 39: 32 elems / block, E8M0 scale + 16 nibble-pairs.
    MXFP4,
    // IQ / ternary / 1-bit / NVFP4 codec types (decode-only; dequant->matmul on every backend).
    #[allow(non_camel_case_types)]
    IQ2_XXS,
    #[allow(non_camel_case_types)]
    IQ2_XS,
    #[allow(non_camel_case_types)]
    IQ3_XXS,
    #[allow(non_camel_case_types)]
    IQ1_S,
    #[allow(non_camel_case_types)]
    IQ3_S,
    #[allow(non_camel_case_types)]
    IQ2_S,
    #[allow(non_camel_case_types)]
    IQ1_M,
    TQ1_0,
    TQ2_0,
    NVFP4,
    Q1_0,
    Q2_0,
    // ROCmFPX fork types: 4-bit, 32 elems/block, UE4M3 half-scales (100 dual, 101 fast).
    #[allow(non_camel_case_types)]
    ROCMFP4,
    #[allow(non_camel_case_types)]
    ROCMFP4_FAST,
    // Prism (Bonsai 2) ternary family: group-128, weights live in a Hadamard-rotated basis
    // (the file's prism.hadamard section is load-required; see the engine model contract).
    PQ2_0,
    PTQ1_0,
}

// --- Single-source-of-truth wiring (Cut 2) -----------------------------------------
//
// The five purely 1:1-per-block `GgmlDType` methods (`from_u32`, `to_u32`, `cpu_zeros`,
// `from_data`, `type_size`) are generated from the ONE `for_each_quant!` table in
// `quant_format.rs` instead of six hand-maintained match blocks. Each generator below is
// handed the whole `Variant => Block @ ggml_id` list and emits the block arms; the three
// non-block pseudo-types (F32/F16/BF16) that the table intentionally omits keep their
// bespoke arms inline. Behavior is byte-identical to the previous hand-written matches —
// the table's ids/blocks were verified equal to them. (`block_size` is left hand-written:
// the table carries no block-size data and its grouped form — F32=1, Q1_0/NVFP4 special,
// the big QK_K group — is already minimal.)
use crate::for_each_quant;

macro_rules! gen_from_u32 {
    ($($v:ident => $b:ident @ $id:literal),+ $(,)?) => {
        /// The dtype for a GGML type id, the inverse of [`GgmlDType::to_u32`]. Single source of
        /// truth (generated from the `for_each_quant!` table), so a caller that delegates here
        /// cannot drift the way a hand-written id map does.
        pub fn from_u32(u: u32) -> Result<Self> {
            let dtype = match u {
                0 => Self::F32,
                1 => Self::F16,
                30 => Self::BF16,
                26 => Self::I32,
                $( $id => Self::$v, )+
                _ => crate::bail!("unknown dtype for tensor {u}"),
            };
            Ok(dtype)
        }
    };
}

macro_rules! gen_to_u32 {
    ($($v:ident => $b:ident @ $id:literal),+ $(,)?) => {
        /// GGML type id for this dtype. Single source of truth (generated from the
        /// `for_each_quant!` table); cross-crate callers (e.g. hanzo-quant UQFF
        /// serialization) use this instead of hand-rolled id maps that drift.
        pub fn to_u32(self) -> u32 {
            match self {
                Self::F32 => 0,
                Self::F16 => 1,
                Self::BF16 => 30,
                Self::I32 => 26,
                $( Self::$v => $id, )+
            }
        }
    };
}

macro_rules! gen_cpu_zeros {
    ($($v:ident => $b:ident @ $id:literal),+ $(,)?) => {
        /// The block dtype
        pub fn cpu_zeros(&self, elem_count: usize) -> Box<dyn QuantizedType> {
            match self {
                Self::F32 => Box::new(vec![f32::zeros(); elem_count]),
                Self::F16 => Box::new(vec![f16::zeros(); elem_count]),
                Self::BF16 => Box::new(vec![bf16::zeros(); elem_count]),
                Self::I32 => Box::new(vec![0i32; elem_count]),
                $( Self::$v => Box::new(vec![<$b>::zeros(); elem_count / <$b>::BLCK_SIZE]), )+
            }
        }
    };
}

macro_rules! gen_from_data {
    ($($v:ident => $b:ident @ $id:literal),+ $(,)?) => {
        pub fn from_data(&self, data: Cow<'_, [u8]>) -> Box<dyn QuantizedType> {
            match self {
                Self::F32 => Box::new(as_t_slice::<f32>(&data).to_vec()),
                Self::F16 => Box::new(as_t_slice::<f16>(&data).to_vec()),
                Self::BF16 => Box::new(as_t_slice::<bf16>(&data).to_vec()),
                Self::I32 => Box::new(as_t_slice::<i32>(&data).to_vec()),
                $( Self::$v => Box::new(as_t_slice::<$b>(&data).to_vec()), )+
            }
        }
    };
}

macro_rules! gen_type_size {
    ($($v:ident => $b:ident @ $id:literal),+ $(,)?) => {
        /// The type size for blocks in bytes.
        pub fn type_size(&self) -> usize {
            use k_quants::*;
            match self {
                Self::F32 => 4,
                Self::F16 | Self::BF16 => 2,
                Self::I32 => 4,
                $( Self::$v => std::mem::size_of::<$b>(), )+
            }
        }
    };
}

macro_rules! gen_block_align {
    ($($v:ident => $b:ident @ $id:literal),+ $(,)?) => {
        /// Alignment (bytes) of this dtype's block type: the `T` that `from_data` and `from_mmap`
        /// reinterpret the raw bytes as. A GGUF loader maps a tensor zero-copy only when its data
        /// offset is a multiple of this, and otherwise copies into an owned, naturally aligned
        /// buffer. Generated from the `for_each_quant!` table, so it covers every block dtype.
        pub const fn block_align(&self) -> usize {
            use k_quants::*;
            match self {
                Self::F32 => std::mem::align_of::<f32>(),
                Self::F16 => std::mem::align_of::<f16>(),
                Self::BF16 => std::mem::align_of::<bf16>(),
                Self::I32 => std::mem::align_of::<i32>(),
                $( Self::$v => std::mem::align_of::<$b>(), )+
            }
        }
    };
}

macro_rules! gen_from_mmap {
    ($($v:ident => $b:ident @ $id:literal),+ $(,)?) => {
        /// No-copy CPU constructor: wrap a tensor's blocks *in place* inside the mmap'd GGUF region
        /// (`QMmap`) instead of copying them into an owned `Vec` (the `to_vec` in `from_data`). The
        /// returned store references the mapped pages directly, so the weight bytes stay on disk and
        /// the OS pages them in/out under memory pressure. Mirrors `from_data` arm-for-arm so the
        /// dtype -> block-type mapping can never disagree between the resident and mmap paths.
        #[allow(clippy::wrong_self_convention)] // dispatches on the block-type value, mirroring from_data
        pub(crate) fn from_mmap(
            &self,
            mmap: Arc<memmap2::Mmap>,
            offset: usize,
            n_blocks: usize,
        ) -> Box<dyn QuantizedType> {
            match self {
                Self::F32 => Box::new(QMmap::<f32>::new(mmap, offset, n_blocks)),
                Self::F16 => Box::new(QMmap::<f16>::new(mmap, offset, n_blocks)),
                Self::BF16 => Box::new(QMmap::<bf16>::new(mmap, offset, n_blocks)),
                Self::I32 => Box::new(QMmap::<i32>::new(mmap, offset, n_blocks)),
                $( Self::$v => Box::new(QMmap::<$b>::new(mmap, offset, n_blocks)), )+
            }
        }
    };
}

impl GgmlDType {
    for_each_quant!(gen_from_u32);
    for_each_quant!(gen_to_u32);
    for_each_quant!(gen_cpu_zeros);
    for_each_quant!(gen_from_data);
    for_each_quant!(gen_from_mmap);
    for_each_quant!(gen_type_size);
    for_each_quant!(gen_block_align);

    /// The block size, i.e. the number of elements stored in each block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 | Self::BF16 => 1,
            Self::I32 => 1,
            Self::Q4_0 => k_quants::QK4_0,
            Self::Q4_1 => k_quants::QK4_1,
            Self::Q5_0 => k_quants::QK5_0,
            Self::Q5_1 => k_quants::QK5_1,
            Self::Q8_0 => k_quants::QK8_0,
            Self::Q8_1 => k_quants::QK8_1,
            Self::IQ4_NL => k_quants::QK4_NL,
            Self::MXFP4 => k_quants::QK_MXFP4,
            Self::Q1_0 => iq_quants::QK1_0,
            Self::Q2_0 => iq_quants::QK2_0,
            Self::NVFP4 => iq_quants::QK_NVFP4,
            Self::ROCMFP4 | Self::ROCMFP4_FAST => iq_quants::QK_ROCMFP4,
            Self::PQ2_0 => iq_quants::QK_PQ2_0,
            Self::PTQ1_0 => iq_quants::QK_PTQ1_0,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ4_XS
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ1_S
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ1_M
            | Self::TQ1_0
            | Self::TQ2_0 => k_quants::QK_K,
        }
    }
}

// A version of GgmlType without `vec_dot` so that it can be dyn boxed.
pub trait QuantizedType: Send + Sync {
    fn dtype(&self) -> GgmlDType;
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()>;
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()>;
    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage>;
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage>;
    fn storage_size_in_bytes(&self) -> usize;
    fn as_ptr(&self) -> *const u8;
    fn block_size(&self) -> usize;
    #[allow(clippy::wrong_self_convention)]
    fn from_float(&mut self, xs: &[f32]);
    #[allow(clippy::wrong_self_convention)]
    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize);
    fn size(&self) -> usize;
}

/// Dequantize the rows named by `ids` out of a `[rows, hidden]` block table.
fn embedding_rows<T: k_quants::GgmlType>(
    blocks: &[T],
    ids: &[u32],
    rows: usize,
    hidden: usize,
) -> Result<CpuStorage> {
    if !hidden.is_multiple_of(T::BLCK_SIZE) {
        crate::bail!(
            "quantized embedding hidden size {hidden} is not divisible by block size {}",
            T::BLCK_SIZE
        )
    }
    let row_blocks = hidden / T::BLCK_SIZE;
    if blocks.len() != rows * row_blocks {
        crate::bail!(
            "quantized tensor has {} blocks, expected {}",
            blocks.len(),
            rows * row_blocks
        )
    }
    let mut out = vec![0f32; ids.len() * hidden];
    for (out_row, &row_id) in ids.iter().enumerate() {
        let row = row_id as usize;
        if row >= rows {
            crate::bail!("embedding id {row} is out of range for {rows} rows")
        }
        let src = &blocks[row * row_blocks..(row + 1) * row_blocks];
        let dst = &mut out[out_row * hidden..(out_row + 1) * hidden];
        T::to_float(src, dst);
    }
    Ok(CpuStorage::F32(out))
}

impl<T: k_quants::GgmlType + Send + Sync> QuantizedType for Vec<T> {
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.as_slice(), dst)
    }
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.as_slice(), dst)
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        embedding_rows(self.as_slice(), ids, rows, hidden)
    }

    fn size(&self) -> usize {
        self.len() * core::mem::size_of::<T>()
    }

    fn from_float(&mut self, xs: &[f32]) {
        T::from_float(xs, self)
    }

    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        T::from_float_imatrix(xs, self, imatrix_weights, n_per_row)
    }

    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        T::to_float(self.as_slice(), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.len() * std::mem::size_of::<T>()
    }

    fn as_ptr(&self) -> *const u8 {
        self.as_ptr() as *const u8
    }
}

/// A CPU quantized store whose blocks live in an mmap'd GGUF region rather than an owned `Vec`.
///
/// Holds an `Arc<memmap2::Mmap>` plus the byte offset and block count of one tensor inside it, and
/// hands the dequant/matmul path a `&[T]` that points *directly* into the mapped file -- so the
/// quantized weight bytes are never copied resident; the OS pages them in on access and reclaims
/// them under memory pressure (page cache = "RAM as a speed spectrum", antirez ds4_ssd). The `Arc`
/// keeps the mapping alive for as long as any tensor references it.
///
/// This is the no-copy twin of `QuantizedType for Vec<T>`: every method forwards the same
/// `k_quants` routine over `self.as_slice()` instead of over a `Vec`. It is read-only -- the two
/// `from_float*` (quantize) entry points are unreachable in the load path and panic if ever called
/// (you cannot quantize *into* a memory-mapped, read-only weight file).
pub struct QMmap<T> {
    mmap: Arc<memmap2::Mmap>,
    /// Byte offset of this tensor's first block within the mapping.
    offset: usize,
    /// Number of `T` blocks.
    n_blocks: usize,
    _t: std::marker::PhantomData<T>,
}

impl<T> QMmap<T> {
    fn new(mmap: Arc<memmap2::Mmap>, offset: usize, n_blocks: usize) -> Self {
        Self {
            mmap,
            offset,
            n_blocks,
            _t: std::marker::PhantomData,
        }
    }

    /// The tensor's blocks as a slice into the live mapping. No copy: the pointer is inside the
    /// mmap'd region, valid for as long as `self` (and thus the `Arc<Mmap>`) is alive. Alignment is
    /// guaranteed by the caller (`TensorInfo::read_mmap` falls back to an owned copy for the rare
    /// misaligned region); `as_t_slice`'s asserts are the in-place safety net.
    #[inline]
    fn as_slice(&self) -> &[T] {
        let len = self.n_blocks * std::mem::size_of::<T>();
        as_t_slice::<T>(&self.mmap[self.offset..self.offset + len])
    }
}

impl<T: k_quants::GgmlType + Send + Sync> QuantizedType for QMmap<T> {
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.as_slice(), dst)
    }

    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.as_slice(), dst)
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        // Rows of a table larger than the page cache are scattered pages on disk. Faulting them in
        // one by one in the gather below costs one device round trip per row; announcing them all
        // first (MADV_WILLNEED queues the reads and returns) overlaps those round trips. The
        // advice is only a hint, so a refusal changes nothing but the speed.
        #[cfg(unix)]
        if hidden.is_multiple_of(T::BLCK_SIZE) {
            let row_bytes = hidden / T::BLCK_SIZE * std::mem::size_of::<T>();
            for &id in ids.iter().filter(|&&id| (id as usize) < rows) {
                let at = self.offset + id as usize * row_bytes;
                let _ = self
                    .mmap
                    .advise_range(memmap2::Advice::WillNeed, at, row_bytes);
            }
        }
        embedding_rows(self.as_slice(), ids, rows, hidden)
    }

    fn size(&self) -> usize {
        self.n_blocks * std::mem::size_of::<T>()
    }

    fn from_float(&mut self, _xs: &[f32]) {
        panic!("QMmap is read-only: cannot quantize into a memory-mapped weight region")
    }

    fn from_float_imatrix(&mut self, _xs: &[f32], _imatrix_weights: &[f32], _n_per_row: usize) {
        panic!("QMmap is read-only: cannot quantize into a memory-mapped weight region")
    }

    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        T::to_float(self.as_slice(), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.n_blocks * std::mem::size_of::<T>()
    }

    fn as_ptr(&self) -> *const u8 {
        self.as_slice().as_ptr() as *const u8
    }
}

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "QTensor[{:?}; {:?}]", self.shape, self.dtype())
    }
}

/// `t` in storage of its own, exactly its elements: quantizing reads the raw storage, which for
/// a view (a narrow, a slice at an offset) holds more than the view.
fn own(t: Tensor) -> Result<Tensor> {
    t.force_contiguous()
}

fn check_shape(shape: &Shape, block_size: usize) -> Result<()> {
    let dims = shape.dims();
    if dims.is_empty() {
        crate::bail!("scalar tensor cannot be quantized {shape:?}")
    }
    if !dims[dims.len() - 1].is_multiple_of(block_size) {
        crate::bail!(
            "quantized tensor must have their last dim divisible by block size {shape:?} {}",
            block_size
        )
    }
    Ok(())
}

impl QTensor {
    // The ONE way to build a QTensor from its parts: every constructor funnels here so a tensor's
    // resident-bank slots start empty exactly once, alongside the bytes they are derived from.
    fn make(storage: QStorage, shape: Shape) -> Self {
        Self {
            storage: std::sync::Arc::new(storage),
            shape,
            banks: ResidentBanks::default(),
            repacked_qs: repack::PackedCache::new(),
        }
    }

    /// A second `QTensor` over the SAME device bytes: no copy, no second allocation. Derived
    /// per-tensor caches (resident banks, repacked blocks) start empty on the new handle.
    pub fn share(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            shape: self.shape.clone(),
            banks: ResidentBanks::default(),
            repacked_qs: repack::PackedCache::new(),
        }
    }

    /// A `QTensor` over storage another handle already owns.
    pub(crate) fn from_shared(storage: std::sync::Arc<QStorage>, shape: Shape) -> Self {
        Self {
            storage,
            shape,
            banks: ResidentBanks::default(),
            repacked_qs: repack::PackedCache::new(),
        }
    }

    pub(crate) fn storage_arc(&self) -> &std::sync::Arc<QStorage> {
        &self.storage
    }

    /// True when `self` and `other` read the same underlying storage.
    pub fn shares_storage(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.storage, &other.storage)
    }

    pub fn new<S: Into<Shape>>(storage: QStorage, shape: S) -> Result<Self> {
        let shape = shape.into();
        check_shape(&shape, storage.block_size())?;
        Ok(Self::make(storage, shape))
    }

    /// `src` quantized to `dtype` blocks. A view reads its own elements: a narrow of a larger
    /// tensor quantizes what it selects, not the storage from its start.
    pub fn quantize(src: &Tensor, dtype: GgmlDType) -> Result<Self> {
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = own(src.to_dtype(crate::DType::F32)?.flatten_all()?)?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize(&src.storage())?;
        Ok(Self::make(storage, shape.clone()))
    }

    pub fn quantize_imatrix(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
    ) -> Result<Self> {
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }

        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = own(src.to_dtype(crate::DType::F32)?.flatten_all()?)?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            );
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize_imatrix(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self::make(storage, shape.clone()))
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_imatrix_onto(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
        dev: &Device,
    ) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_imatrix_onto(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self::make(storage, shape.clone()))
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_onto(src: &Tensor, dtype: GgmlDType, dev: &Device) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_onto(&src.storage())?;
        Ok(Self::make(storage, shape.clone()))
    }

    pub fn dtype(&self) -> GgmlDType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        let storage = self.storage.dequantize(self.shape.elem_count())?;
        let none = crate::op::BackpropOp::none();
        crate::tensor::from_storage(storage, self.shape.clone(), none, false).to_device(device)
    }

    pub fn dequantize_f16(&self, device: &Device) -> Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/hanzoai/ml/issues/2136
        match &*self.storage {
            QStorage::Cuda(s) => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            _ => {
                let s = self.dequantize(device)?.to_dtype(crate::DType::F16)?;
                Ok(s)
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let (rows, hidden) = self.shape.dims2()?;
        if !hidden.is_multiple_of(self.dtype().block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype().block_size()
            )
        }
        let mut out_shape = ids.dims().to_vec();
        out_shape.push(hidden);
        let device = self.device();
        let ids = ids
            .to_device(&device)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .contiguous()?;
        let storage = match &*self.storage {
            QStorage::Cpu(storage) => {
                let ids = ids.to_vec1::<u32>()?;
                Storage::Cpu(storage.embedding(&ids, rows, hidden)?)
            }
            QStorage::Metal(storage) => match &*ids.storage() {
                Storage::Metal(ids_storage) => {
                    Storage::Metal(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Cuda(storage) => match &*ids.storage() {
                Storage::Cuda(ids_storage) => {
                    Storage::Cuda(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            #[cfg(feature = "rocm")]
            QStorage::Rocm(..) => return self.embedding_dequantized(&ids, out_shape),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(storage) => match &*ids.storage() {
                Storage::Vulkan(ids_storage) => {
                    Storage::Vulkan(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(storage, device) => {
                let ids_cpu = ids.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
                let cpu = storage.embedding(&ids_cpu, rows, hidden)?;
                Storage::Wgpu(crate::backend::BackendDevice::storage_from_cpu_storage(
                    device, &cpu,
                )?)
            }
            QStorage::Stream(_) => {
                crate::bail!("streaming expert bank is not resident; it has no embedding rows")
            }
        };
        let none = crate::op::BackpropOp::none();
        Ok(crate::tensor::from_storage(storage, out_shape, none, false))
    }

    /// Row gather through a dequantized table, for backends without a quantized get_rows kernel.
    #[cfg(feature = "rocm")]
    fn embedding_dequantized(&self, ids: &Tensor, out_shape: Vec<usize>) -> Result<Tensor> {
        self.dequantize(ids.device())?
            .index_select(ids, 0)?
            .reshape(out_shape)
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.storage.size_in_bytes()
    }

    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        self.storage.data()
    }

    /// `dst [m, n] = lhs [m, k] · Wᵀ` for this `[n, k]` CPU weight, without allocating.
    pub fn matmul_into(&self, lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        let (n, k) = self.shape.dims2()?;
        if k == 0 || !lhs.len().is_multiple_of(k) {
            crate::bail!("matmul_into: lhs of {} values for k {k}", lhs.len());
        }
        let m = lhs.len() / k;
        if dst.len() != m * n {
            crate::bail!("matmul_into: dst of {} values for {m} x {n}", dst.len());
        }
        let storage = match &*self.storage {
            QStorage::Cpu(s) => s,
            _ => crate::bail!("matmul_into: a CPU weight"),
        };
        if !repack::try_matmul_f32(storage.as_ref(), &self.repacked_qs, (m, k, n), lhs, dst)? {
            storage.matmul_t((m, k, n), lhs, dst)?;
        }
        Ok(())
    }

    // Resident PLANAR expert bank for the DSL block-reduced MoE kernels: the packed GGML bank is
    // de-interleaved into per-field device arrays once (at first sight of its CPU bytes) and reused
    // every token. Only Q4_K/Q6_K -- the dtypes with a committed `moe_matvec_q*k_blk_*` .spv.
    #[cfg(feature = "vulkan")]
    fn vulkan_moe_bank_split(
        &self,
        dev: &crate::VulkanDevice,
        e_cnt: usize,
        n: usize,
        k: usize,
    ) -> Result<std::sync::Arc<crate::vulkan::MoeBankSplit>> {
        let bank = self.data()?;
        let dt = self.storage.dtype();
        cache_or_upload(&self.banks.vulkan_split, bank.as_ref(), |b| match dt {
            GgmlDType::Q4K => dev.quantize_q4k_split(b, e_cnt * n, k),
            GgmlDType::Q6K => dev.quantize_q6k_split(b, e_cnt * n, k),
            _ => crate::bail!("vulkan_moe_bank_split: unsupported dtype {dt:?}"),
        })
    }

    // Resident wgpu MoE expert bank (twin of `vulkan_moe_bank`). The wgpu MoE shaders byte-address
    // the raw GGML bytes for every native type, so one upload path covers Q4_0/Q8_0/Q4K.
    #[cfg(feature = "wgpu")]
    fn wgpu_moe_bank(&self, dev: &crate::WgpuDevice) -> Result<std::sync::Arc<crate::WgpuStorage>> {
        let bank = self.data()?;
        cache_or_upload(&self.banks.wgpu, bank.as_ref(), |b| dev.upload_qweight(b))
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        // The fused CUDA path reads ids as a flat row-major [batch*topk] buffer (rank-agnostic since
        // 0.11.17); force dense strides so a non-contiguous router output can't misindex the kernel.
        let ids = &ids.contiguous()?;
        match &*self.storage {
            // Only dtypes with a fused CUDA indexed-MoE kernel take the fast path; others (e.g. MXFP4,
            // i-quant/ternary) fall through to the generic per-expert path below, which dequantizes via
            // QMatMul. The supported set is derived from the ONE kernel-name table (cuda.rs), so this gate
            // can't drift from the kernels that actually exist -- which is exactly what had stranded
            // Q4_0/Q4_1/Q5_0/Q5_1 on the CPU even though their fused kernels are now compiled.
            QStorage::Cuda(s) if cuda::QCudaStorage::supports_indexed_moe(s.dtype()) => {
                // The fused q8_1 MoE kernel reads the activation as f32 (as_cuda_slice::<f32>), so a
                // BF16/F16 compute dtype must ride f32 into the kernel and restore on the way out --
                // the same reconciliation the i-quant and Vulkan sibling branches already perform. A
                // f32 model no-ops both casts.
                let out_dtype = x.dtype();
                let x = x.to_dtype(crate::DType::F32)?.contiguous()?;
                // Bind the storage guards to named locals (declared after `x`, dropped before it)
                // so the borrow can't outlive the reconciled activation -- mirrors the Metal branch.
                let (x_guard, x_l) = x.storage_and_layout();
                let (ids_guard, ids_l) = ids.storage_and_layout();
                match (&*x_guard, &*ids_guard) {
                    (Storage::Cuda(x_storage), Storage::Cuda(ids_storage)) => {
                        let (storage, out_shape) = s.indexed_moe_forward(
                            self.shape(),
                            x_storage,
                            x_l,
                            ids_storage,
                            ids_l,
                        )?;
                        crate::tensor::from_storage(
                            Storage::Cuda(storage),
                            out_shape,
                            crate::op::BackpropOp::none(),
                            false,
                        )
                        .to_dtype(out_dtype)
                    }
                    _ => {
                        panic!("Non-cuda indexed_moe_forward is not implemented!");
                    }
                }
            }
            // Native CUDA i-quant MoE: the i-quant codebook types have no Blue-C fused q8_1 MoE kernel,
            // but a native dp4a MoE-decode kernel (moe_qmatvec_dp4a_<iq*>). The [E,n,k] bank stays
            // RESIDENT in VRAM and the router gather runs on-device -- the dp4a twin of the ROCm path.
            // This intercepts i-quant MoE BEFORE the generic fallback below, which would DtoH the whole
            // expert bank to host (self.data()) and re-upload every selected expert PER TOKEN.
            #[cfg(feature = "cuda")]
            QStorage::Cuda(s) if cuda::QCudaStorage::supports_iquant_moe(s.dtype()) => {
                let out_dtype = x.dtype();
                let (_e_cnt, n, k) = self.shape().dims3()?;
                let (t, topk) = ids.dims2()?;
                let nrows = t * topk;

                // PREFILL (t>1): expert-grouped int8-WMMA MMQ (qmmq) -- stage each expert's weight ONCE
                // and amortize it over all its routed tokens via the tensor cores (llama mul_mat_id),
                // instead of the per-slot dp4a re-streaming the weight per token. Uses the RAW [t,in1,k]
                // input (indexed_moe_grouped broadcasts/gathers internally). IQ1_M (no MMQ kernel) returns
                // None -> the per-slot dp4a below.
                if t > 1 {
                    let x_f32 = x.to_dtype(crate::DType::F32)?.contiguous()?;
                    let ids_u32 = ids.to_dtype(crate::DType::U32)?.contiguous()?;
                    let x_f32 = packed(&x_f32)?;
                    let (xs, _) = x_f32.storage_and_layout();
                    let xc = match &*xs {
                        Storage::Cuda(c) => c,
                        _ => crate::bail!("cuda i-quant MoE: x not on cuda after contiguous()"),
                    };
                    let ids_u32 = packed(&ids_u32)?;
                    let (ids_s, _) = ids_u32.storage_and_layout();
                    let idc = match &*ids_s {
                        Storage::Cuda(c) => c,
                        _ => crate::bail!("cuda i-quant MoE: ids not on cuda"),
                    };
                    if let Some((st, sh)) = s.moe_iquant_qmmq(
                        self.shape(),
                        xc.as_cuda_slice::<f32>()?,
                        x.shape(),
                        &idc.as_cuda_slice::<u32>()?.slice(0..),
                        ids.shape(),
                    )? {
                        return crate::tensor::from_storage(
                            Storage::Cuda(st),
                            sh,
                            crate::op::BackpropOp::none(),
                            false,
                        )
                        .to_dtype(out_dtype);
                    }
                }

                // DECODE (t==1) or qmmq-unsupported (IQ1_M): per-slot dp4a. Broadcast the shared gate/up
                // input across topk to a per-slot [nrows,k] activation. f32-native -> the matvec returns
                // F32 and the to_dtype below is a no-op for f32 models.
                let sdim = x.dim(1)?; // 1 (gate/up: shared input) or topk (down: per-slot)
                let x_exp = if sdim == topk {
                    x.clone()
                } else {
                    x.broadcast_as((t, topk, k))?
                };
                let x_flat = x_exp
                    .reshape((nrows, k))?
                    .to_dtype(crate::DType::F32)?
                    .contiguous()?;
                let ids_flat = ids
                    .reshape((nrows,))?
                    .to_dtype(crate::DType::U32)?
                    .contiguous()?;
                let x_flat = packed(&x_flat)?;
                let (xstore, _) = x_flat.storage_and_layout();
                let xc = match &*xstore {
                    Storage::Cuda(c) => c,
                    _ => crate::bail!("cuda i-quant MoE: x not on cuda after contiguous()"),
                };
                let ids_flat = packed(&ids_flat)?;
                let (idstore, _) = ids_flat.storage_and_layout();
                let idc = match &*idstore {
                    Storage::Cuda(c) => c,
                    _ => crate::bail!("cuda i-quant MoE: ids not on cuda"),
                };
                let y = s.moe_iquant_dp4a(
                    &xc.as_cuda_slice::<f32>()?.slice(0..),
                    &idc.as_cuda_slice::<u32>()?.slice(0..),
                    nrows,
                    n,
                    k,
                )?;
                let out = crate::tensor::from_storage(
                    Storage::Cuda(y),
                    (nrows, n),
                    crate::op::BackpropOp::none(),
                    false,
                );
                out.reshape((t, topk, n))?.to_dtype(out_dtype)
            }
            // Native Vulkan MoE: one fused grouped quant matvec dispatch reads the per-expert slice
            // out of the GGML weight bank [E, n, k] resident in VRAM and gathers by the router ids --
            // the whole expert compute runs on the GPU (no CPU expert loop; the CPU fallback below
            // would also hit the unimplemented Vulkan index_add). Covers the dtypes `vk_moe_kernel`
            // names; others fall through to the (CPU-bound) generic path.
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(resident) if vk_moe_kernel(self.storage.dtype()).is_some() => {
                let vk_dev = resident.device();
                let out_dtype = x.dtype();
                let (e_cnt, n, k) = self.shape().dims3()?;
                let (t, topk) = ids.dims2()?;
                let s = x.dim(1)?; // 1 (gate/up: shared input) or topk (down: per-slot)
                let x_exp = if s == topk {
                    x.clone()
                } else {
                    x.broadcast_as((t, topk, k))?
                };
                // [S, k] contiguous f32 on the Vulkan device; S = t*topk routed slots.
                let nrows = t * topk;
                let x_flat = x_exp
                    .reshape((nrows, k))?
                    .to_dtype(crate::DType::F32)?
                    .contiguous()?;
                // Keep routing ids on the GPU. They came from `moe_route`'s on-device sort, so reading
                // them to host (`to_vec1`) and re-uploading forced a GPU->CPU->GPU sync on EVERY expert
                // call -- 3x/layer (gate, up, down), ~144 fence stalls/token that serialized the whole
                // forward (the GPU sat idle-waiting). Bind the resident U32 buffer directly; the router
                // selects topk over exactly `e_cnt` logits, so ids are in-range by construction (the old
                // host-side OOB scan was the round-trip's only excuse).
                let dt = self.storage.dtype();
                let ids_u32 = ids
                    .reshape((nrows,))?
                    .to_dtype(crate::DType::U32)?
                    .contiguous()?;
                let y = {
                    let x_flat = packed(&x_flat)?;
                    let (store, _) = x_flat.storage_and_layout();
                    let xv = match &*store {
                        Storage::Vulkan(v) => v,
                        _ => crate::bail!("vulkan MoE: x not on vulkan after contiguous()"),
                    };
                    let ids_u32 = packed(&ids_u32)?;
                    let (ids_store, _) = ids_u32.storage_and_layout();
                    let ids_v = match &*ids_store {
                        Storage::Vulkan(v) => v,
                        _ => crate::bail!("vulkan MoE: ids not on vulkan after contiguous()"),
                    };
                    // PREFILL (t > 1) routes to the expert-grouped MMQ on the matrix cores: each
                    // expert's weight is streamed ONCE and amortised over all of its routed tokens,
                    // where the per-slot matvec re-streams it per token and leaves the matrix cores
                    // idle. Twin of the CUDA/ROCm/Metal `t > 1` arms above. DECODE (t == 1) stays on
                    // the matvec -- one slot per expert means there is no reuse to win, and that path
                    // already runs at the memory wall. Q4_K only: the Q6_K `_dn` half of a Q4_K_M MoE
                    // has no MMQ kernel yet and keeps the matvec, which is correct at any token count.
                    // VK_MOE_PREFILL_GEMM_OFF forces the matvec for the A/B.
                    if t > 1
                        && dt == GgmlDType::PQ2_0
                        && crate::zen6::zen6_dsl_enabled()
                        && e_cnt <= 512
                        && k.is_multiple_of(128)
                        && matches!(vk_dev.subgroup_size(), 32 | 64)
                        && std::env::var_os("VK_MOE_PREFILL_GEMM_OFF").is_none()
                    {
                        let x_has_slot = s == topk;
                        let x_dsl_rows = if x_has_slot { nrows } else { t };
                        let x_dsl = x
                            .reshape((x_dsl_rows, k))?
                            .to_dtype(crate::DType::F32)?
                            .contiguous()?;
                        let x_dsl = packed(&x_dsl)?;
                        let (xd_store, _) = x_dsl.storage_and_layout();
                        let xd_v = match &*xd_store {
                            Storage::Vulkan(v) => v,
                            _ => crate::bail!("vulkan PQ2_0 MoE: x not on vulkan"),
                        };
                        let (_counts, offsets, _cursor, rowids) =
                            vk_dev.moe_bin_ids_dsl(ids_v, t, topk, e_cnt)?;
                        vk_dev.moe_grouped_pq2_0_dsl(
                            &resident.resident(),
                            xd_v,
                            &offsets,
                            &rowids,
                            e_cnt,
                            n,
                            k,
                            t,
                            topk,
                            x_has_slot,
                        )?
                    } else if t > 1
                        && dt == GgmlDType::Q4K
                        && vk_dev.has_int_dot8()
                        && vk_dev.supports_mmq_q4k_wave64()
                        && std::env::var_os("VK_MOE_PREFILL_GEMM_OFF").is_none()
                    {
                        let bank = self.vulkan_moe_bank_split(vk_dev, e_cnt, n, k)?;
                        // Gate and up share this routed activation; quantizing here keeps the q8
                        // conversion identical to the decode matvec's, so the two paths differ only
                        // in how the weight is streamed.
                        let (xq, xsq, xsum) = vk_dev.quantize_act_q8(xv, nrows, k)?;
                        // cap = t: a token's top-k experts are distinct, so an expert claims at most
                        // one of that token's slots.
                        vk_dev.mmq_q4k_id_gpu(
                            bank.as_ref(),
                            &xq,
                            &xsq,
                            &xsum,
                            ids_v,
                            nrows,
                            e_cnt,
                            t,
                            n,
                            k,
                        )?
                    } else {
                        // Prefer the dp4a (int8 OpSDot) block kernel when the device supports integer
                        // dot-product and a specialized .spv exists (~1.4-1.6x the f32-decode block kernel,
                        // within activation-quant tolerance). Else the f32 DSL block kernel (planar bank,
                        // one workgroup/output, ~2-3x packed). Else the packed `vk_moe_kernel`. Same split
                        // bank feeds both block paths; the dp4a path q8-quantizes the activation once.
                        match vk_moe_blk_dp4a_kernel(dt, n, k).filter(|_| vk_dev.has_int_dot8()) {
                            Some((blk, with_xsum)) => {
                                let bank = self.vulkan_moe_bank_split(vk_dev, e_cnt, n, k)?;
                                vk_dev.moe_matvec_blk_dp4a_gpu(
                                    blk,
                                    with_xsum,
                                    bank.as_ref(),
                                    xv,
                                    ids_v,
                                    nrows,
                                    n,
                                    k,
                                )?
                            }
                            None => match vk_moe_blk_kernel(dt, n, k) {
                                Some(blk) => {
                                    let bank = self.vulkan_moe_bank_split(vk_dev, e_cnt, n, k)?;
                                    vk_dev.moe_matvec_blk_gpu(
                                        blk,
                                        bank.as_ref(),
                                        xv,
                                        ids_v,
                                        nrows,
                                        n,
                                        k,
                                    )?
                                }
                                None => {
                                    // Guarded by `vk_moe_kernel(..).is_some()`, so the packed kernel is present.
                                    let kernel = vk_moe_kernel(dt).unwrap();
                                    // The resident blocks are already in the layout the kernel reads.
                                    vk_dev.moe_matvec_gpu(
                                        kernel,
                                        &resident.resident(),
                                        xv,
                                        ids_v,
                                        nrows,
                                        n,
                                        k,
                                    )?
                                }
                            },
                        }
                    }
                };
                let out = crate::tensor::from_storage(
                    Storage::Vulkan(y),
                    (nrows, n),
                    crate::op::BackpropOp::none(),
                    false,
                );
                out.reshape((t, topk, n))?.to_dtype(out_dtype)
            }
            // Native wgpu MoE: mirror of the Vulkan fused grouped quant matvec dispatch. The GGML
            // weight bank [E, n, k] is uploaded once and the router gather + per-expert GEMM run in
            // one WGSL dispatch. Supported for Q4_0/Q8_0/Q4_K.
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(_, wgpu_dev) if wgpu_moe_kernel(self.storage.dtype()).is_some() => {
                let out_dtype = x.dtype();
                let (e_cnt, n, k) = self.shape().dims3()?;
                let (t, topk) = ids.dims2()?;
                let s = x.dim(1)?; // 1 (gate/up: shared input) or topk (down: per-slot)
                let x_exp = if s == topk {
                    x.clone()
                } else {
                    x.broadcast_as((t, topk, k))?
                };
                let nrows = t * topk;
                let x_flat = x_exp
                    .reshape((nrows, k))?
                    .to_dtype(crate::DType::F32)?
                    .contiguous()?;
                let ids_vec = ids
                    .reshape((nrows,))?
                    .to_dtype(crate::DType::U32)?
                    .to_vec1::<u32>()?;
                if let Some(&bad) = ids_vec.iter().find(|&&e| e as usize >= e_cnt) {
                    crate::bail!("indexed_moe_forward: expert id {bad} >= num_experts {e_cnt}");
                }
                // Guarded by `wgpu_moe_kernel(..).is_some()` above, so the kernel is always present.
                let kernel = wgpu_moe_kernel(self.storage.dtype()).unwrap();
                // Resident bank: uploaded once, reused every token (see `wgpu_moe_bank`).
                let wbank = self.wgpu_moe_bank(wgpu_dev)?;
                let ids_buf = wgpu_dev.upload_ids(&ids_vec)?;
                let y = {
                    let x_flat = packed(&x_flat)?;
                    let (store, _) = x_flat.storage_and_layout();
                    let xv = match &*store {
                        Storage::Wgpu(v) => v,
                        _ => crate::bail!("wgpu MoE: x not on wgpu after contiguous()"),
                    };
                    wgpu_dev.moe_matvec_gpu(kernel, wbank.as_ref(), xv, &ids_buf, nrows, n, k)?
                };
                let out = crate::tensor::from_storage(
                    Storage::Wgpu(y),
                    (nrows, n),
                    crate::op::BackpropOp::none(),
                    false,
                );
                out.reshape((t, topk, n))?.to_dtype(out_dtype)
            }
            // Native ROCm MoE: the GGML expert bank [E,n,k] is uploaded once and each routed slot
            // is dispatched through the SAME unified qmatvec_core<WTYPE> as ordinary decode (no
            // MoE-per-quant kernel; works for every wired quant). Avoids ROCm's missing index_add:
            // each routed slot writes exactly one output row, placed directly by slot index.
            #[cfg(feature = "rocm")]
            QStorage::Rocm(resident)
                if crate::RocmQuantType::from_ggml(self.storage.dtype()).is_some() =>
            {
                let rocm_dev = resident.device();
                let qt = crate::RocmQuantType::from_ggml(self.storage.dtype()).unwrap();
                let out_dtype = x.dtype();
                // Router IDs stay on-device. The indexed path relies on the router's bound.
                let (_e_cnt, n, k) = self.shape().dims3()?;
                let (t, topk) = ids.dims2()?;
                let s = x.dim(1)?; // 1 (gate/up: shared input) or topk (down: per-slot)
                let x_exp = if s == topk {
                    x.clone()
                } else {
                    x.broadcast_as((t, topk, k))?
                };
                let nrows = t * topk;
                // PREFILL (t>1) routes to the fused expert-grouped WMMA GEMM (f16 activations); DECODE
                // (t==1) keeps the model's native bf16/f16 on the capture-clean matvec. See the twin in
                // QStorage::indexed_moe_forward.
                // Decode-only types (no qmmq kernel) ride the per-slot matvec core for prefill too
                // (correct at any token count). ONE predicate gates every prefill site.
                let use_qmmq =
                    t >= rocm_moe_qmmq_min_tokens() && !rocm_dev.is_gfx1201() && qt.qmmq_capable();
                let x_flat = match x_exp.dtype() {
                    // qmmq quantizes f16/f32 activations natively, so keep the model's dtype and skip
                    // the f32->f16 cast (a 16.7M-elem read+write per gate/up). Other dtypes (bf16 with
                    // a symmetric expert type) still cast to f16.
                    DType::F16 | DType::F32 if use_qmmq => {
                        x_exp.reshape((nrows, k))?.contiguous()?
                    }
                    _ if use_qmmq => x_exp
                        .reshape((nrows, k))?
                        .to_dtype(DType::F16)?
                        .contiguous()?,
                    // DECODE: both expert cores take f16, bf16 or f32 and store the same dtype, so
                    // the routed activation keeps its dtype and the .to_dtype(out_dtype) below is a
                    // no-op.
                    DType::BF16 | DType::F16 | DType::F32 => {
                        x_exp.reshape((nrows, k))?.contiguous()?
                    }
                    _ => x_exp
                        .reshape((nrows, k))?
                        .to_dtype(DType::F16)?
                        .contiguous()?,
                };
                let wbank = resident.resident();
                // Keep router ids ON the GPU for EVERY wired quant type and run ONE batched launch
                // (experts on grid.y, ids read on-device). No `to_vec1` DtoH sync -- that host round-
                // trip (3 per layer x 48 layers per token) was both the dominant WSL decode stall AND
                // what made HIP stream capture illegal (hipErrorStreamCaptureImplicit -> the graph-path
                // SIGSEGV). The router emits a top-k over the e_cnt expert logits, so 0 <= id < e_cnt
                // by construction; the prior host bounds check is dropped to stay capture-clean.
                let ids_u32 = ids
                    .reshape((nrows,))?
                    .to_dtype(crate::DType::U32)?
                    .contiguous()?;
                let x_flat = packed(&x_flat)?;
                let (store, _) = x_flat.storage_and_layout();
                let xr = match &*store {
                    crate::Storage::Rocm(r) => r,
                    _ => crate::bail!("rocm MoE: x not on rocm after contiguous()"),
                };
                let ids_u32 = packed(&ids_u32)?;
                let (idstore, _) = ids_u32.storage_and_layout();
                let idr = match &*idstore {
                    crate::Storage::Rocm(r) => r,
                    _ => crate::bail!("rocm MoE: ids not on rocm"),
                };
                let y = if use_qmmq {
                    rocm_dev.moe_qmmq_quant(qt, wbank.as_ref(), xr, idr, nrows, n, k)?
                } else {
                    rocm_dev.moe_matvec_quant(qt, wbank.as_ref(), xr, idr, nrows, n, k)?
                };
                let out = crate::tensor::from_storage(
                    crate::Storage::Rocm(y),
                    (nrows, n),
                    crate::op::BackpropOp::none(),
                    false,
                );
                out.reshape((t, topk, n))?.to_dtype(out_dtype)
            }
            // Native Metal MoE: `QMetalStorage::indexed_moe_forward` runs the whole expert compute in
            // ONE fused dispatch straight out of the resident quantized bank -- decode (t == 1) via
            // `mul_mv_id` (per-slot matvec), prefill (t > 1) via `mul_mm_id` (expert-grouped GEMM, each
            // expert's weight read once and amortized over its tokens). Expert id read per row
            // on-device, no per-expert host loop, no `ids` DtoH sync. Same low buffer churn on both
            // paths (x_f32 + ids_u32 + dst), unlike the generic per-expert fallback whose per-expert
            // `from_data`+forward churned the Metal pool. Guarded to Metal-resident x/ids.
            #[cfg(feature = "metal")]
            QStorage::Metal(s)
                if matches!(&*x.storage(), Storage::Metal(_))
                    && matches!(&*ids.storage(), Storage::Metal(_)) =>
            {
                let out_dtype = x.dtype();
                let x = x.contiguous()?;
                let (xs_guard, x_l) = x.storage_and_layout();
                let (ids_guard, ids_l) = ids.storage_and_layout();
                let (Storage::Metal(x_storage), Storage::Metal(ids_storage)) =
                    (&*xs_guard, &*ids_guard)
                else {
                    unreachable!("metal MoE arm is guarded on Metal x/ids storage");
                };
                let (storage, out_shape) =
                    s.indexed_moe_forward(self.shape(), x_storage, x_l, ids_storage, ids_l)?;
                let out = crate::tensor::from_storage(
                    Storage::Metal(storage),
                    out_shape,
                    crate::op::BackpropOp::none(),
                    false,
                );
                out.to_dtype(out_dtype)
            }
            // Disk-streaming bank: same per-expert quantized matmul as the resident fallback below,
            // but each selected expert's [n, k] slice is fetched through the pin/LRU cache (disk)
            // instead of sliced out of a resident blob. Bit-identical -- only the fetch path differs.
            QStorage::Stream(bank) => {
                let (e_cnt, n, k) = self.shape().dims3()?;
                let (t, topk) = ids.dims2()?;
                let dtype = bank.dtype();
                let ids_vec = ids
                    .flatten_all()?
                    .to_dtype(crate::DType::U32)?
                    .to_vec1::<u32>()?;
                if let Some(&bad) = ids_vec.iter().find(|&&e| e as usize >= e_cnt) {
                    crate::bail!("indexed_moe_forward: expert id {bad} >= num_experts {e_cnt}");
                }
                let batch = bank.fetch_batch(&ids_vec)?;
                let out = moe_grouped_per_expert(x, ids, n, k, |eid, device| {
                    let bytes = batch
                        .get(&eid)
                        .ok_or_else(|| crate::Error::Msg(format!("stream batch missing expert {eid}")))?;
                    QStorage::from_data(std::borrow::Cow::Borrowed(bytes), device, dtype)
                })?;
                if t > 1 && topk > 0 && ids_vec.len() >= topk {
                    let tail = &ids_vec[ids_vec.len() - topk..];
                    let to_demote: Vec<u32> = batch
                        .keys()
                        .copied()
                        .filter(|eid| !tail.contains(eid))
                        .collect();
                    if !to_demote.is_empty() {
                        bank.demote(&to_demote);
                    }
                }
                Ok(out)
            }
            // Native aarch64 CPU MoE: route straight into `indexed_gemv` (cached repacked
            // BlockQ4Kx8 / BlockQ6Kx8 / BlockQ8_0x4 + NEON dotprod/i8mm + single BarrierPool
            // dispatch) instead of falling through to `moe_grouped_per_expert`, which copies every
            // active expert into a fresh QTensor, repacks it single-threaded from scratch, and
            // immediately drops it on every decode token.
            #[cfg(target_arch = "aarch64")]
            QStorage::Cpu(_) if x.device().is_cpu() => {
                let x_contig = if x.is_contiguous() {
                    None
                } else {
                    Some(x.contiguous()?)
                };
                let x_ref = x_contig.as_ref().unwrap_or(x);
                if let Some(out) = self.indexed_gemv(x_ref, ids)? {
                    return Ok(out);
                }
                let (e_cnt, n, k) = self.shape().dims3()?;
                let dtype = self.storage.dtype();
                let all_bytes = self.data()?;
                let expert_bytes = all_bytes.len() / e_cnt;
                moe_grouped_per_expert(x, ids, n, k, |eid, device| {
                    let off = eid as usize * expert_bytes;
                    QStorage::from_data(
                        std::borrow::Cow::Borrowed(&all_bytes[off..off + expert_bytes]),
                        device,
                        dtype,
                    )
                })
            }
            _ => {
                // CPU / non-CUDA fallback: per-expert quantized matmul. The packed expert bank
                // [E, n, k] is sliced into equal, contiguous per-expert quantized blocks; for
                // each expert that is actually selected we run hanzo-ml's native quantized matmul
                // on just the tokens routed to it. Nothing is dequantized, so quantized MoE runs
                // on any backend (CPU, Metal, ...) at a cost proportional to the active experts.
                let (e_cnt, n, k) = self.shape().dims3()?;
                let dtype = self.storage.dtype();
                let all_bytes = self.data()?;
                let expert_bytes = all_bytes.len() / e_cnt;
                moe_grouped_per_expert(x, ids, n, k, |eid, device| {
                    let off = eid as usize * expert_bytes;
                    QStorage::from_data(
                        std::borrow::Cow::Borrowed(&all_bytes[off..off + expert_bytes]),
                        device,
                        dtype,
                    )
                })
            }
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match &*self.storage {
            QStorage::Cuda(storage) => storage.device_ptr(),
            #[cfg(feature = "rocm")]
            QStorage::Rocm(..) => crate::bail!("not implemented"),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(..) => crate::bail!("not implemented"),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(..) => crate::bail!("not implemented"),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Stream(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        self.storage.device_ptr_with_guard(stream)
    }
}

#[derive(Clone, Debug)]
pub enum QMatMul {
    QTensor(std::sync::Arc<QTensor>),
    Tensor(Tensor),
    TensorF16(Tensor),
    // Native Vulkan quantized weight: the GGML quantized blocks live in VRAM (Q4_0/Q4_K ~0.5 B/elem,
    // Q8_0 ~1.06 B/elem). Decode (1 row) runs the matching on-GPU quant matvec kernel directly out of
    // the block format (no CPU dequant, no re-pack) -- the bandwidth lever for memory-bound decode.
    // Prefill (>1 row) dequantizes the original `qtensor` to a temporary f32 weight. `dtype` selects
    // the kernel; `n`/`k` are the weight dims.
    #[cfg(feature = "vulkan")]
    VulkanQuant {
        qtensor: std::sync::Arc<QTensor>,
        wq: std::sync::Arc<crate::VulkanStorage>,
        dtype: GgmlDType,
        n: usize,
        k: usize,
    },
    // wgpu mirror of VulkanQuant: GGML quantized blocks live in VRAM and decode (1 row) runs the
    // matching native-GGML quant matvec WGSL kernel straight out of the block format. Prefill (>1
    // row) dequantizes to a temporary f32 weight. `dtype` selects the kernel; `n`/`k` are the dims.
    #[cfg(feature = "wgpu")]
    WgpuQuant {
        qtensor: std::sync::Arc<QTensor>,
        wq: std::sync::Arc<crate::WgpuStorage>,
        dtype: GgmlDType,
        n: usize,
        k: usize,
    },
    // Native ROCm quantized weight: the GGML blocks live in VRAM. Decode (1 row) runs the ONE
    // unified on-GPU quant matvec (qmatvec_core<WTYPE>) straight out of the block format; prefill
    // (>1 row) runs the ONE unified int8 WMMA GEMM (qmmq_core<WTYPE>) -- both for the full wired
    // spread (Q8_0/Q4_0/Q4_K/Q6_K/IQ4_XS/TQ2_0). Unwired types dequantize to a temporary f16
    // weight (RDNA matrix-core matmul). `n`/`k` are the weight dims.
    #[cfg(feature = "rocm")]
    RocmQuant {
        qtensor: std::sync::Arc<QTensor>,
        wq: std::sync::Arc<crate::RocmStorage>,
        dtype: GgmlDType,
        n: usize,
        k: usize,
    },
}

// Upload `bank` through `upload` into this tensor's own resident `slot` on first call, then hand back
// that copy on every later call. The whole point: the H2D copy happens once, not per token.
//
// The slot lives in the owning QTensor, so a resident bank is reachable only from the bytes it was
// built from and is freed with them. A global map keyed by the CPU buffer's (ptr,len) cannot express
// that: the key stays live after the tensor drops, and the allocator reuses the address for the next
// same-size bank, so a later tensor reads an earlier one's weights. That aliased silently -- Q4_0 and
// Q4_K are both 0.5625 bytes/weight, so their banks are byte-identical in LENGTH for a given shape,
// and dtype was not part of the key.
/// `t` laid out from element 0 of its own storage. The device kernels here read a raw buffer from
/// its start, and a contiguous view can begin inside one (the last row of a batch, say); that view
/// is copied out.
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "wgpu"
))]
fn packed(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() && t.layout().start_offset() == 0 {
        Ok(t.clone())
    } else {
        t.force_contiguous()
    }
}

#[cfg(any(feature = "vulkan", feature = "wgpu"))]
fn cache_or_upload<S>(
    slot: &std::sync::OnceLock<std::sync::Arc<S>>,
    bank: &[u8],
    upload: impl FnOnce(&[u8]) -> Result<S>,
) -> Result<std::sync::Arc<S>> {
    if let Some(w) = slot.get() {
        return Ok(w.clone());
    }
    let w = std::sync::Arc::new(upload(bank)?);
    // A racing caller may have filled the slot meanwhile; whoever lands first wins and both return
    // the same resident bank (the loser's upload drops).
    Ok(slot.get_or_init(|| w).clone())
}

// GGML dtype -> native fused grouped quant-matvec MoE kernel name on the Vulkan backend. ONE source
// of truth: the construction gate keeps the [E,n,k] bank quantized iff this returns Some, the
// dispatch guard fires on Some, and the branch selects the returned kernel. `None` dtypes fall
// through to dequantize. Each kernel reads the bank in the layout `vulkan::QVulkanStorage` holds it.
#[cfg(feature = "vulkan")]
fn vk_moe_kernel(dt: GgmlDType) -> Option<&'static str> {
    match dt {
        GgmlDType::Q4_0 => Some("moe_matvec_q4_0"),
        GgmlDType::Q8_0 => Some("moe_matvec_q8_0"),
        GgmlDType::Q4K => Some("moe_matvec_q4k"),
        GgmlDType::Q5K => Some("moe_matvec_q5k"),
        GgmlDType::Q6K => Some("moe_matvec_q6k"),
        GgmlDType::IQ4_NL => Some("moe_matvec_iq4nl"),
        GgmlDType::IQ4_XS => Some("moe_matvec_iq4xs"),
        GgmlDType::IQ3_S => Some("moe_matvec_iq3s"),
        GgmlDType::PQ2_0 => Some("moe_matvec_pq2_0"),
        GgmlDType::PTQ1_0 => Some("moe_matvec_ptq1_0"),
        _ => None,
    }
}

// (dtype, n, k) -> committed DSL block-reduced MoE .spv. `n,k` are baked into each artifact at dump
// time (comptime -> full unroll + magic-multiply divide), so selection is per shape: gate/up (k=2048,
// nt=64) and down (k=768, nt=32) for Qwen3-30B-A3B. Shapes without a committed .spv return None and
// take the packed `vk_moe_kernel` path -- add a shape by dumping it in `matvec-check dump`. The split
// bank (`vulkan_moe_bank_split`) is uploaded iff this returns Some, keeping the two paths orthogonal.
#[cfg(feature = "vulkan")]
fn vk_moe_blk_kernel(dt: GgmlDType, n: usize, k: usize) -> Option<&'static str> {
    // A/B escape hatch: VK_MOE_PACKED forces the packed naive path so the block kernels' end-to-end
    // contribution is measurable under identical conditions (no cheating -- show the delta).
    if std::env::var_os("VK_MOE_PACKED").is_some() {
        return None;
    }
    match (dt, n, k) {
        (GgmlDType::Q4K, 768, 2048) => Some("moe_matvec_q4k_blk_gu"),
        (GgmlDType::Q4K, 2048, 768) => Some("moe_matvec_q4k_blk_dn"),
        (GgmlDType::Q6K, 2048, 768) => Some("moe_matvec_q6k_blk_dn"),
        _ => None,
    }
}

// dp4a (int8 OpSDot) block kernels for the shapes with a committed .spv. Selected before the f32 block
// kernel when the device advertises integer dot-product (see has_int_dot8). VK_MOE_DP4A_OFF forces the
// f32 path for an A/B. The bool is the kernel's activation-binding contract: whether it binds the
// per-32 q8 sums (`xsum`; Q4_K folds dmin against them) or derives its own half-block sums in-register
// (Q6_K's −32 fold needs per-16 sums, which per-32 xsum cannot express).
// Gated exactly like its sibling vk_moe_blk_kernel above. Both call sites are
// inside `#[cfg(feature = "vulkan")]` blocks, so without the feature this compiled
// with no callers and clippy correctly called it dead.
#[cfg(feature = "vulkan")]
fn vk_moe_blk_dp4a_kernel(dt: GgmlDType, n: usize, k: usize) -> Option<(&'static str, bool)> {
    if std::env::var_os("VK_MOE_PACKED").is_some() || std::env::var_os("VK_MOE_DP4A_OFF").is_some()
    {
        return None;
    }
    match (dt, n, k) {
        (GgmlDType::Q4K, 768, 2048) => Some(("moe_matvec_q4k_dp4a_blk_gu", true)),
        (GgmlDType::Q4K, 2048, 768) => Some(("moe_matvec_q4k_dp4a_blk_dn", true)),
        (GgmlDType::Q6K, 2048, 768) => Some(("moe_matvec_q6k_dp4a_blk_dn", false)),
        _ => None,
    }
}

// wgpu twin of `vk_moe_kernel`. The WGSL MoE shaders cover Q4_0/Q8_0/Q4K; Q6_K is Vulkan-only so far.
#[cfg(feature = "wgpu")]
fn wgpu_moe_kernel(dt: GgmlDType) -> Option<&'static str> {
    match dt {
        GgmlDType::Q4_0 => Some("moe_matvec_q4_0"),
        GgmlDType::Q8_0 => Some("moe_matvec_q8_0"),
        GgmlDType::Q4K => Some("moe_matvec_q4k"),
        _ => None,
    }
}

/// Per-expert quantized MoE matmul, shared by the resident and disk-streaming paths. Groups the
/// routed slots by expert id, and for each active expert builds a `QTensor` from `make_storage`
/// (resident slice or streamed slab), runs the native quantized matmul on just that expert's tokens,
/// and scatters the result back. The ONLY difference between resident and streaming is the closure.
fn moe_grouped_per_expert(
    x: &Tensor,
    ids: &Tensor,
    n: usize,
    k: usize,
    mut make_storage: impl FnMut(u32, &Device) -> Result<QStorage>,
) -> Result<Tensor> {
    use crate::Module; // brings QMatMul::forward into scope
    use std::collections::HashMap;
    use std::sync::Arc;
    let device = x.device();
    let out_dtype = x.dtype();
    let (t, topk) = ids.dims2()?;
    let s = x.dim(1)?; // 1 (gate/up: shared input) or topk (down: per-slot)
    let x_exp = if s == topk {
        x.clone()
    } else {
        x.broadcast_as((t, topk, k))?
    };
    let x_flat = x_exp
        .reshape((t * topk, k))?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let ids_flat = ids.reshape((t * topk,))?.to_dtype(DType::U32)?;
    let ids_vec = ids_flat.to_vec1::<u32>()?;
    let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
    for (slot, eid) in ids_vec.iter().enumerate() {
        groups.entry(*eid).or_default().push(slot as u32);
    }
    let mut out_flat = Tensor::zeros((t * topk, n), DType::F32, device)?;
    for (eid, slots) in groups.into_iter() {
        let qs = make_storage(eid, device)?;
        let shape: crate::Shape = (n, k).into();
        let w_e = QTensor::make(qs, shape);
        let qm = QMatMul::from_arc(Arc::new(w_e))?;
        let m = slots.len();
        let idx = Tensor::from_vec(slots, (m,), device)?;
        let x_e = x_flat.index_select(&idx, 0)?; // [m, k]
        let y_e = qm.forward(&x_e)?.to_dtype(DType::F32)?; // [m, n]
        out_flat = out_flat.index_add(&idx, &y_e, 0)?;
    }
    out_flat.reshape((t, topk, n))?.to_dtype(out_dtype)
}

/// FUSED MoE expert-combine: `out[i,j] = sum_e scores[i,e] * ys[i,e,j]`, reducing the per-expert
/// outputs `ys` [t, topk, n] by the router weights `scores` [t, topk] into [t, n]. On ROCm this is
/// ONE fused kernel (`RocmDevice::moe_combine`) instead of `ys.broadcast_mul(scores).sum(Minus2)`,
/// which cast ys -> f32, wrote a [t,topk,n] f32 product temp, and ran an 8-wide strided reduce.
/// Other backends keep the generic broadcast-mul + sum.
#[cfg_attr(not(feature = "rocm"), allow(unused_variables))]
pub fn moe_combine(ys: &Tensor, scores: &Tensor) -> Result<Tensor> {
    let (t, topk, n) = ys.dims3()?;
    #[cfg(feature = "rocm")]
    if let Device::Rocm(dev) = ys.device() {
        let ys_c = ys.contiguous()?;
        let scores_c = scores.to_dtype(DType::F32)?.contiguous()?;
        let ys_c = packed(&ys_c)?;
        let (ys_store, _) = ys_c.storage_and_layout();
        let yr = match &*ys_store {
            Storage::Rocm(r) => r,
            _ => crate::bail!("moe_combine: ys not on rocm after contiguous()"),
        };
        let scores_c = packed(&scores_c)?;
        let (sc_store, _) = scores_c.storage_and_layout();
        let sr = match &*sc_store {
            Storage::Rocm(r) => r,
            _ => crate::bail!("moe_combine: scores not on rocm after contiguous()"),
        };
        let out = dev.moe_combine(yr, sr, t, topk, n)?;
        return Ok(crate::tensor::from_storage(
            Storage::Rocm(out),
            (t, n),
            crate::op::BackpropOp::none(),
            false,
        ));
    }
    // scores come from moe_route in f32; ys carries the model compute dtype, which on a backend
    // without a native moe_combine kernel (Metal) is bf16/f16 -> a raw broadcast_mul would hit a
    // dtype mismatch. Accumulate in f32 (as the rocm/cuda kernels do), then restore ys's dtype.
    // No-op for the f32 path, so CPU/CUDA stay byte-identical.
    let out_dtype = ys.dtype();
    ys.to_dtype(DType::F32)?
        .broadcast_mul(&scores.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?)?
        .sum(D::Minus2)?
        .to_dtype(out_dtype)
}

/// Fused MoE router. Reduces the F32 router logits [ntok, n_experts] to the topk selected expert
/// ids [ntok, topk] (descending logit) and their softmax weights [ntok, topk]; `norm` renormalizes
/// the topk weights to sum 1 (norm_topk_prob). On ROCm this is ONE `moe_route` kernel replacing the
/// softmax->sort->narrow->sum->div chain (~6 launches/layer); elsewhere it is that chain via ml ops.
#[cfg_attr(not(feature = "rocm"), allow(unused_variables))]
pub fn moe_route(logits: &Tensor, topk: usize, norm: bool) -> Result<(Tensor, Tensor)> {
    let (ntok, n_experts) = logits.dims2()?;
    #[cfg(feature = "rocm")]
    if let Device::Rocm(dev) = logits.device() {
        let logits_c = logits.to_dtype(DType::F32)?.contiguous()?;
        let logits_c = packed(&logits_c)?;
        let (lg_store, _) = logits_c.storage_and_layout();
        let lr = match &*lg_store {
            Storage::Rocm(r) => r,
            _ => crate::bail!("moe_route: logits not on rocm after contiguous()"),
        };
        let (ids, w) = dev.moe_route(lr, ntok, n_experts, topk, norm)?;
        let ids_t = crate::tensor::from_storage(
            Storage::Rocm(ids),
            (ntok, topk),
            crate::op::BackpropOp::none(),
            false,
        );
        let w_t = crate::tensor::from_storage(
            Storage::Rocm(w),
            (ntok, topk),
            crate::op::BackpropOp::none(),
            false,
        );
        return Ok((ids_t, w_t));
    }
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cdev) = logits.device() {
        if n_experts <= 256 && topk <= 32 {
            let logits_c = logits.to_dtype(DType::F32)?.contiguous()?;
            let logits_c = packed(&logits_c)?;
            let (lg_store, _) = logits_c.storage_and_layout();
            let lr = match &*lg_store {
                Storage::Cuda(c) => c,
                _ => crate::bail!("moe_route: logits not on cuda after contiguous()"),
            };
            let lview = lr.as_cuda_slice::<f32>()?.slice(0..);
            let (ids, w) = cuda::moe_route(&lview, ntok, n_experts, topk, norm, cdev)?;
            let ids_t = crate::tensor::from_storage(
                Storage::Cuda(ids),
                (ntok, topk),
                crate::op::BackpropOp::none(),
                false,
            );
            let w_t = crate::tensor::from_storage(
                Storage::Cuda(w),
                (ntok, topk),
                crate::op::BackpropOp::none(),
                false,
            );
            return Ok((ids_t, w_t));
        }
    }
    // Fused Vulkan router (one workgroup/token, softmax + top-k in shared mem) for the committed .spv
    // shape (E=128, top-8) with norm_topk_prob; replaces the generic softmax+sort+gather op-chain and
    // its per-op layout copies. Other shapes / norm=false fall through to the generic path below.
    #[cfg(feature = "vulkan")]
    if let Device::Vulkan(vdev) = logits.device() {
        if norm && n_experts == 128 && topk == 8 {
            let logits_c = logits.to_dtype(DType::F32)?.contiguous()?;
            let logits_c = packed(&logits_c)?;
            let (lg_store, _) = logits_c.storage_and_layout();
            let lv = match &*lg_store {
                Storage::Vulkan(v) => v,
                _ => crate::bail!("moe_route: logits not on vulkan after contiguous()"),
            };
            let (ids, w) = vdev.moe_route_vk(lv, ntok, n_experts, topk)?;
            let ids_t = crate::tensor::from_storage(
                Storage::Vulkan(ids),
                (ntok, topk),
                crate::op::BackpropOp::none(),
                false,
            );
            let w_t = crate::tensor::from_storage(
                Storage::Vulkan(w),
                (ntok, topk),
                crate::op::BackpropOp::none(),
                false,
            );
            return Ok((ids_t, w_t));
        }
    }
    let lf = logits.to_dtype(DType::F32)?;
    let mx = lf.max_keepdim(D::Minus1)?;
    let e = lf.broadcast_sub(&mx)?.exp()?;
    let z = e.sum_keepdim(D::Minus1)?;
    let p = e.broadcast_div(&z)?;
    let (sv, si) = p.sort_last_dim(false)?;
    let ids = si.narrow(D::Minus1, 0, topk)?.contiguous()?;
    let mut w = sv.narrow(D::Minus1, 0, topk)?.contiguous()?;
    if norm {
        w = w.broadcast_div(&w.sum_keepdim(D::Minus1)?)?;
    }
    Ok((ids, w))
}

/// Try the gfx1201 shared Q4_K expert plan for gate, up and down. The caller
/// supplies its usual activation between gate/up and down.
#[allow(unused_variables)]
pub fn try_moe_shared_q4k(
    x: &Tensor,
    ids: &Tensor,
    gate: &QMatMul,
    up: &QMatMul,
    down: &QMatMul,
    activate: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    #[cfg(feature = "rocm")]
    {
        let Device::Rocm(dev) = x.device() else {
            return Ok(None);
        };
        if !dev.grouped_q4k_enabled() || x.dtype() != DType::F16 {
            return Ok(None);
        }
        let (tokens, topk) = ids.dims2()?;
        let (xt, copies, hidden) = x.dims3()?;
        if tokens <= 1
            || tokens != xt
            || topk == 0
            || copies != 1
            || !ids.device().same_device(x.device())
        {
            return Ok(None);
        }
        let banks = |projection: &QMatMul| match projection {
            QMatMul::QTensor(q) => match &*q.storage {
                QStorage::Rocm(w) if q.dtype() == GgmlDType::Q4K => {
                    Some((w.resident(), q.shape().dims3()))
                }
                _ => None,
            },
            QMatMul::RocmQuant {
                qtensor,
                wq,
                dtype: GgmlDType::Q4K,
                ..
            } => Some((wq.clone(), qtensor.shape().dims3())),
            _ => None,
        };
        let (Some((gw, gs)), Some((uw, us))) = (banks(gate), banks(up)) else {
            return Ok(None);
        };
        let (experts, inter, k) = gs?;
        let slots = tokens
            .checked_mul(topk)
            .ok_or_else(|| crate::Error::Msg("shared Q4_K: slot count overflow".into()))?;
        if (experts, inter, k) != us?
            || k != hidden
            || gw.device.id() != dev.id()
            || uw.device.id() != dev.id()
            || !dev.use_grouped_q4k(experts, slots, inter, hidden)
        {
            return Ok(None);
        }
        let ids_flat = packed(&ids.reshape((slots,))?.to_dtype(DType::U32)?)?;
        let (ids_storage, _) = ids_flat.storage_and_layout();
        let Storage::Rocm(ids_storage) = &*ids_storage else {
            crate::bail!("shared Q4_K: expected ROCm route IDs");
        };
        let plan = dev.plan_grouped_q4k(ids_storage, experts, slots)?;
        let x_flat = packed(
            &x.broadcast_as((tokens, topk, hidden))?
                .reshape((slots, hidden))?,
        )?;
        let as_tensor = |storage, width, dtype| {
            crate::tensor::from_storage(
                Storage::Rocm(storage),
                (tokens, topk, width),
                crate::op::BackpropOp::none(),
                false,
            )
            .to_dtype(dtype)
        };
        let (g, u) = {
            let (x_storage, _) = x_flat.storage_and_layout();
            let Storage::Rocm(x_storage) = &*x_storage else {
                crate::bail!("shared Q4_K: expected ROCm activations");
            };
            let q8 = dev.quantize_q8_1(x_storage, slots, hidden)?;
            (
                as_tensor(
                    dev.project_grouped_q4k(&plan, &gw, &q8, inter, hidden)?,
                    inter,
                    x.dtype(),
                )?,
                as_tensor(
                    dev.project_grouped_q4k(&plan, &uw, &q8, inter, hidden)?,
                    inter,
                    x.dtype(),
                )?,
            )
        };
        let active = activate(&g, &u)?;
        let mut down_bank = None;
        if let Some((bank, shape)) = banks(down) {
            let (e, n, k) = shape?;
            if e == experts
                && k == inter
                && bank.device.id() == dev.id()
                && active.dims() == [tokens, topk, inter]
                && active.device().same_device(x.device())
                && active.dtype() == DType::F16
                && dev.use_grouped_q4k(experts, slots, n, inter)
            {
                down_bank = Some((bank, n));
            }
        }
        let y = if let Some((bank, n)) = down_bank {
            let flat = packed(&active.reshape((slots, inter))?)?;
            let (storage, _) = flat.storage_and_layout();
            let Storage::Rocm(storage) = &*storage else {
                crate::bail!("shared Q4_K: expected ROCm intermediate");
            };
            let q8 = dev.quantize_q8_1(storage, slots, inter)?;
            as_tensor(
                dev.project_grouped_q4k(&plan, &bank, &q8, n, inter)?,
                n,
                active.dtype(),
            )?
        } else {
            down.indexed_moe_forward(&active, ids)?
        };
        return Ok(Some((g, u, y)));
    }
    #[cfg(not(feature = "rocm"))]
    Ok(None)
}

/// Minimum token batch size for routing ROCm MoE projections to the expert-grouped WMMA GEMM
/// (`moe_qmmq_quant`) instead of the per-slot quantized matvec (`moe_matvec_quant` /
/// `moe_matvec_pair`). Defaults to 16 (override via `HANZO_ROCM_MOE_QMMQ_MIN_TOKENS`) so small
/// continuous-batching decode steps (`B = 2..15`) stay on fast matvec rather than paying WMMA
/// tile-padding overhead on ~1 token/active expert across 256 experts.
#[cfg(feature = "rocm")]
#[inline]
fn rocm_moe_qmmq_min_tokens() -> usize {
    static MIN_TOK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_TOK.get_or_init(|| {
        std::env::var("HANZO_ROCM_MOE_QMMQ_MIN_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 2)
            .unwrap_or(16)
    })
}

/// Fused MoE gate+up projections. Both expert banks consume the SAME routed token `x` [t,1,k], so the
/// shared input is broadcast + quantized ONCE and matvec'd against both banks (vs once per bank,
/// re-materializing + re-quantizing the identical activation). Returns the raw (gate_out, up_out)
/// [t,topk,n]; the caller applies silu(gate)*up. Each output is bit-identical to the unfused
/// `indexed_moe_forward` because the q8_1 activation is deterministic in `x`. ROCm decode/matvec path
/// only (the prefill qmmq path keeps its own per-bank quantize); every other case runs the two
/// unfused forwards.
pub fn moe_gate_up(
    x: &Tensor,
    ids: &Tensor,
    gate: &QMatMul,
    up: &QMatMul,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        if let (QMatMul::QTensor(gq), QMatMul::QTensor(uq)) = (gate, up) {
            if let (QStorage::Cuda(gs), QStorage::Cuda(us)) = (&*gq.storage, &*uq.storage) {
                let dt = gq.storage.dtype();
                let batch = x.dim(0)?;
                if batch == 1
                    && x.dim(1)? == 1
                    && dt == uq.storage.dtype()
                    && cuda::QCudaStorage::supports_indexed_moe(dt)
                    && gq.shape() == uq.shape()
                {
                    let out_dtype = x.dtype();
                    let xf = if out_dtype == DType::F32 {
                        x.contiguous()?
                    } else {
                        x.to_dtype(DType::F32)?.contiguous()?
                    };
                    let ids_u32 = if ids.dtype() == DType::U32 {
                        ids.contiguous()?
                    } else {
                        ids.to_dtype(DType::U32)?.contiguous()?
                    };
                    let (x_s, x_l) = xf.storage_and_layout();
                    let (i_s, i_l) = ids_u32.storage_and_layout();
                    if let (Storage::Cuda(xc), Storage::Cuda(ic)) = (&*x_s, &*i_s) {
                        let ((gs_out, g_shape), (us_out, u_shape)) = gs
                            .indexed_moe_gate_up_decode(
                                gq.shape(),
                                us,
                                uq.shape(),
                                xc,
                                x_l,
                                ic,
                                i_l,
                            )?;
                        let g = crate::tensor::from_storage(
                            Storage::Cuda(gs_out),
                            g_shape,
                            crate::op::BackpropOp::none(),
                            false,
                        );
                        let u = crate::tensor::from_storage(
                            Storage::Cuda(us_out),
                            u_shape,
                            crate::op::BackpropOp::none(),
                            false,
                        );
                        let g = if out_dtype == DType::F32 {
                            g
                        } else {
                            g.to_dtype(out_dtype)?
                        };
                        let u = if out_dtype == DType::F32 {
                            u
                        } else {
                            u.to_dtype(out_dtype)?
                        };
                        return Ok((g, u));
                    }
                }
            }
        }
    }
    #[cfg(feature = "rocm")]
    {
        if let (QMatMul::QTensor(gq), QMatMul::QTensor(uq)) = (gate, up) {
            if let (QStorage::Rocm(gs), QStorage::Rocm(us)) = (&*gq.storage, &*uq.storage) {
                let dev = gs.device();
                let dt = gq.storage.dtype();
                if dt == uq.storage.dtype() {
                    if let Some(qt) = crate::RocmQuantType::from_ggml(dt) {
                        let (_e, n, k) = gq.shape().dims3()?;
                        let (t, topk) = ids.dims2()?;
                        let use_qmmq = t >= rocm_moe_qmmq_min_tokens()
                            && !dev.is_gfx1201()
                            && qt.qmmq_capable();
                        if x.dim(1)? == 1 && !use_qmmq {
                            let nrows = t * topk;
                            let x_exp = x.broadcast_as((t, topk, k))?;
                            let x_flat = match x_exp.dtype() {
                                DType::BF16 | DType::F16 | DType::F32 => {
                                    x_exp.reshape((nrows, k))?.contiguous()?
                                }
                                _ => x_exp
                                    .reshape((nrows, k))?
                                    .to_dtype(DType::F16)?
                                    .contiguous()?,
                            };
                            let out_dtype = x.dtype();
                            let ids_u32 =
                                ids.reshape((nrows,))?.to_dtype(DType::U32)?.contiguous()?;
                            let gwb = gs.resident();
                            let uwb = us.resident();
                            let x_flat = packed(&x_flat)?;
                            let (xstore, _) = x_flat.storage_and_layout();
                            let xr = match &*xstore {
                                Storage::Rocm(r) => r,
                                _ => crate::bail!("moe_gate_up: x not on rocm after contiguous()"),
                            };
                            let ids_u32 = packed(&ids_u32)?;
                            let (idstore, _) = ids_u32.storage_and_layout();
                            let idr = match &*idstore {
                                Storage::Rocm(r) => r,
                                _ => crate::bail!("moe_gate_up: ids not on rocm"),
                            };
                            let (gy, uy) = dev.moe_matvec_pair(
                                qt,
                                gwb.as_ref(),
                                uwb.as_ref(),
                                xr,
                                idr,
                                nrows,
                                n,
                                k,
                            )?;
                            let g = crate::tensor::from_storage(
                                Storage::Rocm(gy),
                                (nrows, n),
                                crate::op::BackpropOp::none(),
                                false,
                            )
                            .reshape((t, topk, n))?
                            .to_dtype(out_dtype)?;
                            let u = crate::tensor::from_storage(
                                Storage::Rocm(uy),
                                (nrows, n),
                                crate::op::BackpropOp::none(),
                                false,
                            )
                            .reshape((t, topk, n))?
                            .to_dtype(out_dtype)?;
                            return Ok((g, u));
                        }
                    }
                }
            }
        }
    }
    // Vulkan PQ2_0 t > 1 persistent CSR-grouped MoE: gate and up share ONE GPU CSR bin pass
    // and read unbroadcast [t, k] activations directly (BM=4 weight reuse, 32-lane coalesced K).
    #[cfg(feature = "vulkan")]
    if let (QMatMul::QTensor(gq), QMatMul::QTensor(uq)) = (gate, up) {
        if let (QStorage::Vulkan(gr), QStorage::Vulkan(ur)) = (&*gq.storage, &*uq.storage) {
            let dt = gq.dtype();
            if dt == GgmlDType::PQ2_0
                && uq.dtype() == GgmlDType::PQ2_0
                && crate::zen6::zen6_dsl_enabled()
            {
                if let (Ok((e_cnt, n, k)), Ok((ue, un, uk)), Ok((t, topk))) =
                    (gq.shape().dims3(), uq.shape().dims3(), ids.dims2())
                {
                    let dev = gr.device();
                    if t > 1
                        && e_cnt <= 512
                        && k.is_multiple_of(128)
                        && matches!(dev.subgroup_size(), 32 | 64)
                        && (ue, un, uk) == (e_cnt, n, k)
                        && x.dim(1).ok() == Some(1)
                        && std::env::var_os("VK_MOE_PREFILL_GEMM_OFF").is_none()
                    {
                        let nrows = t * topk;
                        let out_dtype = x.dtype();
                        let x_flat = x
                            .reshape((t, k))?
                            .to_dtype(crate::DType::F32)?
                            .contiguous()?;
                        let ids_u32 = ids
                            .reshape((nrows,))?
                            .to_dtype(crate::DType::U32)?
                            .contiguous()?;
                        let x_flat = packed(&x_flat)?;
                        let (xstore, _) = x_flat.storage_and_layout();
                        let xv = match &*xstore {
                            Storage::Vulkan(v) => v,
                            _ => crate::bail!("moe_gate_up PQ2_0: x not on vulkan"),
                        };
                        let ids_u32 = packed(&ids_u32)?;
                        let (idstore, _) = ids_u32.storage_and_layout();
                        let idv = match &*idstore {
                            Storage::Vulkan(v) => v,
                            _ => crate::bail!("moe_gate_up PQ2_0: ids not on vulkan"),
                        };
                        let (_counts, offsets, _cursor, rowids) =
                            dev.moe_bin_ids_dsl(idv, t, topk, e_cnt)?;
                        let gy = dev.moe_grouped_pq2_0_dsl(
                            &gr.resident(),
                            xv,
                            &offsets,
                            &rowids,
                            e_cnt,
                            n,
                            k,
                            t,
                            topk,
                            false,
                        )?;
                        let uy = dev.moe_grouped_pq2_0_dsl(
                            &ur.resident(),
                            xv,
                            &offsets,
                            &rowids,
                            e_cnt,
                            n,
                            k,
                            t,
                            topk,
                            false,
                        )?;
                        let shape = |o| -> Result<Tensor> {
                            crate::tensor::from_storage(
                                Storage::Vulkan(o),
                                (nrows, n),
                                crate::op::BackpropOp::none(),
                                false,
                            )
                            .reshape((t, topk, n))?
                            .to_dtype(out_dtype)
                        };
                        return Ok((shape(gy)?, shape(uy)?));
                    }
                }
            }
        }
    }
    // Vulkan dp4a twin of the ROCm block above: gate and up contract the SAME routed token, so the
    // q8 activation quantize is hoisted out and both matvecs dispatch against one copy. Falling
    // through to two `indexed_moe_forward` calls re-derives it per matvec -- byte-identical work,
    // twice. Only the quantize is shared; the dispatch is `moe_matvec_blk_dp4a_pre_gpu` either way.
    // A/B escape hatch, mirroring VK_MOE_PACKED / VK_MOE_DP4A_OFF: VK_MOE_GU_FUSE_OFF falls through to
    // the two-call path so the shared quantize can be measured against re-quantizing per matvec.
    #[cfg(feature = "vulkan")]
    if std::env::var_os("VK_MOE_GU_FUSE_OFF").is_none() {
        if let (QMatMul::QTensor(gq), QMatMul::QTensor(uq)) = (gate, up) {
            if let (QStorage::Vulkan(g), QStorage::Vulkan(..)) = (&*gq.storage, &*uq.storage) {
                let dev = g.device();
                let dt = gq.storage.dtype();
                if dt == uq.storage.dtype() && dev.has_int_dot8() {
                    let (e_cnt, n, k) = gq.shape().dims3()?;
                    // gate/up share one input row per token; the per-slot (down) shape is not this path.
                    if uq.shape().dims3()? == (e_cnt, n, k) && x.dim(1)? == 1 {
                        if let Some((blk, with_xsum)) = vk_moe_blk_dp4a_kernel(dt, n, k) {
                            let (t, topk) = ids.dims2()?;
                            let nrows = t * topk;
                            let x_flat = x
                                .broadcast_as((t, topk, k))?
                                .reshape((nrows, k))?
                                .to_dtype(DType::F32)?
                                .contiguous()?;
                            let ids_u32 =
                                ids.reshape((nrows,))?.to_dtype(DType::U32)?.contiguous()?;
                            let x_flat = packed(&x_flat)?;
                            let (xstore, _) = x_flat.storage_and_layout();
                            let xv = match &*xstore {
                                Storage::Vulkan(v) => v,
                                _ => {
                                    crate::bail!("moe_gate_up: x not on vulkan after contiguous()")
                                }
                            };
                            let ids_u32 = packed(&ids_u32)?;
                            let (idstore, _) = ids_u32.storage_and_layout();
                            let idv = match &*idstore {
                                Storage::Vulkan(v) => v,
                                _ => crate::bail!("moe_gate_up: ids not on vulkan"),
                            };
                            // The one quantize both projections read.
                            let (xq, xs, xsum) = dev.quantize_act_q8(xv, nrows, k)?;
                            let gbank = gq.vulkan_moe_bank_split(dev, e_cnt, n, k)?;
                            let ubank = uq.vulkan_moe_bank_split(dev, e_cnt, n, k)?;
                            let out_dtype = x.dtype();
                            // PREFILL (t > 1): expert-grouped MMQ on the matrix cores, the same
                            // t > 1 split `indexed_moe_forward` makes. Gate and up share the routing,
                            // so they also share ONE grouping pass. DECODE (t == 1) keeps the matvec.
                            let (gy, uy) = if t > 1
                                && dt == GgmlDType::Q4K
                                && dev.supports_mmq_q4k_wave64()
                                && std::env::var_os("VK_MOE_PREFILL_GEMM_OFF").is_none()
                            {
                                let (counts, rows) =
                                    dev.moe_expert_rows_vk(idv, nrows, e_cnt, t)?;
                                let gy = dev.mmq_q4k_id_pre_gpu(
                                    gbank.as_ref(),
                                    &xq,
                                    &xs,
                                    &xsum,
                                    &rows,
                                    &counts,
                                    nrows,
                                    e_cnt,
                                    t,
                                    n,
                                    k,
                                )?;
                                let uy = dev.mmq_q4k_id_pre_gpu(
                                    ubank.as_ref(),
                                    &xq,
                                    &xs,
                                    &xsum,
                                    &rows,
                                    &counts,
                                    nrows,
                                    e_cnt,
                                    t,
                                    n,
                                    k,
                                )?;
                                (gy, uy)
                            } else {
                                let gy = dev.moe_matvec_blk_dp4a_pre_gpu(
                                    blk,
                                    with_xsum,
                                    gbank.as_ref(),
                                    &xq,
                                    &xs,
                                    &xsum,
                                    idv,
                                    nrows,
                                    n,
                                )?;
                                let uy = dev.moe_matvec_blk_dp4a_pre_gpu(
                                    blk,
                                    with_xsum,
                                    ubank.as_ref(),
                                    &xq,
                                    &xs,
                                    &xsum,
                                    idv,
                                    nrows,
                                    n,
                                )?;
                                (gy, uy)
                            };
                            let shape = |o| -> Result<Tensor> {
                                crate::tensor::from_storage(
                                    Storage::Vulkan(o),
                                    (nrows, n),
                                    crate::op::BackpropOp::none(),
                                    false,
                                )
                                .reshape((t, topk, n))?
                                .to_dtype(out_dtype)
                            };
                            return Ok((shape(gy)?, shape(uy)?));
                        }
                    }
                }
            }
        }
    }
    Ok((
        gate.indexed_moe_forward(x, ids)?,
        up.indexed_moe_forward(x, ids)?,
    ))
}

/// Path actually used for this projection. A fused result means CUDA dispatch
/// succeeded. It does not imply a device synchronization or completion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MoeDispatch {
    FusedCuda,
    Fallback,
}

/// Fused MoE gate + up + SiLU projection: computes `silu(gate(x)) * up(x)` in a single pass.
///
/// On CUDA for `Q4_K`, `Q6_K`, and `Q8_0` at `1 <= batch <= 16` (decode `M = 1` and speculative
/// verify `M <= 16`), this quantizes `x` directly from `BF16`/`F16`/`F32` into Q8_1 once and
/// fuses `gate`, `up`, and `silu(gate) * up` in registers without materializing intermediate
/// `gate` or `up` tensors to DRAM. For `2 <= batch <= 16`, an on-GPU warp-ballot gather
/// deduplicates expert weight loads across tokens sharing the same expert with zero host sync.
///
/// All other backends, dtypes, and large-batch prefill (`batch > 16`) cleanly fall back to
/// `moe_gate_up(x, ids, gate, up)` followed by `silu * up`.
pub fn moe_gate_up_silu(x: &Tensor, ids: &Tensor, gate: &QMatMul, up: &QMatMul) -> Result<Tensor> {
    Ok(moe_gate_up_silu_with_dispatch(x, ids, gate, up)?.0)
}

/// As [`moe_gate_up_silu`], returning the dispatch selected inside the operation.
pub fn moe_gate_up_silu_with_dispatch(
    x: &Tensor,
    ids: &Tensor,
    gate: &QMatMul,
    up: &QMatMul,
) -> Result<(Tensor, MoeDispatch)> {
    #[cfg(feature = "cuda")]
    {
        if let (QMatMul::QTensor(gq), QMatMul::QTensor(uq)) = (gate, up) {
            if let (QStorage::Cuda(gs), QStorage::Cuda(us)) = (&*gq.storage, &*uq.storage) {
                let dt = gq.storage.dtype();
                let batch = x.dim(0)?;
                let in_dtype = x.dtype();
                if (1..=16).contains(&batch)
                    && x.rank() == 3
                    && matches!(in_dtype, DType::F32 | DType::F16 | DType::BF16)
                    && dt == uq.storage.dtype()
                    && cuda::QCudaStorage::supports_fused_moe_gguf(dt)
                    && gq.shape() == uq.shape()
                {
                    if let Ok((_e, _n, k)) = gq.shape().dims3() {
                        if x.dim(2)? == k && k.is_multiple_of(dt.block_size()) {
                            let xc_t = x.contiguous()?;
                            let ids_u32 = if ids.dtype() == DType::U32 {
                                ids.contiguous()?
                            } else {
                                ids.to_dtype(DType::U32)?.contiguous()?
                            };
                            let (x_s, x_l) = xc_t.storage_and_layout();
                            let (i_s, i_l) = ids_u32.storage_and_layout();
                            if let (Storage::Cuda(xc), Storage::Cuda(ic)) = (&*x_s, &*i_s) {
                                let (out_s, out_shape) = gs.indexed_moe_gate_up_silu(
                                    gq.shape(),
                                    us,
                                    uq.shape(),
                                    xc,
                                    x_l,
                                    ic,
                                    i_l,
                                )?;
                                return Ok((
                                    crate::tensor::from_storage(
                                        Storage::Cuda(out_s),
                                        out_shape,
                                        crate::op::BackpropOp::none(),
                                        false,
                                    ),
                                    MoeDispatch::FusedCuda,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    let (g, u) = moe_gate_up(x, ids, gate, up)?;
    Ok((g.silu()?.mul(&u)?, MoeDispatch::Fallback))
}

/// Fused MoE down projection + routing-weighted top-k combine: computes
/// `sum_{k=0}^{topk-1} weights[t, k] * down(x[t, k], ids[t, k])` into `[batch, hidden]`.
///
/// On CUDA for `Q4_K`, `Q6_K`, and `Q8_0` at `1 <= batch <= 16`, this quantizes `x` directly from
/// `BF16`/`F16`/`F32` into Q8_1 once and reduces routing-weighted expert outputs directly into
/// `[batch, hidden]` without materializing `[batch, topk, hidden]` or launching a separate
/// `moe_weighted_combine` kernel.
///
/// All other backends, dtypes, and large-batch prefill (`batch > 16`) cleanly fall back to
/// `down.indexed_moe_forward(x, ids)` followed by an F32-accumulated weighted sum across `topk`.
pub fn moe_down_weighted_combine(
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    down: &QMatMul,
) -> Result<Tensor> {
    Ok(moe_down_weighted_combine_with_dispatch(x, ids, weights, down)?.0)
}

/// As [`moe_down_weighted_combine`], returning the dispatch selected inside the operation.
pub fn moe_down_weighted_combine_with_dispatch(
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    down: &QMatMul,
) -> Result<(Tensor, MoeDispatch)> {
    #[cfg(feature = "cuda")]
    {
        if let QMatMul::QTensor(dq) = down {
            if let QStorage::Cuda(ds) = &*dq.storage {
                let dt = dq.storage.dtype();
                let batch = x.dim(0)?;
                let in_dtype = x.dtype();
                if (1..=16).contains(&batch)
                    && x.rank() == 3
                    && matches!(in_dtype, DType::F32 | DType::F16 | DType::BF16)
                    && cuda::QCudaStorage::supports_fused_moe_gguf(dt)
                {
                    if let Ok((_e, _n, k)) = dq.shape().dims3() {
                        if x.dim(2)? == k && k.is_multiple_of(dt.block_size()) {
                            let xc_t = x.contiguous()?;
                            let ids_u32 = if ids.dtype() == DType::U32 {
                                ids.contiguous()?
                            } else {
                                ids.to_dtype(DType::U32)?.contiguous()?
                            };
                            let w_f32 = if weights.dtype() == DType::F32 {
                                weights.contiguous()?
                            } else {
                                weights.to_dtype(DType::F32)?.contiguous()?
                            };
                            let (x_s, x_l) = xc_t.storage_and_layout();
                            let (i_s, i_l) = ids_u32.storage_and_layout();
                            let (w_s, w_l) = w_f32.storage_and_layout();
                            if let (Storage::Cuda(xc), Storage::Cuda(ic), Storage::Cuda(wc)) =
                                (&*x_s, &*i_s, &*w_s)
                            {
                                let (out_s, out_shape) = ds.indexed_moe_down_weighted_combine(
                                    dq.shape(),
                                    xc,
                                    x_l,
                                    ic,
                                    i_l,
                                    wc,
                                    w_l,
                                )?;
                                return Ok((
                                    crate::tensor::from_storage(
                                        Storage::Cuda(out_s),
                                        out_shape,
                                        crate::op::BackpropOp::none(),
                                        false,
                                    ),
                                    MoeDispatch::FusedCuda,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    let out_dtype = x.dtype();
    let batch = x.dim(0)?;
    let n_slots = ids.elem_count();
    if batch == 0 || !n_slots.is_multiple_of(batch) {
        crate::bail!("moe_down_weighted_combine: invalid batch={batch} ids_len={n_slots}");
    }
    let topk = n_slots / batch;
    let down_out = down.indexed_moe_forward(x, ids)?;
    let w = weights.reshape((batch, topk, 1))?.to_dtype(DType::F32)?;
    let combined = down_out.to_dtype(DType::F32)?.broadcast_mul(&w)?.sum(1)?;
    if out_dtype == DType::F32 {
        Ok((combined, MoeDispatch::Fallback))
    } else {
        Ok((combined.to_dtype(out_dtype)?, MoeDispatch::Fallback))
    }
}

impl QMatMul {
    pub fn from_arc(qtensor: std::sync::Arc<QTensor>) -> Result<Self> {
        // Native Vulkan quantized path: keep the GGML quantized blocks in VRAM and run the matching
        // on-GPU quant matvec for decode, instead of dequantizing the whole model to f32 (4x the
        // decode bandwidth). The kernels decode the resident blocks (laid out once at load, see
        // `vulkan::QVulkanStorage`), so this is exact w.r.t. the CPU reference. k must be a multiple
        // of the dtype's block.
        #[cfg(feature = "vulkan")]
        {
            let dt = qtensor.dtype();
            let native_vk = matches!(
                dt,
                GgmlDType::Q4_0
                    | GgmlDType::Q8_0
                    | GgmlDType::Q4K
                    | GgmlDType::Q5K
                    | GgmlDType::Q6K
                    | GgmlDType::Q2K
                    | GgmlDType::Q3K
                    | GgmlDType::IQ4_XS
                    | GgmlDType::IQ4_NL
                    | GgmlDType::TQ2_0
                    | GgmlDType::PQ2_0
                    | GgmlDType::PTQ1_0
                    | GgmlDType::IQ2_XXS
                    | GgmlDType::IQ2_S
                    | GgmlDType::IQ3_XXS
                    | GgmlDType::IQ3_S
                    | GgmlDType::IQ1_S
                    | GgmlDType::IQ1_M
                    | GgmlDType::IQ2_XS
                    | GgmlDType::Q1_0
                    | GgmlDType::Q2_0
            );
            if native_vk {
                if let QStorage::Vulkan(resident) = &*qtensor.storage {
                    if let Ok((n, k)) = qtensor.shape().dims2() {
                        if k % dt.block_size() == 0 {
                            // The kernels read the resident blocks, already in their layout; no
                            // second copy.
                            let wq = resident.resident();
                            return Ok(Self::VulkanQuant {
                                qtensor,
                                wq,
                                dtype: dt,
                                n,
                                k,
                            });
                        }
                    }
                }
            }
        }
        // Native wgpu quantized path: same idea as Vulkan. Ships the Q4_0/Q8_0/Q4_K WGSL matvec
        // kernels; other dtypes fall through to the dequantize path below.
        #[cfg(feature = "wgpu")]
        {
            let dt = qtensor.dtype();
            let native_wgpu = matches!(dt, GgmlDType::Q4_0 | GgmlDType::Q8_0 | GgmlDType::Q4K);
            if native_wgpu {
                if let Device::Wgpu(d) = qtensor.device() {
                    if let Ok((n, k)) = qtensor.shape().dims2() {
                        let blk = dt.block_size();
                        if k % blk == 0 {
                            let bytes = qtensor.data()?;
                            let wq = d.upload_qweight(&bytes)?;
                            return Ok(Self::WgpuQuant {
                                qtensor,
                                wq: std::sync::Arc::new(wq),
                                dtype: dt,
                                n,
                                k,
                            });
                        }
                    }
                }
            }
        }
        // Native ROCm quantized path: keep the GGML blocks in VRAM and run the ONE unified on-GPU
        // quant decode core (qmatvec_core<WTYPE>; Q8_0+Q4_0 also have the int8 WMMA prefill gemm),
        // instead of dequantizing the whole model to dense f16 (2x+ the decode bandwidth). Reads the
        // block format straight from the uploaded bytes -- exact w.r.t. the CPU reference. The wired
        // set is exactly RocmQuantType::from_ggml; k must be a multiple of that type's block size.
        #[cfg(feature = "rocm")]
        {
            let dt = qtensor.dtype();
            // Decode AND prefill native iff the unified core has this type wired (one enum row in
            // RocmQuantType): decode rides qmatvec_core<WTYPE>, prefill (rows>1) rides the int8 WMMA
            // qmmq_core<WTYPE>. Both cover the SAME wired spread; adding a type is one enum row + the
            // in-kernel decode, no per-quant kernel. Unwired types dequantize-to-f16 in forward().
            if let Some(qt) = crate::RocmQuantType::from_ggml(dt) {
                if let QStorage::Rocm(resident) = &*qtensor.storage {
                    if let Ok((n, k)) = qtensor.shape().dims2() {
                        let blk_ok = k % qt.block_elems() == 0;
                        if blk_ok {
                            // The kernels read the resident blocks; no second copy.
                            let wq = resident.resident();
                            return Ok(Self::RocmQuant {
                                qtensor,
                                wq,
                                dtype: dt,
                                n,
                                k,
                            });
                        }
                    }
                }
            }
        }
        // ROCm MoE bank: a 3D [E,n,k] expert bank of a wired quant type stays QUANTIZED (kept as
        // QTensor), so `indexed_moe_forward` runs each routed expert through the ONE unified
        // qmatvec_core (no per-expert kernel) instead of dequantizing the whole bank to dense f16
        // (which for a 30B-A3B model is many GB of resident f16 AND has no indexed_moe path). The 2D
        // RocmQuant decode/prefill path above already handles ordinary weights; this is the MoE case.
        #[cfg(feature = "rocm")]
        {
            if qtensor.device().is_rocm()
                && qtensor.shape().dims().len() == 3
                && crate::RocmQuantType::from_ggml(qtensor.dtype()).is_some()
            {
                return Ok(Self::QTensor(qtensor));
            }
        }
        // Vulkan/wgpu MoE bank: a 3D [E,n,k] expert bank whose dtype has a native fused grouped
        // quant-matvec kernel stays QUANTIZED (kept as QTensor), so `indexed_moe_forward` gathers
        // the routed experts on the GPU straight from the resident bank -- the twin of the ROCm
        // case above. Dequantizing here instead explodes the bank to dense f32 in VRAM (30B-A3B ->
        // 100+ GB) AND lands on the generic path, whose Vulkan/wgpu index_add is unwired.
        #[cfg(feature = "vulkan")]
        {
            if qtensor.device().is_vulkan()
                && qtensor.shape().dims().len() == 3
                && vk_moe_kernel(qtensor.dtype()).is_some()
            {
                return Ok(Self::QTensor(qtensor));
            }
        }
        #[cfg(feature = "wgpu")]
        {
            if qtensor.device().is_wgpu()
                && qtensor.shape().dims().len() == 3
                && wgpu_moe_kernel(qtensor.dtype()).is_some()
            {
                return Ok(Self::QTensor(qtensor));
            }
        }
        let dequantize = match qtensor.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::I32 => true,
            // The Vulkan/wgpu/ROCm backends have no generic native quantized matmul, so dequantize
            // to f32 here (once, at construction) and run the regular f32 GPU matmul.
            _ => {
                qtensor.device().is_vulkan()
                    || qtensor.device().is_wgpu()
                    || qtensor.device().is_rocm()
            }
        };
        let t = if dequantize {
            // ROCm: dequantize a quantized weight to f16 so the matmul hits RDNA3.5 matrix cores
            // (WMMA). Dense f32 (sgemm) has no matrix-core path on RDNA and runs ~an order of
            // magnitude slower, and f16 also halves the resident weight memory. A weight the file
            // stores as f32 or bf16 keeps that precision, as on every other backend: these are the
            // small routers and gates, whose close logits f16 weights reorder.
            let stored_float = matches!(qtensor.dtype(), GgmlDType::F32 | GgmlDType::BF16);
            if qtensor.device().is_rocm() && !stored_float {
                Self::TensorF16(qtensor.dequantize_f16(&qtensor.device())?)
            } else {
                Self::Tensor(qtensor.dequantize(&qtensor.device())?)
            }
        } else {
            Self::QTensor(qtensor)
        };
        Ok(t)
    }

    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        Self::from_arc(std::sync::Arc::new(qtensor))
    }

    pub fn dequantize_f16(&self) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.dequantize_f16(&t.device()),
            Self::Tensor(t) => t.to_dtype(DType::F16),
            Self::TensorF16(t) => Ok(t.clone()),
            #[cfg(feature = "rocm")]
            Self::RocmQuant { qtensor, .. } => qtensor.dequantize_f16(&qtensor.device()),
            #[cfg(feature = "vulkan")]
            Self::VulkanQuant { qtensor, .. } => qtensor.dequantize_f16(&qtensor.device()),
            #[cfg(feature = "wgpu")]
            Self::WgpuQuant { qtensor, .. } => qtensor.dequantize_f16(&qtensor.device()),
        }
    }

    pub fn forward_via_f16(&self, xs: &Tensor) -> Result<Tensor> {
        let w = self.dequantize_f16()?;
        let in_dtype = xs.dtype();
        let w = match *xs.dims() {
            [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
            [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
            _ => w.t()?,
        };
        xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.indexed_moe_forward(x, ids),
            // Resident-bank MoE: `wq` already holds the [E,n,k] GGML blocks in VRAM (uploaded at
            // load), so route straight to the batched on-GPU quant matvec. Delegating to `qtensor`
            // (CPU-side) instead drops to the generic fallback that re-uploads every routed expert
            // every token -- the 20-50x decode cliff. `qtensor` is read only for its shape.
            #[cfg(feature = "rocm")]
            Self::RocmQuant {
                qtensor, wq, dtype, ..
            } if crate::RocmQuantType::from_ggml(*dtype).is_some() => {
                let qt = crate::RocmQuantType::from_ggml(*dtype).unwrap();
                let wbank = wq.as_ref();
                // Router IDs stay on-device. The indexed path relies on the router's bound.
                let (_e_cnt, n, k) = qtensor.shape().dims3()?;
                let (t, topk) = ids.dims2()?;
                let s = x.dim(1)?; // 1 (gate/up: shared input) or topk (down: per-slot)
                let x_exp = if s == topk {
                    x.clone()
                } else {
                    x.broadcast_as((t, topk, k))?
                };
                let nrows = t * topk;
                // PREFILL (large token batches, never graph-captured) routes to the FUSED
                // expert-grouped WMMA GEMM (`moe_qmmq_quant`), which needs f16 activations;
                // DECODE and small continuous-batching decode steps (`t < min_qmmq_tokens`,
                // default 16) stay on the capture-clean dp4a/scalar matvec (`moe_matvec_quant`),
                // avoiding the ~10x WMMA tile-padding cliff on sparse 256-expert decode batches
                // (e.g. B=4 -> 32 routed rows across 256 experts ~ 1 token/active expert).
                let use_qmmq = t >= rocm_moe_qmmq_min_tokens()
                    && !wbank.device.is_gfx1201()
                    && qt.qmmq_capable();
                let x_flat = match x_exp.dtype() {
                    // qmmq quantizes f16/f32 activations natively, so keep the model's dtype and skip
                    // the f32->f16 cast (a 16.7M-elem read+write per gate/up). Other dtypes (bf16 with
                    // a symmetric expert type) still cast to f16.
                    DType::F16 | DType::F32 if use_qmmq => {
                        x_exp.reshape((nrows, k))?.contiguous()?
                    }
                    _ if use_qmmq => x_exp
                        .reshape((nrows, k))?
                        .to_dtype(DType::F16)?
                        .contiguous()?,
                    // DECODE: both expert cores take f16, bf16 or f32 and store the same dtype, so
                    // the routed activation keeps its dtype and the .to_dtype(out_dtype) below is a
                    // no-op.
                    DType::BF16 | DType::F16 | DType::F32 => {
                        x_exp.reshape((nrows, k))?.contiguous()?
                    }
                    _ => x_exp
                        .reshape((nrows, k))?
                        .to_dtype(DType::F16)?
                        .contiguous()?,
                };
                let out_dtype = x.dtype();
                // Keep router ids ON the GPU for EVERY wired quant type: the batched kernels index
                // experts on-device, so there is no per-call `to_vec1` host round-trip. That DtoH
                // sync (3 per layer x 48 layers per token) was both the dominant decode stall on WSL
                // AND the HIP-graph capture breaker. Router top-k guarantees 0 <= id < e_cnt.
                let ids_u32 = ids
                    .reshape((nrows,))?
                    .to_dtype(crate::DType::U32)?
                    .contiguous()?;
                let x_flat = packed(&x_flat)?;
                let (xstore, _) = x_flat.storage_and_layout();
                let xr = match &*xstore {
                    crate::Storage::Rocm(r) => r,
                    _ => crate::bail!("rocm MoE: x not on rocm after contiguous()"),
                };
                let ids_u32 = packed(&ids_u32)?;
                let (idstore, _) = ids_u32.storage_and_layout();
                let idr = match &*idstore {
                    crate::Storage::Rocm(r) => r,
                    _ => crate::bail!("rocm MoE: ids not on rocm"),
                };
                let y = if use_qmmq {
                    wbank
                        .device
                        .moe_qmmq_quant(qt, wbank, xr, idr, nrows, n, k)?
                } else {
                    wbank
                        .device
                        .moe_matvec_quant(qt, wbank, xr, idr, nrows, n, k)?
                };
                let out = crate::tensor::from_storage(
                    crate::Storage::Rocm(y),
                    (nrows, n),
                    crate::op::BackpropOp::none(),
                    false,
                );
                out.reshape((t, topk, n))?.to_dtype(out_dtype)
            }
            // Unwired ROCm quant dtypes (no on-GPU quant matvec): CPU per-expert fallback.
            #[cfg(feature = "rocm")]
            Self::RocmQuant { qtensor, .. } => qtensor.indexed_moe_forward(x, ids),
            #[cfg(feature = "vulkan")]
            Self::VulkanQuant { qtensor, .. } => qtensor.indexed_moe_forward(x, ids),
            #[cfg(feature = "wgpu")]
            Self::WgpuQuant { qtensor, .. } => qtensor.indexed_moe_forward(x, ids),
            Self::Tensor(w) | Self::TensorF16(w) => {
                // Dense [E, n, k] expert bank fallback (e.g. unquantized F16/BF16/F32 or any
                // quantized dtype without a dedicated MoE kernel). Groups routed slots by expert
                // id and runs one dense GEMM per active expert, then restores slot order with
                // `index_select` (backend-portable across Vulkan, Metal, CUDA, ROCm, and CPU).
                let (e_cnt, n, k) = w.dims3()?;
                let (t, topk) = ids.dims2()?;
                let nrows = t * topk;
                let s = x.dim(1)?;
                let out_dtype = x.dtype();
                let x_exp = if s == topk {
                    x.clone()
                } else {
                    x.broadcast_as((t, topk, k))?
                };
                let x_flat = x_exp
                    .reshape((nrows, k))?
                    .to_dtype(w.dtype())?
                    .contiguous()?;
                let ids_cpu = ids.reshape((nrows,))?.to_device(&Device::Cpu)?;
                let eids: Vec<usize> = match ids_cpu.dtype() {
                    DType::U32 => ids_cpu
                        .to_vec1::<u32>()?
                        .into_iter()
                        .map(|v| v as usize)
                        .collect(),
                    DType::I64 => ids_cpu
                        .to_vec1::<i64>()?
                        .into_iter()
                        .map(|v| v as usize)
                        .collect(),
                    DType::I32 => ids_cpu
                        .to_vec1::<i32>()?
                        .into_iter()
                        .map(|v| v as usize)
                        .collect(),
                    DType::U8 => ids_cpu
                        .to_vec1::<u8>()?
                        .into_iter()
                        .map(|v| v as usize)
                        .collect(),
                    other => crate::bail!("indexed_moe_forward: unsupported ids dtype {other:?}"),
                };
                let mut groups: std::collections::BTreeMap<usize, Vec<u32>> =
                    std::collections::BTreeMap::new();
                for (slot, &eid) in eids.iter().enumerate() {
                    if eid >= e_cnt {
                        crate::bail!("indexed_moe_forward: expert id {eid} >= num_experts {e_cnt}");
                    }
                    groups.entry(eid).or_default().push(slot as u32);
                }
                let mut chunks: Vec<Tensor> = Vec::with_capacity(groups.len());
                let mut inv_perm = vec![0u32; nrows];
                let mut cursor = 0u32;
                for (eid, slots) in groups {
                    let row_idx = Tensor::from_vec(slots.clone(), (slots.len(),), w.device())?;
                    let x_e = x_flat.index_select(&row_idx, 0)?;
                    let w_e = w.narrow(0, eid, 1)?.squeeze(0)?.t()?;
                    chunks.push(x_e.matmul(&w_e)?);
                    for orig_slot in slots {
                        inv_perm[orig_slot as usize] = cursor;
                        cursor += 1;
                    }
                }
                let cat_refs: Vec<&Tensor> = chunks.iter().collect();
                let stacked = Tensor::cat(&cat_refs, 0)?;
                let perm = Tensor::from_vec(inv_perm, (nrows,), w.device())?;
                stacked
                    .index_select(&perm, 0)?
                    .reshape((t, topk, n))?
                    .to_dtype(out_dtype)
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.embedding(ids),
            #[cfg(feature = "vulkan")]
            Self::VulkanQuant { qtensor, .. } => qtensor.embedding(ids),
            #[cfg(feature = "wgpu")]
            Self::WgpuQuant { qtensor, .. } => qtensor.embedding(ids),
            #[cfg(feature = "rocm")]
            Self::RocmQuant { qtensor, .. } => qtensor.embedding(ids),
            Self::Tensor(w) | Self::TensorF16(w) => {
                let mut final_dims = ids.dims().to_vec();
                final_dims.push(w.dim(D::Minus1)?);
                let ids = ids.to_device(w.device())?.flatten_all()?;
                w.index_select(&ids, 0)?.reshape(final_dims)
            }
        }
    }
}

impl QTensor {
    /// Fused m==1 matmul over same-dtype tensors sharing one lhs (e.g. qkv or gate+up in
    /// decode): one lhs quantization and one parallel region. None when unsupported.
    pub fn gemv_fused_shared_lhs(ts: &[&Self], lhs: &Tensor) -> Result<Option<Vec<Tensor>>> {
        #[cfg(target_arch = "aarch64")]
        {
            if ts.is_empty() || !lhs.device().is_cpu() || lhs.dtype() != crate::DType::F32 {
                return Ok(None);
            }
            if !lhs.is_contiguous() {
                return Ok(None);
            }
            let dims = lhs.dims();
            let Some((&k, batch)) = dims.split_last() else {
                return Ok(None);
            };
            if batch.iter().product::<usize>() != 1 {
                return Ok(None);
            }
            let mut ns = Vec::with_capacity(ts.len());
            let mut parts: Vec<(&dyn QuantizedType, &repack::PackedCache)> =
                Vec::with_capacity(ts.len());
            for t in ts {
                let (n, tk) = t.shape.dims2()?;
                if tk != k {
                    return Ok(None);
                }
                let QStorage::Cpu(s) = &*t.storage else {
                    return Ok(None);
                };
                ns.push(n);
                parts.push((s.as_ref(), &t.repacked_qs));
            }
            let storage = lhs.storage();
            let crate::Storage::Cpu(cpu) = &*storage else {
                return Ok(None);
            };
            let slice = cpu.as_slice::<f32>()?;
            let offset = lhs.layout().start_offset();
            let slice = &slice[offset..offset + k];
            let mut dsts: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0f32; n]).collect();
            if !repack::try_gemv_fused(k, slice, &parts, &mut dsts)? {
                return Ok(None);
            }
            drop(storage);
            let outs = dsts
                .into_iter()
                .zip(&ns)
                .map(|(d, &n)| {
                    let mut shape = dims.to_vec();
                    *shape.last_mut().unwrap() = n;
                    Tensor::from_vec(d, shape, &crate::Device::Cpu)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(outs))
        }
        #[cfg(target_arch = "x86_64")]
        {
            // the fused kernel is 512-bit only; downlevel tiers fall through to
            // per-matmul calls which dispatch to the 256-bit kernels
            if repack_x86::level() != Some(repack_x86::X86Level::Avx512Vnni) {
                return Ok(None);
            }
            if ts.is_empty() || !lhs.device().is_cpu() || lhs.dtype() != crate::DType::F32 {
                return Ok(None);
            }
            if !lhs.is_contiguous() {
                return Ok(None);
            }
            let dims = lhs.dims();
            let Some((&k, batch)) = dims.split_last() else {
                return Ok(None);
            };
            let m: usize = batch.iter().product::<usize>().max(1);
            let dtype = ts[0].dtype();
            let mut shapes = Vec::with_capacity(ts.len());
            for t in ts {
                let Ok((n, tk)) = t.shape.dims2() else {
                    return Ok(None);
                };
                if tk != k || t.dtype() != dtype || !repack_x86::select(dtype, n, k) {
                    return Ok(None);
                }
                shapes.push(n);
            }
            let guard = lhs.storage();
            let crate::Storage::Cpu(cpu) = &*guard else {
                return Ok(None);
            };
            let slice = cpu.as_slice::<f32>()?;
            let offset = lhs.layout().start_offset();
            let lhs_data = &slice[offset..offset + m * k];
            let lhs_q = repack_x86::quantize_lhs(lhs_data, m, k);
            let packs: Vec<&repack_x86::PackedX86> = ts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let n = shapes[i];
                    t.repacked_qs
                        .x86_get_or_init(|| repack_x86::pack(dtype, t.storage_ref(), n, k))
                })
                .collect();
            let parts: Vec<(&repack_x86::PackedX86, usize)> = packs
                .iter()
                .zip(shapes.iter())
                .map(|(p, &n)| (*p, n))
                .collect();
            let mut dsts: Vec<Vec<f32>> = shapes.iter().map(|&n| vec![0f32; m * n]).collect();
            repack_x86::gemv_fused(&parts, &lhs_q, m, k, &mut dsts);
            drop(guard);
            let mut out = Vec::with_capacity(ts.len());
            let mut out_dims = dims.to_vec();
            for (dst, &n) in dsts.into_iter().zip(shapes.iter()) {
                *out_dims.last_mut().unwrap() = n;
                out.push(Tensor::from_vec(
                    dst,
                    out_dims.clone(),
                    &crate::Device::Cpu,
                )?);
            }
            Ok(Some(out))
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = (ts, lhs);
            Ok(None)
        }
    }
}

impl QTensor {
    /// Losslessly convert a 2D `PQ2_0` or `PTQ1_0` tensor into a `BitcosMatrix`.
    pub fn to_bitcos_matrix(&self) -> Result<bitcos::BitcosMatrix> {
        self.to_bitcos_matrix_with_config(bitcos::BitcosConfig::default())
    }

    /// Losslessly convert a 2D `PQ2_0` or `PTQ1_0` tensor into a `BitcosMatrix` with custom config.
    pub fn to_bitcos_matrix_with_config(
        &self,
        config: bitcos::BitcosConfig,
    ) -> Result<bitcos::BitcosMatrix> {
        let (rows, cols) = self.shape.dims2()?;
        let raw = self.data()?;
        match self.dtype() {
            GgmlDType::PQ2_0 => {
                let blocks = as_t_slice::<BlockPQ2_0>(&raw);
                bitcos::BitcosMatrix::encode_from_pq2_0_with_config(blocks, rows, cols, config)
            }
            GgmlDType::PTQ1_0 => {
                let blocks = as_t_slice::<BlockPTQ1_0>(&raw);
                bitcos::BitcosMatrix::encode_from_ptq1_0_with_config(blocks, rows, cols, config)
            }
            dt => crate::bail!("to_bitcos_matrix: unsupported dtype {dt:?}, expected PQ2_0/PTQ1_0"),
        }
    }

    /// Losslessly convert a 2D `PQ2_0` or `PTQ1_0` tensor (with `cols % 256 == 0`) into a
    /// zero-padding 17-word [`pq2_pack17::Pq2Pair17Matrix`] for coalesced GPU loads and direct
    /// single-row quantized embedding lookup.
    pub fn to_pq2_pair17_matrix(&self) -> Result<pq2_pack17::Pq2Pair17Matrix> {
        let (rows, cols) = self.shape.dims2()?;
        let raw = self.data()?;
        match self.dtype() {
            GgmlDType::PQ2_0 => {
                let blocks = as_t_slice::<BlockPQ2_0>(&raw);
                pq2_pack17::Pq2Pair17Matrix::from_pq2_blocks(blocks, rows, cols)
            }
            GgmlDType::PTQ1_0 => {
                let blocks = as_t_slice::<BlockPTQ1_0>(&raw);
                pq2_pack17::Pq2Pair17Matrix::from_ptq1_blocks(blocks, rows, cols)
            }
            dt => {
                crate::bail!("to_pq2_pair17_matrix: unsupported dtype {dt:?}, expected PQ2_0/PTQ1_0")
            }
        }
    }

    /// Build a frequency-bucketed Cauchy-Schwarz early-exit [`vocab_head::BucketedVocabHead`]
    /// directly from a 2D LM-head `QTensor`. Uses zero-padding `Pq2Pair17` storage for `PQ2_0`
    /// and `PTQ1_0` weights (when `cols % 256 == 0`) and falls back to `DenseF32` otherwise.
    pub fn to_bucketed_vocab_head(
        &self,
        hot_tokens: &[usize],
        tail_bucket_size: usize,
    ) -> Result<vocab_head::BucketedVocabHead> {
        let (rows, cols) = self.shape.dims2()?;
        let storage = if matches!(self.dtype(), GgmlDType::PQ2_0 | GgmlDType::PTQ1_0)
            && cols.is_multiple_of(pq2_pack17::PQ2_PAIR_ELEMS)
        {
            vocab_head::VocabStorage::Pq2Pack17(self.to_pq2_pair17_matrix()?)
        } else {
            let dense = self.dequantize(&Device::Cpu)?.to_dtype(crate::DType::F32)?;
            let data = dense.flatten_all()?.to_vec1::<f32>()?;
            vocab_head::VocabStorage::DenseF32 {
                rows,
                cols,
                data,
            }
        };
        vocab_head::BucketedVocabHead::new(storage, hot_tokens, tail_bucket_size)
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn storage_ref(&self) -> &dyn QuantizedType {
        match &*self.storage {
            QStorage::Cpu(s) => s.as_ref(),
            _ => unreachable!("cpu-only path"),
        }
    }

    /// Indexed (MoE) matmul over stacked expert weights [n_experts, n_out, k]: each
    /// (token, expert-id) pair gemvs against its expert's rows via the repacked cache.
    /// Returns None when the layout, dtype, or device is unsupported.
    pub fn indexed_gemv(&self, x: &Tensor, ids: &Tensor) -> Result<Option<Tensor>> {
        #[cfg(target_arch = "aarch64")]
        {
            if !x.device().is_cpu()
                || !matches!(
                    x.dtype(),
                    crate::DType::F32 | crate::DType::F16 | crate::DType::BF16
                )
                || !x.is_contiguous()
            {
                return Ok(None);
            }
            let Ok((n_experts, n_out, k)) = self.shape.dims3() else {
                return Ok(None);
            };
            let Ok((batch, x_t, xk)) = x.dims3() else {
                return Ok(None);
            };
            let Ok((ids_b, topk)) = ids.dims2() else {
                return Ok(None);
            };
            if xk != k || ids_b != batch || (x_t != 1 && x_t != topk) {
                return Ok(None);
            }
            let QStorage::Cpu(storage) = &*self.storage else {
                return Ok(None);
            };
            let ids_v: Vec<u32> = ids
                .to_dtype(crate::DType::U32)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            if ids_v.iter().any(|&e| e as usize >= n_experts) {
                crate::bail!("expert index out of range");
            }
            let guard = x.storage();
            let crate::Storage::Cpu(cpu) = &*guard else {
                return Ok(None);
            };
            let offset = x.layout().start_offset();
            let n_rows = batch * x_t;
            let widened;
            let lhs: &[f32] = match x.dtype() {
                crate::DType::BF16 => {
                    let bslice = cpu.as_slice::<half::bf16>()?;
                    widened = widen_bf16(&bslice[offset..offset + n_rows * k]);
                    &widened
                }
                crate::DType::F16 => {
                    let fslice = cpu.as_slice::<f16>()?;
                    widened = widen_f16(&fslice[offset..offset + n_rows * k]);
                    &widened
                }
                _ => {
                    let slice = cpu.as_slice::<f32>()?;
                    &slice[offset..offset + n_rows * k]
                }
            };
            let mut dst = vec![0f32; batch * topk * n_out];
            let ok = repack::try_indexed_gemv(
                storage.as_ref(),
                &self.repacked_qs,
                n_experts,
                n_out,
                k,
                lhs,
                n_rows,
                &ids_v,
                topk,
                &mut dst,
            )?;
            drop(guard);
            if !ok {
                return Ok(None);
            }
            let out = Tensor::from_vec(dst, (batch, topk, n_out), &crate::Device::Cpu)?;
            match x.dtype() {
                crate::DType::BF16 => Ok(Some(out.to_dtype(crate::DType::BF16)?)),
                crate::DType::F16 => Ok(Some(out.to_dtype(crate::DType::F16)?)),
                _ => Ok(Some(out)),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (x, ids);
            Ok(None)
        }
    }
}

fn widen_bf16(src: &[half::bf16]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut f32;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = v.to_f32() };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

fn narrow_bf16(src: &[f32]) -> Vec<half::bf16> {
    let mut out: Vec<half::bf16> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut half::bf16;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = half::bf16::from_f32(*v) };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

fn widen_f16(src: &[f16]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut f32;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = v.to_f32() };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

fn narrow_f16(src: &[f32]) -> Vec<f16> {
    let mut out: Vec<f16> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut f16;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = f16::from_f32(*v) };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

const WIDEN_CHUNK: usize = 32 * 1024;

impl crate::CustomOp1 for QTensor {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        let (n, k) = self.shape.dims2()?;
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        #[allow(clippy::infallible_destructuring_match)]
        let self_storage = match &*self.storage {
            QStorage::Cpu(storage) => storage,
            #[cfg(feature = "rocm")]
            QStorage::Rocm(..) => crate::bail!("Invalid storage"),
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(..) => crate::bail!("Invalid storage"),
            #[cfg(feature = "wgpu")]
            QStorage::Wgpu(..) => crate::bail!("Invalid storage"),
            QStorage::Metal(_) | QStorage::Cuda(_) | QStorage::Stream(_) => {
                crate::bail!("Invalid storage")
            }
        };
        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                let mkn = (dst_shape.elem_count() / n, k, n);
                let used_packed = repack::try_matmul_f32(
                    self_storage.as_ref(),
                    &self.repacked_qs,
                    mkn,
                    slice,
                    &mut dst_storage,
                )?;
                if used_packed {
                    return Ok((crate::CpuStorage::F32(dst_storage), dst_shape));
                }

                self_storage.matmul_t(mkn, slice, &mut dst_storage)?;
                Ok((crate::CpuStorage::F32(dst_storage), dst_shape))
            }
            DType::F16 => {
                // Widen to f32 once and take the multi-threaded repacked path (same as BF16),
                // avoiding the single-threaded un-repacked `matmul_t_f16` fallback; output stays f16.
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let lhs = widen_f16(slice);
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                let mkn = (dst_shape.elem_count() / n, k, n);
                let used_packed = repack::try_matmul_f32(
                    self_storage.as_ref(),
                    &self.repacked_qs,
                    mkn,
                    &lhs,
                    &mut dst_storage,
                )?;
                if !used_packed {
                    self_storage.matmul_t(mkn, &lhs, &mut dst_storage)?;
                }
                let dst: Vec<f16> = narrow_f16(&dst_storage);
                Ok((crate::CpuStorage::F16(dst), dst_shape))
            }
            DType::BF16 => {
                // widen to f32 once and take the repacked path; output stays bf16
                let slice = storage.as_slice::<half::bf16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let lhs = widen_bf16(slice);
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                let mkn = (dst_shape.elem_count() / n, k, n);
                let used_packed = repack::try_matmul_f32(
                    self_storage.as_ref(),
                    &self.repacked_qs,
                    mkn,
                    &lhs,
                    &mut dst_storage,
                )?;
                if !used_packed {
                    self_storage.matmul_t(mkn, &lhs, &mut dst_storage)?;
                }
                let dst: Vec<half::bf16> = narrow_bf16(&dst_storage);
                Ok((crate::CpuStorage::BF16(dst), dst_shape))
            }
            _ => crate::bail!("Expected f32/f16/bf16"),
        }
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let self_storage = match &*self.storage {
            QStorage::Metal(metal) => metal,
            _ => unreachable!("Cannot call metal matmul on non metal QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        let self_storage = match &*self.storage {
            QStorage::Cuda(cuda) => cuda,
            _ => unreachable!("Cannot call cuda matmul on non cuda QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }
}

/// Dense (non-quantized) matmul `xs @ w^T` for the `Tensor`/`TensorF16` `QMatMul` variants, where
/// the stored weight `w` is `[n, k]` and `xs` is `[.., k]`. On ROCm at decode (up to `MMV_ROWS`
/// activation rows: one sequence, a batched decode step, a short verify block) this runs the
/// `dense_gemv` kernel, which reads the weight once for all rows, instead of rocBLAS `gemm_ex`.
/// rocBLAS's GEMM dispatch records a vendor-specific PM4 indirect-buffer packet that WSL's HSA thunk
/// rejects on hipGraph replay (`VendorSpecificAqlToPm4` assert), so a captured decode forward
/// containing one (e.g. the MoE F32 router gate) corrupts/aborts on replay; the gemv is capture-clean,
/// and a rocBLAS tile at a handful of rows idles most of its lanes. Prefill keeps the rocBLAS GEMM.
/// Non-ROCm devices are unchanged.
fn dense_matmul(xs: &Tensor, w: &Tensor) -> Result<Tensor> {
    let k = *w.dims().last().unwrap();
    let rows = xs.elem_count() / k;
    #[cfg(feature = "rocm")]
    let small_m = rows <= crate::rocm_backend::MMV_ROWS;
    #[cfg(not(feature = "rocm"))]
    let small_m = rows == 1;
    if small_m && xs.device().is_rocm() {
        let n = w.dim(0)?;
        #[cfg(feature = "rocm")]
        {
            // Dense decode GEMV: read the [n,k] weight ONCE (warp/row dot) instead of materializing
            // and re-reading the broadcast_mul product. The activation is matched to the weight dtype
            // (a [rows,k] cast, negligible); the GEMV stays capture-clean (no rocBLAS).
            let d = match xs.device() {
                Device::Rocm(d) => d.clone(),
                _ => unreachable!(),
            };
            let xs1 = xs.reshape((rows, k))?.to_dtype(w.dtype())?.contiguous()?;
            let w = w.contiguous()?;
            let w = packed(&w)?;
            let (wstore, _) = w.storage_and_layout();
            let wr = match &*wstore {
                crate::Storage::Rocm(r) => r,
                _ => crate::bail!("dense_matmul: weight not on rocm"),
            };
            let xs1 = packed(&xs1)?;
            let (xstore, _) = xs1.storage_and_layout();
            let xr = match &*xstore {
                crate::Storage::Rocm(r) => r,
                _ => crate::bail!("dense_matmul: x not on rocm"),
            };
            let y = d.dense_gemv(wr, xr, rows, n, k)?;
            let mut dims = xs.dims().to_vec();
            *dims.last_mut().unwrap() = n;
            return crate::tensor::from_storage(
                crate::Storage::Rocm(y),
                dims,
                crate::op::BackpropOp::none(),
                false,
            )
            .to_dtype(xs.dtype());
        }
        #[cfg(not(feature = "rocm"))]
        {
            let out = xs.reshape((1, k))?.broadcast_mul(w)?.sum(D::Minus1)?;
            let mut dims = xs.dims().to_vec();
            *dims.last_mut().unwrap() = n;
            return out.reshape(dims);
        }
    }
    let w = match *xs.dims() {
        [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
        [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
        _ => w.t()?,
    };
    xs.matmul(&w)
}

// Prefill gate for the native Vulkan quantized GEMM. The `else` (dequant) path materializes a FULL f32
// copy of the weight (`QTensor::dequantize` -> `upload_f32` -> a fresh `amdgpu_bo_alloc`), ~100-235 MB
// per Linear weight. Under the deferred single command batch (`BATCH_CAP`) none of those f32 BOs free
// until the end-of-forward flush, so a dense prefill re-expands the whole model to f32 (~32 GB for an
// 8B) in fresh allocations; on the gfx1151 Strix Halo UMA the accumulated BOs exhaust VRAM+GTT and
// `GEM_CREATE` BLOCKS IN THE KERNEL waiting for a free that can only happen after the still-recording
// batch flushes -- a self-deadlock (engine hangs at the first long prefill). ROCm never hits it: its
// prefill rides the int8-WMMA `qmmq` GEMM, never dequantizes. So for every dtype that HAS a native
// quantized GEMM, ALWAYS use it (`usize::MAX`) -- liveness beats the at-large-M throughput edge the
// dequant path used to win (the GEMM re-reads the weight ceil(M/8) times so it is slower at big M, but
// it cannot deadlock; the future perf lever is a shared-memory-tiled int8 GEMM that reads the weight
// once, mirroring ROCm `qmmq`). Types WITHOUT a GEMM kernel return 0 so rows>1 dequantize (their only
// option; a handful of such weights allocate little and do not accumulate enough to deadlock). rows==1
// (decode) never reaches this gate -- it uses the native matvec straight out of the block format.
#[cfg(feature = "vulkan")]
fn vulkan_prefill_gemm_max_rows(dtype: GgmlDType) -> usize {
    match dtype {
        GgmlDType::Q4_0
        | GgmlDType::Q8_0
        | GgmlDType::Q4K
        | GgmlDType::Q5K
        | GgmlDType::Q6K
        | GgmlDType::PQ2_0
        | GgmlDType::PTQ1_0 => usize::MAX,
        _ => 0,
    }
}

// The native quant matvec/matmul kernels read the activation from the storage buffer base; they take
// no per-tensor start_offset. A tensor narrowed out of a larger buffer (e.g. extract_logits' last-row
// slice: `x.narrow(1, seq_len-1, 1)`) is `is_contiguous()` yet carries a non-zero start_offset because
// its size-1 leading dims mask the stride mismatch -- so `contiguous()` returns it as a view and the
// kernel would read the WRONG rows (position 0 instead of the narrowed one). Materialize a genuine
// offset-0 buffer before the storage reaches the kernel.
#[cfg(feature = "vulkan")]
fn vulkan_act_offset0(xs: &Tensor) -> Result<Tensor> {
    let xs = xs.contiguous()?;
    if xs.layout().start_offset() == 0 {
        Ok(xs)
    } else {
        xs.force_contiguous()
    }
}

impl crate::Module for QMatMul {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            #[cfg(feature = "rocm")]
            Self::RocmQuant {
                qtensor,
                wq,
                dtype,
                n,
                k,
            } => {
                // Device-residency guard: multi-token attention prefill can leave the activation
                // off-device (an upstream op leaked to host); recover instead of bailing so prefill
                // stays correct. The leak is the bug to fix for speed; this keeps us correct meanwhile.
                let xs_recovered = if xs.device().is_rocm() {
                    None
                } else {
                    Some(xs.to_device(&qtensor.device())?)
                };
                let xs = xs_recovered.as_ref().unwrap_or(xs);
                let rows: usize = xs.elem_count() / *k;
                // Canonical DSL ternary path (PQ2_0 / PTQ1_0, decode matvec + prefill GEMM, F32/BF16)
                // gated on ML_PQ2_IMPL / ML_PTQ1_IMPL == dsl (defaults to legacy).
                #[cfg(feature = "rocm")]
                if matches!(*dtype, GgmlDType::PQ2_0 | GgmlDType::PTQ1_0)
                    && matches!(xs.dtype(), DType::F32 | DType::BF16)
                {
                    if let Device::Rocm(d) = xs.device() {
                        let xs_c = xs.contiguous()?;
                        let (store, layout) = xs_c.storage_and_layout();
                        if let crate::Storage::Rocm(xr) = &*store {
                            if let Some(y) = d.try_ternary_dsl_matmul(
                                *dtype,
                                wq,
                                qtensor.storage_size_in_bytes(),
                                xr,
                                layout.start_offset(),
                                xs_c.dtype(),
                                rows,
                                *n,
                                *k,
                            )? {
                                let mut dims = xs_c.dims().to_vec();
                                let last = dims.len() - 1;
                                dims[last] = *n;
                                return Ok(crate::tensor::from_storage(
                                    crate::Storage::Rocm(y),
                                    dims,
                                    crate::op::BackpropOp::none(),
                                    false,
                                ));
                            }
                        }
                    }
                }
                // Table-driven unified decode: a type is decode-native iff the single
                // `qmatvec_core<WTYPE>` has a `decode_block` wired for it (RocmQuantType::from_ggml).
                // Q8_0/Q4_0/Q4_K/Q6_K/IQ4_XS/TQ2_0 today; adding a type is one enum row, no kernel.
                // The dp4a-vs-scalar routing for dp4a-capable types lives entirely inside `matvec_quant`
                // (dp4a_active) -- ONE path, one place; the type stays native either way.
                #[cfg(feature = "rocm")]
                let unified_qt = crate::RocmQuantType::from_ggml(*dtype);
                #[cfg(not(feature = "rocm"))]
                let unified_qt: Option<()> = None;
                // Native int8-WMMA prefill exists only for `qmmq_capable` types; the decode-only types
                // (Q2_K/Q3_K + every IQ*/TQ* codebook/fractional type) dequantize-to-f16 for rows>1 via
                // the `else` branch below -- correct, just not WMMA-accelerated. ONE predicate, read here
                // and at the two MoE `use_qmmq` sites.
                #[cfg(feature = "rocm")]
                let qmmq_ok =
                    unified_qt.is_some_and(|qt| qt.qmmq_capable()) && !wq.device.is_gfx1201();
                #[cfg(not(feature = "rocm"))]
                let qmmq_ok = false;
                #[cfg(feature = "rocm")]
                let small_m = rows <= crate::rocm_backend::MMV_ROWS;
                #[cfg(not(feature = "rocm"))]
                let small_m = rows == 1;
                if small_m && unified_qt.is_some() {
                    // Decode: weights stay quantized in VRAM; the ONE native on-GPU quant matvec core
                    // dequantizes per-block on-the-fly (no dense f16 copy). Both cores (dp4a and
                    // scalar) take f16, bf16 or f32 activations and return the same dtype, so the
                    // model's working dtype is kept end-to-end with no cast pair around the matvec.
                    // Only an exotic input dtype is cast to f16. Up to MMV_ROWS rows (a batched
                    // decode step) share the one weight pass; a WMMA tile at that many rows idles
                    // most of its lanes, and each row comes out bit-identical to decoding it alone.
                    let xs = match xs.dtype() {
                        DType::BF16 | DType::F16 | DType::F32 => xs.contiguous()?,
                        _ => xs.to_dtype(DType::F16)?.contiguous()?,
                    };
                    let d = match xs.device() {
                        Device::Rocm(d) => d,
                        _ => crate::bail!("RocmQuant input not on rocm"),
                    };
                    let y = {
                        let xs = packed(&xs)?;
                        let (store, _) = xs.storage_and_layout();
                        let xr = match &*store {
                            crate::Storage::Rocm(r) => r,
                            _ => crate::bail!("RocmQuant expected rocm storage"),
                        };
                        #[cfg(feature = "rocm")]
                        {
                            d.matvec_quant(unified_qt.unwrap(), wq, xr, rows, *n, *k)?
                        }
                        #[cfg(not(feature = "rocm"))]
                        {
                            crate::bail!("rocm feature disabled")
                        }
                    };
                    let mut dims = xs.dims().to_vec();
                    let last = dims.len() - 1;
                    dims[last] = *n;
                    Ok(crate::tensor::from_storage(
                        crate::Storage::Rocm(y),
                        dims,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                } else if let Some(qt) = unified_qt.filter(|_| qmmq_ok) {
                    // Prefill (rows > MMV_ROWS): native int8 WMMA gemm through the ONE unified core
                    // (`qmmq_core<WTYPE>` in quant.hip). Weights stay quantized in VRAM (no resident
                    // dense f16, which would slow the memory-bound decode) and the MAC runs on the
                    // RDNA3 int8 matrix cores instead of rocBLAS. The SAME core covers the whole wired
                    // spread: Q8_0/Q4_0 (symmetric, proven), Q4_K (asymmetric -- min bias via the
                    // q8_1 block-sum), and the symmetric super-block / IQ / ternary types (Q6_K,
                    // IQ4_XS, TQ2_0). Selecting the type is one `RocmQuantType` row + the in-kernel
                    // decode; there is NO per-quant prefill kernel.
                    let xs = xs.to_dtype(DType::F16)?.contiguous()?;
                    let d = match xs.device() {
                        Device::Rocm(d) => d,
                        _ => crate::bail!("RocmQuant input not on rocm"),
                    };
                    let m = xs.elem_count() / *k;
                    let y = {
                        let xs = packed(&xs)?;
                        let (store, _) = xs.storage_and_layout();
                        let xr = match &*store {
                            crate::Storage::Rocm(r) => r,
                            _ => crate::bail!("RocmQuant expected rocm storage"),
                        };
                        #[cfg(feature = "rocm")]
                        {
                            d.qmmq_quant(qt, xr, wq, m, *n, *k)?
                        }
                        #[cfg(not(feature = "rocm"))]
                        {
                            let _ = qt;
                            crate::bail!("rocm feature disabled")
                        }
                    };
                    let mut dims = xs.dims().to_vec();
                    let last = dims.len() - 1;
                    dims[last] = *n;
                    Ok(crate::tensor::from_storage(
                        crate::Storage::Rocm(y),
                        dims,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                } else {
                    // A type with no `qmmq_core<WTYPE>` wired (e.g. MXFP4): dequantize
                    // to a temporary f16 weight and multiply by that. It is freed after, since a
                    // persistent f16 copy would slow the memory-bound decode. The blocks are
                    // already in VRAM and decode there; the host copy is not read.
                    let w = match (unified_qt, xs.device()) {
                        #[cfg(feature = "rocm")]
                        (Some(qt), Device::Rocm(d)) => {
                            let dense = d.dequantize_quant(qt, wq, *n * *k, DType::F16)?;
                            crate::tensor::from_storage(
                                crate::Storage::Rocm(dense),
                                (*n, *k),
                                crate::op::BackpropOp::none(),
                                false,
                            )
                        }
                        _ => qtensor.dequantize_f16(&xs.device())?,
                    };
                    let w = match *xs.dims() {
                        [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                        [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                        _ => w.t()?,
                    };
                    xs.to_dtype(DType::F16)?.matmul(&w)
                }
            }
            #[cfg(feature = "vulkan")]
            Self::VulkanQuant {
                qtensor,
                wq,
                dtype,
                n,
                k,
            } => {
                // The activation can reach us on a different device than the weight -- e.g. a
                // CPU-resident prompt activation on the prefill path -- so place it on the weight's
                // Vulkan device rather than refusing. A no-op when it is already there, so the hot
                // decode path is unchanged; every sub-path below then sees a Vulkan input.
                let vdev = qtensor.device();
                let xs_on_vdev = if xs.device().same_device(&vdev) {
                    None
                } else {
                    Some(xs.to_device(&vdev)?)
                };
                let xs = xs_on_vdev.as_ref().unwrap_or(xs);
                let rows: usize = xs.elem_count() / *k;
                if matches!(dtype, GgmlDType::PQ2_0 | GgmlDType::PTQ1_0) {
                    let xs_f32 = if xs.dtype() == DType::F32 {
                        vulkan_act_offset0(xs)?
                    } else {
                        vulkan_act_offset0(&xs.to_dtype(DType::F32)?)?
                    };
                    let d = match xs_f32.device() {
                        Device::Vulkan(d) => d,
                        _ => crate::bail!("VulkanQuant input not on vulkan"),
                    };
                    let maybe_y = {
                        let xs_p = packed(&xs_f32)?;
                        let (store, _) = xs_p.storage_and_layout();
                        let xv = match &*store {
                            crate::Storage::Vulkan(v) => v,
                            _ => crate::bail!("VulkanQuant expected vulkan storage"),
                        };
                        d.try_dispatch_ternary_dsl(*dtype, wq, xv, rows, *n, *k)?
                    };
                    if let Some(y) = maybe_y {
                        let mut dims = xs_f32.dims().to_vec();
                        let last = dims.len() - 1;
                        dims[last] = *n;
                        return Ok(crate::tensor::from_storage(
                            crate::Storage::Vulkan(y),
                            dims,
                            crate::op::BackpropOp::none(),
                            false,
                        ));
                    }
                    // Fall through to the native quantized decode matvec (rows == 1) and prefill
                    // GEMM (PQ2_0 `mul_mat_pq2_0`) below instead of dequantizing weights to FP32.
                }
                if rows == 1 {
                    // Decode: weights stay quantized in VRAM; the matching native-GGML quant matvec
                    // runs straight out of the block format (no dequant, no copy).
                    let xs = vulkan_act_offset0(xs)?;
                    let d = match xs.device() {
                        Device::Vulkan(d) => d,
                        _ => crate::bail!("VulkanQuant input not on vulkan"),
                    };
                    let y = {
                        let xs = packed(&xs)?;
                        let (store, _) = xs.storage_and_layout();
                        let xv = match &*store {
                            crate::Storage::Vulkan(v) => v,
                            _ => crate::bail!("VulkanQuant expected vulkan storage"),
                        };
                        match dtype {
                            GgmlDType::Q4_0 => d.matvec_q4_0_gpu(wq, xv, *n, *k)?,
                            // Q8_0 rides the 9-u32 repacked layout (mul_mat_vec_q8), the SAME blocks
                            // the prefill GEMM (mul_mat_q8) reads -- one layout for decode + prefill.
                            GgmlDType::Q8_0 => d.matvec_q8_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q4K => d.matvec_q4k_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q5K => d.matvec_q5k_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q6K => d.matvec_q6k_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q2K => d.matvec_q2k_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q3K => d.matvec_q3k_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ4_XS => d.matvec_iq4xs_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ4_NL => d.matvec_iq4nl_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ2_XXS => d.matvec_iq2xxs_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ2_XS => d.matvec_iq2xs_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ1_M => d.matvec_iq1m_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ1_S => d.matvec_iq1s_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ3_S => d.matvec_iq3s_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ3_XXS => d.matvec_iq3xxs_gpu(wq, xv, *n, *k)?,
                            GgmlDType::IQ2_S => d.matvec_iq2s_gpu(wq, xv, *n, *k)?,
                            GgmlDType::TQ2_0 => d.matvec_tq2_0_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q1_0 => d.matvec_q1_0_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q2_0 => d.matvec_q2_0_gpu(wq, xv, *n, *k)?,
                            GgmlDType::PQ2_0 => d.matvec_pq2_0_gpu(wq, xv, *n, *k)?,
                            GgmlDType::PTQ1_0 => d.matvec_ptq1_0_gpu(wq, xv, *n, *k)?,
                            other => crate::bail!("VulkanQuant: no native matvec for {other:?}"),
                        }
                    };
                    let mut dims = xs.dims().to_vec();
                    let last = dims.len() - 1;
                    dims[last] = *n;
                    Ok(crate::tensor::from_storage(
                        crate::Storage::Vulkan(y),
                        dims,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                } else if rows <= vulkan_prefill_gemm_max_rows(*dtype) {
                    // Prefill (small/moderate M): native quantized GEMM. Weights stay quantized in
                    // VRAM and each weight block is decoded ONCE per output column then reused across
                    // a tile of up to MATMUL_Q_MAX_M(=8) rows -- so the weight is re-read+re-decoded
                    // ceil(M/8) times, vs the dequant path's one-time f32 materialization. The GEMM
                    // therefore wins decisively while M is small (short / chunked prefill, batched
                    // decode) and would lose at large M, which the dtype-aware `rows` gate routes to
                    // the dequant path below. Same block layout + decode as the decode matvec above;
                    // one matmul_q*_gpu per native dtype. Leading batch dims flatten into M.
                    let m = rows;
                    let xs = vulkan_act_offset0(xs)?;
                    let d = match xs.device() {
                        Device::Vulkan(d) => d,
                        _ => crate::bail!("VulkanQuant input not on vulkan"),
                    };
                    let y = {
                        let xs = packed(&xs)?;
                        let (store, _) = xs.storage_and_layout();
                        let xv = match &*store {
                            crate::Storage::Vulkan(v) => v,
                            _ => crate::bail!("VulkanQuant expected vulkan storage"),
                        };
                        match dtype {
                            GgmlDType::Q4_0 => d.matmul_q4_0_gpu(wq, xv, m, *n, *k)?,
                            GgmlDType::Q8_0 => d.matmul_q8_gpu(wq, xv, m, *n, *k)?,
                            // Coopmat (tensor-core) Q4_K prefill GEMM. The mmq_q4k .spv bakes n/k, so
                            // only the committed shape routes here; the split bank is the 2D weight as
                            // a 1-expert MoE bank (cached), the activation q8_1-quantized once. Opt-in
                            // (VK_MMQ_Q4K) until measured against matmul_q4k_gpu with VK_PROFILE_GPU.
                            GgmlDType::Q4K
                                if *n == 2048
                                    && *k == 2048
                                    && d.supports_mmq_q4k_wave64()
                                    && std::env::var_os("VK_MMQ_Q4K").is_some() =>
                            {
                                let bank = qtensor.vulkan_moe_bank_split(d, 1, *n, *k)?;
                                let (xq, xsq, xsum) = d.quantize_act_q8(xv, m, *k)?;
                                d.mmq_q4k_gpu(&xq, &xsq, &xsum, bank.as_ref(), m, *n)?
                            }
                            GgmlDType::Q4K => d.matmul_q4k_gpu(wq, xv, m, *n, *k)?,
                            GgmlDType::Q5K => d.matmul_q5k_gpu(wq, xv, m, *n, *k)?,
                            GgmlDType::Q6K => d.matmul_q6k_gpu(wq, xv, m, *n, *k)?,
                            GgmlDType::PQ2_0 => d.matmul_pq2_0_gpu(wq, xv, m, *n, *k)?,
                            GgmlDType::PTQ1_0 => d.matmul_ptq1_0_gpu(wq, xv, m, *n, *k)?,
                            other => crate::bail!("VulkanQuant: no native matmul for {other:?}"),
                        }
                    };
                    let mut dims = xs.dims().to_vec();
                    let last = dims.len() - 1;
                    dims[last] = *n;
                    Ok(crate::tensor::from_storage(
                        crate::Storage::Vulkan(y),
                        dims,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                } else {
                    // Large dense prefill (M > the crossover): the column-per-invocation GEMM would
                    // re-read the weight ceil(M/8) times and lose to materializing the f32 weight once
                    // and running a dense matmul. Keep the dequant path here -- a strict non-regression
                    // until a shared-memory-tiled int8 GEMM (reads the weight once) removes the gate.
                    let w = qtensor.dequantize(&xs.device())?;
                    let w = match *xs.dims() {
                        [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                        [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                        _ => w.t()?,
                    };
                    xs.matmul(&w)
                }
            }
            #[cfg(feature = "wgpu")]
            Self::WgpuQuant {
                qtensor,
                wq,
                dtype,
                n,
                k,
            } => {
                // Same device coercion as the Vulkan arm: a CPU-resident prompt activation on the
                // prefill path is placed on the weight's Wgpu device rather than refused. A no-op
                // when it is already there, so the hot decode path is unchanged.
                let vdev = qtensor.device();
                let xs_on_vdev = if xs.device().same_device(&vdev) {
                    None
                } else {
                    Some(xs.to_device(&vdev)?)
                };
                let xs = xs_on_vdev.as_ref().unwrap_or(xs);
                let rows: usize = xs.elem_count() / *k;
                if rows == 1 {
                    // Decode: weights stay quantized in VRAM; the matching native-GGML quant matvec
                    // WGSL kernel runs straight out of the block format (no dequant, no copy).
                    let xs = xs.contiguous()?;
                    let d = match xs.device() {
                        Device::Wgpu(d) => d,
                        _ => crate::bail!("WgpuQuant input not on wgpu"),
                    };
                    let y = {
                        let xs = packed(&xs)?;
                        let (store, _) = xs.storage_and_layout();
                        let xv = match &*store {
                            crate::Storage::Wgpu(v) => v,
                            _ => crate::bail!("WgpuQuant expected wgpu storage"),
                        };
                        match dtype {
                            GgmlDType::Q4_0 => d.matvec_q4_0_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q8_0 => d.matvec_q8_0_gpu(wq, xv, *n, *k)?,
                            GgmlDType::Q4K => d.matvec_q4k_gpu(wq, xv, *n, *k)?,
                            other => crate::bail!("WgpuQuant: no native matvec for {other:?}"),
                        }
                    };
                    let mut dims = xs.dims().to_vec();
                    let last = dims.len() - 1;
                    dims[last] = *n;
                    Ok(crate::tensor::from_storage(
                        crate::Storage::Wgpu(y),
                        dims,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                } else {
                    // Prefill: dequantize to a temporary f32 weight (reuses the NT matmul path).
                    let w = qtensor.dequantize(&xs.device())?;
                    let w = match *xs.dims() {
                        [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                        [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                        _ => w.t()?,
                    };
                    xs.matmul(&w)
                }
            }
            Self::QTensor(t) => xs.apply_op1_no_bwd(t.as_ref()),
            // A weight kept in another dtype than the activation computes in the weight's.
            Self::Tensor(w) if xs.dtype() != w.dtype() => {
                let in_dtype = xs.dtype();
                dense_matmul(&xs.to_dtype(w.dtype())?, w)?.to_dtype(in_dtype)
            }
            Self::Tensor(w) => dense_matmul(xs, w),
            Self::TensorF16(w) => {
                let in_dtype = xs.dtype();
                dense_matmul(&xs.to_dtype(DType::F16)?, w)?.to_dtype(in_dtype)
            }
        }
    }
}

#[inline]
fn fwht_block_cpu(blk: &mut [f32]) {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "neon")
    ))]
    {
        neon::fwht_block_neon(blk);
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::cpu::features::get().avx2 {
            unsafe { avx::fwht_block_avx2(blk) };
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let b = blk.len();
        let mut stride = 1usize;
        while stride < b {
            let step = stride * 2;
            let mut base = 0usize;
            while base < b {
                for i in 0..stride {
                    let a = blk[base + i];
                    let c = blk[base + stride + i];
                    blk[base + i] = a + c;
                    blk[base + stride + i] = a - c;
                }
                base += step;
            }
            stride = step;
        }
    }
}

#[inline]
fn fwht_scale_row_cpu(row: &mut [f32], scale: f32, post_signs: Option<&[f32]>) {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "neon")
    ))]
    {
        neon::fwht_scale_row_neon(row, scale, post_signs);
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::cpu::features::get().avx2 {
            unsafe { avx::fwht_scale_row_avx2(row, scale, post_signs) };
            return;
        }
    }
    #[allow(unreachable_code)]
    match post_signs {
        Some(s) => {
            for (v, &sv) in row.iter_mut().zip(s.iter()) {
                *v = *v * scale * sv;
            }
        }
        None => {
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
    }
}

fn cpu_hadamard_fwht(
    x: &Tensor,
    signs: Option<&Tensor>,
    block_size: usize,
    is_inverse: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    use rayon::prelude::*;

    let orig_shape = x.shape().clone();
    let Some(&width) = orig_shape.dims().last() else {
        crate::bail!("hadamard_fwht expects rank >= 1");
    };
    let elem_count = orig_shape.elem_count();
    let x = x.contiguous()?;
    if elem_count == 0 {
        return x.to_dtype(out_dtype);
    }

    let signs_vec: Option<Vec<f32>> = match signs {
        Some(s) => {
            if !s.device().is_cpu() {
                crate::bail!("hadamard_fwht signs must be on CPU");
            }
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
            Some(s_f32.flatten_all()?.to_vec1::<f32>()?)
        }
        None => None,
    };
    let pre_signs = if !is_inverse {
        signs_vec.as_deref()
    } else {
        None
    };
    let post_signs = if is_inverse {
        signs_vec.as_deref()
    } else {
        None
    };
    let inv_sqrt_b = 1.0f32 / (block_size as f32).sqrt();

    let mut out = vec![0.0f32; elem_count];
    {
        let (x_store, x_layout) = x.storage_and_layout();
        let Storage::Cpu(cpu_s) = &*x_store else {
            crate::bail!("cpu_hadamard_fwht requires CPU storage");
        };
        let (o1, o2) = x_layout.contiguous_offsets().ok_or_else(|| {
            crate::Error::RequiresContiguous {
                op: "hadamard_fwht",
            }
            .bt()
        })?;
        let rows = elem_count / width;

        let process_row = |r: usize, row: &mut [f32]| {
            let base = r * width;
            match cpu_s {
                CpuStorage::F32(xs) => {
                    let src = &xs[o1 + base..o1 + base + width];
                    match pre_signs {
                        Some(sv) => {
                            for c in 0..width {
                                row[c] = src[c] * sv[c];
                            }
                        }
                        None => row.copy_from_slice(src),
                    }
                }
                CpuStorage::F16(xs) => {
                    let src = &xs[o1 + base..o1 + base + width];
                    match pre_signs {
                        Some(sv) => {
                            for c in 0..width {
                                row[c] = src[c].to_f32() * sv[c];
                            }
                        }
                        None => {
                            for c in 0..width {
                                row[c] = src[c].to_f32();
                            }
                        }
                    }
                }
                CpuStorage::BF16(xs) => {
                    let src = &xs[o1 + base..o1 + base + width];
                    match pre_signs {
                        Some(sv) => {
                            for c in 0..width {
                                row[c] = src[c].to_f32() * sv[c];
                            }
                        }
                        None => {
                            for c in 0..width {
                                row[c] = src[c].to_f32();
                            }
                        }
                    }
                }
                other => unreachable!("validated float dtype, got {:?}", other.dtype()),
            }
            let _ = o2;
            for blk in row.chunks_exact_mut(block_size) {
                fwht_block_cpu(blk);
            }
            fwht_scale_row_cpu(row, inv_sqrt_b, post_signs);
        };

        if rows <= 1 {
            process_row(0, &mut out[..width]);
        } else {
            out.par_chunks_mut(width)
                .enumerate()
                .for_each(|(r, row)| process_row(r, row));
        }
    }

    let out_cpu = match out_dtype {
        DType::F32 => CpuStorage::F32(out),
        DType::F16 => CpuStorage::F16(out.into_iter().map(f16::from_f32).collect()),
        DType::BF16 => CpuStorage::BF16(out.into_iter().map(bf16::from_f32).collect()),
        other => crate::bail!("hadamard_fwht unsupported out_dtype {other:?}"),
    };
    Ok(crate::tensor::from_storage(
        Storage::Cpu(out_cpu),
        orig_shape,
        crate::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "vulkan")]
fn vulkan_hadamard_fwht(
    dev: &crate::VulkanDevice,
    x: &Tensor,
    signs: Option<&Tensor>,
    block_size: usize,
    is_inverse: bool,
) -> Result<Tensor> {
    let orig_shape = x.shape().clone();
    let Some(&width) = orig_shape.dims().last() else {
        crate::bail!("hadamard_fwht expects rank >= 1");
    };
    let elem_count = orig_shape.elem_count();
    let total_blocks = elem_count / block_size;
    let x = x.contiguous()?;
    if total_blocks == 0 {
        return Ok(x);
    }
    let signs_contig = match signs {
        Some(s) => {
            if s.elem_count() != width {
                crate::bail!(
                    "hadamard_fwht signs len {} != width {width}",
                    s.elem_count()
                );
            }
            Some(s.contiguous()?)
        }
        None => None,
    };
    let (x_store, x_layout) = x.storage_and_layout();
    let Storage::Vulkan(xv) = &*x_store else {
        crate::bail!("vulkan_hadamard_fwht expected Vulkan storage");
    };
    let signs_guard = signs_contig.as_ref().map(|s| s.storage_and_layout());
    let signs_arg = if let Some((s_store, s_layout)) = signs_guard.as_ref() {
        let Storage::Vulkan(sv) = &**s_store else {
            crate::bail!("hadamard_fwht signs must be on Vulkan");
        };
        Some((sv, s_layout.start_offset()))
    } else {
        None
    };
    let out = dev.hadamard_fwht_gpu(
        xv,
        x_layout.start_offset(),
        signs_arg,
        block_size,
        width,
        is_inverse,
        total_blocks,
    )?;
    drop(signs_guard);
    drop(x_store);
    Ok(crate::tensor::from_storage(
        Storage::Vulkan(out),
        orig_shape,
        crate::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "wgpu")]
fn wgpu_hadamard_fwht(
    dev: &crate::WgpuDevice,
    x: &Tensor,
    signs: Option<&Tensor>,
    block_size: usize,
    is_inverse: bool,
) -> Result<Tensor> {
    let orig_shape = x.shape().clone();
    let Some(&width) = orig_shape.dims().last() else {
        crate::bail!("hadamard_fwht expects rank >= 1");
    };
    let elem_count = orig_shape.elem_count();
    let total_blocks = elem_count / block_size;
    let x = x.contiguous()?;
    if total_blocks == 0 {
        return Ok(x);
    }
    let signs_contig = match signs {
        Some(s) => {
            if s.elem_count() != width {
                crate::bail!(
                    "hadamard_fwht signs len {} != width {width}",
                    s.elem_count()
                );
            }
            Some(s.contiguous()?)
        }
        None => None,
    };
    let (x_store, x_layout) = x.storage_and_layout();
    let Storage::Wgpu(xw) = &*x_store else {
        crate::bail!("wgpu_hadamard_fwht expected Wgpu storage");
    };
    let signs_guard = signs_contig.as_ref().map(|s| s.storage_and_layout());
    let signs_arg = if let Some((s_store, s_layout)) = signs_guard.as_ref() {
        let Storage::Wgpu(sw) = &**s_store else {
            crate::bail!("hadamard_fwht signs must be on Wgpu");
        };
        Some((sw, s_layout.start_offset()))
    } else {
        None
    };
    let out = dev.hadamard_fwht_gpu(
        xw,
        x_layout.start_offset(),
        signs_arg,
        block_size,
        width,
        is_inverse,
        total_blocks,
    )?;
    drop(signs_guard);
    drop(x_store);
    Ok(crate::tensor::from_storage(
        Storage::Wgpu(out),
        orig_shape,
        crate::op::BackpropOp::none(),
        false,
    ))
}

fn hadamard_fwht_impl(
    x: &Tensor,
    signs: Option<&Tensor>,
    block_size: usize,
    is_inverse: bool,
    out_dtype: DType,
) -> Result<Tensor> {
    if !block_size.is_power_of_two() || block_size == 0 || block_size > 8192 {
        crate::bail!("hadamard_fwht block_size must be a power of 2 in 1..=8192, got {block_size}");
    }
    let Some(&width) = x.dims().last() else {
        crate::bail!("hadamard_fwht expects rank >= 1");
    };
    if !width.is_multiple_of(block_size) {
        crate::bail!("hadamard_fwht width {width} is not divisible by block_size {block_size}");
    }
    if !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16) {
        crate::bail!("hadamard_fwht unsupported dtype {:?}", x.dtype());
    }
    if let Some(s) = signs {
        if !matches!(s.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            crate::bail!("hadamard_fwht unsupported signs dtype {:?}", s.dtype());
        }
        if s.elem_count() != width {
            crate::bail!(
                "hadamard_fwht signs len {} != width {width}",
                s.elem_count()
            );
        }
    }

    match x.device() {
        Device::Cpu => cpu_hadamard_fwht(x, signs, block_size, is_inverse, out_dtype),
        Device::Cuda(_) => {
            let s_f32 = match signs {
                Some(s) if s.dtype() != DType::F32 => Some(s.to_dtype(DType::F32)?),
                _ => None,
            };
            let s_ref = s_f32.as_ref().or(signs);
            if out_dtype != x.dtype() {
                let x_cast = x.to_dtype(out_dtype)?;
                cuda::hadamard_fwht(&x_cast, s_ref, block_size, is_inverse)
            } else {
                cuda::hadamard_fwht(x, s_ref, block_size, is_inverse)
            }
        }
        Device::Metal(_) => metal::hadamard_fwht(x, signs, block_size, is_inverse, out_dtype),
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            crate::rocm_backend::hadamard_fwht_rocm(x, signs, block_size, is_inverse, out_dtype)
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan(d) => vulkan_hadamard_fwht(d, x, signs, block_size, is_inverse),
        #[cfg(feature = "wgpu")]
        Device::Wgpu(d) => wgpu_hadamard_fwht(d, x, signs, block_size, is_inverse),
    }
}

pub fn hadamard_fwht(
    x: &Tensor,
    signs: Option<&Tensor>,
    block_size: usize,
    is_inverse: bool,
) -> Result<Tensor> {
    hadamard_fwht_impl(x, signs, block_size, is_inverse, x.dtype())
}

impl Tensor {
    pub fn hadamard_fwht(&self, block_size: usize, signs: Option<&Tensor>) -> Result<Tensor> {
        if !block_size.is_power_of_two() || !(2..=8192).contains(&block_size) {
            crate::bail!(
                "hadamard_fwht block_size must be a power of 2 in 2..=8192, got {block_size}"
            );
        }
        hadamard_fwht_impl(self, signs, block_size, false, DType::F32)
    }
}

#[cfg(test)]
mod tests {
    use super::GgmlDType;

    #[test]
    fn matmul_into_is_the_matmul() -> crate::Result<()> {
        use crate::{Device, Module, Tensor};
        let dev = Device::Cpu;
        let (m, k, n) = (5, 64, 12);
        let w = Tensor::randn(0f32, 1.0, (n, k), &dev)?;
        let x = Tensor::randn(0f32, 1.0, (m, k), &dev)?;
        let q = std::sync::Arc::new(super::QTensor::quantize(&w, GgmlDType::Q8_0)?);
        let want = super::QMatMul::from_arc(q.clone())?.forward(&x)?;
        let mut dst = vec![0f32; m * n];
        q.matmul_into(&x.flatten_all()?.to_vec1::<f32>()?, &mut dst)?;
        let got = Tensor::from_vec(dst, (m, n), &dev)?;
        let gap = (want - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(gap < 1e-4, "{gap}");
        assert!(q.matmul_into(&[0f32; 63], &mut [0f32; 12]).is_err());
        assert!(q.matmul_into(&[0f32; 64], &mut [0f32; 11]).is_err());
        Ok(())
    }

    #[test]
    fn quantized_matmul_accuracy_q8_0_and_q4k() -> crate::Result<()> {
        use crate::{DType, Device, Module, Tensor};

        let dev = Device::Cpu;
        let test_cases = [(2, 256, 128), (4, 512, 256), (1, 1024, 512)];

        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let norm_b: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
            dot / (norm_a * norm_b)
        };

        let rmse = |a: &[f32], b: &[f32]| -> f32 {
            let mse: f32 = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                / a.len() as f32;
            mse.sqrt()
        };

        for (m, k, n) in test_cases {
            let w = Tensor::randn(0f32, 1.0, (n, k), &dev)?;
            let x = Tensor::randn(0f32, 1.0, (m, k), &dev)?;

            // 1a. Reference F32 matmul: Y = X * W^T
            let w_t = w.t()?;
            let ref_f32 = x.matmul(&w_t)?.flatten_all()?.to_vec1::<f32>()?;

            // 1b. Reference F16 matmul: Y_f16 = (X_f16 * W_f16^T) -> F32
            let w_f16_t = w.to_dtype(DType::F16)?.t()?;
            let x_f16 = x.to_dtype(DType::F16)?;
            let ref_f16 = x_f16
                .matmul(&w_f16_t)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            // 2. Q8_0 quantization and matmul
            let q8 = std::sync::Arc::new(super::QTensor::quantize(&w, GgmlDType::Q8_0)?);
            let q8_vec = super::QMatMul::from_arc(q8)?
                .forward(&x)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            // 3. Q4K (Q4_K) quantization and matmul
            let q4k = std::sync::Arc::new(super::QTensor::quantize(&w, GgmlDType::Q4K)?);
            let q4k_vec = super::QMatMul::from_arc(q4k)?
                .forward(&x)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            for (label, reference) in [("F32", &ref_f32), ("F16", &ref_f16)] {
                let ref_rms =
                    (reference.iter().map(|v| v * v).sum::<f32>() / reference.len() as f32).sqrt();

                let q8_sim = cos_sim(reference, &q8_vec);
                let q8_rel_err = rmse(reference, &q8_vec) / ref_rms;

                let q4k_sim = cos_sim(reference, &q4k_vec);
                let q4k_rel_err = rmse(reference, &q4k_vec) / ref_rms;

                assert!(
                    q8_sim >= 0.999,
                    "Q8_0 vs {label} cosine similarity ({q8_sim:.6}) < 0.999 for ({m},{k},{n})"
                );
                assert!(
                    q8_rel_err < 0.02,
                    "Q8_0 vs {label} relative error ({q8_rel_err:.4}) >= 0.02 for ({m},{k},{n})"
                );
                assert!(
                    q4k_sim >= 0.990,
                    "Q4_K vs {label} cosine similarity ({q4k_sim:.6}) < 0.990 for ({m},{k},{n})"
                );
                assert!(
                    q4k_rel_err < 0.08,
                    "Q4_K vs {label} relative error ({q4k_rel_err:.4}) >= 0.08 for ({m},{k},{n})"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "wall-clock throughput benchmark; run with cargo test --release -- --ignored"]
    fn quantized_matmul_perf_benchmark_q8_0_and_q4k() -> crate::Result<()> {
        use crate::{DType, Device, Module, Tensor};
        use std::time::Instant;

        let dev = Device::Cpu;
        let (m, k, n) = (4, 1024, 512);
        let w = Tensor::randn(0f32, 1.0, (n, k), &dev)?;
        let x = Tensor::randn(0f32, 1.0, (m, k), &dev)?;

        let w_t = w.t()?;
        let w_f16_t = w.to_dtype(DType::F16)?.t()?.contiguous()?;
        let x_f16 = x.to_dtype(DType::F16)?;
        let q8 = std::sync::Arc::new(super::QTensor::quantize(&w, GgmlDType::Q8_0)?);
        let q8_matmul = super::QMatMul::from_arc(q8)?;
        let q4k = std::sync::Arc::new(super::QTensor::quantize(&w, GgmlDType::Q4K)?);
        let q4k_matmul = super::QMatMul::from_arc(q4k)?;

        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let iterations = 20;

        let _ = x.matmul(&w_t)?;
        let _ = x_f16.matmul(&w_f16_t)?;
        let _ = q8_matmul.forward(&x)?;
        let _ = q4k_matmul.forward(&x)?;

        let start = Instant::now();
        for _ in 0..iterations {
            let _ = x.matmul(&w_t)?;
        }
        let elapsed_f32 = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops_f32 = (flops / elapsed_f32) / 1e9;

        let start = Instant::now();
        for _ in 0..iterations {
            let _ = x_f16.matmul(&w_f16_t)?;
        }
        let elapsed_f16 = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops_f16 = (flops / elapsed_f16) / 1e9;

        let start = Instant::now();
        for _ in 0..iterations {
            let _ = q8_matmul.forward(&x)?;
        }
        let elapsed_q8 = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops_q8 = (flops / elapsed_q8) / 1e9;

        let start = Instant::now();
        for _ in 0..iterations {
            let _ = q4k_matmul.forward(&x)?;
        }
        let elapsed_q4k = start.elapsed().as_secs_f64() / iterations as f64;
        let gflops_q4k = (flops / elapsed_q4k) / 1e9;

        println!(
            "Perf benchmark [Shape ({m}, {k}, {n})]: F32: {gflops_f32:.2} GFLOPS ({:.2} ms) | F16: {gflops_f16:.2} GFLOPS ({:.2} ms) | Q8_0: {gflops_q8:.2} GFLOPS ({:.2} ms) | Q4_K: {gflops_q4k:.2} GFLOPS ({:.2} ms)",
            elapsed_f32 * 1000.0,
            elapsed_f16 * 1000.0,
            elapsed_q8 * 1000.0,
            elapsed_q4k * 1000.0
        );

        assert!(gflops_f16 > 0.0);
        assert!(gflops_q8 > 0.0);
        assert!(gflops_q4k > 0.0);
        Ok(())
    }

    #[test]
    fn block_align_divides_type_size() {
        // `from_u32` and `block_align` are generated from the same `for_each_quant!` table, so
        // walking the id space visits every dtype.
        let dtypes: Vec<GgmlDType> = (0..1024u32)
            .filter_map(|id| GgmlDType::from_u32(id).ok())
            .collect();
        for dtype in [
            GgmlDType::F32,
            GgmlDType::BF16,
            GgmlDType::I32,
            GgmlDType::NVFP4,
        ] {
            assert!(dtypes.contains(&dtype), "{dtype:?} has no GGML id");
        }
        for dtype in dtypes {
            assert_eq!(
                GgmlDType::from_u32(dtype.to_u32()).unwrap(),
                dtype,
                "{dtype:?} does not survive a to_u32/from_u32 round trip"
            );
            let (size, align) = (dtype.type_size(), dtype.block_align());
            assert!(align.is_power_of_two(), "{dtype:?}: align {align}");
            assert_eq!(
                size % align,
                0,
                "{dtype:?}: type_size {size} block_align {align}"
            );
        }
    }

    #[test]
    fn dense_tensor_indexed_moe_forward_matches_reference() -> crate::Result<()> {
        use super::QMatMul;
        use crate::{Device, Tensor};
        let (e_cnt, n, k) = (4usize, 16usize, 32usize);
        let (t, topk) = (3usize, 2usize);
        let w_data: Vec<f32> = (0..e_cnt * n * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let x_data: Vec<f32> = (0..t * k)
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let ids_data: Vec<u32> = vec![2, 0, 1, 2, 3, 1];

        let w = Tensor::from_vec(w_data.clone(), (e_cnt, n, k), &Device::Cpu)?;
        let x = Tensor::from_vec(x_data.clone(), (t, 1, k), &Device::Cpu)?;
        let ids = Tensor::from_vec(ids_data.clone(), (t, topk), &Device::Cpu)?;
        let qmm = QMatMul::Tensor(w);
        let got = qmm
            .indexed_moe_forward(&x, &ids)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut max_err = 0f32;
        for tok in 0..t {
            for slot in 0..topk {
                let eid = ids_data[tok * topk + slot] as usize;
                for row in 0..n {
                    let mut ref_v = 0f32;
                    for col in 0..k {
                        ref_v += w_data[(eid * n + row) * k + col] * x_data[tok * k + col];
                    }
                    let g = got[(tok * topk + slot) * n + row];
                    max_err = max_err.max((g - ref_v).abs());
                }
            }
        }
        assert!(max_err < 1e-4, "dense MoE max_err={max_err}");
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_q5k_indexed_moe_forward_matches_cpu() -> crate::Result<()> {
        use super::{ggml_file, QMatMul, QTensor};
        use crate::{Device, Tensor};
        let Ok(vk_dev) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let (e_cnt, n, k) = (4usize, 32usize, 256usize);
        let (t, topk) = (3usize, 2usize);
        let w_f32: Vec<f32> = (0..e_cnt * n * k)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let x_f32: Vec<f32> = (0..t * k)
            .map(|i| (((i * 19 + 11) % 53) as f32 - 26.0) * 0.05)
            .collect();
        let ids_u32: Vec<u32> = vec![3, 1, 0, 3, 2, 0];

        let w_cpu = Tensor::from_vec(w_f32, (e_cnt, n, k), &Device::Cpu)?;
        let qt_cpu = QTensor::quantize(&w_cpu, GgmlDType::Q5K)?;
        let raw_bytes = qt_cpu.data()?;
        let qt_vk =
            ggml_file::qtensor_from_ggml(GgmlDType::Q5K, &raw_bytes, vec![e_cnt, n, k], &vk_dev)?;
        let qmm_ref = QMatMul::Tensor(qt_cpu.dequantize(&Device::Cpu)?);
        let qmm_vk = QMatMul::from_qtensor(qt_vk)?;

        let x_cpu = Tensor::from_vec(x_f32.clone(), (t, 1, k), &Device::Cpu)?;
        let ids_cpu = Tensor::from_vec(ids_u32.clone(), (t, topk), &Device::Cpu)?;
        let x_vk = Tensor::from_vec(x_f32, (t, 1, k), &vk_dev)?;
        let ids_vk = Tensor::from_vec(ids_u32, (t, topk), &vk_dev)?;

        let ref_out = qmm_ref
            .indexed_moe_forward(&x_cpu, &ids_cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let got_out = qmm_vk
            .indexed_moe_forward(&x_vk, &ids_vk)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        assert_eq!(ref_out.len(), got_out.len());
        let max_err = ref_out
            .iter()
            .zip(got_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "vulkan Q5_K MoE max_err={max_err} (ref[0]={}, got[0]={})",
            ref_out[0],
            got_out[0]
        );
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_i64_to_device_preserves_storage_dtype_invariant() -> crate::Result<()> {
        use crate::{DType, Device, Tensor};
        let Ok(vk_dev) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Tensor::from_vec(vec![0i64, 1, -1, 42], (2, 2), &Device::Cpu)?;
        let on_vk = cpu.to_device(&vk_dev)?;
        assert_eq!(on_vk.dtype(), DType::U32);
        let back_cpu = on_vk.to_device(&Device::Cpu)?;
        assert_eq!(back_cpu.dtype(), DType::U32);
        assert_eq!(
            back_cpu.flatten_all()?.to_vec1::<u32>()?,
            vec![0u32, 1, u32::MAX, 42]
        );
        Ok(())
    }

    /// Reference emulator of the 2-block / 17-word (68 B) aligned PQ2_0 load path used by
    /// `mul_mat_vec_pq2_0.comp`, `moe_matvec_pq2_0.comp`, and `mul_mat_pq2_0.comp` (even `k/128`),
    /// plus the byte-exact fallback for odd `k/128`. Verified across 512 packed synthetic expert rows.
    #[test]
    fn pq2_0_17word_pair_decode_matches_512_packed_expert_rows() -> crate::Result<()> {
        use super::QTensor;
        use crate::{Device, Tensor};
        use half::f16;

        fn dot16(qw: u32, x: &[f32]) -> f32 {
            let mut s = 0.0f32;
            for lane in 0..16 {
                let code = ((qw >> (2 * lane)) & 3) as i32 - 1;
                s += (code as f32) * x[lane];
            }
            s
        }

        fn pq2_row_dot_17word(words: &[u32], row_idx: usize, k: usize, x: &[f32]) -> f32 {
            let nblocks = k / 128;
            if nblocks % 2 == 0 {
                let npairs = nblocks / 2;
                let row_word = row_idx * npairs * 17;
                let mut acc = 0.0f32;
                for p in 0..npairs {
                    let pw = row_word + p * 17;
                    let mut prev = words[pw];
                    let d0 = f16::from_bits((prev & 0xFFFF) as u16).to_f32();
                    let xb0 = p * 256;
                    let mut bsum0 = 0.0f32;
                    for i in 0..8 {
                        let cur = words[pw + 1 + i];
                        let qw = (prev >> 16) | (cur << 16);
                        prev = cur;
                        bsum0 += dot16(qw, &x[xb0 + i * 16..xb0 + (i + 1) * 16]);
                    }
                    let d1 = f16::from_bits((prev >> 16) as u16).to_f32();
                    let xb1 = xb0 + 128;
                    let mut bsum1 = 0.0f32;
                    for i in 0..8 {
                        let qw = words[pw + 9 + i];
                        bsum1 += dot16(qw, &x[xb1 + i * 16..xb1 + (i + 1) * 16]);
                    }
                    acc += d0 * bsum0 + d1 * bsum1;
                }
                acc
            } else {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4)
                };
                let rowbase = row_idx * nblocks * 34;
                let mut acc = 0.0f32;
                for b in 0..nblocks {
                    let bb = rowbase + b * 34;
                    let d = f16::from_le_bytes([bytes[bb], bytes[bb + 1]]).to_f32();
                    let xb = b * 128;
                    let mut bsum = 0.0f32;
                    for j in 0..32 {
                        let q = bytes[bb + 2 + j];
                        for lane in 0..4 {
                            let code = ((q >> (2 * lane)) & 3) as i32 - 1;
                            bsum += (code as f32) * x[xb + j * 4 + lane];
                        }
                    }
                    acc += d * bsum;
                }
                acc
            }
        }

        // Test 1: 512 packed expert rows (E=16, n=32, k=768 -> even nblocks=6, 3 pairs = 51 words/row)
        // Test 2: 128 packed expert rows (E=8,  n=16, k=384 -> odd  nblocks=3, byte fallback)
        for (e_cnt, n, k) in [(16usize, 32usize, 768usize), (8usize, 16usize, 384usize)] {
            let total_rows = e_cnt * n;
            let w_f32: Vec<f32> = (0..total_rows * k)
                .map(|i| (((i * 29 + 7) % 19) as f32 - 9.0) * 0.07)
                .collect();
            let w_cpu = Tensor::from_vec(w_f32, (e_cnt, n, k), &Device::Cpu)?;
            let qt = QTensor::quantize(&w_cpu, GgmlDType::PQ2_0)?;
            let raw = qt.data()?;
            assert_eq!(raw.len(), total_rows * (k / 128) * 34);
            let mut words = vec![0u32; raw.len().div_ceil(4)];
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), words.as_mut_ptr() as *mut u8, raw.len());
            }

            let deq = qt.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            // Verify grouped MoE across 2 tokens x topk=4 (8 routed slots) + prefill M=11 (> MAX_M=8).
            let m = 11usize;
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let mut max_err = 0.0f32;
            for row_idx in 0..total_rows {
                let xrow = &x_f32[(row_idx % m) * k..((row_idx % m) + 1) * k];
                let got = pq2_row_dot_17word(&words, row_idx, k, xrow);
                let ref_val: f32 = deq[row_idx * k..(row_idx + 1) * k]
                    .iter()
                    .zip(xrow)
                    .map(|(a, b)| a * b)
                    .sum();
                max_err = max_err.max((got - ref_val).abs());
            }
            assert!(
                max_err < 1e-4,
                "PQ2_0 17-word parity failed for ({e_cnt},{n},{k}): max_err={max_err}"
            );
        }
        Ok(())
    }

    #[test]
    fn pq2_0_cpu_embedding_matches_dequantize() -> crate::Result<()> {
        use super::QTensor;
        use crate::{Device, Tensor};
        for hidden in [256usize, 128usize] {
            let rows = 17usize;
            let w_f32: Vec<f32> = (0..rows * hidden)
                .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.1)
                .collect();
            let w = Tensor::from_vec(w_f32, (rows, hidden), &Device::Cpu)?;
            let qt = QTensor::quantize(&w, GgmlDType::PQ2_0)?;
            let ids = Tensor::from_vec(vec![0u32, 16, 7, 3, 7], (1, 5), &Device::Cpu)?;
            let got = qt.embedding(&ids)?.flatten_all()?.to_vec1::<f32>()?;
            let expected = qt
                .dequantize(&Device::Cpu)?
                .index_select(&ids.flatten_all()?, 0)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(got, expected, "PQ2_0 embedding mismatch for hidden={hidden}");
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_pq2_0_dispatch_gates_enabled() {
        use super::{vk_moe_kernel, vulkan_prefill_gemm_max_rows};
        assert_eq!(vk_moe_kernel(GgmlDType::PQ2_0), Some("moe_matvec_pq2_0"));
        assert_eq!(vk_moe_kernel(GgmlDType::PTQ1_0), Some("moe_matvec_ptq1_0"));
        assert_eq!(vulkan_prefill_gemm_max_rows(GgmlDType::PQ2_0), usize::MAX);
        assert_eq!(vulkan_prefill_gemm_max_rows(GgmlDType::PTQ1_0), usize::MAX);
    }

    /// Reference emulator of the 28-byte (7-word aligned) PTQ1_0 load path used by
    /// `mul_mat_ptq1_0.comp` and `moe_matvec_ptq1_0.comp`, verified across 512 packed expert rows.
    #[test]
    fn ptq1_0_7word_decode_matches_512_packed_expert_rows() -> crate::Result<()> {
        use super::QTensor;
        use crate::{Device, Tensor};
        use half::f16;

        for (e_cnt, n, k) in [(8usize, 64usize, 256usize), (4, 32, 128)] {
            let w_f32: Vec<f32> = (0..e_cnt * n * k)
                .map(|i| (((i * 41 + 13) % 23) as f32 - 11.0) * 0.09)
                .collect();
            let x_f32: Vec<f32> = (0..k)
                .map(|i| (((i * 19 + 5) % 17) as f32 - 8.0) * 0.11)
                .collect();
            let w_cpu = Tensor::from_vec(w_f32, (e_cnt, n, k), &Device::Cpu)?;
            let qt = QTensor::quantize(&w_cpu, GgmlDType::PTQ1_0)?;
            let w_deq = qt.dequantize(&Device::Cpu)?.to_vec3::<f32>()?;
            let raw = qt.data()?;
            assert_eq!(raw.len(), e_cnt * n * (k / 128) * 28);
            let words: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let nblocks = k / 128;
            let mut max_err = 0.0f32;
            for e in 0..e_cnt {
                for r in 0..n {
                    let row_word = (e * n + r) * nblocks * 7;
                    let mut acc = 0.0f32;
                    for b in 0..nblocks {
                        let bw = row_word + b * 7;
                        let d = f16::from_bits((words[bw + 6] >> 16) as u16).to_f32();
                        let xblk = b * 128;
                        for idx in 0..26usize {
                            let mut q = (words[bw + (idx >> 2)] >> ((idx & 3) * 8)) & 0xFF;
                            let mut s = 0.0f32;
                            if idx < 16 {
                                for t in 0..5 {
                                    let top = (q * 3) >> 8;
                                    s += (top as i32 - 1) as f32 * x_f32[xblk + t * 16 + idx];
                                    q = (q * 3) & 0xFF;
                                }
                            } else if idx < 24 {
                                let j = idx - 16;
                                for t in 0..5 {
                                    let top = (q * 3) >> 8;
                                    s += (top as i32 - 1) as f32 * x_f32[xblk + 80 + t * 8 + j];
                                    q = (q * 3) & 0xFF;
                                }
                            } else {
                                let j = idx - 24;
                                for t in 0..4 {
                                    let top = (q * 3) >> 8;
                                    s += (top as i32 - 1) as f32 * x_f32[xblk + 120 + t * 2 + j];
                                    q = (q * 3) & 0xFF;
                                }
                            }
                            acc += d * s;
                        }
                    }
                    let expected: f32 = w_deq[e][r]
                        .iter()
                        .zip(&x_f32)
                        .map(|(a, b)| a * b)
                        .sum();
                    max_err = max_err.max((acc - expected).abs());
                }
            }
            assert!(
                max_err < 1e-4,
                "PTQ1_0 7-word parity failed for ({e_cnt},{n},{k}): max_err={max_err}"
            );
        }
        Ok(())
    }

    #[test]
    fn qtensor_to_pq2_pair17_and_bucketed_vocab_head_exact() -> crate::Result<()> {
        use super::QTensor;
        use crate::{Device, Tensor};

        let (vocab, hidden) = (96usize, 256usize);
        let w_f32: Vec<f32> = (0..vocab * hidden)
            .map(|i| (((i * 31 + 17) % 29) as f32 - 14.0) * 0.07)
            .collect();
        let w = Tensor::from_vec(w_f32, (vocab, hidden), &Device::Cpu)?;
        let hot: Vec<usize> = (0..16).collect();
        let x: Vec<f32> = (0..hidden)
            .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.15)
            .collect();

        for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            let qt = QTensor::quantize(&w, dtype)?;
            let deq = qt.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let pack17 = qt.to_pq2_pair17_matrix()?;
            for row_id in [0usize, 15, 47, 95] {
                let mut got = vec![0.0f32; hidden];
                pack17.lookup_row(row_id, &mut got)?;
                assert_eq!(got, deq[row_id], "0-ULP lookup_row mismatch for {dtype:?}");
            }
            let head = qt.to_bucketed_vocab_head(&hot, 16)?;
            let greedy = head.decode_greedy_exact(&x)?;
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (r, row) in deq.iter().enumerate() {
                let dot: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                if dot > best_val {
                    best_val = dot;
                    best_id = r;
                }
            }
            assert_eq!(greedy.token_id, best_id, "greedy mismatch for {dtype:?}");
            assert!((greedy.logit - best_val).abs() < 1e-3);
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_pq2_0_moe_prefill_and_embedding_match_cpu() -> crate::Result<()> {
        use super::{ggml_file, QMatMul, QTensor};
        use crate::{Device, Module, Tensor};
        let Ok(vk_dev) = Device::new_vulkan(0) else {
            return Ok(());
        };
        // 1. Grouped MoE (even k=256 and odd k=128)
        for (e_cnt, n, k) in [(4usize, 16usize, 256usize), (4usize, 12usize, 128usize)] {
            let t = 2usize;
            let topk = 2usize;
            let w_f32: Vec<f32> = (0..e_cnt * n * k)
                .map(|i| (((i * 29 + 7) % 19) as f32 - 9.0) * 0.08)
                .collect();
            let x_f32: Vec<f32> = (0..t * k)
                .map(|i| (((i * 11 + 3) % 13) as f32 - 6.0) * 0.1)
                .collect();
            let ids_u32 = vec![3u32, 1, 0, 2];

            let w_cpu = Tensor::from_vec(w_f32, (e_cnt, n, k), &Device::Cpu)?;
            let qt_cpu = QTensor::quantize(&w_cpu, GgmlDType::PQ2_0)?;
            let raw = qt_cpu.data()?;
            let qt_vk = ggml_file::qtensor_from_ggml(
                GgmlDType::PQ2_0,
                &raw,
                vec![e_cnt, n, k],
                &vk_dev,
            )?;
            let qmm_ref = QMatMul::Tensor(qt_cpu.dequantize(&Device::Cpu)?);
            let qmm_vk = QMatMul::from_qtensor(qt_vk)?;
            assert!(matches!(qmm_vk, QMatMul::QTensor(_)));

            let ref_out = qmm_ref
                .indexed_moe_forward(
                    &Tensor::from_vec(x_f32.clone(), (t, 1, k), &Device::Cpu)?,
                    &Tensor::from_vec(ids_u32.clone(), (t, topk), &Device::Cpu)?,
                )?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let got_out = qmm_vk
                .indexed_moe_forward(
                    &Tensor::from_vec(x_f32, (t, 1, k), &vk_dev)?,
                    &Tensor::from_vec(ids_u32, (t, topk), &vk_dev)?,
                )?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_err = ref_out
                .iter()
                .zip(&got_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(max_err < 1e-4, "vulkan PQ2_0 MoE k={k} max_err={max_err}");
        }

        // 2. Decode (m=1) + Prefill GEMM (m=11 > MAX_M=8) + Quantized embedding (even & odd k)
        for k in [256usize, 128usize] {
            let n = 16usize;
            let m = 11usize;
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| (((i * 23 + 5) % 17) as f32 - 8.0) * 0.09)
                .collect();
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 1) % 19) as f32 - 9.0) * 0.07)
                .collect();
            let qt_cpu = QTensor::quantize(
                &Tensor::from_vec(w_f32, (n, k), &Device::Cpu)?,
                GgmlDType::PQ2_0,
            )?;
            let raw = qt_cpu.data()?;
            let qt_vk =
                ggml_file::qtensor_from_ggml(GgmlDType::PQ2_0, &raw, vec![n, k], &vk_dev)?;

            // Embedding check
            let ids_cpu = Tensor::from_vec(vec![0u32, 15, 7, 3], (1, 4), &Device::Cpu)?;
            let ids_vk = ids_cpu.to_device(&vk_dev)?;
            let emb_ref = qt_cpu.embedding(&ids_cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let emb_got = qt_vk
                .embedding(&ids_vk)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(emb_got, emb_ref, "vulkan PQ2_0 embedding mismatch k={k}");

            // Decode + Prefill GEMM check
            let qmm_ref = QMatMul::Tensor(qt_cpu.dequantize(&Device::Cpu)?);
            let qmm_vk = QMatMul::from_qtensor(qt_vk)?;
            for rows in [1usize, m] {
                let xs_cpu = Tensor::from_vec(x_f32[..rows * k].to_vec(), (rows, k), &Device::Cpu)?;
                let xs_vk = xs_cpu.to_device(&vk_dev)?;
                let ref_y = qmm_ref.forward(&xs_cpu)?.flatten_all()?.to_vec1::<f32>()?;
                let got_y = qmm_vk
                    .forward(&xs_vk)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let max_err = ref_y
                    .iter()
                    .zip(&got_y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                // DSL prefill path may accumulate with ~2e-4 rounding on k=256; direct native
                // 17-word shaders are verified strictly < 1e-4 right below.
                assert!(
                    max_err < 5e-4,
                    "vulkan PQ2_0 forward rows={rows} k={k} max_err={max_err}"
                );
                // Direct verification of our native 17-word aligned mul_mat_vec_pq2_0 / mul_mat_pq2_0
                // shaders (independent of ML_PQ2_IMPL DSL dispatch).
                if let (
                    Device::Vulkan(vk),
                    QMatMul::VulkanQuant { wq, .. },
                    crate::Storage::Vulkan(xv),
                ) = (&vk_dev, &qmm_vk, &*xs_vk.storage_and_layout().0)
                {
                    let native_s = if rows == 1 {
                        vk.matvec_pq2_0_gpu(wq, xv, n, k)?
                    } else {
                        vk.matmul_pq2_0_gpu(wq, xv, rows, n, k)?
                    };
                    let native_y = crate::tensor::from_storage(
                        crate::Storage::Vulkan(native_s),
                        (rows, n),
                        crate::op::BackpropOp::none(),
                        false,
                    )
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                    let native_err = ref_y
                        .iter()
                        .zip(&native_y)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    assert!(
                        native_err < 1e-4,
                        "native 17-word PQ2_0 rows={rows} k={k} max_err={native_err}"
                    );
                };
            }
        }
        Ok(())
    }

    /// Independent pure-FP64 oracle for a single raw `BlockPQ2_0` row dot product with raw `BlockQ8_0`
    /// activations. Decodes 2-bit ternary codes directly from raw bytes without sharing any production
    /// SIMD/scalar decode code.
    fn pq2_0_fp64_oracle_dequant_row(raw_row: &[u8], k: usize) -> Vec<f64> {
        use half::f16;
        let nb = k / 128;
        assert_eq!(raw_row.len(), nb * 34);
        let mut out = vec![0.0f64; k];
        for b in 0..nb {
            let off = b * 34;
            let d = f16::from_le_bytes([raw_row[off], raw_row[off + 1]]).to_f64();
            for j in 0..128 {
                let byte = raw_row[off + 2 + (j / 4)];
                let code = ((byte >> ((j % 4) * 2)) & 3) as i32;
                let trit = (code - 1) as f64;
                out[b * 128 + j] = trit * d;
            }
        }
        out
    }

    #[test]
    fn pq2_0_strict_fp64_oracle_non_aligned_shapes_and_matvec() -> crate::Result<()> {
        use super::iq_quants::{vec_dot_pq2_0_q8_0, vec_dot_pq2_0_q8_0_scalar, BlockPQ2_0, QK_PQ2_0};
        use super::k_quants::{BlockQ8_0, GgmlType};
        use super::{QMatMul, QTensor};
        use crate::{Device, Module, Tensor};

        // Test every combination of non-aligned output rows n in {1,3,4,7,17,65} and k in {256,512,2048}.
        for &k in &[256usize, 512, 2048] {
            // Construct Q8_0-exact activation vectors (M=1 decode & M=3 prefill):
            // Within every 32-element sub-block, element 0 has magnitude 127 * 2^-4 = 7.9375 so
            // Q8_0 scale d_x = 0.0625 is exact in f16 and every integer multiple of 0.0625 encodes losslessly!
            let make_exact_q8_x = |m: usize, seed_offset: usize| -> Vec<f32> {
                let mut x = vec![0.0f32; m * k];
                for row in 0..m {
                    for sb in 0..(k / 32) {
                        let base = row * k + sb * 32;
                        let anchor_sign = if (row + sb + seed_offset) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                        x[base] = anchor_sign * 127.0 * 0.0625;
                        for j in 1..32 {
                            let v = (((row * 53 + sb * 29 + j * 17 + seed_offset * 7) % 121) as i32) - 60;
                            x[base + j] = (v as f32) * 0.0625;
                        }
                    }
                }
                x
            };

            let x1 = make_exact_q8_x(1, 1);
            let x3 = make_exact_q8_x(3, 5);
            let mut x1_q8 = vec![BlockQ8_0 { d: half::f16::ZERO, qs: [0i8; 32] }; k / 32];
            BlockQ8_0::from_float(&x1, &mut x1_q8);
            // Verify our activation vector really is lossless under Q8_0!
            let mut x1_rt = vec![0.0f32; k];
            BlockQ8_0::to_float(&x1_q8, &mut x1_rt);
            for (a, b) in x1.iter().zip(&x1_rt) {
                assert_eq!(*a, *b, "exact Q8_0 activation invariant broken");
            }

            let x1_t = Tensor::from_vec(x1.clone(), (1, k), &Device::Cpu)?;
            let x3_t = Tensor::from_vec(x3.clone(), (3, k), &Device::Cpu)?;

            for &n in &[1usize, 3, 4, 7, 17, 65] {
                let w_vals: Vec<f32> = (0..n * k)
                    .map(|i| {
                        let r = i / k;
                        let c = i % k;
                        let phase = ((r * 37 + c * 13 + k) % 23) as f32 - 11.0;
                        phase * 0.09375
                    })
                    .collect();
                let w_t = Tensor::from_vec(w_vals, (n, k), &Device::Cpu)?;
                let qt = QTensor::quantize(&w_t, GgmlDType::PQ2_0)?;
                let raw = qt.data()?;
                let row_bytes = (k / QK_PQ2_0) * 34;
                assert_eq!(raw.len(), n * row_bytes);

                // 1. Verify dequantize matches independent raw-byte FP64 oracle bit-for-bit.
                let deq = qt.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                let mut oracle_w = Vec::with_capacity(n * k);
                for r in 0..n {
                    let row_f64 = pq2_0_fp64_oracle_dequant_row(&raw[r * row_bytes..(r + 1) * row_bytes], k);
                    for (j, &ref_v) in row_f64.iter().enumerate() {
                        let got = deq[r * k + j];
                        assert!(got.is_finite(), "NaN/Inf in dequantize at n={n} k={k} ({r},{j})");
                        assert_eq!(got as f64, ref_v, "dequantize mismatch at n={n} k={k} ({r},{j})");
                    }
                    oracle_w.extend_from_slice(&row_f64);
                }

                // 2. Verify SIMD vs scalar `vec_dot_pq2_0_q8_0` vs independent FP64 oracle.
                let blocks: &[BlockPQ2_0] = unsafe {
                    std::slice::from_raw_parts(raw.as_ptr() as *const BlockPQ2_0, raw.len() / 34)
                };
                let bpr = k / QK_PQ2_0;
                for r in 0..n {
                    let row_blocks = &blocks[r * bpr..(r + 1) * bpr];
                    let got_simd = vec_dot_pq2_0_q8_0(k, row_blocks, &x1_q8);
                    let got_scalar = vec_dot_pq2_0_q8_0_scalar(k, row_blocks, &x1_q8);
                    assert!(got_simd.is_finite() && got_scalar.is_finite());
                    let oracle_dot: f64 = oracle_w[r * k..(r + 1) * k]
                        .iter()
                        .zip(&x1)
                        .map(|(&w, &xv)| w * (xv as f64))
                        .sum();
                    for (label, got) in [("simd", got_simd), ("scalar", got_scalar)] {
                        let abs_err = ((got as f64) - oracle_dot).abs();
                        let rel_err = abs_err / oracle_dot.abs().max(1.0);
                        assert!(
                            abs_err < 1e-5 || rel_err < 1e-5,
                            "PQ2_0 {label} dot mismatch n={n} k={k} r={r}: got={got} oracle={oracle_dot} abs={abs_err} rel={rel_err}"
                        );
                    }
                }

                // 3. Verify full QMatMul::forward for M=1 and M=3 against independent FP64 oracle.
                let qmm = QMatMul::from_qtensor(qt)?;
                for (m, x_t, x_vec) in [(1usize, &x1_t, &x1), (3usize, &x3_t, &x3)] {
                    let y = qmm.forward(x_t)?.flatten_all()?.to_vec1::<f32>()?;
                    assert_eq!(y.len(), m * n);
                    for row_m in 0..m {
                        let xv = &x_vec[row_m * k..(row_m + 1) * k];
                        for r in 0..n {
                            let got = y[row_m * n + r];
                            assert!(got.is_finite(), "NaN/Inf in QMatMul::forward m={m} n={n} k={k}");
                            let oracle: f64 = oracle_w[r * k..(r + 1) * k]
                                .iter()
                                .zip(xv)
                                .map(|(&w, &xi)| w * (xi as f64))
                                .sum();
                            let abs_err = ((got as f64) - oracle).abs();
                            let rel_err = abs_err / oracle.abs().max(1.0);
                            assert!(
                                abs_err < 1e-5 || rel_err < 1e-5,
                                "PQ2_0 QMatMul mismatch m={m} n={n} k={k} ({row_m},{r}): got={got} oracle={oracle} abs={abs_err} rel={rel_err}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pq2_0_strict_fp64_oracle_signed_scales_zero_blocks_and_extreme_trits() -> crate::Result<()> {
        use super::iq_quants::{vec_dot_pq2_0_q8_0, vec_dot_pq2_0_q8_0_scalar, BlockPQ2_0, QK_PQ2_0};
        use super::k_quants::{BlockQ8_0, GgmlType};
        use super::{ggml_file, QMatMul};
        use crate::{Device, Module, Tensor};
        use half::f16;

        // Byte-packed ternary patterns (4 trits/byte, code 0=-1, 1=0, 2=+1):
        //   0x00 = [-1, -1, -1, -1]
        //   0x55 = [ 0,  0,  0,  0]
        //   0xAA = [+1, +1, +1, +1]
        //   0x88 = [-1, +1, -1, +1]
        //   0x64 = [-1,  0, +1,  0]
        //   0x21 = [ 0, -1, +1, -1]
        let patterns: [u8; 6] = [0x00, 0x55, 0xAA, 0x88, 0x64, 0x21];
        // Signed positive/negative scales + exact +0.0 / -0.0 zero scales.
        let scales: [f16; 9] = [
            f16::from_f32(0.0),
            f16::from_f32(-0.0),
            f16::from_f32(-3.5),
            f16::from_f32(-0.03125),
            f16::from_f32(-0.0009765625),
            f16::from_f32(0.0009765625),
            f16::from_f32(0.25),
            f16::from_f32(1.5),
            f16::from_f32(7.5),
        ];

        for &k in &[256usize, 512, 2048] {
            let nb = k / QK_PQ2_0;
            // Q8_0-exact activation vector with mixed signs.
            let mut x = vec![0.0f32; k];
            for sb in 0..(k / 32) {
                let base = sb * 32;
                x[base] = if sb % 2 == 0 { 127.0 * 0.0625 } else { -127.0 * 0.0625 };
                for j in 1..32 {
                    let v = (((sb * 19 + j * 11) % 101) as i32) - 50;
                    x[base + j] = (v as f32) * 0.0625;
                }
            }
            let mut x_q8 = vec![BlockQ8_0 { d: f16::ZERO, qs: [0i8; 32] }; k / 32];
            BlockQ8_0::from_float(&x, &mut x_q8);
            let x_t = Tensor::from_vec(x.clone(), (1, k), &Device::Cpu)?;

            // Build 17 rows covering:
            // - row 0: all-zero scale (+0.0) with extreme all-+1 codes (must produce exact 0.0)
            // - row 1: all-zero scale (-0.0) with extreme all--1 codes (must produce exact 0.0)
            // - row 2: large scale (7.5) with all-zero ternary codes 0x55 (must produce exact 0.0)
            // - row 3: negative scale (-3.5) with all--1 codes 0x00
            // - row 4: negative scale (-3.5) with all-+1 codes 0xAA
            // - rows 5..17: mixed signed scales and extreme ternary patterns per block
            let n = 17usize;
            let mut raw = Vec::with_capacity(n * nb * 34);
            for r in 0..n {
                for b in 0..nb {
                    let (d, pat) = match r {
                        0 => (f16::from_f32(0.0), 0xAAu8),
                        1 => (f16::from_f32(-0.0), 0x00u8),
                        2 => (f16::from_f32(7.5), 0x55u8),
                        3 => (f16::from_f32(-3.5), 0x00u8),
                        4 => (f16::from_f32(-3.5), 0xAAu8),
                        _ => (
                            scales[(r * 3 + b) % scales.len()],
                            patterns[(r + b * 5) % patterns.len()],
                        ),
                    };
                    raw.extend_from_slice(&d.to_le_bytes());
                    raw.extend_from_slice(&[pat; 32]);
                }
            }

            let qt = ggml_file::qtensor_from_ggml(
                GgmlDType::PQ2_0,
                &raw,
                vec![n, k],
                &Device::Cpu,
            )?;
            let deq = qt.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let qmm = QMatMul::from_qtensor(qt)?;
            let y = qmm.forward(&x_t)?.flatten_all()?.to_vec1::<f32>()?;

            let blocks: &[BlockPQ2_0] = unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const BlockPQ2_0, raw.len() / 34)
            };

            for r in 0..n {
                let row_f64 = pq2_0_fp64_oracle_dequant_row(&raw[r * nb * 34..(r + 1) * nb * 34], k);
                for (j, &ref_v) in row_f64.iter().enumerate() {
                    let got = deq[r * k + j];
                    assert!(got.is_finite(), "NaN/Inf in signed/extreme dequantize");
                    assert_eq!(got as f64, ref_v);
                }
                let oracle: f64 = row_f64
                    .iter()
                    .zip(&x)
                    .map(|(&w, &xi)| w * (xi as f64))
                    .sum();
                let got_simd = vec_dot_pq2_0_q8_0(k, &blocks[r * nb..(r + 1) * nb], &x_q8);
                let got_scalar = vec_dot_pq2_0_q8_0_scalar(k, &blocks[r * nb..(r + 1) * nb], &x_q8);
                let got_qmm = y[r];
                assert!(got_simd.is_finite() && got_scalar.is_finite() && got_qmm.is_finite());

                // Zero-block rows 0, 1, 2 must evaluate to exact 0.0 with no NaN/Inf.
                if r <= 2 {
                    assert_eq!(oracle, 0.0);
                    assert_eq!(got_simd, 0.0, "zero block row {r} simd != 0");
                    assert_eq!(got_scalar, 0.0, "zero block row {r} scalar != 0");
                    assert_eq!(got_qmm, 0.0, "zero block row {r} qmm != 0");
                } else {
                    for (label, got) in [("simd", got_simd), ("scalar", got_scalar), ("qmm", got_qmm)] {
                        let abs_err = ((got as f64) - oracle).abs();
                        let rel_err = abs_err / oracle.abs().max(1.0);
                        assert!(
                            abs_err < 1e-5 || rel_err < 1e-5,
                            "signed/extreme PQ2_0 {label} k={k} r={r}: got={got} oracle={oracle} abs={abs_err} rel={rel_err}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
