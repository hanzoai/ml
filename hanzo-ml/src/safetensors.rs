//! Module to load `safetensor` files into CPU/GPU memory.
//!
//! There are multiple ways to load tensors from safetensor files:
//! - `load` function for loading directly into memory and returning a HashMap of tensors
//! - `MmapedSafetensors` for memory mapping files and avoiding full allocation
//! - `SliceSafetensors` for working with in-memory buffers
//! - `BufferedSafetensors` for owning a buffer of data
//!
//! Tensors can also be serialized to safetensor format using the `save` function or
//! `Tensor::save_safetensors` method.
//!
use crate::op::BackpropOp;
use crate::storage::{Storage, StorageRef};
use crate::tensor::from_storage;
use crate::{DType, Device, Error, Result, Tensor, WithDType};
use safetensors::tensor as st;
use safetensors::tensor::SafeTensors;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

impl From<DType> for st::Dtype {
    fn from(value: DType) -> Self {
        match value {
            DType::U8 => st::Dtype::U8,
            DType::U32 => st::Dtype::U32,
            DType::I16 => st::Dtype::I16,
            DType::I32 => st::Dtype::I32,
            DType::I64 => st::Dtype::I64,
            DType::BF16 => st::Dtype::BF16,
            DType::F16 => st::Dtype::F16,
            DType::F32 => st::Dtype::F32,
            DType::F64 => st::Dtype::F64,
            DType::F8E4M3 => st::Dtype::F8_E4M3,
            DType::F6E2M3 => st::Dtype::F6_E2M3,
            DType::F6E3M2 => st::Dtype::F6_E3M2,
            DType::F4 => st::Dtype::F4,
            DType::F8E8M0 => st::Dtype::F8_E8M0,
        }
    }
}

impl TryFrom<st::Dtype> for DType {
    type Error = Error;
    fn try_from(value: st::Dtype) -> Result<Self> {
        match value {
            st::Dtype::U8 => Ok(DType::U8),
            st::Dtype::U32 => Ok(DType::U32),
            st::Dtype::I16 => Ok(DType::I16),
            st::Dtype::I32 => Ok(DType::I32),
            st::Dtype::I64 => Ok(DType::I64),
            st::Dtype::BF16 => Ok(DType::BF16),
            st::Dtype::F16 => Ok(DType::F16),
            st::Dtype::F32 => Ok(DType::F32),
            st::Dtype::F64 => Ok(DType::F64),
            st::Dtype::F8_E4M3 => Ok(DType::F8E4M3),
            st::Dtype::F6_E2M3 => Ok(DType::F6E2M3),
            st::Dtype::F6_E3M2 => Ok(DType::F6E3M2),
            st::Dtype::F4 => Ok(DType::F4),
            st::Dtype::F8_E8M0 => Ok(DType::F8E8M0),
            dtype => Err(Error::UnsupportedSafeTensorDtype(dtype)),
        }
    }
}

impl st::View for Tensor {
    fn dtype(&self) -> st::Dtype {
        self.dtype().into()
    }
    fn shape(&self) -> &[usize] {
        self.shape().dims()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        match convert_back(self) {
            Ok(data) => Cow::Owned(data),
            Err(e) => panic!("failed to convert tensor data for safetensors view: {e}"),
        }
    }

    fn data_len(&self) -> usize {
        let bytes_per_element = self.dtype().size_in_bytes();
        if bytes_per_element == 0 {
            let st_dtype: st::Dtype = self.dtype().into();
            return (self.shape().elem_count() * st_dtype.bitsize()).div_ceil(8);
        }
        let n: usize = self.shape().elem_count();
        n * bytes_per_element
    }
}

impl st::View for &Tensor {
    fn dtype(&self) -> st::Dtype {
        (*self).dtype().into()
    }
    fn shape(&self) -> &[usize] {
        self.dims()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        match convert_back(self) {
            Ok(data) => Cow::Owned(data),
            Err(e) => panic!("failed to convert tensor data for safetensors view: {e}"),
        }
    }

    fn data_len(&self) -> usize {
        let bytes_per_element = (*self).dtype().size_in_bytes();
        if bytes_per_element == 0 {
            let st_dtype: st::Dtype = (*self).dtype().into();
            return (self.dims().iter().product::<usize>() * st_dtype.bitsize()).div_ceil(8);
        }
        let n: usize = self.dims().iter().product();
        n * bytes_per_element
    }
}

fn repack_sub_byte(
    bytes: &[u8],
    start_offset: usize,
    elem_count: usize,
    bits_per_elem: usize,
) -> Vec<u8> {
    let total_bits = elem_count * bits_per_elem;
    let total_bytes = total_bits.div_ceil(8);
    let mut out = vec![0u8; total_bytes];
    let start_bit = start_offset * bits_per_elem;
    for i in 0..total_bits {
        let src_bit = start_bit + i;
        if src_bit / 8 < bytes.len() {
            let src_byte = bytes[src_bit / 8];
            let bit_val = (src_byte >> (src_bit % 8)) & 1;
            out[i / 8] |= bit_val << (i % 8);
        }
    }
    out
}

/// A view of a tensor suitable for zero-copy serialization with `safetensors`.
///
/// For contiguous CPU tensors, `TensorView` holds a read lock guard on the underlying
/// storage and borrows the raw bytes directly without any intermediate memory allocation
/// or data copies. For non-contiguous or device-backed tensors, it falls back to an
/// owned contiguous buffer.
pub enum TensorView<'a> {
    Cpu {
        guard: StorageRef<'a>,
        shape: &'a [usize],
        dtype: st::Dtype,
        start_byte: usize,
        byte_len: usize,
    },
    Fallback {
        data: Vec<u8>,
        shape: &'a [usize],
        dtype: st::Dtype,
    },
}

impl<'a> TensorView<'a> {
    /// Create a `TensorView` from a `Tensor`.
    ///
    /// If the tensor is contiguous and on CPU, this borrows the underlying buffer directly
    /// without making any copy.
    pub fn from_tensor(tensor: &'a Tensor) -> Result<Self> {
        let dtype: st::Dtype = tensor.dtype().into();
        let shape = tensor.dims();
        if tensor.device().is_cpu() && tensor.is_contiguous() {
            let guard = tensor.storage();
            if let Storage::Cpu(cpu_storage) = &*guard {
                let bytes = cpu_storage.as_bytes();
                let elem_size = tensor.dtype().size_in_bytes();
                if elem_size == 0 {
                    let bits_per_elem = dtype.bitsize();
                    let start_bit = tensor.layout().start_offset() * bits_per_elem;
                    let bit_len = tensor.elem_count() * bits_per_elem;
                    let byte_len = bit_len.div_ceil(8);
                    if start_bit.is_multiple_of(8) {
                        let start_byte = start_bit / 8;
                        if start_byte + byte_len <= bytes.len() {
                            return Ok(TensorView::Cpu {
                                guard,
                                shape,
                                dtype,
                                start_byte,
                                byte_len,
                            });
                        }
                    } else {
                        let data = repack_sub_byte(
                            bytes,
                            tensor.layout().start_offset(),
                            tensor.elem_count(),
                            bits_per_elem,
                        );
                        return Ok(TensorView::Fallback { data, shape, dtype });
                    }
                } else {
                    let start_offset = tensor.layout().start_offset();
                    let elem_count = tensor.elem_count();
                    let start_byte = start_offset * elem_size;
                    let byte_len = elem_count * elem_size;
                    if start_byte + byte_len <= bytes.len() {
                        return Ok(TensorView::Cpu {
                            guard,
                            shape,
                            dtype,
                            start_byte,
                            byte_len,
                        });
                    }
                }
            }
        }
        let data = convert_back(tensor)?;
        Ok(TensorView::Fallback { data, shape, dtype })
    }

    pub fn dtype(&self) -> st::Dtype {
        match self {
            Self::Cpu { dtype, .. } => *dtype,
            Self::Fallback { dtype, .. } => *dtype,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Cpu { shape, .. } => shape,
            Self::Fallback { shape, .. } => shape,
        }
    }

    pub fn is_borrowed(&self) -> bool {
        matches!(self, Self::Cpu { .. })
    }

    pub fn data_len(&self) -> usize {
        match self {
            Self::Cpu { byte_len, .. } => *byte_len,
            Self::Fallback { data, .. } => data.len(),
        }
    }

    pub fn data(&self) -> &[u8] {
        match self {
            Self::Cpu {
                guard,
                start_byte,
                byte_len,
                ..
            } => {
                if let Storage::Cpu(cpu_storage) = &**guard {
                    let bytes = cpu_storage.as_bytes();
                    &bytes[*start_byte..*start_byte + *byte_len]
                } else {
                    &[]
                }
            }
            Self::Fallback { data, .. } => data.as_slice(),
        }
    }
}

impl<'a> st::View for TensorView<'a> {
    fn dtype(&self) -> st::Dtype {
        TensorView::dtype(self)
    }

    fn shape(&self) -> &[usize] {
        TensorView::shape(self)
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(TensorView::data(self))
    }

    fn data_len(&self) -> usize {
        TensorView::data_len(self)
    }
}

impl<'a> st::View for &TensorView<'a> {
    fn dtype(&self) -> st::Dtype {
        (*self).dtype()
    }

    fn shape(&self) -> &[usize] {
        (*self).shape()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed((*self).data())
    }

    fn data_len(&self) -> usize {
        (*self).data_len()
    }
}

impl Tensor {
    pub fn save_safetensors<P: AsRef<Path>>(&self, name: &str, filename: P) -> Result<()> {
        let view = TensorView::from_tensor(self)?;
        let data = [(name, view)];
        Ok(st::serialize_to_file(data, None, filename.as_ref())?)
    }

    pub fn to_safetensors_view(&self) -> Result<TensorView<'_>> {
        TensorView::from_tensor(self)
    }
}

fn convert_slice<T: WithDType>(data: &[u8], shape: &[usize], device: &Device) -> Result<Tensor> {
    let size_in_bytes = T::DTYPE.size_in_bytes();
    let elem_count = data.len() / size_in_bytes;
    if (data.as_ptr() as usize).is_multiple_of(size_in_bytes) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        let data: &[T] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, elem_count) };
        Tensor::from_slice(data, shape, device)
    } else {
        // XXX: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        let mut c: Vec<T> = Vec::with_capacity(elem_count);
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_mut_ptr() as *mut u8, data.len());
            c.set_len(elem_count)
        }
        Tensor::from_slice(&c, shape, device)
    }
}

fn convert_slice_with_cast<T: Sized + Copy, U: WithDType, F: Fn(T) -> Result<U>>(
    data: &[u8],
    shape: &[usize],
    device: &Device,
    conv: F,
) -> Result<Tensor> {
    let size_in_bytes = std::mem::size_of::<T>();
    let elem_count = data.len() / size_in_bytes;
    if (data.as_ptr() as usize).is_multiple_of(size_in_bytes) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        let data: &[T] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, elem_count) };
        let data = data.iter().map(|t| conv(*t)).collect::<Result<Vec<_>>>()?;
        Tensor::from_vec(data, shape, device)
    } else {
        // XXX: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        let mut c: Vec<T> = Vec::with_capacity(elem_count);
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_mut_ptr() as *mut u8, data.len());
            c.set_len(elem_count)
        }
        let c = c.into_iter().map(conv).collect::<Result<Vec<_>>>()?;
        Tensor::from_vec(c, shape, device)
    }
}

fn convert_with_cast_<T: Sized + Copy, U: WithDType, F: Fn(T) -> Result<U>>(
    view: &st::TensorView<'_>,
    device: &Device,
    conv: F,
) -> Result<Tensor> {
    convert_slice_with_cast::<T, U, F>(view.data(), view.shape(), device, conv)
}

fn convert_<T: WithDType>(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    convert_slice::<T>(view.data(), view.shape(), device)
}

fn convert_back_<T: WithDType>(mut vs: Vec<T>) -> Vec<u8> {
    let size_in_bytes = T::DTYPE.size_in_bytes();
    let length = vs.len() * size_in_bytes;
    let capacity = vs.capacity() * size_in_bytes;
    let ptr = vs.as_mut_ptr() as *mut u8;
    // Don't run the destructor for Vec<T>
    std::mem::forget(vs);
    // SAFETY:
    //
    // Every T is larger than u8, so there is no issue regarding alignment.
    // This re-interpret the Vec<T> as a Vec<u8>.
    unsafe { Vec::from_raw_parts(ptr, length, capacity) }
}

pub trait Load {
    fn load(&self, device: &Device) -> Result<Tensor>;
}

impl Load for st::TensorView<'_> {
    fn load(&self, device: &Device) -> Result<Tensor> {
        convert(self, device)
    }
}

impl Tensor {
    pub fn from_raw_buffer(
        data: &[u8],
        dtype: DType,
        shape: &[usize],
        device: &Device,
    ) -> Result<Self> {
        match dtype {
            DType::U8 => convert_slice::<u8>(data, shape, device),
            DType::U32 => convert_slice::<u32>(data, shape, device),
            DType::I16 => convert_slice::<i16>(data, shape, device),
            DType::I32 => convert_slice::<i32>(data, shape, device),
            DType::I64 => convert_slice::<i64>(data, shape, device),
            DType::BF16 => convert_slice::<half::bf16>(data, shape, device),
            DType::F16 => convert_slice::<half::f16>(data, shape, device),
            DType::F32 => convert_slice::<f32>(data, shape, device),
            DType::F64 => convert_slice::<f64>(data, shape, device),
            DType::F8E4M3 => convert_slice::<float8::F8E4M3>(data, shape, device),
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                // For dummy types, create storage with raw bytes
                let storage = match device {
                    Device::Cpu => {
                        let cpu_storage = match dtype {
                            DType::F6E2M3 => crate::cpu_backend::CpuStorage::F6E2M3(data.to_vec()),
                            DType::F6E3M2 => crate::cpu_backend::CpuStorage::F6E3M2(data.to_vec()),
                            DType::F4 => crate::cpu_backend::CpuStorage::F4(data.to_vec()),
                            DType::F8E8M0 => crate::cpu_backend::CpuStorage::F8E8M0(data.to_vec()),
                            _ => unreachable!(),
                        };
                        Storage::Cpu(cpu_storage)
                    }
                    #[cfg(feature = "cuda")]
                    Device::Cuda(device) => {
                        let mut slice = unsafe { device.alloc::<u8>(data.len())? };
                        device.memcpy_htod(data, &mut slice)?;

                        let slice = match dtype {
                            DType::F6E2M3 => crate::cuda_backend::CudaStorageSlice::F6E2M3(slice),
                            DType::F6E3M2 => crate::cuda_backend::CudaStorageSlice::F6E3M2(slice),
                            DType::F4 => crate::cuda_backend::CudaStorageSlice::F4(slice),
                            DType::F8E8M0 => crate::cuda_backend::CudaStorageSlice::F8E8M0(slice),
                            _ => unreachable!(),
                        };
                        let storage = crate::cuda_backend::CudaStorage {
                            slice,
                            device: device.clone(),
                        };
                        Storage::Cuda(storage)
                    }
                    #[cfg(not(feature = "cuda"))]
                    Device::Cuda(_) => {
                        return Err(Error::Msg("CUDA support not compiled".to_string()));
                    }
                    #[cfg(feature = "metal")]
                    Device::Metal(device) => {
                        let buffer = device
                            .new_buffer_builder()
                            .with_data(data)
                            .with_label("safetensors_view")
                            .build()?;

                        let storage = crate::metal_backend::MetalStorage::new(
                            buffer,
                            device.clone(),
                            data.len(),
                            dtype,
                        );
                        Storage::Metal(storage)
                    }
                    #[cfg(feature = "rocm")]
                    Device::Rocm(_) => crate::bail!("not supported on rocm yet"),
                    #[cfg(feature = "vulkan")]
                    Device::Vulkan(_) => crate::bail!("not supported on vulkan yet"),
                    #[cfg(feature = "wgpu")]
                    Device::Wgpu(_) => crate::bail!("not supported on wgpu yet"),
                    #[cfg(not(feature = "metal"))]
                    Device::Metal(_) => {
                        return Err(Error::Msg("Metal support not compiled".to_string()));
                    }
                };

                let op = BackpropOp::none();
                Ok(from_storage(storage, shape, op, false))
            }
        }
    }
}

fn convert(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    match view.dtype() {
        st::Dtype::U8 => convert_::<u8>(view, device),
        st::Dtype::U16 => {
            let conv = |x| Ok(u32::from(x));
            convert_with_cast_::<u16, u32, _>(view, device, conv)
        }
        st::Dtype::U32 => convert_::<u32>(view, device),
        st::Dtype::I16 => convert_::<i16>(view, device),
        st::Dtype::I32 => convert_::<i32>(view, device),
        st::Dtype::I64 => convert_::<i64>(view, device),
        st::Dtype::BF16 => convert_::<half::bf16>(view, device),
        st::Dtype::F16 => convert_::<half::f16>(view, device),
        st::Dtype::F32 => convert_::<f32>(view, device),
        st::Dtype::F64 => convert_::<f64>(view, device),
        st::Dtype::F8_E4M3 => convert_::<float8::F8E4M3>(view, device),
        st::Dtype::F6_E2M3 | st::Dtype::F6_E3M2 | st::Dtype::F4 | st::Dtype::F8_E8M0 => {
            // For dummy types, we need to handle loading by creating a dummy tensor
            // Since these types don't have actual data representation, we'll create
            // a tensor that indicates it's a dummy type
            convert_dummy(view, device)
        }
        dtype => Err(Error::UnsupportedSafeTensorDtype(dtype)),
    }
}

fn convert_dummy(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    // For dummy types, we'll create the appropriate storage variant that preserves
    // both the raw data and the correct dtype
    let (dtype, _dtype_name) = match view.dtype() {
        st::Dtype::F6_E2M3 => (DType::F6E2M3, "F6_E2M3 (MX6)"),
        st::Dtype::F6_E3M2 => (DType::F6E3M2, "F6_E3M2 (MX6)"),
        st::Dtype::F4 => (DType::F4, "F4 (MX4)"),
        st::Dtype::F8_E8M0 => (DType::F8E8M0, "F8_E8M0"),
        _ => unreachable!("convert_dummy called with non-dummy dtype"),
    };

    // Load the raw bytes
    let data = view.data();
    let shape = view.shape();

    // Create storage with the appropriate dummy type variant
    let storage = match device {
        Device::Cpu => {
            let cpu_storage = match dtype {
                DType::F6E2M3 => crate::cpu_backend::CpuStorage::F6E2M3(data.to_vec()),
                DType::F6E3M2 => crate::cpu_backend::CpuStorage::F6E3M2(data.to_vec()),
                DType::F4 => crate::cpu_backend::CpuStorage::F4(data.to_vec()),
                DType::F8E8M0 => crate::cpu_backend::CpuStorage::F8E8M0(data.to_vec()),
                _ => unreachable!(),
            };
            Storage::Cpu(cpu_storage)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => {
            let mut slice = unsafe { device.alloc::<u8>(data.len())? };
            device.memcpy_htod(data, &mut slice)?;

            let slice = match dtype {
                DType::F6E2M3 => crate::cuda_backend::CudaStorageSlice::F6E2M3(slice),
                DType::F6E3M2 => crate::cuda_backend::CudaStorageSlice::F6E3M2(slice),
                DType::F4 => crate::cuda_backend::CudaStorageSlice::F4(slice),
                DType::F8E8M0 => crate::cuda_backend::CudaStorageSlice::F8E8M0(slice),
                _ => unreachable!(),
            };
            let storage = crate::cuda_backend::CudaStorage {
                slice,
                device: device.clone(),
            };
            Storage::Cuda(storage)
        }
        #[cfg(not(feature = "cuda"))]
        Device::Cuda(_) => {
            return Err(Error::Msg("CUDA support not compiled".to_string()));
        }
        #[cfg(feature = "metal")]
        Device::Metal(device) => {
            let buffer = device
                .new_buffer_builder()
                .with_data(data)
                .with_label("safetensors_load")
                .build()?;

            let storage =
                crate::metal_backend::MetalStorage::new(buffer, device.clone(), data.len(), dtype);
            Storage::Metal(storage)
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => crate::bail!("not supported on rocm yet"),
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => crate::bail!("not supported on vulkan yet"),
        #[cfg(feature = "wgpu")]
        Device::Wgpu(_) => crate::bail!("not supported on wgpu yet"),
        #[cfg(not(feature = "metal"))]
        Device::Metal(_) => {
            return Err(Error::Msg("Metal support not compiled".to_string()));
        }
    };

    // Create tensor with correct dtype
    let op = BackpropOp::none();
    Ok(from_storage(storage, shape, op, false))
}

fn convert_back(tensor: &Tensor) -> Result<Vec<u8>> {
    if tensor.device().is_cpu() && tensor.is_contiguous() {
        let guard = tensor.storage();
        if let Storage::Cpu(cpu_storage) = &*guard {
            let bytes = cpu_storage.as_bytes();
            let elem_size = tensor.dtype().size_in_bytes();
            if elem_size == 0 {
                let st_dtype: st::Dtype = tensor.dtype().into();
                let bits_per_elem = st_dtype.bitsize();
                let start_bit = tensor.layout().start_offset() * bits_per_elem;
                let bit_len = tensor.elem_count() * bits_per_elem;
                let byte_len = bit_len.div_ceil(8);
                if start_bit.is_multiple_of(8) {
                    let start_byte = start_bit / 8;
                    if start_byte + byte_len <= bytes.len() {
                        return Ok(bytes[start_byte..start_byte + byte_len].to_vec());
                    }
                } else {
                    return Ok(repack_sub_byte(
                        bytes,
                        tensor.layout().start_offset(),
                        tensor.elem_count(),
                        bits_per_elem,
                    ));
                }
            } else {
                let start_offset = tensor.layout().start_offset();
                let elem_count = tensor.elem_count();
                let start_byte = start_offset * elem_size;
                let byte_len = elem_count * elem_size;
                if start_byte + byte_len <= bytes.len() {
                    return Ok(bytes[start_byte..start_byte + byte_len].to_vec());
                }
            }
        }
    }
    let tensor = tensor.flatten_all()?;
    match tensor.dtype() {
        DType::U8 => Ok(convert_back_::<u8>(tensor.to_vec1()?)),
        DType::U32 => Ok(convert_back_::<u32>(tensor.to_vec1()?)),
        DType::I16 => Ok(convert_back_::<i16>(tensor.to_vec1()?)),
        DType::I32 => Ok(convert_back_::<i32>(tensor.to_vec1()?)),
        DType::I64 => Ok(convert_back_::<i64>(tensor.to_vec1()?)),
        DType::F16 => Ok(convert_back_::<half::f16>(tensor.to_vec1()?)),
        DType::BF16 => Ok(convert_back_::<half::bf16>(tensor.to_vec1()?)),
        DType::F32 => Ok(convert_back_::<f32>(tensor.to_vec1()?)),
        DType::F64 => Ok(convert_back_::<f64>(tensor.to_vec1()?)),
        DType::F8E4M3 => Ok(convert_back_::<float8::F8E4M3>(tensor.to_vec1()?)),
        DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
            Err(Error::Msg("Internal error: dtype mismatch in storage".to_string()).bt())
        }
    }
}

pub fn load<P: AsRef<Path>>(filename: P, device: &Device) -> Result<HashMap<String, Tensor>> {
    let data = std::fs::read(filename.as_ref())?;
    load_buffer(&data[..], device)
}

pub fn load_buffer(data: &[u8], device: &Device) -> Result<HashMap<String, Tensor>> {
    let st = safetensors::SafeTensors::deserialize(data)?;
    st.tensors()
        .into_iter()
        .map(|(name, view)| Ok((name, view.load(device)?)))
        .collect()
}

pub fn save<K: AsRef<str> + Ord + std::fmt::Display, P: AsRef<Path>>(
    tensors: &HashMap<K, Tensor>,
    filename: P,
) -> Result<()> {
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(tensors.len());
    let mut seen = std::collections::HashSet::with_capacity(tensors.len());
    for (k, v) in tensors {
        let key = k.as_ref();
        if !seen.insert(key) {
            crate::bail!("duplicate tensor name in safetensors save: {key}");
        }
        views.push((key, TensorView::from_tensor(v)?));
    }
    views.sort_by_key(|(k, _)| *k);
    Ok(st::serialize_to_file(views, None, filename.as_ref())?)
}

/// Serialize a map of tensors into an in-memory safetensors byte buffer.
pub fn serialize<K: AsRef<str> + Ord + std::fmt::Display>(
    tensors: &HashMap<K, Tensor>,
) -> Result<Vec<u8>> {
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(tensors.len());
    let mut seen = std::collections::HashSet::with_capacity(tensors.len());
    for (k, v) in tensors {
        let key = k.as_ref();
        if !seen.insert(key) {
            crate::bail!("duplicate tensor name in safetensors serialize: {key}");
        }
        views.push((key, TensorView::from_tensor(v)?));
    }
    views.sort_by_key(|(k, _)| *k);
    Ok(st::serialize(views, None)?)
}

#[derive(yoke::Yokeable)]
struct SafeTensors_<'a>(SafeTensors<'a>);

pub struct MmapedSafetensors {
    safetensors: Vec<yoke::Yoke<SafeTensors_<'static>, memmap2::Mmap>>,
    routing: Option<HashMap<String, usize>>,
}

impl MmapedSafetensors {
    /// Creates a wrapper around a memory mapped file and deserialize the safetensors header.
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn new<P: AsRef<Path>>(p: P) -> Result<Self> {
        let p = p.as_ref();
        let file = std::fs::File::open(p).map_err(|e| Error::from(e).with_path(p))?;
        let file = memmap2::MmapOptions::new()
            .map(&file)
            .map_err(|e| Error::from(e).with_path(p))?;
        let safetensors = yoke::Yoke::<SafeTensors_<'static>, memmap2::Mmap>::try_attach_to_cart(
            file,
            |data: &[u8]| {
                let st = safetensors::SafeTensors::deserialize(data)
                    .map_err(|e| Error::from(e).with_path(p))?;
                Ok::<_, Error>(SafeTensors_(st))
            },
        )?;
        Ok(Self {
            safetensors: vec![safetensors],
            routing: None,
        })
    }

    /// Read optional sibling `model.safetensors.index.json` `weight_map` when all shards share
    /// a directory, so duplicate tensors across shards (e.g. `ngram_embedding.weight_scale`
    /// appearing in both shard 1 and shard 6) deterministically resolve to their indexed owner.
    fn read_sibling_weight_map<P: AsRef<Path>>(paths: &[P]) -> Option<HashMap<String, String>> {
        let dir = paths.first()?.as_ref().parent()?;
        if !paths.iter().all(|p| p.as_ref().parent() == Some(dir)) {
            return None;
        }
        let idx_path = dir.join("model.safetensors.index.json");
        let bytes = std::fs::read(&idx_path).ok()?;
        let val: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        let wm = val.get("weight_map")?.as_object()?;
        Some(
            wm.iter()
                .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                .collect(),
        )
    }

    /// Creates a wrapper around multiple memory mapped file and deserialize the safetensors headers.
    ///
    /// When a tensor name appears in multiple files:
    /// - If a sibling `model.safetensors.index.json` designates an owner shard present in `paths`,
    ///   that indexed owner shard is selected deterministically.
    /// - Otherwise, the last entry in `paths` wins (preserving overlay semantics).
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn multi<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let mut routing: HashMap<String, usize> = HashMap::new();
        let mut safetensors = vec![];
        let weight_map = Self::read_sibling_weight_map(paths);
        let file_names: Vec<Option<String>> = paths
            .iter()
            .map(|p| {
                p.as_ref()
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
            })
            .collect();
        for (index, p) in paths.iter().enumerate() {
            let p = p.as_ref();
            let file = std::fs::File::open(p).map_err(|e| Error::from(e).with_path(p))?;
            let file = memmap2::MmapOptions::new()
                .map(&file)
                .map_err(|e| Error::from(e).with_path(p))?;
            let data = yoke::Yoke::<SafeTensors_<'static>, memmap2::Mmap>::try_attach_to_cart(
                file,
                |data: &[u8]| {
                    let st = safetensors::SafeTensors::deserialize(data)
                        .map_err(|e| Error::from(e).with_path(p))?;
                    Ok::<_, Error>(SafeTensors_(st))
                },
            )?;
            for k in data.get().0.names() {
                let k_str = k.to_string();
                if let Some(&prev_idx) = routing.get(&k_str) {
                    if let Some(owner) = weight_map.as_ref().and_then(|wm| wm.get(&k_str)) {
                        let prev_is_owner = file_names[prev_idx].as_deref() == Some(owner.as_str());
                        let curr_is_owner = file_names[index].as_deref() == Some(owner.as_str());
                        if prev_is_owner && !curr_is_owner {
                            continue;
                        }
                    }
                }
                routing.insert(k_str, index);
            }
            safetensors.push(data)
        }
        Ok(Self {
            safetensors,
            routing: Some(routing),
        })
    }

    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        self.get(name)?.load(dev)
    }

    pub fn tensors(&self) -> Vec<(String, st::TensorView<'_>)> {
        let mut tensors = vec![];
        for (idx, safetensors) in self.safetensors.iter().enumerate() {
            for (name, view) in safetensors.get().0.tensors() {
                if let Some(routing) = &self.routing {
                    if routing.get(&name) != Some(&idx) {
                        continue;
                    }
                }
                tensors.push((name, view));
            }
        }
        tensors
    }

    pub fn get(&self, name: &str) -> Result<st::TensorView<'_>> {
        let index = match &self.routing {
            None => 0,
            Some(routing) => {
                let index = routing.get(name).ok_or_else(|| {
                    Error::CannotFindTensor {
                        path: name.to_string(),
                    }
                    .bt()
                })?;
                *index
            }
        };
        Ok(self.safetensors[index].get().0.tensor(name)?)
    }
}

pub struct SliceSafetensors<'a> {
    safetensors: SafeTensors<'a>,
}

impl<'a> SliceSafetensors<'a> {
    /// Creates a wrapper around a binary buffer and deserialize the safetensors header.
    pub fn new(buffer: &'a [u8]) -> Result<Self> {
        let safetensors = safetensors::SafeTensors::deserialize(buffer)?;
        Ok(Self { safetensors })
    }

    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        self.safetensors.tensor(name)?.load(dev)
    }

    pub fn tensors(&self) -> Vec<(String, st::TensorView<'_>)> {
        self.safetensors.tensors()
    }

    pub fn get(&self, name: &str) -> Result<st::TensorView<'_>> {
        Ok(self.safetensors.tensor(name)?)
    }
}

pub struct BufferedSafetensors {
    safetensors: yoke::Yoke<SafeTensors_<'static>, Vec<u8>>,
}

impl BufferedSafetensors {
    /// Creates a wrapper around a binary buffer and deserialize the safetensors header.
    pub fn new(buffer: Vec<u8>) -> Result<Self> {
        let safetensors = yoke::Yoke::<SafeTensors_<'static>, Vec<u8>>::try_attach_to_cart(
            buffer,
            |data: &[u8]| {
                let st = safetensors::SafeTensors::deserialize(data)?;
                Ok::<_, Error>(SafeTensors_(st))
            },
        )?;
        Ok(Self { safetensors })
    }

    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        self.get(name)?.load(dev)
    }

    pub fn tensors(&self) -> Vec<(String, st::TensorView<'_>)> {
        self.safetensors.get().0.tensors()
    }

    pub fn get(&self, name: &str) -> Result<st::TensorView<'_>> {
        Ok(self.safetensors.get().0.tensor(name)?)
    }
}

pub struct MmapedFile {
    path: std::path::PathBuf,
    inner: memmap2::Mmap,
}

impl MmapedFile {
    /// Creates a wrapper around a memory mapped file from which you can retrieve
    /// tensors using [`MmapedFile::deserialize`]
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn new<P: AsRef<Path>>(p: P) -> Result<Self> {
        let p = p.as_ref();
        let file = std::fs::File::open(p).map_err(|e| Error::from(e).with_path(p))?;
        let inner = memmap2::MmapOptions::new()
            .map(&file)
            .map_err(|e| Error::from(e).with_path(p))?;
        Ok(Self {
            inner,
            path: p.to_path_buf(),
        })
    }

    pub fn deserialize(&self) -> Result<SafeTensors<'_>> {
        let st = safetensors::SafeTensors::deserialize(&self.inner)
            .map_err(|e| Error::from(e).with_path(&self.path))?;
        Ok(st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn save_single_tensor() {
        let t = Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap();
        t.save_safetensors("t", "t.safetensors").unwrap();
        let bytes = std::fs::read("t.safetensors").unwrap();
        assert_eq!(bytes, b"@\0\0\0\0\0\0\0{\"t\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}       \0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        std::fs::remove_file("t.safetensors").unwrap();
    }

    #[test]
    fn save_load_multiple_tensors() {
        let t = Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap();
        let u = Tensor::zeros((1, 2), DType::F32, &Device::Cpu).unwrap();
        let map: HashMap<_, _> = [("t", t), ("u", u)].into_iter().collect();
        save(&map, "multi.safetensors").unwrap();

        let weights = load("multi.safetensors", &Device::Cpu).unwrap();
        assert_eq!(weights.get("t").unwrap().dims(), &[2, 2]);
        assert_eq!(weights.get("u").unwrap().dims(), &[1, 2]);
        let bytes = std::fs::read("multi.safetensors").unwrap();
        assert_eq!(bytes, b"x\0\0\0\0\0\0\0{\"t\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"u\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[16,24]}}      \0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        std::fs::remove_file("multi.safetensors").unwrap();
    }

    #[test]
    fn load_u8() {
        let bytes = b"8\0\0\0\0\0\0\0{\"x\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}   \x01\x03";
        std::fs::write("test_u8.safetensors", bytes).unwrap();
        let weights = load("test_u8.safetensors", &Device::Cpu).unwrap();
        let tensor = weights.get("x").unwrap();
        assert_eq!(tensor.dims(), &[2]);
        assert_eq!(tensor.dtype(), DType::U8);
        let data: Vec<u8> = tensor.to_vec1().unwrap();
        assert_eq!(data, vec![1, 3]);
        std::fs::remove_file("test_u8.safetensors").unwrap();
    }

    #[test]
    fn multi_deduplicates_duplicate_tensor_using_index_owner() {
        let tmp = std::env::temp_dir().join(format!(
            "hanzo_ml_st_dedup_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let s1 = tmp.join("model-00001-of-00011.safetensors");
        let s6 = tmp.join("model-00006-of-00011.safetensors");
        let scale_key =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";

        let m1: HashMap<_, _> = [(
            scale_key,
            Tensor::from_slice(&[0.25f32], &[1], &Device::Cpu).unwrap(),
        )]
        .into_iter()
        .collect();
        save(&m1, &s1).unwrap();

        let m6: HashMap<_, _> = [
            (
                scale_key,
                Tensor::from_slice(&[0.50f32], &[1], &Device::Cpu).unwrap(),
            ),
            (
                "dense.weight",
                Tensor::from_slice(&[1.0f32, 2.0f32], &[2], &Device::Cpu).unwrap(),
            ),
        ]
        .into_iter()
        .collect();
        save(&m6, &s6).unwrap();

        // Without index: overlay semantics (last shard wins), tensors() still deduplicated.
        {
            let mm = unsafe { MmapedSafetensors::multi(&[&s1, &s6]).unwrap() };
            let names: Vec<String> = mm.tensors().into_iter().map(|(n, _)| n).collect();
            assert_eq!(names.len(), 2, "tensors() must deduplicate keys: {names:?}");
            let v: Vec<f32> = mm.load(scale_key, &Device::Cpu).unwrap().to_vec1().unwrap();
            assert_eq!(v, vec![0.50f32]);
        }

        // With sibling model.safetensors.index.json owning shard 1: shard 1 wins deterministically
        // and tensors() yields each key exactly once.
        let idx = serde_json::json!({
            "metadata": { "total_size": 12 },
            "weight_map": {
                scale_key: "model-00001-of-00011.safetensors",
                "dense.weight": "model-00006-of-00011.safetensors",
            }
        });
        std::fs::write(
            tmp.join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();

        let mm = unsafe { MmapedSafetensors::multi(&[&s1, &s6]).unwrap() };
        let names: Vec<String> = mm.tensors().into_iter().map(|(n, _)| n).collect();
        assert_eq!(
            names.len(),
            2,
            "tensors() must yield unique keys: {names:?}"
        );
        let v: Vec<f32> = mm.load(scale_key, &Device::Cpu).unwrap().to_vec1().unwrap();
        assert_eq!(v, vec![0.25f32]);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
