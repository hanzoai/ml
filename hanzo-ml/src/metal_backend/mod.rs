//! Implementation of Backend traits for Metal
//!
use crate::backend::{BackendDevice, BackendStorage};
use crate::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, CpuStorageRef, DType, Error, Layout, Result, Shape};
use hanzo_metal_kernels::{
    metal::{Buffer, Commands, Device, ResidencySet},
    BufferOffset, CallConvTranspose2dCfg, Kernels, RESOURCE_OPTIONS,
};
use objc2_foundation::NSRange;
#[cfg(feature = "metal-debug-labels")]
use objc2_foundation::NSString;
#[cfg(feature = "metal-debug-labels")]
use objc2_metal::MTLCommandQueue;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError, RwLock, TryLockError};

mod device;
pub use device::{DeviceId, MetalDevice};

pub fn buffer_o<'a>(buffer: &'a Buffer, l: &Layout, dtype: DType) -> BufferOffset<'a> {
    BufferOffset {
        buffer,
        offset_in_bytes: l.start_offset() * dtype.size_in_bytes(),
    }
}

/// Reduce a strided layout to at most three effective dimensions for `copy3d`. Unit-extent
/// dims contribute a constant zero offset and no output stride, so dropping them preserves
/// both the contiguous destination index and the source offset of every element. Returns
/// `(d0, d1, d2, s0, s1, s2)` (left-padded with unit dims) when at most three non-unit dims
/// remain and the innermost is contiguous; `None` otherwise (caller keeps the generic path).
fn reduce_copy3d(
    dims: &[usize],
    strides: &[usize],
) -> Option<(usize, usize, usize, usize, usize, usize)> {
    let mut kept: Vec<(usize, usize)> = dims
        .iter()
        .zip(strides.iter())
        .filter(|(d, _)| **d > 1)
        .map(|(d, s)| (*d, *s))
        .collect();
    if kept.is_empty() || kept.len() > 3 {
        return None;
    }
    if kept.last().unwrap().1 != 1 {
        return None;
    }
    while kept.len() < 3 {
        kept.insert(0, (1, 0));
    }
    Some((
        kept[0].0, kept[1].0, kept[2].0, kept[0].1, kept[1].1, kept[2].1,
    ))
}
/// Simple way to catch lock error without
/// depending on T
#[derive(thiserror::Error, Debug)]
pub enum LockError {
    #[error("{0}")]
    Poisoned(String),
    #[error("Would block")]
    WouldBlock,
}

impl<T> From<TryLockError<T>> for MetalError {
    fn from(value: TryLockError<T>) -> Self {
        match value {
            TryLockError::Poisoned(p) => MetalError::LockError(LockError::Poisoned(p.to_string())),
            TryLockError::WouldBlock => MetalError::LockError(LockError::WouldBlock),
        }
    }
}

impl<T> From<PoisonError<T>> for MetalError {
    fn from(p: PoisonError<T>) -> Self {
        MetalError::LockError(LockError::Poisoned(p.to_string()))
    }
}

/// Metal related errors
#[derive(thiserror::Error, Debug)]
pub enum MetalError {
    #[error("{0}")]
    Message(String),
    #[error(transparent)]
    KernelError(#[from] hanzo_metal_kernels::MetalKernelError),
    #[error("{0:?}")]
    LockError(LockError),
    #[error("{msg}, expected: {expected:?}, got: {got:?}")]
    UnexpectedDType {
        msg: &'static str,
        expected: DType,
        got: DType,
    },
}

impl From<String> for MetalError {
    fn from(e: String) -> Self {
        MetalError::Message(e)
    }
}

#[derive(Debug, Clone)]
pub struct MetalStorage {
    /// The actual buffer containing the data.
    buffer: Arc<Buffer>,
    /// a reference to the device owning this buffer
    device: MetalDevice,
    /// The count of allocated elements in the buffer
    count: usize,
    /// The dtype is kept since buffers are untyped.
    dtype: DType,
}

impl BackendStorage for MetalStorage {
    type Device = MetalDevice;

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        let size = self.count * self.dtype.size_in_bytes();
        let buffer = self
            .device
            .new_buffer(self.count, self.dtype, "try_clone")?;
        if size > 0 {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("try_clone");
            blit.copy_from_buffer(&self.buffer, 0, &buffer, 0, size);
        }
        Ok(Self::new(
            buffer,
            self.device.clone(),
            self.count,
            self.dtype,
        ))
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        match self.dtype {
            DType::U8 => Ok(CpuStorage::U8(self.to_cpu()?)),
            DType::U32 => Ok(CpuStorage::U32(self.to_cpu()?)),
            DType::I16 => Ok(CpuStorage::I16(self.to_cpu()?)),
            DType::I32 => Ok(CpuStorage::I32(self.to_cpu()?)),
            DType::I64 => Ok(CpuStorage::I64(self.to_cpu()?)),
            DType::F16 => Ok(CpuStorage::F16(self.to_cpu()?)),
            DType::BF16 => Ok(CpuStorage::BF16(self.to_cpu()?)),
            DType::F32 => Ok(CpuStorage::F32(self.to_cpu()?)),
            DType::F64 => Ok(CpuStorage::F64(self.to_cpu()?)),
            DType::F8E4M3 => Ok(CpuStorage::F8E4M3(self.to_cpu()?)),
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(crate::Error::UnsupportedDTypeForOp(self.dtype, "to_cpu_storage").bt())
            }
        }
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        let device = self.device().clone();

        let shape = layout.shape();
        let el = shape.elem_count();
        let dtype = self.dtype;

        let buffer = device
            .new_buffer_builder()
            .with_size_for(el, self.dtype)
            .with_label("affine")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&self.buffer, layout, dtype);
        if layout.is_contiguous() {
            let name = match self.dtype {
                DType::F32 => "affine_f32",
                DType::F16 => "affine_f16",
                DType::BF16 => "affine_bf16",
                DType::U8 => "affine_u8",
                DType::U32 => "affine_u32",
                DType::I64 => "affine_i64",
                dtype => crate::bail!("Metal contiguous affine {dtype:?} not implemented"),
            };
            hanzo_metal_kernels::call_affine(
                &device.device,
                &encoder,
                &device.kernels,
                name,
                self.dtype.size_in_bytes(),
                el,
                src,
                &buffer,
                mul as f32,
                add as f32,
            )
            .map_err(MetalError::from)?;
        } else {
            let name = match self.dtype {
                DType::F32 => "affine_f32_strided",
                DType::F16 => "affine_f16_strided",
                DType::BF16 => "affine_bf16_strided",
                DType::U8 => "affine_u8_strided",
                DType::U32 => "affine_u32_strided",
                DType::I64 => "affine_i64_strided",
                dtype => crate::bail!("Metal strided affine {dtype:?} not implemented"),
            };
            hanzo_metal_kernels::call_affine_strided(
                &device.device,
                &encoder,
                &device.kernels,
                name,
                layout.dims(),
                src,
                layout.stride(),
                &buffer,
                mul as f32,
                add as f32,
            )
            .map_err(MetalError::from)?;
        }
        Ok(Self::new(buffer, device.clone(), el, dtype))
    }

    fn powf(&self, layout: &Layout, pow: f64) -> Result<Self> {
        let device = self.device().clone();

        let shape = layout.shape();
        let el = shape.elem_count();
        let dtype = self.dtype;

        let buffer = device
            .new_buffer_builder()
            .with_size_for(el, self.dtype)
            .with_label("powf")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&self.buffer, layout, dtype);
        if layout.is_contiguous() {
            let name = match self.dtype {
                DType::F32 => "powf_f32",
                DType::F16 => "powf_f16",
                DType::BF16 => "powf_bf16",
                dtype => crate::bail!("Metal contiguous powf {dtype:?} not implemented"),
            };
            hanzo_metal_kernels::call_powf(
                &device.device,
                &encoder,
                &device.kernels,
                name,
                self.dtype.size_in_bytes(),
                el,
                src,
                &buffer,
                pow as f32,
            )
            .map_err(MetalError::from)?;
        } else {
            let name = match self.dtype {
                DType::F32 => "powf_f32_strided",
                DType::F16 => "powf_f16_strided",
                DType::BF16 => "powf_bf16_strided",
                dtype => crate::bail!("Metal strided powf {dtype:?} not implemented"),
            };
            hanzo_metal_kernels::call_powf_strided(
                &device.device,
                &encoder,
                &device.kernels,
                name,
                layout.dims(),
                src,
                layout.stride(),
                &buffer,
                pow as f32,
            )
            .map_err(MetalError::from)?;
        }
        Ok(Self::new(buffer, device.clone(), el, dtype))
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        let device = self.device().clone();

        let shape = layout.shape();
        let el = shape.elem_count();
        let dtype = self.dtype;

        let buffer = device
            .new_buffer_builder()
            .with_size_for(el, self.dtype)
            .with_label("elu")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&self.buffer, layout, self.dtype);
        if layout.is_contiguous() {
            let name = match self.dtype {
                DType::F32 => "elu_f32",
                DType::F16 => "elu_f16",
                DType::BF16 => "elu_bf16",
                dtype => crate::bail!("Metal contiguous elu {dtype:?} not implemented"),
            };
            hanzo_metal_kernels::call_elu(
                &device.device,
                &encoder,
                &device.kernels,
                name,
                self.dtype.size_in_bytes(),
                el,
                src,
                &buffer,
                alpha as f32,
            )
            .map_err(MetalError::from)?;
        } else {
            let name = match self.dtype {
                DType::F32 => "elu_f32_strided",
                DType::F16 => "elu_f16_strided",
                DType::BF16 => "elu_bf16_strided",
                dtype => crate::bail!("Metal strided elu {dtype:?} not implemented"),
            };
            hanzo_metal_kernels::call_elu_strided(
                &device.device,
                &encoder,
                &device.kernels,
                name,
                layout.dims(),
                src,
                layout.stride(),
                &buffer,
                alpha as f32,
            )
            .map_err(MetalError::from)?;
        }
        Ok(Self::new(buffer, device.clone(), el, dtype))
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, sum_dims: &[usize]) -> Result<Self> {
        let device = self.device.clone();

        let src_stride = layout.stride();
        let src_dims = layout.shape().dims();
        // Source dims and strides with the sum dims at the end.
        let mut dims = vec![];
        let mut stride = vec![];
        let mut dst_el: usize = 1;
        for (dim_idx, &d) in src_dims.iter().enumerate() {
            if !sum_dims.contains(&dim_idx) {
                dst_el *= d;
                dims.push(d);
                stride.push(src_stride[dim_idx]);
            }
        }

        for &dim_idx in sum_dims.iter() {
            dims.push(src_dims[dim_idx]);
            stride.push(src_stride[dim_idx]);
        }

        let reduction_shape = Shape::from(dims.clone());

        if layout.is_contiguous() && reduction_shape.is_contiguous(&stride) {
            let (name, check_empty, return_index) = match (op, self.dtype) {
                (ReduceOp::Sum, DType::F32) => ("fast_sum_f32", false, false),
                (ReduceOp::Min, DType::F32) => ("fast_min_f32", true, false),
                (ReduceOp::Max, DType::F32) => ("fast_max_f32", true, false),
                (ReduceOp::ArgMin, DType::F32) => ("fast_argmin_f32", true, true),
                (ReduceOp::ArgMax, DType::F32) => ("fast_argmax_f32", true, true),
                (ReduceOp::Sum, DType::U32) => ("fast_sum_u32", false, false),
                (ReduceOp::Min, DType::U32) => ("fast_min_u32", true, false),
                (ReduceOp::Max, DType::U32) => ("fast_max_u32", true, false),
                (ReduceOp::ArgMin, DType::U32) => ("fast_argmin_u32", true, true),
                (ReduceOp::ArgMax, DType::U32) => ("fast_argmax_u32", true, true),
                (ReduceOp::Sum, DType::F16) => ("fast_sum_f16", false, false),
                (ReduceOp::Min, DType::F16) => ("fast_min_f16", true, false),
                (ReduceOp::Max, DType::F16) => ("fast_max_f16", true, false),
                (ReduceOp::ArgMin, DType::F16) => ("fast_argmin_f16", true, true),
                (ReduceOp::ArgMax, DType::F16) => ("fast_argmax_f16", true, true),
                (ReduceOp::Sum, DType::BF16) => ("fast_sum_bf16", false, false),
                (ReduceOp::Min, DType::BF16) => ("fast_min_bf16", true, false),
                (ReduceOp::Max, DType::BF16) => ("fast_max_bf16", true, false),
                (ReduceOp::ArgMin, DType::BF16) => ("fast_argmin_bf16", true, true),
                (ReduceOp::ArgMax, DType::BF16) => ("fast_argmax_bf16", true, true),
                (ReduceOp::Sum, DType::I64) => ("fast_sum_i64", false, false),
                (ReduceOp::Min, DType::I64) => ("fast_min_i64", true, false),
                (ReduceOp::Max, DType::I64) => ("fast_max_i64", true, false),
                (ReduceOp::ArgMin, DType::I64) => ("fast_argmin_i64", true, true),
                (ReduceOp::ArgMax, DType::I64) => ("fast_argmax_i64", true, true),
                (ReduceOp::Sum, DType::U8) => ("fast_sum_u8", false, false),
                (ReduceOp::Min, DType::U8) => ("fast_min_u8", true, false),
                (ReduceOp::Max, DType::U8) => ("fast_max_u8", true, false),
                (ReduceOp::ArgMin, DType::U8) => ("fast_argmin_u8", true, true),
                (ReduceOp::ArgMax, DType::U8) => ("fast_argmax_u8", true, true),
                (k, dtype) => {
                    crate::bail!("Metal contiguous reduce op {k:?} {dtype:?} not implemented")
                }
            };
            if check_empty && layout.shape().elem_count() == 0 {
                Err(crate::Error::EmptyTensor { op: "reduce" }.bt())?
            }
            let dtype = if return_index { DType::U32 } else { self.dtype };
            let buffer = device
                .new_buffer_builder()
                .with_size_for(dst_el, dtype)
                .with_label("reduce")
                .build()?;
            let encoder = self.device.command_encoder()?;
            let src = buffer_o(&self.buffer, layout, self.dtype);
            hanzo_metal_kernels::call_reduce_contiguous(
                &device.device,
                &encoder,
                &device.kernels,
                name,
                src_dims,
                dst_el,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;

            return Ok(Self::new(buffer, device, dst_el, dtype));
        }

        let (name, check_empty, return_index) = match (op, self.dtype) {
            (ReduceOp::Sum, DType::F32) => ("fast_sum_f32_strided", false, false),
            (ReduceOp::Min, DType::F32) => ("fast_min_f32_strided", true, false),
            (ReduceOp::Max, DType::F32) => ("fast_max_f32_strided", true, false),
            (ReduceOp::ArgMin, DType::F32) => ("fast_argmin_f32_strided", true, true),
            (ReduceOp::ArgMax, DType::F32) => ("fast_argmax_f32_strided", true, true),
            (ReduceOp::Sum, DType::U32) => ("fast_sum_u32_strided", false, false),
            (ReduceOp::Min, DType::U32) => ("fast_min_u32_strided", true, false),
            (ReduceOp::Max, DType::U32) => ("fast_max_u32_strided", true, false),
            (ReduceOp::ArgMin, DType::U32) => ("fast_argmin_u32_strided", true, true),
            (ReduceOp::ArgMax, DType::U32) => ("fast_argmax_u32_strided", true, true),
            (ReduceOp::Sum, DType::F16) => ("fast_sum_f16_strided", false, false),
            (ReduceOp::Min, DType::F16) => ("fast_min_f16_strided", true, false),
            (ReduceOp::Max, DType::F16) => ("fast_max_f16_strided", true, false),
            (ReduceOp::ArgMin, DType::F16) => ("fast_argmin_f16_strided", true, true),
            (ReduceOp::ArgMax, DType::F16) => ("fast_argmax_f16_strided", true, true),
            (ReduceOp::Sum, DType::BF16) => ("fast_sum_bf16_strided", false, false),
            (ReduceOp::Min, DType::BF16) => ("fast_min_bf16_strided", true, false),
            (ReduceOp::Max, DType::BF16) => ("fast_max_bf16_strided", true, false),
            (ReduceOp::ArgMin, DType::BF16) => ("fast_argmin_bf16_strided", true, true),
            (ReduceOp::ArgMax, DType::BF16) => ("fast_argmax_bf16_strided", true, true),
            (ReduceOp::Sum, DType::I64) => ("fast_sum_i64_strided", false, false),
            (ReduceOp::Min, DType::I64) => ("fast_min_i64_strided", true, false),
            (ReduceOp::Max, DType::I64) => ("fast_max_i64_strided", true, false),
            (ReduceOp::ArgMin, DType::I64) => ("fast_argmin_i64_strided", true, true),
            (ReduceOp::ArgMax, DType::I64) => ("fast_argmax_i64_strided", true, true),
            (ReduceOp::Sum, DType::U8) => ("fast_sum_u8_strided", false, false),
            (ReduceOp::Min, DType::U8) => ("fast_min_u8_strided", true, false),
            (ReduceOp::Max, DType::U8) => ("fast_max_u8_strided", true, false),
            (ReduceOp::ArgMin, DType::U8) => ("fast_argmin_u8_strided", true, true),
            (ReduceOp::ArgMax, DType::U8) => ("fast_argmax_u8_strided", true, true),
            (k, dtype) => crate::bail!("Metal strided reduce op {k:?} {dtype:?} not implemented"),
        };
        if check_empty && layout.shape().elem_count() == 0 {
            Err(crate::Error::EmptyTensor { op: "reduce" }.bt())?
        }
        let dtype = if return_index { DType::U32 } else { self.dtype };
        let buffer = device
            .new_buffer_builder()
            .with_size_for(dst_el, dtype)
            .with_label("reduce")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&self.buffer, layout, self.dtype);
        hanzo_metal_kernels::call_reduce_strided(
            &device.device,
            &encoder,
            &device.kernels,
            name,
            &dims,
            &stride,
            dst_el,
            src,
            &buffer,
        )
        .map_err(MetalError::from)?;

        Ok(Self::new(buffer, device, dst_el, dtype))
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        let name = match op {
            CmpOp::Eq => "eq",
            CmpOp::Ne => "ne",
            CmpOp::Le => "le",
            CmpOp::Ge => "ge",
            CmpOp::Lt => "lt",
            CmpOp::Gt => "gt",
        };
        self.binary(name, rhs, lhs_l, rhs_l)
    }

    fn const_set(&mut self, s: crate::scalar::Scalar, l: &Layout) -> Result<()> {
        use crate::scalar::Scalar;
        fn set<S: crate::WithDType + hanzo_metal_kernels::utils::EncoderParam>(
            self_: &mut MetalStorage,
            s: S,
            l: &Layout,
        ) -> Result<()> {
            let device = self_.device();
            let dtype = self_.dtype;
            let shape = l.shape();
            let el_count = shape.elem_count();
            let encoder = device.command_encoder()?;
            let dst = buffer_o(&self_.buffer, l, self_.dtype);

            if l.is_contiguous() {
                use hanzo_metal_kernels::unary::contiguous;
                let kernel_name = match dtype {
                    DType::F16 => contiguous::const_set::HALF,
                    DType::BF16 => contiguous::const_set::BFLOAT,
                    DType::F32 => contiguous::const_set::FLOAT,
                    DType::I64 => contiguous::const_set::I64,
                    DType::U32 => contiguous::const_set::U32,
                    DType::U8 => contiguous::const_set::U8,
                    DType::F8E4M3 => crate::bail!("unsupported const-set f8e4m3"),
                    DType::F64 => crate::bail!("unsupported const-set f64"),
                    DType::F4
                    | DType::F6E2M3
                    | DType::F6E3M2
                    | DType::F8E8M0
                    | DType::I16
                    | DType::I32 => {
                        return Err(Error::UnsupportedDTypeForOp(dtype, "const-set").bt())
                    }
                };
                hanzo_metal_kernels::call_const_set_contiguous(
                    &device.device,
                    &encoder,
                    &device.kernels,
                    kernel_name,
                    dtype.size_in_bytes(),
                    el_count,
                    s,
                    dst,
                )
                .map_err(MetalError::from)?;
            } else {
                use hanzo_metal_kernels::unary::strided;
                let kernel_name = match dtype {
                    DType::F16 => strided::const_set::HALF,
                    DType::BF16 => strided::const_set::BFLOAT,
                    DType::F32 => strided::const_set::FLOAT,
                    DType::I64 => strided::const_set::I64,
                    DType::U32 => strided::const_set::U32,
                    DType::U8 => strided::const_set::U8,
                    DType::F8E4M3 => crate::bail!("unsupported const-set f8e4m3"),
                    DType::F64 => crate::bail!("unsupported const-set f64"),
                    DType::F4
                    | DType::F6E2M3
                    | DType::F6E3M2
                    | DType::F8E8M0
                    | DType::I16
                    | DType::I32 => {
                        return Err(Error::UnsupportedDTypeForOp(dtype, "const-set").bt())
                    }
                };
                hanzo_metal_kernels::call_const_set_strided(
                    &device.device,
                    &encoder,
                    &device.kernels,
                    kernel_name,
                    l.dims(),
                    s,
                    l.stride(),
                    dst,
                )
                .map_err(MetalError::from)?;
            }
            Ok(())
        }
        match (self.dtype, s) {
            (DType::U8, Scalar::U8(s)) => set(self, s, l),
            (DType::U32, Scalar::U32(s)) => set(self, s, l),
            (DType::I64, Scalar::I64(s)) => set(self, s, l),
            (DType::F16, Scalar::F16(s)) => set(self, s, l),
            (DType::BF16, Scalar::BF16(s)) => set(self, s, l),
            (DType::F32, Scalar::F32(s)) => set(self, s, l),
            (DType::F64, Scalar::F64(s)) => set(self, s, l),
            _ => crate::bail!("dtype mismatch, expected {:?}, got {:?}", self.dtype, s),
        }
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        let device = self.device();
        let shape = layout.shape();
        let el_count = shape.elem_count();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(el_count, dtype)
            .with_label("to_dtype")
            .build()?;
        let encoder = device.command_encoder()?;
        let src = buffer_o(&self.buffer, layout, self.dtype);
        if layout.is_contiguous() {
            let kernel_name = match (self.dtype, dtype) {
                (DType::U32, DType::BF16) => "cast_u32_bf16",
                (DType::U32, DType::F16) => "cast_u32_f16",
                (DType::U32, DType::F32) => "cast_u32_f32",
                (DType::U32, DType::I64) => "cast_u32_i64",
                (DType::U32, DType::U8) => "cast_u32_u8",

                (DType::U8, DType::BF16) => "cast_u8_bf16",
                (DType::U8, DType::F16) => "cast_u8_f16",
                (DType::U8, DType::F32) => "cast_u8_f32",
                (DType::U8, DType::I64) => "cast_u8_i64",
                (DType::U8, DType::U32) => "cast_u8_u32",

                (DType::F32, DType::BF16) => "cast_f32_bf16",
                (DType::F32, DType::F16) => "cast_f32_f16",
                (DType::F32, DType::I64) => "cast_f32_i64",
                (DType::F32, DType::U32) => "cast_f32_u32",
                (DType::F32, DType::U8) => "cast_f32_u8",

                (DType::I64, DType::BF16) => "cast_i64_bf16",
                (DType::I64, DType::F16) => "cast_i64_f16",
                (DType::I64, DType::F32) => "cast_i64_f32",
                (DType::I64, DType::U32) => "cast_i64_u32",
                (DType::I64, DType::U8) => "cast_i64_u8",

                (DType::F16, DType::BF16) => "cast_f16_bf16",
                (DType::F16, DType::F32) => "cast_f16_f32",
                (DType::F16, DType::I64) => "cast_f16_i64",
                (DType::F16, DType::U32) => "cast_f16_u32",
                (DType::F16, DType::U8) => "cast_f16_u8",

                (DType::BF16, DType::F16) => "cast_bf16_f16",
                (DType::BF16, DType::F32) => "cast_bf16_f32",
                (DType::BF16, DType::I64) => "cast_bf16_i64",
                (DType::BF16, DType::U32) => "cast_bf16_u32",
                (DType::BF16, DType::U8) => "cast_bf16_u8",

                (left, right) => {
                    crate::bail!("Metal contiguous to_dtype {left:?} {right:?} not implemented")
                }
            };
            hanzo_metal_kernels::call_cast_contiguous(
                &device.device,
                &encoder,
                &device.kernels,
                kernel_name,
                self.dtype.size_in_bytes(),
                el_count,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;
        } else {
            let kernel_name = match (self.dtype, dtype) {
                (DType::BF16, DType::F16) => "cast_bf16_f16_strided",
                (DType::BF16, DType::F32) => "cast_bf16_f32_strided",
                (DType::BF16, DType::I64) => "cast_bf16_i64_strided",
                (DType::BF16, DType::U32) => "cast_bf16_u32_strided",
                (DType::BF16, DType::U8) => "cast_bf16_u8_strided",

                (DType::F16, DType::BF16) => "cast_f16_bf16_strided",
                (DType::F16, DType::F32) => "cast_f16_f32_strided",
                (DType::F16, DType::I64) => "cast_f16_i64_strided",
                (DType::F16, DType::U32) => "cast_f16_u32_strided",
                (DType::F16, DType::U8) => "cast_f16_u8_strided",

                (DType::F32, DType::BF16) => "cast_f32_bf16_strided",
                (DType::F32, DType::F16) => "cast_f32_f16_strided",
                (DType::F32, DType::I64) => "cast_f32_i64_strided",
                (DType::F32, DType::U32) => "cast_f32_u32_strided",
                (DType::F32, DType::U8) => "cast_f32_u8_strided",

                (DType::I64, DType::F32) => "cast_i64_f32_strided",
                (DType::I64, DType::BF16) => "cast_i64_bf16_strided",
                (DType::I64, DType::F16) => "cast_i64_f16_strided",
                (DType::I64, DType::U32) => "cast_i64_u32_strided",
                (DType::I64, DType::U8) => "cast_i64_u8_strided",

                (DType::U32, DType::BF16) => "cast_u32_bf16_strided",
                (DType::U32, DType::F16) => "cast_u32_f16_strided",
                (DType::U32, DType::F32) => "cast_u32_f32_strided",
                (DType::U32, DType::I64) => "cast_u32_i64_strided",
                (DType::U32, DType::U8) => "cast_u32_u8_strided",

                (DType::U8, DType::BF16) => "cast_u8_bf16_strided",
                (DType::U8, DType::F16) => "cast_u8_f16_strided",
                (DType::U8, DType::F32) => "cast_u8_f32_strided",
                (DType::U8, DType::I64) => "cast_u8_i64_strided",
                (DType::U8, DType::U32) => "cast_u8_u32_strided",

                (left, right) => {
                    crate::bail!("Metal strided to_dtype {left:?} {right:?} not implemented")
                }
            };
            hanzo_metal_kernels::call_cast_strided(
                &device.device,
                &encoder,
                &device.kernels,
                kernel_name,
                layout.dims(),
                src,
                layout.stride(),
                &buffer,
            )
            .map_err(MetalError::from)?;
        }
        Ok(Self::new(buffer, device.clone(), el_count, dtype))
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        let device = self.device();
        let dtype = self.dtype;
        let shape = layout.shape();
        let el_count = shape.elem_count();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(el_count, dtype)
            .with_label(B::KERNEL)
            .build()?;
        let encoder = device.command_encoder()?;
        let src = buffer_o(&self.buffer, layout, self.dtype);

        if layout.is_contiguous() {
            use hanzo_metal_kernels::unary::contiguous;
            let kernel_name = match (B::KERNEL, dtype) {
                ("uabs", DType::F16) => contiguous::abs::HALF,
                ("uabs", DType::F32) => contiguous::abs::FLOAT,
                ("uabs", DType::BF16) => contiguous::abs::BFLOAT,
                ("uceil", DType::F16) => contiguous::ceil::HALF,
                ("uceil", DType::F32) => contiguous::ceil::FLOAT,
                ("uceil", DType::BF16) => contiguous::ceil::BFLOAT,
                ("ucos", DType::F16) => contiguous::cos::HALF,
                ("ucos", DType::F32) => contiguous::cos::FLOAT,
                ("ucos", DType::BF16) => contiguous::cos::BFLOAT,
                ("uerf", DType::F16) => contiguous::erf::HALF,
                ("uerf", DType::F32) => contiguous::erf::FLOAT,
                ("uerf", DType::BF16) => contiguous::erf::BFLOAT,
                ("uexp", DType::F16) => contiguous::exp::HALF,
                ("uexp", DType::F32) => contiguous::exp::FLOAT,
                ("uexp", DType::BF16) => contiguous::exp::BFLOAT,
                ("ufloor", DType::F16) => contiguous::floor::HALF,
                ("ufloor", DType::F32) => contiguous::floor::FLOAT,
                ("ufloor", DType::BF16) => contiguous::floor::BFLOAT,
                ("ugelu_erf", DType::F16) => contiguous::gelu_erf::HALF,
                ("ugelu_erf", DType::F32) => contiguous::gelu_erf::FLOAT,
                ("ugelu_erf", DType::BF16) => contiguous::gelu_erf::BFLOAT,
                ("ugelu", DType::F16) => contiguous::gelu::HALF,
                ("ugelu", DType::F32) => contiguous::gelu::FLOAT,
                ("ugelu", DType::BF16) => contiguous::gelu::BFLOAT,
                ("ulog", DType::F16) => contiguous::log::HALF,
                ("ulog", DType::F32) => contiguous::log::FLOAT,
                ("ulog", DType::BF16) => contiguous::log::BFLOAT,
                ("uneg", DType::F16) => contiguous::neg::HALF,
                ("uneg", DType::F32) => contiguous::neg::FLOAT,
                ("uneg", DType::BF16) => contiguous::neg::BFLOAT,
                ("urecip", DType::F16) => contiguous::recip::HALF,
                ("urecip", DType::F32) => contiguous::recip::FLOAT,
                ("urecip", DType::BF16) => contiguous::recip::BFLOAT,
                ("urelu", DType::F16) => contiguous::relu::HALF,
                ("urelu", DType::F32) => contiguous::relu::FLOAT,
                ("urelu", DType::BF16) => contiguous::relu::BFLOAT,
                ("uround", DType::F16) => contiguous::round::HALF,
                ("uround", DType::F32) => contiguous::round::FLOAT,
                ("uround", DType::BF16) => contiguous::round::BFLOAT,
                ("usilu", DType::F16) => contiguous::silu::HALF,
                ("usilu", DType::F32) => contiguous::silu::FLOAT,
                ("usilu", DType::BF16) => contiguous::silu::BFLOAT,
                ("usin", DType::F16) => contiguous::sin::HALF,
                ("usin", DType::F32) => contiguous::sin::FLOAT,
                ("usin", DType::BF16) => contiguous::sin::BFLOAT,
                ("usqr", DType::F16) => contiguous::sqr::HALF,
                ("usqr", DType::F32) => contiguous::sqr::FLOAT,
                ("usqr", DType::BF16) => contiguous::sqr::BFLOAT,
                ("usqrt", DType::F16) => contiguous::sqrt::HALF,
                ("usqrt", DType::F32) => contiguous::sqrt::FLOAT,
                ("usqrt", DType::BF16) => contiguous::sqrt::BFLOAT,
                ("utanh", DType::F16) => contiguous::tanh::HALF,
                ("utanh", DType::F32) => contiguous::tanh::FLOAT,
                ("utanh", DType::BF16) => contiguous::tanh::BFLOAT,
                ("usign", DType::F16) => contiguous::sign::HALF,
                ("usign", DType::F32) => contiguous::sign::FLOAT,
                ("usign", DType::BF16) => contiguous::sign::BFLOAT,
                ("usign", DType::I64) => contiguous::sign::I64,
                (name, dtype) => {
                    crate::bail!("Metal contiguous unary {name} {dtype:?} not implemented")
                }
            };

            hanzo_metal_kernels::call_unary_contiguous(
                &device.device,
                &encoder,
                &device.kernels,
                kernel_name,
                dtype.size_in_bytes(),
                el_count,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;
        } else {
            use hanzo_metal_kernels::unary::strided;
            let kernel_name = match (B::KERNEL, dtype) {
                ("ucos", DType::F32) => strided::cos::FLOAT,
                ("usin", DType::F32) => strided::sin::FLOAT,
                ("usqr", DType::F32) => strided::sqr::FLOAT,
                ("usqrt", DType::F32) => strided::sqrt::FLOAT,
                ("uneg", DType::F32) => strided::neg::FLOAT,
                ("uexp", DType::F32) => strided::exp::FLOAT,
                ("ulog", DType::F32) => strided::log::FLOAT,
                ("ugelu", DType::F32) => strided::gelu::FLOAT,
                ("ugelu_erf", DType::F32) => strided::gelu_erf::FLOAT,
                ("uerf", DType::F32) => strided::erf::FLOAT,
                ("usilu", DType::F32) => strided::silu::FLOAT,
                ("uabs", DType::F32) => strided::abs::FLOAT,
                ("uceil", DType::F32) => strided::ceil::FLOAT,
                ("ufloor", DType::F32) => strided::floor::FLOAT,
                ("urelu", DType::F32) => strided::relu::FLOAT,
                ("uround", DType::F32) => strided::round::FLOAT,
                ("utanh", DType::F32) => strided::tanh::FLOAT,

                ("ucos", DType::F16) => strided::cos::HALF,
                ("usin", DType::F16) => strided::sin::HALF,
                ("usqr", DType::F16) => strided::sqr::HALF,
                ("usqrt", DType::F16) => strided::sqrt::HALF,
                ("uneg", DType::F16) => strided::neg::HALF,
                ("uexp", DType::F16) => strided::exp::HALF,
                ("ulog", DType::F16) => strided::log::HALF,
                ("ugelu", DType::F16) => strided::gelu::HALF,
                ("ugelu_erf", DType::F16) => strided::gelu_erf::HALF,
                ("uerf", DType::F16) => strided::erf::HALF,
                ("usilu", DType::F16) => strided::silu::HALF,
                ("uabs", DType::F16) => strided::abs::HALF,
                ("uceil", DType::F16) => strided::ceil::HALF,
                ("ufloor", DType::F16) => strided::floor::HALF,
                ("urelu", DType::F16) => strided::relu::HALF,
                ("uround", DType::F16) => strided::round::HALF,
                ("utanh", DType::F16) => strided::tanh::HALF,

                ("ucos", DType::BF16) => strided::cos::BFLOAT,
                ("usin", DType::BF16) => strided::sin::BFLOAT,
                ("usqr", DType::BF16) => strided::sqr::BFLOAT,
                ("usqrt", DType::BF16) => strided::sqrt::BFLOAT,
                ("uneg", DType::BF16) => strided::neg::BFLOAT,
                ("uexp", DType::BF16) => strided::exp::BFLOAT,
                ("ulog", DType::BF16) => strided::log::BFLOAT,
                ("ugelu", DType::BF16) => strided::gelu::BFLOAT,
                ("ugelu_erf", DType::BF16) => strided::gelu_erf::BFLOAT,
                ("uerf", DType::BF16) => strided::erf::BFLOAT,
                ("usilu", DType::BF16) => strided::silu::BFLOAT,
                ("uabs", DType::BF16) => strided::abs::BFLOAT,
                ("uceil", DType::BF16) => strided::ceil::BFLOAT,
                ("ufloor", DType::BF16) => strided::floor::BFLOAT,
                ("urelu", DType::BF16) => strided::relu::BFLOAT,
                ("uround", DType::BF16) => strided::round::BFLOAT,
                ("utanh", DType::BF16) => strided::tanh::BFLOAT,

                (name, dtype) => {
                    crate::bail!("Metal strided unary {name} {dtype:?} not implemented")
                }
            };
            let dst = BufferOffset::zero_offset(&buffer);
            hanzo_metal_kernels::call_unary_strided(
                &device.device,
                &encoder,
                &device.kernels,
                kernel_name,
                layout.dims(),
                src,
                layout.stride(),
                dst,
            )
            .map_err(MetalError::from)?;
        }

        Ok(Self::new(buffer, device.clone(), el_count, dtype))
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.binary(B::KERNEL, rhs, lhs_l, rhs_l)
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        let device = self.device.clone();
        let shape = t_l.shape();
        let dims = shape.dims();
        let el = shape.elem_count();
        let dtype = t.dtype;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size_for(el, dtype)
            .with_label("where")
            .build()?;
        let encoder = self.device.command_encoder()?;
        if t.dtype() != f.dtype() {
            crate::bail!(
                "Invalid where: different dtypes for values {:?} != {:?}",
                t.dtype(),
                f.dtype()
            );
        }
        let name = match (self.dtype, t.dtype()) {
            (DType::U8, DType::F32) => "where_u8_f32",
            (DType::U32, DType::F32) => "where_u32_f32",
            (DType::U8, DType::BF16) => "where_u8_bf16",
            (DType::U8, DType::F16) => "where_u8_f16",
            (DType::U8, DType::I64) => "where_u8_i64",
            (DType::U8, DType::U32) => "where_u8_u32",
            (DType::U8, DType::U8) => "where_u8_u8",
            (left, right) => crate::bail!("Metal where_cond {left:?} {right:?} not implemented"),
        };
        let src = buffer_o(&self.buffer, layout, self.dtype);
        let t = buffer_o(&t.buffer, t_l, t.dtype);
        let f = buffer_o(&f.buffer, f_l, f.dtype);
        hanzo_metal_kernels::call_where_cond(
            &device.device,
            &encoder,
            &device.kernels,
            name,
            dtype.size_in_bytes(),
            dims,
            src,
            layout.stride(),
            layout.is_contiguous(),
            t,
            t_l.stride(),
            t_l.is_contiguous(),
            f,
            f_l.stride(),
            f_l.is_contiguous(),
            &buffer,
        )
        .map_err(MetalError::from)?;
        Ok(Self::new(buffer, device, el, dtype))
    }

    fn conv1d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv1D,
    ) -> Result<Self> {
        let device = self.device().clone();
        let shape = layout.shape();
        let dims = shape.dims();
        let strides = layout.stride();

        let stride = params.stride;
        let dilation = params.dilation;
        let padding = params.padding;
        let k_size = params.k_size;
        let l_out = (dims[2] + 2 * padding - dilation * (k_size - 1) - 1) / stride + 1;
        let dst_el = dims[0] * l_out * dims[1] * k_size;
        let dst = self
            .device
            .new_buffer_builder()
            .with_size_for(dst_el, self.dtype)
            .with_label("conv1d_im2col")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let name = match self.dtype {
            DType::F32 => "im2col1d_f32",
            DType::F16 => "im2col1d_f16",
            DType::BF16 => "im2col1d_bf16",
            DType::U8 => "im2col1d_u8",
            DType::U32 => "im2col1d_u32",
            dtype => crate::bail!("Metal conv1d {dtype:?} not implemented"),
        };
        let src = buffer_o(&self.buffer, layout, self.dtype);
        hanzo_metal_kernels::call_im2col1d_strided(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            layout.shape().dims(),
            strides,
            (k_size, stride, padding, dilation),
            src,
            &dst,
        )
        .map_err(MetalError::from)?;
        drop(encoder);
        let col = Self {
            buffer: dst,
            device,
            count: dst_el,
            dtype: self.dtype,
        };
        let l_out = params.l_out();
        let b = params.b_size;
        let n = params.c_out;
        let k = params.k_size * params.c_in;
        let m = l_out;
        let col_l = Layout::contiguous((b, m, k));
        let res = if kernel_l.is_contiguous() {
            let kernel_l = Layout::contiguous_with_offset((1, n, k), kernel_l.start_offset())
                .transpose(1, 2)?
                .broadcast_as((b, k, n))?;
            col.matmul(kernel, (b, m, n, k), &col_l, &kernel_l)?
        } else {
            // Make the kernel contiguous if not already the case. copy_strided_src writes the
            // materialized kernel starting at offset 0, so that buffer, read at offset 0, is what
            // the matmul takes -- not the original strided one at its own start offset.
            let mut kernel_c = self.device().zeros_impl(kernel_l.shape(), kernel.dtype())?;
            kernel.copy_strided_src(&mut kernel_c, 0, kernel_l)?;
            let kernel_l = Layout::contiguous_with_offset((1, n, k), 0)
                .transpose(1, 2)?
                .broadcast_as((b, k, n))?;
            col.matmul(&kernel_c, (b, m, n, k), &col_l, &kernel_l)?
        };
        let res_l = Layout::contiguous((b, l_out, n)).transpose(1, 2)?;
        let mut res_t = self.device().zeros_impl(res_l.shape(), res.dtype())?;
        res.copy_strided_src(&mut res_t, 0, &res_l)?;
        Ok(res_t)
    }

    fn conv_transpose1d(
        &self,
        layout: &Layout,
        k: &Self,
        k_layout: &Layout,
        params: &ParamsConvTranspose1D,
    ) -> Result<Self> {
        const USE_COL2IM_CONV1D_TR: bool = true;

        let can_use_col2im = k_layout.is_contiguous()
            && params.dilation == 1
            && params.padding == 0
            && params.output_padding == 0;
        let l_out = params.l_out();
        let dst_el = params.c_out * l_out * params.b_size;

        let buffer = if USE_COL2IM_CONV1D_TR && can_use_col2im {
            let (b_size, c_in, l_in) = layout.shape().dims3()?;
            let (c_in2, c_out, k_size) = k_layout.shape().dims3()?;
            if c_in != c_in2 {
                crate::bail!(
                    "convtr1d: shape mismatch on c_in {:?} {:?}",
                    layout.shape(),
                    k_layout.shape()
                )
            }
            let buffer = self
                .device
                .new_buffer_builder()
                .with_size_for(dst_el, self.dtype)
                .with_label("conv_transpose1d")
                .build()?;

            let name = match self.dtype {
                DType::F32 => "col2im1d_f32",
                DType::F16 => "col2im1d_f16",
                DType::BF16 => "col2im1d_bf16",
                DType::U32 => "col2im1d_u32",
                DType::U8 => "col2im1d_u8",
                dtype => crate::bail!("metal col2im1d {dtype:?} not implemented"),
            };
            let col = {
                // This merges the last two dimensions of the kernel together.
                let kernel_l_mm = Layout::new(
                    (b_size, c_in, k_size * c_out).into(),
                    vec![0, k_size * c_out, 1],
                    k_layout.start_offset(),
                );
                self.matmul(
                    k,
                    (b_size, l_in, c_out * k_size, c_in),
                    &layout.transpose(1, 2)?,
                    &kernel_l_mm,
                )?
            };
            // It is important for the command encoder to be obtained *after* the matmul
            // kernel has run, otherwise we might use a command-buffer that has been committed
            // already resulting in the following error.
            // _status < MTLCommandBufferStatusCommitted >
            // -[IOGPUMetalCommandBuffer setCurrentCommandEncoder:]
            let encoder = self.device.command_encoder()?;
            hanzo_metal_kernels::call_col2im1d(
                &self.device.device,
                &encoder,
                &self.device.kernels,
                name,
                &[b_size, l_in, c_out, k_size],
                params.k_size,
                params.stride,
                BufferOffset::zero_offset(&col.buffer),
                &buffer,
            )
            .map_err(MetalError::from)?;
            buffer
        } else {
            let buffer = self
                .device
                .new_buffer_builder()
                .with_size_for(dst_el, self.dtype)
                .with_label("conv_transpose1d")
                .build()?;

            let encoder = self.device.command_encoder()?;
            let name = match self.dtype {
                DType::F32 => "conv_transpose1d_f32",
                DType::F16 => "conv_transpose1d_f16",
                DType::BF16 => "conv_transpose1d_bf16",
                DType::U32 => "conv_transpose1d_u32",
                DType::U8 => "conv_transpose1d_u8",
                dtype => crate::bail!("Metal conv_transpose1d {dtype:?} not implemented"),
            };
            hanzo_metal_kernels::call_conv_transpose1d(
                &self.device.device,
                &encoder,
                &self.device.kernels,
                name,
                params.dilation,
                params.stride,
                params.padding,
                params.output_padding,
                params.c_out,
                l_out,
                params.b_size,
                layout.dims(),
                layout.stride(),
                k_layout.dims(),
                k_layout.stride(),
                &self.buffer,
                layout.start_offset() * self.dtype.size_in_bytes(),
                &k.buffer,
                k_layout.start_offset() * k.dtype.size_in_bytes(),
                &buffer,
            )
            .map_err(MetalError::from)?;
            buffer
        };
        Ok(Self::new(buffer, self.device.clone(), dst_el, self.dtype))
    }

    fn conv2d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv2D,
    ) -> Result<Self> {
        let device = self.device().clone();
        let shape = layout.shape();
        let dims = shape.dims();

        let stride = params.stride;
        let dilation = params.dilation;
        let padding = params.padding;
        let h_k = params.k_h;
        let w_k = params.k_w;
        let h = dims[2];
        let w = dims[3];
        let h_out = (h + 2 * padding - dilation * (h_k - 1) - 1) / stride + 1;
        let w_out = (w + 2 * padding - dilation * (w_k - 1) - 1) / stride + 1;
        let dst_el = dims[0] * h_out * w_out * dims[1] * h_k * w_k;

        let dst = self
            .device
            .new_buffer_builder()
            .with_size_for(dst_el, self.dtype)
            .with_label("conv2d_im2col")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let name = match self.dtype {
            DType::F32 => "im2col_f32",
            DType::F16 => "im2col_f16",
            DType::BF16 => "im2col_bf16",
            DType::U8 => "im2col_u8",
            DType::U32 => "im2col_u32",
            dtype => crate::bail!("Metal conv2d {dtype:?} not implemented"),
        };
        let src = buffer_o(&self.buffer, layout, self.dtype);
        hanzo_metal_kernels::call_im2col_strided(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            layout.shape().dims(),
            layout.stride(),
            (h_k, w_k, stride, padding, dilation),
            src,
            &dst,
        )
        .map_err(MetalError::from)?;
        drop(encoder);
        let col = Self {
            buffer: dst,
            device,
            count: dst_el,
            dtype: self.dtype,
        };
        let h_out = params.out_h();
        let w_out = params.out_w();
        let b = params.b_size;
        let n = params.c_out;
        let k = params.k_h * params.k_w * params.c_in;
        let m = h_out * w_out;
        let col_l = Layout::contiguous((b, m, k));
        let res = if kernel_l.is_contiguous() {
            let kernel_l = Layout::contiguous_with_offset((1, n, k), kernel_l.start_offset())
                .transpose(1, 2)?
                .broadcast_as((b, k, n))?;
            col.matmul(kernel, (b, m, n, k), &col_l, &kernel_l)?
        } else {
            // Make the kernel contiguous if not already the case. copy_strided_src writes the
            // materialized kernel starting at offset 0, so that buffer, read at offset 0, is what
            // the matmul takes -- not the original strided one at its own start offset.
            let mut kernel_c = self.device().zeros_impl(kernel_l.shape(), kernel.dtype())?;
            kernel.copy_strided_src(&mut kernel_c, 0, kernel_l)?;
            let kernel_l = Layout::contiguous_with_offset((1, n, k), 0)
                .transpose(1, 2)?
                .broadcast_as((b, k, n))?;
            col.matmul(&kernel_c, (b, m, n, k), &col_l, &kernel_l)?
        };
        let res_l = Layout::contiguous((b, h_out, w_out, n))
            .transpose(1, 2)?
            .transpose(1, 3)?;
        let mut res_t = self.device().zeros_impl(res_l.shape(), res.dtype())?;
        res.copy_strided_src(&mut res_t, 0, &res_l)?;
        Ok(res_t)
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConvTranspose2D,
    ) -> Result<Self> {
        // Kernel shape: (c_in_k, c_out, h_k, w_k)
        // Input shape: (b_size, c_in, h_in, w_in)
        let (out_w, out_h) = (params.out_w(), params.out_h());
        let dst_el = params.c_out * out_w * out_h * params.b_size;

        let dims = l.dims();
        if dims.len() != 4 {
            crate::bail!("unexpected input shape for conv_transpose2d {dims:?}, expected 4")
        }

        let k_dims = kernel_l.dims();
        if k_dims.len() != 4 {
            crate::bail!("unexpected kernel shape for conv_transpose2d {k_dims:?}, expected 4")
        }

        let buffer = self
            .device
            .new_buffer_builder()
            .with_size_for(dst_el, self.dtype)
            .with_label("conv_transpose2d")
            .build()?;

        let encoder = self.device.command_encoder()?;

        let name = match self.dtype {
            DType::F32 => "conv_transpose2d_f32",
            DType::F16 => "conv_transpose2d_f16",
            DType::BF16 => "conv_transpose2d_bf16",
            dtype => crate::bail!("Metal conv_transpose2d {dtype:?} not implemented"),
        };

        hanzo_metal_kernels::call_conv_transpose2d(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            CallConvTranspose2dCfg {
                dilation: params.dilation,
                stride: params.stride,
                padding: params.padding,
                output_padding: params.output_padding,
                c_out: params.c_out,
                out_h,
                out_w,
                b_size: params.b_size,
                input_dims: l.dims(),
                input_stride: l.stride(),
                kernel_dims: kernel_l.dims(),
                kernel_stride: kernel_l.stride(),
                input_offset: l.start_offset() * self.dtype.size_in_bytes(),
                kernel_offset: kernel_l.start_offset() * kernel.dtype.size_in_bytes(),
            },
            &self.buffer,
            &kernel.buffer,
            &buffer,
        )
        .map_err(MetalError::from)?;
        Ok(Self::new(buffer, self.device.clone(), dst_el, self.dtype))
    }

    fn avg_pool2d(
        &self,
        inp_l: &Layout,
        (w_k, h_k): (usize, usize),
        (w_stride, h_stride): (usize, usize),
    ) -> Result<Self> {
        let shape = inp_l.shape();
        let (b_size, channels, width, height) = shape.dims4()?;
        let strides = inp_l.stride();
        let name = match self.dtype {
            DType::F32 => "avg_pool2d_f32",
            DType::F16 => "avg_pool2d_f16",
            DType::BF16 => "avg_pool2d_bf16",
            DType::U8 => "avg_pool2d_u8",
            DType::U32 => "avg_pool2d_u32",
            dtype => crate::bail!("Metal avg_pool2d {dtype:?} not implemented"),
        };
        let out_w = (width - w_k) / w_stride + 1;
        let out_h = (height - h_k) / h_stride + 1;
        let dst_el = out_w * out_h * b_size * channels;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size_for(dst_el, self.dtype)
            .with_label("avg_pool2d")
            .build()?;
        let encoder = self.device.command_encoder()?;
        hanzo_metal_kernels::call_pool2d(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            inp_l.dims(),
            strides,
            out_w,
            out_h,
            w_k,
            h_k,
            w_stride,
            h_stride,
            &self.buffer,
            &buffer,
        )
        .map_err(MetalError::from)?;
        Ok(Self::new(buffer, self.device.clone(), dst_el, self.dtype))
    }

    fn max_pool2d(
        &self,
        inp_l: &Layout,
        (w_k, h_k): (usize, usize),
        (w_stride, h_stride): (usize, usize),
    ) -> Result<Self> {
        let shape = inp_l.shape();
        let (b_size, channels, width, height) = shape.dims4()?;
        let strides = inp_l.stride();
        let name = match self.dtype {
            DType::F32 => "max_pool2d_f32",
            DType::F16 => "max_pool2d_f16",
            DType::BF16 => "max_pool2d_bf16",
            DType::U8 => "max_pool2d_u8",
            DType::U32 => "max_pool2d_u32",
            dtype => crate::bail!("Metal max_pool2d {dtype:?} not implemented"),
        };
        let out_w = (width - w_k) / w_stride + 1;
        let out_h = (height - h_k) / h_stride + 1;
        let dst_el = out_w * out_h * b_size * channels;
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size_for(dst_el, self.dtype)
            .with_label("max_pool2d")
            .build()?;
        let encoder = self.device.command_encoder()?;
        hanzo_metal_kernels::call_pool2d(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            inp_l.dims(),
            strides,
            out_w,
            out_h,
            w_k,
            h_k,
            w_stride,
            h_stride,
            &self.buffer,
            &buffer,
        )
        .map_err(MetalError::from)?;
        Ok(Self::new(buffer, self.device.clone(), dst_el, self.dtype))
    }

    fn upsample_nearest1d(&self, _: &Layout, _: usize) -> Result<Self> {
        crate::bail!("Metal upsample_nearest1d not implemented")
    }

    fn upsample_nearest2d(&self, inp_l: &Layout, out_w: usize, out_h: usize) -> Result<Self> {
        // let inp = &inp.slice(inp_l.start_offset()..);
        let shape = inp_l.shape();
        let dims = shape.dims();
        let strides = inp_l.stride();
        if dims.len() != 4 {
            crate::bail!("unexpected input shape for upsample {dims:?}")
        }
        let name = match self.dtype {
            DType::F32 => "upsample_nearest2d_f32",
            DType::F16 => "upsample_nearest2d_f16",
            DType::BF16 => "upsample_nearest2d_bf16",
            DType::U8 => "upsample_nearest2d_u8",
            DType::U32 => "upsample_nearest2d_u32",
            dtype => crate::bail!("Metal upsample_nearest2d {dtype:?} not implemented"),
        };

        let dst_el = out_w * out_h * dims[0] * dims[1];
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size_for(dst_el, self.dtype)
            .with_label("upsample_nearest2d")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&self.buffer, inp_l, self.dtype);
        hanzo_metal_kernels::call_upsample_nearest_2d(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            dims,
            strides,
            out_w,
            out_h,
            src,
            &buffer,
        )
        .map_err(MetalError::from)?;
        Ok(Self::new(buffer, self.device.clone(), dst_el, self.dtype))
    }

    fn upsample_bilinear2d(
        &self,
        inp_l: &Layout,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        let shape = inp_l.shape();
        let dims = shape.dims();
        let strides = inp_l.stride();

        if dims.len() != 4 {
            crate::bail!("unexpected input shape for upsample_bilinear2d {dims:?}")
        }

        let name = match self.dtype {
            DType::F32 => "upsample_bilinear2d_f32",
            DType::F16 => "upsample_bilinear2d_f16",
            DType::BF16 => "upsample_bilinear2d_bf16",
            DType::U8 => "upsample_bilinear2d_u8",
            DType::U32 => "upsample_bilinear2d_u32",
            dtype => crate::bail!("Metal upsample_bilinear2d {dtype:?} not implemented"),
        };

        let dst_el = out_w * out_h * dims[0] * dims[1];
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size_for(dst_el, self.dtype)
            .with_label("upsample_bilinear2d")
            .build()?;

        let encoder = self.device.command_encoder()?;

        let src = buffer_o(&self.buffer, inp_l, self.dtype);
        hanzo_metal_kernels::call_upsample_bilinear_2d(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            dims,
            strides,
            out_w,
            out_h,
            align_corners,
            scale_h,
            scale_w,
            src,
            &buffer,
        )
        .map_err(MetalError::from)?;

        Ok(Self::new(buffer, self.device.clone(), dst_el, self.dtype))
    }

    fn gather(&self, src_l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        if !ids_l.is_contiguous() {
            return Err(crate::Error::RequiresContiguous { op: "gather" }.bt());
        };
        let ids_el = ids_l.dims()[dim];
        let dst_el = ids_l.shape().elem_count();
        let dtype = self.dtype;
        let device = self.device();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(dst_el, dtype)
            .with_label("gather")
            .build()?;
        let name = match (ids.dtype, self.dtype) {
            (DType::U8, DType::U8) => "gather_u8_u8",
            (DType::U8, DType::F32) => "gather_u8_f32",
            (DType::U8, DType::F16) => "gather_u8_f16",
            (DType::U8, DType::BF16) => "gather_u8_bf16",
            (DType::U8, DType::U32) => "gather_u8_u32",
            (DType::U8, DType::I64) => "gather_u8_i64",
            (DType::U32, DType::F32) => "gather_u32_f32",
            (DType::U32, DType::F16) => "gather_u32_f16",
            (DType::U32, DType::BF16) => "gather_u32_bf16",
            (DType::U32, DType::U32) => "gather_u32_u32",
            (DType::U32, DType::I64) => "gather_u32_i64",
            (DType::I64, DType::F32) => "gather_i64_f32",
            (DType::I64, DType::F16) => "gather_i64_f16",
            (DType::I64, DType::BF16) => "gather_i64_bf16",
            (DType::I64, DType::U32) => "gather_i64_u32",
            (DType::I64, DType::I64) => "gather_i64_i64",
            (left, right) => crate::bail!("Metal gather {left:?} {right:?} not implemented"),
        };
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&self.buffer, src_l, dtype);
        let ids = buffer_o(&ids.buffer, ids_l, ids.dtype);
        hanzo_metal_kernels::call_gather(
            &device.device,
            &encoder,
            &self.device.kernels,
            name,
            src_l.dims(),
            ids_el,
            dim,
            src,
            ids,
            &buffer,
        )
        .map_err(MetalError::from)?;
        Ok(Self::new(buffer, device.clone(), dst_el, dtype))
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        if !l.is_contiguous() || !ids_l.is_contiguous() || !src_l.is_contiguous() {
            return Err(crate::Error::RequiresContiguous { op: "scatter" }.bt());
        };
        let name = match (ids.dtype, self.dtype) {
            (DType::U8, DType::F32) => "s_u8_f32",
            (DType::U8, DType::F16) => "s_u8_f16",
            (DType::U8, DType::BF16) => "s_u8_bf16",
            (DType::U32, DType::U32) => "s_u32_u32",
            (DType::U32, DType::F32) => "s_u32_f32",
            (DType::U32, DType::F16) => "s_u32_f16",
            (DType::U32, DType::BF16) => "s_u32_bf16",
            (DType::I64, DType::F32) => "s_i64_f32",
            (DType::I64, DType::F16) => "s_i64_f16",
            (DType::I64, DType::BF16) => "s_i64_bf16",
            _ => Err(MetalError::UnexpectedDType {
                msg: "scatter ids should be u8/u32/i64",
                expected: DType::U32,
                got: ids.dtype(),
            })?,
        };
        let encoder = self.device.command_encoder()?;
        let dst = buffer_o(&self.buffer, l, self.dtype);
        let src = buffer_o(&src.buffer, src_l, src.dtype);
        let ids = buffer_o(&ids.buffer, ids_l, ids.dtype);
        hanzo_metal_kernels::call_scatter(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            src_l.dims(),
            l.dims(),
            dim,
            src,
            ids,
            dst,
        )
        .map_err(MetalError::from)?;
        Ok(())
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        if !l.is_contiguous() || !ids_l.is_contiguous() || !src_l.is_contiguous() {
            return Err(crate::Error::RequiresContiguous { op: "scatter-add" }.bt());
        };
        let name = match (ids.dtype, self.dtype) {
            (DType::U8, DType::F32) => "sa_u8_f32",
            (DType::U8, DType::F16) => "sa_u8_f16",
            (DType::U8, DType::BF16) => "sa_u8_bf16",
            (DType::U32, DType::U32) => "sa_u32_u32",
            (DType::U32, DType::F32) => "sa_u32_f32",
            (DType::U32, DType::F16) => "sa_u32_f16",
            (DType::U32, DType::BF16) => "sa_u32_bf16",
            (DType::I64, DType::F32) => "sa_i64_f32",
            (DType::I64, DType::F16) => "sa_i64_f16",
            (DType::I64, DType::BF16) => "sa_i64_bf16",
            _ => Err(MetalError::UnexpectedDType {
                msg: "scatter-add ids should be u8/u32/i64",
                expected: DType::U32,
                got: ids.dtype(),
            })?,
        };
        let encoder = self.device.command_encoder()?;
        let dst = buffer_o(&self.buffer, l, self.dtype);
        let src = buffer_o(&src.buffer, src_l, src.dtype);
        let ids = buffer_o(&ids.buffer, ids_l, ids.dtype);
        hanzo_metal_kernels::call_scatter(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            src_l.dims(),
            l.dims(),
            dim,
            src,
            ids,
            dst,
        )
        .map_err(MetalError::from)?;
        Ok(())
    }

    fn index_select(&self, ids: &Self, src_l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        if !ids_l.is_contiguous() {
            crate::bail!("Metal index_select requires contiguous ids")
        }
        let left_size: usize = src_l.dims()[..dim].iter().product();
        let right_size: usize = src_l.dims()[dim + 1..].iter().product();
        let ids_el = ids_l.shape().elem_count();
        let dst_el = ids_el * left_size * right_size;
        let dtype = self.dtype;
        let device = self.device();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(dst_el, dtype)
            .with_label("index_select")
            .build()?;
        let name = match (ids.dtype, self.dtype) {
            (DType::U8, DType::U8) => "is_u8_u8",
            (DType::U8, DType::U32) => "is_u8_u32",
            (DType::U8, DType::I64) => "is_u8_i64",
            (DType::U8, DType::BF16) => "is_u8_bf16",
            (DType::U8, DType::F32) => "is_u8_f32",
            (DType::U8, DType::F16) => "is_u8_f16",

            (DType::U32, DType::U8) => "is_u32_u8",
            (DType::U32, DType::U32) => "is_u32_u32",
            (DType::U32, DType::I64) => "is_u32_i64",
            (DType::U32, DType::F32) => "is_u32_f32",
            (DType::U32, DType::F16) => "is_u32_f16",
            (DType::U32, DType::BF16) => "is_u32_bf16",

            (DType::I64, DType::U8) => "is_i64_u8",
            (DType::I64, DType::U32) => "is_i64_u32",
            (DType::I64, DType::I64) => "is_i64_i64",
            (DType::I64, DType::F32) => "is_i64_f32",
            (DType::I64, DType::F16) => "is_i64_f16",
            (DType::I64, DType::BF16) => "is_i64_bf16",

            (left, right) => {
                crate::bail!("Metal contiguous index_select {left:?} {right:?} not implemented")
            }
        };
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&self.buffer, src_l, dtype);
        let ids = buffer_o(&ids.buffer, ids_l, ids.dtype);
        hanzo_metal_kernels::call_index_select(
            &device.device,
            &encoder,
            &self.device.kernels,
            name,
            src_l.dims(),
            ids_el,
            dim,
            src_l.is_contiguous(),
            src_l.dims(),
            src_l.stride(),
            src,
            ids,
            &buffer,
        )
        .map_err(MetalError::from)?;
        Ok(Self::new(buffer, device.clone(), dst_el, dtype))
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let mut acc = self.device.zeros_impl(l.shape(), self.dtype())?;
        self.copy_strided_src(&mut acc, 0, l)?;
        if !ids_l.is_contiguous() || !src_l.is_contiguous() {
            return Err(crate::Error::RequiresContiguous { op: "index-add" }.bt());
        };
        let name = match (ids.dtype, self.dtype) {
            (DType::I64, DType::BF16) => "ia_i64_bf16",
            (DType::I64, DType::F16) => "ia_i64_f16",
            (DType::I64, DType::F32) => "ia_i64_f32",
            (DType::I64, DType::I64) => "ia_i64_i64",
            (DType::I64, DType::U32) => "ia_i64_u32",
            (DType::I64, DType::U8) => "ia_i64_u8",

            (DType::U32, DType::BF16) => "ia_u32_bf16",
            (DType::U32, DType::F16) => "ia_u32_f16",
            (DType::U32, DType::F32) => "ia_u32_f32",
            (DType::U32, DType::I64) => "ia_u32_i64",
            (DType::U32, DType::U32) => "ia_u32_u32",
            (DType::U32, DType::U8) => "ia_u32_u8",

            (DType::U8, DType::BF16) => "ia_u8_bf16",
            (DType::U8, DType::F16) => "ia_u8_f16",
            (DType::U8, DType::F32) => "ia_u8_f32",
            (DType::U8, DType::I64) => "ia_u8_i64",
            (DType::U8, DType::U32) => "ia_u8_u32",
            (DType::U8, DType::U8) => "ia_u8_u8",

            _ => Err(MetalError::UnexpectedDType {
                msg: "index-add ids should be u8/u32/i64",
                expected: DType::U32,
                got: ids.dtype(),
            })?,
        };
        let encoder = self.device.command_encoder()?;
        let src = buffer_o(&src.buffer, src_l, src.dtype);
        let ids = buffer_o(&ids.buffer, ids_l, ids.dtype);
        hanzo_metal_kernels::call_index_add(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            name,
            src_l.dims(),
            l.dims(),
            ids_l.dims(),
            dim,
            src,
            ids,
            &acc.buffer,
        )
        .map_err(MetalError::from)?;
        Ok(acc)
    }

    fn matmul(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size_for(b * m * n, self.dtype)
            .with_label("matmul")
            .build()?;
        let encoder = self.device.command_encoder()?;
        let dtype = match self.dtype {
            DType::F32 => hanzo_metal_kernels::GemmDType::F32,
            DType::F16 => hanzo_metal_kernels::GemmDType::F16,
            DType::BF16 => hanzo_metal_kernels::GemmDType::BF16,
            dtype => {
                return Err(
                    MetalError::Message(format!("mlx matmul doesn't support {dtype:?}")).into(),
                )
            }
        };
        hanzo_metal_kernels::call_mlx_gemm(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            dtype,
            (b, m, n, k),
            lhs_l.stride(),
            lhs_l.start_offset() * self.dtype.size_in_bytes(),
            &self.buffer,
            rhs_l.stride(),
            rhs_l.start_offset() * rhs.dtype.size_in_bytes(),
            &rhs.buffer,
            &buffer,
        )
        .map_err(MetalError::from)?;

        Ok(Self::new(
            buffer,
            self.device.clone(),
            b * m * n,
            self.dtype(),
        ))
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        if self.dtype() != dst.dtype() {
            crate::bail!(
                "copy2d with inconsistent dtypes {:?} {:?}",
                self.dtype(),
                dst.dtype()
            )
        }
        if src_s == d2 && dst_s == d2 {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("copy2d_contiguous");
            let src_offset = src_o * self.dtype.size_in_bytes();
            let length = d1 * d2 * self.dtype.size_in_bytes();
            let dst_offset = dst_o * dst.dtype().size_in_bytes();
            blit.copy_from_buffer(&self.buffer, src_offset, dst.buffer(), dst_offset, length);
        } else {
            let el_count = d1 * d2;
            if el_count == 0 {
                return Ok(());
            }
            let kernel_name = match self.dtype {
                DType::F32 => hanzo_metal_kernels::copy2d::FLOAT,
                DType::F16 => hanzo_metal_kernels::copy2d::HALF,
                DType::BF16 => hanzo_metal_kernels::copy2d::BFLOAT,
                DType::I64 => hanzo_metal_kernels::copy2d::I64,
                DType::I32 => hanzo_metal_kernels::copy2d::I32,
                DType::I16 => hanzo_metal_kernels::copy2d::I16,
                DType::U32 => hanzo_metal_kernels::copy2d::U32,
                DType::U8 => hanzo_metal_kernels::copy2d::U8,
                dtype => crate::bail!("Metal copy2d {dtype:?} not implemented"),
            };
            let encoder = self.device.command_encoder()?;
            hanzo_metal_kernels::call_copy2d(
                &self.device.device,
                &encoder,
                &self.device.kernels,
                kernel_name,
                &self.buffer,
                &dst.buffer,
                d1,
                d2,
                src_s,
                dst_s,
                src_o * self.dtype.size_in_bytes(),
                dst_o * self.dtype.size_in_bytes(),
            )
            .map_err(MetalError::from)?;
        }
        Ok(())
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        if src_l.is_contiguous() && self.dtype == dst.dtype() {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("copy_contiguous");
            let src_offset = src_l.start_offset() * self.dtype.size_in_bytes();
            let length = src_l.shape().elem_count() * self.dtype.size_in_bytes();
            let dst_offset = dst_offset * dst.dtype().size_in_bytes();
            blit.copy_from_buffer(&self.buffer, src_offset, dst.buffer(), dst_offset, length);
        } else {
            let src_shape = src_l.shape();
            let el_count = src_shape.elem_count();
            if el_count == 0 {
                return Ok(());
            }
            if self.dtype == dst.dtype() {
                let strides = src_l.stride();
                let ndim = strides.len();
                // Inner blocks are contiguous - eligible for copy2d
                if ndim == 1 || strides[ndim - 1] == 1 {
                    if let crate::StridedBlocks::UniformBlocks {
                        start_offset,
                        block_len,
                        count,
                        src_stride,
                    } = src_l.strided_blocks()
                    {
                        return self.copy2d(
                            dst,
                            count,
                            block_len,
                            src_stride,
                            block_len,
                            start_offset,
                            dst_offset,
                        );
                    }
                    // Non-uniform block stride (a batched transpose, e.g.
                    // `contiguous(x.transpose(1, 2))`): the block starts jump at the outer
                    // axis so a single copy2d cannot express it, but a 3D-gridded copy can,
                    // avoiding the per-element multi-dimensional index divide of the generic
                    // strided kernel. Drop unit dims; usable when at most three non-unit dims
                    // remain with a contiguous innermost dim.
                    if let Some((d0, d1, d2, s0, s1, s2)) = reduce_copy3d(src_l.dims(), strides) {
                        return self.copy3d(
                            dst,
                            d0,
                            d1,
                            d2,
                            s0,
                            s1,
                            s2,
                            src_l.start_offset(),
                            dst_offset,
                        );
                    }
                }
            }
            let kernel_name = match self.dtype {
                DType::F32 => hanzo_metal_kernels::unary::strided::copy::FLOAT,
                DType::F16 => hanzo_metal_kernels::unary::strided::copy::HALF,
                DType::BF16 => hanzo_metal_kernels::unary::strided::copy::BFLOAT,
                DType::I64 => hanzo_metal_kernels::unary::strided::copy::I64,
                DType::U32 => hanzo_metal_kernels::unary::strided::copy::U32,
                DType::U8 => hanzo_metal_kernels::unary::strided::copy::U8,
                dtype => crate::bail!("Metal copy_strided {dtype:?} not implemented"),
            };
            let src = buffer_o(&self.buffer, src_l, self.dtype);
            let dst = BufferOffset {
                buffer: &dst.buffer,
                offset_in_bytes: dst_offset * dst.dtype.size_in_bytes(),
            };
            let encoder = self.device.command_encoder()?;
            hanzo_metal_kernels::call_unary_strided(
                &self.device.device,
                &encoder,
                &self.device.kernels,
                kernel_name,
                src_l.dims(),
                src,
                src_l.stride(),
                dst,
            )
            .map_err(MetalError::from)?;
        }
        Ok(())
    }
}

impl MetalStorage {
    /// Coalesced copy of a strided source with a contiguous innermost dim into a contiguous
    /// destination, over three effective dims. Handles the batched-transpose layout (e.g.
    /// `contiguous(x.transpose(1, 2))`) whose per-block source stride is non-uniform across
    /// the outer axis and so cannot be a single `copy2d`, without falling back to the generic
    /// per-element strided copy (a full multi-dimensional index divide per element).
    #[allow(clippy::too_many_arguments)]
    fn copy3d(
        &self,
        dst: &mut Self,
        d0: usize,
        d1: usize,
        d2: usize,
        s0: usize,
        s1: usize,
        s2: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        if d0 * d1 * d2 == 0 {
            return Ok(());
        }
        let kernel_name = match self.dtype {
            DType::F32 => hanzo_metal_kernels::copy3d::FLOAT,
            DType::F16 => hanzo_metal_kernels::copy3d::HALF,
            DType::BF16 => hanzo_metal_kernels::copy3d::BFLOAT,
            DType::I64 => hanzo_metal_kernels::copy3d::I64,
            DType::I32 => hanzo_metal_kernels::copy3d::I32,
            DType::I16 => hanzo_metal_kernels::copy3d::I16,
            DType::U32 => hanzo_metal_kernels::copy3d::U32,
            DType::U8 => hanzo_metal_kernels::copy3d::U8,
            dtype => crate::bail!("Metal copy3d {dtype:?} not implemented"),
        };
        let encoder = self.device.command_encoder()?;
        encoder.set_label("copy3d");
        hanzo_metal_kernels::call_copy3d(
            &self.device.device,
            &encoder,
            &self.device.kernels,
            kernel_name,
            &self.buffer,
            &dst.buffer,
            d0,
            d1,
            d2,
            s0,
            s1,
            s2,
            src_o * self.dtype.size_in_bytes(),
            dst_o * self.dtype.size_in_bytes(),
        )
        .map_err(MetalError::from)?;
        Ok(())
    }

    pub fn new(buffer: Arc<Buffer>, device: MetalDevice, count: usize, dtype: DType) -> Self {
        Self {
            buffer,
            device,
            count,
            dtype,
        }
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// One F32 dispatch, including slices with nonzero element offsets.
    pub fn rope_i(
        &self,
        layout: &Layout,
        cos: &Self,
        cos_l: &Layout,
        sin: &Self,
        sin_l: &Layout,
    ) -> Result<Self> {
        for t in [self, cos, sin] {
            if t.dtype != DType::F32 || !self.device.same_device(&t.device) {
                crate::bail!("Metal rope_i requires F32 buffers on one device")
            }
        }
        let plan = crate::rope_plan::RopePlan::new(
            layout, cos_l, sin_l, [self.count, cos.count, sin.count],
        )?;
        let output = self.device.new_buffer(plan.count, DType::F32, "rope_i")?;
        if plan.count > 0 {
            use objc2_metal::MTLSize;
            // Bind the whole buffers and place offsets in the inlined
            // parameters. No alignment-sensitive per-view Metal bindings.
            self.device.dispatch_dsl_bindings(
                "rope_interleaved_strided",
                &[
                    DslBinding::In(&self.buffer, 0),
                    DslBinding::In(&cos.buffer, 0),
                    DslBinding::In(&sin.buffer, 0),
                    DslBinding::Out(&output, 0),
                    DslBinding::Bytes(slice_as_bytes(&plan.params)),
                ],
                &[0; 10],
                MTLSize {
                    width: plan.grid.0 as usize,
                    height: plan.grid.1 as usize,
                    depth: 1,
                },
                MTLSize { width: 64, height: 1, depth: 1 },
            )?;
        }
        Ok(Self::new(output, self.device.clone(), plan.count, DType::F32))
    }

    pub fn binary(
        &self,
        op: &'static str,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        fn kernel_name(op: &'static str, dtype: &DType, suffix: &str) -> String {
            format!("{op}_{}{}", dtype.as_str(), suffix)
        }
        let device = self.device();
        let shape = lhs_l.shape();
        let el_count = shape.elem_count();
        let encoder = device.command_encoder()?;
        let lhs = buffer_o(&self.buffer, lhs_l, self.dtype);
        let rhs = buffer_o(&rhs.buffer, rhs_l, rhs.dtype);

        let dtype = match op {
            "eq" | "ne" | "le" | "lt" | "ge" | "gt" => DType::U8,
            _ => self.dtype,
        };
        let lhs_is_scalar = lhs_l.is_scalar_like();
        let rhs_is_scalar = rhs_l.is_scalar_like();
        let lhs_contiguous = lhs_l.is_contiguous();
        let rhs_contiguous = rhs_l.is_contiguous();

        let contiguous_kernel = kernel_name(op, &self.dtype, "");
        let kernel = match (lhs_is_scalar, rhs_is_scalar, lhs_contiguous, rhs_contiguous) {
            (true, true, _, _) => kernel_name(op, &self.dtype, "_scalar"),
            (true, false, _, true) => kernel_name(op, &self.dtype, "_sc"),
            (true, false, _, false) => kernel_name(op, &self.dtype, "_rss"),
            (false, true, true, _) => kernel_name(op, &self.dtype, "_cs"),
            (false, true, false, _) => kernel_name(op, &self.dtype, "_lss"),
            (false, false, true, true) => contiguous_kernel.clone(),
            (false, false, true, false) => kernel_name(op, &self.dtype, "_rstrided"),
            (false, false, false, true) => kernel_name(op, &self.dtype, "_lstrided"),
            (false, false, false, false) => kernel_name(op, &self.dtype, "_strided"),
        };

        let buffer = if kernel == contiguous_kernel {
            let buffer = device
                .new_buffer_builder()
                .with_size_for(el_count, dtype)
                .with_label(op)
                .build()?;
            hanzo_metal_kernels::call_binary_contiguous(
                &device.device,
                &encoder,
                &device.kernels,
                kernel,
                self.dtype.size_in_bytes(),
                el_count,
                lhs,
                rhs,
                &buffer,
            )
            .map_err(MetalError::from)?;
            buffer
        } else {
            let buffer = device
                .new_buffer_builder()
                .with_size_for(el_count, dtype)
                .with_label(op)
                .build()?;
            hanzo_metal_kernels::call_binary_strided(
                &device.device,
                &encoder,
                &device.kernels,
                kernel,
                self.dtype.size_in_bytes(),
                lhs_l.dims(),
                lhs,
                lhs_l.stride(),
                rhs,
                rhs_l.stride(),
                &buffer,
            )
            .map_err(MetalError::from)?;
            buffer
        };
        Ok(Self::new(buffer, device.clone(), el_count, dtype))
    }

    pub(crate) fn to_cpu<T: Clone>(&self) -> Result<Vec<T>> {
        let size = self.count * self.dtype.size_in_bytes();
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size(size)
            .with_label("blit_to_cpu_dst")
            .build()?;
        {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("blit_to_cpu");
            blit.copy_from_buffer(&self.buffer, 0, &buffer, 0, size);
        }
        self.device.flush_and_wait_current()?;
        Ok(read_to_vec(&buffer, self.count))
    }
}

impl BackendDevice for MetalDevice {
    type Storage = MetalStorage;

    fn new(ordinal: usize) -> Result<Self> {
        let device = Device::all().swap_remove(ordinal);
        let command_queue = device.new_command_queue().map_err(MetalError::from)?;
        #[cfg(feature = "metal-debug-labels")]
        command_queue.setLabel(Some(&NSString::from_str("hanzo-ml-metal")));
        let kernels = Arc::new(Kernels::new());
        let residency_set = Arc::new(ResidencySet::new(&device));
        let seed_buf = device
            .new_buffer_with_data(
                [299792458u64].as_ptr() as *const c_void,
                std::mem::size_of::<u64>(),
                RESOURCE_OPTIONS,
            )
            .map_err(MetalError::from)?;
        #[cfg(feature = "metal-debug-labels")]
        seed_buf.set_label("rng_seed");
        residency_set.insert(&seed_buf);
        let seed = Arc::new(Mutex::new(seed_buf));
        let commands = Commands::new(command_queue, &residency_set).map_err(MetalError::from)?;
        Ok(Self {
            id: DeviceId::new(),
            device,
            commands: Arc::new(commands),
            buffers: Arc::new(RwLock::new(HashMap::new())),
            private_buffers: Arc::new(RwLock::new(HashMap::new())),
            kernels,
            seed,
            seed_value: Arc::new(RwLock::new(299792458)),
            residency_set,
            dsl_pipelines: Arc::new(RwLock::new(HashMap::new())),
            dsl_consts: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Metal {
            gpu_id: self.registry_id() as usize,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        self.id == rhs.id
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<MetalStorage> {
        let buffer = self
            .new_buffer_builder()
            .with_size_for(shape.elem_count(), dtype)
            .with_label("alloc-uninit")
            .build()?;
        Ok(MetalStorage::new(
            buffer,
            self.clone(),
            shape.elem_count(),
            dtype,
        ))
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<MetalStorage> {
        let size = shape.elem_count() * dtype.size_in_bytes();
        let buffer = self
            .new_buffer_builder()
            .with_zeros(size)
            .with_label("zeros")
            .build()?;
        Ok(MetalStorage::new(
            buffer,
            self.clone(),
            shape.elem_count(),
            dtype,
        ))
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        let label = "storage_from_slice";
        let (count, buffer) = match T::cpu_storage_ref(s) {
            CpuStorageRef::U8(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::U32(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::I16(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::I32(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::I64(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::BF16(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::F16(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::F32(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::F64(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::F8E4M3(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorageRef::F6E2M3(_)
            | CpuStorageRef::F6E3M2(_)
            | CpuStorageRef::F4(_)
            | CpuStorageRef::F8E8M0(_) => {
                return Err(Error::UnsupportedDTypeForOp(T::DTYPE, "to_dtype").bt())
            }
        };
        Ok(Self::Storage::new(buffer?, self.clone(), count, T::DTYPE))
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<Self::Storage> {
        let label = "storage_from_cpu_storage";
        let (count, buffer) = match storage {
            CpuStorage::U8(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::U32(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::I16(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::I32(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::I64(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::BF16(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::F16(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::F32(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::F64(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::F8E4M3(storage) => (
                storage.len(),
                self.new_buffer_builder()
                    .with_data(storage)
                    .with_label(label)
                    .build(),
            ),
            CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F4(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(Error::UnsupportedDTypeForOp(storage.dtype(), "to_dtype").bt())
            }
        };
        Ok(Self::Storage::new(
            buffer?,
            self.clone(),
            count,
            storage.dtype(),
        ))
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(&storage)
    }

    fn rand_uniform(
        &self,
        shape: &Shape,
        dtype: DType,
        min: f64,
        max: f64,
    ) -> Result<Self::Storage> {
        let name = match dtype {
            DType::F32 => "rand_uniform_f32",
            DType::F16 => "rand_uniform_f16",
            DType::BF16 => "rand_uniform_bf16",
            dtype => crate::bail!("rand_uniform not implemented for {dtype:?}"),
        };
        let buffer = self
            .new_buffer_builder()
            .with_size_for(shape.elem_count(), dtype)
            .with_label("rand_uniform")
            .build()?;
        let encoder = self.command_encoder()?;
        hanzo_metal_kernels::call_random_uniform(
            &self.device,
            &encoder,
            &self.kernels,
            name,
            min as f32,
            max as f32,
            shape.elem_count(),
            &self.seed.lock().unwrap(),
            &buffer,
        )
        .map_err(MetalError::from)?;

        Ok(Self::Storage::new(
            buffer,
            self.clone(),
            shape.elem_count(),
            dtype,
        ))
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        stddev: f64,
    ) -> Result<Self::Storage> {
        let name = match dtype {
            DType::F32 => "rand_normal_f32",
            DType::F16 => "rand_normal_f16",
            DType::BF16 => "rand_normal_bf16",
            dtype => crate::bail!("rand_uniform not implemented for {dtype:?}"),
        };
        let buffer = self
            .new_buffer_builder()
            .with_size_for(shape.elem_count(), dtype)
            .with_label("rand_normal")
            .build()?;
        let encoder = self.command_encoder()?;
        hanzo_metal_kernels::call_random_normal(
            &self.device,
            &encoder,
            &self.kernels,
            name,
            mean as f32,
            stddev as f32,
            shape.elem_count(),
            &self.seed.lock().unwrap(),
            &buffer,
        )
        .map_err(MetalError::from)?;

        Ok(Self::Storage::new(
            buffer,
            self.clone(),
            shape.elem_count(),
            dtype,
        ))
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        *self.seed_value.write().unwrap() = seed;

        let seed_buffer = self.seed.try_lock().map_err(MetalError::from)?;
        let contents = seed_buffer.data();
        unsafe {
            std::ptr::copy_nonoverlapping([seed].as_ptr(), contents as *mut u64, 1);
        }
        seed_buffer.did_modify_range(NSRange::new(0, 8));

        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.seed_value.read().unwrap())
    }

    fn synchronize(&self) -> Result<()> {
        self.wait_until_completed()
    }
}

fn read_to_vec<T: Clone>(buffer: &Buffer, n: usize) -> Vec<T> {
    let ptr = buffer.contents() as *const T;
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts(ptr, n) };
    slice.to_vec()
}

/// A committed DSL (cubecl) Metal artifact: its MSL and the entry point inside it.
#[derive(Debug, Clone, Copy)]
pub struct DslArtifact {
    pub msl: &'static str,
    pub entry: &'static str,
}

macro_rules! dsl_artifacts {
    ($($name:literal => $entry:literal),* $(,)?) => {
        /// Every committed artifact name, for diagnostics and the drift test.
        pub const DSL_ARTIFACTS: &[&str] = &[$($name),*];
        /// Resolve a committed DSL artifact by name.
        pub fn kernel_msl(name: &str) -> Result<DslArtifact> {
            match name {
                $($name => Ok(DslArtifact {
                    msl: include_str!(concat!("../metal/dsl/", $name, ".metal")),
                    entry: $entry,
                }),)*
                _ => Err(MetalError::Message(format!(
                    "no committed DSL MSL artifact for '{name}'"
                ))
                .into()),
            }
        }
    };
}

// The Metal twin of `vulkan_backend::kernel_spv`. A `#[kernel]` authored once in hanzo-kernel is
// lowered to MSL by cubecl-cpp's metal dialect and committed under src/metal/dsl/<artifact>.metal by
// `spirv-offline` for interleaved RoPE or `kernel-gen` for other kernels. Both support `--check`.
// The ARTIFACT name is the pipeline identity: comptime specializations of one kernel (NSG/NR0) share
// cubecl's entry name (kernel + elem suffix; bf16's suffix is empty in cubecl 0.10), so keying on the
// entry would let two tile schedules collide in one cache slot.
dsl_artifacts! {
    "rope_interleaved_strided" => "rope_interleaved_strided",
    "rms_norm_blk" => "rms_norm_blk_f_f32",
    "gemv" => "gemv_f_f32",
    "matvec_pq2_0_gguf_nsg2_nr2_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg2_nr4_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg2_nr8_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg2_nr2_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg2_nr4_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg2_nr8_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg4_nr2_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg4_nr4_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg4_nr8_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg4_nr2_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg4_nr4_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg4_nr8_bf16" => "matvec_pq2_0_gguf_f_",
    "matmul_pq2_0_gguf_bm32_f32" => "matmul_pq2_0_gguf_f_f32",
    "matmul_pq2_0_gguf_bm32_bf16" => "matmul_pq2_0_gguf_f_",
    "matmul_pq2_0_gguf_bm64_f32" => "matmul_pq2_0_gguf_f_f32",
    "matmul_pq2_0_gguf_bm64_bf16" => "matmul_pq2_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg2_nr2_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg2_nr4_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg2_nr8_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg2_nr2_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg2_nr4_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg2_nr8_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg4_nr2_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg4_nr4_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg4_nr8_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg4_nr2_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg4_nr4_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg4_nr8_bf16" => "matvec_ptq1_0_gguf_f_",
    "matmul_ptq1_0_gguf_bm32_f32" => "matmul_ptq1_0_gguf_f_f32",
    "matmul_ptq1_0_gguf_bm32_bf16" => "matmul_ptq1_0_gguf_f_",
    "matmul_ptq1_0_gguf_bm64_f32" => "matmul_ptq1_0_gguf_f_f32",
    "matmul_ptq1_0_gguf_bm64_bf16" => "matmul_ptq1_0_gguf_f_",
    "gdn_conv1d_k4" => "gdn_conv1d_f_f32",
    "gdn_gating" => "gdn_gating_f_f32",
    "gdn_scan_lanes_k128_v128_l4" => "gdn_scan_lanes_f_f32",
    "gdn_scan_lanes_k128_v128_l8" => "gdn_scan_lanes_f_f32",
    "gdn_scan_lanes_k64_v64_l4" => "gdn_scan_lanes_f_f32",
    "flash_attn_d64_p32" => "flash_attn_f_f32",
    "flash_attn_d128_p32" => "flash_attn_f_f32",
    // Production GDN (F32 / F16 / BF16 I/O, internal F32 math & state)
    "gdn_conv1d_step_k4_f32" => "gdn_conv1d_step_f_f32",
    "gdn_conv1d_step_k4_f16" => "gdn_conv1d_step_f_",
    "gdn_conv1d_step_k4_bf16" => "gdn_conv1d_step_f_",
    "gdn_conv1d_stateful_k4_f32" => "gdn_conv1d_stateful_f_f32",
    "gdn_conv1d_stateful_k4_f16" => "gdn_conv1d_stateful_f_",
    "gdn_conv1d_stateful_k4_bf16" => "gdn_conv1d_stateful_f_",
    "gdn_gating_io_f32" => "gdn_gating_io_f_f32",
    "gdn_gating_io_f16" => "gdn_gating_io_f_",
    "gdn_gating_io_bf16" => "gdn_gating_io_f_",
    "gdn_scan_lanes_io_k128_v128_l4_f32" => "gdn_scan_lanes_io_f_f32",
    "gdn_scan_lanes_io_k128_v128_l4_f16" => "gdn_scan_lanes_io_f_",
    "gdn_scan_lanes_io_k128_v128_l4_bf16" => "gdn_scan_lanes_io_f_",
    "gdn_scan_lanes_io_k64_v64_l4_f32" => "gdn_scan_lanes_io_f_f32",
    "gdn_scan_lanes_io_k64_v64_l4_f16" => "gdn_scan_lanes_io_f_",
    "gdn_scan_lanes_io_k64_v64_l4_bf16" => "gdn_scan_lanes_io_f_",
    // Production Paged & Contiguous FlashAttention (d=64/128/256, F32/F16/BF16)
    "flash_attn_paged_d64_f32" => "flash_attn_paged_f_f32",
    "flash_attn_paged_d64_f16" => "flash_attn_paged_f_",
    "flash_attn_paged_d64_bf16" => "flash_attn_paged_f_",
    "flash_attn_paged_d128_f32" => "flash_attn_paged_f_f32",
    "flash_attn_paged_d128_f16" => "flash_attn_paged_f_",
    "flash_attn_paged_d128_bf16" => "flash_attn_paged_f_",
    "flash_attn_paged_d256_f32" => "flash_attn_paged_f_f32",
    "flash_attn_paged_d256_f16" => "flash_attn_paged_f_",
    "flash_attn_paged_d256_bf16" => "flash_attn_paged_f_",
    "flash_attn_paged_split_kv_d64_f32" => "flash_attn_paged_split_kv_f_f32",
    "flash_attn_paged_split_kv_d64_f16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d64_bf16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d128_f32" => "flash_attn_paged_split_kv_f_f32",
    "flash_attn_paged_split_kv_d128_f16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d128_bf16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d256_f32" => "flash_attn_paged_split_kv_f_f32",
    "flash_attn_paged_split_kv_d256_f16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d256_bf16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_split_kv_reduce_d64_f32" => "flash_attn_split_kv_reduce_f_f32",
    "flash_attn_split_kv_reduce_d64_f16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d64_bf16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d128_f32" => "flash_attn_split_kv_reduce_f_f32",
    "flash_attn_split_kv_reduce_d128_f16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d128_bf16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d256_f32" => "flash_attn_split_kv_reduce_f_f32",
    "flash_attn_split_kv_reduce_d256_f16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d256_bf16" => "flash_attn_split_kv_reduce_f_",
    // Production Fast Walsh-Hadamard Transform (B=64..2048, F32/F16/BF16, fused signs)
    "fwht_hadamard_b64_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b64_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b64_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b128_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b128_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b128_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b256_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b256_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b256_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b512_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b512_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b512_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b1024_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b1024_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b1024_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b2048_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b2048_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b2048_bf16" => "fwht_hadamard_f_",
    // Qwen4 / Zen6 / Qwen3.5 fused hot-path kernels (Hanzo DSL -> Metal MSL)
    "mul_sigmoid_f32" => "mul_sigmoid_f_f32",
    "mul_sigmoid_f16" => "mul_sigmoid_f_",
    "mul_sigmoid_bf16" => "mul_sigmoid_f_",
    "hyper_mean_f32" => "hyper_mean_f_f32",
    "hyper_mean_f16" => "hyper_mean_f_",
    "hyper_mean_bf16" => "hyper_mean_f_",
    "hyper_combine_f32" => "hyper_combine_f_f32",
    "hyper_combine_f16" => "hyper_combine_f_",
    "hyper_combine_bf16" => "hyper_combine_f_",
    "hyper_silu_div_f32" => "hyper_silu_div_f_f32",
    "hyper_silu_div_f16" => "hyper_silu_div_f_",
    "hyper_silu_div_bf16" => "hyper_silu_div_f_",
    "hyper_rms_norm_f32" => "hyper_rms_norm_f_f32",
    "hyper_rms_norm_f16" => "hyper_rms_norm_f_",
    "hyper_rms_norm_bf16" => "hyper_rms_norm_f_",
    "moe_route_f32" => "moe_route_f32_dsl",
    "qk_norm_partial_rope_f32" => "qk_norm_partial_rope_f_f32",
    "qk_norm_partial_rope_f16" => "qk_norm_partial_rope_f_",
    "qk_norm_partial_rope_bf16" => "qk_norm_partial_rope_f_",
    "gdn_decode_mixer_128_f32" => "gdn_decode_mixer_128_f_f32",
    "gdn_decode_mixer_128_f16" => "gdn_decode_mixer_128_f_",
    "gdn_decode_mixer_128_bf16" => "gdn_decode_mixer_128_f_",
    "hyper_combine_gated_f32" => "hyper_combine_gated_f_f32",
    "hyper_combine_gated_f16" => "hyper_combine_gated_f_",
    "hyper_combine_gated_bf16" => "hyper_combine_gated_f_",
    "hyper_split_silu_inj_f32" => "hyper_split_silu_inj_f_f32",
    "hyper_split_silu_inj_f16" => "hyper_split_silu_inj_f_",
    "hyper_split_silu_inj_bf16" => "hyper_split_silu_inj_f_",
    "moe_bin_count_prefix_u32" => "moe_bin_count_prefix",
    "moe_bin_scatter_u32" => "moe_bin_scatter",
    "moe_swiglu_merged_f32" => "moe_swiglu_merged_f_f32",
    "moe_swiglu_merged_f16" => "moe_swiglu_merged_f_",
    "moe_swiglu_merged_bf16" => "moe_swiglu_merged_f_",
    "moe_weighted_combine_f32" => "moe_weighted_combine_f_f32",
    "moe_weighted_combine_f16" => "moe_weighted_combine_f_",
    "moe_weighted_combine_bf16" => "moe_weighted_combine_f_",
    // Production DFlash 2 speculative decoding, QSA/LSA sparse scoring, GDN state-trail recurrence
    "dflash2_block_conv_f32" => "dflash2_block_conv_f_f32",
    "dflash2_block_conv_f16" => "dflash2_block_conv_f_",
    "dflash2_block_conv_bf16" => "dflash2_block_conv_f_",
    "dflash2_topk_f32" => "dflash2_topk_f_f32",
    "dflash2_topk_f16" => "dflash2_topk_f_",
    "dflash2_topk_bf16" => "dflash2_topk_f_",
    "dflash2_greedy_walk_f32" => "dflash2_greedy_walk_f_f32",
    "dflash2_greedy_walk_f16" => "dflash2_greedy_walk_f_",
    "dflash2_greedy_walk_bf16" => "dflash2_greedy_walk_f_",
    "qsa_index_score_f32" => "qsa_index_score_f_f32",
    "qsa_index_score_f16" => "qsa_index_score_f_",
    "qsa_index_score_bf16" => "qsa_index_score_f_",
    "qsa_topk_expand_f32" => "qsa_topk_expand",
    "qsa_gather_paged_kv_f32" => "qsa_gather_paged_kv_f_f32",
    "qsa_gather_paged_kv_f16" => "qsa_gather_paged_kv_f_",
    "qsa_gather_paged_kv_bf16" => "qsa_gather_paged_kv_f_",
    "qsa_gather_paged_kv_fp8_f32" => "qsa_gather_paged_kv_fp8_f_f32",
    "qsa_gather_paged_kv_fp8_f16" => "qsa_gather_paged_kv_fp8_f_",
    "qsa_gather_paged_kv_fp8_bf16" => "qsa_gather_paged_kv_fp8_f_",
    "qsa_sparse_prefill_f32" => "qsa_sparse_prefill_f_f32",
    "qsa_sparse_prefill_f16" => "qsa_sparse_prefill_f_",
    "qsa_sparse_prefill_bf16" => "qsa_sparse_prefill_f_",
    "gdn_scan_trail_io_k128_v128_f32" => "gdn_scan_trail_io_f_f32",
    "gdn_scan_trail_io_k128_v128_f16" => "gdn_scan_trail_io_f_",
    "gdn_scan_trail_io_k128_v128_bf16" => "gdn_scan_trail_io_f_",
    "gdn_scan_trail_io_k64_v64_f32" => "gdn_scan_trail_io_f_f32",
    "gdn_scan_trail_io_k64_v64_f16" => "gdn_scan_trail_io_f_",
    "gdn_scan_trail_io_k64_v64_bf16" => "gdn_scan_trail_io_f_",
    "ple_ngram_hash_u32" => "ple_ngram_hash",
    "ple_gate_norm_f32" => "ple_gate_norm_f_f32",
    "ple_gate_norm_f16" => "ple_gate_norm_f_",
    "ple_gate_norm_bf16" => "ple_gate_norm_f_",
    "ple_dilated_conv_silu_add_f32" => "ple_dilated_conv_silu_add_f_f32",
    "ple_dilated_conv_silu_add_f16" => "ple_dilated_conv_silu_add_f_",
    "ple_dilated_conv_silu_add_bf16" => "ple_dilated_conv_silu_add_f_",
    "ple_fp8_gather_overlay_f32" => "ple_fp8_gather_overlay_f_f32",
    "ple_fp8_gather_overlay_f16" => "ple_fp8_gather_overlay_f_",
    "ple_fp8_gather_overlay_bf16" => "ple_fp8_gather_overlay_f_",
    "moe_afq_gate_up_silu_f32" => "moe_afq_gate_up_silu_f_f32",
    "moe_afq_gate_up_silu_f16" => "moe_afq_gate_up_silu_f_",
    "moe_afq_gate_up_silu_bf16" => "moe_afq_gate_up_silu_f_",
    "moe_afq_down_weighted_f32" => "moe_afq_down_weighted_f_f32",
    "moe_afq_down_weighted_f16" => "moe_afq_down_weighted_f_",
    "moe_afq_down_weighted_bf16" => "moe_afq_down_weighted_f_",
    "moe_afq_grouped_proj_f32" => "moe_afq_grouped_proj_f_f32",
    "moe_afq_grouped_proj_f16" => "moe_afq_grouped_proj_f_",
    "moe_afq_grouped_proj_bf16" => "moe_afq_grouped_proj_f_",
    "moe_grouped_pq2_0_f32" => "moe_grouped_pq2_0_f_f32",
    "moe_grouped_pq2_0_f16" => "moe_grouped_pq2_0_f_",
    "moe_grouped_pq2_0_bf16" => "moe_grouped_pq2_0_f_",
    "moe_grouped_q4k_f32" => "moe_grouped_q4k_f_f32",
    "moe_grouped_q4k_f16" => "moe_grouped_q4k_f_",
    "moe_grouped_q4k_bf16" => "moe_grouped_q4k_f_",
    "moe_mxfp4_grouped_proj_f32" => "moe_mxfp4_grouped_proj_f_f32",
    "moe_mxfp4_grouped_proj_f16" => "moe_mxfp4_grouped_proj_f_",
    "moe_mxfp4_grouped_proj_bf16" => "moe_mxfp4_grouped_proj_f_",
}

/// Resource binding kind for DSL kernel dispatch via [`MetalDevice::dispatch_dsl_bindings`].
pub enum DslBinding<'a> {
    /// Read-only device buffer + byte offset.
    In(&'a Buffer, usize),
    /// Output (read/write) device buffer + byte offset, registered with the hazard tracker.
    Out(&'a Buffer, usize),
    /// Small read-only metadata/scalar bytes (`<= 4096` bytes) bound inline via `setBytes`.
    Bytes(&'a [u8]),
}

impl MetalDevice {
    /// The compiled pipeline for a committed DSL artifact: compiled on the first use per device,
    /// then a read-locked map hit. Every compile is counted (`quantized::dsl::stats`), so "no codegen
    /// on the decode path" is a number a test asserts, not a belief.
    pub fn dsl_pipeline(&self, name: &str) -> Result<hanzo_metal_kernels::metal::ComputePipeline> {
        if let Some(pl) = self
            .dsl_pipelines
            .read()
            .map_err(MetalError::from)?
            .get(name)
        {
            return Ok(pl.clone());
        }
        let art = kernel_msl(name)?;
        let mut map = self.dsl_pipelines.write().map_err(MetalError::from)?;
        if let Some(pl) = map.get(name) {
            return Ok(pl.clone());
        }
        let msl = format!("#include <metal_stdlib>\n{}", art.msl);
        let pl = self.compile_msl(art.entry, &msl)?;
        crate::quantized::dsl::note_compile(name);
        map.insert(name.to_string(), pl.clone());
        Ok(pl)
    }

    /// A small immutable u32 buffer (kernel `meta` args such as `[k, rows, nwords]`), created once
    /// per distinct content and reused, so a per-token dispatch allocates nothing.
    pub fn dsl_const_u32(&self, v: &[u32]) -> Result<Arc<Buffer>> {
        if let Some(b) = self.dsl_consts.read().map_err(MetalError::from)?.get(v) {
            return Ok(b.clone());
        }
        let b = self.new_buffer_with_data(v)?;
        self.dsl_consts
            .write()
            .map_err(MetalError::from)?
            .insert(v.to_vec(), b.clone());
        Ok(b)
    }

    /// Dispatch a committed DSL artifact through ml's native Metal encoder -- the one seam every
    /// migrated `#[kernel]` shares. `data` are `(buffer, byte offset)` views bound in cubecl's
    /// convention (indices `0..N-1`; `out_index` takes the write hazard via `set_output_buffer`), then
    /// cubecl's trailing `constant info_st& info [[buffer(N)]]` is bound with `setBytes` from
    /// `static_meta` (no buffer allocation per dispatch). Records the dispatch only -- the caller's
    /// command stream decides when it is committed.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_dsl(
        &self,
        name: &str,
        data: &[(&Buffer, usize)],
        out_index: usize,
        static_meta: &[u32],
        grid: objc2_metal::MTLSize,
        threadgroup: objc2_metal::MTLSize,
    ) -> Result<()> {
        self.dispatch_dsl_outputs(name, data, &[out_index], static_meta, grid, threadgroup)
    }

    /// Multi-output variant of [`dispatch_dsl`] so every buffer written by the kernel (`gdn_gating`
    /// outputs or `gdn_scan_lanes` state + out) registers with the encoder's write hazard tracker.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_dsl_outputs(
        &self,
        name: &str,
        data: &[(&Buffer, usize)],
        out_indices: &[usize],
        static_meta: &[u32],
        grid: objc2_metal::MTLSize,
        threadgroup: objc2_metal::MTLSize,
    ) -> Result<()> {
        let bindings: Vec<DslBinding<'_>> = data
            .iter()
            .enumerate()
            .map(|(i, &(b, off))| {
                if out_indices.contains(&i) {
                    DslBinding::Out(b, off)
                } else {
                    DslBinding::In(b, off)
                }
            })
            .collect();
        self.dispatch_dsl_bindings(name, &bindings, static_meta, grid, threadgroup)
    }

    /// Dispatch a registered DSL kernel artifact with mixed input buffers, output buffers, and
    /// inline read-only constant bytes (dims/scale/meta), trailing `info.static_meta`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_dsl_bindings(
        &self,
        name: &str,
        bindings: &[DslBinding<'_>],
        static_meta: &[u32],
        grid: objc2_metal::MTLSize,
        threadgroup: objc2_metal::MTLSize,
    ) -> Result<()> {
        let pl = self.dsl_pipeline(name)?;
        let enc = self.command_encoder()?;
        let e = enc.as_ref();
        e.set_compute_pipeline_state(&pl);
        for (i, binding) in bindings.iter().enumerate() {
            match *binding {
                DslBinding::In(b, off) => e.set_input_buffer(i, Some(b), off),
                DslBinding::Out(b, off) => e.set_output_buffer(i, Some(b), off),
                DslBinding::Bytes(raw) => e.set_bytes_directly(i, raw.len(), raw.as_ptr().cast()),
            }
        }
        e.set_bytes_directly(
            bindings.len(),
            std::mem::size_of_val(static_meta),
            static_meta.as_ptr().cast(),
        );
        e.dispatch_thread_groups(grid, threadgroup);
        Ok(())
    }

    /// Dispatch DSL `gdn_conv1d_k4` (causal depthwise conv1d k=4 + SiLU, f32):
    /// `x: [batch, conv_dim, seq_len]`, `weight: [conv_dim, 4]`, `out: [batch, conv_dim, seq_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_dsl(
        &self,
        x: (&Buffer, usize),
        weight: (&Buffer, usize),
        out: (&Buffer, usize),
        batch: usize,
        conv_dim: usize,
        seq_len: usize,
    ) -> Result<()> {
        if batch == 0 || conv_dim == 0 || seq_len == 0 {
            crate::bail!("gdn_conv1d_dsl: empty shape ({batch}, {conv_dim}, {seq_len})");
        }
        let total = batch * conv_dim * seq_len;
        let dims = [conv_dim as u32, seq_len as u32];
        let static_meta = [
            total as u32,
            (conv_dim * 4) as u32,
            total as u32,
            2,
            total as u32,
            (conv_dim * 4) as u32,
            total as u32,
            2,
        ];
        self.dispatch_dsl_bindings(
            "gdn_conv1d_k4",
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(weight.0, weight.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &static_meta,
            objc2_metal::MTLSize {
                width: total.div_ceil(64),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Dispatch DSL `gdn_gating` (f32): `beta = sigmoid(b)`, `g = -exp(a_log) * softplus(a + dt_bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gating_dsl(
        &self,
        b_in: (&Buffer, usize),
        a_in: (&Buffer, usize),
        a_log: (&Buffer, usize),
        dt_bias: (&Buffer, usize),
        beta_out: (&Buffer, usize),
        g_out: (&Buffer, usize),
        batch_tokens: usize,
        num_heads: usize,
    ) -> Result<()> {
        if batch_tokens == 0 || num_heads == 0 {
            crate::bail!("gdn_gating_dsl: empty shape ({batch_tokens}, {num_heads})");
        }
        let total = batch_tokens * num_heads;
        let dims = [num_heads as u32];
        let nh = num_heads as u32;
        let tot = total as u32;
        let static_meta = [tot, tot, nh, nh, tot, tot, 1, tot, tot, nh, nh, tot, tot, 1];
        self.dispatch_dsl_bindings(
            "gdn_gating",
            &[
                DslBinding::In(b_in.0, b_in.1),
                DslBinding::In(a_in.0, a_in.1),
                DslBinding::In(a_log.0, a_log.1),
                DslBinding::In(dt_bias.0, dt_bias.1),
                DslBinding::Out(beta_out.0, beta_out.1),
                DslBinding::Out(g_out.0, g_out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &static_meta,
            objc2_metal::MTLSize {
                width: total.div_ceil(64),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Dispatch DSL `gdn_scan_lanes` (f32, non-transposed `[bh, k_dim, v_dim]` state layout).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_lanes_dsl(
        &self,
        q: (&Buffer, usize),
        k: (&Buffer, usize),
        v: (&Buffer, usize),
        g: (&Buffer, usize),
        beta: (&Buffer, usize),
        state: (&Buffer, usize),
        out: (&Buffer, usize),
        bh: usize,
        seq: usize,
        k_dim: usize,
        v_dim: usize,
        lanes: usize,
    ) -> Result<()> {
        if bh == 0 || seq == 0 {
            crate::bail!("gdn_scan_lanes_dsl: empty shape ({bh}, {seq})");
        }
        let artifact = match (k_dim, v_dim, lanes) {
            (128, 128, 4) => "gdn_scan_lanes_k128_v128_l4",
            (128, 128, 8) => "gdn_scan_lanes_k128_v128_l8",
            (64, 64, 4) => "gdn_scan_lanes_k64_v64_l4",
            _ => crate::bail!(
                "gdn_scan_lanes_dsl: unsupported specialization k={k_dim} v={v_dim} lanes={lanes}"
            ),
        };
        let dims = [bh as u32, seq as u32];
        let block = 128usize;
        let total_threads = bh * v_dim * lanes;
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(q.0, q.1),
                DslBinding::In(k.0, k.1),
                DslBinding::In(v.0, v.1),
                DslBinding::In(g.0, g.1),
                DslBinding::In(beta.0, beta.1),
                DslBinding::Out(state.0, state.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 16],
            objc2_metal::MTLSize {
                width: total_threads.div_ceil(block),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: block,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Dispatch DSL `flash_attn` (`simdgroup_matrix` f16 CMMA, f32 I/O, GQA + causal support).
    /// `kv_strides` is `[stride_b, stride_h, stride_s]` in f32 elements.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_dsl(
        &self,
        q: (&Buffer, usize),
        k: (&Buffer, usize),
        v: (&Buffer, usize),
        out: (&Buffer, usize),
        batch: usize,
        n_heads: usize,
        n_kv: usize,
        seq_q: usize,
        seq_k: usize,
        d: usize,
        causal: bool,
        scale: f32,
        kv_strides: [usize; 3],
        q_offset: usize,
    ) -> Result<()> {
        if batch == 0 || n_heads == 0 || n_kv == 0 || seq_q == 0 || seq_k == 0 {
            crate::bail!("flash_attn_dsl: empty shape");
        }
        let artifact = match d {
            64 => "flash_attn_d64_p32",
            128 => "flash_attn_d128_p32",
            _ => crate::bail!("flash_attn_dsl: unsupported head_dim={d}"),
        };
        let scale_arr = [scale];
        let meta = [
            seq_q as u32,
            seq_k as u32,
            n_heads as u32,
            n_kv as u32,
            u32::from(causal),
            kv_strides[0] as u32,
            kv_strides[1] as u32,
            kv_strides[2] as u32,
            q_offset as u32,
        ];
        let blocks = batch * n_heads * seq_q.div_ceil(16);
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(q.0, q.1),
                DslBinding::In(k.0, k.1),
                DslBinding::In(v.0, v.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&scale_arr)),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 12],
            objc2_metal::MTLSize {
                width: blocks,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Production DSL single-token GDN conv1d step (F32/F16/BF16, k=4, in-place state shift + SiLU).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_step_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        weight: (&Buffer, usize),
        state: (&Buffer, usize),
        out: (&Buffer, usize),
        batch: usize,
        conv_dim: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "gdn_conv1d_step_k4_f32",
            crate::DType::F16 => "gdn_conv1d_step_k4_f16",
            crate::DType::BF16 => "gdn_conv1d_step_k4_bf16",
            other => crate::bail!("gdn_conv1d_step_dsl: unsupported dtype {other:?}"),
        };
        let total = batch * conv_dim;
        if total == 0 {
            crate::bail!("gdn_conv1d_step_dsl: empty shape ({batch}, {conv_dim})");
        }
        let dims = [batch as u32, conv_dim as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(weight.0, weight.1),
                DslBinding::Out(state.0, state.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 10],
            objc2_metal::MTLSize {
                width: total.div_ceil(64),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )?;
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            conv_dim,
            batch,
        );
        Ok(())
    }

    /// Production DSL stateful GDN conv1d prefill/chunked step (F32/F16/BF16, k=4) reading
    /// optional incoming `state_in` (`has_state=true`) and writing trailing `state_out` + SiLU `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_stateful_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        weight: (&Buffer, usize),
        state_in: (&Buffer, usize),
        state_out: (&Buffer, usize),
        out: (&Buffer, usize),
        batch: usize,
        conv_dim: usize,
        seq_len: usize,
        has_state: bool,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "gdn_conv1d_stateful_k4_f32",
            crate::DType::F16 => "gdn_conv1d_stateful_k4_f16",
            crate::DType::BF16 => "gdn_conv1d_stateful_k4_bf16",
            other => crate::bail!("gdn_conv1d_stateful_dsl: unsupported dtype {other:?}"),
        };
        let total = batch * conv_dim * seq_len;
        if total == 0 {
            crate::bail!("gdn_conv1d_stateful_dsl: empty shape ({batch}, {conv_dim}, {seq_len})");
        }
        let dims = [
            batch as u32,
            conv_dim as u32,
            seq_len as u32,
            u32::from(has_state),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(weight.0, weight.1),
                DslBinding::In(state_in.0, state_in.1),
                DslBinding::Out(state_out.0, state_out.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 12],
            objc2_metal::MTLSize {
                width: total.div_ceil(64),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )?;
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            conv_dim,
            seq_len,
        );
        Ok(())
    }

    /// Production DSL typed GDN gating (F32/F16/BF16 I/O, F32 `a_log`/`dt_bias` & internal math).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gating_io_dsl(
        &self,
        dtype: crate::DType,
        b_in: (&Buffer, usize),
        a_in: (&Buffer, usize),
        a_log: (&Buffer, usize),
        dt_bias: (&Buffer, usize),
        beta_out: (&Buffer, usize),
        g_out: (&Buffer, usize),
        batch_tokens: usize,
        num_heads: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "gdn_gating_io_f32",
            crate::DType::F16 => "gdn_gating_io_f16",
            crate::DType::BF16 => "gdn_gating_io_bf16",
            other => crate::bail!("gdn_gating_io_dsl: unsupported dtype {other:?}"),
        };
        let total = batch_tokens * num_heads;
        if total == 0 {
            crate::bail!("gdn_gating_io_dsl: empty shape ({batch_tokens}, {num_heads})");
        }
        let dims = [total as u32, num_heads as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(b_in.0, b_in.1),
                DslBinding::In(a_in.0, a_in.1),
                DslBinding::In(a_log.0, a_log.1),
                DslBinding::In(dt_bias.0, dt_bias.1),
                DslBinding::Out(beta_out.0, beta_out.1),
                DslBinding::Out(g_out.0, g_out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 14],
            objc2_metal::MTLSize {
                width: total.div_ceil(64),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )?;
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            num_heads,
            batch_tokens,
        );
        Ok(())
    }

    /// Production DSL typed GDN recurrence scan (F32/F16/BF16 I/O, F32 in-place state).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_lanes_io_dsl(
        &self,
        dtype: crate::DType,
        q: (&Buffer, usize),
        k: (&Buffer, usize),
        v: (&Buffer, usize),
        g: (&Buffer, usize),
        beta: (&Buffer, usize),
        state: (&Buffer, usize),
        out: (&Buffer, usize),
        bh: usize,
        seq: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<()> {
        let artifact = match (k_dim, v_dim, dtype) {
            (128, 128, crate::DType::F32) => "gdn_scan_lanes_io_k128_v128_l4_f32",
            (128, 128, crate::DType::F16) => "gdn_scan_lanes_io_k128_v128_l4_f16",
            (128, 128, crate::DType::BF16) => "gdn_scan_lanes_io_k128_v128_l4_bf16",
            (64, 64, crate::DType::F32) => "gdn_scan_lanes_io_k64_v64_l4_f32",
            (64, 64, crate::DType::F16) => "gdn_scan_lanes_io_k64_v64_l4_f16",
            (64, 64, crate::DType::BF16) => "gdn_scan_lanes_io_k64_v64_l4_bf16",
            _ => crate::bail!(
                "gdn_scan_lanes_io_dsl: unsupported k={k_dim} v={v_dim} dtype={dtype:?}"
            ),
        };
        if bh == 0 || seq == 0 {
            crate::bail!("gdn_scan_lanes_io_dsl: empty shape ({bh}, {seq})");
        }
        let dims = [bh as u32, seq as u32];
        let total_threads = bh * v_dim * 4;
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(q.0, q.1),
                DslBinding::In(k.0, k.1),
                DslBinding::In(v.0, v.1),
                DslBinding::In(g.0, g.1),
                DslBinding::In(beta.0, beta.1),
                DslBinding::Out(state.0, state.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 16],
            objc2_metal::MTLSize {
                width: total_threads.div_ceil(64),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )?;
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, bh, seq);
        Ok(())
    }

    /// Production DSL Paged & Contiguous FlashAttention (d=64/128/256, F32/F16/BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_paged_dsl(
        &self,
        dtype: crate::DType,
        q: (&Buffer, usize),
        k_cache: (&Buffer, usize),
        v_cache: (&Buffer, usize),
        block_tables: (&Buffer, usize),
        context_lens: (&Buffer, usize),
        out: (&Buffer, usize),
        batch: usize,
        n_heads: usize,
        n_kv: usize,
        seq_q: usize,
        d: usize,
        scale: f32,
        softcap: f32,
        causal_mode: u32,
        block_size: usize,
        max_blocks: usize,
        kv_layout: usize,
        x_vec: usize,
        sliding_window: usize,
        q_offset_override: usize,
    ) -> Result<()> {
        let (artifact, split_artifact, reduce_artifact, br) = match (d, dtype) {
            (64, crate::DType::F32) => (
                "flash_attn_paged_d64_f32",
                "flash_attn_paged_split_kv_d64_f32",
                "flash_attn_split_kv_reduce_d64_f32",
                16usize,
            ),
            (64, crate::DType::F16) => (
                "flash_attn_paged_d64_f16",
                "flash_attn_paged_split_kv_d64_f16",
                "flash_attn_split_kv_reduce_d64_f16",
                16usize,
            ),
            (64, crate::DType::BF16) => (
                "flash_attn_paged_d64_bf16",
                "flash_attn_paged_split_kv_d64_bf16",
                "flash_attn_split_kv_reduce_d64_bf16",
                16usize,
            ),
            (128, crate::DType::F32) => (
                "flash_attn_paged_d128_f32",
                "flash_attn_paged_split_kv_d128_f32",
                "flash_attn_split_kv_reduce_d128_f32",
                16usize,
            ),
            (128, crate::DType::F16) => (
                "flash_attn_paged_d128_f16",
                "flash_attn_paged_split_kv_d128_f16",
                "flash_attn_split_kv_reduce_d128_f16",
                16usize,
            ),
            (128, crate::DType::BF16) => (
                "flash_attn_paged_d128_bf16",
                "flash_attn_paged_split_kv_d128_bf16",
                "flash_attn_split_kv_reduce_d128_bf16",
                16usize,
            ),
            (256, crate::DType::F32) => (
                "flash_attn_paged_d256_f32",
                "flash_attn_paged_split_kv_d256_f32",
                "flash_attn_split_kv_reduce_d256_f32",
                8usize,
            ),
            (256, crate::DType::F16) => (
                "flash_attn_paged_d256_f16",
                "flash_attn_paged_split_kv_d256_f16",
                "flash_attn_split_kv_reduce_d256_f16",
                8usize,
            ),
            (256, crate::DType::BF16) => (
                "flash_attn_paged_d256_bf16",
                "flash_attn_paged_split_kv_d256_bf16",
                "flash_attn_split_kv_reduce_d256_bf16",
                8usize,
            ),
            _ => crate::bail!("flash_attn_paged_dsl: unsupported head_dim={d} dtype={dtype:?}"),
        };
        if batch == 0 || n_heads == 0 || n_kv == 0 || seq_q == 0 {
            crate::bail!("flash_attn_paged_dsl: empty shape");
        }
        let scale_cfg = [scale, softcap];
        if seq_q <= 4 {
            let total_qh = batch * n_heads * seq_q;
            let max_ctx_est = if kv_layout == 2 {
                max_blocks.max(1)
            } else {
                max_blocks.saturating_mul(block_size)
            };
            let num_splits = crate::flash_attn::choose_flash_split_kv_for(
                crate::quantized::dsl::QkBackend::Metal,
                batch,
                n_heads,
                n_kv,
                seq_q,
                d,
                max_ctx_est,
                sliding_window,
            );
            let partial_len = if num_splits > 1 {
                total_qh * num_splits * (d + 2)
            } else {
                1
            };
            let partial_buf =
                self.new_buffer(partial_len, crate::DType::F32, "flash_split_kv_partial")?;
            let meta = [
                seq_q as u32,
                n_heads as u32,
                n_kv as u32,
                causal_mode,
                block_size as u32,
                max_blocks as u32,
                kv_layout as u32,
                x_vec as u32,
                sliding_window as u32,
                q_offset_override as u32,
                0u32,
                num_splits as u32,
            ];
            let split_blocks = total_qh * num_splits;
            self.dispatch_dsl_bindings(
                split_artifact,
                &[
                    DslBinding::In(q.0, q.1),
                    DslBinding::In(k_cache.0, k_cache.1),
                    DslBinding::In(v_cache.0, v_cache.1),
                    DslBinding::In(block_tables.0, block_tables.1),
                    DslBinding::In(context_lens.0, context_lens.1),
                    DslBinding::Out(out.0, out.1),
                    DslBinding::Out(&partial_buf, 0),
                    DslBinding::Bytes(slice_as_bytes(&scale_cfg)),
                    DslBinding::Bytes(slice_as_bytes(&meta)),
                ],
                &[0u32; 18],
                objc2_metal::MTLSize {
                    width: split_blocks,
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            )?;
            crate::quantized::dsl::note_dispatch(
                crate::quantized::dsl::QkImpl::Dsl,
                split_artifact,
                n_heads,
                d,
            );
            if num_splits > 1 {
                let rmeta = [total_qh as u32, num_splits as u32, 0u32, 0u32];
                self.dispatch_dsl_bindings(
                    reduce_artifact,
                    &[
                        DslBinding::In(&partial_buf, 0),
                        DslBinding::Out(out.0, out.1),
                        DslBinding::Bytes(slice_as_bytes(&rmeta)),
                    ],
                    &[0u32; 6],
                    objc2_metal::MTLSize {
                        width: total_qh,
                        height: 1,
                        depth: 1,
                    },
                    objc2_metal::MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                )?;
                crate::quantized::dsl::note_dispatch(
                    crate::quantized::dsl::QkImpl::Dsl,
                    reduce_artifact,
                    n_heads,
                    d,
                );
            }
            return Ok(());
        }
        let meta = [
            seq_q as u32,
            n_heads as u32,
            n_kv as u32,
            causal_mode,
            block_size as u32,
            max_blocks as u32,
            kv_layout as u32,
            x_vec as u32,
            sliding_window as u32,
            q_offset_override as u32,
            0u32,
            0u32,
        ];
        let blocks = batch * n_heads * seq_q.div_ceil(br);
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(q.0, q.1),
                DslBinding::In(k_cache.0, k_cache.1),
                DslBinding::In(v_cache.0, v_cache.1),
                DslBinding::In(block_tables.0, block_tables.1),
                DslBinding::In(context_lens.0, context_lens.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&scale_cfg)),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 16],
            objc2_metal::MTLSize {
                width: blocks,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            n_heads,
            d,
        );
        Ok(())
    }

    /// Production DSL Fast Walsh-Hadamard Transform (`B=64..2048`, F32/F16/BF16, fused optional signs).
    #[allow(clippy::too_many_arguments)]
    pub fn fwht_hadamard_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        signs: Option<(&Buffer, usize, usize)>,
        out: (&Buffer, usize),
        n_blocks: usize,
        block_size: usize,
        inverse: bool,
    ) -> Result<()> {
        let artifact = match (block_size, dtype) {
            (64, crate::DType::F32) => "fwht_hadamard_b64_f32",
            (64, crate::DType::F16) => "fwht_hadamard_b64_f16",
            (64, crate::DType::BF16) => "fwht_hadamard_b64_bf16",
            (128, crate::DType::F32) => "fwht_hadamard_b128_f32",
            (128, crate::DType::F16) => "fwht_hadamard_b128_f16",
            (128, crate::DType::BF16) => "fwht_hadamard_b128_bf16",
            (256, crate::DType::F32) => "fwht_hadamard_b256_f32",
            (256, crate::DType::F16) => "fwht_hadamard_b256_f16",
            (256, crate::DType::BF16) => "fwht_hadamard_b256_bf16",
            (512, crate::DType::F32) => "fwht_hadamard_b512_f32",
            (512, crate::DType::F16) => "fwht_hadamard_b512_f16",
            (512, crate::DType::BF16) => "fwht_hadamard_b512_bf16",
            (1024, crate::DType::F32) => "fwht_hadamard_b1024_f32",
            (1024, crate::DType::F16) => "fwht_hadamard_b1024_f16",
            (1024, crate::DType::BF16) => "fwht_hadamard_b1024_bf16",
            (2048, crate::DType::F32) => "fwht_hadamard_b2048_f32",
            (2048, crate::DType::F16) => "fwht_hadamard_b2048_f16",
            (2048, crate::DType::BF16) => "fwht_hadamard_b2048_bf16",
            _ => crate::bail!(
                "fwht_hadamard_dsl: unsupported block_size={block_size} dtype={dtype:?}"
            ),
        };
        if n_blocks == 0 {
            crate::bail!("fwht_hadamard_dsl: empty input");
        }
        let dummy_sign = [1.0f32];
        let (sign_binding, sign_w, has_signs) = match signs {
            Some((buf, off, w)) => (DslBinding::In(buf, off), w, 1u32),
            None => (
                DslBinding::Bytes(slice_as_bytes(&dummy_sign)),
                block_size,
                0u32,
            ),
        };
        let dims = [
            n_blocks as u32,
            sign_w as u32,
            has_signs,
            u32::from(inverse),
        ];
        let nt = (block_size / 4).clamp(16, 256);
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                sign_binding,
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: n_blocks,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: nt,
                height: 1,
                depth: 1,
            },
        )?;
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            n_blocks,
            block_size,
        );
        Ok(())
    }

    /// Hanzo DSL `mul_sigmoid`: `out[i] = a[i] * sigmoid(b[i])` (F32/F16/BF16).
    pub fn mul_sigmoid_dsl(
        &self,
        dtype: crate::DType,
        a: (&Buffer, usize),
        b: (&Buffer, usize),
        out: (&Buffer, usize),
        total: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "mul_sigmoid_f32",
            crate::DType::F16 => "mul_sigmoid_f16",
            crate::DType::BF16 => "mul_sigmoid_bf16",
            other => crate::bail!("mul_sigmoid_dsl: unsupported dtype {other:?}"),
        };
        if total == 0 {
            return Ok(());
        }
        let dims = [total as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(a.0, a.1),
                DslBinding::In(b.0, b.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `hyper_mean`: `(1/n_streams) * sum_s sigmoid(g[t,s,h]) * xn[t,s,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_mean_dsl(
        &self,
        dtype: crate::DType,
        xn: (&Buffer, usize),
        g: (&Buffer, usize),
        out: (&Buffer, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "hyper_mean_f32",
            crate::DType::F16 => "hyper_mean_f16",
            crate::DType::BF16 => "hyper_mean_bf16",
            other => crate::bail!("hyper_mean_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * hidden;
        if total == 0 {
            return Ok(());
        }
        let dims = [num_tokens as u32, n_streams as u32, hidden as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(xn.0, xn.1),
                DslBinding::In(g.0, g.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `hyper_combine`: `x[t,s,h] + 2 * sigmoid(inj[t,s] / n_streams) * y[t,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        y: (&Buffer, usize),
        inj: (&Buffer, usize),
        out: (&Buffer, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "hyper_combine_f32",
            crate::DType::F16 => "hyper_combine_f16",
            crate::DType::BF16 => "hyper_combine_bf16",
            other => crate::bail!("hyper_combine_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * n_streams * hidden;
        if total == 0 {
            return Ok(());
        }
        let dims = [num_tokens as u32, n_streams as u32, hidden as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(y.0, y.1),
                DslBinding::In(inj.0, inj.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 10],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `hyper_silu_div`: `silu(r * inv_n)`.
    pub fn hyper_silu_div_dsl(
        &self,
        dtype: crate::DType,
        r: (&Buffer, usize),
        out: (&Buffer, usize),
        total: usize,
        inv_n: f32,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "hyper_silu_div_f32",
            crate::DType::F16 => "hyper_silu_div_f16",
            crate::DType::BF16 => "hyper_silu_div_bf16",
            other => crate::bail!("hyper_silu_div_dsl: unsupported dtype {other:?}"),
        };
        if total == 0 {
            return Ok(());
        }
        let cfg = [inv_n];
        let dims = [total as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(r.0, r.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&cfg)),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `hyper_rms_norm`: per-stream RMSNorm with per-stream F32 weight (`simd_sum`).
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_rms_norm_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        weight: (&Buffer, usize),
        out: (&Buffer, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "hyper_rms_norm_f32",
            crate::DType::F16 => "hyper_rms_norm_f16",
            crate::DType::BF16 => "hyper_rms_norm_bf16",
            other => crate::bail!("hyper_rms_norm_dsl: unsupported dtype {other:?}"),
        };
        let rows = num_tokens * n_streams;
        if rows == 0 {
            return Ok(());
        }
        let cfg = [eps];
        let dims = [n_streams as u32, hidden as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(weight.0, weight.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&cfg)),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 10],
            objc2_metal::MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `moe_route_f32`: fused softmax + top-k + optional renorm in 1 simdgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_dsl(
        &self,
        logits: (&Buffer, usize),
        out_indices: (&Buffer, usize),
        out_scores: (&Buffer, usize),
        num_tokens: usize,
        num_experts: usize,
        topk: usize,
        norm_topk: bool,
    ) -> Result<()> {
        if num_tokens == 0 || num_experts == 0 || num_experts > 512 {
            crate::bail!("moe_route_dsl: invalid shape ({num_tokens}, {num_experts})");
        }
        let dims = [num_experts as u32, topk as u32, u32::from(norm_topk)];
        self.dispatch_dsl_bindings(
            "moe_route_f32",
            &[
                DslBinding::In(logits.0, logits.1),
                DslBinding::Out(out_indices.0, out_indices.1),
                DslBinding::Out(out_scores.0, out_scores.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: num_tokens,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `qk_norm_partial_rope`: fused per-head RMSNorm + partial NeoX RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_partial_rope_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        weight: (&Buffer, usize),
        cos_in: (&Buffer, usize),
        sin_in: (&Buffer, usize),
        out: (&Buffer, usize),
        batch: usize,
        n_heads: usize,
        seq_len: usize,
        head_dim: usize,
        half_rot: usize,
        eps: f32,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "qk_norm_partial_rope_f32",
            crate::DType::F16 => "qk_norm_partial_rope_f16",
            crate::DType::BF16 => "qk_norm_partial_rope_bf16",
            other => crate::bail!("qk_norm_partial_rope_dsl: unsupported dtype {other:?}"),
        };
        let rows = batch * n_heads * seq_len;
        if rows == 0 {
            return Ok(());
        }
        let cfg = [eps];
        let dims = [
            n_heads as u32,
            seq_len as u32,
            head_dim as u32,
            half_rot as u32,
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(weight.0, weight.1),
                DslBinding::In(cos_in.0, cos_in.1),
                DslBinding::In(sin_in.0, sin_in.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&cfg)),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 14],
            objc2_metal::MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `gdn_decode_mixer_128`: fused L2-norm + gating + 128x128 state recurrence + Gated RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_mixer_128_dsl(
        &self,
        out_dtype: crate::DType,
        mixed_qkv: (&Buffer, usize),
        a_in: (&Buffer, usize),
        b_in: (&Buffer, usize),
        z_in: (&Buffer, usize),
        neg_exp_a: (&Buffer, usize),
        dt_bias: (&Buffer, usize),
        norm_w: (&Buffer, usize),
        state: (&Buffer, usize),
        out: (&Buffer, usize),
        batch_size: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> Result<()> {
        let artifact = match out_dtype {
            crate::DType::F32 => "gdn_decode_mixer_128_f32",
            crate::DType::F16 => "gdn_decode_mixer_128_f16",
            crate::DType::BF16 => "gdn_decode_mixer_128_bf16",
            other => crate::bail!("gdn_decode_mixer_128_dsl: unsupported dtype {other:?}"),
        };
        let total_v_heads = batch_size * num_v_heads;
        if total_v_heads == 0 {
            return Ok(());
        }
        let cfg = [eps];
        let dims = [
            num_k_heads as u32,
            u32::from(use_sigmoid),
            num_v_heads as u32,
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(mixed_qkv.0, mixed_qkv.1),
                DslBinding::In(a_in.0, a_in.1),
                DslBinding::In(b_in.0, b_in.1),
                DslBinding::In(z_in.0, z_in.1),
                DslBinding::In(neg_exp_a.0, neg_exp_a.1),
                DslBinding::In(dt_bias.0, dt_bias.1),
                DslBinding::In(norm_w.0, norm_w.1),
                DslBinding::Out(state.0, state.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&cfg)),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 22],
            objc2_metal::MTLSize {
                width: total_v_heads,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `hyper_combine_gated`: `x[t,s,h] + gate[t,s] * y[t,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_gated_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        y: (&Buffer, usize),
        gate: (&Buffer, usize),
        out: (&Buffer, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "hyper_combine_gated_f32",
            crate::DType::F16 => "hyper_combine_gated_f16",
            crate::DType::BF16 => "hyper_combine_gated_bf16",
            other => crate::bail!("hyper_combine_gated_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * n_streams * hidden;
        if total == 0 {
            return Ok(());
        }
        let dims = [num_tokens as u32, n_streams as u32, hidden as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(y.0, y.1),
                DslBinding::In(gate.0, gate.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 10],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `hyper_split_silu_inj`: fused split + `silu(r/n)` + `2*sigmoid(inj/n)`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_split_silu_inj_dsl(
        &self,
        dtype: crate::DType,
        di: (&Buffer, usize),
        r_act: (&Buffer, usize),
        inj_gate: (&Buffer, usize),
        num_tokens: usize,
        rank: usize,
        n_streams: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "hyper_split_silu_inj_f32",
            crate::DType::F16 => "hyper_split_silu_inj_f16",
            crate::DType::BF16 => "hyper_split_silu_inj_bf16",
            other => crate::bail!("hyper_split_silu_inj_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * (rank + n_streams);
        if total == 0 {
            return Ok(());
        }
        let dims = [num_tokens as u32, rank as u32, n_streams as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(di.0, di.1),
                DslBinding::Out(r_act.0, r_act.1),
                DslBinding::Out(inj_gate.0, inj_gate.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL 2-pass O(t * topk) GPU CSR MoE expert binning (`n_experts <= 512`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_bin_ids_dsl(
        &self,
        ids: (&Buffer, usize),
        counts: (&Buffer, usize),
        offsets: (&Buffer, usize),
        cursor: (&Buffer, usize),
        rowids: (&Buffer, usize),
        num_tokens: usize,
        topk: usize,
        num_experts: usize,
    ) -> Result<()> {
        let total = num_tokens * topk;
        if total == 0 || num_experts == 0 || num_experts > 512 {
            crate::bail!("moe_bin_ids_dsl: invalid shape ({num_tokens}, {topk}, {num_experts})");
        }
        let dims1 = [total as u32, num_experts as u32];
        self.dispatch_dsl_bindings(
            "moe_bin_count_prefix_u32",
            &[
                DslBinding::In(ids.0, ids.1),
                DslBinding::Out(counts.0, counts.1),
                DslBinding::Out(offsets.0, offsets.1),
                DslBinding::Out(cursor.0, cursor.1),
                DslBinding::Bytes(slice_as_bytes(&dims1)),
            ],
            &[0u32; 10],
            objc2_metal::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )?;
        let dims2 = [total as u32, topk as u32, num_experts as u32];
        self.dispatch_dsl_bindings(
            "moe_bin_scatter_u32",
            &[
                DslBinding::In(ids.0, ids.1),
                DslBinding::Out(cursor.0, cursor.1),
                DslBinding::Out(rowids.0, rowids.1),
                DslBinding::Bytes(slice_as_bytes(&dims2)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `moe_swiglu_merged`: `silu(gate_up[r, i]) * gate_up[r, inter + i]`.
    pub fn moe_swiglu_merged_dsl(
        &self,
        dtype: crate::DType,
        gate_up: (&Buffer, usize),
        out: (&Buffer, usize),
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_swiglu_merged_f32",
            crate::DType::F16 => "moe_swiglu_merged_f16",
            crate::DType::BF16 => "moe_swiglu_merged_bf16",
            other => crate::bail!("moe_swiglu_merged_dsl: unsupported dtype {other:?}"),
        };
        let total = rows * inter;
        if total == 0 {
            return Ok(());
        }
        let dims = [rows as u32, inter as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(gate_up.0, gate_up.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 6],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `moe_weighted_combine`: weighted top-k sum + optional shared-expert residual.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_weighted_combine_dsl(
        &self,
        dtype: crate::DType,
        experts: (&Buffer, usize),
        scores: (&Buffer, usize),
        shared: Option<(&Buffer, usize)>,
        out: (&Buffer, usize),
        num_tokens: usize,
        topk: usize,
        hidden: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_weighted_combine_f32",
            crate::DType::F16 => "moe_weighted_combine_f16",
            crate::DType::BF16 => "moe_weighted_combine_bf16",
            other => crate::bail!("moe_weighted_combine_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * hidden;
        if total == 0 {
            return Ok(());
        }
        let (sh_buf, sh_off, has_shared) = match shared {
            Some((b, o)) => (b, o, 1u32),
            None => (experts.0, experts.1, 0u32),
        };
        let dims = [num_tokens as u32, topk as u32, hidden as u32, has_shared];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(experts.0, experts.1),
                DslBinding::In(scores.0, scores.1),
                DslBinding::In(sh_buf, sh_off),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 10],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `dflash2_block_conv`: fused dynamic 2-tap block conv + optional residual.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_block_conv_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        dynamic_k: (&Buffer, usize),
        base_kernel: (&Buffer, usize),
        residual: Option<(&Buffer, usize)>,
        out: (&Buffer, usize),
        slots: usize,
        hidden: usize,
        kernel_size: usize,
        group_size: usize,
        half_idx: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "dflash2_block_conv_f32",
            crate::DType::F16 => "dflash2_block_conv_f16",
            crate::DType::BF16 => "dflash2_block_conv_bf16",
            other => crate::bail!("dflash2_block_conv_dsl: unsupported dtype {other:?}"),
        };
        let total = slots * hidden;
        if total == 0 {
            return Ok(());
        }
        let (r_buf, r_off, has_res) = match residual {
            Some((b, o)) => (b, o, 1u32),
            None => (x.0, x.1, 0u32),
        };
        let dims = [
            slots as u32,
            hidden as u32,
            kernel_size as u32,
            group_size as u32,
            half_idx as u32,
            has_res,
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(dynamic_k.0, dynamic_k.1),
                DslBinding::In(base_kernel.0, base_kernel.1),
                DslBinding::In(r_buf, r_off),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 12],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `dflash2_topk`: single-dispatch deterministic streaming top-k (`k <= 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_topk_dsl(
        &self,
        dtype: crate::DType,
        logits: (&Buffer, usize),
        values_out: (&Buffer, usize),
        indices_out: (&Buffer, usize),
        nrows: usize,
        ncols: usize,
        k: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "dflash2_topk_f32",
            crate::DType::F16 => "dflash2_topk_f16",
            crate::DType::BF16 => "dflash2_topk_bf16",
            other => crate::bail!("dflash2_topk_dsl: unsupported dtype {other:?}"),
        };
        if nrows == 0 || ncols == 0 || k == 0 {
            return Ok(());
        }
        let dims = [nrows as u32, ncols as u32, k as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(logits.0, logits.1),
                DslBinding::Out(values_out.0, values_out.1),
                DslBinding::Out(indices_out.0, indices_out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: nrows,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `dflash2_greedy_walk`: single-dispatch pairwise candidate path walk.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_greedy_walk_dsl(
        &self,
        dtype: crate::DType,
        topk_vals: (&Buffer, usize),
        topk_ids: (&Buffer, usize),
        gate_hidden: (&Buffer, usize),
        pred_codebook: (&Buffer, usize),
        succ_codebook: (&Buffer, usize),
        out_tokens: (&Buffer, usize),
        anchor_token: u32,
        slots: usize,
        top_k: usize,
        rank: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "dflash2_greedy_walk_f32",
            crate::DType::F16 => "dflash2_greedy_walk_f16",
            crate::DType::BF16 => "dflash2_greedy_walk_bf16",
            other => crate::bail!("dflash2_greedy_walk_dsl: unsupported dtype {other:?}"),
        };
        if slots == 0 {
            return Ok(());
        }
        let dims = [anchor_token, slots as u32, top_k as u32, rank as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(topk_vals.0, topk_vals.1),
                DslBinding::In(topk_ids.0, topk_ids.1),
                DslBinding::In(gate_hidden.0, gate_hidden.1),
                DslBinding::In(pred_codebook.0, pred_codebook.1),
                DslBinding::In(succ_codebook.0, succ_codebook.1),
                DslBinding::Out(out_tokens.0, out_tokens.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 14],
            objc2_metal::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `qsa_index_score`: fused QSA/LSA compressed-key scoring.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_index_score_dsl(
        &self,
        dtype: crate::DType,
        q: (&Buffer, usize),
        kc: (&Buffer, usize),
        scores: (&Buffer, usize),
        rows: usize,
        heads: usize,
        groups: usize,
        dim: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "qsa_index_score_f32",
            crate::DType::F16 => "qsa_index_score_f16",
            crate::DType::BF16 => "qsa_index_score_bf16",
            other => crate::bail!("qsa_index_score_dsl: unsupported dtype {other:?}"),
        };
        if rows == 0 || groups == 0 {
            return Ok(());
        }
        let dims = [rows as u32, heads as u32, groups as u32, dim as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(q.0, q.1),
                DslBinding::In(kc.0, kc.1),
                DslBinding::Out(scores.0, scores.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: groups,
                height: rows,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `qsa_topk_expand`: exact deterministic on-GPU QSA top-k selection + token expand.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_topk_expand_dsl(
        &self,
        scores: (&Buffer, usize),
        row_meta: (&Buffer, usize),
        out_tokens: (&Buffer, usize),
        rows: usize,
        stride_groups: usize,
        blocks: usize,
        ratio: usize,
        out_width: usize,
    ) -> Result<()> {
        if rows == 0 || out_width == 0 {
            return Ok(());
        }
        let dims = [
            rows as u32,
            stride_groups as u32,
            blocks as u32,
            ratio as u32,
            out_width as u32,
        ];
        self.dispatch_dsl_bindings(
            "qsa_topk_expand_f32",
            &[
                DslBinding::In(scores.0, scores.1),
                DslBinding::In(row_meta.0, row_meta.1),
                DslBinding::Out(out_tokens.0, out_tokens.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 8],
            objc2_metal::MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `qsa_gather_paged_kv`: coalesced single-launch paged KV gather.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_dsl(
        &self,
        dtype: crate::DType,
        cache: (&Buffer, usize),
        block_table: (&Buffer, usize),
        tokens: (&Buffer, usize),
        out: (&Buffer, usize),
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "qsa_gather_paged_kv_f32",
            crate::DType::F16 => "qsa_gather_paged_kv_f16",
            crate::DType::BF16 => "qsa_gather_paged_kv_bf16",
            other => crate::bail!("qsa_gather_paged_kv_dsl: unsupported dtype {other:?}"),
        };
        if n_tokens == 0 || heads == 0 {
            return Ok(());
        }
        let dims = [
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(cache.0, cache.1),
                DslBinding::In(block_table.0, block_table.1),
                DslBinding::In(tokens.0, tokens.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 10],
            objc2_metal::MTLSize {
                width: n_tokens,
                height: heads,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `qsa_gather_paged_kv_fp8`: fused paged `F8E4M3` gather + dequant + scale.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_fp8_dsl(
        &self,
        out_dtype: crate::DType,
        cache: (&Buffer, usize),
        scale: (&Buffer, usize),
        block_table: (&Buffer, usize),
        tokens: (&Buffer, usize),
        out: (&Buffer, usize),
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<()> {
        let artifact = match out_dtype {
            crate::DType::F32 => "qsa_gather_paged_kv_fp8_f32",
            crate::DType::F16 => "qsa_gather_paged_kv_fp8_f16",
            crate::DType::BF16 => "qsa_gather_paged_kv_fp8_bf16",
            other => crate::bail!("qsa_gather_paged_kv_fp8_dsl: unsupported dtype {other:?}"),
        };
        if n_tokens == 0 || heads == 0 {
            return Ok(());
        }
        let dims = [
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(cache.0, cache.1),
                DslBinding::In(scale.0, scale.1),
                DslBinding::In(block_table.0, block_table.1),
                DslBinding::In(tokens.0, tokens.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 12],
            objc2_metal::MTLSize {
                width: n_tokens,
                height: heads,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `qsa_sparse_prefill`: zero-sync fused QSA sparse attention (Eager or Paged KV).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_prefill_dsl(
        &self,
        dtype: crate::DType,
        q: (&Buffer, usize),
        k: (&Buffer, usize),
        v: (&Buffer, usize),
        top_groups: (&Buffer, usize),
        block_table: (&Buffer, usize),
        out: (&Buffer, usize),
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
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "qsa_sparse_prefill_f32",
            crate::DType::F16 => "qsa_sparse_prefill_f16",
            crate::DType::BF16 => "qsa_sparse_prefill_bf16",
            other => crate::bail!("qsa_sparse_prefill_dsl: unsupported dtype {other:?}"),
        };
        if sparse_n == 0 || heads == 0 {
            return Ok(());
        }
        let dims = [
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
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(q.0, q.1),
                DslBinding::In(k.0, k.1),
                DslBinding::In(v.0, v.1),
                DslBinding::In(top_groups.0, top_groups.1),
                DslBinding::In(block_table.0, block_table.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 14],
            objc2_metal::MTLSize {
                width: heads,
                height: sparse_n,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `gdn_scan_trail_io`: GDN scan with per-step state-trail recording.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_trail_dsl(
        &self,
        dtype: crate::DType,
        q: (&Buffer, usize),
        k: (&Buffer, usize),
        v: (&Buffer, usize),
        g: (&Buffer, usize),
        beta: (&Buffer, usize),
        state: (&Buffer, usize),
        out: (&Buffer, usize),
        trail_states: (&Buffer, usize),
        bh_total: usize,
        seq_len: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<()> {
        let artifact = match (k_dim, v_dim, dtype) {
            (128, 128, crate::DType::F32) => "gdn_scan_trail_io_k128_v128_f32",
            (128, 128, crate::DType::F16) => "gdn_scan_trail_io_k128_v128_f16",
            (128, 128, crate::DType::BF16) => "gdn_scan_trail_io_k128_v128_bf16",
            (64, 64, crate::DType::F32) => "gdn_scan_trail_io_k64_v64_f32",
            (64, 64, crate::DType::F16) => "gdn_scan_trail_io_k64_v64_f16",
            (64, 64, crate::DType::BF16) => "gdn_scan_trail_io_k64_v64_bf16",
            _ => crate::bail!("gdn_scan_trail_dsl: unsupported ({k_dim}, {v_dim}, {dtype:?})"),
        };
        if bh_total == 0 || seq_len == 0 {
            return Ok(());
        }
        let dims = [bh_total as u32, seq_len as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(q.0, q.1),
                DslBinding::In(k.0, k.1),
                DslBinding::In(v.0, v.1),
                DslBinding::In(g.0, g.1),
                DslBinding::In(beta.0, beta.1),
                DslBinding::Out(state.0, state.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Out(trail_states.0, trail_states.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 18],
            objc2_metal::MTLSize {
                width: v_dim / 64,
                height: bh_total,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `ple_ngram_hash`: batched 64-bit rolling N-gram hash in pure `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_ngram_hash_dsl(
        &self,
        seq: (&Buffer, usize),
        mult_lo: (&Buffer, usize),
        mult_hi: (&Buffer, usize),
        sizes: (&Buffer, usize),
        offsets: (&Buffer, usize),
        rows_out: (&Buffer, usize),
        batch: usize,
        seq_len: usize,
        order: usize,
        heads: usize,
        eos: u32,
    ) -> Result<()> {
        let total_tokens = batch * seq_len;
        if total_tokens == 0 {
            return Ok(());
        }
        let dims = [
            batch as u32,
            seq_len as u32,
            order as u32,
            heads as u32,
            eos,
        ];
        self.dispatch_dsl_bindings(
            "ple_ngram_hash_u32",
            &[
                DslBinding::In(seq.0, seq.1),
                DslBinding::In(mult_lo.0, mult_lo.1),
                DslBinding::In(mult_hi.0, mult_hi.1),
                DslBinding::In(sizes.0, sizes.1),
                DslBinding::In(offsets.0, offsets.1),
                DslBinding::Out(rows_out.0, rows_out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 14],
            objc2_metal::MTLSize {
                width: total_tokens.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `ple_gate_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_norm_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        key: (&Buffer, usize),
        value: (&Buffer, usize),
        norm_query: (&Buffer, usize),
        norm_key: (&Buffer, usize),
        norm_conv: (&Buffer, usize),
        gv_out: (&Buffer, usize),
        u_out: (&Buffer, usize),
        tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "ple_gate_norm_f32",
            crate::DType::F16 => "ple_gate_norm_f16",
            crate::DType::BF16 => "ple_gate_norm_bf16",
            other => crate::bail!("ple_gate_norm_dsl: unsupported dtype {other:?}"),
        };
        if tokens == 0 || n_streams == 0 || hidden == 0 {
            return Ok(());
        }
        let cfg = [eps];
        let dims = [tokens as u32, n_streams as u32, hidden as u32];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(key.0, key.1),
                DslBinding::In(value.0, value.1),
                DslBinding::In(norm_query.0, norm_query.1),
                DslBinding::In(norm_key.0, norm_key.1),
                DslBinding::In(norm_conv.0, norm_conv.1),
                DslBinding::Out(gv_out.0, gv_out.1),
                DslBinding::Out(u_out.0, u_out.1),
                DslBinding::Bytes(slice_as_bytes(&cfg)),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 20],
            objc2_metal::MTLSize {
                width: tokens * n_streams,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `ple_dilated_conv_silu_add`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_silu_add_dsl(
        &self,
        dtype: crate::DType,
        u: (&Buffer, usize),
        gv: (&Buffer, usize),
        conv_w: (&Buffer, usize),
        state_in: (&Buffer, usize),
        state_out: (&Buffer, usize),
        delta_out: (&Buffer, usize),
        trail_out: (&Buffer, usize),
        batch: usize,
        seq_len: usize,
        channels: usize,
        kernel: usize,
        dilation: usize,
        has_state: bool,
        record_trail: bool,
    ) -> Result<()> {
        let artifact = match dtype {
            crate::DType::F32 => "ple_dilated_conv_silu_add_f32",
            crate::DType::F16 => "ple_dilated_conv_silu_add_f16",
            crate::DType::BF16 => "ple_dilated_conv_silu_add_bf16",
            other => crate::bail!("ple_dilated_conv_silu_add_dsl: unsupported dtype {other:?}"),
        };
        let total = batch * seq_len * channels;
        if total == 0 {
            return Ok(());
        }
        let dims = [
            batch as u32,
            seq_len as u32,
            channels as u32,
            kernel as u32,
            dilation as u32,
            u32::from(has_state),
            u32::from(record_trail),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(u.0, u.1),
                DslBinding::In(gv.0, gv.1),
                DslBinding::In(conv_w.0, conv_w.1),
                DslBinding::In(state_in.0, state_in.1),
                DslBinding::Out(state_out.0, state_out.1),
                DslBinding::Out(delta_out.0, delta_out.1),
                DslBinding::Out(trail_out.0, trail_out.1),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 16],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `ple_fp8_gather_overlay`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_fp8_gather_overlay_dsl(
        &self,
        out_dtype: crate::DType,
        row_ids: (&Buffer, usize),
        base_fp8_u32: (&Buffer, usize),
        overlay_keys: (&Buffer, usize),
        overlay_revs: (&Buffer, usize),
        overlay_vals: (&Buffer, usize),
        out: (&Buffer, usize),
        num_lookups: usize,
        width: usize,
        scale: f32,
        overlay_mask: u32,
        pinned_rev: u32,
        has_overlay: bool,
    ) -> Result<()> {
        let artifact = match out_dtype {
            crate::DType::F32 => "ple_fp8_gather_overlay_f32",
            crate::DType::F16 => "ple_fp8_gather_overlay_f16",
            crate::DType::BF16 => "ple_fp8_gather_overlay_bf16",
            other => crate::bail!("ple_fp8_gather_overlay_dsl: unsupported dtype {other:?}"),
        };
        let total = num_lookups * width;
        if total == 0 {
            return Ok(());
        }
        let cfg = [scale];
        let dims = [
            num_lookups as u32,
            width as u32,
            overlay_mask,
            pinned_rev,
            u32::from(has_overlay),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(row_ids.0, row_ids.1),
                DslBinding::In(base_fp8_u32.0, base_fp8_u32.1),
                DslBinding::In(overlay_keys.0, overlay_keys.1),
                DslBinding::In(overlay_revs.0, overlay_revs.1),
                DslBinding::In(overlay_vals.0, overlay_vals.1),
                DslBinding::Out(out.0, out.1),
                DslBinding::Bytes(slice_as_bytes(&cfg)),
                DslBinding::Bytes(slice_as_bytes(&dims)),
            ],
            &[0u32; 16],
            objc2_metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Hanzo DSL `moe_afq_gate_up_silu`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_gate_up_silu_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        w_gate: (&Buffer, usize),
        s_gate: (&Buffer, usize),
        b_gate: (&Buffer, usize),
        w_up: (&Buffer, usize),
        s_up: (&Buffer, usize),
        b_up: (&Buffer, usize),
        offsets: (&Buffer, usize),
        rowids: (&Buffer, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        act_mode: u32,
    ) -> Result<MetalStorage> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_afq_gate_up_silu_f32",
            crate::DType::F16 => "moe_afq_gate_up_silu_f16",
            crate::DType::BF16 => "moe_afq_gate_up_silu_bf16",
            other => crate::bail!("moe_afq_gate_up_silu_dsl: unsupported dtype {other:?}"),
        };
        let out_count = num_tokens * topk * n;
        let out_buf = self.new_buffer(out_count, dtype, "moe_afq_gate_up_silu_out")?;
        let meta = [
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            act_mode,
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(w_gate.0, w_gate.1),
                DslBinding::In(s_gate.0, s_gate.1),
                DslBinding::In(b_gate.0, b_gate.1),
                DslBinding::In(w_up.0, w_up.1),
                DslBinding::In(s_up.0, s_up.1),
                DslBinding::In(b_up.0, b_up.1),
                DslBinding::In(offsets.0, offsets.1),
                DslBinding::In(rowids.0, rowids.1),
                DslBinding::Out(&out_buf, 0),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 22],
            objc2_metal::MTLSize {
                width: n.div_ceil(4),
                height: num_experts,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(MetalStorage::new(out_buf, self.clone(), out_count, dtype))
    }

    /// Hanzo DSL `moe_afq_down_weighted`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_down_weighted_dsl(
        &self,
        dtype: crate::DType,
        act: (&Buffer, usize),
        w_down: (&Buffer, usize),
        s_down: (&Buffer, usize),
        b_down: (&Buffer, usize),
        ids: (&Buffer, usize),
        weights: (&Buffer, usize),
        shared: (&Buffer, usize),
        num_tokens: usize,
        n: usize,
        k: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        has_shared: bool,
    ) -> Result<MetalStorage> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_afq_down_weighted_f32",
            crate::DType::F16 => "moe_afq_down_weighted_f16",
            crate::DType::BF16 => "moe_afq_down_weighted_bf16",
            other => crate::bail!("moe_afq_down_weighted_dsl: unsupported dtype {other:?}"),
        };
        let out_count = num_tokens * n;
        let out_buf = self.new_buffer(out_count, dtype, "moe_afq_down_weighted_out")?;
        let meta = [
            num_tokens as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(has_shared),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(act.0, act.1),
                DslBinding::In(w_down.0, w_down.1),
                DslBinding::In(s_down.0, s_down.1),
                DslBinding::In(b_down.0, b_down.1),
                DslBinding::In(ids.0, ids.1),
                DslBinding::In(weights.0, weights.1),
                DslBinding::In(shared.0, shared.1),
                DslBinding::Out(&out_buf, 0),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 18],
            objc2_metal::MTLSize {
                width: n.div_ceil(4),
                height: num_tokens,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(MetalStorage::new(out_buf, self.clone(), out_count, dtype))
    }

    /// Hanzo DSL `moe_afq_grouped_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_grouped_proj_dsl(
        &self,
        dtype: crate::DType,
        x: (&Buffer, usize),
        w_q: (&Buffer, usize),
        scales: (&Buffer, usize),
        biases: (&Buffer, usize),
        offsets: (&Buffer, usize),
        rowids: (&Buffer, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        x_has_slot: bool,
    ) -> Result<MetalStorage> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_afq_grouped_proj_f32",
            crate::DType::F16 => "moe_afq_grouped_proj_f16",
            crate::DType::BF16 => "moe_afq_grouped_proj_bf16",
            other => crate::bail!("moe_afq_grouped_proj_dsl: unsupported dtype {other:?}"),
        };
        let out_count = num_tokens * topk * n;
        let out_buf = self.new_buffer(out_count, dtype, "moe_afq_grouped_proj_out")?;
        let meta = [
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(x_has_slot),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(x.0, x.1),
                DslBinding::In(w_q.0, w_q.1),
                DslBinding::In(scales.0, scales.1),
                DslBinding::In(biases.0, biases.1),
                DslBinding::In(offsets.0, offsets.1),
                DslBinding::In(rowids.0, rowids.1),
                DslBinding::Out(&out_buf, 0),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 16],
            objc2_metal::MTLSize {
                width: n.div_ceil(4),
                height: num_experts,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(MetalStorage::new(out_buf, self.clone(), out_count, dtype))
    }

    /// Hanzo DSL `moe_grouped_pq2_0`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_pq2_0_dsl(
        &self,
        dtype: crate::DType,
        wq: (&Buffer, usize),
        x: (&Buffer, usize),
        offsets: (&Buffer, usize),
        rowids: (&Buffer, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<MetalStorage> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_grouped_pq2_0_f32",
            crate::DType::F16 => "moe_grouped_pq2_0_f16",
            crate::DType::BF16 => "moe_grouped_pq2_0_bf16",
            other => crate::bail!("moe_grouped_pq2_0_dsl: unsupported dtype {other:?}"),
        };
        let out_count = num_tokens * topk * n;
        let out_buf = self.new_buffer(out_count, dtype, "moe_grouped_pq2_0_out")?;
        let meta = [
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(wq.0, wq.1),
                DslBinding::In(x.0, x.1),
                DslBinding::In(offsets.0, offsets.1),
                DslBinding::In(rowids.0, rowids.1),
                DslBinding::Out(&out_buf, 0),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 12],
            objc2_metal::MTLSize {
                width: n.div_ceil(4),
                height: num_experts,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(MetalStorage::new(out_buf, self.clone(), out_count, dtype))
    }

    /// Hanzo DSL `moe_grouped_q4k`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_q4k_dsl(
        &self,
        dtype: crate::DType,
        wq: (&Buffer, usize),
        x: (&Buffer, usize),
        offsets: (&Buffer, usize),
        rowids: (&Buffer, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<MetalStorage> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_grouped_q4k_f32",
            crate::DType::F16 => "moe_grouped_q4k_f16",
            crate::DType::BF16 => "moe_grouped_q4k_bf16",
            other => crate::bail!("moe_grouped_q4k_dsl: unsupported dtype {other:?}"),
        };
        let out_count = num_tokens * topk * n;
        let out_buf = self.new_buffer(out_count, dtype, "moe_grouped_q4k_out")?;
        let meta = [
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(wq.0, wq.1),
                DslBinding::In(x.0, x.1),
                DslBinding::In(offsets.0, offsets.1),
                DslBinding::In(rowids.0, rowids.1),
                DslBinding::Out(&out_buf, 0),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 12],
            objc2_metal::MTLSize {
                width: n.div_ceil(4),
                height: num_experts,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(MetalStorage::new(out_buf, self.clone(), out_count, dtype))
    }

    /// Hanzo DSL `moe_mxfp4_grouped_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp4_grouped_proj_dsl(
        &self,
        dtype: crate::DType,
        w_fp4: (&Buffer, usize),
        scales_e8m0: (&Buffer, usize),
        x: (&Buffer, usize),
        offsets: (&Buffer, usize),
        rowids: (&Buffer, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<MetalStorage> {
        let artifact = match dtype {
            crate::DType::F32 => "moe_mxfp4_grouped_proj_f32",
            crate::DType::F16 => "moe_mxfp4_grouped_proj_f16",
            crate::DType::BF16 => "moe_mxfp4_grouped_proj_bf16",
            other => crate::bail!("moe_mxfp4_grouped_proj_dsl: unsupported dtype {other:?}"),
        };
        let out_count = num_tokens * topk * n;
        let out_buf = self.new_buffer(out_count, dtype, "moe_mxfp4_grouped_proj_out")?;
        let meta = [
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ];
        self.dispatch_dsl_bindings(
            artifact,
            &[
                DslBinding::In(w_fp4.0, w_fp4.1),
                DslBinding::In(scales_e8m0.0, scales_e8m0.1),
                DslBinding::In(x.0, x.1),
                DslBinding::In(offsets.0, offsets.1),
                DslBinding::In(rowids.0, rowids.1),
                DslBinding::Out(&out_buf, 0),
                DslBinding::Bytes(slice_as_bytes(&meta)),
            ],
            &[0u32; 14],
            objc2_metal::MTLSize {
                width: n.div_ceil(4),
                height: num_experts,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(MetalStorage::new(out_buf, self.clone(), out_count, dtype))
    }
}

fn slice_as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
}

#[cfg(test)]
mod dsl_metal_dispatch {
    use super::*;
    use crate::Device;

    // Every buffer bound through `dispatch_dsl` at a NONZERO byte offset -- weights, activation and
    // output -- with guard words around the output that must survive. Production allocates a fresh
    // dst (offset 0), so only this seam-level test can prove output offsets bind correctly.
    #[test]
    fn pq2_dsl_seam_honours_every_offset() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let (n, k) = (96usize, 512usize);
        let (codes, d) = hanzo_kernel::ternary::pq2_0_synth(n, k, 5);
        let raw = hanzo_kernel::ternary::pq2_0_gguf_bytes(&codes, &d, n, k);
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.37).sin()).collect();
        let want = hanzo_kernel::ternary::pq2_0_gguf_ref(&raw, &x, n, k);

        let (wpad, xpad, opad) = (64usize, 48usize, 16usize); // bytes, multiples of 16
        let mut wbytes = vec![0xA5u8; wpad];
        wbytes.extend_from_slice(&raw);
        let mut xv = vec![f32::NAN; xpad / 4];
        xv.extend_from_slice(&x);
        let guard = -12345.0f32;
        let ov = vec![guard; opad / 4 + n + 4];
        let wb = md.new_buffer_with_data(&wbytes).unwrap();
        let xb = md.new_buffer_with_data(&xv).unwrap();
        let ob = md.new_buffer_with_data(&ov).unwrap();
        let nwords = raw.len() / 4;
        let meta = md
            .dsl_const_u32(&[k as u32, n as u32, nwords as u32])
            .unwrap();
        let (artifact, nsg, nr0) = crate::quantized::dsl::pq2_matvec_artifact(n, false);
        md.dispatch_dsl(
            artifact,
            &[(&*wb, wpad), (&*xb, xpad), (&*ob, opad), (&*meta, 0)],
            2,
            &[0u32; 8],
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
        .unwrap();
        md.wait_until_completed().unwrap();
        let got: Vec<f32> = read_to_vec(&ob, opad / 4 + n + 4);
        assert!(
            got[..opad / 4].iter().all(|v| *v == guard),
            "wrote before the output offset"
        );
        assert!(
            got[opad / 4 + n..].iter().all(|v| *v == guard),
            "wrote past the output"
        );
        let out = &got[opad / 4..opad / 4 + n];
        let maxref = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let rel = want
            .iter()
            .zip(out)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / maxref;
        assert!(rel <= 1e-5, "offset dispatch rel {rel}");
    }

    fn rms_ref(x: &[f32], w: &[f32], rows: usize, n: usize, eps: f32) -> Vec<f32> {
        let mut o = vec![0f32; rows * n];
        for r in 0..rows {
            let b = r * n;
            let ss: f32 = (0..n).map(|i| x[b + i] * x[b + i]).sum();
            let d = (ss / n as f32 + eps).sqrt();
            for i in 0..n {
                o[b + i] = x[b + i] / d * w[i];
            }
        }
        o
    }

    // A DSL-generated (cubecl) rms_norm_blk kernel, extracted to MSL, dispatched through ml's REAL
    // Metal pipeline (compile_msl + command_encoder) -- the Metal twin of the Vulkan kernel_spv seam.
    #[test]
    fn rms_norm_blk_dsl_via_ml_metal() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let (rows, n) = (37usize, 128usize);
        let (nt, eps) = (n, 1e-5f32);
        let x: Vec<f32> = (0..rows * n)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let w: Vec<f32> = (0..n).map(|i| 1.0 + (i % 5) as f32 * 0.1).collect();
        let want = rms_ref(&x, &w, rows, n, eps);

        let msl = format!(
            "#include <metal_stdlib>\n{}",
            include_str!("../metal/dsl/rms_norm_blk.metal")
        );
        let pl = md.compile_msl("rms_norm_blk_f_f32", &msl).unwrap();

        let xb = md.new_buffer_with_data(&x).unwrap();
        let wb = md.new_buffer_with_data(&w).unwrap();
        let ob = md.new_buffer_with_data(&vec![0f32; rows * n]).unwrap();
        let eb = md.new_buffer_with_data(&[eps][..]).unwrap();
        let ndb = md.new_buffer_with_data(&[n as u32][..]).unwrap();
        let ib = md.new_buffer_with_data(&[0u32; 10][..]).unwrap();
        {
            let enc = md.command_encoder().unwrap();
            let e = enc.as_ref();
            e.set_compute_pipeline_state(&pl);
            e.set_input_buffer(0, Some(&*xb), 0);
            e.set_input_buffer(1, Some(&*wb), 0);
            e.set_output_buffer(2, Some(&*ob), 0);
            e.set_input_buffer(3, Some(&*eb), 0);
            e.set_input_buffer(4, Some(&*ndb), 0);
            e.set_input_buffer(5, Some(&*ib), 0);
            let grid = objc2_metal::MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            };
            let tg = objc2_metal::MTLSize {
                width: nt,
                height: 1,
                depth: 1,
            };
            e.dispatch_thread_groups(grid, tg);
        }
        md.wait_until_completed().unwrap();
        let got: Vec<f32> = read_to_vec(&*ob, rows * n);
        let mut mr = 0f32;
        for (a, b) in want.iter().zip(got.iter()) {
            mr = mr.max((a - b).abs() / a.abs().max(1e-4));
        }
        eprintln!("[rms_norm_blk DSL-via-ml-Metal] rows={rows} n={n} max_rel={mr:.2e}");
        assert!(mr < 2e-3, "DSL rms_norm_blk metal dispatch max_rel {mr}");
    }

    // The seam PRIMITIVE: resolve rms_norm_blk by name via `kernel_msl` and dispatch it through the
    // reusable `MetalDevice::dispatch_dsl` (compile + bind data 0..N-1 + populate the info_st buffer at
    // N), instead of open-coding compile+encode. Proves the registry -> native-dispatch wiring end to
    // end -- the single path every migrated kernel reuses. Same shape + tolerance as the open-coded twin.
    #[test]
    fn dsl_seam_dispatch_via_registry() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let (rows, n, eps) = (37usize, 128usize, 1e-5f32);
        let x: Vec<f32> = (0..rows * n)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let w: Vec<f32> = (0..n).map(|i| 1.0 + (i % 5) as f32 * 0.1).collect();
        let want = rms_ref(&x, &w, rows, n, eps);

        let xb = md.new_buffer_with_data(&x).unwrap();
        let wb = md.new_buffer_with_data(&w).unwrap();
        let ob = md.new_buffer_with_data(&vec![0f32; rows * n]).unwrap();
        let eb = md.new_buffer_with_data(&[eps][..]).unwrap();
        let ndb = md.new_buffer_with_data(&[n as u32][..]).unwrap();
        // rms_norm_blk binds 0=x 1=w 2=out 3=eps 4=n ; info_st (element lengths) trails at buffer 5.
        let grid = objc2_metal::MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        };
        let tg = objc2_metal::MTLSize {
            width: n,
            height: 1,
            depth: 1,
        };
        md.dispatch_dsl(
            "rms_norm_blk",
            &[(&*xb, 0), (&*wb, 0), (&*ob, 0), (&*eb, 0), (&*ndb, 0)],
            2,
            &[0u32; 10],
            grid,
            tg,
        )
        .unwrap();
        md.wait_until_completed().unwrap();

        let got: Vec<f32> = read_to_vec(&*ob, rows * n);
        let mr = want
            .iter()
            .zip(&got)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs() / a.abs().max(1e-4)));
        eprintln!("[dsl_seam dispatch_dsl] rms_norm_blk rows={rows} n={n} max_rel={mr:.2e}");
        assert!(mr < 2e-3, "seam dispatch_dsl rms_norm_blk max_rel {mr}");
    }

    fn max_rel(want: &[f32], got: &[f32]) -> f32 {
        let scale = want.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
        want.iter()
            .zip(got)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs() / scale))
    }

    #[test]
    fn gdn_conv1d_dsl_via_ml_metal() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let (batch, conv_dim, seq_len) = (2usize, 17usize, 19usize);
        let x: Vec<f32> = (0..batch * conv_dim * seq_len)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let w: Vec<f32> = (0..conv_dim * 4)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let want = hanzo_kernel::gdn::gdn_conv1d_ref(&x, &w, batch, conv_dim, seq_len, 4);

        // Nonzero offsets verify buffer-offset binding in `dispatch_dsl_bindings`.
        let pad = 7usize;
        let mut x_pad = vec![99.0f32; pad];
        x_pad.extend_from_slice(&x);
        let mut w_pad = vec![99.0f32; pad];
        w_pad.extend_from_slice(&w);
        let xb = md.new_buffer_with_data(&x_pad).unwrap();
        let wb = md.new_buffer_with_data(&w_pad).unwrap();
        let ob = md
            .new_buffer_with_data(&vec![0f32; pad + want.len()])
            .unwrap();
        let off = pad * std::mem::size_of::<f32>();

        md.gdn_conv1d_dsl(
            (&*xb, off),
            (&*wb, off),
            (&*ob, off),
            batch,
            conv_dim,
            seq_len,
        )
        .unwrap();
        md.wait_until_completed().unwrap();

        let full: Vec<f32> = read_to_vec(&*ob, pad + want.len());
        let mr = max_rel(&want, &full[pad..]);
        eprintln!(
            "[dsl_seam gdn_conv1d_dsl] shape=({batch},{conv_dim},{seq_len}) max_rel={mr:.2e}"
        );
        assert!(mr < 1e-5, "gdn_conv1d_dsl max_rel {mr}");
    }

    #[test]
    fn gdn_gating_dsl_via_ml_metal() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let (batch_tokens, num_heads) = (11usize, 16usize);
        let total = batch_tokens * num_heads;
        let b: Vec<f32> = (0..total).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let a: Vec<f32> = (0..total)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect();
        let a_log: Vec<f32> = (0..num_heads).map(|i| -0.5 + (i as f32) * 0.05).collect();
        let dt_bias: Vec<f32> = (0..num_heads).map(|i| 0.2 - (i as f32) * 0.03).collect();
        let (want_beta, want_g) =
            hanzo_kernel::gdn::gdn_gating_ref(&b, &a, &a_log, &dt_bias, num_heads, false);

        let bb = md.new_buffer_with_data(&b).unwrap();
        let ab = md.new_buffer_with_data(&a).unwrap();
        let alb = md.new_buffer_with_data(&a_log).unwrap();
        let dtb = md.new_buffer_with_data(&dt_bias).unwrap();
        let beta_b = md.new_buffer_with_data(&vec![0f32; total]).unwrap();
        let g_b = md.new_buffer_with_data(&vec![0f32; total]).unwrap();

        md.gdn_gating_dsl(
            (&*bb, 0),
            (&*ab, 0),
            (&*alb, 0),
            (&*dtb, 0),
            (&*beta_b, 0),
            (&*g_b, 0),
            batch_tokens,
            num_heads,
        )
        .unwrap();
        md.wait_until_completed().unwrap();

        let got_beta: Vec<f32> = read_to_vec(&*beta_b, total);
        let got_g: Vec<f32> = read_to_vec(&*g_b, total);
        let mr_beta = max_rel(&want_beta, &got_beta);
        let mr_g = max_rel(&want_g, &got_g);
        eprintln!(
            "[dsl_seam gdn_gating_dsl] total={total} nh={num_heads} beta_rel={mr_beta:.2e} g_rel={mr_g:.2e}"
        );
        assert!(mr_beta < 1e-5, "gdn_gating_dsl beta max_rel {mr_beta}");
        assert!(mr_g < 1e-5, "gdn_gating_dsl g max_rel {mr_g}");
    }

    #[test]
    fn gdn_scan_lanes_dsl_via_ml_metal() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let (bh, seq) = (3usize, 9usize);
        for &(k_dim, v_dim, lanes) in &[(64usize, 64usize, 4usize), (128, 128, 4), (128, 128, 8)] {
            let [q, k, v, g, beta, state_init] =
                hanzo_kernel::gdn::gdn_synth(bh, seq, k_dim, v_dim, 42);
            let mut want_state = state_init.clone();
            let want_out = hanzo_kernel::gdn::gdn_scan_ref(
                &q,
                &k,
                &v,
                &g,
                &beta,
                &mut want_state,
                bh,
                seq,
                k_dim,
                v_dim,
            );

            let qb = md.new_buffer_with_data(&q).unwrap();
            let kb = md.new_buffer_with_data(&k).unwrap();
            let vb = md.new_buffer_with_data(&v).unwrap();
            let gb = md.new_buffer_with_data(&g).unwrap();
            let betab = md.new_buffer_with_data(&beta).unwrap();
            let stateb = md.new_buffer_with_data(&state_init).unwrap();
            let outb = md
                .new_buffer_with_data(&vec![0f32; bh * seq * v_dim])
                .unwrap();

            md.gdn_scan_lanes_dsl(
                (&*qb, 0),
                (&*kb, 0),
                (&*vb, 0),
                (&*gb, 0),
                (&*betab, 0),
                (&*stateb, 0),
                (&*outb, 0),
                bh,
                seq,
                k_dim,
                v_dim,
                lanes,
            )
            .unwrap();
            md.wait_until_completed().unwrap();

            let got_out: Vec<f32> = read_to_vec(&*outb, bh * seq * v_dim);
            let got_state: Vec<f32> = read_to_vec(&*stateb, bh * k_dim * v_dim);
            let mr_out = max_rel(&want_out, &got_out);
            let mr_state = max_rel(&want_state, &got_state);
            eprintln!(
                "[dsl_seam gdn_scan_lanes_dsl] k={k_dim} v={v_dim} l={lanes} out_rel={mr_out:.2e} state_rel={mr_state:.2e}"
            );
            assert!(mr_out < 1e-5, "gdn_scan_lanes out max_rel {mr_out}");
            assert!(mr_state < 1e-5, "gdn_scan_lanes state max_rel {mr_state}");
        }
    }

    #[test]
    fn flash_attn_dsl_via_ml_metal() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let cases = [
            // (batch, n_heads, n_kv, seq_q, seq_k, d, causal)
            (1usize, 8usize, 2usize, 1usize, 37usize, 64usize, false),
            (1, 4, 2, 40, 40, 64, true),
            (2, 4, 2, 1, 23, 128, false),
            (2, 4, 2, 19, 19, 128, true),
        ];
        for &(batch, n_heads, n_kv, seq_q, seq_k, d, causal) in &cases {
            let q: Vec<f32> = (0..batch * n_heads * seq_q * d)
                .map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.04)
                .collect();
            let k: Vec<f32> = (0..batch * n_kv * seq_k * d)
                .map(|i| (((i * 11) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let v: Vec<f32> = (0..batch * n_kv * seq_k * d)
                .map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.05)
                .collect();

            let mut want = Vec::with_capacity(q.len());
            let q_b = n_heads * seq_q * d;
            let kv_b = n_kv * seq_k * d;
            for b in 0..batch {
                want.extend_from_slice(&hanzo_kernel::attn::sdpa_ref(
                    &q[b * q_b..(b + 1) * q_b],
                    &k[b * kv_b..(b + 1) * kv_b],
                    &v[b * kv_b..(b + 1) * kv_b],
                    n_heads,
                    n_kv,
                    seq_q,
                    seq_k,
                    d,
                    causal,
                ));
            }

            let qb = md.new_buffer_with_data(&q).unwrap();
            let kb = md.new_buffer_with_data(&k).unwrap();
            let vb = md.new_buffer_with_data(&v).unwrap();
            let ob = md.new_buffer_with_data(&vec![0f32; want.len()]).unwrap();
            let scale = 1.0f32 / (d as f32).sqrt();
            md.flash_attn_dsl(
                (&*qb, 0),
                (&*kb, 0),
                (&*vb, 0),
                (&*ob, 0),
                batch,
                n_heads,
                n_kv,
                seq_q,
                seq_k,
                d,
                causal,
                scale,
                [kv_b, seq_k * d, d],
                0,
            )
            .unwrap();
            md.wait_until_completed().unwrap();

            let got: Vec<f32> = read_to_vec(&*ob, want.len());
            for b in 0..batch {
                let w = &want[b * q_b..(b + 1) * q_b];
                let g = &got[b * q_b..(b + 1) * q_b];
                let mr = max_rel(w, g);
                let max_abs = w.iter().zip(g).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                let want_max = w.iter().fold(0f32, |m, x| m.max(x.abs()));
                eprintln!(
                    "[dsl_seam flash_attn_dsl] b={b}/{batch} nh={n_heads}/{n_kv} sq={seq_q} sk={seq_k} d={d} causal={causal} want_max={want_max:.3} max_abs={max_abs:.2e} max_rel={mr:.2e}"
                );
                assert!(mr < 5e-3, "flash_attn_dsl b={b} max_rel {mr}");
            }
        }
    }
}

// The DSL-vs-hand decode board: a committed DSL (cubecl) kernel raced against its shipped hand-written
// Metal twin, on the SAME device through ml's real encoder, at live decode + batch shapes. The arm
// gates the DSL output bit-exact against a CPU oracle (scale-relative: max|Δ| / max|ref|, the
// signed-affine-safe metric) and reports the DSL/hand wall-clock ratio (best-of-N, pipelines
// pre-compiled outside the timing loop so neither arm pays library-compile cost -- `dispatch_dsl`
// caches its pipeline per device (`dsl_pipeline`), so only the first call pays codegen). Timing is wall-clock, so it is only
// meaningful on a quiet GPU; correctness always runs, the ratio is a sign not a spec. A DSL arm earns
// the production path only where it MEASURES >= hand here.
//
// This module holds the NORM arm (the DSL twin ml commits as `rms_norm_blk.metal`). The compute-heavy
// arms are measured at the cubecl layer by the sibling hanzo-kernel Metal binaries, whose device-
// timestamp numbers (not wall clock) are the honest source there:
//   - f16 8x8 simdgroup_matrix flash + the raw `cmma8` probe  -> `flash-metal-check` (probe8|cmma|bench)
//   - quant matvec (q8 / Q4_K / dp4a-blk / MoE), bit-exact + GB/s -> `matvec-check` (metal feature)
// int8 tensor cores are impossible on Apple silicon: `simdgroup_matrix` is float-only and 8x8x8 only,
// so the int8 `cmma::execute::<i8,i8,i32,i32>` 16x16x16 MMQ GEMM has no Metal lowering -- the Metal MMA
// arm is necessarily the f16 one above. The prefill GEMM's Metal arm is thus the NAMED NEXT PERF ARM: an
// f16-dequant weight tile fed to a 2x2 grid of 8x8 `simdgroup_matrix` accumulators, cloned from the
// proven flash Metal arm (hanzo-kernel `flash.rs`, gated by `flash-metal-check cmma`). This module holds
// the norm + router-gate GEMV arms (through ml's own encoder, the real ship path); the quant matvec arm
// stays hand pending a Q4_K dual-pack harness -- the DSL matvec reads decomposed {qs,scales,d,dmin}
// arrays while the hand `call_quantized_matmul_mv_t` reads packed GGUF superblocks, so a shared-buffer
// A/B needs both packings of one weight set gated against one oracle.
#[cfg(test)]
mod metal_dsl_board {
    use super::*;
    use crate::Device;

    // Scale-relative divergence: max|Δ| / max|ref|. Per-element relative error explodes on near-zero
    // cancellation (false failures on affine/signed outputs); the scale-relative form is the correct gate.
    fn scale_rel(want: &[f32], got: &[f32]) -> f32 {
        let maxref = want.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        got.iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / maxref
    }

    // Best-of-`iters` wall-clock ms for one dispatch: `encode` records the op, then the device is
    // committed + waited. Warmup absorbs first-call pipeline compile + allocation so the timed body is
    // steady-state kernel + submit only -- the identical overhead each arm pays, so the ratio is honest.
    fn best_ms(md: &MetalDevice, iters: usize, warmup: usize, mut encode: impl FnMut()) -> f64 {
        for _ in 0..warmup {
            encode();
            md.wait_until_completed().unwrap();
        }
        let mut best = f64::INFINITY;
        for _ in 0..iters {
            let t = std::time::Instant::now();
            encode();
            md.wait_until_completed().unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        best
    }

    fn rms_ref(x: &[f32], w: &[f32], rows: usize, n: usize, eps: f32) -> Vec<f32> {
        let mut o = vec![0f32; rows * n];
        for r in 0..rows {
            let b = r * n;
            let ss: f32 = (0..n).map(|i| x[b + i] * x[b + i]).sum();
            let d = (ss / n as f32 + eps).sqrt();
            for i in 0..n {
                o[b + i] = x[b + i] / d * w[i];
            }
        }
        o
    }

    // NORM arm: DSL `rms_norm_blk_f_f32` (threadgroup-per-row, shared-mem tree reduction, fixed 128
    // threads -- its committed MSL statically sizes the reduction scratch at 128 floats) vs the hand
    // `rmsnorm_f32` (reduce.metal, up to 1024 threads/row). Both f32, same rows x n.
    #[test]
    fn board_rms_norm() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let msl = format!(
            "#include <metal_stdlib>\n{}",
            include_str!("../metal/dsl/rms_norm_blk.metal")
        );
        let pl = md.compile_msl("rms_norm_blk_f_f32", &msl).unwrap();
        let eps = 1e-5f32;
        eprintln!("[board rms_norm] shape        hand_ms    dsl_ms   dsl/hand   dsl_rel  hand_rel");
        for &(rows, n) in &[(1usize, 4096usize), (512, 4096), (1, 5120), (512, 5120)] {
            let x: Vec<f32> = (0..rows * n)
                .map(|i| ((i % 251) as f32 - 125.0) * 0.01)
                .collect();
            let w: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32 * 0.05).collect();
            let want = rms_ref(&x, &w, rows, n, eps);

            let xb = md.new_buffer_with_data(&x).unwrap();
            let wb = md.new_buffer_with_data(&w).unwrap();
            let ob_dsl = md.new_buffer_with_data(&vec![0f32; rows * n]).unwrap();
            let ob_hand = md.new_buffer_with_data(&vec![0f32; rows * n]).unwrap();
            let eb = md.new_buffer_with_data(&[eps][..]).unwrap();
            let ndb = md.new_buffer_with_data(&[n as u32][..]).unwrap();
            let ib = md.new_buffer_with_data(&[0u32; 10][..]).unwrap();

            let grid = objc2_metal::MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            };
            let tg = objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let enc_dsl = || {
                let enc = md.command_encoder().unwrap();
                let e = enc.as_ref();
                e.set_compute_pipeline_state(&pl);
                e.set_input_buffer(0, Some(&*xb), 0);
                e.set_input_buffer(1, Some(&*wb), 0);
                e.set_output_buffer(2, Some(&*ob_dsl), 0);
                e.set_input_buffer(3, Some(&*eb), 0);
                e.set_input_buffer(4, Some(&*ndb), 0);
                e.set_input_buffer(5, Some(&*ib), 0);
                e.dispatch_thread_groups(grid, tg);
            };
            let enc_hand = || {
                let enc = md.command_encoder().unwrap();
                hanzo_metal_kernels::call_rms_norm(
                    &md.device,
                    &enc,
                    &md.kernels,
                    "rmsnorm_f32",
                    rows * n,
                    n,
                    eps,
                    &xb,
                    0,
                    &wb,
                    0,
                    &ob_hand,
                )
                .unwrap();
            };

            enc_dsl();
            md.wait_until_completed().unwrap();
            let dsl_rel = scale_rel(&want, &read_to_vec(&ob_dsl, rows * n));
            enc_hand();
            md.wait_until_completed().unwrap();
            let hand_rel = scale_rel(&want, &read_to_vec(&ob_hand, rows * n));

            let hand_ms = best_ms(md, 60, 5, enc_hand);
            let dsl_ms = best_ms(md, 60, 5, enc_dsl);
            eprintln!(
                "[board rms_norm] {rows:>4}x{n:<5}  {hand_ms:8.4}  {dsl_ms:8.4}   {:.3}x   {dsl_rel:.1e}  {hand_rel:.1e}",
                dsl_ms / hand_ms
            );
            assert!(
                dsl_rel < 2e-3,
                "DSL rms_norm not bit-exact at {rows}x{n}: {dsl_rel}"
            );
        }
    }

    // ROUTER-GATE arm: DSL `gemv_f_f32` (one threadgroup per output row, 32-wide strided reduction --
    // its committed MSL statically sizes the reduction scratch at 32 floats) vs the shipped hand path
    // `call_mlx_gemm` (the MLX GEMM `matmul` routes EVERY dense f32 mat-vec through, m=1 included), at
    // the fp32 router-gate shape (n=128 experts, k=2048 hidden) and a large shape where kernel time
    // clears the ~0.15 ms submit floor. W is [n,k] row-major for the DSL; the hand GEMM reads the SAME
    // logical weights transposed to [k,n] (out[m,n]=lhs[m,k]@rhs[k,n], the convention the `mlx_gemm`
    // test pins), so both race identical math against one oracle -- the transpose is explicit, not
    // stride-inferred, so a wrong layout cannot masquerade as a fast kernel.
    #[test]
    fn board_gemv() {
        let dev = Device::new_metal(0).unwrap();
        let md = match &dev {
            Device::Metal(m) => m,
            _ => panic!("not a metal device"),
        };
        let msl = format!(
            "#include <metal_stdlib>\n{}",
            include_str!("../metal/dsl/gemv.metal")
        );
        let pl = md.compile_msl("gemv_f_f32", &msl).unwrap();
        eprintln!("[board gemv]  shape        hand_ms    dsl_ms   dsl/hand   dsl_rel  hand_rel");
        for &(n, k) in &[(128usize, 2048usize), (4096, 4096)] {
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i % 251) as f32 - 125.0) * 0.01)
                .collect();
            let x: Vec<f32> = (0..k).map(|i| ((i % 127) as f32 - 63.0) * 0.02).collect();
            // W^T [k,n] row-major for the hand GEMM's rhs (stride [n*k, n, 1]).
            let mut wt = vec![0f32; n * k];
            for r in 0..n {
                for c in 0..k {
                    wt[c * n + r] = w[r * k + c];
                }
            }
            let want: Vec<f32> = (0..n)
                .map(|r| (0..k).map(|i| w[r * k + i] * x[i]).sum())
                .collect();

            let wb = md.new_buffer_with_data(&w).unwrap();
            let wtb = md.new_buffer_with_data(&wt).unwrap();
            let xb = md.new_buffer_with_data(&x).unwrap();
            let ob_dsl = md.new_buffer_with_data(&vec![0f32; n]).unwrap();
            let ob_hand = md.new_buffer_with_data(&vec![0f32; n]).unwrap();
            let mb = md.new_buffer_with_data(&[k as u32][..]).unwrap();
            let ib = md.new_buffer_with_data(&[0u32; 8][..]).unwrap();

            let grid = objc2_metal::MTLSize {
                width: n,
                height: 1,
                depth: 1,
            };
            let tg = objc2_metal::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            let enc_dsl = || {
                let enc = md.command_encoder().unwrap();
                let e = enc.as_ref();
                e.set_compute_pipeline_state(&pl);
                e.set_input_buffer(0, Some(&*wb), 0);
                e.set_input_buffer(1, Some(&*xb), 0);
                e.set_output_buffer(2, Some(&*ob_dsl), 0);
                e.set_input_buffer(3, Some(&*mb), 0);
                e.set_input_buffer(4, Some(&*ib), 0);
                e.dispatch_thread_groups(grid, tg);
            };
            let enc_hand = || {
                let enc = md.command_encoder().unwrap();
                hanzo_metal_kernels::call_mlx_gemm(
                    &md.device,
                    &enc,
                    &md.kernels,
                    hanzo_metal_kernels::GemmDType::F32,
                    (1, 1, n, k),
                    &[k, k, 1],
                    0,
                    &xb,
                    &[n * k, n, 1],
                    0,
                    &wtb,
                    &ob_hand,
                )
                .unwrap();
            };

            enc_dsl();
            md.wait_until_completed().unwrap();
            let dsl_rel = scale_rel(&want, &read_to_vec(&ob_dsl, n));
            enc_hand();
            md.wait_until_completed().unwrap();
            let hand_rel = scale_rel(&want, &read_to_vec(&ob_hand, n));

            let hand_ms = best_ms(md, 60, 5, enc_hand);
            let dsl_ms = best_ms(md, 60, 5, enc_dsl);
            eprintln!(
                "[board gemv]  {n:>4}x{k:<5}  {hand_ms:8.4}  {dsl_ms:8.4}   {:.3}x   {dsl_rel:.1e}  {hand_rel:.1e}",
                dsl_ms / hand_ms
            );
            assert!(
                dsl_rel < 1e-3,
                "DSL gemv not accurate at {n}x{k}: {dsl_rel}"
            );
        }
    }
}
