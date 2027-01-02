//! Tensor ops.
//!

use hanzo_ml::{CpuStorage, DType, Layout, Module, Result, Shape, Tensor, D};
use rayon::prelude::*;

/// Applies the softmax function to the input tensor, rescaling the element so that elements on
/// a slice of fixed index on dimension `dim` are between 0 and 1 and sum to 1.
///
/// ```rust
/// use hanzo_ml::{Tensor, Device, test_utils::to_vec2_round};
/// let a = Tensor::new(&[[0f32, 1., 0., 1.], [-2., 2., 3., -3.]], &Device::Cpu)?;
/// let a = hanzo_nn::ops::softmax(&a, 1)?;
/// assert_eq!(
///     to_vec2_round(&a, 4)?,
///     &[
///         [0.1345, 0.3655, 0.1345, 0.3655],
///         [0.0049, 0.2671, 0.7262, 0.0018]
///     ]);
/// # Ok::<(), hanzo_ml::Error>(())
/// ```
pub fn softmax<D: hanzo_ml::shape::Dim>(xs: &Tensor, dim: D) -> Result<Tensor> {
    let dim = dim.to_index(xs.shape(), "softmax")?;
    let max = xs.max_keepdim(dim)?;
    let diff = xs.broadcast_sub(&max)?;
    let num = diff.exp()?;
    let den = num.sum_keepdim(dim)?;
    num.broadcast_div(&den)
}

pub fn log_softmax<D: hanzo_ml::shape::Dim>(xs: &Tensor, d: D) -> Result<Tensor> {
    let d = d.to_index(xs.shape(), "log-softmax")?;
    let max = xs.max_keepdim(d)?;
    let diff = xs.broadcast_sub(&max)?;
    let sum_exp = diff.exp()?.sum_keepdim(d)?;
    let log_sm = diff.broadcast_sub(&sum_exp.log()?)?;
    Ok(log_sm)
}

pub fn silu(xs: &Tensor) -> Result<Tensor> {
    xs.silu()
}

pub fn swiglu(xs: &Tensor) -> Result<Tensor> {
    let xs = xs.chunk(2, D::Minus1)?;
    &xs[0].silu()? * &xs[1]
}

struct Sigmoid;

impl hanzo_ml::CustomOp1 for Sigmoid {
    fn name(&self) -> &'static str {
        "sigmoid"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;

        fn fwd<T: num_traits::Float>(v: T) -> T {
            (v.neg().exp() + T::one()).recip()
        }

        // FIXME: using `hanzo_ml::map_dtype` causes compilation errors.
        let storage = match storage {
            CpuStorage::BF16(slice) => {
                CpuStorage::BF16(hanzo_ml::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F16(slice) => {
                CpuStorage::F16(hanzo_ml::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F32(slice) => {
                CpuStorage::F32(hanzo_ml::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F64(slice) => {
                CpuStorage::F64(hanzo_ml::cpu_backend::unary_map(slice, layout, fwd))
            }
            _ => Err(hanzo_ml::Error::UnsupportedDTypeForOp(
                storage.dtype(),
                self.name(),
            ))?,
        };
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &hanzo_ml::CudaStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        use hanzo_ml::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, PushKernelArg, ValidAsZeroBits,
        };
        use hanzo_ml::cuda_backend::SlicePtrOrNull;
        use hanzo_ml::cuda_backend::{
            kernel_name, kernels, launch_cfg_for_num_elems, Map1, WrapErr,
        };
        use hanzo_ml::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType + ValidAsZeroBits>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let shape = layout.shape();
                let dims = shape.dims();
                let el_count = shape.elem_count();
                let cfg = launch_cfg_for_num_elems(el_count);
                let ds = SlicePtrOrNull::params_from_layout(dev, layout)?;
                let src = &src.slice(layout.start_offset()..);
                let func = dev.get_or_load_func(&kernel_name::<T>("usigmoid"), &kernels::UNARY)?;
                // SAFETY: Set later by running the kernel.
                let out = unsafe { dev.alloc::<T>(el_count)? };

                let mut builder = func.builder();
                hanzo_ml::builder_arg!(builder, el_count, dims.len());
                ds.builder_arg(&mut builder);
                builder.arg(src);
                builder.arg(&out);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(out)
            }
        }

        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = hanzo_ml::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        storage: &hanzo_ml::VulkanStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        Ok((storage.sigmoid(layout)?, layout.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        storage: &hanzo_ml::WgpuStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::WgpuStorage, Shape)> {
        Ok((storage.sigmoid(layout)?, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &hanzo_ml::MetalStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        use hanzo_ml::MetalError;
        let device = storage.device();
        let dtype = storage.dtype();
        let shape = layout.shape();
        let el_count = shape.elem_count();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(el_count, dtype)
            .with_label("sigmoid")
            .build()?;
        let encoder = device.command_encoder()?;
        encoder.set_label("sigmoid");
        let src = hanzo_metal_kernels::BufferOffset {
            buffer: storage.buffer(),
            offset_in_bytes: layout.start_offset() * storage.dtype().size_in_bytes(),
        };

        if layout.is_contiguous() {
            use hanzo_metal_kernels::unary::contiguous;
            let kernel_name = match dtype {
                DType::F16 => contiguous::sigmoid::HALF,
                DType::F32 => contiguous::sigmoid::FLOAT,
                DType::BF16 => contiguous::sigmoid::BFLOAT,
                dtype => {
                    hanzo_ml::bail!("Metal contiguous unary sigmoid {dtype:?} not implemented")
                }
            };
            hanzo_metal_kernels::call_unary_contiguous(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                dtype.size_in_bytes(),
                el_count,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;
        } else {
            use hanzo_metal_kernels::unary::strided;
            let kernel_name = match dtype {
                DType::F16 => strided::sigmoid::HALF,
                DType::F32 => strided::sigmoid::FLOAT,
                DType::BF16 => strided::sigmoid::BFLOAT,
                dtype => {
                    hanzo_ml::bail!("Metal strided unary sigmoid {dtype:?} not implemented")
                }
            };
            let dst = hanzo_metal_kernels::BufferOffset::zero_offset(&buffer);
            hanzo_metal_kernels::call_unary_strided(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                layout.dims(),
                src,
                layout.stride(),
                dst,
            )
            .map_err(MetalError::from)?;
        }

        let new_storage = hanzo_ml::MetalStorage::new(buffer, device.clone(), el_count, dtype);
        Ok((new_storage, layout.shape().clone()))
    }

    #[cfg(feature = "rocm")]
    fn rocm_fwd(
        &self,
        storage: &hanzo_ml::RocmStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::RocmStorage, Shape)> {
        Ok((storage.sigmoid(layout)?, layout.shape().clone()))
    }

    fn bwd(&self, _arg: &Tensor, res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        // d/dx sigmoid(x) = (1 - sigmoid(x)) * sigmoid(x)
        let d_dx_sigmoid = res.ones_like()?.sub(res)?.mul(res)?;
        Ok(Some(grad_res.mul(&d_dx_sigmoid)?))
    }
}

pub fn sigmoid(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1(Sigmoid)
}

pub fn hard_sigmoid(xs: &Tensor) -> Result<Tensor> {
    // TODO: Should we have a specialized op for this?
    ((xs + 3.0)? / 6.0)?.clamp(0f32, 1f32)
}

pub fn mish(xs: &Tensor) -> Result<Tensor> {
    xs * (1.0 + xs.exp()?)?.log()?.tanh()
}

pub fn leaky_relu(xs: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let zeros = xs.zeros_like()?;
    xs.maximum(&zeros)? + xs.minimum(&zeros)? * negative_slope
}

pub fn selu(xs: &Tensor, alpha: f32, gamma: f32) -> Result<Tensor> {
    let is_pos = xs.gt(0f32)?;
    let alpha_t = Tensor::full(alpha, xs.dims(), xs.device())?;
    let neg = xs.exp()?.mul(&alpha_t)?.sub(&alpha_t)?;
    let selu = is_pos.where_cond(xs, &neg)?;
    let gamma_t = Tensor::full(gamma, xs.dims(), xs.device())?;
    selu.broadcast_mul(&gamma_t)
}

pub fn dropout(xs: &Tensor, drop_p: f32) -> Result<Tensor> {
    // This implementation is inefficient as it stores the full mask for the backward pass.
    // Instead we could just store the seed and have a specialized kernel that would both
    // generate the random mask and apply it.
    // Another easier optimization would be to be able to generate boolean mask using just a bit of
    // entropy per element rather than generating a full float per element.
    if !(0. ..1.).contains(&drop_p) {
        hanzo_ml::bail!("dropout probability has to be in [0, 1), got {drop_p}")
    }
    let rand = Tensor::rand(0f32, 1f32, xs.shape(), xs.device())?;
    let scale = 1.0 / (1.0 - drop_p as f64);
    let drop_p = Tensor::new(drop_p, xs.device())?.broadcast_as(xs.shape())?;
    let mask = (rand.ge(&drop_p)?.to_dtype(xs.dtype())? * scale)?;
    xs * mask
}

#[derive(Clone, Debug)]
pub struct Dropout {
    drop_p: f32,
}

impl Dropout {
    pub fn new(drop_p: f32) -> Dropout {
        Self { drop_p }
    }

    pub fn forward(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        if train {
            dropout(xs, self.drop_p)
        } else {
            Ok(xs.clone())
        }
    }
}

impl hanzo_ml::ModuleT for Dropout {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        self.forward(xs, train)
    }
}

struct SoftmaxLastDim;

impl hanzo_ml::CustomOp1 for SoftmaxLastDim {
    fn name(&self) -> &'static str {
        "softmax-last-dim"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        fn softmax<T: hanzo_ml::WithDType + num_traits::Float>(
            src: &[T],
            layout: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => hanzo_ml::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut max = T::neg_infinity();
                    unsafe { T::vec_reduce_max(src.as_ptr(), &mut max, dim_m1) };
                    for (s, d) in src.iter().zip(dst.iter_mut()) {
                        *d = (*s - max).exp();
                    }
                    let mut sum_exp = T::zero();
                    unsafe { T::vec_reduce_sum(dst.as_ptr(), &mut sum_exp, dim_m1) };
                    for d in dst.iter_mut() {
                        *d /= sum_exp
                    }
                });
            let storage = hanzo_ml::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        match storage {
            CpuStorage::BF16(slice) => softmax::<half::bf16>(slice, layout),
            CpuStorage::F16(slice) => softmax::<half::f16>(slice, layout),
            CpuStorage::F32(slice) => softmax::<f32>(slice, layout),
            CpuStorage::F64(slice) => softmax::<f64>(slice, layout),
            _ => hanzo_ml::bail!("unsupported dtype for softmax {:?}", storage),
        }
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        storage: &hanzo_ml::VulkanStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        let out = storage.softmax_last_dim(layout)?;
        Ok((out, layout.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        storage: &hanzo_ml::WgpuStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::WgpuStorage, Shape)> {
        let out = storage.softmax_last_dim(layout)?;
        Ok((out, layout.shape().clone()))
    }

    #[cfg(feature = "rocm")]
    fn rocm_fwd(
        &self,
        storage: &hanzo_ml::RocmStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::RocmStorage, Shape)> {
        let out = storage.softmax_last_dim(layout)?;
        Ok((out, layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &hanzo_ml::CudaStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        use hanzo_ml::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use hanzo_ml::cuda_backend::{kernel_name, kernels, Map1, WrapErr};
        use hanzo_ml::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => hanzo_ml::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (1, 32, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("softmax"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                hanzo_ml::builder_arg!(builder, n_cols as i32);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use hanzo_ml::backend::BackendStorage;
        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = hanzo_ml::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &hanzo_ml::MetalStorage,
        layout: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        let device = storage.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("softmax");
        let kernels = device.kernels();
        let name = match storage.dtype() {
            DType::F32 => "softmax_f32",
            DType::F16 => "softmax_f16",
            DType::BF16 => "softmax_bf16",
            dtype => hanzo_ml::bail!("softmax-last-dim is not implemented for {dtype:?}"),
        };

        let n = layout.stride().len();
        if !(layout.is_contiguous() && layout.stride()[n - 1] == 1) {
            hanzo_ml::bail!("Non contiguous softmax-last-dim is not implemented");
        }

        let last_dim = layout.dims()[layout.shape().rank() - 1];
        let elem_count = layout.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, storage.dtype())
            .with_label("softmax")
            .build()?;
        hanzo_metal_kernels::call_last_softmax(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            storage.buffer(),
            layout.start_offset() * storage.dtype().size_in_bytes(),
            &output,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        let newstorage =
            hanzo_ml::MetalStorage::new(output, device.clone(), elem_count, storage.dtype());
        Ok((newstorage, layout.shape().clone()))
    }

    /// `dx = y ⊙ (dy − ⟨dy, y⟩)` along the last dim, accumulated in `F32`.
    fn bwd(&self, _arg: &Tensor, res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        #[cfg(any(feature = "metal", feature = "cuda"))]
        if fused_bwd::fits(&[res, grad_res]) {
            // SAFETY: the kernel writes every element of `dx`.
            let dx = unsafe { res.empty_like()? };
            dx.inplace_op([res, grad_res], &fused_bwd::Softmax)?;
            return Ok(Some(dx));
        }
        let dtype = res.dtype();
        let y = res.to_dtype(DType::F32)?;
        let g = grad_res.to_dtype(DType::F32)?;
        let dot = (&g * &y)?.sum_keepdim(D::Minus1)?;
        Ok(Some((y * g.broadcast_sub(&dot)?)?.to_dtype(dtype)?))
    }
}

/// `e^x` for `x ≤ 0`, as a polynomial the compiler vectorizes: `x = n ln 2 + r`, `|r| ≤ ln 2 / 2`,
/// `e^r` by Cephes' `expf` polynomial, scaled by `2^n` through the exponent bits. Within 2 ulp;
/// below −87 it is zero.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_5e-1)
        * r
        + 0.5;
    let y = p * r * r + r + 1.0;
    y * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// `gelu_erf(g) · u` with `erf` by Abramowitz and Stegun 7.1.26 (absolute error under 1.5e-7,
/// PyTorch's vectorized CPU `erf`): `erf(z) = 1 − t (a₁ + t (a₂ + …)) e^{−z²}`,
/// `t = 1 / (1 + p z)`, odd in `z`.
#[inline(always)]
fn geglu1(g: f32, u: f32) -> f32 {
    let z = (g * std::f32::consts::FRAC_1_SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_74) * t
        + 0.254_829_6)
        * t;
    let erf = (1.0 - poly * exp_neg(-z * z)).copysign(g);
    (erf + 1.) * 0.5 * g * u
}

struct GeGlu;

impl hanzo_ml::CustomOp2 for GeGlu {
    fn name(&self) -> &'static str {
        "geglu"
    }

    fn cpu_fwd(
        &self,
        gate: &CpuStorage,
        l1: &Layout,
        up: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (CpuStorage::F32(g), CpuStorage::F32(u)) = (gate, up) else {
            hanzo_ml::bail!("geglu: f32 only")
        };
        let (Some((g0, g1)), Some((u0, u1))) = (l1.contiguous_offsets(), l2.contiguous_offsets())
        else {
            hanzo_ml::bail!("geglu: contiguous inputs only")
        };
        let (g, u) = (&g[g0..g1], &u[u0..u1]);
        let mut dst = vec![0f32; g.len()];
        dst.par_chunks_mut(4096)
            .zip(g.par_chunks(4096).zip(u.par_chunks(4096)))
            .for_each(|(d, (g, u))| {
                for ((d, &g), &u) in d.iter_mut().zip(g).zip(u) {
                    *d = geglu1(g, u);
                }
            });
        Ok((CpuStorage::F32(dst), l1.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        gate: &hanzo_ml::CudaStorage,
        l1: &Layout,
        up: &hanzo_ml::CudaStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        use hanzo_ml::cuda_backend::cudarc::driver::PushKernelArg;
        use hanzo_ml::cuda_backend::{kernels, WrapErr};
        let dev = gate.device().clone();
        let n = l1.shape().elem_count();
        let func = dev.get_or_load_func(
            &format!("geglu_fwd_{}", glu::name(gate.dtype())),
            &kernels::GLU,
        )?;
        macro_rules! run {
            ($t:ty, $v:ident) => {{
                let g = gate.as_cuda_slice::<$t>()?.slice(l1.start_offset()..);
                let u = up.as_cuda_slice::<$t>()?.slice(l2.start_offset()..);
                // SAFETY: the kernel writes every element.
                let y = unsafe { dev.alloc::<$t>(n)? };
                let mut b = func.builder();
                hanzo_ml::builder_arg!(b, n);
                b.arg(&g);
                b.arg(&u);
                b.arg(&y);
                // SAFETY: ffi.
                unsafe { b.launch(glu::launch(n)) }.w()?;
                hanzo_ml::cuda_backend::CudaStorageSlice::$v(y)
            }};
        }
        let slice = match gate.dtype() {
            DType::F32 => run!(f32, F32),
            DType::F16 => run!(half::f16, F16),
            DType::BF16 => run!(half::bf16, BF16),
            dt => hanzo_ml::bail!("geglu: no kernel for {dt:?}"),
        };
        Ok((
            hanzo_ml::CudaStorage { slice, device: dev },
            l1.shape().clone(),
        ))
    }

    #[cfg(feature = "cuda")]
    fn bwd(
        &self,
        gate: &Tensor,
        up: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let dy = grad_res.contiguous()?;
        // SAFETY: the kernel writes every element of both.
        let dg = unsafe { gate.empty_like()? };
        let du = unsafe { gate.empty_like()? };
        dg.inplace_op([gate, up, &dy, &du], &glu::Bwd)?;
        Ok((Some(dg), Some(du)))
    }
}

/// GeGLU's product, `gelu_erf(gate) · up`.
pub fn geglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let alike = gate.dtype() == up.dtype()
        && gate.shape() == up.shape()
        && gate.is_contiguous()
        && up.is_contiguous();
    if alike
        && gate.device().is_cpu()
        && gate.dtype() == DType::F32
        && !gate.track_op()
        && !up.track_op()
    {
        return gate.apply_op2_no_bwd(up, &GeGlu);
    }
    if alike
        && gate.device().is_cuda()
        && matches!(gate.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return gate.apply_op2(up, GeGlu);
    }
    gate.gelu_erf()? * up
}

#[cfg(feature = "cuda")]
mod glu {
    use hanzo_ml::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use hanzo_ml::cuda_backend::{kernels, WrapErr};
    use hanzo_ml::{CudaStorage, DType, InplaceOpN, Layout, Result};

    pub fn name(dtype: DType) -> &'static str {
        match dtype {
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            _ => "f32",
        }
    }

    pub fn launch(n: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (n.div_ceil(256).clamp(1, 4096) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub struct Bwd;

    impl InplaceOpN<4> for Bwd {
        fn name(&self) -> &'static str {
            "geglu-bwd"
        }

        fn cuda_fwd(
            &self,
            dg: &mut CudaStorage,
            dgl: &Layout,
            [(g, gl), (u, ul), (dy, dyl), (du, dul)]: [(&CudaStorage, &Layout); 4],
        ) -> Result<()> {
            use hanzo_ml::backend::BackendStorage;
            let dev = dg.device().clone();
            let n = dgl.shape().elem_count();
            let func =
                dev.get_or_load_func(&format!("geglu_bwd_{}", name(dg.dtype())), &kernels::GLU)?;
            macro_rules! run {
                ($t:ty) => {{
                    let mut dg = dg
                        .as_cuda_slice_mut::<$t>()?
                        .slice_mut(dgl.start_offset()..);
                    let g = g.as_cuda_slice::<$t>()?.slice(gl.start_offset()..);
                    let u = u.as_cuda_slice::<$t>()?.slice(ul.start_offset()..);
                    let dy = dy.as_cuda_slice::<$t>()?.slice(dyl.start_offset()..);
                    let du = du.as_cuda_slice::<$t>()?.slice(dul.start_offset()..);
                    let mut b = func.builder();
                    hanzo_ml::builder_arg!(b, n);
                    b.arg(&g);
                    b.arg(&u);
                    b.arg(&dy);
                    b.arg(&mut dg);
                    b.arg(&du);
                    // SAFETY: ffi.
                    unsafe { b.launch(launch(n)) }.w()?;
                }};
            }
            match dg.dtype() {
                DType::F32 => run!(f32),
                DType::F16 => run!(half::f16),
                DType::BF16 => run!(half::bf16),
                dt => hanzo_ml::bail!("geglu-bwd: no kernel for {dt:?}"),
            }
            Ok(())
        }
    }
}

/// `x[index]` with `dx[m] = dy[inverse[m]]`, zero where `inverse[m]` is past `dy`.
pub fn select(x: &Tensor, index: &Tensor, inverse: &Tensor) -> Result<Tensor> {
    x.apply_op2(
        index,
        Select {
            inverse: inverse.clone(),
        },
    )
}

struct Select {
    inverse: Tensor,
}

impl Select {
    fn rows<S: hanzo_ml::backend::BackendStorage>(
        x: &S,
        xl: &Layout,
        index: &S,
        il: &Layout,
    ) -> Result<(S, Shape)> {
        let mut dims = xl.dims().to_vec();
        dims[0] = il.shape().elem_count();
        Ok((x.index_select(index, xl, il, 0)?, Shape::from_dims(&dims)))
    }
}

impl hanzo_ml::CustomOp2 for Select {
    fn name(&self) -> &'static str {
        "select"
    }

    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        xl: &Layout,
        index: &CpuStorage,
        il: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        Self::rows(x, xl, index, il)
    }

    fn cuda_fwd(
        &self,
        x: &hanzo_ml::CudaStorage,
        xl: &Layout,
        index: &hanzo_ml::CudaStorage,
        il: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        Self::rows(x, xl, index, il)
    }

    fn metal_fwd(
        &self,
        x: &hanzo_ml::MetalStorage,
        xl: &Layout,
        index: &hanzo_ml::MetalStorage,
        il: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        Self::rows(x, xl, index, il)
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        x: &hanzo_ml::VulkanStorage,
        xl: &Layout,
        index: &hanzo_ml::VulkanStorage,
        il: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        Self::rows(x, xl, index, il)
    }

    #[cfg(feature = "rocm")]
    fn rocm_fwd(
        &self,
        x: &hanzo_ml::RocmStorage,
        xl: &Layout,
        index: &hanzo_ml::RocmStorage,
        il: &Layout,
    ) -> Result<(hanzo_ml::RocmStorage, Shape)> {
        Self::rows(x, xl, index, il)
    }

    fn bwd(
        &self,
        x: &Tensor,
        _index: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let mut dims = grad.dims().to_vec();
        dims[0] = 1;
        let none = Tensor::zeros(dims, grad.dtype(), grad.device())?;
        let dx = Tensor::cat(&[grad, &none], 0)?
            .index_select(&self.inverse, 0)?
            .reshape(x.shape())?;
        Ok((Some(dx), None))
    }
}

pub fn softmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    // The fused rocm softmax kernel handles contiguous F16/F32/BF16; fall back to the unfused
    // composite for anything else so we never feed the kernel a shape/dtype it can't handle.
    if xs.device().is_rocm() {
        let supported =
            matches!(xs.dtype(), DType::F16 | DType::F32 | DType::BF16) && xs.is_contiguous();
        if !supported {
            return softmax(xs, D::Minus1);
        }
    }
    xs.apply_op1(SoftmaxLastDim)
}

#[derive(Debug, Clone)]
struct RmsNorm {
    eps: f32,
}

impl hanzo_ml::CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;

        let eps = self.eps;
        fn inner<
            T: hanzo_ml::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => hanzo_ml::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => hanzo_ml::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let n_rows = el_count / dim_m1;
            let mut dst = vec![T::zero(); el_count];

            fn rms_row<
                T: hanzo_ml::WithDType
                    + num_traits::Float
                    + num_traits::AsPrimitive<f32>
                    + num_traits::FromPrimitive,
            >(
                src: &[T],
                alpha: &[T],
                n: usize,
                eps: f32,
                dst: &mut [T],
            ) {
                let sum2 = src
                    .iter()
                    .map(|&v| {
                        let v = v.as_();
                        v * v
                    })
                    .sum::<f32>();
                let inv_m = 1.0 / (sum2 / n as f32 + eps).sqrt();
                let inv_m = T::from_f32(inv_m).unwrap_or_else(T::nan);
                for ((d, s), alpha) in dst.iter_mut().zip(src.iter()).zip(alpha) {
                    *d = *s * inv_m * *alpha
                }
            }

            if n_rows <= 32 {
                let n = dim_m1;
                for row in 0..n_rows {
                    let src = &src[row * n..(row + 1) * n];
                    let dst = &mut dst[row * n..(row + 1) * n];
                    rms_row(src, alpha, n, eps, dst);
                }
            } else {
                src.par_chunks(dim_m1)
                    .zip(dst.par_chunks_mut(dim_m1))
                    .for_each(|(src, dst)| {
                        let n = src.len();
                        rms_row(src, alpha, n, eps, dst);
                    });
            }
            let storage = hanzo_ml::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2) {
            (C::BF16(s1), C::BF16(s2)) => inner::<half::bf16>(s1, l1, s2, l2, eps),
            (C::F16(s1), C::F16(s2)) => inner::<half::f16>(s1, l1, s2, l2, eps),
            (C::F32(s1), C::F32(s2)) => inner::<f32>(s1, l1, s2, l2, eps),
            _ => hanzo_ml::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        s1: &hanzo_ml::VulkanStorage,
        l1: &Layout,
        s2: &hanzo_ml::VulkanStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        let out = s1.rms_norm(l1, s2, l2, self.eps)?;
        Ok((out, l1.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        s1: &hanzo_ml::WgpuStorage,
        l1: &Layout,
        s2: &hanzo_ml::WgpuStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::WgpuStorage, Shape)> {
        let out = s1.rms_norm(l1, s2, l2, self.eps)?;
        Ok((out, l1.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &hanzo_ml::CudaStorage,
        l1: &Layout,
        s2: &hanzo_ml::CudaStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        use hanzo_ml::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use hanzo_ml::cuda_backend::{kernel_name, kernels, Map2, WrapErr};
        use hanzo_ml::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map2 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => hanzo_ml::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => hanzo_ml::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("rmsnorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                hanzo_ml::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use hanzo_ml::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, dev)?;
        let dst = hanzo_ml::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "rocm")]
    fn rocm_fwd(
        &self,
        s1: &hanzo_ml::RocmStorage,
        l1: &Layout,
        s2: &hanzo_ml::RocmStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::RocmStorage, Shape)> {
        let out = s1.rms_norm(l1, s2, l2, self.eps)?;
        Ok((out, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &hanzo_ml::MetalStorage,
        l1: &Layout,
        s2: &hanzo_ml::MetalStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rmsnorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype()) {
            (DType::F32, DType::F32) => "rmsnorm_f32",
            (DType::F16, DType::F16) => "rmsnorm_f16",
            (DType::BF16, DType::BF16) => "rmsnorm_bf16",
            (dt1, dt2) => hanzo_ml::bail!("rmsnorm is not implemented for {dt1:?} {dt2:?}"),
        };

        if !(l1.is_contiguous() && l2.is_contiguous()) {
            hanzo_ml::bail!("Non contiguous rmsnorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("rmsnorm")
            .build()?;
        hanzo_metal_kernels::call_rms_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            &output,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        let newstorage =
            hanzo_ml::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }

    /// With `r = (mean(x²) + eps)^-½` and `u = dy ⊙ α`:
    /// `dx = r (u − x r² mean(u ⊙ x))`, `dα = Σ_rows dy ⊙ x r`. Accumulated in `F32`.
    fn bwd(
        &self,
        arg: &Tensor,
        alpha: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let d = arg.dim(D::Minus1)?;
        let x = arg.to_dtype(DType::F32)?.reshape(((), d))?;
        let g = grad_res.to_dtype(DType::F32)?.reshape(((), d))?;
        let a = alpha.to_dtype(DType::F32)?;
        let r = (x.sqr()?.mean_keepdim(1)? + self.eps as f64)?
            .sqrt()?
            .recip()?;
        let xr = x.broadcast_mul(&r)?;
        let u = g.broadcast_mul(&a)?;
        let proj = (&u * &xr)?.mean_keepdim(1)?;
        let dx = (u - xr.broadcast_mul(&proj)?)?.broadcast_mul(&r)?;
        let da = (g * xr)?.sum(0)?;
        Ok((
            Some(dx.reshape(arg.shape())?.to_dtype(arg.dtype())?),
            Some(da.to_dtype(alpha.dtype())?),
        ))
    }
}

pub fn rms_norm_slow(x: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed.to_dtype(x_dtype)?.broadcast_mul(alpha)
}

pub fn rms_norm(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    if hidden_size_xs != hidden_size_alpha {
        hanzo_ml::bail!(
            "shape mismatch in rms-norm {:?} {:?}",
            xs.shape(),
            alpha.shape()
        )
    }
    // the kernel takes alpha on the device and in the dtype of xs
    let alpha = if alpha.device().same_device(xs.device()) {
        alpha.clone()
    } else {
        alpha.to_device(xs.device())?
    };
    let alpha = if alpha.dtype() == xs.dtype() {
        alpha
    } else {
        alpha.to_dtype(xs.dtype())?
    };
    // The fused rocm kernel only handles contiguous F16/F32; fall back to the unfused
    // composite (rms_norm_slow) for anything else so we never feed the kernel a shape/dtype
    // it can't handle.
    if xs.device().is_rocm() {
        let supported = matches!(xs.dtype(), DType::F16 | DType::F32)
            && xs.is_contiguous()
            && alpha.is_contiguous();
        if !supported {
            return rms_norm_slow(xs, &alpha, eps);
        }
    }
    xs.apply_op2(&alpha, RmsNorm { eps })
}

// Fused SwiGLU: silu(a) * b, elementwise (both same shape). One op instead of silu + mul.
struct SiluMul;

impl hanzo_ml::CustomOp2 for SiluMul {
    fn name(&self) -> &'static str {
        "silu-mul"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        #[inline(always)]
        fn silu_mul1(g: f32, u: f32) -> f32 {
            let e = exp_neg(-g.abs());
            let num = if g >= 0.0 { 1.0 } else { e };
            g * (num / (1.0 + e)) * u
        }

        fn inner<
            T: hanzo_ml::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive
                + Send
                + Sync,
        >(
            a: &[T],
            la: &Layout,
            b: &[T],
            lb: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let a = match la.contiguous_offsets() {
                Some((o1, o2)) => &a[o1..o2],
                None => hanzo_ml::bail!("silu-mul: a must be contiguous"),
            };
            let b = match lb.contiguous_offsets() {
                Some((o1, o2)) => &b[o1..o2],
                None => hanzo_ml::bail!("silu-mul: b must be contiguous"),
            };
            let mut dst = vec![T::zero(); a.len()];
            dst.par_chunks_mut(4096)
                .zip(a.par_chunks(4096).zip(b.par_chunks(4096)))
                .for_each(|(d, (a, b))| {
                    for ((d, &x), &y) in d.iter_mut().zip(a).zip(b) {
                        *d = T::from_f32(silu_mul1(x.as_(), y.as_())).unwrap_or_else(T::nan);
                    }
                });
            Ok((
                hanzo_ml::WithDType::to_cpu_storage_owned(dst),
                Shape::from_dims(la.shape().dims()),
            ))
        }
        use hanzo_ml::backend::BackendStorage;
        use CpuStorage as C;
        match (s1, s2) {
            (C::F32(a), C::F32(b)) => {
                let (Some((a0, a1)), Some((b0, b1))) =
                    (l1.contiguous_offsets(), l2.contiguous_offsets())
                else {
                    hanzo_ml::bail!("silu-mul: inputs must be contiguous")
                };
                let (a, b) = (&a[a0..a1], &b[b0..b1]);
                let mut dst = vec![0f32; a.len()];
                dst.par_chunks_mut(4096)
                    .zip(a.par_chunks(4096).zip(b.par_chunks(4096)))
                    .for_each(|(d, (a, b))| {
                        for ((d, &g), &u) in d.iter_mut().zip(a).zip(b) {
                            *d = silu_mul1(g, u);
                        }
                    });
                Ok((CpuStorage::F32(dst), l1.shape().clone()))
            }
            (C::BF16(a), C::BF16(b)) => inner::<half::bf16>(a, l1, b, l2),
            (C::F16(a), C::F16(b)) => inner::<half::f16>(a, l1, b, l2),
            _ => hanzo_ml::bail!("silu-mul: unsupported dtype {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        s1: &hanzo_ml::VulkanStorage,
        l1: &Layout,
        s2: &hanzo_ml::VulkanStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        let out = s1.silu_mul(l1, s2, l2)?;
        Ok((out, l1.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        s1: &hanzo_ml::WgpuStorage,
        l1: &Layout,
        s2: &hanzo_ml::WgpuStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::WgpuStorage, Shape)> {
        let out = s1.silu_mul(l1, s2, l2)?;
        Ok((out, l1.shape().clone()))
    }

    #[cfg(feature = "rocm")]
    fn rocm_fwd(
        &self,
        s1: &hanzo_ml::RocmStorage,
        l1: &Layout,
        s2: &hanzo_ml::RocmStorage,
        l2: &Layout,
    ) -> Result<(hanzo_ml::RocmStorage, Shape)> {
        let out = s1.silu_mul(l1, s2, l2)?;
        Ok((out, l1.shape().clone()))
    }

    /// `d gate = dy ⊙ up ⊙ σ(gate)(1 + gate(1 − σ(gate)))`, `d up = dy ⊙ silu(gate)`, in `F32`.
    fn bwd(
        &self,
        gate: &Tensor,
        up: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let a = gate.to_dtype(DType::F32)?;
        let g = grad_res.to_dtype(DType::F32)?;
        let s = sigmoid(&a)?;
        let ds = (&s * ((&a * (1.0 - &s)?)? + 1.0)?)?;
        let dgate = (&g * up.to_dtype(DType::F32)?)?.mul(&ds)?;
        let dup = (g * (a * s)?)?;
        Ok((
            Some(dgate.to_dtype(gate.dtype())?),
            Some(dup.to_dtype(up.dtype())?),
        ))
    }
}

/// Fused SwiGLU: `silu(gate) * up`. Falls back to the unfused tensor ops where there's no kernel.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if gate.device().is_cuda() || gate.device().is_metal() {
        // No fused kernel on these yet; compose (silu then mul).
        return silu(gate)?.mul(up);
    }
    // The fused rocm kernel only handles contiguous F16/F32/BF16 of identical shape; fall back to
    // the unfused composite otherwise so we never feed it a shape/dtype it can't handle.
    if gate.device().is_rocm() {
        let supported = matches!(gate.dtype(), DType::F16 | DType::F32 | DType::BF16)
            && gate.dtype() == up.dtype()
            && gate.is_contiguous()
            && up.is_contiguous()
            && gate.shape() == up.shape();
        if !supported {
            return silu(gate)?.mul(up);
        }
    }
    gate.apply_op2(up, SiluMul)
}

#[derive(Debug, Clone)]
struct LayerNorm {
    eps: f32,
}

impl hanzo_ml::CustomOp3 for LayerNorm {
    fn name(&self) -> &'static str {
        "layer-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;

        let eps = self.eps;
        fn inner<
            T: hanzo_ml::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            beta: &[T],
            beta_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => hanzo_ml::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => hanzo_ml::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let beta = match beta_layout.contiguous_offsets() {
                None => hanzo_ml::bail!("beta has to be contiguous"),
                Some((o1, o2)) => &beta[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut sum = 0f32;
                    let mut sum2 = 0f32;
                    for v in src {
                        let v = v.as_();
                        sum += v;
                        sum2 += v * v;
                    }
                    let mean = sum / dim_m1 as f32;
                    let var = sum2 / dim_m1 as f32 - mean * mean;
                    let inv_std = (var + eps).sqrt().recip();
                    for ((d, s), (alpha, beta)) in
                        dst.iter_mut().zip(src.iter()).zip(alpha.iter().zip(beta))
                    {
                        let alpha = alpha.as_();
                        let beta = beta.as_();
                        let d_ = (s.as_() - mean) * inv_std * alpha + beta;
                        *d = T::from_f32(d_).unwrap_or_else(T::nan);
                    }
                });
            let storage = hanzo_ml::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2, s3) {
            (C::BF16(s1), C::BF16(s2), C::BF16(s3)) => {
                inner::<half::bf16>(s1, l1, s2, l2, s3, l3, eps)
            }
            (C::F16(s1), C::F16(s2), C::F16(s3)) => inner::<half::f16>(s1, l1, s2, l2, s3, l3, eps),
            (C::F32(s1), C::F32(s2), C::F32(s3)) => inner::<f32>(s1, l1, s2, l2, s3, l3, eps),
            _ => hanzo_ml::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &hanzo_ml::CudaStorage,
        l1: &Layout,
        s2: &hanzo_ml::CudaStorage,
        l2: &Layout,
        s3: &hanzo_ml::CudaStorage,
        l3: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        use hanzo_ml::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use hanzo_ml::cuda_backend::{kernel_name, kernels, Map3, WrapErr};
        use hanzo_ml::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map3 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                beta: &CudaSlice<T>,
                beta_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => hanzo_ml::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => hanzo_ml::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let beta = match beta_layout.contiguous_offsets() {
                    None => hanzo_ml::bail!("beta has to be contiguous"),
                    Some((o1, o2)) => beta.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func =
                    dev.get_or_load_func(&kernel_name::<T>("layernorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                builder.arg(&beta);
                hanzo_ml::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use hanzo_ml::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, &s3.slice, l3, dev)?;
        let dst = hanzo_ml::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &hanzo_ml::MetalStorage,
        l1: &Layout,
        s2: &hanzo_ml::MetalStorage,
        l2: &Layout,
        s3: &hanzo_ml::MetalStorage,
        l3: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("layernorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype(), s3.dtype()) {
            (DType::F32, DType::F32, DType::F32) => "layernorm_f32",
            (DType::F16, DType::F16, DType::F16) => "layernorm_f16",
            (DType::BF16, DType::BF16, DType::BF16) => "layernorm_bf16",
            (dt1, dt2, dt3) => {
                hanzo_ml::bail!("layernorm is not implemented for {dt1:?} {dt2:?} {dt3:?}")
            }
        };

        if !(l1.is_contiguous() && l2.is_contiguous() && l3.is_contiguous()) {
            hanzo_ml::bail!("Non contiguous layernorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("layernorm")
            .build()?;
        hanzo_metal_kernels::call_layer_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            s3.buffer(),
            l3.start_offset() * s3.dtype().size_in_bytes(),
            &output,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        let newstorage =
            hanzo_ml::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        s1: &hanzo_ml::WgpuStorage,
        l1: &Layout,
        s2: &hanzo_ml::WgpuStorage,
        l2: &Layout,
        s3: &hanzo_ml::WgpuStorage,
        l3: &Layout,
    ) -> Result<(hanzo_ml::WgpuStorage, Shape)> {
        let out = s1.layer_norm(l1, s2, l2, s3, l3, self.eps)?;
        Ok((out, l1.shape().clone()))
    }

    /// With `x̂ = (x − μ) r`, `r = (var + eps)^-½` and `u = dy ⊙ α`:
    /// `dx = r (u − mean(u) − x̂ mean(u ⊙ x̂))`, `dα = Σ_rows dy ⊙ x̂`, `dβ = Σ_rows dy`.
    /// Accumulated in `F32`.
    fn bwd(
        &self,
        arg: &Tensor,
        alpha: &Tensor,
        beta: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let d = arg.dim(D::Minus1)?;
        #[cfg(any(feature = "metal", feature = "cuda"))]
        if fused_bwd::fits(&[arg, grad_res, alpha]) {
            let n = arg.elem_count() / d;
            let dev = arg.device();
            // SAFETY: the kernels write every element of `dx` and of `stats`.
            let dx = unsafe { arg.empty_like()? };
            let stats = unsafe { Tensor::empty((n, 2), DType::F32, dev)? };
            let dparams = Tensor::zeros((2, d), DType::F32, dev)?;
            dx.inplace_op(
                [arg, grad_res, alpha, &stats, &dparams],
                &fused_bwd::LayerNorm { eps: self.eps },
            )?;
            return Ok((
                Some(dx),
                Some(dparams.get(0)?.to_dtype(alpha.dtype())?),
                Some(dparams.get(1)?.to_dtype(beta.dtype())?),
            ));
        }
        let x = arg.to_dtype(DType::F32)?.reshape(((), d))?;
        let g = grad_res.to_dtype(DType::F32)?.reshape(((), d))?;
        let a = alpha.to_dtype(DType::F32)?;
        let xc = x.broadcast_sub(&x.mean_keepdim(1)?)?;
        let r = (xc.sqr()?.mean_keepdim(1)? + self.eps as f64)?
            .sqrt()?
            .recip()?;
        let xhat = xc.broadcast_mul(&r)?;
        let u = g.broadcast_mul(&a)?;
        let proj = (&u * &xhat)?.mean_keepdim(1)?;
        let dx = u
            .broadcast_sub(&u.mean_keepdim(1)?)?
            .sub(&xhat.broadcast_mul(&proj)?)?
            .broadcast_mul(&r)?;
        let da = (&g * xhat)?.sum(0)?;
        let db = g.sum(0)?;
        Ok((
            Some(dx.reshape(arg.shape())?.to_dtype(arg.dtype())?),
            Some(da.to_dtype(alpha.dtype())?),
            Some(db.to_dtype(beta.dtype())?),
        ))
    }
}

#[cfg(any(feature = "metal", feature = "cuda"))]
mod fused_bwd {
    use hanzo_ml::{DType, InplaceOpN, Layout, Result, Tensor};

    pub fn fits(ts: &[&Tensor]) -> bool {
        let dtype = ts[0].dtype();
        let dev = ts[0].device();
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
            && (dev.is_metal() || dev.is_cuda())
            && ts
                .iter()
                .all(|t| t.device().same_device(dev) && t.is_contiguous() && t.dtype() == dtype)
    }

    #[cfg(feature = "metal")]
    fn at<'a>(s: &'a hanzo_ml::MetalStorage, l: &Layout) -> hanzo_metal_kernels::BufferOffset<'a> {
        use hanzo_ml::backend::BackendStorage;
        hanzo_metal_kernels::BufferOffset {
            buffer: s.buffer(),
            offset_in_bytes: l.start_offset() * s.dtype().size_in_bytes(),
        }
    }

    fn name(dtype: DType) -> &'static str {
        match dtype {
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            _ => "f32",
        }
    }

    #[cfg(feature = "cuda")]
    fn rows(n: usize) -> hanzo_ml::cuda_backend::cudarc::driver::LaunchConfig {
        hanzo_ml::cuda_backend::cudarc::driver::LaunchConfig {
            grid_dim: (n.max(1) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub struct Softmax;

    impl InplaceOpN<2> for Softmax {
        fn name(&self) -> &'static str {
            "softmax-bwd"
        }

        #[cfg(feature = "metal")]
        fn metal_fwd(
            &self,
            dx: &mut hanzo_ml::MetalStorage,
            dxl: &Layout,
            [(y, yl), (dy, dyl)]: [(&hanzo_ml::MetalStorage, &Layout); 2],
        ) -> Result<()> {
            use hanzo_ml::backend::BackendStorage;
            let device = dx.device().clone();
            let encoder = device.command_encoder()?;
            encoder.set_label("softmax-bwd");
            let d = *dxl.dims().last().unwrap_or(&1);
            hanzo_metal_kernels::call_softmax_bwd(
                device.metal_device(),
                &encoder,
                device.kernels(),
                name(dx.dtype()),
                dxl.shape().elem_count() / d.max(1),
                d,
                at(y, yl),
                at(dy, dyl),
                at(dx, dxl),
            )
            .map_err(hanzo_ml::Error::wrap)
        }

        #[cfg(feature = "cuda")]
        fn cuda_fwd(
            &self,
            dx: &mut hanzo_ml::CudaStorage,
            dxl: &Layout,
            [(y, yl), (dy, dyl)]: [(&hanzo_ml::CudaStorage, &Layout); 2],
        ) -> Result<()> {
            use hanzo_ml::backend::BackendStorage;
            use hanzo_ml::cuda_backend::cudarc::driver::PushKernelArg;
            use hanzo_ml::cuda_backend::{kernels, WrapErr};
            let dev = dx.device().clone();
            let d = *dxl.dims().last().unwrap_or(&1);
            let n = dxl.shape().elem_count() / d.max(1);
            let func = dev.get_or_load_func(
                &format!("softmax_bwd_{}", name(dx.dtype())),
                &kernels::BACKWARD,
            )?;
            let cfg = rows(n);
            macro_rules! run {
                ($t:ty) => {{
                    let mut dx = dx
                        .as_cuda_slice_mut::<$t>()?
                        .slice_mut(dxl.start_offset()..);
                    let y = y.as_cuda_slice::<$t>()?.slice(yl.start_offset()..);
                    let dy = dy.as_cuda_slice::<$t>()?.slice(dyl.start_offset()..);
                    let mut b = func.builder();
                    hanzo_ml::builder_arg!(b, d as u32);
                    b.arg(&y);
                    b.arg(&dy);
                    b.arg(&mut dx);
                    // SAFETY: ffi.
                    unsafe { b.launch(cfg) }.w()?;
                }};
            }
            match dx.dtype() {
                DType::F32 => run!(f32),
                DType::F16 => run!(half::f16),
                DType::BF16 => run!(half::bf16),
                dt => hanzo_ml::bail!("softmax-bwd: no kernel for {dt:?}"),
            }
            Ok(())
        }
    }

    pub struct LayerNorm {
        pub eps: f32,
    }

    impl InplaceOpN<5> for LayerNorm {
        fn name(&self) -> &'static str {
            "layer-norm-bwd"
        }

        #[cfg(feature = "metal")]
        fn metal_fwd(
            &self,
            dx: &mut hanzo_ml::MetalStorage,
            dxl: &Layout,
            [(x, xl), (dy, dyl), (alpha, al), (stats, _), (dparams, _)]: [(&hanzo_ml::MetalStorage, &Layout);
                5],
        ) -> Result<()> {
            use hanzo_ml::backend::BackendStorage;
            let device = dx.device().clone();
            let encoder = device.command_encoder()?;
            encoder.set_label("layer-norm-bwd");
            let d = *dxl.dims().last().unwrap_or(&1);
            hanzo_metal_kernels::call_layer_norm_bwd(
                device.metal_device(),
                &encoder,
                device.kernels(),
                name(dx.dtype()),
                dxl.shape().elem_count() / d.max(1),
                d,
                self.eps,
                at(x, xl),
                at(dy, dyl),
                at(alpha, al),
                at(dx, dxl),
                stats.buffer(),
                dparams.buffer(),
            )
            .map_err(hanzo_ml::Error::wrap)
        }

        #[cfg(feature = "cuda")]
        fn cuda_fwd(
            &self,
            dx: &mut hanzo_ml::CudaStorage,
            dxl: &Layout,
            [(x, xl), (dy, dyl), (alpha, al), (stats, sl), (dparams, pl)]: [(&hanzo_ml::CudaStorage, &Layout);
                5],
        ) -> Result<()> {
            use hanzo_ml::backend::BackendStorage;
            use hanzo_ml::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
            use hanzo_ml::cuda_backend::{kernels, WrapErr};
            let dev = dx.device().clone();
            let d = *dxl.dims().last().unwrap_or(&1);
            let n = dxl.shape().elem_count() / d.max(1);
            let suffix = name(dx.dtype());
            let rows_f =
                dev.get_or_load_func(&format!("layernorm_bwd_{suffix}"), &kernels::BACKWARD)?;
            let params_f = dev.get_or_load_func(
                &format!("layernorm_bwd_params_{suffix}"),
                &kernels::BACKWARD,
            )?;
            let sum_f = dev.get_or_load_func("layernorm_bwd_sum", &kernels::BACKWARD)?;
            let chunks = n.div_ceil(64).clamp(1, 256);
            let per = n.div_ceil(chunks);
            let params_cfg = LaunchConfig {
                grid_dim: (d.div_ceil(256) as u32, chunks as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let stats = stats.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
            let dparams = dparams.as_cuda_slice::<f32>()?.slice(pl.start_offset()..);
            // each row block's dγ and dβ apart, then added in block order: the same bits every run
            // SAFETY: every row block writes all 2·d of its entries.
            let part = unsafe { dev.alloc::<f32>(chunks * 2 * d)? };
            macro_rules! run {
                ($t:ty) => {{
                    let mut dx = dx
                        .as_cuda_slice_mut::<$t>()?
                        .slice_mut(dxl.start_offset()..);
                    let x = x.as_cuda_slice::<$t>()?.slice(xl.start_offset()..);
                    let dy = dy.as_cuda_slice::<$t>()?.slice(dyl.start_offset()..);
                    let alpha = alpha.as_cuda_slice::<$t>()?.slice(al.start_offset()..);
                    let mut b = rows_f.builder();
                    hanzo_ml::builder_arg!(b, d as u32, self.eps);
                    b.arg(&x);
                    b.arg(&dy);
                    b.arg(&alpha);
                    b.arg(&mut dx);
                    b.arg(&stats);
                    // SAFETY: ffi.
                    unsafe { b.launch(rows(n)) }.w()?;
                    let mut b = params_f.builder();
                    hanzo_ml::builder_arg!(b, n as u32, d as u32, per as u32);
                    b.arg(&x);
                    b.arg(&dy);
                    b.arg(&stats);
                    b.arg(&part);
                    // SAFETY: ffi.
                    unsafe { b.launch(params_cfg) }.w()?;
                    let mut b = sum_f.builder();
                    hanzo_ml::builder_arg!(b, chunks as u32, (2 * d) as u32);
                    b.arg(&part);
                    b.arg(&dparams);
                    // SAFETY: ffi.
                    unsafe { b.launch(LaunchConfig::for_num_elems((2 * d) as u32)) }.w()?;
                }};
            }
            match dx.dtype() {
                DType::F32 => run!(f32),
                DType::F16 => run!(half::f16),
                DType::BF16 => run!(half::bf16),
                dt => hanzo_ml::bail!("layer-norm-bwd: no kernel for {dt:?}"),
            }
            Ok(())
        }
    }
}

pub fn layer_norm_slow(x: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let x = {
        let mean_x = (x.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
        x.broadcast_sub(&mean_x)?
    };
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed
        .to_dtype(x_dtype)?
        .broadcast_mul(alpha)?
        .broadcast_add(beta)
}

pub fn layer_norm(xs: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    let hidden_size_beta = beta.dims1()?;
    if hidden_size_xs != hidden_size_alpha || hidden_size_xs != hidden_size_beta {
        hanzo_ml::bail!(
            "shape mismatch in layer-norm src: {:?} alpha: {:?} beta: {:?}",
            xs.shape(),
            alpha.shape(),
            beta.shape()
        )
    }
    if xs.device().is_rocm() || xs.device().is_vulkan() {
        return layer_norm_slow(xs, alpha, beta, eps);
    }
    xs.apply_op3(alpha, beta, LayerNorm { eps })
}

// https://pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html
pub fn pixel_shuffle(xs: &Tensor, upscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c / upscale_factor / upscale_factor;
    xs.reshape((b_size, out_c, upscale_factor, upscale_factor, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .reshape((b_size, out_c, h * upscale_factor, w * upscale_factor))
}

pub fn pixel_unshuffle(xs: &Tensor, downscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c * downscale_factor * downscale_factor;
    xs.reshape((
        b_size,
        c,
        h / downscale_factor,
        downscale_factor,
        w / downscale_factor,
        downscale_factor,
    ))?
    .permute((0, 1, 3, 5, 2, 4))?
    .reshape((b_size, out_c, h / downscale_factor, w / downscale_factor))
}

// https://pytorch.org/docs/stable/generated/torch.nn.ReplicationPad2d.html
pub fn replication_pad2d(xs: &Tensor, pad: usize) -> Result<Tensor> {
    match pad {
        0 => Ok(xs.clone()),
        1 => {
            let (_b_size, _c, h, w) = xs.dims4()?;
            let (first, last) = (xs.narrow(3, 0, 1)?, xs.narrow(3, w - 1, 1)?);
            let xs = Tensor::cat(&[&first, xs, &last], 3)?;
            let (first, last) = (xs.narrow(2, 0, 1)?, xs.narrow(2, h - 1, 1)?);
            Tensor::cat(&[&first, &xs, &last], 2)
        }
        n => hanzo_ml::bail!("replication-pad with a size of {n} is not supported"),
    }
}

#[derive(Clone, Debug)]
pub struct Identity;

impl Identity {
    pub fn new() -> Identity {
        Self
    }
}

impl Default for Identity {
    fn default() -> Self {
        Self
    }
}

impl Module for Identity {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Ok(xs.clone())
    }
}

#[allow(dead_code)]
struct Sdpa {
    scale: f32,
    softcapping: f32,
    mask: Option<Tensor>,
    do_causal: bool,
}

// Split-K flash decoding on Vulkan unless VK_SDPA_SPLIT_OFF is set.
#[cfg(feature = "vulkan")]
fn vk_sdpa_split() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VK_SDPA_SPLIT_OFF")
            .map(|v| v == "0")
            .unwrap_or(true)
    })
}
#[cfg(feature = "vulkan")]
fn vk_sdpa_nsplit() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VK_SDPA_NSPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(8)
    })
}

impl hanzo_ml::CustomOp3 for Sdpa {
    fn name(&self) -> &'static str {
        "metal-sdpa"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("SDPA has no cpu impl")
    }

    // Fused GQA flash SDPA on Vulkan: the DSL `sdpa_blk` .spv, one workgroup per (batch,head,query),
    // GQA-native (reads the shared KV head, no repeat_kv). Preconditions (single-query decode shape,
    // head_dim 128, no softcap/mask) are gated by the caller (engine attention::vulkan_decode_attn);
    // this validates defensively and bails so an unsupported call surfaces an error rather than a
    // silent miscompute. Inputs are contiguous f32 (the caller makes them contiguous).
    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        q: &hanzo_ml::VulkanStorage,
        q_l: &Layout,
        k: &hanzo_ml::VulkanStorage,
        k_l: &Layout,
        v: &hanzo_ml::VulkanStorage,
        v_l: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        if q.dtype() != hanzo_ml::DType::F32
            || k.dtype() != hanzo_ml::DType::F32
            || v.dtype() != hanzo_ml::DType::F32
        {
            hanzo_ml::bail!("sdpa_blk vulkan: f32 only (got q{:?})", q.dtype());
        }
        let (b, h, sq, d) = q_l.shape().dims4()?;
        let (_, hkv, l, kd) = k_l.shape().dims4()?;
        let (_, _, _, vd) = v_l.shape().dims4()?;
        if d != 128 || kd != 128 || vd != 128 {
            hanzo_ml::bail!("sdpa_blk vulkan: only head_dim 128 (got q{d}/k{kd}/v{vd})");
        }
        if self.softcapping != 1.0 || self.mask.is_some() {
            hanzo_ml::bail!("sdpa_blk vulkan: no softcap/mask support");
        }
        if hkv == 0 || h % hkv != 0 {
            hanzo_ml::bail!("sdpa_blk vulkan: n_heads {h} not a multiple of n_kv {hkv}");
        }
        // q must be contiguous at offset 0 (it's a single decode token -- tiny to materialize). k/v may
        // be a STRIDED view of a max_seq-sized KV cache: the kernel reads them in place at their real
        // strides (no per-layer .contiguous() of the whole active cache), needing only the innermost
        // (head_dim) stride == 1, offset 0, and k/v sharing one layout (one kbase feeds both reads).
        if !q_l.is_contiguous() || q_l.start_offset() != 0 {
            hanzo_ml::bail!("sdpa_blk vulkan: q must be contiguous at offset 0");
        }
        let ks = k_l.stride();
        let vs = v_l.stride();
        if k_l.start_offset() != 0 || v_l.start_offset() != 0 || ks != vs || ks[3] != 1 {
            hanzo_ml::bail!(
                "sdpa_blk vulkan: k/v need matching strides, head_dim contiguous, offset 0"
            );
        }
        let dev = q.device().clone();
        let out = if vk_sdpa_split() {
            dev.sdpa_decode_split_vk(
                q,
                k,
                v,
                b,
                h,
                hkv,
                sq,
                l,
                d,
                self.scale,
                vk_sdpa_nsplit(),
                ks[0],
                ks[1],
                ks[2],
            )?
        } else {
            dev.sdpa_blk_vk(
                q,
                k,
                v,
                b,
                h,
                hkv,
                sq,
                l,
                d,
                self.scale,
                self.do_causal,
                ks[0],
                ks[1],
                ks[2],
            )?
        };
        Ok((out, Shape::from_dims(&[b, h, sq, d])))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        q: &hanzo_ml::MetalStorage,
        q_l: &Layout,
        k: &hanzo_ml::MetalStorage,
        k_l: &Layout,
        v: &hanzo_ml::MetalStorage,
        v_l: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_metal_kernels::SdpaDType;
        use hanzo_ml::backend::BackendStorage;

        let device = q.device();

        let out_dims = vec![q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, v_l.dim(3)?];
        let elem_count: usize = out_dims.iter().product();
        let out_shape = Shape::from_dims(&out_dims);
        let out_layout = Layout::contiguous(out_shape.clone());

        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("sdpa_o")
            .build()?;

        // q,k must have matching emb dim
        if q_l.dim(D::Minus1)? != k_l.dim(D::Minus1)? {
            hanzo_ml::bail!("`q` and `k` last dims must match");
        }

        // k,v must have matching n kv heads
        if v_l.dim(D::Minus(3))? != k_l.dim(D::Minus(3))? {
            hanzo_ml::bail!("`k` and `v` head dims must match");
        }

        // n_heads % n_kv_heads == 0; n_heads >= 1, n_kv_heads >= 1.
        if q_l.dim(D::Minus(3))? % k_l.dim(D::Minus(3))? != 0 {
            hanzo_ml::bail!("query `n_heads` must be a multiple of `n_kv_heads`");
        }

        let k_head = k_l.dim(D::Minus1)?;
        let q_head = q_l.dim(D::Minus1)?;
        let q_seq = q_l.dim(2)?;
        let k_seq = k_l.dim(2)?;

        let mut implementation_supports_use_case = q_head == k_head;
        let supported_head_dim = q_head == 32
            || q_head == 64
            || q_head == 72
            || q_head == 80
            || q_head == 96
            || q_head == 128
            || q_head == 256
            || q_head == 512;

        let supports_sdpa_full_mask = self.mask.is_none() || q_seq <= k_seq;
        // F32 full attention at head_dim=512 exceeds 32KB Metal threadgroup memory
        let supports_sdpa_full_dtype = !(q_head == 512 && q.dtype() == DType::F32);
        // The vector kernel reduces over a single query row, so it is only correct at q_seq == 1;
        // everything longer goes through the full kernel. The split is exclusive by construction.
        let supports_sdpa_full =
            q_seq > 1 && supported_head_dim && supports_sdpa_full_mask && supports_sdpa_full_dtype;
        let supports_sdpa_vector = q_seq == 1 && supported_head_dim && q_seq <= k_seq;

        implementation_supports_use_case &= supports_sdpa_full || supports_sdpa_vector;

        if !supported_head_dim {
            hanzo_ml::bail!(
                "Meta SDPA does not support q head dim {q_head}: q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }
        if !implementation_supports_use_case {
            hanzo_ml::bail!(
                "Meta SDPA does not support q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }

        for t in [k.dtype(), v.dtype()] {
            if q.dtype() != t {
                hanzo_ml::bail!("all q, k, v dtypes must match.");
            }
        }

        let itype = match q.dtype() {
            DType::BF16 => SdpaDType::BF16,
            DType::F16 => SdpaDType::F16,
            DType::F32 => SdpaDType::F32,
            other => hanzo_ml::bail!("unsupported sdpa type {other:?}"),
        };

        let encoder = q.device().command_encoder()?;
        if supports_sdpa_vector {
            // Route to the 2 pass fused attention if the k seqlen is large.
            // https://github.com/ml-explore/mlx/pull/1597
            const TWO_PASS_K_THRESHOLD: usize = 1024;
            if k_seq >= TWO_PASS_K_THRESHOLD {
                let mut intermediate_shape = [
                    &out_dims[0..out_dims.len() - 2],
                    &[hanzo_metal_kernels::SDPA_2PASS_BLOCKS],
                    &[out_dims[out_dims.len() - 1]],
                ]
                .concat();
                let intermediate = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_intermediate")
                    .build()?;
                let _ = intermediate_shape.pop().unwrap();
                let sums = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_sums")
                    .build()?;
                let maxs = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_maxs")
                    .build()?;

                encoder.set_label("vector_attention");
                hanzo_metal_kernels::call_sdpa_vector_2pass(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    &intermediate,
                    &sums,
                    &maxs,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(hanzo_ml::Error::wrap)?;
            } else {
                encoder.set_label("vector_attention");
                hanzo_metal_kernels::call_sdpa_vector(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(hanzo_ml::Error::wrap)?;
            }
        } else if supports_sdpa_full {
            encoder.set_label("full_attention");
            if self.softcapping != 1. {
                hanzo_ml::bail!("SDPA full requires softcapping to be disabled (1.0)");
            }

            let mask_s_l = self.mask.as_ref().map(|m| m.storage_and_layout());

            let (mask_type, mask_buffer, mask_strides) = if let Some(mask) = &self.mask {
                let (mask_s, mask_l) = mask_s_l.as_ref().unwrap();

                let mask_buffer = match &**mask_s {
                    hanzo_ml::Storage::Metal(m) => m.buffer(),
                    _ => hanzo_ml::bail!("Expected metal device for mask"),
                };

                let mask_type = match mask.dtype() {
                    DType::BF16 => SdpaDType::BF16,
                    DType::F16 => SdpaDType::F16,
                    DType::F32 => SdpaDType::F32,
                    other => hanzo_ml::bail!("unsupported sdpa type {other:?}"),
                };
                if mask_type != itype {
                    hanzo_ml::bail!("Mask type {mask_type:?} must match q type {itype:?}");
                }

                if mask_l.dims() != [q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, k_seq] {
                    hanzo_ml::bail!(
                        "Mask shape must be {:?} (bs, qheads, qseq, kseq), got {:?}",
                        [q_l.dim(0)?, q_head, q_l.dim(2)?, k_seq],
                        mask_l.dims()
                    );
                }

                (
                    Some(mask_type),
                    Some(mask_buffer),
                    Some(mask_l.stride().to_vec()),
                )
            } else {
                (None, None, None)
            };

            hanzo_metal_kernels::call_sdpa_full(
                q.device().device(),
                &encoder,
                q.device().kernels(),
                q_l.start_offset() * q.dtype().size_in_bytes(),
                q_l.dims(),
                q_l.stride(),
                q.buffer(),
                k_l.start_offset() * k.dtype().size_in_bytes(),
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_l.start_offset() * v.dtype().size_in_bytes(),
                v.buffer(),
                v_l.stride(),
                mask_type,
                mask_buffer,
                mask_strides.as_deref(),
                &output,
                out_layout.stride(),
                self.scale,
                self.do_causal,
                itype,
            )
            .map_err(hanzo_ml::Error::wrap)?;
        } else {
            hanzo_ml::bail!("must be vector or full sdpa kernel");
        }

        let newstorage = hanzo_ml::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((newstorage, out_shape))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        q: &hanzo_ml::WgpuStorage,
        q_l: &Layout,
        k: &hanzo_ml::WgpuStorage,
        k_l: &Layout,
        v: &hanzo_ml::WgpuStorage,
        v_l: &Layout,
    ) -> Result<(hanzo_ml::WgpuStorage, Shape)> {
        if self.mask.is_some() {
            hanzo_ml::bail!("sdpa wgpu: explicit attention mask is not supported");
        }
        let (b, h, lq, _) = q_l.shape().dims4()?;
        let (_, _, _, dv) = v_l.shape().dims4()?;
        let out = q.sdpa_gqa(
            q_l,
            k,
            k_l,
            v,
            v_l,
            self.scale,
            self.do_causal,
            self.softcapping,
        )?;
        Ok((out, Shape::from_dims(&[b, h, lq, dv])))
    }
}

/// Scaled dot product attention with a fused kernel.
///
/// Computes softmax(qk^T*scale)v.
///
/// **Inputs shapes:**
/// - `q`: (bs, qhead, seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, v_hidden)
/// - `mask`: (bs, qhead, seq, kv_seq)
/// - `do_causal`: Apply causal masking. If this is true, the mask does not need to be provided.
/// - `scale` is applied before softmax.
/// - If `softcapping` != 1.0:
///      - Computation is: softmax(tanh(qk^T*scale/cap)*cap)v
///
/// **Output shape:** (bs, qhead, seq, v_hidden)
///
/// Note: For Grouped Query Attention and Multi-Query Attention, the k and v inputs should not be pre-tiled to match q.
///
/// ## On Metal:
/// - If `seq` == 1:
///     - Use a vectorized kernel
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
/// - Otherwise:
///     - Masking is supported
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
///     - Softcapping is not supported.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    do_causal: bool,
    scale: f32,
    softcapping: f32,
) -> Result<Tensor> {
    q.apply_op3_no_bwd(
        k,
        v,
        &Sdpa {
            scale,
            softcapping,
            mask: mask.cloned(),
            do_causal,
        },
    )
}
