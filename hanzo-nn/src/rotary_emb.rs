//! Rotary Embeddings
//!
use hanzo_ml::{CpuStorage, Layout, Result, Shape, Tensor, D};
use rayon::prelude::*;

/// Interleaved variant of rotary embeddings.
/// The x0 and x1 value are interleaved on the n_embd (= head_dim) dimension.
/// The resulting y0 and y1 are also interleaved with:
///   y0 = x0*cos - x1*sin
///   y1 = x0*sin + x1*cos
#[derive(Debug, Clone)]
struct RotaryEmbI;

impl hanzo_ml::CustomOp3 for RotaryEmbI {
    /// A rotation is orthogonal: `dx = R(−θ) dy`, the same op with `sin` negated. `cos` and
    /// `sin` are position tables, not parameters, and get no gradient.
    fn bwd(
        &self,
        _arg: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let dx = rope_i(&grad_res.contiguous()?, cos, &sin.neg()?)?;
        Ok((Some(dx), None, None))
    }

    fn name(&self) -> &'static str {
        "rotary-emb-int"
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
        fn inner<T: hanzo_ml::WithDType + num_traits::Float>(
            src: &[T],
            l_src: &Layout,
            cos: &[T],
            l_cos: &Layout,
            sin: &[T],
            l_sin: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match l_src.contiguous_offsets() {
                None => hanzo_ml::bail!("input src has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let cos = match l_cos.contiguous_offsets() {
                None => hanzo_ml::bail!("input cos has to be contiguous"),
                Some((o1, o2)) => &cos[o1..o2],
            };
            let sin = match l_sin.contiguous_offsets() {
                None => hanzo_ml::bail!("input sin has to be contiguous"),
                Some((o1, o2)) => &sin[o1..o2],
            };
            let (b, h, t, d) = l_src.shape().dims4()?;
            let unbatched_rope = l_cos.dims().len() == 3 && l_sin.dims().len() == 3;
            let el_count = b * h * t * d;
            let mut dst = vec![T::zero(); el_count];
            if t == 1 {
                for bh_i in 0..b * h {
                    let off = bh_i * d;
                    for i_over_2 in 0..d / 2 {
                        let i = off + 2 * i_over_2;
                        let rope_i = if unbatched_rope {
                            let b_i = bh_i / h;
                            i_over_2 + b_i * d / 2
                        } else {
                            i_over_2
                        };
                        dst[i] = src[i] * cos[rope_i] - src[i + 1] * sin[rope_i];
                        dst[i + 1] = src[i] * sin[rope_i] + src[i + 1] * cos[rope_i];
                    }
                }
            } else {
                src.par_chunks(t * d)
                    .zip(dst.par_chunks_mut(t * d))
                    .enumerate()
                    .for_each(|(bh_i, (src, dst))| {
                        for i_over_2 in 0..t * d / 2 {
                            let i = 2 * i_over_2;
                            let rope_i = if unbatched_rope {
                                let b_i = bh_i / h;
                                i_over_2 + b_i * t * d / 2
                            } else {
                                i_over_2
                            };
                            dst[i] = src[i] * cos[rope_i] - src[i + 1] * sin[rope_i];
                            dst[i + 1] = src[i] * sin[rope_i] + src[i + 1] * cos[rope_i];
                        }
                    });
            }
            let storage = hanzo_ml::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, (b, h, t, d).into()))
        }

        use hanzo_ml::backend::BackendStorage;
        use CpuStorage::{BF16, F16, F32, F64};
        match (s1, s2, s3) {
            (BF16(s1), BF16(s2), BF16(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F16(s1), F16(s2), F16(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F32(s1), F32(s2), F32(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F64(s1), F64(s2), F64(s3)) => inner(s1, l1, s2, l2, s3, l3),
            _ => hanzo_ml::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        }
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        s1: &hanzo_ml::VulkanStorage,
        l1: &Layout,
        s2: &hanzo_ml::VulkanStorage,
        l2: &Layout,
        s3: &hanzo_ml::VulkanStorage,
        l3: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        let out = s1.rope_i(l1, s2, l2, s3, l3)?;
        Ok((out, l1.shape().clone()))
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
        use hanzo_ml::cuda_backend::{kernel_name, kernels, WrapErr};
        use hanzo_ml::{CudaDevice, WithDType};

        fn inner<T: DeviceRepr + WithDType>(
            src: &CudaSlice<T>,
            l_src: &Layout,
            cos: &CudaSlice<T>,
            l_cos: &Layout,
            sin: &CudaSlice<T>,
            l_sin: &Layout,
            dev: &CudaDevice,
        ) -> Result<CudaSlice<T>> {
            let src = match l_src.contiguous_offsets() {
                None => hanzo_ml::bail!("src input has to be contiguous"),
                Some((o1, o2)) => src.slice(o1..o2),
            };
            let cos = match l_cos.contiguous_offsets() {
                None => hanzo_ml::bail!("cos input has to be contiguous"),
                Some((o1, o2)) => cos.slice(o1..o2),
            };
            let sin = match l_sin.contiguous_offsets() {
                None => hanzo_ml::bail!("sin input has to be contiguous"),
                Some((o1, o2)) => sin.slice(o1..o2),
            };
            let (b, h, t, d) = l_src.shape().dims4()?;
            let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
                (h * t * d) as u32
            } else {
                0u32
            };
            let el = b * h * t * d;
            let cfg = LaunchConfig::for_num_elems((el / 2) as u32);
            let func = dev.get_or_load_func(&kernel_name::<T>("rope_i"), &kernels::REDUCE)?;
            // SAFETY: Set later by running the kernel.
            let dst = unsafe { dev.alloc::<T>(el)? };
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&cos);
            builder.arg(&sin);
            builder.arg(&dst);
            hanzo_ml::builder_arg!(builder, (b * h) as u32, (t * d) as u32, stride_b);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(dst)
        }

        use hanzo_ml::backend::BackendStorage;
        use hanzo_ml::cuda_backend::CudaStorageSlice::{BF16, F16, F32, F64};
        let dev = s1.device();
        let slice = match (&s1.slice, &s2.slice, &s3.slice) {
            (BF16(s1), BF16(s2), BF16(s3)) => BF16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F16(s1), F16(s2), F16(s3)) => F16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F32(s1), F32(s2), F32(s3)) => F32(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F64(s1), F64(s2), F64(s3)) => F64(inner(s1, l1, s2, l2, s3, l3, dev)?),
            _ => hanzo_ml::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        };
        let dst = hanzo_ml::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        src: &hanzo_ml::MetalStorage,
        l_src: &Layout,
        cos: &hanzo_ml::MetalStorage,
        l_cos: &Layout,
        sin: &hanzo_ml::MetalStorage,
        l_sin: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        let device = src.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rope_i");
        let kernels = device.kernels();
        if cos.dtype() != src.dtype() || sin.dtype() != src.dtype() {
            hanzo_ml::bail!(
                "dtype mismatch in rope-i {:?} {:?} {:?}",
                src.dtype(),
                cos.dtype(),
                sin.dtype()
            )
        }
        let name = match src.dtype() {
            hanzo_ml::DType::F32 => "rope_i_f32",
            hanzo_ml::DType::F16 => "rope_i_f16",
            hanzo_ml::DType::BF16 => "rope_i_bf16",
            dtype => hanzo_ml::bail!("rope-i is not implemented for {dtype:?}"),
        };
        let (b, h, t, d) = l_src.shape().dims4()?;
        let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
            h * t * d
        } else {
            0usize
        };
        let el = b * h * t * d;
        let output = device
            .new_buffer_builder()
            .with_size_for(el, src.dtype())
            .with_label("rope_i")
            .build()?;
        hanzo_metal_kernels::call_rope_i(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            b * h,
            t * d,
            stride_b,
            src.buffer(),
            l_src.start_offset() * src.dtype().size_in_bytes(),
            cos.buffer(),
            l_cos.start_offset() * cos.dtype().size_in_bytes(),
            sin.buffer(),
            l_sin.start_offset() * sin.dtype().size_in_bytes(),
            &output,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        let out = hanzo_ml::MetalStorage::new(output, device.clone(), el, src.dtype());
        Ok((out, l_src.shape().clone()))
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
        let out = s1.rope_i(l1, s2, l2, s3, l3)?;
        Ok((out, l1.shape().clone()))
    }
}

fn rope_check_cs(cs: &Tensor, b_sz: usize) -> Result<(usize, usize)> {
    match *cs.dims() {
        [t, d] => Ok((t, d)),
        [b, t, d] => {
            if b != b_sz {
                hanzo_ml::bail!("inconsistent batch size in rope {b_sz} {cs:?}",)
            }
            Ok((t, d))
        }
        _ => hanzo_ml::bail!("cos/sin has to be 2D or 3D in rope {b_sz} {cs:?}"),
    }
}

pub fn rope_i(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b_sz, _n_head, seq_len, n_embd) = xs.dims4()?;
    let (cos_seq_len, cos_n_embd) = rope_check_cs(cos, b_sz)?;
    let (sin_seq_len, sin_n_embd) = rope_check_cs(sin, b_sz)?;
    if cos_n_embd * 2 != n_embd
        || sin_n_embd * 2 != n_embd
        || seq_len > cos_seq_len
        || seq_len > sin_seq_len
    {
        hanzo_ml::bail!(
            "inconsistent last dim size in rope {:?} {:?} {:?}",
            xs.shape(),
            cos.shape(),
            sin.shape()
        )
    }
    if !xs.is_contiguous() {
        hanzo_ml::bail!("xs has to be contiguous in rope")
    }
    if !cos.is_contiguous() {
        hanzo_ml::bail!("cos has to be contiguous in rope")
    }
    if !sin.is_contiguous() {
        hanzo_ml::bail!("sin has to be contiguous in rope")
    }
    if xs.device().is_rocm() {
        return rope_i_slow(xs, cos, sin);
    }
    xs.apply_op3(cos, sin, RotaryEmbI)
}

pub fn rope_i_slow(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b_sz, n_head, seq_len, n_embd) = x.dims4()?;
    let cos = cos
        .narrow(0, 0, seq_len)?
        .reshape((seq_len, n_embd / 2, 1))?;
    let sin = sin
        .narrow(0, 0, seq_len)?
        .reshape((seq_len, n_embd / 2, 1))?;
    let cos = cos.broadcast_as((b_sz, 1, seq_len, n_embd / 2, 1))?;
    let sin = sin.broadcast_as((b_sz, 1, seq_len, n_embd / 2, 1))?;
    let x = x.reshape((b_sz, n_head, seq_len, n_embd / 2, 2))?;
    let x0 = x.narrow(D::Minus1, 0, 1)?;
    let x1 = x.narrow(D::Minus1, 1, 1)?;
    let y0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
    let y1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
    let rope = Tensor::cat(&[y0, y1], D::Minus1)?;
    let rope = rope.flatten_from(D::Minus2)?;
    Ok(rope)
}

/// Contiguous variant of rope embeddings.
#[derive(Debug, Clone)]
struct RotaryEmb;

impl hanzo_ml::CustomOp3 for RotaryEmb {
    /// A rotation is orthogonal: `dx = R(−θ) dy`, the same op with `sin` negated. `cos` and
    /// `sin` are position tables, not parameters, and get no gradient.
    fn bwd(
        &self,
        _arg: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let dx = rope(&grad_res.contiguous()?, cos, &sin.neg()?)?;
        Ok((Some(dx), None, None))
    }

    fn name(&self) -> &'static str {
        "rotary-emb"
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
        fn inner<T: hanzo_ml::WithDType + num_traits::Float>(
            src: &[T],
            l_src: &Layout,
            cos: &[T],
            l_cos: &Layout,
            sin: &[T],
            l_sin: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match l_src.contiguous_offsets() {
                None => hanzo_ml::bail!("input src has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let cos = match l_cos.contiguous_offsets() {
                None => hanzo_ml::bail!("input cos has to be contiguous"),
                Some((o1, o2)) => &cos[o1..o2],
            };
            let sin = match l_sin.contiguous_offsets() {
                None => hanzo_ml::bail!("input sin has to be contiguous"),
                Some((o1, o2)) => &sin[o1..o2],
            };
            let (b, h, t, d) = l_src.shape().dims4()?;
            let unbatched_rope = l_cos.dims().len() == 3 && l_sin.dims().len() == 3;
            let el_count = b * h * t * d;
            let mut dst = vec![T::zero(); el_count];
            if t == 1 {
                for bh_i in 0..b * h {
                    let off = bh_i * d;
                    for i_d in 0..d / 2 {
                        let i1 = off + i_d;
                        let i2 = i1 + d / 2;
                        let i_cs = if unbatched_rope {
                            let b_i = bh_i / h;
                            i_d + b_i * d / 2
                        } else {
                            i_d
                        };
                        dst[i1] = src[i1] * cos[i_cs] - src[i2] * sin[i_cs];
                        dst[i2] = src[i1] * sin[i_cs] + src[i2] * cos[i_cs];
                    }
                }
            } else {
                src.par_chunks(t * d)
                    .zip(dst.par_chunks_mut(t * d))
                    .enumerate()
                    .for_each(|(bh_i, (src, dst))| {
                        for i_t in 0..t {
                            for i_d in 0..d / 2 {
                                let i1 = i_t * d + i_d;
                                let i2 = i1 + d / 2;
                                let i_cs = i_t * (d / 2) + i_d;
                                let i_cs = if unbatched_rope {
                                    let b_i = bh_i / h;
                                    i_cs + b_i * t * d / 2
                                } else {
                                    i_cs
                                };
                                dst[i1] = src[i1] * cos[i_cs] - src[i2] * sin[i_cs];
                                dst[i2] = src[i1] * sin[i_cs] + src[i2] * cos[i_cs];
                            }
                        }
                    });
            }
            let storage = hanzo_ml::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, (b, h, t, d).into()))
        }

        use hanzo_ml::backend::BackendStorage;
        use CpuStorage::{BF16, F16, F32, F64};
        match (s1, s2, s3) {
            (BF16(s1), BF16(s2), BF16(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F16(s1), F16(s2), F16(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F32(s1), F32(s2), F32(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F64(s1), F64(s2), F64(s3)) => inner(s1, l1, s2, l2, s3, l3),
            _ => hanzo_ml::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        }
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        s1: &hanzo_ml::VulkanStorage,
        l1: &Layout,
        s2: &hanzo_ml::VulkanStorage,
        l2: &Layout,
        s3: &hanzo_ml::VulkanStorage,
        l3: &Layout,
    ) -> Result<(hanzo_ml::VulkanStorage, Shape)> {
        let out = s1.rope(l1, s2, l2, s3, l3)?;
        Ok((out, l1.shape().clone()))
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
        let out = s1.rope(l1, s2, l2, s3, l3)?;
        Ok((out, l1.shape().clone()))
    }
    #[cfg(feature = "rocm")]
    fn rocm_fwd(
        &self,
        s1: &hanzo_ml::RocmStorage,
        l1: &Layout,
        s2: &hanzo_ml::RocmStorage,
        l2: &Layout,
        s3: &hanzo_ml::RocmStorage,
        l3: &Layout,
    ) -> Result<(hanzo_ml::RocmStorage, Shape)> {
        let out = s1.rope(l1, s2, l2, s3, l3)?;
        Ok((out, l1.shape().clone()))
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
        use hanzo_ml::cuda_backend::{kernel_name, kernels, WrapErr};
        use hanzo_ml::{CudaDevice, WithDType};

        fn inner<T: DeviceRepr + WithDType>(
            src: &CudaSlice<T>,
            l_src: &Layout,
            cos: &CudaSlice<T>,
            l_cos: &Layout,
            sin: &CudaSlice<T>,
            l_sin: &Layout,
            dev: &CudaDevice,
        ) -> Result<CudaSlice<T>> {
            let src = match l_src.contiguous_offsets() {
                None => hanzo_ml::bail!("src input has to be contiguous"),
                Some((o1, o2)) => src.slice(o1..o2),
            };
            let cos = match l_cos.contiguous_offsets() {
                None => hanzo_ml::bail!("cos input has to be contiguous"),
                Some((o1, o2)) => cos.slice(o1..o2),
            };
            let sin = match l_sin.contiguous_offsets() {
                None => hanzo_ml::bail!("sin input has to be contiguous"),
                Some((o1, o2)) => sin.slice(o1..o2),
            };
            let (b, h, t, d) = l_src.shape().dims4()?;
            let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
                (h * t * d) as u32
            } else {
                0u32
            };
            let el = b * h * t * d;
            let cfg = LaunchConfig::for_num_elems((el / 2) as u32);
            let func = dev.get_or_load_func(&kernel_name::<T>("rope"), &kernels::REDUCE)?;
            // SAFETY: Set later by running the kernel.
            let dst = unsafe { dev.alloc::<T>(el)? };
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&cos);
            builder.arg(&sin);
            builder.arg(&dst);
            hanzo_ml::builder_arg!(builder, (b * h) as u32, (t * d) as u32, d as u32, stride_b);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(dst)
        }

        use hanzo_ml::backend::BackendStorage;
        use hanzo_ml::cuda_backend::CudaStorageSlice::{BF16, F16, F32, F64};
        let dev = s1.device();
        let slice = match (&s1.slice, &s2.slice, &s3.slice) {
            (BF16(s1), BF16(s2), BF16(s3)) => BF16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F16(s1), F16(s2), F16(s3)) => F16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F32(s1), F32(s2), F32(s3)) => F32(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F64(s1), F64(s2), F64(s3)) => F64(inner(s1, l1, s2, l2, s3, l3, dev)?),
            _ => hanzo_ml::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        };
        let dst = hanzo_ml::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        src: &hanzo_ml::MetalStorage,
        l_src: &Layout,
        cos: &hanzo_ml::MetalStorage,
        l_cos: &Layout,
        sin: &hanzo_ml::MetalStorage,
        l_sin: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        let device = src.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rope");
        let kernels = device.kernels();
        if cos.dtype() != src.dtype() || sin.dtype() != src.dtype() {
            hanzo_ml::bail!(
                "dtype mismatch in rope {:?} {:?} {:?}",
                src.dtype(),
                cos.dtype(),
                sin.dtype()
            )
        }
        let name = match src.dtype() {
            hanzo_ml::DType::F32 => "rope_f32",
            hanzo_ml::DType::F16 => "rope_f16",
            hanzo_ml::DType::BF16 => "rope_bf16",
            dtype => hanzo_ml::bail!("rope is not implemented for {dtype:?}"),
        };
        let (b, h, t, d) = l_src.shape().dims4()?;
        let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
            h * t * d
        } else {
            0usize
        };
        let el = b * h * t * d;
        let output = device
            .new_buffer_builder()
            .with_size_for(el, src.dtype())
            .with_label("rope")
            .build()?;
        hanzo_metal_kernels::call_rope(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            b * h,
            t * d,
            d,
            stride_b,
            src.buffer(),
            l_src.start_offset() * src.dtype().size_in_bytes(),
            cos.buffer(),
            l_cos.start_offset() * cos.dtype().size_in_bytes(),
            sin.buffer(),
            l_sin.start_offset() * sin.dtype().size_in_bytes(),
            &output,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        let out = hanzo_ml::MetalStorage::new(output, device.clone(), el, src.dtype());
        Ok((out, l_src.shape().clone()))
    }
}

pub fn rope(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b_sz, _n_head, seq_len, n_embd) = xs.dims4()?;
    let (cos_seq_len, cos_n_embd) = rope_check_cs(cos, b_sz)?;
    let (sin_seq_len, sin_n_embd) = rope_check_cs(sin, b_sz)?;
    if cos_n_embd * 2 != n_embd
        || sin_n_embd * 2 != n_embd
        || seq_len > cos_seq_len
        || seq_len > sin_seq_len
    {
        hanzo_ml::bail!(
            "inconsistent last dim size in rope {:?} {:?} {:?}",
            xs.shape(),
            cos.shape(),
            sin.shape()
        )
    }
    if !xs.is_contiguous() {
        hanzo_ml::bail!("xs has to be contiguous in rope")
    }
    if !cos.is_contiguous() {
        hanzo_ml::bail!("cos has to be contiguous in rope")
    }
    if !sin.is_contiguous() {
        hanzo_ml::bail!("sin has to be contiguous in rope")
    }
    // The fused rocm rope kernel handles contiguous F16/F32/BF16 with an even head dim; fall back
    // to the unfused composite (rope_slow) for anything else so we never feed it a bad shape/dtype.
    if xs.device().is_rocm() {
        let n_embd = xs.dim(D::Minus1)?;
        let supported = matches!(
            xs.dtype(),
            hanzo_ml::DType::F16 | hanzo_ml::DType::F32 | hanzo_ml::DType::BF16
        ) && cos.dtype() == xs.dtype()
            && sin.dtype() == xs.dtype()
            && n_embd % 2 == 0;
        if !supported {
            return rope_slow(xs, cos, sin);
        }
    }
    xs.apply_op3(cos, sin, RotaryEmb)
}

fn rotate_half(xs: &Tensor) -> Result<Tensor> {
    let last_dim = xs.dim(D::Minus1)?;
    let xs1 = xs.narrow(D::Minus1, 0, last_dim / 2)?;
    let xs2 = xs.narrow(D::Minus1, last_dim / 2, last_dim - last_dim / 2)?;
    Tensor::cat(&[&xs2.neg()?, &xs1], D::Minus1)
}

pub fn rope_slow(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (_b_sz, _h, seq_len, _n_embd) = x.dims4()?;
    let cos = Tensor::cat(&[cos, cos], D::Minus1)?;
    let sin = Tensor::cat(&[sin, sin], D::Minus1)?;
    let cos = cos.narrow(0, 0, seq_len)?;
    let sin = sin.narrow(0, 0, seq_len)?;
    let cos = cos.unsqueeze(0)?.unsqueeze(0)?;
    let sin = sin.unsqueeze(0)?.unsqueeze(0)?;
    x.broadcast_mul(&cos)? + rotate_half(x)?.broadcast_mul(&sin)?
}

/// T (seqlen)/H (num-heads)/D (head-dim) contiguous variant of rope embeddings.
#[derive(Debug, Clone)]
struct RotaryEmbThd;

impl hanzo_ml::CustomOp3 for RotaryEmbThd {
    /// A rotation is orthogonal: `dx = R(−θ) dy`, the same op with `sin` negated. `cos` and
    /// `sin` are position tables, not parameters, and get no gradient.
    fn bwd(
        &self,
        _arg: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let dx = rope_thd(&grad_res.contiguous()?, cos, &sin.neg()?)?;
        Ok((Some(dx), None, None))
    }

    fn name(&self) -> &'static str {
        "rotary-emb"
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
        fn inner<T: hanzo_ml::WithDType + num_traits::Float>(
            src: &[T],
            l_src: &Layout,
            cos: &[T],
            l_cos: &Layout,
            sin: &[T],
            l_sin: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match l_src.contiguous_offsets() {
                None => hanzo_ml::bail!("input src has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let cos = match l_cos.contiguous_offsets() {
                None => hanzo_ml::bail!("input cos has to be contiguous"),
                Some((o1, o2)) => &cos[o1..o2],
            };
            let sin = match l_sin.contiguous_offsets() {
                None => hanzo_ml::bail!("input sin has to be contiguous"),
                Some((o1, o2)) => &sin[o1..o2],
            };
            let (b, t, h, d) = l_src.shape().dims4()?;
            let unbatched_rope = l_cos.dims().len() == 3 && l_sin.dims().len() == 3;
            let el_count = b * h * t * d;
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(t * h * d)
                .zip(dst.par_chunks_mut(t * h * d))
                .enumerate()
                .for_each(|(b_i, (src, dst))| {
                    for i_t in 0..t {
                        for i_d in 0..d / 2 {
                            let i_cs = i_t * (d / 2) + i_d;
                            let i_cs = if unbatched_rope {
                                i_cs + b_i * t * d / 2
                            } else {
                                i_cs
                            };
                            for i_h in 0..h {
                                let i1 = i_t * h * d + i_h * d + i_d;
                                let i2 = i1 + d / 2;
                                dst[i1] = src[i1] * cos[i_cs] - src[i2] * sin[i_cs];
                                dst[i2] = src[i1] * sin[i_cs] + src[i2] * cos[i_cs];
                            }
                        }
                    }
                });
            let storage = hanzo_ml::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, (b, t, h, d).into()))
        }

        use hanzo_ml::backend::BackendStorage;
        use CpuStorage::{BF16, F16, F32, F64};
        match (s1, s2, s3) {
            (BF16(s1), BF16(s2), BF16(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F16(s1), F16(s2), F16(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F32(s1), F32(s2), F32(s3)) => inner(s1, l1, s2, l2, s3, l3),
            (F64(s1), F64(s2), F64(s3)) => inner(s1, l1, s2, l2, s3, l3),
            _ => hanzo_ml::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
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
        use hanzo_ml::cuda_backend::{kernel_name, kernels, WrapErr};
        use hanzo_ml::{CudaDevice, WithDType};

        fn inner<T: DeviceRepr + WithDType>(
            src: &CudaSlice<T>,
            l_src: &Layout,
            cos: &CudaSlice<T>,
            l_cos: &Layout,
            sin: &CudaSlice<T>,
            l_sin: &Layout,
            dev: &CudaDevice,
        ) -> Result<CudaSlice<T>> {
            let src = match l_src.contiguous_offsets() {
                None => hanzo_ml::bail!("src input has to be contiguous"),
                Some((o1, o2)) => src.slice(o1..o2),
            };
            let cos = match l_cos.contiguous_offsets() {
                None => hanzo_ml::bail!("cos input has to be contiguous"),
                Some((o1, o2)) => cos.slice(o1..o2),
            };
            let sin = match l_sin.contiguous_offsets() {
                None => hanzo_ml::bail!("sin input has to be contiguous"),
                Some((o1, o2)) => sin.slice(o1..o2),
            };
            let (b, t, h, d) = l_src.shape().dims4()?;
            let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
                (h * t * d) as u32
            } else {
                0u32
            };
            let el = b * h * t * d;
            let cfg = LaunchConfig::for_num_elems((el / 2) as u32);
            let func = dev.get_or_load_func(&kernel_name::<T>("rope_thd"), &kernels::REDUCE)?;
            // SAFETY: Set later by running the kernel.
            let dst = unsafe { dev.alloc::<T>(el)? };
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&cos);
            builder.arg(&sin);
            builder.arg(&dst);
            hanzo_ml::builder_arg!(builder, b as u32, t as u32, h as u32, d as u32, stride_b);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(dst)
        }

        use hanzo_ml::backend::BackendStorage;
        use hanzo_ml::cuda_backend::CudaStorageSlice::{BF16, F16, F32, F64};
        let dev = s1.device();
        let slice = match (&s1.slice, &s2.slice, &s3.slice) {
            (BF16(s1), BF16(s2), BF16(s3)) => BF16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F16(s1), F16(s2), F16(s3)) => F16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F32(s1), F32(s2), F32(s3)) => F32(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F64(s1), F64(s2), F64(s3)) => F64(inner(s1, l1, s2, l2, s3, l3, dev)?),
            _ => hanzo_ml::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        };
        let dst = hanzo_ml::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        src: &hanzo_ml::MetalStorage,
        l_src: &Layout,
        cos: &hanzo_ml::MetalStorage,
        l_cos: &Layout,
        sin: &hanzo_ml::MetalStorage,
        l_sin: &Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        use hanzo_ml::backend::BackendStorage;
        let device = src.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rope_thd");
        let kernels = device.kernels();
        if cos.dtype() != src.dtype() || sin.dtype() != src.dtype() {
            hanzo_ml::bail!(
                "dtype mismatch in rope {:?} {:?} {:?}",
                src.dtype(),
                cos.dtype(),
                sin.dtype()
            )
        }
        let name = match src.dtype() {
            hanzo_ml::DType::F32 => "rope_thd_f32",
            hanzo_ml::DType::F16 => "rope_thd_f16",
            hanzo_ml::DType::BF16 => "rope_thd_bf16",
            dtype => hanzo_ml::bail!("rope_thd is not implemented for {dtype:?}"),
        };
        let (b, t, h, d) = l_src.shape().dims4()?;
        let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
            h * t * d
        } else {
            0usize
        };
        let el = b * h * t * d;
        let output = device
            .new_buffer_builder()
            .with_size_for(el, src.dtype())
            .with_label("rope_thd")
            .build()?;
        hanzo_metal_kernels::call_rope_thd(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            b,
            t,
            h,
            d,
            stride_b,
            src.buffer(),
            l_src.start_offset() * src.dtype().size_in_bytes(),
            cos.buffer(),
            l_cos.start_offset() * cos.dtype().size_in_bytes(),
            sin.buffer(),
            l_sin.start_offset() * sin.dtype().size_in_bytes(),
            &output,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        let out = hanzo_ml::MetalStorage::new(output, device.clone(), el, src.dtype());
        Ok((out, l_src.shape().clone()))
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
        let out = s1.rope_thd(l1, s2, l2, s3, l3)?;
        Ok((out, l1.shape().clone()))
    }
}

pub fn rope_thd(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b_sz, seq_len, _n_head, n_embd) = xs.dims4()?;
    let (cos_seq_len, cos_n_embd) = rope_check_cs(cos, b_sz)?;
    let (sin_seq_len, sin_n_embd) = rope_check_cs(sin, b_sz)?;
    if cos_n_embd * 2 != n_embd
        || sin_n_embd * 2 != n_embd
        || seq_len > cos_seq_len
        || seq_len > sin_seq_len
    {
        hanzo_ml::bail!(
            "inconsistent last dim size in rope {:?} {:?} {:?}",
            xs.shape(),
            cos.shape(),
            sin.shape()
        )
    }
    if !xs.is_contiguous() {
        hanzo_ml::bail!("xs has to be contiguous in rope")
    }
    if !cos.is_contiguous() {
        hanzo_ml::bail!("cos has to be contiguous in rope")
    }
    if !sin.is_contiguous() {
        hanzo_ml::bail!("sin has to be contiguous in rope")
    }
    xs.apply_op3(cos, sin, RotaryEmbThd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::{DType, Device};

    fn rope_i_reference(
        src: &[f32],
        cos: &[f32],
        sin: &[f32],
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        per_batch_cs: bool,
    ) -> Vec<f32> {
        let hd = d / 2;
        let mut dst = vec![0f32; b * h * t * d];
        for b_i in 0..b {
            for h_i in 0..h {
                for t_i in 0..t {
                    for i_d in 0..hd {
                        let base = (((b_i * h + h_i) * t + t_i) * d) + 2 * i_d;
                        let cs_idx = if per_batch_cs {
                            (b_i * t + t_i) * hd + i_d
                        } else {
                            t_i * hd + i_d
                        };
                        let x0 = src[base];
                        let x1 = src[base + 1];
                        let c = cos[cs_idx];
                        let s = sin[cs_idx];
                        dst[base] = x0 * c - x1 * s;
                        dst[base + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }
        dst
    }

    #[test]
    fn rotary_emb_int_cpu_matches_reference_and_slow() -> Result<()> {
        let dev = Device::Cpu;
        for (b, h, t, d) in [(1, 4, 1, 16), (2, 3, 1, 8), (2, 4, 5, 16)] {
            let hd = d / 2;
            let src_v: Vec<f32> = (0..b * h * t * d)
                .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
                .collect();
            let cos2d_v: Vec<f32> = (0..(t + 2) * hd)
                .map(|i| (i as f32 * 0.19).cos())
                .collect();
            let sin2d_v: Vec<f32> = (0..(t + 2) * hd)
                .map(|i| (i as f32 * 0.19).sin())
                .collect();

            // Shared 2D cos/sin [t+2, d/2] (covers cos_seq_len > t)
            let want_2d = rope_i_reference(&src_v, &cos2d_v, &sin2d_v, b, h, t, d, false);
            for (dtype, tol) in [
                (DType::F32, 1e-6f32),
                (DType::F16, 5e-3f32),
                (DType::BF16, 3e-2f32),
            ] {
                let xs = Tensor::from_vec(src_v.clone(), (b, h, t, d), &dev)?.to_dtype(dtype)?;
                let cos =
                    Tensor::from_vec(cos2d_v.clone(), (t + 2, hd), &dev)?.to_dtype(dtype)?;
                let sin =
                    Tensor::from_vec(sin2d_v.clone(), (t + 2, hd), &dev)?.to_dtype(dtype)?;
                let got = rope_i(&xs, &cos, &sin)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let err = got
                    .iter()
                    .zip(&want_2d)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    err <= tol,
                    "rope_i 2D {dtype:?} ({b},{h},{t},{d}) max err {err} > {tol}"
                );
                if dtype == DType::F32 {
                    let slow = rope_i_slow(&xs, &cos, &sin)?.flatten_all()?.to_vec1::<f32>()?;
                    let slow_err = got
                        .iter()
                        .zip(&slow)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    assert!(
                        slow_err <= 1e-6,
                        "rope_i vs rope_i_slow ({b},{h},{t},{d}) max err {slow_err}"
                    );
                }
            }

            // Per-batch 3D cos/sin [b, t, d/2]
            let cos3d_v: Vec<f32> = (0..b * t * hd)
                .map(|i| (i as f32 * 0.23 + 0.1).cos())
                .collect();
            let sin3d_v: Vec<f32> = (0..b * t * hd)
                .map(|i| (i as f32 * 0.23 + 0.1).sin())
                .collect();
            let want_3d = rope_i_reference(&src_v, &cos3d_v, &sin3d_v, b, h, t, d, true);
            for (dtype, tol) in [
                (DType::F32, 1e-6f32),
                (DType::F16, 5e-3f32),
                (DType::BF16, 3e-2f32),
            ] {
                let xs = Tensor::from_vec(src_v.clone(), (b, h, t, d), &dev)?.to_dtype(dtype)?;
                let cos = Tensor::from_vec(cos3d_v.clone(), (b, t, hd), &dev)?.to_dtype(dtype)?;
                let sin = Tensor::from_vec(sin3d_v.clone(), (b, t, hd), &dev)?.to_dtype(dtype)?;
                let got = rope_i(&xs, &cos, &sin)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let err = got
                    .iter()
                    .zip(&want_3d)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    err <= tol,
                    "rope_i 3D {dtype:?} ({b},{h},{t},{d}) max err {err} > {tol}"
                );
            }
        }
        Ok(())
    }
}
