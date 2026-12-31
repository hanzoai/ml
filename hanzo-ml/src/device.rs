use crate::backend::BackendDevice;
use crate::cpu_backend::CpuDevice;
use crate::{CpuStorage, DType, Result, Shape, Storage, WithDType};

/// A `DeviceLocation` represents a physical device whereas multiple `Device`
/// can live on the same location (typically for cuda devices).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum DeviceLocation {
    Cpu,
    Cuda {
        gpu_id: usize,
    },
    Metal {
        gpu_id: usize,
    },
    #[cfg(feature = "rocm")]
    Rocm {
        gpu_id: usize,
    },
    #[cfg(feature = "vulkan")]
    Vulkan {
        gpu_id: usize,
    },
    #[cfg(feature = "wgpu")]
    Wgpu {
        gpu_id: usize,
    },
}

/// Cpu, Cuda, or Metal
#[derive(Debug, Clone)]
pub enum Device {
    Cpu,
    Cuda(crate::CudaDevice),
    Metal(crate::MetalDevice),
    #[cfg(feature = "rocm")]
    Rocm(crate::RocmDevice),
    #[cfg(feature = "vulkan")]
    Vulkan(crate::VulkanDevice),
    #[cfg(feature = "wgpu")]
    Wgpu(crate::WgpuDevice),
}

pub trait NdArray {
    fn shape(&self) -> Result<Shape>;

    fn to_cpu_storage(&self) -> CpuStorage;
}

impl<S: WithDType> NdArray for S {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(&[*self])
    }
}

impl<S: WithDType, const N: usize> NdArray for &[S; N] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(self.as_slice())
    }
}

impl<S: WithDType> NdArray for &[S] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(self)
    }
}

impl<S: WithDType, const N: usize, const M: usize> NdArray for &[[S; N]; M] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((M, N)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage_owned(self.concat())
    }
}

impl<S: WithDType, const N1: usize, const N2: usize, const N3: usize> NdArray
    for &[[[S; N3]; N2]; N1]
{
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((N1, N2, N3)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage_owned(self.as_flattened().concat())
    }
}

impl<S: WithDType, const N1: usize, const N2: usize, const N3: usize, const N4: usize> NdArray
    for &[[[[S; N4]; N3]; N2]; N1]
{
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((N1, N2, N3, N4)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage_owned(self.as_flattened().as_flattened().concat())
    }
}

impl<S: WithDType> NdArray for Vec<S> {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(self.as_slice())
    }
}

impl<S: WithDType> NdArray for Vec<&[S]> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let n = self.len();
        let m = self[0].len();
        for v in self.iter() {
            if v.len() != m {
                crate::bail!("two elements have different len {m} {}", v.len())
            }
        }
        Ok(Shape::from((n, m)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let data = self.iter().copied().flatten().copied().collect::<Vec<_>>();
        S::to_cpu_storage_owned(data)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<S>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let n = self.len();
        let m = self[0].len();
        for v in self.iter() {
            if v.len() != m {
                crate::bail!("two elements have different len {m} {}", v.len())
            }
        }
        Ok(Shape::from((n, m)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let len: usize = self.iter().map(|v| v.len()).sum();
        let mut dst = Vec::with_capacity(len);
        for v in self.iter() {
            dst.extend(v.iter().copied());
        }
        S::to_cpu_storage_owned(dst)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<Vec<S>>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let shape0 = self[0].shape()?;
        let n = self.len();
        for v in self.iter() {
            let shape = v.shape()?;
            if shape != shape0 {
                crate::bail!("two elements have different shapes {shape:?} {shape0:?}")
            }
        }
        Ok(Shape::from([[n].as_slice(), shape0.dims()].concat()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        if self.is_empty() {
            return S::to_cpu_storage_owned(vec![]);
        }
        let len: usize = self
            .iter()
            .map(|v| v.iter().map(|v| v.len()).sum::<usize>())
            .sum();
        let mut dst = Vec::with_capacity(len);
        for v1 in self.iter() {
            for v2 in v1.iter() {
                dst.extend(v2.iter().copied());
            }
        }
        S::to_cpu_storage_owned(dst)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<Vec<Vec<S>>>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let shape0 = self[0].shape()?;
        let n = self.len();
        for v in self.iter() {
            let shape = v.shape()?;
            if shape != shape0 {
                crate::bail!("two elements have different shapes {shape:?} {shape0:?}")
            }
        }
        Ok(Shape::from([[n].as_slice(), shape0.dims()].concat()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let len: usize = self
            .iter()
            .map(|v| {
                v.iter()
                    .map(|v| v.iter().map(|v| v.len()).sum::<usize>())
                    .sum::<usize>()
            })
            .sum();
        let mut dst = Vec::with_capacity(len);
        for v1 in self.iter() {
            for v2 in v1.iter() {
                for v3 in v2.iter() {
                    dst.extend(v3.iter().copied());
                }
            }
        }
        S::to_cpu_storage_owned(dst)
    }
}

impl Device {
    pub fn new_cuda(ordinal: usize) -> Result<Self> {
        Ok(Self::Cuda(crate::CudaDevice::new(ordinal)?))
    }

    #[cfg(feature = "rocm")]
    pub fn new_rocm(ordinal: usize) -> Result<Self> {
        Ok(Self::Rocm(crate::RocmDevice::new(ordinal)?))
    }
    #[cfg(feature = "vulkan")]
    pub fn new_vulkan(ordinal: usize) -> Result<Self> {
        Ok(Self::Vulkan(crate::VulkanDevice::new(ordinal)?))
    }
    #[cfg(feature = "wgpu")]
    pub fn new_wgpu(ordinal: usize) -> Result<Self> {
        Ok(Self::Wgpu(crate::WgpuDevice::new(ordinal)?))
    }

    pub fn as_cuda_device(&self) -> Result<&crate::CudaDevice> {
        match self {
            Self::Cuda(d) => Ok(d),
            Self::Cpu => crate::bail!("expected a cuda device, got cpu"),
            Self::Metal(_) => crate::bail!("expected a cuda device, got Metal"),
            #[cfg(feature = "rocm")]
            Self::Rocm(_) => crate::bail!("expected a cuda device, got rocm"),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => crate::bail!("expected a cuda device, got vulkan"),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => crate::bail!("expected a cuda device, got wgpu"),
        }
    }

    pub fn as_metal_device(&self) -> Result<&crate::MetalDevice> {
        match self {
            Self::Cuda(_) => crate::bail!("expected a metal device, got cuda"),
            Self::Cpu => crate::bail!("expected a metal device, got cpu"),
            Self::Metal(d) => Ok(d),
            #[cfg(feature = "rocm")]
            Self::Rocm(_) => crate::bail!("expected a metal device, got rocm"),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => crate::bail!("expected a metal device, got vulkan"),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => crate::bail!("expected a metal device, got wgpu"),
        }
    }

    #[cfg(feature = "rocm")]
    pub fn as_rocm_device(&self) -> Result<&crate::RocmDevice> {
        match self {
            Self::Cuda(_) => crate::bail!("expected a rocm device, got cuda"),
            Self::Cpu => crate::bail!("expected a rocm device, got cpu"),
            Self::Metal(_) => crate::bail!("expected a rocm device, got Metal"),
            Self::Rocm(d) => Ok(d),
        }
    }
    #[cfg(feature = "vulkan")]
    pub fn as_vulkan_device(&self) -> Result<&crate::VulkanDevice> {
        match self {
            Self::Cuda(_) => crate::bail!("expected a vulkan device, got cuda"),
            Self::Cpu => crate::bail!("expected a vulkan device, got cpu"),
            Self::Metal(_) => crate::bail!("expected a vulkan device, got Metal"),
            Self::Vulkan(d) => Ok(d),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => crate::bail!("expected a vulkan device, got wgpu"),
        }
    }
    #[cfg(feature = "wgpu")]
    pub fn as_wgpu_device(&self) -> Result<&crate::WgpuDevice> {
        match self {
            Self::Cuda(_) => crate::bail!("expected a wgpu device, got cuda"),
            Self::Cpu => crate::bail!("expected a wgpu device, got cpu"),
            Self::Metal(_) => crate::bail!("expected a wgpu device, got Metal"),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => crate::bail!("expected a wgpu device, got vulkan"),
            Self::Wgpu(d) => Ok(d),
        }
    }

    pub fn new_cuda_with_stream(ordinal: usize) -> Result<Self> {
        Ok(Self::Cuda(crate::CudaDevice::new_with_stream(ordinal)?))
    }

    pub fn new_metal(ordinal: usize) -> Result<Self> {
        Ok(Self::Metal(crate::MetalDevice::new(ordinal)?))
    }

    /// Run `f` with device specific context.
    ///
    /// On CPU this installs hanzo's private rayon thread pool for the
    /// duration of `f`, keeping worker threads warm across the many short
    /// parallel sections in a model forward pass. Currently noop for other backends.
    pub fn with_context<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        match self {
            Self::Cpu => crate::utils::with_threadpool(f),
            _ => f(),
        }
    }

    pub fn set_seed(&self, seed: u64) -> Result<()> {
        match self {
            Self::Cpu => CpuDevice.set_seed(seed),
            Self::Cuda(c) => c.set_seed(seed),
            Self::Metal(m) => m.set_seed(seed),
            #[cfg(feature = "rocm")]
            Self::Rocm(r) => r.set_seed(seed),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.set_seed(seed),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(r) => r.set_seed(seed),
        }
    }

    pub fn get_current_seed(&self) -> Result<u64> {
        match self {
            Self::Cpu => CpuDevice.get_current_seed(),
            Self::Cuda(c) => c.get_current_seed(),
            Self::Metal(m) => m.get_current_seed(),
            #[cfg(feature = "rocm")]
            Self::Rocm(r) => r.get_current_seed(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.get_current_seed(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(r) => r.get_current_seed(),
        }
    }

    pub fn same_device(&self, rhs: &Self) -> bool {
        match (self, rhs) {
            (Self::Cpu, Self::Cpu) => true,
            (Self::Cuda(lhs), Self::Cuda(rhs)) => lhs.same_device(rhs),
            (Self::Metal(lhs), Self::Metal(rhs)) => lhs.same_device(rhs),
            #[cfg(feature = "rocm")]
            (Self::Rocm(lhs), Self::Rocm(rhs)) => lhs.same_device(rhs),
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(lhs), Self::Vulkan(rhs)) => lhs.same_device(rhs),
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(lhs), Self::Wgpu(rhs)) => lhs.same_device(rhs),
            _ => false,
        }
    }

    pub fn location(&self) -> DeviceLocation {
        match self {
            Self::Cpu => DeviceLocation::Cpu,
            Self::Cuda(device) => device.location(),
            Device::Metal(device) => device.location(),
            #[cfg(feature = "rocm")]
            Self::Rocm(device) => device.location(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(device) => device.location(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.location(),
        }
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self, Self::Cuda(_))
    }

    pub fn is_metal(&self) -> bool {
        matches!(self, Self::Metal(_))
    }

    pub fn is_rocm(&self) -> bool {
        #[cfg(feature = "rocm")]
        {
            matches!(self, Self::Rocm(_))
        }
        #[cfg(not(feature = "rocm"))]
        {
            false
        }
    }

    pub fn is_vulkan(&self) -> bool {
        #[cfg(feature = "vulkan")]
        {
            matches!(self, Self::Vulkan(_))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            false
        }
    }

    pub fn is_wgpu(&self) -> bool {
        #[cfg(feature = "wgpu")]
        {
            matches!(self, Self::Wgpu(_))
        }
        #[cfg(not(feature = "wgpu"))]
        {
            false
        }
    }

    pub fn supports_bf16(&self) -> bool {
        match self {
            Self::Cuda(_) | Self::Metal(_) => true,
            Self::Cpu => false,
            #[cfg(feature = "rocm")]
            Self::Rocm(_) => true,
            // Dozen/D3D12 Vulkan path on the 8060S has no native bf16; the
            // backend is f32/u32-only, so default away from bf16.
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => false,
            // wgpu/WGSL path on the GB10 computes in f32/u32; no native bf16.
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    /// Return `BF16` for devices that support it, otherwise default to `F32`.
    pub fn bf16_default_to_f32(&self) -> DType {
        if self.supports_bf16() {
            DType::BF16
        } else {
            DType::F32
        }
    }

    pub fn cuda_if_available(ordinal: usize) -> Result<Self> {
        if crate::utils::cuda_is_available() {
            Self::new_cuda(ordinal)
        } else {
            Ok(Self::Cpu)
        }
    }

    pub fn metal_if_available(ordinal: usize) -> Result<Self> {
        if crate::utils::metal_is_available() {
            Self::new_metal(ordinal)
        } else {
            Ok(Self::Cpu)
        }
    }

    pub(crate) fn rand_uniform_f64(
        &self,
        lo: f64,
        up: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                // TODO: Remove the special case if we start supporting generating f16/bf16 directly.
                if dtype == DType::F16 || dtype == DType::BF16 {
                    let storage = device.rand_uniform(shape, DType::F32, lo, up)?;
                    Storage::Cuda(storage).to_dtype(&crate::Layout::contiguous(shape), dtype)
                } else {
                    let storage = device.rand_uniform(shape, dtype, lo, up)?;
                    Ok(Storage::Cuda(storage))
                }
            }
            Device::Metal(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Metal(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Rocm(storage))
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Vulkan(storage))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Wgpu(storage))
            }
        }
    }

    pub(crate) fn rand_uniform<T: crate::FloatDType>(
        &self,
        lo: T,
        up: T,
        shape: &Shape,
    ) -> Result<Storage> {
        self.rand_uniform_f64(lo.to_f64(), up.to_f64(), shape, T::DTYPE)
    }

    pub(crate) fn rand_normal_f64(
        &self,
        mean: f64,
        std: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                // TODO: Remove the special case if we start supporting generating f16/bf16 directly.
                if dtype == DType::F16 || dtype == DType::BF16 {
                    let storage = device.rand_normal(shape, DType::F32, mean, std)?;
                    Storage::Cuda(storage).to_dtype(&crate::Layout::contiguous(shape), dtype)
                } else {
                    let storage = device.rand_normal(shape, dtype, mean, std)?;
                    Ok(Storage::Cuda(storage))
                }
            }
            Device::Metal(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Metal(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Rocm(storage))
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Vulkan(storage))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Wgpu(storage))
            }
        }
    }

    pub(crate) fn rand_normal<T: crate::FloatDType>(
        &self,
        mean: T,
        std: T,
        shape: &Shape,
    ) -> Result<Storage> {
        self.rand_normal_f64(mean.to_f64(), std.to_f64(), shape, T::DTYPE)
    }

    pub(crate) fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.zeros_impl(shape, dtype)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Metal(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Rocm(storage))
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Vulkan(storage))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Wgpu(storage))
            }
        }
    }

    pub(crate) unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.alloc_uninit(shape, dtype)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Metal(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Rocm(storage))
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Vulkan(storage))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Wgpu(storage))
            }
        }
    }

    pub(crate) fn storage_from_slice<D: WithDType>(&self, data: &[D]) -> Result<Storage> {
        match self {
            Device::Cpu => Ok(Storage::Cpu(data.to_cpu_storage())),
            Device::Cuda(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Metal(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Rocm(storage))
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Vulkan(storage))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Wgpu(storage))
            }
        }
    }

    pub(crate) fn storage<A: NdArray>(&self, array: A) -> Result<Storage> {
        match self {
            Device::Cpu => Ok(Storage::Cpu(array.to_cpu_storage())),
            Device::Cuda(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Metal(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Rocm(storage))
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Vulkan(storage))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Wgpu(storage))
            }
        }
    }

    pub(crate) fn storage_owned<S: WithDType>(&self, data: Vec<S>) -> Result<Storage> {
        match self {
            Device::Cpu => Ok(Storage::Cpu(S::to_cpu_storage_owned(data))),
            Device::Cuda(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Metal(storage))
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Rocm(storage))
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Vulkan(storage))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Wgpu(storage))
            }
        }
    }

    /// Return memory the backend holds idle for reuse. A burst of work with large temporaries
    /// (a prefill) calls it when done; it may synchronize the device, so not inside a forward.
    pub fn trim(&self) {
        #[cfg(feature = "metal")]
        if let Self::Metal(d) = self {
            let _ = d.clear_buffer_cache();
        }
        #[cfg(feature = "rocm")]
        if let Self::Rocm(d) = self {
            d.trim();
        }
        // a flush that fails here fails the device's next operation too, which reports it
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(d) = self {
            let _ = d.trim();
        }
    }

    /// Synchronize pending GPU work (on Metal) and release all unreferenced cached
    /// buffers back to the OS. No-op on CPU/CUDA and other backends without a Metal
    /// buffer cache.
    pub fn clear_buffer_cache(&self) -> Result<()> {
        match self {
            Self::Metal(d) => d.clear_buffer_cache(),
            _ => Ok(()),
        }
    }

    /// A timer of this device's stream, where the backend has one.
    pub fn timer(&self) -> Result<Option<Timer>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => Ok(Some(Timer::Cuda(d.timer()?))),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => Ok(Some(Timer::Rocm(d.timer()?))),
            _ => Ok(None),
        }
    }

    /// Kernel dispatches, and command buffers (Metal) or graph launches (CUDA), so far.
    pub fn counts(&self) -> Option<(u64, u64)> {
        match self {
            Self::Cuda(d) => Some(d.counts()),
            Self::Metal(d) => Some(d.counts()),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => Some(d.counts()),
            _ => None,
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        match self {
            Self::Cpu => Ok(()),
            Self::Cuda(d) => d.synchronize(),
            Self::Metal(d) => d.synchronize(),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d.synchronize(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(d) => d.synchronize(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => d.synchronize(),
        }
    }
}

/// Device events around work on a device's stream.
#[allow(clippy::large_enum_variant)]
pub enum Timer {
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda_backend::Timer),
    #[cfg(feature = "rocm")]
    Rocm(crate::rocm_backend::Timer),
}

impl Timer {
    pub fn start(&self) -> Result<()> {
        match *self {
            #[cfg(feature = "cuda")]
            Timer::Cuda(ref t) => t.start(),
            #[cfg(feature = "rocm")]
            Timer::Rocm(ref t) => t.start(),
        }
    }

    pub fn stop(&self) -> Result<()> {
        match *self {
            #[cfg(feature = "cuda")]
            Timer::Cuda(ref t) => t.stop(),
            #[cfg(feature = "rocm")]
            Timer::Rocm(ref t) => t.stop(),
        }
    }

    /// Milliseconds from start to stop, waiting for stop.
    pub fn elapsed(&self) -> Result<f32> {
        match *self {
            #[cfg(feature = "cuda")]
            Timer::Cuda(ref t) => t.elapsed(),
            #[cfg(feature = "rocm")]
            Timer::Rocm(ref t) => t.elapsed(),
        }
    }
}
