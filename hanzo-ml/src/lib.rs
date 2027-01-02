//! ML framework for Rust
//!
//! ```rust
//! use hanzo_ml::{Tensor, DType, Device};
//! # use hanzo_ml::Error;
//! # fn main() -> Result<(), Error>{
//!
//! let a = Tensor::arange(0f32, 6f32, &Device::Cpu)?.reshape((2, 3))?;
//! let b = Tensor::arange(0f32, 12f32, &Device::Cpu)?.reshape((3, 4))?;
//! let c = a.matmul(&b)?;
//!
//! # Ok(())}
//! ```
//!
//! ## Features
//!
//! - Simple syntax (looks and feels like PyTorch)
//! - CPU and Cuda backends (and M1 support)
//! - Enable serverless (CPU) small and fast deployments
//! - Model training
//! - Distributed computing (NCCL).
//! - Models out of the box (Llama, Whisper, Falcon, ...)
//!
//! ## FAQ
//!
//! - Why Hanzo?
//!
//! Hanzo stems from the need to reduce binary size in order to *enable serverless*
//! possible by making the whole engine smaller than PyTorch very large library volume
//!
//! And simply *removing Python* from production workloads.
//! Python can really add overhead in more complex workflows and the [GIL](https://www.backblaze.com/blog/the-python-gil-past-present-and-future/) is a notorious source of headaches.
//!
//! Rust is cool, and a lot of the HF ecosystem already has Rust crates [safetensors](https://github.com/huggingface/safetensors) and [tokenizers](https://github.com/huggingface/tokenizers)
//!
//! ## Other Crates
//!
//! Hanzo consists of a number of crates. This crate holds core the common data structures but you may wish
//! to look at the docs for the other crates which can be found here:
//!
//! - [hanzo-ml](https://docs.rs/hanzo-ml/). Core Datastructures and DataTypes.
//! - [hanzo-nn](https://docs.rs/hanzo-nn/). Building blocks for Neural Nets.
//! - [hanzo-datasets](https://docs.rs/hanzo-datasets/). Rust access to commonly used Datasets like MNIST.
//! - [hanzo-ml-examples](https://docs.rs/hanzo-ml-examples/). Examples of Hanzo in Use.
//! - [hanzo-onnx](https://docs.rs/hanzo-onnx/). Loading and using ONNX models.
//! - [hanzo-ml-pyo3](https://docs.rs/hanzo-ml-pyo3/). Access to Hanzo from Python.
//! - [hanzo-transformers](https://docs.rs/hanzo-transformers/). Hanzo implementation of many published transformer models.
//!

#[cfg(feature = "accelerate")]
mod accelerate;
pub mod backend;
pub mod backprop;
pub mod compute;
pub mod conv;
mod convert;
pub mod cpu;
pub mod cpu_backend;
#[cfg(feature = "cuda")]
pub mod cuda_backend;
mod custom_op;
mod device;
pub mod display;
pub(crate) mod dsl_graph_guard;
mod dtype;
pub mod dummy_cuda_backend;
pub mod dummy_dtype;
mod dummy_metal_backend;
pub mod dummy_vulkan_backend;
pub mod dummy_wgpu_backend;
pub mod error;
pub mod fattn_decode;
pub mod flash_attn;
pub mod fwht;
pub mod gdn;
mod hc_sinkhorn;
mod indexer;
pub mod layout;
#[cfg(feature = "metal")]
pub mod metal_backend;
pub(crate) mod metal_pool;
#[cfg(feature = "mkl")]
mod mkl;
pub mod model_delta;
pub mod nditer;
pub mod npy;
pub mod op;
pub mod pickle;
pub mod quantized;
pub mod resident;
#[cfg(feature = "rocm")]
pub mod rocm_backend;
pub(crate) mod rocm_pool;
pub mod safetensors;
pub mod scalar;
pub mod shape;
mod sort;
mod storage;
pub mod streaming;
mod strided_index;
mod tensor;
mod tensor_cat;
pub mod test_utils;
pub mod utils;
#[allow(unused_imports)]
pub(crate) use utils::{ml_env_os, ml_env_var};
pub mod act;
pub mod autograd_live;
pub mod dflash2_qsa;
mod dflash2_qsa_dispatch;
pub mod moe;
pub mod moe_grouped;
pub mod nullspace;
pub mod ple_ngram;
pub mod qsa;
pub mod ttt;
mod variable;
pub mod vision;
#[cfg(feature = "vulkan")]
pub mod vulkan_backend;
#[cfg(feature = "vulkan")]
pub mod vulkan_subgroup;
#[cfg(feature = "vulkan")]
mod vulkan_dsl_qsa;
#[cfg(feature = "wgpu")]
pub mod wgpu_backend;
pub mod zen;
pub mod zen6;
pub mod zen7;
pub mod zen8;

#[cfg(feature = "cudnn")]
pub use cuda_backend::cudnn;
#[cfg(feature = "cutile")]
pub use cuda_backend::cutile;

pub use cpu_backend::{CpuStorage, CpuStorageRef};
pub use custom_op::{
    CustomOp1, CustomOp2, CustomOp3, InplaceOp1, InplaceOp2, InplaceOp3, InplaceOpN,
};
pub use device::{Device, DeviceLocation, NdArray, Timer};
pub use dtype::{DType, DTypeParseError, FloatDType, IntDType, WithDType};
pub use dummy_dtype::{F4, F6E2M3, F6E3M2, F8E8M0};
pub use error::{Context, Error, Result};
pub use indexer::{IndexOp, TensorIndexer};
pub use layout::Layout;
pub use nditer::NdIter;
pub use shape::{Shape, D};
pub use storage::{Storage, StorageMutRef, StorageRef};
pub use streaming::{StreamTensor, StreamingBinOp, StreamingModule};
pub use strided_index::{StridedBlocks, StridedIndex};
pub use tensor::{Tensor, TensorId, WeakTensor};
pub use variable::Var;

#[cfg(feature = "cuda")]
pub use cuda_backend as cuda;

#[cfg(not(feature = "cuda"))]
pub use dummy_cuda_backend as cuda;

pub use cuda::{CudaDevice, CudaStorage};

#[cfg(feature = "metal")]
pub use metal_backend::{MetalDevice, MetalError, MetalGraphBatchGuard, MetalStorage};

#[cfg(not(feature = "metal"))]
pub use dummy_metal_backend::{MetalDevice, MetalError, MetalStorage};

#[cfg(feature = "rocm")]
pub use rocm_backend::{
    set_force_scalar_matvec, RocmDevice, RocmError, RocmQuantType, RocmStorage,
};

#[cfg(feature = "vulkan")]
pub use vulkan_backend as vulkan;

#[cfg(not(feature = "vulkan"))]
pub use dummy_vulkan_backend as vulkan;

pub use vulkan::{VulkanDevice, VulkanStorage};

#[cfg(feature = "vulkan")]
pub use vulkan::{PagedAttnArgs, ReshapeCacheArgs, VkGraph, VkGraphAttn};

// `wgpu_be` alias to avoid clashing with the `wgpu` crate name.
#[cfg(feature = "wgpu")]
pub use wgpu_backend as wgpu_be;

#[cfg(not(feature = "wgpu"))]
pub use dummy_wgpu_backend as wgpu_be;

pub use wgpu_be::{WgpuAdapterInfo, WgpuDevice, WgpuStorage};

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

pub trait ToUsize2 {
    fn to_usize2(self) -> (usize, usize);
}

impl ToUsize2 for usize {
    fn to_usize2(self) -> (usize, usize) {
        (self, self)
    }
}

impl ToUsize2 for (usize, usize) {
    fn to_usize2(self) -> (usize, usize) {
        self
    }
}

/// Defining a module with forward method using a single argument.
pub trait Module {
    fn forward(&self, xs: &Tensor) -> Result<Tensor>;
}

impl<T: Fn(&Tensor) -> Result<Tensor>> Module for T {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self(xs)
    }
}

impl<M: Module> Module for Option<&M> {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            None => Ok(xs.clone()),
            Some(m) => m.forward(xs),
        }
    }
}

/// A single forward method using a single tensor argument and a flag to
/// separate the training and evaluation behaviors.
pub trait ModuleT {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Result<Tensor>;
}

impl<M: Module> ModuleT for M {
    fn forward_t(&self, xs: &Tensor, _train: bool) -> Result<Tensor> {
        self.forward(xs)
    }
}
