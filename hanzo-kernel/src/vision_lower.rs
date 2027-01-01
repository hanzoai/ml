//! Cross-backend offline DSL lowering & verification for Vision Transformer (ViT) kernels.
//!
//! Compiles the three canonical ViT DSL kernels in [`crate::vision`] (`vision_mrope_qk`,
//! `vision_patch_merge_norm_blk`, `vision_varlen_sdpa_blk`) through CubeCL's real dialect
//! compilers:
//! - **CUDA C++** (`CppCompiler<CudaDialect<CudaWmmaCompiler>>`) — offline on any host.
//! - **ROCm / HIP C++** (`OfflineHipCompiler` / `HipDialect<WmmaIntrinsicCompiler>`) — offline on
//!   any host (RDNA3, RDNA4, CDNA, GFX1151).
//! - **Metal MSL** (`MslCompiler` / `MslDialect`, under `--features metal`) — offline & live on
//!   Apple Silicon.
//! - **Vulkan SPIR-V / WGPU DX12 / WebGPU / Intel Arc / Console RDNA2 / CPU**: full
//!   [`TargetProfile`] schedule validation, shared-memory ceiling audits (`<= 32 KiB` / `<= 16 KiB`),
//!   and live `WgpuRuntime` / `CpuRuntime` execution parity tests.

use crate::gen::canonicalize;
use crate::offline_hip::{compile_hip_definition, elem_entry_suffix, new_hip_builder};
use crate::prelude::*;
use crate::target::{LaunchSpec, LaunchValidationError, TargetProfile};
use crate::vision::{
    vision_mrope_qk, vision_mrope_qk_spec, vision_patch_merge_norm_blk,
    vision_patch_merge_norm_blk_spec, vision_varlen_sdpa_blk, vision_varlen_sdpa_blk_spec,
};
use cubecl::ir::features::Plane;
use cubecl::ir::{
    DeviceProperties, ElemType, HardwareProperties, MemoryDeviceProperties, StorageType,
    TargetProperties, UIntKind, VectorSize,
};
use cubecl::server::ExecutionMode;
use cubecl::Compiler;
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::cuda::mma::CudaWmmaCompiler;
use cubecl_cpp::cuda::CudaDialect;
use cubecl_cpp::hip::arch::AMDArchitecture;
use cubecl_cpp::register_supported_types;
use cubecl_cpp::shared::{CompilationOptions, CppCompiler, CppSupportedFeatures};

/// Offline CUDA C++ compiler matching CubeCL's CUDA runtime dialect.
pub type OfflineCudaCompiler = CppCompiler<CudaDialect<CudaWmmaCompiler>>;

/// Build generic CUDA SM80/SM90 `DeviceProperties` for offline DSL lowering.
pub fn cuda_device_properties() -> DeviceProperties {
    let mem = MemoryDeviceProperties {
        max_page_size: 4 * 1024 * 1024 * 1024,
        alignment: 32,
    };
    let topology = HardwareProperties {
        load_width: 128,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 1024,
        max_shared_memory_size: 48 * 1024,
        max_cube_count: (i32::MAX as u32, u16::MAX as u32, u16::MAX as u32),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 64),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: Some(16),
        num_cpu_cores: None,
        max_vector_size: VectorSize::MAX,
    };
    let mut props = DeviceProperties::new(
        Default::default(),
        mem,
        topology,
        cubecl::profile::TimingMethod::System,
    );
    register_supported_types(&mut props);
    props.features.memory_reinterpret = true;
    props.features.alignment = true;
    props.features.plane.insert(Plane::Ops);
    props.features.plane.insert(Plane::NonUniformControlFlow);
    props
}

pub(crate) fn new_cuda_builder() -> KernelBuilder {
    let props = cuda_device_properties();
    let mut builder = KernelBuilder::default();
    builder.runtime_properties(TargetProperties::default());
    builder.device_properties(&props);
    AddressType::U32.register(&mut builder.scope);
    builder
}

pub(crate) fn compile_cuda_definition(
    def: KernelDefinition,
    _arch: &CudaArchitecture,
) -> Result<String, String> {
    let opts = CompilationOptions {
        warp_size: 32,
        supports_features: CppSupportedFeatures {
            fast_math: true,
            ..Default::default()
        },
    };
    let mut compiler = OfflineCudaCompiler::default();
    let repr = compiler
        .compile(
            def,
            &opts,
            ExecutionMode::Unchecked,
            StorageType::Scalar(ElemType::UInt(UIntKind::U32)),
        )
        .map_err(|e| format!("CudaCompiler::compile failed: {e:?}"))?;
    Ok(canonicalize(&repr.to_string()))
}

#[cfg(feature = "metal")]
fn metal_device_properties() -> DeviceProperties {
    let mem = MemoryDeviceProperties {
        max_page_size: 4 * 1024 * 1024 * 1024,
        alignment: 32,
    };
    let topology = HardwareProperties {
        load_width: 128,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 31,
        max_shared_memory_size: 32 * 1024,
        max_cube_count: (i32::MAX as u32, u16::MAX as u32, u16::MAX as u32),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 64),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: Some(8),
        num_cpu_cores: None,
        max_vector_size: VectorSize::MAX,
    };
    let mut props = DeviceProperties::new(
        Default::default(),
        mem,
        topology,
        cubecl::profile::TimingMethod::System,
    );
    register_supported_types(&mut props);
    props.features.memory_reinterpret = true;
    props.features.alignment = true;
    props.features.plane.insert(Plane::Ops);
    props.features.plane.insert(Plane::NonUniformControlFlow);
    props
}

#[cfg(feature = "metal")]
pub(crate) fn new_metal_builder() -> KernelBuilder {
    let props = metal_device_properties();
    let mut builder = KernelBuilder::default();
    builder.runtime_properties(TargetProperties::default());
    builder.device_properties(&props);
    AddressType::U32.register(&mut builder.scope);
    builder
}

#[cfg(feature = "metal")]
pub(crate) fn compile_metal_definition(def: KernelDefinition) -> Result<String, String> {
    let opts = CompilationOptions {
        warp_size: 32,
        supports_features: CppSupportedFeatures {
            fast_math: true,
            ..Default::default()
        },
    };
    let mut compiler = cubecl_cpp::MslCompiler::default();
    let repr = compiler
        .compile(
            def,
            &opts,
            ExecutionMode::Unchecked,
            StorageType::Scalar(ElemType::UInt(UIntKind::U32)),
        )
        .map_err(|e| format!("MslCompiler::compile failed: {e:?}"))?;
    Ok(canonicalize(&repr.to_string()))
}

fn build_vision_mrope_qk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    block: u32,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let q = builder.input_array(ty_f).into();
    let k = builder.input_array(ty_f).into();
    let cos = builder.input_array(ty_f).into();
    let sin = builder.input_array(ty_f).into();
    let q_out = builder.output_array(ty_f).into();
    let k_out = builder.output_array(ty_f).into();
    let meta = builder.input_array(ty_u32).into();
    vision_mrope_qk::expand::<F>(&mut builder.scope, q, k, cos, sin, q_out, k_out, meta);
    let entry = format!("vision_mrope_qk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(block))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_vision_patch_merge_norm_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    nt: usize,
    tgt: Target,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let x = builder.input_array(ty_f).into();
    let gamma = builder.input_array(ty_f).into();
    let beta = builder.input_array(ty_f).into();
    let out = builder.output_array(ty_f).into();
    let eps = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_patch_merge_norm_blk::expand::<F>(
        &mut builder.scope,
        x,
        gamma,
        beta,
        out,
        eps,
        meta,
        nt,
        tgt,
    );
    let entry = format!("vision_patch_merge_norm_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

fn build_vision_varlen_sdpa_blk_def<F: Float + CubeElement>(
    mut builder: KernelBuilder,
    max_d: usize,
    nt: usize,
) -> KernelDefinition {
    let ty_f = F::as_type(&builder.scope);
    let ty_f32 = f32::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let q = builder.input_array(ty_f).into();
    let k = builder.input_array(ty_f).into();
    let v = builder.input_array(ty_f).into();
    let cu = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let scale = builder.input_array(ty_f32).into();
    let meta = builder.input_array(ty_u32).into();
    vision_varlen_sdpa_blk::expand::<F>(
        &mut builder.scope,
        q,
        k,
        v,
        cu,
        out,
        scale,
        meta,
        max_d,
        nt,
    );
    let entry = format!("vision_varlen_sdpa_blk_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(nt as u32))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    builder.build(settings)
}

/// Lower the three ViT DSL kernels to canonical CUDA C++ source (`sm_80`+).
pub fn lower_vision_cuda<F: Float + CubeElement>(
    max_d: usize,
    sdpa_nt: usize,
    norm_nt: usize,
) -> Result<VisionLoweredBundle, String> {
    let arch = CudaArchitecture { version: 80 };
    let mrope = compile_cuda_definition(
        build_vision_mrope_qk_def::<F>(new_cuda_builder(), 64),
        &arch,
    )?;
    let patch_merge = compile_cuda_definition(
        build_vision_patch_merge_norm_blk_def::<F>(new_cuda_builder(), norm_nt, Target::Cuda),
        &arch,
    )?;
    let varlen_sdpa = compile_cuda_definition(
        build_vision_varlen_sdpa_blk_def::<F>(new_cuda_builder(), max_d, sdpa_nt),
        &arch,
    )?;
    Ok(VisionLoweredBundle {
        mrope_qk: mrope,
        patch_merge_norm: patch_merge,
        varlen_sdpa,
    })
}

/// Lower the three ViT DSL kernels to canonical ROCm / HIP C++ source (`arch`: RDNA3/4/CDNA/GFX1151).
pub fn lower_vision_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
    max_d: usize,
    sdpa_nt: usize,
    norm_nt: usize,
) -> Result<VisionLoweredBundle, String> {
    let mrope = compile_hip_definition(
        build_vision_mrope_qk_def::<F>(new_hip_builder(arch), 64),
        arch,
    )?;
    let patch_merge = compile_hip_definition(
        build_vision_patch_merge_norm_blk_def::<F>(new_hip_builder(arch), norm_nt, Target::Rocm),
        arch,
    )?;
    let varlen_sdpa = compile_hip_definition(
        build_vision_varlen_sdpa_blk_def::<F>(new_hip_builder(arch), max_d, sdpa_nt),
        arch,
    )?;
    Ok(VisionLoweredBundle {
        mrope_qk: mrope,
        patch_merge_norm: patch_merge,
        varlen_sdpa,
    })
}

/// Lower the three ViT DSL kernels to canonical Apple Metal MSL source (`--features metal`).
#[cfg(feature = "metal")]
pub fn lower_vision_metal<F: Float + CubeElement>(
    max_d: usize,
    sdpa_nt: usize,
    norm_nt: usize,
) -> Result<VisionLoweredBundle, String> {
    let mrope = compile_metal_definition(build_vision_mrope_qk_def::<F>(new_metal_builder(), 128))?;
    let patch_merge = compile_metal_definition(build_vision_patch_merge_norm_blk_def::<F>(
        new_metal_builder(),
        norm_nt,
        Target::Metal,
    ))?;
    let varlen_sdpa = compile_metal_definition(build_vision_varlen_sdpa_blk_def::<F>(
        new_metal_builder(),
        max_d,
        sdpa_nt,
    ))?;
    Ok(VisionLoweredBundle {
        mrope_qk: mrope,
        patch_merge_norm: patch_merge,
        varlen_sdpa,
    })
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
pub(crate) fn new_wgsl_builder() -> KernelBuilder {
    let mem = MemoryDeviceProperties {
        max_page_size: 256 * 1024 * 1024,
        alignment: 32,
    };
    let topology = HardwareProperties {
        load_width: 128,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 8,
        max_shared_memory_size: 32 * 1024,
        max_cube_count: (65535, 65535, 65535),
        max_units_per_cube: 256,
        max_cube_dim: (256, 256, 64),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        max_vector_size: VectorSize::MAX,
    };
    let mut props = DeviceProperties::new(
        Default::default(),
        mem,
        topology,
        cubecl::profile::TimingMethod::System,
    );
    register_supported_types(&mut props);
    let mut b = KernelBuilder::default();
    b.runtime_properties(TargetProperties::default());
    b.device_properties(&props);
    AddressType::U32.register(&mut b.scope);
    b
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
pub(crate) fn compile_wgsl_definition(def: KernelDefinition) -> Result<String, String> {
    use cubecl::wgpu::WgslCompiler;
    let mut compiler = WgslCompiler::default();
    let repr = compiler
        .compile(
            def,
            &Default::default(),
            ExecutionMode::Unchecked,
            StorageType::Scalar(ElemType::UInt(UIntKind::U32)),
        )
        .map_err(|e| format!("WgslCompiler::compile failed: {e:?}"))?;
    Ok(canonicalize(&repr.to_string()))
}

/// Lower the three ViT DSL kernels to canonical WGSL source (`--features wgpu` / `--features metal`).
#[cfg(any(feature = "wgpu", feature = "metal"))]
pub fn lower_vision_wgsl<F: Float + CubeElement>(
    max_d: usize,
    sdpa_nt: usize,
    norm_nt: usize,
) -> Result<VisionLoweredBundle, String> {
    let mrope = compile_wgsl_definition(build_vision_mrope_qk_def::<F>(new_wgsl_builder(), 64))?;
    let patch_merge = compile_wgsl_definition(build_vision_patch_merge_norm_blk_def::<F>(
        new_wgsl_builder(),
        norm_nt,
        Target::WebGpu,
    ))?;
    let varlen_sdpa = compile_wgsl_definition(build_vision_varlen_sdpa_blk_def::<F>(
        new_wgsl_builder(),
        max_d,
        sdpa_nt,
    ))?;
    Ok(VisionLoweredBundle {
        mrope_qk: mrope,
        patch_merge_norm: patch_merge,
        varlen_sdpa,
    })
}

/// Canonical registry of all 18 hardware/API [`TargetProfile`]s supported by `hanzo-kernel`.
pub fn all_target_profiles() -> [TargetProfile; 18] {
    [
        TargetProfile::cuda(),
        TargetProfile::rocm_rdna3(),
        TargetProfile::rocm_rdna4(),
        TargetProfile::rocm_cdna(),
        TargetProfile::rocm_gfx1151(),
        TargetProfile::vulkan_spirv(),
        TargetProfile::vulkan_radv(),
        TargetProfile::vulkan_intel_arc(),
        TargetProfile::vulkan_console_ps5(),
        TargetProfile::wgpu_dx12_xbox(),
        TargetProfile::wgpu_dx12_desktop(),
        TargetProfile::wgpu_webgpu(),
        TargetProfile::wgpu_webgpu_min_spec(),
        TargetProfile::metal_apple_silicon(),
        TargetProfile::cpu_host(),
        TargetProfile::cpu_avx512(),
        TargetProfile::cpu_avx2(),
        TargetProfile::cpu_neon(),
    ]
}

/// Process-wide mutex serializing live Metal GPU microbenchmarks across parallel `cargo test` threads.
#[cfg(all(test, feature = "metal"))]
pub(crate) static METAL_BENCH_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Lowered backend source bundle for the three ViT DSL kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionLoweredBundle {
    pub mrope_qk: String,
    pub patch_merge_norm: String,
    pub varlen_sdpa: String,
}

/// Target-validated launch schedule for all three ViT DSL kernels on a [`TargetProfile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionTargetPlan {
    pub mrope_spec: LaunchSpec,
    pub patch_merge_spec: LaunchSpec,
    pub varlen_sdpa_spec: LaunchSpec,
}

/// Compute and validate the optimal ViT launch plan for any [`TargetProfile`] (CUDA, ROCm,
/// Vulkan SPIR-V, Intel Arc, Console PS5/Xbox, DX12, WebGPU, Metal, CPU).
pub fn plan_vision_for_profile(
    profile: &TargetProfile,
) -> Result<VisionTargetPlan, LaunchValidationError> {
    let rope_block = profile.recommended_rope_block();
    let norm_nt = profile.recommended_norm_nt(128);
    let sdpa_nt = profile.recommended_sdpa_blk_nt(128);

    let mrope_spec = vision_mrope_qk_spec(rope_block);
    let patch_merge_spec = vision_patch_merge_norm_blk_spec(norm_nt);
    let varlen_sdpa_spec = vision_varlen_sdpa_blk_spec(sdpa_nt);

    profile.validate_launch(&mrope_spec)?;
    profile.validate_launch(&patch_merge_spec)?;
    profile.validate_launch(&varlen_sdpa_spec)?;

    Ok(VisionTargetPlan {
        mrope_spec,
        patch_merge_spec,
        varlen_sdpa_spec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::CONSERVATIVE_SHARED_MEM_BYTES;
    use crate::vision::{
        try_vision_mrope_qk_run, try_vision_patch_merge_norm_run, try_vision_varlen_sdpa_run,
        vision_mrope_qk_ref, vision_patch_merge_norm_ref, vision_varlen_sdpa_ref, VisionGridThw,
        VisionMRoPEConfig,
    };

    fn seeded(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 2000) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn all_target_profiles_plan_and_validate_vit_kernels() {
        let profiles = all_target_profiles();

        for p in &profiles {
            let plan = plan_vision_for_profile(p).unwrap_or_else(|e| {
                panic!("ViT plan failed for {:?} ({:?}): {e}", p.api, p.device_class)
            });
            let delta_plan = crate::vision_delta::plan_vision_delta_for_profile(p).unwrap_or_else(
                |e| panic!("Vision delta plan failed for {:?} ({:?}): {e}", p.api, p.device_class),
            );
            assert!(
                plan.patch_merge_spec.shared_bytes <= p.memory.safe_shared_memory_bytes,
                "patch_merge shared bytes exceeded on {:?}",
                p.device_class
            );
            assert!(
                delta_plan.delta_gather_merge_spec.shared_bytes
                    <= p.memory.safe_shared_memory_bytes,
                "delta_gather_merge shared bytes exceeded on {:?}",
                p.device_class
            );
            assert!(
                plan.varlen_sdpa_spec.shared_bytes <= p.memory.safe_shared_memory_bytes,
                "varlen_sdpa shared bytes exceeded on {:?}",
                p.device_class
            );
            if matches!(p.target, Target::Vulkan | Target::WebGpu | Target::Metal) {
                assert!(plan.varlen_sdpa_spec.shared_bytes <= CONSERVATIVE_SHARED_MEM_BYTES);
            }
        }
    }

    #[test]
    fn offline_cuda_and_hip_lowering_smoke() {
        let cuda_f32 = lower_vision_cuda::<f32>(128, 128, 128).expect("cuda f32");
        assert!(cuda_f32.mrope_qk.contains("#include <cuda_runtime.h>"));
        assert!(cuda_f32.mrope_qk.contains("vision_mrope_qk_f_f32"));
        assert!(cuda_f32
            .patch_merge_norm
            .contains("vision_patch_merge_norm_blk_f_f32"));
        assert!(cuda_f32
            .varlen_sdpa
            .contains("vision_varlen_sdpa_blk_f_f32"));

        for arch in [AMDArchitecture::GFX11, AMDArchitecture::GFX12] {
            let hip_f32 = lower_vision_hip::<f32>(&arch, 128, 128, 128).expect("hip f32");
            assert!(hip_f32.mrope_qk.contains("#include <hip/hip_runtime.h>"));
            assert!(hip_f32.mrope_qk.contains("vision_mrope_qk_f_f32"));
            assert!(hip_f32
                .patch_merge_norm
                .contains("vision_patch_merge_norm_blk_f_f32"));
            assert!(hip_f32
                .patch_merge_norm
                .contains("__shfl_xor("));
            assert!(hip_f32
                .varlen_sdpa
                .contains("vision_varlen_sdpa_blk_f_f32"));
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn offline_metal_msl_lowering_smoke() {
        let msl = lower_vision_metal::<f32>(128, 128, 128).expect("metal msl f32");
        assert!(msl.mrope_qk.contains("[[kernel]]"));
        assert!(msl.mrope_qk.contains("vision_mrope_qk_f_f32"));
        assert!(msl
            .patch_merge_norm
            .contains("vision_patch_merge_norm_blk_f_f32"));
        assert!(msl.patch_merge_norm.contains("simd_sum("));
        assert!(msl.varlen_sdpa.contains("vision_varlen_sdpa_blk_f_f32"));

        let dsl_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../hanzo-ml/src/metal/dsl");
        let artifacts = [
            ("vision_mrope_qk_f32.metal", &msl.mrope_qk),
            ("vision_patch_merge_norm_blk_f32.metal", &msl.patch_merge_norm),
            ("vision_varlen_sdpa_blk_f32.metal", &msl.varlen_sdpa),
        ];
        if std::env::var("ML_WRITE_VISION_DSL").as_deref() == Ok("1") {
            for (name, src) in &artifacts {
                std::fs::write(dsl_dir.join(name), src).expect("write vision metal dsl");
            }
        }
        for (name, src) in &artifacts {
            let committed = std::fs::read_to_string(dsl_dir.join(name))
                .unwrap_or_else(|e| panic!("missing {name}: {e}"));
            assert_eq!(
                committed.replace("\r\n", "\n"),
                src.replace("\r\n", "\n"),
                "Metal DSL drift in {name}"
            );
        }
    }

    #[cfg(any(feature = "wgpu", feature = "metal"))]
    #[test]
    fn offline_wgsl_lowering_smoke() {
        let wgsl = lower_vision_wgsl::<f32>(128, 64, 64).expect("wgsl f32");
        assert!(wgsl.mrope_qk.contains("@compute"));
        assert!(wgsl.mrope_qk.contains("vision_mrope_qk_f_f32"));
        assert!(wgsl.patch_merge_norm.contains("@compute"));
        assert!(wgsl
            .patch_merge_norm
            .contains("vision_patch_merge_norm_blk_f_f32"));
        assert!(wgsl.varlen_sdpa.contains("@compute"));
        assert!(wgsl.varlen_sdpa.contains("vision_varlen_sdpa_blk_f_f32"));
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn vision_dsl_kernels_cpu_parity_multi_resolution() {
        use cubecl::cpu::{CpuDevice, CpuRuntime};
        let c = CpuRuntime::client(&CpuDevice::default());

        // Test 3D Interleaved M-RoPE [11, 11, 10] (head_dim=64) on multi-frame 640x360 grid
        // (downsampled patch grid representing 4 frames of 6x10 patches = 240 tokens, fast in debug).
        let grids = [
            VisionGridThw::new(4, 6, 10),
            VisionGridThw::new(1, 8, 14),
        ];
        let cfg = VisionMRoPEConfig::mrope_3d_interleaved(64, [11, 11, 10], 2, 10000.0);
        let tables = cfg.build_tables(&grids);
        assert_eq!(tables.total_tokens, 4 * 60 + 112);
        assert_eq!(tables.cu_seqlens, vec![0, 60, 120, 180, 240, 352]);

        let (nq, nkv, d) = (8usize, 4usize, 64usize);
        let q = seeded(tables.total_tokens * nq * d, 0x1111_2222);
        let k = seeded(tables.total_tokens * nkv * d, 0x3333_4444);
        let v = seeded(tables.total_tokens * nkv * d, 0x5555_6666);

        for interleaved_pairs in [false, true] {
            let (got_q, got_k) = try_vision_mrope_qk_run::<CpuRuntime>(
                &c,
                &q,
                &k,
                &tables.cos,
                &tables.sin,
                tables.total_tokens,
                nq,
                nkv,
                d,
                interleaved_pairs,
            )
            .expect("mrope cpu");
            let (ref_q, ref_k) = vision_mrope_qk_ref(
                &q,
                &k,
                &tables.cos,
                &tables.sin,
                tables.total_tokens,
                nq,
                nkv,
                d,
                interleaved_pairs,
            );
            assert!(max_abs_diff(&got_q, &ref_q) <= 1e-5);
            assert!(max_abs_diff(&got_k, &ref_k) <= 1e-5);
        }

        // Packed cu_seqlens Vision SDPA parity (GQA 8/4, bidirectional + causal)
        let scale = 1.0f32 / (d as f32).sqrt();
        for causal in [false, true] {
            let got = try_vision_varlen_sdpa_run::<CpuRuntime>(
                &c,
                &q,
                &k,
                &v,
                &tables.cu_seqlens,
                tables.total_tokens,
                nq,
                nkv,
                d,
                scale,
                causal,
            )
            .expect("varlen sdpa cpu");
            let want = vision_varlen_sdpa_ref(
                &q,
                &k,
                &v,
                &tables.cu_seqlens,
                tables.total_tokens,
                nq,
                nkv,
                d,
                scale,
                causal,
            );
            assert!(
                max_abs_diff(&got, &want) <= 1e-4,
                "varlen sdpa causal={causal} max diff {}",
                max_abs_diff(&got, &want)
            );
        }

        // Spatial PatchMerger (2x2 fold + LayerNorm) parity: raster & pre-shuffled, pre & post norm
        let pm_grid = VisionGridThw::new(2, 6, 10);
        let pm_d = 48usize;
        let x = seeded(pm_grid.tokens() * pm_d, 0x7777_8888);
        for postshuffle in [false, true] {
            let norm_d = if postshuffle { pm_d * 4 } else { pm_d };
            let gamma = seeded(norm_d, 0x9999_AAAA);
            let beta = seeded(norm_d, 0xBBBB_CCCC);
            for raster in [true, false] {
                let got = try_vision_patch_merge_norm_run::<CpuRuntime>(
                    &c,
                    &x,
                    &gamma,
                    &beta,
                    pm_grid,
                    pm_d,
                    2,
                    raster,
                    postshuffle,
                    1e-6,
                )
                .expect("patch merge cpu");
                let want = vision_patch_merge_norm_ref(
                    &x,
                    &gamma,
                    &beta,
                    pm_grid,
                    pm_d,
                    2,
                    raster,
                    postshuffle,
                    1e-6,
                );
                assert!(
                    max_abs_diff(&got, &want) <= 1e-4,
                    "patch merge raster={raster} postshuffle={postshuffle} diff {}",
                    max_abs_diff(&got, &want)
                );
            }
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn vision_dsl_kernels_metal_parity() {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let c = WgpuRuntime::client(&WgpuDevice::default());

        let grids = [
            VisionGridThw::new(2, 8, 12),
            VisionGridThw::new(1, 6, 10),
        ];
        let cfg = VisionMRoPEConfig::mrope_3d_interleaved(64, [11, 11, 10], 2, 10000.0);
        let tables = cfg.build_tables(&grids);
        let (nq, nkv, d) = (8usize, 4usize, 64usize);
        let q = seeded(tables.total_tokens * nq * d, 0x1020_3040);
        let k = seeded(tables.total_tokens * nkv * d, 0x5060_7080);
        let v = seeded(tables.total_tokens * nkv * d, 0x90A0_B0C0);

        let (got_q, got_k) = try_vision_mrope_qk_run::<WgpuRuntime>(
            &c,
            &q,
            &k,
            &tables.cos,
            &tables.sin,
            tables.total_tokens,
            nq,
            nkv,
            d,
            false,
        )
        .expect("mrope metal");
        let (ref_q, ref_k) = vision_mrope_qk_ref(
            &q,
            &k,
            &tables.cos,
            &tables.sin,
            tables.total_tokens,
            nq,
            nkv,
            d,
            false,
        );
        assert!(max_abs_diff(&got_q, &ref_q) <= 1e-4);
        assert!(max_abs_diff(&got_k, &ref_k) <= 1e-4);

        let scale = 1.0f32 / (d as f32).sqrt();
        let got_sdpa = try_vision_varlen_sdpa_run::<WgpuRuntime>(
            &c,
            &q,
            &k,
            &v,
            &tables.cu_seqlens,
            tables.total_tokens,
            nq,
            nkv,
            d,
            scale,
            false,
        )
        .expect("varlen sdpa metal");
        let ref_sdpa = vision_varlen_sdpa_ref(
            &q,
            &k,
            &v,
            &tables.cu_seqlens,
            tables.total_tokens,
            nq,
            nkv,
            d,
            scale,
            false,
        );
        assert!(max_abs_diff(&got_sdpa, &ref_sdpa) <= 1e-4);

        let pm_grid = VisionGridThw::new(2, 8, 12);
        let pm_d = 64usize;
        let x = seeded(pm_grid.tokens() * pm_d, 0x1357_2468);
        let gamma = seeded(pm_d * 4, 0x2468_1357);
        let beta = seeded(pm_d * 4, 0xDEAD_BEEF);
        let got_pm = try_vision_patch_merge_norm_run::<WgpuRuntime>(
            &c,
            &x,
            &gamma,
            &beta,
            pm_grid,
            pm_d,
            2,
            true,
            true,
            1e-6,
        )
        .expect("patch merge metal");
        let ref_pm = vision_patch_merge_norm_ref(
            &x,
            &gamma,
            &beta,
            pm_grid,
            pm_d,
            2,
            true,
            true,
            1e-6,
        );
        assert!(max_abs_diff(&got_pm, &ref_pm) <= 1e-4);

        let delta_report = crate::vision_delta::verify_and_bench_vision_delta_metal();
        assert!(delta_report.rmsnorm_max_abs_err < 1e-4);
        assert!(delta_report.layernorm_vs_full_max_abs_err < 1e-4);
        assert!(delta_report.speedup > 1.0);
    }
}
