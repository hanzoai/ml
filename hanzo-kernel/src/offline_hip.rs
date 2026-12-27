//! Offline native HIP (ROCm) lowering via `cubecl-cpp`'s `HipDialect`.
//!
//! Compiles any `#[kernel]` through the exact same CubeCL IR (`KernelBuilder`), optimizer,
//! `CppCompiler<HipDialect<WmmaIntrinsicCompiler>>`, `format_cpp`, and `gen::canonicalize`
//! pipeline that `hanzo-cubecl-hip`'s live `HipRuntime` executes — without requiring a local
//! AMD GPU driver. Used to lower and drift-check `.hip` artifacts on any host (macOS, Linux, CI).

use crate::gen::canonicalize;
use crate::prelude::*;
use cubecl::ir::features::Plane;
use cubecl::ir::{
    DeviceProperties, ElemType, HardwareProperties, MemoryDeviceProperties, StorageType,
    TargetProperties, UIntKind, VectorSize,
};
use cubecl::server::ExecutionMode;
use cubecl::Compiler;
use cubecl_cpp::hip::arch::AMDArchitecture;
use cubecl_cpp::hip::mma::{contiguous_elements_rdna3, WmmaIntrinsicCompiler};
use cubecl_cpp::hip::HipDialect;
use cubecl_cpp::register_supported_types;
use cubecl_cpp::shared::{
    Architecture, CompilationOptions, CppCompiler, CppSupportedFeatures, DialectWmmaCompiler,
};

/// Exact compiler type used by `hanzo-cubecl-hip`'s `HipRuntime`.
pub type OfflineHipCompiler = CppCompiler<HipDialect<WmmaIntrinsicCompiler>>;

/// Build AMD `DeviceProperties` matching `hanzo-cubecl-hip`'s `HipServer::init`.
pub fn hip_device_properties(arch: &AMDArchitecture) -> DeviceProperties {
    let warp = arch.warp_size().max(32);
    let mem = MemoryDeviceProperties {
        max_page_size: 4 * 1024 * 1024 * 1024,
        alignment: 32,
    };
    let wmma = WmmaIntrinsicCompiler::supported_wmma_combinations(arch);
    let topology = HardwareProperties {
        load_width: 128,
        plane_size_min: warp,
        plane_size_max: warp,
        max_bindings: 1024,
        max_shared_memory_size: 65_536,
        max_cube_count: (i32::MAX as u32, u16::MAX as u32, u16::MAX as u32),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 1024),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: if wmma.is_empty() { None } else { Some(16) },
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

/// Build `TargetProperties` matching `hanzo-cubecl-hip`'s `HipRuntime::target_properties`.
pub fn hip_target_properties() -> TargetProperties {
    use cubecl::ir::{ContiguousElements, MatrixLayout, MmaProperties};
    TargetProperties {
        mma: MmaProperties {
            register_size_bits: 32,
            const_plane_size: 32,
            register_layout_a: MatrixLayout::RowMajor,
            register_layout_b: MatrixLayout::ColMajor,
            register_layout_acc: MatrixLayout::ColMajor,
            register_duplication_a: 2,
            register_duplication_b: 2,
            register_duplication_acc: 1,
            contiguous_elements: ContiguousElements::new(contiguous_elements_rdna3),
        },
    }
}

/// Initialize a `KernelBuilder` with AMD HIP device/target properties and `u32` address type.
pub fn new_hip_builder(arch: &AMDArchitecture) -> KernelBuilder {
    let props = hip_device_properties(arch);
    let mut builder = KernelBuilder::default();
    builder.runtime_properties(hip_target_properties());
    builder.device_properties(&props);
    AddressType::U32.register(&mut builder.scope);
    builder
}

/// Lower a `KernelDefinition` through `CppCompiler<HipDialect<WmmaIntrinsicCompiler>>`,
/// format with `format_cpp`, and canonicalize with `gen::canonicalize`.
pub fn compile_hip_definition(
    def: KernelDefinition,
    arch: &AMDArchitecture,
) -> Result<String, String> {
    let opts = CompilationOptions {
        warp_size: arch.warp_size().max(32),
        supports_features: CppSupportedFeatures {
            fast_math: true,
            ..Default::default()
        },
    };
    let mut compiler = OfflineHipCompiler::default();
    let repr = compiler
        .compile(
            def,
            &opts,
            ExecutionMode::Unchecked,
            StorageType::Scalar(ElemType::UInt(UIntKind::U32)),
        )
        .map_err(|e| format!("HipCompiler::compile failed: {e:?}"))?;
    let raw = repr.to_string();
    Ok(canonicalize(&raw))
}

/// Canonical entry-point suffix CubeCL's `#[cube]` macro appends for a float element type `F`.
pub fn elem_entry_suffix<F: CubePrimitive>() -> &'static str {
    let name = core::any::type_name::<F>();
    if name == "f32" {
        "f32"
    } else {
        ""
    }
}

/// Lower `dflash2_qsa::qsa_sparse_prefill<F>` to canonical HIP source.
pub fn lower_qsa_sparse_prefill_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
) -> Result<String, String> {
    let mut builder = new_hip_builder(arch);
    let ty_f = F::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let q = builder.input_array(ty_f).into();
    let k = builder.input_array(ty_f).into();
    let v = builder.input_array(ty_f).into();
    let tg = builder.input_array(ty_u32).into();
    let bt = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let dims = builder.input_array(ty_u32).into();
    crate::dflash2_qsa::qsa_sparse_prefill::expand::<F>(
        &mut builder.scope,
        q,
        k,
        v,
        tg,
        bt,
        out,
        dims,
    );
    let entry = format!("qsa_sparse_prefill_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(64))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    compile_hip_definition(builder.build(settings), arch)
}

/// Lower `dflash2_qsa::qsa_index_score<F>` to canonical HIP source (for parity verification).
pub fn lower_qsa_index_score_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
) -> Result<String, String> {
    let mut builder = new_hip_builder(arch);
    let ty_f = F::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let q = builder.input_array(ty_f).into();
    let kc = builder.input_array(ty_f).into();
    let out = builder.output_array(f32::as_type(&builder.scope)).into();
    let dims = builder.input_array(ty_u32).into();
    crate::dflash2_qsa::qsa_index_score::expand::<F>(&mut builder.scope, q, kc, out, dims);
    let entry = format!("qsa_index_score_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(64))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    compile_hip_definition(builder.build(settings), arch)
}

/// Lower `dflash2_qsa::qsa_gather_paged_kv<F>` to canonical HIP source (for parity verification).
pub fn lower_qsa_gather_paged_kv_hip<F: Float + CubeElement>(
    arch: &AMDArchitecture,
) -> Result<String, String> {
    let mut builder = new_hip_builder(arch);
    let ty_f = F::as_type(&builder.scope);
    let ty_u32 = u32::as_type(&builder.scope);
    let cache = builder.input_array(ty_f).into();
    let bt = builder.input_array(ty_u32).into();
    let toks = builder.input_array(ty_u32).into();
    let out = builder.output_array(ty_f).into();
    let dims = builder.input_array(ty_u32).into();
    crate::dflash2_qsa::qsa_gather_paged_kv::expand::<F>(
        &mut builder.scope,
        cache,
        bt,
        toks,
        out,
        dims,
    );
    let entry = format!("qsa_gather_paged_kv_f_{}", elem_entry_suffix::<F>());
    let settings = KernelSettings::default()
        .cube_dim(Block::new_1d(256))
        .address_type(AddressType::U32)
        .kernel_name(entry);
    compile_hip_definition(builder.build(settings), arch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_hip_lowers_qsa_sparse_prefill_all_dtypes() {
        let arch = AMDArchitecture::GFX12;
        let f32_src = lower_qsa_sparse_prefill_hip::<f32>(&arch).expect("f32 hip");
        let f16_src = lower_qsa_sparse_prefill_hip::<half::f16>(&arch).expect("f16 hip");
        let bf16_src = lower_qsa_sparse_prefill_hip::<half::bf16>(&arch).expect("bf16 hip");

        assert!(f32_src.contains("#include <hip/hip_runtime.h>"));
        assert!(f32_src.contains("__launch_bounds__(64) qsa_sparse_prefill_f_f32("));
        assert!(f32_src.contains("static_meta[14]"));
        assert!(f32_src.contains("__shfl_xor("));

        assert!(f16_src.contains("#include <hip/hip_fp16.h>"));
        assert!(f16_src.contains("__launch_bounds__(64) qsa_sparse_prefill_f_("));
        assert!(f16_src.contains("const __half* __restrict__ buffer_0"));

        assert!(bf16_src.contains("#include <hip/hip_bf16.h>"));
        assert!(bf16_src.contains("__launch_bounds__(64) qsa_sparse_prefill_f_("));
        assert!(bf16_src.contains("const __hip_bfloat16* __restrict__ buffer_0"));
    }

    #[test]
    fn offline_hip_matches_committed_rocm_qsa_artifacts() {
        let arch = AMDArchitecture::GFX12;
        let dsl_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../hanzo-ml/src/rocm/dsl");
        let cases: Vec<(&str, String)> = vec![
            (
                "qsa_index_score_f32",
                lower_qsa_index_score_hip::<f32>(&arch).unwrap(),
            ),
            (
                "qsa_index_score_f16",
                lower_qsa_index_score_hip::<half::f16>(&arch).unwrap(),
            ),
            (
                "qsa_index_score_bf16",
                lower_qsa_index_score_hip::<half::bf16>(&arch).unwrap(),
            ),
            (
                "qsa_gather_paged_kv_f32",
                lower_qsa_gather_paged_kv_hip::<f32>(&arch).unwrap(),
            ),
            (
                "qsa_gather_paged_kv_f16",
                lower_qsa_gather_paged_kv_hip::<half::f16>(&arch).unwrap(),
            ),
            (
                "qsa_gather_paged_kv_bf16",
                lower_qsa_gather_paged_kv_hip::<half::bf16>(&arch).unwrap(),
            ),
            (
                "qsa_sparse_prefill_f32",
                lower_qsa_sparse_prefill_hip::<f32>(&arch).unwrap(),
            ),
            (
                "qsa_sparse_prefill_f16",
                lower_qsa_sparse_prefill_hip::<half::f16>(&arch).unwrap(),
            ),
            (
                "qsa_sparse_prefill_bf16",
                lower_qsa_sparse_prefill_hip::<half::bf16>(&arch).unwrap(),
            ),
        ];
        for (stem, gen) in cases {
            let path = dsl_dir.join(format!("{stem}.hip"));
            let committed = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
            assert_eq!(
                committed.replace("\r\n", "\n"),
                gen.replace("\r\n", "\n"),
                "drift in {}",
                path.display()
            );
        }
    }
}
