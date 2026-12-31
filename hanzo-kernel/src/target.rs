//! Unified cross-accelerator target profiles, capability probing, and launch validation.
//!
//! Every kernel in [`crate`] compiles against a single Rust DSL, but real accelerators differ sharply
//! in shared/LDS memory caps, subgroup widths, tensor-core integer vs float support, and unified-GTT
//! buffer-reuse behavior:
//! - **CUDA**: warp width 32, tensor cores (FP16 + INT8), warp shuffle, async copy (`cp.async`),
//!   >= 48 KiB shared memory.
//! - **ROCm / HIP** (`hanzo-cubecl-hip`): wave32/wave64 on RDNA3/4, wave64 on CDNA, unified GTT +
//!   MALL buffer-reuse friendly tiling on GFX1151 (Strix Halo).
//! - **Vulkan SPIR-V**: Intel Arc (Xe/UHD, subgroup 16/32, `OpSDotAccSat`), AMD RADV, and
//!   console/PS5-class RDNA2/3 caps with a strict `<= 32 KiB` workgroup storage guard and explicit
//!   `dp4a` / `coopmat` capability probing.
//! - **WGPU / DX12**: Xbox-class RDNA2/DX12, Windows DX12, and portable WebGPU (`SHADER_F16` +
//!   subgroup lowering, WGSL workgroup storage guarded to `<= 32 KiB`, no `cmma` cooperative matrix).
//! - **Metal**: Apple Silicon MSL via `wgpu`/Metal (SIMD width 32, 8x8 float `simdgroup_matrix`
//!   only — no native int8 tensor core or DP4A — TG128 tuning, `<= 32 KiB` threadgroup memory).
//! - **CPU**: host ISA schedule selection across x86 AVX-512 / AVX2 and ARM NEON / scalar fallback.

use cubecl::ir::features::{Plane as PlaneFeature, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, IntKind, StorageType};
use cubecl::prelude::*;

use crate::island::Target;

/// Strict conservative shared/workgroup/threadgroup memory ceiling (`32 KiB`) enforced across
/// Vulkan SPIR-V, console RDNA2/3, Intel Arc, Apple Silicon Metal, DX12, and WebGPU adapters.
pub const CONSERVATIVE_SHARED_MEM_BYTES: usize = 32 * 1024;

/// WebGPU specification baseline `maxComputeWorkgroupStorageSize` (`16 KiB`).
pub const WEBGPU_MIN_SHARED_MEM_BYTES: usize = 16 * 1024;

/// Preferred RDNA/Ampere LDS budget keeping spare waves resident (`48 KiB`).
pub const OCCUPANCY_LDS_BUDGET_BYTES: usize = 48 * 1024;

/// Host CPU SIMD vector ISA detected or modeled for CPU fallback schedules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuIsa {
    /// x86_64 AVX-512F (512-bit / 16x f32 lanes).
    Avx512,
    /// x86_64 AVX2 + FMA (256-bit / 8x f32 lanes).
    Avx2,
    /// aarch64 ARM NEON (128-bit / 4x f32 lanes, optional dotprod).
    ArmNeon,
    /// Portable scalar fallback.
    Scalar,
}

impl CpuIsa {
    /// Probe the host CPU's SIMD ISA at runtime.
    pub fn detect_host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Self::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::ArmNeon;
            }
        }
        Self::Scalar
    }

    /// Canonical display name for diagnostics and cache keys.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Avx512 => "x86-avx512",
            Self::Avx2 => "x86-avx2",
            Self::ArmNeon => "arm-neon",
            Self::Scalar => "scalar",
        }
    }

    /// Number of `f32` lanes per native SIMD register.
    pub const fn vector_width_f32(self) -> usize {
        match self {
            Self::Avx512 => 16,
            Self::Avx2 => 8,
            Self::ArmNeon => 4,
            Self::Scalar => 1,
        }
    }

    /// Whether the ISA supports accelerated 8-bit integer dot products (`VPDPBUSD` / `sdot`).
    pub fn supports_i8_dot(self) -> bool {
        match self {
            Self::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                {
                    std::arch::is_x86_feature_detected!("avx512vnni")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
            Self::ArmNeon => {
                #[cfg(target_arch = "aarch64")]
                {
                    std::arch::is_aarch64_feature_detected!("dotprod")
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    false
                }
            }
            Self::Avx2 | Self::Scalar => false,
        }
    }
}

/// High-level lowering API / compiler backend family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendApi {
    /// CPU fallback / C++ host.
    Cpu,
    /// NVIDIA CUDA PTX.
    Cuda,
    /// AMD ROCm / HIP (`hanzo-cubecl-hip`).
    RocmHip,
    /// Vulkan SPIR-V (`OpEntryPoint GLCompute`, optional `OpSDotAccSat` / `CooperativeMatrixKHR`).
    VulkanSpirv,
    /// Direct3D 12 / WGSL via `wgpu` (Windows DX12 & Xbox-class RDNA2).
    WgpuDx12,
    /// Portable WebGPU WGSL via `wgpu`.
    WgpuWebGpu,
    /// Apple Metal Shading Language (MSL via `wgpu`/Metal).
    Metal,
}

impl BackendApi {
    /// Coarse [`Target`] island selector corresponding to this backend API.
    pub const fn island_target(self) -> Target {
        match self {
            Self::Cpu => Target::Cpu,
            Self::Cuda => Target::Cuda,
            Self::RocmHip => Target::Rocm,
            Self::VulkanSpirv => Target::Vulkan,
            Self::WgpuDx12 | Self::WgpuWebGpu => Target::WebGpu,
            Self::Metal => Target::Metal,
        }
    }

    /// Stable human-readable label used in validation messages and benchmark logs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::RocmHip => "rocm-hip",
            Self::VulkanSpirv => "vulkan-spirv",
            Self::WgpuDx12 => "wgpu-dx12",
            Self::WgpuWebGpu => "wgpu-webgpu",
            Self::Metal => "metal",
        }
    }
}

/// Concrete hardware / console / OS target class driving tile and memory limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceClass {
    /// NVIDIA Ampere / Ada / Hopper / Blackwell GPUs.
    NvidiaCuda,
    /// AMD CDNA data-center GPUs (MI250 / MI300, wave64).
    AmdCdna,
    /// AMD RDNA3 discrete / desktop GPUs.
    AmdRdna3,
    /// AMD RDNA4 discrete / desktop GPUs.
    AmdRdna4,
    /// AMD GFX1151 (Strix Halo) unified LPDDR5X / GTT + large MALL cache APU.
    AmdGfx1151StrixHalo,
    /// Console-class RDNA2/3 APU (PS5 SPIR-V or Xbox DX12, strict 32 KiB LDS ceiling).
    AmdConsoleRdna2,
    /// Intel Arc Xe-HPG / Xe2 / Meteor-Lake UHD GPUs (subgroup 16/32, DP4A, 32 KiB SLM).
    IntelArcXe,
    /// Apple Silicon M-series GPUs (MSL, SIMD 32, float `simdgroup_matrix`, TG128, 32 KiB TG mem).
    AppleSilicon,
    /// Windows Direct3D 12 compute via `wgpu`.
    WindowsDx12,
    /// Portable WebGPU compute via `wgpu`.
    WebGpuPortable,
    /// Generic Vulkan SPIR-V adapter with conservative 32 KiB bounds.
    VulkanGeneric,
    /// Host CPU fallback schedule.
    CpuHost(CpuIsa),
}

/// Hardware subgroup (warp / wave / SIMD-group) parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubgroupCaps {
    /// Minimum subgroup lane count reported or allowed on this target.
    pub min_width: u32,
    /// Maximum subgroup lane count reported or allowed on this target.
    pub max_width: u32,
    /// Preferred subgroup width for portable schedule selection (`32` on warp/wave32/SIMD, `64` on CDNA).
    pub preferred_width: u32,
    /// Whether `plane_sum` / subgroup shuffle intrinsics are natively supported across active lanes.
    pub supports_shuffle: bool,
    /// Whether wave64 mode can occur (requires kernels or validators to accommodate 64-lane tiles).
    pub supports_wave64: bool,
}

/// Shared memory, workgroup geometry, and buffer-allocation limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryCaps {
    /// Raw hardware shared/workgroup/threadgroup storage reported by the device (bytes).
    pub hardware_shared_memory_bytes: usize,
    /// Safe target-enforced shared memory limit (bytes) — never exceeds `32 KiB` on Vulkan SPIR-V,
    /// Console RDNA2/3, Intel Arc, DX12, WebGPU, or Metal.
    pub safe_shared_memory_bytes: usize,
    /// Maximum total invocations in one workgroup / cube (`CubeDim::num_elements()`).
    pub max_workgroup_threads: u32,
    /// Per-axis workgroup bounds `(x, y, z)`.
    pub max_cube_dim: (u32, u32, u32),
    /// Maximum storage buffer bindings per compute stage.
    pub max_bindings: u32,
    /// Host/device share unified physical RAM (Apple Silicon, GFX1151, Console APUs, CPU).
    pub unified_memory: bool,
    /// Prefer bounded tile staging and arena buffer reuse (GFX1151 GTT/MALL, graph capture pools).
    pub prefer_buffer_reuse: bool,
}

/// Instruction-set and lowering capabilities probed or modeled for a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoweringCaps {
    /// Hardware FP16 matrix-multiply-accumulate (`cmma` / WMMA / Apple float `simdgroup_matrix`).
    pub tensor_core_f16: bool,
    /// Hardware INT8 matrix-multiply-accumulate (CUDA / ROCm WMMA/MFMA — `false` on Metal & WGSL).
    pub tensor_core_i8: bool,
    /// Hardware 4-way INT8 dot product (`__dp4a`, `v_dot4_i32_i8`, SPIR-V `OpSDotAccSat`).
    pub dp4a_i8: bool,
    /// Hardware global-to-shared async copy (`cp.async` on Ampere+ CUDA).
    pub async_copy: bool,
    /// Native FP16 arithmetic & buffer storage (`SHADER_F16` / `f16` SPIR-V / MSL / HIP / CUDA).
    pub shader_f16: bool,
    /// SPIR-V `VK_KHR_cooperative_matrix` opaque fragment lowering (no per-lane indexing).
    pub coopmat_spirv: bool,
    /// Prefer 128-thread threadgroup tuning (Apple Silicon Metal decode/prefill sweet spot).
    pub tg128_tuning: bool,
    /// Host CPU ISA when running on CPU fallback.
    pub cpu_isa: Option<CpuIsa>,
}

/// Complete unified capability descriptor bridging `hanzo-kernel`, `hanzo-ml` backends, and `hanzo-nn`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetProfile {
    /// Compile-time [`Target`] enum tag passed into `#[kernel]` `island!`.
    pub target: Target,
    /// Backend lowering family.
    pub api: BackendApi,
    /// Hardware / platform class.
    pub device_class: DeviceClass,
    /// Subgroup / warp / wave geometry & shuffle capabilities.
    pub subgroup: SubgroupCaps,
    /// Shared memory, workgroup bounds, and memory residency policies.
    pub memory: MemoryCaps,
    /// Instruction-level lowering switches.
    pub caps: LoweringCaps,
}

#[path = "target_launch.rs"]
mod target_launch;
pub use target_launch::*;

fn safe_shared_cap_for_target(target: Target, hw_shared: usize) -> usize {
    let raw = if hw_shared == 0 {
        CONSERVATIVE_SHARED_MEM_BYTES
    } else {
        hw_shared
    };
    match target {
        // Strict <= 32 KiB guard across Vulkan SPIR-V (PS5, Intel Arc, RADV), Metal (Apple Silicon),
        // and WGPU (DX12 / Xbox / WebGPU) so kernels never blow the portable workgroup-storage wall.
        Target::Vulkan | Target::Metal | Target::WebGpu => raw.min(CONSERVATIVE_SHARED_MEM_BYTES),
        // CUDA / ROCm can utilize 48 KiB - 64 KiB when hardware permits.
        Target::Cuda | Target::Rocm | Target::Cpu => raw.min(64 * 1024),
    }
}

fn clamp_pow2_below(requested: usize, limit: usize, floor: usize) -> usize {
    let capped = requested.min(limit).max(floor);
    let mut p = 1usize;
    while p.saturating_mul(2) <= capped {
        p *= 2;
    }
    p.max(floor.min(limit.max(1)))
}

impl TargetProfile {
    /// NVIDIA CUDA profile (tensor cores, warp shuffle, async copy, 48 KiB shared memory).
    pub const fn cuda() -> Self {
        Self {
            target: Target::Cuda,
            api: BackendApi::Cuda,
            device_class: DeviceClass::NvidiaCuda,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 32,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: false,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: OCCUPANCY_LDS_BUDGET_BYTES,
                safe_shared_memory_bytes: OCCUPANCY_LDS_BUDGET_BYTES,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 64),
                max_bindings: 32,
                unified_memory: false,
                prefer_buffer_reuse: false,
            },
            caps: LoweringCaps {
                tensor_core_f16: true,
                tensor_core_i8: true,
                dp4a_i8: true,
                async_copy: true,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// AMD ROCm / HIP RDNA3 profile (wave32/wave64, WMMA, 64 KiB hardware LDS, 48 KiB occupancy cap).
    pub const fn rocm_rdna3() -> Self {
        Self {
            target: Target::Rocm,
            api: BackendApi::RocmHip,
            device_class: DeviceClass::AmdRdna3,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 64,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: true,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: 64 * 1024,
                safe_shared_memory_bytes: OCCUPANCY_LDS_BUDGET_BYTES,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 1024),
                max_bindings: 32,
                unified_memory: false,
                prefer_buffer_reuse: false,
            },
            caps: LoweringCaps {
                tensor_core_f16: true,
                tensor_core_i8: true,
                dp4a_i8: true,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// AMD ROCm / HIP RDNA4 profile.
    pub const fn rocm_rdna4() -> Self {
        let mut p = Self::rocm_rdna3();
        p.device_class = DeviceClass::AmdRdna4;
        p
    }

    /// AMD ROCm / HIP CDNA profile (MI250/MI300 wave64, MFMA).
    pub const fn rocm_cdna() -> Self {
        Self {
            target: Target::Rocm,
            api: BackendApi::RocmHip,
            device_class: DeviceClass::AmdCdna,
            subgroup: SubgroupCaps {
                min_width: 64,
                max_width: 64,
                preferred_width: 64,
                supports_shuffle: true,
                supports_wave64: true,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: 64 * 1024,
                safe_shared_memory_bytes: 64 * 1024,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 1024),
                max_bindings: 32,
                unified_memory: false,
                prefer_buffer_reuse: false,
            },
            caps: LoweringCaps {
                tensor_core_f16: true,
                tensor_core_i8: true,
                dp4a_i8: true,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// AMD GFX1151 (Strix Halo) ROCm/HIP profile: wave32/wave64, unified GTT + MALL buffer reuse.
    pub const fn rocm_gfx1151() -> Self {
        let mut p = Self::rocm_rdna3();
        p.device_class = DeviceClass::AmdGfx1151StrixHalo;
        p.memory.unified_memory = true;
        p.memory.prefer_buffer_reuse = true;
        p
    }

    /// Generic conservative Vulkan SPIR-V profile (strict `<= 32 KiB` shared memory, unprobed DP4A).
    pub const fn vulkan_spirv() -> Self {
        Self {
            target: Target::Vulkan,
            api: BackendApi::VulkanSpirv,
            device_class: DeviceClass::VulkanGeneric,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 64,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: true,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 256,
                max_cube_dim: (256, 256, 64),
                max_bindings: 16,
                unified_memory: false,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: false,
                tensor_core_i8: false,
                dp4a_i8: false,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// AMD RADV Vulkan SPIR-V profile (`OpSDotAccSat` DP4A + `CooperativeMatrixKHR` FP16, 32 KiB safe cap).
    pub const fn vulkan_radv() -> Self {
        Self {
            target: Target::Vulkan,
            api: BackendApi::VulkanSpirv,
            device_class: DeviceClass::AmdRdna3,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 64,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: true,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: 64 * 1024,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 1024),
                max_bindings: 32,
                unified_memory: true,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: true,
                tensor_core_i8: false,
                dp4a_i8: true,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: true,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// Intel Arc Xe-HPG / Xe2 / UHD Vulkan SPIR-V profile (subgroup 16/32, DP4A, strict 32 KiB SLM).
    pub const fn vulkan_intel_arc() -> Self {
        Self {
            target: Target::Vulkan,
            api: BackendApi::VulkanSpirv,
            device_class: DeviceClass::IntelArcXe,
            subgroup: SubgroupCaps {
                min_width: 16,
                max_width: 32,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: false,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 64),
                max_bindings: 32,
                unified_memory: false,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: true,
                tensor_core_i8: false,
                dp4a_i8: true,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: true,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// Console / PS5-class RDNA2/3 Vulkan SPIR-V profile: strict `<= 32 KiB` LDS guard, wave32/64.
    pub const fn vulkan_console_ps5() -> Self {
        Self {
            target: Target::Vulkan,
            api: BackendApi::VulkanSpirv,
            device_class: DeviceClass::AmdConsoleRdna2,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 64,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: true,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 64),
                max_bindings: 16,
                unified_memory: true,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: false,
                tensor_core_i8: false,
                dp4a_i8: false,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// Xbox-class RDNA2 / DX12 profile via `wgpu`: `SHADER_F16`, wave32/64 subgroups, 32 KiB cap.
    pub const fn wgpu_dx12_xbox() -> Self {
        Self {
            target: Target::WebGpu,
            api: BackendApi::WgpuDx12,
            device_class: DeviceClass::AmdConsoleRdna2,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 64,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: true,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 256,
                max_cube_dim: (256, 256, 64),
                max_bindings: 16,
                unified_memory: true,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: false,
                tensor_core_i8: false,
                dp4a_i8: false,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// Windows desktop DX12 profile via `wgpu`: `SHADER_F16`, wave ops, strict `32 KiB` WGSL cap.
    pub const fn wgpu_dx12_desktop() -> Self {
        Self {
            target: Target::WebGpu,
            api: BackendApi::WgpuDx12,
            device_class: DeviceClass::WindowsDx12,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 32,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: false,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 64),
                max_bindings: 16,
                unified_memory: false,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: false,
                tensor_core_i8: false,
                dp4a_i8: false,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// Portable WebGPU profile via `wgpu` (`32 KiB` desktop cap, `256` threads/WG, `SHADER_F16`).
    pub const fn wgpu_webgpu() -> Self {
        Self {
            target: Target::WebGpu,
            api: BackendApi::WgpuWebGpu,
            device_class: DeviceClass::WebGpuPortable,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 32,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: false,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 256,
                max_cube_dim: (256, 256, 64),
                max_bindings: 8,
                unified_memory: false,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: false,
                tensor_core_i8: false,
                dp4a_i8: false,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: None,
            },
        }
    }

    /// Minimum WebGPU spec baseline (`16 KiB` shared storage, no subgroup or `f16` assumption).
    pub const fn wgpu_webgpu_min_spec() -> Self {
        let mut p = Self::wgpu_webgpu();
        p.memory.hardware_shared_memory_bytes = WEBGPU_MIN_SHARED_MEM_BYTES;
        p.memory.safe_shared_memory_bytes = WEBGPU_MIN_SHARED_MEM_BYTES;
        p.subgroup.supports_shuffle = false;
        p.caps.shader_f16 = false;
        p
    }

    /// Apple Silicon Metal profile (MSL: SIMD 32, float `simdgroup_matrix` only, TG128, `32 KiB`).
    pub const fn metal_apple_silicon() -> Self {
        Self {
            target: Target::Metal,
            api: BackendApi::Metal,
            device_class: DeviceClass::AppleSilicon,
            subgroup: SubgroupCaps {
                min_width: 32,
                max_width: 32,
                preferred_width: 32,
                supports_shuffle: true,
                supports_wave64: false,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                safe_shared_memory_bytes: CONSERVATIVE_SHARED_MEM_BYTES,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 64),
                max_bindings: 31,
                unified_memory: true,
                prefer_buffer_reuse: true,
            },
            caps: LoweringCaps {
                tensor_core_f16: true,
                tensor_core_i8: false,
                dp4a_i8: false,
                async_copy: false,
                shader_f16: true,
                coopmat_spirv: false,
                tg128_tuning: true,
                cpu_isa: None,
            },
        }
    }

    /// CPU schedule profile for a specific [`CpuIsa`].
    pub fn cpu(isa: CpuIsa) -> Self {
        Self {
            target: Target::Cpu,
            api: BackendApi::Cpu,
            device_class: DeviceClass::CpuHost(isa),
            subgroup: SubgroupCaps {
                min_width: 1,
                max_width: 1,
                preferred_width: 1,
                supports_shuffle: false,
                supports_wave64: false,
            },
            memory: MemoryCaps {
                hardware_shared_memory_bytes: 64 * 1024,
                safe_shared_memory_bytes: 64 * 1024,
                max_workgroup_threads: 1024,
                max_cube_dim: (1024, 1024, 64),
                max_bindings: 64,
                unified_memory: true,
                prefer_buffer_reuse: false,
            },
            caps: LoweringCaps {
                tensor_core_f16: false,
                tensor_core_i8: false,
                dp4a_i8: isa.supports_i8_dot(),
                async_copy: false,
                shader_f16: false,
                coopmat_spirv: false,
                tg128_tuning: false,
                cpu_isa: Some(isa),
            },
        }
    }

    /// Host CPU profile probed via [`CpuIsa::detect_host`].
    pub fn cpu_host() -> Self {
        Self::cpu(CpuIsa::detect_host())
    }

    /// Explicit x86 AVX-512 CPU fallback profile.
    pub fn cpu_avx512() -> Self {
        Self::cpu(CpuIsa::Avx512)
    }

    /// Explicit x86 AVX2 CPU fallback profile.
    pub fn cpu_avx2() -> Self {
        Self::cpu(CpuIsa::Avx2)
    }

    /// Explicit ARM NEON CPU fallback profile.
    pub fn cpu_neon() -> Self {
        Self::cpu(CpuIsa::ArmNeon)
    }

    /// Derive a [`TargetProfile`] directly from a live CubeCL [`ComputeClient`], clamping shared
    /// memory cleanly for portable Vulkan SPIR-V / Metal / WGPU targets.
    pub fn from_runtime<R: Runtime>(client: &ComputeClient<R>) -> Self {
        let target = Target::of(client);
        let props = client.properties();
        let hw = &props.hardware;
        let feats = &props.features;

        let f16_ty = StorageType::Scalar(ElemType::Float(FloatKind::F16));
        let i8_ty = StorageType::Scalar(ElemType::Int(IntKind::I8));
        let shader_f16 = feats.supports_type(f16_ty);
        let dp4a_i8 = feats.type_usage(i8_ty).contains(TypeUsage::DotProduct);
        let cmma_any = !feats.matmul.cmma.is_empty();
        let cmma_f16 = feats.matmul.cmma.iter().any(|c| c.a_type == f16_ty);
        let cmma_i8 = feats.matmul.cmma.iter().any(|c| c.a_type == i8_ty);
        let has_shuffle = feats.plane.contains(PlaneFeature::Ops);

        let min_plane = hw.plane_size_min.max(1);
        let max_plane = hw.plane_size_max.max(min_plane);
        let preferred_plane = if min_plane <= 32 && max_plane >= 32 {
            32
        } else {
            max_plane
        };
        let safe_shared = safe_shared_cap_for_target(target, hw.max_shared_memory_size);

        let mut base = match target {
            Target::Cuda => Self::cuda(),
            Target::Rocm => {
                if max_plane == 64 && min_plane == 64 {
                    Self::rocm_cdna()
                } else {
                    Self::rocm_rdna3()
                }
            }
            Target::Vulkan => Self::vulkan_spirv(),
            Target::Metal => Self::metal_apple_silicon(),
            Target::WebGpu => Self::wgpu_webgpu(),
            Target::Cpu => Self::cpu_host(),
        };

        base.subgroup = SubgroupCaps {
            min_width: min_plane,
            max_width: max_plane,
            preferred_width: preferred_plane,
            supports_shuffle: has_shuffle && target != Target::Cpu,
            supports_wave64: max_plane >= 64,
        };
        base.memory.hardware_shared_memory_bytes = if hw.max_shared_memory_size == 0 {
            base.memory.hardware_shared_memory_bytes
        } else {
            hw.max_shared_memory_size
        };
        base.memory.safe_shared_memory_bytes = safe_shared;
        base.memory.max_workgroup_threads = hw.max_units_per_cube.max(1);
        base.memory.max_cube_dim = (
            hw.max_cube_dim.0.max(1),
            hw.max_cube_dim.1.max(1),
            hw.max_cube_dim.2.max(1),
        );
        base.memory.max_bindings = hw.max_bindings.max(1);

        if target != Target::Cpu {
            base.caps.shader_f16 =
                shader_f16 || matches!(target, Target::Cuda | Target::Rocm | Target::Metal);
            base.caps.dp4a_i8 = match target {
                Target::Metal => false,
                Target::Cuda | Target::Rocm => true,
                Target::Vulkan | Target::WebGpu => dp4a_i8,
                Target::Cpu => unreachable!(),
            };
            base.caps.tensor_core_f16 = match target {
                Target::Metal => true,
                Target::Cuda | Target::Rocm => true,
                Target::Vulkan => cmma_f16 || cmma_any,
                Target::WebGpu => false,
                Target::Cpu => unreachable!(),
            };
            base.caps.tensor_core_i8 = match target {
                Target::Metal | Target::WebGpu => false,
                Target::Cuda | Target::Rocm => true,
                Target::Vulkan => cmma_i8,
                Target::Cpu => unreachable!(),
            };
            base.caps.coopmat_spirv = target == Target::Vulkan && (cmma_f16 || cmma_any);
            base.caps.async_copy = target == Target::Cuda && feats.copy_async;
        }

        base
    }

    /// Construct a [`TargetProfile`] purely from adapter metadata (matching `wgpu::AdapterInfo` /
    /// `wgpu::Limits` or Vulkan/HIP device queries without requiring an active CubeCL runtime).
    #[allow(clippy::too_many_arguments)]
    pub fn from_adapter_descriptor(
        adapter_name: &str,
        backend_name: &str,
        max_workgroup_storage_bytes: usize,
        max_invocations_per_workgroup: u32,
        subgroup_min: u32,
        subgroup_max: u32,
        shader_f16: bool,
        dp4a_i8: bool,
        coopmat_f16: bool,
        unified_memory: bool,
    ) -> Self {
        let lower_name = adapter_name.to_ascii_lowercase();
        let lower_backend = backend_name.to_ascii_lowercase();

        let mut profile = if lower_backend.contains("cuda")
            || lower_name.contains("nvidia") && lower_backend.contains("cuda")
        {
            Self::cuda()
        } else if lower_backend.contains("hip") || lower_backend.contains("rocm") {
            if lower_name.contains("gfx1151")
                || lower_name.contains("strix halo")
                || lower_name.contains("8060s")
            {
                Self::rocm_gfx1151()
            } else if lower_name.contains("mi2")
                || lower_name.contains("mi3")
                || lower_name.contains("gfx9")
            {
                Self::rocm_cdna()
            } else if lower_name.contains("gfx12") || lower_name.contains("rdna4") {
                Self::rocm_rdna4()
            } else {
                Self::rocm_rdna3()
            }
        } else if lower_backend.contains("metal")
            || lower_backend.contains("msl")
            || lower_name.contains("apple")
        {
            Self::metal_apple_silicon()
        } else if lower_backend.contains("dx12") || lower_backend.contains("d3d12") {
            if lower_name.contains("xbox")
                || lower_name.contains("scarlett")
                || lower_name.contains("rdna2")
            {
                Self::wgpu_dx12_xbox()
            } else {
                Self::wgpu_dx12_desktop()
            }
        } else if lower_backend.contains("vulkan") || lower_backend.contains("spirv") {
            if lower_name.contains("intel")
                || lower_name.contains("arc")
                || lower_name.contains("uhd")
                || lower_name.contains("xe")
            {
                Self::vulkan_intel_arc()
            } else if lower_name.contains("ps5") || lower_name.contains("oberon") {
                Self::vulkan_console_ps5()
            } else if lower_name.contains("amd")
                || lower_name.contains("radeon")
                || lower_name.contains("radv")
                || lower_name.contains("gfx1151")
            {
                Self::vulkan_radv()
            } else {
                Self::vulkan_spirv()
            }
        } else if lower_backend.contains("webgpu")
            || lower_backend.contains("wgsl")
            || lower_backend.contains("gl")
        {
            Self::wgpu_webgpu()
        } else {
            Self::cpu_host()
        };

        if max_workgroup_storage_bytes > 0 {
            profile.memory.hardware_shared_memory_bytes = max_workgroup_storage_bytes;
            profile.memory.safe_shared_memory_bytes =
                safe_shared_cap_for_target(profile.target, max_workgroup_storage_bytes);
        }
        if max_invocations_per_workgroup > 0 {
            profile.memory.max_workgroup_threads = max_invocations_per_workgroup;
        }
        if subgroup_min > 0 && subgroup_max >= subgroup_min {
            profile.subgroup.min_width = subgroup_min;
            profile.subgroup.max_width = subgroup_max;
            profile.subgroup.preferred_width = if subgroup_min <= 32 && subgroup_max >= 32 {
                32
            } else {
                subgroup_max
            };
            profile.subgroup.supports_wave64 = subgroup_max >= 64;
        }
        profile.caps.shader_f16 = shader_f16;
        profile.caps.dp4a_i8 = dp4a_i8 && profile.target != Target::Metal;
        profile.caps.coopmat_spirv = coopmat_f16 && profile.target == Target::Vulkan;
        if unified_memory {
            profile.memory.unified_memory = true;
            profile.memory.prefer_buffer_reuse = true;
        }
        profile
    }
}

#[cfg(test)]
#[path = "target_tests.rs"]
mod target_tests;
