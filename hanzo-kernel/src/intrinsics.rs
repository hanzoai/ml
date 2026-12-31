//! Tier-2 DSL-verified silicon intrinsic lowering registry across all 5 hardware architectures.
//!
//! Every hot-path DSL operator ([`OpKind`]) on every architecture ([`BackendKind`]: `Cuda`, `Rocm`,
//! `Metal`, `Vulkan`, `Cpu`) resolves deterministically to either:
//! - [`LoweringTier::PortableDsl`] — Tier-1 single-source CubeCL IR (`#[kernel]`)
//! - [`LoweringTier::VerifiedIntrinsic`] — Tier-2 silicon-native path verified against the Tier-1
//!   CPU/DSL oracle within `parity_tolerance` and audited against [`NativeGraphContract`] via
//!   [`GraphCaptureAudit`].
//!
//! When a device lacks an optional silicon ISA, [`resolve_lowering`] falls back deterministically
//! to [`LoweringTier::PortableDsl`] — 100% op × 5-architecture resolution with zero unhandled gaps.

use crate::discovery::{BackendKind, DeviceCapabilities};
use crate::graph_contract::{
    validate_graph_node, GraphCaptureAudit, GraphNodeSpec, GraphViolation, NativeGraphContract,
};

/// All 17 hot-path DSL operators covered by the Tier-1/Tier-2 lowering registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    Pq2Matmul,
    Ptq1Matmul,
    Nvfp4Gemm,
    Mxfp4Gemm,
    FusedRmsNormNvfp4,
    FusedSwigluNvfp4,
    TrellisFwht,
    TrellisDecode,
    TrellisPrefill,
    TrellisMoe,
    FlashAttn,
    Sdpa,
    GdnRecurrence,
    Dflash2Qsa,
    GroupedMoe,
    RmsNorm,
    Rope,
}

impl OpKind {
    pub const ALL: [OpKind; 17] = [
        Self::Pq2Matmul,
        Self::Ptq1Matmul,
        Self::Nvfp4Gemm,
        Self::Mxfp4Gemm,
        Self::FusedRmsNormNvfp4,
        Self::FusedSwigluNvfp4,
        Self::TrellisFwht,
        Self::TrellisDecode,
        Self::TrellisPrefill,
        Self::TrellisMoe,
        Self::FlashAttn,
        Self::Sdpa,
        Self::GdnRecurrence,
        Self::Dflash2Qsa,
        Self::GroupedMoe,
        Self::RmsNorm,
        Self::Rope,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pq2Matmul => "pq2_matmul",
            Self::Ptq1Matmul => "ptq1_matmul",
            Self::Nvfp4Gemm => "nvfp4_gemm",
            Self::Mxfp4Gemm => "mxfp4_gemm",
            Self::FusedRmsNormNvfp4 => "fused_rmsnorm_nvfp4",
            Self::FusedSwigluNvfp4 => "fused_swiglu_nvfp4",
            Self::TrellisFwht => "trellis_fwht",
            Self::TrellisDecode => "trellis_decode",
            Self::TrellisPrefill => "trellis_prefill",
            Self::TrellisMoe => "trellis_moe",
            Self::FlashAttn => "flash_attn",
            Self::Sdpa => "sdpa",
            Self::GdnRecurrence => "gdn_recurrence",
            Self::Dflash2Qsa => "dflash2_qsa",
            Self::GroupedMoe => "grouped_moe",
            Self::RmsNorm => "rms_norm",
            Self::Rope => "rope",
        }
    }

    pub const fn dispatch_count(self) -> usize {
        match self {
            Self::GroupedMoe | Self::TrellisMoe => 3,
            Self::FlashAttn | Self::Dflash2Qsa => 2,
            _ => 1,
        }
    }
}

/// Optional hardware ISA gate required to activate a Tier-2 [`LoweringTier::VerifiedIntrinsic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RequiredIsa {
    Tcgen05Nvfp4,
    Fp8Mma,
    Dp4a,
    SimdgroupF8x8,
    AmdMfma,
    AmdMfmaOrWmma,
    VulkanCoopMatrix,
    CpuAmx,
}

impl RequiredIsa {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tcgen05Nvfp4 => "tcgen05_nvfp4",
            Self::Fp8Mma => "fp8_mma",
            Self::Dp4a => "dp4a",
            Self::SimdgroupF8x8 => "simdgroup_f8x8",
            Self::AmdMfma => "mfma",
            Self::AmdMfmaOrWmma => "mfma|wmma",
            Self::VulkanCoopMatrix => "coop_matrix",
            Self::CpuAmx => "amx",
        }
    }

    pub const fn is_satisfied_by(self, caps: &DeviceCapabilities) -> bool {
        let f = caps.tensor_isa;
        match self {
            Self::Tcgen05Nvfp4 => f.tcgen05_nvfp4,
            Self::Fp8Mma => f.fp8_mma,
            Self::Dp4a => f.dp4a,
            Self::SimdgroupF8x8 => f.simdgroup_f8x8,
            Self::AmdMfma => f.mfma,
            Self::AmdMfmaOrWmma => f.mfma || f.wmma,
            Self::VulkanCoopMatrix => f.coop_matrix,
            Self::CpuAmx => f.amx,
        }
    }
}

/// Execution lowering tier selected for an `(OpKind, BackendKind)` pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoweringTier {
    PortableDsl,
    VerifiedIntrinsic {
        symbol: &'static str,
        required_isa: RequiredIsa,
        graph_safe: bool,
        parity_tolerance: f32,
    },
}

impl LoweringTier {
    pub const fn is_verified_intrinsic(self) -> bool {
        matches!(self, Self::VerifiedIntrinsic { .. })
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::PortableDsl => "tier1:portable_dsl",
            Self::VerifiedIntrinsic { .. } => "tier2:verified_intrinsic",
        }
    }
}

/// Static registry entry binding one `(OpKind, BackendKind)` pair to its preferred lowering tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegistryEntry {
    pub op: OpKind,
    pub backend: BackendKind,
    pub preferred: LoweringTier,
}

impl RegistryEntry {
    pub fn graph_node_spec(&self) -> GraphNodeSpec {
        let (name, graph_safe) = match self.preferred {
            LoweringTier::PortableDsl => (
                format!("dsl:{}:{}", self.backend.as_str(), self.op.as_str()),
                true,
            ),
            LoweringTier::VerifiedIntrinsic {
                symbol, graph_safe, ..
            } => (symbol.to_string(), graph_safe),
        };
        let spec = GraphNodeSpec::clean(name).with_dispatch_count(self.op.dispatch_count());
        if !graph_safe && self.backend.native_graph_kind().supports_capture() {
            spec.with_mid_graph_flush(true)
        } else {
            spec
        }
    }

    pub fn audit_graph(&self) -> GraphCaptureAudit {
        let mut audit = GraphCaptureAudit::new(self.backend.native_graph_contract());
        audit.record_node(&self.graph_node_spec());
        audit.finalize(1);
        audit
    }
}

/// Complete lowering decision returned by [`resolve_lowering`].
#[derive(Clone, Debug, PartialEq)]
pub struct LoweringDecision {
    pub op: OpKind,
    pub backend: BackendKind,
    pub chosen: LoweringTier,
    pub fell_back_to_dsl: bool,
    pub reason: String,
    pub graph_audit: GraphCaptureAudit,
}

const fn t2(
    symbol: &'static str,
    required_isa: RequiredIsa,
    graph_safe: bool,
    parity_tolerance: f32,
) -> LoweringTier {
    LoweringTier::VerifiedIntrinsic {
        symbol,
        required_isa,
        graph_safe,
        parity_tolerance,
    }
}

/// Look up the static registry entry for `(op, backend)` (85/85 total coverage, zero gaps).
pub const fn lookup_entry(op: OpKind, backend: BackendKind) -> RegistryEntry {
    use BackendKind as B;
    use LoweringTier::PortableDsl as T1;
    use OpKind as O;
    use RequiredIsa as I;

    let preferred = match (backend, op) {
        // CUDA (sm_80..sm_121a)
        (B::Cuda, O::Nvfp4Gemm) => t2(
            "hanzo_sm121a_tcgen05_nvfp4_gemm",
            I::Tcgen05Nvfp4,
            true,
            1e-2,
        ),
        (B::Cuda, O::Mxfp4Gemm) => t2(
            "hanzo_sm121a_tcgen05_mxfp4_gemm",
            I::Tcgen05Nvfp4,
            true,
            1e-2,
        ),
        (B::Cuda, O::FusedRmsNormNvfp4) => t2(
            "hanzo_sm121a_tcgen05_fused_rmsnorm_nvfp4",
            I::Tcgen05Nvfp4,
            true,
            1e-2,
        ),
        (B::Cuda, O::FusedSwigluNvfp4) => t2(
            "hanzo_sm121a_tcgen05_fused_swiglu_nvfp4",
            I::Tcgen05Nvfp4,
            true,
            1e-2,
        ),
        (B::Cuda, O::TrellisDecode) => t2(
            "hanzo_sm121a_tcgen05_trellis_decode",
            I::Tcgen05Nvfp4,
            true,
            5e-3,
        ),
        (B::Cuda, O::TrellisPrefill) => t2(
            "hanzo_sm121a_tcgen05_trellis_prefill",
            I::Tcgen05Nvfp4,
            true,
            5e-3,
        ),
        (B::Cuda, O::TrellisMoe) => t2(
            "hanzo_sm121a_tcgen05_trellis_moe",
            I::Tcgen05Nvfp4,
            true,
            5e-3,
        ),
        (B::Cuda, O::Pq2Matmul) => t2("hanzo_cuda_dp4a_pq2_matmul", I::Dp4a, true, 2e-3),
        (B::Cuda, O::Ptq1Matmul) => t2("hanzo_cuda_dp4a_ptq1_matmul", I::Dp4a, true, 2e-3),
        (B::Cuda, O::FlashAttn) => t2("hanzo_cuda_mma_flash_attn", I::Fp8Mma, true, 2e-3),
        (B::Cuda, O::Sdpa) => t2("hanzo_cuda_mma_sdpa", I::Fp8Mma, true, 2e-3),
        (B::Cuda, O::Dflash2Qsa) => t2("hanzo_cuda_mma_dflash2_qsa", I::Fp8Mma, true, 2e-3),
        (B::Cuda, O::GroupedMoe) => t2("hanzo_cuda_mma_grouped_moe", I::Fp8Mma, true, 2e-3),
        (B::Cuda, O::TrellisFwht | O::GdnRecurrence | O::RmsNorm | O::Rope) => T1,

        // ROCm (gfx1151 / gfx1201 / gfx942 / gfx950)
        (B::Rocm, O::Nvfp4Gemm) => t2("hanzo_rocm_mfma_nvfp4_gemm", I::AmdMfma, true, 1e-2),
        (B::Rocm, O::Mxfp4Gemm) => t2("hanzo_rocm_mfma_mxfp4_gemm", I::AmdMfma, true, 1e-2),
        (B::Rocm, O::FusedRmsNormNvfp4) => t2(
            "hanzo_rocm_mfma_fused_rmsnorm_nvfp4",
            I::AmdMfma,
            true,
            1e-2,
        ),
        (B::Rocm, O::FusedSwigluNvfp4) => {
            t2("hanzo_rocm_mfma_fused_swiglu_nvfp4", I::AmdMfma, true, 1e-2)
        }
        (B::Rocm, O::Pq2Matmul) => t2("hanzo_rocm_sdot4_pq2_matmul", I::Dp4a, true, 2e-3),
        (B::Rocm, O::Ptq1Matmul) => t2("hanzo_rocm_sdot4_ptq1_matmul", I::Dp4a, true, 2e-3),
        (B::Rocm, O::TrellisDecode) => t2(
            "hanzo_rocm_wmma_trellis_decode",
            I::AmdMfmaOrWmma,
            true,
            5e-3,
        ),
        (B::Rocm, O::TrellisPrefill) => t2(
            "hanzo_rocm_wmma_trellis_prefill",
            I::AmdMfmaOrWmma,
            true,
            5e-3,
        ),
        (B::Rocm, O::TrellisMoe) => t2("hanzo_rocm_wmma_trellis_moe", I::AmdMfmaOrWmma, true, 5e-3),
        (B::Rocm, O::FlashAttn) => t2("hanzo_rocm_wmma_flash_attn", I::AmdMfmaOrWmma, true, 2e-3),
        (B::Rocm, O::Sdpa) => t2("hanzo_rocm_wmma_sdpa", I::AmdMfmaOrWmma, true, 2e-3),
        (B::Rocm, O::Dflash2Qsa) => t2("hanzo_rocm_wmma_dflash2_qsa", I::AmdMfmaOrWmma, true, 2e-3),
        (B::Rocm, O::GroupedMoe) => t2("hanzo_rocm_wmma_grouped_moe", I::AmdMfmaOrWmma, true, 2e-3),
        (B::Rocm, O::TrellisFwht | O::GdnRecurrence | O::RmsNorm | O::Rope) => T1,

        // Metal (Apple7..Apple10 Steel simdgroup_float8x8)
        (B::Metal, O::Pq2Matmul) => t2("steel_pq2_0_simdgroup_f8x8", I::SimdgroupF8x8, true, 2e-3),
        (B::Metal, O::Ptq1Matmul) => {
            t2("steel_ptq1_0_simdgroup_f8x8", I::SimdgroupF8x8, true, 2e-3)
        }
        (B::Metal, O::Nvfp4Gemm) => t2("steel_nvfp4_simdgroup_f8x8", I::SimdgroupF8x8, true, 1e-2),
        (B::Metal, O::Mxfp4Gemm) => t2("steel_mxfp4_simdgroup_f8x8", I::SimdgroupF8x8, true, 1e-2),
        (B::Metal, O::FusedRmsNormNvfp4) => t2(
            "steel_fused_rmsnorm_nvfp4_f8x8",
            I::SimdgroupF8x8,
            true,
            1e-2,
        ),
        (B::Metal, O::FusedSwigluNvfp4) => t2(
            "steel_fused_swiglu_nvfp4_f8x8",
            I::SimdgroupF8x8,
            true,
            1e-2,
        ),
        (B::Metal, O::TrellisDecode) => {
            t2("steel_trellis_decode_f8x8", I::SimdgroupF8x8, true, 5e-3)
        }
        (B::Metal, O::TrellisPrefill) => {
            t2("steel_trellis_prefill_f8x8", I::SimdgroupF8x8, true, 5e-3)
        }
        (B::Metal, O::TrellisMoe) => t2("steel_trellis_moe_f8x8", I::SimdgroupF8x8, true, 5e-3),
        (B::Metal, O::FlashAttn) => t2("steel_flash_attn_f8x8", I::SimdgroupF8x8, true, 2e-3),
        (B::Metal, O::Sdpa) => t2("steel_sdpa_f8x8", I::SimdgroupF8x8, true, 2e-3),
        (B::Metal, O::Dflash2Qsa) => t2("steel_dflash2_qsa_f8x8", I::SimdgroupF8x8, true, 2e-3),
        (B::Metal, O::GroupedMoe) => t2("steel_grouped_moe_f8x8", I::SimdgroupF8x8, true, 2e-3),
        (B::Metal, O::TrellisFwht | O::GdnRecurrence | O::RmsNorm | O::Rope) => T1,

        // Vulkan 1.3 (VK_KHR_cooperative_matrix + OpSDot)
        (B::Vulkan, O::Pq2Matmul) => t2("hanzo_vk_sdot_pq2_matmul", I::Dp4a, true, 2e-3),
        (B::Vulkan, O::Ptq1Matmul) => t2("hanzo_vk_sdot_ptq1_matmul", I::Dp4a, true, 2e-3),
        (B::Vulkan, O::Nvfp4Gemm) => t2(
            "hanzo_vk_coopmat_nvfp4_gemm",
            I::VulkanCoopMatrix,
            true,
            1e-2,
        ),
        (B::Vulkan, O::Mxfp4Gemm) => t2(
            "hanzo_vk_coopmat_mxfp4_gemm",
            I::VulkanCoopMatrix,
            true,
            1e-2,
        ),
        (B::Vulkan, O::FusedRmsNormNvfp4) => t2(
            "hanzo_vk_coopmat_fused_rmsnorm_nvfp4",
            I::VulkanCoopMatrix,
            true,
            1e-2,
        ),
        (B::Vulkan, O::FusedSwigluNvfp4) => t2(
            "hanzo_vk_coopmat_fused_swiglu_nvfp4",
            I::VulkanCoopMatrix,
            true,
            1e-2,
        ),
        (B::Vulkan, O::TrellisDecode) => t2(
            "hanzo_vk_coopmat_trellis_decode",
            I::VulkanCoopMatrix,
            true,
            5e-3,
        ),
        (B::Vulkan, O::TrellisPrefill) => t2(
            "hanzo_vk_coopmat_trellis_prefill",
            I::VulkanCoopMatrix,
            true,
            5e-3,
        ),
        (B::Vulkan, O::TrellisMoe) => t2(
            "hanzo_vk_coopmat_trellis_moe",
            I::VulkanCoopMatrix,
            true,
            5e-3,
        ),
        (B::Vulkan, O::FlashAttn) => t2(
            "hanzo_vk_coopmat_flash_attn",
            I::VulkanCoopMatrix,
            true,
            2e-3,
        ),
        (B::Vulkan, O::Sdpa) => t2("hanzo_vk_coopmat_sdpa", I::VulkanCoopMatrix, true, 2e-3),
        (B::Vulkan, O::Dflash2Qsa) => t2(
            "hanzo_vk_coopmat_dflash2_qsa",
            I::VulkanCoopMatrix,
            true,
            2e-3,
        ),
        (B::Vulkan, O::GroupedMoe) => t2(
            "hanzo_vk_coopmat_grouped_moe",
            I::VulkanCoopMatrix,
            true,
            2e-3,
        ),
        (B::Vulkan, O::TrellisFwht | O::GdnRecurrence | O::RmsNorm | O::Rope) => T1,

        // CPU (AMX / AVX-512 / NEON)
        (B::Cpu, O::Pq2Matmul) => t2("hanzo_cpu_amx_pq2_matmul", I::CpuAmx, false, 2e-3),
        (B::Cpu, O::Ptq1Matmul) => t2("hanzo_cpu_amx_ptq1_matmul", I::CpuAmx, false, 2e-3),
        (B::Cpu, O::Nvfp4Gemm) => t2("hanzo_cpu_amx_nvfp4_gemm", I::CpuAmx, false, 1e-2),
        (B::Cpu, O::Mxfp4Gemm) => t2("hanzo_cpu_amx_mxfp4_gemm", I::CpuAmx, false, 1e-2),
        (B::Cpu, O::TrellisDecode) => t2("hanzo_cpu_amx_trellis_decode", I::CpuAmx, false, 5e-3),
        (B::Cpu, O::TrellisPrefill) => t2("hanzo_cpu_amx_trellis_prefill", I::CpuAmx, false, 5e-3),
        (B::Cpu, O::TrellisMoe) => t2("hanzo_cpu_amx_trellis_moe", I::CpuAmx, false, 5e-3),
        (B::Cpu, O::GroupedMoe) => t2("hanzo_cpu_amx_grouped_moe", I::CpuAmx, false, 2e-3),
        (
            B::Cpu,
            O::FusedRmsNormNvfp4
            | O::FusedSwigluNvfp4
            | O::TrellisFwht
            | O::FlashAttn
            | O::Sdpa
            | O::GdnRecurrence
            | O::Dflash2Qsa
            | O::RmsNorm
            | O::Rope,
        ) => T1,
    };

    RegistryEntry {
        op,
        backend,
        preferred,
    }
}

fn audited_dsl(
    op: OpKind,
    backend: BackendKind,
    contract: NativeGraphContract,
    prefix: &str,
    fell_back_to_dsl: bool,
    reason: String,
) -> LoweringDecision {
    let mut audit = GraphCaptureAudit::new(contract);
    let node = GraphNodeSpec::clean(format!("{prefix}:{}:{}", backend.as_str(), op.as_str()))
        .with_dispatch_count(op.dispatch_count());
    audit.record_node(&node);
    audit.finalize(1);
    LoweringDecision {
        op,
        backend,
        chosen: LoweringTier::PortableDsl,
        fell_back_to_dsl,
        reason,
        graph_audit: audit,
    }
}

/// Resolve the lowering tier for `op` on `caps`, enforcing ISA availability and
/// [`NativeGraphContract`] compatibility with deterministic fallback to Tier-1 Portable DSL.
pub fn resolve_lowering(op: OpKind, caps: &DeviceCapabilities) -> LoweringDecision {
    let entry = lookup_entry(op, caps.backend);
    let contract = caps.native_graph_contract();

    match entry.preferred {
        LoweringTier::PortableDsl => audited_dsl(
            op,
            caps.backend,
            contract,
            "dsl",
            false,
            "tier1 portable CubeCL DSL is optimal for this op/backend".into(),
        ),
        tier @ LoweringTier::VerifiedIntrinsic {
            symbol,
            required_isa,
            graph_safe,
            ..
        } => {
            if !required_isa.is_satisfied_by(caps) {
                return audited_dsl(
                    op,
                    caps.backend,
                    contract,
                    "dsl-fallback",
                    true,
                    format!(
                        "fallback to Tier-1 DSL: `{symbol}` requires ISA `{}` absent on `{}` ({})",
                        required_isa.as_str(),
                        caps.device_name,
                        caps.isa_arch
                    ),
                );
            }

            let node = entry.graph_node_spec();
            let graph_ok = !contract.supports_capture()
                || (graph_safe && validate_graph_node(&contract, &node).is_ok());
            if !graph_ok {
                return audited_dsl(
                    op,
                    caps.backend,
                    contract,
                    "dsl-graph-safe",
                    true,
                    format!(
                        "fallback to Tier-1 DSL: `{symbol}` rejected by {} contract",
                        contract.kind.as_str()
                    ),
                );
            }

            let mut audit = GraphCaptureAudit::new(contract);
            audit.record_node(&node);
            audit.finalize(1);
            LoweringDecision {
                op,
                backend: caps.backend,
                chosen: tier,
                fell_back_to_dsl: false,
                reason: format!(
                    "tier2 verified intrinsic `{symbol}` enabled via ISA `{}`",
                    required_isa.as_str()
                ),
                graph_audit: audit,
            }
        }
    }
}

/// One cell of the `17 ops × 5 architectures` lowering coverage matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct CoverageCell {
    pub op: OpKind,
    pub backend: BackendKind,
    pub flagship_decision: LoweringDecision,
    pub baseline_decision: LoweringDecision,
    pub graph_capable: bool,
    pub graph_audit_clean: bool,
}

/// Full coverage report across every [`OpKind`] and every [`BackendKind`].
#[derive(Clone, Debug)]
pub struct CoverageMatrix {
    pub cells: Vec<CoverageCell>,
}

impl CoverageMatrix {
    pub fn total_cells(&self) -> usize {
        self.cells.len()
    }
    pub fn expected_cells() -> usize {
        OpKind::ALL.len() * BackendKind::ALL.len()
    }
    pub fn is_complete(&self) -> bool {
        self.cells.len() == Self::expected_cells()
    }
    pub fn tier2_flagship_count(&self) -> usize {
        self.cells
            .iter()
            .filter(|c| c.flagship_decision.chosen.is_verified_intrinsic())
            .count()
    }
    pub fn tier1_flagship_count(&self) -> usize {
        self.total_cells() - self.tier2_flagship_count()
    }
    pub fn baseline_fallback_count(&self) -> usize {
        self.cells
            .iter()
            .filter(|c| c.baseline_decision.fell_back_to_dsl)
            .count()
    }
    pub fn all_graph_capable_clean(&self) -> bool {
        self.cells
            .iter()
            .filter(|c| c.graph_capable)
            .all(|c| c.graph_audit_clean)
    }
    pub fn graph_violations(&self) -> Vec<GraphViolation> {
        let mut out = Vec::new();
        for c in &self.cells {
            if c.graph_capable {
                out.extend(c.flagship_decision.graph_audit.violations.iter().cloned());
                out.extend(c.baseline_decision.graph_audit.violations.iter().cloned());
            }
        }
        out
    }
    pub fn summary(&self) -> String {
        format!(
            "coverage={}/{} (100%={}) tier2_flagship={} tier1_flagship={} baseline_fallbacks={} graph_audits_clean={}",
            self.total_cells(),
            Self::expected_cells(),
            self.is_complete(),
            self.tier2_flagship_count(),
            self.tier1_flagship_count(),
            self.baseline_fallback_count(),
            self.all_graph_capable_clean(),
        )
    }
}

fn flagship_and_baseline(backend: BackendKind) -> (DeviceCapabilities, DeviceCapabilities) {
    match backend {
        BackendKind::Cuda => (
            DeviceCapabilities::nvidia_blackwell_gb10(),
            DeviceCapabilities::nvidia_ampere_sm80(),
        ),
        BackendKind::Rocm => (
            DeviceCapabilities::amd_rocm_arch("gfx950"),
            DeviceCapabilities::amd_strix_halo_gfx1151(),
        ),
        BackendKind::Metal => {
            let flagship =
                DeviceCapabilities::apple_metal("Apple10", "Apple M4 Max", 40, 128u64 << 30);
            let mut baseline =
                DeviceCapabilities::apple_metal("Apple7", "Apple M1", 8, 16u64 << 30);
            baseline.tensor_isa.simdgroup_f8x8 = false;
            (flagship, baseline)
        }
        BackendKind::Vulkan => (
            DeviceCapabilities::vulkan_1_3(true),
            DeviceCapabilities::vulkan_1_3(false),
        ),
        BackendKind::Cpu => (
            DeviceCapabilities::cpu_preset("amx", true),
            DeviceCapabilities::cpu_preset("avx2", false),
        ),
    }
}

/// Build the full `17 ops × 5 architectures = 85` lowering coverage matrix.
pub fn coverage_matrix() -> CoverageMatrix {
    let mut cells = Vec::with_capacity(CoverageMatrix::expected_cells());
    for backend in BackendKind::ALL {
        let (flagship, baseline) = flagship_and_baseline(backend);
        let graph_capable =
            NativeGraphContract::for_kind(backend.native_graph_kind()).supports_capture();
        for op in OpKind::ALL {
            let flagship_decision = resolve_lowering(op, &flagship);
            let baseline_decision = resolve_lowering(op, &baseline);
            let graph_audit_clean = !graph_capable
                || (flagship_decision.graph_audit.is_clean()
                    && baseline_decision.graph_audit.is_clean());
            cells.push(CoverageCell {
                op,
                backend,
                flagship_decision,
                baseline_decision,
                graph_capable,
                graph_audit_clean,
            });
        }
    }
    CoverageMatrix { cells }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_matrix_is_100_percent_complete_and_graph_capture_clean() {
        let matrix = coverage_matrix();
        assert_eq!(matrix.total_cells(), 17 * 5);
        assert!(matrix.is_complete());
        assert!(
            matrix.all_graph_capable_clean(),
            "graph violations: {:?}",
            matrix.graph_violations()
        );
        assert!(matrix.tier2_flagship_count() > 50);
        assert!(matrix.baseline_fallback_count() > 20);
        eprintln!("[intrinsics] {}", matrix.summary());
    }

    #[test]
    fn blackwell_hits_tcgen05_and_ampere_falls_back_to_portable_dsl() {
        let gb10 = DeviceCapabilities::nvidia_blackwell_gb10();
        let a100 = DeviceCapabilities::nvidia_ampere_sm80();
        for op in [
            OpKind::Nvfp4Gemm,
            OpKind::Mxfp4Gemm,
            OpKind::FusedRmsNormNvfp4,
            OpKind::FusedSwigluNvfp4,
            OpKind::TrellisDecode,
            OpKind::TrellisPrefill,
            OpKind::TrellisMoe,
        ] {
            let d_gb10 = resolve_lowering(op, &gb10);
            assert!(matches!(
                d_gb10.chosen,
                LoweringTier::VerifiedIntrinsic {
                    required_isa: RequiredIsa::Tcgen05Nvfp4,
                    graph_safe: true,
                    ..
                }
            ));
            assert!(!d_gb10.fell_back_to_dsl && d_gb10.graph_audit.is_clean());

            let d_a100 = resolve_lowering(op, &a100);
            assert_eq!(d_a100.chosen, LoweringTier::PortableDsl);
            assert!(d_a100.fell_back_to_dsl && d_a100.graph_audit.is_clean());
        }
    }

    #[test]
    fn apple_metal_steel_rocm_mfma_wmma_and_vulkan_coop_matrix_resolve_cleanly() {
        let m1_max = DeviceCapabilities::apple_metal("Apple7", "Apple M1 Max", 32, 64 << 30);
        let d_pq2 = resolve_lowering(OpKind::Pq2Matmul, &m1_max);
        assert!(matches!(
            d_pq2.chosen,
            LoweringTier::VerifiedIntrinsic {
                symbol: "steel_pq2_0_simdgroup_f8x8",
                required_isa: RequiredIsa::SimdgroupF8x8,
                graph_safe: true,
                ..
            }
        ));
        assert!(d_pq2.graph_audit.is_clean());

        let strix = DeviceCapabilities::amd_strix_halo_gfx1151();
        let d_strix_nvfp4 = resolve_lowering(OpKind::Nvfp4Gemm, &strix);
        assert_eq!(d_strix_nvfp4.chosen, LoweringTier::PortableDsl);
        assert!(d_strix_nvfp4.fell_back_to_dsl);
        assert!(resolve_lowering(OpKind::FlashAttn, &strix)
            .chosen
            .is_verified_intrinsic());

        let mi350 = DeviceCapabilities::amd_rocm_arch("gfx950");
        let d_mi350 = resolve_lowering(OpKind::Nvfp4Gemm, &mi350);
        assert!(d_mi350.chosen.is_verified_intrinsic() && d_mi350.graph_audit.is_clean());

        assert!(
            resolve_lowering(OpKind::FlashAttn, &DeviceCapabilities::vulkan_1_3(true))
                .chosen
                .is_verified_intrinsic()
        );
        let d_vk_base = resolve_lowering(OpKind::FlashAttn, &DeviceCapabilities::vulkan_1_3(false));
        assert_eq!(d_vk_base.chosen, LoweringTier::PortableDsl);
        assert!(d_vk_base.fell_back_to_dsl);
    }

    #[test]
    fn every_registry_entry_on_gpu_targets_passes_graph_capture_audit() {
        for backend in BackendKind::ALL {
            if !backend.native_graph_kind().supports_capture() {
                continue;
            }
            for op in OpKind::ALL {
                let audit = lookup_entry(op, backend).audit_graph();
                assert!(
                    audit.is_clean(),
                    "entry ({backend:?}, {op:?}) failed GraphCaptureAudit: {:?}",
                    audit.violations
                );
            }
        }
    }
}
