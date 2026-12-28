//! Physics-first hardware autodiscovery (`HwDiscovery`) across all 5 hardware architectures:
//! CUDA (`sm_80..sm_121a`), ROCm (`gfx1151`/`gfx1201`/`gfx942`/`gfx950`), Metal (`Apple7..Apple10`),
//! Vulkan 1.3, and CPU (`amx`/`avx512`/`avx2`/`neon`).
//!
//! Zero timers, zero background watchers, zero polling loops: discovery is strictly event-driven and
//! cached at `<cache_root>/hanzo-kernel/hw/<hw_fp>.json`, where `hw_fp` is the deterministic FIPS
//! 180-4 SHA-256 hex digest of `(backend, device_name, isa_arch, driver_version, memory_bytes,
//! kernel_rev)`. Any driver, silicon, or kernel revision change produces a new `hw_fp` and cleanly
//! invalidates both the hardware profile and downstream autotune caches.

use std::path::{Path, PathBuf};

use crate::compiler::HwProfile;
use crate::graph_contract::{NativeGraphContract, NativeGraphKind};
use crate::island::Target;

#[path = "discovery_probes.rs"]
mod probes;

pub use probes::CpuPhysicsProbe;
#[cfg(feature = "metal")]
pub use probes::MetalPhysicsProbe;
use probes::{detect_host_memory_bytes, sha256_hex_fields};

/// Current kernel crate revision folded into [`DeviceCapabilities::hw_fp`].
pub const KERNEL_REV: &str = env!("CARGO_PKG_VERSION");

/// The 5 first-class hardware execution architectures supported by `hanzo-kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Cpu,
}

impl BackendKind {
    pub const ALL: [BackendKind; 5] =
        [Self::Cuda, Self::Rocm, Self::Metal, Self::Vulkan, Self::Cpu];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "cuda" => Some(Self::Cuda),
            "rocm" | "hip" => Some(Self::Rocm),
            "metal" => Some(Self::Metal),
            "vulkan" => Some(Self::Vulkan),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub const fn native_graph_kind(self) -> NativeGraphKind {
        match self {
            Self::Cuda => NativeGraphKind::CudaGraph,
            Self::Rocm => NativeGraphKind::HipGraph,
            Self::Metal => NativeGraphKind::MetalCommandGraph,
            Self::Vulkan => NativeGraphKind::VulkanCommandGraph,
            Self::Cpu => NativeGraphKind::CpuDirect,
        }
    }

    pub const fn native_graph_contract(self) -> NativeGraphContract {
        NativeGraphContract::for_kind(self.native_graph_kind())
    }

    pub const fn to_island_target(self) -> Target {
        match self {
            Self::Cuda => Target::Cuda,
            Self::Rocm => Target::Rocm,
            Self::Metal => Target::Metal,
            Self::Vulkan => Target::Vulkan,
            Self::Cpu => Target::Cpu,
        }
    }

    pub const fn from_hw_profile(hw: HwProfile) -> Self {
        match hw {
            HwProfile::NvidiaGb10 | HwProfile::NvidiaDatacenter => Self::Cuda,
            HwProfile::AmdRadeon8060S
            | HwProfile::AmdRdna35Handheld
            | HwProfile::AmdRdna2Console
            | HwProfile::AmdInstinct
            | HwProfile::AmdXdna2Npu => Self::Rocm,
            HwProfile::AppleM1Max | HwProfile::AppleM4Max => Self::Metal,
            HwProfile::VulkanWave32 | HwProfile::VulkanWave64 => Self::Vulkan,
            HwProfile::Arm64Neon | HwProfile::X86Avx512 => Self::Cpu,
        }
    }
}

/// Matrix / tensor-core ISA capability flags discovered for a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TensorCoreFlags {
    pub tcgen05_nvfp4: bool,
    pub fp8_mma: bool,
    pub dp4a: bool,
    pub simdgroup_f8x8: bool,
    pub mfma: bool,
    pub wmma: bool,
    pub coop_matrix: bool,
    pub amx: bool,
}

impl TensorCoreFlags {
    pub const fn any_matrix_unit(self) -> bool {
        self.tcgen05_nvfp4
            || self.fp8_mma
            || self.simdgroup_f8x8
            || self.mfma
            || self.wmma
            || self.coop_matrix
            || self.amx
    }
}

/// Full microarchitectural capability record for one hardware device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub backend: BackendKind,
    pub device_name: String,
    pub isa_arch: String,
    pub driver_version: String,
    pub kernel_rev: String,
    pub compute_units: u32,
    pub warp_width: u32,
    pub shared_mem_per_block_bytes: usize,
    pub l2_cache_bytes: usize,
    pub memory_bytes: u64,
    pub unified_memory: bool,
    pub working_set_floor_bytes: usize,
    pub tensor_isa: TensorCoreFlags,
    pub native_graph: NativeGraphKind,
}

impl DeviceCapabilities {
    #[allow(clippy::too_many_arguments)]
    fn make(
        backend: BackendKind,
        name: impl Into<String>,
        isa: impl Into<String>,
        driver: impl Into<String>,
        cu: u32,
        warp: u32,
        smem: usize,
        l2: usize,
        mem: u64,
        unified: bool,
        ws_floor: usize,
        tensor_isa: TensorCoreFlags,
    ) -> Self {
        Self {
            backend,
            device_name: name.into(),
            isa_arch: isa.into(),
            driver_version: driver.into(),
            kernel_rev: KERNEL_REV.into(),
            compute_units: cu,
            warp_width: warp,
            shared_mem_per_block_bytes: smem,
            l2_cache_bytes: l2,
            memory_bytes: mem,
            unified_memory: unified,
            working_set_floor_bytes: ws_floor,
            tensor_isa,
            native_graph: backend.native_graph_kind(),
        }
    }

    /// Deterministic FIPS 180-4 SHA-256 hex digest of
    /// `(backend, device_name, isa_arch, driver_version, memory_bytes, kernel_rev)`.
    pub fn hw_fp(&self) -> String {
        sha256_hex_fields(&[
            b"hanzo-kernel-hw-fp-v1",
            self.backend.as_str().as_bytes(),
            self.device_name.as_bytes(),
            self.isa_arch.as_bytes(),
            self.driver_version.as_bytes(),
            &self.memory_bytes.to_le_bytes(),
            self.kernel_rev.as_bytes(),
        ])
    }

    pub fn with_kernel_rev(mut self, rev: impl Into<String>) -> Self {
        self.kernel_rev = rev.into();
        self
    }

    pub const fn native_graph_contract(&self) -> NativeGraphContract {
        NativeGraphContract::for_kind(self.native_graph)
    }

    pub fn nvidia_blackwell_gb10() -> Self {
        let isa = TensorCoreFlags {
            tcgen05_nvfp4: true,
            fp8_mma: true,
            dp4a: true,
            wmma: true,
            ..Default::default()
        };
        Self::make(
            BackendKind::Cuda,
            "NVIDIA GB10",
            "sm_121a",
            "cuda-13.0",
            48,
            32,
            100 << 10,
            24 << 20,
            128 << 30,
            true,
            64 << 20,
            isa,
        )
    }

    pub fn nvidia_ampere_sm80() -> Self {
        let isa = TensorCoreFlags {
            dp4a: true,
            wmma: true,
            ..Default::default()
        };
        Self::make(
            BackendKind::Cuda,
            "NVIDIA A100",
            "sm_80",
            "cuda-12.8",
            108,
            32,
            164 << 10,
            40 << 20,
            80 << 30,
            false,
            96 << 20,
            isa,
        )
    }

    pub fn amd_strix_halo_gfx1151() -> Self {
        let isa = TensorCoreFlags {
            dp4a: true,
            wmma: true,
            ..Default::default()
        };
        Self::make(
            BackendKind::Rocm,
            "AMD Radeon 8060S",
            "gfx1151",
            "rocm-7.13",
            40,
            32,
            64 << 10,
            32 << 20,
            128 << 30,
            true,
            96 << 20,
            isa,
        )
    }

    pub fn amd_rocm_arch(isa: &str) -> Self {
        let cdna = matches!(isa, "gfx942" | "gfx950");
        let name = match isa {
            "gfx950" => "AMD Instinct MI350X",
            "gfx942" => "AMD Instinct MI300X",
            "gfx1201" => "AMD Radeon RX 9070 XT",
            _ => isa,
        };
        let flags = TensorCoreFlags {
            fp8_mma: true,
            dp4a: true,
            mfma: cdna,
            wmma: !cdna,
            ..Default::default()
        };
        Self::make(
            BackendKind::Rocm,
            name,
            isa,
            "rocm-7.13",
            if cdna { 304 } else { 64 },
            if cdna { 64 } else { 32 },
            64 << 10,
            if cdna { 256 << 20 } else { 64 << 20 },
            if cdna { 192 << 30 } else { 16 << 30 },
            false,
            if cdna { 512 << 20 } else { 128 << 20 },
            flags,
        )
    }

    pub fn apple_metal(isa: &str, name: &str, gpu_cores: u32, memory_bytes: u64) -> Self {
        let flags = TensorCoreFlags {
            simdgroup_f8x8: true,
            amx: true,
            ..Default::default()
        };
        Self::make(
            BackendKind::Metal,
            name,
            isa,
            "metal-3.2",
            gpu_cores,
            32,
            32 << 10,
            48 << 20,
            memory_bytes,
            true,
            128 << 20,
            flags,
        )
    }

    pub fn vulkan_1_3(coop_matrix: bool) -> Self {
        let name = if coop_matrix {
            "Vulkan 1.3 CoopMat GPU"
        } else {
            "Vulkan 1.3 Baseline GPU"
        };
        let flags = TensorCoreFlags {
            dp4a: true,
            coop_matrix,
            ..Default::default()
        };
        Self::make(
            BackendKind::Vulkan,
            name,
            "vulkan-1.3",
            "mesa-radv-25.0",
            40,
            32,
            32 << 10,
            32 << 20,
            16 << 30,
            false,
            64 << 20,
            flags,
        )
    }

    pub fn cpu_preset(isa: &str, amx: bool) -> Self {
        let cu = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4);
        let flags = TensorCoreFlags {
            dp4a: true,
            amx,
            ..Default::default()
        };
        Self::make(
            BackendKind::Cpu,
            format!("Host CPU ({isa})"),
            isa,
            std::env::consts::OS,
            cu,
            1,
            32 << 10,
            16 << 20,
            detect_host_memory_bytes(),
            true,
            64 << 20,
            flags,
        )
    }

    pub fn from_hw_profile(hw: HwProfile) -> Self {
        match hw {
            HwProfile::AppleM1Max => Self::apple_metal("Apple7", "Apple M1 Max", 32, 64 << 30),
            HwProfile::AppleM4Max => Self::apple_metal("Apple10", "Apple M4 Max", 40, 128 << 30),
            HwProfile::NvidiaGb10 => Self::nvidia_blackwell_gb10(),
            HwProfile::NvidiaDatacenter => Self {
                device_name: "NVIDIA Blackwell B200".into(),
                isa_arch: "sm_100".into(),
                compute_units: 148,
                shared_mem_per_block_bytes: 228 << 10,
                l2_cache_bytes: 96 << 20,
                memory_bytes: 192 << 30,
                unified_memory: false,
                working_set_floor_bytes: 256 << 20,
                ..Self::nvidia_blackwell_gb10()
            },
            HwProfile::AmdRadeon8060S | HwProfile::AmdRdna35Handheld | HwProfile::AmdXdna2Npu => {
                Self::amd_strix_halo_gfx1151()
            }
            HwProfile::AmdRdna2Console => Self::amd_rocm_arch("gfx1201"),
            HwProfile::AmdInstinct => Self::amd_rocm_arch("gfx942"),
            HwProfile::VulkanWave32 => Self::vulkan_1_3(true),
            HwProfile::VulkanWave64 => Self {
                warp_width: 64,
                ..Self::vulkan_1_3(false)
            },
            HwProfile::Arm64Neon => Self::cpu_preset("neon", cfg!(target_os = "macos")),
            HwProfile::X86Avx512 => Self::cpu_preset("avx512", false),
        }
    }
}

/// Measured device physics from live micro-probes (or cached from `<hw_fp>.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredPhysics {
    pub mem_bw_gb_s: f64,
    pub compute_tflops: f64,
    pub ridge_point_flops_per_byte: f64,
    pub cb_submit_overhead_us: f64,
    pub cluster_link_gb_s: Option<f64>,
}

impl MeasuredPhysics {
    pub fn new(bw: f64, tflops: f64, cb_us: f64, link: Option<f64>) -> Self {
        let bw = bw.max(1e-6);
        let tflops = tflops.max(1e-9);
        Self {
            mem_bw_gb_s: bw,
            compute_tflops: tflops,
            ridge_point_flops_per_byte: (tflops * 1000.0) / bw,
            cb_submit_overhead_us: cb_us.max(1e-3),
            cluster_link_gb_s: link,
        }
    }
}

/// Event-driven hardware probe interface (no timers, no background threads).
pub trait PhysicsProbe {
    fn probe_capabilities(&self) -> DeviceCapabilities;
    fn measure_physics(&self, caps: &DeviceCapabilities) -> MeasuredPhysics;
}

/// Deterministic static probe for cross-architecture testing and offline planning.
#[derive(Clone, Debug)]
pub struct StaticPhysicsProbe {
    pub caps: DeviceCapabilities,
    pub physics: MeasuredPhysics,
}

impl PhysicsProbe for StaticPhysicsProbe {
    fn probe_capabilities(&self) -> DeviceCapabilities {
        self.caps.clone()
    }
    fn measure_physics(&self, _caps: &DeviceCapabilities) -> MeasuredPhysics {
        self.physics.clone()
    }
}

/// Complete autodiscovery result combining capabilities, measured physics, and cache lineage.
#[derive(Clone, Debug, PartialEq)]
pub struct HwDiscovery {
    pub capabilities: DeviceCapabilities,
    pub physics: MeasuredPhysics,
    pub hw_fp: String,
    pub from_cache: bool,
}

impl HwDiscovery {
    /// Discover hardware once via `probe`, caching under `<cache_root>/hanzo-kernel/hw/<hw_fp>.json`.
    pub fn discover_with_cache<P: PhysicsProbe>(probe: &P, cache_root: &Path) -> Self {
        let capabilities = probe.probe_capabilities();
        let hw_fp = capabilities.hw_fp();
        let path = hw_cache_path(cache_root, &hw_fp);
        if let Some(physics) = load_hw_cache(&path, &hw_fp) {
            return Self {
                capabilities,
                physics,
                hw_fp,
                from_cache: true,
            };
        }
        let physics = probe.measure_physics(&capabilities);
        let _ = save_hw_cache(&path, &hw_fp, &capabilities, &physics);
        Self {
            capabilities,
            physics,
            hw_fp,
            from_cache: false,
        }
    }

    pub fn discover_xdg<P: PhysicsProbe>(probe: &P) -> Self {
        Self::discover_with_cache(probe, &crate::tune::xdg_cache_dir())
    }

    pub fn cache_path(cache_root: &Path, hw_fp: &str) -> PathBuf {
        hw_cache_path(cache_root, hw_fp)
    }
}

// --- Physics-Derived Schedule Pruner & Command-Buffer Batch-Cap Predictor -----------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileCandidate {
    pub name: String,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub warps: u32,
    pub shared_mem_bytes: usize,
    pub registers_per_thread: u32,
    pub requires_tensor_core: bool,
}

impl TileCandidate {
    pub fn arithmetic_intensity(&self) -> f64 {
        let (m, n, k) = (
            self.bm.max(1) as f64,
            self.bn.max(1) as f64,
            self.bk.max(1) as f64,
        );
        (2.0 * m * n * k) / (2.0 * (m * k + k * n)).max(1.0)
    }
}

/// Prune infeasible or physics-misaligned tile schedules and rank survivors best-first.
pub fn prune_tile_candidates(
    caps: &DeviceCapabilities,
    physics: &MeasuredPhysics,
    candidates: &[TileCandidate],
) -> Vec<TileCandidate> {
    let hard_ok: Vec<TileCandidate> = candidates
        .iter()
        .filter(|c| {
            let threads = c.warps.saturating_mul(caps.warp_width.max(1));
            c.warps > 0
                && threads <= 1024
                && c.shared_mem_bytes <= caps.shared_mem_per_block_bytes
                && c.registers_per_thread <= 255
                && (!c.requires_tensor_core || caps.tensor_isa.any_matrix_unit())
        })
        .cloned()
        .collect();
    if hard_ok.is_empty() {
        return hard_ok;
    }
    let occ_ok: Vec<TileCandidate> = hard_ok
        .iter()
        .filter(|c| {
            caps.shared_mem_per_block_bytes == 0
                || c.shared_mem_bytes.saturating_mul(2) <= caps.shared_mem_per_block_bytes
        })
        .cloned()
        .collect();
    let mut survivors = if occ_ok.is_empty() { hard_ok } else { occ_ok };
    let ridge = physics.ridge_point_flops_per_byte.max(1.0);
    survivors.sort_by(|a, b| {
        tile_score(b, caps, ridge)
            .total_cmp(&tile_score(a, caps, ridge))
            .then_with(|| a.name.cmp(&b.name))
    });
    survivors
}

fn tile_score(c: &TileCandidate, caps: &DeviceCapabilities, ridge: f64) -> f64 {
    let roofline = (c.arithmetic_intensity() / ridge).min(1.0);
    let tc = if c.requires_tensor_core && caps.tensor_isa.any_matrix_unit() {
        1.25
    } else {
        1.0
    };
    let reg = if c.registers_per_thread > 128 {
        0.75
    } else {
        1.0
    };
    roofline * tc * reg * ((c.warps as f64).min(8.0) / 4.0).clamp(0.5, 1.5)
}

/// Predict optimal coalesced command-buffer dispatch cap bounded by [`NativeGraphContract`].
pub fn predict_graph_cb_cap(caps: &DeviceCapabilities, physics: &MeasuredPhysics) -> usize {
    let contract = caps.native_graph_contract();
    if !contract.supports_capture() {
        return 1;
    }
    let target = ((physics.cb_submit_overhead_us / 0.05).ceil() as usize).max(64);
    let cu_floor = ((caps.compute_units as usize) * 8).max(64);
    target
        .max(cu_floor)
        .next_power_of_two()
        .clamp(64, contract.max_dispatches_per_buffer)
}

// --- Zero-Dep Persistent JSON Cache & FIPS 180-4 SHA-256 ----------------------------------------

fn hw_cache_path(cache_root: &Path, hw_fp: &str) -> PathBuf {
    cache_root
        .join("hanzo-kernel")
        .join("hw")
        .join(format!("{hw_fp}.json"))
}

fn json_esc(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn save_hw_cache(
    path: &Path,
    fp: &str,
    c: &DeviceCapabilities,
    p: &MeasuredPhysics,
) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let link = p
        .cluster_link_gb_s
        .map_or_else(|| "null".into(), |v| format!("{v:.6}"));
    let body = format!(
        "{{\"hw_fp\":\"{}\",\"backend\":\"{}\",\"device_name\":\"{}\",\"isa_arch\":\"{}\",\"driver_version\":\"{}\",\"kernel_rev\":\"{}\",\"memory_bytes\":{},\"native_graph\":\"{}\",\"mem_bw_gb_s\":{:.6},\"compute_tflops\":{:.6},\"ridge_point_flops_per_byte\":{:.6},\"cb_submit_overhead_us\":{:.6},\"cluster_link_gb_s\":{}}}\n",
        json_esc(fp), c.backend.as_str(), json_esc(&c.device_name), json_esc(&c.isa_arch),
        json_esc(&c.driver_version), json_esc(&c.kernel_rev), c.memory_bytes,
        c.native_graph.as_str(), p.mem_bw_gb_s, p.compute_tflops,
        p.ridge_point_flops_per_byte, p.cb_submit_overhead_us, link,
    );
    std::fs::write(path, body)
}

fn json_field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":");
    let rest = text[text.find(&needle)? + needle.len()..].trim_start();
    if let Some(s) = rest.strip_prefix('"') {
        Some(&s[..s.find('"')?])
    } else {
        let end = rest
            .find(|c: char| matches!(c, ',' | '}' | '\n' | '\r'))
            .unwrap_or(rest.len());
        Some(rest[..end].trim())
    }
}

fn load_hw_cache(path: &Path, expected_fp: &str) -> Option<MeasuredPhysics> {
    let text = std::fs::read_to_string(path).ok()?;
    if json_field(&text, "hw_fp")? != expected_fp {
        return None;
    }
    let bw: f64 = json_field(&text, "mem_bw_gb_s")?.parse().ok()?;
    let tf: f64 = json_field(&text, "compute_tflops")?.parse().ok()?;
    let cb: f64 = json_field(&text, "cb_submit_overhead_us")?.parse().ok()?;
    let link = match json_field(&text, "cluster_link_gb_s") {
        Some("null") | None => None,
        Some(v) => v.parse::<f64>().ok(),
    };
    Some(MeasuredPhysics::new(bw, tf, cb, link))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::probes::sha256_hex_raw;

    fn tmp_cache(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "hanzo-kernel-hw-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn sha256_and_hw_fp_invalidation_work() {
        assert_eq!(
            sha256_hex_raw(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let base = DeviceCapabilities::nvidia_blackwell_gb10();
        let fp1 = base.hw_fp();
        assert_eq!(fp1.len(), 64);
        assert_eq!(fp1, base.hw_fp());
        assert_ne!(
            fp1,
            base.clone()
                .with_kernel_rev(format!("{KERNEL_REV}-other"))
                .hw_fp()
        );
        let mut drv = base.clone();
        drv.driver_version = "cuda-13.1".into();
        assert_ne!(fp1, drv.hw_fp());
    }

    #[test]
    fn live_cpu_discovery_caches_and_invalidates_on_kernel_rev() {
        let dir = tmp_cache("cpu-live");
        let p1 = CpuPhysicsProbe::default();
        let d1 = HwDiscovery::discover_with_cache(&p1, &dir);
        assert!(!d1.from_cache && d1.physics.mem_bw_gb_s > 0.0 && d1.physics.compute_tflops > 0.0);
        assert!(d1.physics.cb_submit_overhead_us > 0.0);
        let d2 = HwDiscovery::discover_with_cache(&p1, &dir);
        assert!(d2.from_cache && d2.hw_fp == d1.hw_fp);
        let d3 = HwDiscovery::discover_with_cache(
            &CpuPhysicsProbe {
                kernel_rev: format!("{KERNEL_REV}-next"),
            },
            &dir,
        );
        assert!(!d3.from_cache && d3.hw_fp != d1.hw_fp);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tile_pruner_and_cb_cap_enforce_physics_limits() {
        let cands = vec![
            TileCandidate {
                name: "small_scalar".into(),
                bm: 16,
                bn: 32,
                bk: 32,
                warps: 2,
                shared_mem_bytes: 8 << 10,
                registers_per_thread: 64,
                requires_tensor_core: false,
            },
            TileCandidate {
                name: "mid_tc".into(),
                bm: 32,
                bn: 64,
                bk: 32,
                warps: 4,
                shared_mem_bytes: 16 << 10,
                registers_per_thread: 96,
                requires_tensor_core: true,
            },
            TileCandidate {
                name: "lds_overflow".into(),
                bm: 128,
                bn: 128,
                bk: 64,
                warps: 8,
                shared_mem_bytes: 96 << 10,
                registers_per_thread: 128,
                requires_tensor_core: true,
            },
        ];
        let apple = DeviceCapabilities::apple_metal("Apple7", "Apple M1 Max", 32, 64 << 30);
        let pa = MeasuredPhysics::new(400.0, 10.4, 25.0, None);
        let kept = prune_tile_candidates(&apple, &pa, &cands);
        assert!(kept.iter().all(|c| c.name != "lds_overflow"));
        assert!(kept.iter().any(|c| c.name == "mid_tc"));
        assert!(
            (64..=apple.native_graph_contract().max_dispatches_per_buffer)
                .contains(&predict_graph_cb_cap(&apple, &pa))
        );

        let vk = DeviceCapabilities::vulkan_1_3(false);
        let kept_vk =
            prune_tile_candidates(&vk, &MeasuredPhysics::new(256.0, 40.0, 40.0, None), &cands);
        assert_eq!(kept_vk.len(), 1);
        assert_eq!(kept_vk[0].name, "small_scalar");
        assert_eq!(
            predict_graph_cb_cap(
                &DeviceCapabilities::cpu_preset("avx512", false),
                &MeasuredPhysics::new(80.0, 2.0, 1.0, None)
            ),
            1
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn live_metal_discovery_probes_real_apple_gpu_and_caches() {
        let dir = tmp_cache("metal-live");
        let probe = MetalPhysicsProbe::default();
        let d1 = HwDiscovery::discover_with_cache(&probe, &dir);
        assert!(!d1.from_cache && d1.capabilities.backend == BackendKind::Metal);
        assert_eq!(
            d1.capabilities.native_graph,
            NativeGraphKind::MetalCommandGraph
        );
        assert!(
            d1.physics.mem_bw_gb_s > 0.0
                && d1.physics.compute_tflops > 0.0
                && d1.physics.cb_submit_overhead_us > 0.0
        );
        let cb_cap = predict_graph_cb_cap(&d1.capabilities, &d1.physics);
        eprintln!(
            "[HwDiscovery LIVE Metal] device={} isa={} cu={} hw_fp={} bw={:.2} GB/s compute={:.3} TFLOPS ridge={:.2} FLOP/B cb_submit={:.1} us cb_cap={}",
            d1.capabilities.device_name,
            d1.capabilities.isa_arch,
            d1.capabilities.compute_units,
            &d1.hw_fp[..16],
            d1.physics.mem_bw_gb_s,
            d1.physics.compute_tflops,
            d1.physics.ridge_point_flops_per_byte,
            d1.physics.cb_submit_overhead_us,
            cb_cap,
        );
        let d2 = HwDiscovery::discover_with_cache(&probe, &dir);
        assert!(d2.from_cache && d2.hw_fp == d1.hw_fp);
        let d3 = HwDiscovery::discover_with_cache(
            &MetalPhysicsProbe {
                kernel_rev: format!("{KERNEL_REV}-revbump"),
            },
            &dir,
        );
        assert!(!d3.from_cache && d3.hw_fp != d1.hw_fp);
        std::fs::remove_dir_all(&dir).ok();
    }
}
