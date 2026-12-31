use std::fmt;

use super::{clamp_pow2_below, BackendApi, DeviceClass, TargetProfile, OCCUPANCY_LDS_BUDGET_BYTES};
use crate::island::Target;

/// Resource footprint and ISA requirements for a single kernel launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaunchSpec {
    /// Human-readable kernel name for error diagnostics.
    pub kernel: &'static str,
    /// Workgroup size along X, Y, Z.
    pub block: (u32, u32, u32),
    /// Total dynamic/static `SharedMemory` bytes allocated by one cube/workgroup.
    pub shared_bytes: usize,
    /// Exact required subgroup width (e.g. `Some(32)` for warp-32 plane intrinsics), if any.
    pub exact_plane_width: Option<u32>,
    /// True if the kernel unconditionally executes `dp4a`/`OpSDotAccSat` without a portable fallback.
    pub requires_dp4a: bool,
    /// True if the kernel unconditionally executes FP16 tensor-core / `cmma` intrinsics.
    pub requires_tensor_core_f16: bool,
    /// True if the kernel unconditionally executes INT8 tensor-core / `cmma` intrinsics.
    pub requires_tensor_core_i8: bool,
    /// True if the kernel requires cooperative multi-thread workgroup barriers & shared reductions.
    pub requires_coop_block: bool,
}

impl LaunchSpec {
    /// Convenience constructor for a 1D workgroup launch with shared memory usage only.
    pub const fn new_1d(kernel: &'static str, threads: u32, shared_bytes: usize) -> Self {
        Self {
            kernel,
            block: (threads, 1, 1),
            shared_bytes,
            exact_plane_width: None,
            requires_dp4a: false,
            requires_tensor_core_f16: false,
            requires_tensor_core_i8: false,
            requires_coop_block: threads > 1,
        }
    }

    /// Total number of invocations per workgroup / cube.
    pub const fn total_threads(&self) -> u32 {
        self.block
            .0
            .saturating_mul(self.block.1)
            .saturating_mul(self.block.2)
    }
}

/// Validation failure returned before dispatching an unsafe / invalid GPU or CPU kernel schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchValidationError {
    /// Workgroup dimension is zero.
    EmptyWorkgroup { kernel: &'static str },
    /// Workgroup total threads or per-axis dimension exceeds backend hardware limits.
    WorkgroupTooLarge {
        kernel: &'static str,
        block: (u32, u32, u32),
        total: u32,
        max_threads: u32,
        max_dim: (u32, u32, u32),
    },
    /// Shared/LDS/threadgroup memory exceeds the target's safe ceiling (e.g. `32 KiB`).
    SharedMemoryExceeded {
        kernel: &'static str,
        requested_bytes: usize,
        limit_bytes: usize,
        api: BackendApi,
    },
    /// Hardware subgroup width does not satisfy the kernel's required plane width.
    IncompatiblePlaneWidth {
        kernel: &'static str,
        required: u32,
        supported_min: u32,
        supported_max: u32,
    },
    /// Required instruction-set feature (DP4A, FP16/INT8 tensor core) is absent on the target.
    UnsupportedCapability {
        kernel: &'static str,
        capability: &'static str,
        api: BackendApi,
        device_class: DeviceClass,
    },
}

impl fmt::Display for LaunchValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyWorkgroup { kernel } => {
                write!(f, "launch validation failed for `{kernel}`: empty workgroup dimension")
            }
            Self::WorkgroupTooLarge {
                kernel,
                block,
                total,
                max_threads,
                max_dim,
            } => write!(
                f,
                "launch validation failed for `{kernel}`: workgroup {block:?} ({total} threads) exceeds target limit {max_threads} threads / {max_dim:?}"
            ),
            Self::SharedMemoryExceeded {
                kernel,
                requested_bytes,
                limit_bytes,
                api,
            } => write!(
                f,
                "launch validation failed for `{kernel}` on {}: shared memory {} B exceeds {} B ceiling",
                api.label(),
                requested_bytes,
                limit_bytes
            ),
            Self::IncompatiblePlaneWidth {
                kernel,
                required,
                supported_min,
                supported_max,
            } => write!(
                f,
                "launch validation failed for `{kernel}`: requires subgroup width {required}, target reports [{supported_min}, {supported_max}]"
            ),
            Self::UnsupportedCapability {
                kernel,
                capability,
                api,
                device_class,
            } => write!(
                f,
                "launch validation failed for `{kernel}` on {} ({device_class:?}): missing required capability `{capability}`",
                api.label()
            ),
        }
    }
}

impl std::error::Error for LaunchValidationError {}

impl TargetProfile {
    /// Validate a concrete [`LaunchSpec`] against this target's limits and capabilities.
    pub fn validate_launch(&self, spec: &LaunchSpec) -> Result<(), LaunchValidationError> {
        let (bx, by, bz) = spec.block;
        if bx == 0 || by == 0 || bz == 0 {
            return Err(LaunchValidationError::EmptyWorkgroup {
                kernel: spec.kernel,
            });
        }
        let total = spec.total_threads();
        let (mx, my, mz) = self.memory.max_cube_dim;
        if total > self.memory.max_workgroup_threads || bx > mx || by > my || bz > mz {
            return Err(LaunchValidationError::WorkgroupTooLarge {
                kernel: spec.kernel,
                block: spec.block,
                total,
                max_threads: self.memory.max_workgroup_threads,
                max_dim: self.memory.max_cube_dim,
            });
        }
        if spec.shared_bytes > self.memory.safe_shared_memory_bytes {
            return Err(LaunchValidationError::SharedMemoryExceeded {
                kernel: spec.kernel,
                requested_bytes: spec.shared_bytes,
                limit_bytes: self.memory.safe_shared_memory_bytes,
                api: self.api,
            });
        }
        if self.target != Target::Cpu {
            if let Some(req_plane) = spec.exact_plane_width {
                if req_plane < self.subgroup.min_width || req_plane > self.subgroup.max_width {
                    return Err(LaunchValidationError::IncompatiblePlaneWidth {
                        kernel: spec.kernel,
                        required: req_plane,
                        supported_min: self.subgroup.min_width,
                        supported_max: self.subgroup.max_width,
                    });
                }
            }
            if spec.requires_dp4a && !self.caps.dp4a_i8 {
                return Err(LaunchValidationError::UnsupportedCapability {
                    kernel: spec.kernel,
                    capability: "dp4a_i8",
                    api: self.api,
                    device_class: self.device_class,
                });
            }
            if spec.requires_tensor_core_f16 && !self.caps.tensor_core_f16 {
                return Err(LaunchValidationError::UnsupportedCapability {
                    kernel: spec.kernel,
                    capability: "tensor_core_f16",
                    api: self.api,
                    device_class: self.device_class,
                });
            }
            if spec.requires_tensor_core_i8 && !self.caps.tensor_core_i8 {
                return Err(LaunchValidationError::UnsupportedCapability {
                    kernel: spec.kernel,
                    capability: "tensor_core_i8",
                    api: self.api,
                    device_class: self.device_class,
                });
            }
        }
        Ok(())
    }

    /// Conservative LDS budget (bytes) for MMQ autotuning on this target.
    pub fn mmq_lds_budget(&self) -> usize {
        self.memory
            .safe_shared_memory_bytes
            .min(OCCUPANCY_LDS_BUDGET_BYTES)
    }

    /// Choose the largest valid power-of-two `nt` (`>= 32`) for `attn::sdpa_blk` that fits both
    /// workgroup thread limits and shared-memory limits (`140 * nt <= safe_shared_memory_bytes`).
    /// For a 32 KiB target (`32768 / 140 = 234`), `requested_nt = 256` cleanly clamps to `128`.
    pub fn recommended_sdpa_blk_nt(&self, requested_nt: usize) -> usize {
        let mem_max_nt = self.memory.safe_shared_memory_bytes / 140;
        let max_nt = mem_max_nt.min(self.memory.max_workgroup_threads as usize);
        if max_nt < 32 {
            // Only possible on extreme 16 KiB WebGPU min-spec (16384 / 140 = 117 >= 64, never <32,
            // but keep guard total).
            return clamp_pow2_below(requested_nt, max_nt.max(1), 1);
        }
        clamp_pow2_below(requested_nt, max_nt, 32)
    }

    /// Choose the largest valid power-of-two block width for `norm::rms_norm_blk` / `add_rmsnorm_blk`.
    pub fn recommended_norm_nt(&self, requested_nt: usize) -> usize {
        let mem_max_nt = self.memory.safe_shared_memory_bytes / std::mem::size_of::<f32>();
        let max_nt = mem_max_nt.min(self.memory.max_workgroup_threads as usize);
        let floor = if self.caps.tg128_tuning {
            128.min(max_nt)
        } else {
            64.min(max_nt)
        };
        let target_req = if self.caps.tg128_tuning && requested_nt > 128 {
            128
        } else {
            requested_nt
        };
        clamp_pow2_below(target_req, max_nt, floor.max(1))
    }

    /// Recommended 1D workgroup thread count for `rope` / elementwise kernels.
    pub fn recommended_rope_block(&self) -> u32 {
        let max_wg = self.memory.max_workgroup_threads;
        if self.caps.tg128_tuning {
            128.min(max_wg).max(1)
        } else {
            64.min(max_wg).max(1)
        }
    }

    /// Recommended subgroup lane split (`1, 2, 4, ... <= subgroup.preferred_width`) for GDN scan.
    pub fn recommended_gdn_lanes(&self, head_dim: usize) -> usize {
        if self.target == Target::Cpu {
            return 1;
        }
        let max_lanes = (self.subgroup.preferred_width as usize).min(head_dim.max(1));
        clamp_pow2_below(max_lanes, max_lanes, 1)
    }

    /// Select the largest valid MMQ tile `(wm, wn, rm, rn)` fitting this target's LDS and workgroup
    /// thread limits, starting from the requested geometry `(wm, wn, rm, rn)`.
    pub fn recommended_mmq_tile(
        &self,
        mut wm: usize,
        mut wn: usize,
        mut rm: usize,
        mut rn: usize,
        coopmat_f16: bool,
    ) -> (usize, usize, usize, usize) {
        let plane = self.subgroup.preferred_width.max(1) as usize;
        let budget = self.mmq_lds_budget();
        let max_wg = self.memory.max_workgroup_threads as usize;
        loop {
            let bm = wm * rm * 16;
            let bn = wn * rn * 16;
            let wg = wm * wn * plane;
            let lds = if coopmat_f16 {
                mmq_coopmat_shared_bytes(bm, bn)
            } else {
                mmq_wmma_shared_bytes(bm, bn)
            };
            if wg <= max_wg && lds <= budget {
                return (wm, wn, rm, rn);
            }
            if rn > 1 {
                rn /= 2;
            } else if rm > 1 {
                rm /= 2;
            } else if wn > 1 {
                wn /= 2;
            } else if wm > 1 {
                wm /= 2;
            } else {
                return (1, 1, 1, 1);
            }
        }
    }
}

/// Shared memory bytes used by `attn::sdpa_blk` (`rm[nt] + rl[nt] + sacc[nt * 33]` in `f32`).
#[inline]
pub const fn sdpa_blk_shared_bytes(nt: usize) -> usize {
    (2 * nt + nt * 33) * std::mem::size_of::<f32>()
}

/// Shared memory bytes used by `mmq::mmq_q4k_wmma_tile` (`sa[bm*32] + sb[bn*32] + ci[bm*bn*4]`).
#[inline]
pub const fn mmq_wmma_shared_bytes(bm: usize, bn: usize) -> usize {
    bm * 32 + bn * 32 + bm * bn * std::mem::size_of::<i32>()
}

/// Shared memory bytes used by `mmq::mmq_q4k_coopmat_tile` (`sa[bm*32] + sb[bn*32]` in `f16`).
#[inline]
pub const fn mmq_coopmat_shared_bytes(bm: usize, bn: usize) -> usize {
    (bm * 32 + bn * 32) * std::mem::size_of::<u16>()
}

/// Shared memory bytes used by fixed 32x64 MMQ kernels (`sa[1024] + sb[2048] + ci[2048] + accf[2048]`).
pub const MMQ_FIXED_32X64_SHARED_BYTES: usize = 1024 + 2048 + 2048 * 4 + 2048 * 4;

/// Shared memory bytes used by `norm::rms_norm_blk` and `norm::add_rmsnorm_blk`.
#[inline]
pub const fn norm_blk_shared_bytes(nt: usize) -> usize {
    nt * std::mem::size_of::<f32>()
}

/// Shared memory bytes used by `quant::moe_route`.
#[inline]
pub const fn moe_route_shared_bytes(n_experts: usize, nt: usize) -> usize {
    (n_experts + nt) * std::mem::size_of::<f32>() + nt * std::mem::size_of::<u32>()
}

/// Shared memory bytes used by `flash::flash_attn` for `(br, bc, head_dim)`.
#[inline]
pub const fn flash_attn_shared_bytes(br: usize, bc: usize, head_dim: usize) -> usize {
    let q_f16 = br * head_dim * 2;
    let s_f32 = br * bc * 4;
    let o_f32 = br * head_dim * 4;
    let row_f32 = 3 * br * 4;
    let k_f16 = bc * head_dim * 2;
    let p_f16 = br * bc * 2;
    let v_f16 = bc * head_dim * 2;
    let ovt_f32 = br * head_dim * 4;
    q_f16 + s_f32 + o_f32 + row_f32 + k_f16 + p_f16 + v_f16 + ovt_f32
}
