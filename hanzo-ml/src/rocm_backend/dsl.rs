//! ROCm/HIP DSL kernel artifact registry, single-compile disk-cached loader, and dispatch seam.
//!
//! Mirrors `cuda_backend::dsl`: every `.hip` file under `src/rocm/dsl/` is generated from
//! `hanzo-kernel`. Use `spirv-offline` for interleaved RoPE and `kernel-gen --target rocm`
//! for the remaining artifacts. Both commands support `--check`. Compiled once per
//! `(arch, rocm_version, artifact)` via `hanzo-rocm-kernels`'s
//! `KernelCache` (which caches `.cso` code objects on disk and resolved `hipFunction_t` handles in
//! memory).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use rocm_rs::hip::Dim3;

use super::device::{DeviceId, RocmDevice};
use super::wrappers::SendSyncDeviceMemory;
use super::{launch_kernel_shmem, RocmStorage, RocmStorageSlice};
use crate::quantized::dsl::{self, QkImpl};
use crate::quantized::GgmlDType;
use crate::{DType, Error, Result};

/// A committed ROCm DSL artifact: generated `.hip` source, cache-safe module name, and entry name.
pub struct RocmDslArtifact {
    pub name: &'static str,
    pub hip: &'static str,
    pub entry: &'static str,
}

macro_rules! rocm_dsl_artifacts {
    ($($name:literal => $entry:literal),* $(,)?) => {
        /// Every committed ROCm DSL artifact name, for diagnostics and drift tests.
        pub const ROCM_DSL_ARTIFACTS: &[&str] = &[$($name),*];
        /// Resolve a committed ROCm DSL artifact by name.
        pub fn kernel_hip(name: &str) -> Result<RocmDslArtifact> {
            match name {
                $($name => Ok(RocmDslArtifact {
                    name: $name,
                    hip: include_str!(concat!("../rocm/dsl/", $name, ".hip")),
                    entry: $entry,
                }),)*
                _ => Err(Error::Msg(format!(
                    "no committed ROCm DSL artifact for '{name}'"
                ))),
            }
        }
    };
}

impl RocmStorage {
    /// One F32 HIP dispatch. Offsets go in pointers so decoding successive
    /// token positions can reuse one constant parameter buffer.
    pub fn rope_i(
        &self,
        layout: &crate::Layout,
        cos: &Self,
        cos_l: &crate::Layout,
        sin: &Self,
        sin_l: &crate::Layout,
    ) -> Result<Self> {
        let (RocmStorageSlice::F32(x), RocmStorageSlice::F32(c), RocmStorageSlice::F32(s)) =
            (&self.slice, &cos.slice, &sin.slice)
        else {
            crate::bail!("HIP rope_i requires F32 buffers")
        };
        if [cos, sin].iter().any(|t| t.device.id() != self.device.id()) {
            crate::bail!("HIP rope_i requires one device")
        }
        let mut plan = crate::rope_plan::RopePlan::new(
            layout, cos_l, sin_l, [x.count(), c.count(), s.count()],
        )?;
        let out = self.device.alloc_dsl_float(plan.count, DType::F32)?;
        if plan.count == 0 {
            return Ok(out);
        }
        plan.params[3..6].fill(0);
        let meta = self.device.dsl_const_u32_slice(&plan.params)?;
        // The shared plan proved contiguous extents and backing-buffer bounds.
        // The stream orders accesses and the device cache keeps graph
        // parameters pinned across replay.
        unsafe {
            self.device.dispatch_dsl_raw(
                "rope_interleaved_strided",
                &[
                    x.offset_ptr(layout.start_offset()),
                    c.offset_ptr(cos_l.start_offset()),
                    s.offset_ptr(sin_l.start_offset()),
                    out.slice.as_ptr(),
                    meta.as_ptr(),
                ],
                plan.grid,
                (64, 1, 1),
            )?;
        }
        Ok(out)
    }
}

rocm_dsl_artifacts! {
    "rope_interleaved_strided" => "rope_interleaved_strided",
    "moe_grouped_q4k_gfx1201" => "moe_grouped_q4k_gfx1201",
    "matvec_pq2_0_gguf_nsg2_nr2_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg2_nr4_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg2_nr8_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg2_nr2_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg2_nr4_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg2_nr8_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg4_nr2_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg4_nr4_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg4_nr8_f32" => "matvec_pq2_0_gguf_f_f32",
    "matvec_pq2_0_gguf_nsg4_nr2_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg4_nr4_bf16" => "matvec_pq2_0_gguf_f_",
    "matvec_pq2_0_gguf_nsg4_nr8_bf16" => "matvec_pq2_0_gguf_f_",
    "matmul_pq2_0_gguf_bm32_f32" => "matmul_pq2_0_gguf_f_f32",
    "matmul_pq2_0_gguf_bm32_bf16" => "matmul_pq2_0_gguf_f_",
    "matmul_pq2_0_gguf_bm64_f32" => "matmul_pq2_0_gguf_f_f32",
    "matmul_pq2_0_gguf_bm64_bf16" => "matmul_pq2_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg2_nr2_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg2_nr4_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg2_nr8_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg2_nr2_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg2_nr4_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg2_nr8_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg4_nr2_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg4_nr4_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg4_nr8_f32" => "matvec_ptq1_0_gguf_f_f32",
    "matvec_ptq1_0_gguf_nsg4_nr2_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg4_nr4_bf16" => "matvec_ptq1_0_gguf_f_",
    "matvec_ptq1_0_gguf_nsg4_nr8_bf16" => "matvec_ptq1_0_gguf_f_",
    "matmul_ptq1_0_gguf_bm32_f32" => "matmul_ptq1_0_gguf_f_f32",
    "matmul_ptq1_0_gguf_bm32_bf16" => "matmul_ptq1_0_gguf_f_",
    "matmul_ptq1_0_gguf_bm64_f32" => "matmul_ptq1_0_gguf_f_f32",
    "matmul_ptq1_0_gguf_bm64_bf16" => "matmul_ptq1_0_gguf_f_",
    // Production GDN (F32 / F16 / BF16 I/O, internal F32 math & state)
    "gdn_conv1d_step_k4_f32" => "gdn_conv1d_step_f_f32",
    "gdn_conv1d_step_k4_f16" => "gdn_conv1d_step_f_",
    "gdn_conv1d_step_k4_bf16" => "gdn_conv1d_step_f_",
    "gdn_conv1d_stateful_k4_f32" => "gdn_conv1d_stateful_f_f32",
    "gdn_conv1d_stateful_k4_f16" => "gdn_conv1d_stateful_f_",
    "gdn_conv1d_stateful_k4_bf16" => "gdn_conv1d_stateful_f_",
    "gdn_gating_io_f32" => "gdn_gating_io_f_f32",
    "gdn_gating_io_f16" => "gdn_gating_io_f_",
    "gdn_gating_io_bf16" => "gdn_gating_io_f_",
    "gdn_scan_lanes_io_k128_v128_l4_f32" => "gdn_scan_lanes_io_f_f32",
    "gdn_scan_lanes_io_k128_v128_l4_f16" => "gdn_scan_lanes_io_f_",
    "gdn_scan_lanes_io_k128_v128_l4_bf16" => "gdn_scan_lanes_io_f_",
    "gdn_scan_lanes_io_k64_v64_l4_f32" => "gdn_scan_lanes_io_f_f32",
    "gdn_scan_lanes_io_k64_v64_l4_f16" => "gdn_scan_lanes_io_f_",
    "gdn_scan_lanes_io_k64_v64_l4_bf16" => "gdn_scan_lanes_io_f_",
    // Production Paged & Contiguous FlashAttention (d=64/128/256, F32/F16/BF16)
    "flash_attn_paged_d64_f32" => "flash_attn_paged_f_f32",
    "flash_attn_paged_d64_f16" => "flash_attn_paged_f_",
    "flash_attn_paged_d64_bf16" => "flash_attn_paged_f_",
    "flash_attn_paged_d128_f32" => "flash_attn_paged_f_f32",
    "flash_attn_paged_d128_f16" => "flash_attn_paged_f_",
    "flash_attn_paged_d128_bf16" => "flash_attn_paged_f_",
    "flash_attn_paged_d256_f32" => "flash_attn_paged_f_f32",
    "flash_attn_paged_d256_f16" => "flash_attn_paged_f_",
    "flash_attn_paged_d256_bf16" => "flash_attn_paged_f_",
    "flash_attn_paged_split_kv_d64_f32" => "flash_attn_paged_split_kv_f_f32",
    "flash_attn_paged_split_kv_d64_f16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d64_bf16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d128_f32" => "flash_attn_paged_split_kv_f_f32",
    "flash_attn_paged_split_kv_d128_f16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d128_bf16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d256_f32" => "flash_attn_paged_split_kv_f_f32",
    "flash_attn_paged_split_kv_d256_f16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_paged_split_kv_d256_bf16" => "flash_attn_paged_split_kv_f_",
    "flash_attn_split_kv_reduce_d64_f32" => "flash_attn_split_kv_reduce_f_f32",
    "flash_attn_split_kv_reduce_d64_f16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d64_bf16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d128_f32" => "flash_attn_split_kv_reduce_f_f32",
    "flash_attn_split_kv_reduce_d128_f16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d128_bf16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d256_f32" => "flash_attn_split_kv_reduce_f_f32",
    "flash_attn_split_kv_reduce_d256_f16" => "flash_attn_split_kv_reduce_f_",
    "flash_attn_split_kv_reduce_d256_bf16" => "flash_attn_split_kv_reduce_f_",
    // Production Fast Walsh-Hadamard Transform (B=64..2048, F32/F16/BF16, fused signs)
    "fwht_hadamard_b64_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b64_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b64_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b128_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b128_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b128_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b256_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b256_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b256_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b512_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b512_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b512_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b1024_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b1024_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b1024_bf16" => "fwht_hadamard_f_",
    "fwht_hadamard_b2048_f32" => "fwht_hadamard_f_f32",
    "fwht_hadamard_b2048_f16" => "fwht_hadamard_f_",
    "fwht_hadamard_b2048_bf16" => "fwht_hadamard_f_",
    // Production Qwen4 / Zen7 fused hyper-connections, GDN decode mixer, QK-norm+RoPE, sparse MoE
    "mul_sigmoid_f32" => "mul_sigmoid_f_f32",
    "mul_sigmoid_f16" => "mul_sigmoid_f_",
    "mul_sigmoid_bf16" => "mul_sigmoid_f_",
    "hyper_mean_f32" => "hyper_mean_f_f32",
    "hyper_mean_f16" => "hyper_mean_f_",
    "hyper_mean_bf16" => "hyper_mean_f_",
    "hyper_combine_f32" => "hyper_combine_f_f32",
    "hyper_combine_f16" => "hyper_combine_f_",
    "hyper_combine_bf16" => "hyper_combine_f_",
    "hyper_combine_gated_f32" => "hyper_combine_gated_f_f32",
    "hyper_combine_gated_f16" => "hyper_combine_gated_f_",
    "hyper_combine_gated_bf16" => "hyper_combine_gated_f_",
    "hyper_silu_div_f32" => "hyper_silu_div_f_f32",
    "hyper_silu_div_f16" => "hyper_silu_div_f_",
    "hyper_silu_div_bf16" => "hyper_silu_div_f_",
    "hyper_split_silu_inj_f32" => "hyper_split_silu_inj_f_f32",
    "hyper_split_silu_inj_f16" => "hyper_split_silu_inj_f_",
    "hyper_split_silu_inj_bf16" => "hyper_split_silu_inj_f_",
    "hyper_rms_norm_f32" => "hyper_rms_norm_f_f32",
    "hyper_rms_norm_f16" => "hyper_rms_norm_f_",
    "hyper_rms_norm_bf16" => "hyper_rms_norm_f_",
    "moe_route_f32" => "moe_route_f32_dsl",
    "moe_bin_count_prefix_u32" => "moe_bin_count_prefix",
    "moe_bin_scatter_u32" => "moe_bin_scatter",
    "moe_swiglu_merged_f32" => "moe_swiglu_merged_f_f32",
    "moe_swiglu_merged_f16" => "moe_swiglu_merged_f_",
    "moe_swiglu_merged_bf16" => "moe_swiglu_merged_f_",
    "moe_weighted_combine_f32" => "moe_weighted_combine_f_f32",
    "moe_weighted_combine_f16" => "moe_weighted_combine_f_",
    "moe_weighted_combine_bf16" => "moe_weighted_combine_f_",
    "qk_norm_partial_rope_f32" => "qk_norm_partial_rope_f_f32",
    "qk_norm_partial_rope_f16" => "qk_norm_partial_rope_f_",
    "qk_norm_partial_rope_bf16" => "qk_norm_partial_rope_f_",
    "gdn_decode_mixer_128_f32" => "gdn_decode_mixer_128_f_f32",
    "gdn_decode_mixer_128_f16" => "gdn_decode_mixer_128_f_",
    "gdn_decode_mixer_128_bf16" => "gdn_decode_mixer_128_f_",
    // Production DFlash 2 speculative decoding, QSA/LSA sparse scoring, GDN state-trail recurrence
    "dflash2_block_conv_f32" => "dflash2_block_conv_f_f32",
    "dflash2_block_conv_f16" => "dflash2_block_conv_f_",
    "dflash2_block_conv_bf16" => "dflash2_block_conv_f_",
    "dflash2_topk_f32" => "dflash2_topk_f_f32",
    "dflash2_topk_f16" => "dflash2_topk_f_",
    "dflash2_topk_bf16" => "dflash2_topk_f_",
    "dflash2_greedy_walk_f32" => "dflash2_greedy_walk_f_f32",
    "dflash2_greedy_walk_f16" => "dflash2_greedy_walk_f_",
    "dflash2_greedy_walk_bf16" => "dflash2_greedy_walk_f_",
    "qsa_index_score_f32" => "qsa_index_score_f_f32",
    "qsa_index_score_f16" => "qsa_index_score_f_",
    "qsa_index_score_bf16" => "qsa_index_score_f_",
    "qsa_topk_expand_f32" => "qsa_topk_expand",
    "qsa_gather_paged_kv_f32" => "qsa_gather_paged_kv_f_f32",
    "qsa_gather_paged_kv_f16" => "qsa_gather_paged_kv_f_",
    "qsa_gather_paged_kv_bf16" => "qsa_gather_paged_kv_f_",
    "qsa_gather_paged_kv_fp8_f32" => "qsa_gather_paged_kv_fp8_f_f32",
    "qsa_gather_paged_kv_fp8_f16" => "qsa_gather_paged_kv_fp8_f_",
    "qsa_gather_paged_kv_fp8_bf16" => "qsa_gather_paged_kv_fp8_f_",
    "gdn_scan_trail_io_k128_v128_f32" => "gdn_scan_trail_io_f_f32",
    "gdn_scan_trail_io_k128_v128_f16" => "gdn_scan_trail_io_f_",
    "gdn_scan_trail_io_k128_v128_bf16" => "gdn_scan_trail_io_f_",
    "gdn_scan_trail_io_k64_v64_f32" => "gdn_scan_trail_io_f_f32",
    "gdn_scan_trail_io_k64_v64_f16" => "gdn_scan_trail_io_f_",
    "gdn_scan_trail_io_k64_v64_bf16" => "gdn_scan_trail_io_f_",
    "ple_ngram_hash_u32" => "ple_ngram_hash",
    "ple_gate_norm_f32" => "ple_gate_norm_f_f32",
    "ple_gate_norm_f16" => "ple_gate_norm_f_",
    "ple_gate_norm_bf16" => "ple_gate_norm_f_",
    "ple_dilated_conv_silu_add_f32" => "ple_dilated_conv_silu_add_f_f32",
    "ple_dilated_conv_silu_add_f16" => "ple_dilated_conv_silu_add_f_",
    "ple_dilated_conv_silu_add_bf16" => "ple_dilated_conv_silu_add_f_",
    "ple_fp8_gather_overlay_f32" => "ple_fp8_gather_overlay_f_f32",
    "ple_fp8_gather_overlay_f16" => "ple_fp8_gather_overlay_f_",
    "ple_fp8_gather_overlay_bf16" => "ple_fp8_gather_overlay_f_",
    "moe_afq_gate_up_silu_f32" => "moe_afq_gate_up_silu_f_f32",
    "moe_afq_gate_up_silu_f16" => "moe_afq_gate_up_silu_f_",
    "moe_afq_gate_up_silu_bf16" => "moe_afq_gate_up_silu_f_",
    "moe_afq_down_weighted_f32" => "moe_afq_down_weighted_f_f32",
    "moe_afq_down_weighted_f16" => "moe_afq_down_weighted_f_",
    "moe_afq_down_weighted_bf16" => "moe_afq_down_weighted_f_",
    "moe_afq_grouped_proj_f32" => "moe_afq_grouped_proj_f_f32",
    "moe_afq_grouped_proj_f16" => "moe_afq_grouped_proj_f_",
    "moe_afq_grouped_proj_bf16" => "moe_afq_grouped_proj_f_",
    "moe_grouped_pq2_0_f32" => "moe_grouped_pq2_0_f_f32",
    "moe_grouped_pq2_0_f16" => "moe_grouped_pq2_0_f_",
    "moe_grouped_pq2_0_bf16" => "moe_grouped_pq2_0_f_",
    "moe_grouped_q4k_f32" => "moe_grouped_q4k_f_f32",
    "moe_grouped_q4k_f16" => "moe_grouped_q4k_f_",
    "moe_grouped_q4k_bf16" => "moe_grouped_q4k_f_",
    "moe_mxfp4_grouped_proj_f32" => "moe_mxfp4_grouped_proj_f_f32",
    "moe_mxfp4_grouped_proj_f16" => "moe_mxfp4_grouped_proj_f_",
    "moe_mxfp4_grouped_proj_bf16" => "moe_mxfp4_grouped_proj_f_",
}

/// Compute exact dynamic shared memory bytes declared by cubecl's `// Shared array size: N, B bytes`
/// + `&dynamic_shared_mem[OFF]` prologue comments.
fn parse_dynamic_shared_mem_bytes(hip: &str) -> u32 {
    let mut max_end = 0u32;
    let mut pending_bytes = 0u32;
    for line in hip.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("// Shared array size:") {
            if let Some(after_comma) = rest.split(',').nth(1) {
                if let Some(num) = after_comma.trim().split_whitespace().next() {
                    pending_bytes = num.parse().unwrap_or(0);
                }
            }
        } else if let Some(idx) = t.find("dynamic_shared_mem[") {
            let after = &t[idx + "dynamic_shared_mem[".len()..];
            if let Some(end) = after.find(']') {
                if let Ok(off) = after[..end].parse::<u32>() {
                    max_end = max_end.max(off + pending_bytes);
                    pending_bytes = 0;
                }
            }
        }
    }
    max_end
}

type ShmemCache = HashMap<(DeviceId, &'static str), u32>;
type ZeroInfoCache = HashMap<DeviceId, Arc<SendSyncDeviceMemory<u32>>>;
type U32VecCache = HashMap<(DeviceId, Vec<u32>), Arc<SendSyncDeviceMemory<u32>>>;
type F32VecCache = HashMap<(DeviceId, Vec<u32>), Arc<SendSyncDeviceMemory<f32>>>;

static ROCM_DSL_SHMEM_CACHE: OnceLock<Mutex<ShmemCache>> = OnceLock::new();
static ROCM_DSL_ZERO_INFO: OnceLock<Mutex<ZeroInfoCache>> = OnceLock::new();
static ROCM_DSL_U32_VEC_CACHE: OnceLock<Mutex<U32VecCache>> = OnceLock::new();
static ROCM_DSL_F32_VEC_CACHE: OnceLock<Mutex<F32VecCache>> = OnceLock::new();
// Entries ever referenced while a hipGraph capture scope is open MUST never be evicted by
// `guard.clear()`: a graph bakes their raw device pointers directly into kernel argument lists,
// so dropping an entry that was originally allocated during eager warmup (`capture_reserved == false`)
// returns its pointer to `PoolInner::free`, where a later allocation overwrites the kernel metadata
// and triggers `hipErrorLaunchFailure (719)` / GPU hang on graph replay.
static ROCM_DSL_U32_GRAPH_PINNED: OnceLock<Mutex<U32VecCache>> = OnceLock::new();
static ROCM_DSL_F32_GRAPH_PINNED: OnceLock<Mutex<F32VecCache>> = OnceLock::new();

impl RocmDevice {
    /// Cached 16-word (64 B) zeroed device `info_st` buffer for HIP DSL launches
    /// (`const info_st *__restrict__ info_ptr`). Allocated once per device (hipGraph-capture safe).
    fn dsl_zero_info(&self) -> Result<Arc<SendSyncDeviceMemory<u32>>> {
        let cache = ROCM_DSL_ZERO_INFO.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(buf) = cache.lock().unwrap().get(&self.id()) {
            return Ok(buf.clone());
        }
        let zeros = [0u32; 32];
        let mem = Arc::new(self.clone_htod(&zeros)?);
        cache.lock().unwrap().insert(self.id(), mem.clone());
        Ok(mem)
    }

    /// Cached small `u32` metadata buffer for HIP DSL dispatches (zero alloc on cache hit).
    /// Any buffer observed during a `hipGraph` capture scope is permanently pinned so cache
    /// eviction can never free or recycle a pointer baked into a captured graph.
    pub fn dsl_const_u32_slice(&self, words: &[u32]) -> Result<Arc<SendSyncDeviceMemory<u32>>> {
        let pinned = ROCM_DSL_U32_GRAPH_PINNED.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (self.id(), words.to_vec());
        if let Some(buf) = pinned.lock().unwrap().get(&key) {
            return Ok(buf.clone());
        }
        let cache = ROCM_DSL_U32_VEC_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(buf) = cache.lock().unwrap().get(&key).cloned() {
            if self.is_graph_capturing() {
                pinned.lock().unwrap().insert(key, buf.clone());
            }
            return Ok(buf);
        }
        let mem = Arc::new(self.clone_htod(words)?);
        if self.is_graph_capturing() {
            pinned.lock().unwrap().insert(key, mem.clone());
            return Ok(mem);
        }
        let mut guard = cache.lock().unwrap();
        if guard.len() > 2048 {
            guard.clear();
        }
        guard.insert(key, mem.clone());
        Ok(mem)
    }

    /// Cached small `f32` metadata buffer (e.g. `[scale, softcap]`) for HIP DSL dispatches.
    /// Any buffer observed during a `hipGraph` capture scope is permanently pinned so cache
    /// eviction can never free or recycle a pointer baked into a captured graph.
    pub fn dsl_const_f32_slice(&self, vals: &[f32]) -> Result<Arc<SendSyncDeviceMemory<f32>>> {
        let pinned = ROCM_DSL_F32_GRAPH_PINNED.get_or_init(|| Mutex::new(HashMap::new()));
        let bits: Vec<u32> = vals.iter().map(|v| v.to_bits()).collect();
        let key = (self.id(), bits);
        if let Some(buf) = pinned.lock().unwrap().get(&key) {
            return Ok(buf.clone());
        }
        let cache = ROCM_DSL_F32_VEC_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(buf) = cache.lock().unwrap().get(&key).cloned() {
            if self.is_graph_capturing() {
                pinned.lock().unwrap().insert(key, buf.clone());
            }
            return Ok(buf);
        }
        let mem = Arc::new(self.clone_htod(vals)?);
        if self.is_graph_capturing() {
            pinned.lock().unwrap().insert(key, mem.clone());
            return Ok(mem);
        }
        let mut guard = cache.lock().unwrap();
        if guard.len() > 512 {
            guard.clear();
        }
        guard.insert(key, mem.clone());
        Ok(mem)
    }

    fn alloc_dsl_float(&self, elems: usize, dtype: DType) -> Result<RocmStorage> {
        let slice = match dtype {
            DType::F32 => RocmStorageSlice::F32(self.alloc::<f32>(elems)?),
            DType::F16 => RocmStorageSlice::F16(self.alloc::<half::f16>(elems)?),
            DType::BF16 => RocmStorageSlice::BF16(self.alloc::<half::bf16>(elems)?),
            other => crate::bail!("rocm dsl alloc: unsupported dtype {other:?}"),
        };
        Ok(RocmStorage {
            slice,
            device: self.clone(),
        })
    }

    /// Dispatch a registered ROCm DSL `.hip` kernel with `buf_ptrs` followed by `info_ptr`.
    ///
    /// # Safety
    /// Caller must ensure every pointer in `buf_ptrs` is a valid device pointer for the stream's
    /// lifetime.
    pub unsafe fn dispatch_dsl_raw(
        &self,
        name: &str,
        buf_ptrs: &[*mut c_void],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> Result<()> {
        let art = kernel_hip(name)?;
        let shmem_map = ROCM_DSL_SHMEM_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let (shmem, first_compile) = {
            let guard = shmem_map.lock().unwrap();
            if let Some(&s) = guard.get(&(self.id(), art.name)) {
                (s, false)
            } else {
                (parse_dynamic_shared_mem_bytes(art.hip), true)
            }
        };
        let info = self.dsl_zero_info()?;
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(buf_ptrs.len() + 1);
        ptrs.extend_from_slice(buf_ptrs);
        ptrs.push(info.as_ptr());
        let mut arg_ptrs: Vec<*mut c_void> = ptrs
            .iter_mut()
            .map(|p| p as *mut *mut c_void as *mut c_void)
            .collect();
        launch_kernel_shmem(
            self,
            art.name,
            art.hip,
            art.entry,
            Dim3 {
                x: grid.0,
                y: grid.1,
                z: grid.2,
            },
            Dim3 {
                x: block.0,
                y: block.1,
                z: block.2,
            },
            shmem,
            &mut arg_ptrs,
        )?;
        if first_compile {
            shmem_map
                .lock()
                .unwrap()
                .insert((self.id(), art.name), shmem);
            dsl::note_compile(art.name);
        }
        Ok(())
    }

    /// Try canonical DSL `PQ2_0` / `PTQ1_0` decode matvec (`m == 1`) or prefill GEMM (`m > 1`) on
    /// ROCm (`F32` or `BF16` activations). Returns `Ok(None)` when disabled (`ML_*_IMPL=legacy`)
    /// or ineligible so caller falls back cleanly to legacy ROCm kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ternary_dsl_matmul(
        &self,
        dtype: GgmlDType,
        wq: &RocmStorage,
        wq_bytes: usize,
        x: &RocmStorage,
        x_offset: usize,
        x_dtype: DType,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<RocmStorage>> {
        let active = match dtype {
            GgmlDType::PQ2_0 => {
                dsl::select_impl(dsl::QkBackend::Rocm, dsl::QkOp::Pq2 { m, n, k }) == QkImpl::Dsl
            }
            GgmlDType::PTQ1_0 => {
                dsl::select_impl(dsl::QkBackend::Rocm, dsl::QkOp::Ptq1 { m, n, k }) == QkImpl::Dsl
            }
            _ => return Ok(None),
        };
        if !active || m == 0 || n == 0 || k == 0 {
            return Ok(None);
        }
        let src1_bf16 = match x_dtype {
            DType::F32 => false,
            DType::BF16 => true,
            _ => return Ok(None),
        };
        let elig = match dtype {
            GgmlDType::PQ2_0 => dsl::pq2_dsl_eligible(n, k, wq_bytes),
            GgmlDType::PTQ1_0 => dsl::ptq1_dsl_eligible(n, k, wq_bytes),
            _ => return Ok(None),
        };
        if elig.is_err() {
            return Ok(None);
        }

        let nwords = wq_bytes / 4;
        let (artifact, meta_words, grid, block) = if m == 1 {
            let (a, nsg, nr0) = match dtype {
                GgmlDType::PTQ1_0 => dsl::ptq1_matvec_artifact(n, src1_bf16),
                _ => dsl::pq2_matvec_artifact(n, src1_bf16),
            };
            (
                a,
                [k as u32, n as u32, nwords as u32],
                (n.div_ceil(nsg * nr0) as u32, 1, 1),
                (32u32, nsg as u32, 1),
            )
        } else {
            let (a, bm) = match dtype {
                GgmlDType::PTQ1_0 => dsl::ptq1_matmul_artifact(m, n, src1_bf16),
                _ => dsl::pq2_matmul_artifact(m, n, src1_bf16),
            };
            (
                a,
                [m as u32, n as u32, k as u32],
                (m.div_ceil(bm) as u32, n.div_ceil(64) as u32, 1),
                (128u32, 1, 1),
            )
        };

        let meta = self.dsl_const_u32_slice(&meta_words)?;
        let out = self.alloc_dsl_float(m * n, x_dtype)?;
        let w_ptr = wq.slice.as_ptr();
        let x_ptr = rocm_storage_ptr(x, x_offset, x_dtype)?;
        let o_ptr = rocm_storage_ptr(&out, 0, x_dtype)?;
        let m_ptr = meta.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(artifact, &[w_ptr, x_ptr, o_ptr, m_ptr], grid, block)?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(Some(out))
    }

    /// Production DSL single-token GDN conv1d step (F32/F16/BF16, k=4, updates `state` in place + SiLU).
    pub fn gdn_conv1d_step_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        weight: (&RocmStorage, usize),
        state: (&mut RocmStorage, usize),
        batch: usize,
        conv_dim: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "gdn_conv1d_step_k4_f32",
            DType::F16 => "gdn_conv1d_step_k4_f16",
            DType::BF16 => "gdn_conv1d_step_k4_bf16",
            other => crate::bail!("rocm gdn_conv1d_step_dsl: unsupported dtype {other:?}"),
        };
        let total = batch * conv_dim;
        if total == 0 {
            crate::bail!("rocm gdn_conv1d_step_dsl: empty shape ({batch}, {conv_dim})");
        }
        let out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[batch as u32, conv_dim as u32])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let wp = rocm_storage_ptr(weight.0, weight.1, dtype)?;
        let sp = rocm_storage_ptr(state.0, state.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, wp, sp, op, dp],
                ((total as u32).div_ceil(64), 1, 1),
                (64, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, conv_dim, batch);
        Ok(out)
    }

    /// Production DSL stateful GDN conv1d prefill/chunked step (F32/F16/BF16, k=4).
    /// Returns `(out, state_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_stateful_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        weight: (&RocmStorage, usize),
        state_in: (&RocmStorage, usize),
        batch: usize,
        conv_dim: usize,
        seq_len: usize,
        has_state: bool,
    ) -> Result<(RocmStorage, RocmStorage)> {
        let artifact = match dtype {
            DType::F32 => "gdn_conv1d_stateful_k4_f32",
            DType::F16 => "gdn_conv1d_stateful_k4_f16",
            DType::BF16 => "gdn_conv1d_stateful_k4_bf16",
            other => crate::bail!("rocm gdn_conv1d_stateful_dsl: unsupported dtype {other:?}"),
        };
        let total = batch * conv_dim * seq_len;
        if total == 0 {
            crate::bail!(
                "rocm gdn_conv1d_stateful_dsl: empty shape ({batch}, {conv_dim}, {seq_len})"
            );
        }
        let out = self.alloc_dsl_float(total, dtype)?;
        let state_out = self.alloc_dsl_float(batch * conv_dim * 4, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            batch as u32,
            conv_dim as u32,
            seq_len as u32,
            u32::from(has_state),
        ])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let wp = rocm_storage_ptr(weight.0, weight.1, dtype)?;
        let sip = rocm_storage_ptr(state_in.0, state_in.1, dtype)?;
        let sop = rocm_storage_ptr(&state_out, 0, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, wp, sip, sop, op, dp],
                ((total as u32).div_ceil(64), 1, 1),
                (64, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, conv_dim, seq_len);
        Ok((out, state_out))
    }

    /// Production DSL typed GDN gating (F32/F16/BF16 I/O, F32 `a_log`/`dt_bias`).
    /// Returns `(beta_out, g_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gating_io_dsl(
        &self,
        dtype: DType,
        b_in: (&RocmStorage, usize),
        a_in: (&RocmStorage, usize),
        a_log: (&RocmStorage, usize),
        dt_bias: (&RocmStorage, usize),
        batch_tokens: usize,
        num_heads: usize,
    ) -> Result<(RocmStorage, RocmStorage)> {
        let artifact = match dtype {
            DType::F32 => "gdn_gating_io_f32",
            DType::F16 => "gdn_gating_io_f16",
            DType::BF16 => "gdn_gating_io_bf16",
            other => crate::bail!("rocm gdn_gating_io_dsl: unsupported dtype {other:?}"),
        };
        let total = batch_tokens * num_heads;
        if total == 0 {
            crate::bail!("rocm gdn_gating_io_dsl: empty shape ({batch_tokens}, {num_heads})");
        }
        let beta_out = self.alloc_dsl_float(total, dtype)?;
        let g_out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[total as u32, num_heads as u32])?;
        let bp = rocm_storage_ptr(b_in.0, b_in.1, dtype)?;
        let ap = rocm_storage_ptr(a_in.0, a_in.1, dtype)?;
        let alp = rocm_storage_ptr(a_log.0, a_log.1, DType::F32)?;
        let dtp = rocm_storage_ptr(dt_bias.0, dt_bias.1, DType::F32)?;
        let bop = rocm_storage_ptr(&beta_out, 0, dtype)?;
        let gop = rocm_storage_ptr(&g_out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[bp, ap, alp, dtp, bop, gop, dp],
                ((total as u32).div_ceil(64), 1, 1),
                (64, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, num_heads, batch_tokens);
        Ok((beta_out, g_out))
    }

    /// Production DSL typed GDN recurrence scan (F32/F16/BF16 I/O, F32 in-place `state`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_lanes_io_dsl(
        &self,
        dtype: DType,
        q: (&RocmStorage, usize),
        k: (&RocmStorage, usize),
        v: (&RocmStorage, usize),
        g: (&RocmStorage, usize),
        beta: (&RocmStorage, usize),
        state: (&mut RocmStorage, usize),
        bh: usize,
        seq: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<RocmStorage> {
        let artifact = match (k_dim, v_dim, dtype) {
            (128, 128, DType::F32) => "gdn_scan_lanes_io_k128_v128_l4_f32",
            (128, 128, DType::F16) => "gdn_scan_lanes_io_k128_v128_l4_f16",
            (128, 128, DType::BF16) => "gdn_scan_lanes_io_k128_v128_l4_bf16",
            (64, 64, DType::F32) => "gdn_scan_lanes_io_k64_v64_l4_f32",
            (64, 64, DType::F16) => "gdn_scan_lanes_io_k64_v64_l4_f16",
            (64, 64, DType::BF16) => "gdn_scan_lanes_io_k64_v64_l4_bf16",
            _ => crate::bail!(
                "rocm gdn_scan_lanes_io_dsl: unsupported k={k_dim} v={v_dim} dtype={dtype:?}"
            ),
        };
        if bh == 0 || seq == 0 {
            crate::bail!("rocm gdn_scan_lanes_io_dsl: empty shape ({bh}, {seq})");
        }
        let out = self.alloc_dsl_float(bh * seq * v_dim, dtype)?;
        let dims = self.dsl_const_u32_slice(&[bh as u32, seq as u32])?;
        let total_threads = bh * v_dim * 4;
        let qp = rocm_storage_ptr(q.0, q.1, dtype)?;
        let kp = rocm_storage_ptr(k.0, k.1, dtype)?;
        let vp = rocm_storage_ptr(v.0, v.1, dtype)?;
        let gp = rocm_storage_ptr(g.0, g.1, dtype)?;
        let bp = rocm_storage_ptr(beta.0, beta.1, dtype)?;
        let sp = rocm_storage_ptr(state.0, state.1, DType::F32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[qp, kp, vp, gp, bp, sp, op, dp],
                ((total_threads as u32).div_ceil(64), 1, 1),
                (64, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, bh, seq);
        Ok(out)
    }

    /// Production DSL Paged & Contiguous FlashAttention (d=64/128/256, F32/F16/BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_paged_dsl(
        &self,
        dtype: DType,
        q: (&RocmStorage, usize),
        k_cache: (&RocmStorage, usize),
        v_cache: (&RocmStorage, usize),
        block_tables: (&RocmStorage, usize),
        context_lens: (&RocmStorage, usize),
        batch: usize,
        n_heads: usize,
        n_kv: usize,
        seq_q: usize,
        d: usize,
        scale: f32,
        softcap: f32,
        causal_mode: u32,
        block_size: usize,
        max_blocks: usize,
        kv_layout: usize,
        x_vec: usize,
        sliding_window: usize,
        q_offset_override: usize,
    ) -> Result<RocmStorage> {
        let (artifact, split_artifact, reduce_artifact) = match (d, dtype) {
            (64, DType::F32) => (
                "flash_attn_paged_d64_f32",
                "flash_attn_paged_split_kv_d64_f32",
                "flash_attn_split_kv_reduce_d64_f32",
            ),
            (64, DType::F16) => (
                "flash_attn_paged_d64_f16",
                "flash_attn_paged_split_kv_d64_f16",
                "flash_attn_split_kv_reduce_d64_f16",
            ),
            (64, DType::BF16) => (
                "flash_attn_paged_d64_bf16",
                "flash_attn_paged_split_kv_d64_bf16",
                "flash_attn_split_kv_reduce_d64_bf16",
            ),
            (128, DType::F32) => (
                "flash_attn_paged_d128_f32",
                "flash_attn_paged_split_kv_d128_f32",
                "flash_attn_split_kv_reduce_d128_f32",
            ),
            (128, DType::F16) => (
                "flash_attn_paged_d128_f16",
                "flash_attn_paged_split_kv_d128_f16",
                "flash_attn_split_kv_reduce_d128_f16",
            ),
            (128, DType::BF16) => (
                "flash_attn_paged_d128_bf16",
                "flash_attn_paged_split_kv_d128_bf16",
                "flash_attn_split_kv_reduce_d128_bf16",
            ),
            (256, DType::F32) => (
                "flash_attn_paged_d256_f32",
                "flash_attn_paged_split_kv_d256_f32",
                "flash_attn_split_kv_reduce_d256_f32",
            ),
            (256, DType::F16) => (
                "flash_attn_paged_d256_f16",
                "flash_attn_paged_split_kv_d256_f16",
                "flash_attn_split_kv_reduce_d256_f16",
            ),
            (256, DType::BF16) => (
                "flash_attn_paged_d256_bf16",
                "flash_attn_paged_split_kv_d256_bf16",
                "flash_attn_split_kv_reduce_d256_bf16",
            ),
            _ => {
                crate::bail!("rocm flash_attn_paged_dsl: unsupported head_dim={d} dtype={dtype:?}")
            }
        };
        if batch == 0 || n_heads == 0 || n_kv == 0 || seq_q == 0 {
            crate::bail!("rocm flash_attn_paged_dsl: empty shape");
        }
        let total_qh = batch * n_heads * seq_q;
        let out = self.alloc_dsl_float(total_qh * d, dtype)?;
        let scale_cfg = self.dsl_const_f32_slice(&[scale, softcap])?;
        if seq_q <= 4 {
            let max_ctx_est = if kv_layout == 2 {
                max_blocks.max(1)
            } else {
                max_blocks.saturating_mul(block_size)
            };
            let num_splits = crate::flash_attn::choose_flash_split_kv_for(
                crate::quantized::dsl::QkBackend::Rocm,
                batch,
                n_heads,
                n_kv,
                seq_q,
                d,
                max_ctx_est,
                sliding_window,
            );
            let partial_len = if num_splits > 1 {
                total_qh * num_splits * (d + 2)
            } else {
                1
            };
            let partial_buf = self.alloc_dsl_float(partial_len, DType::F32)?;
            let meta = self.dsl_const_u32_slice(&[
                seq_q as u32,
                n_heads as u32,
                n_kv as u32,
                causal_mode,
                block_size as u32,
                max_blocks as u32,
                kv_layout as u32,
                x_vec as u32,
                sliding_window as u32,
                q_offset_override as u32,
                0u32,
                num_splits as u32,
            ])?;
            let split_blocks = (total_qh * num_splits) as u32;
            let qp = rocm_storage_ptr(q.0, q.1, dtype)?;
            let kp = rocm_storage_ptr(k_cache.0, k_cache.1, dtype)?;
            let vp = rocm_storage_ptr(v_cache.0, v_cache.1, dtype)?;
            let btp = rocm_storage_ptr(block_tables.0, block_tables.1, DType::U32)?;
            let clp = rocm_storage_ptr(context_lens.0, context_lens.1, DType::U32)?;
            let op = rocm_storage_ptr(&out, 0, dtype)?;
            let pp = rocm_storage_ptr(&partial_buf, 0, DType::F32)?;
            let scp = scale_cfg.as_ptr();
            let mp = meta.as_ptr();
            unsafe {
                self.dispatch_dsl_raw(
                    split_artifact,
                    &[qp, kp, vp, btp, clp, op, pp, scp, mp],
                    (split_blocks, 1, 1),
                    (32, 1, 1),
                )?;
            }
            dsl::note_dispatch(QkImpl::Dsl, split_artifact, n_heads, d);
            if num_splits > 1 {
                let rmeta =
                    self.dsl_const_u32_slice(&[total_qh as u32, num_splits as u32, 0u32, 0u32])?;
                let rmp = rmeta.as_ptr();
                unsafe {
                    self.dispatch_dsl_raw(
                        reduce_artifact,
                        &[pp, op, rmp],
                        (total_qh as u32, 1, 1),
                        (32, 1, 1),
                    )?;
                }
                dsl::note_dispatch(QkImpl::Dsl, reduce_artifact, n_heads, d);
            }
            return Ok(out);
        }
        let meta = self.dsl_const_u32_slice(&[
            seq_q as u32,
            n_heads as u32,
            n_kv as u32,
            causal_mode,
            block_size as u32,
            max_blocks as u32,
            kv_layout as u32,
            x_vec as u32,
            sliding_window as u32,
            q_offset_override as u32,
            0u32,
            0u32,
        ])?;
        let blocks = (batch * n_heads * seq_q.div_ceil(16)) as u32;
        let qp = rocm_storage_ptr(q.0, q.1, dtype)?;
        let kp = rocm_storage_ptr(k_cache.0, k_cache.1, dtype)?;
        let vp = rocm_storage_ptr(v_cache.0, v_cache.1, dtype)?;
        let btp = rocm_storage_ptr(block_tables.0, block_tables.1, DType::U32)?;
        let clp = rocm_storage_ptr(context_lens.0, context_lens.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let scp = scale_cfg.as_ptr();
        let mp = meta.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[qp, kp, vp, btp, clp, op, scp, mp],
                (blocks, 1, 1),
                (32, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n_heads, d);
        Ok(out)
    }

    /// Production DSL Fast Walsh-Hadamard Transform (`B=64..2048`, F32/F16/BF16, fused optional signs).
    #[allow(clippy::too_many_arguments)]
    pub fn fwht_hadamard_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        signs: Option<(&RocmStorage, usize, usize)>,
        n_blocks: usize,
        block_size: usize,
        inverse: bool,
    ) -> Result<RocmStorage> {
        let artifact = match (block_size, dtype) {
            (64, DType::F32) => "fwht_hadamard_b64_f32",
            (64, DType::F16) => "fwht_hadamard_b64_f16",
            (64, DType::BF16) => "fwht_hadamard_b64_bf16",
            (128, DType::F32) => "fwht_hadamard_b128_f32",
            (128, DType::F16) => "fwht_hadamard_b128_f16",
            (128, DType::BF16) => "fwht_hadamard_b128_bf16",
            (256, DType::F32) => "fwht_hadamard_b256_f32",
            (256, DType::F16) => "fwht_hadamard_b256_f16",
            (256, DType::BF16) => "fwht_hadamard_b256_bf16",
            (512, DType::F32) => "fwht_hadamard_b512_f32",
            (512, DType::F16) => "fwht_hadamard_b512_f16",
            (512, DType::BF16) => "fwht_hadamard_b512_bf16",
            (1024, DType::F32) => "fwht_hadamard_b1024_f32",
            (1024, DType::F16) => "fwht_hadamard_b1024_f16",
            (1024, DType::BF16) => "fwht_hadamard_b1024_bf16",
            (2048, DType::F32) => "fwht_hadamard_b2048_f32",
            (2048, DType::F16) => "fwht_hadamard_b2048_f16",
            (2048, DType::BF16) => "fwht_hadamard_b2048_bf16",
            _ => crate::bail!(
                "rocm fwht_hadamard_dsl: unsupported block_size={block_size} dtype={dtype:?}"
            ),
        };
        if n_blocks == 0 {
            crate::bail!("rocm fwht_hadamard_dsl: empty input");
        }
        let out = self.alloc_dsl_float(n_blocks * block_size, dtype)?;
        let (sign_w, has_signs) = match signs {
            Some((_, _, w)) => (w, 1u32),
            None => (block_size, 0u32),
        };
        let dims = self.dsl_const_u32_slice(&[
            n_blocks as u32,
            sign_w as u32,
            has_signs,
            u32::from(inverse),
        ])?;
        let dummy_signs = if signs.is_none() {
            Some(self.dsl_const_f32_slice(&[1.0f32])?)
        } else {
            None
        };
        let nt = (block_size / 4).clamp(16, 256) as u32;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let sp = match signs {
            Some((ss, so, _)) => rocm_storage_ptr(ss, so, DType::F32)?,
            None => dummy_signs.as_ref().unwrap().as_ptr(),
        };
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, sp, op, dp],
                (n_blocks as u32, 1, 1),
                (nt, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n_blocks, block_size);
        Ok(out)
    }

    fn alloc_dsl_u32(&self, elems: usize) -> Result<RocmStorage> {
        Ok(RocmStorage {
            slice: RocmStorageSlice::U32(self.alloc::<u32>(elems)?),
            device: self.clone(),
        })
    }

    /// Canonical DSL `mul_sigmoid`: `out[i] = a[i] * sigmoid(b[i])` (F32/F16/BF16).
    pub fn mul_sigmoid_dsl(
        &self,
        dtype: DType,
        a: (&RocmStorage, usize),
        b: (&RocmStorage, usize),
        total: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "mul_sigmoid_f32",
            DType::F16 => "mul_sigmoid_f16",
            DType::BF16 => "mul_sigmoid_bf16",
            other => crate::bail!("rocm mul_sigmoid_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[total as u32])?;
        let ap = rocm_storage_ptr(a.0, a.1, dtype)?;
        let bp = rocm_storage_ptr(b.0, b.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[ap, bp, op, dp],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, total, 1);
        Ok(out)
    }

    /// Canonical DSL `hyper_mean`: `(1/n_streams) * sum_s sigmoid(g[t,s,h]) * xn[t,s,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_mean_dsl(
        &self,
        dtype: DType,
        xn: (&RocmStorage, usize),
        g: (&RocmStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_mean_f32",
            DType::F16 => "hyper_mean_f16",
            DType::BF16 => "hyper_mean_bf16",
            other => crate::bail!("rocm hyper_mean_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * hidden;
        let out = self.alloc_dsl_float(total, dtype)?;
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let xnp = rocm_storage_ptr(xn.0, xn.1, dtype)?;
        let gp = rocm_storage_ptr(g.0, g.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xnp, gp, op, dp],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, hidden, num_tokens);
        Ok(out)
    }

    /// Canonical DSL `hyper_combine`: `x[t,s,h] + 2 * sigmoid(inj[t,s] / n_streams) * y[t,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        y: (&RocmStorage, usize),
        inj: (&RocmStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_combine_f32",
            DType::F16 => "hyper_combine_f16",
            DType::BF16 => "hyper_combine_bf16",
            other => crate::bail!("rocm hyper_combine_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * n_streams * hidden;
        let out = self.alloc_dsl_float(total, dtype)?;
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let yp = rocm_storage_ptr(y.0, y.1, dtype)?;
        let ip = rocm_storage_ptr(inj.0, inj.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, yp, ip, op, dp],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, hidden, num_tokens);
        Ok(out)
    }

    /// Canonical DSL `hyper_combine_gated`: `x[t,s,h] + gate[t,s] * y[t,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_gated_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        y: (&RocmStorage, usize),
        gate: (&RocmStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_combine_gated_f32",
            DType::F16 => "hyper_combine_gated_f16",
            DType::BF16 => "hyper_combine_gated_bf16",
            other => crate::bail!("rocm hyper_combine_gated_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * n_streams * hidden;
        let out = self.alloc_dsl_float(total, dtype)?;
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let yp = rocm_storage_ptr(y.0, y.1, dtype)?;
        let gp = rocm_storage_ptr(gate.0, gate.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, yp, gp, op, dp],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, hidden, num_tokens);
        Ok(out)
    }

    /// Canonical DSL `hyper_silu_div`: `silu(r * inv_n)`.
    pub fn hyper_silu_div_dsl(
        &self,
        dtype: DType,
        r: (&RocmStorage, usize),
        total: usize,
        inv_n: f32,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_silu_div_f32",
            DType::F16 => "hyper_silu_div_f16",
            DType::BF16 => "hyper_silu_div_bf16",
            other => crate::bail!("rocm hyper_silu_div_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(total, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[inv_n])?;
        let dims = self.dsl_const_u32_slice(&[total as u32])?;
        let rp = rocm_storage_ptr(r.0, r.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let cp = cfg.as_ptr();
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[rp, op, cp, dp],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, total, 1);
        Ok(out)
    }

    /// Canonical DSL `hyper_split_silu_inj`: fused split + `silu(r/n)` + `2*sigmoid(inj/n)`.
    pub fn hyper_split_silu_inj_dsl(
        &self,
        dtype: DType,
        di: (&RocmStorage, usize),
        num_tokens: usize,
        rank: usize,
        n_streams: usize,
    ) -> Result<(RocmStorage, RocmStorage)> {
        let artifact = match dtype {
            DType::F32 => "hyper_split_silu_inj_f32",
            DType::F16 => "hyper_split_silu_inj_f16",
            DType::BF16 => "hyper_split_silu_inj_bf16",
            other => crate::bail!("rocm hyper_split_silu_inj_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * (rank + n_streams);
        let r_act = self.alloc_dsl_float(num_tokens * rank, dtype)?;
        let inj_gate = self.alloc_dsl_float(num_tokens * n_streams, dtype)?;
        let dims = self.dsl_const_u32_slice(&[num_tokens as u32, rank as u32, n_streams as u32])?;
        let dip = rocm_storage_ptr(di.0, di.1, dtype)?;
        let rp = rocm_storage_ptr(&r_act, 0, dtype)?;
        let gp = rocm_storage_ptr(&inj_gate, 0, dtype)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[dip, rp, gp, dp],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, rank + n_streams, num_tokens);
        Ok((r_act, inj_gate))
    }

    /// Canonical DSL `hyper_rms_norm`: per-stream RMSNorm with per-stream F32 weight.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_rms_norm_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        weight: (&RocmStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_rms_norm_f32",
            DType::F16 => "hyper_rms_norm_f16",
            DType::BF16 => "hyper_rms_norm_bf16",
            other => crate::bail!("rocm hyper_rms_norm_dsl: unsupported dtype {other:?}"),
        };
        let rows = num_tokens * n_streams;
        let out = self.alloc_dsl_float(rows * hidden, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[n_streams as u32, hidden as u32])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let wp = rocm_storage_ptr(weight.0, weight.1, DType::F32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let cp = cfg.as_ptr();
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, wp, op, cp, dp],
                (rows as u32, 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, hidden, rows);
        Ok(out)
    }

    /// Canonical DSL `moe_route_f32`: fused softmax + top-k + optional renorm in 1 wavefront.
    pub fn moe_route_dsl(
        &self,
        logits: (&RocmStorage, usize),
        num_tokens: usize,
        num_experts: usize,
        topk: usize,
        norm_topk: bool,
    ) -> Result<(RocmStorage, RocmStorage)> {
        let out_idx = self.alloc_dsl_u32(num_tokens * topk)?;
        let out_sc = self.alloc_dsl_float(num_tokens * topk, DType::F32)?;
        let dims =
            self.dsl_const_u32_slice(&[num_experts as u32, topk as u32, u32::from(norm_topk)])?;
        let art = kernel_hip("moe_route_f32")?;
        let block_x = parse_launch_bounds_x(art.hip).unwrap_or(32);
        let lp = rocm_storage_ptr(logits.0, logits.1, DType::F32)?;
        let ip = rocm_storage_ptr(&out_idx, 0, DType::U32)?;
        let sp = rocm_storage_ptr(&out_sc, 0, DType::F32)?;
        let dp = dims.as_ptr();
        unsafe {
            self.dispatch_dsl_raw(
                "moe_route_f32",
                &[lp, ip, sp, dp],
                (num_tokens as u32, 1, 1),
                (block_x, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, "moe_route_f32", num_experts, num_tokens);
        Ok((out_idx, out_sc))
    }

    /// Canonical DSL 2-pass O(t * topk) GPU CSR MoE expert binning (`n_experts <= 512`).
    pub fn moe_bin_ids_dsl(
        &self,
        ids: (&RocmStorage, usize),
        num_tokens: usize,
        topk: usize,
        num_experts: usize,
    ) -> Result<(RocmStorage, RocmStorage, RocmStorage, RocmStorage)> {
        let total = num_tokens * topk;
        let counts = self.alloc_dsl_u32(num_experts)?;
        let offsets = self.alloc_dsl_u32(num_experts + 1)?;
        let cursor = self.alloc_dsl_u32(num_experts)?;
        let rowids = self.alloc_dsl_u32((total * 2).max(2))?;
        let dims1 = self.dsl_const_u32_slice(&[total as u32, num_experts as u32])?;
        let dims2 = self.dsl_const_u32_slice(&[total as u32, topk as u32, num_experts as u32])?;
        let ip = rocm_storage_ptr(ids.0, ids.1, DType::U32)?;
        let cp = rocm_storage_ptr(&counts, 0, DType::U32)?;
        let op = rocm_storage_ptr(&offsets, 0, DType::U32)?;
        let curp = rocm_storage_ptr(&cursor, 0, DType::U32)?;
        let rp = rocm_storage_ptr(&rowids, 0, DType::U32)?;
        unsafe {
            self.dispatch_dsl_raw(
                "moe_bin_count_prefix_u32",
                &[ip, cp, op, curp, dims1.as_ptr()],
                (1, 1, 1),
                (256, 1, 1),
            )?;
            self.dispatch_dsl_raw(
                "moe_bin_scatter_u32",
                &[ip, curp, rp, dims2.as_ptr()],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, "moe_bin_count_prefix_u32", num_experts, total);
        dsl::note_dispatch(QkImpl::Dsl, "moe_bin_scatter_u32", num_experts, total);
        Ok((counts, offsets, cursor, rowids))
    }

    /// Canonical DSL `moe_swiglu_merged`: `silu(gate_up[r, i]) * gate_up[r, inter + i]`.
    pub fn moe_swiglu_merged_dsl(
        &self,
        dtype: DType,
        gate_up: (&RocmStorage, usize),
        rows: usize,
        inter: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_swiglu_merged_f32",
            DType::F16 => "moe_swiglu_merged_f16",
            DType::BF16 => "moe_swiglu_merged_bf16",
            other => crate::bail!("rocm moe_swiglu_merged_dsl: unsupported dtype {other:?}"),
        };
        let total = rows * inter;
        let out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[rows as u32, inter as u32])?;
        let gp = rocm_storage_ptr(gate_up.0, gate_up.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[gp, op, dims.as_ptr()],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, inter, rows);
        Ok(out)
    }

    /// Canonical DSL `moe_weighted_combine`: weighted top-k sum + optional shared-expert residual.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_weighted_combine_dsl(
        &self,
        dtype: DType,
        experts: (&RocmStorage, usize),
        scores: (&RocmStorage, usize),
        shared: Option<(&RocmStorage, usize)>,
        num_tokens: usize,
        topk: usize,
        hidden: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_weighted_combine_f32",
            DType::F16 => "moe_weighted_combine_f16",
            DType::BF16 => "moe_weighted_combine_bf16",
            other => crate::bail!("rocm moe_weighted_combine_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * hidden;
        let out = self.alloc_dsl_float(total, dtype)?;
        let has_shared = u32::from(shared.is_some());
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, topk as u32, hidden as u32, has_shared])?;
        let ep = rocm_storage_ptr(experts.0, experts.1, dtype)?;
        let scp = rocm_storage_ptr(scores.0, scores.1, DType::F32)?;
        let shp = match shared {
            Some((s, o)) => rocm_storage_ptr(s, o, dtype)?,
            None => ep,
        };
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[ep, scp, shp, op, dims.as_ptr()],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, hidden, num_tokens);
        Ok(out)
    }

    /// Canonical DSL `qk_norm_partial_rope`: fused per-head RMSNorm + partial NeoX RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_partial_rope_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        weight: (&RocmStorage, usize),
        cos_in: (&RocmStorage, usize),
        sin_in: (&RocmStorage, usize),
        batch: usize,
        n_heads: usize,
        seq_len: usize,
        head_dim: usize,
        half_rot: usize,
        eps: f32,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "qk_norm_partial_rope_f32",
            DType::F16 => "qk_norm_partial_rope_f16",
            DType::BF16 => "qk_norm_partial_rope_bf16",
            other => crate::bail!("rocm qk_norm_partial_rope_dsl: unsupported dtype {other:?}"),
        };
        let rows = batch * n_heads * seq_len;
        let out = self.alloc_dsl_float(rows * head_dim, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[
            n_heads as u32,
            seq_len as u32,
            head_dim as u32,
            half_rot as u32,
        ])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let wp = rocm_storage_ptr(weight.0, weight.1, DType::F32)?;
        let cosp = rocm_storage_ptr(cos_in.0, cos_in.1, DType::F32)?;
        let sinp = rocm_storage_ptr(sin_in.0, sin_in.1, DType::F32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, wp, cosp, sinp, op, cfg.as_ptr(), dims.as_ptr()],
                (rows as u32, 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, head_dim, rows);
        Ok(out)
    }

    /// Canonical DSL `gdn_decode_mixer_128`: fused L2-norm + gating + 128x128 recurrence + Gated RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_mixer_128_dsl(
        &self,
        out_dtype: DType,
        mixed_qkv: (&RocmStorage, usize),
        a_in: (&RocmStorage, usize),
        b_in: (&RocmStorage, usize),
        z_in: (&RocmStorage, usize),
        neg_exp_a: (&RocmStorage, usize),
        dt_bias: (&RocmStorage, usize),
        norm_w: (&RocmStorage, usize),
        state: (&mut RocmStorage, usize),
        batch_size: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> Result<RocmStorage> {
        let artifact = match out_dtype {
            DType::F32 => "gdn_decode_mixer_128_f32",
            DType::F16 => "gdn_decode_mixer_128_f16",
            DType::BF16 => "gdn_decode_mixer_128_bf16",
            other => crate::bail!("rocm gdn_decode_mixer_128_dsl: unsupported dtype {other:?}"),
        };
        let total_v_heads = batch_size * num_v_heads;
        let out = self.alloc_dsl_float(total_v_heads * 128, out_dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[
            num_k_heads as u32,
            u32::from(use_sigmoid),
            num_v_heads as u32,
        ])?;
        let qkvp = rocm_storage_ptr(mixed_qkv.0, mixed_qkv.1, DType::F32)?;
        let ap = rocm_storage_ptr(a_in.0, a_in.1, DType::F32)?;
        let bp = rocm_storage_ptr(b_in.0, b_in.1, DType::F32)?;
        let zp = rocm_storage_ptr(z_in.0, z_in.1, DType::F32)?;
        let neap = rocm_storage_ptr(neg_exp_a.0, neg_exp_a.1, DType::F32)?;
        let dtp = rocm_storage_ptr(dt_bias.0, dt_bias.1, DType::F32)?;
        let nwp = rocm_storage_ptr(norm_w.0, norm_w.1, DType::F32)?;
        let stp = rocm_storage_ptr(state.0, state.1, DType::F32)?;
        let op = rocm_storage_ptr(&out, 0, out_dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[
                    qkvp,
                    ap,
                    bp,
                    zp,
                    neap,
                    dtp,
                    nwp,
                    stp,
                    op,
                    cfg.as_ptr(),
                    dims.as_ptr(),
                ],
                (total_v_heads as u32, 1, 1),
                (128, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, total_v_heads, 128);
        Ok(out)
    }

    /// Canonical DSL `dflash2_block_conv`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_block_conv_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        dynamic_k: (&RocmStorage, usize),
        base_kernel: (&RocmStorage, usize),
        residual: Option<(&RocmStorage, usize)>,
        slots: usize,
        hidden: usize,
        kernel_size: usize,
        group_size: usize,
        half_idx: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "dflash2_block_conv_f32",
            DType::F16 => "dflash2_block_conv_f16",
            DType::BF16 => "dflash2_block_conv_bf16",
            other => crate::bail!("rocm dflash2_block_conv_dsl: unsupported dtype {other:?}"),
        };
        let total = slots * hidden;
        let out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            slots as u32,
            hidden as u32,
            kernel_size as u32,
            group_size as u32,
            half_idx as u32,
            u32::from(residual.is_some()),
        ])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let dkp = rocm_storage_ptr(dynamic_k.0, dynamic_k.1, dtype)?;
        let bkp = rocm_storage_ptr(base_kernel.0, base_kernel.1, dtype)?;
        let rp = match residual {
            Some((s, o)) => rocm_storage_ptr(s, o, dtype)?,
            None => xp,
        };
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, dkp, bkp, rp, op, dims.as_ptr()],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, hidden, slots);
        Ok(out)
    }

    /// Canonical DSL `dflash2_topk`.
    pub fn dflash2_topk_dsl(
        &self,
        dtype: DType,
        logits: (&RocmStorage, usize),
        nrows: usize,
        ncols: usize,
        k: usize,
    ) -> Result<(RocmStorage, RocmStorage)> {
        let artifact = match dtype {
            DType::F32 => "dflash2_topk_f32",
            DType::F16 => "dflash2_topk_f16",
            DType::BF16 => "dflash2_topk_bf16",
            other => crate::bail!("rocm dflash2_topk_dsl: unsupported dtype {other:?}"),
        };
        let vals = self.alloc_dsl_float(nrows * k, DType::F32)?;
        let idxs = self.alloc_dsl_u32(nrows * k)?;
        let dims = self.dsl_const_u32_slice(&[nrows as u32, ncols as u32, k as u32])?;
        let lp = rocm_storage_ptr(logits.0, logits.1, dtype)?;
        let vp = rocm_storage_ptr(&vals, 0, DType::F32)?;
        let ip = rocm_storage_ptr(&idxs, 0, DType::U32)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[lp, vp, ip, dims.as_ptr()],
                (nrows as u32, 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, ncols, nrows);
        Ok((vals, idxs))
    }

    /// Canonical DSL `dflash2_greedy_walk`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_greedy_walk_dsl(
        &self,
        dtype: DType,
        topk_vals: (&RocmStorage, usize),
        topk_ids: (&RocmStorage, usize),
        gate_hidden: (&RocmStorage, usize),
        pred_codebook: (&RocmStorage, usize),
        succ_codebook: (&RocmStorage, usize),
        anchor_token: u32,
        slots: usize,
        top_k: usize,
        rank: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "dflash2_greedy_walk_f32",
            DType::F16 => "dflash2_greedy_walk_f16",
            DType::BF16 => "dflash2_greedy_walk_bf16",
            other => crate::bail!("rocm dflash2_greedy_walk_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_u32(slots)?;
        let dims =
            self.dsl_const_u32_slice(&[anchor_token, slots as u32, top_k as u32, rank as u32])?;
        let vp = rocm_storage_ptr(topk_vals.0, topk_vals.1, DType::F32)?;
        let ip = rocm_storage_ptr(topk_ids.0, topk_ids.1, DType::U32)?;
        let gp = rocm_storage_ptr(gate_hidden.0, gate_hidden.1, dtype)?;
        let pp = rocm_storage_ptr(pred_codebook.0, pred_codebook.1, dtype)?;
        let sp = rocm_storage_ptr(succ_codebook.0, succ_codebook.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, DType::U32)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[vp, ip, gp, pp, sp, op, dims.as_ptr()],
                (1, 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, rank, slots);
        Ok(out)
    }

    /// Canonical DSL `qsa_index_score`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_index_score_dsl(
        &self,
        dtype: DType,
        q: (&RocmStorage, usize),
        kc: (&RocmStorage, usize),
        rows: usize,
        heads: usize,
        groups: usize,
        dim: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "qsa_index_score_f32",
            DType::F16 => "qsa_index_score_f16",
            DType::BF16 => "qsa_index_score_bf16",
            other => crate::bail!("rocm qsa_index_score_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(rows * groups, DType::F32)?;
        let dims =
            self.dsl_const_u32_slice(&[rows as u32, heads as u32, groups as u32, dim as u32])?;
        let qp = rocm_storage_ptr(q.0, q.1, dtype)?;
        let kp = rocm_storage_ptr(kc.0, kc.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, DType::F32)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[qp, kp, op, dims.as_ptr()],
                (groups as u32, rows as u32, 1),
                (64, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, groups, rows);
        Ok(out)
    }

    /// Canonical DSL `qsa_topk_expand`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_topk_expand_dsl(
        &self,
        scores: (&RocmStorage, usize),
        row_meta: (&RocmStorage, usize),
        rows: usize,
        stride_groups: usize,
        blocks: usize,
        ratio: usize,
        out_width: usize,
    ) -> Result<RocmStorage> {
        let artifact = "qsa_topk_expand_f32";
        let out = self.alloc_dsl_u32(rows * out_width)?;
        let dims = self.dsl_const_u32_slice(&[
            rows as u32,
            stride_groups as u32,
            blocks as u32,
            ratio as u32,
            out_width as u32,
        ])?;
        let sp = rocm_storage_ptr(scores.0, scores.1, DType::F32)?;
        let mp = rocm_storage_ptr(row_meta.0, row_meta.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, DType::U32)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[sp, mp, op, dims.as_ptr()],
                (rows as u32, 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, stride_groups, rows);
        Ok(out)
    }

    /// Canonical DSL `qsa_gather_paged_kv`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_dsl(
        &self,
        dtype: DType,
        cache: (&RocmStorage, usize),
        block_table: (&RocmStorage, usize),
        tokens: (&RocmStorage, usize),
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "qsa_gather_paged_kv_f32",
            DType::F16 => "qsa_gather_paged_kv_f16",
            DType::BF16 => "qsa_gather_paged_kv_bf16",
            other => crate::bail!("rocm qsa_gather_paged_kv_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(heads * n_tokens * dim, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ])?;
        let cp = rocm_storage_ptr(cache.0, cache.1, dtype)?;
        let btp = rocm_storage_ptr(block_table.0, block_table.1, DType::U32)?;
        let tkp = rocm_storage_ptr(tokens.0, tokens.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[cp, btp, tkp, op, dims.as_ptr()],
                (n_tokens as u32, heads as u32, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n_tokens, heads);
        Ok(out)
    }

    /// Canonical DSL `qsa_gather_paged_kv_fp8`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_fp8_dsl(
        &self,
        out_dtype: DType,
        cache: (&RocmStorage, usize),
        scale: (&RocmStorage, usize),
        block_table: (&RocmStorage, usize),
        tokens: (&RocmStorage, usize),
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<RocmStorage> {
        let artifact = match out_dtype {
            DType::F32 => "qsa_gather_paged_kv_fp8_f32",
            DType::F16 => "qsa_gather_paged_kv_fp8_f16",
            DType::BF16 => "qsa_gather_paged_kv_fp8_bf16",
            other => crate::bail!("rocm qsa_gather_paged_kv_fp8_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(heads * n_tokens * dim, out_dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ])?;
        let cp = rocm_storage_ptr(cache.0, cache.1, DType::F8E4M3)?;
        let scp = rocm_storage_ptr(scale.0, scale.1, DType::F32)?;
        let btp = rocm_storage_ptr(block_table.0, block_table.1, DType::U32)?;
        let tkp = rocm_storage_ptr(tokens.0, tokens.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, out_dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[cp, scp, btp, tkp, op, dims.as_ptr()],
                (n_tokens as u32, heads as u32, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n_tokens, heads);
        Ok(out)
    }

    /// Canonical DSL `gdn_scan_trail_io`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_trail_dsl(
        &self,
        dtype: DType,
        q: (&RocmStorage, usize),
        k: (&RocmStorage, usize),
        v: (&RocmStorage, usize),
        g: (&RocmStorage, usize),
        beta: (&RocmStorage, usize),
        state: (&mut RocmStorage, usize),
        bh_total: usize,
        seq_len: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<(RocmStorage, RocmStorage)> {
        let artifact = match (k_dim, v_dim, dtype) {
            (128, 128, DType::F32) => "gdn_scan_trail_io_k128_v128_f32",
            (128, 128, DType::F16) => "gdn_scan_trail_io_k128_v128_f16",
            (128, 128, DType::BF16) => "gdn_scan_trail_io_k128_v128_bf16",
            (64, 64, DType::F32) => "gdn_scan_trail_io_k64_v64_f32",
            (64, 64, DType::F16) => "gdn_scan_trail_io_k64_v64_f16",
            (64, 64, DType::BF16) => "gdn_scan_trail_io_k64_v64_bf16",
            _ => crate::bail!("rocm gdn_scan_trail_dsl: unsupported ({k_dim}, {v_dim}, {dtype:?})"),
        };
        let out = self.alloc_dsl_float(bh_total * seq_len * v_dim, dtype)?;
        let trail = self.alloc_dsl_float(seq_len * bh_total * k_dim * v_dim, DType::F32)?;
        let dims = self.dsl_const_u32_slice(&[bh_total as u32, seq_len as u32])?;
        let qp = rocm_storage_ptr(q.0, q.1, dtype)?;
        let kp = rocm_storage_ptr(k.0, k.1, dtype)?;
        let vp = rocm_storage_ptr(v.0, v.1, dtype)?;
        let gp = rocm_storage_ptr(g.0, g.1, DType::F32)?;
        let bp = rocm_storage_ptr(beta.0, beta.1, DType::F32)?;
        let sp = rocm_storage_ptr(state.0, state.1, DType::F32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        let tp = rocm_storage_ptr(&trail, 0, DType::F32)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[qp, kp, vp, gp, bp, sp, op, tp, dims.as_ptr()],
                ((v_dim / 64) as u32, bh_total as u32, 1),
                (64, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, bh_total, seq_len);
        Ok((out, trail))
    }

    /// Canonical DSL `ple_ngram_hash`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_ngram_hash_dsl(
        &self,
        seq: (&RocmStorage, usize),
        mult_lo: (&RocmStorage, usize),
        mult_hi: (&RocmStorage, usize),
        sizes: (&RocmStorage, usize),
        offsets: (&RocmStorage, usize),
        batch: usize,
        seq_len: usize,
        order: usize,
        heads: usize,
        eos: u32,
    ) -> Result<RocmStorage> {
        let total_tokens = batch * seq_len;
        let total_heads = (order - 1) * heads;
        let out = self.alloc_dsl_u32(total_tokens * total_heads)?;
        let dims = self.dsl_const_u32_slice(&[
            batch as u32,
            seq_len as u32,
            order as u32,
            heads as u32,
            eos,
        ])?;
        let sp = rocm_storage_ptr(seq.0, seq.1, DType::U32)?;
        let mlp = rocm_storage_ptr(mult_lo.0, mult_lo.1, DType::U32)?;
        let mhp = rocm_storage_ptr(mult_hi.0, mult_hi.1, DType::U32)?;
        let szp = rocm_storage_ptr(sizes.0, sizes.1, DType::U32)?;
        let offp = rocm_storage_ptr(offsets.0, offsets.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, DType::U32)?;
        unsafe {
            self.dispatch_dsl_raw(
                "ple_ngram_hash_u32",
                &[sp, mlp, mhp, szp, offp, op, dims.as_ptr()],
                ((total_tokens as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, "ple_ngram_hash_u32", total_heads, total_tokens);
        Ok(out)
    }

    /// Canonical DSL `ple_gate_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_norm_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        key: (&RocmStorage, usize),
        value: (&RocmStorage, usize),
        norm_query: (&RocmStorage, usize),
        norm_key: (&RocmStorage, usize),
        norm_conv: (&RocmStorage, usize),
        tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(RocmStorage, RocmStorage)> {
        let artifact = match dtype {
            DType::F32 => "ple_gate_norm_f32",
            DType::F16 => "ple_gate_norm_f16",
            DType::BF16 => "ple_gate_norm_bf16",
            other => crate::bail!("rocm ple_gate_norm_dsl: unsupported dtype {other:?}"),
        };
        let total = tokens * n_streams * hidden;
        let gv = self.alloc_dsl_float(total, dtype)?;
        let u = self.alloc_dsl_float(total, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[tokens as u32, n_streams as u32, hidden as u32])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let kp = rocm_storage_ptr(key.0, key.1, dtype)?;
        let vp = rocm_storage_ptr(value.0, value.1, dtype)?;
        let nqp = rocm_storage_ptr(norm_query.0, norm_query.1, DType::F32)?;
        let nkp = rocm_storage_ptr(norm_key.0, norm_key.1, DType::F32)?;
        let ncp = rocm_storage_ptr(norm_conv.0, norm_conv.1, DType::F32)?;
        let gvp = rocm_storage_ptr(&gv, 0, dtype)?;
        let up = rocm_storage_ptr(&u, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[
                    xp,
                    kp,
                    vp,
                    nqp,
                    nkp,
                    ncp,
                    gvp,
                    up,
                    cfg.as_ptr(),
                    dims.as_ptr(),
                ],
                ((tokens * n_streams) as u32, 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, hidden, tokens * n_streams);
        Ok((gv, u))
    }

    /// Canonical DSL `ple_dilated_conv_silu_add`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_silu_add_dsl(
        &self,
        dtype: DType,
        u: (&RocmStorage, usize),
        gv: (&RocmStorage, usize),
        conv_w: (&RocmStorage, usize),
        state_in: (&RocmStorage, usize),
        batch: usize,
        seq_len: usize,
        channels: usize,
        kernel: usize,
        dilation: usize,
        has_state: bool,
        record_trail: bool,
    ) -> Result<(RocmStorage, RocmStorage, Option<RocmStorage>)> {
        let artifact = match dtype {
            DType::F32 => "ple_dilated_conv_silu_add_f32",
            DType::F16 => "ple_dilated_conv_silu_add_f16",
            DType::BF16 => "ple_dilated_conv_silu_add_bf16",
            other => {
                crate::bail!("rocm ple_dilated_conv_silu_add_dsl: unsupported dtype {other:?}")
            }
        };
        let total = batch * seq_len * channels;
        let rows = (kernel - 1) * dilation;
        let state_out = self.alloc_dsl_float(batch * channels * rows, dtype)?;
        let delta = self.alloc_dsl_float(total, DType::F32)?;
        let trail_elems = if record_trail {
            seq_len * batch * channels * rows
        } else {
            1
        };
        let trail = self.alloc_dsl_float(trail_elems, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            batch as u32,
            seq_len as u32,
            channels as u32,
            kernel as u32,
            dilation as u32,
            u32::from(has_state),
            u32::from(record_trail),
        ])?;
        let up = rocm_storage_ptr(u.0, u.1, dtype)?;
        let gvp = rocm_storage_ptr(gv.0, gv.1, dtype)?;
        let wp = rocm_storage_ptr(conv_w.0, conv_w.1, dtype)?;
        let sip = rocm_storage_ptr(state_in.0, state_in.1, dtype)?;
        let sop = rocm_storage_ptr(&state_out, 0, dtype)?;
        let dop = rocm_storage_ptr(&delta, 0, DType::F32)?;
        let top = rocm_storage_ptr(&trail, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[up, gvp, wp, sip, sop, dop, top, dims.as_ptr()],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, channels, batch * seq_len);
        Ok((delta, state_out, record_trail.then_some(trail)))
    }

    /// Canonical DSL `ple_fp8_gather_overlay`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_fp8_gather_overlay_dsl(
        &self,
        out_dtype: DType,
        row_ids: (&RocmStorage, usize),
        base_fp8_u32: (&RocmStorage, usize),
        overlay_keys: (&RocmStorage, usize),
        overlay_revs: (&RocmStorage, usize),
        overlay_vals: (&RocmStorage, usize),
        num_lookups: usize,
        width: usize,
        scale: f32,
        overlay_mask: u32,
        pinned_rev: u32,
        has_overlay: bool,
    ) -> Result<RocmStorage> {
        let artifact = match out_dtype {
            DType::F32 => "ple_fp8_gather_overlay_f32",
            DType::F16 => "ple_fp8_gather_overlay_f16",
            DType::BF16 => "ple_fp8_gather_overlay_bf16",
            other => crate::bail!("rocm ple_fp8_gather_overlay_dsl: unsupported dtype {other:?}"),
        };
        let total = num_lookups * width;
        let out = self.alloc_dsl_float(total, out_dtype)?;
        let cfg = self.dsl_const_f32_slice(&[scale])?;
        let dims = self.dsl_const_u32_slice(&[
            num_lookups as u32,
            width as u32,
            overlay_mask,
            pinned_rev,
            u32::from(has_overlay),
        ])?;
        let rp = rocm_storage_ptr(row_ids.0, row_ids.1, DType::U32)?;
        let bp = rocm_storage_ptr(base_fp8_u32.0, base_fp8_u32.1, DType::U32)?;
        let okp = rocm_storage_ptr(overlay_keys.0, overlay_keys.1, DType::U32)?;
        let orp = rocm_storage_ptr(overlay_revs.0, overlay_revs.1, DType::U32)?;
        let ovp = rocm_storage_ptr(overlay_vals.0, overlay_vals.1, out_dtype)?;
        let op = rocm_storage_ptr(&out, 0, out_dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[rp, bp, okp, orp, ovp, op, cfg.as_ptr(), dims.as_ptr()],
                ((total as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, width, num_lookups);
        Ok(out)
    }

    /// Canonical DSL `moe_afq_gate_up_silu`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_gate_up_silu_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        w_gate: (&RocmStorage, usize),
        s_gate: (&RocmStorage, usize),
        b_gate: (&RocmStorage, usize),
        w_up: (&RocmStorage, usize),
        s_up: (&RocmStorage, usize),
        b_up: (&RocmStorage, usize),
        offsets: (&RocmStorage, usize),
        rowids: (&RocmStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        act_mode: u32,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_afq_gate_up_silu_f32",
            DType::F16 => "moe_afq_gate_up_silu_f16",
            DType::BF16 => "moe_afq_gate_up_silu_bf16",
            other => crate::bail!("rocm moe_afq_gate_up_silu_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            act_mode,
        ])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let wgp = rocm_storage_ptr(w_gate.0, w_gate.1, DType::U32)?;
        let sgp = rocm_storage_ptr(s_gate.0, s_gate.1, dtype)?;
        let bgp = rocm_storage_ptr(b_gate.0, b_gate.1, dtype)?;
        let wup = rocm_storage_ptr(w_up.0, w_up.1, DType::U32)?;
        let sup = rocm_storage_ptr(s_up.0, s_up.1, dtype)?;
        let bup = rocm_storage_ptr(b_up.0, b_up.1, dtype)?;
        let offp = rocm_storage_ptr(offsets.0, offsets.1, DType::U32)?;
        let rowp = rocm_storage_ptr(rowids.0, rowids.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[
                    xp,
                    wgp,
                    sgp,
                    bgp,
                    wup,
                    sup,
                    bup,
                    offp,
                    rowp,
                    op,
                    meta.as_ptr(),
                ],
                ((n as u32).div_ceil(4), num_experts as u32, 1),
                (128, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_afq_down_weighted`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_down_weighted_dsl(
        &self,
        dtype: DType,
        act: (&RocmStorage, usize),
        w_down: (&RocmStorage, usize),
        s_down: (&RocmStorage, usize),
        b_down: (&RocmStorage, usize),
        ids: (&RocmStorage, usize),
        weights: (&RocmStorage, usize),
        shared: (&RocmStorage, usize),
        num_tokens: usize,
        n: usize,
        k: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        has_shared: bool,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_afq_down_weighted_f32",
            DType::F16 => "moe_afq_down_weighted_f16",
            DType::BF16 => "moe_afq_down_weighted_bf16",
            other => crate::bail!("rocm moe_afq_down_weighted_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(num_tokens * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_tokens as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(has_shared),
        ])?;
        let ap = rocm_storage_ptr(act.0, act.1, dtype)?;
        let wdp = rocm_storage_ptr(w_down.0, w_down.1, DType::U32)?;
        let sdp = rocm_storage_ptr(s_down.0, s_down.1, dtype)?;
        let bdp = rocm_storage_ptr(b_down.0, b_down.1, dtype)?;
        let idp = rocm_storage_ptr(ids.0, ids.1, DType::U32)?;
        let wp = rocm_storage_ptr(weights.0, weights.1, DType::F32)?;
        let shp = rocm_storage_ptr(shared.0, shared.1, dtype)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[ap, wdp, sdp, bdp, idp, wp, shp, op, meta.as_ptr()],
                ((n as u32).div_ceil(4), num_tokens as u32, 1),
                (128, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_afq_grouped_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_grouped_proj_dsl(
        &self,
        dtype: DType,
        x: (&RocmStorage, usize),
        w_q: (&RocmStorage, usize),
        scales: (&RocmStorage, usize),
        biases: (&RocmStorage, usize),
        offsets: (&RocmStorage, usize),
        rowids: (&RocmStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        x_has_slot: bool,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_afq_grouped_proj_f32",
            DType::F16 => "moe_afq_grouped_proj_f16",
            DType::BF16 => "moe_afq_grouped_proj_bf16",
            other => crate::bail!("rocm moe_afq_grouped_proj_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(x_has_slot),
        ])?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let wp = rocm_storage_ptr(w_q.0, w_q.1, DType::U32)?;
        let sp = rocm_storage_ptr(scales.0, scales.1, dtype)?;
        let bp = rocm_storage_ptr(biases.0, biases.1, dtype)?;
        let offp = rocm_storage_ptr(offsets.0, offsets.1, DType::U32)?;
        let rowp = rocm_storage_ptr(rowids.0, rowids.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[xp, wp, sp, bp, offp, rowp, op, meta.as_ptr()],
                ((n as u32).div_ceil(4), num_experts as u32, 1),
                (128, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_grouped_pq2_0`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_pq2_0_dsl(
        &self,
        dtype: DType,
        wq: (&RocmStorage, usize),
        x: (&RocmStorage, usize),
        offsets: (&RocmStorage, usize),
        rowids: (&RocmStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_grouped_pq2_0_f32",
            DType::F16 => "moe_grouped_pq2_0_f16",
            DType::BF16 => "moe_grouped_pq2_0_bf16",
            other => crate::bail!("rocm moe_grouped_pq2_0_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let wp = rocm_storage_ptr(wq.0, wq.1, DType::U32)?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let offp = rocm_storage_ptr(offsets.0, offsets.1, DType::U32)?;
        let rowp = rocm_storage_ptr(rowids.0, rowids.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[wp, xp, offp, rowp, op, meta.as_ptr()],
                ((n as u32).div_ceil(4), num_experts as u32, 1),
                (128, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_grouped_q4k`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_q4k_dsl(
        &self,
        dtype: DType,
        wq: (&RocmStorage, usize),
        x: (&RocmStorage, usize),
        offsets: (&RocmStorage, usize),
        rowids: (&RocmStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_grouped_q4k_f32",
            DType::F16 => "moe_grouped_q4k_f16",
            DType::BF16 => "moe_grouped_q4k_bf16",
            other => crate::bail!("rocm moe_grouped_q4k_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let wp = rocm_storage_ptr(wq.0, wq.1, DType::U32)?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let offp = rocm_storage_ptr(offsets.0, offsets.1, DType::U32)?;
        let rowp = rocm_storage_ptr(rowids.0, rowids.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[wp, xp, offp, rowp, op, meta.as_ptr()],
                ((n as u32).div_ceil(4), num_experts as u32, 1),
                (128, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_mxfp4_grouped_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp4_grouped_proj_dsl(
        &self,
        dtype: DType,
        w_fp4: (&RocmStorage, usize),
        scales_e8m0: (&RocmStorage, usize),
        x: (&RocmStorage, usize),
        offsets: (&RocmStorage, usize),
        rowids: (&RocmStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<RocmStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_mxfp4_grouped_proj_f32",
            DType::F16 => "moe_mxfp4_grouped_proj_f16",
            DType::BF16 => "moe_mxfp4_grouped_proj_bf16",
            other => crate::bail!("rocm moe_mxfp4_grouped_proj_dsl: unsupported dtype {other:?}"),
        };
        let out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let wfp = rocm_storage_ptr(w_fp4.0, w_fp4.1, DType::U32)?;
        let scp = rocm_storage_ptr(scales_e8m0.0, scales_e8m0.1, DType::U32)?;
        let xp = rocm_storage_ptr(x.0, x.1, dtype)?;
        let offp = rocm_storage_ptr(offsets.0, offsets.1, DType::U32)?;
        let rowp = rocm_storage_ptr(rowids.0, rowids.1, DType::U32)?;
        let op = rocm_storage_ptr(&out, 0, dtype)?;
        unsafe {
            self.dispatch_dsl_raw(
                artifact,
                &[wfp, scp, xp, offp, rowp, op, meta.as_ptr()],
                ((n as u32).div_ceil(4), num_experts as u32, 1),
                (128, 1, 1),
            )?;
        }
        dsl::note_dispatch(QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }
}

fn parse_launch_bounds_x(hip: &str) -> Option<u32> {
    let idx = hip.find("__launch_bounds__(")?;
    let rest = &hip[idx + "__launch_bounds__(".len()..];
    let end = rest.find(')')?;
    rest[..end].trim().split(',').next()?.trim().parse().ok()
}

fn rocm_storage_ptr(s: &RocmStorage, elem_offset: usize, dtype: DType) -> Result<*mut c_void> {
    if s.slice.dtype() != dtype {
        crate::bail!(
            "rocm_storage_ptr: expected dtype {dtype:?}, got {:?}",
            s.slice.dtype()
        );
    }
    Ok(unsafe { s.slice.offset_ptr(elem_offset) })
}

#[cfg(test)]
mod graph_pin_tests {
    use super::*;

    #[test]
    fn rocm_dsl_const_cache_pins_graph_captured_entries_across_clear() -> Result<()> {
        let Ok(dev) = RocmDevice::new(0) else {
            return Ok(());
        };
        // 1. Warmup allocation BEFORE capture scope (`capture_reserved == false`).
        let u32_key = [1u32, 16, 128, 0xCAFE_BABE];
        let f32_key = [0.08838835f32, 0.0f32, 1.25f32];
        let u32_warm = dev.dsl_const_u32_slice(&u32_key)?;
        let f32_warm = dev.dsl_const_f32_slice(&f32_key)?;
        let u32_ptr = u32_warm.as_ptr() as usize;
        let f32_ptr = f32_warm.as_ptr() as usize;
        drop(u32_warm);
        drop(f32_warm);

        // 2. Hit both entries during a hipGraph capture scope -> must pin them permanently.
        dev.begin_graph_capture_scope();
        let u32_cap = dev.dsl_const_u32_slice(&u32_key)?;
        let f32_cap = dev.dsl_const_f32_slice(&f32_key)?;
        assert_eq!(u32_cap.as_ptr() as usize, u32_ptr);
        assert_eq!(f32_cap.as_ptr() as usize, f32_ptr);
        drop(u32_cap);
        drop(f32_cap);
        dev.end_graph_capture_scope();

        // 3. Churn >2048 u32 keys and >512 f32 keys to force `guard.clear()` on both caches.
        for i in 0u32..2100 {
            let _ = dev.dsl_const_u32_slice(&[0xDEAD_0000, i, i ^ 0x5555, 7])?;
        }
        for i in 0u32..550 {
            let _ = dev.dsl_const_f32_slice(&[i as f32 + 0.125, -1.0])?;
        }

        // 4. Re-query: pinned entries MUST retain the exact device pointer and intact contents.
        let u32_after = dev.dsl_const_u32_slice(&u32_key)?;
        let f32_after = dev.dsl_const_f32_slice(&f32_key)?;
        assert_eq!(
            u32_after.as_ptr() as usize,
            u32_ptr,
            "captured u32 DSL metadata pointer was evicted on cache clear"
        );
        assert_eq!(
            f32_after.as_ptr() as usize,
            f32_ptr,
            "captured f32 DSL metadata pointer was evicted on cache clear"
        );
        assert_eq!(dev.clone_dtoh(&u32_after)?, u32_key.to_vec());
        assert_eq!(dev.clone_dtoh(&f32_after)?, f32_key.to_vec());
        Ok(())
    }
}
