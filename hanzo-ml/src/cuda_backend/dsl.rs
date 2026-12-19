//! CUDA DSL kernel artifact registry, single-compile NVRTC loader, and dispatch seam.
//!
//! Mirrors `metal_backend::kernel_msl` + `dispatch_dsl`: every `.cu` file under `src/cuda/dsl/` is
//! generated from `hanzo-kernel` via `spirv-offline` for interleaved RoPE and
//! `kernel-gen --target cuda` for other artifacts. Both commands support `--check`.
//! Compiled once per `(device, artifact)` via NVRTC and cached.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig, PushKernelArg};

use super::device::{CudaDevice, CudaFunc, DeviceId};
use super::{CudaStorage, CudaStorageSlice, WrapErr};
use crate::{DType, Error, Result};

/// A committed CUDA DSL artifact: generated `.cu` source and its `extern "C" __global__` entry name.
pub struct CudaDslArtifact {
    pub cu: &'static str,
    pub entry: &'static str,
}

macro_rules! cuda_dsl_artifacts {
    ($($name:literal => $entry:literal),* $(,)?) => {
        /// Every committed CUDA DSL artifact name, for diagnostics and drift tests.
        pub const CUDA_DSL_ARTIFACTS: &[&str] = &[$($name),*];
        /// Resolve a committed CUDA DSL artifact by name.
        pub fn kernel_cu(name: &str) -> Result<CudaDslArtifact> {
            match name {
                $($name => Ok(CudaDslArtifact {
                    cu: include_str!(concat!("../cuda/dsl/", $name, ".cu")),
                    entry: $entry,
                }),)*
                _ => Err(Error::Msg(format!(
                    "no committed CUDA DSL artifact for '{name}'"
                ))),
            }
        }
    };
}

impl CudaStorage {
    /// One F32 dispatch for independently strided interleaved rotary tables.
    pub fn rope_i(
        &self,
        layout: &crate::Layout,
        cos: &Self,
        cos_l: &crate::Layout,
        sin: &Self,
        sin_l: &crate::Layout,
    ) -> Result<Self> {
        let (CudaStorageSlice::F32(x), CudaStorageSlice::F32(c), CudaStorageSlice::F32(s)) =
            (&self.slice, &cos.slice, &sin.slice)
        else {
            crate::bail!("CUDA rope_i requires F32 buffers")
        };
        let dev = &self.device;
        if [cos, sin].iter().any(|t| t.device.id() != dev.id()) {
            crate::bail!("CUDA rope_i requires one device")
        }
        let mut plan = crate::rope_plan::RopePlan::new(
            layout, cos_l, sin_l, [x.len(), c.len(), s.len()],
        )?;
        let mut out = dev.alloc_dsl_float(plan.count, DType::F32)?;
        if plan.count == 0 {
            return Ok(out);
        }
        // Pass view offsets in device pointers. Successive tokens reuse
        // the same cached metadata, even as position table offsets advance.
        plan.params[3..6].fill(0);
        let dims = dev.dsl_const_u32_slice(&plan.params)?;
        let stream = dev.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(self, layout.start_offset(), DType::F32, &stream)?;
            let (cp, _gc) = cuda_storage_ptr(cos, cos_l.start_offset(), DType::F32, &stream)?;
            let (sp, _gs) = cuda_storage_ptr(sin, sin_l.start_offset(), DType::F32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, DType::F32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            // SAFETY: RopePlan validated all offsets and extents against the
            // backing allocations. All stream guards live through the launch.
            unsafe {
                dev.dispatch_dsl_raw::<10>(
                    "rope_interleaved_strided",
                    &[xp, cp, sp, op, dp],
                    plan.grid,
                    (64, 1, 1),
                )?;
            }
        }
        Ok(out)
    }
}

cuda_dsl_artifacts! {
    "rope_interleaved_strided" => "rope_interleaved_strided",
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
    "qsa_sparse_prefill_f32" => "qsa_sparse_prefill_f_f32",
    "qsa_sparse_prefill_f16" => "qsa_sparse_prefill_f_",
    "qsa_sparse_prefill_bf16" => "qsa_sparse_prefill_f_",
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

/// Trailing `const __grid_constant__ info_st info` parameter emitted by cubecl-cpp CUDA kernels
/// (`static_meta[2 * num_buffers]`).
#[repr(C)]
#[derive(Clone, Copy)]
struct CudaDslInfoN<const N: usize>([u32; N]);

// SAFETY: plain `[u32; N]` POD struct matching `struct info_st { uint32 static_meta[N]; };`.
unsafe impl<const N: usize> DeviceRepr for CudaDslInfoN<N> {}

/// Compute exact dynamic shared memory bytes declared by cubecl's `// Shared array size: N, B bytes`
/// + `&dynamic_shared_mem[OFF]` prologue comments.
fn parse_dynamic_shared_mem_bytes(cu: &str) -> u32 {
    let mut max_end = 0u32;
    let mut pending_bytes = 0u32;
    for line in cu.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("// Shared array size:") {
            if let Some(after_comma) = rest.split(',').nth(1) {
                if let Some(num) = after_comma.split_whitespace().next() {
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

fn cuda_include_paths() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for var in [
        "CUDA_TOOLKIT_ROOT_DIR",
        "CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_PATH",
    ] {
        if let Ok(v) = std::env::var(var) {
            roots.push(PathBuf::from(v));
        }
    }
    roots.push(PathBuf::from("/usr/local/cuda"));
    roots.push(PathBuf::from("/usr/local/cuda-13.0"));
    roots.push(PathBuf::from("/usr/local/cuda-12.8"));
    let mut out = Vec::new();
    for root in roots {
        let inc = root.join("include");
        if inc.join("cuda_fp16.h").exists() {
            let cccl = inc.join("cccl");
            out.push(inc);
            if cccl.exists() {
                out.push(cccl);
            }
            break;
        }
    }
    if out.is_empty() && PathBuf::from("/usr/include/cuda_fp16.h").exists() {
        out.push(PathBuf::from("/usr/include"));
    }
    out
}

/// Build the concrete NVRTC `--gpu-architecture` flag for compute capability
/// `cc = major * 100 + minor * 10`.
///
/// Using a real `sm_*` target (`sm_121a` on GB10, `sm_120a` on RTX PRO 6000 / RTX 50xx,
/// `sm_110` on IGX Thor, `sm_100a`/`sm_103a` on B200/B300, `sm_90a` on Hopper, `sm_89` on Ada,
/// `sm_86`/`sm_80` on Ampere) causes NVRTC to emit a native SASS CUBIN alongside PTX so
/// `cuModuleLoadData` can load the binary directly without invoking the driver's PTX JIT compiler.
fn cuda_arch_flag(cc: i32) -> String {
    let major = cc / 100;
    let minor = (cc % 100) / 10;
    // Family-specific `a` suffix applies to Hopper (90a), Blackwell DC/Ultra (100a/103a),
    // and Blackwell Workstation/Spark (120a/121a). IGX/Jetson Thor uses `sm_110`.
    match (major, minor) {
        (9, 0) | (10, 0) | (10, 3) | (12, 0) | (12, 1) => {
            format!("--gpu-architecture=sm_{major}{minor}a")
        }
        _ => format!("--gpu-architecture=sm_{major}{minor}"),
    }
}

/// Ordered NVRTC architecture fallback chain for `cc`: tries the preferred concrete `sm_*` target
/// first, falls back to base `sm_{major}{minor}` if the `a` suffix is unsupported by the loaded
/// NVRTC library, and finally falls back to forward-compatible `compute_80` PTX so newer GPUs
/// (e.g. `sm_110` Thor, `sm_121` GB10) never fail when paired with an older NVRTC toolkit.
fn cuda_arch_fallback_chain(cc: i32) -> Vec<String> {
    let major = cc / 100;
    let minor = (cc % 100) / 10;
    let primary = cuda_arch_flag(cc);
    let mut chain = vec![primary.clone()];
    let plain = format!("--gpu-architecture=sm_{major}{minor}");
    if plain != primary {
        chain.push(plain);
    }
    let ptx_fallback = if cc >= 800 {
        "--gpu-architecture=compute_80".to_string()
    } else {
        format!("--gpu-architecture=compute_{major}{minor}")
    };
    if !chain.contains(&ptx_fallback) {
        chain.push(ptx_fallback);
    }
    chain
}

/// Output of NVRTC compilation: native SASS CUBIN (preferred) or PTX source fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CompiledKernel {
    Cubin(Vec<u8>),
    Ptx(String),
}

impl CompiledKernel {
    fn into_module(self) -> cudarc::nvrtc::Ptx {
        match self {
            Self::Cubin(bytes) => cudarc::nvrtc::Ptx::from_binary(bytes),
            Self::Ptx(src) => cudarc::nvrtc::Ptx::from_src(src),
        }
    }
}

/// Extract the compiled native CUBIN from an NVRTC program when NVRTC produced one.
///
/// # Safety
/// `prog` must be a successfully compiled, live `nvrtcProgram`.
unsafe fn get_nvrtc_cubin(prog: cudarc::nvrtc::sys::nvrtcProgram) -> Option<Vec<u8>> {
    let mut size: usize = 0;
    if cudarc::nvrtc::sys::nvrtcGetCUBINSize(prog, &mut size)
        .result()
        .is_err()
        || size == 0
    {
        return None;
    }
    let mut cubin = vec![0u8; size];
    if cudarc::nvrtc::sys::nvrtcGetCUBIN(prog, cubin.as_mut_ptr().cast::<std::ffi::c_char>())
        .result()
        .is_err()
    {
        return None;
    }
    Some(cubin)
}

/// Compile CUDA `.cu` source via NVRTC for compute capability `cc` (`major * 100 + minor * 10`).
///
/// Prefers native ELF CUBIN (`nvrtcGetCUBIN`) emitted for concrete `sm_*` targets (such as
/// `sm_121a` on GB10) so `cuModuleLoadData` bypasses driver PTX JIT and avoids
/// `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (222) when the loaded NVRTC toolkit (e.g. CUDA 13.4)
/// is newer than the kernel driver (e.g. CUDA 13.0). Falls back to PTX only if NVRTC yields
/// no CUBIN.
fn compile_cu_to_ptx(src: &str, cc: i32) -> Result<CompiledKernel> {
    let inc_opts: Vec<String> = cuda_include_paths()
        .into_iter()
        .map(|p| format!("--include-path={}", p.display()))
        .collect();
    let csrc = CString::new(src).map_err(|e| Error::Msg(format!("NVRTC CString: {e}")))?;
    let candidates = cuda_arch_fallback_chain(cc);
    let mut last_err: Option<Error> = None;

    for (attempt, arch) in candidates.iter().enumerate() {
        let mut opts: Vec<&str> = Vec::with_capacity(2 + inc_opts.len());
        opts.push(arch.as_str());
        for inc in &inc_opts {
            opts.push(inc.as_str());
        }
        opts.push("-lineinfo");

        // SAFETY: NVRTC FFI lifecycle; program is destroyed before returning or retrying.
        unsafe {
            let prog = cudarc::nvrtc::result::create_program(csrc.as_c_str(), None)
                .map_err(|e| Error::Msg(format!("NVRTC create_program: {e:?}")))?;
            let compile_res = cudarc::nvrtc::result::compile_program(prog, &opts);
            if let Err(err) = compile_res {
                let log = cudarc::nvrtc::result::get_program_log(prog)
                    .ok()
                    .and_then(|raw| {
                        CStr::from_ptr(raw.as_ptr())
                            .to_str()
                            .ok()
                            .map(str::to_owned)
                    })
                    .unwrap_or_default();
                let _ = cudarc::nvrtc::result::destroy_program(prog);
                let is_invalid_arch = matches!(
                    err.0,
                    cudarc::nvrtc::sys::nvrtcResult::NVRTC_ERROR_INVALID_OPTION
                ) || log.contains("gpu-architecture");
                last_err = Some(Error::Msg(format!(
                    "NVRTC compile failed ({err:?}, arch={arch}):\n{log}"
                )));
                if is_invalid_arch && attempt + 1 < candidates.len() {
                    continue;
                }
                return Err(last_err.unwrap());
            }
            if let Some(cubin) = get_nvrtc_cubin(prog) {
                let _ = cudarc::nvrtc::result::destroy_program(prog);
                return Ok(CompiledKernel::Cubin(cubin));
            }
            let ptx_raw = cudarc::nvrtc::result::get_ptx(prog);
            let _ = cudarc::nvrtc::result::destroy_program(prog);
            let ptx_bytes = ptx_raw.map_err(|e| Error::Msg(format!("NVRTC get_ptx: {e:?}")))?;
            let ptx = CStr::from_ptr(ptx_bytes.as_ptr())
                .to_str()
                .map_err(|e| Error::Msg(format!("NVRTC PTX utf8: {e}")))?
                .to_owned();
            return Ok(CompiledKernel::Ptx(ptx));
        }
    }
    Err(last_err.unwrap_or_else(|| Error::Msg("NVRTC compile failed: no arch candidates".into())))
}

type ShmemCache = HashMap<(DeviceId, String), u32>;
type MetaCache = HashMap<(DeviceId, [u32; 3]), Arc<CudaSlice<u32>>>;
type U32VecCache = HashMap<(DeviceId, Vec<u32>), Arc<CudaSlice<u32>>>;
type F32VecCache = HashMap<(DeviceId, Vec<u32>), Arc<CudaSlice<f32>>>;
/// Stream-scoped grow-only scratch buffer cache: keyed by `(DeviceId, raw CUstream ptr)` so
/// concurrent CUDA streams never share a partial-softmax scratch allocation.
type PartialF32Cache = HashMap<(DeviceId, usize), CudaSlice<f32>>;

static DSL_SHMEM_CACHE: OnceLock<Mutex<ShmemCache>> = OnceLock::new();
static DSL_META_CACHE: OnceLock<Mutex<MetaCache>> = OnceLock::new();
static DSL_U32_VEC_CACHE: OnceLock<Mutex<U32VecCache>> = OnceLock::new();
static DSL_F32_VEC_CACHE: OnceLock<Mutex<F32VecCache>> = OnceLock::new();
static DSL_SPLIT_KV_PARTIAL_CACHE: OnceLock<Mutex<PartialF32Cache>> = OnceLock::new();

impl CudaDevice {
    /// Compile (once per device + artifact) and return `(CudaFunc, shared_mem_bytes)` for a
    /// registered CUDA DSL artifact.
    pub fn dsl_func(&self, name: &str) -> Result<(CudaFunc, u32)> {
        let art = kernel_cu(name)?;
        let mod_key = format!("dsl::{name}");
        let shmem_map = DSL_SHMEM_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(&shmem) = shmem_map.lock().unwrap().get(&(self.id(), mod_key.clone())) {
            // Module is already loaded in `custom_modules`; empty ptx slice is unused on hit.
            let func = self.get_or_load_custom_func(art.entry, &mod_key, "")?;
            return Ok((func, shmem));
        }
        let cc = crate::quantized::fast_mmq::compute_cap(self);
        let module = compile_cu_to_ptx(art.cu, cc)?.into_module();
        let shmem = parse_dynamic_shared_mem_bytes(art.cu);
        let func = self.get_or_load_custom_module_func(art.entry, &mod_key, module)?;
        shmem_map
            .lock()
            .unwrap()
            .insert((self.id(), mod_key), shmem);
        crate::quantized::dsl::note_compile(name);
        Ok((func, shmem))
    }

    /// Cached 3-word `[u32; 3]` device metadata buffer for DSL dispatches (zero alloc per op).
    pub fn dsl_const_u32(&self, words: &[u32; 3]) -> Result<Arc<CudaSlice<u32>>> {
        let cache = DSL_META_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (self.id(), *words);
        if let Some(buf) = cache.lock().unwrap().get(&key) {
            return Ok(buf.clone());
        }
        let slice = Arc::new(self.clone_htod(words.as_slice())?);
        cache.lock().unwrap().insert(key, slice.clone());
        Ok(slice)
    }

    /// Cached arbitrary-length `u32` metadata buffer for DSL dispatches (bounded to small keys).
    pub fn dsl_const_u32_slice(&self, words: &[u32]) -> Result<Arc<CudaSlice<u32>>> {
        let cache = DSL_U32_VEC_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (self.id(), words.to_vec());
        if let Some(buf) = cache.lock().unwrap().get(&key) {
            return Ok(buf.clone());
        }
        let slice = Arc::new(self.clone_htod(words)?);
        let mut guard = cache.lock().unwrap();
        // Retain all cached metadata slices so captured CUDA graphs never lose bound device pointers.
        guard.insert(key, slice.clone());
        Ok(slice)
    }

    /// Cached small `f32` metadata buffer (e.g. `[scale, softcap]`) for DSL dispatches.
    pub fn dsl_const_f32_slice(&self, vals: &[f32]) -> Result<Arc<CudaSlice<f32>>> {
        let cache = DSL_F32_VEC_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let bits: Vec<u32> = vals.iter().map(|v| v.to_bits()).collect();
        let key = (self.id(), bits);
        if let Some(buf) = cache.lock().unwrap().get(&key) {
            return Ok(buf.clone());
        }
        let slice = Arc::new(self.clone_htod(vals)?);
        let mut guard = cache.lock().unwrap();
        guard.insert(key, slice.clone());
        Ok(slice)
    }

    /// Dispatch a registered CUDA DSL kernel with `ptrs.len()` buffer pointers followed by
    /// `info_st { uint32 static_meta[NINFO]; }` (`NINFO = 2 * ptrs.len()`).
    ///
    /// # Safety
    /// Caller must ensure every pointer in `ptrs` is a valid device pointer for the stream's
    /// lifetime and hold any `SyncOnDrop` guards until launch completes.
    pub unsafe fn dispatch_dsl_raw<const NINFO: usize>(
        &self,
        name: &str,
        ptrs: &[u64],
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
    ) -> Result<()> {
        let (func, shared_mem_bytes) = self.dsl_func(name)?;
        let cfg = LaunchConfig {
            grid_dim,
            block_dim,
            shared_mem_bytes,
        };
        let info = CudaDslInfoN([0u32; NINFO]);
        let mut builder = func.builder();
        for p in ptrs {
            builder.arg(p);
        }
        builder.arg(&info);
        builder.launch(cfg).w()?;
        Ok(())
    }

    /// Dispatch a registered 4-buffer CUDA DSL kernel `(wq, x, out, meta, info_st)`.
    ///
    /// # Safety
    /// Caller must ensure `ptrs[0..4]` are valid device pointers for the stream's lifetime and
    /// respect any active `SyncOnDrop` guards until launch completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_dsl_4(
        &self,
        name: &str,
        ptrs: [u64; 4],
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
    ) -> Result<()> {
        self.dispatch_dsl_raw::<8>(name, &ptrs, grid_dim, block_dim)
    }

    fn alloc_dsl_float(&self, elems: usize, dtype: DType) -> Result<CudaStorage> {
        let slice = match dtype {
            DType::F32 => CudaStorageSlice::F32(unsafe { self.alloc::<f32>(elems)? }),
            DType::F16 => CudaStorageSlice::F16(unsafe { self.alloc::<half::f16>(elems)? }),
            DType::BF16 => CudaStorageSlice::BF16(unsafe { self.alloc::<half::bf16>(elems)? }),
            other => crate::bail!("cuda dsl alloc: unsupported dtype {other:?}"),
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    /// Production DSL single-token GDN conv1d step (F32/F16/BF16, k=4, updates `state` in place + SiLU).
    pub fn gdn_conv1d_step_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        weight: (&CudaStorage, usize),
        state: (&mut CudaStorage, usize),
        batch: usize,
        conv_dim: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "gdn_conv1d_step_k4_f32",
            DType::F16 => "gdn_conv1d_step_k4_f16",
            DType::BF16 => "gdn_conv1d_step_k4_bf16",
            other => crate::bail!("cuda gdn_conv1d_step_dsl: unsupported dtype {other:?}"),
        };
        let total = batch * conv_dim;
        if total == 0 {
            crate::bail!("cuda gdn_conv1d_step_dsl: empty shape ({batch}, {conv_dim})");
        }
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[batch as u32, conv_dim as u32])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (wp, _gw) = cuda_storage_ptr(weight.0, weight.1, dtype, &stream)?;
            let (sp, _gs) = cuda_storage_ptr_mut(state.0, state.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<10>(
                    artifact,
                    &[xp, wp, sp, op, dp],
                    ((total as u32).div_ceil(64), 1, 1),
                    (64, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            conv_dim,
            batch,
        );
        Ok(out)
    }

    /// Production DSL stateful GDN conv1d prefill/chunked step (F32/F16/BF16, k=4).
    /// Returns `(out, state_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_stateful_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        weight: (&CudaStorage, usize),
        state_in: (&CudaStorage, usize),
        batch: usize,
        conv_dim: usize,
        seq_len: usize,
        has_state: bool,
    ) -> Result<(CudaStorage, CudaStorage)> {
        let artifact = match dtype {
            DType::F32 => "gdn_conv1d_stateful_k4_f32",
            DType::F16 => "gdn_conv1d_stateful_k4_f16",
            DType::BF16 => "gdn_conv1d_stateful_k4_bf16",
            other => crate::bail!("cuda gdn_conv1d_stateful_dsl: unsupported dtype {other:?}"),
        };
        let total = batch * conv_dim * seq_len;
        if total == 0 {
            crate::bail!(
                "cuda gdn_conv1d_stateful_dsl: empty shape ({batch}, {conv_dim}, {seq_len})"
            );
        }
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let mut state_out = self.alloc_dsl_float(batch * conv_dim * 4, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            batch as u32,
            conv_dim as u32,
            seq_len as u32,
            u32::from(has_state),
        ])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (wp, _gw) = cuda_storage_ptr(weight.0, weight.1, dtype, &stream)?;
            let (sip, _gsi) = cuda_storage_ptr(state_in.0, state_in.1, dtype, &stream)?;
            let (sop, _gso) = cuda_storage_ptr_mut(&mut state_out, 0, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<12>(
                    artifact,
                    &[xp, wp, sip, sop, op, dp],
                    ((total as u32).div_ceil(64), 1, 1),
                    (64, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            conv_dim,
            seq_len,
        );
        Ok((out, state_out))
    }

    /// Production DSL typed GDN gating (F32/F16/BF16 I/O, F32 `a_log`/`dt_bias`).
    /// Returns `(beta_out, g_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gating_io_dsl(
        &self,
        dtype: DType,
        b_in: (&CudaStorage, usize),
        a_in: (&CudaStorage, usize),
        a_log: (&CudaStorage, usize),
        dt_bias: (&CudaStorage, usize),
        batch_tokens: usize,
        num_heads: usize,
    ) -> Result<(CudaStorage, CudaStorage)> {
        let artifact = match dtype {
            DType::F32 => "gdn_gating_io_f32",
            DType::F16 => "gdn_gating_io_f16",
            DType::BF16 => "gdn_gating_io_bf16",
            other => crate::bail!("cuda gdn_gating_io_dsl: unsupported dtype {other:?}"),
        };
        let total = batch_tokens * num_heads;
        if total == 0 {
            crate::bail!("cuda gdn_gating_io_dsl: empty shape ({batch_tokens}, {num_heads})");
        }
        let mut beta_out = self.alloc_dsl_float(total, dtype)?;
        let mut g_out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[total as u32, num_heads as u32])?;
        let stream = self.cuda_stream();
        {
            let (bp, _gb) = cuda_storage_ptr(b_in.0, b_in.1, dtype, &stream)?;
            let (ap, _ga) = cuda_storage_ptr(a_in.0, a_in.1, dtype, &stream)?;
            let (alp, _gal) = cuda_storage_ptr(a_log.0, a_log.1, DType::F32, &stream)?;
            let (dtp, _gdt) = cuda_storage_ptr(dt_bias.0, dt_bias.1, DType::F32, &stream)?;
            let (bop, _gbo) = cuda_storage_ptr_mut(&mut beta_out, 0, dtype, &stream)?;
            let (gop, _ggo) = cuda_storage_ptr_mut(&mut g_out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<14>(
                    artifact,
                    &[bp, ap, alp, dtp, bop, gop, dp],
                    ((total as u32).div_ceil(64), 1, 1),
                    (64, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            num_heads,
            batch_tokens,
        );
        Ok((beta_out, g_out))
    }

    /// Production DSL typed GDN recurrence scan (F32/F16/BF16 I/O, F32 in-place `state`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_lanes_io_dsl(
        &self,
        dtype: DType,
        q: (&CudaStorage, usize),
        k: (&CudaStorage, usize),
        v: (&CudaStorage, usize),
        g: (&CudaStorage, usize),
        beta: (&CudaStorage, usize),
        state: (&mut CudaStorage, usize),
        bh: usize,
        seq: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<CudaStorage> {
        let artifact = match (k_dim, v_dim, dtype) {
            (128, 128, DType::F32) => "gdn_scan_lanes_io_k128_v128_l4_f32",
            (128, 128, DType::F16) => "gdn_scan_lanes_io_k128_v128_l4_f16",
            (128, 128, DType::BF16) => "gdn_scan_lanes_io_k128_v128_l4_bf16",
            (64, 64, DType::F32) => "gdn_scan_lanes_io_k64_v64_l4_f32",
            (64, 64, DType::F16) => "gdn_scan_lanes_io_k64_v64_l4_f16",
            (64, 64, DType::BF16) => "gdn_scan_lanes_io_k64_v64_l4_bf16",
            _ => crate::bail!(
                "cuda gdn_scan_lanes_io_dsl: unsupported k={k_dim} v={v_dim} dtype={dtype:?}"
            ),
        };
        if bh == 0 || seq == 0 {
            crate::bail!("cuda gdn_scan_lanes_io_dsl: empty shape ({bh}, {seq})");
        }
        let mut out = self.alloc_dsl_float(bh * seq * v_dim, dtype)?;
        let dims = self.dsl_const_u32_slice(&[bh as u32, seq as u32])?;
        let total_threads = bh * v_dim * 4;
        let stream = self.cuda_stream();
        {
            let (qp, _gq) = cuda_storage_ptr(q.0, q.1, dtype, &stream)?;
            let (kp, _gk) = cuda_storage_ptr(k.0, k.1, dtype, &stream)?;
            let (vp, _gv) = cuda_storage_ptr(v.0, v.1, dtype, &stream)?;
            let (gp, _gg) = cuda_storage_ptr(g.0, g.1, dtype, &stream)?;
            let (bp, _gb) = cuda_storage_ptr(beta.0, beta.1, dtype, &stream)?;
            let (sp, _gs) = cuda_storage_ptr_mut(state.0, state.1, DType::F32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<16>(
                    artifact,
                    &[qp, kp, vp, gp, bp, sp, op, dp],
                    ((total_threads as u32).div_ceil(64), 1, 1),
                    (64, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, bh, seq);
        Ok(out)
    }

    /// Production DSL Paged & Contiguous FlashAttention (d=64/128/256, F32/F16/BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_paged_dsl(
        &self,
        dtype: DType,
        q: (&CudaStorage, usize),
        k_cache: (&CudaStorage, usize),
        v_cache: (&CudaStorage, usize),
        block_tables: (&CudaStorage, usize),
        context_lens: (&CudaStorage, usize),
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
    ) -> Result<CudaStorage> {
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
                crate::bail!("cuda flash_attn_paged_dsl: unsupported head_dim={d} dtype={dtype:?}")
            }
        };
        if batch == 0 || n_heads == 0 || n_kv == 0 || seq_q == 0 {
            crate::bail!("cuda flash_attn_paged_dsl: empty shape");
        }
        let total_qh = batch * n_heads * seq_q;
        let mut out = self.alloc_dsl_float(total_qh * d, dtype)?;
        let scale_cfg = self.dsl_const_f32_slice(&[scale, softcap])?;
        if seq_q <= 4 {
            let max_ctx_est = if kv_layout == 2 {
                max_blocks.max(1)
            } else {
                max_blocks.saturating_mul(block_size)
            };
            let num_splits = crate::flash_attn::choose_flash_split_kv_for(
                crate::quantized::dsl::QkBackend::Cuda,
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
            let rmeta = if num_splits > 1 {
                Some(self.dsl_const_u32_slice(&[total_qh as u32, num_splits as u32, 0u32, 0u32])?)
            } else {
                None
            };
            let split_blocks = (total_qh * num_splits) as u32;
            let stream = self.cuda_stream();
            // During CUDA graph capture, NEVER bind a pointer into the shared eager cache:
            // allocate a fresh stream-ordered buffer so CUDA graph instantiation
            // (`CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH`) owns, isolates, and auto-frees
            // the partial scratch independently per graph replay (zero aliasing, zero UAF).
            let capturing = self.cuda_graph_capture_active();
            let mut graph_partial: Option<CudaSlice<f32>> = if capturing {
                Some(unsafe { self.alloc::<f32>(partial_len)? })
            } else {
                None
            };
            let stream_key = (self.id(), stream.cu_stream() as usize);
            let mut partial_guard = if capturing {
                None
            } else {
                let cache = DSL_SPLIT_KV_PARTIAL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
                let mut g = cache.lock().unwrap();
                let need_grow = g.get(&stream_key).is_none_or(|b| b.len() < partial_len);
                if need_grow {
                    let cap = partial_len.next_power_of_two().max(4096);
                    let fresh = unsafe { self.alloc::<f32>(cap)? };
                    // Replacing the previous `CudaSlice` drops it via stream-ordered
                    // `cuMemFreeAsync` on this exact stream, strictly after all prior pass-2
                    // kernels on this stream finish.
                    g.insert(stream_key, fresh);
                }
                Some(g)
            };
            let partial_slice: &mut CudaSlice<f32> = if let Some(ref mut buf) = graph_partial {
                buf
            } else {
                partial_guard
                    .as_mut()
                    .unwrap()
                    .get_mut(&stream_key)
                    .unwrap()
            };
            {
                let (qp, _gq) = cuda_storage_ptr(q.0, q.1, dtype, &stream)?;
                let (kp, _gk) = cuda_storage_ptr(k_cache.0, k_cache.1, dtype, &stream)?;
                let (vp, _gv) = cuda_storage_ptr(v_cache.0, v_cache.1, dtype, &stream)?;
                let (btp, _gbt) =
                    cuda_storage_ptr(block_tables.0, block_tables.1, DType::U32, &stream)?;
                let (clp, _gcl) =
                    cuda_storage_ptr(context_lens.0, context_lens.1, DType::U32, &stream)?;
                let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
                let (pp, _gp) = partial_slice.device_ptr_mut(&stream);
                let (scp, _gsc) = scale_cfg.device_ptr(&stream);
                let (mp, _gm) = meta.device_ptr(&stream);
                unsafe {
                    self.dispatch_dsl_raw::<18>(
                        split_artifact,
                        &[qp, kp, vp, btp, clp, op, pp, scp, mp],
                        (split_blocks, 1, 1),
                        (32, 1, 1),
                    )?;
                }
            }
            crate::quantized::dsl::note_dispatch(
                crate::quantized::dsl::QkImpl::Dsl,
                split_artifact,
                n_heads,
                d,
            );
            if let Some(rmeta) = rmeta {
                {
                    let (pp, _gp) = partial_slice.device_ptr(&stream);
                    let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
                    let (rmp, _grm) = rmeta.device_ptr(&stream);
                    unsafe {
                        self.dispatch_dsl_raw::<6>(
                            reduce_artifact,
                            &[pp, op, rmp],
                            (total_qh as u32, 1, 1),
                            (32, 1, 1),
                        )?;
                    }
                }
                crate::quantized::dsl::note_dispatch(
                    crate::quantized::dsl::QkImpl::Dsl,
                    reduce_artifact,
                    n_heads,
                    d,
                );
            }
            drop(partial_guard);
            drop(graph_partial);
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
        let stream = self.cuda_stream();
        {
            let (qp, _gq) = cuda_storage_ptr(q.0, q.1, dtype, &stream)?;
            let (kp, _gk) = cuda_storage_ptr(k_cache.0, k_cache.1, dtype, &stream)?;
            let (vp, _gv) = cuda_storage_ptr(v_cache.0, v_cache.1, dtype, &stream)?;
            let (btp, _gbt) =
                cuda_storage_ptr(block_tables.0, block_tables.1, DType::U32, &stream)?;
            let (clp, _gcl) =
                cuda_storage_ptr(context_lens.0, context_lens.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (scp, _gsc) = scale_cfg.device_ptr(&stream);
            let (mp, _gm) = meta.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<16>(
                    artifact,
                    &[qp, kp, vp, btp, clp, op, scp, mp],
                    (blocks, 1, 1),
                    (32, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            n_heads,
            d,
        );
        Ok(out)
    }

    /// Production DSL Fast Walsh-Hadamard Transform (`B=64..2048`, F32/F16/BF16, fused optional signs).
    #[allow(clippy::too_many_arguments)]
    pub fn fwht_hadamard_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        signs: Option<(&CudaStorage, usize, usize)>,
        n_blocks: usize,
        block_size: usize,
        inverse: bool,
    ) -> Result<CudaStorage> {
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
                "cuda fwht_hadamard_dsl: unsupported block_size={block_size} dtype={dtype:?}"
            ),
        };
        if n_blocks == 0 {
            crate::bail!("cuda fwht_hadamard_dsl: empty input");
        }
        let mut out = self.alloc_dsl_float(n_blocks * block_size, dtype)?;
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
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (sp, _gs_storage, _gs_dummy) = match signs {
                Some((ss, so, _)) => {
                    let (p, g) = cuda_storage_ptr(ss, so, DType::F32, &stream)?;
                    (p, Some(g), None)
                }
                None => {
                    let (p, g) = dummy_signs.as_ref().unwrap().device_ptr(&stream);
                    (p, None, Some(g))
                }
            };
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[xp, sp, op, dp],
                    (n_blocks as u32, 1, 1),
                    (nt, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            n_blocks,
            block_size,
        );
        Ok(out)
    }

    fn alloc_dsl_u32(&self, elems: usize) -> Result<CudaStorage> {
        Ok(CudaStorage {
            slice: CudaStorageSlice::U32(unsafe { self.alloc::<u32>(elems)? }),
            device: self.clone(),
        })
    }

    /// Canonical DSL `mul_sigmoid`: `out[i] = a[i] * sigmoid(b[i])` (F32/F16/BF16).
    pub fn mul_sigmoid_dsl(
        &self,
        dtype: DType,
        a: (&CudaStorage, usize),
        b: (&CudaStorage, usize),
        total: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "mul_sigmoid_f32",
            DType::F16 => "mul_sigmoid_f16",
            DType::BF16 => "mul_sigmoid_bf16",
            other => crate::bail!("cuda mul_sigmoid_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[total as u32])?;
        let stream = self.cuda_stream();
        {
            let (ap, _ga) = cuda_storage_ptr(a.0, a.1, dtype, &stream)?;
            let (bp, _gb) = cuda_storage_ptr(b.0, b.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[ap, bp, op, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            total,
            1,
        );
        Ok(out)
    }

    /// Canonical DSL `hyper_mean`: `(1/n_streams) * sum_s sigmoid(g[t,s,h]) * xn[t,s,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_mean_dsl(
        &self,
        dtype: DType,
        xn: (&CudaStorage, usize),
        g: (&CudaStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_mean_f32",
            DType::F16 => "hyper_mean_f16",
            DType::BF16 => "hyper_mean_bf16",
            other => crate::bail!("cuda hyper_mean_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * hidden;
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let stream = self.cuda_stream();
        {
            let (xnp, _gx) = cuda_storage_ptr(xn.0, xn.1, dtype, &stream)?;
            let (gp, _gg) = cuda_storage_ptr(g.0, g.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[xnp, gp, op, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            hidden,
            num_tokens,
        );
        Ok(out)
    }

    /// Canonical DSL `hyper_combine`: `x[t,s,h] + 2 * sigmoid(inj[t,s] / n_streams) * y[t,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        y: (&CudaStorage, usize),
        inj: (&CudaStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_combine_f32",
            DType::F16 => "hyper_combine_f16",
            DType::BF16 => "hyper_combine_bf16",
            other => crate::bail!("cuda hyper_combine_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * n_streams * hidden;
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (yp, _gy) = cuda_storage_ptr(y.0, y.1, dtype, &stream)?;
            let (ip, _gi) = cuda_storage_ptr(inj.0, inj.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<10>(
                    artifact,
                    &[xp, yp, ip, op, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            hidden,
            num_tokens,
        );
        Ok(out)
    }

    /// Canonical DSL `hyper_combine_gated`: `x[t,s,h] + gate[t,s] * y[t,h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_gated_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        y: (&CudaStorage, usize),
        gate: (&CudaStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_combine_gated_f32",
            DType::F16 => "hyper_combine_gated_f16",
            DType::BF16 => "hyper_combine_gated_bf16",
            other => crate::bail!("cuda hyper_combine_gated_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * n_streams * hidden;
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (yp, _gy) = cuda_storage_ptr(y.0, y.1, dtype, &stream)?;
            let (gp, _gg) = cuda_storage_ptr(gate.0, gate.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<10>(
                    artifact,
                    &[xp, yp, gp, op, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            hidden,
            num_tokens,
        );
        Ok(out)
    }

    /// Canonical DSL `hyper_silu_div`: `silu(r * inv_n)`.
    pub fn hyper_silu_div_dsl(
        &self,
        dtype: DType,
        r: (&CudaStorage, usize),
        total: usize,
        inv_n: f32,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_silu_div_f32",
            DType::F16 => "hyper_silu_div_f16",
            DType::BF16 => "hyper_silu_div_bf16",
            other => crate::bail!("cuda hyper_silu_div_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[inv_n])?;
        let dims = self.dsl_const_u32_slice(&[total as u32])?;
        let stream = self.cuda_stream();
        {
            let (rp, _gr) = cuda_storage_ptr(r.0, r.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (cp, _gc) = cfg.device_ptr(&stream);
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[rp, op, cp, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            total,
            1,
        );
        Ok(out)
    }

    /// Canonical DSL `hyper_split_silu_inj`: fused split + `silu(r/n)` + `2*sigmoid(inj/n)`.
    pub fn hyper_split_silu_inj_dsl(
        &self,
        dtype: DType,
        di: (&CudaStorage, usize),
        num_tokens: usize,
        rank: usize,
        n_streams: usize,
    ) -> Result<(CudaStorage, CudaStorage)> {
        let artifact = match dtype {
            DType::F32 => "hyper_split_silu_inj_f32",
            DType::F16 => "hyper_split_silu_inj_f16",
            DType::BF16 => "hyper_split_silu_inj_bf16",
            other => crate::bail!("cuda hyper_split_silu_inj_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * (rank + n_streams);
        let mut r_act = self.alloc_dsl_float(num_tokens * rank, dtype)?;
        let mut inj_gate = self.alloc_dsl_float(num_tokens * n_streams, dtype)?;
        let dims = self.dsl_const_u32_slice(&[num_tokens as u32, rank as u32, n_streams as u32])?;
        let stream = self.cuda_stream();
        {
            let (dip, _gdi) = cuda_storage_ptr(di.0, di.1, dtype, &stream)?;
            let (rp, _gr) = cuda_storage_ptr_mut(&mut r_act, 0, dtype, &stream)?;
            let (gp, _gg) = cuda_storage_ptr_mut(&mut inj_gate, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[dip, rp, gp, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            rank + n_streams,
            num_tokens,
        );
        Ok((r_act, inj_gate))
    }

    /// Canonical DSL `hyper_rms_norm`: per-stream RMSNorm with per-stream F32 weight.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_rms_norm_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        weight: (&CudaStorage, usize),
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "hyper_rms_norm_f32",
            DType::F16 => "hyper_rms_norm_f16",
            DType::BF16 => "hyper_rms_norm_bf16",
            other => crate::bail!("cuda hyper_rms_norm_dsl: unsupported dtype {other:?}"),
        };
        let rows = num_tokens * n_streams;
        let mut out = self.alloc_dsl_float(rows * hidden, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[n_streams as u32, hidden as u32])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (wp, _gw) = cuda_storage_ptr(weight.0, weight.1, DType::F32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (cp, _gc) = cfg.device_ptr(&stream);
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<10>(
                    artifact,
                    &[xp, wp, op, cp, dp],
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            hidden,
            rows,
        );
        Ok(out)
    }

    /// Canonical DSL `moe_route_f32`: fused softmax + top-k + optional renorm in 1 warp.
    pub fn moe_route_dsl(
        &self,
        logits: (&CudaStorage, usize),
        num_tokens: usize,
        num_experts: usize,
        topk: usize,
        norm_topk: bool,
    ) -> Result<(CudaStorage, CudaStorage)> {
        let mut out_idx = self.alloc_dsl_u32(num_tokens * topk)?;
        let mut out_sc = self.alloc_dsl_float(num_tokens * topk, DType::F32)?;
        let dims =
            self.dsl_const_u32_slice(&[num_experts as u32, topk as u32, u32::from(norm_topk)])?;
        let stream = self.cuda_stream();
        {
            let (lp, _gl) = cuda_storage_ptr(logits.0, logits.1, DType::F32, &stream)?;
            let (ip, _gi) = cuda_storage_ptr_mut(&mut out_idx, 0, DType::U32, &stream)?;
            let (sp, _gs) = cuda_storage_ptr_mut(&mut out_sc, 0, DType::F32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    "moe_route_f32",
                    &[lp, ip, sp, dp],
                    (num_tokens as u32, 1, 1),
                    (32, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            "moe_route_f32",
            num_experts,
            num_tokens,
        );
        Ok((out_idx, out_sc))
    }

    /// Canonical DSL 2-pass O(t * topk) GPU CSR MoE expert binning (`n_experts <= 512`).
    pub fn moe_bin_ids_dsl(
        &self,
        ids: (&CudaStorage, usize),
        num_tokens: usize,
        topk: usize,
        num_experts: usize,
    ) -> Result<(CudaStorage, CudaStorage, CudaStorage, CudaStorage)> {
        let total = num_tokens * topk;
        let mut counts = self.alloc_dsl_u32(num_experts)?;
        let mut offsets = self.alloc_dsl_u32(num_experts + 1)?;
        let mut cursor = self.alloc_dsl_u32(num_experts)?;
        let mut rowids = self.alloc_dsl_u32((total * 2).max(2))?;
        let dims1 = self.dsl_const_u32_slice(&[total as u32, num_experts as u32])?;
        let dims2 = self.dsl_const_u32_slice(&[total as u32, topk as u32, num_experts as u32])?;
        let stream = self.cuda_stream();
        {
            let (ip, _gi) = cuda_storage_ptr(ids.0, ids.1, DType::U32, &stream)?;
            let (cp, _gc) = cuda_storage_ptr_mut(&mut counts, 0, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut offsets, 0, DType::U32, &stream)?;
            let (curp, _gcur) = cuda_storage_ptr_mut(&mut cursor, 0, DType::U32, &stream)?;
            let (rp, _gr) = cuda_storage_ptr_mut(&mut rowids, 0, DType::U32, &stream)?;
            let (d1p, _gd1) = dims1.device_ptr(&stream);
            let (d2p, _gd2) = dims2.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<10>(
                    "moe_bin_count_prefix_u32",
                    &[ip, cp, op, curp, d1p],
                    (1, 1, 1),
                    (256, 1, 1),
                )?;
                self.dispatch_dsl_raw::<8>(
                    "moe_bin_scatter_u32",
                    &[ip, curp, rp, d2p],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            "moe_bin_count_prefix_u32",
            num_experts,
            total,
        );
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            "moe_bin_scatter_u32",
            num_experts,
            total,
        );
        Ok((counts, offsets, cursor, rowids))
    }

    /// Canonical DSL `moe_swiglu_merged`: `silu(gate_up[r, i]) * gate_up[r, inter + i]`.
    pub fn moe_swiglu_merged_dsl(
        &self,
        dtype: DType,
        gate_up: (&CudaStorage, usize),
        rows: usize,
        inter: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_swiglu_merged_f32",
            DType::F16 => "moe_swiglu_merged_f16",
            DType::BF16 => "moe_swiglu_merged_bf16",
            other => crate::bail!("cuda moe_swiglu_merged_dsl: unsupported dtype {other:?}"),
        };
        let total = rows * inter;
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[rows as u32, inter as u32])?;
        let stream = self.cuda_stream();
        {
            let (gp, _gg) = cuda_storage_ptr(gate_up.0, gate_up.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<6>(
                    artifact,
                    &[gp, op, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            inter,
            rows,
        );
        Ok(out)
    }

    /// Canonical DSL `moe_weighted_combine`: weighted top-k sum + optional shared-expert residual.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_weighted_combine_dsl(
        &self,
        dtype: DType,
        experts: (&CudaStorage, usize),
        scores: (&CudaStorage, usize),
        shared: Option<(&CudaStorage, usize)>,
        num_tokens: usize,
        topk: usize,
        hidden: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_weighted_combine_f32",
            DType::F16 => "moe_weighted_combine_f16",
            DType::BF16 => "moe_weighted_combine_bf16",
            other => crate::bail!("cuda moe_weighted_combine_dsl: unsupported dtype {other:?}"),
        };
        let total = num_tokens * hidden;
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let has_shared = u32::from(shared.is_some());
        let dims =
            self.dsl_const_u32_slice(&[num_tokens as u32, topk as u32, hidden as u32, has_shared])?;
        let stream = self.cuda_stream();
        {
            let (ep, _ge) = cuda_storage_ptr(experts.0, experts.1, dtype, &stream)?;
            let (scp, _gsc) = cuda_storage_ptr(scores.0, scores.1, DType::F32, &stream)?;
            let (shp, _gsh) = match shared {
                Some((s, o)) => {
                    let (p, g) = cuda_storage_ptr(s, o, dtype, &stream)?;
                    (p, Some(g))
                }
                None => (ep, None),
            };
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<10>(
                    artifact,
                    &[ep, scp, shp, op, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            hidden,
            num_tokens,
        );
        Ok(out)
    }

    /// Canonical DSL `qk_norm_partial_rope`: fused per-head RMSNorm + partial NeoX RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_partial_rope_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        weight: (&CudaStorage, usize),
        cos_in: (&CudaStorage, usize),
        sin_in: (&CudaStorage, usize),
        batch: usize,
        n_heads: usize,
        seq_len: usize,
        head_dim: usize,
        half_rot: usize,
        eps: f32,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "qk_norm_partial_rope_f32",
            DType::F16 => "qk_norm_partial_rope_f16",
            DType::BF16 => "qk_norm_partial_rope_bf16",
            other => crate::bail!("cuda qk_norm_partial_rope_dsl: unsupported dtype {other:?}"),
        };
        let rows = batch * n_heads * seq_len;
        let mut out = self.alloc_dsl_float(rows * head_dim, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[
            n_heads as u32,
            seq_len as u32,
            head_dim as u32,
            half_rot as u32,
        ])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (wp, _gw) = cuda_storage_ptr(weight.0, weight.1, DType::F32, &stream)?;
            let (cosp, _gcos) = cuda_storage_ptr(cos_in.0, cos_in.1, DType::F32, &stream)?;
            let (sinp, _gsin) = cuda_storage_ptr(sin_in.0, sin_in.1, DType::F32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (cp, _gc) = cfg.device_ptr(&stream);
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<14>(
                    artifact,
                    &[xp, wp, cosp, sinp, op, cp, dp],
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            head_dim,
            rows,
        );
        Ok(out)
    }

    /// Canonical DSL `gdn_decode_mixer_128`: fused L2-norm + gating + 128x128 recurrence + Gated RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_mixer_128_dsl(
        &self,
        out_dtype: DType,
        mixed_qkv: (&CudaStorage, usize),
        a_in: (&CudaStorage, usize),
        b_in: (&CudaStorage, usize),
        z_in: (&CudaStorage, usize),
        neg_exp_a: (&CudaStorage, usize),
        dt_bias: (&CudaStorage, usize),
        norm_w: (&CudaStorage, usize),
        state: (&mut CudaStorage, usize),
        batch_size: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> Result<CudaStorage> {
        let artifact = match out_dtype {
            DType::F32 => "gdn_decode_mixer_128_f32",
            DType::F16 => "gdn_decode_mixer_128_f16",
            DType::BF16 => "gdn_decode_mixer_128_bf16",
            other => crate::bail!("cuda gdn_decode_mixer_128_dsl: unsupported dtype {other:?}"),
        };
        let total_v_heads = batch_size * num_v_heads;
        let mut out = self.alloc_dsl_float(total_v_heads * 128, out_dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[
            num_k_heads as u32,
            u32::from(use_sigmoid),
            num_v_heads as u32,
        ])?;
        let stream = self.cuda_stream();
        {
            let (qkvp, _gqkv) = cuda_storage_ptr(mixed_qkv.0, mixed_qkv.1, DType::F32, &stream)?;
            let (ap, _ga) = cuda_storage_ptr(a_in.0, a_in.1, DType::F32, &stream)?;
            let (bp, _gb) = cuda_storage_ptr(b_in.0, b_in.1, DType::F32, &stream)?;
            let (zp, _gz) = cuda_storage_ptr(z_in.0, z_in.1, DType::F32, &stream)?;
            let (neap, _gnea) = cuda_storage_ptr(neg_exp_a.0, neg_exp_a.1, DType::F32, &stream)?;
            let (dtp, _gdt) = cuda_storage_ptr(dt_bias.0, dt_bias.1, DType::F32, &stream)?;
            let (nwp, _gnw) = cuda_storage_ptr(norm_w.0, norm_w.1, DType::F32, &stream)?;
            let (stp, _gst) = cuda_storage_ptr_mut(state.0, state.1, DType::F32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, out_dtype, &stream)?;
            let (cp, _gc) = cfg.device_ptr(&stream);
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<22>(
                    artifact,
                    &[qkvp, ap, bp, zp, neap, dtp, nwp, stp, op, cp, dp],
                    (total_v_heads as u32, 1, 1),
                    (128, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            total_v_heads,
            128,
        );
        Ok(out)
    }

    /// Canonical DSL `dflash2_block_conv`: fused dynamic 2-tap block conv + optional residual.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_block_conv_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        dynamic_k: (&CudaStorage, usize),
        base_kernel: (&CudaStorage, usize),
        residual: Option<(&CudaStorage, usize)>,
        slots: usize,
        hidden: usize,
        kernel_size: usize,
        group_size: usize,
        half_idx: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "dflash2_block_conv_f32",
            DType::F16 => "dflash2_block_conv_f16",
            DType::BF16 => "dflash2_block_conv_bf16",
            other => crate::bail!("cuda dflash2_block_conv_dsl: unsupported dtype {other:?}"),
        };
        let total = slots * hidden;
        let mut out = self.alloc_dsl_float(total, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            slots as u32,
            hidden as u32,
            kernel_size as u32,
            group_size as u32,
            half_idx as u32,
            u32::from(residual.is_some()),
        ])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (dkp, _gdk) = cuda_storage_ptr(dynamic_k.0, dynamic_k.1, dtype, &stream)?;
            let (bkp, _gbk) = cuda_storage_ptr(base_kernel.0, base_kernel.1, dtype, &stream)?;
            let (rp, _gr) = match residual {
                Some((s, o)) => {
                    let (p, g) = cuda_storage_ptr(s, o, dtype, &stream)?;
                    (p, Some(g))
                }
                None => (xp, None),
            };
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<12>(
                    artifact,
                    &[xp, dkp, bkp, rp, op, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            hidden,
            slots,
        );
        Ok(out)
    }

    /// Canonical DSL `dflash2_topk`: single-dispatch deterministic streaming top-k (`k <= 128`).
    pub fn dflash2_topk_dsl(
        &self,
        dtype: DType,
        logits: (&CudaStorage, usize),
        nrows: usize,
        ncols: usize,
        k: usize,
    ) -> Result<(CudaStorage, CudaStorage)> {
        let artifact = match dtype {
            DType::F32 => "dflash2_topk_f32",
            DType::F16 => "dflash2_topk_f16",
            DType::BF16 => "dflash2_topk_bf16",
            other => crate::bail!("cuda dflash2_topk_dsl: unsupported dtype {other:?}"),
        };
        let mut vals = self.alloc_dsl_float(nrows * k, DType::F32)?;
        let mut idxs = self.alloc_dsl_u32(nrows * k)?;
        let dims = self.dsl_const_u32_slice(&[nrows as u32, ncols as u32, k as u32])?;
        let stream = self.cuda_stream();
        {
            let (lp, _gl) = cuda_storage_ptr(logits.0, logits.1, dtype, &stream)?;
            let (vp, _gv) = cuda_storage_ptr_mut(&mut vals, 0, DType::F32, &stream)?;
            let (ip, _gi) = cuda_storage_ptr_mut(&mut idxs, 0, DType::U32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[lp, vp, ip, dp],
                    (nrows as u32, 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            ncols,
            nrows,
        );
        Ok((vals, idxs))
    }

    /// Canonical DSL `dflash2_greedy_walk`: single-dispatch pairwise candidate path walk.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_greedy_walk_dsl(
        &self,
        dtype: DType,
        topk_vals: (&CudaStorage, usize),
        topk_ids: (&CudaStorage, usize),
        gate_hidden: (&CudaStorage, usize),
        pred_codebook: (&CudaStorage, usize),
        succ_codebook: (&CudaStorage, usize),
        anchor_token: u32,
        slots: usize,
        top_k: usize,
        rank: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "dflash2_greedy_walk_f32",
            DType::F16 => "dflash2_greedy_walk_f16",
            DType::BF16 => "dflash2_greedy_walk_bf16",
            other => crate::bail!("cuda dflash2_greedy_walk_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_u32(slots)?;
        let dims =
            self.dsl_const_u32_slice(&[anchor_token, slots as u32, top_k as u32, rank as u32])?;
        let stream = self.cuda_stream();
        {
            let (vp, _gv) = cuda_storage_ptr(topk_vals.0, topk_vals.1, DType::F32, &stream)?;
            let (ip, _gi) = cuda_storage_ptr(topk_ids.0, topk_ids.1, DType::U32, &stream)?;
            let (gp, _gg) = cuda_storage_ptr(gate_hidden.0, gate_hidden.1, dtype, &stream)?;
            let (pp, _gp) = cuda_storage_ptr(pred_codebook.0, pred_codebook.1, dtype, &stream)?;
            let (sp, _gs) = cuda_storage_ptr(succ_codebook.0, succ_codebook.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, DType::U32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<14>(
                    artifact,
                    &[vp, ip, gp, pp, sp, op, dp],
                    (1, 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            rank,
            slots,
        );
        Ok(out)
    }

    /// Canonical DSL `qsa_index_score`: fused QSA/LSA compressed-key scoring.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_index_score_dsl(
        &self,
        dtype: DType,
        q: (&CudaStorage, usize),
        kc: (&CudaStorage, usize),
        rows: usize,
        heads: usize,
        groups: usize,
        dim: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "qsa_index_score_f32",
            DType::F16 => "qsa_index_score_f16",
            DType::BF16 => "qsa_index_score_bf16",
            other => crate::bail!("cuda qsa_index_score_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(rows * groups, DType::F32)?;
        let dims =
            self.dsl_const_u32_slice(&[rows as u32, heads as u32, groups as u32, dim as u32])?;
        let stream = self.cuda_stream();
        {
            let (qp, _gq) = cuda_storage_ptr(q.0, q.1, dtype, &stream)?;
            let (kp, _gk) = cuda_storage_ptr(kc.0, kc.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, DType::F32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[qp, kp, op, dp],
                    (groups as u32, rows as u32, 1),
                    (64, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            groups,
            rows,
        );
        Ok(out)
    }

    /// Canonical DSL `qsa_topk_expand`: exact deterministic on-GPU top-k group selection +
    /// ascending token expansion + open-tail append for arbitrary `blocks` (including 512).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_topk_expand_dsl(
        &self,
        scores: (&CudaStorage, usize),
        row_meta: (&CudaStorage, usize),
        rows: usize,
        stride_groups: usize,
        blocks: usize,
        ratio: usize,
        out_width: usize,
    ) -> Result<CudaStorage> {
        let artifact = "qsa_topk_expand_f32";
        let mut out = self.alloc_dsl_u32(rows * out_width)?;
        let dims = self.dsl_const_u32_slice(&[
            rows as u32,
            stride_groups as u32,
            blocks as u32,
            ratio as u32,
            out_width as u32,
        ])?;
        let stream = self.cuda_stream();
        {
            let (sp, _gs) = cuda_storage_ptr(scores.0, scores.1, DType::F32, &stream)?;
            let (mp, _gm) = cuda_storage_ptr(row_meta.0, row_meta.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, DType::U32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<8>(
                    artifact,
                    &[sp, mp, op, dp],
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            stride_groups,
            rows,
        );
        Ok(out)
    }

    /// Canonical DSL `qsa_gather_paged_kv`: coalesced single-launch gather from paged KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_dsl(
        &self,
        dtype: DType,
        cache: (&CudaStorage, usize),
        block_table: (&CudaStorage, usize),
        tokens: (&CudaStorage, usize),
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "qsa_gather_paged_kv_f32",
            DType::F16 => "qsa_gather_paged_kv_f16",
            DType::BF16 => "qsa_gather_paged_kv_bf16",
            other => crate::bail!("cuda qsa_gather_paged_kv_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(heads * n_tokens * dim, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ])?;
        let stream = self.cuda_stream();
        {
            let (cp, _gc) = cuda_storage_ptr(cache.0, cache.1, dtype, &stream)?;
            let (btp, _gbt) = cuda_storage_ptr(block_table.0, block_table.1, DType::U32, &stream)?;
            let (tkp, _gtk) = cuda_storage_ptr(tokens.0, tokens.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<10>(
                    artifact,
                    &[cp, btp, tkp, op, dp],
                    (n_tokens as u32, heads as u32, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            n_tokens,
            heads,
        );
        Ok(out)
    }

    /// Canonical DSL `qsa_sparse_prefill`: zero-sync fused QSA sparse attention (Eager or Paged KV).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_prefill_dsl(
        &self,
        dtype: DType,
        q: (&CudaStorage, usize),
        k: (&CudaStorage, usize),
        v: (&CudaStorage, usize),
        top_groups: (&CudaStorage, usize),
        block_table: (&CudaStorage, usize),
        sparse_n: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_stride: usize,
        blocks: usize,
        ratio: usize,
        pos_start: usize,
        kv_layout: u32,
        block_size: usize,
        x_vec: usize,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "qsa_sparse_prefill_f32",
            DType::F16 => "qsa_sparse_prefill_f16",
            DType::BF16 => "qsa_sparse_prefill_bf16",
            other => crate::bail!("cuda qsa_sparse_prefill_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(heads * sparse_n * head_dim, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            sparse_n as u32,
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            kv_stride as u32,
            blocks as u32,
            ratio as u32,
            pos_start as u32,
            kv_layout,
            block_size as u32,
            x_vec as u32,
        ])?;
        let stream = self.cuda_stream();
        {
            let (qp, _gq) = cuda_storage_ptr(q.0, q.1, dtype, &stream)?;
            let (kp, _gk) = cuda_storage_ptr(k.0, k.1, dtype, &stream)?;
            let (vp, _gv) = cuda_storage_ptr(v.0, v.1, dtype, &stream)?;
            let (tgp, _gtg) = cuda_storage_ptr(top_groups.0, top_groups.1, DType::U32, &stream)?;
            let (btp, _gbt) = cuda_storage_ptr(block_table.0, block_table.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<14>(
                    artifact,
                    &[qp, kp, vp, tgp, btp, op, dp],
                    (heads as u32, sparse_n as u32, 1),
                    (64, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            sparse_n,
            heads,
        );
        Ok(out)
    }

    /// Canonical DSL `qsa_gather_paged_kv_fp8`: fused paged `F8E4M3` gather + dequant + scale.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_fp8_dsl(
        &self,
        out_dtype: DType,
        cache: (&CudaStorage, usize),
        scale: (&CudaStorage, usize),
        block_table: (&CudaStorage, usize),
        tokens: (&CudaStorage, usize),
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<CudaStorage> {
        let artifact = match out_dtype {
            DType::F32 => "qsa_gather_paged_kv_fp8_f32",
            DType::F16 => "qsa_gather_paged_kv_fp8_f16",
            DType::BF16 => "qsa_gather_paged_kv_fp8_bf16",
            other => crate::bail!("cuda qsa_gather_paged_kv_fp8_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(heads * n_tokens * dim, out_dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ])?;
        let stream = self.cuda_stream();
        {
            let (cp, _gc) = cuda_storage_ptr(cache.0, cache.1, DType::F8E4M3, &stream)?;
            let (scp, _gsc) = cuda_storage_ptr(scale.0, scale.1, DType::F32, &stream)?;
            let (btp, _gbt) = cuda_storage_ptr(block_table.0, block_table.1, DType::U32, &stream)?;
            let (tkp, _gtk) = cuda_storage_ptr(tokens.0, tokens.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, out_dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<12>(
                    artifact,
                    &[cp, scp, btp, tkp, op, dp],
                    (n_tokens as u32, heads as u32, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            n_tokens,
            heads,
        );
        Ok(out)
    }

    /// Canonical DSL `gdn_scan_trail_io`: GDN scan with per-step state-trail recording.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_trail_dsl(
        &self,
        dtype: DType,
        q: (&CudaStorage, usize),
        k: (&CudaStorage, usize),
        v: (&CudaStorage, usize),
        g: (&CudaStorage, usize),
        beta: (&CudaStorage, usize),
        state: (&mut CudaStorage, usize),
        bh_total: usize,
        seq_len: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<(CudaStorage, CudaStorage)> {
        let artifact = match (k_dim, v_dim, dtype) {
            (128, 128, DType::F32) => "gdn_scan_trail_io_k128_v128_f32",
            (128, 128, DType::F16) => "gdn_scan_trail_io_k128_v128_f16",
            (128, 128, DType::BF16) => "gdn_scan_trail_io_k128_v128_bf16",
            (64, 64, DType::F32) => "gdn_scan_trail_io_k64_v64_f32",
            (64, 64, DType::F16) => "gdn_scan_trail_io_k64_v64_f16",
            (64, 64, DType::BF16) => "gdn_scan_trail_io_k64_v64_bf16",
            _ => crate::bail!("cuda gdn_scan_trail_dsl: unsupported ({k_dim}, {v_dim}, {dtype:?})"),
        };
        let mut out = self.alloc_dsl_float(bh_total * seq_len * v_dim, dtype)?;
        let mut trail = self.alloc_dsl_float(seq_len * bh_total * k_dim * v_dim, DType::F32)?;
        let dims = self.dsl_const_u32_slice(&[bh_total as u32, seq_len as u32])?;
        let stream = self.cuda_stream();
        {
            let (qp, _gq) = cuda_storage_ptr(q.0, q.1, dtype, &stream)?;
            let (kp, _gk) = cuda_storage_ptr(k.0, k.1, dtype, &stream)?;
            let (vp, _gv) = cuda_storage_ptr(v.0, v.1, dtype, &stream)?;
            let (gp, _gg) = cuda_storage_ptr(g.0, g.1, DType::F32, &stream)?;
            let (bp, _gb) = cuda_storage_ptr(beta.0, beta.1, DType::F32, &stream)?;
            let (sp, _gs) = cuda_storage_ptr_mut(state.0, state.1, DType::F32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (tp, _gt) = cuda_storage_ptr_mut(&mut trail, 0, DType::F32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<18>(
                    artifact,
                    &[qp, kp, vp, gp, bp, sp, op, tp, dp],
                    ((v_dim / 64) as u32, bh_total as u32, 1),
                    (64, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            bh_total,
            seq_len,
        );
        Ok((out, trail))
    }

    /// Canonical DSL `ple_ngram_hash`: batched 64-bit rolling N-gram hash in pure `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_ngram_hash_dsl(
        &self,
        seq: (&CudaStorage, usize),
        mult_lo: (&CudaStorage, usize),
        mult_hi: (&CudaStorage, usize),
        sizes: (&CudaStorage, usize),
        offsets: (&CudaStorage, usize),
        batch: usize,
        seq_len: usize,
        order: usize,
        heads: usize,
        eos: u32,
    ) -> Result<CudaStorage> {
        let total_tokens = batch * seq_len;
        let total_heads = (order - 1) * heads;
        let mut out = self.alloc_dsl_u32(total_tokens * total_heads)?;
        let dims = self.dsl_const_u32_slice(&[
            batch as u32,
            seq_len as u32,
            order as u32,
            heads as u32,
            eos,
        ])?;
        let stream = self.cuda_stream();
        {
            let (sp, _gs) = cuda_storage_ptr(seq.0, seq.1, DType::U32, &stream)?;
            let (mlp, _gml) = cuda_storage_ptr(mult_lo.0, mult_lo.1, DType::U32, &stream)?;
            let (mhp, _gmh) = cuda_storage_ptr(mult_hi.0, mult_hi.1, DType::U32, &stream)?;
            let (szp, _gsz) = cuda_storage_ptr(sizes.0, sizes.1, DType::U32, &stream)?;
            let (offp, _goff) = cuda_storage_ptr(offsets.0, offsets.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, DType::U32, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<14>(
                    "ple_ngram_hash_u32",
                    &[sp, mlp, mhp, szp, offp, op, dp],
                    ((total_tokens as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            "ple_ngram_hash_u32",
            total_heads,
            total_tokens,
        );
        Ok(out)
    }

    /// Canonical DSL `ple_gate_norm`: fused per-stream RMSNorm + signed-sqrt gate + post-gate RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_norm_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        key: (&CudaStorage, usize),
        value: (&CudaStorage, usize),
        norm_query: (&CudaStorage, usize),
        norm_key: (&CudaStorage, usize),
        norm_conv: (&CudaStorage, usize),
        tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(CudaStorage, CudaStorage)> {
        let artifact = match dtype {
            DType::F32 => "ple_gate_norm_f32",
            DType::F16 => "ple_gate_norm_f16",
            DType::BF16 => "ple_gate_norm_bf16",
            other => crate::bail!("cuda ple_gate_norm_dsl: unsupported dtype {other:?}"),
        };
        let total = tokens * n_streams * hidden;
        let mut gv = self.alloc_dsl_float(total, dtype)?;
        let mut u = self.alloc_dsl_float(total, dtype)?;
        let cfg = self.dsl_const_f32_slice(&[eps])?;
        let dims = self.dsl_const_u32_slice(&[tokens as u32, n_streams as u32, hidden as u32])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (kp, _gk) = cuda_storage_ptr(key.0, key.1, dtype, &stream)?;
            let (vp, _gv) = cuda_storage_ptr(value.0, value.1, dtype, &stream)?;
            let (nqp, _gnq) = cuda_storage_ptr(norm_query.0, norm_query.1, DType::F32, &stream)?;
            let (nkp, _gnk) = cuda_storage_ptr(norm_key.0, norm_key.1, DType::F32, &stream)?;
            let (ncp, _gnc) = cuda_storage_ptr(norm_conv.0, norm_conv.1, DType::F32, &stream)?;
            let (gvp, _ggv) = cuda_storage_ptr_mut(&mut gv, 0, dtype, &stream)?;
            let (up, _gu) = cuda_storage_ptr_mut(&mut u, 0, dtype, &stream)?;
            let (cfgp, _gcfg) = cfg.device_ptr(&stream);
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<20>(
                    artifact,
                    &[xp, kp, vp, nqp, nkp, ncp, gvp, up, cfgp, dp],
                    ((tokens * n_streams) as u32, 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            hidden,
            tokens * n_streams,
        );
        Ok((gv, u))
    }

    /// Canonical DSL `ple_dilated_conv_silu_add`: fused dilated depthwise conv1d + SiLU + residual + trail.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_silu_add_dsl(
        &self,
        dtype: DType,
        u: (&CudaStorage, usize),
        gv: (&CudaStorage, usize),
        conv_w: (&CudaStorage, usize),
        state_in: (&CudaStorage, usize),
        batch: usize,
        seq_len: usize,
        channels: usize,
        kernel: usize,
        dilation: usize,
        has_state: bool,
        record_trail: bool,
    ) -> Result<(CudaStorage, CudaStorage, Option<CudaStorage>)> {
        let artifact = match dtype {
            DType::F32 => "ple_dilated_conv_silu_add_f32",
            DType::F16 => "ple_dilated_conv_silu_add_f16",
            DType::BF16 => "ple_dilated_conv_silu_add_bf16",
            other => {
                crate::bail!("cuda ple_dilated_conv_silu_add_dsl: unsupported dtype {other:?}")
            }
        };
        let total = batch * seq_len * channels;
        let rows = (kernel - 1) * dilation;
        let mut state_out = self.alloc_dsl_float(batch * channels * rows, dtype)?;
        let mut delta = self.alloc_dsl_float(total, DType::F32)?;
        let trail_elems = if record_trail {
            seq_len * batch * channels * rows
        } else {
            1
        };
        let mut trail = self.alloc_dsl_float(trail_elems, dtype)?;
        let dims = self.dsl_const_u32_slice(&[
            batch as u32,
            seq_len as u32,
            channels as u32,
            kernel as u32,
            dilation as u32,
            u32::from(has_state),
            u32::from(record_trail),
        ])?;
        let stream = self.cuda_stream();
        {
            let (up, _gu) = cuda_storage_ptr(u.0, u.1, dtype, &stream)?;
            let (gvp, _ggv) = cuda_storage_ptr(gv.0, gv.1, dtype, &stream)?;
            let (wp, _gw) = cuda_storage_ptr(conv_w.0, conv_w.1, dtype, &stream)?;
            let (sip, _gsi) = cuda_storage_ptr(state_in.0, state_in.1, dtype, &stream)?;
            let (sop, _gso) = cuda_storage_ptr_mut(&mut state_out, 0, dtype, &stream)?;
            let (dop, _gdo) = cuda_storage_ptr_mut(&mut delta, 0, DType::F32, &stream)?;
            let (top, _gto) = cuda_storage_ptr_mut(&mut trail, 0, dtype, &stream)?;
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<16>(
                    artifact,
                    &[up, gvp, wp, sip, sop, dop, top, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            channels,
            batch * seq_len,
        );
        Ok((delta, state_out, record_trail.then_some(trail)))
    }

    /// Canonical DSL `ple_fp8_gather_overlay`: FP8 E4M3 gather + EngramEdit/MoDE MVCC overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_fp8_gather_overlay_dsl(
        &self,
        out_dtype: DType,
        row_ids: (&CudaStorage, usize),
        base_fp8_u32: (&CudaStorage, usize),
        overlay_keys: (&CudaStorage, usize),
        overlay_revs: (&CudaStorage, usize),
        overlay_vals: (&CudaStorage, usize),
        num_lookups: usize,
        width: usize,
        scale: f32,
        overlay_mask: u32,
        pinned_rev: u32,
        has_overlay: bool,
    ) -> Result<CudaStorage> {
        let artifact = match out_dtype {
            DType::F32 => "ple_fp8_gather_overlay_f32",
            DType::F16 => "ple_fp8_gather_overlay_f16",
            DType::BF16 => "ple_fp8_gather_overlay_bf16",
            other => crate::bail!("cuda ple_fp8_gather_overlay_dsl: unsupported dtype {other:?}"),
        };
        let total = num_lookups * width;
        let mut out = self.alloc_dsl_float(total, out_dtype)?;
        let cfg = self.dsl_const_f32_slice(&[scale])?;
        let dims = self.dsl_const_u32_slice(&[
            num_lookups as u32,
            width as u32,
            overlay_mask,
            pinned_rev,
            u32::from(has_overlay),
        ])?;
        let stream = self.cuda_stream();
        {
            let (rp, _gr) = cuda_storage_ptr(row_ids.0, row_ids.1, DType::U32, &stream)?;
            let (bp, _gb) = cuda_storage_ptr(base_fp8_u32.0, base_fp8_u32.1, DType::U32, &stream)?;
            let (okp, _gok) =
                cuda_storage_ptr(overlay_keys.0, overlay_keys.1, DType::U32, &stream)?;
            let (orp, _gor) =
                cuda_storage_ptr(overlay_revs.0, overlay_revs.1, DType::U32, &stream)?;
            let (ovp, _gov) = cuda_storage_ptr(overlay_vals.0, overlay_vals.1, out_dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, out_dtype, &stream)?;
            let (cfgp, _gcfg) = cfg.device_ptr(&stream);
            let (dp, _gd) = dims.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<16>(
                    artifact,
                    &[rp, bp, okp, orp, ovp, op, cfgp, dp],
                    ((total as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            width,
            num_lookups,
        );
        Ok(out)
    }

    /// Canonical DSL `moe_afq_gate_up_silu`: persistent CSR-grouped fused AFQ gate+up+act.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_gate_up_silu_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        w_gate: (&CudaStorage, usize),
        s_gate: (&CudaStorage, usize),
        b_gate: (&CudaStorage, usize),
        w_up: (&CudaStorage, usize),
        s_up: (&CudaStorage, usize),
        b_up: (&CudaStorage, usize),
        offsets: (&CudaStorage, usize),
        rowids: (&CudaStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        act_mode: u32,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_afq_gate_up_silu_f32",
            DType::F16 => "moe_afq_gate_up_silu_f16",
            DType::BF16 => "moe_afq_gate_up_silu_bf16",
            other => crate::bail!("cuda moe_afq_gate_up_silu_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            act_mode,
        ])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (wgp, _gwg) = cuda_storage_ptr(w_gate.0, w_gate.1, DType::U32, &stream)?;
            let (sgp, _gsg) = cuda_storage_ptr(s_gate.0, s_gate.1, dtype, &stream)?;
            let (bgp, _gbg) = cuda_storage_ptr(b_gate.0, b_gate.1, dtype, &stream)?;
            let (wup, _gwu) = cuda_storage_ptr(w_up.0, w_up.1, DType::U32, &stream)?;
            let (sup, _gsu) = cuda_storage_ptr(s_up.0, s_up.1, dtype, &stream)?;
            let (bup, _gbu) = cuda_storage_ptr(b_up.0, b_up.1, dtype, &stream)?;
            let (offp, _goff) = cuda_storage_ptr(offsets.0, offsets.1, DType::U32, &stream)?;
            let (rowp, _grow) = cuda_storage_ptr(rowids.0, rowids.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (mp, _gm) = meta.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<22>(
                    artifact,
                    &[xp, wgp, sgp, bgp, wup, sup, bup, offp, rowp, op, mp],
                    ((n as u32).div_ceil(4), num_experts as u32, 1),
                    (128, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_afq_down_weighted`: fused AFQ down + weighted reduce + optional shared.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_down_weighted_dsl(
        &self,
        dtype: DType,
        act: (&CudaStorage, usize),
        w_down: (&CudaStorage, usize),
        s_down: (&CudaStorage, usize),
        b_down: (&CudaStorage, usize),
        ids: (&CudaStorage, usize),
        weights: (&CudaStorage, usize),
        shared: (&CudaStorage, usize),
        num_tokens: usize,
        n: usize,
        k: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        has_shared: bool,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_afq_down_weighted_f32",
            DType::F16 => "moe_afq_down_weighted_f16",
            DType::BF16 => "moe_afq_down_weighted_bf16",
            other => crate::bail!("cuda moe_afq_down_weighted_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(num_tokens * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_tokens as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(has_shared),
        ])?;
        let stream = self.cuda_stream();
        {
            let (ap, _ga) = cuda_storage_ptr(act.0, act.1, dtype, &stream)?;
            let (wdp, _gwd) = cuda_storage_ptr(w_down.0, w_down.1, DType::U32, &stream)?;
            let (sdp, _gsd) = cuda_storage_ptr(s_down.0, s_down.1, dtype, &stream)?;
            let (bdp, _gbd) = cuda_storage_ptr(b_down.0, b_down.1, dtype, &stream)?;
            let (idp, _gid) = cuda_storage_ptr(ids.0, ids.1, DType::U32, &stream)?;
            let (wp, _gw) = cuda_storage_ptr(weights.0, weights.1, DType::F32, &stream)?;
            let (shp, _gsh) = cuda_storage_ptr(shared.0, shared.1, dtype, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (mp, _gm) = meta.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<18>(
                    artifact,
                    &[ap, wdp, sdp, bdp, idp, wp, shp, op, mp],
                    ((n as u32).div_ceil(4), num_tokens as u32, 1),
                    (128, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_afq_grouped_proj`: persistent CSR-grouped AFQ projection.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_grouped_proj_dsl(
        &self,
        dtype: DType,
        x: (&CudaStorage, usize),
        w_q: (&CudaStorage, usize),
        scales: (&CudaStorage, usize),
        biases: (&CudaStorage, usize),
        offsets: (&CudaStorage, usize),
        rowids: (&CudaStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        x_has_slot: bool,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_afq_grouped_proj_f32",
            DType::F16 => "moe_afq_grouped_proj_f16",
            DType::BF16 => "moe_afq_grouped_proj_bf16",
            other => crate::bail!("cuda moe_afq_grouped_proj_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(x_has_slot),
        ])?;
        let stream = self.cuda_stream();
        {
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (wp, _gw) = cuda_storage_ptr(w_q.0, w_q.1, DType::U32, &stream)?;
            let (sp, _gs) = cuda_storage_ptr(scales.0, scales.1, dtype, &stream)?;
            let (bp, _gb) = cuda_storage_ptr(biases.0, biases.1, dtype, &stream)?;
            let (offp, _goff) = cuda_storage_ptr(offsets.0, offsets.1, DType::U32, &stream)?;
            let (rowp, _grow) = cuda_storage_ptr(rowids.0, rowids.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (mp, _gm) = meta.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<16>(
                    artifact,
                    &[xp, wp, sp, bp, offp, rowp, op, mp],
                    ((n as u32).div_ceil(4), num_experts as u32, 1),
                    (128, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_grouped_pq2_0`: persistent CSR-grouped ternary PQ2_0 MoE projection.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_pq2_0_dsl(
        &self,
        dtype: DType,
        wq: (&CudaStorage, usize),
        x: (&CudaStorage, usize),
        offsets: (&CudaStorage, usize),
        rowids: (&CudaStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_grouped_pq2_0_f32",
            DType::F16 => "moe_grouped_pq2_0_f16",
            DType::BF16 => "moe_grouped_pq2_0_bf16",
            other => crate::bail!("cuda moe_grouped_pq2_0_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let stream = self.cuda_stream();
        {
            let (wp, _gw) = cuda_storage_ptr(wq.0, wq.1, DType::U32, &stream)?;
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (offp, _goff) = cuda_storage_ptr(offsets.0, offsets.1, DType::U32, &stream)?;
            let (rowp, _grow) = cuda_storage_ptr(rowids.0, rowids.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (mp, _gm) = meta.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<12>(
                    artifact,
                    &[wp, xp, offp, rowp, op, mp],
                    ((n as u32).div_ceil(4), num_experts as u32, 1),
                    (128, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_grouped_q4k`: persistent CSR-grouped GGUF Q4_K MoE projection.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_q4k_dsl(
        &self,
        dtype: DType,
        wq: (&CudaStorage, usize),
        x: (&CudaStorage, usize),
        offsets: (&CudaStorage, usize),
        rowids: (&CudaStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_grouped_q4k_f32",
            DType::F16 => "moe_grouped_q4k_f16",
            DType::BF16 => "moe_grouped_q4k_bf16",
            other => crate::bail!("cuda moe_grouped_q4k_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let stream = self.cuda_stream();
        {
            let (wp, _gw) = cuda_storage_ptr(wq.0, wq.1, DType::U32, &stream)?;
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (offp, _goff) = cuda_storage_ptr(offsets.0, offsets.1, DType::U32, &stream)?;
            let (rowp, _grow) = cuda_storage_ptr(rowids.0, rowids.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (mp, _gm) = meta.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<12>(
                    artifact,
                    &[wp, xp, offp, rowp, op, mp],
                    ((n as u32).div_ceil(4), num_experts as u32, 1),
                    (128, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }

    /// Canonical DSL `moe_mxfp4_grouped_proj`: persistent CSR-grouped OCP MXFP4 MoE projection.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp4_grouped_proj_dsl(
        &self,
        dtype: DType,
        w_fp4: (&CudaStorage, usize),
        scales_e8m0: (&CudaStorage, usize),
        x: (&CudaStorage, usize),
        offsets: (&CudaStorage, usize),
        rowids: (&CudaStorage, usize),
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<CudaStorage> {
        let artifact = match dtype {
            DType::F32 => "moe_mxfp4_grouped_proj_f32",
            DType::F16 => "moe_mxfp4_grouped_proj_f16",
            DType::BF16 => "moe_mxfp4_grouped_proj_bf16",
            other => crate::bail!("cuda moe_mxfp4_grouped_proj_dsl: unsupported dtype {other:?}"),
        };
        let mut out = self.alloc_dsl_float(num_tokens * topk * n, dtype)?;
        let meta = self.dsl_const_u32_slice(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let stream = self.cuda_stream();
        {
            let (wfp, _gwf) = cuda_storage_ptr(w_fp4.0, w_fp4.1, DType::U32, &stream)?;
            let (scp, _gsc) = cuda_storage_ptr(scales_e8m0.0, scales_e8m0.1, DType::U32, &stream)?;
            let (xp, _gx) = cuda_storage_ptr(x.0, x.1, dtype, &stream)?;
            let (offp, _goff) = cuda_storage_ptr(offsets.0, offsets.1, DType::U32, &stream)?;
            let (rowp, _grow) = cuda_storage_ptr(rowids.0, rowids.1, DType::U32, &stream)?;
            let (op, _go) = cuda_storage_ptr_mut(&mut out, 0, dtype, &stream)?;
            let (mp, _gm) = meta.device_ptr(&stream);
            unsafe {
                self.dispatch_dsl_raw::<14>(
                    artifact,
                    &[wfp, scp, xp, offp, rowp, op, mp],
                    ((n as u32).div_ceil(4), num_experts as u32, 1),
                    (128, 1, 1),
                )?;
            }
        }
        crate::quantized::dsl::note_dispatch(crate::quantized::dsl::QkImpl::Dsl, artifact, n, k);
        Ok(out)
    }
}

fn cuda_storage_ptr<'a>(
    s: &'a CudaStorage,
    elem_offset: usize,
    dtype: DType,
    stream: &'a Arc<cudarc::driver::CudaStream>,
) -> Result<(u64, cudarc::driver::SyncOnDrop<'a>)> {
    let (base, guard) = match (&s.slice, dtype) {
        (CudaStorageSlice::F32(sl), DType::F32) => sl.device_ptr(stream),
        (CudaStorageSlice::F16(sl), DType::F16) => sl.device_ptr(stream),
        (CudaStorageSlice::BF16(sl), DType::BF16) => sl.device_ptr(stream),
        (CudaStorageSlice::U32(sl), DType::U32) => sl.device_ptr(stream),
        (CudaStorageSlice::F8E4M3(sl), DType::F8E4M3) => sl.device_ptr(stream),
        (CudaStorageSlice::U8(sl), DType::U8) => sl.device_ptr(stream),
        _ => crate::bail!("cuda_storage_ptr: expected dtype {dtype:?}"),
    };
    Ok((base + (elem_offset * dtype.size_in_bytes()) as u64, guard))
}

fn cuda_storage_ptr_mut<'a>(
    s: &'a mut CudaStorage,
    elem_offset: usize,
    dtype: DType,
    stream: &'a Arc<cudarc::driver::CudaStream>,
) -> Result<(u64, cudarc::driver::SyncOnDrop<'a>)> {
    let (base, guard) = match (&mut s.slice, dtype) {
        (CudaStorageSlice::F32(sl), DType::F32) => sl.device_ptr_mut(stream),
        (CudaStorageSlice::F16(sl), DType::F16) => sl.device_ptr_mut(stream),
        (CudaStorageSlice::BF16(sl), DType::BF16) => sl.device_ptr_mut(stream),
        (CudaStorageSlice::U32(sl), DType::U32) => sl.device_ptr_mut(stream),
        _ => crate::bail!("cuda_storage_ptr_mut: expected dtype {dtype:?}"),
    };
    Ok((base + (elem_offset * dtype.size_in_bytes()) as u64, guard))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendDevice;

    #[test]
    fn cuda_arch_flag_uses_concrete_sm_targets() {
        assert_eq!(cuda_arch_flag(1210), "--gpu-architecture=sm_121a");
        assert_eq!(cuda_arch_flag(1200), "--gpu-architecture=sm_120a");
        assert_eq!(cuda_arch_flag(1100), "--gpu-architecture=sm_110");
        assert_eq!(cuda_arch_flag(1030), "--gpu-architecture=sm_103a");
        assert_eq!(cuda_arch_flag(1000), "--gpu-architecture=sm_100a");
        assert_eq!(cuda_arch_flag(900), "--gpu-architecture=sm_90a");
        assert_eq!(cuda_arch_flag(890), "--gpu-architecture=sm_89");
        assert_eq!(cuda_arch_flag(860), "--gpu-architecture=sm_86");
        assert_eq!(cuda_arch_flag(800), "--gpu-architecture=sm_80");

        assert_eq!(
            cuda_arch_fallback_chain(1100),
            vec!["--gpu-architecture=sm_110", "--gpu-architecture=compute_80",]
        );
        assert_eq!(
            cuda_arch_fallback_chain(1210),
            vec![
                "--gpu-architecture=sm_121a",
                "--gpu-architecture=sm_121",
                "--gpu-architecture=compute_80",
            ]
        );
        assert_eq!(
            cuda_arch_fallback_chain(1200),
            vec![
                "--gpu-architecture=sm_120a",
                "--gpu-architecture=sm_120",
                "--gpu-architecture=compute_80",
            ]
        );
    }

    #[test]
    fn compiled_kernel_into_module_preserves_ptx_src() {
        let ptx = CompiledKernel::Ptx(".version 8.0".to_string()).into_module();
        assert_eq!(ptx.to_src(), ".version 8.0");
    }

    #[test]
    fn compile_cu_to_ptx_emits_cubin_and_loads_on_device() {
        let dev = match CudaDevice::new(0) {
            Ok(d) => d,
            Err(_) => return, // no CUDA GPU in this environment
        };
        let cc = crate::quantized::fast_mmq::compute_cap(&dev);
        let src = r#"extern "C" __global__ void noop_cubin_test(float* out) {
            if (threadIdx.x == 0) out[0] = 42.0f;
        }"#;
        let compiled = compile_cu_to_ptx(src, cc).expect("NVRTC compile failed");
        match &compiled {
            CompiledKernel::Cubin(bytes) => {
                assert!(
                    bytes.starts_with(b"\x7fELF"),
                    "expected ELF CUBIN binary from NVRTC for cc={cc}, got {} bytes",
                    bytes.len()
                );
            }
            CompiledKernel::Ptx(_) => {
                panic!("expected native CUBIN from NVRTC for concrete sm target cc={cc}, got PTX");
            }
        }
        // Must load directly into the driver (even when NVRTC toolkit > CUDA driver version).
        let _func = dev
            .get_or_load_custom_module_func(
                "noop_cubin_test",
                "dsl::noop_cubin_test",
                compiled.into_module(),
            )
            .expect("CUBIN module load failed");
        // Also verify a real committed DSL kernel compiles to CUBIN and loads cleanly.
        let (_dsl_func, _shmem) = dev
            .dsl_func("flash_attn_paged_split_kv_d128_bf16")
            .expect("Split-KV DSL kernel CUBIN compile/load failed");
    }
}
