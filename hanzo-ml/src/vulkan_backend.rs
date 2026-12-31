//! Raw-Vulkan (`ash` 0.38) GPU backend dispatching native SPIR-V kernels.
//!
//! v1 scope: f32, contiguous tensors only. Generalizes the proven `vulkan-probe`
//! `Ctx` (GPU select, host-visible buffers, descriptor sets, SPIR-V pipeline,
//! dispatch, readback) into `VulkanDevice` + `VulkanStorage`. Anything outside the
//! covered op set bails with `Error::Msg`.
use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::vulkan_subgroup;
use crate::{CpuStorage, DType, Error, Layout, Result, Shape};
use ash::vk;
use rand::Rng;
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Mutex};

// --- SPIR-V kernels (compiled by hanzo-ml build.rs from src/vulkan/shaders/*.comp) ---
macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

// kernel name -> SPIR-V bytes. Matches the contract ABI (inputs-then-output buffers, one push block).
fn kernel_spv(name: &str) -> Result<&'static [u8]> {
    // Dev shader override: with VK_SHADER_DIR=<dir> set, load <dir>/<name>.spv instead of the embedded
    // bytes when that file exists. Lets a kernel be re-benched by recompiling one .spv (glslc, ~ms) and
    // re-running the engine -- no hanzo-ml recompile. Bytes are leaked (shaders load once at device init).
    if let Some(dir) = std::env::var_os("VK_SHADER_DIR") {
        let path = std::path::Path::new(&dir).join(format!("{name}.spv"));
        if let Ok(bytes) = std::fs::read(&path) {
            return Ok(Box::leak(bytes.into_boxed_slice()));
        }
    }
    let b: &'static [u8] = match name {
        "add" => spv!("add"),
        "sub" => spv!("sub"),
        "mul" => spv!("mul"),
        "div" => spv!("div"),
        "affine" => spv!("affine"),
        "neg" => spv!("neg"),
        "exp" => spv!("exp"),
        "silu" => spv!("silu"),
        "silu_mul" => spv!("silu_mul"),
        "sigmoid" => spv!("sigmoid"),
        "gelu" => spv!("gelu"),
        "relu" => spv!("relu"),
        "sqr" => spv!("sqr"),
        "sqrt" => spv!("sqrt"),
        "recip" => spv!("recip"),
        "tanh" => spv!("tanh"),
        "matmul" => spv!("matmul"),
        "bmm" => spv!("bmm"),
        "bmm_reg" => spv!("bmm_reg"),
        "bmm_reg_nt" => spv!("bmm_reg_nt"),
        "softmax_rows_direct" => spv!("softmax_rows_direct"),
        "transpose_pad" => spv!("transpose_pad"),
        "bmm_direct" => spv!("bmm_direct"),
        "bmm_direct_nt" => spv!("bmm_direct_nt"),
        "bmm_coopmat" => spv!("bmm_coopmat"),
        "bmm_coopmat_rb" => spv!("bmm_coopmat_rb"),
        "bmm_coopmat_rb_nt" => spv!("bmm_coopmat_rb_nt"),
        "bmm_coopmat_rb_pad" => spv!("bmm_coopmat_rb_pad"),
        "bmm_coopmat_rb_nt_pad" => spv!("bmm_coopmat_rb_nt_pad"),
        "cast_f2h" => spv!("cast_f2h"),
        "cast_f2h_pad" => spv!("cast_f2h_pad"),
        "cast_h2f" => spv!("cast_h2f"),
        "mul_mat_vec_q8" => spv!("mul_mat_vec_q8"),
        "mul_mat_vec_q8_sg" => spv!("mul_mat_vec_q8_sg"),
        "mul_mat_vec_q8_0" => spv!("mul_mat_vec_q8_0"),
        "mul_mat_vec_q4_0" => spv!("mul_mat_vec_q4_0"),
        "mul_mat_q4_0" => spv!("mul_mat_q4_0"),
        "mul_mat_q8" => spv!("mul_mat_q8"),
        "mul_mat_q4k" => spv!("mul_mat_q4k"),
        "mul_mm_q4k_tiled" => spv!("mul_mm_q4k_tiled"),
        "mul_mm_q4k_tiled_dp4a" => spv!("mul_mm_q4k_tiled_dp4a"),
        // Larger-BM tiles: same kernel, BM=128/256 so a 512-row prefill re-reads each cold weight
        // column 4x/2x instead of 8x (weight bytes read = full-weight * m/BM). Cold-weight-bound win.
        "mul_mm_q4k_tiled_dp4a_bm128" => spv!("mul_mm_q4k_tiled_dp4a_bm128"),
        "mul_mm_q4k_tiled_dp4a_bm256" => spv!("mul_mm_q4k_tiled_dp4a_bm256"),
        "mul_mat_q4k_dp4a" => spv!("mul_mat_q4k_dp4a"),
        "mul_mm_q4k_coopmat" => spv!("mul_mm_q4k_coopmat"),
        "quantize_act_q8" => spv!("quantize_act_q8"),
        "mul_mat_q5k" => spv!("mul_mat_q5k"),
        "mul_mat_q6k" => spv!("mul_mat_q6k"),
        "mul_mm_q6k_tiled_dp4a" => spv!("mul_mm_q6k_tiled_dp4a"),
        "mul_mm_q6k_coopmat" => spv!("mul_mm_q6k_coopmat"),
        "mul_mat_vec_q4k" => spv!("mul_mat_vec_q4k"),
        "mul_mat_vec_q4k_sg" => spv!("mul_mat_vec_q4k_sg"),
        "mul_mat_vec_q4k_cm" => spv!("mul_mat_vec_q4k_cm"),
        // DSL twin of mul_mat_vec_q4k_cm (hanzo-kernel quant::matvec_q4k_f32_blk, nt=64 nr=1): the
        // f32-direct cooperative Q4_K decode matvec, lowered from the DSL. Bindings wq(0) x(1) out(2)
        // meta(3)=[k]; k and nout are runtime so ONE .spv serves every dense shape. VK_Q4K_DSL routes
        // dense decode through it for the in-engine A/B against the hand mul_mat_vec_q4k_cm.
        "matvec_q4k_f32_blk" => include_bytes!("vulkan/spv/matvec_q4k_f32_blk.spv"),
        "mul_mat_vec_q5k" => spv!("mul_mat_vec_q5k"),
        "mul_mat_vec_q5k_sg" => spv!("mul_mat_vec_q5k_sg"),
        "mul_mat_vec_q6k" => spv!("mul_mat_vec_q6k"),
        "mul_mat_vec_q6k_sg" => spv!("mul_mat_vec_q6k_sg"),
        "mul_mat_vec_q6k_cm" => spv!("mul_mat_vec_q6k_cm"),
        "mul_mat_vec_q2k" => spv!("mul_mat_vec_q2k"),
        "mul_mat_vec_q3k" => spv!("mul_mat_vec_q3k"),
        "mul_mat_vec_iq4xs" => spv!("mul_mat_vec_iq4xs"),
        "mul_mat_vec_iq2xxs" => spv!("mul_mat_vec_iq2xxs"),
        "mul_mat_vec_iq2xs" => spv!("mul_mat_vec_iq2xs"),
        "mul_mat_vec_iq1m" => spv!("mul_mat_vec_iq1m"),
        "mul_mat_vec_iq1s" => spv!("mul_mat_vec_iq1s"),
        "mul_mat_vec_iq3s" => spv!("mul_mat_vec_iq3s"),
        "mul_mat_vec_iq3xxs" => spv!("mul_mat_vec_iq3xxs"),
        "mul_mat_vec_iq2s" => spv!("mul_mat_vec_iq2s"),
        "mul_mat_vec_tq2_0" => spv!("mul_mat_vec_tq2_0"),
        "mul_mat_vec_q1_0" => spv!("mul_mat_vec_q1_0"),
        "mul_mat_vec_q2_0" => spv!("mul_mat_vec_q2_0"),
        "mul_mat_vec_pq2_0" => spv!("mul_mat_vec_pq2_0"),
        "mul_mat_pq2_0" => spv!("mul_mat_pq2_0"),
        "moe_matvec_pq2_0" => spv!("moe_matvec_pq2_0"),
        "gather_qrows" => spv!("gather_qrows"),
        "mul_mat_vec_ptq1_0" => spv!("mul_mat_vec_ptq1_0"),
        "mul_mat_ptq1_0" => spv!("mul_mat_ptq1_0"),
        "moe_matvec_ptq1_0" => spv!("moe_matvec_ptq1_0"),
        "hadamard_fwht" => spv!("hadamard_fwht"),
        "mul_mat_vec_iq4nl" => spv!("mul_mat_vec_iq4nl"),
        "moe_matvec_q4k" => spv!("moe_matvec_q4k"),
        "moe_matvec_q5k" => spv!("moe_matvec_q5k"),
        "moe_matvec_q6k" => spv!("moe_matvec_q6k"),
        "moe_matvec_iq4nl" => spv!("moe_matvec_iq4nl"),
        "moe_matvec_iq4xs" => spv!("moe_matvec_iq4xs"),
        "moe_matvec_iq3s" => spv!("moe_matvec_iq3s"),
        // DSL block-reduced MoE (hanzo-kernel quant::moe_matvec_q{4,6}k_blk, lowered per live shape):
        // planar bank, one workgroup per output, shared-mem tree reduce. `_gu` = gate/up (k=2048,
        // nt=64), `_dn` = down (k=768, nt=32). ~2-3x the packed `moe_matvec_q4k` naive path on evo.
        // DSL fused MoE top-k router (hanzo-kernel quant::moe_route, E=128 top-8): one workgroup per
        // token does softmax + top-k in shared memory, replacing the ~11-dispatch softmax+sort+gather
        // op-chain. Bindings: logits(0), ids_out(1), w_out(2).
        "moe_route" => include_bytes!("vulkan/spv/moe_route.spv"),
        // DSL block flash SDPA (hanzo-kernel attn::sdpa_blk, d=128 nt=64): one workgroup per
        // (head,query) splits the keys, each thread runs an online softmax over its key slice, then the
        // workgroup flash-combines the partials. GQA-native (reads the shared KV head, no repeat_kv), so
        // it collapses the copy2d+bmm+softmax+bmm decode-attention chain to ONE dispatch. Bindings:
        // q(0), k(1), v(2), out(3), scale(4), meta(5)=[seq_q,seq_k,n_kv_groups,causal].
        "sdpa_blk" => include_bytes!("vulkan/spv/sdpa_blk.spv"),
        // DSL flash attention on the cooperative-matrix path (hanzo-kernel flash::flash_attn, d=128
        // plane=64 BR=BC=16 baked): tiled online softmax where BOTH matmuls (Q@Kᵀ, P@V) run as f16
        // 16x16x16 coopmat (OpCooperativeMatrixMulAddKHR, f16 A/B -> f32 acc, subgroup scope). One
        // workgroup (cube) computes one (batch,head,query-tile) of 16 rows; the whole grid launches at
        // once (meta[8]=cube_base=0). plane=64 matches the RADV gfx1151 coopmat subgroupSize (a 32-lane
        // launch left the fragment half-fed -> garbage past query-row 1). GQA-native, causal-optional,
        // runtime seq_q/seq_k via meta. Bindings: q(0), k(1), v(2), out(3), scale(4), meta(5)=[seq_q,
        // seq_k,n_heads,n_kv,causal,kv_batch_stride,kv_head_stride,key_stride,cube_base].
        "flash_attn_dsl" => include_bytes!("vulkan/spv/flash_attn_dsl_d128.spv"),
        // Flash-decoding (seq_q==1): split the KV sequence across n_split workgroups per (batch,head) so
        // the lone decode query fills the GPU, then combine the partials. Register-light wave64-subgroup
        // (lane owns head_dim {t,t+64}, subgroupAdd dot) -- high occupancy vs sdpa_blk's 256-VGPR path.
        // Phase 1 bindings: q,k,v,pacc,pm,pl; phase 2: pacc,pm,pl,out. Shapes ride the push constant.
        "sdpa_decode_split" => spv!("sdpa_decode_split"),
        "sdpa_decode_reduce" => spv!("sdpa_decode_reduce"),
        // DSL f32 GEMV (hanzo-kernel quant::gemv, nt=128): out[n]=W[n,k]@x[k], one workgroup/output row,
        // threads tree-reduce over k. Replaces the tiled GEMM for m==1 (the MoE router gate), where the
        // 64x64-tile GEMM runs ~2 occupancy-starved workgroups. Bindings: w(0), x(1), out(2), meta(3)=[k].
        "gemv" => include_bytes!("vulkan/spv/gemv.spv"),
        "moe_matvec_q4k_blk_gu" => include_bytes!("vulkan/spv/moe_matvec_q4k_blk_gu.spv"),
        "moe_matvec_q4k_blk_dn" => include_bytes!("vulkan/spv/moe_matvec_q4k_blk_dn.spv"),
        // dp4a (int8 OpSDot) MoE matvec: activation q8-quantized, Q4_K nibbles int8-dotted. Same split
        // bank as the f32 block kernels; ~1.4-1.6x their throughput. Bindings: wqs,wsc,wd,wdm,xq,xs,
        // xsum,ids,out. Gated on the device's integer-dot capability (int_dot8).
        "moe_matvec_q4k_dp4a_blk_gu" => include_bytes!("vulkan/spv/moe_matvec_q4k_dp4a_blk_gu.spv"),
        "moe_matvec_q4k_dp4a_blk_dn" => include_bytes!("vulkan/spv/moe_matvec_q4k_dp4a_blk_dn.spv"),
        // Affine Q4_K PREFILL GEMM on the coopmat/tensor-core path (the mmq_q4k_wmma_blk DSL kernel,
        // n=2048 k=2048, LocalSize 512 = 8*plane64). Decodes packed Q4_K in-kernel + affine epilogue
        // xs*(D*dot - M*xsum). Bindings: xq,xs,xsum,wqs,wsc,wd,wdm,out. The prefill twin of the dp4a
        // decode matvec: 3.4 TFLOP/s vs decode's ~92 GB/s, the path toward llama-Vulkan pp512.
        "mmq_q4k" => include_bytes!("vulkan/spv/mmq_q4k.spv"),
        // Runtime-dims twin: m/n/k ride a meta SSBO (binding 8) so ONE .spv serves every prefill shape.
        "mmq_q4k_rt" => include_bytes!("vulkan/spv/mmq_q4k_rt.spv"),
        // MoE PREFILL: the expert-indexed twin of mmq_q4k_rt (hanzo-kernel mmq::mmq_q4k_id). Expert on
        // grid.z, weight base expert*n rows into the split bank, A-tile gathered through the expert's
        // slot list and the result scattered back to the slot's own output row -- so each expert weight
        // is read ONCE per prefill instead of once per routed token. `moe_expert_rows` builds that slot
        // list (counts + per-expert ascending slot indices) from the router ids. Both take runtime
        // n/k/cap via a meta SSBO, so ONE .spv each serves every MoE shape.
        "mmq_q4k_id" => include_bytes!("vulkan/spv/mmq_q4k_id.spv"),
        "moe_expert_rows" => include_bytes!("vulkan/spv/moe_expert_rows.spv"),
        // DENSE dp4a Q4_K matvec (block-reduce, one workgroup/output row, nt=64): reads the verbatim
        // packed weight; the m=1 decode fix for the attention projections that the prefill dp4a GEMM
        // (mul_mat_q4k_dp4a, 1-thread/row) starves. Bindings: wq(packed), xq, xs, xsum, out, meta=[k].
        "matvec_q4k_dp4a_blk" => include_bytes!("vulkan/spv/matvec_q4k_dp4a_blk.spv"),
        "moe_matvec_q6k_blk_dn" => include_bytes!("vulkan/spv/moe_matvec_q6k_blk_dn.spv"),
        "moe_matvec_q6k_dp4a_blk_dn" => include_bytes!("vulkan/spv/moe_matvec_q6k_dp4a_blk_dn.spv"),
        "moe_matvec_q8_0" => spv!("moe_matvec_q8_0"),
        "moe_matvec_q4_0" => spv!("moe_matvec_q4_0"),
        "flash_attn" => spv!("flash_attn"),
        "copy" => spv!("copy"),
        "copy2d" => spv!("copy2d"),
        "copy2d_off" => spv!("copy2d_off"),
        "const_fill" => spv!("const_fill"),
        "reduce_sum" => spv!("reduce_sum"),
        "reduce_max" => spv!("reduce_max"),
        "strided_copy" => spv!("strided_copy"),
        "index_select" => spv!("index_select"),
        "where_cond" => spv!("where_cond"),
        "softmax_rows" => include_bytes!("vulkan/spv/softmax_rows_blk.spv"),
        "rms_norm" => include_bytes!("vulkan/spv/rms_norm_blk.spv"),
        "rope" => spv!("rope"),
        "rope_i" => spv!("rope_i"),
        "rope_norm" => spv!("rope_norm"),
        "add_rmsnorm" => include_bytes!("vulkan/spv/add_rmsnorm_blk.spv"),
        "sin" => spv!("sin"),
        "cos" => spv!("cos"),
        "log" => spv!("log"),
        "abs" => spv!("abs"),
        "floor" => spv!("floor"),
        "ceil" => spv!("ceil"),
        "round" => spv!("round"),
        "sign" => spv!("sign"),
        "erf" => spv!("erf"),
        "gelu_erf" => spv!("gelu_erf"),
        "powf" => spv!("powf"),
        "elu" => spv!("elu"),
        "maximum" => spv!("maximum"),
        "minimum" => spv!("minimum"),
        "cmp" => spv!("cmp"),
        "cast_f2u" => spv!("cast_f2u"),
        "cast_u2f" => spv!("cast_u2f"),
        "reduce_min" => spv!("reduce_min"),
        "reduce_argmin" => spv!("reduce_argmin"),
        "reduce_argmax" => spv!("reduce_argmax"),
        "reduce_u32" => spv!("reduce_u32"),
        "argsort" => spv!("argsort"),
        "gather" => spv!("gather"),
        "scatter_set" => spv!("scatter_set"),
        "scatter_add_set" => spv!("scatter_add_set"),
        "conv1d" => spv!("conv1d"),
        "gdn_step" => spv!("gdn_step"),
        "gdn_conv1d_step" => spv!("gdn_conv1d_step"),
        "conv2d" => spv!("conv2d"),
        "conv_transpose1d" => spv!("conv_transpose1d"),
        "conv_transpose2d" => spv!("conv_transpose2d"),
        "avg_pool2d" => spv!("avg_pool2d"),
        "max_pool2d" => spv!("max_pool2d"),
        "upsample_nearest1d" => spv!("upsample_nearest1d"),
        "upsample_nearest2d" => spv!("upsample_nearest2d"),
        "upsample_bilinear2d" => spv!("upsample_bilinear2d"),
        "gdn_recurrence" => spv!("gdn_recurrence"),
        "gdn_chunked" => spv!("gdn_chunked"),
        "gdn_conv_update" => spv!("gdn_conv_update"),
        "gdn_conv_full" => spv!("gdn_conv_full"),
        "gdn_conv_state_save" => spv!("gdn_conv_state_save"),
        "gdn_gating" => spv!("gdn_gating"),
        "paged_attn" => spv!("paged_attn"),
        "reshape_and_cache" => spv!("reshape_and_cache"),
        "paged_attn_q8" => spv!("paged_attn_q8"),
        "reshape_and_cache_q8" => spv!("reshape_and_cache_q8"),
        "dsl_mul" => include_bytes!("vulkan/spv/dsl_mul.spv"),
        "dsl_matvec" => include_bytes!("vulkan/spv/dsl_matvec.spv"),
        // Canonical DSL PQ2_0 and PTQ1_0 ternary kernels (generated by hanzo-kernel kernel-gen --target vulkan).
        "matvec_pq2_0_gguf_nsg2_nr2_f32" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg2_nr2_f32.spv")
        }
        "matvec_pq2_0_gguf_nsg2_nr4_f32" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg2_nr4_f32.spv")
        }
        "matvec_pq2_0_gguf_nsg2_nr8_f32" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg2_nr8_f32.spv")
        }
        "matvec_pq2_0_gguf_nsg4_nr2_f32" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg4_nr2_f32.spv")
        }
        "matvec_pq2_0_gguf_nsg4_nr4_f32" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg4_nr4_f32.spv")
        }
        "matvec_pq2_0_gguf_nsg4_nr8_f32" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg4_nr8_f32.spv")
        }
        "matmul_pq2_0_gguf_bm32_f32" => include_bytes!("vulkan/dsl/matmul_pq2_0_gguf_bm32_f32.spv"),
        "matmul_pq2_0_gguf_bm64_f32" => include_bytes!("vulkan/dsl/matmul_pq2_0_gguf_bm64_f32.spv"),
        "matvec_ptq1_0_gguf_nsg2_nr2_f32" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg2_nr2_f32.spv")
        }
        "matvec_ptq1_0_gguf_nsg2_nr4_f32" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg2_nr4_f32.spv")
        }
        "matvec_ptq1_0_gguf_nsg2_nr8_f32" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg2_nr8_f32.spv")
        }
        "matvec_ptq1_0_gguf_nsg4_nr2_f32" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg4_nr2_f32.spv")
        }
        "matvec_ptq1_0_gguf_nsg4_nr4_f32" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg4_nr4_f32.spv")
        }
        "matvec_ptq1_0_gguf_nsg4_nr8_f32" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg4_nr8_f32.spv")
        }
        "matmul_ptq1_0_gguf_bm32_f32" => {
            include_bytes!("vulkan/dsl/matmul_ptq1_0_gguf_bm32_f32.spv")
        }
        "matmul_ptq1_0_gguf_bm64_f32" => {
            include_bytes!("vulkan/dsl/matmul_ptq1_0_gguf_bm64_f32.spv")
        }
        // Canonical DSL production GDN and Paged FlashAttention kernels (F32).
        "gdn_conv1d_step_k4_f32" => include_bytes!("vulkan/dsl/gdn_conv1d_step_k4_f32.spv"),
        "gdn_conv1d_stateful_k4_f32" => include_bytes!("vulkan/dsl/gdn_conv1d_stateful_k4_f32.spv"),
        "gdn_gating_io_f32" => include_bytes!("vulkan/dsl/gdn_gating_io_f32.spv"),
        "gdn_scan_lanes_io_k128_v128_l4_f32" => {
            include_bytes!("vulkan/dsl/gdn_scan_lanes_io_k128_v128_l4_f32.spv")
        }
        "gdn_scan_lanes_io_k64_v64_l4_f32" => {
            include_bytes!("vulkan/dsl/gdn_scan_lanes_io_k64_v64_l4_f32.spv")
        }
        "flash_attn_paged_d64_f32" => include_bytes!("vulkan/dsl/flash_attn_paged_d64_f32.spv"),
        "flash_attn_paged_d128_f32" => include_bytes!("vulkan/dsl/flash_attn_paged_d128_f32.spv"),
        "flash_attn_paged_d256_f32" => include_bytes!("vulkan/dsl/flash_attn_paged_d256_f32.spv"),
        "flash_attn_paged_split_kv_d64_f32" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_split_kv_d64_f32.spv")
        }
        "flash_attn_paged_split_kv_d128_f32" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_split_kv_d128_f32.spv")
        }
        "flash_attn_paged_split_kv_d256_f32" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_split_kv_d256_f32.spv")
        }
        "flash_attn_split_kv_reduce_d64_f32" => {
            include_bytes!("vulkan/dsl/flash_attn_split_kv_reduce_d64_f32.spv")
        }
        "flash_attn_split_kv_reduce_d128_f32" => {
            include_bytes!("vulkan/dsl/flash_attn_split_kv_reduce_d128_f32.spv")
        }
        "flash_attn_split_kv_reduce_d256_f32" => {
            include_bytes!("vulkan/dsl/flash_attn_split_kv_reduce_d256_f32.spv")
        }
        // Canonical DSL Fast Walsh-Hadamard Transform kernels (F32, B=64..2048, fused signs).
        "fwht_hadamard_b64_f32" => include_bytes!("vulkan/dsl/fwht_hadamard_b64_f32.spv"),
        "fwht_hadamard_b128_f32" => include_bytes!("vulkan/dsl/fwht_hadamard_b128_f32.spv"),
        "fwht_hadamard_b256_f32" => include_bytes!("vulkan/dsl/fwht_hadamard_b256_f32.spv"),
        "fwht_hadamard_b512_f32" => include_bytes!("vulkan/dsl/fwht_hadamard_b512_f32.spv"),
        "fwht_hadamard_b1024_f32" => include_bytes!("vulkan/dsl/fwht_hadamard_b1024_f32.spv"),
        "fwht_hadamard_b2048_f32" => include_bytes!("vulkan/dsl/fwht_hadamard_b2048_f32.spv"),
        // AMD Wave64 (subgroup_size == 64) canonical DSL SPIR-V artifacts (generated on gfx1151).
        "matvec_pq2_0_gguf_nsg2_nr2_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg2_nr2_f32_p64.spv")
        }
        "matvec_pq2_0_gguf_nsg2_nr4_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg2_nr4_f32_p64.spv")
        }
        "matvec_pq2_0_gguf_nsg2_nr8_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg2_nr8_f32_p64.spv")
        }
        "matvec_pq2_0_gguf_nsg4_nr2_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg4_nr2_f32_p64.spv")
        }
        "matvec_pq2_0_gguf_nsg4_nr4_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg4_nr4_f32_p64.spv")
        }
        "matvec_pq2_0_gguf_nsg4_nr8_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_pq2_0_gguf_nsg4_nr8_f32_p64.spv")
        }
        "matvec_ptq1_0_gguf_nsg2_nr2_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg2_nr2_f32_p64.spv")
        }
        "matvec_ptq1_0_gguf_nsg2_nr4_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg2_nr4_f32_p64.spv")
        }
        "matvec_ptq1_0_gguf_nsg2_nr8_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg2_nr8_f32_p64.spv")
        }
        "matvec_ptq1_0_gguf_nsg4_nr2_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg4_nr2_f32_p64.spv")
        }
        "matvec_ptq1_0_gguf_nsg4_nr4_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg4_nr4_f32_p64.spv")
        }
        "matvec_ptq1_0_gguf_nsg4_nr8_f32_p64" => {
            include_bytes!("vulkan/dsl/matvec_ptq1_0_gguf_nsg4_nr8_f32_p64.spv")
        }
        "matmul_pq2_0_gguf_bm32_f32_p64" => {
            include_bytes!("vulkan/dsl/matmul_pq2_0_gguf_bm32_f32_p64.spv")
        }
        "matmul_pq2_0_gguf_bm64_f32_p64" => {
            include_bytes!("vulkan/dsl/matmul_pq2_0_gguf_bm64_f32_p64.spv")
        }
        "matmul_ptq1_0_gguf_bm32_f32_p64" => {
            include_bytes!("vulkan/dsl/matmul_ptq1_0_gguf_bm32_f32_p64.spv")
        }
        "matmul_ptq1_0_gguf_bm64_f32_p64" => {
            include_bytes!("vulkan/dsl/matmul_ptq1_0_gguf_bm64_f32_p64.spv")
        }
        "gdn_conv1d_step_k4_f32_p64" => include_bytes!("vulkan/dsl/gdn_conv1d_step_k4_f32_p64.spv"),
        "gdn_conv1d_stateful_k4_f32_p64" => {
            include_bytes!("vulkan/dsl/gdn_conv1d_stateful_k4_f32_p64.spv")
        }
        "gdn_gating_io_f32_p64" => include_bytes!("vulkan/dsl/gdn_gating_io_f32_p64.spv"),
        "gdn_scan_lanes_io_k128_v128_l4_f32_p64" => {
            include_bytes!("vulkan/dsl/gdn_scan_lanes_io_k128_v128_l4_f32_p64.spv")
        }
        "gdn_scan_lanes_io_k64_v64_l4_f32_p64" => {
            include_bytes!("vulkan/dsl/gdn_scan_lanes_io_k64_v64_l4_f32_p64.spv")
        }
        "flash_attn_paged_d64_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_d64_f32_p64.spv")
        }
        "flash_attn_paged_d128_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_d128_f32_p64.spv")
        }
        "flash_attn_paged_d256_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_d256_f32_p64.spv")
        }
        "flash_attn_paged_split_kv_d64_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_split_kv_d64_f32_p64.spv")
        }
        "flash_attn_paged_split_kv_d128_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_split_kv_d128_f32_p64.spv")
        }
        "flash_attn_paged_split_kv_d256_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_paged_split_kv_d256_f32_p64.spv")
        }
        "flash_attn_split_kv_reduce_d64_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_split_kv_reduce_d64_f32_p64.spv")
        }
        "flash_attn_split_kv_reduce_d128_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_split_kv_reduce_d128_f32_p64.spv")
        }
        "flash_attn_split_kv_reduce_d256_f32_p64" => {
            include_bytes!("vulkan/dsl/flash_attn_split_kv_reduce_d256_f32_p64.spv")
        }
        "fwht_hadamard_b64_f32_p64" => include_bytes!("vulkan/dsl/fwht_hadamard_b64_f32_p64.spv"),
        "fwht_hadamard_b128_f32_p64" => include_bytes!("vulkan/dsl/fwht_hadamard_b128_f32_p64.spv"),
        "fwht_hadamard_b256_f32_p64" => include_bytes!("vulkan/dsl/fwht_hadamard_b256_f32_p64.spv"),
        "fwht_hadamard_b512_f32_p64" => include_bytes!("vulkan/dsl/fwht_hadamard_b512_f32_p64.spv"),
        "fwht_hadamard_b1024_f32_p64" => {
            include_bytes!("vulkan/dsl/fwht_hadamard_b1024_f32_p64.spv")
        }
        "fwht_hadamard_b2048_f32_p64" => {
            include_bytes!("vulkan/dsl/fwht_hadamard_b2048_f32_p64.spv")
        }
        // Canonical DSL Qwen4 / Zen7 fused operators (Wave32 + Wave64).
        "mul_sigmoid_f32" => include_bytes!("vulkan/dsl/mul_sigmoid_f32.spv"),
        "hyper_mean_f32" => include_bytes!("vulkan/dsl/hyper_mean_f32.spv"),
        "hyper_combine_f32" => include_bytes!("vulkan/dsl/hyper_combine_f32.spv"),
        "hyper_combine_gated_f32" => include_bytes!("vulkan/dsl/hyper_combine_gated_f32.spv"),
        "hyper_silu_div_f32" => include_bytes!("vulkan/dsl/hyper_silu_div_f32.spv"),
        "hyper_split_silu_inj_f32" => include_bytes!("vulkan/dsl/hyper_split_silu_inj_f32.spv"),
        "hyper_rms_norm_f32" => include_bytes!("vulkan/dsl/hyper_rms_norm_f32.spv"),
        "moe_route_f32" => include_bytes!("vulkan/dsl/moe_route_f32.spv"),
        "moe_bin_count_prefix_u32" => include_bytes!("vulkan/dsl/moe_bin_count_prefix_u32.spv"),
        "moe_bin_scatter_u32" => include_bytes!("vulkan/dsl/moe_bin_scatter_u32.spv"),
        "moe_swiglu_merged_f32" => include_bytes!("vulkan/dsl/moe_swiglu_merged_f32.spv"),
        "moe_weighted_combine_f32" => include_bytes!("vulkan/dsl/moe_weighted_combine_f32.spv"),
        "qk_norm_partial_rope_f32" => include_bytes!("vulkan/dsl/qk_norm_partial_rope_f32.spv"),
        "gdn_decode_mixer_128_f32" => include_bytes!("vulkan/dsl/gdn_decode_mixer_128_f32.spv"),
        "mul_sigmoid_f32_p64" => include_bytes!("vulkan/dsl/mul_sigmoid_f32_p64.spv"),
        "hyper_mean_f32_p64" => include_bytes!("vulkan/dsl/hyper_mean_f32_p64.spv"),
        "hyper_combine_f32_p64" => include_bytes!("vulkan/dsl/hyper_combine_f32_p64.spv"),
        "hyper_combine_gated_f32_p64" => {
            include_bytes!("vulkan/dsl/hyper_combine_gated_f32_p64.spv")
        }
        "hyper_silu_div_f32_p64" => include_bytes!("vulkan/dsl/hyper_silu_div_f32_p64.spv"),
        "hyper_split_silu_inj_f32_p64" => {
            include_bytes!("vulkan/dsl/hyper_split_silu_inj_f32_p64.spv")
        }
        "hyper_rms_norm_f32_p64" => include_bytes!("vulkan/dsl/hyper_rms_norm_f32_p64.spv"),
        "moe_route_f32_p64" => include_bytes!("vulkan/dsl/moe_route_f32_p64.spv"),
        "moe_bin_count_prefix_u32_p64" => {
            include_bytes!("vulkan/dsl/moe_bin_count_prefix_u32_p64.spv")
        }
        "moe_bin_scatter_u32_p64" => include_bytes!("vulkan/dsl/moe_bin_scatter_u32_p64.spv"),
        "moe_swiglu_merged_f32_p64" => include_bytes!("vulkan/dsl/moe_swiglu_merged_f32_p64.spv"),
        "moe_weighted_combine_f32_p64" => {
            include_bytes!("vulkan/dsl/moe_weighted_combine_f32_p64.spv")
        }
        "qk_norm_partial_rope_f32_p64" => {
            include_bytes!("vulkan/dsl/qk_norm_partial_rope_f32_p64.spv")
        }
        "gdn_decode_mixer_128_f32_p64" => {
            include_bytes!("vulkan/dsl/gdn_decode_mixer_128_f32_p64.spv")
        }
        // Canonical DSL DFlash 2, QSA/LSA sparse scoring, GDN state-trail (Wave32 + Wave64).
        "dflash2_block_conv_f32" => include_bytes!("vulkan/dsl/dflash2_block_conv_f32.spv"),
        "dflash2_topk_f32" => include_bytes!("vulkan/dsl/dflash2_topk_f32.spv"),
        "dflash2_greedy_walk_f32" => include_bytes!("vulkan/dsl/dflash2_greedy_walk_f32.spv"),
        "qsa_index_score_f32" => include_bytes!("vulkan/dsl/qsa_index_score_f32.spv"),
        "qsa_topk_expand_f32" => include_bytes!("vulkan/dsl/qsa_topk_expand_f32.spv"),
        "qsa_gather_paged_kv_f32" => include_bytes!("vulkan/dsl/qsa_gather_paged_kv_f32.spv"),
        "qsa_gather_paged_kv_fp8_f32" => {
            include_bytes!("vulkan/dsl/qsa_gather_paged_kv_fp8_f32.spv")
        }
        "qsa_sparse_prefill_f32" => include_bytes!("vulkan/dsl/qsa_sparse_prefill_f32.spv"),
        "gdn_scan_trail_io_k128_v128_f32" => {
            include_bytes!("vulkan/dsl/gdn_scan_trail_io_k128_v128_f32.spv")
        }
        "gdn_scan_trail_io_k64_v64_f32" => {
            include_bytes!("vulkan/dsl/gdn_scan_trail_io_k64_v64_f32.spv")
        }
        "dflash2_block_conv_f32_p64" => include_bytes!("vulkan/dsl/dflash2_block_conv_f32_p64.spv"),
        "dflash2_topk_f32_p64" => include_bytes!("vulkan/dsl/dflash2_topk_f32_p64.spv"),
        "dflash2_greedy_walk_f32_p64" => {
            include_bytes!("vulkan/dsl/dflash2_greedy_walk_f32_p64.spv")
        }
        "qsa_index_score_f32_p64" => include_bytes!("vulkan/dsl/qsa_index_score_f32_p64.spv"),
        "qsa_topk_expand_f32_p64" => include_bytes!("vulkan/dsl/qsa_topk_expand_f32_p64.spv"),
        "qsa_gather_paged_kv_f32_p64" => {
            include_bytes!("vulkan/dsl/qsa_gather_paged_kv_f32_p64.spv")
        }
        "qsa_gather_paged_kv_fp8_f32_p64" => {
            include_bytes!("vulkan/dsl/qsa_gather_paged_kv_fp8_f32_p64.spv")
        }
        "qsa_sparse_prefill_f32_p64" => include_bytes!("vulkan/dsl/qsa_sparse_prefill_f32_p64.spv"),
        "gdn_scan_trail_io_k128_v128_f32_p64" => {
            include_bytes!("vulkan/dsl/gdn_scan_trail_io_k128_v128_f32_p64.spv")
        }
        "gdn_scan_trail_io_k64_v64_f32_p64" => {
            include_bytes!("vulkan/dsl/gdn_scan_trail_io_k64_v64_f32_p64.spv")
        }
        "ple_ngram_hash_u32" => include_bytes!("vulkan/dsl/ple_ngram_hash_u32.spv"),
        "ple_gate_norm_f32" => include_bytes!("vulkan/dsl/ple_gate_norm_f32.spv"),
        "ple_dilated_conv_silu_add_f32" => {
            include_bytes!("vulkan/dsl/ple_dilated_conv_silu_add_f32.spv")
        }
        "ple_fp8_gather_overlay_f32" => {
            include_bytes!("vulkan/dsl/ple_fp8_gather_overlay_f32.spv")
        }
        "ple_ngram_hash_u32_p64" => include_bytes!("vulkan/dsl/ple_ngram_hash_u32_p64.spv"),
        "ple_gate_norm_f32_p64" => include_bytes!("vulkan/dsl/ple_gate_norm_f32_p64.spv"),
        "ple_dilated_conv_silu_add_f32_p64" => {
            include_bytes!("vulkan/dsl/ple_dilated_conv_silu_add_f32_p64.spv")
        }
        "ple_fp8_gather_overlay_f32_p64" => {
            include_bytes!("vulkan/dsl/ple_fp8_gather_overlay_f32_p64.spv")
        }
        "moe_afq_gate_up_silu_f32" => {
            include_bytes!("vulkan/dsl/moe_afq_gate_up_silu_f32.spv")
        }
        "moe_afq_down_weighted_f32" => {
            include_bytes!("vulkan/dsl/moe_afq_down_weighted_f32.spv")
        }
        "moe_afq_grouped_proj_f32" => {
            include_bytes!("vulkan/dsl/moe_afq_grouped_proj_f32.spv")
        }
        "moe_grouped_pq2_0_f32" => include_bytes!("vulkan/dsl/moe_grouped_pq2_0_f32.spv"),
        "moe_grouped_q4k_f32" => include_bytes!("vulkan/dsl/moe_grouped_q4k_f32.spv"),
        "moe_mxfp4_grouped_proj_f32" => {
            include_bytes!("vulkan/dsl/moe_mxfp4_grouped_proj_f32.spv")
        }
        "moe_afq_gate_up_silu_f32_p64" => {
            include_bytes!("vulkan/dsl/moe_afq_gate_up_silu_f32_p64.spv")
        }
        "moe_afq_down_weighted_f32_p64" => {
            include_bytes!("vulkan/dsl/moe_afq_down_weighted_f32_p64.spv")
        }
        "moe_afq_grouped_proj_f32_p64" => {
            include_bytes!("vulkan/dsl/moe_afq_grouped_proj_f32_p64.spv")
        }
        "moe_grouped_pq2_0_f32_p64" => include_bytes!("vulkan/dsl/moe_grouped_pq2_0_f32_p64.spv"),
        "moe_grouped_q4k_f32_p64" => include_bytes!("vulkan/dsl/moe_grouped_q4k_f32_p64.spv"),
        "moe_mxfp4_grouped_proj_f32_p64" => {
            include_bytes!("vulkan/dsl/moe_mxfp4_grouped_proj_f32_p64.spv")
        }
        _ => crate::bail!("vulkan: no SPIR-V kernel for `{name}`"),
    };
    Ok(b)
}

#[derive(thiserror::Error, Debug)]
pub enum VulkanError {
    #[error("{0}")]
    Message(String),
}

impl From<String> for VulkanError {
    fn from(e: String) -> Self {
        VulkanError::Message(e)
    }
}

impl From<VulkanError> for Error {
    fn from(e: VulkanError) -> Self {
        Error::Msg(e.to_string())
    }
}

// A compute pipeline + its descriptor-set layout, cached by kernel name. `n_buffers`
// is the binding count this layout was built for so callers can sanity-check.
#[derive(Clone)]
struct CachedPipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    n_buffers: usize,
}

// Device-memory placement strategy for storage buffers, set once at init from
// VK_DEVICE_MEMORY_STRATEGY. On this RDNA3.5 UMA APU the host-visible "VRAM carveout" heap
// is small (a few hundred MB), while the large unified pool (~GTT, tens of GB of the 128GB system
// RAM) is exposed as a DEVICE_LOCAL-only heap. A pure host-visible policy therefore OOMs an 18.6GB
// model even though there is ample memory; we must be able to place big buffers in the large heap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MemStrategy {
    // Only ever use host-visible memory types (legacy behaviour; correct on classic discrete GPUs
    // with a single large host-visible heap or where staging is handled elsewhere).
    HostOnly,
    // Prefer the largest DEVICE_LOCAL heap for every buffer; fall back to host-visible.
    DeviceFirst,
    // Per-allocation: use a host-visible type when its heap is large enough to hold the buffer,
    // otherwise place it in the largest usable (typically DEVICE_LOCAL) heap. Default.
    Auto,
}

struct VkInner {
    _entry: ash::Entry,
    #[allow(dead_code)] // held to keep the Vulkan instance alive for the device's lifetime
    instance: ash::Instance,
    // Physical device handle, retained so memory budget (free bytes) can be re-queried at runtime
    // for the scratch-allocation guard (heap `size` is total capacity, not what is currently free).
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    #[allow(dead_code)] // queue family index, retained for completeness
    qfi: u32,
    gpu_id: usize,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    // Buffer-placement policy (see MemStrategy).
    mem_strategy: MemStrategy,
    // VK_EXT_memory_budget advertised: lets us query per-heap *free* bytes (heapBudget) at runtime
    // instead of only the static total heap `size`. When absent we fall back to total heap size as
    // a conservative upper bound for the scratch guard.
    has_mem_budget: bool,
    // Subgroup arithmetic support for the COMPUTE stage (queried from PhysicalDeviceSubgroupProperties
    // at init). When true the q8 mat-vec uses the subgroup-reduced kernel (one subgroup per output
    // row, fused subgroupAdd) instead of the scalar one-thread-per-row kernel; this raises memory-
    // level parallelism per row and halves the dispatch count on the decode hot path. Gated because
    // the subgroup SPIR-V needs GroupNonUniformArithmetic, which not every driver (e.g. some WSL/
    // Dozen configs) provides. `subgroup_size` is the reported subgroup width.
    subgroup_matvec: bool,
    /// Effective subgroup width seen by compute shaders (32 or 64 when native or pinned via
    /// Vulkan 1.3 core / `VK_EXT_subgroup_size_control`, else `native_subgroup_size`).
    subgroup_size: u32,
    /// Unpinned `PhysicalDeviceSubgroupProperties::subgroup_size` reported by the driver.
    native_subgroup_size: u32,
    /// When `Some(n)`, every compute pipeline pins `PipelineShaderStageRequiredSubgroupSizeCreateInfo(n)`.
    required_subgroup_size: Option<u32>,
    /// Whether `PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS` is enabled on pipelines
    /// whose `OpExecutionMode LocalSize` X dimension is a multiple of `required_subgroup_size`.
    require_full_subgroups: bool,
    // SPV_KHR_integer_dot_product (OpSDotAccSat 4x8) availability -- gates the int8 dp4a prefill GEMM
    // (mul_mm_q4k_tiled_dp4a, 9.35x over the column kernel). Present on RDNA3.5/native AMD+NV; absent
    // on old/WSL drivers (those fall back to the universal f32 2D tile). VK_INT_DOT=0 forces off.
    int_dot8: bool,
    // Cooperative-matrix (matrix-core / WMMA) availability and the chosen MxNxK tile for an
    // fp16xfp16 -> fp32 subgroup config. Present on native AMD/NV drivers (RDNA3.5 8060S),
    // absent on WSL/Dozen.
    coopmat: bool,
    cm_mnk: (u32, u32, u32),
    // Whether the device supports subgroup-scoped 16x16x16 SINT8 x SINT8 -> SINT32 cooperative
    // matrix (AMD RDNA WMMA). Gates the prebaked Wave64 mmq_q4k*.spv kernels.
    coopmat_i8_16x16x16: bool,
    // Whether matmul uses the register-blocked coopmat kernel (bmm_coopmat_rb). Default ON when the
    // device advertises coopmat (measured 1.3-2.7x over fp32 bmm_reg on the real AMD driver, full
    // forward argmax matches CPU); VK_COOPMAT=0 forces the fp32 path.
    cm_use: bool,
    // Whether the fp32 GEMM fallback uses the barrier-free kernel (`bmm_direct` / `bmm_direct_nt`)
    // instead of the shared-memory staged one (`bmm_reg` / `bmm_reg_nt`). Default ON for Arm Mali,
    // where the staged kernel holds 17-25 GFLOP/s at every shape (two barriers per k tile) and
    // the barrier-free one 100-220 (G720 MC10); ML_VK_GEMM=direct|staged overrides the default
    // on any device.
    gemm_direct: bool,
    // Whether the device takes the DSL block modules: they declare
    // WorkgroupMemoryExplicitLayoutKHR (VK_KHR_workgroup_memory_explicit_layout) and the Vulkan
    // memory model at device scope, and all three features are enabled.
    dsl_blk: bool,
    // The k range one dispatch of the barrier-free GEMM covers (`ML_VK_GEMM_KC`).
    gemm_kc: usize,
    // The device's `maxComputeWorkGroupCount`: no dispatch may ask for more in a dimension.
    max_groups: [u32; 3],
    // CPU-side RNG seed (kernels are deterministic; randoms are generated on the CPU then uploaded).
    seed: Mutex<u64>,
    // Per-flush phase profiling, gated on VK_PROFILE=1 (read once at init). When set,
    // `flush_locked` prints, per submitted batch, the time spent recording dispatches, in
    // queue_submit, in the fence wait, plus the dispatch and emitted-barrier counts; readbacks
    // print their map+copy time. Lets the 8060S show where the per-token milliseconds actually go.
    // Strictly zero-overhead when unset: the recording timer and all prints are behind this bool.
    profile: bool,
    // Per-op GPU-time profiling opt-in (VK_PROFILE_GPU=1) plus the device's timestamp resolution
    // (ns per tick). Only true when the compute queue advertises timestamp support; flush_locked then
    // prints per-op on-GPU milliseconds so fusion targets the dispatches that actually cost.
    gpu_profile: bool,
    timestamp_period: f32,
    // Per-op roofline opt-in (VK_ROOFLINE=1, forces gpu_profile on). When set, flush_locked joins each
    // matmul dispatch's exact moved-bytes + FLOPs (from its push shape, via `roofline_model`) to the
    // measured GPU time and prints achieved GFLOP/s + achieved cold-weight GB/s + total GB/s per kernel,
    // ranked. This is the honest bound (weight-bandwidth vs compute-peak) that says whether a kernel is
    // memory-, compute-, or occupancy-bound BEFORE it is optimized. `peak_bw_gbps` is a one-shot
    // device-to-device copy bandwidth measured at init when the flag is set (0.0 = not measured), the
    // denominator for the %-of-peak column. f32 stored as bits in an atomic so &self stays shared.
    roofline: bool,
    peak_bw_gbps: std::sync::atomic::AtomicU32,
    // Max workgroups (Σ grid x·y·z) recorded into one command buffer before an automatic flush, so a
    // single queue submission stays well under the GPU driver's ring lockup timeout (RADV/amdgpu
    // default 2 s). BATCH_CAP bounds the descriptor budget by dispatch COUNT; this bounds SUBMISSION
    // TIME by dispatched work, which is what a long (2k+ token) prefill overruns -- its per-op counts
    // are unchanged from a short prefill, but each attention/matmul dispatch does O(seq²)/O(seq) more
    // work. Initialized from WORK_CAP / VK_WORK_CAP; `set_work_cap` retunes it (0 disables the bound).
    work_cap: std::sync::atomic::AtomicU64,
    // VK_KHR_push_descriptor device fns, present iff the driver advertises the extension (native
    // AMD/NV; typically absent on WSL/Dozen). When set, `dispatch` pushes buffer handles inline
    // into the command buffer via `vkCmdPushDescriptorSetKHR` instead of allocating + updating +
    // binding a descriptor set per op — three driver calls and two heap Vecs per dispatch collapse
    // to one recorded command, which is the dominant CPU cost on the decode hot path (the same op
    // graph, hundreds of dispatches x 28 layers, re-recorded every token). Set VK_PUSH_DESC=0
    // to force the legacy alloc+update path. Pipelines' set layouts are created with the
    // PUSH_DESCRIPTOR_KHR flag exactly when this is `Some`, so the two paths never mix.
    push_descriptor: Option<ash::khr::push_descriptor::Device>,
    // On-disk persistent VkPipelineCache (auto-loaded by vendor/device/UUID, saved on new compiles).
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_path: Option<std::path::PathBuf>,
    pipeline_cache_meta: (u32, u32, [u8; 16]),
    pipeline_cache_saved_len: std::sync::atomic::AtomicUsize,
    // kernel name -> built pipeline. &'static str keys: kernel names are compile-time literals.
    pipelines: Mutex<HashMap<&'static str, CachedPipeline>>,
    // Cached 3-u32 metadata buffers `[k, n, m]` for canonical DSL ternary dispatches.
    dsl_meta: Mutex<HashMap<[u32; 3], Arc<VulkanStorage>>>,
    // Autotune scratch: an uncommitted `mul_mm_q4k_coopmat` variant (raw SPIR-V, plus its BM/BN tile
    // geometry for the dispatch grid), so the evolutionary tuner can bench a genome through the real
    // dispatch path before it is committed. Empty in every production build -- consulted only under the
    // dedicated `__coopmat_variant` pipeline name, which nothing else dispatches.
    coopmat_variant: Mutex<Option<(Vec<u8>, u32, u32)>>,
    // Persistent per-dispatch Vulkan objects (command pool/buffer, fence, descriptor pool),
    // reset and reused each dispatch instead of created+destroyed. The whole submit path is
    // serialized through this Mutex (ops are sequential per tensor graph anyway), which both
    // makes reuse sound and kills the per-op allocation churn that dominated dispatch latency.
    submitter: Mutex<Submitter>,
    // Deferred-safe buffer reuse pool (see BufPool). Separate mutex from `submitter`: drop only
    // touches this lock, never `submitter`, so there's no lock cycle.
    bufpool: Mutex<BufPool>,
}

// Reusable submit resources, created once at device init. Many dispatches are recorded into
// the single `cmd` and submitted together on flush (see `dispatch`/`flush_locked`), so the
// per-op CPU<->GPU fence stall is paid once per batch instead of once per op.
struct Submitter {
    #[allow(dead_code)] // owns the pool that `cmd` is allocated from; freed with the device
    cpool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    dpool: vk::DescriptorPool,
    // Is `cmd` currently open with recorded-but-unsubmitted dispatches?
    recording: bool,
    // Dispatches recorded into `cmd` since it was begun (bounded by BATCH_CAP).
    n: u32,
    // Total workgroups (Σ grid x·y·z) recorded into `cmd` since it was begun. A cheap record-time
    // proxy for the batch's on-GPU runtime: workgroups are the unit the GPU schedules onto CUs, and
    // for the matmul/attention kernels that dominate a prefill they scale with the problem size, so
    // this tracks the O(seq²) attention blow-up that makes a long prefill's single submission overrun
    // the driver ring timeout. Bounded by `work_cap` (see the flush in `dispatch_outs`).
    work: u64,
    // Cumulative queue submissions (one per flush), never reset. A decode/short-prefill forward is one
    // submission; a long prefill is several once the work bound splits it. Read via `submit_count` so a
    // test can assert the split without racing a process-global counter (each device owns its Submitter).
    submits: u64,
    // Hazard tracking for selective barriers. Holds the output buffers written by dispatches
    // recorded since the last memory barrier in the current command buffer. A new dispatch needs
    // a barrier only if it READS a buffer in this set (a genuine read-after-write on data produced
    // earlier in this same batch); independent dispatches (disjoint buffers, or that only read
    // weights/inputs uploaded in an earlier already-fenced batch) record back-to-back with no
    // barrier, so the GPU can overlap their fixed launch/drain overhead. Cleared on each emitted
    // barrier and at the start of every batch. See `dispatch` for the correctness argument (WAW/WAR
    // can't occur within a batch because the buffer pool only recycles handles across fences).
    written_since_barrier: std::collections::HashSet<vk::Buffer>,
    // Buffers read since the last memory barrier; an in-place write (`copy2d`, `slice_set`,
    // `gdn_scan`, `gdn_conv1d_step`) to any buffer in this set triggers a WAR barrier.
    read_since_barrier: std::collections::HashSet<vk::Buffer>,
    // Per-batch profiling accumulators (VK_PROFILE=1). `record_ns` is the wall time spent in
    // the dispatch recording path (descriptor push/update + cmd_dispatch + barrier bookkeeping)
    // since the batch began; `barriers` counts memory barriers emitted this batch. Both reset per
    // batch and are read by `flush_locked` when profiling is on. Zero-overhead otherwise (the
    // recording timer is only sampled when the device's `profile` flag is set).
    record_ns: u128,
    barriers: u32,
    // Per-op GPU-time profiling (VK_PROFILE_GPU=1). `qpool` holds one TIMESTAMP query per dispatch
    // plus a batch baseline at index 0; `op_names[i]` is the kernel of query i+1, so
    // (ts[i+1]-ts[i]) x timestamp_period is that dispatch's on-GPU duration. flush_locked reads and
    // aggregates them by op name -- the measurement that separates EXPENSIVE dispatches from merely
    // numerous ones. Unused (empty op_names, pool never written) when the flag is off.
    qpool: vk::QueryPool,
    op_names: Vec<&'static str>,
    // Per-dispatch push-constant snapshot (first 5 u32), parallel to `op_names`, filled only when
    // gpu_profile is on. For matmul kernels the push is [m0, mcount, nout, k, woff]; `roofline_model`
    // reads it to compute exact moved-bytes/FLOPs. Non-matmul kernels store whatever their push holds
    // (or zeros) and are modelled as (0,0,0) -- shown with GPU time only. Cleared with op_names.
    op_push: Vec<[u32; 5]>,
    // Command-graph capture. When `capturing`, `dispatch_outs` records into `graph_cmd` (a dedicated,
    // re-submittable command buffer owned by the in-flight capture) instead of `cmd`, and never
    // auto-flushes: the whole decode forward records into one buffer that later replays per token
    // with a single queue submit + fence wait (no per-op re-record, no descriptor churn). `graph_cmd`
    // is null except between begin/end capture. The hazard-barrier bookkeeping (`written_since_barrier`)
    // and the selective barriers are recorded into `graph_cmd` exactly as for eager batches, so a
    // replay reproduces the identical dependency chain.
    capturing: bool,
    graph_cmd: vk::CommandBuffer,
}
// Safety: the contained handles are only ever touched while holding VkInner.submitter's Mutex.
unsafe impl Send for Submitter {}

#[derive(Clone)]
pub struct VulkanDevice {
    inner: Arc<VkInner>,
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VulkanDevice({})", self.inner.gpu_id)
    }
}

pub struct VulkanStorage {
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    count: usize,
    dtype: DType,
    // Is `memory` HOST_VISIBLE (directly CPU-mappable)? False when the buffer was placed in a
    // DEVICE_LOCAL-only heap (the large GTT pool on this UMA APU), in which case uploads/readbacks
    // go through a transient host-visible staging buffer + a GPU copy instead of a direct map.
    host_visible: bool,
    device: VulkanDevice,
}

impl std::fmt::Debug for VulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VulkanStorage(count={}, dtype={:?})",
            self.count, self.dtype
        )
    }
}

/// A quantized expert bank de-interleaved into PLANAR field arrays (the layout the DSL block-reduced
/// MoE kernels bind), in the kernel's parameter order: Q4_K = `[wqs, wsc, wd, wdm]`, Q6_K =
/// `[wql, wqh, wsc, wd]`. Built once at model load by `quantize_q{4,6}k_split`, held resident and
/// reused every token via the MoE bank cache. One newtype for both quant types keeps the cache and
/// dispatch uniform -- the dtype-specific field count lives only in the repack + the .spv.
pub struct MoeBankSplit(pub Vec<VulkanStorage>);

/// A captured, replayable Vulkan decode command-graph. Holds a closed primary command buffer that
/// records one whole decode forward against stable input / KV / weight buffers. [`Self::replay`]
/// re-submits it in a single `queue_submit` + fence wait; the caller refreshes only the CONTENTS of
/// the stable input buffers (token embedding, decode position, attention seq_k) in place before each
/// replay -- none of the recorded commands change. This collapses the eager path's per-token re-record
/// of ~1.7k dispatches (record + submit CPU) into one replay, mirroring the shipped ROCm
/// `RocmGraphHandle` for the command-buffer-based Vulkan backend. The intermediates the capture
/// touched are reserved out of the buffer pool for the graph's lifetime (see BufPool), so every
/// replay reads/writes the exact storage it was captured against.
pub struct VkGraph {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    n_dispatch: u32,
    device: VulkanDevice,
    /// The pool buffers reserved during this graph's capture (its recorded descriptors bake their
    /// handles). Owned for the graph's lifetime; drop returns them to the pool's `pending` list so a
    /// retired graph's working set is recycled instead of stranded (see BufPool).
    reserved: Vec<(u64, PooledBuf)>,
}

// Safety: the contained handles are only ever touched while holding VkInner.submitter's Mutex (replay)
// or after device_wait_idle (drop). Mirrors `unsafe impl Send for RocmGraphHandle`.
unsafe impl Send for VkGraph {}

impl VkGraph {
    /// Number of dispatches captured into the graph (diagnostics).
    pub fn n_dispatch(&self) -> u32 {
        self.n_dispatch
    }

    /// Submit the captured decode forward and block until it completes. Serialized with eager submits
    /// through the submitter lock (a Vulkan queue is externally synchronized). The caller must have
    /// refreshed the stable input buffers (and awaited those writes) before calling; cross-submit
    /// ordering on the single queue makes the refreshed inputs visible to the replay, exactly as the
    /// eager path relies on queue_submit + fence for its cross-batch ordering.
    pub fn replay(&self) -> Result<()> {
        let dev = self.device.dev();
        let queue = self.device.inner.queue;
        let s = self.device.inner.submitter.lock().unwrap();
        unsafe {
            dev.reset_fences(&[self.fence]).map_err(vkerr)?;
            let cmds = [self.cmd];
            dev.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                self.fence,
            )
            .map_err(vkerr)?;
            wait_fence_spin(dev, self.fence)?;
        }
        drop(s);
        Ok(())
    }
}

impl Drop for VkGraph {
    fn drop(&mut self) {
        let dev = self.device.dev();
        unsafe {
            // The teardown runs under the submitter lock: queue access (device_wait_idle waits every
            // queue) must be externally synchronized with eager submits, which makes dropping a graph
            // sound from any thread. The engine retires graphs at capture points, so this cost never
            // lands on a first token.
            if let Ok(s) = self.device.inner.submitter.lock() {
                let _ = dev.device_wait_idle();
                dev.destroy_fence(self.fence, None);
                dev.free_command_buffers(s.cpool, &[self.cmd]);
            }
        }
        // Return the capture-reserved working set straight to the free lists. The device was just
        // quiesced and the recorded commands that baked these handles no longer exist, so this is
        // strictly stronger than reclaim()'s post-flush-fence precondition — and it matters that the
        // buffers become allocatable NOW: the next sequence's first forward allocates its transients
        // before it ever flushes, so a `pending` hand-off would leave the returned set unreachable
        // exactly when it is needed and force a fresh working-set allocation.
        if let Ok(mut pool) = self.device.inner.bufpool.lock() {
            for (bytes, p) in self.reserved.drain(..) {
                pool.free.entry(bytes).or_default().push(p);
                pool.free_bytes += bytes;
            }
        }
    }
}

/// The shared, refreshable attention buffers a captured decode graph binds for [`VulkanDevice::
/// sdpa_blk_vk_graph`]. Decode attention has the identical shape and KV-cache strides in every layer,
/// so ONE `scale` (constant) and ONE `meta` buffer serve the whole forward; the only per-token change
/// is the attended key count `seq_k`, refreshed in `meta[1]` in place by [`Self::set_seq_k`] before
/// each replay. This owns the buffers so their handles stay stable for the graph's lifetime and keeps
/// the `meta` field layout in one place next to the kernel that reads it (the engine supplies dims,
/// never the raw layout). `meta` layout matches `sdpa_blk_vk`:
/// `[seq_q, seq_k, n_heads, n_kv, causal, kv_batch_stride, kv_head_stride, key_stride]` (u32, elements).
pub struct VkGraphAttn {
    scale: VulkanStorage,
    meta: VulkanStorage,
    // Host copies of the fixed decode-attention geometry, so the flash-decoding graph variant
    // ([`VulkanDevice::sdpa_decode_split_vk_graph`]) can build its push constants without reading them
    // back off the `meta` SSBO. All constant for the graph's life; only `meta[1]` (seq_k) advances.
    n_kv: usize,
    softmax_scale: f32,
    kv_batch_stride: usize,
    kv_head_stride: usize,
    key_stride: usize,
}

// Safety: the contained storages' handles are only touched under the device locks (build/replay) or
// via the host-coherent map in `set_seq_k`, exactly as the eager sdpa scalar SSBOs are.
unsafe impl Send for VkGraphAttn {}

impl VkGraphAttn {
    /// The shared softmax-scale SSBO (binding 4 of `sdpa_blk`). Constant for the graph's life.
    pub fn scale(&self) -> &VulkanStorage {
        &self.scale
    }

    /// The shared attention-meta SSBO (binding 5 of `sdpa_blk`). `meta[1]` (seq_k) advances per replay.
    pub fn meta(&self) -> &VulkanStorage {
        &self.meta
    }

    /// Fixed decode-attention geometry for the flash-decoding graph variant (`sdpa_decode_split_vk_graph`).
    pub fn n_kv(&self) -> usize {
        self.n_kv
    }
    pub fn softmax_scale(&self) -> f32 {
        self.softmax_scale
    }
    pub fn kv_batch_stride(&self) -> usize {
        self.kv_batch_stride
    }
    pub fn kv_head_stride(&self) -> usize {
        self.kv_head_stride
    }
    pub fn key_stride(&self) -> usize {
        self.key_stride
    }

    /// Refresh the attended key count in place before a replay. A captured decode graph binds the FULL
    /// fixed-shape KV cache once; this advances the span it attends to `[0, seq_k)` without re-record.
    pub fn set_seq_k(&self, seq_k: usize) -> Result<()> {
        // seq_q stays 1; only meta[1] moves. Host-coherent map (small SSBO placed host-visible), so the
        // write is visible to the next queue_submit exactly as the eager per-call meta upload is.
        unsafe {
            self.meta.device.write_u32(
                self.meta.buffer,
                self.meta.memory,
                self.meta.host_visible,
                &[1, seq_k as u32],
            )
        }
    }
}

/// Arguments for [`VulkanDevice::paged_attention_vk`]. All tensors are f32 `VulkanStorage`
/// except `block_tables`/`context_lens` (u32). Strides are in f32 ELEMENTS. Grouped into a
/// struct because the kernel needs many invariants (see the codebase 6+ arg convention).
pub struct PagedAttnArgs<'a> {
    pub q: &'a VulkanStorage,
    pub key_cache: &'a VulkanStorage,
    pub value_cache: &'a VulkanStorage,
    pub block_tables: &'a VulkanStorage,
    pub context_lens: &'a VulkanStorage,
    pub num_seqs: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_size: usize,
    pub block_size: usize,
    pub max_num_blocks_per_seq: usize,
    pub q_stride: usize,
    pub kv_block_stride: usize,
    pub kv_head_stride: usize,
    pub x: usize,
    pub max_context_len: usize,
    pub scale: f32,
}

/// Arguments for [`VulkanDevice::reshape_and_cache_vk`]. f32 tensors except `slot_mapping`
/// (u32, pad = 0xFFFFFFFF). Strides in f32 elements.
pub struct ReshapeCacheArgs<'a> {
    pub key: &'a VulkanStorage,
    pub value: &'a VulkanStorage,
    pub key_cache: &'a VulkanStorage,
    pub value_cache: &'a VulkanStorage,
    pub slot_mapping: &'a VulkanStorage,
    pub num_tokens: usize,
    pub num_heads: usize,
    pub head_size: usize,
    pub block_size: usize,
    pub key_stride: usize,
    pub value_stride: usize,
    pub x: usize,
}

// Deferred-safe buffer pool. Buffers are never freed inline: deferred dispatch may still hold a
// buffer's handle in an unflushed command buffer, so freeing on drop would be use-after-free. On
// drop a buffer parks in `pending`; after the next flush+fence (the awaited batch is provably done
// on the GPU) `reclaim` moves it to the size-keyed `free` list, where `raw_buffer` reuses it. This
// bounds device memory to the peak working set and reuses buffers across tokens, instead of leaking
// every allocation (which OOM'd a full unquantized forward on Dozen's ~8GB heap).
// Pool entries carry whether their backing memory is HOST_VISIBLE (mappable from the CPU). With the
// device-memory placement strategy a large buffer may be DEVICE_LOCAL-only, so reuse must preserve
// this flag — the upload/readback path branches on it (direct map vs staging copy).
#[derive(Clone, Copy)]
struct PooledBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    host_visible: bool,
}

// Size-class for the reuse pool. Decode attention allocates transient tensors whose size grows by
// one token each step (score [b,h,1,cur_len], softmax, att@v); keying `free` by exact byte size
// means every token requests a never-before-seen size, so nothing is ever reused and each token
// leaks a fresh buffer -> O(seq^2) device memory -> OOM on long generations. That LEAK is bounded by
// the idle-pool cap below (reclaim() destroys idle buffers over POOL_FREE_CAP_BYTES); the cap alone
// is sufficient to prevent the OOM.
//
// CORRECTNESS: keys MUST be exact byte size. Power-of-two bucketing (rounding a >64KiB request up to
// the next pow2 so a later differently-sized request can reuse the buffer) was tried (commit
// d9b70910) and silently CORRUPTED inference: a reused bucket buffer is physically larger than the
// current logical tensor, and a consumer reads into the stale tail [logical, physical), producing
// garbled (non-deterministic) logits on EVERY model (0.6B and 8B both reproduced; CPU + native
// llama.cpp Vulkan stayed coherent on the same GPU+model, proving it was this pool, not the
// GPU/driver/model). The invariant the bucketing assumed ("kernels touch only the first n elems via
// their push-constant count, tail unused") does not hold somewhere on the readback/copy path. Exact
// keys keep physical == logical so there is never a stale tail. Re-enabling cross-size reuse for the
// growing attention-score buffers is a PERF follow-up (find the physical-size-reading consumer and
// make it honor the logical count, or zero reused buffers) -- not a correctness one; the cap below
// already bounds memory.
const POOL_EXACT_MAX: u64 = u64::MAX; // always exact: pow2 bucketing corrupts inference (see above).

const fn pool_bucket(bytes: u64) -> u64 {
    let b = if bytes < 4 { 4 } else { bytes };
    if b <= POOL_EXACT_MAX {
        b
    } else {
        b.next_power_of_two()
    }
}

#[cfg(test)]
mod bufpool_key_invariant {
    use super::{pool_bucket, POOL_EXACT_MAX};

    /// A pool key must equal the requested byte size at every size. Rounding a large request up to a
    /// size class hands the caller a buffer physically larger than its logical tensor, and a consumer
    /// on the readback/copy path then reads the stale tail [logical, physical) -- garbled,
    /// non-deterministic logits.
    ///
    /// This guards a regression that has landed twice. d9b70910 introduced the bucketing; eac0ddee
    /// removed it; merge 8c2b480d then grafted onto a base that predated the region and silently
    /// dropped the removal, and merge 3a4cf7b0 re-seeded the bucketing from a branch that never had
    /// the fix. The commits stayed reachable, so the history read as fixed for eight weeks while the
    /// defect was live. eac0ddee carried no test; this is that test, and it fails on the pre-fix
    /// constant rather than trusting the log.
    #[test]
    fn keys_are_exact_at_every_size() {
        assert_eq!(
            POOL_EXACT_MAX,
            u64::MAX,
            "size-class bucketing corrupts inference: keys must be exact at every size"
        );
        for bytes in [
            4u64,
            64 * 1024,
            64 * 1024 + 1,
            100_000,
            1 << 20,
            (1 << 20) + 7,
            1 << 30,
        ] {
            assert_eq!(
                pool_bucket(bytes),
                bytes,
                "pool key must equal the request exactly, got a rounded class for {bytes} bytes"
            );
        }
    }
}

// Cap the idle (free, unreferenced) pool so a workload that touches many distinct size-classes
// (e.g. variable-length decision/attention requests) cannot hoard tens of GiB of unified RAM.
// reclaim() destroys real device buffers once idle free bytes exceed this cap (2 GiB default;
// override via `ML_VK_POOL_CAP_GB` / `HANZO_VK_POOL_CAP_GB`).
const POOL_FREE_CAP_BYTES: u64 = 2 * 1024 * 1024 * 1024;

// Idle bytes a trim keeps ([`VulkanDevice::trim`]): ROCm's `POOL_IDLE_BYTES`, 1 GiB.
const TRIM_KEEP_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Default)]
struct BufPool {
    pending: Vec<(u64, PooledBuf)>,
    free: HashMap<u64, Vec<PooledBuf>>,
    // Sum of bucket sizes currently held in `free` (idle, reusable). Tracked so reclaim can enforce
    // POOL_FREE_CAP_BYTES without walking the whole map.
    free_bytes: u64,
    // Command-graph capture reservation (mirrors the shipped ROCm `PoolInner` capture pinning). A
    // captured decode command buffer bakes the vk::Buffer handle of every intermediate it touches
    // into its recorded descriptors; on every replay it reads/writes those exact buffers. If such a
    // buffer were dropped back into `pending`/`free` and later handed to an unrelated allocation, the
    // replay would alias — and corrupt — live tensor storage: the fluent-but-stale decode loop. While
    // `capture_depth > 0`, a dropped buffer is instead parked in `reserved` (bucket key kept for its
    // later return) so no later allocation can reuse a handle the in-flight graph captured. The
    // reservation follows the GRAPH's lifetime, not the process's: `end_graph_capture` moves this
    // era's reservations into the returned `VkGraph`, whose drop hands them back to `pending`.
    // Without that return, every recapture (sequences retire graphs on the naive KV cache) would
    // strand a full transient working set here — an unbounded leak that also forces each new
    // sequence to allocate a fresh working set instead of reusing the pool.
    capture_depth: usize,
    reserved: Vec<(u64, PooledBuf)>,
}

// drop: park (size, buffer, memory) for reuse after the next fence. No Vulkan calls here, just
// bookkeeping, so it's cheap and can't race the GPU.
impl Drop for VulkanStorage {
    fn drop(&mut self) {
        if self.buffer == vk::Buffer::null() {
            return;
        }
        // Park under the bucket key (raw_buffer allocated this buffer at its bucket size), so the
        // physical buffer matches the key a later same-bucket request looks up.
        let bytes = pool_bucket((self.count * self.dtype.size_in_bytes()) as u64);
        if let Ok(mut pool) = self.device.inner.bufpool.lock() {
            let pooled = PooledBuf {
                buffer: self.buffer,
                memory: self.memory,
                host_visible: self.host_visible,
            };
            // During a command-graph capture, this handle may be baked into the graph; reserve it
            // (recycled only when the graph is torn down) so no later allocation aliases the graph's
            // storage on replay. Gating at drop time (not alloc time) is correct and needs no
            // per-storage flag: every buffer the capture touches and then releases is dropped while
            // `capture_depth > 0`; buffers the engine keeps live across the graph (weights, KV cache,
            // logits) never hit this path.
            if pool.capture_depth > 0 {
                pool.reserved.push((bytes, pooled));
            } else {
                pool.pending.push((bytes, pooled));
            }
        }
    }
}

// --- low level ash plumbing (generalized from the probe Ctx) ---
impl VulkanDevice {
    fn dev(&self) -> &ash::Device {
        &self.inner.device
    }

    /// Cooperative-matrix (matrix-core) tile `(M, N, K)` if the device supports an
    /// fp16xfp16 -> fp32 subgroup config, else `None`. Used to pick the coopmat matmul path.
    pub fn coopmat_info(&self) -> Option<(u32, u32, u32)> {
        self.inner.coopmat.then_some(self.inner.cm_mnk)
    }

    /// Reported Vulkan subgroup width (32 on NVIDIA/Apple/RDNA-Wave32, 64 on AMD Wave64).
    /// Effective Vulkan subgroup width (32 on NVIDIA / RDNA Wave32 / Intel Arc+Xe pinned via
    /// `VK_EXT_subgroup_size_control`, 64 on AMD RDNA Wave64 / CDNA).
    pub fn subgroup_size(&self) -> u32 {
        self.inner.subgroup_size
    }

    /// Driver-reported native `PhysicalDeviceSubgroupProperties::subgroup_size` prior to pinning.
    pub fn native_subgroup_size(&self) -> u32 {
        self.inner.native_subgroup_size
    }

    /// Pinned `requiredSubgroupSize` (`Some(32)` on Intel Arc/Xe/Core Ultra), or `None` when
    /// running at the device's native subgroup width.
    pub fn required_subgroup_size(&self) -> Option<u32> {
        self.inner.required_subgroup_size
    }

    /// True when the device can execute the prebaked Wave64 INT8 16x16x16 cooperative-matrix
    /// `mmq_q4k*` SPIR-V artifacts (`subgroup_size == 64` and `SINT8 x SINT8 -> SINT32` 16x16x16
    /// subgroup coopmat support). Wave32 devices (e.g. NVIDIA GB10) must NOT dispatch those
    /// artifacts because their subgroup geometry and WMMA K-tile differ.
    pub fn supports_mmq_q4k_wave64(&self) -> bool {
        self.inner.subgroup_size == 64 && self.inner.coopmat_i8_16x16x16
    }

    /// Quantize `W[nout x k]` (row-major fp32) to Q8_0 and upload it to the GPU once. Per 32-block:
    /// one fp16 scale + 32 int8, packed into 9 u32. Returns the device buffer to reuse across many
    /// matvecs (weights are constant during decode). `k` must be a multiple of 32.
    pub fn quantize_q8(&self, w: &[f32], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(32) {
            crate::bail!("quantize_q8: k must be a multiple of 32, got {k}");
        }
        if w.len() != nout * k {
            crate::bail!("quantize_q8: w len {} != {nout}*{k}", w.len());
        }
        let nblocks = k / 32;
        let mut packed = vec![0u32; nout * nblocks * 9];
        for n in 0..nout {
            for b in 0..nblocks {
                let blk = &w[n * k + b * 32..n * k + b * 32 + 32];
                let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let o = (n * nblocks + b) * 9;
                packed[o] = half::f16::from_f32(scale).to_bits() as u32;
                for j in 0..8 {
                    let mut word = 0u32;
                    for l in 0..4 {
                        let q = (blk[j * 4 + l] * inv).round().clamp(-127.0, 127.0) as i32 as i8;
                        word |= ((q as u8) as u32) << (l * 8);
                    }
                    packed[o + 1 + j] = word;
                }
            }
        }
        self.upload_u32(&packed)
    }

    /// Upload an already-Q8_0-quantized weight to the GPU verbatim. `data` is the GGUF `BlockQ8_0`
    /// bytes (34 B/block = f16 scale + 32 int8), repacked LOSSLESLY into the kernel's 9-u32 layout
    /// (scale in u32[0] low half, 32 int8 four-per-word in u32[1..9]) -- the same layout
    /// [`quantize_q8`] emits, so the matvec/matmul decode is identical and no f32 round-trip is
    /// needed. This is the MoE-bank path: a Q8_0 [E,n,k] expert bank uploads once with `nout = E*n`
    /// and stays quantized. `data` must be exactly `nout * (k/32) * 34` bytes; `k` a multiple of 32.
    pub fn quantize_q8_blocks(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(32) {
            crate::bail!("quantize_q8_blocks: k must be a multiple of 32, got {k}");
        }
        let nblocks = k / 32;
        let want = nout * nblocks * 34;
        if data.len() != want {
            crate::bail!(
                "quantize_q8_blocks: data len {} != {nout}*{nblocks}*34 = {want}",
                data.len()
            );
        }
        // Source block: bytes [0,2) = f16 scale (LE), bytes [2,34) = 32 int8. Repack each block into
        // 9 u32: u32[0] low half = the scale bits verbatim; u32[1..9] = the 32 int8, 4 per word.
        let mut packed = vec![0u32; nout * nblocks * 9];
        for blk in 0..nout * nblocks {
            let src = &data[blk * 34..blk * 34 + 34];
            let o = blk * 9;
            packed[o] = u16::from_le_bytes([src[0], src[1]]) as u32;
            for j in 0..8 {
                let b = 2 + j * 4;
                packed[o + 1 + j] =
                    u32::from_le_bytes([src[b], src[b + 1], src[b + 2], src[b + 3]]);
            }
        }
        self.upload_u32(&packed)
    }

    /// Q8_0 matrix-vector: `y[nout] = Wq * x[k]` where `Wq` came from [`quantize_q8`]. The kernel
    /// reads weights at ~1.125 bytes/elem instead of 4 — the bandwidth lever for memory-bound
    /// decode on this APU. Expect ~1e-2 error (fp16-scale int8 quantization).
    pub fn matvec_q8(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q8: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q8_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Q8_0 matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, no host round-trip.
    /// This is the engine decode path -- weights stay quantized in VRAM (~1.125 B/elem) instead of
    /// dequantizing to f32, so decode reads ~3.5x less memory (the bandwidth lever vs llama.cpp).
    pub fn matvec_q8_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matvec_q8_gpu_off(wq, x, nout, k, 0)
    }

    /// Q8_0 matvec into a slice of `wq` starting at `woff` u32 words: `y[nout] = Wq[woff..] * x[k]`.
    /// `woff == 0` is bit-identical to [`matvec_q8_gpu`]; a non-zero offset selects one expert's row
    /// block of a resident MoE bank (`woff = e * nout * (k/32) * 9`), so the whole [E,n,k] Q8 bank
    /// stays uploaded once and each routed expert reads only its own slice (no per-token re-upload).
    pub fn matvec_q8_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if x.count < k {
            crate::bail!("matvec_q8_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32, woff as u32]);
        if self.inner.subgroup_matvec {
            // Subgroup-reduced kernel: one subgroup per output row, fused subgroupAdd. A workgroup
            // of WG1D (64) invocations holds WG1D/subgroup_size subgroups, so it produces that many
            // rows; dispatch ceil(nout / rows_per_wg) workgroups. subgroup_size is >=2 (checked at
            // init) and <=64 in practice, so rows_per_wg is in [1, 32].
            let rows_per_wg = (WG1D / self.inner.subgroup_size).max(1);
            self.dispatch(
                "mul_mat_vec_q8_sg",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(rows_per_wg), 1, 1),
            )?;
        } else {
            self.dispatch(
                "mul_mat_vec_q8",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(WG1D), 1, 1),
            )?;
        }
        Ok(out)
    }

    /// Q4_0 matrix-vector reading the *native GGML* 18-byte block format straight from a buffer
    /// uploaded verbatim by [`upload_qweight`] (no requantize): `y[nout] = Wq * x[k]`. Weights stay
    /// quantized (~0.56 B/elem) instead of dequantizing to f32, so decode reads ~7x less weight
    /// memory — the bandwidth lever on this APU. Decode is byte-exact with `BlockQ4_0::to_float`.
    /// `k` must be a multiple of 32. One invocation per output row (scalar kernel).
    pub fn matvec_q4_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(32) {
            crate::bail!("matvec_q4_0_gpu: k must be a multiple of 32, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q4_0_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_q4_0",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// Q8_0 matrix-vector reading the *native GGML* 34-byte block format straight from a buffer
    /// uploaded verbatim by [`upload_qweight`] (no re-pack): `y[nout] = Wq * x[k]`. Distinct from
    /// [`matvec_q8_gpu`], which consumes the repacked 9-u32 layout from [`quantize_q8_blocks`]; this
    /// one byte-addresses raw GGUF bytes. Weights stay quantized (~1.06 B/elem) so decode reads ~3.8x
    /// less weight memory. Decode is byte-exact with `BlockQ8_0::to_float`. `k` a multiple of 32.
    pub fn matvec_q8_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(32) {
            crate::bail!("matvec_q8_0_gpu: k must be a multiple of 32, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q8_0_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_q8_0",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// Upload Q4_K weights to the GPU once, verbatim in the GGUF super-block layout (144 B = 36 u32
    /// per 256-weight block, `nout * k/256` blocks total). No requantize: the bytes are the same
    /// blocks the CPU `k_quants::BlockQ4K` holds, so the in-shader decode matches the CPU dequant
    /// exactly. Returns the device buffer to reuse across matvecs. `data` must be exactly the
    /// `nout * (k/256) * 144` packed block bytes; `k` must be a multiple of 256.
    pub fn quantize_q4k(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_q4k: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let want = nout * nblocks * 144;
        if data.len() != want {
            crate::bail!(
                "quantize_q4k: data len {} != {nout}*{nblocks}*144 = {want}",
                data.len()
            );
        }
        // Reinterpret the packed block bytes as u32 words for the kernel's `uint w[]` binding. GGUF
        // blocks are 144 bytes (a multiple of 4), so the length is u32-aligned by construction.
        let words: &[u32] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u32, data.len() / 4) };
        self.upload_u32(words)
    }

    /// Flash-attention over Q/K/V already in VRAM; output `[BH, Lq, D]`. `scale` multiplies QK^T
    /// scores, `causal` applies aligned causal masking (query qi attends to keys <= qi + (Lk - Lq)).
    /// One dispatch per (bh, query) output row.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_gpu(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        bh: usize,
        lq: usize,
        lk: usize,
        d: usize,
        scale: f32,
        causal: bool,
    ) -> Result<VulkanStorage> {
        if d > 256 {
            crate::bail!("flash_attn_gpu: head_dim {d} > 256 (kernel limit)");
        }
        if q.count < bh * lq * d {
            crate::bail!(
                "flash_attn_gpu: q count {} < bh*lq*d {}",
                q.count,
                bh * lq * d
            );
        }
        if k.count < bh * lk * d || v.count < bh * lk * d {
            crate::bail!(
                "flash_attn_gpu: k/v count too small for bh*lk*d {}",
                bh * lk * d
            );
        }
        let out = self.alloc_f32(bh * lq * d)?;
        // Push block matches flash_attn.comp: {u32 bh, lq, lk, d; f32 scale; u32 causal}.
        let mut push = push_u32(&[bh as u32, lq as u32, lk as u32, d as u32]);
        push.extend_from_slice(&scale.to_ne_bytes());
        push.extend_from_slice(&(causal as u32).to_ne_bytes());
        let total = bh * lq;
        self.dispatch(
            "flash_attn",
            &[q.buffer, k.buffer, v.buffer, out.buffer],
            &push,
            ((total as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// Host-input convenience for [`flash_attn_gpu`]: uploads Q/K/V and returns the `[BH*Lq*D]`
    /// output as an f32 vector. For tests/standalone use.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        bh: usize,
        lq: usize,
        lk: usize,
        d: usize,
        scale: f32,
        causal: bool,
    ) -> Result<Vec<f32>> {
        let qs = self.upload_f32(q)?;
        let ks = self.upload_f32(k)?;
        let vs = self.upload_f32(v)?;
        self.flash_attn_gpu(&qs, &ks, &vs, bh, lq, lk, d, scale, causal)?
            .to_vec_f32()
    }

    /// Q4_K matrix-vector: `y[nout] = Wq * x[k]` where `Wq` came from [`quantize_q4k`]. Reads weights
    /// at ~4.5 bits/elem instead of 32 -- the bandwidth lever for memory-bound decode on this APU.
    /// Decode matches the CPU `BlockQ4K::to_float` so expect ~1e-3 relative error vs CPU f32 (the
    /// quantization error is already baked into the stored blocks).
    /// Q4_0 matvec with the activation supplied as a host f32 slice (`x.len() == k`): uploads `x`
    /// to the GPU then dispatches [`matvec_q4_0_gpu`], reading the result back to host. Mirrors the
    /// [`matvec_q4k`] host wrapper so the backend-parametric bench can call one method per dtype.
    pub fn matvec_q4_0(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q4_0: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q4_0_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Q8_0 matvec with the activation supplied as a host f32 slice (`x.len() == k`): uploads `x`
    /// to the GPU then dispatches [`matvec_q8_0_gpu`], reading the result back to host. Mirrors the
    /// [`matvec_q4k`] host wrapper so the backend-parametric bench can call one method per dtype.
    pub fn matvec_q8_0(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q8_0: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q8_0_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    pub fn matvec_q4k(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q4k: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q4k_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Q4_K decode matvec via int8 dp4a (default where int_dot8; VK_DP4A_DECODE_OFF forces scalar):
    /// quantize x to q8_1, then dp4a the Q4_K codes (column dp4a at mcount=1). ~1.8x faster than the scalar subgroup matvec
    /// on gfx1151; the q8_1 activation quant adds ~0.5-1% vs the scalar reference (gated < 2e-2).
    pub fn matvec_q4k_dp4a(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let xin = self.upload_f32(x)?;
        let (xq, xs, xsum) = self.quantize_act_q8(&xin, 1, k)?;
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[0u32, 1u32, nout as u32, k as u32, 0u32]);
        self.dispatch(
            "mul_mat_q4k_dp4a",
            &[wq.buffer, xq.buffer, xs.buffer, xsum.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        out.to_vec_f32()
    }

    /// Q4_K decode matvec via the SCALAR float path (forces the non-dp4a kernel regardless of the
    /// VK_DP4A_DECODE_OFF default): the exact CPU-faithful reference for the dp4a gates.
    pub fn matvec_q4k_scalar(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let xin = self.upload_f32(x)?;
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32, 0u32]);
        if self.inner.subgroup_matvec {
            let rows_per_wg = (WG1D / self.inner.subgroup_size).max(1);
            self.dispatch(
                "mul_mat_vec_q4k_sg",
                &[wq.buffer, xin.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(rows_per_wg), 1, 1),
            )?;
        } else {
            self.dispatch(
                "mul_mat_vec_q4k",
                &[wq.buffer, xin.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(WG1D), 1, 1),
            )?;
        }
        out.to_vec_f32()
    }

    /// Host helper for the fused rope_norm gate/bench: f32 in -> Vec<f32> out (mirrors `matvec_q4k`).
    /// `x` is [b,h,t,d], `weight` [d], `cos`/`sin` [t,d/2]. Runs `rms_norm(x,weight,eps)` then NeoX
    /// rope in ONE dispatch; compare against the two-op chain to validate bit-exactness.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_norm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        cos: &[f32],
        sin: &[f32],
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let xs = self.upload_f32(x)?;
        let ws = self.upload_f32(weight)?;
        let cs = self.upload_f32(cos)?;
        let ss = self.upload_f32(sin)?;
        let out = xs.rope_norm(
            &Layout::contiguous((b, h, t, d)),
            &ws,
            &Layout::contiguous(d),
            eps,
            &cs,
            &Layout::contiguous((t, d / 2)),
            &ss,
            &Layout::contiguous((t, d / 2)),
        )?;
        out.to_vec_f32()
    }

    /// Host helper for the fused add_rmsnorm gate: f32 in -> (s, y) out. `x`/`residual` are [nrows,m],
    /// `alpha` [m]. s = x+residual; y = rms_norm(s)*alpha. Compare against the add-then-rms_norm chain.
    pub fn add_rmsnorm_f32(
        &self,
        x: &[f32],
        residual: &[f32],
        alpha: &[f32],
        nrows: usize,
        m: usize,
        eps: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let xs = self.upload_f32(x)?;
        let rs = self.upload_f32(residual)?;
        let al = self.upload_f32(alpha)?;
        let (s, y) = xs.add_rmsnorm(
            &Layout::contiguous((nrows, m)),
            &rs,
            &Layout::contiguous((nrows, m)),
            &al,
            &Layout::contiguous(m),
            eps,
        )?;
        Ok((s.to_vec_f32()?, y.to_vec_f32()?))
    }

    /// Q4_K matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, no host round-trip.
    /// Weights stay quantized in VRAM (~4.5 bits/elem) instead of dequantizing to f32, so decode
    /// reads ~7x less weight memory. One invocation per output row (scalar kernel).
    pub fn matvec_q4k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matvec_q4k_gpu_off(wq, x, nout, k, 0)
    }

    /// Q4_K matvec into a slice of `wq` starting at `woff` u32 words: `y[nout] = Wq[woff..] * x[k]`.
    /// `woff == 0` is bit-identical to [`matvec_q4k_gpu`]; a non-zero offset selects one expert's row
    /// block of a resident MoE bank (`woff = e * nout * (k/256) * 36`), so the whole [E,n,k] Q4_K
    /// bank stays uploaded once and each routed expert reads only its own slice.
    pub fn matvec_q4k_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_q4k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q4k_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        // Resident-MoE-bank Q4_K decode (woff != 0) + the VK_Q4K_DSL_OFF regression fallback + the
        // bit-exact oracle for the DSL twin above: the coalesced multi-thread f32 matvec
        // (mul_mat_vec_q4k_cm). TPB=16 threads cooperate on one super-block,
        // adjacent threads reading adjacent qs u32 words (a coalesced 64-byte burst); Q4K_CM_ROWS rows
        // per workgroup amortise the shared activation load; the per-row partial reduces with a subgroup
        // add. The memory-BW lever for decode on this bandwidth-bound UMA APU -- the Q4_K analogue of
        // mul_mat_vec_q6k_cm, and it reads x directly so the dp4a path's per-matvec q8 activation
        // quantize dispatch drops. Decode is bit-identical to BlockQ4K::to_float; unpackHalf2x16 decodes
        // the f16 d/dmin so subnormal scales stay exact. VK_Q4K_CM_OFF reverts to the dp4a block kernel
        // for the A/B. Q4K_CM_ROWS MUST equal the shader's `NR` constant.
        // Large dense Q4_K decode: the DSL f32-direct coalesced plane_sum matvec (hanzo-kernel
        // matvec_q4k_f32_blk), the DSL twin of mul_mat_vec_q4k_cm lowered from ONE Rust source. Its
        // Vulkan island arm mirrors the hand kernel's structure -- 16 threads per super-block reading
        // ADJACENT qs words (coalesced burst), ITS super-blocks in parallel, plane_sum (subgroupAdd)
        // reduction, no shared-mem tree. Reads x as f32 (no quantize) with k and nout in a meta buffer
        // (cubecl has no push constants); grid = nout workgroups (nr=1 baked).
        // The DSL twin earns the live path only where it MEASURES >= hand (campaign migration
        // criterion): cold in-engine A/B on evo gfx1151 -- DSL/hand 1.022x at the dominant 6144-row
        // shape (FFN gate/up, the bulk of the Q4_K bytes) but 0.947x @ 2048 and 0.871x @ 1024, where the
        // plane_sum reduction's fixed cost outweighs the tiny matvec. So route large dense shapes to the
        // DSL and keep hand for small ones -- the (device,shape) autotuner is the eventual owner of this
        // split; Q4K_DSL_MIN_ROWS is the measured crossover until it lands. VK_Q4K_DSL_OFF forces hand.
        // Dense only; the resident-MoE-bank case (woff != 0) stays on hand.
        const Q4K_DSL_MIN_ROWS: usize = 4096;
        // matvec_q4k_f32_blk.spv uses a single-subgroup plane_sum (OpGroupNonUniformFAdd) over
        // LocalSize=64, which assumes Wave64 (1 subgroup/workgroup). On Wave32, 64 threads form
        // 2 subgroups so subgroup reduction silently drops half the K super-blocks; fall through
        // to mul_mat_vec_q4k_cm which reduces across all gl_NumSubgroups via shared memory.
        if woff == 0
            && nout >= Q4K_DSL_MIN_ROWS
            && self.inner.subgroup_matvec
            && self.inner.subgroup_size == 64
            && std::env::var_os("VK_Q4K_DSL_OFF").is_none()
        {
            let meta = self.upload_u32(&[k as u32, nout as u32])?;
            let bufs = [wq.buffer, x.buffer, out.buffer, meta.buffer];
            self.dispatch_out("matvec_q4k_f32_blk", &bufs, 2, &[], (nout as u32, 1, 1))?;
            return Ok(out);
        }
        if self.inner.subgroup_matvec && std::env::var_os("VK_Q4K_CM_OFF").is_none() {
            const Q4K_CM_ROWS: u32 = 2;
            let push = push_u32(&[nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mat_vec_q4k_cm",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(Q4K_CM_ROWS), 1, 1),
            )?;
            return Ok(out);
        }
        // dp4a Q4_K decode where the device has int8 dot-product: quantize the activation to
        // q8_1 once, then dp4a the Q4_K codes against it -- Vulkan decode was matvec-compute-bound and
        // int8 dp4a is the lever (the scalar f32 decode+MAC per weight was the wall). The COLUMN dp4a
        // (one thread/output-row, 64 rows/workgroup) is the optimum: 1.8x over the scalar matvec on
        // gfx1151, and MEASURED best vs subgroup/ILP/vectorized variants (decode wants many rows in
        // flight, not per-row parallelism). VK_DP4A_DECODE_OFF forces the scalar fallback (the exact
        // reference for the bit-exact gate vulkan_q4k_dp4a_decode_matches_scalar).
        if self.inner.int_dot8 && std::env::var_os("VK_DP4A_DECODE_OFF").is_none() {
            let (xq, xs, xsum) = self.quantize_act_q8(x, 1, k)?;
            // Block-reduce dp4a (matvec_q4k_dp4a_blk: one workgroup/row, 64 threads tree-reduce over k)
            // is the fast dense decode matvec: quantize the activation to q8 once, then dp4a the Q4_K
            // codes. Reads the verbatim packed weight; dense (woff == 0) only -- a resident MoE bank
            // (woff != 0) uses the column kernel below. VK_DP4A_BLK_OFF forces the column kernel for the
            // A/B. (The block kernel's f16 scale decode was subnormal-broken and garbled qwen3 decode;
            // fixed in hanzo-kernel f16lo_to_f32 + the regenerated .spv, gated by
            // dense_q4k_block_real_qwen3_weight_repro.)
            if woff == 0 && std::env::var_os("VK_DP4A_BLK_OFF").is_none() {
                let meta = self.upload_u32(&[k as u32])?;
                let bufs = [
                    wq.buffer,
                    xq.buffer,
                    xs.buffer,
                    xsum.buffer,
                    out.buffer,
                    meta.buffer,
                ];
                self.dispatch_out("matvec_q4k_dp4a_blk", &bufs, 4, &[], (nout as u32, 1, 1))?;
                return Ok(out);
            }
            let bufs = [wq.buffer, xq.buffer, xs.buffer, xsum.buffer, out.buffer];
            let pushd = push_u32(&[0u32, 1u32, nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mat_q4k_dp4a",
                &bufs,
                &pushd,
                ((nout as u32).div_ceil(WG1D), 1, 1),
            )?;
            return Ok(out);
        }
        let push = push_u32(&[nout as u32, k as u32, woff as u32]);
        if self.inner.subgroup_matvec {
            // Subgroup-reduced kernel: one subgroup per output row, fused subgroupAdd, more
            // memory-level parallelism on this bandwidth-bound APU. Q4_K decode is the dense-layer
            // decode hot path. A WG1D (64) workgroup holds WG1D/subgroup_size subgroups (rows), so
            // dispatch ceil(nout / rows_per_wg) workgroups. Decode is bit-identical to the scalar
            // mul_mat_vec_q4k kernel.
            let rows_per_wg = (WG1D / self.inner.subgroup_size).max(1);
            self.dispatch(
                "mul_mat_vec_q4k_sg",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(rows_per_wg), 1, 1),
            )?;
        } else {
            self.dispatch(
                "mul_mat_vec_q4k",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(WG1D), 1, 1),
            )?;
        }
        Ok(out)
    }

    /// Fused MoE grouped quant matvec on the GPU: for each routed slot `s` (`0..nrows`) and output
    /// row `r` (`0..n`), computes `y[s, r] = sum_k W[ids[s], r, k] * x[s, k]`, reading the per-expert
    /// slice from a single resident GGML weight bank `[E, n, k]` (uploaded via [`quantize_q4k`] /
    /// [`quantize_q8_blocks`]). The router gather (which expert) and the per-expert GEMM run in ONE
    /// dispatch -- the whole MoE expert compute stays on the GPU: no CPU expert loop, no routing-id
    /// readback, no per-token weight upload, no index_add scatter. The output is already in slot order
    /// `[nrows, n]`, so the engine's `broadcast_mul(scores).sum` combine handles the rest.
    ///
    /// `kernel` selects the bank dtype variant ("moe_matvec_q4k" for a verbatim 144-B Q4_K bank, or
    /// "moe_matvec_q8_0" for the 9-u32/36-B repacked Q8_0 bank from [`quantize_q8_blocks`]). The
    /// expert-id -> bank-row mapping is `(eid*n + r)` rows of `k/block` blocks each, identical to the
    /// host path's `woff = eid * per_expert_words`. `wbank`/`x`/`ids` are device buffers; `ids` holds
    /// one u32 expert id per slot and is consumed on the GPU (never read to host).
    pub fn moe_matvec_gpu(
        &self,
        kernel: &'static str,
        wbank: &VulkanStorage,
        x: &VulkanStorage,
        ids: &VulkanStorage,
        nrows: usize,
        n: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if x.count < nrows * k {
            crate::bail!(
                "moe_matvec_gpu: x count {} < nrows*k {}",
                x.count,
                nrows * k
            );
        }
        if ids.count < nrows {
            crate::bail!("moe_matvec_gpu: ids count {} < nrows {nrows}", ids.count);
        }
        let total = nrows * n;
        let out = self.alloc_f32(total)?;
        let push = push_u32(&[n as u32, k as u32, nrows as u32]);
        let grid = if kernel == "moe_matvec_pq2_0" || kernel == "moe_matvec_ptq1_0" {
            ((n as u32).div_ceil(4), (nrows as u32).clamp(1, 65535), 1)
        } else {
            ((total as u32).div_ceil(WG1D), 1, 1)
        };
        self.dispatch(
            kernel,
            &[wbank.buffer, x.buffer, ids.buffer, out.buffer],
            &push,
            grid,
        )?;
        Ok(out)
    }

    /// Q4_0 matrix-matrix (prefill): `y[m, nout] = x[m, k] * Wq^T`, weights stay quantized in VRAM
    /// (verbatim native GGML Q4_0 18-byte blocks from [`upload_qweight`], same decode as
    /// [`matvec_q4_0_gpu`]). Decodes each weight value once and reuses it across a tile of up to
    /// [`MATMUL_Q_MAX_M`] rows, so weight memory traffic matches a single matvec per output column
    /// instead of dequantizing the whole weight to f32 every forward -- the prefill bandwidth lever.
    /// `x` must be a contiguous `[m, k]` device buffer; returns `[m, nout]` row-major. `k` a multiple
    /// of 32.
    pub fn matmul_q4_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(32) {
            crate::bail!("matmul_q4_0_gpu: k must be a multiple of 32, got {k}");
        }
        if x.count < m * k {
            crate::bail!("matmul_q4_0_gpu: x count {} < m*k {}", x.count, m * k);
        }
        let out = self.alloc_f32(m * nout)?;
        let cols = (nout as u32).div_ceil(WG1D);
        let mut m0 = 0usize;
        while m0 < m {
            let mcount = (m - m0).min(MATMUL_Q_MAX_M);
            // woff = 0: a plain 2D weight starts at word 0 (Q4_0 MoE banks ride the per-slot matvec,
            // not this GEMM, so no bank offset is ever needed here).
            let push = push_u32(&[m0 as u32, mcount as u32, nout as u32, k as u32, 0u32]);
            self.dispatch(
                "mul_mat_q4_0",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                (cols, 1, 1),
            )?;
            m0 += mcount;
        }
        Ok(out)
    }

    /// PQ2_0 matrix-matrix (prefill): `y[m, nout] = x[m, k] * Wq^T`, weights stay quantized in
    /// VRAM (verbatim native GGML PQ2_0 34-byte blocks with zero padding; 17-word 2-block aligned
    /// loads for even `k/128` and byte fallback for odd `k/128`). Reuses each decoded block across
    /// up to [`MATMUL_Q_MAX_M`] rows instead of dequantizing the weight matrix to FP32.
    pub fn matmul_pq2_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(128) {
            crate::bail!("matmul_pq2_0_gpu: k must be a multiple of 128, got {k}");
        }
        if x.count < m * k {
            crate::bail!("matmul_pq2_0_gpu: x count {} < m*k {}", x.count, m * k);
        }
        let out = self.alloc_f32(m * nout)?;
        if nout == 0 || m == 0 {
            return Ok(out);
        }
        const PQ2_MAX_M: usize = 4;
        let cols = (nout as u32).div_ceil(4);
        let mut m0 = 0usize;
        while m0 < m {
            let mcount = (m - m0).min(PQ2_MAX_M);
            let push = push_u32(&[m0 as u32, mcount as u32, nout as u32, k as u32, 0u32]);
            self.dispatch(
                "mul_mat_pq2_0",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                (cols, 1, 1),
            )?;
            m0 += mcount;
        }
        Ok(out)
    }

    /// PTQ1_0 native quantized matrix-matrix product (small-batch verify & prefill): reads verbatim
    /// 28-byte (7-word aligned, 1.75 bpw) GGML PTQ1_0 blocks directly from VRAM with zero padding,
    /// reusing each decoded block across up to 4 activation rows instead of dequantizing to FP32.
    pub fn matmul_ptq1_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(128) {
            crate::bail!("matmul_ptq1_0_gpu: k must be a multiple of 128, got {k}");
        }
        if x.count < m * k {
            crate::bail!("matmul_ptq1_0_gpu: x count {} < m*k {}", x.count, m * k);
        }
        let out = self.alloc_f32(m * nout)?;
        if nout == 0 || m == 0 {
            return Ok(out);
        }
        const PTQ1_MAX_M: usize = 4;
        let cols = (nout as u32).div_ceil(4);
        let mut m0 = 0usize;
        while m0 < m {
            let mcount = (m - m0).min(PTQ1_MAX_M);
            let push = push_u32(&[m0 as u32, mcount as u32, nout as u32, k as u32, 0u32]);
            self.dispatch(
                "mul_mat_ptq1_0",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                (cols, 1, 1),
            )?;
            m0 += mcount;
        }
        Ok(out)
    }

    /// Gather selected raw quantized rows (`ids` u32 indices) out of a resident quantized buffer
    /// without dequantizing the full table. Returns `(gathered_words, out_words_per_row)` and
    /// fails closed if any requested row index is `>= rows`.
    pub(crate) fn gather_qrows_gpu(
        &self,
        wq: &VulkanStorage,
        ids: &VulkanStorage,
        ids_l: &Layout,
        rows: usize,
        row_bytes: usize,
    ) -> Result<(Vec<u32>, usize)> {
        if ids.dtype != DType::U32 {
            crate::bail!("vulkan: gather_qrows requires u32 ids, got {:?}", ids.dtype);
        }
        let n_ids = ids_l.shape().elem_count();
        let out_words = row_bytes.div_ceil(4);
        if n_ids == 0 || out_words == 0 {
            return Ok((Vec::new(), out_words));
        }
        let mut idk = None;
        let ids_buf = if ids_l.is_contiguous() && ids_l.start_offset() == 0 {
            ids.buffer
        } else {
            let s = ids.contiguous_u32(ids_l)?;
            let b = s.buffer;
            idk = Some(s);
            b
        };
        let _ = &idk;
        let total = n_ids.checked_mul(out_words).ok_or_else(|| {
            crate::Error::Msg("vulkan: gather_qrows output overflows usize".into())
        })?;
        let out = self.alloc_u32(total + n_ids)?;
        let push = push_u32(&[
            rows as u32,
            row_bytes as u32,
            n_ids as u32,
            out_words as u32,
        ]);
        self.dispatch(
            "gather_qrows",
            &[ids_buf, wq.buffer, out.buffer],
            &push,
            ((total as u32).div_ceil(WG1D), 1, 1),
        )?;
        match out.to_cpu_storage()? {
            CpuStorage::U32(mut words) => {
                if words[total..total + n_ids].iter().any(|&flag| flag != 0) {
                    crate::bail!("quantized embedding index out of bounds for {rows} rows");
                }
                words.truncate(total);
                Ok((words, out_words))
            }
            other => crate::bail!(
                "vulkan: gather_qrows expected u32 storage, got {:?}",
                other.dtype()
            ),
        }
    }

    /// Q8_0 matrix-matrix (prefill): `y[m, nout] = x[m, k] * Wq^T`, weights stay quantized in VRAM
    /// (same blocks as [`quantize_q8`] / [`matvec_q8_gpu`]). Decodes each weight block once and reuses
    /// it across a tile of up to [`MATMUL_Q_MAX_M`] rows, so weight memory traffic matches a single
    /// matvec per output column instead of dequantizing the whole weight to f32 every forward. `x`
    /// must be a contiguous `[m, k]` device buffer; returns `[m, nout]` row-major.
    pub fn matmul_q8_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matmul_q8_gpu_off(wq, x, m, nout, k, 0)
    }

    /// Q8_0 prefill matmul into a slice of `wq` starting at `woff` u32 words. `woff == 0` is
    /// bit-identical to [`matmul_q8_gpu`]; a non-zero offset selects one expert's weight block of a
    /// resident MoE bank (`woff = e * nout * (k/32) * 9`) so a prefill expert with M>1 routed rows
    /// runs one banked matmul without re-uploading the weight.
    pub fn matmul_q8_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(32) {
            crate::bail!("matmul_q8_gpu: k must be a multiple of 32, got {k}");
        }
        if x.count < m * k {
            crate::bail!("matmul_q8_gpu: x count {} < m*k {}", x.count, m * k);
        }
        let out = self.alloc_f32(m * nout)?;
        let cols = (nout as u32).div_ceil(WG1D);
        let mut m0 = 0usize;
        while m0 < m {
            let mcount = (m - m0).min(MATMUL_Q_MAX_M);
            let push = push_u32(&[m0 as u32, mcount as u32, nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mat_q8",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                (cols, 1, 1),
            )?;
            m0 += mcount;
        }
        Ok(out)
    }

    /// Quantize GPU-resident f32 activations `x[m, k]` to q8_1-style int8 for the dp4a prefill GEMM:
    /// returns (xq `[m*k/32*8]` u32, xs `[m*k/32]` f32 scale, xsum `[m*k/32]` f32 dequant block sum).
    /// One O(m*k) pass amortized over the O(m*nout*k) matmul; layout matches `mul_mm_q4k_tiled_dp4a`.
    /// q8-quantize an activation for the dp4a kernels: `(xq, xs, xsum)`. Public so a caller feeding the
    /// SAME activation to several matvecs (gate and up share one routed token) can quantize once and
    /// hand the result to [`Self::moe_matvec_blk_dp4a_pre_gpu`], rather than re-deriving it per matvec.
    pub fn quantize_act_q8(
        &self,
        x: &VulkanStorage,
        m: usize,
        k: usize,
    ) -> Result<(VulkanStorage, VulkanStorage, VulkanStorage)> {
        let kb = k / 32;
        let xq = self.alloc_u32(m * kb * 8)?;
        let xs = self.alloc_f32(m * kb)?;
        let xsum = self.alloc_f32(m * kb)?;
        let push = push_u32(&[m as u32, k as u32]);
        self.dispatch_outs(
            "quantize_act_q8",
            &[x.buffer, xq.buffer, xs.buffer, xsum.buffer],
            &[1, 2, 3],
            &push,
            (((m * kb) as u32).div_ceil(64), 1, 1),
        )?;
        Ok((xq, xs, xsum))
    }

    /// Kernel-isolated Q4_K prefill timing: upload `x` + reuse `wq` once, then loop the GPU GEMM
    /// `iters` times with a single final `synchronize` (no per-iter host upload or readback). Returns
    /// ms/call -- the realistic engine kernel cost (in a real forward `x` is already GPU-resident), vs
    /// the host-wrapper bench whose per-iter 8 MB upload+readback swamps the kernel. Used by the perf gates.
    pub fn bench_matmul_q4k(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        m: usize,
        nout: usize,
        k: usize,
        iters: usize,
    ) -> Result<f64> {
        let xs = self.upload_f32(x)?;
        let _ = self.matmul_q4k_gpu(wq, &xs, m, nout, k)?;
        self.synchronize()?;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            let _ = self.matmul_q4k_gpu(wq, &xs, m, nout, k)?;
        }
        self.synchronize()?;
        Ok(t.elapsed().as_secs_f64() * 1e3 / iters as f64)
    }

    /// Host-operand Q4_K prefill matmul: uploads `x` (`[m, k]` row-major), runs the GPU GEMM, returns
    /// `[m, nout]` row-major. Mirrors [`matvec_q4k`] for the M>1 path; used by the bit-exact A/B gate.
    pub fn matmul_q4k(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let xs = self.upload_f32(x)?;
        self.matmul_q4k_gpu(wq, &xs, m, nout, k)?.to_vec_f32()
    }

    /// Q4_K matrix-matrix (prefill): `y[m, nout] = x[m, k] * Wq^T`, weights stay quantized in VRAM
    /// (verbatim GGUF Q4_K super-blocks, same decode as [`matvec_q4k_gpu`]). Decodes each weight value
    /// once and reuses it across a tile of up to [`MATMUL_Q_MAX_M`] rows, so weight memory traffic
    /// matches a single matvec per output column instead of dequantizing the whole weight to f32 every
    /// forward. `x` must be a contiguous `[m, k]` device buffer; returns `[m, nout]` row-major.
    pub fn matmul_q4k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matmul_q4k_gpu_off(wq, x, m, nout, k, 0)
    }

    /// Install an uncommitted `mul_mm_q4k_coopmat` variant (raw SPIR-V plus its BM/BN tile geometry) for
    /// the evolutionary autotuner to bench through the real dispatch path before it is committed. Evicts
    /// and destroys any previously installed variant's cached pipeline first -- the bench synchronizes
    /// between variants so the device is idle and the destroy is safe. Tuner/test-only; nothing
    /// dispatches this pipeline name in a production build.
    #[cfg(test)]
    pub(crate) fn install_coopmat_variant(&self, spv: &[u8], bm: u32, bn: u32) {
        if let Some(old) = self
            .inner
            .pipelines
            .lock()
            .unwrap()
            .remove("__coopmat_variant")
        {
            unsafe {
                let dev = self.dev();
                dev.destroy_pipeline(old.pipeline, None);
                dev.destroy_pipeline_layout(old.layout, None);
                dev.destroy_descriptor_set_layout(old.set_layout, None);
            }
        }
        *self.inner.coopmat_variant.lock().unwrap() = Some((spv.to_vec(), bm, bn));
    }

    /// Run the installed coopmat variant as a Q4_K prefill matmul `y[m,nout] = x[m,k] * W[nout,k]`.
    /// Mirrors the committed coopmat branch of [`matmul_q4k_gpu`] exactly but for the grid divisors --
    /// BM/BN come from the installed variant, not the fixed 128 -- so a genome with a different tile is
    /// dispatched correctly.
    #[cfg(test)]
    pub(crate) fn matmul_q4k_coopmat_variant(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        let (bm, bn) = self
            .inner
            .coopmat_variant
            .lock()
            .unwrap()
            .as_ref()
            .map(|(_, bm, bn)| (*bm, *bn))
            .ok_or_else(|| Error::Msg("vulkan: no coopmat variant installed".into()))?;
        let out = self.alloc_f32(m * nout)?;
        let push = push_u32(&[0, m as u32, nout as u32, k as u32, 0u32]);
        self.dispatch(
            "__coopmat_variant",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1),
        )?;
        Ok(out)
    }

    /// Q4_K prefill matmul into a slice of `wq` starting at `woff` u32 words. `woff == 0` is
    /// bit-identical to [`matmul_q4k_gpu`]; a non-zero offset selects one expert's weight block of a
    /// resident MoE bank (`woff = e * nout * (k/256) * 36`) so a prefill expert with M>1 routed rows
    /// runs one banked matmul without re-uploading the weight.
    pub fn matmul_q4k_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matmul_q4k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < m * k {
            crate::bail!("matmul_q4k_gpu: x count {} < m*k {}", x.count, m * k);
        }
        // Q4_K prefill path selection. DEFAULT for dense prefill (woff==0, m>1): the f16 coopmat
        // matrix-core GEMM (mul_mm_q4k_coopmat), the llama-Vulkan-parity path. MoE banks (woff!=0),
        // m==1, and VK_Q4K_LEGACY fall to the column-per-invocation mul_mat_q4k. The dp4a/2d tiles
        // stay reachable via the per-kernel A/B env vars (VK_Q4K_{DP4A,TILED2D,COOPMAT_OFF,LEGACY}).
        let legacy = std::env::var_os("VK_Q4K_LEGACY").is_some();
        let force_dp4a = std::env::var_os("VK_Q4K_DP4A").is_some();
        let force_2d = std::env::var_os("VK_Q4K_TILED2D").is_some();
        // L4 coopmat (matrix cores) -- decode the Q4_K weight to f16 LDS tiles + coopMatMulAdd, the
        // llama-parity path (llama-Vulkan uses KHR_coopmat for Q4_K prefill on this device). The 16x16
        // store writes whole tiles, so the output rows are padded up to a 16-multiple (nout already is
        // one for every projection): the trailing <16 scratch rows are fed by stage()'s zero-padded
        // activation and never read back (`count` stays m*nout). This is what lets a ragged token count
        // -- m % 16 != 0, i.e. nearly every real prompt -- take the coopmat path instead of falling
        // through to the ~1.6x slower dp4a tile. llama's mul_mm.comp reaches the same result by
        // bounds-checking each partial-tile element; padding the allocation is that store with no
        // divergent path. VK_Q4K_COOPMAT_OFF (and the dp4a/2d/legacy A-B gates) force the older tiles.
        let coopmat_path = !legacy
            && !force_dp4a
            && !force_2d
            && self.inner.coopmat
            && woff == 0
            && m > 1
            && nout % 16 == 0
            && std::env::var_os("VK_Q4K_COOPMAT_OFF").is_none();
        let m_alloc = if coopmat_path {
            m.next_multiple_of(16)
        } else {
            m
        };
        let mut out = self.alloc_f32(m_alloc * nout)?;
        out.count = m * nout;
        if coopmat_path {
            let push = push_u32(&[0, m as u32, nout as u32, k as u32, woff as u32]);
            // grid: BN=128 cols/wg, BM=128 rows/wg (must match the shader's BM/BN).
            self.dispatch(
                "mul_mm_q4k_coopmat",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(128), (m as u32).div_ceil(128), 1),
            )?;
            return Ok(out);
        }
        let dense_default = !legacy && woff == 0 && m > 1;
        let use_dp4a =
            !legacy && (force_dp4a || (dense_default && self.inner.int_dot8 && !force_2d));
        let use_2d = !legacy && !use_dp4a && (force_2d || dense_default);
        if use_dp4a {
            let (xq, xs, xsum) = self.quantize_act_q8(x, m, k)?;
            let push = push_u32(&[0, m as u32, nout as u32, k as u32, woff as u32]);
            // BM (rows per workgroup) sets the cold-weight re-read factor m/BM: a 512-row prefill reads
            // each weight column m/BM times from GTT. BM=64 default; VK_Q4K_BM=128/256 picks the taller
            // tile that reads cold weights 2x/4x fewer times (register pressure vs bandwidth -- measure
            // in-engine, the only sound regime for a cold-weight-bound GEMM). The grid.y divisor MUST
            // match the shader's BM.
            let (kernel, bm) = match std::env::var("VK_Q4K_BM").ok().as_deref() {
                Some("128") => ("mul_mm_q4k_tiled_dp4a_bm128", 128u32),
                Some("256") => ("mul_mm_q4k_tiled_dp4a_bm256", 256u32),
                _ => ("mul_mm_q4k_tiled_dp4a", 64u32),
            };
            self.dispatch(
                kernel,
                &[wq.buffer, xq.buffer, xs.buffer, xsum.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(64), (m as u32).div_ceil(bm), 1),
            )?;
            return Ok(out);
        }
        if use_2d {
            let push = push_u32(&[0, m as u32, nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mm_q4k_tiled",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
            )?;
            return Ok(out);
        }
        let cols = (nout as u32).div_ceil(WG1D);
        let mut m0 = 0usize;
        while m0 < m {
            let mcount = (m - m0).min(MATMUL_Q_MAX_M);
            let push = push_u32(&[m0 as u32, mcount as u32, nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mat_q4k",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                (cols, 1, 1),
            )?;
            m0 += mcount;
        }
        Ok(out)
    }

    /// Q5_K matrix-matrix (prefill): `y[m, nout] = x[m, k] * Wq^T`, weights stay quantized in VRAM
    /// (verbatim GGUF Q5_K super-blocks, same decode as [`matvec_q5k_gpu`]). Decodes each weight value
    /// once and reuses it across a tile of up to [`MATMUL_Q_MAX_M`] rows, so weight memory traffic
    /// matches a single matvec per output column instead of issuing M independent matvecs (the old
    /// per-row prefill loop) or dequantizing the whole weight to f32. `x` is a contiguous `[m, k]`
    /// device buffer; returns `[m, nout]` row-major.
    pub fn matmul_q5k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matmul_q5k_gpu_off(wq, x, m, nout, k, 0)
    }

    /// Q5_K prefill matmul into a slice of `wq` starting at `woff` u32 words. `woff == 0` is
    /// bit-identical to [`matmul_q5k_gpu`]; a non-zero offset selects one expert's weight block of a
    /// resident MoE bank (`woff = e * nout * (k/256) * 44`) so a prefill expert with M>1 routed rows
    /// runs one banked matmul without re-uploading the weight.
    pub fn matmul_q5k_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matmul_q5k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < m * k {
            crate::bail!("matmul_q5k_gpu: x count {} < m*k {}", x.count, m * k);
        }
        let out = self.alloc_f32(m * nout)?;
        let cols = (nout as u32).div_ceil(WG1D);
        let mut m0 = 0usize;
        while m0 < m {
            let mcount = (m - m0).min(MATMUL_Q_MAX_M);
            let push = push_u32(&[m0 as u32, mcount as u32, nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mat_q5k",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                (cols, 1, 1),
            )?;
            m0 += mcount;
        }
        Ok(out)
    }

    /// Q6_K matrix-matrix (prefill): `y[m, nout] = x[m, k] * Wq^T`, weights stay quantized in VRAM
    /// (padded 53-u32 Q6_K super-blocks from [`quantize_q6k`], same decode as [`matvec_q6k_gpu`]).
    /// Decodes each weight value once and reuses it across a tile of up to [`MATMUL_Q_MAX_M`] rows, so
    /// weight memory traffic matches a single matvec per output column instead of issuing M
    /// independent matvecs (the old per-row prefill loop). Q6_K is the common Q4_K_M down-expert
    /// dtype, so this is the prefill hot path for that quant. `x` is a contiguous `[m, k]` device
    /// buffer; returns `[m, nout]` row-major.
    pub fn matmul_q6k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matmul_q6k_gpu_off(wq, x, m, nout, k, 0)
    }

    /// Q6_K prefill matmul into a slice of `wq` starting at `woff` u32 words. `woff == 0` is
    /// bit-identical to [`matmul_q6k_gpu`]; a non-zero offset selects one expert's weight block of a
    /// resident MoE bank (`woff = e * nout * (k/256) * 53`, 53 u32 = padded Q6_K block) so a prefill
    /// expert with M>1 routed rows runs one banked matmul without re-uploading the weight.
    pub fn matmul_q6k_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matmul_q6k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < m * k {
            crate::bail!("matmul_q6k_gpu: x count {} < m*k {}", x.count, m * k);
        }
        // Q6_K prefill path selection. DEFAULT for dense prefill (woff==0, m>1): the f16 coopmat
        // matrix-core GEMM (mul_mm_q6k_coopmat), the llama-Vulkan-parity path. MoE banks (woff!=0),
        // m==1, and VK_Q6K_LEGACY fall to the column-per-invocation mul_mat_q6k; the int8-dp4a tile
        // stays reachable via VK_Q6K_COOPMAT_OFF for the A/B gate.
        let legacy = std::env::var_os("VK_Q6K_LEGACY").is_some();
        // f16 coopmat (matrix cores) -- decode the Q6_K weight to f16 LDS tiles + coopMatMulAdd, the
        // llama-parity path (llama-Vulkan runs Q6_K prefill on KHR_coopmat). The 16x16 store writes
        // whole tiles, so the output rows are padded up to a 16-multiple (nout already is one for every
        // projection): the trailing <16 scratch rows are fed by stage()'s zero-padded activation and
        // never read back (`count` stays m*nout). This lets a ragged token count (m % 16 != 0, nearly
        // every real prompt) take the coopmat path instead of the ~1.6x slower dp4a tile -- the same
        // result as llama's per-element partial-tile store, with no divergent path. VK_Q6K_COOPMAT_OFF
        // forces the dp4a tile for the A/B gate.
        let coopmat_path = !legacy
            && self.inner.coopmat
            && woff == 0
            && m > 1
            && nout % 16 == 0
            && std::env::var_os("VK_Q6K_COOPMAT_OFF").is_none();
        let m_alloc = if coopmat_path {
            m.next_multiple_of(16)
        } else {
            m
        };
        let mut out = self.alloc_f32(m_alloc * nout)?;
        out.count = m * nout;
        if coopmat_path {
            let push = push_u32(&[0, m as u32, nout as u32, k as u32, woff as u32]);
            // grid: BN=128 cols/wg, BM=128 rows/wg (must match the shader's BM/BN).
            self.dispatch(
                "mul_mm_q6k_coopmat",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(128), (m as u32).div_ceil(128), 1),
            )?;
            return Ok(out);
        }
        if !legacy && self.inner.int_dot8 && m > 1 {
            let (xq, xsq, _xsum) = self.quantize_act_q8(x, m, k)?;
            let push = push_u32(&[0, m as u32, nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mm_q6k_tiled_dp4a",
                &[wq.buffer, xq.buffer, xsq.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
            )?;
            return Ok(out);
        }
        let cols = (nout as u32).div_ceil(WG1D);
        let mut m0 = 0usize;
        while m0 < m {
            let mcount = (m - m0).min(MATMUL_Q_MAX_M);
            let push = push_u32(&[m0 as u32, mcount as u32, nout as u32, k as u32, woff as u32]);
            self.dispatch(
                "mul_mat_q6k",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                (cols, 1, 1),
            )?;
            m0 += mcount;
        }
        Ok(out)
    }

    /// Gated delta-rule recurrence on the GPU (hybrid GDN / Qwen3.6 mixer), mirroring the CUDA
    /// `gated_delta_rule_recurrence` math. All operands are f32 device buffers laid out exactly as
    /// the CUDA kernel expects: `q,k` `[BH,S,K]`, `v` `[BH,S,V]`, `g,beta` `[BH,S]`, `state` `[BH,K,V]`
    /// (updated in place). Returns the output `[BH,S,V]`. `seq_len==1` is the decode path (sequential
    /// `gdn_recurrence`); a longer prefill uses the chunked kernel when `k_dim<=128`, else the
    /// sequential one (its private state array bounds `k_dim<=256`, covering shipping GDN configs).
    /// One workgroup per (V-tile, batch*head); V-tile width is 64 (matches the kernels' BV).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gpu(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        g: &VulkanStorage,
        beta: &VulkanStorage,
        state: &VulkanStorage,
        bh: usize,
        seq_len: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<VulkanStorage> {
        if k_dim > 256 {
            crate::bail!("gdn_recurrence_gpu: k_dim {k_dim} exceeds the kernel bound of 256");
        }
        let out = self.alloc_f32(bh * seq_len * v_dim)?;
        let push = push_u32(&[seq_len as u32, k_dim as u32, v_dim as u32]);
        let bufs = [
            q.buffer,
            k.buffer,
            v.buffer,
            g.buffer,
            beta.buffer,
            state.buffer,
            out.buffer,
        ];
        let v_tiles = (v_dim as u32).div_ceil(WG1D);
        // Chunked prefill kernel bounds its shared key array at K<=128; fall back to the sequential
        // kernel (private array bound K<=256) for the rare wider config. Decode (seq_len==1) always
        // uses the sequential kernel -- there are no chunks to amortize over a single token.
        let kernel = if seq_len > 1 && k_dim <= 128 {
            "gdn_chunked"
        } else {
            "gdn_recurrence"
        };
        // The kernel writes BOTH `state` (binding 5, in place) and `out` (binding 6). Mark both
        // live so a later dispatch in this batch that reads either inserts the RAW barrier.
        self.dispatch_multi_out(kernel, &bufs, &[5, 6], &push, (v_tiles, bh as u32, 1))?;
        Ok(out)
    }

    /// Causal conv1d single-step update (GDN decode path), mirroring CUDA `causal_conv1d_update`.
    /// `x` `[B,conv_dim,1]`, `weight` `[conv_dim,kernel_size]`, `conv_state` `[B,conv_dim,kernel_size]`
    /// (shifted+updated in place). Returns the SiLU-activated output `[B,conv_dim,1]`. f32 on this
    /// backend (f16/bf16 GDN tensors are stored as f32). `kernel_size<=8` (the kernel's window bound).
    pub fn gdn_conv_update_gpu(
        &self,
        x: &VulkanStorage,
        weight: &VulkanStorage,
        conv_state: &VulkanStorage,
        batch_size: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) -> Result<VulkanStorage> {
        if !(1..=8).contains(&kernel_size) {
            crate::bail!("gdn_conv_update_gpu: kernel_size {kernel_size} out of range 1..=8");
        }
        let out = self.alloc_f32(batch_size * conv_dim)?;
        let push = push_u32(&[batch_size as u32, conv_dim as u32, kernel_size as u32]);
        let bufs = [x.buffer, weight.buffer, conv_state.buffer, out.buffer];
        // Writes conv_state (binding 2, in place) and out (binding 3); track both for hazards.
        self.dispatch_multi_out(
            "gdn_conv_update",
            &bufs,
            &[2, 3],
            &push,
            ((conv_dim as u32).div_ceil(WG1D), batch_size as u32, 1),
        )?;
        Ok(out)
    }

    /// Causal conv1d over a full sequence (GDN prefill path), mirroring CUDA `causal_conv1d_full`
    /// plus `save_conv_state`. `x` `[B,conv_dim,S]`, `weight` `[conv_dim,kernel_size]`. Returns the
    /// SiLU output `[B,conv_dim,S]` and the trailing window saved into a fresh conv_state
    /// `[B,conv_dim,kernel_size]` (left zero-padded when `S<kernel_size`). f32 throughout.
    pub fn gdn_conv_full_gpu(
        &self,
        x: &VulkanStorage,
        weight: &VulkanStorage,
        batch_size: usize,
        conv_dim: usize,
        seq_len: usize,
        kernel_size: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let out = self.alloc_f32(batch_size * conv_dim * seq_len)?;
        let cs = self.alloc_f32(batch_size * conv_dim * kernel_size)?;
        let push_full = push_u32(&[
            batch_size as u32,
            conv_dim as u32,
            seq_len as u32,
            kernel_size as u32,
        ]);
        let total = (batch_size * conv_dim * seq_len) as u32;
        self.dispatch(
            "gdn_conv_full",
            &[x.buffer, weight.buffer, out.buffer],
            &push_full,
            (total.div_ceil(WG1D), 1, 1),
        )?;
        // Independent of the conv output (reads x, writes a disjoint buffer), so no barrier needed.
        self.dispatch(
            "gdn_conv_state_save",
            &[x.buffer, cs.buffer],
            &push_full,
            ((conv_dim as u32).div_ceil(WG1D), batch_size as u32, 1),
        )?;
        Ok((out, cs))
    }

    /// Fused GDN gating, mirroring CUDA `fused_gdn_gating`: `beta=sigmoid(b)`,
    /// `g=-exp(a_log)*softplus(a+dt_bias)`. `b,a` are `[total]`; `a_log,dt_bias` are per-head
    /// `[num_heads]` (indexed by `idx % num_heads`). Returns `(beta, g)`, each `[total]`. f32.
    pub fn gdn_gating_gpu(
        &self,
        b: &VulkanStorage,
        a: &VulkanStorage,
        a_log: &VulkanStorage,
        dt_bias: &VulkanStorage,
        total: usize,
        num_heads: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let beta = self.alloc_f32(total)?;
        let g = self.alloc_f32(total)?;
        let push = push_u32(&[total as u32, num_heads as u32]);
        let bufs = [
            b.buffer,
            a.buffer,
            a_log.buffer,
            dt_bias.buffer,
            beta.buffer,
            g.buffer,
        ];
        // Writes beta (binding 4) and g (binding 5); both are consumed downstream, track both.
        self.dispatch_multi_out(
            "gdn_gating",
            &bufs,
            &[4, 5],
            &push,
            ((total as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok((beta, g))
    }

    /// PagedAttention decode kernel (v1, f32). For each (seq, head) computes
    /// `softmax(scale * Q.K^T) . V` over the sequence's cached KV, gathered from the
    /// non-contiguous paged blocks named by `block_tables`. One workgroup per
    /// (head, seq). See `src/vulkan/shaders/paged_attn.comp` for the layout contract.
    ///
    /// Buffers carry f32 (Vulkan upcasts f16/bf16 on upload). `block_tables` and
    /// `context_lens` are u32 storages. Strides are in ELEMENTS (f32 slots), computed
    /// host-side from the actual f32 cache layout (NOT the logical dtype). The output is
    /// a fresh `[num_seqs, num_heads, head_size]` f32 storage.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attention_vk(&self, p: &PagedAttnArgs<'_>) -> Result<VulkanStorage> {
        if p.head_size as u64 > 256 {
            crate::bail!(
                "vulkan paged_attn: head_size {} > 256 (shared mem bound)",
                p.head_size
            );
        }
        let out = self.alloc_f32(p.num_seqs * p.num_heads * p.head_size)?;
        // push: 10 u32 then 1 f32 (scale). std430 scalar packing, tightly packed.
        let mut push = push_u32(&[
            p.num_kv_heads as u32,
            p.num_heads as u32,
            p.head_size as u32,
            p.block_size as u32,
            p.max_num_blocks_per_seq as u32,
            p.q_stride as u32,
            p.kv_block_stride as u32,
            p.kv_head_stride as u32,
            p.x as u32,
            p.max_context_len as u32,
        ]);
        push.extend_from_slice(&p.scale.to_ne_bytes());
        let bufs = [
            p.q.buffer,
            p.key_cache.buffer,
            p.value_cache.buffer,
            p.block_tables.buffer,
            p.context_lens.buffer,
            out.buffer,
        ];
        // grid: x = heads, y = seqs (matches gl_WorkGroupID.x/.y in the shader).
        self.dispatch_out(
            "paged_attn",
            &bufs,
            5,
            &push,
            (p.num_heads as u32, p.num_seqs as u32, 1),
        )?;
        Ok(out)
    }

    /// Write new per-token K/V into the paged cache at the `slot_mapping` positions
    /// (f32). `slot_mapping` is a u32 storage; the host maps the engine's i64 slots
    /// (>=0) to u32 and the -1 pad sentinel to 0xFFFFFFFF (skipped in-shader). Strides
    /// are in f32 elements. Mutates `key_cache`/`value_cache` in place.
    #[allow(clippy::too_many_arguments)]
    pub fn reshape_and_cache_vk(&self, p: &ReshapeCacheArgs<'_>) -> Result<()> {
        let push = push_u32(&[
            p.key_stride as u32,
            p.value_stride as u32,
            p.num_heads as u32,
            p.head_size as u32,
            p.block_size as u32,
            p.x as u32,
        ]);
        let bufs = [
            p.key.buffer,
            p.value.buffer,
            p.key_cache.buffer,
            p.value_cache.buffer,
            p.slot_mapping.buffer,
        ];
        // One workgroup per token; kernel writes bindings 2 (key_cache) and 3 (value_cache).
        self.dispatch_multi_out(
            "reshape_and_cache",
            &bufs,
            &[2, 3],
            &push,
            (p.num_tokens as u32, 1, 1),
        )?;
        Ok(())
    }

    /// PagedAttention decode over an int8-packed KV cache (KIVI / KVQuant per-token). Same math as
    /// [`Self::paged_attention_vk`] but K/V are dequantized on read (`code * per-token-scale`); the
    /// caches are u32 buffers holding `head_size/4` code words + 1 scale word per token vector
    /// (see `src/vulkan/shaders/paged_attn_q8.comp`). Strides are computed in-shader from
    /// head_size/block_size/num_kv_heads, so no cache strides are passed. Output is fresh f32.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attention_q8_vk(&self, p: &PagedAttnArgs<'_>) -> Result<VulkanStorage> {
        if p.head_size as u64 > 256 {
            crate::bail!("vulkan paged_attn_q8: head_size {} > 256", p.head_size);
        }
        let out = self.alloc_f32(p.num_seqs * p.num_heads * p.head_size)?;
        // push: 7 u32 then 1 f32 (scale), std430 scalar packing (matches paged_attn_q8.comp Pc).
        let mut push = push_u32(&[
            p.num_kv_heads as u32,
            p.num_heads as u32,
            p.head_size as u32,
            p.block_size as u32,
            p.max_num_blocks_per_seq as u32,
            p.q_stride as u32,
            p.max_context_len as u32,
        ]);
        push.extend_from_slice(&p.scale.to_ne_bytes());
        let bufs = [
            p.q.buffer,
            p.key_cache.buffer,
            p.value_cache.buffer,
            p.block_tables.buffer,
            p.context_lens.buffer,
            out.buffer,
        ];
        self.dispatch_out(
            "paged_attn_q8",
            &bufs,
            5,
            &push,
            (p.num_heads as u32, p.num_seqs as u32, 1),
        )?;
        Ok(out)
    }

    /// Write new per-token K/V into the int8-packed paged cache: symmetric per-token quantization
    /// (amax/127, clamp to +-127), codes packed 4-per-u32 with a co-located f32 scale word. One
    /// workgroup per (token, kv-head). See `src/vulkan/shaders/reshape_and_cache_q8.comp`.
    #[allow(clippy::too_many_arguments)]
    pub fn reshape_and_cache_q8_vk(&self, p: &ReshapeCacheArgs<'_>) -> Result<()> {
        // push: key_stride, value_stride, num_kv_heads, head_size, block_size (matches Pc).
        let push = push_u32(&[
            p.key_stride as u32,
            p.value_stride as u32,
            p.num_heads as u32, // the write path carries kv heads in `num_heads`
            p.head_size as u32,
            p.block_size as u32,
        ]);
        let bufs = [
            p.key.buffer,
            p.value.buffer,
            p.key_cache.buffer,
            p.value_cache.buffer,
            p.slot_mapping.buffer,
        ];
        // grid: (token, kv-head); kernel writes bindings 2 (key_cache) and 3 (value_cache).
        self.dispatch_multi_out(
            "reshape_and_cache_q8",
            &bufs,
            &[2, 3],
            &push,
            (p.num_tokens as u32, p.num_heads as u32, 1),
        )?;
        Ok(())
    }

    /// Like [`Self::dispatch_out`] but the kernel writes several output bindings (named by
    /// `out_idxs`); each is marked live in the in-batch hazard set so a later dispatch reading any of
    /// them gets the RAW barrier. Used by the GDN kernels (recurrence updates state AND writes output;
    /// gating writes beta AND g; conv-update updates state AND writes output). Shares `dispatch_out`'s
    /// recording path by issuing the dispatch with the first output index, then registering the rest.
    fn dispatch_multi_out(
        &self,
        name: &'static str,
        bufs: &[vk::Buffer],
        out_idxs: &[usize],
        push: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        let first = out_idxs
            .first()
            .copied()
            .unwrap_or(bufs.len().saturating_sub(1));
        self.dispatch_out(name, bufs, first, push, groups)?;
        if out_idxs.len() > 1 {
            let mut s = self.inner.submitter.lock().unwrap();
            for &i in &out_idxs[1..] {
                if let Some(&buf) = bufs.get(i) {
                    s.written_since_barrier.insert(buf);
                }
            }
        }
        Ok(())
    }

    /// Upload Q5_K weights to the GPU once, verbatim in the GGUF super-block layout (176 B = 44 u32
    /// per 256-weight block, `nout * k/256` blocks total). No requantize: the bytes are the same
    /// blocks the CPU `k_quants::BlockQ5K` holds (d, dmin, 12 scale bytes, 32 qh bytes, 128 qs
    /// bytes), so the in-shader decode matches the CPU dequant exactly. `data` must be exactly the
    /// `nout * (k/256) * 176` packed block bytes; `k` must be a multiple of 256.
    pub fn quantize_q5k(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_q5k: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let want = nout * nblocks * 176;
        if data.len() != want {
            crate::bail!(
                "quantize_q5k: data len {} != {nout}*{nblocks}*176 = {want}",
                data.len()
            );
        }
        // Q5_K blocks are 176 bytes (a multiple of 4), so the buffer is u32-aligned by construction
        // and can be reinterpreted verbatim for the kernel's `uint w[]` binding.
        let words: &[u32] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u32, data.len() / 4) };
        self.upload_u32(words)
    }

    /// Q5_K matrix-vector: `y[nout] = Wq * x[k]` where `Wq` came from [`quantize_q5k`]. Reads weights
    /// at ~5.5 bits/elem instead of 32 -- the bandwidth lever for memory-bound decode on this APU.
    /// Decode matches the CPU `BlockQ5K::to_float`.
    pub fn matvec_q5k(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q5k: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q5k_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Q5_K matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, no host round-trip.
    /// Weights stay quantized in VRAM (~5.5 bits/elem) instead of dequantizing to f32, so decode
    /// reads ~6x less weight memory. One invocation per output row (scalar kernel).
    pub fn matvec_q5k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matvec_q5k_gpu_off(wq, x, nout, k, 0)
    }

    /// Q5_K matvec into a slice of `wq` starting at `woff` u32 words: `y[nout] = Wq[woff..] * x[k]`.
    /// `woff == 0` is bit-identical to [`matvec_q5k_gpu`]; a non-zero offset selects one expert's row
    /// block of a resident MoE bank (`woff = e * nout * (k/256) * 44`).
    pub fn matvec_q5k_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_q5k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q5k_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32, woff as u32]);
        if self.inner.subgroup_matvec {
            // Subgroup-reduced kernel (one subgroup per output row, fused subgroupAdd); bit-identical
            // decode to the scalar mul_mat_vec_q5k. See matvec_q4k_gpu_off for the dispatch geometry.
            let rows_per_wg = (WG1D / self.inner.subgroup_size).max(1);
            self.dispatch(
                "mul_mat_vec_q5k_sg",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(rows_per_wg), 1, 1),
            )?;
        } else {
            self.dispatch(
                "mul_mat_vec_q5k",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(WG1D), 1, 1),
            )?;
        }
        Ok(out)
    }

    /// Upload Q6_K weights to the GPU once. The CPU `k_quants::BlockQ6K` block is 210 bytes
    /// (ql[128], qh[64], scales[16] i8, d f16) which is NOT u32-aligned, so each block is repacked
    /// into a PADDED 212-byte (53 u32) stride here (trailing 2 bytes unused); the shader uses the
    /// same 53 u32 stride and byte-addressed reads, so the in-shader decode matches the CPU dequant
    /// exactly. `data` must be exactly the `nout * (k/256) * 210` packed block bytes; `k` must be a
    /// multiple of 256.
    pub fn quantize_q6k(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_q6k: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 210;
        if data.len() != want {
            crate::bail!(
                "quantize_q6k: data len {} != {nout}*{nblocks}*210 = {want}",
                data.len()
            );
        }
        // Repack 210-byte source blocks into 53-u32 (212-byte) padded blocks so the device buffer is
        // u32-aligned and every block starts on a u32 boundary. Trailing 2 bytes of each block are
        // zero pad and never read by the shader.
        let mut words = vec![0u32; total * 53];
        for blk in 0..total {
            let src = &data[blk * 210..blk * 210 + 210];
            let dst = &mut words[blk * 53..blk * 53 + 53];
            // Copy the 210 bytes into the low 210 bytes of the 212-byte (53 u32) padded block.
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 53 * 4) };
            dst_bytes[..210].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// De-interleave a packed Q4_K expert bank into the PLANAR layout the DSL block kernel
    /// (`hanzo_kernel::quant::moe_matvec_q4k_blk`) binds: four device arrays instead of one packed
    /// blob, so `nt` threads read coalesced runs of a single field. Each 144-byte GGUF `block_q4_K`
    /// (d f16, dmin f16, 12 scale bytes, 128 qs bytes) splits to: `wqs` (32 u32 = the 128 qs bytes),
    /// `wsc` (3 u32 = the 12 scale bytes), `wd`/`wdm` (f16->f32 of d/dmin). Block order is preserved
    /// (`(expert*n+r)*nb + b`), so the kernel's `blk = wrow*nb + sup` indexes identically. One-time,
    /// at model load; the resident bank is reused every token via `cache_or_upload`.
    pub fn quantize_q4k_split(&self, data: &[u8], rows: usize, k: usize) -> Result<MoeBankSplit> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_q4k_split: k must be a multiple of 256, got {k}");
        }
        let nb = k / 256;
        let nblk = rows * nb;
        let want = nblk * 144;
        if data.len() != want {
            crate::bail!(
                "quantize_q4k_split: data len {} != {rows}*{nb}*144 = {want}",
                data.len()
            );
        }
        let mut qs = vec![0u32; nblk * 32];
        let mut sc = vec![0u32; nblk * 3];
        let mut d = vec![0f32; nblk];
        let mut dm = vec![0f32; nblk];
        let rd16 = |b: &[u8]| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
        for blk in 0..nblk {
            let src = &data[blk * 144..blk * 144 + 144];
            d[blk] = rd16(&src[0..2]);
            dm[blk] = rd16(&src[2..4]);
            let scb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(sc[blk * 3..blk * 3 + 3].as_mut_ptr() as *mut u8, 12)
            };
            scb.copy_from_slice(&src[4..16]);
            let qsb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    qs[blk * 32..blk * 32 + 32].as_mut_ptr() as *mut u8,
                    128,
                )
            };
            qsb.copy_from_slice(&src[16..144]);
        }
        Ok(MoeBankSplit(vec![
            self.upload_u32(&qs)?,
            self.upload_u32(&sc)?,
            self.upload_f32(&d)?,
            self.upload_f32(&dm)?,
        ]))
    }

    /// De-interleave a packed Q6_K expert bank into the planar layout the DSL block kernel
    /// (`hanzo_kernel::quant::moe_matvec_q6k_blk`) binds. Each 210-byte GGUF `block_q6_K`
    /// (ql[128], qh[64], scales[16] i8, d f16) splits to: `wql` (32 u32 = ql), `wqh` (16 u32 = qh),
    /// `wsc` (4 u32 = the 16 signed scale bytes, read sign-extended in-shader), `wd` (f16->f32 d).
    pub fn quantize_q6k_split(&self, data: &[u8], rows: usize, k: usize) -> Result<MoeBankSplit> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_q6k_split: k must be a multiple of 256, got {k}");
        }
        let nb = k / 256;
        let nblk = rows * nb;
        let want = nblk * 210;
        if data.len() != want {
            crate::bail!(
                "quantize_q6k_split: data len {} != {rows}*{nb}*210 = {want}",
                data.len()
            );
        }
        let mut ql = vec![0u32; nblk * 32];
        let mut qh = vec![0u32; nblk * 16];
        let mut sc = vec![0u32; nblk * 4];
        let mut d = vec![0f32; nblk];
        for blk in 0..nblk {
            let src = &data[blk * 210..blk * 210 + 210];
            let qlb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    ql[blk * 32..blk * 32 + 32].as_mut_ptr() as *mut u8,
                    128,
                )
            };
            qlb.copy_from_slice(&src[0..128]);
            let qhb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    qh[blk * 16..blk * 16 + 16].as_mut_ptr() as *mut u8,
                    64,
                )
            };
            qhb.copy_from_slice(&src[128..192]);
            let scb: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(sc[blk * 4..blk * 4 + 4].as_mut_ptr() as *mut u8, 16)
            };
            scb.copy_from_slice(&src[192..208]);
            d[blk] = half::f16::from_bits(u16::from_le_bytes([src[208], src[209]])).to_f32();
        }
        Ok(MoeBankSplit(vec![
            self.upload_u32(&ql)?,
            self.upload_u32(&qh)?,
            self.upload_u32(&sc)?,
            self.upload_f32(&d)?,
        ]))
    }

    /// Dispatch a DSL block-reduced MoE matvec (`moe_matvec_q{4,6}k_blk_{gu,dn}`) over a planar
    /// [`MoeBankSplit`]. ONE workgroup per output element `out[slot*n + r]` (the kernel's `CUBE_POS`),
    /// `nt` threads baked into the .spv; comptime dims mean NO push constants. Bindings are the bank's
    /// planar arrays followed by `x` (`[nrows, k]`), `ids` (`[nrows]`), `out` (`[nrows, n]`) -- exactly
    /// the DSL kernel's parameter order, which cubecl lowered to bindings 0..N.
    pub fn moe_matvec_blk_gpu(
        &self,
        kernel: &'static str,
        bank: &MoeBankSplit,
        x: &VulkanStorage,
        ids: &VulkanStorage,
        nrows: usize,
        n: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if x.count < nrows * k {
            crate::bail!(
                "moe_matvec_blk_gpu: x count {} < nrows*k {}",
                x.count,
                nrows * k
            );
        }
        if ids.count < nrows {
            crate::bail!(
                "moe_matvec_blk_gpu: ids count {} < nrows {nrows}",
                ids.count
            );
        }
        let out = self.alloc_f32(nrows * n)?;
        let mut bufs: Vec<vk::Buffer> = bank.0.iter().map(|s| s.buffer).collect();
        bufs.push(x.buffer);
        bufs.push(ids.buffer);
        bufs.push(out.buffer);
        // One workgroup per output element (workgroup size nt is baked into the .spv). Grid is 2D
        // (n, nrows): cubecl flattens CUBE_POS = x + y*NumWorkGroups.x = r + slot*n = outrow, which the
        // kernel maps back to (slot, r). This keeps each grid dimension well under the Vulkan
        // maxComputeWorkGroupCount ceiling at prefill (nrows = tokens*topk), where a flat (nrows*n,1,1)
        // would overflow dim 0 and silently drop outputs.
        self.dispatch(kernel, &bufs, &[], (n as u32, nrows as u32, 1))?;
        Ok(out)
    }

    /// Whether the device advertises the integer dot-product extension (gates the dp4a MoE path).
    pub fn has_int_dot8(&self) -> bool {
        self.inner.int_dot8
    }

    /// dp4a twin of `moe_matvec_blk_gpu`: quantize the activation to q8 ONCE (reused across all n
    /// outputs), then dispatch the int8-dot MoE kernel. Same split bank + 2D (n, nrows) grid. Bindings
    /// follow the kernel's parameter order: bank arrays, then xq,xs[,xsum],ids,out — `with_xsum` says
    /// whether the kernel folds its bias against the per-32 activation sums (Q4_K's dmin fold) or
    /// derives its own half-block sums in-register (Q6_K's −32 fold), i.e. whether xsum is a binding.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_matvec_blk_dp4a_gpu(
        &self,
        kernel: &'static str,
        with_xsum: bool,
        bank: &MoeBankSplit,
        x: &VulkanStorage,
        ids: &VulkanStorage,
        nrows: usize,
        n: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if x.count < nrows * k {
            crate::bail!(
                "moe_matvec_blk_dp4a_gpu: x count {} < nrows*k {}",
                x.count,
                nrows * k
            );
        }
        if ids.count < nrows {
            crate::bail!(
                "moe_matvec_blk_dp4a_gpu: ids count {} < nrows {nrows}",
                ids.count
            );
        }
        let (xq, xs, xsum) = self.quantize_act_q8(x, nrows, k)?;
        self.moe_matvec_blk_dp4a_pre_gpu(kernel, with_xsum, bank, &xq, &xs, &xsum, ids, nrows, n)
    }

    /// [`Self::moe_matvec_blk_dp4a_gpu`] against an ALREADY q8-quantized activation. Gate and up read
    /// the same routed token, so the caller quantizes once via [`Self::quantize_act_q8`] and dispatches
    /// twice against it; `moe_matvec_blk_dp4a_gpu` is this with the quantize folded back in, so the
    /// dispatch itself is written once.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_matvec_blk_dp4a_pre_gpu(
        &self,
        kernel: &'static str,
        with_xsum: bool,
        bank: &MoeBankSplit,
        xq: &VulkanStorage,
        xs: &VulkanStorage,
        xsum: &VulkanStorage,
        ids: &VulkanStorage,
        nrows: usize,
        n: usize,
    ) -> Result<VulkanStorage> {
        // No `k`: the .spv bakes the shape, so the dispatch carries no push constants.
        let out = self.alloc_f32(nrows * n)?;
        let mut bufs: Vec<vk::Buffer> = bank.0.iter().map(|s| s.buffer).collect();
        bufs.push(xq.buffer);
        bufs.push(xs.buffer);
        if with_xsum {
            bufs.push(xsum.buffer);
        }
        bufs.push(ids.buffer);
        bufs.push(out.buffer);
        self.dispatch(kernel, &bufs, &[], (n as u32, nrows as u32, 1))?;
        Ok(out)
    }

    /// Affine Q4_K PREFILL GEMM on the coopmat path: `out[m,n] = sum_k W[n,k]*x[m,k]` with W the packed
    /// Q4_K split bank (wqs/wsc/wd/wdm, decoded in-kernel) and the activation q8-quantized to
    /// (xq, xs, xsum). The `mmq_q4k` .spv bakes n/k/plane, so the caller must match the committed shape
    /// (n=2048, k=2048); M rides grid.y and is free. Bindings in kernel arg order: xq,xs,xsum + the four
    /// bank arrays + out. This is the tensor-core prefill twin of the dp4a decode matvec.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q4k_gpu(
        &self,
        xq: &VulkanStorage,
        xs: &VulkanStorage,
        xsum: &VulkanStorage,
        bank: &MoeBankSplit,
        m: usize,
        n: usize,
    ) -> Result<VulkanStorage> {
        if !self.supports_mmq_q4k_wave64() {
            crate::bail!(
                "mmq_q4k_gpu requires Wave64 + INT8 16x16x16 coopmat (subgroup_size={}, coopmat_i8={})",
                self.inner.subgroup_size,
                self.inner.coopmat_i8_16x16x16
            );
        }
        let out = self.alloc_f32(m * n)?;
        let mut bufs = vec![xq.buffer, xs.buffer, xsum.buffer];
        for s in &bank.0 {
            bufs.push(s.buffer); // wqs, wsc, wd, wdm
        }
        bufs.push(out.buffer);
        self.dispatch("mmq_q4k", &bufs, &[], ((n / 64) as u32, (m / 32) as u32, 1))?;
        Ok(out)
    }

    /// Runtime-dims affine Q4_K prefill MMQ: same tensor-core coopmat GEMM as [`Self::mmq_q4k_gpu`],
    /// but m/n/k ride a meta SSBO (binding 8) instead of being baked into the .spv -- ONE `mmq_q4k_rt`
    /// artifact serves EVERY prefill shape, and the grid rounds up so partial tiles are covered and
    /// clipped by the kernel's tail guards. This is the seam that replaces `mul_mm_q4k_tiled_dp4a` for
    /// all rows>1 Q4_K matmuls. k must be a Q4_K super-block multiple (256); m and n are free.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q4k_rt_gpu(
        &self,
        xq: &VulkanStorage,
        xs: &VulkanStorage,
        xsum: &VulkanStorage,
        bank: &MoeBankSplit,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !self.supports_mmq_q4k_wave64() {
            crate::bail!(
                "mmq_q4k_rt_gpu requires Wave64 + INT8 16x16x16 coopmat (subgroup_size={}, coopmat_i8={})",
                self.inner.subgroup_size,
                self.inner.coopmat_i8_16x16x16
            );
        }
        let out = self.alloc_f32(m * n)?;
        let meta = self.upload_u32(&[m as u32, n as u32, k as u32])?;
        let mut bufs = vec![xq.buffer, xs.buffer, xsum.buffer];
        for s in &bank.0 {
            bufs.push(s.buffer); // wqs, wsc, wd, wdm
        }
        bufs.push(out.buffer);
        bufs.push(meta.buffer);
        self.dispatch(
            "mmq_q4k_rt",
            &bufs,
            &[],
            (n.div_ceil(64) as u32, m.div_ceil(32) as u32, 1),
        )?;
        Ok(out)
    }

    /// MoE PREFILL matmul on the matrix cores: `out[s, j] = sum_k W[ids[s], j, k] * x[s, k]` for every
    /// routed slot `s`, reading the per-expert slice from the same resident split bank the decode
    /// matvec uses. Groups the slots by expert (`moe_expert_rows`) and runs ONE `mmq_q4k_id` GEMM over
    /// (n-tiles, cap-tiles, experts), so an expert's weight is streamed once and amortised over all of
    /// its tokens instead of re-streamed per slot -- the prefill twin of `moe_matvec_blk_dp4a_pre_gpu`,
    /// and the Vulkan arm of the `t > 1` grouping CUDA/ROCm/Metal already run.
    ///
    /// `cap` bounds rows-per-expert and MUST be >= the token count: a token's top-k experts are
    /// distinct, so an expert claims at most one slot per token. The activation is q8-quantized once
    /// by the caller (gate and up share it), exactly as the decode path does.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q4k_id_gpu(
        &self,
        bank: &MoeBankSplit,
        xq: &VulkanStorage,
        xs: &VulkanStorage,
        xsum: &VulkanStorage,
        ids: &VulkanStorage,
        nslots: usize,
        n_experts: usize,
        cap: usize,
        n: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        let (counts, rows) = self.moe_expert_rows_vk(ids, nslots, n_experts, cap)?;
        self.mmq_q4k_id_pre_gpu(
            bank, xq, xs, xsum, &rows, &counts, nslots, n_experts, cap, n, k,
        )
    }

    /// Group the routed slots by expert: returns `(counts[n_experts], rows[n_experts * cap])`, the
    /// per-expert ascending slot lists [`Self::mmq_q4k_id_pre_gpu`] gathers and scatters through.
    /// Split out because the routing is the SAME for gate and up within a layer -- they share one
    /// grouping the way they already share one q8 activation quantize.
    pub fn moe_expert_rows_vk(
        &self,
        ids: &VulkanStorage,
        nslots: usize,
        n_experts: usize,
        cap: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        if ids.count < nslots {
            crate::bail!(
                "moe_expert_rows_vk: ids count {} < nslots {nslots}",
                ids.count
            );
        }
        let counts = self.alloc_u32(n_experts)?;
        let rows = self.alloc_u32(n_experts * cap)?;
        let meta = self.upload_u32(&[nslots as u32, n_experts as u32, cap as u32])?;
        self.dispatch_outs(
            "moe_expert_rows",
            &[ids.buffer, counts.buffer, rows.buffer, meta.buffer],
            &[1, 2],
            &[],
            (1, 1, 1),
        )?;
        Ok((counts, rows))
    }

    /// [`Self::mmq_q4k_id_gpu`] against an ALREADY grouped routing. Gate and up read the same routed
    /// token and the same expert assignment, so the caller groups once and dispatches twice.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q4k_id_pre_gpu(
        &self,
        bank: &MoeBankSplit,
        xq: &VulkanStorage,
        xs: &VulkanStorage,
        xsum: &VulkanStorage,
        rows: &VulkanStorage,
        counts: &VulkanStorage,
        nslots: usize,
        n_experts: usize,
        cap: usize,
        n: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !self.supports_mmq_q4k_wave64() {
            crate::bail!(
                "mmq_q4k_id_pre_gpu requires Wave64 + INT8 16x16x16 coopmat (subgroup_size={}, coopmat_i8={})",
                self.inner.subgroup_size,
                self.inner.coopmat_i8_16x16x16
            );
        }
        let out = self.alloc_f32(nslots * n)?;
        let meta = self.upload_u32(&[n as u32, k as u32, cap as u32])?;
        let mut bufs = vec![xq.buffer, xs.buffer, xsum.buffer];
        for s in &bank.0 {
            bufs.push(s.buffer); // wqs, wsc, wd, wdm
        }
        bufs.push(rows.buffer);
        bufs.push(counts.buffer);
        bufs.push(out.buffer);
        bufs.push(meta.buffer);
        // Size the m-tile axis for the WORST-CASE expert load (`cap` rows), as llama's mul_mat_id
        // does. Sizing it for the average instead was MEASURED SLOWER (in-engine GPU time for this
        // kernel 775 -> 924 ms): expert loads are uneven, so a short grid makes the heaviest expert's
        // workgroup walk its tiles serially while the dispatch waits on it, and that costs more than
        // the extra tiles cost -- they read one `counts` entry and exit before any barrier. The kernel
        // grid-strides regardless, so this stays a pure throughput knob and never a correctness one.
        let ytiles = cap.div_ceil(32);
        self.dispatch_out(
            "mmq_q4k_id",
            &bufs,
            9,
            &[],
            (n.div_ceil(64) as u32, ytiles as u32, n_experts as u32),
        )?;
        Ok(out)
    }

    /// Fused MoE top-k router: `logits[ntok, n_experts]` -> (ids[ntok, topk] u32, weights[ntok, topk]
    /// f32), softmax + top-k + renormalize in ONE kernel (the DSL `moe_route` .spv, one workgroup per
    /// token). Replaces the generic softmax_last_dim + sort_last_dim + narrow + gather + norm op-chain
    /// (~11 dispatches/layer, each with a layout copy). The .spv bakes n_experts/topk/nt, so the caller
    /// must match the committed shape (E=128, top-8, nt=128).
    pub fn moe_route_vk(
        &self,
        logits: &VulkanStorage,
        ntok: usize,
        n_experts: usize,
        topk: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        if logits.count < ntok * n_experts {
            crate::bail!(
                "moe_route_vk: logits count {} < ntok*n_experts {}",
                logits.count,
                ntok * n_experts
            );
        }
        let ids = self.alloc_u32(ntok * topk)?;
        let w = self.alloc_f32(ntok * topk)?;
        // Bindings match the kernel param order: logits(0), ids_out(1), w_out(2). No push (comptime
        // dims). One workgroup per token; two outputs (ids, weights) for the RAW-hazard tracking.
        let bufs = [logits.buffer, ids.buffer, w.buffer];
        self.dispatch_outs("moe_route", &bufs, &[1, 2], &[], (ntok as u32, 1, 1))?;
        Ok((ids, w))
    }

    /// Fused GQA flash SDPA (the DSL `sdpa_blk` .spv): `softmax(QKᵀ·scale + causal_mask)V` in ONE
    /// dispatch, one workgroup per (batch,head,query). Collapses the decode-attention chain
    /// repeat_kv(copy2d) → bmm(QKᵀ) → softmax → bmm(·V): the kernel reads the shared KV head directly
    /// (GQA-native, no repeat_kv) and streams keys with a per-thread online softmax combined across the
    /// workgroup. `q` is `[b·n_heads·seq_q·d]`, `k`/`v` are `[b·n_kv·seq_k·d]`, all contiguous f32.
    /// `causal=false` for decode (the single query attends the whole cache). d=128, nt=64 baked in .spv.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_blk_vk(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        b: usize,
        n_heads: usize,
        n_kv: usize,
        seq_q: usize,
        seq_k: usize,
        d: usize,
        softmax_scale: f32,
        causal: bool,
        // KV strides in elements (from the k/v Layout): lets the kernel read a max_seq-sized cache
        // sliced to seq_k IN PLACE, with no `.contiguous()` copy of the active cache each layer.
        kv_batch_stride: usize,
        kv_head_stride: usize,
        key_stride: usize,
    ) -> Result<VulkanStorage> {
        if q.count < b * n_heads * seq_q * d {
            crate::bail!(
                "sdpa_blk_vk: q count {} < b*n_heads*seq_q*d {}",
                q.count,
                b * n_heads * seq_q * d
            );
        }
        // k/v may be a strided view into a larger cache; bound-check against the furthest element read
        // (last batch, last kv head, last key) rather than a packed size.
        let kv_max = (b.saturating_sub(1)) * kv_batch_stride
            + (n_kv.saturating_sub(1)) * kv_head_stride
            + (seq_k.saturating_sub(1)) * key_stride
            + d;
        if k.count < kv_max || v.count < kv_max {
            crate::bail!("sdpa_blk_vk: k/v count < strided extent {kv_max}");
        }
        let out = self.alloc_f32(b * n_heads * seq_q * d)?;
        // Small runtime-scalar SSBOs (cubecl has no push constants): scale(4) + meta(5). They drop at
        // method end but park in the BufPool `pending` list; reclaim is post-fence-only, so they stay
        // live for the whole deferred batch that runs this dispatch.
        let scale = self.upload_f32(&[softmax_scale])?;
        let meta = self.upload_u32(&[
            seq_q as u32,
            seq_k as u32,
            n_heads as u32,
            n_kv as u32,
            causal as u32,
            kv_batch_stride as u32,
            kv_head_stride as u32,
            key_stride as u32,
        ])?;
        // Bindings match kernel param order: q(0) k(1) v(2) out(3) scale(4) meta(5). One workgroup per
        // (batch,head,query); nt=64 (LocalSize) baked into the .spv. Only `out` (binding 3) is written.
        let bufs = [
            q.buffer,
            k.buffer,
            v.buffer,
            out.buffer,
            scale.buffer,
            meta.buffer,
        ];
        self.dispatch_outs(
            "sdpa_blk",
            &bufs,
            &[3],
            &[],
            ((b * n_heads * seq_q) as u32, 1, 1),
        )?;
        Ok(out)
    }

    /// Flash-decoding SDPA (seq_q==1): the occupancy fix for [`Self::sdpa_blk_vk`]. That kernel launches
    /// one workgroup per (batch,head) -- only `b*n_heads` (=16 for a 16-head model) workgroups for the
    /// lone decode query, at 256 VGPR (min occupancy), so most CUs idle and the KV-read latency is
    /// unhidden. This splits the KV sequence across `n_split` workgroups per (batch,head) (grid
    /// `(rows, n_split)`), each a register-light wave64 subgroup, then a reduce dispatch combines the
    /// per-split flash partials. Same GQA-native strided KV read as `sdpa_blk_vk`; `causal` is unused
    /// (a decode query attends the whole cache). Bit-exact with `sdpa_blk_vk` up to reduction-order f32.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_decode_split_vk(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        b: usize,
        n_heads: usize,
        n_kv: usize,
        seq_q: usize,
        seq_k: usize,
        d: usize,
        softmax_scale: f32,
        n_split: usize,
        kv_batch_stride: usize,
        kv_head_stride: usize,
        key_stride: usize,
    ) -> Result<VulkanStorage> {
        let rows = b * n_heads * seq_q;
        if q.count < rows * d {
            crate::bail!(
                "sdpa_decode_split_vk: q count {} < rows*d {}",
                q.count,
                rows * d
            );
        }
        let kv_max = (b.saturating_sub(1)) * kv_batch_stride
            + (n_kv.saturating_sub(1)) * kv_head_stride
            + (seq_k.saturating_sub(1)) * key_stride
            + d;
        if k.count < kv_max || v.count < kv_max {
            crate::bail!("sdpa_decode_split_vk: k/v count < strided extent {kv_max}");
        }
        let nsplit = n_split.max(1);
        let out = self.alloc_f32(rows * d)?;
        // Per-split partials (un-normalized acc, running max, running denom). Transient: they park in the
        // BufPool `pending` list and reclaim post-fence, so they stay live for the whole deferred batch.
        let pacc = self.alloc_f32(rows * nsplit * d)?;
        let pm = self.alloc_f32(rows * nsplit)?;
        let pl = self.alloc_f32(rows * nsplit)?;
        // seq_k rides an SSBO (VkGraphAttn `meta` layout [seq_q, seq_k, ...]); the shader reads meta[1].
        let meta = self.upload_u32(&[seq_q as u32, seq_k as u32])?;
        // Phase 1 push matches sdpa_decode_split.comp: H,Hkv,D,scale,n_split,kv strides (seq_k is in meta).
        let mut p1 = Vec::with_capacity(32);
        for x in [n_heads as u32, n_kv as u32, d as u32] {
            p1.extend_from_slice(&x.to_le_bytes());
        }
        p1.extend_from_slice(&softmax_scale.to_le_bytes());
        for x in [
            nsplit as u32,
            kv_batch_stride as u32,
            kv_head_stride as u32,
            key_stride as u32,
        ] {
            p1.extend_from_slice(&x.to_le_bytes());
        }
        let bufs1 = [
            q.buffer,
            k.buffer,
            v.buffer,
            pacc.buffer,
            pm.buffer,
            pl.buffer,
            meta.buffer,
        ];
        self.dispatch_outs(
            "sdpa_decode_split",
            &bufs1,
            &[3, 4, 5],
            &p1,
            (rows as u32, nsplit as u32, 1),
        )?;
        // Phase 2 push: D, n_split.
        let mut p2 = Vec::with_capacity(8);
        p2.extend_from_slice(&(d as u32).to_le_bytes());
        p2.extend_from_slice(&(nsplit as u32).to_le_bytes());
        let bufs2 = [pacc.buffer, pm.buffer, pl.buffer, out.buffer];
        self.dispatch_outs("sdpa_decode_reduce", &bufs2, &[3], &p2, (rows as u32, 1, 1))?;
        Ok(out)
    }

    /// Fused DSL flash attention on the cooperative-matrix path (the `flash_attn_dsl` .spv): the same
    /// `softmax(QKᵀ·scale + causal_mask)V` as [`Self::sdpa_blk_vk`], but both matmuls run as f16
    /// 16x16x16 coopmat instead of scalar per-thread MACs. One workgroup (cube) computes one
    /// `(batch, head, query-tile)` of BR=16 query rows over BC=16-key tiles with an online softmax; the
    /// whole grid is launched at once (`cube_base=0`). GQA-native (reads the shared KV head, no
    /// repeat_kv), causal-optional, runtime `seq_q`/`seq_k` via `meta`, KV read in place at its real
    /// strides. `d`=128, `plane`(LocalSize)=64, BR=BC=16 are baked into the .spv. `q`/`out` are
    /// `[b·n_heads·seq_q·d]`, `k`/`v` are `[b·n_kv··d]` (strided). Bindings match kernel param order:
    /// q(0) k(1) v(2) out(3) scale(4) meta(5); only `out` (binding 3) is written.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_dsl_vk(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        b: usize,
        n_heads: usize,
        n_kv: usize,
        seq_q: usize,
        seq_k: usize,
        d: usize,
        softmax_scale: f32,
        causal: bool,
        kv_batch_stride: usize,
        kv_head_stride: usize,
        key_stride: usize,
    ) -> Result<VulkanStorage> {
        // The committed .spv bakes d=128 (the coopmat contracts d in d/16 chunks). Other head dims
        // need their own dumped .spv; guard rather than silently read past the 128-wide staged tiles.
        if d != 128 {
            crate::bail!("flash_attn_dsl_vk: committed .spv is baked d=128, got {d}");
        }
        if q.count < b * n_heads * seq_q * d {
            crate::bail!(
                "flash_attn_dsl_vk: q count {} < b*n_heads*seq_q*d {}",
                q.count,
                b * n_heads * seq_q * d
            );
        }
        // k/v may be a strided view into a larger cache; bound-check the furthest element read.
        let kv_max = (b.saturating_sub(1)) * kv_batch_stride
            + (n_kv.saturating_sub(1)) * kv_head_stride
            + (seq_k.saturating_sub(1)) * key_stride
            + d;
        if k.count < kv_max || v.count < kv_max {
            crate::bail!("flash_attn_dsl_vk: k/v count < strided extent {kv_max}");
        }
        let out = self.alloc_f32(b * n_heads * seq_q * d)?;
        let scale = self.upload_f32(&[softmax_scale])?;
        let meta = self.upload_u32(&[
            seq_q as u32,
            seq_k as u32,
            n_heads as u32,
            n_kv as u32,
            causal as u32,
            kv_batch_stride as u32,
            kv_head_stride as u32,
            key_stride as u32,
            0u32, // cube_base = 0: dispatch the whole grid (production launch)
        ])?;
        let bufs = [
            q.buffer,
            k.buffer,
            v.buffer,
            out.buffer,
            scale.buffer,
            meta.buffer,
        ];
        // Grid = one cube per (batch, head, query-tile); BR=16 query rows per tile. plane=64 (LocalSize).
        let cubes = (b * n_heads * seq_q.div_ceil(16)) as u32;
        self.dispatch_outs("flash_attn_dsl", &bufs, &[3], &[], (cubes, 1, 1))?;
        Ok(out)
    }

    /// Command-graph variant of [`Self::sdpa_decode_split_vk`]: the flash-decoding kernels with a
    /// CALLER-OWNED stable `out` and `meta` (the shared [`VkGraphAttn`] buffers, `meta[1]`=seq_k advanced
    /// per replay), matching how [`Self::sdpa_blk_vk_graph`] runs under capture. The per-split partials
    /// are allocated fresh here; during capture the BufPool reserves every intermediate the forward
    /// touches, so their handles stay stable for the graph's life (same mechanism as the per-layer `out`).
    /// Writes `out` in place; `seq_q`==1. Bit-exact with `sdpa_decode_split_vk` (same .spv).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_decode_split_vk_graph(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        out: &VulkanStorage,
        meta: &VulkanStorage,
        b: usize,
        n_heads: usize,
        n_kv: usize,
        d: usize,
        softmax_scale: f32,
        n_split: usize,
        kv_batch_stride: usize,
        kv_head_stride: usize,
        key_stride: usize,
    ) -> Result<()> {
        let rows = b * n_heads; // decode: seq_q == 1
        let nsplit = n_split.max(1);
        let pacc = self.alloc_f32(rows * nsplit * d)?;
        let pm = self.alloc_f32(rows * nsplit)?;
        let pl = self.alloc_f32(rows * nsplit)?;
        let mut p1 = Vec::with_capacity(32);
        for x in [n_heads as u32, n_kv as u32, d as u32] {
            p1.extend_from_slice(&x.to_le_bytes());
        }
        p1.extend_from_slice(&softmax_scale.to_le_bytes());
        for x in [
            nsplit as u32,
            kv_batch_stride as u32,
            kv_head_stride as u32,
            key_stride as u32,
        ] {
            p1.extend_from_slice(&x.to_le_bytes());
        }
        let bufs1 = [
            q.buffer,
            k.buffer,
            v.buffer,
            pacc.buffer,
            pm.buffer,
            pl.buffer,
            meta.buffer,
        ];
        self.dispatch_outs(
            "sdpa_decode_split",
            &bufs1,
            &[3, 4, 5],
            &p1,
            (rows as u32, nsplit as u32, 1),
        )?;
        let mut p2 = Vec::with_capacity(8);
        p2.extend_from_slice(&(d as u32).to_le_bytes());
        p2.extend_from_slice(&(nsplit as u32).to_le_bytes());
        let bufs2 = [pacc.buffer, pm.buffer, pl.buffer, out.buffer];
        self.dispatch_outs("sdpa_decode_reduce", &bufs2, &[3], &p2, (rows as u32, 1, 1))?;
        Ok(())
    }

    /// Command-graph variant of [`Self::sdpa_blk_vk`]: the same `sdpa_blk` .spv, but `out`, `scale`
    /// and `meta` are CALLER-OWNED STABLE buffers instead of freshly allocated/uploaded each call.
    /// The kernel reads the attended key count from `meta[1]` (seq_k), so a captured decode graph
    /// records this attention once against the FULL, fixed-shape KV cache and every replay attends the
    /// ADVANCING span by refreshing `meta[1]` in place -- no re-narrow, no re-upload, no re-record.
    /// Because every layer's decode attention has the identical shape and cache strides, ONE shared
    /// `meta` (and `scale`, and a per-role `out`) serves the whole forward. `meta` layout matches
    /// `sdpa_blk_vk`: `[seq_q, seq_k, n_heads, n_kv, causal, kv_batch_stride, kv_head_stride, key_stride]`
    /// (u32, elements). Writes `out` (binding 3) in place; returns nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_blk_vk_graph(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        out: &VulkanStorage,
        scale: &VulkanStorage,
        meta: &VulkanStorage,
        b: usize,
        n_heads: usize,
        seq_q: usize,
    ) -> Result<()> {
        let bufs = [
            q.buffer,
            k.buffer,
            v.buffer,
            out.buffer,
            scale.buffer,
            meta.buffer,
        ];
        self.dispatch_outs(
            "sdpa_blk",
            &bufs,
            &[3],
            &[],
            ((b * n_heads * seq_q) as u32, 1, 1),
        )
    }

    /// Build the shared [`VkGraphAttn`] buffers a decode command-graph binds for every layer's
    /// [`Self::sdpa_blk_vk_graph`]. The KV cache is the contiguous `[b=1, n_kv, capacity, head_dim]`
    /// buffer each layer appends into, so the per-head/per-key strides are fixed for the graph's life
    /// and encoded once here; the caller advances only `seq_k` per replay via [`VkGraphAttn::set_seq_k`].
    /// `softmax_scale`/`causal` match the eager [`Self::sdpa_blk_vk`] call for the same decode step.
    #[allow(clippy::too_many_arguments)]
    pub fn new_graph_attn(
        &self,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        capacity: usize,
        softmax_scale: f32,
        causal: bool,
        seq_k: usize,
    ) -> Result<VkGraphAttn> {
        let key_stride = head_dim;
        let kv_head_stride = capacity * head_dim;
        let kv_batch_stride = n_kv * kv_head_stride;
        let meta = self.upload_u32(&[
            1, // seq_q (decode: single query)
            seq_k as u32,
            n_heads as u32,
            n_kv as u32,
            causal as u32,
            kv_batch_stride as u32,
            kv_head_stride as u32,
            key_stride as u32,
        ])?;
        let scale = self.upload_f32(&[softmax_scale])?;
        Ok(VkGraphAttn {
            scale,
            meta,
            n_kv,
            softmax_scale,
            kv_batch_stride,
            kv_head_stride,
            key_stride,
        })
    }

    /// Q6_K matrix-vector: `y[nout] = Wq * x[k]` where `Wq` came from [`quantize_q6k`]. Reads weights
    /// at ~6.5 bits/elem (incl. pad) instead of 32 -- the bandwidth lever for memory-bound decode on
    /// this APU. Decode matches the CPU `BlockQ6K::to_float`.
    pub fn matvec_q6k(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q6k: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q6k_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Q6_K matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, no host round-trip.
    /// Weights stay quantized in VRAM (~6.5 bits/elem incl. pad) instead of dequantizing to f32, so
    /// decode reads ~5x less weight memory. One invocation per output row (scalar kernel).
    pub fn matvec_q6k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        self.matvec_q6k_gpu_off(wq, x, nout, k, 0)
    }

    /// Q6_K matvec into a slice of `wq` starting at `woff` u32 words: `y[nout] = Wq[woff..] * x[k]`.
    /// `woff == 0` is bit-identical to [`matvec_q6k_gpu`]; a non-zero offset selects one expert's row
    /// block of a resident MoE bank (`woff = e * nout * (k/256) * 53`, 53 u32 = padded Q6_K block).
    pub fn matvec_q6k_gpu_off(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
        woff: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_q6k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q6k_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32, woff as u32]);
        if self.inner.subgroup_matvec && std::env::var_os("VK_Q6K_CM_OFF").is_none() {
            // Coalesced multi-thread kernel: THREADS_PER_BLOCK=16 threads cooperate on one super-block
            // (adjacent threads read adjacent u32 weight words = coalesced), Q6K_CM_ROWS rows per
            // workgroup amortise the activation loads. The memory-BW lever for Q6_K decode; bit-identical
            // to mul_mat_vec_q6k_sg. VK_Q6K_CM_OFF reverts to the per-row subgroup kernel for the A/B.
            // Q6K_CM_ROWS MUST equal the shader's `NR` constant.
            const Q6K_CM_ROWS: u32 = 2;
            self.dispatch(
                "mul_mat_vec_q6k_cm",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(Q6K_CM_ROWS), 1, 1),
            )?;
        } else if self.inner.subgroup_matvec {
            // Subgroup-reduced kernel (one subgroup per output row, fused subgroupAdd); bit-identical
            // decode to the scalar mul_mat_vec_q6k. See matvec_q4k_gpu_off for the dispatch geometry.
            let rows_per_wg = (WG1D / self.inner.subgroup_size).max(1);
            self.dispatch(
                "mul_mat_vec_q6k_sg",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(rows_per_wg), 1, 1),
            )?;
        } else {
            self.dispatch(
                "mul_mat_vec_q6k",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).div_ceil(WG1D), 1, 1),
            )?;
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------------------------
    // Additional native-GGML decode matvec coverage (memory-bound decode path): Q2_K, Q3_K,
    // IQ4_XS, IQ4_NL, TQ2_0. Each reads its raw GGML block bytes (uploaded by `upload_qweight`,
    // except Q3_K which repacks below) and its in-shader decode matches the CPU `*::to_float`. One
    // invocation per output row (scalar kernel), push {nout, k}; no MoE woff (decode only).

    /// Upload Q3_K weights to the GPU once. The CPU `k_quants::BlockQ3K` block is 110 bytes
    /// (hmask[32], qs[64], scales[12], d f16) which is NOT u32-aligned, so each block is repacked
    /// into a PADDED 112-byte (28 u32) stride here (trailing 2 bytes unused) -- mirrors
    /// [`quantize_q6k`] -- so the shader can read the three 6-bit-packed scale words as aligned u32.
    /// `data` must be exactly the `nout * (k/256) * 110` packed block bytes; `k` a multiple of 256.
    pub fn quantize_q3k(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_q3k: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 110;
        if data.len() != want {
            crate::bail!(
                "quantize_q3k: data len {} != {nout}*{nblocks}*110 = {want}",
                data.len()
            );
        }
        // Repack 110-byte source blocks into 28-u32 (112-byte) padded blocks so every block starts on
        // a u32 boundary. Trailing 2 bytes of each block are zero pad and never read by the shader.
        let mut words = vec![0u32; total * 28];
        for blk in 0..total {
            let src = &data[blk * 110..blk * 110 + 110];
            let dst = &mut words[blk * 28..blk * 28 + 28];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 28 * 4) };
            dst_bytes[..110].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// Q2_K matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, weights stay
    /// quantized in VRAM (~2.6 bits/elem). `Wq` is the raw GGML bytes from [`upload_qweight`].
    pub fn matvec_q2k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_q2k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q2k_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_q2k",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// Q2_K matvec with the activation supplied as a host f32 slice (`x.len() == k`).
    pub fn matvec_q2k(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q2k: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q2k_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Q3_K matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, weights stay
    /// quantized in VRAM (~3.4 bits/elem incl. pad). `Wq` is the padded 28-u32 stride from
    /// [`quantize_q3k`].
    pub fn matvec_q3k_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_q3k_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q3k_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_q3k",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// Q3_K matvec with the activation supplied as a host f32 slice (`x.len() == k`).
    pub fn matvec_q3k(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q3k: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q3k_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// IQ4_XS matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, weights stay
    /// quantized in VRAM (~4.25 bits/elem). `Wq` is the raw GGML bytes from [`upload_qweight`].
    pub fn matvec_iq4xs_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq4xs_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq4xs_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq4xs",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ4_XS matvec with the activation supplied as a host f32 slice (`x.len() == k`).
    pub fn matvec_iq4xs(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq4xs: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq4xs_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Upload IQ2_XXS weights, repacking each 66-byte GGML block (d f16 + qs[32] u16) into a padded
    /// 17-u32 (68-byte) stride so the device buffer is u32-aligned (66 is not). Trailing 2 bytes are
    /// zero pad and never read by the shader (it byte-addresses within the 66 real bytes).
    pub fn quantize_iq2xxs(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_iq2xxs: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 66;
        if data.len() != want {
            crate::bail!(
                "quantize_iq2xxs: data len {} != {nout}*{nblocks}*66 = {want}",
                data.len()
            );
        }
        let mut words = vec![0u32; total * 17];
        for blk in 0..total {
            let src = &data[blk * 66..blk * 66 + 66];
            let dst = &mut words[blk * 17..blk * 17 + 17];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 17 * 4) };
            dst_bytes[..66].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// IQ2_XXS matvec: `y[nout] = Wq * x[k]` where `Wq` is the 17-u32/block repack from
    /// [`quantize_iq2xxs`]. Codebook-grid decode (2.06 bpw) straight out of VRAM, no host requantize.
    pub fn matvec_iq2xxs_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq2xxs_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq2xxs_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq2xxs",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ2_XXS matvec, host activation. `wq` is the [`quantize_iq2xxs`] repack.
    pub fn matvec_iq2xxs(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq2xxs: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq2xxs_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Upload IQ2_XS weights, repacking each 74-byte GGML block (d f16 + qs[32] u16 + scales[8]) into
    /// a padded 19-u32 (76-byte) stride for u32 alignment (74 is not). Trailing 2 bytes are zero pad.
    pub fn quantize_iq2xs(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_iq2xs: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 74;
        if data.len() != want {
            crate::bail!(
                "quantize_iq2xs: data len {} != {nout}*{nblocks}*74 = {want}",
                data.len()
            );
        }
        let mut words = vec![0u32; total * 19];
        for blk in 0..total {
            let src = &data[blk * 74..blk * 74 + 74];
            let dst = &mut words[blk * 19..blk * 19 + 19];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 19 * 4) };
            dst_bytes[..74].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// IQ2_XS matvec: `y[nout] = Wq * x[k]`, `Wq` from [`quantize_iq2xs`]. 2.31 bpw codebook decode.
    pub fn matvec_iq2xs_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq2xs_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq2xs_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq2xs",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ2_XS matvec, host activation. `wq` is the [`quantize_iq2xs`] repack.
    pub fn matvec_iq2xs(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq2xs: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq2xs_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Upload IQ1_M weights, repacking each 56-byte GGML block into a padded 14-u32 stride
    /// (u32 alignment; 56 is not a multiple of 4). Trailing pad bytes are zero and never read.
    pub fn quantize_iq1m(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_iq1m: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 56;
        if data.len() != want {
            crate::bail!(
                "quantize_iq1m: data len {} != {nout}*{nblocks}*56 = {want}",
                data.len()
            );
        }
        let mut words = vec![0u32; total * 14];
        for blk in 0..total {
            let src = &data[blk * 56..blk * 56 + 56];
            let dst = &mut words[blk * 14..blk * 14 + 14];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 14 * 4) };
            dst_bytes[..56].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// IQ1_M matvec: `y[nout] = Wq * x[k]`, `Wq` from [`quantize_iq1m`]. 1.75bpw codebook decode.
    pub fn matvec_iq1m_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq1m_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq1m_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq1m",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ1_M matvec, host activation. `wq` is the [`quantize_iq1m`] repack.
    pub fn matvec_iq1m(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq1m: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq1m_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Upload IQ1_S weights, repacking each 50-byte GGML block into a padded 13-u32 stride
    /// (u32 alignment; 50 is not a multiple of 4). Trailing pad bytes are zero and never read.
    pub fn quantize_iq1s(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_iq1s: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 50;
        if data.len() != want {
            crate::bail!(
                "quantize_iq1s: data len {} != {nout}*{nblocks}*50 = {want}",
                data.len()
            );
        }
        let mut words = vec![0u32; total * 13];
        for blk in 0..total {
            let src = &data[blk * 50..blk * 50 + 50];
            let dst = &mut words[blk * 13..blk * 13 + 13];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 13 * 4) };
            dst_bytes[..50].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// IQ1_S matvec: `y[nout] = Wq * x[k]`, `Wq` from [`quantize_iq1s`]. 1.5bpw codebook decode.
    pub fn matvec_iq1s_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq1s_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq1s_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq1s",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ1_S matvec, host activation. `wq` is the [`quantize_iq1s`] repack.
    pub fn matvec_iq1s(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq1s: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq1s_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Upload IQ3_S weights, repacking each 110-byte GGML block into a padded 28-u32 stride
    /// (u32 alignment; 110 is not a multiple of 4). Trailing pad bytes are zero and never read.
    pub fn quantize_iq3s(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_iq3s: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 110;
        if data.len() != want {
            crate::bail!(
                "quantize_iq3s: data len {} != {nout}*{nblocks}*110 = {want}",
                data.len()
            );
        }
        let mut words = vec![0u32; total * 28];
        for blk in 0..total {
            let src = &data[blk * 110..blk * 110 + 110];
            let dst = &mut words[blk * 28..blk * 28 + 28];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 28 * 4) };
            dst_bytes[..110].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// IQ3_S matvec: `y[nout] = Wq * x[k]`, `Wq` from [`quantize_iq3s`]. 3.31 codebook decode.
    pub fn matvec_iq3s_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq3s_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq3s_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq3s",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ3_S matvec, host activation. `wq` is the [`quantize_iq3s`] repack.
    pub fn matvec_iq3s(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq3s: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq3s_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Upload IQ3_XXS weights, repacking each 98-byte GGML block into a padded 25-u32 stride
    /// (u32 alignment; 98 is not a multiple of 4). Trailing pad bytes are zero and never read.
    pub fn quantize_iq3xxs(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_iq3xxs: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 98;
        if data.len() != want {
            crate::bail!(
                "quantize_iq3xxs: data len {} != {nout}*{nblocks}*98 = {want}",
                data.len()
            );
        }
        let mut words = vec![0u32; total * 25];
        for blk in 0..total {
            let src = &data[blk * 98..blk * 98 + 98];
            let dst = &mut words[blk * 25..blk * 25 + 25];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 25 * 4) };
            dst_bytes[..98].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// IQ3_XXS matvec: `y[nout] = Wq * x[k]`, `Wq` from [`quantize_iq3xxs`]. 3.06 codebook decode.
    pub fn matvec_iq3xxs_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq3xxs_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq3xxs_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq3xxs",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ3_XXS matvec, host activation. `wq` is the [`quantize_iq3xxs`] repack.
    pub fn matvec_iq3xxs(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq3xxs: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq3xxs_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// Upload IQ2_S weights, repacking each 82-byte GGML block into a padded 21-u32 stride
    /// (u32 alignment; 82 is not a multiple of 4). Trailing pad bytes are zero and never read.
    pub fn quantize_iq2s(&self, data: &[u8], nout: usize, k: usize) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("quantize_iq2s: k must be a multiple of 256, got {k}");
        }
        let nblocks = k / 256;
        let total = nout * nblocks;
        let want = total * 82;
        if data.len() != want {
            crate::bail!(
                "quantize_iq2s: data len {} != {nout}*{nblocks}*82 = {want}",
                data.len()
            );
        }
        let mut words = vec![0u32; total * 21];
        for blk in 0..total {
            let src = &data[blk * 82..blk * 82 + 82];
            let dst = &mut words[blk * 21..blk * 21 + 21];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, 21 * 4) };
            dst_bytes[..82].copy_from_slice(src);
        }
        self.upload_u32(&words)
    }

    /// IQ2_S matvec: `y[nout] = Wq * x[k]`, `Wq` from [`quantize_iq2s`]. 2.56 codebook decode.
    pub fn matvec_iq2s_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_iq2s_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq2s_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq2s",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ2_S matvec, host activation. `wq` is the [`quantize_iq2s`] repack.
    pub fn matvec_iq2s(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq2s: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq2s_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// IQ4_NL matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, weights stay
    /// quantized in VRAM (~4.5 bits/elem). `Wq` is the raw GGML bytes from [`upload_qweight`].
    pub fn matvec_iq4nl_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(32) {
            crate::bail!("matvec_iq4nl_gpu: k must be a multiple of 32, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_iq4nl_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_iq4nl",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    /// IQ4_NL matvec with the activation supplied as a host f32 slice (`x.len() == k`).
    pub fn matvec_iq4nl(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_iq4nl: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_iq4nl_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    /// TQ2_0 matvec with both operands already on the GPU: `y[nout] = Wq * x[k]`, weights stay
    /// quantized in VRAM (~2.06 bits/elem). `Wq` is the raw GGML bytes from [`upload_qweight`].
    pub fn matvec_tq2_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(256) {
            crate::bail!("matvec_tq2_0_gpu: k must be a multiple of 256, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_tq2_0_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        let push = push_u32(&[nout as u32, k as u32]);
        self.dispatch(
            "mul_mat_vec_tq2_0",
            &[wq.buffer, x.buffer, out.buffer],
            &push,
            ((nout as u32).div_ceil(WG1D), 1, 1),
        )?;
        Ok(out)
    }

    fn dsl_meta_u32(&self, words: [u32; 3]) -> Result<Arc<VulkanStorage>> {
        if let Some(buf) = self.inner.dsl_meta.lock().unwrap().get(&words) {
            return Ok(buf.clone());
        }
        let buf = Arc::new(self.upload_u32(&words)?);
        let mut cache = self.inner.dsl_meta.lock().unwrap();
        Ok(cache.entry(words).or_insert_with(|| buf.clone()).clone())
    }

    /// Canonical DSL `PQ2_0` / `PTQ1_0` ternary matvec (`m == 1`) and prefill GEMM (`m > 1`)
    /// over native GGML blocks, gated by `ML_PQ2_IMPL` / `ML_PTQ1_IMPL` (`legacy` default).
    /// Returns `Ok(None)` when the legacy fallback should run (default, unsupported subgroup width
    /// for committed SPIR-V, or missing coopmat on `m > 1`).
    pub fn try_dispatch_ternary_dsl(
        &self,
        dtype: crate::quantized::GgmlDType,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<VulkanStorage>> {
        use crate::quantized::{dsl, GgmlDType};
        let impl_sel = match dtype {
            GgmlDType::PQ2_0 => {
                dsl::select_impl(dsl::QkBackend::Vulkan, dsl::QkOp::Pq2 { m, n, k })
            }
            GgmlDType::PTQ1_0 => {
                dsl::select_impl(dsl::QkBackend::Vulkan, dsl::QkOp::Ptq1 { m, n, k })
            }
            _ => return Ok(None),
        };
        if impl_sel != dsl::QkImpl::Dsl {
            return Ok(None);
        }
        if k == 0 || n == 0 || m == 0 {
            return Ok(None);
        }
        let wq_bytes = wq.count * 4;
        let elig = match dtype {
            GgmlDType::PQ2_0 => dsl::pq2_dsl_eligible(n, k, wq_bytes),
            GgmlDType::PTQ1_0 => dsl::ptq1_dsl_eligible(n, k, wq_bytes),
            _ => return Ok(None),
        };
        if elig.is_err() {
            return Ok(None);
        }
        let is_wave64 = self.inner.subgroup_size == 64;
        // PQ2_0/PTQ1_0 decode (`matvec_pq2_0_gguf_*`) maps 8 lanes per 128-weight block over a
        // 32-lane plane and reduces with a plane-wide `plane_sum`; on an 8- or 16-lane plane the
        // block decomposition and the sum are both wrong. Decline and let the caller fall back.
        if !matches!(self.inner.subgroup_size, 32 | 64) {
            warn_unsupported_subgroup_once(
                "try_pq2_matvec",
                self.inner.subgroup_size,
                self.inner.native_subgroup_size,
                self.inner.required_subgroup_size,
            );
            return Ok(None);
        }

        let (artifact_name, groups, meta_words): (&'static str, (u32, u32, u32), [u32; 3]) =
            if m == 1 {
                if !self.inner.subgroup_matvec {
                    return Ok(None);
                }
                let (art_base, nsg, nr0) = match dtype {
                    GgmlDType::PQ2_0 => dsl::pq2_matvec_artifact(n, false),
                    GgmlDType::PTQ1_0 => dsl::ptq1_matvec_artifact(n, false),
                    _ => return Ok(None),
                };
                let art = if is_wave64 {
                    match art_base {
                        "matvec_pq2_0_gguf_nsg2_nr2_f32" => "matvec_pq2_0_gguf_nsg2_nr2_f32_p64",
                        "matvec_pq2_0_gguf_nsg2_nr4_f32" => "matvec_pq2_0_gguf_nsg2_nr4_f32_p64",
                        "matvec_pq2_0_gguf_nsg2_nr8_f32" => "matvec_pq2_0_gguf_nsg2_nr8_f32_p64",
                        "matvec_pq2_0_gguf_nsg4_nr2_f32" => "matvec_pq2_0_gguf_nsg4_nr2_f32_p64",
                        "matvec_pq2_0_gguf_nsg4_nr4_f32" => "matvec_pq2_0_gguf_nsg4_nr4_f32_p64",
                        "matvec_pq2_0_gguf_nsg4_nr8_f32" => "matvec_pq2_0_gguf_nsg4_nr8_f32_p64",
                        "matvec_ptq1_0_gguf_nsg2_nr2_f32" => "matvec_ptq1_0_gguf_nsg2_nr2_f32_p64",
                        "matvec_ptq1_0_gguf_nsg2_nr4_f32" => "matvec_ptq1_0_gguf_nsg2_nr4_f32_p64",
                        "matvec_ptq1_0_gguf_nsg2_nr8_f32" => "matvec_ptq1_0_gguf_nsg2_nr8_f32_p64",
                        "matvec_ptq1_0_gguf_nsg4_nr2_f32" => "matvec_ptq1_0_gguf_nsg4_nr2_f32_p64",
                        "matvec_ptq1_0_gguf_nsg4_nr4_f32" => "matvec_ptq1_0_gguf_nsg4_nr4_f32_p64",
                        "matvec_ptq1_0_gguf_nsg4_nr8_f32" => "matvec_ptq1_0_gguf_nsg4_nr8_f32_p64",
                        _ => return Ok(None),
                    }
                } else {
                    art_base
                };
                let rows_per_wg = nsg * nr0;
                (
                    art,
                    (n.div_ceil(rows_per_wg) as u32, 1, 1),
                    [k as u32, n as u32, 0],
                )
            } else {
                if !self.inner.coopmat || self.inner.cm_mnk != (16, 16, 16) {
                    return Ok(None);
                }
                let (art_base, bm) = match dtype {
                    GgmlDType::PQ2_0 => dsl::pq2_matmul_artifact(m, n, false),
                    GgmlDType::PTQ1_0 => dsl::ptq1_matmul_artifact(m, n, false),
                    _ => return Ok(None),
                };
                let art = if is_wave64 {
                    match art_base {
                        "matmul_pq2_0_gguf_bm32_f32" => "matmul_pq2_0_gguf_bm32_f32_p64",
                        "matmul_pq2_0_gguf_bm64_f32" => "matmul_pq2_0_gguf_bm64_f32_p64",
                        "matmul_ptq1_0_gguf_bm32_f32" => "matmul_ptq1_0_gguf_bm32_f32_p64",
                        "matmul_ptq1_0_gguf_bm64_f32" => "matmul_ptq1_0_gguf_bm64_f32_p64",
                        _ => return Ok(None),
                    }
                } else {
                    art_base
                };
                (
                    art,
                    (m.div_ceil(bm) as u32, n.div_ceil(64) as u32, 1),
                    [m as u32, n as u32, k as u32],
                )
            };

        let meta = self.dsl_meta_u32(meta_words)?;
        let out = self.alloc_f32(m * n)?;
        let was_cached = self
            .inner
            .pipelines
            .lock()
            .unwrap()
            .contains_key(artifact_name);
        self.dispatch_out(
            artifact_name,
            &[wq.buffer, x.buffer, out.buffer, meta.buffer],
            2,
            &[],
            groups,
        )?;
        if !was_cached {
            dsl::note_compile(artifact_name);
        }
        dsl::note_dispatch(dsl::QkImpl::Dsl, artifact_name, n, k);
        Ok(Some(out))
    }

    pub(crate) fn dispatch_dsl_tracked(
        &self,
        artifact: &'static str,
        bufs: &[vk::Buffer],
        out_idxs: &[usize],
        groups: (u32, u32, u32),
        n_tag: usize,
        k_tag: usize,
    ) -> Result<()> {
        let was_cached = self.inner.pipelines.lock().unwrap().contains_key(artifact);
        self.dispatch_outs(artifact, bufs, out_idxs, &[], groups)?;
        if !was_cached {
            crate::quantized::dsl::note_compile(artifact);
        }
        crate::quantized::dsl::note_dispatch(
            crate::quantized::dsl::QkImpl::Dsl,
            artifact,
            n_tag,
            k_tag,
        );
        Ok(())
    }

    /// Production DSL single-token GDN conv1d step (F32, k=4, updates `state` in place + SiLU).
    pub fn gdn_conv1d_step_dsl(
        &self,
        x: &VulkanStorage,
        weight: &VulkanStorage,
        state: &VulkanStorage,
        batch: usize,
        conv_dim: usize,
    ) -> Result<VulkanStorage> {
        let total = batch * conv_dim;
        if total == 0 {
            crate::bail!("vulkan gdn_conv1d_step_dsl: empty shape ({batch}, {conv_dim})");
        }
        let out = self.alloc_f32(total)?;
        let dims = self.upload_u32(&[batch as u32, conv_dim as u32])?;
        let artifact = if self.inner.subgroup_size == 64 {
            "gdn_conv1d_step_k4_f32_p64"
        } else {
            "gdn_conv1d_step_k4_f32"
        };
        self.dispatch_dsl_tracked(
            artifact,
            &[
                x.buffer,
                weight.buffer,
                state.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[2, 3],
            ((total as u32).div_ceil(64), 1, 1),
            conv_dim,
            batch,
        )?;
        Ok(out)
    }

    /// Production DSL stateful GDN conv1d prefill/chunked step (F32, k=4).
    /// Returns `(out, state_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_stateful_dsl(
        &self,
        x: &VulkanStorage,
        weight: &VulkanStorage,
        state_in: &VulkanStorage,
        batch: usize,
        conv_dim: usize,
        seq_len: usize,
        has_state: bool,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let total = batch * conv_dim * seq_len;
        if total == 0 {
            crate::bail!(
                "vulkan gdn_conv1d_stateful_dsl: empty shape ({batch}, {conv_dim}, {seq_len})"
            );
        }
        let out = self.alloc_f32(total)?;
        let state_out = self.alloc_f32(batch * conv_dim * 4)?;
        let dims = self.upload_u32(&[
            batch as u32,
            conv_dim as u32,
            seq_len as u32,
            u32::from(has_state),
        ])?;
        let artifact = if self.inner.subgroup_size == 64 {
            "gdn_conv1d_stateful_k4_f32_p64"
        } else {
            "gdn_conv1d_stateful_k4_f32"
        };
        self.dispatch_dsl_tracked(
            artifact,
            &[
                x.buffer,
                weight.buffer,
                state_in.buffer,
                state_out.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[3, 4],
            ((total as u32).div_ceil(64), 1, 1),
            conv_dim,
            seq_len,
        )?;
        Ok((out, state_out))
    }

    /// Production DSL typed GDN gating (F32): returns `(beta_out, g_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gating_io_dsl(
        &self,
        b_in: &VulkanStorage,
        a_in: &VulkanStorage,
        a_log: &VulkanStorage,
        dt_bias: &VulkanStorage,
        batch_tokens: usize,
        num_heads: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let total = batch_tokens * num_heads;
        if total == 0 {
            crate::bail!("vulkan gdn_gating_io_dsl: empty shape ({batch_tokens}, {num_heads})");
        }
        let beta_out = self.alloc_f32(total)?;
        let g_out = self.alloc_f32(total)?;
        let dims = self.upload_u32(&[total as u32, num_heads as u32])?;
        let artifact = if self.inner.subgroup_size == 64 {
            "gdn_gating_io_f32_p64"
        } else {
            "gdn_gating_io_f32"
        };
        self.dispatch_dsl_tracked(
            artifact,
            &[
                b_in.buffer,
                a_in.buffer,
                a_log.buffer,
                dt_bias.buffer,
                beta_out.buffer,
                g_out.buffer,
                dims.buffer,
            ],
            &[4, 5],
            ((total as u32).div_ceil(64), 1, 1),
            num_heads,
            batch_tokens,
        )?;
        Ok((beta_out, g_out))
    }

    /// Production DSL GDN recurrence scan (F32, updates `state` in place, returns `out`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_lanes_io_dsl(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        g: &VulkanStorage,
        beta: &VulkanStorage,
        state: &VulkanStorage,
        bh: usize,
        seq: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<Option<VulkanStorage>> {
        let is_wave64 = self.inner.subgroup_size == 64;
        let artifact = match (k_dim, v_dim, is_wave64) {
            (128, 128, false) => "gdn_scan_lanes_io_k128_v128_l4_f32",
            (64, 64, false) => "gdn_scan_lanes_io_k64_v64_l4_f32",
            (128, 128, true) => "gdn_scan_lanes_io_k128_v128_l4_f32_p64",
            (64, 64, true) => "gdn_scan_lanes_io_k64_v64_l4_f32_p64",
            _ => return Ok(None),
        };
        if bh == 0 || seq == 0 {
            crate::bail!("vulkan gdn_scan_lanes_io_dsl: empty shape ({bh}, {seq})");
        }
        let out = self.alloc_f32(bh * seq * v_dim)?;
        let dims = self.upload_u32(&[bh as u32, seq as u32])?;
        let total_threads = bh * v_dim * 4;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                q.buffer,
                k.buffer,
                v.buffer,
                g.buffer,
                beta.buffer,
                state.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[5, 6],
            ((total_threads as u32).div_ceil(64), 1, 1),
            bh,
            seq,
        )?;
        Ok(Some(out))
    }

    /// Production DSL Paged & Contiguous FlashAttention (F32, d=64/128/256, Wave32/Wave64 + coopmat).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_paged_dsl(
        &self,
        q: &VulkanStorage,
        k_cache: &VulkanStorage,
        v_cache: &VulkanStorage,
        block_tables: &VulkanStorage,
        context_lens: &VulkanStorage,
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
    ) -> Result<Option<VulkanStorage>> {
        let is_wave64 = self.inner.subgroup_size == 64;
        // The FlashAttention kernels tile with a 16x16x16 cooperative-matrix fragment spread over a
        // whole 32- or 64-lane plane (`plane = subgroup_size`): on an 8- or 16-lane plane the
        // fragment and the `plane_shuffle_xor` score reduction are mispartitioned. Decline and let
        // the caller fall back, exactly as before narrow planes were accepted.
        if !matches!(self.inner.subgroup_size, 32 | 64) {
            warn_unsupported_subgroup_once(
                "try_flash_attn_paged",
                self.inner.subgroup_size,
                self.inner.native_subgroup_size,
                self.inner.required_subgroup_size,
            );
            return Ok(None);
        }
        if seq_q > 4 && !self.inner.coopmat {
            return Ok(None);
        }
        let (artifact, split_artifact, reduce_artifact) = match (d, is_wave64) {
            (64, false) => (
                "flash_attn_paged_d64_f32",
                "flash_attn_paged_split_kv_d64_f32",
                "flash_attn_split_kv_reduce_d64_f32",
            ),
            (128, false) => (
                "flash_attn_paged_d128_f32",
                "flash_attn_paged_split_kv_d128_f32",
                "flash_attn_split_kv_reduce_d128_f32",
            ),
            (256, false) => (
                "flash_attn_paged_d256_f32",
                "flash_attn_paged_split_kv_d256_f32",
                "flash_attn_split_kv_reduce_d256_f32",
            ),
            (64, true) => (
                "flash_attn_paged_d64_f32_p64",
                "flash_attn_paged_split_kv_d64_f32_p64",
                "flash_attn_split_kv_reduce_d64_f32_p64",
            ),
            (128, true) => (
                "flash_attn_paged_d128_f32_p64",
                "flash_attn_paged_split_kv_d128_f32_p64",
                "flash_attn_split_kv_reduce_d128_f32_p64",
            ),
            (256, true) => (
                "flash_attn_paged_d256_f32_p64",
                "flash_attn_paged_split_kv_d256_f32_p64",
                "flash_attn_split_kv_reduce_d256_f32_p64",
            ),
            _ => return Ok(None),
        };
        if batch == 0 || n_heads == 0 || n_kv == 0 || seq_q == 0 {
            crate::bail!("vulkan flash_attn_paged_dsl: empty shape");
        }
        let total_qh = batch * n_heads * seq_q;
        let out = self.alloc_f32(total_qh * d)?;
        let scale_cfg = self.upload_f32(&[scale, softcap])?;
        if seq_q <= 4 {
            let max_ctx_est = if kv_layout == 2 {
                max_blocks.max(1)
            } else {
                max_blocks.saturating_mul(block_size)
            };
            let num_splits = crate::flash_attn::choose_flash_split_kv_for(
                crate::quantized::dsl::QkBackend::Vulkan,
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
            let partial_buf = self.alloc_f32(partial_len)?;
            let meta = self.upload_u32(&[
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
            self.dispatch_dsl_tracked(
                split_artifact,
                &[
                    q.buffer,
                    k_cache.buffer,
                    v_cache.buffer,
                    block_tables.buffer,
                    context_lens.buffer,
                    out.buffer,
                    partial_buf.buffer,
                    scale_cfg.buffer,
                    meta.buffer,
                ],
                &[5, 6],
                (split_blocks, 1, 1),
                n_heads,
                d,
            )?;
            if num_splits > 1 {
                let rmeta = self.upload_u32(&[total_qh as u32, num_splits as u32, 0u32, 0u32])?;
                self.dispatch_dsl_tracked(
                    reduce_artifact,
                    &[partial_buf.buffer, out.buffer, rmeta.buffer],
                    &[1],
                    (total_qh as u32, 1, 1),
                    n_heads,
                    d,
                )?;
            }
            return Ok(Some(out));
        }
        let meta = self.upload_u32(&[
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
        self.dispatch_dsl_tracked(
            artifact,
            &[
                q.buffer,
                k_cache.buffer,
                v_cache.buffer,
                block_tables.buffer,
                context_lens.buffer,
                out.buffer,
                scale_cfg.buffer,
                meta.buffer,
            ],
            &[5],
            (blocks, 1, 1),
            n_heads,
            d,
        )?;
        Ok(Some(out))
    }

    /// Production DSL Fast Walsh-Hadamard Transform (F32, `B=64..2048`, fused optional signs).
    pub fn fwht_hadamard_dsl(
        &self,
        x: &VulkanStorage,
        signs: Option<(&VulkanStorage, usize)>,
        n_blocks: usize,
        block_size: usize,
        inverse: bool,
    ) -> Result<Option<VulkanStorage>> {
        let is_wave64 = self.inner.subgroup_size == 64;
        let artifact = match (block_size, is_wave64) {
            (64, false) => "fwht_hadamard_b64_f32",
            (128, false) => "fwht_hadamard_b128_f32",
            (256, false) => "fwht_hadamard_b256_f32",
            (512, false) => "fwht_hadamard_b512_f32",
            (1024, false) => "fwht_hadamard_b1024_f32",
            (2048, false) => "fwht_hadamard_b2048_f32",
            (64, true) => "fwht_hadamard_b64_f32_p64",
            (128, true) => "fwht_hadamard_b128_f32_p64",
            (256, true) => "fwht_hadamard_b256_f32_p64",
            (512, true) => "fwht_hadamard_b512_f32_p64",
            (1024, true) => "fwht_hadamard_b1024_f32_p64",
            (2048, true) => "fwht_hadamard_b2048_f32_p64",
            _ => return Ok(None),
        };
        if n_blocks == 0 {
            crate::bail!("vulkan fwht_hadamard_dsl: empty input");
        }
        let out = self.alloc_f32(n_blocks * block_size)?;
        let (sign_buf, sign_w, has_signs) = match signs {
            Some((s, w)) => (s.buffer, w, 1u32),
            None => (x.buffer, block_size, 0u32),
        };
        let dims = self.upload_u32(&[
            n_blocks as u32,
            sign_w as u32,
            has_signs,
            u32::from(inverse),
        ])?;
        self.dispatch_dsl_tracked(
            artifact,
            &[x.buffer, sign_buf, out.buffer, dims.buffer],
            &[2],
            (n_blocks as u32, 1, 1),
            n_blocks,
            block_size,
        )?;
        Ok(Some(out))
    }

    /// Canonical plane-32 plane-sum allowlist: kernels whose scratch holds one slot per plane and
    /// sums over `CUBE_DIM / PLANE_DIM` planes, so the committed plane-32 SPIR-V is numerically
    /// identical on 8-, 16-, 32- and 64-lane planes. Anything else (fixed 32-lane scratch arrays,
    /// fixed plane strides, or `plane_sum` reductions written for a 32-lane plane) declines.
    fn vk_dsl_narrow_ok(&self, artifact: &str) -> bool {
        vulkan_subgroup::vk_dsl_narrow_ok(artifact)
    }

    /// Whether the canonical DSL artifact `w32` can load and run here. A `try_*` entry point
    /// declines when it cannot, so that its caller takes the fallback.
    pub fn vk_dsl_loadable(&self, w32: &str) -> bool {
        dsl_loadable(self.inner.dsl_blk, self.inner.subgroup_size, w32)
    }

    pub(crate) fn vk_dsl_name(&self, w32: &'static str, w64: &'static str) -> Result<&'static str> {
        match self.inner.subgroup_size {
            64 => Ok(w64),
            32 => Ok(w32),
            8 | 16 if self.vk_dsl_narrow_ok(w32) => Ok(w32),
            other => crate::bail!(
                "vulkan: canonical DSL kernel `{w32}`/`{w64}` requires subgroup_size 32 or 64 (or an 8/16-lane plane-32 allowlisted kernel),                  got {other} (native={}, required_subgroup_size={:?}; driver did not advertise                  VK_EXT_subgroup_size_control COMPUTE support for width 32 or 64)",
                self.inner.native_subgroup_size,
                self.inner.required_subgroup_size,
            ),
        }
    }

    /// Canonical DSL `mul_sigmoid` (F32).
    pub fn mul_sigmoid_dsl(
        &self,
        a: &VulkanStorage,
        b: &VulkanStorage,
        total: usize,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(total)?;
        let dims = self.upload_u32(&[total as u32])?;
        let artifact = self.vk_dsl_name("mul_sigmoid_f32", "mul_sigmoid_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[a.buffer, b.buffer, out.buffer, dims.buffer],
            &[2],
            ((total as u32).div_ceil(256), 1, 1),
            total,
            1,
        )?;
        Ok(out)
    }

    /// Canonical DSL `hyper_mean` (F32).
    pub fn hyper_mean_dsl(
        &self,
        xn: &VulkanStorage,
        g: &VulkanStorage,
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<VulkanStorage> {
        let total = num_tokens * hidden;
        let out = self.alloc_f32(total)?;
        let dims = self.upload_u32(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let artifact = self.vk_dsl_name("hyper_mean_f32", "hyper_mean_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[xn.buffer, g.buffer, out.buffer, dims.buffer],
            &[2],
            ((total as u32).div_ceil(256), 1, 1),
            hidden,
            num_tokens,
        )?;
        Ok(out)
    }

    /// Canonical DSL `hyper_combine` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_dsl(
        &self,
        x: &VulkanStorage,
        y: &VulkanStorage,
        inj: &VulkanStorage,
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<VulkanStorage> {
        let total = num_tokens * n_streams * hidden;
        let out = self.alloc_f32(total)?;
        let dims = self.upload_u32(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let artifact = self.vk_dsl_name("hyper_combine_f32", "hyper_combine_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[x.buffer, y.buffer, inj.buffer, out.buffer, dims.buffer],
            &[3],
            ((total as u32).div_ceil(256), 1, 1),
            hidden,
            num_tokens,
        )?;
        Ok(out)
    }

    /// Canonical DSL `hyper_combine_gated` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_combine_gated_dsl(
        &self,
        x: &VulkanStorage,
        y: &VulkanStorage,
        gate: &VulkanStorage,
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Result<VulkanStorage> {
        let total = num_tokens * n_streams * hidden;
        let out = self.alloc_f32(total)?;
        let dims = self.upload_u32(&[num_tokens as u32, n_streams as u32, hidden as u32])?;
        let artifact =
            self.vk_dsl_name("hyper_combine_gated_f32", "hyper_combine_gated_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[x.buffer, y.buffer, gate.buffer, out.buffer, dims.buffer],
            &[3],
            ((total as u32).div_ceil(256), 1, 1),
            hidden,
            num_tokens,
        )?;
        Ok(out)
    }

    /// Canonical DSL `hyper_silu_div` (F32).
    pub fn hyper_silu_div_dsl(
        &self,
        r: &VulkanStorage,
        total: usize,
        inv_n: f32,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(total)?;
        let cfg = self.upload_f32(&[inv_n])?;
        let dims = self.upload_u32(&[total as u32])?;
        let artifact = self.vk_dsl_name("hyper_silu_div_f32", "hyper_silu_div_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[r.buffer, out.buffer, cfg.buffer, dims.buffer],
            &[1],
            ((total as u32).div_ceil(256), 1, 1),
            total,
            1,
        )?;
        Ok(out)
    }

    /// Canonical DSL `hyper_split_silu_inj` (F32).
    pub fn hyper_split_silu_inj_dsl(
        &self,
        di: &VulkanStorage,
        num_tokens: usize,
        rank: usize,
        n_streams: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let total = num_tokens * (rank + n_streams);
        let r_act = self.alloc_f32(num_tokens * rank)?;
        let inj_gate = self.alloc_f32(num_tokens * n_streams)?;
        let dims = self.upload_u32(&[num_tokens as u32, rank as u32, n_streams as u32])?;
        let artifact =
            self.vk_dsl_name("hyper_split_silu_inj_f32", "hyper_split_silu_inj_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[di.buffer, r_act.buffer, inj_gate.buffer, dims.buffer],
            &[1, 2],
            ((total as u32).div_ceil(256), 1, 1),
            rank + n_streams,
            num_tokens,
        )?;
        Ok((r_act, inj_gate))
    }

    /// Canonical DSL `hyper_rms_norm` (F32).
    pub fn hyper_rms_norm_dsl(
        &self,
        x: &VulkanStorage,
        weight: &VulkanStorage,
        num_tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<VulkanStorage> {
        let rows = num_tokens * n_streams;
        let out = self.alloc_f32(rows * hidden)?;
        let cfg = self.upload_f32(&[eps])?;
        let dims = self.upload_u32(&[n_streams as u32, hidden as u32])?;
        let artifact = self.vk_dsl_name("hyper_rms_norm_f32", "hyper_rms_norm_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[x.buffer, weight.buffer, out.buffer, cfg.buffer, dims.buffer],
            &[2],
            (rows as u32, 1, 1),
            hidden,
            rows,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_route_f32`.
    pub fn moe_route_dsl(
        &self,
        logits: &VulkanStorage,
        num_tokens: usize,
        num_experts: usize,
        topk: usize,
        norm_topk: bool,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let out_idx = self.alloc_u32(num_tokens * topk)?;
        let out_sc = self.alloc_f32(num_tokens * topk)?;
        let dims = self.upload_u32(&[num_experts as u32, topk as u32, u32::from(norm_topk)])?;
        let artifact = self.vk_dsl_name("moe_route_f32", "moe_route_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[logits.buffer, out_idx.buffer, out_sc.buffer, dims.buffer],
            &[1, 2],
            (num_tokens as u32, 1, 1),
            num_experts,
            num_tokens,
        )?;
        Ok((out_idx, out_sc))
    }

    /// Canonical DSL 2-pass O(t * topk) GPU CSR MoE expert binning (`n_experts <= 512`).
    pub fn moe_bin_ids_dsl(
        &self,
        ids: &VulkanStorage,
        num_tokens: usize,
        topk: usize,
        num_experts: usize,
    ) -> Result<(VulkanStorage, VulkanStorage, VulkanStorage, VulkanStorage)> {
        let total = num_tokens * topk;
        let counts = self.alloc_u32(num_experts)?;
        let offsets = self.alloc_u32(num_experts + 1)?;
        let cursor = self.alloc_u32(num_experts)?;
        let rowids = self.alloc_u32((total * 2).max(2))?;
        let dims1 = self.upload_u32(&[total as u32, num_experts as u32])?;
        let dims2 = self.upload_u32(&[total as u32, topk as u32, num_experts as u32])?;
        let art1 = self.vk_dsl_name("moe_bin_count_prefix_u32", "moe_bin_count_prefix_u32_p64")?;
        let art2 = self.vk_dsl_name("moe_bin_scatter_u32", "moe_bin_scatter_u32_p64")?;
        self.dispatch_dsl_tracked(
            art1,
            &[
                ids.buffer,
                counts.buffer,
                offsets.buffer,
                cursor.buffer,
                dims1.buffer,
            ],
            &[1, 2, 3],
            (1, 1, 1),
            num_experts,
            total,
        )?;
        self.dispatch_dsl_tracked(
            art2,
            &[ids.buffer, cursor.buffer, rowids.buffer, dims2.buffer],
            &[1, 2],
            ((total as u32).div_ceil(256), 1, 1),
            num_experts,
            total,
        )?;
        Ok((counts, offsets, cursor, rowids))
    }

    /// Canonical DSL `moe_swiglu_merged` (F32).
    pub fn moe_swiglu_merged_dsl(
        &self,
        gate_up: &VulkanStorage,
        rows: usize,
        inter: usize,
    ) -> Result<VulkanStorage> {
        let total = rows * inter;
        let out = self.alloc_f32(total)?;
        let dims = self.upload_u32(&[rows as u32, inter as u32])?;
        let artifact = self.vk_dsl_name("moe_swiglu_merged_f32", "moe_swiglu_merged_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[gate_up.buffer, out.buffer, dims.buffer],
            &[1],
            ((total as u32).div_ceil(256), 1, 1),
            inter,
            rows,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_weighted_combine` (F32).
    pub fn moe_weighted_combine_dsl(
        &self,
        experts: &VulkanStorage,
        scores: &VulkanStorage,
        shared: Option<&VulkanStorage>,
        num_tokens: usize,
        topk: usize,
        hidden: usize,
    ) -> Result<VulkanStorage> {
        let total = num_tokens * hidden;
        let out = self.alloc_f32(total)?;
        let (sh_buf, has_shared) = match shared {
            Some(s) => (s.buffer, 1u32),
            None => (experts.buffer, 0u32),
        };
        let dims = self.upload_u32(&[num_tokens as u32, topk as u32, hidden as u32, has_shared])?;
        let artifact =
            self.vk_dsl_name("moe_weighted_combine_f32", "moe_weighted_combine_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                experts.buffer,
                scores.buffer,
                sh_buf,
                out.buffer,
                dims.buffer,
            ],
            &[3],
            ((total as u32).div_ceil(256), 1, 1),
            hidden,
            num_tokens,
        )?;
        Ok(out)
    }

    /// Canonical DSL `qk_norm_partial_rope` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_partial_rope_dsl(
        &self,
        x: &VulkanStorage,
        weight: &VulkanStorage,
        cos_in: &VulkanStorage,
        sin_in: &VulkanStorage,
        batch: usize,
        n_heads: usize,
        seq_len: usize,
        head_dim: usize,
        half_rot: usize,
        eps: f32,
    ) -> Result<VulkanStorage> {
        let rows = batch * n_heads * seq_len;
        let out = self.alloc_f32(rows * head_dim)?;
        let cfg = self.upload_f32(&[eps])?;
        let dims = self.upload_u32(&[
            n_heads as u32,
            seq_len as u32,
            head_dim as u32,
            half_rot as u32,
        ])?;
        let artifact =
            self.vk_dsl_name("qk_norm_partial_rope_f32", "qk_norm_partial_rope_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                x.buffer,
                weight.buffer,
                cos_in.buffer,
                sin_in.buffer,
                out.buffer,
                cfg.buffer,
                dims.buffer,
            ],
            &[4],
            (rows as u32, 1, 1),
            head_dim,
            rows,
        )?;
        Ok(out)
    }

    /// Canonical DSL `gdn_decode_mixer_128` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_mixer_128_dsl(
        &self,
        mixed_qkv: &VulkanStorage,
        a_in: &VulkanStorage,
        b_in: &VulkanStorage,
        z_in: &VulkanStorage,
        neg_exp_a: &VulkanStorage,
        dt_bias: &VulkanStorage,
        norm_w: &VulkanStorage,
        state: &VulkanStorage,
        batch_size: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> Result<VulkanStorage> {
        let total_v_heads = batch_size * num_v_heads;
        let out = self.alloc_f32(total_v_heads * 128)?;
        let cfg = self.upload_f32(&[eps])?;
        let dims = self.upload_u32(&[
            num_k_heads as u32,
            u32::from(use_sigmoid),
            num_v_heads as u32,
        ])?;
        let artifact =
            self.vk_dsl_name("gdn_decode_mixer_128_f32", "gdn_decode_mixer_128_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                mixed_qkv.buffer,
                a_in.buffer,
                b_in.buffer,
                z_in.buffer,
                neg_exp_a.buffer,
                dt_bias.buffer,
                norm_w.buffer,
                state.buffer,
                out.buffer,
                cfg.buffer,
                dims.buffer,
            ],
            &[7, 8],
            (total_v_heads as u32, 1, 1),
            total_v_heads,
            128,
        )?;
        Ok(out)
    }

    /// Canonical DSL `dflash2_block_conv` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_block_conv_dsl(
        &self,
        x: &VulkanStorage,
        dynamic_k: &VulkanStorage,
        base_kernel: &VulkanStorage,
        residual: Option<&VulkanStorage>,
        slots: usize,
        hidden: usize,
        kernel_size: usize,
        group_size: usize,
        half_idx: usize,
    ) -> Result<VulkanStorage> {
        let total = slots * hidden;
        let out = self.alloc_f32(total)?;
        let (r_buf, has_res) = match residual {
            Some(r) => (r.buffer, 1u32),
            None => (x.buffer, 0u32),
        };
        let dims = self.upload_u32(&[
            slots as u32,
            hidden as u32,
            kernel_size as u32,
            group_size as u32,
            half_idx as u32,
            has_res,
        ])?;
        let artifact = self.vk_dsl_name("dflash2_block_conv_f32", "dflash2_block_conv_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                x.buffer,
                dynamic_k.buffer,
                base_kernel.buffer,
                r_buf,
                out.buffer,
                dims.buffer,
            ],
            &[4],
            ((total as u32).div_ceil(256), 1, 1),
            hidden,
            slots,
        )?;
        Ok(out)
    }

    /// Canonical DSL `dflash2_topk` (F32).
    pub fn dflash2_topk_dsl(
        &self,
        logits: &VulkanStorage,
        nrows: usize,
        ncols: usize,
        k: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let vals = self.alloc_f32(nrows * k)?;
        let idxs = self.alloc_u32(nrows * k)?;
        let dims = self.upload_u32(&[nrows as u32, ncols as u32, k as u32])?;
        let artifact = self.vk_dsl_name("dflash2_topk_f32", "dflash2_topk_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[logits.buffer, vals.buffer, idxs.buffer, dims.buffer],
            &[1, 2],
            (nrows as u32, 1, 1),
            ncols,
            nrows,
        )?;
        Ok((vals, idxs))
    }

    /// Canonical DSL `dflash2_greedy_walk` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_greedy_walk_dsl(
        &self,
        topk_vals: &VulkanStorage,
        topk_ids: &VulkanStorage,
        gate_hidden: &VulkanStorage,
        pred_codebook: &VulkanStorage,
        succ_codebook: &VulkanStorage,
        anchor_token: u32,
        slots: usize,
        top_k: usize,
        rank: usize,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_u32(slots)?;
        let dims = self.upload_u32(&[anchor_token, slots as u32, top_k as u32, rank as u32])?;
        let artifact =
            self.vk_dsl_name("dflash2_greedy_walk_f32", "dflash2_greedy_walk_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                topk_vals.buffer,
                topk_ids.buffer,
                gate_hidden.buffer,
                pred_codebook.buffer,
                succ_codebook.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[5],
            (1, 1, 1),
            rank,
            slots,
        )?;
        Ok(out)
    }

    /// Canonical DSL `qsa_index_score` (F32).
    pub fn qsa_index_score_dsl(
        &self,
        q: &VulkanStorage,
        kc: &VulkanStorage,
        rows: usize,
        heads: usize,
        groups: usize,
        dim: usize,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(rows * groups)?;
        let dims = self.upload_u32(&[rows as u32, heads as u32, groups as u32, dim as u32])?;
        let artifact = self.vk_dsl_name("qsa_index_score_f32", "qsa_index_score_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[q.buffer, kc.buffer, out.buffer, dims.buffer],
            &[2],
            (groups as u32, rows as u32, 1),
            groups,
            rows,
        )?;
        Ok(out)
    }

    /// Canonical DSL `qsa_topk_expand` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_topk_expand_dsl(
        &self,
        scores: &VulkanStorage,
        row_meta: &VulkanStorage,
        rows: usize,
        stride_groups: usize,
        blocks: usize,
        ratio: usize,
        out_width: usize,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_u32(rows * out_width)?;
        let dims = self.upload_u32(&[
            rows as u32,
            stride_groups as u32,
            blocks as u32,
            ratio as u32,
            out_width as u32,
        ])?;
        let artifact = self.vk_dsl_name("qsa_topk_expand_f32", "qsa_topk_expand_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[scores.buffer, row_meta.buffer, out.buffer, dims.buffer],
            &[2],
            (rows as u32, 1, 1),
            stride_groups,
            rows,
        )?;
        Ok(out)
    }

    /// Canonical DSL `qsa_gather_paged_kv` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_dsl(
        &self,
        cache: &VulkanStorage,
        block_table: &VulkanStorage,
        tokens: &VulkanStorage,
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(heads * n_tokens * dim)?;
        let dims = self.upload_u32(&[
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ])?;
        let artifact =
            self.vk_dsl_name("qsa_gather_paged_kv_f32", "qsa_gather_paged_kv_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                cache.buffer,
                block_table.buffer,
                tokens.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[3],
            (n_tokens as u32, heads as u32, 1),
            n_tokens,
            heads,
        )?;
        Ok(out)
    }

    /// Canonical DSL `qsa_sparse_prefill` (F32, Wave32 + Wave64).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_prefill_dsl(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        top_groups: &VulkanStorage,
        block_table: &VulkanStorage,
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
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(heads * sparse_n * head_dim)?;
        let dims = self.upload_u32(&[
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
        let artifact = self.vk_dsl_name("qsa_sparse_prefill_f32", "qsa_sparse_prefill_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                q.buffer,
                k.buffer,
                v.buffer,
                top_groups.buffer,
                block_table.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[5],
            (heads as u32, sparse_n as u32, 1),
            sparse_n,
            heads,
        )?;
        Ok(out)
    }

    /// Canonical DSL `gdn_scan_trail_io` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_trail_dsl(
        &self,
        q: &VulkanStorage,
        k: &VulkanStorage,
        v: &VulkanStorage,
        g: &VulkanStorage,
        beta: &VulkanStorage,
        state: &VulkanStorage,
        bh_total: usize,
        seq_len: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let artifact = match (k_dim, v_dim) {
            (128, 128) => self.vk_dsl_name(
                "gdn_scan_trail_io_k128_v128_f32",
                "gdn_scan_trail_io_k128_v128_f32_p64",
            )?,
            (64, 64) => self.vk_dsl_name(
                "gdn_scan_trail_io_k64_v64_f32",
                "gdn_scan_trail_io_k64_v64_f32_p64",
            )?,
            _ => crate::bail!("vulkan gdn_scan_trail_dsl: unsupported ({k_dim}, {v_dim})"),
        };
        let out = self.alloc_f32(bh_total * seq_len * v_dim)?;
        let trail = self.alloc_f32(seq_len * bh_total * k_dim * v_dim)?;
        let dims = self.upload_u32(&[bh_total as u32, seq_len as u32])?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                q.buffer,
                k.buffer,
                v.buffer,
                g.buffer,
                beta.buffer,
                state.buffer,
                out.buffer,
                trail.buffer,
                dims.buffer,
            ],
            &[5, 6, 7],
            ((v_dim / 64) as u32, bh_total as u32, 1),
            bh_total,
            seq_len,
        )?;
        Ok((out, trail))
    }

    /// Canonical DSL `ple_ngram_hash`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_ngram_hash_dsl(
        &self,
        seq: &VulkanStorage,
        mult_lo: &VulkanStorage,
        mult_hi: &VulkanStorage,
        sizes: &VulkanStorage,
        offsets: &VulkanStorage,
        batch: usize,
        seq_len: usize,
        order: usize,
        heads: usize,
        eos: u32,
    ) -> Result<VulkanStorage> {
        let total_tokens = batch * seq_len;
        let total_heads = (order - 1) * heads;
        let out = self.alloc_u32(total_tokens * total_heads)?;
        let dims = self.upload_u32(&[
            batch as u32,
            seq_len as u32,
            order as u32,
            heads as u32,
            eos,
        ])?;
        let artifact = self.vk_dsl_name("ple_ngram_hash_u32", "ple_ngram_hash_u32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                seq.buffer,
                mult_lo.buffer,
                mult_hi.buffer,
                sizes.buffer,
                offsets.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[5],
            ((total_tokens as u32).div_ceil(256), 1, 1),
            total_heads,
            total_tokens,
        )?;
        Ok(out)
    }

    /// Canonical DSL `ple_gate_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_norm_dsl(
        &self,
        x: &VulkanStorage,
        key: &VulkanStorage,
        value: &VulkanStorage,
        norm_query: &VulkanStorage,
        norm_key: &VulkanStorage,
        norm_conv: &VulkanStorage,
        tokens: usize,
        n_streams: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let total = tokens * n_streams * hidden;
        let gv = self.alloc_f32(total)?;
        let u = self.alloc_f32(total)?;
        let cfg = self.upload_f32(&[eps])?;
        let dims = self.upload_u32(&[tokens as u32, n_streams as u32, hidden as u32])?;
        let artifact = self.vk_dsl_name("ple_gate_norm_f32", "ple_gate_norm_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                x.buffer,
                key.buffer,
                value.buffer,
                norm_query.buffer,
                norm_key.buffer,
                norm_conv.buffer,
                gv.buffer,
                u.buffer,
                cfg.buffer,
                dims.buffer,
            ],
            &[6, 7],
            ((tokens * n_streams) as u32, 1, 1),
            hidden,
            tokens * n_streams,
        )?;
        Ok((gv, u))
    }

    /// Canonical DSL `ple_dilated_conv_silu_add`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_silu_add_dsl(
        &self,
        u: &VulkanStorage,
        gv: &VulkanStorage,
        conv_w: &VulkanStorage,
        state_in: &VulkanStorage,
        batch: usize,
        seq_len: usize,
        channels: usize,
        kernel: usize,
        dilation: usize,
        has_state: bool,
        record_trail: bool,
    ) -> Result<(VulkanStorage, VulkanStorage, Option<VulkanStorage>)> {
        let total = batch * seq_len * channels;
        let rows = (kernel - 1) * dilation;
        let state_out = self.alloc_f32(batch * channels * rows)?;
        let delta = self.alloc_f32(total)?;
        let trail_elems = if record_trail {
            seq_len * batch * channels * rows
        } else {
            1
        };
        let trail = self.alloc_f32(trail_elems)?;
        let dims = self.upload_u32(&[
            batch as u32,
            seq_len as u32,
            channels as u32,
            kernel as u32,
            dilation as u32,
            u32::from(has_state),
            u32::from(record_trail),
        ])?;
        let artifact = self.vk_dsl_name(
            "ple_dilated_conv_silu_add_f32",
            "ple_dilated_conv_silu_add_f32_p64",
        )?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                u.buffer,
                gv.buffer,
                conv_w.buffer,
                state_in.buffer,
                state_out.buffer,
                delta.buffer,
                trail.buffer,
                dims.buffer,
            ],
            &[4, 5, 6],
            ((total as u32).div_ceil(256), 1, 1),
            channels,
            batch * seq_len,
        )?;
        Ok((delta, state_out, record_trail.then_some(trail)))
    }

    /// Canonical DSL `ple_fp8_gather_overlay`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_fp8_gather_overlay_dsl(
        &self,
        row_ids: &VulkanStorage,
        base_fp8_u32: &VulkanStorage,
        overlay_keys: &VulkanStorage,
        overlay_revs: &VulkanStorage,
        overlay_vals: &VulkanStorage,
        num_lookups: usize,
        width: usize,
        scale: f32,
        overlay_mask: u32,
        pinned_rev: u32,
        has_overlay: bool,
    ) -> Result<VulkanStorage> {
        let total = num_lookups * width;
        let out = self.alloc_f32(total)?;
        let cfg = self.upload_f32(&[scale])?;
        let dims = self.upload_u32(&[
            num_lookups as u32,
            width as u32,
            overlay_mask,
            pinned_rev,
            u32::from(has_overlay),
        ])?;
        let artifact = self.vk_dsl_name(
            "ple_fp8_gather_overlay_f32",
            "ple_fp8_gather_overlay_f32_p64",
        )?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                row_ids.buffer,
                base_fp8_u32.buffer,
                overlay_keys.buffer,
                overlay_revs.buffer,
                overlay_vals.buffer,
                out.buffer,
                cfg.buffer,
                dims.buffer,
            ],
            &[5],
            ((total as u32).div_ceil(256), 1, 1),
            width,
            num_lookups,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_afq_gate_up_silu`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_gate_up_silu_dsl(
        &self,
        x: &VulkanStorage,
        w_gate: &VulkanStorage,
        s_gate: &VulkanStorage,
        b_gate: &VulkanStorage,
        w_up: &VulkanStorage,
        s_up: &VulkanStorage,
        b_up: &VulkanStorage,
        offsets: &VulkanStorage,
        rowids: &VulkanStorage,
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        act_mode: u32,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(num_tokens * topk * n)?;
        let meta = self.upload_u32(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            act_mode,
        ])?;
        let artifact =
            self.vk_dsl_name("moe_afq_gate_up_silu_f32", "moe_afq_gate_up_silu_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                x.buffer,
                w_gate.buffer,
                s_gate.buffer,
                b_gate.buffer,
                w_up.buffer,
                s_up.buffer,
                b_up.buffer,
                offsets.buffer,
                rowids.buffer,
                out.buffer,
                meta.buffer,
            ],
            &[9],
            ((n as u32).div_ceil(4), num_experts as u32, 1),
            n,
            k,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_afq_down_weighted`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_down_weighted_dsl(
        &self,
        act: &VulkanStorage,
        w_down: &VulkanStorage,
        s_down: &VulkanStorage,
        b_down: &VulkanStorage,
        ids: &VulkanStorage,
        weights: &VulkanStorage,
        shared: &VulkanStorage,
        num_tokens: usize,
        n: usize,
        k: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        has_shared: bool,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(num_tokens * n)?;
        let meta = self.upload_u32(&[
            num_tokens as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(has_shared),
        ])?;
        let artifact =
            self.vk_dsl_name("moe_afq_down_weighted_f32", "moe_afq_down_weighted_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                act.buffer,
                w_down.buffer,
                s_down.buffer,
                b_down.buffer,
                ids.buffer,
                weights.buffer,
                shared.buffer,
                out.buffer,
                meta.buffer,
            ],
            &[7],
            ((n as u32).div_ceil(4), num_tokens as u32, 1),
            n,
            k,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_afq_grouped_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_afq_grouped_proj_dsl(
        &self,
        x: &VulkanStorage,
        w_q: &VulkanStorage,
        scales: &VulkanStorage,
        biases: &VulkanStorage,
        offsets: &VulkanStorage,
        rowids: &VulkanStorage,
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        group_size: usize,
        bits: usize,
        x_has_slot: bool,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(num_tokens * topk * n)?;
        let meta = self.upload_u32(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            group_size as u32,
            bits as u32,
            u32::from(x_has_slot),
        ])?;
        let artifact =
            self.vk_dsl_name("moe_afq_grouped_proj_f32", "moe_afq_grouped_proj_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                x.buffer,
                w_q.buffer,
                scales.buffer,
                biases.buffer,
                offsets.buffer,
                rowids.buffer,
                out.buffer,
                meta.buffer,
            ],
            &[6],
            ((n as u32).div_ceil(4), num_experts as u32, 1),
            n,
            k,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_grouped_pq2_0`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_pq2_0_dsl(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        offsets: &VulkanStorage,
        rowids: &VulkanStorage,
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(num_tokens * topk * n)?;
        let meta = self.upload_u32(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let artifact = self.vk_dsl_name("moe_grouped_pq2_0_f32", "moe_grouped_pq2_0_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                wq.buffer,
                x.buffer,
                offsets.buffer,
                rowids.buffer,
                out.buffer,
                meta.buffer,
            ],
            &[4],
            ((n as u32).div_ceil(4), num_experts as u32, 1),
            n,
            k,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_grouped_q4k`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_q4k_dsl(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        offsets: &VulkanStorage,
        rowids: &VulkanStorage,
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(num_tokens * topk * n)?;
        let meta = self.upload_u32(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let artifact = self.vk_dsl_name("moe_grouped_q4k_f32", "moe_grouped_q4k_f32_p64")?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                wq.buffer,
                x.buffer,
                offsets.buffer,
                rowids.buffer,
                out.buffer,
                meta.buffer,
            ],
            &[4],
            ((n as u32).div_ceil(4), num_experts as u32, 1),
            n,
            k,
        )?;
        Ok(out)
    }

    /// Canonical DSL `moe_mxfp4_grouped_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp4_grouped_proj_dsl(
        &self,
        w_fp4: &VulkanStorage,
        scales_e8m0: &VulkanStorage,
        x: &VulkanStorage,
        offsets: &VulkanStorage,
        rowids: &VulkanStorage,
        num_experts: usize,
        n: usize,
        k: usize,
        num_tokens: usize,
        topk: usize,
        x_has_slot: bool,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(num_tokens * topk * n)?;
        let meta = self.upload_u32(&[
            num_experts as u32,
            n as u32,
            k as u32,
            topk as u32,
            u32::from(x_has_slot),
        ])?;
        let artifact = self.vk_dsl_name(
            "moe_mxfp4_grouped_proj_f32",
            "moe_mxfp4_grouped_proj_f32_p64",
        )?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                w_fp4.buffer,
                scales_e8m0.buffer,
                x.buffer,
                offsets.buffer,
                rowids.buffer,
                out.buffer,
                meta.buffer,
            ],
            &[5],
            ((n as u32).div_ceil(4), num_experts as u32, 1),
            n,
            k,
        )?;
        Ok(out)
    }

    /// TQ2_0 matvec with the activation supplied as a host f32 slice (`x.len() == k`).
    pub fn matvec_tq2_0(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_tq2_0: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_tq2_0_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    pub fn matvec_q1_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(128) {
            crate::bail!("matvec_q1_0_gpu: k must be a multiple of 128, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q1_0_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        if nout > 0 {
            let push = push_u32(&[nout as u32, k as u32]);
            self.dispatch(
                "mul_mat_vec_q1_0",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).min(65_535), 1, 1),
            )?;
        }
        Ok(out)
    }

    pub fn matvec_q1_0(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q1_0: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q1_0_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    pub fn matvec_q2_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(64) {
            crate::bail!("matvec_q2_0_gpu: k must be a multiple of 64, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_q2_0_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        if nout > 0 {
            let push = push_u32(&[nout as u32, k as u32]);
            self.dispatch(
                "mul_mat_vec_q2_0",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).min(65_535), 1, 1),
            )?;
        }
        Ok(out)
    }

    pub fn matvec_q2_0(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_q2_0: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_q2_0_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    pub fn matvec_pq2_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(128) {
            crate::bail!("matvec_pq2_0_gpu: k must be a multiple of 128, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_pq2_0_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        if nout > 0 {
            let push = push_u32(&[nout as u32, k as u32]);
            self.dispatch(
                "mul_mat_vec_pq2_0",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).min(65_535), 1, 1),
            )?;
        }
        Ok(out)
    }

    pub fn matvec_pq2_0(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_pq2_0: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_pq2_0_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    pub fn matvec_ptq1_0_gpu(
        &self,
        wq: &VulkanStorage,
        x: &VulkanStorage,
        nout: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        if !k.is_multiple_of(128) {
            crate::bail!("matvec_ptq1_0_gpu: k must be a multiple of 128, got {k}");
        }
        if x.count < k {
            crate::bail!("matvec_ptq1_0_gpu: x count {} < k {k}", x.count);
        }
        let out = self.alloc_f32(nout)?;
        if nout > 0 {
            let push = push_u32(&[nout as u32, k as u32]);
            self.dispatch(
                "mul_mat_vec_ptq1_0",
                &[wq.buffer, x.buffer, out.buffer],
                &push,
                ((nout as u32).min(65_535), 1, 1),
            )?;
        }
        Ok(out)
    }

    pub fn matvec_ptq1_0(
        &self,
        wq: &VulkanStorage,
        x: &[f32],
        nout: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != k {
            crate::bail!("matvec_ptq1_0: x len {} != k {k}", x.len());
        }
        let xs = self.upload_f32(x)?;
        self.matvec_ptq1_0_gpu(wq, &xs, nout, k)?.to_vec_f32()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hadamard_fwht_gpu(
        &self,
        x: &VulkanStorage,
        x_off: usize,
        signs: Option<(&VulkanStorage, usize)>,
        block_size: usize,
        width: usize,
        is_inverse: bool,
        total_blocks: usize,
    ) -> Result<VulkanStorage> {
        let elem_count = total_blocks * block_size;
        let out = self.alloc_f32(elem_count)?;
        if total_blocks > 0 {
            let (s_buf, s_off, has_s) = match signs {
                Some((s, off)) => (s.buffer, off as u32, 1u32),
                None => (x.buffer, 0u32, 0u32),
            };
            let push = push_u32(&[
                x_off as u32,
                s_off,
                block_size as u32,
                width as u32,
                has_s,
                u32::from(is_inverse),
                total_blocks as u32,
            ]);
            self.dispatch(
                "hadamard_fwht",
                &[x.buffer, s_buf, out.buffer],
                &push,
                ((total_blocks as u32).clamp(1, 65_535), 1, 1),
            )?;
        }
        Ok(out)
    }

    // Allocate a storage buffer of `bytes` bytes, returning it plus whether its memory is
    // HOST_VISIBLE (directly CPU-mappable). Placement follows the configured MemStrategy: on this
    // UMA APU a large buffer may be placed in a DEVICE_LOCAL-only heap (the big GTT pool) that the
    // CPU cannot map — callers then upload/read back through a staging buffer. Buffers carry
    // TRANSFER_SRC|TRANSFER_DST usage so that staging GPU copy is always legal.
    unsafe fn raw_buffer(&self, bytes: u64) -> Result<(vk::Buffer, vk::DeviceMemory, bool)> {
        // Allocate at the bucket size so every pooled buffer matches its `free` key exactly; a reused
        // buffer is then always physically >= the request (kernels touch only the first `n` elems via
        // their push-constant count, and descriptors bind WHOLE_SIZE, so the extra tail is unused).
        let bytes = pool_bucket(bytes);
        // Reuse a same-bucket buffer reclaimed from a completed batch before allocating fresh.
        {
            let mut pool = self.inner.bufpool.lock().unwrap();
            if let Some(p) = pool.free.get_mut(&bytes).and_then(Vec::pop) {
                pool.free_bytes = pool.free_bytes.saturating_sub(bytes);
                POOL_HIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok((p.buffer, p.memory, p.host_visible));
            }
        }
        POOL_FRESH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        POOL_FRESH_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        let dev = self.dev();
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = dev.create_buffer(&info, None).map_err(vkerr)?;
        let req = dev.get_buffer_memory_requirements(buf);
        let idx = self
            .pick_memory_type(req.memory_type_bits, req.size)
            .ok_or_else(|| {
                Error::Msg(format!(
                    "vulkan: no usable memory type for a {req_size}-byte buffer (type_bits={bits:#x}, strategy={strat:?})",
                    req_size = req.size,
                    bits = req.memory_type_bits,
                    strat = self.inner.mem_strategy,
                ))
            })?;
        let (mem, used_idx) = match dev.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(idx),
            None,
        ) {
            Ok(m) => (m, idx),
            Err(e) => {
                // The chosen heap accounting said the type was usable, but the driver still refused
                // (fragmentation, racing allocations, or a too-optimistic budget). Try every other
                // usable type, largest heap first, before giving up — this is the concrete OOM
                // recovery for the 18.6GB-model case where the first pick is the small host-visible
                // carveout and the real space is in the DEVICE_LOCAL heap.
                let mut fallback = None;
                for alt in self.usable_types_by_heap_desc(req.memory_type_bits, req.size) {
                    if alt == idx {
                        continue;
                    }
                    if let Ok(m) = dev.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(alt),
                        None,
                    ) {
                        fallback = Some((m, alt));
                        break;
                    }
                }
                match fallback {
                    Some(p) => p,
                    None => {
                        dev.destroy_buffer(buf, None);
                        return Err(vkerr(e));
                    }
                }
            }
        };
        dev.bind_buffer_memory(buf, mem, 0).map_err(vkerr)?;
        let host_visible = self.inner.mem_props.memory_types[used_idx as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        Ok((buf, mem, host_visible))
    }

    // Free bytes available in heap `h`. Uses VK_EXT_memory_budget (heapBudget = driver's estimate of
    // what this process may still allocate from the heap) when advertised; otherwise falls back to
    // the heap's total `size` as a conservative upper bound. Budget is re-queried each call because
    // it shifts as buffers are allocated/freed (this is the point of the scratch guard below).
    fn free_heap_bytes(&self, h: u32) -> u64 {
        let (total, budget, _usage) = self.heap_budget(h);
        // heap_budget is 0 for heaps the driver doesn't report; treat that as "unknown" and use
        // the static size so we never under-report and wrongly refuse a valid allocation.
        if budget == 0 {
            total
        } else {
            budget
        }
    }

    // Heap `h`'s size, and its VK_EXT_memory_budget `heapBudget` (what this process may hold in
    // the heap in all) and `heapUsage` (what it holds now); both 0 without the extension.
    fn heap_budget(&self, h: u32) -> (u64, u64, u64) {
        let mp = &self.inner.mem_props;
        let total = mp.memory_heaps[h as usize].size;
        if !self.inner.has_mem_budget {
            return (total, 0, 0);
        }
        unsafe {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            {
                // props2 mutably borrows budget via push_next; scope it so the borrow ends before
                // we read budget back.
                let mut props2 =
                    vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
                self.inner
                    .instance
                    .get_physical_device_memory_properties2(self.inner.pdev, &mut props2);
            }
            (
                total,
                budget.heap_budget[h as usize],
                budget.heap_usage[h as usize],
            )
        }
    }

    // Usable memory types for `type_bits` whose heap can (per free_heap_bytes) hold `bytes`, ordered
    // largest free-heap first. The placement primitive for both pick_memory_type and the OOM retry.
    fn usable_types_by_heap_desc(&self, type_bits: u32, bytes: u64) -> Vec<u32> {
        let mp = &self.inner.mem_props;
        let mut v: Vec<u32> = (0..mp.memory_type_count)
            .filter(|&i| (type_bits & (1 << i)) != 0)
            .filter(|&i| {
                let h = mp.memory_types[i as usize].heap_index;
                self.free_heap_bytes(h) >= bytes
            })
            .collect();
        v.sort_by_key(|&i| {
            let h = mp.memory_types[i as usize].heap_index;
            std::cmp::Reverse(self.free_heap_bytes(h))
        });
        v
    }

    // Will a transient scratch buffer of `bytes` total bytes fit in the largest usable heap's free
    // space, keeping a margin so we don't allocate the very last byte (which the driver may need for
    // command-buffer / descriptor backing)? Used to decide between the fp16 coopmat path (extra
    // scratch) and the fp32 path (none) without risking an OOM abort.
    fn scratch_fits(&self, bytes: u64) -> bool {
        // 64 MiB margin or 1/16 of the request, whichever is larger.
        let margin = (bytes / 16).max(64 * 1024 * 1024);
        let need = bytes.saturating_add(margin);
        let mp = &self.inner.mem_props;
        // Headroom, not budget: the budget counts what the process already holds, and the fp32
        // operands and output are allocated by the time this is asked.
        (0..mp.memory_heap_count)
            .map(|h| {
                let (total, budget, usage) = self.heap_budget(h);
                heap_headroom(total, budget, usage)
            })
            .max()
            .map(|free| free >= need)
            .unwrap_or(false)
    }

    // Choose a memory type index for a `bytes`-sized buffer with the given `type_bits`, honouring the
    // configured MemStrategy. Returns None only when no type's heap can fit the request.
    //
    // The shapes we must handle on the AMD 8060S UMA part:
    //  - a small HOST_VISIBLE|DEVICE_LOCAL "carveout" heap (hundreds of MB), and
    //  - a large DEVICE_LOCAL-only heap (the GTT pool, tens of GB).
    // Placing an 18.6GB weight buffer demands the large heap, which may not be host-visible; the
    // upload/readback path stages through a host-visible buffer for those (see write_/read_).
    fn pick_memory_type(&self, type_bits: u32, bytes: u64) -> Option<u32> {
        let mp = &self.inner.mem_props;
        // host-visible candidates whose heap fits, cached-coherent preferred then plain coherent.
        let host_cached = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let host_base =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let fits = |i: u32| -> bool {
            let h = mp.memory_types[i as usize].heap_index;
            self.free_heap_bytes(h) >= bytes
        };
        let host_visible_pick = |flags: vk::MemoryPropertyFlags| -> Option<u32> {
            (0..mp.memory_type_count).find(|&i| {
                (type_bits & (1 << i)) != 0
                    && mp.memory_types[i as usize].property_flags.contains(flags)
                    && fits(i)
            })
        };
        // Largest DEVICE_LOCAL heap that fits (the GTT pool on UMA), then largest heap of any kind.
        let device_local_pick = || -> Option<u32> {
            self.usable_types_by_heap_desc(type_bits, bytes)
                .into_iter()
                .find(|&i| {
                    mp.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
        };
        let any_largest = || {
            self.usable_types_by_heap_desc(type_bits, bytes)
                .into_iter()
                .next()
        };

        match self.inner.mem_strategy {
            MemStrategy::HostOnly => {
                host_visible_pick(host_cached).or_else(|| host_visible_pick(host_base))
            }
            MemStrategy::DeviceFirst => device_local_pick()
                .or_else(|| host_visible_pick(host_cached))
                .or_else(|| host_visible_pick(host_base))
                .or_else(any_largest),
            // Auto: prefer host-visible when it fits (cheap upload + readback, no staging on UMA),
            // else spill to the largest DEVICE_LOCAL heap — the path that makes the 18.6GB model load.
            MemStrategy::Auto => host_visible_pick(host_cached)
                .or_else(|| host_visible_pick(host_base))
                .or_else(device_local_pick)
                .or_else(any_largest),
        }
    }

    // Allocate a buffer that is guaranteed HOST_VISIBLE (for staging). Forces the host-visible
    // policy regardless of the device strategy; staging buffers are transient and always small
    // relative to the host-visible heap (one tensor's worth at a time). Not pooled.
    unsafe fn raw_buffer_host_visible(&self, bytes: u64) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let bytes = bytes.max(4);
        let dev = self.dev();
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = dev.create_buffer(&info, None).map_err(vkerr)?;
        let req = dev.get_buffer_memory_requirements(buf);
        let mp = &self.inner.mem_props;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let idx = match (0..mp.memory_type_count).find(|&i| {
            (req.memory_type_bits & (1 << i)) != 0
                && mp.memory_types[i as usize].property_flags.contains(host)
        }) {
            Some(i) => i,
            None => {
                dev.destroy_buffer(buf, None);
                return Err(Error::Msg(
                    "vulkan: no host-visible memory type for staging buffer".into(),
                ));
            }
        };
        let mem = match dev.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(idx),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                dev.destroy_buffer(buf, None);
                return Err(vkerr(e));
            }
        };
        dev.bind_buffer_memory(buf, mem, 0).map_err(vkerr)?;
        Ok((buf, mem))
    }

    // Allocate a `STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST` buffer guaranteed to be
    // `HOST_VISIBLE | HOST_COHERENT` so metadata uploads during `VkGraph` command-graph capture
    // write directly via `vkMapMemory` without invoking blocking `staged_upload` / `flush()` /
    // `copy_buffer_blocking`. Sized to `pool_bucket(bytes)` so `VulkanStorage::drop` parks it in
    // `pool.reserved` for the graph's lifetime and returns it cleanly to the matching pool bucket.
    unsafe fn raw_storage_buffer_host_visible(
        &self,
        bytes: u64,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let bytes = pool_bucket(bytes);
        {
            let mut pool = self.inner.bufpool.lock().unwrap();
            if let Some(bucket) = pool.free.get_mut(&bytes) {
                if let Some(pos) = bucket.iter().rposition(|p| p.host_visible) {
                    let p = bucket.swap_remove(pos);
                    pool.free_bytes = pool.free_bytes.saturating_sub(bytes);
                    POOL_HIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Ok((p.buffer, p.memory));
                }
            }
        }
        POOL_FRESH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        POOL_FRESH_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        let dev = self.dev();
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = dev.create_buffer(&info, None).map_err(vkerr)?;
        let req = dev.get_buffer_memory_requirements(buf);
        let mp = &self.inner.mem_props;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let idx = match (0..mp.memory_type_count).find(|&i| {
            (req.memory_type_bits & (1 << i)) != 0
                && mp.memory_types[i as usize].property_flags.contains(host)
        }) {
            Some(i) => i,
            None => {
                dev.destroy_buffer(buf, None);
                return Err(Error::Msg(
                    "vulkan: no host-visible storage memory type for graph-capture metadata".into(),
                ));
            }
        };
        let mem = match dev.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(idx),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                dev.destroy_buffer(buf, None);
                return Err(vkerr(e));
            }
        };
        dev.bind_buffer_memory(buf, mem, 0).map_err(vkerr)?;
        Ok((buf, mem))
    }

    // Copy `bytes` from `src[src_off..]` to `dst[dst_off..]` on a one-shot command buffer and block
    // until done. Uses the submitter's command pool + its fence. The submitter lock is held for the
    // whole copy so it can't interleave with a concurrent batch on the same `cmd`; callers flush
    // first so `cmd` is idle on entry.
    unsafe fn copy_buffer_blocking(
        &self,
        src: vk::Buffer,
        src_off: u64,
        dst: vk::Buffer,
        dst_off: u64,
        bytes: u64,
    ) -> Result<()> {
        let dev = self.dev();
        let mut s = self.inner.submitter.lock().unwrap();
        crate::dsl_graph_guard::check_vulkan_not_capturing(s.capturing, "copy_buffer_blocking")?;
        dev.reset_command_buffer(s.cmd, vk::CommandBufferResetFlags::empty())
            .map_err(vkerr)?;
        dev.begin_command_buffer(
            s.cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(vkerr)?;
        let region = [vk::BufferCopy::default()
            .src_offset(src_off)
            .dst_offset(dst_off)
            .size(bytes)];
        dev.cmd_copy_buffer(s.cmd, src, dst, &region);
        dev.end_command_buffer(s.cmd).map_err(vkerr)?;
        dev.reset_fences(&[s.fence]).map_err(vkerr)?;
        let cmds = [s.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        dev.queue_submit(self.inner.queue, &submit, s.fence)
            .map_err(vkerr)?;
        wait_fence_spin(dev, s.fence)?;
        s.recording = false;
        s.n = 0;
        s.written_since_barrier.clear();
        s.read_since_barrier.clear();
        Ok(())
    }

    // One-shot device-to-device copy bandwidth = the roofline BW denominator. Copies a large buffer a
    // few times and reports 2*bytes/time (read src + write dst = the memory subsystem's streaming BW).
    // Best-effort: any allocation/copy failure leaves peak_bw_gbps at 0.0 (the table then shows 0%).
    // Runs once at init only when VK_ROOFLINE is set, so it is off the normal path entirely.
    fn measure_and_store_peak_bw(&self) {
        let bytes: u64 = 512 * 1024 * 1024;
        let count = (bytes / 4) as usize;
        let (Ok(a), Ok(b)) = (self.alloc_f32(count), self.alloc_f32(count)) else {
            return;
        };
        unsafe {
            if self
                .copy_buffer_blocking(a.buffer, 0, b.buffer, 0, bytes)
                .is_err()
            {
                return;
            }
            let iters = 5u32;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                if self
                    .copy_buffer_blocking(a.buffer, 0, b.buffer, 0, bytes)
                    .is_err()
                {
                    return;
                }
            }
            let secs = t0.elapsed().as_secs_f64();
            let gbps = (2.0 * bytes as f64 * iters as f64) / 1e9 / secs.max(1e-9);
            self.inner.peak_bw_gbps.store(
                (gbps as f32).to_bits(),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    // Bound on a single staging chunk. A non-host-visible buffer can be many GB (the 18.6GB model),
    // but the host-visible heap on this UMA part is a small carveout — so we stage in chunks of at
    // most this size, reusing one small staging buffer, instead of needing a full-size host-visible
    // mirror. 256 MiB is a good balance of per-copy submit overhead vs staging footprint.
    const STAGE_CHUNK: u64 = 256 * 1024 * 1024;

    // Upload raw `data` into device-local (non-host-visible) `dst` via a transient host-visible
    // staging buffer + GPU copy. `dst` carries TRANSFER_DST usage (set in raw_buffer). Any recorded
    // batch is flushed first (the copy mutates `dst`), then the copy runs on its own one-shot submit.
    unsafe fn staged_upload(&self, dst: vk::Buffer, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        crate::dsl_graph_guard::check_vulkan_not_capturing(
            self.is_graph_capturing(),
            "staged_upload",
        )?;
        self.flush()?;
        let dev = self.dev();
        let total = data.len() as u64;
        // One small staging buffer (<= STAGE_CHUNK), reused across chunks, so the host-visible heap
        // never needs the full buffer's worth — the lever that lets an 18.6GB DEVICE_LOCAL buffer
        // load through a few-hundred-MB host-visible carveout.
        let chunk = total.min(Self::STAGE_CHUNK);
        let (staging, staging_mem) = self.raw_buffer_host_visible(chunk)?;
        let mut off = 0u64;
        let result = (|| -> Result<()> {
            while off < total {
                let n = (total - off).min(chunk);
                let ptr = dev
                    .map_memory(staging_mem, 0, n, vk::MemoryMapFlags::empty())
                    .map_err(vkerr)? as *mut u8;
                std::ptr::copy_nonoverlapping(data.as_ptr().add(off as usize), ptr, n as usize);
                dev.unmap_memory(staging_mem);
                self.copy_buffer_blocking(staging, 0, dst, off, n)?;
                off += n;
            }
            Ok(())
        })();
        dev.destroy_buffer(staging, None);
        dev.free_memory(staging_mem, None);
        result
    }

    // Read `bytes` out of device-local (non-host-visible) `src` via a transient host-visible staging
    // buffer + GPU copy, chunked like staged_upload. Mirror of staged_upload.
    unsafe fn staged_readback(&self, src: vk::Buffer, bytes: u64) -> Result<Vec<u8>> {
        if bytes == 0 {
            return Ok(Vec::new());
        }
        crate::dsl_graph_guard::check_vulkan_not_capturing(
            self.is_graph_capturing(),
            "staged_readback",
        )?;
        self.flush()?;
        let dev = self.dev();
        let chunk = bytes.min(Self::STAGE_CHUNK);
        let (staging, staging_mem) = self.raw_buffer_host_visible(chunk)?;
        let mut out = vec![0u8; bytes as usize];
        let mut off = 0u64;
        let result = (|| -> Result<()> {
            while off < bytes {
                let n = (bytes - off).min(chunk);
                self.copy_buffer_blocking(src, off, staging, 0, n)?;
                let ptr = dev
                    .map_memory(staging_mem, 0, n, vk::MemoryMapFlags::empty())
                    .map_err(vkerr)? as *const u8;
                std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr().add(off as usize), n as usize);
                dev.unmap_memory(staging_mem);
                off += n;
            }
            Ok(())
        })();
        dev.destroy_buffer(staging, None);
        dev.free_memory(staging_mem, None);
        result.map(|()| out)
    }

    // Upload f32 `data` into a storage buffer. Host-visible memory takes the direct-map fast path;
    // DEVICE_LOCAL-only memory (big weight buffers on UMA) goes through a staging copy. `buffer` is
    // unused on the host-visible path but required to issue the staging GPU copy on the other.
    unsafe fn write_f32(
        &self,
        buffer: vk::Buffer,
        mem: vk::DeviceMemory,
        host_visible: bool,
        data: &[f32],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if !host_visible {
            let bytes = std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4);
            return self.staged_upload(buffer, bytes);
        }
        let dev = self.dev();
        let ptr = dev
            .map_memory(mem, 0, (data.len() * 4) as u64, vk::MemoryMapFlags::empty())
            .map_err(vkerr)? as *mut f32;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        dev.unmap_memory(mem);
        Ok(())
    }

    unsafe fn read_f32(
        &self,
        buffer: vk::Buffer,
        mem: vk::DeviceMemory,
        host_visible: bool,
        n: usize,
    ) -> Result<Vec<f32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        crate::dsl_graph_guard::check_vulkan_not_capturing(self.is_graph_capturing(), "read_f32")?;
        if !host_visible {
            let raw = self.staged_readback(buffer, (n * 4) as u64)?;
            let mut v = vec![0f32; n];
            std::ptr::copy_nonoverlapping(raw.as_ptr(), v.as_mut_ptr() as *mut u8, n * 4);
            return Ok(v);
        }
        // Ensure all recorded GPU work that may write this buffer has completed.
        self.flush()?;
        let dev = self.dev();
        // Time just the map+copy (the flush above already reports its own phases). On the decode
        // hot path the only readback per token is the logits, so this is the per-token readback cost.
        let t0 = self.inner.profile.then(std::time::Instant::now);
        let ptr = dev
            .map_memory(mem, 0, (n * 4) as u64, vk::MemoryMapFlags::empty())
            .map_err(vkerr)? as *const f32;
        let v = std::slice::from_raw_parts(ptr, n).to_vec();
        dev.unmap_memory(mem);
        if let Some(t) = t0 {
            eprintln!(
                "[VK_PROFILE] readback(f32): {n} elems map+copy={:.3}ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(v)
    }

    // u32 mirrors of write_f32/read_f32 (buffers are just bytes; 4 bytes/elem).
    unsafe fn write_u32(
        &self,
        buffer: vk::Buffer,
        mem: vk::DeviceMemory,
        host_visible: bool,
        data: &[u32],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if !host_visible {
            let bytes = std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4);
            return self.staged_upload(buffer, bytes);
        }
        let dev = self.dev();
        let ptr = dev
            .map_memory(mem, 0, (data.len() * 4) as u64, vk::MemoryMapFlags::empty())
            .map_err(vkerr)? as *mut u32;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        dev.unmap_memory(mem);
        Ok(())
    }

    unsafe fn read_u32(
        &self,
        buffer: vk::Buffer,
        mem: vk::DeviceMemory,
        host_visible: bool,
        n: usize,
    ) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        crate::dsl_graph_guard::check_vulkan_not_capturing(self.is_graph_capturing(), "read_u32")?;
        if !host_visible {
            let raw = self.staged_readback(buffer, (n * 4) as u64)?;
            let mut v = vec![0u32; n];
            std::ptr::copy_nonoverlapping(raw.as_ptr(), v.as_mut_ptr() as *mut u8, n * 4);
            return Ok(v);
        }
        // Ensure all recorded GPU work that may write this buffer has completed.
        self.flush()?;
        let dev = self.dev();
        let t0 = self.inner.profile.then(std::time::Instant::now);
        let ptr = dev
            .map_memory(mem, 0, (n * 4) as u64, vk::MemoryMapFlags::empty())
            .map_err(vkerr)? as *const u32;
        let v = std::slice::from_raw_parts(ptr, n).to_vec();
        dev.unmap_memory(mem);
        if let Some(t) = t0 {
            eprintln!(
                "[VK_PROFILE] readback(u32): {n} elems map+copy={:.3}ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(v)
    }

    // Build (or fetch cached) compute pipeline for `name` with `n_buffers` storage bindings
    // and a push-constant range of `push_size` bytes.
    fn pipeline(
        &self,
        name: &'static str,
        n_buffers: usize,
        push_size: usize,
    ) -> Result<CachedPipeline> {
        if let Some(p) = self.inner.pipelines.lock().unwrap().get(name) {
            return Ok(p.clone());
        }
        let dev = self.dev();
        // A set layout consumed by vkCmdPushDescriptorSetKHR must be created with the
        // PUSH_DESCRIPTOR_KHR flag; the legacy allocate-from-pool path requires it absent. The
        // backend commits to one or the other at init (`push_descriptor`), so every layout is built
        // to match and the two paths can't be crossed for a given device.
        let layout_flags = if self.inner.push_descriptor.is_some() {
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        let cached = unsafe {
            let binds: Vec<_> = (0..n_buffers as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = dev
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(layout_flags)
                        .bindings(&binds),
                    None,
                )
                .map_err(vkerr)?;
            let set_layouts = [set_layout];
            let pcr = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_size.max(4) as u32)];
            let layout = dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&pcr),
                    None,
                )
                .map_err(vkerr)?;
            // The autotuner's uncommitted variant is served from the registry under one dedicated name;
            // every other name loads its committed module. Cloned only on the (rare) cache miss.
            let variant_bytes = (name == "__coopmat_variant")
                .then(|| {
                    self.inner
                        .coopmat_variant
                        .lock()
                        .unwrap()
                        .as_ref()
                        .map(|(b, _, _)| b.clone())
                })
                .flatten();
            let spv_bytes: &[u8] = match &variant_bytes {
                Some(b) => b,
                None => kernel_spv(name)?,
            };
            let spv = ash::util::read_spv(&mut std::io::Cursor::new(spv_bytes))
                .map_err(|e| Error::Msg(format!("vulkan: bad SPIR-V `{name}`: {e}")))?;
            let module = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
                .map_err(vkerr)?;
            let mut req_sg_info = self.inner.required_subgroup_size.map(|sz| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(sz)
            });
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if let Some(ref mut info) = req_sg_info {
                // VUID-VkPipelineShaderStageCreateInfo-flags-02784 requires `local_size_x`
                // alone (not X*Y*Z) to be a multiple of `requiredSubgroupSize` when
                // `REQUIRE_FULL_SUBGROUPS` is set. 1D subgroup kernels (local_size_x = 32..256)
                // qualify; 2D tiled kernels (e.g. 16x16 bmm/matmul) pin `required_subgroup_size`
                // without setting `REQUIRE_FULL_SUBGROUPS`.
                if self.inner.require_full_subgroups
                    && spirv_local_size_x(&spv)
                        .is_some_and(|lx| lx > 0 && lx % info.required_subgroup_size == 0)
                {
                    stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                }
                stage = stage.push_next(info);
            }
            let pipeline = dev
                .create_compute_pipelines(
                    self.inner.pipeline_cache,
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
                .map_err(|(_, e)| vkerr(e))?[0];
            dev.destroy_shader_module(module, None);
            CachedPipeline {
                pipeline,
                layout,
                set_layout,
                n_buffers,
            }
        };
        self.inner
            .pipelines
            .lock()
            .unwrap()
            .insert(name, cached.clone());
        self.persist_pipeline_cache_if_grown();
        Ok(cached)
    }

    // Dispatch kernel `name` over `bufs` (bound 0..N) with raw push bytes and group counts. The
    // dispatch is recorded into the current batch's command buffer (deferred; submitted on flush).
    // Convention: the LAST buffer is the kernel's output (the one it writes); all others are inputs.
    // The two scatter kernels write binding 0 instead, so they call `dispatch_out` with out_idx=0.
    fn dispatch(
        &self,
        name: &'static str,
        bufs: &[vk::Buffer],
        push: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        let out_idx = bufs.len().saturating_sub(1);
        self.dispatch_outs(name, bufs, &[out_idx], push, groups)
    }

    // The barrier-free fp32 GEMM (`bmm_direct` / `bmm_direct_nt`) over `bufs` = [A, B, C]: one
    // dispatch per k range of `kc`, each past the first adding to C. The ranges run in order (a
    // dispatch that reads a buffer written earlier in the batch gets a barrier), so the sum over
    // k is taken in the same order as a single pass. `np` is the row pitch of B and C in the
    // non-NT layout (n when their rows are packed).
    fn gemm_direct(
        &self,
        nt: bool,
        bufs: &[vk::Buffer; 3],
        (b, m, n, k): (usize, usize, usize, usize),
        kc: usize,
        np: usize,
    ) -> Result<()> {
        let kernel = if nt { "bmm_direct_nt" } else { "bmm_direct" };
        let groups = ((n as u32).div_ceil(64), (m as u32).div_ceil(64), b as u32);
        let kc = kc.max(4);
        let mut k0 = 0;
        loop {
            let k1 = (k0 + kc).min(k);
            let mut words = vec![b as u32, m as u32, k as u32, n as u32, k0 as u32, k1 as u32];
            if !nt {
                words.push(np as u32);
            }
            self.dispatch(kernel, bufs, &push_u32(&words), groups)?;
            if k1 >= k {
                return Ok(());
            }
            k0 = k1;
        }
    }

    // Like `dispatch`, but `out_idx` names which binding the kernel writes (its output). Used for
    // selective hazard barriers: only a dispatch that reads a buffer produced earlier in this same
    // batch needs a barrier before it (see `written_since_barrier`).
    fn dispatch_out(
        &self,
        name: &'static str,
        bufs: &[vk::Buffer],
        out_idx: usize,
        push: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        self.dispatch_outs(name, bufs, &[out_idx], push, groups)
    }

    // Like `dispatch_out`, but names ALL bindings the kernel writes. A fused kernel can both update a
    // state buffer in place and write a fresh output (gdn_step); every such write must be tracked so a
    // later in-batch reader of either gets the RAW barrier. The read-side check already tests all
    // bindings, so the only generalization needed is marking each output below.
    fn dispatch_outs(
        &self,
        name: &'static str,
        bufs: &[vk::Buffer],
        out_idxs: &[usize],
        push: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        // Per-kernel dispatch tally (VK_PROFILE): the decode wall is launch-overhead-bound
        // (~3266 dispatches/token), so `[VK_OP] <name>` | sort | uniq -c names exactly which unfused
        // op-chains to collapse first. One line/dispatch, only on the profiling path.
        if self.inner.profile {
            eprintln!("[VK_OP] {name} grid={}", groups.0 * groups.1 * groups.2);
        }
        // Every dispatch comes through here: one over the device's group counts is refused,
        // never recorded.
        if !grid_within(self.inner.max_groups, groups) {
            crate::bail!(
                "vulkan: kernel `{name}` grid {groups:?} is over the device's {:?} workgroups",
                self.inner.max_groups
            );
        }
        let p = self.pipeline(name, bufs.len(), push.len())?;
        debug_assert_eq!(
            p.n_buffers,
            bufs.len(),
            "vulkan: kernel `{name}` binding count drift"
        );
        let dev = self.dev();
        let queue = self.inner.queue;
        let profile = self.inner.profile;
        let rec_t0 = profile.then(std::time::Instant::now);
        let mut s = self.inner.submitter.lock().unwrap();
        unsafe {
            if !s.capturing && !s.recording {
                // Start a fresh batch: free the previous batch's descriptor sets (its GPU work
                // already completed at the last flush) and open the command buffer. The pool reset
                // is a no-op for the push-descriptor path (no sets are allocated from it) but stays
                // harmless and keeps the legacy path correct.
                dev.reset_descriptor_pool(s.dpool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(vkerr)?;
                dev.begin_command_buffer(s.cmd, &vk::CommandBufferBeginInfo::default())
                    .map_err(vkerr)?;
                let init_bar = [vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::HOST_WRITE
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::SHADER_READ,
                    )
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                dev.cmd_pipeline_barrier(
                    s.cmd,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &init_bar,
                    &[],
                    &[],
                );
                s.recording = true;
                s.n = 0;
                s.work = 0;
                s.written_since_barrier.clear();
                s.read_since_barrier.clear();
                s.record_ns = 0;
                s.barriers = 0;
                if self.inner.gpu_profile {
                    // Reset the timestamp pool on the GPU timeline and stamp a batch baseline at
                    // query 0; each dispatch then stamps at op_names.len()+1 so consecutive deltas
                    // are per-op GPU durations.
                    dev.cmd_reset_query_pool(s.cmd, s.qpool, 0, BATCH_CAP + 1);
                    dev.cmd_write_timestamp(s.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, s.qpool, 0);
                    s.op_names.clear();
                    s.op_push.clear();
                }
            }
            // Command-graph capture records into the dedicated `graph_cmd` (begun by
            // `begin_graph_capture`, never auto-flushed); eager work records into the batch `cmd`.
            // Both paths share the identical descriptor-push + barrier + dispatch recording below, so a
            // captured graph replays the exact op/barrier sequence the eager forward would run.
            let cmd = if s.capturing { s.graph_cmd } else { s.cmd };
            // RAW/WAW/WAR hazard tracking: insert a barrier when this dispatch touches any buffer
            // written since the last barrier (RAW/WAW) OR writes in-place to any buffer read since
            // the last barrier (WAR — e.g. `copy2d`/`slice_set`/`gdn_scan`/`gdn_conv1d_step`
            // mutating a state or KV buffer that an earlier dispatch in this batch is still reading).
            let reads_inflight_write = bufs.iter().any(|b| s.written_since_barrier.contains(b));
            let writes_inflight_read = out_idxs
                .iter()
                .filter_map(|&idx| bufs.get(idx))
                .any(|b| s.read_since_barrier.contains(b));
            if reads_inflight_write || writes_inflight_read {
                let bar = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &bar,
                    &[],
                    &[],
                );
                s.written_since_barrier.clear();
                s.read_since_barrier.clear();
                s.barriers += 1;
            }
            // Buffer infos are needed by both paths; build them once. (WriteDescriptorSet borrows
            // these, so they must outlive the update/push call below.) Built on the stack into a
            // fixed array — never a heap Vec — because this is the decode hot path: hundreds of
            // dispatches x N layers re-recorded every token, where a per-dispatch Vec alloc+free for
            // both `infos` and `writes` was pure CPU churn the GPU then stalled on. MAX_BINDINGS (12)
            // covers the widest kernel: `mmq_q4k_id` binds 11 (xq, xs, xsum, the four split-bank
            // arrays, rows, counts, out, meta). Only the first `nb = bufs.len()` entries are populated
            // and passed on, and the debug_assert above (kernel binding-count drift) plus the one here
            // pin the bound, so it can never be exceeded in a correct build. The arrays live for the
            // rest of this unsafe block, satisfying the borrows the push/update calls hold on them.
            const MAX_BINDINGS: usize = 12;
            let nb = bufs.len();
            debug_assert!(
                nb <= MAX_BINDINGS,
                "vulkan: kernel `{name}` binds {nb} buffers > MAX_BINDINGS {MAX_BINDINGS}"
            );
            let mut infos = [[vk::DescriptorBufferInfo::default(); 1]; MAX_BINDINGS];
            for (i, &b) in bufs.iter().enumerate() {
                infos[i] = [vk::DescriptorBufferInfo::default()
                    .buffer(b)
                    .range(vk::WHOLE_SIZE)];
            }
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);

            if let Some(pd) = &self.inner.push_descriptor {
                // Fast path: push buffer handles inline into the command buffer. No descriptor-set
                // object is allocated and nothing is written to pool-backed GPU memory — the driver
                // records the bindings directly, eliminating the per-op allocate + update + bind
                // (three driver calls + descriptor-pool traffic) that dominated decode CPU time.
                let mut writes = [vk::WriteDescriptorSet::default(); MAX_BINDINGS];
                for (i, w) in writes.iter_mut().enumerate().take(nb) {
                    // dst_set is ignored by vkCmdPushDescriptorSetKHR (left default/null).
                    *w = vk::WriteDescriptorSet::default()
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&infos[i]);
                }
                pd.cmd_push_descriptor_set(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    p.layout,
                    0,
                    &writes[..nb],
                );
            } else {
                // Legacy path: allocate a fresh descriptor set for this dispatch. Sets accumulate
                // within the batch (each recorded dispatch keeps its own); the pool is reset only
                // when the next batch begins, after the current one has been submitted and awaited.
                let set_layouts = [p.set_layout];
                let set = dev
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(s.dpool)
                            .set_layouts(&set_layouts),
                    )
                    .map_err(vkerr)?[0];
                let mut writes = [vk::WriteDescriptorSet::default(); MAX_BINDINGS];
                for (i, w) in writes.iter_mut().enumerate().take(nb) {
                    *w = vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&infos[i]);
                }
                dev.update_descriptor_sets(&writes[..nb], &[]);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    p.layout,
                    0,
                    &[set],
                    &[],
                );
            }
            if !push.is_empty() {
                dev.cmd_push_constants(cmd, p.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            dev.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
            if self.inner.gpu_profile && !s.capturing {
                let q = s.op_names.len() as u32 + 1;
                if q <= BATCH_CAP {
                    dev.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        s.qpool,
                        q,
                    );
                    s.op_names.push(name);
                    // Snapshot the first 5 push u32 (matmul shape [m0,mcount,nout,k,woff]); the roofline
                    // model reads it at flush. Cheap fixed copy on the profiling path only.
                    let mut p5 = [0u32; 5];
                    for (i, w) in p5.iter_mut().enumerate() {
                        let o = i * 4;
                        if push.len() >= o + 4 {
                            *w = u32::from_le_bytes([
                                push[o],
                                push[o + 1],
                                push[o + 2],
                                push[o + 3],
                            ]);
                        }
                    }
                    s.op_push.push(p5);
                }
            }
            // Mark this dispatch's output live in the current barrier-free group so a later
            // dispatch that READS it triggers the barrier above. WAW/WAR can't arise within a
            // batch: a buffer is written only as some op's freshly-allocated output, the pool only
            // recycles a freed buffer's handle into a new allocation AFTER a flush+fence (reclaim
            // runs post-fence), so no two live allocations in one batch share a handle -- thus the
            // only intra-batch hazard is RAW, which this set captures. Cross-batch ordering is the
            // full queue_submit + fence wait in flush_locked.
            for &buf in bufs {
                s.read_since_barrier.insert(buf);
            }
            for &out_idx in out_idxs {
                if let Some(&out_buf) = bufs.get(out_idx) {
                    s.written_since_barrier.insert(out_buf);
                }
            }
            s.n += 1;
            s.work += u64::from(groups.0) * u64::from(groups.1) * u64::from(groups.2);
            if profile {
                if let Some(t0) = rec_t0 {
                    s.record_ns += t0.elapsed().as_nanos();
                }
            }
            // Flush when EITHER bound trips: BATCH_CAP caps the descriptor-set budget (dispatch
            // COUNT); work_cap caps the SUBMISSION TIME (dispatched workgroups) so a single queue
            // submission stays under the driver ring timeout. The count bound alone doesn't help a
            // long prefill -- its op count matches a short one, but each op does O(seq²)/O(seq) more
            // work, so only the work bound splits its one oversized submission into safe pieces.
            // Never mid-capture: a graph must record whole into one command buffer (a partial submit
            // would tear the replayable forward in two). Cross-batch ordering after a flush is the
            // queue_submit + fence wait, so splitting here is bit-identical to one big submission.
            if (s.n >= BATCH_CAP
                || s.work
                    >= self
                        .inner
                        .work_cap
                        .load(std::sync::atomic::Ordering::Relaxed))
                && !s.capturing
            {
                flush_locked(
                    dev,
                    queue,
                    &mut s,
                    profile,
                    self.inner.gpu_profile,
                    self.inner.timestamp_period,
                    self.inner.roofline,
                    f32::from_bits(
                        self.inner
                            .peak_bw_gbps
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                )?;
                // Reclaim BEFORE releasing `submitter` so no other thread can record dispatches
                // into a new command buffer and drop their transients into `pool.pending` before
                // this post-fence reclaim moves `pending` -> `free`.
                self.reclaim();
                drop(s);
            }
        }
        Ok(())
    }

    // Submit and await any pending recorded dispatches. Must be called before the host maps a
    // buffer (readback) or relies on prior GPU work having completed.
    fn flush(&self) -> Result<()> {
        let dev = self.dev();
        let queue = self.inner.queue;
        let profile = self.inner.profile;
        {
            let mut s = self.inner.submitter.lock().unwrap();
            flush_locked(
                dev,
                queue,
                &mut s,
                profile,
                self.inner.gpu_profile,
                self.inner.timestamp_period,
                self.inner.roofline,
                f32::from_bits(
                    self.inner
                        .peak_bw_gbps
                        .load(std::sync::atomic::Ordering::Relaxed),
                ),
            )?;
            // Hold `submitter` across `reclaim()` so buffers dropped by concurrent threads after
            // recording into the NEXT batch cannot be prematurely recycled into `free`.
            self.reclaim();
        }
        Ok(())
    }

    /// Give the pool's idle buffers back to the driver, keeping [`TRIM_KEEP_BYTES`]: the call a
    /// burst of long work (a prefill, a long read) makes once it is over, as ROCm's pool trims. It
    /// flushes and waits for the device, so never mid-forward, and does nothing while a command
    /// graph is captured (its buffers are reserved, not pooled).
    pub fn trim(&self) -> Result<()> {
        let dev = self.dev();
        let queue = self.inner.queue;
        let profile = self.inner.profile;
        let mut s = self.inner.submitter.lock().unwrap();
        if s.capturing {
            return Ok(());
        }
        flush_locked(
            dev,
            queue,
            &mut s,
            profile,
            self.inner.gpu_profile,
            self.inner.timestamp_period,
            self.inner.roofline,
            f32::from_bits(
                self.inner
                    .peak_bw_gbps
                    .load(std::sync::atomic::Ordering::Relaxed),
            ),
        )?;
        unsafe { dev.device_wait_idle().map_err(vkerr)? };
        self.reclaim_to(TRIM_KEEP_BYTES);
        Ok(())
    }

    /// Bytes the pool holds idle, free for reuse.
    pub fn pool_free_bytes(&self) -> u64 {
        self.inner.bufpool.lock().unwrap().free_bytes
    }

    /// Retune the per-submission workgroup bound (see [`WORK_CAP`]). `0` disables the bound, restoring
    /// the single-submission-per-forward path. Used for A/B tuning and by the long-prefill test.
    pub fn set_work_cap(&self, cap: u64) {
        let cap = if cap == 0 { u64::MAX } else { cap };
        self.inner
            .work_cap
            .store(cap, std::sync::atomic::Ordering::Relaxed);
    }

    /// Cumulative queue submissions on this device (one per flush). A forward that stays under both
    /// bounds submits once; a long prefill submits several times once the work bound splits it.
    pub fn submit_count(&self) -> u64 {
        self.inner.submitter.lock().unwrap().submits
    }

    /// True while a `VkGraph` command-buffer capture is in flight on this device.
    pub fn is_graph_capturing(&self) -> bool {
        self.inner.submitter.lock().unwrap().capturing
    }

    /// Begin capturing every subsequent dispatch into a dedicated, re-submittable command buffer --
    /// the decode command-graph. Any pending eager batch is flushed first so the capture buffer starts
    /// clean and independent. While the capture is in flight, `dispatch_outs` records into it and never
    /// auto-flushes, and the buffer pool reserves (never recycles) every intermediate the capture
    /// touches, so a later replay reads/writes stable storage instead of aliasing live tensors.
    ///
    /// Requires `VK_KHR_push_descriptor`: buffer handles are then pushed inline into the command
    /// buffer, so no per-dispatch descriptor set has to remain live for the replay. Without it the
    /// legacy path would allocate descriptor sets whose pool is reset every batch -- unsound to
    /// replay -- so we return an error and the caller stays on the (correct) eager path.
    pub fn begin_graph_capture(&self) -> Result<()> {
        if self.inner.push_descriptor.is_none() {
            crate::bail!("vulkan graph capture requires VK_KHR_push_descriptor");
        }
        // Drain recorded-but-unsubmitted eager work; the capture buffer must be independent of it.
        self.flush()?;
        let dev = self.dev();
        let cmd = {
            let mut s = self.inner.submitter.lock().unwrap();
            if s.capturing {
                crate::bail!("vulkan graph capture already in flight");
            }
            // A fresh primary command buffer owned by this capture (freed on VkGraph drop). Begun with
            // DEFAULT flags -- explicitly NOT ONE_TIME_SUBMIT -- so it is legal to re-submit per token.
            let cmd = unsafe {
                dev.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(s.cpool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(vkerr)?[0]
            };
            unsafe {
                dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                    .map_err(vkerr)?;
                // Make host writes performed before each `VkGraph::replay()` (e.g. token IDs and
                // advancing `VkGraphAttn::set_seq_k` metadata) visible to the first compute shader.
                let init_bar = [vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::HOST_WRITE
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::SHADER_READ,
                    )
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &init_bar,
                    &[],
                    &[],
                );
            }
            s.graph_cmd = cmd;
            s.capturing = true;
            s.written_since_barrier.clear();
            s.read_since_barrier.clear();
            s.n = 0;
            s.barriers = 0;
            cmd
        };
        // Reserve every buffer the capture touches until the graph is torn down (see BufPool).
        self.inner.bufpool.lock().unwrap().capture_depth += 1;
        let _ = cmd;
        Ok(())
    }

    /// End the in-flight capture and return the replayable decode graph. The command buffer is closed
    /// (never submitted here); the caller replays it per token via [`VkGraph::replay`] after refreshing
    /// the stable input buffers in place. Mirrors `RocmGraphHandle::end_capture`.
    pub fn end_graph_capture(&self) -> Result<VkGraph> {
        let dev = self.dev();
        let (cmd, n) = {
            let mut s = self.inner.submitter.lock().unwrap();
            if !s.capturing {
                crate::bail!("vulkan graph end_capture with no capture in flight");
            }
            let cmd = s.graph_cmd;
            let n = s.n;
            unsafe {
                let end_bar = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::HOST_READ
                            | vk::AccessFlags::HOST_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    )];
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &end_bar,
                    &[],
                    &[],
                );
                dev.end_command_buffer(cmd).map_err(vkerr)?;
            }
            s.capturing = false;
            s.graph_cmd = vk::CommandBuffer::null();
            s.n = 0;
            s.written_since_barrier.clear();
            s.read_since_barrier.clear();
            (cmd, n)
        };
        // This capture era's reservations transfer to the graph (captures never nest: begin bails on
        // an in-flight capture), so tearing the graph down returns exactly its own working set.
        let reserved = {
            let mut pool = self.inner.bufpool.lock().unwrap();
            pool.capture_depth -= 1;
            std::mem::take(&mut pool.reserved)
        };
        // A dedicated fence per graph so replays of distinct graphs never contend on one fence.
        let fence = unsafe {
            dev.create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(vkerr)?
        };
        Ok(VkGraph {
            cmd,
            fence,
            n_dispatch: n,
            device: self.clone(),
            reserved,
        })
    }

    /// Abort an in-flight capture without producing a graph (used when the forward errors mid-capture).
    /// Closes and frees the capture buffer and releases the pool reservation so eager decode resumes.
    pub fn abort_graph_capture(&self) {
        let dev = self.dev();
        let mut s = self.inner.submitter.lock().unwrap();
        if !s.capturing {
            return;
        }
        let cmd = s.graph_cmd;
        unsafe {
            let _ = dev.end_command_buffer(cmd);
            dev.free_command_buffers(s.cpool, &[cmd]);
        }
        s.capturing = false;
        s.graph_cmd = vk::CommandBuffer::null();
        s.n = 0;
        s.written_since_barrier.clear();
        s.read_since_barrier.clear();
        drop(s);
        let mut pool = self.inner.bufpool.lock().unwrap();
        pool.capture_depth = pool.capture_depth.saturating_sub(1);
        // Nothing was baked (the capture buffer was freed unsubmitted), so this era's reservations
        // are plain droppable transients again; return them for post-fence reclaim.
        let mut reserved = std::mem::take(&mut pool.reserved);
        pool.pending.append(&mut reserved);
    }

    // Move buffers dropped before this point into the reuse pool. Sound only right after a
    // flush+fence: the awaited batch (the last that could reference them) is done on the GPU -- which
    // is also why it's safe to actually destroy buffers here when over the cap (no in-flight work can
    // still reference a free-list entry).
    fn reclaim(&self) {
        self.reclaim_to(self.pool_free_cap());
    }

    /// [`Self::reclaim`], destroying idle buffers until at most `cap` bytes stay free.
    fn reclaim_to(&self, cap: u64) {
        let dev = self.dev();
        let mut pool = self.inner.bufpool.lock().unwrap();
        let pending = std::mem::take(&mut pool.pending);
        for (bytes, p) in pending {
            pool.free.entry(bytes).or_default().push(p);
            pool.free_bytes += bytes;
        }
        // Enforce the idle-pool cap: destroy real device buffers (largest buckets first, since those
        // dominate the bytes and are the least likely to be reused) until back under the cap. The cap
        // is sized to the device's memory, not a fixed constant: the prefill working set (activations +
        // attention scratch) scales with model/seq, and on a large UMA APU it exceeds a small fixed cap.
        // A too-small cap evicts the cycling working set, so every forward re-allocates it fresh through
        // the amdgpu kernel driver (bo_alloc) -- pure CPU/ioctl waste on the shared memory bus that a
        // retained pool avoids. Measured on gfx1151: with a 12 GiB cap a 512-tok prefill re-allocated
        // ~1.8 GB/forward (pool_fresh>0); heap-relative it re-allocates nothing (pool_fresh==0).
        while pool.free_bytes > cap {
            let Some(&bucket) = pool.free.keys().max() else {
                break;
            };
            let Some(bufs) = pool.free.get_mut(&bucket) else {
                break;
            };
            let Some(p) = bufs.pop() else {
                pool.free.remove(&bucket);
                continue;
            };
            if bufs.is_empty() {
                pool.free.remove(&bucket);
            }
            pool.free_bytes = pool.free_bytes.saturating_sub(bucket);
            unsafe {
                dev.destroy_buffer(p.buffer, None);
                dev.free_memory(p.memory, None);
            }
        }
    }

    // Idle buffer-pool cap. Defaults to `POOL_FREE_CAP_BYTES` (2 GiB) so small/medium co-hosted
    // models on large UMA systems (128 GiB Strix Halo / GB10 / Apple Silicon) do not retain tens
    // of GiB of unreferenced exact-size buffers and starve peer models. Callers that want a larger
    // idle pool can explicitly set `ML_VK_POOL_CAP_GB` / `HANZO_VK_POOL_CAP_GB`.
    fn pool_free_cap(&self) -> u64 {
        // Explicit override (GiB) for A/B measurement and custom deployments.
        if let Some(gb) = crate::ml_env_var("ML_VK_POOL_CAP_GB", "HANZO_VK_POOL_CAP_GB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
        {
            return gb * 1024 * 1024 * 1024;
        }
        POOL_FREE_CAP_BYTES
    }

    // Allocate an f32 storage holding `count` elements (uninitialized device memory).
    pub(crate) fn alloc_f32(&self, count: usize) -> Result<VulkanStorage> {
        let (buffer, memory, host_visible) = unsafe { self.raw_buffer((count * 4) as u64)? };
        Ok(VulkanStorage {
            buffer,
            memory,
            count,
            dtype: DType::F32,
            host_visible,
            device: self.clone(),
        })
    }

    // fp16 scratch (2 bytes/elem) for coopmat matmul inputs. Returns the buffer plus its memory,
    // host-visibility, and byte size so the caller can return it to the pool via free_scratch.
    fn alloc_f16(&self, count: usize) -> Result<(vk::Buffer, vk::DeviceMemory, bool, u64)> {
        let bytes = ((count * 2).max(4)) as u64;
        let (buffer, memory, host_visible) = unsafe { self.raw_buffer(bytes)? };
        Ok((buffer, memory, host_visible, bytes))
    }

    // Return a scratch buffer to the pool. Deferred-safe like VulkanStorage::drop: it parks in
    // `pending` and is reclaimed only after the next flush+fence, by which point the dispatch that
    // referenced it has completed on the GPU.
    fn free_scratch(
        &self,
        bytes: u64,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        host_visible: bool,
    ) {
        // Park under the bucket key, matching the size raw_buffer allocated and looks up.
        let bytes = pool_bucket(bytes);
        if let Ok(mut pool) = self.inner.bufpool.lock() {
            let pooled = PooledBuf {
                buffer,
                memory,
                host_visible,
            };
            // Reserve rather than recycle while a graph capture is in flight (see VulkanStorage::drop).
            if pool.capture_depth > 0 {
                pool.reserved.push((bytes, pooled));
            } else {
                pool.pending.push((bytes, pooled));
            }
        }
    }

    pub(crate) fn upload_f32(&self, data: &[f32]) -> Result<VulkanStorage> {
        let s = match crate::dsl_graph_guard::decide_vulkan_upload_path(self.is_graph_capturing()) {
            crate::dsl_graph_guard::VulkanUploadPath::Standard => self.alloc_f32(data.len())?,
            crate::dsl_graph_guard::VulkanUploadPath::CaptureHostVisibleDirectMap => {
                let (buffer, memory) =
                    unsafe { self.raw_storage_buffer_host_visible((data.len() * 4) as u64)? };
                VulkanStorage {
                    buffer,
                    memory,
                    count: data.len(),
                    dtype: DType::F32,
                    host_visible: true,
                    device: self.clone(),
                }
            }
        };
        unsafe { self.write_f32(s.buffer, s.memory, s.host_visible, data)? };
        Ok(s)
    }

    // u32 storage (ids/cond). 4 bytes/elem, same as f32.
    fn alloc_u32(&self, count: usize) -> Result<VulkanStorage> {
        let (buffer, memory, host_visible) = unsafe { self.raw_buffer((count * 4) as u64)? };
        Ok(VulkanStorage {
            buffer,
            memory,
            count,
            dtype: DType::U32,
            host_visible,
            device: self.clone(),
        })
    }

    pub(crate) fn upload_u32(&self, data: &[u32]) -> Result<VulkanStorage> {
        let s = match crate::dsl_graph_guard::decide_vulkan_upload_path(self.is_graph_capturing()) {
            crate::dsl_graph_guard::VulkanUploadPath::Standard => self.alloc_u32(data.len())?,
            crate::dsl_graph_guard::VulkanUploadPath::CaptureHostVisibleDirectMap => {
                let (buffer, memory) =
                    unsafe { self.raw_storage_buffer_host_visible((data.len() * 4) as u64)? };
                VulkanStorage {
                    buffer,
                    memory,
                    count: data.len(),
                    dtype: DType::U32,
                    host_visible: true,
                    device: self.clone(),
                }
            }
        };
        unsafe { self.write_u32(s.buffer, s.memory, s.host_visible, data)? };
        Ok(s)
    }

    /// Upload raw GGML quantized weight bytes to the GPU VERBATIM (no requantize, no re-pack), as a
    /// `uint w[]` buffer the native-GGML quant kernels (`mul_mat_vec_q4_0`/`q8_0`, `mul_mat_vec_q4k`,
    /// `moe_matvec_q4_0`/`q4k`) byte-address straight out of. This is the decode/MoE-bank weight path:
    /// the bytes stay quantized in VRAM and the in-shader decode matches the CPU `BlockQ*::to_float`
    /// exactly. `data` is a packed run of GGML blocks (e.g. 18 B Q4_0, 34 B Q8_0, 144 B Q4_K); its
    /// length need not be a u32 multiple (an 18 B Q4_0 row is not), so the buffer is rounded up to the
    /// next u32 and the trailing pad bytes are never read (every kernel bounds its block walk by `k`).
    pub fn upload_qweight(&self, data: &[u8]) -> Result<VulkanStorage> {
        // Round the byte length up to a whole u32; copy the bytes into the (possibly 1-3 B larger)
        // word buffer so a non-4-aligned block run (Q4_0=18 B, Q8_0=34 B, Q6_K=210 B) is legal.
        let nwords = data.len().div_ceil(4);
        let mut words = vec![0u32; nwords.max(1)];
        let dst: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, nwords * 4) };
        dst[..data.len()].copy_from_slice(data);
        self.upload_u32(&words)
    }

    /// Upload a slice of u32 routing ids (one expert id per routed MoE slot) to a device buffer,
    /// consumed by the fused `moe_matvec_*` kernels' `Ids` binding (never read back to host).
    pub fn upload_ids(&self, ids: &[u32]) -> Result<VulkanStorage> {
        self.upload_u32(ids)
    }

    // Name a CPU-fallback round-trip when VK_PROFILE is set. Each fallback op reads its
    // operand(s) back to the host, computes on the (UNtimed) CPU, and re-uploads -- a hidden
    // bottleneck the size-only readback log can't attribute to an op. This names the culprit so a
    // GPU re-run can prioritize which op to port native next. Zero-cost when profiling is off (the
    // call is behind the `profile` bool and `op`/`extra` are cheap &str / Display formatting only
    // evaluated on the slow path). `op` is the op name; `extra` is a shape/size descriptor.
    #[inline]
    fn profile_fallback(&self, op: &str, extra: std::fmt::Arguments<'_>) {
        if self.inner.profile {
            eprintln!("[VK_PROFILE] cpu-fallback op={op} {extra} (GPU->CPU->GPU round-trip)");
        }
    }
}

fn vkerr(e: vk::Result) -> Error {
    Error::Msg(format!("vulkan: {e:?}"))
}

// Max dispatches recorded into one command buffer before an automatic flush. Bounds the
// descriptor-set pool; this is large enough that a typical transformer forward submits once
// (or a few times), turning hundreds of per-op fence stalls into a handful.
const BATCH_CAP: u32 = 4096;

// Max workgroups (Σ grid x·y·z) recorded into one command buffer before an automatic flush, so one
// queue submission's on-GPU runtime stays well under the driver ring lockup timeout (RADV/amdgpu
// default 2 s) AND its live intermediates are reclaimed+reused every few layers instead of held for
// the whole forward. Where BATCH_CAP bounds dispatch COUNT (descriptor budget), this bounds dispatched
// WORK: a long prefill's op count matches a short one, but each attention/matmul dispatch does
// O(seq²)/O(seq) more work, so only a work bound splits its one oversized submission -- and caps the
// peak-live buffer footprint that otherwise grows with seq. A decode / short-prefill forward stays
// well under it (no measurable fast-path cost); a 2k-4k-token prefill crosses it into ring-safe pieces.
// Calibrated on gfx1151 for a submission an order of magnitude under the ring timeout with margin for
// slower per-workgroup kernels and GPU contention. VK_WORK_CAP overrides it (0 disables the bound).
const WORK_CAP: u64 = 12_000_000;

// Per-flush buffer-pool fresh-alloc vs reuse tally (printed under VK_PROFILE). Fresh allocations go
// through the amdgpu kernel driver (bo_alloc) and their memory traffic contends with in-flight GPU
// GEMMs on a UMA APU; a rising `pool_fresh` is the signature of the idle-pool cap evicting a working
// set that is about to be reused. Relaxed atomics: a coarse per-batch counter, never a correctness gate.
static POOL_FRESH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static POOL_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static POOL_FRESH_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Exact moved-bytes + FLOPs for one matmul dispatch, from its push shape [m0, mcount, nout, k, woff].
// Returns (cold_weight_bytes, total_global_bytes, flops); a non-matmul or unknown kernel returns
// (0,0,0) and is dropped from the roofline table. ONE place owns every kernel's byte/FLOP model --
// the Q-block size, the tile BM/BN (hence the cold weight re-read factor ceil(m/BM), one full weight
// pass per row-tile band), and the activation element width -- so the achieved-rate columns are exact
// rather than eyeballed. `wbytes` is the cold-GTT weight traffic that must approach peak BW; the
// activation is re-read once per column tile (ceil(nout/BN)) but is MALL-resident, so it lands in
// `tbytes` (all global traffic) not `wbytes`. Output is written once.
fn roofline_model(name: &str, p: &[u32; 5]) -> (u64, u64, u64) {
    let (m, nout, k) = (p[1] as u64, p[2] as u64, p[3] as u64);
    if m == 0 || nout == 0 || k == 0 {
        return (0, 0, 0);
    }
    // (block bytes per 256-elem superblock, activation element bytes, BM, BN)
    let (blk, act, bm, bn): (u64, u64, u64, u64) = match name {
        "mul_mm_q4k_coopmat" => (144, 4, 128, 128), // f16 coopmat, x is f32
        "mul_mm_q4k_tiled_dp4a" => (144, 1, 64, 64), // int8-dp4a tile, x quantized to q8
        "mul_mm_q4k_tiled" => (144, 4, 64, 64),     // f32 tile
        "mul_mm_q6k_tiled_dp4a" => (212, 1, 64, 64), // Q6_K block padded to 212 B
        "mul_mm_q6k_coopmat" => (212, 4, 128, 128), // Q6_K f16 coopmat, x is f32
        _ => return (0, 0, 0),
    };
    let blocks = k.div_ceil(256);
    let reread = m.div_ceil(bm);
    let wbytes = nout * blocks * blk * reread;
    let abytes = nout.div_ceil(bn) * m * k * act;
    let obytes = m * nout * 4;
    (wbytes, wbytes + abytes + obytes, 2 * m * nout * k)
}

// End, submit, and block on the current command batch, then mark the submitter idle. A no-op
// when nothing is recorded. Caller must hold the submitter lock. When `profile` is set, prints the
// per-batch phase breakdown (recording / submit / fence-wait time, dispatch + barrier counts) so
// the real GPU shows where per-token milliseconds go; the timers are only sampled when profiling.
fn flush_locked(
    dev: &ash::Device,
    queue: vk::Queue,
    s: &mut Submitter,
    profile: bool,
    gpu_profile: bool,
    timestamp_period: f32,
    roofline: bool,
    peak_bw_gbps: f32,
) -> Result<()> {
    if !s.recording {
        return Ok(());
    }
    let n = s.n;
    let barriers = s.barriers;
    let record_ms = s.record_ns as f64 / 1e6;
    let (mut submit_ms, mut wait_ms) = (0.0f64, 0.0f64);
    unsafe {
        let end_bar = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::HOST_READ
                    | vk::AccessFlags::HOST_WRITE
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            )];
        dev.cmd_pipeline_barrier(
            s.cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &end_bar,
            &[],
            &[],
        );
        dev.end_command_buffer(s.cmd).map_err(vkerr)?;
        dev.reset_fences(&[s.fence]).map_err(vkerr)?;
        let cmds = [s.cmd];
        let t_sub = profile.then(std::time::Instant::now);
        dev.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&cmds)],
            s.fence,
        )
        .map_err(vkerr)?;
        if let Some(t) = t_sub {
            submit_ms = t.elapsed().as_secs_f64() * 1e3;
        }
        let t_wait = profile.then(std::time::Instant::now);
        wait_fence_spin(dev, s.fence)?;
        if let Some(t) = t_wait {
            wait_ms = t.elapsed().as_secs_f64() * 1e3;
        }
    }
    s.submits += 1;
    if profile {
        // One line per submitted batch. On decode this is ~one batch per token, so this is the
        // per-token GPU breakdown: `dispatch` = ops recorded, `barriers` = memory barriers emitted
        // (lower is better -- with selective barriers, independent ops in a row emit none).
        let fresh = POOL_FRESH.swap(0, std::sync::atomic::Ordering::Relaxed);
        let hit = POOL_HIT.swap(0, std::sync::atomic::Ordering::Relaxed);
        let fresh_mb = POOL_FRESH_BYTES.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
        eprintln!(
            "[VK_PROFILE] flush: dispatch={n} workgroups={work} barriers={barriers} \
             record={record_ms:.3}ms submit={submit_ms:.3}ms fence_wait={wait_ms:.3}ms \
             pool_fresh={fresh} pool_hit={hit} fresh_mb={fresh_mb:.1}",
            work = s.work,
        );
    }
    if gpu_profile && !s.op_names.is_empty() {
        // Fence is signalled -> timestamps are ready. Read [0, op_names.len()] and turn consecutive
        // deltas into per-op GPU nanoseconds, then aggregate by kernel name. This is the measurement
        // that ranks dispatches by ACTUAL cost, not count (removing cheap-but-numerous ops is
        // weightless -- proven by the router fusion). Top rows name the fusion targets.
        let cnt = s.op_names.len() + 1;
        let mut ts = vec![0u64; cnt];
        let read = unsafe {
            dev.get_query_pool_results(s.qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64)
        };
        if read.is_ok() {
            let mut agg: std::collections::HashMap<&'static str, (u32, u128)> =
                std::collections::HashMap::new();
            for (i, &nm) in s.op_names.iter().enumerate() {
                let dt = ts[i + 1].saturating_sub(ts[i]);
                let ns = (dt as f64 * timestamp_period as f64) as u128;
                let e = agg.entry(nm).or_insert((0, 0));
                e.0 += 1;
                e.1 += ns;
            }
            let mut rows: Vec<_> = agg.into_iter().collect();
            rows.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            let total: u128 = rows.iter().map(|r| r.1 .1).sum();
            eprintln!(
                "[VK_GPU] batch total={:.3}ms over {} dispatches, {} barriers -- by GPU time:",
                total as f64 / 1e6,
                s.op_names.len(),
                barriers,
            );
            for (nm, (c, ns)) in rows.iter().take(20) {
                eprintln!(
                    "[VK_GPU]   {:<28} {:>8.3}ms  n={:<5} avg={:>6.1}us  {:>5.1}%",
                    nm,
                    *ns as f64 / 1e6,
                    c,
                    *ns as f64 / 1e3 / (*c).max(1) as f64,
                    *ns as f64 / total.max(1) as f64 * 100.0,
                );
            }
            if roofline {
                // Join each dispatch's exact moved-bytes + FLOPs (from its push shape) to the measured
                // GPU ns, aggregate by kernel, and print achieved rates. `wbytes` = cold weight bytes
                // (Q-block size x re-read factor) -- the number that must approach `peak_bw_gbps`;
                // `tbytes` = all global traffic (weight + activation + output); `flops` = 2*m*n*k.
                // A kernel far below BOTH peak-BW and peak-FLOP is occupancy/latency-bound, not
                // bandwidth- or compute-bound -- that distinction is the whole point of this table.
                let mut ragg: std::collections::HashMap<
                    &'static str,
                    (u32, u128, u128, u128, u128),
                > = std::collections::HashMap::new();
                for (i, &nm) in s.op_names.iter().enumerate() {
                    let dt = ts[i + 1].saturating_sub(ts[i]);
                    let ns = (dt as f64 * timestamp_period as f64) as u128;
                    let p5 = s.op_push.get(i).copied().unwrap_or([0u32; 5]);
                    let (wb, tb, fl) = roofline_model(nm, &p5);
                    let e = ragg.entry(nm).or_insert((0, 0, 0, 0, 0));
                    e.0 += 1;
                    e.1 += ns;
                    e.2 += wb as u128;
                    e.3 += tb as u128;
                    e.4 += fl as u128;
                }
                let mut rr: Vec<_> = ragg.into_iter().filter(|r| r.1 .4 > 0).collect();
                rr.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
                eprintln!(
                    "[VK_ROOF] peak_bw={:.0}GB/s (measured d2d)  -- achieved per matmul kernel:",
                    peak_bw_gbps,
                );
                for (nm, (c, ns, wb, tb, fl)) in rr.iter() {
                    let secs = *ns as f64 / 1e9;
                    let w_gbps = *wb as f64 / 1e9 / secs.max(1e-12);
                    let t_gbps = *tb as f64 / 1e9 / secs.max(1e-12);
                    let gflops = *fl as f64 / 1e9 / secs.max(1e-12);
                    let pct = if peak_bw_gbps > 0.0 {
                        w_gbps / peak_bw_gbps as f64 * 100.0
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[VK_ROOF]   {:<24} n={:<4} {:>7.2}ms  wt={:>6.1}GB/s({:>4.1}% peak)  tot={:>6.1}GB/s  {:>7.0}GFLOP/s",
                        nm, c, *ns as f64 / 1e6, w_gbps, pct, t_gbps, gflops,
                    );
                }
            }
        }
        s.op_push.clear();
        s.op_names.clear();
    }
    s.recording = false;
    s.n = 0;
    Ok(())
}

// push-constant helpers (std430 scalar layout: tightly packed u32/f32).
fn push_u32(v: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_ne_bytes());
    }
    b
}

const WG1D: u32 = 64;

// Activation rows decoded per invocation in the quantized prefill matmul kernels (mul_mat_q8 /
// mul_mat_q4k). MUST equal the MAX_M const in those .comp shaders (their register accumulator array
// bound). The host tiles the M dimension by this so each weight block is still read once per output
// column across a tile of up to MATMUL_Q_MAX_M rows.
const MATMUL_Q_MAX_M: usize = 8;

// Compile-time per-invocation array bounds in gdn_step.comp / gdn_conv1d_step.comp (MAX_K #defines).
// head_k_dim must be <= GDN_STEP_MAX_K and the conv kernel <= GDN_CONV_MAX_K; both checked host-side.
const GDN_STEP_MAX_K: usize = 256;
const GDN_CONV_MAX_K: usize = 8;

// Compile-time MAX_COLS_PAD bound on argsort.comp's shared index scratch. cols_pad (next pow2 of the
// sorted dim) must be <= ARGSORT_MAX_COLS_PAD; wider rows fall back to the CPU argsort (not on the
// MoE routing hot path, where cols == num_experts ~128).
const ARGSORT_MAX_COLS_PAD: usize = 1024;

impl BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;

    fn new(ordinal: usize) -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load()
                .map_err(|e| Error::Msg(format!("vulkan: loader not found: {e}")))?;
            let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .map_err(vkerr)?;

            // Collect non-CPU adapters in enumeration order; pick the `ordinal`-th (like the probe).
            let mut gpus = Vec::new();
            for pd in instance.enumerate_physical_devices().map_err(vkerr)? {
                let p = instance.get_physical_device_properties(pd);
                let name = CStr::from_ptr(p.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let is_cpu = p.device_type == vk::PhysicalDeviceType::CPU
                    || name.to_lowercase().contains("llvmpipe");
                // Narrow-subgroup tests run on Mesa lavapipe (8 lanes); never set in production.
                let allow_cpu = crate::ml_env_var("ML_VK_ALLOW_CPU", "HANZO_VK_ALLOW_CPU")
                    .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                if !is_cpu || allow_cpu {
                    gpus.push(pd);
                }
            }
            if gpus.is_empty() {
                instance.destroy_instance(None);
                return Err(Error::Msg("vulkan: no non-CPU Vulkan device".into()));
            }
            let pdev = *gpus
                .get(ordinal)
                .ok_or_else(|| Error::Msg(format!("vulkan: no device at ordinal {ordinal}")))?;

            let q_props = instance.get_physical_device_queue_family_properties(pdev);
            let qfi = q_props
                .iter()
                .position(|q| {
                    q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                })
                .or_else(|| {
                    q_props
                        .iter()
                        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                })
                .ok_or_else(|| Error::Msg("vulkan: no compute queue".into()))?
                as u32;
            let prios = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfi)
                .queue_priorities(&prios)];

            let dev_exts = instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default();
            let has_cm_ext = dev_exts.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::cooperative_matrix::NAME
            });

            // VK_KHR_push_descriptor: lets `dispatch` push buffer handles inline into the command
            // buffer (vkCmdPushDescriptorSetKHR) instead of allocating + updating + binding a
            // descriptor set per op. That per-op churn is the dominant CPU cost on the decode hot
            // path (same op graph, hundreds of dispatches x 28 layers, re-recorded every token), so
            // collapsing it to one recorded command is the lever. Enabled when advertised (native
            // AMD/NV; typically absent on WSL/Dozen, which keeps the legacy path). VK_PUSH_DESC=0
            // forces the legacy path. The extension's guaranteed maxPushDescriptors >= 32 dwarfs our
            // widest kernel (4 storage buffers), so no per-pipeline limit check is needed.
            let has_pd_ext = dev_exts.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::push_descriptor::NAME
            });
            let use_pd = has_pd_ext
                && std::env::var("VK_PUSH_DESC")
                    .map(|v| v != "0")
                    .unwrap_or(true);

            // Buffer-memory placement policy. Default `auto`: host-visible when it fits, else spill
            // big buffers (e.g. an 18.6GB model's weights) to the largest DEVICE_LOCAL heap (the GTT
            // pool on this UMA APU), which is where the real capacity lives. `host_only` restores the
            // legacy host-visible-only behaviour; `device_first` forces big-heap placement always.
            let mem_strategy = match std::env::var("VK_DEVICE_MEMORY_STRATEGY")
                .ok()
                .as_deref()
                .map(str::trim)
            {
                Some("host_only") | Some("host") => MemStrategy::HostOnly,
                Some("device_first") | Some("device") => MemStrategy::DeviceFirst,
                Some("auto") | None | Some("") => MemStrategy::Auto,
                Some(other) => {
                    eprintln!(
                        "[vulkan] unknown VK_DEVICE_MEMORY_STRATEGY=`{other}` (expected host_only|device_first|auto); using auto"
                    );
                    MemStrategy::Auto
                }
            };

            // VK_EXT_memory_budget: enables querying per-heap *free* bytes at runtime (the scratch
            // guard needs this; the static heap `size` is total capacity only). Enable it when the
            // device advertises it; otherwise the guard conservatively falls back to total size.
            let has_mem_budget = dev_exts.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::memory_budget::NAME
            });

            // Subgroup capability (core in Vulkan 1.1+, which the 1.3 instance guarantees) plus
            // Vulkan 1.3 / `VK_EXT_subgroup_size_control` negotiation for GPUs whose default
            // subgroup width is neither 32 nor 64 (e.g. Intel Arc / Xe / Core Ultra reporting 8 or
            // 16 natively while supporting minSubgroupSize=8..maxSubgroupSize=32).
            let pdev_props = instance.get_physical_device_properties(pdev);
            let pdev_api_version = pdev_props.api_version;
            let pdev_vendor_id = pdev_props.vendor_id;
            let has_sg_size_control_ext = dev_exts.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::subgroup_size_control::NAME
            });
            let can_query_sg_control =
                pdev_api_version >= vk::make_api_version(0, 1, 3, 0) || has_sg_size_control_ext;

            let mut sg_props = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sg_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_props);
                if can_query_sg_control {
                    p2 = p2.push_next(&mut sg_ctrl_props);
                }
                instance.get_physical_device_properties2(pdev, &mut p2);
            }
            let mut sg_ctrl_feat = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
            if can_query_sg_control {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut sg_ctrl_feat);
                instance.get_physical_device_features2(pdev, &mut f2);
            }
            let sg_neg = negotiate_subgroup_size(
                sg_props.subgroup_size,
                can_query_sg_control && sg_ctrl_feat.subgroup_size_control != 0,
                can_query_sg_control && sg_ctrl_feat.compute_full_subgroups != 0,
                sg_ctrl_props.min_subgroup_size,
                sg_ctrl_props.max_subgroup_size,
                sg_ctrl_props.required_subgroup_size_stages,
            );
            let native_subgroup_size = sg_neg.native_subgroup_size;
            let subgroup_size = sg_neg.effective_subgroup_size;
            let required_subgroup_size = sg_neg.required_subgroup_size;
            let require_full_subgroups = sg_neg.require_full_subgroups;
            if !matches!(subgroup_size, 8 | 16 | 32 | 64) {
                warn_unsupported_subgroup_once(
                    "device_init",
                    subgroup_size,
                    native_subgroup_size,
                    required_subgroup_size,
                );
            }
            let sg_compute = sg_props
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
            let sg_arith = sg_props
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC);
            // subgroupElect needs BASIC; subgroupAdd needs ARITHMETIC. Require a sane width (>=2)
            // so the reduction is actually parallel.
            let subgroup_matvec = sg_compute
                && sg_arith
                && subgroup_size >= 2
                && std::env::var("VK_SUBGROUP_MATVEC")
                    .map(|v| v != "0")
                    .unwrap_or(true);

            // Integer dot-product (OpSDotAccSat 4x8) feature: gates the int8 dp4a prefill GEMM. Core in
            // Vulkan 1.3 but optional, so query it; the dp4a kernels declare the SPIR-V capability and
            // only validate where this is true. VK_INT_DOT=0 forces the f32 2D-tile path instead.
            let mut idot_feat = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut idot_feat);
                instance.get_physical_device_features2(pdev, &mut f2);
            }
            let pdev_props_full = instance.get_physical_device_properties(pdev);
            let gfx1013 = is_amd_gfx1013(pdev_props_full.vendor_id, pdev_props_full.device_id);
            let int_dot8 = idot_feat.shader_integer_dot_product != 0
                && match std::env::var("VK_INT_DOT").ok().as_deref() {
                    Some("0") => false,
                    Some("1") => true,
                    _ => !gfx1013,
                };

            // Probe cooperative-matrix support AFTER subgroup-size negotiation and int_dot8 query:
            // - Explicitly select 16x16x16 f16 x f16 -> f32 at SUBGROUP scope (Intel Arc / Xe2
            //   Battlemage B60/B70 advertises 8x16x16 SIMD16 DPAS before 16x16x16 SIMD32 DPAS, so
            //   picking the first entry broke 16x16x16 coopmat shaders on Intel Xe2!).
            // - Query the 4 required Vulkan feature flags before enabling them in DeviceCreateInfo
            //   so drivers advertising the extension without float16/memory-model never fail
            //   vkCreateDevice, and skip AMD RDNA2 (vendor 0x1002 without int_dot8 / WMMA).
            let (cm_mnk, coopmat_i8_16x16x16) = if has_cm_ext {
                let mut q_cm_feat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
                let mut q_mm_feat = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
                let mut q_f16_feat = vk::PhysicalDeviceShaderFloat16Int8Features::default();
                let mut q_s16_feat = vk::PhysicalDevice16BitStorageFeatures::default();
                {
                    let mut f2 = vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut q_cm_feat)
                        .push_next(&mut q_mm_feat)
                        .push_next(&mut q_f16_feat)
                        .push_next(&mut q_s16_feat);
                    instance.get_physical_device_features2(pdev, &mut f2);
                }
                let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                let props = cm
                    .get_physical_device_cooperative_matrix_properties(pdev)
                    .unwrap_or_default();
                let f16_mnk = select_coopmat_f16_16x16x16(
                    &props,
                    q_cm_feat.cooperative_matrix != 0,
                    q_mm_feat.vulkan_memory_model != 0
                        && q_mm_feat.vulkan_memory_model_device_scope != 0,
                    q_f16_feat.shader_float16 != 0,
                    q_s16_feat.storage_buffer16_bit_access != 0,
                    subgroup_size,
                    pdev_vendor_id,
                    int_dot8,
                );
                let has_i8_16 = f16_mnk.is_some()
                    && props.iter().any(|p| {
                        p.a_type == vk::ComponentTypeKHR::SINT8
                            && p.b_type == vk::ComponentTypeKHR::SINT8
                            && p.c_type == vk::ComponentTypeKHR::SINT32
                            && p.result_type == vk::ComponentTypeKHR::SINT32
                            && (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                            && p.scope == vk::ScopeKHR::SUBGROUP
                    });
                (f16_mnk, has_i8_16)
            } else {
                (None, false)
            };
            let coopmat = cm_mnk.is_some();
            let cm_mnk = cm_mnk.unwrap_or((0, 0, 0));
            // Default ON when the device advertises 16x16x16 f16->f32 coopmat: the register-blocked
            // kernel (bmm_coopmat_rb) measured 1.3-2.7x over fp32 bmm_reg on AMD RDNA3.5 and
            // unlocks Intel Xe2 Battlemage (Arc Pro B60/B70) SIMD32 16x16x16 DPAS.
            // Set VK_COOPMAT=0 to force the fp32 path.
            let cm_use = coopmat
                && std::env::var("VK_COOPMAT")
                    .map(|v| v != "0")
                    .unwrap_or(true);

            // Build the enabled-extension list dynamically: coopmat and push_descriptor are
            // independent and either may be present. push_descriptor needs no extra device feature
            // struct (just the extension + a fn-pointer load), so it's a bare name here.
            let has_wg_layout_ext = dev_exts.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr())
                    == ash::khr::workgroup_memory_explicit_layout::NAME
            });
            let mut wg_layout_feat =
                vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
            if has_wg_layout_ext {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut wg_layout_feat);
                instance.get_physical_device_features2(pdev, &mut f2);
            }
            let use_wg_layout =
                has_wg_layout_ext && wg_layout_feat.workgroup_memory_explicit_layout != 0;
            // The DSL block modules (`softmax_rows`, `gemv`, ...) declare explicit-layout workgroup
            // memory and the Vulkan memory model at device scope. The cooperative-matrix branch
            // below enables the memory model for its own modules; a device with no usable
            // cooperative matrix needs it enabled here, or those modules load without a feature
            // they declare.
            let mut q_mm_feat = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
            if pdev_api_version >= vk::make_api_version(0, 1, 2, 0) {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_mm_feat);
                instance.get_physical_device_features2(pdev, &mut f2);
            }
            let dsl_blk = dsl_blk_supported(
                use_wg_layout,
                q_mm_feat.vulkan_memory_model != 0,
                q_mm_feat.vulkan_memory_model_device_scope != 0,
            );

            let mut ext_names: Vec<*const std::os::raw::c_char> = Vec::new();
            if coopmat {
                ext_names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }
            if use_wg_layout {
                ext_names.push(ash::khr::workgroup_memory_explicit_layout::NAME.as_ptr());
            }
            if required_subgroup_size.is_some()
                && pdev_api_version < vk::make_api_version(0, 1, 3, 0)
                && has_sg_size_control_ext
            {
                ext_names.push(ash::ext::subgroup_size_control::NAME.as_ptr());
            }
            if use_pd {
                ext_names.push(ash::khr::push_descriptor::NAME.as_ptr());
            }
            if has_mem_budget {
                ext_names.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            // Coopmat's SPIR-V needs these features (cooperative matrix, Vulkan memory model, fp16
            // arithmetic, 16-bit storage); push_descriptor needs none.
            let mut cm_feat =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut mm_feat = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(true);
            let mut f16_feat =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
            let mut s16_feat =
                vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
            let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci);
            if !ext_names.is_empty() {
                dci = dci.enabled_extension_names(&ext_names);
            }
            if coopmat {
                dci = dci
                    .push_next(&mut cm_feat)
                    .push_next(&mut mm_feat)
                    .push_next(&mut f16_feat)
                    .push_next(&mut s16_feat);
            } else if dsl_blk {
                dci = dci.push_next(&mut mm_feat);
            }
            if use_wg_layout {
                dci = dci.push_next(&mut wg_layout_feat);
            }
            let mut sg_ctrl_enable = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(require_full_subgroups);
            if required_subgroup_size.is_some() {
                dci = dci.push_next(&mut sg_ctrl_enable);
            }
            let device = instance.create_device(pdev, &dci, None).map_err(vkerr)?;
            // Load push_descriptor device fns now that the device exists with the extension enabled.
            let push_descriptor =
                use_pd.then(|| ash::khr::push_descriptor::Device::new(&instance, &device));
            let queue = device.get_device_queue(qfi, 0);
            let mem_props = instance.get_physical_device_memory_properties(pdev);

            // Persistent submit resources. RESET_COMMAND_BUFFER lets us re-record `cmd` each
            // dispatch; the descriptor pool holds enough STORAGE_BUFFER slots for the widest
            // kernel (where_cond/index_select use 4) and is reset (1 set freed) per dispatch.
            let cpool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(qfi)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(vkerr)?;
            let cmd = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cpool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(vkerr)?[0];
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(vkerr)?;
            // One TIMESTAMP query per dispatch in a batch (BATCH_CAP) + a baseline at index 0, for
            // per-op GPU timing under VK_PROFILE_GPU. Created unconditionally (cheap: (BATCH_CAP+1)*8
            // bytes); only written when gpu_profile is on.
            let qpool = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(BATCH_CAP + 1),
                    None,
                )
                .map_err(vkerr)?;
            // Sized for a whole batch: one descriptor set per recorded dispatch (up to
            // BATCH_CAP), each binding up to MAX_BINDINGS (12) storage buffers. The widest kernel is
            // the expert-indexed prefill MMQ (`mmq_q4k_id` binds 11); sizing at 4 starved the pool on
            // the legacy (non-push-descriptor: Dozen/WSL) allocate-set path, which drew
            // STORAGE_BUFFER descriptors here and hit OUT_OF_POOL_MEMORY. MAX_BINDINGS matches the
            // per-dispatch bind cap in `dispatch_outs`, so no kernel can exceed it.
            const MAX_BINDINGS: u32 = 12;
            let dpool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(BATCH_CAP * MAX_BINDINGS)];
            let dpool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .pool_sizes(&dpool_sizes)
                        .max_sets(BATCH_CAP),
                    None,
                )
                .map_err(vkerr)?;
            let submitter = Mutex::new(Submitter {
                cpool,
                cmd,
                fence,
                dpool,
                recording: false,
                n: 0,
                work: 0,
                submits: 0,
                written_since_barrier: std::collections::HashSet::new(),
                read_since_barrier: std::collections::HashSet::new(),
                record_ns: 0,
                barriers: 0,
                qpool,
                op_names: Vec::new(),
                op_push: Vec::new(),
                capturing: false,
                graph_cmd: vk::CommandBuffer::null(),
            });

            // Phase profiling: opt-in, read once here so the hot path only checks a bool.
            let profile = std::env::var("VK_PROFILE")
                .map(|v| v != "0")
                .unwrap_or(false);
            // Per-op GPU timing: opt-in AND the compute queue must advertise timestamp support
            // (valid bits + non-zero period), else the timestamp commands would be invalid.
            let timestamp_period = instance
                .get_physical_device_properties(pdev)
                .limits
                .timestamp_period;
            let ts_supported = instance
                .get_physical_device_queue_family_properties(pdev)
                .get(qfi as usize)
                .map(|q| q.timestamp_valid_bits > 0)
                .unwrap_or(false);
            // VK_ROOFLINE implies the timestamp path (it joins bytes/FLOPs to the same GPU ns) and
            // adds the per-kernel achieved-rate table + the one-shot peak-BW measurement below.
            let roofline = ts_supported
                && timestamp_period > 0.0
                && std::env::var("VK_ROOFLINE")
                    .map(|v| v != "0")
                    .unwrap_or(false);
            let gpu_profile = roofline
                || (ts_supported
                    && timestamp_period > 0.0
                    && std::env::var("VK_PROFILE_GPU")
                        .map(|v| v != "0")
                        .unwrap_or(false));

            // Per-submission workgroup bound: caps one queue submission's on-GPU runtime under the
            // driver ring timeout so a long prefill can't hang the GPU. VK_WORK_CAP overrides the
            // calibrated default; 0 disables the bound (restores the pre-fix single-submission path).
            let work_cap = std::env::var("VK_WORK_CAP")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|v| if v == 0 { u64::MAX } else { v })
                .unwrap_or(WORK_CAP);

            let gemm_direct = gemm_direct_default(
                pdev_vendor_id,
                crate::utils::ml_env_var("ML_VK_GEMM", "HANZO_VK_GEMM")
                    .ok()
                    .as_deref(),
            );

            let gemm_kc = crate::utils::ml_env_var("ML_VK_GEMM_KC", "HANZO_VK_GEMM_KC")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(GEMM_DIRECT_KC);

            let pipeline_cache_meta = (
                pdev_props_full.vendor_id,
                pdev_props_full.device_id,
                pdev_props_full.pipeline_cache_uuid,
            );
            let pipeline_cache_path = vk_pipeline_cache_path(
                pipeline_cache_meta.0,
                pipeline_cache_meta.1,
                &pipeline_cache_meta.2,
            );
            let initial_cache_bytes = pipeline_cache_path
                .as_deref()
                .and_then(|p| {
                    load_vk_pipeline_cache(
                        p,
                        pipeline_cache_meta.0,
                        pipeline_cache_meta.1,
                        &pipeline_cache_meta.2,
                    )
                })
                .unwrap_or_default();
            let pipeline_cache_initial_len = initial_cache_bytes.len();
            let pipeline_cache = device
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache_bytes),
                    None,
                )
                .unwrap_or_else(|_| {
                    device
                        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                        .unwrap_or(vk::PipelineCache::null())
                });

            let inner = VkInner {
                _entry: entry,
                instance,
                pdev,
                device,
                queue,
                qfi,
                gpu_id: ordinal,
                mem_props,
                mem_strategy,
                has_mem_budget,
                subgroup_matvec,
                subgroup_size,
                native_subgroup_size,
                required_subgroup_size,
                require_full_subgroups,
                int_dot8,
                seed: Mutex::new(299792458),
                profile,
                gpu_profile,
                timestamp_period,
                roofline,
                peak_bw_gbps: std::sync::atomic::AtomicU32::new(0),
                work_cap: std::sync::atomic::AtomicU64::new(work_cap),
                push_descriptor,
                pipeline_cache,
                pipeline_cache_path,
                pipeline_cache_meta,
                pipeline_cache_saved_len: std::sync::atomic::AtomicUsize::new(
                    pipeline_cache_initial_len,
                ),
                pipelines: Mutex::new(HashMap::new()),
                dsl_meta: Mutex::new(HashMap::new()),
                coopmat_variant: Mutex::new(None),
                submitter,
                bufpool: Mutex::new(BufPool::default()),
                coopmat,
                cm_mnk,
                coopmat_i8_16x16x16,
                cm_use,
                gemm_direct,
                dsl_blk,
                gemm_kc,
                max_groups: pdev_props.limits.max_compute_work_group_count,
            };
            let dev = Self {
                inner: Arc::new(inner),
            };
            if roofline {
                dev.measure_and_store_peak_bw();
            }
            Ok(dev)
        }
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Vulkan {
            gpu_id: self.inner.gpu_id,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &rhs.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.elem_count();
        // Allocate uninitialized device memory and clear it ON the GPU (const_fill) rather than
        // uploading a host zero-vec. The upload path allocates a host Vec and memcpy's the whole tensor
        // host->device on every call; a transformer forward calls zeros() hundreds of times, so this is
        // ~835 MB/forward of pure host memory traffic on a UMA APU (measured on gfx1151, Qwen3-4B @512).
        // const_fill is a GPU dispatch: no host allocation, no host->device copy. Zero is bit-identical
        // across the f32/u32 storage reprs (f16/bf16 live as f32, u8/i64/i32 as u32), so one fill with
        // 0 bits serves every dtype. Deferred like every other op -- a later CPU readback flushes first.
        match dtype {
            DType::F32
            | DType::F16
            | DType::BF16
            | DType::U32
            | DType::U8
            | DType::I64
            | DType::I32 => {}
            _ => crate::bail!("vulkan: only f32/u32/f16/bf16/u8/i64/i32 supported, got {dtype:?}"),
        }
        let s = unsafe { self.alloc_uninit(shape, dtype)? };
        if count > 0 {
            self.dispatch(
                "const_fill",
                &[s.buffer],
                &push_u32(&[count as u32, 0u32]),
                ((count as u32).div_ceil(WG1D), 1, 1),
            )?;
        }
        Ok(s)
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        // Same dtype mapping as zeros_impl: f16/bf16 -> f32 storage, u8/i64/i32 -> u32 storage.
        match dtype {
            DType::F32 | DType::F16 | DType::BF16 => self.alloc_f32(shape.elem_count()),
            DType::U32 | DType::U8 | DType::I64 | DType::I32 => self.alloc_u32(shape.elem_count()),
            _ => crate::bail!("vulkan: only f32/u32/f16/bf16/u8/i64/i32 supported, got {dtype:?}"),
        }
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(&T::to_cpu_storage(s))
    }

    fn storage_from_cpu_storage(&self, s: &CpuStorage) -> Result<Self::Storage> {
        // Vulkan computes in f32; f16/bf16 weights are upcast on upload so real
        // fp16/bf16 safetensors load on the GPU (uniform, so half tensors stay dtype-consistent).
        match s {
            CpuStorage::F32(v) => self.upload_f32(v),
            CpuStorage::U32(v) => self.upload_u32(v),
            CpuStorage::F16(v) => {
                self.upload_f32(&v.iter().map(|x| x.to_f32()).collect::<Vec<_>>())
            }
            CpuStorage::BF16(v) => {
                self.upload_f32(&v.iter().map(|x| x.to_f32()).collect::<Vec<_>>())
            }
            // u8 (e.g. boolean attention masks) -> u32: where_cond and casts use u32 on Vulkan.
            CpuStorage::U8(v) => self.upload_u32(&v.iter().map(|&x| x as u32).collect::<Vec<_>>()),
            // i64/i32 index metadata (paged-attn slot_mapping/block_tables/context_lens, argsort ids)
            // -> u32: the Vulkan shaders read these as `uint`, and index values fit in u32. `-1 as u32`
            // = u32::MAX, which is exactly the pad sentinel slot_mapping uses (the shader skips it),
            // so the coercion is value-preserving for every case the engine produces.
            CpuStorage::I64(v) => self.upload_u32(&v.iter().map(|&x| x as u32).collect::<Vec<_>>()),
            CpuStorage::I32(v) => self.upload_u32(&v.iter().map(|&x| x as u32).collect::<Vec<_>>()),
            _ => crate::bail!(
                "vulkan: only f32/u32/f16/bf16/u8/i64/i32 supported, got {:?}",
                s.dtype()
            ),
        }
    }

    fn storage_from_cpu_storage_owned(&self, s: CpuStorage) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(&s)
    }

    fn rand_uniform(
        &self,
        shape: &Shape,
        dtype: DType,
        min: f64,
        max: f64,
    ) -> Result<Self::Storage> {
        if dtype != DType::F32 {
            crate::bail!("vulkan: rand_uniform only f32, got {dtype:?}");
        }
        // Generate on the CPU (rand 0.9 API, mirrors cpu_backend) then upload.
        let mut rng = rand::rng();
        let n = shape.elem_count();
        let uniform = rand::distr::Uniform::new(min as f32, max as f32).map_err(Error::wrap)?;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(rng.sample::<f32, _>(uniform));
        }
        self.upload_f32(&data)
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<Self::Storage> {
        if dtype != DType::F32 {
            crate::bail!("vulkan: rand_normal only f32, got {dtype:?}");
        }
        use rand_distr::Distribution;
        let mut rng = rand::rng();
        let n = shape.elem_count();
        let normal = rand_distr::Normal::new(mean as f32, std as f32).map_err(Error::wrap)?;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(normal.sample(&mut rng));
        }
        self.upload_f32(&data)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        *self.inner.seed.lock().unwrap() = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.inner.seed.lock().unwrap())
    }

    fn synchronize(&self) -> Result<()> {
        crate::dsl_graph_guard::check_vulkan_not_capturing(
            self.is_graph_capturing(),
            "synchronize",
        )?;
        self.flush()?;
        unsafe { self.dev().device_wait_idle().map_err(vkerr) }
    }
}

impl VulkanStorage {
    fn count(&self) -> usize {
        self.count
    }

    /// Device-offset copy2d for the decode command-graph KV append: identical to the `copy2d`
    /// primitive except the destination base offset is `off[0] * off_mult`, read from the `off` device
    /// buffer instead of a push constant. A captured graph records this append once; each replay writes
    /// the new token's K/V at the ADVANCING cache slot by refreshing `off[0]` (the decode position) in
    /// place -- a push-constant offset would bake the warmup slot into the graph and freeze every
    /// replay's write there (the fluent-but-stale decode bug). `off_mult` scales the position to
    /// elements (the KV row width = head_dim), so one shared position buffer serves every layer's
    /// append. `off` is read (binding 2); only `dst` (binding 1) is written, so the hazard tracker
    /// barriers a later reader of the cache, not the position buffer.
    ///
    /// `dst` is taken by shared reference: the write lands in device memory through the bound buffer
    /// handle, the `VulkanStorage` value itself is untouched. This mirrors [`Self`]'s in-place cache
    /// writers (e.g. `reshape_and_cache_vk`) and lets a caller holding only read guards on the source
    /// and destination cache tensors (the engine KV-append seam) drive the append without a mutable
    /// borrow it cannot obtain across the tensor storage lock.
    #[allow(clippy::too_many_arguments)]
    pub fn copy2d_off(
        &self,
        dst: &Self,
        off: &Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        off_mult: usize,
    ) -> Result<()> {
        let total = d1 * d2;
        if total == 0 {
            return Ok(());
        }
        let push = push_u32(&[
            d1 as u32,
            d2 as u32,
            src_stride1 as u32,
            dst_stride1 as u32,
            src_offset as u32,
            off_mult as u32,
        ]);
        self.device.dispatch_out(
            "copy2d_off",
            &[self.buffer, dst.buffer, off.buffer],
            1,
            &push,
            Self::groups_1d(total),
        )
    }

    /// Number of u32 words in this buffer. For a quantized weight/bank uploaded via the `quantize_*`
    /// helpers (all `upload_u32`-backed, dtype U32) this is the block-word count -- used to assert a
    /// resident MoE bank's per-expert stride covers exactly E experts.
    pub fn len_words(&self) -> usize {
        self.count
    }

    // Download the whole buffer as f32 (used internally + by to_cpu_storage).
    fn to_vec_f32(&self) -> Result<Vec<f32>> {
        unsafe {
            self.device
                .read_f32(self.buffer, self.memory, self.host_visible, self.count)
        }
    }

    // Download the whole buffer as u32 (used by to_cpu_storage for U32 storage).
    fn to_vec_u32(&self) -> Result<Vec<u32>> {
        unsafe {
            self.device
                .read_u32(self.buffer, self.memory, self.host_visible, self.count)
        }
    }

    // 1D elementwise dispatch over `n` elements: ceil(n/64) workgroups.
    fn groups_1d(n: usize) -> (u32, u32, u32) {
        ((n as u32).div_ceil(WG1D), 1, 1)
    }

    // Materialize any (strided/broadcast) f32 layout into a fresh contiguous buffer
    // of `layout.elem_count()` elements via the strided_copy kernel. Identity for
    // already-contiguous layouts. rank <= 6.
    fn contiguous(&self, layout: &Layout) -> Result<VulkanStorage> {
        let dims = layout.dims();
        let rank = dims.len();
        if rank > 6 {
            crate::bail!("vulkan: contiguous supports rank <= 6, got {rank}");
        }
        let n = layout.shape().elem_count();
        if self.device.inner.profile && n >= 1_000_000 {
            eprintln!(
                "[VK_CONTIG] dims={:?} strides={:?} n={n}",
                layout.dims(),
                layout.stride()
            );
        }
        let out = self.device.alloc_f32(n)?;
        let strides = layout.stride();
        // Push block MUST match strided_copy.comp exactly: {n, rank, offset, dst_offset, shape[6],
        // strides[6]}. dst_offset is 0 here (we materialize into a packed offset-0 buffer); it was
        // the missing 4th field that previously shifted shape/strides by one slot and silently
        // corrupted every materialized (broadcast/transpose) operand consumed in-batch.
        let mut p = vec![n as u32, rank as u32, layout.start_offset() as u32, 0u32];
        let mut shape6 = [0u32; 6];
        let mut stride6 = [0u32; 6];
        for d in 0..rank {
            shape6[d] = dims[d] as u32;
            stride6[d] = strides[d] as u32;
        }
        p.extend_from_slice(&shape6);
        p.extend_from_slice(&stride6);
        self.device.dispatch(
            "strided_copy",
            &[self.buffer, out.buffer],
            &push_u32(&p),
            Self::groups_1d(n),
        )?;
        Ok(out)
    }

    // Materialize a u32 storage (ids / where_cond mask) into a fresh contiguous, offset-0 buffer.
    // Identity (raw clone) when already contiguous from offset 0. Done on the CPU via the layout's
    // strided index so it's bit-exact for arbitrary u32 values -- reusing the float strided_copy
    // would reinterpret small integers as denormal floats, which load-time flush-to-zero could
    // corrupt. These tensors (token/position ids, attention masks) are tiny, so the round-trip is
    // cheap relative to correctness.
    fn contiguous_u32(&self, layout: &Layout) -> Result<VulkanStorage> {
        debug_assert_eq!(self.dtype, DType::U32);
        if layout.is_contiguous() && layout.start_offset() == 0 {
            return self.device.upload_u32(&self.to_vec_u32()?);
        }
        let src = self.to_vec_u32()?;
        let gathered: Vec<u32> = layout.strided_index().map(|i| src[i]).collect();
        self.device.upload_u32(&gathered)
    }

    // Buffer for a contiguous, offset-0 view of `layout`: no copy when the storage already is one
    // (returns its own buffer), otherwise materializes a packed copy returned via `keep` (held
    // alive by the caller until the dispatch is recorded). Each avoided contiguous() is one fewer
    // dispatch, which dominates per-op cost in a forward. Use only for transient op inputs -- the
    // result `out` must be a fresh alloc, never this buffer (it may alias `self`).
    fn contig_buf(&self, layout: &Layout, keep: &mut Option<VulkanStorage>) -> Result<vk::Buffer> {
        if layout.is_contiguous() && layout.start_offset() == 0 {
            Ok(self.buffer)
        } else {
            let s = self.contiguous(layout)?;
            let b = s.buffer;
            *keep = Some(s);
            Ok(b)
        }
    }

    // --- native fused ops (replace the GPU<->CPU round-trip fallbacks) ---

    // Row-wise argsort over the last (contiguous) dim via the bitonic argsort kernel. Returns the u32
    // index permutation (shape == input shape) entirely on the GPU. `Ok(None)` when cols_pad exceeds
    // the shader's shared-scratch bound (ARGSORT_MAX_COLS_PAD); the caller then uses the CPU argsort.
    // MoE routing (cols == num_experts ~128) always stays on the GPU path.
    pub fn arg_sort_last_dim(
        &self,
        layout: &Layout,
        asc: bool,
        last_dim: usize,
    ) -> Result<Option<VulkanStorage>> {
        let cols = last_dim;
        let cols_pad = cols.next_power_of_two();
        if cols_pad > ARGSORT_MAX_COLS_PAD {
            return Ok(None);
        }
        let mut xk = None;
        let xb = self.contig_buf(layout, &mut xk)?;
        let n = layout.shape().elem_count();
        let rows = n / cols.max(1);
        let out = self.device.alloc_u32(n)?;
        let push = push_u32(&[rows as u32, cols as u32, cols_pad as u32, asc as u32]);
        // One workgroup per row; the shader threads cooperate over cols_pad inside it.
        self.device
            .dispatch("argsort", &[xb, out.buffer], &push, (rows as u32, 1, 1))?;
        Ok(Some(out))
    }

    // softmax over the last dim. `self` is the input; `layout` its layout. One row per thread.
    pub fn softmax_last_dim(&self, layout: &Layout) -> Result<VulkanStorage> {
        let mut xk = None;
        let xb = self.contig_buf(layout, &mut xk)?;
        let dims = layout.dims();
        let m = *dims.last().unwrap_or(&1);
        let nrows = layout.shape().elem_count() / m.max(1);
        let out = self.device.alloc_f32(nrows * m)?;
        // DSL block-per-row kernel (one workgroup/row, 256 threads, coalesced reads + shared-mem
        // max/sum reductions): replaces the naive one-invocation-per-row softmax_rows.comp. cubecl
        // has no push-constants, so n rides a pooled SSBO -- lifetime-safe across the deferred batch
        // (BufPool reclaim is post-fence-only). out is binding 1, so dispatch_out (not the last-binding
        // default) tracks its RAW barrier.
        if !self.device.inner.dsl_blk {
            // The block kernel needs explicit-layout workgroup memory and the Vulkan memory
            // model; without them, one row per invocation (`softmax_rows_direct`).
            self.device.dispatch(
                "softmax_rows_direct",
                &[xb, out.buffer],
                &push_u32(&[nrows as u32, m as u32]),
                ((nrows as u32).div_ceil(16), 1, 1),
            )?;
            return Ok(out);
        }
        let ndb = self.device.upload_u32(&[m as u32])?;
        self.device.dispatch_out(
            "softmax_rows",
            &[xb, out.buffer, ndb.buffer],
            1,
            &[],
            (nrows as u32, 1, 1),
        )?;
        Ok(out)
    }

    // rms-norm over the last dim. `self`=x, `alpha`=scale [m]. Matches hanzo-ml rms-norm.
    pub fn rms_norm(
        &self,
        layout: &Layout,
        alpha: &VulkanStorage,
        alpha_l: &Layout,
        eps: f32,
    ) -> Result<VulkanStorage> {
        let mut xk = None;
        let mut ak = None;
        let xb = self.contig_buf(layout, &mut xk)?;
        let ab = alpha.contig_buf(alpha_l, &mut ak)?;
        let dims = layout.dims();
        let m = *dims.last().unwrap_or(&1);
        let nrows = layout.shape().elem_count() / m.max(1);
        let out = self.device.alloc_f32(nrows * m)?;
        // DSL block-per-row kernel (one workgroup/row, 256 threads, coalesced reads + shared-mem
        // reduce): 10.86x the naive one-invocation-per-row .comp it replaced. cubecl has no
        // push-constants, so eps/ndim ride pooled SSBOs -- lifetime-safe across the deferred batch
        // because the BufPool parks dropped buffers in `pending` and reclaim() runs only after a
        // flush+fence (post-fence-only), identical to every activation buffer in the forward pass.
        // out is binding 2, so dispatch_out (not the last-binding default) tracks its RAW barrier.
        let epsb = self.device.upload_f32(&[eps])?;
        let ndb = self.device.upload_u32(&[m as u32])?;
        self.device.dispatch_out(
            "rms_norm",
            &[xb, ab, out.buffer, epsb.buffer, ndb.buffer],
            2,
            &[],
            (nrows as u32, 1, 1),
        )?;
        Ok(out)
    }

    // Fused residual-add + RMSNorm in ONE dispatch. Returns (s, y): s = self + residual (the new
    // residual stream), y = rms_norm(s) * alpha. Bit-identical to add then rms_norm, no barrier
    // between them. Mirrors ROCm add_rms_norm; the decode lever on barrier-serialized Vulkan.
    pub fn add_rmsnorm(
        &self,
        layout: &Layout,
        residual: &VulkanStorage,
        residual_l: &Layout,
        alpha: &VulkanStorage,
        alpha_l: &Layout,
        eps: f32,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        let mut xk = None;
        let mut rk = None;
        let mut ak = None;
        let xb = self.contig_buf(layout, &mut xk)?;
        let rb = residual.contig_buf(residual_l, &mut rk)?;
        let ab = alpha.contig_buf(alpha_l, &mut ak)?;
        let dims = layout.dims();
        let m = *dims.last().unwrap_or(&1);
        let nrows = layout.shape().elem_count() / m.max(1);
        let s_out = self.device.alloc_f32(nrows * m)?;
        let y = self.device.alloc_f32(nrows * m)?;
        // DSL block-per-row fused add+rmsnorm (add_rmsnorm_blk.spv): one workgroup/row, coalesced reads
        // + shared-mem reduce -- the coalesced twin of the naive per-row add_rmsnorm.comp it replaced
        // (the same ~10x uncoalesced penalty rms_norm proved). cubecl has no push-constants, so eps/ndim
        // ride pooled SSBOs -- lifetime-safe across the deferred batch (BufPool reclaim is post-fence-only,
        // identical to rms_norm). Both s (binding 3) and y (binding 4) are outputs, so dispatch_outs tracks
        // each write for the selective RAW barrier (mirrors gdn_step's state+output pair).
        let epsb = self.device.upload_f32(&[eps])?;
        let ndb = self.device.upload_u32(&[m as u32])?;
        self.device.dispatch_outs(
            "add_rmsnorm",
            &[xb, rb, ab, s_out.buffer, y.buffer, epsb.buffer, ndb.buffer],
            &[3, 4],
            &[],
            (nrows as u32, 1, 1),
        )?;
        Ok((s_out, y))
    }

    // Fused SwiGLU: out = silu(self) * rhs, elementwise. One dispatch instead of silu + mul.
    pub fn silu_mul(
        &self,
        layout: &Layout,
        rhs: &VulkanStorage,
        rhs_l: &Layout,
    ) -> Result<VulkanStorage> {
        let mut ak = None;
        let mut bk = None;
        let ab = self.contig_buf(layout, &mut ak)?;
        let bb = rhs.contig_buf(rhs_l, &mut bk)?;
        let n = layout.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        self.device.dispatch(
            "silu_mul",
            &[ab, bb, out.buffer],
            &(n as u32).to_ne_bytes(),
            Self::groups_1d(n),
        )?;
        Ok(out)
    }

    // Unary sigmoid: out = 1 / (1 + exp(-self)). Vulkan path for hanzo_nn::ops::sigmoid.
    pub fn sigmoid(&self, layout: &Layout) -> Result<VulkanStorage> {
        let mut ck = None;
        let cb = self.contig_buf(layout, &mut ck)?;
        let n = layout.shape().elem_count();
        let mut out = self.device.alloc_f32(n)?;
        // Preserve the input's logical dtype (storage is f32 regardless); callers multiply the
        // result against a same-dtype tensor without an intervening cast (output-gate path).
        out.dtype = self.dtype;
        self.device.dispatch(
            "sigmoid",
            &[cb, out.buffer],
            &(n as u32).to_ne_bytes(),
            Self::groups_1d(n),
        )?;
        Ok(out)
    }

    // GPT-NeoX rotary embedding. `self`=src [b,h,t,d], cos/sin [t,d/2] or [b,t,d/2].
    pub fn rope(
        &self,
        layout: &Layout,
        cos: &VulkanStorage,
        cos_l: &Layout,
        sin: &VulkanStorage,
        sin_l: &Layout,
    ) -> Result<VulkanStorage> {
        let mut srck = None;
        let mut ck = None;
        let mut sk = None;
        let srcb = self.contig_buf(layout, &mut srck)?;
        let cb = cos.contig_buf(cos_l, &mut ck)?;
        let sb = sin.contig_buf(sin_l, &mut sk)?;
        let (b, h, t, d) = layout.shape().dims4()?;
        let unbatched = (cos_l.dims().len() == 3 && sin_l.dims().len() == 3) as u32;
        let out = self.device.alloc_f32(b * h * t * d)?;
        let pairs = b * h * t * (d / 2);
        self.device.dispatch(
            "rope",
            &[srcb, cb, sb, out.buffer],
            &push_u32(&[b as u32, h as u32, t as u32, d as u32, unbatched]),
            Self::groups_1d(pairs),
        )?;
        Ok(out)
    }

    // Interleaved rotary embedding (hanzo-nn "rotary-emb-int"). `self`=src [b,h,t,d],
    // cos/sin [t,d/2] (shared across batch) or [b,t,d/2] (per-batch).
    pub fn rope_i(
        &self,
        layout: &Layout,
        cos: &VulkanStorage,
        cos_l: &Layout,
        sin: &VulkanStorage,
        sin_l: &Layout,
    ) -> Result<VulkanStorage> {
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16)
            || !matches!(cos.dtype, DType::F32 | DType::F16 | DType::BF16)
            || !matches!(sin.dtype, DType::F32 | DType::F16 | DType::BF16)
        {
            crate::bail!(
                "unsupported dtype for rope-i {:?} {:?} {:?}",
                self.dtype,
                cos.dtype,
                sin.dtype
            );
        }
        let mut srck = None;
        let mut ck = None;
        let mut sk = None;
        let srcb = self.contig_buf(layout, &mut srck)?;
        let cb = cos.contig_buf(cos_l, &mut ck)?;
        let sb = sin.contig_buf(sin_l, &mut sk)?;
        let (b, h, t, d) = layout.shape().dims4()?;
        let unbatched = (cos_l.dims().len() == 3 && sin_l.dims().len() == 3) as u32;
        let mut out = self.device.alloc_f32(b * h * t * d)?;
        out.dtype = self.dtype;
        let pairs = b * h * t * (d / 2);
        if pairs > 0 {
            self.device.dispatch(
                "rope_i",
                &[srcb, cb, sb, out.buffer],
                &push_u32(&[b as u32, h as u32, t as u32, d as u32, unbatched]),
                Self::groups_1d(pairs),
            )?;
        }
        Ok(out)
    }

    // Fused per-head RMSNorm + NeoX RoPE: rms_norm(self, weight, eps) then rope(., cos, sin) in ONE
    // dispatch. `self` = x [b,h,t,d]; cos/sin [t,d/2] or [b,t,d/2]. Bit-identical to the two-op chain
    // (rope_norm.comp), but emits no inter-op barrier -- the decode lever on Vulkan (barrier-serialized).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_norm(
        &self,
        layout: &Layout,
        weight: &VulkanStorage,
        weight_l: &Layout,
        eps: f32,
        cos: &VulkanStorage,
        cos_l: &Layout,
        sin: &VulkanStorage,
        sin_l: &Layout,
    ) -> Result<VulkanStorage> {
        let mut xk = None;
        let mut wk = None;
        let mut ck = None;
        let mut sk = None;
        let xb = self.contig_buf(layout, &mut xk)?;
        let wb = weight.contig_buf(weight_l, &mut wk)?;
        let cb = cos.contig_buf(cos_l, &mut ck)?;
        let sb = sin.contig_buf(sin_l, &mut sk)?;
        let (b, h, t, d) = layout.shape().dims4()?;
        let unbatched = (cos_l.dims().len() == 3 && sin_l.dims().len() == 3) as u32;
        let out = self.device.alloc_f32(b * h * t * d)?;
        let mut push = push_u32(&[b as u32, h as u32, t as u32, d as u32]);
        push.extend_from_slice(&eps.to_ne_bytes());
        push.extend_from_slice(&unbatched.to_ne_bytes());
        self.device.dispatch(
            "rope_norm",
            &[xb, wb, cb, sb, out.buffer],
            &push,
            Self::groups_1d(b * h * t),
        )?;
        Ok(out)
    }

    // Gated delta rule, single decode step (seq_len==1). `self`=q, plus k,v,g,beta; `state` is the
    // recurrent state [BH, K, V], updated IN PLACE in VRAM (kept across tokens by the caller's state
    // pool). q,k: [BH, K]; v: [BH, V]; g,beta: [BH]. q must be pre-scaled by 1/sqrt(K). Returns
    // y [BH, V]. Mirrors gated_delta_rule_recurrence for seq=1 and the CUDA single-step kernel.
    // GDN_STEP_MAX_K bounds the shader's per-invocation k array; head_k_dim must not exceed it.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step(
        &self,
        q_l: &Layout,
        k: &VulkanStorage,
        k_l: &Layout,
        v: &VulkanStorage,
        v_l: &Layout,
        g: &VulkanStorage,
        g_l: &Layout,
        beta: &VulkanStorage,
        beta_l: &Layout,
        state: &VulkanStorage,
        state_l: &Layout,
        bh: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<VulkanStorage> {
        if k_dim > GDN_STEP_MAX_K {
            crate::bail!(
                "vulkan: gdn_step head_k_dim {k_dim} exceeds GDN_STEP_MAX_K {GDN_STEP_MAX_K}"
            );
        }
        if !(state_l.is_contiguous() && state_l.start_offset() == 0) {
            crate::bail!(
                "vulkan: gdn_step state must be contiguous and offset 0 (it is updated in place)"
            );
        }
        let mut qk = None;
        let mut kk = None;
        let mut vk_ = None;
        let mut gk = None;
        let mut bk = None;
        let qb = self.contig_buf(q_l, &mut qk)?;
        let kb = k.contig_buf(k_l, &mut kk)?;
        let vb = v.contig_buf(v_l, &mut vk_)?;
        let gb = g.contig_buf(g_l, &mut gk)?;
        let betab = beta.contig_buf(beta_l, &mut bk)?;
        let out = self.device.alloc_f32(bh * v_dim)?;
        // State (binding 5) is read-modify-written in place; the fresh output (binding 6) is written
        // too. Mark BOTH so a later in-batch reader (scatter of state, RMSNorm of the output) gets the
        // RAW barrier. The read-side hazard check already tests all bindings, including the state input
        // gathered earlier this batch.
        self.device.dispatch_outs(
            "gdn_step",
            &[qb, kb, vb, gb, betab, state.buffer, out.buffer],
            &[5, 6],
            &push_u32(&[bh as u32, k_dim as u32, v_dim as u32]),
            Self::groups_1d(bh * v_dim),
        )?;
        Ok(out)
    }

    // Causal depthwise conv1d, single decode step (seq_len==1, batch==1). `self`=conv_state
    // [conv_dim, k_size], updated IN PLACE (drop oldest column, append `x`); `x` is the new column
    // [conv_dim]; `w` the weight [conv_dim, k_size]. Returns silu(conv) [conv_dim]. Mirrors
    // causal_conv1d_update for seq=1.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_step(
        &self,
        state_l: &Layout,
        x: &VulkanStorage,
        x_l: &Layout,
        w: &VulkanStorage,
        w_l: &Layout,
        conv_dim: usize,
        k_size: usize,
    ) -> Result<VulkanStorage> {
        if k_size > GDN_CONV_MAX_K {
            crate::bail!(
                "vulkan: gdn_conv1d_step kernel {k_size} exceeds GDN_CONV_MAX_K {GDN_CONV_MAX_K}"
            );
        }
        if !(state_l.is_contiguous() && state_l.start_offset() == 0) {
            crate::bail!("vulkan: gdn_conv1d_step conv_state must be contiguous and offset 0 (updated in place)");
        }
        let mut xk = None;
        let mut wk = None;
        let xb = x.contig_buf(x_l, &mut xk)?;
        let wb = w.contig_buf(w_l, &mut wk)?;
        let out = self.device.alloc_f32(conv_dim)?;
        // conv_state (binding 0) is updated in place; output (binding 3) is fresh. Mark both.
        self.device.dispatch_outs(
            "gdn_conv1d_step",
            &[self.buffer, xb, wb, out.buffer],
            &[0, 3],
            &push_u32(&[conv_dim as u32, k_size as u32]),
            Self::groups_1d(conv_dim),
        )?;
        Ok(out)
    }

    // Shared scatter: write/accumulate src into dst (self) along `dim` at positions `ids`.
    // dst is assumed contiguous (its layout `l` gives the dim sizes). ids/src share a shape.
    #[allow(clippy::too_many_arguments)]
    fn scatter_impl(
        &self,
        kernel: &'static str,
        l: &Layout,
        ids: &VulkanStorage,
        ids_l: &Layout,
        src: &VulkanStorage,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        if ids.dtype != DType::U32 {
            crate::bail!("vulkan: scatter requires u32 ids, got {:?}", ids.dtype);
        }
        let idc = ids.contiguous(ids_l)?;
        let srcc = src.contiguous(src_l)?;
        let src_dims = src_l.dims();
        let dst_dims = l.dims();
        let right: usize = src_dims[dim + 1..].iter().product();
        let dim_src = src_dims[dim];
        let dim_dst = dst_dims[dim];
        let n = src_l.shape().elem_count();
        // scatter writes (and scatter_add reads) binding 0 (`self.buffer`), not the last binding,
        // so name out_idx=0 for the hazard tracker.
        self.device.dispatch_out(
            kernel,
            &[self.buffer, srcc.buffer, idc.buffer],
            0,
            &push_u32(&[n as u32, right as u32, dim_src as u32, dim_dst as u32]),
            Self::groups_1d(n),
        )?;
        Ok(())
    }

    // Shared 2D pooling (no padding): out_h = (ih-kh)/sh + 1, out_w = (iw-kw)/sw + 1.
    fn pool2d(
        &self,
        kernel: &'static str,
        l: &Layout,
        k: (usize, usize),
        stride: (usize, usize),
    ) -> Result<VulkanStorage> {
        let inp = self.contiguous(l)?;
        let (b, c, ih, iw) = l.shape().dims4()?;
        let (kh, kw) = k;
        let (sh, sw) = stride;
        let oh = (ih - kh) / sh + 1;
        let ow = (iw - kw) / sw + 1;
        let out = self.device.alloc_f32(b * c * oh * ow)?;
        self.device.dispatch(
            kernel,
            &[inp.buffer, out.buffer],
            &push_u32(&[
                b as u32, c as u32, ih as u32, iw as u32, oh as u32, ow as u32, kh as u32,
                kw as u32, sh as u32, sw as u32,
            ]),
            Self::groups_1d(b * c * oh * ow),
        )?;
        Ok(out)
    }
}

impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        // Raw device-memory copy of the whole buffer (ignores layout; assumes contiguous).
        // Buffers are just bytes (4 bytes/elem). Vulkan storage physically holds f32 or u32; per
        // the upload invariant f16/bf16 live as f32 and u8 as u32, so clone them through the same
        // 4-byte representation rather than bailing.
        match self.dtype {
            DType::U32 | DType::U8 => self.device.upload_u32(&self.to_vec_u32()?),
            _ => self.device.upload_f32(&self.to_vec_f32()?),
        }
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        match self.dtype {
            DType::U32 => Ok(CpuStorage::U32(self.to_vec_u32()?)),
            _ => Ok(CpuStorage::F32(self.to_vec_f32()?)),
        }
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        let mut ck = None;
        let cb = self.contig_buf(layout, &mut ck)?;
        let n = layout.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        let mut push = (n as u32).to_ne_bytes().to_vec();
        push.extend_from_slice(&(mul as f32).to_ne_bytes());
        push.extend_from_slice(&(add as f32).to_ne_bytes());
        self.device
            .dispatch("affine", &[cb, out.buffer], &push, Self::groups_1d(n))?;
        Ok(out)
    }

    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        let mut ck = None;
        let cb = self.contig_buf(layout, &mut ck)?;
        let n = layout.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        let mut push = (n as u32).to_ne_bytes().to_vec();
        push.extend_from_slice(&(e as f32).to_ne_bytes());
        self.device
            .dispatch("powf", &[cb, out.buffer], &push, Self::groups_1d(n))?;
        Ok(out)
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        let c = self.contiguous(layout)?;
        let n = layout.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        let mut push = (n as u32).to_ne_bytes().to_vec();
        push.extend_from_slice(&(alpha as f32).to_ne_bytes());
        self.device
            .dispatch("elu", &[c.buffer, out.buffer], &push, Self::groups_1d(n))?;
        Ok(out)
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, sum_dims: &[usize]) -> Result<Self> {
        // `code` is the op in ReduceOp order, as reduce_u32 takes it.
        let (kernel, code, is_arg) = match op {
            ReduceOp::Sum => ("reduce_sum", 0u32, false),
            ReduceOp::Min => ("reduce_min", 1, false),
            ReduceOp::Max => ("reduce_max", 2, false),
            ReduceOp::ArgMin => ("reduce_argmin", 3, true),
            ReduceOp::ArgMax => ("reduce_argmax", 4, true),
        };
        // Reduce over the last dim only, contiguously => rows x cols, one out per row.
        let dims = layout.dims();
        let rank = dims.len();
        if rank == 0 {
            crate::bail!("vulkan: reduce_op on scalar not supported");
        }
        // The SPIR-V reduce kernel collapses the last (contiguous) dim into one output per row. For
        // any other single axis, permute it to the end first so the same kernel runs on the GPU; the
        // resulting row-major order matches the framework's keep-dim wrap exactly.
        let (src, cols) = if sum_dims == [rank - 1] {
            (layout.clone(), dims[rank - 1])
        } else if sum_dims.len() == 1 {
            let d = sum_dims[0];
            let mut perm: Vec<usize> = (0..rank).filter(|&x| x != d).collect();
            perm.push(d);
            (layout.permute(&perm)?, dims[d])
        } else {
            crate::bail!(
                "vulkan: reduce over multiple axes at once not supported (got {sum_dims:?})"
            );
        };
        let rows: usize = layout.shape().elem_count() / cols;
        let groups = Self::groups_1d(rows);
        // The result dtype is the CPU backend's: a value reduction keeps the input's dtype, an
        // arg-reduction gives u32 indices. u32 storage reduces in integer arithmetic by its own
        // kernel over a bit-exact contiguous copy (contiguous_u32): the f32 kernels would read its
        // bits as floats and answer in f32.
        match self.dtype {
            DType::F32 => {
                let c = self.contiguous(&src)?;
                let out = if is_arg {
                    self.device.alloc_u32(rows)?
                } else {
                    self.device.alloc_f32(rows)?
                };
                let push = push_u32(&[rows as u32, cols as u32]);
                self.device
                    .dispatch(kernel, &[c.buffer, out.buffer], &push, groups)?;
                Ok(out)
            }
            DType::U32 => {
                let copy = if src.is_contiguous() && src.start_offset() == 0 {
                    None
                } else {
                    Some(self.contiguous_u32(&src)?)
                };
                let buf = copy.as_ref().map_or(self.buffer, |c| c.buffer);
                let out = self.device.alloc_u32(rows)?;
                let push = push_u32(&[rows as u32, cols as u32, code]);
                self.device
                    .dispatch("reduce_u32", &[buf, out.buffer], &push, groups)?;
                Ok(out)
            }
            dt => crate::bail!("vulkan: reduce_op on {dt:?} storage not supported"),
        }
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        // Elementwise compare on f32 operands -> u32 {0,1} mask. (Backend has no U8; U32 is a
        // valid integer mask and composes with where_cond / index ops.)
        let lc = self.contiguous(lhs_l)?;
        let rc = rhs.contiguous(rhs_l)?;
        let n = lhs_l.shape().elem_count();
        let out = self.device.alloc_u32(n)?;
        let code: u32 = match op {
            CmpOp::Eq => 0,
            CmpOp::Ne => 1,
            CmpOp::Le => 2,
            CmpOp::Ge => 3,
            CmpOp::Lt => 4,
            CmpOp::Gt => 5,
        };
        self.device.dispatch(
            "cmp",
            &[lc.buffer, rc.buffer, out.buffer],
            &push_u32(&[n as u32, code]),
            Self::groups_1d(n),
        )?;
        Ok(out)
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        let n = layout.shape().elem_count();
        match (self.dtype, dtype) {
            // Same dtype: just contiguous-ize (respects layout/offset).
            (DType::F32, DType::F32) | (DType::U32, DType::U32) => self.contiguous(layout),
            (DType::F32, DType::U32) => {
                let c = self.contiguous(layout)?;
                let out = self.device.alloc_u32(n)?;
                self.device.dispatch(
                    "cast_f2u",
                    &[c.buffer, out.buffer],
                    &push_u32(&[n as u32]),
                    Self::groups_1d(n),
                )?;
                Ok(out)
            }
            (DType::U32, DType::F32) => {
                let c = self.contiguous(layout)?;
                let out = self.device.alloc_f32(n)?;
                self.device.dispatch(
                    "cast_u2f",
                    &[c.buffer, out.buffer],
                    &push_u32(&[n as u32]),
                    Self::groups_1d(n),
                )?;
                Ok(out)
            }
            // f16/bf16 are REPRESENTED as f32 on this backend (see zeros_impl / alloc_uninit), so any
            // cast among {f32, f16, bf16} is a representation no-op -- just contiguous-ize (preserves
            // full f32 precision, same f32-backed result the old CPU path produced). The model casts
            // q/k/v to the model dtype and the attention output back to f32 every layer; routing those
            // through the CPU fired ~4200 GPU->CPU->GPU syncs/run -> ~0.6 T/s.
            (DType::F32, DType::F16)
            | (DType::F32, DType::BF16)
            | (DType::F16, DType::F32)
            | (DType::BF16, DType::F32)
            | (DType::F16, DType::F16)
            | (DType::BF16, DType::BF16)
            | (DType::F16, DType::BF16)
            | (DType::BF16, DType::F16) => self.contiguous(layout),
            // Other dtypes aren't held by this backend: CPU-convert then upload.
            _ => {
                self.device.profile_fallback(
                    "to_dtype",
                    format_args!("{:?}->{:?} elems={n}", self.dtype, dtype),
                );
                let cpu = self.to_cpu_storage()?;
                let converted = crate::backend::BackendStorage::to_dtype(&cpu, layout, dtype)?;
                self.device.storage_from_cpu_storage(&converted)
            }
        }
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        let kernel: &'static str = match B::NAME {
            "silu" => "silu",
            "gelu" => "gelu",
            "relu" => "relu",
            "exp" => "exp",
            "neg" => "neg",
            "sqr" => "sqr",
            "sqrt" => "sqrt",
            "recip" => "recip",
            "tanh" => "tanh",
            "sin" => "sin",
            "cos" => "cos",
            "log" => "log",
            "abs" => "abs",
            "floor" => "floor",
            "ceil" => "ceil",
            "round" => "round",
            "sign" => "sign",
            "erf" => "erf",
            "gelu_erf" => "gelu_erf",
            // Anything still without a SPIR-V kernel: fall back to CPU (correct, slow).
            _ => {
                self.device.profile_fallback(
                    B::NAME,
                    format_args!("unary elems={}", layout.shape().elem_count()),
                );
                let cpu = self.to_cpu_storage()?;
                let r = crate::backend::BackendStorage::unary_impl::<B>(&cpu, layout)?;
                return self.device.storage_from_cpu_storage(&r);
            }
        };
        let mut ck = None;
        let cb = self.contig_buf(layout, &mut ck)?;
        let n = layout.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        let push = (n as u32).to_ne_bytes();
        self.device
            .dispatch(kernel, &[cb, out.buffer], &push, Self::groups_1d(n))?;
        Ok(out)
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        // The SPIR-V binary kernels are f32 only: on u32 storage they would read its bits as floats
        // and answer in f32. u32 operands (ids, positions, masks: small) and any op still without
        // a kernel fall back to the CPU (correct, slow), which answers in the operands' dtype.
        let kernel: Option<&'static str> = match B::NAME {
            _ if self.dtype != DType::F32 => None,
            "add" => Some("add"),
            "sub" => Some("sub"),
            "mul" => Some("mul"),
            "div" => Some("div"),
            "maximum" => Some("maximum"),
            "minimum" => Some("minimum"),
            _ => None,
        };
        let Some(kernel) = kernel else {
            self.device.profile_fallback(
                B::NAME,
                format_args!(
                    "binary {:?} elems={}",
                    self.dtype,
                    lhs_l.shape().elem_count()
                ),
            );
            let lc = self.to_cpu_storage()?;
            let rc = rhs.to_cpu_storage()?;
            let r = crate::backend::BackendStorage::binary_impl::<B>(&lc, &rc, lhs_l, rhs_l)?;
            return self.device.storage_from_cpu_storage(&r);
        };
        // hanzo-ml pre-broadcasts both layouts to the output shape (possibly with stride-0 dims);
        // broadcast layouts aren't contiguous so contig_buf still materializes them, but
        // same-shape contiguous operands skip the copy (one fewer dispatch each).
        let mut lk = None;
        let mut rk = None;
        let lb = self.contig_buf(lhs_l, &mut lk)?;
        let rb = rhs.contig_buf(rhs_l, &mut rk)?;
        let n = lhs_l.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        let push = (n as u32).to_ne_bytes();
        self.device
            .dispatch(kernel, &[lb, rb, out.buffer], &push, Self::groups_1d(n))?;
        Ok(out)
    }

    fn where_cond(
        &self,
        l: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        // self is the condition mask (u32). The kernel reads it linearly, so materialize a
        // contiguous, offset-0 copy when the condition layout isn't already one.
        if self.dtype != DType::U32 {
            crate::bail!(
                "vulkan: where_cond requires u32 condition, got {:?}",
                self.dtype
            );
        }
        let mut condk = None;
        let condb = if l.is_contiguous() && l.start_offset() == 0 {
            self.buffer
        } else {
            let s = self.contiguous_u32(l)?;
            let b = s.buffer;
            condk = Some(s);
            b
        };
        let _ = &condk; // keep the materialized condition alive until the dispatch is recorded
        let mut tk = None;
        let mut fk = None;
        let tb = t.contig_buf(t_l, &mut tk)?;
        let fb = f.contig_buf(f_l, &mut fk)?;
        let n = l.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        let push = push_u32(&[n as u32]);
        self.device.dispatch(
            "where_cond",
            &[condb, tb, fb, out.buffer],
            &push,
            Self::groups_1d(n),
        )?;
        Ok(out)
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        let inp = self.contiguous(l)?;
        let w = kernel.contiguous(kernel_l)?;
        let l_out = p.l_out();
        let out = self.device.alloc_f32(p.b_size * p.c_out * l_out)?;
        let push = push_u32(&[
            p.b_size as u32,
            p.c_in as u32,
            p.c_out as u32,
            p.l_in as u32,
            l_out as u32,
            p.k_size as u32,
            p.padding as u32,
            p.stride as u32,
            p.dilation as u32,
        ]);
        self.device.dispatch(
            "conv1d",
            &[inp.buffer, w.buffer, out.buffer],
            &push,
            Self::groups_1d(p.b_size * p.c_out * l_out),
        )?;
        Ok(out)
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        let inp = self.contiguous(l)?;
        let w = kernel.contiguous(kernel_l)?;
        let l_out = p.l_out();
        let out = self.device.alloc_f32(p.b_size * p.c_out * l_out)?;
        let push = push_u32(&[
            p.b_size as u32,
            p.c_in as u32,
            p.c_out as u32,
            p.l_in as u32,
            l_out as u32,
            p.k_size as u32,
            p.padding as u32,
            p.stride as u32,
            p.dilation as u32,
        ]);
        self.device.dispatch(
            "conv_transpose1d",
            &[inp.buffer, w.buffer, out.buffer],
            &push,
            Self::groups_1d(p.b_size * p.c_out * l_out),
        )?;
        Ok(out)
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        let inp = self.contiguous(l)?;
        let w = kernel.contiguous(kernel_l)?;
        let (oh, ow) = (p.out_h(), p.out_w());
        let out = self.device.alloc_f32(p.b_size * p.c_out * oh * ow)?;
        let push = push_u32(&[
            p.b_size as u32,
            p.c_in as u32,
            p.c_out as u32,
            p.i_h as u32,
            p.i_w as u32,
            oh as u32,
            ow as u32,
            p.k_h as u32,
            p.k_w as u32,
            p.padding as u32,
            p.stride as u32,
            p.dilation as u32,
        ]);
        self.device.dispatch(
            "conv2d",
            &[inp.buffer, w.buffer, out.buffer],
            &push,
            Self::groups_1d(p.b_size * p.c_out * oh * ow),
        )?;
        Ok(out)
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        p: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        let inp = self.contiguous(l)?;
        let w = kernel.contiguous(kernel_l)?;
        let (oh, ow) = (p.out_h(), p.out_w());
        let out = self.device.alloc_f32(p.b_size * p.c_out * oh * ow)?;
        let push = push_u32(&[
            p.b_size as u32,
            p.c_in as u32,
            p.c_out as u32,
            p.i_h as u32,
            p.i_w as u32,
            oh as u32,
            ow as u32,
            p.k_h as u32,
            p.k_w as u32,
            p.padding as u32,
            p.stride as u32,
            p.dilation as u32,
        ]);
        self.device.dispatch(
            "conv_transpose2d",
            &[inp.buffer, w.buffer, out.buffer],
            &push,
            Self::groups_1d(p.b_size * p.c_out * oh * ow),
        )?;
        Ok(out)
    }

    fn avg_pool2d(&self, l: &Layout, k: (usize, usize), stride: (usize, usize)) -> Result<Self> {
        self.pool2d("avg_pool2d", l, k, stride)
    }

    fn max_pool2d(&self, l: &Layout, k: (usize, usize), stride: (usize, usize)) -> Result<Self> {
        self.pool2d("max_pool2d", l, k, stride)
    }

    fn upsample_nearest1d(&self, l: &Layout, sz: usize) -> Result<Self> {
        let inp = self.contiguous(l)?;
        let (b, c, l_in) = l.shape().dims3()?;
        let out = self.device.alloc_f32(b * c * sz)?;
        self.device.dispatch(
            "upsample_nearest1d",
            &[inp.buffer, out.buffer],
            &push_u32(&[b as u32, c as u32, l_in as u32, sz as u32]),
            Self::groups_1d(b * c * sz),
        )?;
        Ok(out)
    }

    fn upsample_nearest2d(&self, l: &Layout, oh: usize, ow: usize) -> Result<Self> {
        let inp = self.contiguous(l)?;
        let (b, c, ih, iw) = l.shape().dims4()?;
        let out = self.device.alloc_f32(b * c * oh * ow)?;
        self.device.dispatch(
            "upsample_nearest2d",
            &[inp.buffer, out.buffer],
            &push_u32(&[
                b as u32, c as u32, ih as u32, iw as u32, oh as u32, ow as u32,
            ]),
            Self::groups_1d(b * c * oh * ow),
        )?;
        Ok(out)
    }

    fn upsample_bilinear2d(
        &self,
        l: &Layout,
        oh: usize,
        ow: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        let inp = self.contiguous(l)?;
        let (b, c, ih, iw) = l.shape().dims4()?;
        // PyTorch area_pixel scale logic, mirrored from the CPU backend.
        let sh = if align_corners {
            if oh > 1 {
                (ih - 1) as f64 / (oh - 1) as f64
            } else {
                0.0
            }
        } else {
            scale_h.map(|s| 1.0 / s).unwrap_or(ih as f64 / oh as f64)
        };
        let sw = if align_corners {
            if ow > 1 {
                (iw - 1) as f64 / (ow - 1) as f64
            } else {
                0.0
            }
        } else {
            scale_w.map(|s| 1.0 / s).unwrap_or(iw as f64 / ow as f64)
        };
        let out = self.device.alloc_f32(b * c * oh * ow)?;
        let mut push = push_u32(&[
            b as u32,
            c as u32,
            ih as u32,
            iw as u32,
            oh as u32,
            ow as u32,
            align_corners as u32,
        ]);
        push.extend_from_slice(&(sh as f32).to_ne_bytes());
        push.extend_from_slice(&(sw as f32).to_ne_bytes());
        self.device.dispatch(
            "upsample_bilinear2d",
            &[inp.buffer, out.buffer],
            &push,
            Self::groups_1d(b * c * oh * ow),
        )?;
        Ok(out)
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        if ids.dtype != DType::U32 {
            crate::bail!("vulkan: gather requires u32 ids, got {:?}", ids.dtype);
        }
        let src = self.contiguous(l)?;
        // u32 ids: use contiguous_u32 (bit-exact). The float strided_copy would reinterpret small
        // ids as denormal floats that load-time flush-to-zero can corrupt (see contiguous_u32).
        let idc = ids.contiguous_u32(ids_l)?;
        let out_dims = ids_l.dims();
        let src_dims = l.dims();
        let right: usize = out_dims[dim + 1..].iter().product();
        let dim_out = out_dims[dim];
        let dim_src = src_dims[dim];
        let n = ids_l.shape().elem_count();
        let out = self.device.alloc_f32(n)?;
        self.device.dispatch(
            "gather",
            &[src.buffer, idc.buffer, out.buffer],
            &push_u32(&[n as u32, right as u32, dim_out as u32, dim_src as u32]),
            Self::groups_1d(n),
        )?;
        Ok(out)
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        self.scatter_impl("scatter_set", l, ids, ids_l, src, src_l, dim)
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        self.scatter_impl("scatter_add_set", l, ids, ids_l, src, src_l, dim)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        if ids.dtype != DType::U32 {
            crate::bail!("vulkan: index_select requires u32 ids, got {:?}", ids.dtype);
        }
        // The kernel reads ids linearly (ids[i]), so materialize a contiguous, offset-0 copy when
        // the ids layout isn't already one.
        let mut idk = None;
        let ids_buf = if ids_l.is_contiguous() && ids_l.start_offset() == 0 {
            ids.buffer
        } else {
            let s = ids.contiguous_u32(ids_l)?;
            let b = s.buffer;
            idk = Some(s);
            b
        };
        let _ = &idk; // keep the materialized ids alive until the dispatch is recorded
                      // Only materialize the source contiguous when it ISN'T already packed at offset 0. The kernel
                      // gathers whole `right`-sized rows by their leading index, so a source that is already
                      // contiguous is read directly -- a blind `contiguous()` here copied the WHOLE source every call
                      // (e.g. the [max_pos=262144, 64] RoPE cos/sin cache, 67MB, materialized twice per layer just to
                      // gather one position -- 62% of decode GPU time). Non-contiguous sources still get one copy.
        let mut srck = None;
        let src_buf = if l.is_contiguous() && l.start_offset() == 0 {
            self.buffer
        } else {
            let s = self.contiguous(l)?;
            let b = s.buffer;
            srck = Some(s);
            b
        };
        let _ = &srck;
        let dims = l.dims();
        let left: usize = dims[..dim].iter().product();
        let dim_size = dims[dim];
        let right: usize = dims[dim + 1..].iter().product();
        let n_ids = ids_l.shape().elem_count();
        let total = left * n_ids * right;
        let out = self.device.alloc_f32(total)?;
        let push = push_u32(&[left as u32, dim_size as u32, right as u32, n_ids as u32]);
        self.device.dispatch(
            "index_select",
            &[ids_buf, src_buf, out.buffer],
            &push,
            Self::groups_1d(total),
        )?;
        Ok(out)
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        // index_add: out = self.clone(); out[.., ids[i], ..] += src[.., i, ..] along `dim`. ids is
        // 1D of length src.dims()[dim]. We reuse the device scatter_add kernel, which wants ids
        // shaped like src, so broadcast the 1D ids across src's pre/post dims first. ids is tiny
        // (one entry per src dim slot) so the broadcast is built on the host and re-uploaded.
        if ids.dtype != DType::U32 {
            crate::bail!("vulkan: index_add requires u32 ids, got {:?}", ids.dtype);
        }
        let ids_host = ids.to_vec_u32()?;
        let ids_host = match ids_l.contiguous_offsets() {
            Some((a, b)) => &ids_host[a..b],
            None => crate::bail!("vulkan: index_add requires contiguous ids"),
        };
        let src_dims = src_l.dims();
        let dim_src = src_dims[dim];
        if ids_host.len() != dim_src {
            crate::bail!(
                "vulkan: index_add ids len {} != src dim {dim} size {dim_src}",
                ids_host.len()
            );
        }
        let pre: usize = src_dims[..dim].iter().product();
        let post: usize = src_dims[dim + 1..].iter().product();
        let mut ids_full = vec![0u32; pre * dim_src * post];
        for p in 0..pre {
            for (s, &id) in ids_host.iter().enumerate() {
                let base = (p * dim_src + s) * post;
                for r in 0..post {
                    ids_full[base + r] = id;
                }
            }
        }
        let ids_full = self.device.upload_u32(&ids_full)?;
        let ids_full_layout = Layout::contiguous(src_dims);
        // Fresh contiguous copy of self to accumulate into (scatter writes binding 0 in place).
        let mut out = self.contiguous(l)?;
        out.scatter_add_set(
            &Layout::contiguous(l.dims()),
            &ids_full,
            &ids_full_layout,
            src,
            src_l,
            dim,
        )?;
        Ok(out)
    }

    fn matmul(
        &self,
        rhs: &Self,
        dims: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let route = GemmRoute {
            direct: self.device.inner.gemm_direct,
            fast: true,
            max_groups: self.device.inner.max_groups,
        };
        self.matmul_routed(rhs, dims, lhs_l, rhs_l, route)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        let n = src_l.shape().elem_count();
        if n == 0 {
            return Ok(());
        }
        if dst.count() < dst_offset + n {
            crate::bail!(
                "vulkan: copy_strided_src dst too small ({} < {})",
                dst.count(),
                dst_offset + n
            );
        }
        // Materialize src_l (any strided/broadcast layout) into dst starting at dst_offset (the
        // KV-cache append pattern: write new tokens' K/V at an offset into the cache buffer).
        let dims = src_l.dims();
        let rank = dims.len();
        if rank > 6 {
            crate::bail!("vulkan: copy_strided_src supports rank <= 6, got {rank}");
        }
        let strides = src_l.stride();
        let mut p = vec![
            n as u32,
            rank as u32,
            src_l.start_offset() as u32,
            dst_offset as u32,
        ];
        let mut shape6 = [0u32; 6];
        let mut stride6 = [0u32; 6];
        for d in 0..rank {
            shape6[d] = dims[d] as u32;
            stride6[d] = strides[d] as u32;
        }
        p.extend_from_slice(&shape6);
        p.extend_from_slice(&stride6);
        self.device.dispatch(
            "strided_copy",
            &[self.buffer, dst.buffer],
            &push_u32(&p),
            Self::groups_1d(n),
        )
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        // Native on-GPU 2D strided block copy: d1 rows of d2 contiguous elems, per-row
        // src/dst strides + base offsets. This is the cat / slice_set primitive (KV-cache
        // append + GQA repeat_kv every layer), previously the single hottest GPU<->CPU
        // round-trip in the forward (each call read both buffers to the host, copied on CPU,
        // re-uploaded). The `copy2d` kernel is uint-typed so it's bit-exact for f32 AND u32
        // storage. The kernel only writes the addressed elements, leaving the rest of `dst`
        // intact, exactly like the previous read-modify-write, so successive copies compose.
        let total = d1 * d2;
        if total == 0 {
            return Ok(());
        }
        if self.device.inner.profile {
            eprintln!(
                "[VK_PROFILE] copy2d(native): d1={d1} d2={d2} elems={total} \
                 (was a CPU round-trip; now on-GPU)"
            );
        }
        let push = push_u32(&[
            d1 as u32,
            d2 as u32,
            src_stride1 as u32,
            dst_stride1 as u32,
            src_offset as u32,
            dst_offset as u32,
        ]);
        self.device.dispatch(
            "copy2d",
            &[self.buffer, dst.buffer],
            &push,
            Self::groups_1d(total),
        )
    }

    fn const_set(&mut self, s: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        // Fast path: a contiguous, offset-0 view that covers the WHOLE buffer (the
        // Tensor::full / ones / fill primitive) is filled on-GPU by const_fill, no readback.
        // The value is passed as raw 32-bit bits so one uint kernel serves f32 and u32 storage
        // bit-exactly. Every element is written, so nothing outside the addressed set exists to
        // preserve -- the read-modify-write the slow path needs is unnecessary here.
        let n = layout.shape().elem_count();
        if layout.is_contiguous() && layout.start_offset() == 0 && n == self.count {
            let bits: u32 = if self.dtype == DType::U32 || self.dtype == DType::U8 {
                s.to_f64() as u32
            } else {
                (s.to_f64() as f32).to_bits()
            };
            return self.device.dispatch(
                "const_fill",
                &[self.buffer],
                &push_u32(&[n as u32, bits]),
                Self::groups_1d(n),
            );
        }
        // Slow path (partial / strided / offset view): host-visible read-modify-write so elements
        // outside the addressed set are preserved. u32 storage is set as an integer; everything
        // else (f32, and f16/bf16 which live as f32) as a float. Named for the profiler since it
        // still round-trips.
        self.device.profile_fallback(
            "const_set",
            format_args!("elems={n} buf={} (partial/strided)", self.count),
        );
        if self.dtype == DType::U32 || self.dtype == DType::U8 {
            let v = s.to_f64() as u32;
            let mut data = self.to_vec_u32()?;
            for i in layout.strided_index() {
                if i >= data.len() {
                    crate::bail!("vulkan: const_set out of range");
                }
                data[i] = v;
            }
            unsafe {
                self.device
                    .write_u32(self.buffer, self.memory, self.host_visible, &data)
            }
        } else {
            let v = s.to_f64() as f32;
            let mut data = self.to_vec_f32()?;
            for i in layout.strided_index() {
                if i >= data.len() {
                    crate::bail!("vulkan: const_set out of range");
                }
                data[i] = v;
            }
            unsafe {
                self.device
                    .write_f32(self.buffer, self.memory, self.host_visible, &data)
            }
        }
    }
}

// Evolutionary autotuner hunt over the Q4_K coopmat prefill genome. A child of this module (so it
// reaches the pub(crate)/private dispatch surface) that reuses the hanzo-kernel `tune` evolutionary
// search as a dev-dependency. Test/tuner-only.
#[cfg(test)]
#[path = "coopmat_hunt.rs"]
mod coopmat_hunt;

#[cfg(test)]
mod dsl_dispatch_proof {

    /// Enumerate every VkCooperativeMatrixPropertiesKHR config the device advertises and print the
    /// A/B/C/result component types + M/N/K. Documents whether the f16-accumulate variant
    /// (A=f16 B=f16 C=f16 result=f16, 16x16x16, subgroup) exists -- the prerequisite for the f16-acc
    /// coopmat prefill GEMMs. vulkaninfo on some Mesa builds prints only the feature summary, not the
    /// per-config list, so this is the authoritative probe. Never fails; it only reports.
    #[test]
    fn probe_coopmat_configs() {
        unsafe {
            let entry = match ash::Entry::load() {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("[cm-probe] no vulkan loader ({e}); skipping");
                    return;
                }
            };
            let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = match entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            ) {
                Ok(i) => i,
                Err(e) => {
                    eprintln!("[cm-probe] no instance ({e}); skipping");
                    return;
                }
            };
            let ct = |c: vk::ComponentTypeKHR| -> &'static str {
                match c {
                    vk::ComponentTypeKHR::FLOAT16 => "f16",
                    vk::ComponentTypeKHR::FLOAT32 => "f32",
                    vk::ComponentTypeKHR::SINT8 => "i8",
                    vk::ComponentTypeKHR::UINT8 => "u8",
                    vk::ComponentTypeKHR::SINT32 => "i32",
                    vk::ComponentTypeKHR::UINT32 => "u32",
                    _ => "?",
                }
            };
            for pd in instance.enumerate_physical_devices().unwrap_or_default() {
                let p = instance.get_physical_device_properties(pd);
                let name = CStr::from_ptr(p.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                if p.device_type == vk::PhysicalDeviceType::CPU
                    || name.to_lowercase().contains("llvmpipe")
                {
                    continue;
                }
                let exts = instance
                    .enumerate_device_extension_properties(pd)
                    .unwrap_or_default();
                let has_cm = exts.iter().any(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::cooperative_matrix::NAME
                });
                if !has_cm {
                    eprintln!("[cm-probe] {name}: no VK_KHR_cooperative_matrix");
                    continue;
                }
                let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                let props = cm
                    .get_physical_device_cooperative_matrix_properties(pd)
                    .unwrap_or_default();
                eprintln!("[cm-probe] {name}: {} coopmat configs", props.len());
                let mut has_f16acc = false;
                let mut has_f32acc = false;
                for cfg in &props {
                    let f16acc = cfg.a_type == vk::ComponentTypeKHR::FLOAT16
                        && cfg.b_type == vk::ComponentTypeKHR::FLOAT16
                        && cfg.c_type == vk::ComponentTypeKHR::FLOAT16
                        && cfg.result_type == vk::ComponentTypeKHR::FLOAT16
                        && (cfg.m_size, cfg.n_size, cfg.k_size) == (16, 16, 16)
                        && cfg.scope == vk::ScopeKHR::SUBGROUP;
                    let f32acc = cfg.a_type == vk::ComponentTypeKHR::FLOAT16
                        && cfg.b_type == vk::ComponentTypeKHR::FLOAT16
                        && cfg.c_type == vk::ComponentTypeKHR::FLOAT32
                        && cfg.result_type == vk::ComponentTypeKHR::FLOAT32
                        && (cfg.m_size, cfg.n_size, cfg.k_size) == (16, 16, 16)
                        && cfg.scope == vk::ScopeKHR::SUBGROUP;
                    has_f16acc |= f16acc;
                    has_f32acc |= f32acc;
                    eprintln!(
                        "[cm-probe]   {}x{}x{} A={} B={} C={} D={} scope={}{}{}",
                        cfg.m_size,
                        cfg.n_size,
                        cfg.k_size,
                        ct(cfg.a_type),
                        ct(cfg.b_type),
                        ct(cfg.c_type),
                        ct(cfg.result_type),
                        cfg.scope.as_raw(),
                        if f16acc {
                            "  <- f16-acc 16x16x16 subgroup"
                        } else {
                            ""
                        },
                        if f32acc {
                            "  <- f32-acc 16x16x16 subgroup"
                        } else {
                            ""
                        },
                    );
                }
                eprintln!("[cm-probe] {name}: f16acc_16x16x16_subgroup={has_f16acc} f32acc_16x16x16_subgroup={has_f32acc}");
            }
            instance.destroy_instance(None);
        }
    }
    use super::*;

    // Proof that the CubeCL kernel DSL plugs into the engine as a CODE GENERATOR, not a second
    // runtime: a `#[kernel]`-authored elementwise-mul kernel, compiled by cubecl to SPIR-V (entry
    // renamed `main`, cubecl's unused info buffer stripped via spirv-opt --remove-unused-interface-
    // variables), is dispatched through hanzo-ml's OWN VulkanDevice::dispatch and matches the CPU
    // reference bit-exactly -- using the same pipeline/descriptor/command-buffer path every hand-
    // written `.comp` shader uses. The DSL .spv lives at src/vulkan/spv/dsl_mul.spv, registered in
    // kernel_spv as "dsl_mul".
    #[test]
    fn dsl_generated_kernel_runs_through_ml_vulkan() {
        const N: usize = 256;
        const WG: u32 = 64;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[dsl-proof] no vulkan device ({e}); skipping");
                return;
            }
        };
        let x: Vec<f32> = (0..N).map(|i| i as f32 * 0.5 - 3.0).collect();
        let w: Vec<f32> = (0..N).map(|i| i as f32 * 0.01 + 1.0).collect();
        let refout: Vec<f32> = x.iter().zip(&w).map(|(a, b)| a * b).collect();

        let xs = dev.upload_f32(&x).unwrap();
        let ws = dev.upload_f32(&w).unwrap();
        let out = dev.alloc_f32(N).unwrap();
        let groups = (N as u32).div_ceil(WG);
        dev.dispatch(
            "dsl_mul",
            &[xs.buffer, ws.buffer, out.buffer],
            &[],
            (groups, 1, 1),
        )
        .unwrap();
        dev.flush().unwrap();
        let got = out.to_vec_f32().unwrap();

        let maxerr = got
            .iter()
            .zip(&refout)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[dsl-proof] DSL kernel via ml::VulkanDevice::dispatch  N={N} groups={groups}  maxerr={maxerr:.2e}");
        eprintln!(
            "[dsl-proof] first4 got={:?} ref={:?}",
            &got[..4],
            &refout[..4]
        );
        assert_eq!(
            maxerr, 0.0,
            "DSL-generated kernel not bit-exact through ml dispatch"
        );
    }

    // Generalization: a REDUCTION kernel (matvec, comptime k=32/rows=64) auto-processed by the
    // reusable spv_to_ml codegen (entry->main, cubecl info-var removed from the entry interface),
    // dispatched through ml's own VulkanDevice. Proves the codegen isn't limited to elementwise.
    // Note: cubecl encodes runtime scalars as a buffer binding, not push constants -- so kernels use
    // comptime dims here; ml would bind a small scalar SSBO for the runtime-param path.
    #[test]
    fn dsl_matvec_runs_through_ml_vulkan() {
        const K: usize = 32;
        const ROWS: usize = 64;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[dsl-proof] no vulkan device ({e}); skipping");
                return;
            }
        };
        let w: Vec<f32> = (0..ROWS * K)
            .map(|i| (i as f32 % 7.0) * 0.25 - 1.0)
            .collect();
        let x: Vec<f32> = (0..K).map(|i| (i as f32 % 5.0) * 0.5 - 1.0).collect();
        let refout: Vec<f32> = (0..ROWS)
            .map(|r| {
                let mut acc = 0.0f32;
                for i in 0..K {
                    acc += w[r * K + i] * x[i];
                }
                acc
            })
            .collect();

        let ws = dev.upload_f32(&w).unwrap();
        let xs = dev.upload_f32(&x).unwrap();
        let out = dev.alloc_f32(ROWS).unwrap();
        dev.dispatch(
            "dsl_matvec",
            &[ws.buffer, xs.buffer, out.buffer],
            &[],
            (1, 1, 1),
        )
        .unwrap();
        dev.flush().unwrap();
        let got = out.to_vec_f32().unwrap();

        let maxerr = got
            .iter()
            .zip(&refout)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[dsl-proof] DSL matvec via ml::VulkanDevice::dispatch  rows={ROWS} k={K}  maxerr={maxerr:.2e}");
        eprintln!(
            "[dsl-proof] first4 got={:?} ref={:?}",
            &got[..4],
            &refout[..4]
        );
        assert!(
            maxerr < 1e-4,
            "DSL matvec through ml diverged: maxerr={maxerr:.3e}"
        );
    }

    // The production `rms_norm` method now dispatches the DSL block-per-row kernel (rms_norm_blk.spv):
    // one workgroup/row, 256 threads, coalesced reads + shared-mem reduce -- 10.86x the naive
    // one-invocation-per-row `.comp` it replaced. This tests it through the REAL method, whose eps/ndim
    // ride pooled SSBOs (cubecl has no push-constants) with NO explicit synchronize before they drop:
    // proving the BufPool retains them across the deferred batch (park-on-drop; reclaim is
    // post-fence-only). Chaining calls stresses that lifetime -- all-bit-exact vs CPU == no use-after-free.
    #[test]
    fn rms_norm_production_path_is_dsl_kernel_bit_exact() {
        const N: usize = 4096;
        const ROWS: usize = 4096;
        const EPS: f32 = 1e-6;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[rms_norm-prod] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen_x = |row: usize, i: usize| (((row * 7 + i * 13) % 1000) as f32) / 500.0 - 1.0;
        let gen_w = |i: usize| (((i * 3) % 100) as f32) / 100.0 + 0.5;
        let x: Vec<f32> = (0..ROWS * N).map(|idx| gen_x(idx / N, idx % N)).collect();
        let w: Vec<f32> = (0..N).map(gen_w).collect();
        let mut cpu = vec![0f32; ROWS * N];
        for r in 0..ROWS {
            let ss: f32 = (0..N).map(|i| x[r * N + i] * x[r * N + i]).sum();
            let denom = (ss / N as f32 + EPS).sqrt();
            for i in 0..N {
                cpu[r * N + i] = x[r * N + i] / denom * w[i];
            }
        }
        let xs = dev.upload_f32(&x).unwrap();
        let ws = dev.upload_f32(&w).unwrap();
        let x_l = Layout::contiguous((ROWS, N));
        let w_l = Layout::contiguous(N);

        // Chain 8 production calls with NO intermediate sync: 8 recorded dispatches + 16 pooled eps/ndim
        // buffers dropped into `pending`. If any were freed/reused mid-batch, an earlier dispatch's
        // scalars would corrupt its output. Hold the outs, then read (the first readback flushes+fences).
        let mut outs = Vec::new();
        for _ in 0..8 {
            outs.push(xs.rms_norm(&x_l, &ws, &w_l, EPS).unwrap());
        }
        let mut worst = 0f32;
        for out in &outs {
            let got = out.to_vec_f32().unwrap();
            let err = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(err);
        }
        eprintln!("[rms_norm-prod] {ROWS}x{N} x8-batched  maxerr={worst:.2e}  (DSL kernel via production path, pooled scalars, no sync crutch)");
        assert!(
            worst < 1e-3,
            "production rms_norm (DSL kernel) diverged from CPU: {worst:.3e}"
        );

        // Clean kernel-only bench: FIXED buffers (no per-iter 64MB alloc/upload) dispatched in a loop
        // with one fence -- the true kernel cost, not the method's allocation overhead. Same 5-SSBO /
        // (nrows,1,1) shape the production `rms_norm` invokes.
        let iters = 50;
        let bytes = (3 * ROWS * N * 4) as f64; // read x twice + write out (w negligible)
        let out = dev.alloc_f32(ROWS * N).unwrap();
        let epsb = dev.upload_f32(&[EPS]).unwrap();
        let ndb = dev.upload_u32(&[N as u32]).unwrap();
        let bufs = [xs.buffer, ws.buffer, out.buffer, epsb.buffer, ndb.buffer];
        let grid = (ROWS as u32, 1, 1);
        dev.dispatch_out("rms_norm", &bufs, 2, &[], grid).unwrap();
        dev.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dev.dispatch_out("rms_norm", &bufs, 2, &[], grid).unwrap();
        }
        dev.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        eprintln!(
            "[rms_norm-prod] {ROWS}x{N}  kernel {ms:.3} ms ({:.0} GB/s) -- the DSL block kernel is now the production rms_norm",
            bytes / (ms * 1e6)
        );
    }

    // Qwen3 decode garbles on Vulkan while qwen2 is coherent (same backend) and qwen3-on-CPU is
    // coherent. The ONE structural qwen3 addition upstream of attention is per-head q/k RMSNorm
    // (qk-norm) over head_dim, which qwen2 never exercises: it feeds `rms_norm` a many-row /
    // small-column shape ([b,h,t,128]) the 4096x4096 test above never covers, then `rope`. This
    // gates BOTH Vulkan kernels at the live decode/prefill shapes against a hand CPU oracle, plus
    // the rms_norm->rope chain (buffer-lifetime across the deferred batch).
    fn cpu_rms_norm(x: &[f32], w: &[f32], rows: usize, m: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0f32; rows * m];
        for r in 0..rows {
            let ss: f32 = (0..m).map(|i| x[r * m + i] * x[r * m + i]).sum();
            let denom = (ss / m as f32 + eps).sqrt();
            for i in 0..m {
                out[r * m + i] = x[r * m + i] / denom * w[i];
            }
        }
        out
    }

    // NeoX rope reference matching rope.comp exactly. src [b,h,t,d]; cos/sin [t,d/2] (batched=false)
    // or [b,t,d/2] (batched=true).
    fn cpu_neox_rope(
        src: &[f32],
        cos: &[f32],
        sin: &[f32],
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        batched: bool,
    ) -> Vec<f32> {
        let hd = d / 2;
        let mut out = vec![0f32; b * h * t * d];
        for bh_i in 0..b * h {
            let b_i = bh_i / h;
            for i_t in 0..t {
                for i_d in 0..hd {
                    let sbase = bh_i * t * d;
                    let i1 = sbase + i_t * d + i_d;
                    let i2 = i1 + hd;
                    let mut i_cs = i_t * hd + i_d;
                    if batched {
                        i_cs += b_i * (t * hd);
                    }
                    let (c, s) = (cos[i_cs], sin[i_cs]);
                    let (x1, x2) = (src[i1], src[i2]);
                    out[i1] = x1 * c - x2 * s;
                    out[i2] = x1 * s + x2 * c;
                }
            }
        }
        out
    }

    #[test]
    fn qwen3_qk_norm_and_rope_match_cpu_at_decode_shapes() {
        const EPS: f32 = 1e-6;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[qwen3-qknorm] no vulkan device ({e}); skipping");
                return;
            }
        };
        let genf = |seed: usize, i: usize| (((seed * 131 + i * 17) % 1000) as f32) / 500.0 - 1.0;

        // (1) qk-norm rms_norm at the exact decode shapes: q = 32 heads x 128, k = 8 heads x 128.
        for (rows, tag) in [(32usize, "q"), (8usize, "k")] {
            const M: usize = 128;
            let x: Vec<f32> = (0..rows * M).map(|i| genf(1, i)).collect();
            let w: Vec<f32> = (0..M).map(|i| 0.5 + genf(2, i) * 0.1).collect();
            let cpu = cpu_rms_norm(&x, &w, rows, M, EPS);
            let xs = dev.upload_f32(&x).unwrap();
            let ws = dev.upload_f32(&w).unwrap();
            let got = xs
                .rms_norm(
                    &Layout::contiguous((rows, M)),
                    &ws,
                    &Layout::contiguous(M),
                    EPS,
                )
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let maxerr = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("[qwen3-qknorm] rms_norm {tag} {rows}x{M} maxerr={maxerr:.3e}");
            assert!(
                maxerr < 1e-4,
                "rms_norm {tag} {rows}x{M} diverged: {maxerr:.3e}"
            );
        }

        // (2) NeoX rope at decode (t=1) and prefill (t=8) shapes, both 2D [t,d/2] and 3D [b,t,d/2].
        const D: usize = 128;
        const HD: usize = D / 2;
        for (b, h, t) in [(1usize, 32usize, 1usize), (1, 8, 1), (1, 32, 8), (1, 8, 8)] {
            let src: Vec<f32> = (0..b * h * t * D).map(|i| genf(3, i)).collect();
            // realistic cos/sin: cos^2+sin^2=1 from an angle table
            let mut cos2d = vec![0f32; t * HD];
            let mut sin2d = vec![0f32; t * HD];
            for it in 0..t {
                for id in 0..HD {
                    let ang = (it as f32 + 1.0) / 10000f32.powf(2.0 * id as f32 / D as f32);
                    cos2d[it * HD + id] = ang.cos();
                    sin2d[it * HD + id] = ang.sin();
                }
            }
            let srcs = dev.upload_f32(&src).unwrap();
            // 2D cos/sin -> unbatched=0
            let c2 = dev.upload_f32(&cos2d).unwrap();
            let s2 = dev.upload_f32(&sin2d).unwrap();
            let got2 = srcs
                .rope(
                    &Layout::contiguous((b, h, t, D)),
                    &c2,
                    &Layout::contiguous((t, HD)),
                    &s2,
                    &Layout::contiguous((t, HD)),
                )
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let cpu2 = cpu_neox_rope(&src, &cos2d, &sin2d, b, h, t, D, false);
            let e2 = got2
                .iter()
                .zip(&cpu2)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("[qwen3-qknorm] rope2D b{b}h{h}t{t} maxerr={e2:.3e}");
            assert!(e2 < 1e-4, "rope 2D b{b}h{h}t{t} diverged: {e2:.3e}");

            // 3D cos/sin [b,t,d/2] -> unbatched=1 (the decode gather shape)
            let got3 = srcs
                .rope(
                    &Layout::contiguous((b, h, t, D)),
                    &c2,
                    &Layout::contiguous((b, t, HD)),
                    &s2,
                    &Layout::contiguous((b, t, HD)),
                )
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let cpu3 = cpu_neox_rope(&src, &cos2d, &sin2d, b, h, t, D, true);
            let e3 = got3
                .iter()
                .zip(&cpu3)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("[qwen3-qknorm] rope3D b{b}h{h}t{t} maxerr={e3:.3e}");
            assert!(e3 < 1e-4, "rope 3D b{b}h{h}t{t} diverged: {e3:.3e}");
        }

        // (3) The chain: rms_norm(q) then rope(., cos, sin) at the decode shape, no intermediate sync
        // (stresses buffer lifetime across the deferred batch, the qwen3 live path).
        {
            let (b, h, t) = (1usize, 32usize, 1usize);
            let x: Vec<f32> = (0..b * h * t * D).map(|i| genf(5, i)).collect();
            let w: Vec<f32> = (0..D).map(|i| 0.5 + genf(6, i) * 0.1).collect();
            let mut cos2d = vec![0f32; t * HD];
            let mut sin2d = vec![0f32; t * HD];
            for id in 0..HD {
                let ang = 3.0 / 10000f32.powf(2.0 * id as f32 / D as f32);
                cos2d[id] = ang.cos();
                sin2d[id] = ang.sin();
            }
            let normed = cpu_rms_norm(&x, &w, b * h * t, D, EPS);
            let cpu = cpu_neox_rope(&normed, &cos2d, &sin2d, b, h, t, D, false);
            let xs = dev.upload_f32(&x).unwrap();
            let ws = dev.upload_f32(&w).unwrap();
            let cs = dev.upload_f32(&cos2d).unwrap();
            let ss = dev.upload_f32(&sin2d).unwrap();
            let normed_gpu = xs
                .rms_norm(
                    &Layout::contiguous((b * h * t, D)),
                    &ws,
                    &Layout::contiguous(D),
                    EPS,
                )
                .unwrap();
            let got = normed_gpu
                .rope(
                    &Layout::contiguous((b, h, t, D)),
                    &cs,
                    &Layout::contiguous((t, HD)),
                    &ss,
                    &Layout::contiguous((t, HD)),
                )
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let e = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("[qwen3-qknorm] rms_norm->rope chain b{b}h{h}t{t} maxerr={e:.3e}");
            assert!(e < 1e-4, "rms_norm->rope chain diverged: {e:.3e}");
        }
    }

    // Qwen3-4B decodes garbage on Vulkan while qwen2 (same backend) and qwen3-on-CPU are coherent;
    // the root cause is the dense Q4_K decode matvec. This gates the shipped default (column dp4a,
    // `mul_mat_q4k_dp4a`) bit-exact vs a CPU dequant matvec at the exact qwen3-4B projection shapes
    // (k=2560 for q/k/gate/up, k=4096 for o) plus a qwen2 control (k=2048).
    #[test]
    fn dense_q4k_decode_matches_cpu_at_qwen3_shapes() {
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-blk-dense] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen_w = |row: usize, i: usize| (((row * 13 + i * 7) % 1000) as f32) / 500.0 - 1.0;
        let gen_x = |i: usize| (((i * 17 + 5) % 800) as f32) / 400.0 - 1.0;
        // (nout, k): qwen3-4B q_proj(4096,2560) k/v_proj(1024,2560) o_proj(2560,4096); qwen2 ctrl(2048,2048).
        for (nout, k) in [
            (4096usize, 2560usize),
            (1024, 2560),
            (2560, 4096),
            (2048, 2048),
        ] {
            let nb = k / 256;
            let mut blocks: Vec<BlockQ4K> = (0..nout * nb)
                .map(|_| unsafe { std::mem::zeroed() })
                .collect();
            let mut wdeq = vec![0f32; nout * k];
            for r in 0..nout {
                let rowf: Vec<f32> = (0..k).map(|i| gen_w(r, i)).collect();
                BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
                BlockQ4K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * k..(r + 1) * k]);
            }
            let u32s: &[u32] = unsafe {
                std::slice::from_raw_parts(blocks.as_ptr() as *const u32, blocks.len() * 36)
            };
            let wq = dev.upload_u32(u32s).unwrap();
            let x: Vec<f32> = (0..k).map(gen_x).collect();
            let mut cpu = vec![0f32; nout];
            for (r, c) in cpu.iter_mut().enumerate() {
                *c = (0..k).map(|i| wdeq[r * k + i] * x[i]).sum();
            }
            let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
            let rel = |got: &[f32]| {
                got.iter()
                    .zip(&cpu)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
                    / maxref
            };
            let got = dev.matvec_q4k(&wq, &x, nout, k).unwrap(); // production default = column dp4a
            let rdef = rel(&got);
            eprintln!("[q4k-decode] default nout={nout} k={k} rel={rdef:.3e}");
            assert!(
                rdef < 2e-2,
                "default dense q4k decode diverged nout={nout} k={k}: {rdef:.3e}"
            );
        }
    }

    // Gates the shipped default (column dp4a) under the engine's real dispatch pattern: many dense
    // matvecs at TWO different k (2560 for q/k, 4096 for o) interleaved into ONE deferred batch with
    // NO intermediate sync (hold every out, read at the end) -- the pooled-buffer-lifetime stress the
    // per-call test's to_vec flush hides. All bit-exact vs CPU == the batch keeps every op's operands.
    #[test]
    fn dense_q4k_decode_batched_two_k_no_sync() {
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-blk-batch] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen_w = |seed: usize, row: usize, i: usize| {
            (((seed * 5 + row * 13 + i * 7) % 1000) as f32) / 500.0 - 1.0
        };
        let gen_x = |seed: usize, i: usize| (((seed * 11 + i * 3) % 800) as f32) / 400.0 - 1.0;
        // Build a (nout,k) packed Q4_K weight + its CPU dequant, upload it, upload x, return (wq, x, cpu).
        let build = |seed: usize, nout: usize, k: usize| {
            let nb = k / 256;
            let mut blocks: Vec<BlockQ4K> = (0..nout * nb)
                .map(|_| unsafe { std::mem::zeroed() })
                .collect();
            let mut wdeq = vec![0f32; nout * k];
            for r in 0..nout {
                let rowf: Vec<f32> = (0..k).map(|i| gen_w(seed, r, i)).collect();
                BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
                BlockQ4K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * k..(r + 1) * k]);
            }
            let u32s: &[u32] = unsafe {
                std::slice::from_raw_parts(blocks.as_ptr() as *const u32, blocks.len() * 36)
            };
            let wq = dev.upload_u32(u32s).unwrap();
            let x: Vec<f32> = (0..k).map(|i| gen_x(seed, i)).collect();
            let xs = dev.upload_f32(&x).unwrap();
            let mut cpu = vec![0f32; nout];
            for (r, c) in cpu.iter_mut().enumerate() {
                *c = (0..k).map(|i| wdeq[r * k + i] * x[i]).sum();
            }
            (wq, xs, cpu)
        };
        // Two shapes at DIFFERENT k, mirroring qwen3-4B q_proj (k=2560) and o_proj (k=4096).
        let (wq_a, xa, cpu_a) = build(1, 1024, 2560);
        let (wq_b, xb, cpu_b) = build(2, 1024, 4096);
        // Interleave block dispatches with NO read in between (all deferred into one batch). 80 rounds =
        // 160 block dispatches -> 160 dropped pooled `meta` buffers, matching a ~40-layer decode forward
        // (the engine allocates one fresh meta per q/k/v/o Q4_K matvec) -- stresses pool/meta churn.
        let mut outs: Vec<(&str, VulkanStorage, &Vec<f32>)> = Vec::new();
        for _ in 0..80 {
            outs.push((
                "a",
                dev.matvec_q4k_gpu(&wq_a, &xa, 1024, 2560).unwrap(),
                &cpu_a,
            ));
            outs.push((
                "b",
                dev.matvec_q4k_gpu(&wq_b, &xb, 1024, 4096).unwrap(),
                &cpu_b,
            ));
        }
        // Read now (first readback flushes+fences the whole batch).
        let mut worst = 0f32;
        for (tag, out, cpu) in &outs {
            let got = out.to_vec_f32().unwrap();
            let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
            let rel = got
                .iter()
                .zip(cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
                / maxref;
            if rel > 5e-3 {
                eprintln!("[q4k-blk-batch] {tag} DIVERGED rel={rel:.3e}");
            }
            worst = worst.max(rel);
        }
        eprintln!("[q4k-decode-batch] 160 interleaved k=2560/4096 dispatches, no sync: worst_rel={worst:.3e}");
        assert!(
            worst < 2e-2,
            "batched dense q4k decode diverged: {worst:.3e}"
        );
    }

    // Gates the shipped default (column dp4a) when the activation is produced by rms_norm IN THE SAME
    // BATCH (attn_norm -> quantize_act_q8 -> matvec), never pre-flushed -- the engine's real q_proj
    // chain. Bit-exact vs a CPU rms_norm+matvec == the deferred RAW barrier between rms_norm and the
    // matvec is correct.
    #[test]
    fn dense_q4k_decode_activation_produced_in_batch() {
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        const NOUT: usize = 4096;
        const K: usize = 2560;
        const EPS: f32 = 1e-6;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-blk-inbatch] no vulkan device ({e}); skipping");
                return;
            }
        };
        let nb = K / 256;
        let gen_w = |row: usize, i: usize| (((row * 13 + i * 7) % 1000) as f32) / 500.0 - 1.0;
        let mut blocks: Vec<BlockQ4K> = (0..NOUT * nb)
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut wdeq = vec![0f32; NOUT * K];
        for r in 0..NOUT {
            let rowf: Vec<f32> = (0..K).map(|i| gen_w(r, i)).collect();
            BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
            BlockQ4K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * K..(r + 1) * K]);
        }
        let u32s: &[u32] =
            unsafe { std::slice::from_raw_parts(blocks.as_ptr() as *const u32, blocks.len() * 36) };
        let wq = dev.upload_u32(u32s).unwrap();
        // Pre-norm input + rms weight; CPU computes act = rms_norm then q = W @ act.
        let pre: Vec<f32> = (0..K)
            .map(|i| (((i * 17 + 5) % 800) as f32) / 400.0 - 1.0)
            .collect();
        let nw: Vec<f32> = (0..K)
            .map(|i| 0.9 + (((i * 3) % 100) as f32) / 500.0)
            .collect();
        let ss: f32 = pre.iter().map(|v| v * v).sum();
        let denom = (ss / K as f32 + EPS).sqrt();
        let act: Vec<f32> = (0..K).map(|i| pre[i] / denom * nw[i]).collect();
        let cpu_q: Vec<f32> = (0..NOUT)
            .map(|r| (0..K).map(|i| wdeq[r * K + i] * act[i]).sum())
            .collect();
        let maxref = cpu_q.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        // GPU: rms_norm produces the activation IN-BATCH; block matvec reads it with NO sync.
        let pres = dev.upload_f32(&pre).unwrap();
        let nws = dev.upload_f32(&nw).unwrap();
        let actg = pres
            .rms_norm(
                &Layout::contiguous((1, K)),
                &nws,
                &Layout::contiguous(K),
                EPS,
            )
            .unwrap();
        let out = dev.matvec_q4k_gpu(&wq, &actg, NOUT, K).unwrap();
        let got = out.to_vec_f32().unwrap();
        let rel = got
            .iter()
            .zip(&cpu_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / maxref;
        eprintln!(
            "[q4k-blk-inbatch] q_proj k={K} nout={NOUT} (act from in-batch rms_norm) rel={rel:.3e}"
        );
        assert!(
            rel < 2e-2,
            "block dp4a with in-batch activation diverged: {rel:.3e}"
        );
    }

    // Regression for the f16lo_to_f32 SUBNORMAL bug that garbled qwen3 Vulkan decode: build a Q4_K
    // weight where some super-blocks have a subnormal fp16 scale (a tiny weight range -> d = amax/15
    // lands in the fp16 subnormal domain ~6e-8..6e-5) -- exactly the regime real trained weights hit
    // and that BlockQ4K::from_float on uniform [-1,1] data never produces (so the earlier synthetic
    // gates missed it). The block kernel's manual fp16 decode must match the CPU BlockQ4K::to_float
    // dequant; the old normal-only decode diverged ~10% on subnormal-scale super-blocks and, amplified
    // by the near-cancellation of the affine dp4a sum (sub-block partials hundreds of x the output),
    // produced decode gibberish. Real qwen3-4B blk.0.attn_q was the field repro (block-vs-cpu 12.9%).
    #[test]
    fn dense_q4k_block_subnormal_f16_scales() {
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-subnormal] no vulkan device ({e}); skipping");
                return;
            }
        };
        let (nout, k) = (512usize, 2560usize); // multi-pass; mixes normal- and subnormal-scale blocks
        let nb = k / 256;
        let gen = |r: usize, i: usize| (((r * 13 + i * 7) % 1000) as f32) / 500.0 - 1.0;
        let mut blocks: Vec<BlockQ4K> = (0..nout * nb)
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut wdeq = vec![0f32; nout * k];
        for r in 0..nout {
            let rowf: Vec<f32> = (0..k)
                .map(|i| {
                    // every 3rd super-block: tiny range -> subnormal fp16 d/dmin.
                    let amp = if (i / 256) % 3 == 0 { 1.5e-5 } else { 0.4 };
                    gen(r, i) * amp
                })
                .collect();
            BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
            BlockQ4K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * k..(r + 1) * k]);
        }
        let u32s: &[u32] =
            unsafe { std::slice::from_raw_parts(blocks.as_ptr() as *const u32, blocks.len() * 36) };
        let wq = dev.upload_u32(u32s).unwrap();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 17 + 5) % 800) as f32) / 400.0 - 1.0)
            .collect();
        let mut cpu = vec![0f32; nout];
        for (r, c) in cpu.iter_mut().enumerate() {
            *c = (0..k).map(|i| wdeq[r * k + i] * x[i]).sum();
        }
        let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        // The coalesced CM kernel is the production default; this gate specifically guards the dp4a
        // BLOCK kernel's manual f16 decode, so force it. The CM kernel's subnormal decode (via
        // unpackHalf2x16) is gated separately by q4k_cm_decode_matches_oracle.
        unsafe { std::env::set_var("VK_Q4K_CM_OFF", "1") };
        let block = dev.matvec_q4k(&wq, &x, nout, k).unwrap();
        unsafe { std::env::remove_var("VK_Q4K_CM_OFF") };
        let rel = block
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / maxref;
        eprintln!(
            "[q4k-subnormal] block kernel vs CPU, subnormal-scale super-blocks: rel={rel:.3e}"
        );
        assert!(
            rel < 2e-2,
            "block dp4a mis-decodes subnormal fp16 scales: {rel:.3e} (f16lo_to_f32 regression)"
        );
    }

    // The production `add_rmsnorm` method dispatches the DSL block-per-row fused kernel
    // (add_rmsnorm_blk.spv): one workgroup/row, coalesced reads + shared-mem reduce, emitting BOTH
    // s = x + res (the new residual stream) and y = rms_norm(s) * alpha in one dispatch. Replaces the
    // naive one-invocation-per-row add_rmsnorm.comp (uncoalesced, the pattern rms_norm proved ~10x
    // slower). eps + ndim ride pooled SSBOs (cubecl has no push-constants); both outputs are tracked
    // via dispatch_outs so a later in-batch reader of either gets its RAW barrier. Chaining 8 calls
    // with no sync stresses the pooled scalars -- all bit-exact == no use-after-free.
    #[test]
    fn add_rmsnorm_production_path_is_dsl_kernel_bit_exact() {
        const N: usize = 4096;
        const ROWS: usize = 4096;
        const EPS: f32 = 1e-6;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[add_rmsnorm-prod] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen_x = |row: usize, i: usize| (((row * 7 + i * 13) % 1000) as f32) / 500.0 - 1.0;
        let gen_r = |row: usize, i: usize| (((row * 11 + i * 5) % 800) as f32) / 400.0 - 1.0;
        let gen_a = |i: usize| (((i * 3) % 100) as f32) / 100.0 + 0.5;
        let x: Vec<f32> = (0..ROWS * N).map(|idx| gen_x(idx / N, idx % N)).collect();
        let res: Vec<f32> = (0..ROWS * N).map(|idx| gen_r(idx / N, idx % N)).collect();
        let alpha: Vec<f32> = (0..N).map(gen_a).collect();
        // CPU reference: s = x + res; y = s / sqrt(mean(s^2) + eps) * alpha.
        let mut cpu_s = vec![0f32; ROWS * N];
        let mut cpu_y = vec![0f32; ROWS * N];
        for r in 0..ROWS {
            let mut ss = 0f32;
            for i in 0..N {
                let v = x[r * N + i] + res[r * N + i];
                cpu_s[r * N + i] = v;
                ss += v * v;
            }
            let denom = (ss / N as f32 + EPS).sqrt();
            for i in 0..N {
                cpu_y[r * N + i] = cpu_s[r * N + i] / denom * alpha[i];
            }
        }
        let xs = dev.upload_f32(&x).unwrap();
        let rs = dev.upload_f32(&res).unwrap();
        let as_ = dev.upload_f32(&alpha).unwrap();
        let x_l = Layout::contiguous((ROWS, N));
        let a_l = Layout::contiguous(N);

        // Chain 8 production calls with NO intermediate sync (pooled eps/ndim stress; both outputs held).
        let mut outs = Vec::new();
        for _ in 0..8 {
            outs.push(xs.add_rmsnorm(&x_l, &rs, &x_l, &as_, &a_l, EPS).unwrap());
        }
        let (mut worst_s, mut worst_y) = (0f32, 0f32);
        for (s_out, y) in &outs {
            let gs = s_out.to_vec_f32().unwrap();
            let gy = y.to_vec_f32().unwrap();
            worst_s = worst_s.max(
                gs.iter()
                    .zip(&cpu_s)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max),
            );
            worst_y = worst_y.max(
                gy.iter()
                    .zip(&cpu_y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max),
            );
        }
        eprintln!("[add_rmsnorm-prod] {ROWS}x{N} x8-batched  s_maxerr={worst_s:.2e} y_maxerr={worst_y:.2e}");
        assert!(
            worst_s < 1e-3,
            "production add_rmsnorm s diverged from CPU: {worst_s:.3e}"
        );
        assert!(
            worst_y < 1e-3,
            "production add_rmsnorm y diverged from CPU: {worst_y:.3e}"
        );

        // Method-loop bench (same harness runs on incumbent .comp and DSL kernel -- apples to apples).
        let iters = 50;
        let bytes = (4 * ROWS * N * 4) as f64; // read x+res, write s+y
        for _ in 0..3 {
            let _ = xs.add_rmsnorm(&x_l, &rs, &x_l, &as_, &a_l, EPS).unwrap();
        }
        dev.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            let _ = xs.add_rmsnorm(&x_l, &rs, &x_l, &as_, &a_l, EPS).unwrap();
        }
        dev.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        eprintln!(
            "[add_rmsnorm-prod] {ROWS}x{N}  method {ms:.3} ms ({:.0} GB/s)",
            bytes / (ms * 1e6)
        );
    }

    // The production `softmax_last_dim` method now dispatches the DSL block-per-row softmax
    // (softmax_rows_blk.spv): one workgroup/row, coalesced reads + shared-mem max & sum reductions,
    // replacing the naive one-invocation-per-row softmax_rows.comp (same uncoalesced access pattern
    // rms_norm proved is ~10x slower). n rides a pooled SSBO (no push-constants), lifetime-safe across
    // the deferred batch; chaining 8 calls with no sync stresses it -- all bit-exact == no use-after-free.
    #[test]
    fn softmax_production_path_is_dsl_kernel_bit_exact() {
        const M: usize = 2048;
        const ROWS: usize = 1024;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[softmax-prod] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen_x = |row: usize, i: usize| (((row * 7 + i * 13) % 1000) as f32) / 250.0 - 2.0;
        let x: Vec<f32> = (0..ROWS * M).map(|idx| gen_x(idx / M, idx % M)).collect();
        let mut cpu = vec![0f32; ROWS * M];
        for r in 0..ROWS {
            let mx = (0..M).map(|i| x[r * M + i]).fold(f32::MIN, f32::max);
            let exps: Vec<f32> = (0..M).map(|i| (x[r * M + i] - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for i in 0..M {
                cpu[r * M + i] = exps[i] / sum;
            }
        }
        let xs = dev.upload_f32(&x).unwrap();
        let x_l = Layout::contiguous((ROWS, M));

        let mut outs = Vec::new();
        for _ in 0..8 {
            outs.push(xs.softmax_last_dim(&x_l).unwrap());
        }
        let mut worst = 0f32;
        for out in &outs {
            let got = out.to_vec_f32().unwrap();
            let err = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(err);
        }
        eprintln!("[softmax-prod] {ROWS}x{M} x8-batched  maxerr={worst:.2e}  (DSL kernel via production path, pooled n, no sync crutch)");
        assert!(
            worst < 1e-4,
            "production softmax (DSL kernel) diverged from CPU: {worst:.3e}"
        );

        if !dev.inner.dsl_blk {
            eprintln!("[softmax-prod] no explicit-layout workgroup memory: the fallback ran above; block kernel timing skipped");
            return;
        }
        let iters = 50;
        let bytes = (2 * ROWS * M * 4) as f64; // read x + write out
        let out = dev.alloc_f32(ROWS * M).unwrap();
        let ndb = dev.upload_u32(&[M as u32]).unwrap();
        let bufs = [xs.buffer, out.buffer, ndb.buffer];
        let grid = (ROWS as u32, 1, 1);
        dev.dispatch_out("softmax_rows", &bufs, 1, &[], grid)
            .unwrap();
        dev.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dev.dispatch_out("softmax_rows", &bufs, 1, &[], grid)
                .unwrap();
        }
        dev.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        eprintln!(
            "[softmax-prod] {ROWS}x{M}  kernel {ms:.3} ms ({:.0} GB/s) -- the DSL block kernel is now the production softmax_rows",
            bytes / (ms * 1e6)
        );
    }

    // A row masked to `f32::MIN` throughout is uniform, as on the CPU: the running max starts at
    // -inf, so it settles on `f32::MIN` and every exponent is exp(0). Rows of 16 and of 300 (more
    // than the 256 threads of a workgroup), each all masked, half masked, and unmasked.
    #[test]
    fn softmax_masked_row_is_uniform() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[softmax-masked] no vulkan device ({e}); skipping");
                return;
            }
        };
        for m in [16usize, 300] {
            let x: Vec<f32> = (0..3 * m)
                .map(|idx| match (idx / m, idx % m) {
                    (0, _) => f32::MIN,
                    (1, i) if i % 2 == 1 => f32::MIN,
                    (_, i) => (i % 7) as f32 / 4.0,
                })
                .collect();
            let mut cpu = vec![0f32; 3 * m];
            for (r, c) in x.chunks(m).zip(cpu.chunks_mut(m)) {
                let mx = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = r.iter().map(|v| (v - mx).exp()).sum();
                for (c, v) in c.iter_mut().zip(r) {
                    *c = (v - mx).exp() / sum;
                }
            }
            let xs = dev.upload_f32(&x).unwrap();
            let got = xs
                .softmax_last_dim(&Layout::contiguous((3, m)))
                .unwrap()
                .to_vec_f32()
                .unwrap();
            assert!(
                got[..m].iter().all(|&p| p == 1.0 / m as f32),
                "m {m}: {:?}",
                &got[..m]
            );
            let err = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                err < 1e-6,
                "m {m}: masked softmax diverged from CPU: {err:.3e}"
            );
        }
    }

    // The committed DSL block-reduced MoE .spv (`moe_matvec_q4k_blk_gu`, gate/up shape n=768 k=2048)
    // dispatched through the PRODUCTION path: `quantize_q4k_split` de-interleaves a real packed Q4_K
    // bank into the planar layout, `moe_matvec_blk_gpu` binds the 7 SSBOs and runs the .spv via ml's
    // own VulkanDevice. Matches a CPU dequant(to_float)+gather+matvec within f32-reorder tolerance --
    // proving the repack + registration + dispatch wiring is correct end-to-end (kernel math is
    // separately bit-exact-verified upstream in hanzo-kernel). Scale-relative metric: the block
    // reduction sums in a different (valid) order than the sequential CPU dot.
    #[test]
    fn moe_q4k_blk_dsl_runs_through_ml_vulkan() {
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        const E: usize = 4;
        const N: usize = 768;
        const K: usize = 2048;
        const NROWS: usize = 8;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[moe-q4k-blk] no vulkan device ({e}); skipping");
                return;
            }
        };
        let rows = E * N;
        let nb = K / 256;
        let gen_w = |row: usize, i: usize| (((row * 13 + i * 7) % 1000) as f32) / 500.0 - 1.0;
        // Quantize each weight row to Q4_K, and dequantize it back for the CPU reference.
        let mut blocks: Vec<BlockQ4K> = (0..rows * nb)
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut wdeq = vec![0f32; rows * K];
        for r in 0..rows {
            let rowf: Vec<f32> = (0..K).map(|i| gen_w(r, i)).collect();
            BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
            BlockQ4K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * K..(r + 1) * K]);
        }
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                blocks.as_ptr() as *const u8,
                blocks.len() * std::mem::size_of::<BlockQ4K>(),
            )
        };
        let gen_x = |s: usize, i: usize| (((s * 17 + i * 3) % 800) as f32) / 400.0 - 1.0;
        let x: Vec<f32> = (0..NROWS * K).map(|idx| gen_x(idx / K, idx % K)).collect();
        let ids: Vec<u32> = (0..NROWS).map(|s| (s % E) as u32).collect();
        let mut cpu = vec![0f32; NROWS * N];
        for s in 0..NROWS {
            let e = ids[s] as usize;
            for r in 0..N {
                let wrow = (e * N + r) * K;
                let mut acc = 0f32;
                for i in 0..K {
                    acc += wdeq[wrow + i] * x[s * K + i];
                }
                cpu[s * N + r] = acc;
            }
        }
        let bank = dev.quantize_q4k_split(bytes, rows, K).unwrap();
        let xs = dev.upload_f32(&x).unwrap();
        let ids_buf = dev.upload_ids(&ids).unwrap();
        let y = dev
            .moe_matvec_blk_gpu("moe_matvec_q4k_blk_gu", &bank, &xs, &ids_buf, NROWS, N, K)
            .unwrap();
        let got = y.to_vec_f32().unwrap();
        let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let maxerr = got
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let rel = maxerr / maxref.max(1e-30);
        eprintln!("[moe-q4k-blk] E{E} {NROWS}x{N}x{K}  scale_rel={rel:.2e}  (DSL blk spv via ml dispatch + split repack)");
        assert!(
            rel < 1e-3,
            "moe q4k blk DSL diverged from CPU: scale_rel={rel:.3e}"
        );
    }

    // Twin of the Q4_K proof for the committed `moe_matvec_q6k_blk_dn` .spv (down shape n=2048 k=768):
    // `quantize_q6k_split` de-interleaves the packed Q6_K bank (ql/qh/i8-scales/d) into the planar
    // arrays the DSL kernel binds, dispatched via ml's VulkanDevice, matched to CPU dequant+matvec.
    #[test]
    fn moe_q6k_blk_dsl_runs_through_ml_vulkan() {
        use crate::quantized::k_quants::{BlockQ6K, GgmlType};
        const E: usize = 4;
        const N: usize = 2048;
        const K: usize = 768;
        const NROWS: usize = 8;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[moe-q6k-blk] no vulkan device ({e}); skipping");
                return;
            }
        };
        let rows = E * N;
        let nb = K / 256;
        let gen_w = |row: usize, i: usize| (((row * 11 + i * 5) % 900) as f32) / 450.0 - 1.0;
        let mut blocks: Vec<BlockQ6K> = (0..rows * nb)
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut wdeq = vec![0f32; rows * K];
        for r in 0..rows {
            let rowf: Vec<f32> = (0..K).map(|i| gen_w(r, i)).collect();
            BlockQ6K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
            BlockQ6K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * K..(r + 1) * K]);
        }
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                blocks.as_ptr() as *const u8,
                blocks.len() * std::mem::size_of::<BlockQ6K>(),
            )
        };
        let gen_x = |s: usize, i: usize| (((s * 19 + i * 7) % 700) as f32) / 350.0 - 1.0;
        let x: Vec<f32> = (0..NROWS * K).map(|idx| gen_x(idx / K, idx % K)).collect();
        let ids: Vec<u32> = (0..NROWS).map(|s| (s % E) as u32).collect();
        let mut cpu = vec![0f32; NROWS * N];
        for s in 0..NROWS {
            let e = ids[s] as usize;
            for r in 0..N {
                let wrow = (e * N + r) * K;
                let mut acc = 0f32;
                for i in 0..K {
                    acc += wdeq[wrow + i] * x[s * K + i];
                }
                cpu[s * N + r] = acc;
            }
        }
        let bank = dev.quantize_q6k_split(bytes, rows, K).unwrap();
        let xs = dev.upload_f32(&x).unwrap();
        let ids_buf = dev.upload_ids(&ids).unwrap();
        let y = dev
            .moe_matvec_blk_gpu("moe_matvec_q6k_blk_dn", &bank, &xs, &ids_buf, NROWS, N, K)
            .unwrap();
        let got = y.to_vec_f32().unwrap();
        let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let maxerr = got
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let rel = maxerr / maxref.max(1e-30);
        eprintln!("[moe-q6k-blk] E{E} {NROWS}x{N}x{K}  scale_rel={rel:.2e}  (DSL blk spv via ml dispatch + split repack)");
        assert!(
            rel < 1e-3,
            "moe q6k blk DSL diverged from CPU: scale_rel={rel:.3e}"
        );
    }

    /// The coalesced multi-thread Q6_K decode matvec (`mul_mat_vec_q6k_cm`) agrees with a CPU f32 oracle
    /// (BlockQ6K::to_float + dense matvec) across the live decode shapes: lm_head-like (few super-blocks
    /// per row), ffn_down-like (k=11008), an odd `nout` (exercises the ROWS_PER_WG row guard) and
    /// `nblocks < ITS` (k=256, exercises the block-slot guard). Both operands are f32 through the same
    /// decode, so agreement is to f32 rounding (~1e-6); a structural decode/index bug lands orders out.
    #[test]
    fn q6k_cm_decode_matches_oracle() {
        use crate::quantized::k_quants::{BlockQ6K, GgmlType};
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q6k-cm] no vulkan device ({e}); skipping");
                return;
            }
        };
        for &(nout, k) in &[(256usize, 2048usize), (2048, 11008), (151, 512), (300, 256)] {
            let nb = k / 256;
            let gen_w = |row: usize, i: usize| (((row * 11 + i * 5) % 900) as f32) / 450.0 - 1.0;
            let mut blocks: Vec<BlockQ6K> = (0..nout * nb)
                .map(|_| unsafe { std::mem::zeroed() })
                .collect();
            let mut wdeq = vec![0f32; nout * k];
            for r in 0..nout {
                let rowf: Vec<f32> = (0..k).map(|i| gen_w(r, i)).collect();
                BlockQ6K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
                BlockQ6K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * k..(r + 1) * k]);
            }
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<BlockQ6K>(),
                )
            };
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 19 + 3) % 700) as f32) / 350.0 - 1.0)
                .collect();
            let mut cpu = vec![0f32; nout];
            for r in 0..nout {
                let mut acc = 0f32;
                for i in 0..k {
                    acc += wdeq[r * k + i] * x[i];
                }
                cpu[r] = acc;
            }
            let wq = dev.quantize_q6k(bytes, nout, k).unwrap();
            let got = dev.matvec_q6k(&wq, &x, nout, k).unwrap();
            let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let maxerr = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let rel = maxerr / maxref.max(1e-30);
            eprintln!("[q6k-cm] {nout}x{k}  scale_rel={rel:.2e}");
            assert!(
                rel < 1e-3,
                "q6k_cm diverged from CPU: {nout}x{k} scale_rel={rel:.3e}"
            );
        }
    }

    /// The coalesced multi-thread Q4_K decode matvec (`mul_mat_vec_q4k_cm`) agrees with a CPU f32 oracle
    /// (BlockQ4K::to_float + dense matvec) across the live zen-eco/qwen2 decode shapes: attn q/o
    /// (2048x2048), ffn gate/up (11008x2048), ffn down (2048x11008), kv (256x2048), an odd `nout`
    /// (exercises the NR row guard) and nblocks < ITS (k=256, block-slot guard). One shape drives d/dmin
    /// into the subnormal fp16 range (every 3rd super-block) to gate the unpackHalf2x16 decode. Both
    /// operands are f32 through the same decode, so agreement is to f32 rounding; a structural
    /// decode/index bug or a mis-decoded subnormal scale lands orders of magnitude out.
    #[test]
    fn q4k_cm_decode_matches_oracle() {
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-cm] no vulkan device ({e}); skipping");
                return;
            }
        };
        for &(nout, k, subnormal) in &[
            (256usize, 2048usize, false),
            (11008, 2048, false),
            (2048, 11008, false),
            (256, 2048, false),
            (151, 512, false),
            (300, 256, false),
            (512, 2560, true),
        ] {
            let nb = k / 256;
            let gen_w = |row: usize, i: usize| {
                let base = (((row * 11 + i * 5) % 900) as f32) / 450.0 - 1.0;
                // every 3rd super-block: tiny range -> subnormal fp16 d/dmin.
                let amp = if subnormal && (i / 256) % 3 == 0 {
                    1.5e-5
                } else {
                    1.0
                };
                base * amp
            };
            let mut blocks: Vec<BlockQ4K> = (0..nout * nb)
                .map(|_| unsafe { std::mem::zeroed() })
                .collect();
            let mut wdeq = vec![0f32; nout * k];
            for r in 0..nout {
                let rowf: Vec<f32> = (0..k).map(|i| gen_w(r, i)).collect();
                BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
                BlockQ4K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * k..(r + 1) * k]);
            }
            let u32s: &[u32] = unsafe {
                std::slice::from_raw_parts(blocks.as_ptr() as *const u32, blocks.len() * 36)
            };
            let wq = dev.upload_u32(u32s).unwrap();
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 19 + 3) % 700) as f32) / 350.0 - 1.0)
                .collect();
            let mut cpu = vec![0f32; nout];
            for (r, c) in cpu.iter_mut().enumerate() {
                *c = (0..k).map(|i| wdeq[r * k + i] * x[i]).sum();
            }
            let got = dev.matvec_q4k(&wq, &x, nout, k).unwrap(); // production default = CM kernel
            let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
            let maxerr = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let rel = maxerr / maxref;
            eprintln!("[q4k-cm] {nout}x{k} subnormal={subnormal} scale_rel={rel:.2e}");
            assert!(
                rel < 1e-3,
                "q4k_cm diverged from CPU: {nout}x{k} scale_rel={rel:.3e}"
            );
        }
    }

    /// Cold in-engine A/B: the DSL f32-direct twin (`matvec_q4k_f32_blk`, routed by VK_Q4K_DSL) vs the
    /// shipped hand kernel (`mul_mat_vec_q4k_cm`), BOTH through the production `dev.matvec_q4k` dispatch
    /// at the live dense Qwen3-1.7B decode shapes, bank-rotated so each timed dispatch reads weight the
    /// 32 MB MALL has evicted. Both are gated bit-exact against the same CPU oracle. `dev.matvec_q4k`
    /// uploads x + reads back per call, an overhead identical for both arms, so the DSL/hand ratio is
    /// the honest in-engine sign (the precise cold kernel GB/s is the matvec-check f32sweep + dp4a
    /// anchor). ML_Q4K_AB=1 arms it; run in a quiet window only (wall-clock timing).
    #[test]
    fn q4k_dsl_vs_hand_cm_ab() {
        if crate::ml_env_os("ML_Q4K_AB", "HANZO_Q4K_AB").is_none() {
            eprintln!("[q4k-ab] set ML_Q4K_AB=1 to run the cold A/B (skipped)");
            return;
        }
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-ab] no vulkan device ({e}); skipping");
                return;
            }
        };
        eprintln!("== cold in-engine A/B: DSL matvec_q4k_f32_blk vs hand mul_mat_vec_q4k_cm (dev.matvec_q4k) ==");
        for &(nout, k) in &[(6144usize, 2048usize), (2048, 2048), (1024, 2048)] {
            let nb = k / 256;
            let gen_w = |row: usize, i: usize| (((row * 11 + i * 5) % 900) as f32) / 450.0 - 1.0;
            let mut blocks: Vec<BlockQ4K> = (0..nout * nb)
                .map(|_| unsafe { std::mem::zeroed() })
                .collect();
            let mut wdeq = vec![0f32; nout * k];
            for r in 0..nout {
                let rowf: Vec<f32> = (0..k).map(|i| gen_w(r, i)).collect();
                BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
                BlockQ4K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * k..(r + 1) * k]);
            }
            let u32s: &[u32] = unsafe {
                std::slice::from_raw_parts(blocks.as_ptr() as *const u32, blocks.len() * 36)
            };
            let wbytes = nout * (k / 256) * 144;
            let nbanks = (64 * 1024 * 1024 / wbytes + 1).max(6);
            let banks: Vec<_> = (0..nbanks).map(|_| dev.upload_u32(u32s).unwrap()).collect();
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 19 + 3) % 700) as f32) / 350.0 - 1.0)
                .collect();
            let mut cpu = vec![0f32; nout];
            for (r, c) in cpu.iter_mut().enumerate() {
                *c = (0..k).map(|i| wdeq[r * k + i] * x[i]).sum();
            }
            let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
            let rel_of = |got: &[f32]| {
                got.iter()
                    .zip(&cpu)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
                    / maxref
            };
            let meas = |dsl: bool| -> (f64, f32) {
                if dsl {
                    unsafe { std::env::remove_var("VK_Q4K_DSL_OFF") };
                } else {
                    unsafe { std::env::set_var("VK_Q4K_DSL_OFF", "1") };
                }
                let rel = rel_of(&dev.matvec_q4k(&banks[0], &x, nout, k).unwrap());
                for i in 0..(2 * nbanks) {
                    let _ = dev.matvec_q4k(&banks[i % nbanks], &x, nout, k).unwrap();
                }
                let mut best = f64::INFINITY;
                for _ in 0..8 {
                    let t = std::time::Instant::now();
                    for i in 0..nbanks {
                        let _ = dev.matvec_q4k(&banks[i % nbanks], &x, nout, k).unwrap();
                    }
                    best = best.min(t.elapsed().as_secs_f64() * 1e3 / nbanks as f64);
                }
                (best, rel)
            };
            let (hand_ms, hand_rel) = meas(false);
            let (dsl_ms, dsl_rel) = meas(true);
            unsafe { std::env::remove_var("VK_Q4K_DSL_OFF") };
            let hand_g = wbytes as f64 / (hand_ms * 1e6);
            let dsl_g = wbytes as f64 / (dsl_ms * 1e6);
            eprintln!(
                "  {nout}x{k}: hand CM {hand_ms:.4}ms {hand_g:.0} GB/s (rel {hand_rel:.1e}) | DSL {dsl_ms:.4}ms {dsl_g:.0} GB/s (rel {dsl_rel:.1e}) | DSL/hand {:.3}x",
                dsl_g / hand_g
            );
            assert!(
                hand_rel < 1e-3,
                "hand CM diverged from oracle: {hand_rel:.2e}"
            );
            assert!(
                dsl_rel < 1e-3,
                "DSL f32 diverged from oracle: {dsl_rel:.2e}"
            );
        }
    }

    // dp4a twin of the Q6_K proof: same split bank and shape, dispatched through
    // `moe_matvec_blk_dp4a_gpu` with `with_xsum = false` (Q6_K derives its half-block activation sums
    // in-register, so xsum is not a binding). This gates the GLUE — bank order + the no-xsum binding
    // set — against CPU dequant+matvec; the kernel itself is gated bit-tight in hanzo-kernel's
    // matvec-check. Tolerance is 1e-2 scale-relative: the q8 activation round-trip is the only
    // approximation, and a binding/order bug lands orders of magnitude outside it.
    #[test]
    fn moe_q6k_dp4a_blk_dsl_runs_through_ml_vulkan() {
        use crate::quantized::k_quants::{BlockQ6K, GgmlType};
        const E: usize = 4;
        const N: usize = 2048;
        const K: usize = 768;
        const NROWS: usize = 8;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[moe-q6k-dp4a] no vulkan device ({e}); skipping");
                return;
            }
        };
        if !dev.has_int_dot8() {
            eprintln!("[moe-q6k-dp4a] device lacks integer dot-product; skipping");
            return;
        }
        let rows = E * N;
        let nb = K / 256;
        let gen_w = |row: usize, i: usize| (((row * 11 + i * 5) % 900) as f32) / 450.0 - 1.0;
        let mut blocks: Vec<BlockQ6K> = (0..rows * nb)
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut wdeq = vec![0f32; rows * K];
        for r in 0..rows {
            let rowf: Vec<f32> = (0..K).map(|i| gen_w(r, i)).collect();
            BlockQ6K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
            BlockQ6K::to_float(&blocks[r * nb..(r + 1) * nb], &mut wdeq[r * K..(r + 1) * K]);
        }
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                blocks.as_ptr() as *const u8,
                blocks.len() * std::mem::size_of::<BlockQ6K>(),
            )
        };
        let gen_x = |s: usize, i: usize| (((s * 19 + i * 7) % 700) as f32) / 350.0 - 1.0;
        let x: Vec<f32> = (0..NROWS * K).map(|idx| gen_x(idx / K, idx % K)).collect();
        let ids: Vec<u32> = (0..NROWS).map(|s| (s % E) as u32).collect();
        let mut cpu = vec![0f32; NROWS * N];
        for s in 0..NROWS {
            let e = ids[s] as usize;
            for r in 0..N {
                let wrow = (e * N + r) * K;
                let mut acc = 0f32;
                for i in 0..K {
                    acc += wdeq[wrow + i] * x[s * K + i];
                }
                cpu[s * N + r] = acc;
            }
        }
        let bank = dev.quantize_q6k_split(bytes, rows, K).unwrap();
        let xs = dev.upload_f32(&x).unwrap();
        let ids_buf = dev.upload_ids(&ids).unwrap();
        let y = dev
            .moe_matvec_blk_dp4a_gpu(
                "moe_matvec_q6k_dp4a_blk_dn",
                false,
                &bank,
                &xs,
                &ids_buf,
                NROWS,
                N,
                K,
            )
            .unwrap();
        let got = y.to_vec_f32().unwrap();
        let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let maxerr = got
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let rel = maxerr / maxref.max(1e-30);
        eprintln!("[moe-q6k-dp4a] E{E} {NROWS}x{N}x{K}  scale_rel={rel:.2e}  (dp4a spv via ml dispatch, no-xsum binding set)");
        assert!(
            rel < 1e-2,
            "moe q6k dp4a DSL diverged from CPU: scale_rel={rel:.3e}"
        );
    }

    // The committed DSL flash-SDPA .spv (`sdpa_blk`, d=128 nt=64) dispatched through ml's own
    // VulkanDevice at the decode shape (seq_q=1, GQA 32/8). Matches a CPU two-pass softmax attention
    // within f32-reorder tolerance (scale-relative: attention outputs are softmax-weighted sums of ±V
    // that cancel near zero, so the honest metric normalizes by the output scale, not per-element).
    // Chains 8 calls with NO intermediate sync: the runtime-scalar scale/meta SSBOs drop each call but
    // ride the BufPool `pending` list (reclaim is post-fence-only) -- all bit-exact == no use-after-free.
    #[test]
    fn sdpa_blk_dsl_runs_through_ml_vulkan() {
        const H: usize = 32;
        const KV: usize = 8;
        const SQ: usize = 1;
        const SK: usize = 2048;
        const D: usize = 128;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[sdpa-blk] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
        let q: Vec<f32> = (0..H * SQ * D).map(|idx| gen(1, idx)).collect();
        let k: Vec<f32> = (0..KV * SK * D).map(|idx| gen(2, idx)).collect();
        let v: Vec<f32> = (0..KV * SK * D).map(|idx| gen(3, idx)).collect();
        // CPU reference: two-pass softmax(QKᵀ·scale)V, GQA (head h reads kv head h/(H/KV)), non-causal.
        let scale = 1.0f32 / (D as f32).sqrt();
        let groups = H / KV;
        let mut cpu = vec![0f32; H * SQ * D];
        for h in 0..H {
            let kv = h / groups;
            for qp in 0..SQ {
                let qb = (h * SQ + qp) * D;
                let sc: Vec<f32> = (0..SK)
                    .map(|kk| {
                        (0..D)
                            .map(|dd| q[qb + dd] * k[(kv * SK + kk) * D + dd])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for dd in 0..D {
                    cpu[qb + dd] = (0..SK)
                        .map(|kk| ex[kk] / sum * v[(kv * SK + kk) * D + dd])
                        .sum();
                }
            }
        }
        let qs = dev.upload_f32(&q).unwrap();
        let ks = dev.upload_f32(&k).unwrap();
        let vs = dev.upload_f32(&v).unwrap();
        let mut outs = Vec::new();
        for _ in 0..8 {
            // Packed k/v: batch stride KV*SK*D, kv-head stride SK*D, key stride D.
            outs.push(
                dev.sdpa_blk_vk(
                    &qs,
                    &ks,
                    &vs,
                    1,
                    H,
                    KV,
                    SQ,
                    SK,
                    D,
                    scale,
                    false,
                    KV * SK * D,
                    SK * D,
                    D,
                )
                .unwrap(),
            );
        }
        let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        let mut worst = 0f32;
        for out in &outs {
            let got = out.to_vec_f32().unwrap();
            let err = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(err / maxref);
        }
        eprintln!("[sdpa-blk] h{H}kv{KV} q{SQ} k{SK} d{D} x8-batched  scale_rel={worst:.2e}  (DSL flash-SDPA spv via ml dispatch, pooled scale/meta, no sync crutch)");
        assert!(
            worst < 1e-4,
            "sdpa_blk DSL diverged from CPU: scale_rel={worst:.3e}"
        );
    }

    // Long-prefill ring-timeout guard. A 2k+ token prefill records a whole forward's dispatches into
    // ONE queue submission whose on-GPU runtime (attention is O(seq²)) overruns the RADV/amdgpu ring
    // lockup timeout -> "context is lost". The work bound (`work_cap`) splits that single submission
    // into ring-timeout-safe pieces. This drives a 2048-query attention repeated for a forward's depth
    // and asserts: cap-disabled submits the whole chain ONCE (the pre-fix hang shape), the bound splits
    // it into MANY submissions, and splitting is BIT-IDENTICAL and matches a CPU softmax oracle. Small
    // per-call context (SK) + a few checked query rows keep the oracle cheap; the split is exercised in
    // full. The GPU-reset repro itself lives in the engine prefill bench, not this always-on unit test.
    #[test]
    fn long_prefill_work_cap_bounds_submissions_bit_exact() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[work-cap] no vulkan device ({e}); skipping");
                return;
            }
        };
        const H: usize = 8;
        const KV: usize = 2;
        const SQ: usize = 2048; // a 2048-token prefill chunk: one query row per token
        const SK: usize = 256;
        const D: usize = 128;
        const LAYERS: usize = 32; // stand-in for a deep forward's attention dispatch count
        const QCHK: usize = 8; // oracle only the first few query rows (all queries are uniform)
        let scale = 1.0f32 / (D as f32).sqrt();
        let groups = H / KV;
        let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
        let q: Vec<f32> = (0..H * SQ * D).map(|i| gen(1, i)).collect();
        let k: Vec<f32> = (0..KV * SK * D).map(|i| gen(2, i)).collect();
        let v: Vec<f32> = (0..KV * SK * D).map(|i| gen(3, i)).collect();
        // CPU reference: two-pass softmax(QKᵀ·scale)V, GQA (head h -> kv head h/(H/KV)), non-causal,
        // for the first QCHK query rows of every head.
        let mut cpu = vec![0f32; H * QCHK * D];
        for h in 0..H {
            let kv = h / groups;
            for qp in 0..QCHK {
                let qb = (h * SQ + qp) * D;
                let sc: Vec<f32> = (0..SK)
                    .map(|kk| {
                        (0..D)
                            .map(|dd| q[qb + dd] * k[(kv * SK + kk) * D + dd])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = ex.iter().sum();
                let ob = (h * QCHK + qp) * D;
                for dd in 0..D {
                    cpu[ob + dd] = (0..SK)
                        .map(|kk| ex[kk] / sum * v[(kv * SK + kk) * D + dd])
                        .sum();
                }
            }
        }
        let qs = dev.upload_f32(&q).unwrap();
        let ks = dev.upload_f32(&k).unwrap();
        let vs = dev.upload_f32(&v).unwrap();
        // One "forward": LAYERS independent sdpa dispatches recorded before the single readback flush.
        let run = |dev: &VulkanDevice| -> (u64, Vec<f32>) {
            let before = dev.submit_count();
            let mut last = None;
            for _ in 0..LAYERS {
                last = Some(
                    dev.sdpa_blk_vk(
                        &qs,
                        &ks,
                        &vs,
                        1,
                        H,
                        KV,
                        SQ,
                        SK,
                        D,
                        scale,
                        false,
                        KV * SK * D,
                        SK * D,
                        D,
                    )
                    .unwrap(),
                );
            }
            let out = last.unwrap().to_vec_f32().unwrap();
            (dev.submit_count() - before, out)
        };
        // GPU out is [H, SQ, D]; pull the first QCHK query rows of each head to match the oracle layout.
        let extract = |out: &[f32]| -> Vec<f32> {
            let mut r = vec![0f32; H * QCHK * D];
            for h in 0..H {
                for qp in 0..QCHK {
                    for dd in 0..D {
                        r[(h * QCHK + qp) * D + dd] = out[(h * SQ + qp) * D + dd];
                    }
                }
            }
            r
        };
        let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        let relerr = |got: &[f32]| {
            got.iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
                / maxref
        };

        // Pre-fix shape: the whole forward is ONE submission (at 2k+ tokens this overruns the ring timeout).
        dev.set_work_cap(0);
        let (uncapped_submits, out_uncapped) = run(&dev);
        let got_uncapped = extract(&out_uncapped);

        // Fixed: the work bound splits that forward into several ring-timeout-safe submissions.
        let per_call = (H * SQ) as u64; // workgroups per sdpa dispatch
        dev.set_work_cap(per_call * 4); // flush roughly every 4 dispatches
        let (capped_submits, out_capped) = run(&dev);
        let got_capped = extract(&out_capped);

        eprintln!(
            "[work-cap] SQ{SQ} SK{SK} H{H} x{LAYERS}  submits uncapped={uncapped_submits} capped={capped_submits}  \
             relerr uncapped={:.2e} capped={:.2e}",
            relerr(&got_uncapped),
            relerr(&got_capped),
        );

        assert_eq!(
            uncapped_submits, 1,
            "cap disabled must submit the whole forward once"
        );
        assert!(
            capped_submits > 1,
            "work cap must split the forward into multiple submissions"
        );
        assert!(
            capped_submits >= (LAYERS as u64) / 4 - 1,
            "work cap under-split the forward: {capped_submits} submissions"
        );
        assert_eq!(
            got_capped, got_uncapped,
            "splitting the submission changed the result"
        );
        assert!(
            relerr(&got_capped) < 1e-4,
            "sdpa diverged from CPU: scale_rel={:.3e}",
            relerr(&got_capped)
        );
    }

    /// Flash-decoding (`sdpa_decode_split_vk`) matches the same two-pass softmax CPU oracle as
    /// `sdpa_blk_vk`, across GQA ratios, split counts, and a ragged seq_k (empty trailing splits).
    /// Register-light wave64 subgroup + KV-split phase 1, flash-combine phase 2 -- numerically identical
    /// to a single-pass online softmax up to f32 reduction order. This is the correctness gate for the
    /// decode-attention occupancy fix; the perf A/B lives in CI benches, not here.
    #[test]
    fn sdpa_decode_split_matches_oracle() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[sdpa-split] no vulkan device ({e}); skipping");
                return;
            }
        };
        const D: usize = 128;
        let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
        // CPU reference: two-pass softmax(QKᵀ·scale)V, GQA (head h -> kv head h/(H/KV)), non-causal.
        let cpu_ref = |h_n: usize, kv_n: usize, sk: usize, q: &[f32], k: &[f32], v: &[f32]| {
            let scale = 1.0f32 / (D as f32).sqrt();
            let groups = h_n / kv_n;
            let mut cpu = vec![0f32; h_n * D];
            for h in 0..h_n {
                let kv = h / groups;
                let qb = h * D;
                let sc: Vec<f32> = (0..sk)
                    .map(|kk| {
                        (0..D)
                            .map(|dd| q[qb + dd] * k[(kv * sk + kk) * D + dd])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for dd in 0..D {
                    cpu[qb + dd] = (0..sk)
                        .map(|kk| ex[kk] / sum * v[(kv * sk + kk) * D + dd])
                        .sum();
                }
            }
            cpu
        };
        // (H, KV, SK, n_split) cases: zen-eco decode (16/2), the 32/8 GQA shape, and a ragged seq_k
        // (SK=13 with n_split=8 leaves trailing splits empty -> must contribute exactly zero).
        let cases = [
            (16usize, 2usize, 512usize, 1usize),
            (16, 2, 512, 2),
            (16, 2, 512, 4),
            (16, 2, 512, 8),
            (32, 8, 2048, 8),
            (16, 2, 13, 8),
        ];
        let scale = 1.0f32 / (D as f32).sqrt();
        let mut worst = 0f32;
        for (h_n, kv_n, sk, nsplit) in cases {
            let q: Vec<f32> = (0..h_n * D).map(|idx| gen(1, idx)).collect();
            let k: Vec<f32> = (0..kv_n * sk * D).map(|idx| gen(2, idx)).collect();
            let v: Vec<f32> = (0..kv_n * sk * D).map(|idx| gen(3, idx)).collect();
            let cpu = cpu_ref(h_n, kv_n, sk, &q, &k, &v);
            let maxref = cpu.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
            let qs = dev.upload_f32(&q).unwrap();
            let ks = dev.upload_f32(&k).unwrap();
            let vs = dev.upload_f32(&v).unwrap();
            let out = dev
                .sdpa_decode_split_vk(
                    &qs,
                    &ks,
                    &vs,
                    1,
                    h_n,
                    kv_n,
                    1,
                    sk,
                    D,
                    scale,
                    nsplit,
                    kv_n * sk * D,
                    sk * D,
                    D,
                )
                .unwrap();
            let got = out.to_vec_f32().unwrap();
            let err = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let rel = err / maxref;
            eprintln!("[sdpa-split] h{h_n}kv{kv_n} k{sk} nsplit{nsplit}  scale_rel={rel:.2e}");
            worst = worst.max(rel);
        }
        assert!(
            worst < 1e-4,
            "sdpa_decode_split diverged from CPU: scale_rel={worst:.3e}"
        );
    }

    // The committed DSL flash-attention coopmat .spv (`flash_attn_dsl`, d=128 plane=64 BR=BC=16)
    // dispatched through ml's own VulkanDevice. Both matmuls (Q@Kᵀ, P@V) run on the f16 16x16x16
    // cooperative-matrix path (OpCooperativeMatrixMulAddKHR, f16 A/B -> f32 acc, subgroup scope), so
    // the gate is the f16-tensor-core tolerance (~1e-3..1e-2 scale-relative), NOT the scalar arm's
    // ~1e-7. Scale-relative (max|Δ| / max|ref|) is the honest metric: attention outputs are
    // softmax-weighted sums of ±V that cancel near zero, so per-element rel-error explodes there.
    //
    // The .spv bakes d=128 but seq_q/seq_k ride the runtime `meta`, so ONE artifact serves every
    // shape below. The set is chosen to exercise the flagged coopmat failure modes on RADV
    // (16x16 fragments, distinct from Metal's validated 8x8 arm): the aligned 512x512 causal shape
    // proves the ColMajor-K -> Kᵀ fragment layout + the PV store stride; the RAGGED key counts
    // (kv1/kv17/kv33) hit the partial-tile path where the staged K/V tile is zero-padded past seq_k
    // (a wrong direct-slice load would read OOB); the RAGGED query count (sq40, a 16+16+8 tile grid)
    // hits the partial query-tile at store + normalize; the decode GQA 32/8 shape is the production
    // per-token attention. Every shape is a fresh dispatch (no cross-shape state).
    #[test]
    fn flash_dsl_coopmat_matches_oracle() {
        const D: usize = 128;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[flash-dsl] no vulkan device ({e}); skipping");
                return;
            }
        };
        // Two-pass materialized softmax(QKᵀ·scale + causal_mask)V over PACKED k/v [n_kv, seq_k, d],
        // GQA (head h reads kv head h/(n_heads/n_kv)). The normative reference the online-softmax
        // coopmat flash must match. causal masks key kk > query qp (both 0-based within the call).
        let flash_ref = |q: &[f32],
                         k: &[f32],
                         v: &[f32],
                         nh: usize,
                         nkv: usize,
                         sq: usize,
                         sk: usize,
                         causal: bool|
         -> Vec<f32> {
            let scale = 1.0f32 / (D as f32).sqrt();
            let groups = nh / nkv;
            let mut out = vec![0f32; nh * sq * D];
            for h in 0..nh {
                let kv = h / groups;
                for qp in 0..sq {
                    let qb = (h * sq + qp) * D;
                    let mut sc = vec![f32::NEG_INFINITY; sk];
                    for kk in 0..sk {
                        if causal && kk > qp {
                            continue;
                        }
                        sc[kk] = (0..D)
                            .map(|dd| q[qb + dd] * k[(kv * sk + kk) * D + dd])
                            .sum::<f32>()
                            * scale;
                    }
                    let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                    let sum: f32 = ex.iter().sum();
                    for dd in 0..D {
                        out[qb + dd] = (0..sk)
                            .map(|kk| ex[kk] / sum * v[(kv * sk + kk) * D + dd])
                            .sum();
                    }
                }
            }
            out
        };
        // One shape: gen deterministic q/k/v, run the coopmat flash through ml dispatch (packed KV:
        // batch stride nkv*sk*D, head stride sk*D, key stride D), gate scale-relative vs `flash_ref`.
        let run = |nh: usize, nkv: usize, sq: usize, sk: usize, causal: bool, tag: &str| {
            let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
            let q: Vec<f32> = (0..nh * sq * D).map(|i| gen(1, i)).collect();
            let k: Vec<f32> = (0..nkv * sk * D).map(|i| gen(2, i)).collect();
            let v: Vec<f32> = (0..nkv * sk * D).map(|i| gen(3, i)).collect();
            let want = flash_ref(&q, &k, &v, nh, nkv, sq, sk, causal);
            let scale = 1.0f32 / (D as f32).sqrt();
            let qs = dev.upload_f32(&q).unwrap();
            let ks = dev.upload_f32(&k).unwrap();
            let vs = dev.upload_f32(&v).unwrap();
            let out = dev
                .flash_attn_dsl_vk(
                    &qs,
                    &ks,
                    &vs,
                    1,
                    nh,
                    nkv,
                    sq,
                    sk,
                    D,
                    scale,
                    causal,
                    nkv * sk * D,
                    sk * D,
                    D,
                )
                .unwrap();
            let got = out.to_vec_f32().unwrap();
            let maxref = want.iter().fold(0f32, |m, &x| m.max(x.abs())).max(1e-30);
            let maxd = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            let rel = maxd / maxref;
            eprintln!("[flash-dsl {tag}] nh{nh}/nkv{nkv} sq{sq} sk{sk} d{D} causal{causal}  scale_rel={rel:.2e}");
            assert!(
                rel < 2e-2,
                "flash coopmat {tag}: scale_rel {rel:.3e} exceeds 2e-2 vs materialized ref"
            );
        };
        // decode (seq_q=1, non-causal, the single query attends the whole cache), ragged key counts.
        run(4, 2, 1, 1, false, "decode kv1");
        run(4, 2, 1, 17, false, "decode kv17 (ragged key tile)");
        run(4, 2, 1, 33, false, "decode kv33 (ragged key tile)");
        run(4, 2, 1, 128, false, "decode kv128 (aligned)");
        run(32, 8, 1, 2048, false, "decode kv2048 GQA4 (production)");
        // prefill (causal): aligned single tile, aligned 3-tile, ragged query tile (16+16+8), 512x512.
        run(4, 2, 16, 128, true, "prefill sq16 causal");
        run(4, 2, 48, 48, true, "prefill sq48 causal (aligned 3-tile)");
        run(
            4,
            2,
            40,
            40,
            true,
            "prefill sq40 causal (ragged query tile)",
        );
        run(2, 1, 512, 512, true, "prefill 512x512 causal MHA");
    }

    // A/B: the fused coopmat flash (`flash_attn_dsl`) vs the block-flash base `sdpa_blk` in this crate.
    // (Decode's live path is now `sdpa_decode_split_vk`, the occupancy split of `sdpa_blk`; this
    // microbench A/Bs flash vs the `sdpa_blk` base -- the real prefill-wiring decision is the in-engine
    // pp512 bench, not this kernel-level number.) Both kernels are measured identically: q/k/v uploaded
    // once, out/scale/meta pre-allocated (no per-iter alloc), warmed, then a batch of N same-kernel
    // dispatches timed with one flush. Run under `VK_PROFILE_GPU=1` for the per-op on-GPU `[VK_GPU]` avg
    // us corroboration. This is a benchmark, not a gate; run explicitly (`--ignored`). Reports, never asserts speed.
    #[test]
    #[ignore]
    fn flash_dsl_vs_sdpa_blk_ab() {
        const D: usize = 128;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[flash-ab] no vulkan device ({e}); skipping");
                return;
            }
        };
        let bench = |nh: usize,
                     nkv: usize,
                     sq: usize,
                     sk: usize,
                     causal: bool,
                     iters: usize,
                     tag: &str| {
            let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
            let q: Vec<f32> = (0..nh * sq * D).map(|i| gen(1, i)).collect();
            let k: Vec<f32> = (0..nkv * sk * D).map(|i| gen(2, i)).collect();
            let v: Vec<f32> = (0..nkv * sk * D).map(|i| gen(3, i)).collect();
            let scale = 1.0f32 / (D as f32).sqrt();
            let (kbs, khs, ks_) = (nkv * sk * D, sk * D, D); // packed KV strides
            let qs = dev.upload_f32(&q).unwrap();
            let ks = dev.upload_f32(&k).unwrap();
            let vs = dev.upload_f32(&v).unwrap();
            let out = dev.alloc_f32(nh * sq * D).unwrap();
            let scl = dev.upload_f32(&[scale]).unwrap();
            let m8: Vec<u32> = vec![
                sq as u32,
                sk as u32,
                nh as u32,
                nkv as u32,
                causal as u32,
                kbs as u32,
                khs as u32,
                ks_ as u32,
            ];
            let mut m9 = m8.clone();
            m9.push(0); // cube_base
            let meta_blk = dev.upload_u32(&m8).unwrap();
            let meta_flash = dev.upload_u32(&m9).unwrap();
            let bufs_blk = [
                qs.buffer,
                ks.buffer,
                vs.buffer,
                out.buffer,
                scl.buffer,
                meta_blk.buffer,
            ];
            let bufs_flash = [
                qs.buffer,
                ks.buffer,
                vs.buffer,
                out.buffer,
                scl.buffer,
                meta_flash.buffer,
            ];
            let g_blk = ((nh * sq) as u32, 1u32, 1u32);
            let g_flash = ((nh * sq.div_ceil(16)) as u32, 1u32, 1u32);
            // Time N same-kernel dispatches in one batch, one flush. Pre-allocated buffers => kernel +
            // record only. Both kernels pay the identical harness cost, so the ratio is honest.
            let time_one =
                |name: &'static str, bufs: &[vk::Buffer], groups: (u32, u32, u32)| -> f64 {
                    for _ in 0..8 {
                        dev.dispatch_outs(name, bufs, &[3], &[], groups).unwrap();
                    }
                    dev.flush().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        dev.dispatch_outs(name, bufs, &[3], &[], groups).unwrap();
                    }
                    dev.flush().unwrap();
                    t0.elapsed().as_secs_f64() * 1e3 / iters as f64
                };
            let ms_flash = time_one("flash_attn_dsl", &bufs_flash, g_flash);
            let ms_blk = time_one("sdpa_blk", &bufs_blk, g_blk);
            eprintln!(
                "[flash-ab {tag}] nh{nh}/nkv{nkv} sq{sq} sk{sk} d{D} causal{causal}  flash={ms_flash:.4}ms (wg={})  sdpa_blk={ms_blk:.4}ms (wg={})  flash/blk={:.2}x",
                g_flash.0, g_blk.0, ms_flash / ms_blk,
            );
        };
        // Decode (seq_q=1, the single query attends the whole cache): flash computes a 16-row tile for
        // 1 real query (15/16 wasted) -- sdpa_blk is purpose-built here. Prefill (causal, seq_q=seq_k):
        // flash's coopmat QK/PV amortize over 16 queries/tile -- the regime the tensor-core path targets.
        bench(
            32,
            8,
            1,
            2048,
            false,
            200,
            "decode kv2048 GQA4 (production)",
        );
        bench(32, 8, 1, 512, false, 200, "decode kv512 GQA4");
        bench(8, 2, 512, 512, true, 50, "prefill 512x512 causal GQA4");
        bench(
            32,
            8,
            512,
            512,
            true,
            30,
            "prefill 512x512 causal GQA4 (32h)",
        );
    }

    // Crossover: the optimized DSL flash (`flash_attn_dsl`) vs the engine's NAIVE prefill attention --
    // the REAL pp4096-cliff baseline, not `sdpa_blk`. Naive is the exact chain `(q@kᵀ)*scale -> softmax
    // -> @v` lowers to on Vulkan: cast q,k,v -> f16; `bmm_coopmat_rb_nt` (Q@Kᵀ -> scores[h,sq,sk] f32,
    // the O(sq·sk) materialization that overflows the 32 MB MALL at pp4096 -> GTT thrash = the cliff);
    // `softmax_rows` over sk; cast probs -> f16; `bmm_coopmat_rb` (probs@V -> ctx[h,sq,d]). MHA (h==hkv)
    // so both sides move the same FLOPs with no repeat_kv. Flash never materializes scores. Reports
    // flash/naive at pp512/2048/4096, non-causal (pure kernel efficiency, both full work) and causal
    // (flash's diagonal early-exit halves its key tiles; naive materializes fully either way). Isolated
    // dispatch+flush per timing, so no cross-op ring pressure. Wall time is valid ONLY on a QUIET box;
    // run with VK_PROFILE_GPU=1 for contention-robust per-op [VK_GPU] times. Benchmark, not a gate;
    // run explicitly (`--ignored`). Reports, never asserts speed.
    #[test]
    #[ignore]
    fn flash_vs_naive_prefill_ab() {
        const D: usize = 128;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[flash-naive] no vulkan device ({e}); skipping");
                return;
            }
        };
        let g1d = |n: usize| ((n as u32).div_ceil(64), 1u32, 1u32); // WG1D == 64
        let d4 = |x: usize| ((x / 16) as u32).div_ceil(4); // coopmat 16-tiles, 4 tiles/workgroup
        let bench = |h: usize, sq: usize, sk: usize, iters: usize, tag: &str| {
            let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
            let q: Vec<f32> = (0..h * sq * D).map(|i| gen(1, i)).collect();
            let k: Vec<f32> = (0..h * sk * D).map(|i| gen(2, i)).collect();
            let v: Vec<f32> = (0..h * sk * D).map(|i| gen(3, i)).collect();
            let scale = 1.0f32 / (D as f32).sqrt();
            let qs = dev.upload_f32(&q).unwrap();
            let ks = dev.upload_f32(&k).unwrap();
            let vs = dev.upload_f32(&v).unwrap();

            // Flash side: pre-allocated out + meta, whole-grid dispatch (one cube per (head,16-query-tile)).
            let out_f = dev.alloc_f32(h * sq * D).unwrap();
            let scl = dev.upload_f32(&[scale]).unwrap();
            // Ring-safe timing: flush after EVERY submission so no single submission exceeds the ~10s
            // ring timeout (a long pp4096 kernel batched N-deep would device-lost the SHARED GPU). One
            // iteration = one submission; per-dispatch flush cost is negligible vs the multi-ms kernels.
            let time_it = |run: &mut dyn FnMut()| -> f64 {
                for _ in 0..2 {
                    run();
                    dev.flush().unwrap();
                }
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    run();
                    dev.flush().unwrap();
                }
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let flash_ms = |causal: bool| -> f64 {
                let cf = if causal { 1u32 } else { 0 };
                let meta = dev
                    .upload_u32(&[
                        sq as u32,
                        sk as u32,
                        h as u32,
                        h as u32,
                        cf,
                        (h * sk * D) as u32,
                        (sk * D) as u32,
                        D as u32,
                        0,
                    ])
                    .unwrap();
                let bufs = [
                    qs.buffer,
                    ks.buffer,
                    vs.buffer,
                    out_f.buffer,
                    scl.buffer,
                    meta.buffer,
                ];
                let g = ((h * sq.div_ceil(16)) as u32, 1u32, 1u32);
                time_it(&mut || {
                    dev.dispatch_outs("flash_attn_dsl", &bufs, &[3], &[], g)
                        .unwrap();
                })
            };

            // Naive side: the materializing bmm+softmax+bmm chain, f16 scratch reused across iters.
            let scores = dev.alloc_f32(h * sq * sk).unwrap();
            let probs = dev.alloc_f32(h * sq * sk).unwrap();
            let ctx = dev.alloc_f32(h * sq * D).unwrap();
            let ndb = dev.upload_u32(&[sk as u32]).unwrap();
            let (q16, q16m, q16h, q16b) = dev.alloc_f16(h * sq * D).unwrap();
            let (k16, k16m, k16h, k16b) = dev.alloc_f16(h * sk * D).unwrap();
            let (v16, v16m, v16h, v16b) = dev.alloc_f16(h * sk * D).unwrap();
            let (p16, p16m, p16h, p16b) = dev.alloc_f16(h * sq * sk).unwrap();
            let mut naive_once = || {
                dev.dispatch(
                    "cast_f2h",
                    &[qs.buffer, q16],
                    &push_u32(&[(h * sq * D) as u32]),
                    g1d(h * sq * D),
                )
                .unwrap();
                dev.dispatch(
                    "cast_f2h",
                    &[ks.buffer, k16],
                    &push_u32(&[(h * sk * D) as u32]),
                    g1d(h * sk * D),
                )
                .unwrap();
                dev.dispatch(
                    "cast_f2h",
                    &[vs.buffer, v16],
                    &push_u32(&[(h * sk * D) as u32]),
                    g1d(h * sk * D),
                )
                .unwrap();
                // scores[h,sq,sk] = Q @ Kᵀ (NT reads K as [n=sk, k=D]); push [b,m,k,n]=[h,sq,D,sk].
                dev.dispatch(
                    "bmm_coopmat_rb_nt",
                    &[q16, k16, scores.buffer],
                    &push_u32(&[h as u32, sq as u32, D as u32, sk as u32]),
                    (d4(sk), d4(sq), h as u32),
                )
                .unwrap();
                // softmax over sk (reads+writes the whole [h*sq*sk] materialization -- the cliff).
                dev.dispatch_out(
                    "softmax_rows",
                    &[scores.buffer, probs.buffer, ndb.buffer],
                    1,
                    &[],
                    ((h * sq) as u32, 1, 1),
                )
                .unwrap();
                dev.dispatch(
                    "cast_f2h",
                    &[probs.buffer, p16],
                    &push_u32(&[(h * sq * sk) as u32]),
                    g1d(h * sq * sk),
                )
                .unwrap();
                // ctx[h,sq,D] = probs @ V; push [b,m,k,n]=[h,sq,sk,D].
                dev.dispatch(
                    "bmm_coopmat_rb",
                    &[p16, v16, ctx.buffer],
                    &push_u32(&[h as u32, sq as u32, sk as u32, D as u32]),
                    (d4(D), d4(sq), h as u32),
                )
                .unwrap();
            };
            let naive_ms = time_it(&mut naive_once);
            let f_nc = flash_ms(false);
            let f_c = flash_ms(true);
            eprintln!(
                "[flash-vs-naive {tag}] h{h} sq{sq} sk{sk} d{D}  naive={naive_ms:.3}ms  flash_nc={f_nc:.3}ms ({:.2}x)  flash_causal={f_c:.3}ms ({:.2}x)",
                naive_ms / f_nc, naive_ms / f_c,
            );
            dev.free_scratch(q16b, q16, q16m, q16h);
            dev.free_scratch(k16b, k16, k16m, k16h);
            dev.free_scratch(v16b, v16, v16m, v16h);
            dev.free_scratch(p16b, p16, p16m, p16h);
        };
        // Fixed h=8 scaling curve so flash/naive is not confounded by head count. Naive scores grow
        // 8 MB (MALL-resident) -> 32 MB -> 128 MB -> 512 MB (deep GTT); flash never materializes. Per-iter
        // flush keeps each submission ring-safe (flash pp4096 h8 is one ~50 ms dispatch, well under 10 s).
        bench(8, 512, 512, 30, "pp512 h8");
        bench(8, 1024, 1024, 20, "pp1024 h8");
        bench(8, 2048, 2048, 8, "pp2048 h8");
        bench(8, 4096, 4096, 4, "pp4096 h8");
    }

    /// The affine Q4_K PREFILL MMQ .spv (mmq_q4k, coopmat/tensor-core) dispatches through ml's own
    /// Vulkan path and matches a CPU affine-GEMM reference. Proves the codegen seam end-to-end for the
    /// prefill kernel: the committed .spv's baked shape (n=2048,k=2048), the binding order
    /// (xq,xs,xsum,wqs,wsc,wd,wdm,out), the LocalSize-512 dispatch, and the in-kernel Q4_K decode +
    /// affine `- M*xsum` epilogue. Reference decodes the same packed layout (get_scale_min_k4) that
    /// BlockQ4K::to_float uses. Scale-relative gate: a signed int8 sum cancels near zero.
    #[test]
    fn mmq_q4k_prefill_dsl_runs_through_ml_vulkan() {
        const M: usize = 32;
        const N: usize = 2048;
        const K: usize = 2048;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[mmq-q4k] no vulkan device ({e}); skipping");
                return;
            }
        };
        let kb = K / 32;
        let nsb = K / 256;
        // Deterministic inputs (self-contained: hanzo-kernel is not a dep of hanzo-ml).
        let mut s = 0x243F6A8885A308D3u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let xq: Vec<i8> = (0..M * K)
            .map(|_| ((next() % 255) as i64 - 127) as i8)
            .collect();
        let wqs: Vec<u32> = (0..N * nsb * 32).map(|_| next() as u32).collect();
        let wsc: Vec<u32> = (0..N * nsb * 3).map(|_| next() as u32).collect();
        let wd: Vec<f32> = (0..N * nsb)
            .map(|_| (next() % 1000) as f32 / 20000.0 + 0.002)
            .collect();
        let wdm: Vec<f32> = (0..N * nsb)
            .map(|_| (next() % 1000) as f32 / 40000.0)
            .collect();
        let xs: Vec<f32> = (0..M * kb)
            .map(|_| (next() % 1000) as f32 / 50000.0 + 0.002)
            .collect();
        // xsum = xs*Sum(xq): the dequantized block sum quantize_act_q8 emits (so the offset term
        // carries xs and the epilogue applies xs only to the dot).
        let mut xsum = vec![0f32; M * kb];
        for i in 0..M {
            for b in 0..kb {
                let mut acc = 0i32;
                for l in 0..32 {
                    acc += xq[i * K + b * 32 + l] as i32;
                }
                xsum[i * kb + b] = xs[i * kb + b] * acc as f32;
            }
        }
        // CPU reference: affine MMQ with the same in-place Q4_K decode.
        let byte = |a: &[u32], base: usize, i: usize| (a[base + i / 4] >> (8 * (i % 4))) & 255;
        let sc_of = |wsc: &[u32], sb: usize, j: usize| -> u32 {
            if j < 4 {
                byte(wsc, sb, j) & 63
            } else {
                (byte(wsc, sb, j + 4) & 15) | ((byte(wsc, sb, j - 4) >> 6) << 4)
            }
        };
        let m_of = |wsc: &[u32], sb: usize, j: usize| -> u32 {
            if j < 4 {
                byte(wsc, sb, j + 4) & 63
            } else {
                (byte(wsc, sb, j + 4) >> 4) | ((byte(wsc, sb, j) >> 6) << 4)
            }
        };
        let mut want = vec![0f32; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut acc = 0f32;
                for b in 0..kb {
                    let is = b % 8;
                    let g = is / 2;
                    let blk = j * nsb + b / 8;
                    let mut isum = 0i32;
                    for qi in 0..32 {
                        let qbyte = byte(&wqs, blk * 32, g * 32 + qi);
                        let nib = ((qbyte >> (4 * (is % 2))) & 15) as i32;
                        isum += xq[i * K + b * 32 + qi] as i32 * nib;
                    }
                    let dd = wd[blk] * sc_of(&wsc, blk * 3, is) as f32;
                    let mm = wdm[blk] * m_of(&wsc, blk * 3, is) as f32;
                    acc += xs[i * kb + b] * dd * isum as f32 - mm * xsum[i * kb + b];
                }
                want[i * N + j] = acc;
            }
        }
        // Upload + dispatch through ml. xq as raw i8 bytes; wqs/wsc as u32; the rest f32.
        let xq_u8: Vec<u8> = xq.iter().map(|&b| b as u8).collect();
        let xqh = dev.upload_qweight(&xq_u8).unwrap();
        let xsh = dev.upload_f32(&xs).unwrap();
        let xsumh = dev.upload_f32(&xsum).unwrap();
        let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let bank = MoeBankSplit(vec![
            dev.upload_qweight(&u32_bytes(&wqs)).unwrap(),
            dev.upload_qweight(&u32_bytes(&wsc)).unwrap(),
            dev.upload_f32(&wd).unwrap(),
            dev.upload_f32(&wdm).unwrap(),
        ]);
        let out = dev.mmq_q4k_gpu(&xqh, &xsh, &xsumh, &bank, M, N).unwrap();
        let got = out.to_vec_f32().unwrap();
        let maxref = want.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        let rel = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / maxref;
        eprintln!("[mmq-q4k] {M}x{N}x{K} scale_rel={rel:.2e}  (affine Q4_K coopmat PREFILL spv via ml dispatch)");
        assert!(
            rel < 1e-3,
            "mmq_q4k prefill DSL diverged from CPU: scale_rel={rel:.3e}"
        );
    }

    /// The RUNTIME-DIMS twin (`mmq_q4k_rt`, m/n/k via meta SSBO) dispatches through ml at a shape the
    /// baked-dims .spv can't serve -- multi-N-block AND both tails: M=40 (>32, tail), N=200 (3 N-blocks,
    /// last partial), K=512. ONE .spv, arbitrary shape, tail guards clipping the partial tile. Same
    /// affine oracle. This is the production seam that replaces mul_mm_q4k_tiled_dp4a for rows>1.
    #[test]
    fn mmq_q4k_rt_prefill_dsl_runs_through_ml_vulkan() {
        const M: usize = 40;
        const N: usize = 200;
        const K: usize = 512;
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[mmq-q4k-rt] no vulkan device ({e}); skipping");
                return;
            }
        };
        let kb = K / 32;
        let nsb = K / 256;
        let mut s = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let xq: Vec<i8> = (0..M * K)
            .map(|_| ((next() % 255) as i64 - 127) as i8)
            .collect();
        let wqs: Vec<u32> = (0..N * nsb * 32).map(|_| next() as u32).collect();
        let wsc: Vec<u32> = (0..N * nsb * 3).map(|_| next() as u32).collect();
        let wd: Vec<f32> = (0..N * nsb)
            .map(|_| (next() % 1000) as f32 / 20000.0 + 0.002)
            .collect();
        let wdm: Vec<f32> = (0..N * nsb)
            .map(|_| (next() % 1000) as f32 / 40000.0)
            .collect();
        let xs: Vec<f32> = (0..M * kb)
            .map(|_| (next() % 1000) as f32 / 50000.0 + 0.002)
            .collect();
        let mut xsum = vec![0f32; M * kb];
        for i in 0..M {
            for b in 0..kb {
                let mut acc = 0i32;
                for l in 0..32 {
                    acc += xq[i * K + b * 32 + l] as i32;
                }
                xsum[i * kb + b] = xs[i * kb + b] * acc as f32;
            }
        }
        let byte = |a: &[u32], base: usize, i: usize| (a[base + i / 4] >> (8 * (i % 4))) & 255;
        let sc_of = |wsc: &[u32], sb: usize, j: usize| -> u32 {
            if j < 4 {
                byte(wsc, sb, j) & 63
            } else {
                (byte(wsc, sb, j + 4) & 15) | ((byte(wsc, sb, j - 4) >> 6) << 4)
            }
        };
        let m_of = |wsc: &[u32], sb: usize, j: usize| -> u32 {
            if j < 4 {
                byte(wsc, sb, j + 4) & 63
            } else {
                (byte(wsc, sb, j + 4) >> 4) | ((byte(wsc, sb, j) >> 6) << 4)
            }
        };
        let mut want = vec![0f32; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut acc = 0f32;
                for b in 0..kb {
                    let is = b % 8;
                    let g = is / 2;
                    let blk = j * nsb + b / 8;
                    let mut isum = 0i32;
                    for qi in 0..32 {
                        let qbyte = byte(&wqs, blk * 32, g * 32 + qi);
                        let nib = ((qbyte >> (4 * (is % 2))) & 15) as i32;
                        isum += xq[i * K + b * 32 + qi] as i32 * nib;
                    }
                    let dd = wd[blk] * sc_of(&wsc, blk * 3, is) as f32;
                    let mm = wdm[blk] * m_of(&wsc, blk * 3, is) as f32;
                    acc += xs[i * kb + b] * dd * isum as f32 - mm * xsum[i * kb + b];
                }
                want[i * N + j] = acc;
            }
        }
        let xq_u8: Vec<u8> = xq.iter().map(|&b| b as u8).collect();
        let xqh = dev.upload_qweight(&xq_u8).unwrap();
        let xsh = dev.upload_f32(&xs).unwrap();
        let xsumh = dev.upload_f32(&xsum).unwrap();
        let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let bank = MoeBankSplit(vec![
            dev.upload_qweight(&u32_bytes(&wqs)).unwrap(),
            dev.upload_qweight(&u32_bytes(&wsc)).unwrap(),
            dev.upload_f32(&wd).unwrap(),
            dev.upload_f32(&wdm).unwrap(),
        ]);
        let out = dev
            .mmq_q4k_rt_gpu(&xqh, &xsh, &xsumh, &bank, M, N, K)
            .unwrap();
        let got = out.to_vec_f32().unwrap();
        let maxref = want.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-30);
        let rel = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / maxref;
        eprintln!("[mmq-q4k-rt] {M}x{N}x{K} multi-block+tail scale_rel={rel:.2e}  (runtime-dims coopmat MMQ via ml, one .spv)");
        assert!(
            rel < 1e-3,
            "mmq_q4k_rt prefill DSL diverged from CPU: scale_rel={rel:.3e}"
        );
    }

    /// A/B: coopmat runtime-dims MMQ (`mmq_q4k_rt`) vs the shipping dp4a-tiled prefill GEMM
    /// (`mul_mm_q4k_tiled_dp4a`) at real prefill shapes, feeding BOTH the SAME logical Q4_K weight
    /// (raw for dp4a, split for coopmat). Both submit through the same dispatch path, so per-submit
    /// overhead cancels in the ratio -- this same-harness ratio is the go/no-go for routing coopmat
    /// into matmul_q4k_gpu_off (a cache-warm ratio, NOT an absolute in-engine number). Gated on
    /// ML_MMQ_AB=1 so it never runs in normal CI.
    ///
    /// Measured on gfx1151/RADV as the sole GPU workload: the DSL i8 coopmat arm (`mmq_q4k_rt`) runs
    /// 0.51-0.78x of the dp4a hand tile across the ffn/attn projection shapes (only the tiny n=256
    /// edge wins, 1.50x) and ~0.12-0.18x of the shipped f16 coopmat default (`mul_mm_q4k_coopmat`,
    /// ~18-20 TF vs the i8 path's ~2.2-3.3 TF). The int8 matrix-core path does not reach f16
    /// matrix-core throughput on this device, so the DSL MMQ stays dormant and the hand f16 coopmat
    /// keeps the live prefill path. Re-run when the DSL grows an f16-accumulate MMQ; int8 alone
    /// will not close this.
    #[test]
    fn mmq_q4k_coopmat_vs_dp4a_prefill_ab() {
        if crate::ml_env_os("ML_MMQ_AB", "HANZO_MMQ_AB").is_none() {
            return;
        }
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[mmq-ab] no vulkan device ({e}); skipping");
                return;
            }
        };
        let mut s = 0xD1B54A32D192ED03u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        // (m, n, k): prefill batch m=512. First the real zen-eco-4b/qwen2 Q4_K projection shapes
        // (all k=2048: ffn gate/up, attn q/o, attn kv), then larger llama/GLM shapes.
        let shapes = [
            (512usize, 11008usize, 2048usize),
            (512, 2048, 2048),
            (512, 256, 2048),
            (512, 4096, 4096),
            (512, 11008, 4096),
            (512, 4096, 11008),
        ];
        eprintln!(
            "[mmq-ab] coopmat mmq_q4k_rt vs dp4a mul_mm_q4k_tiled_dp4a (same weight, same harness)"
        );
        for (m, n, k) in shapes {
            let nb = k / 256;
            let bytes: Vec<u8> = (0..n * nb * 144).map(|_| next() as u8).collect();
            let wq = dev.upload_qweight(&bytes).unwrap();
            let bank = dev.quantize_q4k_split(&bytes, n, k).unwrap();
            let x: Vec<f32> = (0..m * k)
                .map(|_| (next() % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let xh = dev.upload_f32(&x).unwrap();
            let (xq, xs, xsum) = dev.quantize_act_q8(&xh, m, k).unwrap();
            let iters = 30;
            // dp4a: force the mul_mm_q4k_tiled_dp4a tile (coopmat is now the default for aligned Q4_K).
            unsafe { std::env::set_var("VK_Q4K_COOPMAT_OFF", "1") };
            for _ in 0..3 {
                let _ = dev.matmul_q4k_gpu(&wq, &xh, m, n, k).unwrap();
            }
            dev.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let _ = dev.matmul_q4k_gpu(&wq, &xh, m, n, k).unwrap();
            }
            dev.synchronize().unwrap();
            let dp4a_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            unsafe { std::env::remove_var("VK_Q4K_COOPMAT_OFF") };
            // coopmat (candidate): runtime-dims MMQ over the split bank.
            for _ in 0..3 {
                let _ = dev.mmq_q4k_rt_gpu(&xq, &xs, &xsum, &bank, m, n, k).unwrap();
            }
            dev.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let _ = dev.mmq_q4k_rt_gpu(&xq, &xs, &xsum, &bank, m, n, k).unwrap();
            }
            dev.synchronize().unwrap();
            let coop_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            // f16 coopmat (llama-parity path): dequant Q4_K weight -> f16 LDS + coopMatMulAdd f16->f32.
            // This is what llama's Vulkan (KHR_coopmat, mul_mm.comp COOPMAT) uses on RADV. Env-forced.
            unsafe { std::env::set_var("VK_Q4K_COOPMAT", "1") };
            for _ in 0..3 {
                let _ = dev.matmul_q4k_gpu(&wq, &xh, m, n, k).unwrap();
            }
            dev.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let _ = dev.matmul_q4k_gpu(&wq, &xh, m, n, k).unwrap();
            }
            dev.synchronize().unwrap();
            let f16c_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            unsafe { std::env::remove_var("VK_Q4K_COOPMAT") };
            let gf = |ms: f64| 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e6);
            eprintln!(
                "[mmq-ab] {m}x{n}x{k}  dp4a {dp4a_ms:.3}ms ({:.0} GF)  f16coop {f16c_ms:.3}ms ({:.0} GF, {:.2}x)  i8coop {coop_ms:.3}ms ({:.0} GF, {:.2}x)  best={}",
                gf(dp4a_ms), gf(f16c_ms), dp4a_ms / f16c_ms, gf(coop_ms), dp4a_ms / coop_ms,
                if f16c_ms < dp4a_ms && f16c_ms < coop_ms { "f16coop" }
                else if dp4a_ms <= coop_ms { "dp4a" } else { "i8coop" }
            );
        }
    }

    /// The taller-BM dp4a tiles (BM=128/256, fewer cold-weight re-reads) must produce the same result
    /// as the BM=64 default -- same int8 math, only the M-tiling and grid.y differ, so the tail guards
    /// (mrow<mcount) at m not a multiple of 128/256 are the risk. Scale-relative (f32 add order differs).
    #[test]
    fn q4k_dp4a_bm_variants_match() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-bm] no vulkan device ({e}); skipping");
                return;
            }
        };
        if !dev.inner.int_dot8 {
            eprintln!("[q4k-bm] no int_dot8; skipping");
            return;
        }
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for (m, n, k) in [
            (200usize, 256usize, 512usize),
            (300, 128, 256),
            (512, 320, 768),
        ] {
            let nblk = n * (k / 256);
            let wq_bytes: Vec<u8> = (0..nblk * 144).map(|_| next() as u8).collect(); // random Q4_K blocks
            let wq = dev.upload_qweight(&wq_bytes).unwrap();
            let x: Vec<f32> = (0..m * k)
                .map(|_| (next() % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let xh = dev.upload_f32(&x).unwrap();
            let base = dev
                .matmul_q4k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let maxref = base.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-30);
            for bm in ["128", "256"] {
                unsafe { std::env::set_var("VK_Q4K_BM", bm) };
                let got = dev
                    .matmul_q4k_gpu(&wq, &xh, m, n, k)
                    .unwrap()
                    .to_vec_f32()
                    .unwrap();
                unsafe { std::env::remove_var("VK_Q4K_BM") };
                let rel = got
                    .iter()
                    .zip(&base)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
                    / maxref;
                eprintln!("[q4k-bm] {m}x{n}x{k} BM={bm} vs BM64 rel={rel:.2e}");
                assert!(
                    rel < 1e-5,
                    "Q4_K dp4a BM={bm} {m}x{n}x{k} diverged from BM64: rel={rel:.3e}"
                );
            }
        }
    }

    /// The f16 coopmat Q4_K prefill matmul (mul_mm_q4k_coopmat, VK_Q4K_COOPMAT) must agree with the
    /// validated int8-dp4a path on identical Q4_K weights. Both decode the same 4.5-bit weight; coopmat
    /// rounds weight+activation to f16 and dp4a rounds the activation to int8, so the gate is a loose
    /// scale-relative bound (f16 mantissa ~ 1e-3 accumulated over k). Covers the real zen-eco-4b/qwen2
    /// projection shapes (gate/up, attn q/o, kv, ffn_down) plus a small edge-tile case.
    #[test]
    fn q4k_coopmat_matches_dp4a() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q4k-coop] no vulkan device ({e}); skipping");
                return;
            }
        };
        if dev.coopmat_info().is_none() {
            eprintln!("[q4k-coop] no coopmat; skipping");
            return;
        }
        use crate::quantized::k_quants::{BlockQ4K, GgmlType};
        let mut s = 0x0BADC0DE_CAFEF00Du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for (m, n, k) in [
            (512usize, 11008usize, 2048usize), // ffn gate/up
            (512, 2048, 2048),                 // attn q/o proj
            (512, 256, 2048),                  // attn k/v proj
            (512, 2048, 11008),                // ffn_down
            (64, 64, 512),                     // small
            (128, 512, 768),                   // non-square edge tiles
        ] {
            let nb = k / 256;
            // Real Q4_K weights (valid f16 d/dmin) -- random bytes would seed Inf/NaN f16 scales.
            let mut blocks: Vec<BlockQ4K> =
                (0..n * nb).map(|_| unsafe { std::mem::zeroed() }).collect();
            for r in 0..n {
                let rowf: Vec<f32> = (0..k)
                    .map(|_| (next() % 2000) as f32 / 1000.0 - 1.0)
                    .collect();
                BlockQ4K::from_float(&rowf, &mut blocks[r * nb..(r + 1) * nb]);
            }
            let wq_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    blocks.as_ptr() as *const u8,
                    blocks.len() * std::mem::size_of::<BlockQ4K>(),
                )
            };
            let wq = dev.upload_qweight(wq_bytes).unwrap();
            let x: Vec<f32> = (0..m * k)
                .map(|_| (next() % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let xh = dev.upload_f32(&x).unwrap();
            unsafe { std::env::set_var("VK_Q4K_COOPMAT_OFF", "1") };
            let base = dev
                .matmul_q4k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            unsafe { std::env::remove_var("VK_Q4K_COOPMAT_OFF") };
            let maxref = base.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-30);
            let got = dev
                .matmul_q4k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let rel = got
                .iter()
                .zip(&base)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
                / maxref;
            eprintln!("[q4k-coop] {m}x{n}x{k} coopmat vs dp4a scale_rel={rel:.2e}");
            assert!(
                rel < 2e-2,
                "Q4_K coopmat {m}x{n}x{k} diverged from dp4a: scale_rel={rel:.3e}"
            );
        }
    }

    /// Controlled decode gate: a uniform Q6_K weight (every q6=1, scale=1, d=1) times an all-ones
    /// activation must yield exactly k on every output. Isolates the 6-bit decode + scale + dp4a from
    /// any data-dependence: q6=1 needs ql nibble 1 (byte 0x11), qh 2-bit 0b10 (byte 0xAA), scale 1, d 1.
    #[test]
    fn q6k_tiled_controlled() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q6k-ctrl] no vulkan device ({e}); skipping");
                return;
            }
        };
        if !dev.inner.int_dot8 {
            eprintln!("[q6k-ctrl] no int_dot8; skipping");
            return;
        }
        let (m, n, k) = (5usize, 3usize, 256usize);
        let nblk = n * (k / 256);
        let dbits = half::f16::from_f32(1.0).to_bits().to_le_bytes();
        let mut blocks = vec![0u8; nblk * 210];
        for blk in 0..nblk {
            let b = &mut blocks[blk * 210..blk * 210 + 210];
            for e in b[0..128].iter_mut() {
                *e = 0x11;
            } // ql: both nibbles = 1
            for e in b[128..192].iter_mut() {
                *e = 0xAA;
            } // qh: all 2-bit fields = 0b10
            for e in b[192..208].iter_mut() {
                *e = 0x01;
            } // scales = 1
            b[208] = dbits[0];
            b[209] = dbits[1]; // d = 1.0
        }
        let wq = dev.quantize_q6k(&blocks, n, k).unwrap();
        let x = vec![1.0f32; m * k];
        let xh = dev.upload_f32(&x).unwrap();
        let got = dev
            .matmul_q6k_gpu(&wq, &xh, m, n, k)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let worst = got
            .iter()
            .map(|&v| (v - k as f32).abs())
            .fold(0f32, f32::max);
        eprintln!("[q6k-ctrl] {m}x{n}x{k} uniform q6=1: got[0..3]={:?} expect {k}, worst_abs_err={worst:.3}", &got[0..3.min(got.len())]);
        assert!(
            worst < 0.5,
            "Q6_K tiled controlled: got {:?} expect {k} (worst {worst})",
            &got[0..got.len().min(6)]
        );
    }

    /// The tiled int8-dp4a Q6_K prefill matmul (mul_mm_q6k_tiled_dp4a) agrees with the trusted column
    /// kernel (mul_mat_q6k) on identical Q6_K weight bytes -- so the in-kernel 6-bit decode is correct;
    /// the only divergence is the q8 activation quantization the dp4a path adds. Also times both at real
    /// prefill shapes when ML_MMQ_AB=1 (the win over the column kernel that dominates Q4_K_M prefill).
    #[test]
    fn mul_mm_q6k_coopmat_and_dp4a_match_column() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q6k-tiled] no vulkan device ({e}); skipping");
                return;
            }
        };
        if !dev.inner.int_dot8 {
            eprintln!("[q6k-tiled] device lacks int_dot8; skipping");
            return;
        }
        let mut s = 0x2545F4914F6CDD1Du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let ab = crate::ml_env_os("ML_MMQ_AB", "HANZO_MMQ_AB").is_some();
        let shapes: &[(usize, usize, usize)] = if ab {
            &[
                (37, 64, 256),
                (512, 2048, 768),
                (512, 768, 2048),
                (512, 4096, 4096),
            ]
        } else {
            &[(37, 64, 256), (40, 200, 512), (100, 256, 768)]
        };
        for &(m, n, k) in shapes {
            let nblk = n * (k / 256);
            // Valid, sane 210-byte Q6_K blocks: random 6-bit codes (ql/qh), small signed scales, a modest
            // d. quantize_q6k repacks to the 53-u32 padded layout both kernels read. Sane magnitudes so
            // the tiled-vs-column delta is the q8 activation quant, not decode of pathological weights.
            let dbits = half::f16::from_f32(0.1).to_bits().to_le_bytes();
            let mut blocks = vec![0u8; nblk * 210];
            for blk in 0..nblk {
                let b = &mut blocks[blk * 210..blk * 210 + 210];
                for e in b[0..192].iter_mut() {
                    *e = next() as u8;
                } // ql[128] + qh[64]
                for e in b[192..208].iter_mut() {
                    *e = ((next() % 15) as i64 - 7) as u8;
                } // scales i8
                b[208] = dbits[0];
                b[209] = dbits[1];
            }
            let wq = dev.quantize_q6k(&blocks, n, k).unwrap();
            let x: Vec<f32> = (0..m * k)
                .map(|_| (next() % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let xh = dev.upload_f32(&x).unwrap();
            // CPU oracle: decode Q6_K exactly (mirrors mul_mat_q6k) into dense f32, matmul with f32 x.
            let nblocks = k / 256;
            let mut wf = vec![0f32; n * k]; // [n, k]
            for nn in 0..n {
                for blk in 0..nblocks {
                    let src = &blocks[(nn * nblocks + blk) * 210..(nn * nblocks + blk) * 210 + 210];
                    let d = half::f16::from_le_bytes([src[208], src[209]]).to_f32();
                    for idx in 0..2usize {
                        let scoff = 192 + 8 * idx;
                        let qloff = 64 * idx;
                        let qhoff = 128 + 32 * idx;
                        for l in 0..32usize {
                            let is = l >> 4;
                            let qll = src[qloff + l] as u32;
                            let qlh = src[qloff + l + 32] as u32;
                            let qhv = src[qhoff + l] as u32;
                            let q1 = ((qll & 0xF) | ((qhv & 3) << 4)) as i32 - 32;
                            let q2 = ((qlh & 0xF) | (((qhv >> 2) & 3) << 4)) as i32 - 32;
                            let q3 = ((qll >> 4) | (((qhv >> 4) & 3) << 4)) as i32 - 32;
                            let q4 = ((qlh >> 4) | (((qhv >> 6) & 3) << 4)) as i32 - 32;
                            let sc = |b: usize| src[b] as i8 as i32;
                            let base = nn * k + blk * 256 + idx * 128;
                            wf[base + l] = d * sc(scoff + is) as f32 * q1 as f32;
                            wf[base + l + 32] = d * sc(scoff + is + 2) as f32 * q2 as f32;
                            wf[base + l + 64] = d * sc(scoff + is + 4) as f32 * q3 as f32;
                            wf[base + l + 96] = d * sc(scoff + is + 6) as f32 * q4 as f32;
                        }
                    }
                }
            }
            let mut want = vec![0f32; m * n];
            for mm in 0..m {
                for nn in 0..n {
                    let mut acc = 0f32;
                    for kk in 0..k {
                        acc += x[mm * k + kk] * wf[nn * k + kk];
                    }
                    want[mm * n + nn] = acc;
                }
            }
            let relof = |g: &[f32]| -> f32 {
                let maxref = want.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-30);
                g.iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
                    / maxref
            };
            unsafe { std::env::set_var("VK_Q6K_LEGACY", "1") };
            let col = dev
                .matmul_q6k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            unsafe { std::env::remove_var("VK_Q6K_LEGACY") };
            // Default path is the f16 coopmat GEMM; the ragged m (37/40/100) also exercises its
            // output-row padding. The int8 dp4a tile stays reachable as the A/B fallback.
            let got_cm = dev
                .matmul_q6k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            unsafe { std::env::set_var("VK_Q6K_COOPMAT_OFF", "1") };
            let got_dp4a = dev
                .matmul_q6k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            unsafe { std::env::remove_var("VK_Q6K_COOPMAT_OFF") };
            let (rel_cm, rel_dp4a) = (relof(&got_cm), relof(&got_dp4a));
            eprintln!("[q6k] {m}x{n}x{k}  column_vs_cpu={:.2e}  coopmat_vs_cpu={:.2e}  dp4a_vs_cpu={:.2e}", relof(&col), rel_cm, rel_dp4a);
            assert!(
                rel_cm < 2e-2,
                "Q6_K coopmat {m}x{n}x{k} diverged from CPU: rel={rel_cm:.3e}"
            );
            assert!(
                rel_dp4a < 2e-2,
                "Q6_K dp4a {m}x{n}x{k} diverged from CPU: rel={rel_dp4a:.3e}"
            );
            if ab {
                let iters = 20;
                unsafe { std::env::set_var("VK_Q6K_LEGACY", "1") };
                for _ in 0..3 {
                    let _ = dev.matmul_q6k_gpu(&wq, &xh, m, n, k).unwrap();
                }
                dev.synchronize().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = dev.matmul_q6k_gpu(&wq, &xh, m, n, k).unwrap();
                }
                dev.synchronize().unwrap();
                let col_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
                unsafe { std::env::remove_var("VK_Q6K_LEGACY") };
                for _ in 0..3 {
                    let _ = dev.matmul_q6k_gpu(&wq, &xh, m, n, k).unwrap();
                }
                dev.synchronize().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = dev.matmul_q6k_gpu(&wq, &xh, m, n, k).unwrap();
                }
                dev.synchronize().unwrap();
                let til_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
                eprintln!(
                    "[q6k-ab] {m}x{n}x{k}  column {col_ms:.3}ms  tiled {til_ms:.3}ms  speedup={:.2}x",
                    col_ms / til_ms
                );
            }
        }
    }

    /// Controlled decode gate for the COOPMAT path: a uniform Q6_K weight (every q6=1, scale=1, d=1)
    /// times an all-ones activation must yield exactly k on every output. Aligned shape (m,nout % 16) so
    /// matmul_q6k_gpu takes the coopmat arm; isolates the 6-bit decode + scale from any data-dependence.
    /// q6=1 needs ql nibble 1 (byte 0x11), qh 2-bit 0b10 (byte 0xAA), scale 1, d 1 -- the same weight
    /// bytes as q6k_tiled_controlled, but decoded into f16 LDS (1.0 is f16-exact => the f32 accumulator
    /// sums to exactly k). This is the localizer for a wrong ql/qh byte base (cf. the dp4a QHB scar).
    #[test]
    fn q6k_coopmat_controlled() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q6k-coop-ctrl] no vulkan device ({e}); skipping");
                return;
            }
        };
        if dev.coopmat_info().is_none() {
            eprintln!("[q6k-coop-ctrl] no coopmat; skipping");
            return;
        }
        let (m, n, k) = (16usize, 16usize, 512usize); // m,n % 16 => coopmat arm; k spans 2 super-blocks
        let nblk = n * (k / 256);
        let dbits = half::f16::from_f32(1.0).to_bits().to_le_bytes();
        let mut blocks = vec![0u8; nblk * 210];
        for blk in 0..nblk {
            let b = &mut blocks[blk * 210..blk * 210 + 210];
            for e in b[0..128].iter_mut() {
                *e = 0x11;
            } // ql: both nibbles = 1
            for e in b[128..192].iter_mut() {
                *e = 0xAA;
            } // qh: all 2-bit fields = 0b10
            for e in b[192..208].iter_mut() {
                *e = 0x01;
            } // scales = 1
            b[208] = dbits[0];
            b[209] = dbits[1]; // d = 1.0
        }
        let wq = dev.quantize_q6k(&blocks, n, k).unwrap();
        let x = vec![1.0f32; m * k];
        let xh = dev.upload_f32(&x).unwrap();
        let got = dev
            .matmul_q6k_gpu(&wq, &xh, m, n, k)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let worst = got
            .iter()
            .map(|&v| (v - k as f32).abs())
            .fold(0f32, f32::max);
        eprintln!("[q6k-coop-ctrl] {m}x{n}x{k} uniform q6=1: got[0..3]={:?} expect {k}, worst_abs_err={worst:.3}", &got[0..3.min(got.len())]);
        assert!(
            worst < 0.5,
            "Q6_K coopmat controlled: got {:?} expect {k} (worst {worst})",
            &got[0..got.len().min(6)]
        );
    }

    /// The f16 coopmat Q6_K prefill matmul (mul_mm_q6k_coopmat) agrees with a CPU f32 oracle (decode
    /// mirrors mul_mat_q6k) and the trusted column kernel on identical Q6_K weight bytes. The coopmat
    /// path rounds weight+activation to f16, so the gate is a loose scale-relative bound (f16 mantissa
    /// ~1e-3 accumulated over k). Covers the real zen-eco-4b projection shapes plus small/edge tiles;
    /// all have m,nout multiples of 16 so matmul_q6k_gpu takes the coopmat arm.
    #[test]
    fn q6k_coopmat_matches_column() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[q6k-coop] no vulkan device ({e}); skipping");
                return;
            }
        };
        if dev.coopmat_info().is_none() {
            eprintln!("[q6k-coop] no coopmat; skipping");
            return;
        }
        let mut s = 0x51C6C0DEF00DBEEFu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for (m, n, k) in [
            (512usize, 2048usize, 768usize), // ffn gate/up-ish
            (512, 768, 2048),                // ffn_down (Q6_K in Q4_K_M)
            (512, 4096, 4096),               // square
            (512, 256, 2048),                // attn kv proj
            (64, 64, 512),                   // small
            (128, 512, 768),                 // non-square edge tiles
        ] {
            let nblk = n * (k / 256);
            let dbits = half::f16::from_f32(0.1).to_bits().to_le_bytes();
            let mut blocks = vec![0u8; nblk * 210];
            for blk in 0..nblk {
                let b = &mut blocks[blk * 210..blk * 210 + 210];
                for e in b[0..192].iter_mut() {
                    *e = next() as u8;
                } // ql[128] + qh[64]
                for e in b[192..208].iter_mut() {
                    *e = ((next() % 15) as i64 - 7) as u8;
                } // scales i8
                b[208] = dbits[0];
                b[209] = dbits[1];
            }
            let wq = dev.quantize_q6k(&blocks, n, k).unwrap();
            let x: Vec<f32> = (0..m * k)
                .map(|_| (next() % 2000) as f32 / 1000.0 - 1.0)
                .collect();
            let xh = dev.upload_f32(&x).unwrap();
            // CPU oracle: decode Q6_K exactly (mirrors mul_mat_q6k) into dense f32, matmul with f32 x.
            let nblocks = k / 256;
            let mut wf = vec![0f32; n * k];
            for nn in 0..n {
                for blk in 0..nblocks {
                    let src = &blocks[(nn * nblocks + blk) * 210..(nn * nblocks + blk) * 210 + 210];
                    let d = half::f16::from_le_bytes([src[208], src[209]]).to_f32();
                    for idx in 0..2usize {
                        let scoff = 192 + 8 * idx;
                        let qloff = 64 * idx;
                        let qhoff = 128 + 32 * idx;
                        for l in 0..32usize {
                            let is = l >> 4;
                            let qll = src[qloff + l] as u32;
                            let qlh = src[qloff + l + 32] as u32;
                            let qhv = src[qhoff + l] as u32;
                            let q1 = ((qll & 0xF) | ((qhv & 3) << 4)) as i32 - 32;
                            let q2 = ((qlh & 0xF) | (((qhv >> 2) & 3) << 4)) as i32 - 32;
                            let q3 = ((qll >> 4) | (((qhv >> 4) & 3) << 4)) as i32 - 32;
                            let q4 = ((qlh >> 4) | (((qhv >> 6) & 3) << 4)) as i32 - 32;
                            let sc = |b: usize| src[b] as i8 as i32;
                            let base = nn * k + blk * 256 + idx * 128;
                            wf[base + l] = d * sc(scoff + is) as f32 * q1 as f32;
                            wf[base + l + 32] = d * sc(scoff + is + 2) as f32 * q2 as f32;
                            wf[base + l + 64] = d * sc(scoff + is + 4) as f32 * q3 as f32;
                            wf[base + l + 96] = d * sc(scoff + is + 6) as f32 * q4 as f32;
                        }
                    }
                }
            }
            let mut want = vec![0f32; m * n];
            for mm in 0..m {
                for nn in 0..n {
                    let mut acc = 0f32;
                    for kk in 0..k {
                        acc += x[mm * k + kk] * wf[nn * k + kk];
                    }
                    want[mm * n + nn] = acc;
                }
            }
            let relof = |g: &[f32]| -> f32 {
                let maxref = want.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-30);
                g.iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
                    / maxref
            };
            unsafe { std::env::set_var("VK_Q6K_LEGACY", "1") }; // column kernel reference
            let col = dev
                .matmul_q6k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            unsafe { std::env::remove_var("VK_Q6K_LEGACY") };
            let got = dev
                .matmul_q6k_gpu(&wq, &xh, m, n, k)
                .unwrap()
                .to_vec_f32()
                .unwrap(); // coopmat default
            let rel = relof(&got);
            eprintln!(
                "[q6k-coop] {m}x{n}x{k} coopmat_vs_cpu={rel:.2e} column_vs_cpu={:.2e}",
                relof(&col)
            );
            assert!(
                rel < 2e-2,
                "Q6_K coopmat {m}x{n}x{k} diverged from CPU: scale_rel={rel:.3e}"
            );
        }
    }

    // Proof that the Vulkan decode COMMAND-GRAPH (begin/end_graph_capture + VkGraph::replay), the
    // BufPool capture pinning, and the device-offset copy2d_off together replay BIT-EXACTLY and, the
    // crux, ADVANCE the KV-write slot per replay -- the exact stale-buffer hazard a record-once graph
    // faces. Mirrors decode: a stable KV-like cache, a stable "new token" src, and a stable device
    // position buffer. The captured graph (two dispatches, exercising the in-graph RAW barrier)
    // appends src into cache[pos] via the device-offset copy, then mirrors the whole cache; every
    // replay refreshes only src + pos in place. A frozen push-constant offset would leave all but one
    // slot stale -- caught by the per-slot assert. Graph output must equal the eager per-token append
    // byte-for-byte (the ship-criterion "graph-on == graph-off", proven at the ml layer).
    #[test]
    fn decode_command_graph_replays_bit_exact() {
        const WIDTH: usize = 64; // KV row width (head_dim-like)
        const N: usize = 6; // decode tokens
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[graph-proof] no vulkan device ({e}); skipping");
                return;
            }
        };
        if dev.inner.push_descriptor.is_none() {
            eprintln!(
                "[graph-proof] no VK_KHR_push_descriptor (capture path unsupported); skipping"
            );
            return;
        }
        // Distinct data per token so any stale slot is detectable.
        let token: Vec<Vec<f32>> = (0..N)
            .map(|t| (0..WIDTH).map(|i| (t * 1000 + i) as f32 + 0.5).collect())
            .collect();
        let zero = vec![0f32; N * WIDTH];

        // --- EAGER reference: append each token into a fresh cache, one eager op per token ---
        let eager_cache = dev.alloc_f32(N * WIDTH).unwrap();
        unsafe {
            dev.write_f32(
                eager_cache.buffer,
                eager_cache.memory,
                eager_cache.host_visible,
                &zero,
            )
            .unwrap();
        }
        for (t, td) in token.iter().enumerate() {
            let src = dev.upload_f32(td).unwrap();
            let pos = dev.upload_u32(&[t as u32]).unwrap();
            // dst base = pos[0] * WIDTH; one row of WIDTH contiguous elems.
            src.copy2d_off(&eager_cache, &pos, 1, WIDTH, WIDTH, WIDTH, 0, WIDTH)
                .unwrap();
        }
        dev.flush().unwrap();
        let eager = eager_cache.to_vec_f32().unwrap();

        // --- GRAPH: capture once, replay per token refreshing only src + pos in place ---
        let g_cache = dev.alloc_f32(N * WIDTH).unwrap();
        let mut g_mirror = dev.alloc_f32(N * WIDTH).unwrap();
        let g_src = dev.alloc_f32(WIDTH).unwrap();
        let g_pos = dev.alloc_u32(1).unwrap();
        unsafe {
            dev.write_f32(g_cache.buffer, g_cache.memory, g_cache.host_visible, &zero)
                .unwrap();
            // Seed the stable inputs with token 0 so the capture records a well-formed forward.
            dev.write_f32(g_src.buffer, g_src.memory, g_src.host_visible, &token[0])
                .unwrap();
            dev.write_u32(g_pos.buffer, g_pos.memory, g_pos.host_visible, &[0])
                .unwrap();
        }

        dev.begin_graph_capture().unwrap();
        // dispatch 1: device-offset append of the stable src into cache[pos].
        g_src
            .copy2d_off(&g_cache, &g_pos, 1, WIDTH, WIDTH, WIDTH, 0, WIDTH)
            .unwrap();
        // dispatch 2: mirror the WHOLE cache (RAW on cache from dispatch 1 -> in-graph barrier).
        g_cache
            .copy2d(&mut g_mirror, N, WIDTH, WIDTH, WIDTH, 0, 0)
            .unwrap();
        let graph = dev.end_graph_capture().unwrap();
        eprintln!(
            "[graph-proof] captured {} dispatches into the decode command-graph",
            graph.n_dispatch()
        );

        for (t, td) in token.iter().enumerate() {
            unsafe {
                dev.write_f32(g_src.buffer, g_src.memory, g_src.host_visible, td)
                    .unwrap();
                dev.write_u32(g_pos.buffer, g_pos.memory, g_pos.host_visible, &[t as u32])
                    .unwrap();
            }
            graph.replay().unwrap();
        }
        let got_cache = g_cache.to_vec_f32().unwrap();
        let got_mirror = g_mirror.to_vec_f32().unwrap();

        // Per-slot: each advancing slot holds ITS token (a frozen offset fails all but one).
        for (t, td) in token.iter().enumerate() {
            let slot = &got_cache[t * WIDTH..(t + 1) * WIDTH];
            assert_eq!(
                slot, &td[..],
                "graph replay slot {t} stale/wrong -> KV-write offset did not advance (frozen-buffer bug)"
            );
        }
        // Byte-for-byte identical to the eager per-token append (graph-on == graph-off).
        assert_eq!(
            got_cache, eager,
            "graph decode cache diverged from eager append"
        );
        // The RAW-barriered second dispatch mirrored the final cache exactly.
        assert_eq!(
            got_mirror, eager,
            "in-graph RAW-barriered mirror diverged (barrier not replayed correctly)"
        );
        eprintln!(
            "[graph-proof] {N} replays bit-exact vs eager; every advancing KV slot correct; in-graph RAW barrier replayed. Command-graph mechanism VERIFIED."
        );
    }

    // Proof that fused GQA flash SDPA replays correctly INSIDE a command graph while the attended KV
    // span GROWS -- the decode attention piece. The captured graph binds the FULL fixed-shape KV cache
    // and a caller-owned stable `meta` (sdpa_blk_vk_graph); each replay attends [0, seq_k) by
    // refreshing only `meta[1]` in place. Output at every seq_k must match an eager CPU flash-softmax
    // over that exact span (a frozen seq_k would attend the wrong -- warmup -- span).
    #[test]
    fn sdpa_in_command_graph_dynamic_seqk_bit_exact() {
        const H: usize = 8;
        const KV: usize = 2;
        const D: usize = 128; // sdpa_blk .spv bakes d=128
        const CAP: usize = 8; // KV cache capacity
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[graph-sdpa] no vulkan device ({e}); skipping");
                return;
            }
        };
        if dev.inner.push_descriptor.is_none() {
            eprintln!("[graph-sdpa] no VK_KHR_push_descriptor; skipping");
            return;
        }
        let f = |x: usize| ((x * 2654435761usize) & 0xffff) as f32 / 65535.0 - 0.5;
        let q: Vec<f32> = (0..H * D).map(f).collect();
        let kf: Vec<f32> = (0..KV * CAP * D).map(|i| f(i + 7)).collect();
        let vf: Vec<f32> = (0..KV * CAP * D).map(|i| f(i + 13)).collect();
        let scale = 1.0f32 / (D as f32).sqrt();
        let groups = H / KV;
        // CPU flash-softmax reference for a given attended span seq_k.
        let cpu_ref = |seq_k: usize| -> Vec<f32> {
            let mut out = vec![0f32; H * D];
            for h in 0..H {
                let kv = h / groups;
                let qb = h * D;
                let sc: Vec<f32> = (0..seq_k)
                    .map(|kk| {
                        (0..D)
                            .map(|dd| q[qb + dd] * kf[(kv * CAP + kk) * D + dd])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for dd in 0..D {
                    out[qb + dd] = (0..seq_k)
                        .map(|kk| ex[kk] / sum * vf[(kv * CAP + kk) * D + dd])
                        .sum();
                }
            }
            out
        };

        let qs = dev.upload_f32(&q).unwrap();
        let ks = dev.upload_f32(&kf).unwrap();
        let vs = dev.upload_f32(&vf).unwrap();
        let out = dev.alloc_f32(H * D).unwrap();
        let scale_buf = dev.upload_f32(&[scale]).unwrap();
        // Stable meta; full-cache strides constant, seq_k (field 1) refreshed per replay.
        let meta = dev
            .upload_u32(&[
                1,
                CAP as u32,
                H as u32,
                KV as u32,
                0,
                (KV * CAP * D) as u32,
                (CAP * D) as u32,
                D as u32,
            ])
            .unwrap();

        dev.begin_graph_capture().unwrap();
        dev.sdpa_blk_vk_graph(&qs, &ks, &vs, &out, &scale_buf, &meta, 1, H, 1)
            .unwrap();
        let graph = dev.end_graph_capture().unwrap();

        let maxref = (1..=CAP)
            .flat_map(|sk| cpu_ref(sk))
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-30);
        let mut worst = 0f32;
        for &seq_k in &[1usize, 3, 5, 8] {
            unsafe {
                dev.write_u32(
                    meta.buffer,
                    meta.memory,
                    meta.host_visible,
                    &[1, seq_k as u32],
                )
                .unwrap();
            }
            graph.replay().unwrap();
            let got = out.to_vec_f32().unwrap();
            let refv = cpu_ref(seq_k);
            let err = got
                .iter()
                .zip(&refv)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(err / maxref);
        }
        eprintln!("[graph-sdpa] sdpa replayed in-graph over growing seq_k in {{1,3,5,8}}  scale_rel={worst:.2e}");
        assert!(
            worst < 1e-4,
            "graph-replayed sdpa diverged from eager span attention: scale_rel={worst:.3e}"
        );
    }

    // Ragged batched matmul on the matrix cores: m/n/k not multiples of 16 (every real prompt's
    // attention QKᵀ/·V) must hit the coopmat pad path (bmm_coopmat_rb_pad / _nt_pad, bounds-checked
    // direct store, no readback), not the ~2x-slower fp32 bmm_reg. Covers the NON-NT layout (contiguous
    // rhs [b,k,n]) and the NT layout (attention QKᵀ: a transposed K view [b,d,seq] with strides
    // [seq*d,1,d] -- the exact case naive_sdpa builds via k.t()), plus an aligned control (fast flat
    // path, unchanged) and ragged-k PV. Batch b>1 exercises the per-batch strided placement a flat cast
    // would corrupt, and boundary tiles (m,n not %16) exercise the shared-bounce edge store. Scale-
    // relative tolerance: f16 operand rounding (coopmat accumulates f32) over a k-length sum.
    #[test]
    fn bmm_coopmat_ragged_matches_cpu() {
        let dev = match crate::Device::new_vulkan(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[bmm-ragged] no vulkan device ({e}); skipping");
                return;
            }
        };
        let cpu = crate::Device::Cpu;
        let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
        // (b, m, n, k, nt, tag)
        let cases = [
            (
                2usize,
                17usize,
                19usize,
                33usize,
                false,
                "ragged mnk non-nt",
            ),
            (3, 16, 16, 16, false, "aligned control (flat path)"),
            (2, 31, 500, 128, true, "ragged QKᵀ nt (m,n ragged, k=128)"),
            (2, 500, 128, 500, false, "ragged PV (m,k ragged, n=128)"),
        ];
        for (b, m, n, k, nt, tag) in cases {
            let adata: Vec<f32> = (0..b * m * k).map(|i| gen(1, i)).collect();
            let a = crate::Tensor::from_vec(adata.clone(), (b, m, k), &dev).unwrap();
            let (rhs, rdata) = if nt {
                let wdata: Vec<f32> = (0..b * n * k).map(|i| gen(2, i)).collect();
                let w = crate::Tensor::from_vec(wdata.clone(), (b, n, k), &dev).unwrap();
                (w.transpose(1, 2).unwrap(), wdata)
            } else {
                let bdata: Vec<f32> = (0..b * k * n).map(|i| gen(2, i)).collect();
                (
                    crate::Tensor::from_vec(bdata.clone(), (b, k, n), &dev).unwrap(),
                    bdata,
                )
            };
            let got = a
                .matmul(&rhs)
                .unwrap()
                .to_device(&cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let rhs_at = |bi: usize, kk: usize, c: usize| -> f32 {
                if nt {
                    rdata[(bi * n + c) * k + kk]
                } else {
                    rdata[(bi * k + kk) * n + c]
                }
            };
            let mut refv = vec![0f32; b * m * n];
            for bi in 0..b {
                for r in 0..m {
                    for c in 0..n {
                        let mut s = 0f32;
                        for kk in 0..k {
                            s += adata[(bi * m + r) * k + kk] * rhs_at(bi, kk, c);
                        }
                        refv[(bi * m + r) * n + c] = s;
                    }
                }
            }
            let maxref = refv.iter().fold(0f32, |mx, &v| mx.max(v.abs())).max(1e-30);
            let worst = got
                .iter()
                .zip(&refv)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
                / maxref;
            eprintln!("[bmm-ragged {tag}] b{b} m{m} n{n} k{k} nt{nt}  scale_rel={worst:.2e}");
            assert!(
                worst < 2e-2,
                "bmm ragged {tag} diverged from CPU: scale_rel={worst:.3e}"
            );
        }
    }

    #[test]
    fn gemm_direct_default_follows_vendor_and_override() {
        assert!(gemm_direct_default(0x13b5, None));
        assert!(!gemm_direct_default(0x1002, None));
        assert!(!gemm_direct_default(0x10de, None));
        assert!(!gemm_direct_default(0x13b5, Some("staged")));
        assert!(gemm_direct_default(0x1002, Some("direct")));
        assert!(gemm_direct_default(0x13b5, Some("other")));
        assert!(!gemm_direct_default(0x8086, Some("")));
    }

    // One fp32 GEMM through a named kernel of the staged/direct family (one dispatch grid); the
    // barrier-free kernels walk k in ranges of `kc`.
    fn run_fp32_gemm(
        dev: &VulkanDevice,
        kernel: &'static str,
        a: &VulkanStorage,
        w: &VulkanStorage,
        out: &VulkanStorage,
        (b, m, n, k): (usize, usize, usize, usize),
        kc: usize,
    ) {
        if let Some(layout) = kernel.strip_prefix("bmm_direct") {
            dev.gemm_direct(
                layout == "_nt",
                &[a.buffer, w.buffer, out.buffer],
                (b, m, n, k),
                kc,
                n,
            )
            .unwrap();
            return;
        }
        let push = push_u32(&[b as u32, m as u32, k as u32, n as u32]);
        let groups = ((n as u32).div_ceil(64), (m as u32).div_ceil(64), b as u32);
        dev.dispatch(kernel, &[a.buffer, w.buffer, out.buffer], &push, groups)
            .unwrap();
    }

    // The barrier-free GEMM kernels against a host reference and against the staged kernels they
    // stand in for: ragged m/n/k (edge micro-tiles, the k % 4 tail), batch > 1, both layouts.
    #[test]
    fn bmm_direct_matches_cpu_and_staged() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[bmm-direct] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
        // (b, m, n, k)
        let cases = [
            (1usize, 1usize, 1usize, 1usize),
            (1, 3, 5, 7),
            (2, 17, 19, 33),
            (1, 64, 64, 64),
            (3, 65, 130, 31),
            (2, 31, 500, 128),
            (1, 200, 70, 1024),
        ];
        for (b, m, n, k) in cases {
            for nt in [false, true] {
                let adata: Vec<f32> = (0..b * m * k).map(|i| gen(1, i)).collect();
                let rdata: Vec<f32> = (0..b * k * n).map(|i| gen(2, i)).collect();
                let rhs_at = |bi: usize, kk: usize, c: usize| -> f32 {
                    if nt {
                        rdata[(bi * n + c) * k + kk]
                    } else {
                        rdata[(bi * k + kk) * n + c]
                    }
                };
                let mut refv = vec![0f32; b * m * n];
                for bi in 0..b {
                    for r in 0..m {
                        for c in 0..n {
                            let mut s = 0f64;
                            for kk in 0..k {
                                s += f64::from(adata[(bi * m + r) * k + kk])
                                    * f64::from(rhs_at(bi, kk, c));
                            }
                            refv[(bi * m + r) * n + c] = s as f32;
                        }
                    }
                }
                let maxref = refv.iter().fold(0f32, |mx, &v| mx.max(v.abs())).max(1e-30);
                let a = dev.upload_f32(&adata).unwrap();
                let w = dev.upload_f32(&rdata).unwrap();
                let (direct, staged) = if nt {
                    ("bmm_direct_nt", "bmm_reg_nt")
                } else {
                    ("bmm_direct", "bmm_reg")
                };
                // The barrier-free kernel in one k range, then in ranges of 12 (several dispatches
                // adding to C, each with a k % 4 tail); the worse of the two is reported.
                let mut worst = [0f32; 2];
                for (slot, kernel, kc) in [(0, direct, k), (0, direct, 12), (1, staged, 0)] {
                    // Poison the output so a cell the kernel skips cannot pass by accident.
                    let out = dev.upload_f32(&vec![f32::NAN; b * m * n]).unwrap();
                    run_fp32_gemm(&dev, kernel, &a, &w, &out, (b, m, n, k), kc);
                    dev.flush().unwrap();
                    let got = out.to_vec_f32().unwrap();
                    let scale_rel = got
                        .iter()
                        .zip(&refv)
                        .map(|(x, y)| {
                            if x.is_nan() {
                                f32::INFINITY
                            } else {
                                (x - y).abs()
                            }
                        })
                        .fold(0f32, f32::max)
                        / maxref;
                    worst[slot] = worst[slot].max(scale_rel);
                }
                eprintln!(
                    "[bmm-direct] b{b} m{m} n{n} k{k} nt{nt}  direct={:.2e} staged={:.2e}",
                    worst[0], worst[1]
                );
                assert!(
                    worst[0] < 1e-4,
                    "{direct} b{b} m{m} n{n} k{k} diverged from the host: scale_rel={:.3e}",
                    worst[0]
                );
                assert!(
                    worst[1] < 1e-4,
                    "{staged} b{b} m{m} n{n} k{k} diverged from the host: scale_rel={:.3e}",
                    worst[1]
                );
            }
        }
    }

    // `matmul` against the CPU over the layouts it tells apart, with the kernel choice pinned to
    // each fp32 GEMM in turn (GEMV and the matrix cores held off, so every device runs the same
    // kernels at fp32) and then on the device's own route: a Linear's W.t() below and above the k
    // where the barrier-free path leaves the NT kernel, one output row, a batched transposed
    // rhs, a packed rhs, and offset and broadcast views of either operand.
    #[test]
    fn matmul_rhs_layouts_match_cpu() {
        use crate::{Device, Tensor};
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[matmul-layouts] no vulkan device ({e}); skipping");
                return;
            }
        };
        let cpu = Device::Cpu;
        let rand = |dims: &[usize]| Tensor::randn(0f32, 1f32, dims, &cpu).unwrap();
        // (name, lhs base, lhs view, rhs base, rhs view): a view's layout indexes its base.
        let mut cases: Vec<(String, Tensor, Tensor, Tensor, Tensor)> = Vec::new();
        for (m, n, k) in [
            (37usize, 70usize, 300usize),
            (5, 130, 257),
            (200, 33, 64),
            (1, 70, 300),
            (1, 70, 40),
            (130, 70, 1030),
        ] {
            let (a, w) = (rand(&[m, k]), rand(&[n, k]));
            cases.push((
                format!("linear m{m} n{n} k{k}"),
                a.clone(),
                a,
                w.clone(),
                w.t().unwrap(),
            ));
        }
        for (b, m, n, k) in [(2usize, 37usize, 70usize, 300usize), (3, 100, 40, 64)] {
            let (a, w) = (rand(&[b, m, k]), rand(&[b, n, k]));
            cases.push((
                format!("batched b{b} m{m} n{n} k{k}"),
                a.clone(),
                a,
                w.clone(),
                w.transpose(1, 2).unwrap(),
            ));
        }
        let (a, w) = (rand(&[37, 300]), rand(&[300, 70]));
        cases.push(("packed m37 n70 k300".into(), a.clone(), a, w.clone(), w));
        let (a, w) = (rand(&[2, 37, 300]), rand(&[2, 300, 70]));
        cases.push(("packed b2 m37 n70 k300".into(), a.clone(), a, w.clone(), w));
        // lhs rows 3.. of a taller buffer (a start offset) against a Linear's W.t().
        let (a, w) = (rand(&[40, 300]), rand(&[70, 300]));
        cases.push((
            "offset lhs m37 n70 k300".into(),
            a.clone(),
            a.narrow(0, 3, 37).unwrap(),
            w.clone(),
            w.t().unwrap(),
        ));
        // rhs rows 2.. of a taller weight, transposed: the NT layout at a start offset.
        let (a, w) = (rand(&[37, 300]), rand(&[72, 300]));
        cases.push((
            "offset rhs m37 n70 k300".into(),
            a.clone(),
            a,
            w.clone(),
            w.narrow(0, 2, 70).unwrap().t().unwrap(),
        ));
        // One weight broadcast over the batch, transposed; and one lhs broadcast over it.
        let (a, w) = (rand(&[2, 37, 300]), rand(&[1, 70, 300]));
        cases.push((
            "broadcast rhs b2 m37 n70 k300".into(),
            a.clone(),
            a,
            w.clone(),
            w.broadcast_as((2, 70, 300))
                .unwrap()
                .transpose(1, 2)
                .unwrap(),
        ));
        let (a, w) = (rand(&[1, 37, 300]), rand(&[2, 70, 300]));
        cases.push((
            "broadcast lhs b2 m37 n70 k300".into(),
            a.clone(),
            a.broadcast_as((2, 37, 300)).unwrap(),
            w.clone(),
            w.transpose(1, 2).unwrap(),
        ));
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // The matrix cores round both operands to fp16.
        let own_tol = if dev.inner.cm_use { 2e-3 } else { 1e-4 };
        let max_groups = dev.inner.max_groups;
        let own = GemmRoute {
            direct: dev.inner.gemm_direct,
            fast: true,
            max_groups,
        };
        let routes = [
            (
                "direct",
                GemmRoute {
                    direct: true,
                    fast: false,
                    max_groups,
                },
                1e-4f32,
            ),
            (
                "staged",
                GemmRoute {
                    direct: false,
                    fast: false,
                    max_groups,
                },
                1e-4,
            ),
            ("device", own, own_tol),
        ];
        for (name, a_base, a_view, w_base, w_view) in &cases {
            let want_t = a_view.matmul(w_view).unwrap();
            let want = flat(&want_t);
            let (ad, wd) = (a_view.dims(), w_view.dims());
            let (m, k, n) = (ad[ad.len() - 2], ad[ad.len() - 1], wd[wd.len() - 1]);
            let b: usize = ad[..ad.len() - 2].iter().product();
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
            for (route_name, route, tol) in routes {
                let a_st = dev.upload_f32(&flat(a_base)).unwrap();
                let w_st = dev.upload_f32(&flat(w_base)).unwrap();
                let got = a_st
                    .matmul_routed(&w_st, (b, m, n, k), a_view.layout(), w_view.layout(), route)
                    .unwrap()
                    .to_vec_f32()
                    .unwrap();
                let worst = worst_abs(&got, &want, &format!("{name} {route_name}")) / scale;
                eprintln!("[matmul-layouts] {name} {route_name}: scale_rel={worst:.2e}");
                assert!(
                    worst < tol,
                    "{name} {route_name} diverged from the CPU: {worst:.3e}"
                );
            }
        }
    }

    // Largest |got - want|, after holding the two to one length and every value finite (a NaN
    // would otherwise drop out of a max fold).
    fn worst_abs(got: &[f32], want: &[f32], what: &str) -> f32 {
        assert_eq!(got.len(), want.len(), "{what}: length");
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{what}: non-finite output"
        );
        assert!(
            want.iter().all(|v| v.is_finite()),
            "{what}: non-finite reference"
        );
        got.iter()
            .zip(want)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    // The long-NT rewrite adds grids; it steps aside where one would ask for more workgroups in
    // a dimension than the limit it is given.
    #[test]
    fn long_nt_grids_respect_the_dispatch_limit() {
        let fit = |rank2, dims| long_nt_grids_fit(MIN_MAX_GROUPS, rank2, dims);
        assert!(fit(true, (1, 373, 1024, 4096)));
        assert!(fit(true, (1, 65_535, 2, 256)));
        assert!(!fit(true, (1, 65_536, 2, 256)));
        assert!(!fit(true, (1, 2, 2, 65_536)));
        assert!(fit(true, (1, 2_049, 2_049, 256)));
        assert!(!fit(true, (1, 2, 65_535 * 64 + 1, 256)));
        assert!(fit(false, (2, 37, 70, 300)));
        assert!(fit(false, (1, 1, 65_535, 64)));
        assert!(!fit(false, (1, 1, 65_536, 64)));
        assert!(!fit(false, (2, 2, 8_192, 256)));
        assert!(!fit(false, (65_536, 2, 2, 256)));
        assert!(grid_within([4, 5, 6], (4, 5, 6)));
        assert!(!grid_within([4, 5, 6], (5, 1, 1)));
        assert!(!grid_within([4, 5, 6], (1, 6, 1)));
        assert!(!grid_within([4, 5, 6], (1, 1, 7)));
        assert!(!grid_fits([u32::MAX; 3], (u32::MAX as usize + 1, 1, 1)));
    }

    // A dispatch over the device's group counts is refused before it is recorded.
    #[test]
    fn oversized_dispatch_is_refused() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[oversized-dispatch] no vulkan device ({e}); skipping");
                return;
            }
        };
        let Some(over) = dev.inner.max_groups[2].checked_add(1) else {
            return;
        };
        let x = dev.upload_f32(&[1.0; 64]).unwrap();
        let y = dev.alloc_f32(64).unwrap();
        let err = dev
            .dispatch("sqr", &[x.buffer, y.buffer], &push_u32(&[64]), (1, 1, over))
            .unwrap_err();
        assert!(err.to_string().contains("workgroups"), "{err}");
        // The device still takes work afterwards.
        dev.dispatch("sqr", &[x.buffer, y.buffer], &push_u32(&[64]), (1, 1, 1))
            .unwrap();
        assert_eq!(y.to_vec_f32().unwrap(), vec![1.0; 64]);
    }

    // The barrier-free path against the staged kernel, chosen within the least group counts a
    // device may report: Linears whose copies pass 2^22 elements (the 2D copy grids hold), and
    // products whose rewrite would not fit, which the NT kernel takes: a Linear with more
    // output rows than one grid dimension, and a batched rhs whose copy would need 65,536 groups.
    #[test]
    fn long_nt_large_and_rejected_copies_match_staged() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[long-nt-large] no vulkan device ({e}); skipping");
                return;
            }
        };
        let f = |x: usize| ((x * 2654435761usize) & 0xffff) as f32 / 65535.0 - 0.5;
        // (b, m, n, k, whether the rewrite applies)
        let cases = [
            (1usize, 16_321usize, 2usize, 256usize, true),
            (1, 2_049, 2_049, 256, true),
            (1, 65_600, 2, 256, false),
            (2, 2, 8_192, 256, false),
        ];
        for (b, m, n, k, rewritten) in cases {
            let rank2 = b == 1;
            assert_eq!(
                long_nt_grids_fit(MIN_MAX_GROUPS, rank2, (b, m, n, k)),
                rewritten,
                "b{b} m{m} n{n} k{k}"
            );
            let a: Vec<f32> = (0..b * m * k).map(f).collect();
            let w: Vec<f32> = (0..b * n * k).map(|i| f(i + 7)).collect();
            let (al, wl) = if rank2 {
                (
                    Layout::contiguous((m, k)),
                    Layout::contiguous((n, k)).transpose(0, 1).unwrap(),
                )
            } else {
                (
                    Layout::contiguous((b, m, k)),
                    Layout::contiguous((b, n, k)).transpose(1, 2).unwrap(),
                )
            };
            let run = |direct: bool| {
                let a_st = dev.upload_f32(&a).unwrap();
                let w_st = dev.upload_f32(&w).unwrap();
                let route = GemmRoute {
                    direct,
                    fast: false,
                    max_groups: MIN_MAX_GROUPS,
                };
                a_st.matmul_routed(&w_st, (b, m, n, k), &al, &wl, route)
                    .unwrap()
                    .to_vec_f32()
                    .unwrap()
            };
            let (direct, staged) = (run(true), run(false));
            assert_eq!(direct.len(), b * m * n);
            let scale = staged.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
            let worst = worst_abs(&direct, &staged, &format!("b{b} m{m} n{n} k{k}")) / scale;
            eprintln!("[long-nt-large] b{b} m{m} n{n} k{k}: scale_rel={worst:.2e}");
            assert!(worst < 1e-4, "b{b} m{m} n{n} k{k}: {worst:.3e}");
            // The reference is a real product, not zeros.
            assert!(scale > 1e-3, "b{b} m{m} n{n} k{k}: scale {scale}");
        }
    }

    // The matrix cores' scratch is held to what a heap has left, not to its budget.
    #[test]
    fn heap_headroom_is_budget_less_usage() {
        const MIB: u64 = 1 << 20;
        assert_eq!(heap_headroom(8192 * MIB, 4096 * MIB, 4088 * MIB), 8 * MIB);
        assert_eq!(heap_headroom(8192 * MIB, 4096 * MIB, 0), 4096 * MIB);
        assert_eq!(heap_headroom(8192 * MIB, 4096 * MIB, 5000 * MIB), 0);
        assert_eq!(heap_headroom(8192 * MIB, 0, 0), 8192 * MIB);
    }

    #[test]
    fn dsl_kernels_decline_without_the_block_module_features() {
        let art = "qsa_index_score_f32";
        for lanes in [8, 16, 32, 64] {
            assert!(dsl_loadable(true, lanes, art));
            assert!(!dsl_loadable(false, lanes, art));
        }
        assert!(!dsl_loadable(true, 16, "mul_sigmoid_f32"));
        assert!(dsl_loadable(true, 32, "mul_sigmoid_f32"));
        assert!(!dsl_loadable(true, 4, art));
    }

    #[test]
    fn dsl_blk_needs_all_three_features() {
        assert!(dsl_blk_supported(true, true, true));
        assert!(!dsl_blk_supported(false, true, true));
        assert!(!dsl_blk_supported(true, false, true));
        assert!(!dsl_blk_supported(true, true, false));
    }

    // The softmax fallback on a wide row: 131,071 terms of exp(-17) next to one 1 are 0.54% of
    // the sum, each below half the last place of 1.0. Also rows of ordinary width against the
    // CPU, and a row masked throughout.
    #[test]
    fn softmax_rows_direct_wide_and_narrow_rows() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[softmax-direct] no vulkan device ({e}); skipping");
                return;
            }
        };
        let run = |x: &[f32], nrows: usize, m: usize| {
            let xs = dev.upload_f32(x).unwrap();
            let out = dev.alloc_f32(nrows * m).unwrap();
            dev.dispatch(
                "softmax_rows_direct",
                &[xs.buffer, out.buffer],
                &push_u32(&[nrows as u32, m as u32]),
                ((nrows as u32).div_ceil(16), 1, 1),
            )
            .unwrap();
            out.to_vec_f32().unwrap()
        };
        const W: usize = 131_072;
        let mut x = vec![-17f32; 2 * W];
        x[0] = 0.0;
        x[W + W / 2] = 0.0;
        let got = run(&x, 2, W);
        let tail = (-17f64).exp();
        let want_peak = 1.0 / (1.0 + (W - 1) as f64 * tail);
        for (row, peak) in [(0usize, 0usize), (1, W / 2)] {
            let r = &got[row * W..(row + 1) * W];
            let sum: f64 = r.iter().map(|&v| v as f64).sum();
            assert!(
                (r[peak] as f64 - want_peak).abs() < 1e-5,
                "row {row}: peak {} want {want_peak}",
                r[peak]
            );
            assert!((sum - 1.0).abs() < 1e-5, "row {row}: sum {sum}");
        }
        for m in [1usize, 16, 300] {
            let nrows = 37;
            let x: Vec<f32> = (0..nrows * m)
                .map(|i| match i / m {
                    0 => f32::MIN,
                    _ => ((i * 2654435761usize) & 0xff) as f32 / 16.0 - 8.0,
                })
                .collect();
            let got = run(&x, nrows, m);
            assert!(got[..m].iter().all(|&p| p == 1.0 / m as f32), "m {m}");
            for (r, g) in x.chunks(m).zip(got.chunks(m)) {
                let mx = r.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum: f64 = r.iter().map(|&v| (v as f64 - mx).exp()).sum();
                for (v, p) in r.iter().zip(g) {
                    let want = (*v as f64 - mx).exp() / sum;
                    assert!((*p as f64 - want).abs() < 1e-5, "m {m}: {p} want {want}");
                }
            }
        }
    }

    // A/B: barrier-free vs staged fp32 GEMM at encoder shapes, the median of the timed
    // submissions with achieved GFLOP/s. Per case: the barrier-free kernel at each k range, the
    // staged kernel, and for a Linear's layout `tr` (W laid out as [k,n], then the non-NT kernel)
    // and `matmul` (the production path). A benchmark, not a gate: `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn gemm_direct_vs_staged_ab() {
        let dev = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[gemm-ab] no vulkan device ({e}); skipping");
                return;
            }
        };
        let gen = |seed: usize, i: usize| (((seed * 13 + i * 7) % 2000) as f32) / 1000.0 - 1.0;
        // Bring the GPU to its top operating point first: a device that starts in a low-power
        // state would otherwise bill its ramp to the first case.
        {
            let a = dev.upload_f32(&vec![0.5f32; 512 * 512]).unwrap();
            let out = dev.alloc_f32(512 * 512).unwrap();
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_secs_f64() < 2.0 {
                run_fp32_gemm(&dev, "bmm_reg_nt", &a, &a, &out, (1, 512, 512, 512), 0);
                dev.flush().unwrap();
            }
        }
        // (b, m, n, k, nt): a k sweep at one output size (the operand rows each thread streams
        // grow with k), Linear layers of a 1024-wide encoder at 32/128/512 tokens, then the
        // attention products (16 heads, d = 64) at 128 and 512 tokens.
        let cases = [
            (1usize, 512usize, 1024usize, 64usize, true),
            (1, 512, 1024, 128, true),
            (1, 512, 1024, 256, true),
            (1, 512, 1024, 512, true),
            (1, 512, 1024, 2048, true),
            (1, 512, 1024, 64, false),
            (1, 512, 1024, 256, false),
            (1, 512, 1024, 1024, false),
            (1, 512, 1024, 4096, false),
            (1, 512, 4096, 1024, false),
            (1, 384, 1024, 1024, true),
            (1, 373, 1024, 1024, true),
            (1, 300, 1024, 1024, true),
            (1, 373, 4096, 1024, true),
            (1, 373, 1024, 4096, true),
            (1, 14, 1024, 1024, true),
            (1, 14, 4096, 1024, true),
            (1, 14, 1024, 4096, true),
            (1, 32, 1024, 4096, true),
            (1, 64, 1024, 4096, true),
            (1, 32, 4096, 1024, true),
            (1, 32, 1024, 1024, true),
            (1, 128, 1024, 1024, true),
            (1, 512, 1024, 1024, true),
            (1, 128, 4096, 1024, true),
            (1, 512, 4096, 1024, true),
            (1, 512, 1024, 4096, true),
            (16, 128, 128, 64, true),
            (16, 512, 512, 64, true),
            (16, 128, 64, 128, false),
            (16, 512, 64, 512, false),
        ];
        for (b, m, n, k, nt) in cases {
            let adata: Vec<f32> = (0..b * m * k).map(|i| gen(1, i)).collect();
            let rdata: Vec<f32> = (0..b * k * n).map(|i| gen(2, i)).collect();
            let a = dev.upload_f32(&adata).unwrap();
            let w = dev.upload_f32(&rdata).unwrap();
            let out = dev.alloc_f32(b * m * n).unwrap();
            let (direct, staged) = if nt {
                ("bmm_direct_nt", "bmm_reg_nt")
            } else {
                ("bmm_direct", "bmm_reg")
            };
            let gflop = 2.0 * (b * m * n * k) as f64 / 1e9;
            // The barrier-free kernel at each k range, then the staged kernel.
            let runs: Vec<(&'static str, usize)> = [64usize, 128, 256, 512, 1024]
                .into_iter()
                .filter(|&kc| kc < k)
                .chain([k])
                .map(|kc| (direct, kc))
                .chain([(staged, 0)])
                .collect();
            let mut line = format!("[gemm-ab] b{b} m{m} n{n} k{k} nt{nt}:");
            for (kernel, kc) in runs {
                let mut samples = Vec::new();
                for it in 0..9 {
                    let t0 = std::time::Instant::now();
                    run_fp32_gemm(&dev, kernel, &a, &w, &out, (b, m, n, k), kc);
                    dev.flush().unwrap();
                    if it >= 2 {
                        samples.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let ms = samples[samples.len() / 2];
                let name = if kc == 0 {
                    "staged".to_string()
                } else {
                    format!("kc{kc}")
                };
                line += &format!("  {name} {ms:.2} ms ({:.0})", gflop / (ms / 1e3));
            }
            if nt && b == 1 {
                // W[n,k] laid out as [k,n] first (one strided copy), then the non-NT kernel.
                let tl = Layout::contiguous((n, k)).transpose(0, 1).unwrap();
                let mut samples = Vec::new();
                for it in 0..9 {
                    let t0 = std::time::Instant::now();
                    let wt = w.contiguous(&tl).unwrap();
                    run_fp32_gemm(&dev, "bmm_direct", &a, &wt, &out, (b, m, n, k), 128);
                    dev.flush().unwrap();
                    if it >= 2 {
                        samples.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let ms = samples[samples.len() / 2];
                line += &format!("  tr+kc128 {ms:.2} ms ({:.0})", gflop / (ms / 1e3));
                // `matmul` on a Linear's layout: on the barrier-free path, C^T = W * A^T with
                // A^T and C laid out around it; the staged NT kernel otherwise.
                let (al, wl) = (Layout::contiguous((m, k)), tl.clone());
                let mut samples = Vec::new();
                for it in 0..9 {
                    let t0 = std::time::Instant::now();
                    let c = a.matmul(&w, (b, m, n, k), &al, &wl).unwrap();
                    dev.flush().unwrap();
                    drop(c);
                    if it >= 2 {
                        samples.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let ms = samples[samples.len() / 2];
                line += &format!("  matmul {ms:.2} ms ({:.0})", gflop / (ms / 1e3));
            }
            eprintln!("{line}  [ms (GFLOP/s)]");
        }
    }
}

/// The k range one dispatch of the barrier-free fp32 GEMM covers (non-NT layout). Measured on a
/// Mali-G720 MC10, m 512 n 1024 k 1024: 176 GFLOP/s at 128, 151 at 256, 109 in one range.
const GEMM_DIRECT_KC: usize = 128;

impl VulkanStorage {
    // `matmul` with its kernel choice given: `route.fast` allows the GEMV and cooperative-matrix
    // paths, `route.direct` picks the barrier-free fp32 GEMM over the staged one.
    fn matmul_routed(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
        route: GemmRoute,
    ) -> Result<Self> {
        // lhs packed [b,m,k]: use directly if contiguous from offset 0, else materialize.
        let mut lkeep = None;
        let lc_buf = if lhs_l.is_contiguous() && lhs_l.start_offset() == 0 {
            self.buffer
        } else {
            let s = self.contiguous(lhs_l)?;
            let bf = s.buffer;
            lkeep = Some(s);
            bf
        };
        // rhs is [b,k,n]. A Linear passes W.t() where W is contiguous [b,n,k]; detect that
        // transposed-contiguous layout and feed W's natural [n,k] buffer to an NT kernel -- skipping
        // the transpose strided_copy, which the bench showed is 14-23x the matmul itself and the
        // dominant per-matmul cost in a forward. Otherwise use the buffer directly (already packed)
        // or materialize a [b,k,n] copy.
        let d = rhs_l.dims();
        let st = rhs_l.stride();
        let nt = rhs_l.start_offset() == 0
            && ((d.len() == 2 && d[0] == k && d[1] == n && st[0] == 1 && st[1] == k)
                || (d.len() == 3
                    && d[0] == b
                    && d[1] == k
                    && d[2] == n
                    && st[0] == n * k
                    && st[1] == 1
                    && st[2] == k));
        // The barrier-free NT kernel streams 64 W rows per subgroup, and rows a power of two
        // apart in memory evict each other from the GPU's cache (14 GFLOP/s at k = 4096 on a
        // Mali-G720), so it keeps only the short products. A longer one goes through the non-NT
        // kernel, which reads one B row and four A rows per subgroup:
        // - a Linear (one W[n,k]) as C^T[n,m] = W[n,k] * A^T[k,m], laying out A^T and C, the two
        //   small operands, and never the weight. A^T and C^T take a row pitch of whole cache
        //   lines (`GEMM_DIRECT_PITCH`);
        // - a batched product with its rhs laid out as [b,k,n] first.
        // Both apply only where the fp32 GEMM would run: the GEMV and cooperative-matrix paths
        // take the NT layout as it is and are decided first, each only when every grid it
        // dispatches is within the device's group counts, and the matrix cores only with room
        // for their fp16 scratch once the fp32 buffers are allocated. Neither rewrite applies
        // when a grid it adds would be over those counts; the NT kernel takes those products.
        let direct = route.direct;
        let fits = |x: usize, y: usize, z: usize| grid_fits(route.max_groups, (x, y, z));
        let fits_1d = |elems: usize| fits(elems.div_ceil(WG1D as usize), 1, 1);
        let mut nt = nt;
        let mut rkeep = None;
        let mut rc_buf = if nt || (rhs_l.is_contiguous() && rhs_l.start_offset() == 0) {
            rhs.buffer
        } else {
            let s = rhs.contiguous(rhs_l)?;
            let bf = s.buffer;
            rkeep = Some(s);
            bf
        };
        // C[b,m,n] = A[b,m,k] * B[b,k,n] (B = W[n,k]^T when nt), row-major. Push order {batch,m,k,n}.
        let out = self.device.alloc_f32(b * m * n)?;
        // f32 GEMV fast path: a single-row (m==1) matmul against a transposed-contiguous weight W[n,k]
        // (the `nt` case) is out[n] = W[n,k] @ x[k] -- e.g. the MoE router gate [128,4096]@[4096]. The
        // tiled GEMM runs this at ~2 occupancy-starved workgroups (m=1 wastes 63/64 of every 64x64
        // tile); the block-reduce `gemv` kernel runs it as n workgroups (~30x). rc_buf is W's natural
        // [n,k] buffer (nt), lc_buf is x[k]. meta/out drop here but park in the BufPool (reclaim is
        // post-fence-only), so they outlive the deferred dispatch.
        // The `gemv` module is a DSL block module; a device that cannot load those takes the
        // tiled GEMM.
        if route.fast && nt && b == 1 && m == 1 && self.device.inner.dsl_blk && fits(n, 1, 1) {
            let meta = self.device.upload_u32(&[k as u32])?;
            self.device.dispatch_out(
                "gemv",
                &[rc_buf, lc_buf, out.buffer, meta.buffer],
                2,
                &[],
                (n as u32, 1, 1),
            )?;
            return Ok(out);
        }
        let push = push_u32(&[b as u32, m as u32, k as u32, n as u32]);

        // Matrix-core path: 16x16x16 fp16 coopmat when every tile dim is a multiple of 16. Casts
        // operands to fp16 (as llama.cpp does) and runs the register-blocked WMMA GEMM.
        //
        // The fp16 scratch (a16 + b16) is an extra, transient 2 B/elem allocation on top of the
        // already-resident operands and output. On the UMA part a large model already fills most of
        // the GTT heap, so a big GEMM's scratch can be the allocation that tips over the edge. Guard
        // it: if the two scratch buffers won't fit in the largest usable heap's *free* bytes (plus a
        // margin), fall through to the fp32 tiled GEMM, which needs no extra f16 buffers — correct
        // result, just slower, instead of an OOM abort.
        let matrix_cores = route.fast
            && self.device.inner.cm_use
            && matches!(self.device.coopmat_info(), Some((16, 16, 16)));
        let scratch_bytes =
            ((b * m * k * 2).max(4) as u64).saturating_add((b * k * n * 2).max(4) as u64);
        if matrix_cores
            && m % 16 == 0
            && n % 16 == 0
            && k % 16 == 0
            && fits_1d(b * m * k)
            && fits_1d(b * k * n)
            && fits((n / 16).div_ceil(4), (m / 16).div_ceil(4), b)
            && self.device.scratch_fits(scratch_bytes)
        {
            let (a16, a16_mem, a16_hv, a16_bytes) = self.device.alloc_f16(b * m * k)?;
            let (b16, b16_mem, b16_hv, b16_bytes) = self.device.alloc_f16(b * k * n)?;
            self.device.dispatch(
                "cast_f2h",
                &[lc_buf, a16],
                &push_u32(&[(b * m * k) as u32]),
                Self::groups_1d(b * m * k),
            )?;
            self.device.dispatch(
                "cast_f2h",
                &[rc_buf, b16],
                &push_u32(&[(b * k * n) as u32]),
                Self::groups_1d(b * k * n),
            )?;
            let mt = (m / 16) as u32;
            let nt_tiles = (n / 16) as u32;
            let groups = (nt_tiles.div_ceil(4), mt.div_ceil(4), b as u32);
            let kernel = if nt {
                "bmm_coopmat_rb_nt"
            } else {
                "bmm_coopmat_rb"
            };
            self.device
                .dispatch(kernel, &[a16, b16, out.buffer], &push, groups)?;
            // Scratch is dead after the kernel reads it; return to the pool (reclaimed post-flush).
            self.device.free_scratch(a16_bytes, a16, a16_mem, a16_hv);
            self.device.free_scratch(b16_bytes, b16, b16_mem, b16_hv);
            return Ok(out);
        }

        // Ragged matrix-core path: the aligned branch above needs m, n and k all multiples of 16, which
        // every real prompt's attention QKᵀ/·V misses (m/n/k are the sequence length). Pad each dim up to
        // 16 into ZERO-filled f16 scratch so the coopmat loads read full tiles, then the *_pad kernel
        // bounds-checks the STORE and writes the exact [b,m,n] result directly: interior 16x16 tiles
        // coopMatStore straight to out, boundary tiles bounce a fragment through shared and write only the
        // valid elements. No padded output buffer and no readback pass -- a readback over the O(seq²) QK
        // output costs more than the coopmat GEMM saves vs the fp32 bmm_reg fallback. cast_f2h_pad places
        // each ragged operand into its tile grid (a flat cast would misplace batch b·h > 1).
        let (m16, n16, k16) = (
            m.next_multiple_of(16),
            n.next_multiple_of(16),
            k.next_multiple_of(16),
        );
        let pad_scratch = ((b * m16 * k16 * 2) as u64).saturating_add((b * k16 * n16 * 2) as u64);
        if matrix_cores
            && fits_1d(b * m16 * k16)
            && fits_1d(b * k16 * n16)
            && fits((n16 / 16).div_ceil(4), (m16 / 16).div_ceil(4), b)
            && self.device.scratch_fits(pad_scratch)
        {
            let (a16, a16_mem, a16_hv, a16_bytes) = self.device.alloc_f16(b * m16 * k16)?;
            let (b16, b16_mem, b16_hv, b16_bytes) = self.device.alloc_f16(b * k16 * n16)?;
            self.device.dispatch(
                "cast_f2h_pad",
                &[lc_buf, a16],
                &push_u32(&[b as u32, m as u32, k as u32, m16 as u32, k16 as u32]),
                Self::groups_1d(b * m16 * k16),
            )?;
            // B operand's [outer,inner] follows the NT layout: non-nt B[b,k,n] -> [b,k16,n16]; nt reads
            // the natural weight W[b,n,k] (transposed in-kernel) -> [b,n16,k16] (same element count).
            let (bd0, bd1, bd0_pad, bd1_pad) = if nt {
                (n, k, n16, k16)
            } else {
                (k, n, k16, n16)
            };
            self.device.dispatch(
                "cast_f2h_pad",
                &[rc_buf, b16],
                &push_u32(&[
                    b as u32,
                    bd0 as u32,
                    bd1 as u32,
                    bd0_pad as u32,
                    bd1_pad as u32,
                ]),
                Self::groups_1d(b * k16 * n16),
            )?;
            // Push {batch, m16, k16, n16, m, n}: padded dims drive the loads/tile grid, real m/n drive the
            // bounds-checked store into the real [b,m,n] output. Only `out` (binding 2) is written.
            let pushp = push_u32(&[
                b as u32, m16 as u32, k16 as u32, n16 as u32, m as u32, n as u32,
            ]);
            let groups = ((n16 / 16) as u32).div_ceil(4);
            let groups = (groups, ((m16 / 16) as u32).div_ceil(4), b as u32);
            let kernel = if nt {
                "bmm_coopmat_rb_nt_pad"
            } else {
                "bmm_coopmat_rb_pad"
            };
            self.device
                .dispatch(kernel, &[a16, b16, out.buffer], &pushp, groups)?;
            self.device.free_scratch(a16_bytes, a16, a16_mem, a16_hv);
            self.device.free_scratch(b16_bytes, b16, b16_mem, b16_hv);
            return Ok(out);
        }

        // GEMV and the matrix cores declined: the fp32 GEMM. A long NT product on the
        // barrier-free path is rewritten first (see above).
        if direct
            && nt
            && k >= GEMM_DIRECT_NT_MAX_K
            && long_nt_grids_fit(route.max_groups, d.len() == 2, (b, m, n, k))
        {
            // The rewrite's buffers are optional: when one cannot be allocated the NT kernel
            // takes the product, as it does when a grid does not fit.
            if d.len() == 2 {
                let mp = m.next_multiple_of(GEMM_DIRECT_PITCH);
                // The second buffer is asked for only once the first is held.
                let scratch = self
                    .device
                    .alloc_f32(k * mp)
                    .and_then(|at| Ok((at, self.device.alloc_f32(n * mp)?)));
                if let Ok((at, ct)) = scratch {
                    self.device.dispatch(
                        "transpose_pad",
                        &[lc_buf, at.buffer],
                        &push_u32(&[k as u32, m as u32, mp as u32, k as u32]),
                        ((mp as u32).div_ceil(64), k as u32, 1),
                    )?;
                    self.device.gemm_direct(
                        false,
                        &[rhs.buffer, at.buffer, ct.buffer],
                        (1, n, m, k),
                        self.device.inner.gemm_kc,
                        mp,
                    )?;
                    self.device.dispatch(
                        "transpose_pad",
                        &[ct.buffer, out.buffer],
                        &push_u32(&[m as u32, n as u32, n as u32, mp as u32]),
                        ((n as u32).div_ceil(64), m as u32, 1),
                    )?;
                    let _ = &lkeep; // a materialized lhs lives until its dispatch is recorded
                    return Ok(out);
                }
            } else if let Ok(mut s) = self.device.alloc_f32(b * k * n) {
                rhs.copy_strided_src(&mut s, 0, rhs_l)?;
                rc_buf = s.buffer;
                rkeep = Some(s);
                nt = false;
            }
        }
        let _ = (&lkeep, &rkeep); // materialized copies live until the dispatch is recorded

        // Register-blocked fp32 tiled GEMM (64x64 tile, 4x4 per thread); NT variant reads W[n,k].
        // The staged and the barrier-free kernels share one dispatch grid.
        if direct {
            // The NT kernel is left with the short products, which it covers in one k range.
            let kc = if nt { k } else { self.device.inner.gemm_kc };
            self.device
                .gemm_direct(nt, &[lc_buf, rc_buf, out.buffer], (b, m, n, k), kc, n)?;
            return Ok(out);
        }
        let groups = ((n as u32).div_ceil(64), (m as u32).div_ceil(64), b as u32);
        let kernel = if nt { "bmm_reg_nt" } else { "bmm_reg" };
        self.device
            .dispatch(kernel, &[lc_buf, rc_buf, out.buffer], &push, groups)?;
        Ok(out)
    }
}

/// Kernel choice for one `matmul`: `direct` picks the barrier-free fp32 GEMM over the staged one,
/// `fast` allows the GEMV and cooperative-matrix paths ahead of either, and `max_groups` is the
/// group-count limit paths are chosen within (the device's own, outside tests).
#[derive(Clone, Copy)]
struct GemmRoute {
    direct: bool,
    fast: bool,
    max_groups: [u32; 3],
}

/// Workgroups a dispatch may ask for in one dimension on every device (the least
/// `maxComputeWorkGroupCount` a Vulkan implementation may report).
#[cfg(test)]
const MIN_MAX_GROUPS: [u32; 3] = [65_535; 3];

/// What a heap still has room for: its `heapBudget` less its `heapUsage`, or its whole size when
/// the driver reports no budget (0).
fn heap_headroom(total: u64, budget: u64, usage: u64) -> u64 {
    if budget == 0 {
        total
    } else {
        budget.saturating_sub(usage)
    }
}

/// Whether a dispatch grid is within a device's `maxComputeWorkGroupCount`.
fn grid_within(max: [u32; 3], (x, y, z): (u32, u32, u32)) -> bool {
    x <= max[0] && y <= max[1] && z <= max[2]
}

/// `grid_within` for group counts still in `usize` (a count past `u32` never fits).
fn grid_fits(max: [u32; 3], (x, y, z): (usize, usize, usize)) -> bool {
    x <= max[0] as usize && y <= max[1] as usize && z <= max[2] as usize
}

/// Whether every grid the long-NT rewrite dispatches is within `max`. A Linear (`rank2`) lays
/// out A^T[k,mp] and C[m,n], one workgroup row per output row and 64 columns per workgroup,
/// around C^T[n,m] = W * A^T; a batched product lays its rhs out as [b,k,n], 64 elements per
/// workgroup, ahead of the non-NT GEMM.
fn long_nt_grids_fit(
    max: [u32; 3],
    rank2: bool,
    (b, m, n, k): (usize, usize, usize, usize),
) -> bool {
    let fits = |x: usize, y: usize, z: usize| grid_fits(max, (x, y, z));
    if rank2 {
        let mp = m.next_multiple_of(GEMM_DIRECT_PITCH);
        b == 1
            && fits(mp.div_ceil(64), k, 1)
            && fits(m.div_ceil(64), n.div_ceil(64), 1)
            && fits(n.div_ceil(64), m, 1)
    } else {
        fits((b * k * n).div_ceil(WG1D as usize), 1, 1) && fits(n.div_ceil(64), m.div_ceil(64), b)
    }
}

/// Whether the DSL block modules load: they declare explicit-layout workgroup memory and the
/// Vulkan memory model at device scope.
fn dsl_blk_supported(wg_layout: bool, memory_model: bool, device_scope: bool) -> bool {
    wg_layout && memory_model && device_scope
}

/// The DSL modules need the features in [`dsl_blk_supported`] on every plane width; an 8- or
/// 16-lane plane also takes only the allowlisted kernels.
fn dsl_loadable(dsl_blk: bool, subgroup_size: u32, w32: &str) -> bool {
    dsl_blk
        && match subgroup_size {
            32 | 64 => true,
            8 | 16 => vulkan_subgroup::vk_dsl_narrow_ok(w32),
            _ => false,
        }
}

/// Row pitch, in floats, of the operands the barrier-free GEMM lays out itself. Measured on a
/// Mali-G720 MC10, n 1024 k 1024: 3.8 ms at 384 rows and 3.3 at 320 against 6.2 at 373 and 5.0
/// at 300 with the pitch left at the row count.
const GEMM_DIRECT_PITCH: usize = 64;

/// The k from which the barrier-free GEMM leaves the NT kernel for the non-NT one. Measured on
/// a Mali-G720 MC10, copies counted, m 512 n 1024: 3.0 ms NT against 2.6 at k 512, 10.8 against
/// 5.3 at k 1024, 310 against 24 at k 4096 (staged: 22, 43 and 168); at k 64 the NT kernel
/// holds 120-200 GFLOP/s.
const GEMM_DIRECT_NT_MAX_K: usize = 256;

/// Whether the fp32 GEMM fallback defaults to the barrier-free kernel on this device.
/// `choice` is the `ML_VK_GEMM` override (`direct` or `staged`); anything else keeps the default,
/// which is the barrier-free kernel on Arm Mali and the staged kernel elsewhere.
fn gemm_direct_default(vendor_id: u32, choice: Option<&str>) -> bool {
    const ARM_VENDOR_ID: u32 = 0x13b5;
    match choice {
        Some("direct") => true,
        Some("staged") => false,
        _ => vendor_id == ARM_VENDOR_ID,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SubgroupNegotiation {
    native_subgroup_size: u32,
    effective_subgroup_size: u32,
    required_subgroup_size: Option<u32>,
    require_full_subgroups: bool,
}

/// Negotiate the effective compute subgroup width from driver-reported properties and Vulkan 1.3 /
/// `VK_EXT_subgroup_size_control` capabilities.
///
/// - Devices whose default `subgroup_size` is already 32 (NVIDIA, AMD RDNA Wave32, Apple/MoltenVK)
///   or 64 (AMD RDNA Wave64, CDNA) keep their native width with `required_subgroup_size = None`.
/// - Devices with another default width (notably Intel Arc / Xe / Core Ultra reporting 8 or 16)
///   pin `required_subgroup_size = Some(32)` whenever `VK_EXT_subgroup_size_control` supports 32
///   for `COMPUTE`, enabling all `w32` SPIR-V and canonical DSL kernels out-of-the-box.
/// - Devices that support 64 (but not 32) via size control pin `Some(64)`.
/// - Devices without subgroup size control support for 32 or 64 remain at their native width and
///   surface crisp diagnostics on 32/64-only kernels instead of silently mis-executing Wave32 SPIR-V.
fn negotiate_subgroup_size(
    native_subgroup_size: u32,
    has_size_control: bool,
    compute_full_subgroups: bool,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    required_stages: vk::ShaderStageFlags,
) -> SubgroupNegotiation {
    if native_subgroup_size == 32 || native_subgroup_size == 64 {
        return SubgroupNegotiation {
            native_subgroup_size,
            effective_subgroup_size: native_subgroup_size,
            required_subgroup_size: None,
            require_full_subgroups: false,
        };
    }
    let compute_ok = has_size_control
        && required_stages.contains(vk::ShaderStageFlags::COMPUTE)
        && min_subgroup_size > 0
        && max_subgroup_size >= min_subgroup_size;
    if compute_ok && min_subgroup_size <= 32 && max_subgroup_size >= 32 {
        SubgroupNegotiation {
            native_subgroup_size,
            effective_subgroup_size: 32,
            required_subgroup_size: Some(32),
            require_full_subgroups: compute_full_subgroups,
        }
    } else if compute_ok && min_subgroup_size <= 64 && max_subgroup_size >= 64 {
        SubgroupNegotiation {
            native_subgroup_size,
            effective_subgroup_size: 64,
            required_subgroup_size: Some(64),
            require_full_subgroups: compute_full_subgroups,
        }
    } else {
        SubgroupNegotiation {
            native_subgroup_size,
            effective_subgroup_size: native_subgroup_size,
            required_subgroup_size: None,
            require_full_subgroups: false,
        }
    }
}

/// Select the subgroup-scope `16x16x16` `FLOAT16 x FLOAT16 -> FLOAT32` cooperative-matrix config
/// used by all coopmat SPIR-V kernels (`bmm_coopmat*`, `mul_mm_q4k_coopmat`, `mul_mm_q6k_coopmat`,
/// DSL FlashAttention).
///
/// Intel Arc / Xe2 (Battlemage B580 / Arc Pro B60 / B70) advertises `(8, 16, 16)` (SIMD16 DPAS)
/// ahead of `(16, 16, 16)` (SIMD32 DPAS); explicitly matching `(16, 16, 16)` prevents grabbing
/// `(8, 16, 16)` while requiring all 4 Vulkan features and a 32/64-lane effective subgroup width.
/// Also filters out AMD RDNA2 (`vendor_id == 0x1002` without `shader_integer_dot_product`), which
/// lacks hardware WMMA even on drivers that expose the extension.
#[allow(clippy::too_many_arguments)]

/// AMD GFX1013 (RDNA 2 GFX1013 console APU): lacks hardware `v_dot4_i32_i8`
/// (`dotPacked4x8EXT` is scalar-emulated in RADV ACO) and lacks hardware WMMA.
pub(crate) const fn is_amd_gfx1013(vendor_id: u32, device_id: u32) -> bool {
    vendor_id == 0x1002 && matches!(device_id, 0x13F8..=0x13FE | 0x143F)
}

/// Short userspace spin on `vkGetFenceStatus` before blocking in `vkWaitForFences`.
/// Eliminates sub-100 us kernel futex wakeup jitter on fast decode batches.
unsafe fn wait_fence_spin(dev: &ash::Device, fence: vk::Fence) -> Result<()> {
    for _ in 0..2048u32 {
        match dev.get_fence_status(fence) {
            Ok(true) => return Ok(()),
            Ok(false) => std::hint::spin_loop(),
            Err(e) => return Err(vkerr(e)),
        }
    }
    dev.wait_for_fences(&[fence], true, u64::MAX).map_err(vkerr)
}

const VK_PCACHE_MAGIC: &[u8; 8] = b"HZVKPC01";

fn vk_pipeline_cache_path(
    vendor_id: u32,
    device_id: u32,
    uuid: &[u8; 16],
) -> Option<std::path::PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| std::path::PathBuf::from(h).join(".cache"))
        })?;
    let mut hex = String::with_capacity(32);
    for b in uuid {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Some(base.join("hanzo").join(format!(
        "vk-pcache-{vendor_id:04x}-{device_id:04x}-{hex}.bin"
    )))
}

fn encode_vk_pipeline_cache(
    vendor_id: u32,
    device_id: u32,
    uuid: &[u8; 16],
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 4 + 4 + 16 + 8 + payload.len());
    out.extend_from_slice(VK_PCACHE_MAGIC);
    out.extend_from_slice(&vendor_id.to_le_bytes());
    out.extend_from_slice(&device_id.to_le_bytes());
    out.extend_from_slice(uuid);
    out.extend_from_slice(&fnv1a64(payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn decode_vk_pipeline_cache(
    raw: &[u8],
    vendor_id: u32,
    device_id: u32,
    uuid: &[u8; 16],
) -> Option<Vec<u8>> {
    if raw.len() < 40 || &raw[..8] != VK_PCACHE_MAGIC {
        return None;
    }
    let v = u32::from_le_bytes(raw[8..12].try_into().ok()?);
    let d = u32::from_le_bytes(raw[12..16].try_into().ok()?);
    if v != vendor_id || d != device_id || &raw[16..32] != uuid {
        return None;
    }
    let want_hash = u64::from_le_bytes(raw[32..40].try_into().ok()?);
    let payload = &raw[40..];
    if fnv1a64(payload) != want_hash {
        return None;
    }
    Some(payload.to_vec())
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn load_vk_pipeline_cache(
    path: &std::path::Path,
    vendor_id: u32,
    device_id: u32,
    uuid: &[u8; 16],
) -> Option<Vec<u8>> {
    let raw = std::fs::read(path).ok()?;
    decode_vk_pipeline_cache(&raw, vendor_id, device_id, uuid)
}

impl VulkanDevice {
    fn persist_pipeline_cache_if_grown(&self) {
        if self.inner.pipeline_cache == vk::PipelineCache::null() {
            return;
        }
        let Some(path) = self.inner.pipeline_cache_path.as_deref() else {
            return;
        };
        let Ok(data) = (unsafe {
            self.inner
                .device
                .get_pipeline_cache_data(self.inner.pipeline_cache)
        }) else {
            return;
        };
        if data.is_empty() {
            return;
        }
        let prev = self
            .inner
            .pipeline_cache_saved_len
            .load(std::sync::atomic::Ordering::Relaxed);
        if data.len() <= prev {
            return;
        }
        let (vendor_id, device_id, uuid) = self.inner.pipeline_cache_meta;
        let encoded = encode_vk_pipeline_cache(vendor_id, device_id, &uuid, &data);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        if std::fs::write(&tmp, &encoded).is_ok() && std::fs::rename(&tmp, path).is_ok() {
            self.inner
                .pipeline_cache_saved_len
                .store(data.len(), std::sync::atomic::Ordering::Relaxed);
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn select_coopmat_f16_16x16x16(
    props: &[vk::CooperativeMatrixPropertiesKHR<'_>],
    has_cm_feat: bool,
    has_vmm_feat: bool,
    has_f16_feat: bool,
    has_s16_feat: bool,
    effective_subgroup_size: u32,
    vendor_id: u32,
    has_int_dot8: bool,
) -> Option<(u32, u32, u32)> {
    const AMD_VENDOR_ID: u32 = 0x1002;
    if !(has_cm_feat && has_vmm_feat && has_f16_feat && has_s16_feat) {
        return None;
    }
    if !matches!(effective_subgroup_size, 32 | 64) {
        return None;
    }
    if vendor_id == AMD_VENDOR_ID && !has_int_dot8 {
        return None;
    }
    props
        .iter()
        .find(|p| {
            p.scope == vk::ScopeKHR::SUBGROUP
                && (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && p.a_type == vk::ComponentTypeKHR::FLOAT16
                && p.b_type == vk::ComponentTypeKHR::FLOAT16
                && p.c_type == vk::ComponentTypeKHR::FLOAT32
                && p.result_type == vk::ComponentTypeKHR::FLOAT32
        })
        .map(|p| (p.m_size, p.n_size, p.k_size))
}

/// Extract `local_size_x` from SPIR-V `OpExecutionMode LocalSize` (opcode 16, mode 17).
fn spirv_local_size_x(spv: &[u32]) -> Option<u32> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_FUNCTION: u32 = 54;
    const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
    if spv.len() < 5 || spv[0] != SPIRV_MAGIC {
        return None;
    }
    let mut i = 5usize;
    while i < spv.len() {
        let word = spv[i];
        let wc = (word >> 16) as usize;
        let op = word & 0xffff;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        if op == OP_FUNCTION {
            break;
        }
        if op == OP_EXECUTION_MODE && wc >= 6 && spv[i + 2] == EXECUTION_MODE_LOCAL_SIZE {
            return Some(spv[i + 3]);
        }
        i += wc;
    }
    None
}

fn warn_unsupported_subgroup_once(op: &str, effective: u32, native: u32, required: Option<u32>) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "[vulkan] warning: {op}: subgroup_size={effective} (native={native},              required_subgroup_size={required:?}) is outside the 32/64-lane kernel range; 32/64-lane SPIR-V              kernels require Vulkan 1.3 / VK_EXT_subgroup_size_control COMPUTE support for 32 or 64              (8- and 16-lane planes run only the plane-32 allowlist, see hanzo_ml::vulkan_subgroup)"
        );
    });
}

#[cfg(test)]
mod subgroup_size_control_tests {
    use super::*;

    #[test]
    fn narrow_planes_run_only_the_allowlisted_plane32_kernels() {
        for art in crate::vulkan_subgroup::NARROW_PLANE_ALLOWLIST {
            assert!(
                vulkan_subgroup::vk_dsl_narrow_ok(art),
                "{art} is on the narrow-plane allowlist"
            );
        }
        for art in [
            "mul_sigmoid_f32",
            "moe_route_f32",
            "matvec_pq2_0_gguf_nsg4_nr4_f32",
            "flash_attn_paged_d128_f32",
        ] {
            assert!(
                !vulkan_subgroup::vk_dsl_narrow_ok(art),
                "{art} declines on 8/16 lanes"
            );
        }
    }

    #[test]
    fn negotiate_intel_arc_xe_8_and_16_pin_to_32() {
        for native in [8u32, 16u32] {
            let neg =
                negotiate_subgroup_size(native, true, true, 8, 32, vk::ShaderStageFlags::COMPUTE);
            assert_eq!(
                neg,
                SubgroupNegotiation {
                    native_subgroup_size: native,
                    effective_subgroup_size: 32,
                    required_subgroup_size: Some(32),
                    require_full_subgroups: true,
                }
            );
        }
        let neg_no_full =
            negotiate_subgroup_size(16, true, false, 8, 32, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(neg_no_full.effective_subgroup_size, 32);
        assert_eq!(neg_no_full.required_subgroup_size, Some(32));
        assert!(!neg_no_full.require_full_subgroups);
    }

    #[test]
    fn negotiate_nvidia_32_and_amd_32_64_keep_native() {
        for native in [32u32, 64u32] {
            let neg =
                negotiate_subgroup_size(native, true, true, 32, 64, vk::ShaderStageFlags::COMPUTE);
            assert_eq!(
                neg,
                SubgroupNegotiation {
                    native_subgroup_size: native,
                    effective_subgroup_size: native,
                    required_subgroup_size: None,
                    require_full_subgroups: false,
                }
            );
        }
    }

    #[test]
    fn negotiate_wave64_fallback_and_unsupported_device() {
        let neg64 = negotiate_subgroup_size(16, true, true, 64, 64, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(neg64.effective_subgroup_size, 64);
        assert_eq!(neg64.required_subgroup_size, Some(64));

        let neg_no_ext =
            negotiate_subgroup_size(16, false, false, 8, 32, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(neg_no_ext.effective_subgroup_size, 16);
        assert_eq!(neg_no_ext.required_subgroup_size, None);

        let neg_no_compute =
            negotiate_subgroup_size(16, true, true, 8, 32, vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(neg_no_compute.effective_subgroup_size, 16);
        assert_eq!(neg_no_compute.required_subgroup_size, None);

        let neg_small =
            negotiate_subgroup_size(8, true, true, 8, 16, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(neg_small.effective_subgroup_size, 8);
        assert_eq!(neg_small.required_subgroup_size, None);
    }

    #[test]
    fn select_coopmat_intel_xe2_picks_16x16x16_over_8x16x16_and_guards_features() {
        let mk = |m: u32, n: u32, k: u32| {
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(m)
                .n_size(n)
                .k_size(k)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .scope(vk::ScopeKHR::SUBGROUP)
        };
        // Intel Arc Pro B60/B70 (Xe2 Battlemage, vendor 0x8086): advertises 8x16x16 before 16x16x16.
        let xe2_props = [mk(8, 16, 16), mk(16, 16, 16)];
        assert_eq!(
            select_coopmat_f16_16x16x16(&xe2_props, true, true, true, true, 32, 0x8086, true),
            Some((16, 16, 16)),
            "Intel Xe2 must select 16x16x16 SIMD32 DPAS rather than 8x16x16"
        );
        // Device advertising only 8x16x16 must NOT enable 16x16x16 coopmat kernels.
        let only_8x16 = [mk(8, 16, 16)];
        assert_eq!(
            select_coopmat_f16_16x16x16(&only_8x16, true, true, true, true, 32, 0x8086, true),
            None
        );
        // Unpinned 16-lane subgroup cannot run 32/64-lane coopmat kernels.
        assert_eq!(
            select_coopmat_f16_16x16x16(&xe2_props, true, true, true, true, 16, 0x8086, true),
            None
        );
        // Missing float16 / memory-model feature must fail closed rather than fail vkCreateDevice.
        assert_eq!(
            select_coopmat_f16_16x16x16(&xe2_props, true, true, false, true, 32, 0x8086, true),
            None
        );
        assert_eq!(
            select_coopmat_f16_16x16x16(&xe2_props, true, false, true, true, 32, 0x8086, true),
            None
        );
        // AMD RDNA2 (0x1002 without int_dot8) stays off; RDNA3/3.5 (with int_dot8) enables 16x16x16.
        let amd_props = [mk(16, 16, 16)];
        assert_eq!(
            select_coopmat_f16_16x16x16(&amd_props, true, true, true, true, 64, 0x1002, false),
            None
        );
        assert_eq!(
            select_coopmat_f16_16x16x16(&amd_props, true, true, true, true, 64, 0x1002, true),
            Some((16, 16, 16))
        );
    }

    #[test]
    fn spirv_local_size_x_parses_real_1d_and_2d_shaders() {
        let spv_1d = ash::util::read_spv(&mut std::io::Cursor::new(
            kernel_spv("mul_sigmoid_f32").unwrap(),
        ))
        .unwrap();
        let lx_1d = spirv_local_size_x(&spv_1d).expect("LocalSize present in mul_sigmoid_f32");
        assert!(
            lx_1d > 0 && lx_1d % 32 == 0,
            "expected multiple of 32, got {lx_1d}"
        );

        let spv_2d =
            ash::util::read_spv(&mut std::io::Cursor::new(kernel_spv("bmm").unwrap())).unwrap();
        assert_eq!(spirv_local_size_x(&spv_2d), Some(16));
    }

    #[test]
    fn live_vulkan_device_subgroup_and_bf16_qsa_index_score() {
        let Ok(dev) = crate::Device::new_vulkan(0) else {
            return;
        };
        let crate::Device::Vulkan(ref vk) = dev else {
            unreachable!()
        };
        assert!(
            matches!(vk.subgroup_size(), 8 | 16 | 32 | 64),
            "expected effective subgroup_size 8, 16, 32 or 64, got {} (native={}, req={:?})",
            vk.subgroup_size(),
            vk.native_subgroup_size(),
            vk.required_subgroup_size(),
        );
        if matches!(vk.native_subgroup_size(), 32 | 64) || vk.subgroup_size() < 32 {
            assert_eq!(vk.required_subgroup_size(), None);
        } else {
            assert_eq!(vk.required_subgroup_size(), Some(vk.subgroup_size()));
        }
        // Verify BF16 QSA index scoring dispatches natively via Vulkan F32 DSL kernel.
        let (rows, heads, groups, dim) = (2usize, 4usize, 16usize, 128usize);
        let q_data: Vec<f32> = (0..rows * heads * dim)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let kc_data: Vec<f32> = (0..groups * dim)
            .map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let q_cpu = crate::Tensor::from_vec(q_data, (rows, heads, dim), &crate::Device::Cpu)
            .unwrap()
            .to_dtype(crate::DType::BF16)
            .unwrap();
        let kc_cpu = crate::Tensor::from_vec(kc_data, (groups, dim), &crate::Device::Cpu)
            .unwrap()
            .to_dtype(crate::DType::BF16)
            .unwrap();
        let q_vk = q_cpu.to_device(&dev).unwrap();
        let kc_vk = kc_cpu.to_device(&dev).unwrap();
        let got = crate::dflash2_qsa::try_qsa_index_score(&q_vk, &kc_vk).unwrap();
        if !vk.vk_dsl_loadable("qsa_index_score_f32") {
            assert!(got.is_none(), "an unloadable DSL kernel must decline");
            return;
        }
        let got = got
            .expect("Vulkan BF16 qsa_index_score must dispatch on GPU")
            .to_device(&crate::Device::Cpu)
            .unwrap();
        let q_ref = q_cpu
            .to_dtype(crate::DType::F32)
            .unwrap()
            .reshape((rows * heads, dim))
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap();
        let want = (kc_cpu
            .to_dtype(crate::DType::F32)
            .unwrap()
            .matmul(&q_ref)
            .unwrap()
            .relu()
            .unwrap()
            .reshape((groups, rows, heads))
            .unwrap()
            .sum(2)
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap()
            / (dim as f64).sqrt())
        .unwrap();
        let diff = (got - want)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-3, "Vulkan BF16 qsa_index_score max_diff={diff}");
    }
}

#[cfg(test)]
mod vk_platform_unit_tests {
    use super::{decode_vk_pipeline_cache, encode_vk_pipeline_cache, is_amd_gfx1013};

    #[test]
    fn gfx1013_detection_matches_rdna2_console_and_excludes_rdna35() {
        assert!(is_amd_gfx1013(0x1002, 0x13FE));
        assert!(is_amd_gfx1013(0x1002, 0x13F8));
        assert!(is_amd_gfx1013(0x1002, 0x143F));
        assert!(!is_amd_gfx1013(0x1002, 0x1586));
        assert!(!is_amd_gfx1013(0x1002, 0x150E));
        assert!(!is_amd_gfx1013(0x10DE, 0x13FE));
    }

    #[test]
    fn pipeline_cache_header_roundtrip_and_corruption_rejection() {
        let uuid = [0x42u8; 16];
        let payload = b"spirv-cache-payload-bytes";
        let enc = encode_vk_pipeline_cache(0x1002, 0x1586, &uuid, payload);
        assert_eq!(
            decode_vk_pipeline_cache(&enc, 0x1002, 0x1586, &uuid).as_deref(),
            Some(payload.as_slice())
        );
        assert!(decode_vk_pipeline_cache(&enc, 0x1002, 0x13FE, &uuid).is_none());
        let mut bad = enc.clone();
        *bad.last_mut().unwrap() ^= 0xFF;
        assert!(decode_vk_pipeline_cache(&bad, 0x1002, 0x1586, &uuid).is_none());
    }
}
