//! kernel-gen: regenerate (or drift-check) the committed DSL backend artifacts hanzo-ml dispatches.
//!
//!   kernel-gen --target metal --out ../hanzo-ml/src/metal/dsl          # write artifacts
//!   kernel-gen --target metal --check ../hanzo-ml/src/metal/dsl        # fail on any drift
//!
//! Each artifact is captured from the runtime's own compilation log (see `hanzo_kernel::gen`), so the
//! committed text is exactly what that backend compiled. Run on a host that has the target device.

#[cfg(any(feature = "metal", feature = "cuda", feature = "rocm", feature = "wgpu"))]
use hanzo_kernel::gen::capture;
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "wgpu"
))]
use hanzo_kernel::gen::Spec;
use hanzo_kernel::prelude::*;
use std::path::{Path, PathBuf};

fn usage() -> ! {
    eprintln!(
        "usage: kernel-gen --target metal|cuda|rocm|vulkan|wgpu|wgsl|dx12|webgpu (--out DIR | --check DIR) [--only ROCM_ARTIFACT]"
    );
    std::process::exit(2);
}

/// One PQ2_0 matvec specialization, launched on a 3-row x 256-col tensor (odd block count, so the
/// half-word path and the clamped tail are both compiled in).
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "wgpu"
))]
macro_rules! pq2_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $conv:expr, $nsg:literal, $nr0:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                use hanzo_kernel::ternary::*;
                let (rows, k) = (3usize, 256usize);
                let (codes, d) = pq2_0_synth(rows, k, 1);
                let words = pq2_0_gguf_words(&pq2_0_gguf_bytes(&codes, &d, rows, k));
                let x: Vec<$e> = (0..k).map(|i| $conv(i as f32 * 1e-3)).collect();
                let _ = matvec_pq2_0_gguf_run_as::<$e, $r>(c, &words, &x, rows, k, $nsg, $nr0);
            },
        }
    };
}

/// One PQ2_0 prefill GEMM specialization (`f32` or `bf16`, `bm = 32` or `64`), launched on a small ragged tile.
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "wgpu"
))]
macro_rules! pq2_gemm_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $conv:expr, $bm:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                use hanzo_kernel::ternary::*;
                let (m, n, k) = (17usize, 73usize, 256usize);
                let (codes, d) = pq2_0_synth(n, k, 1);
                let words = pq2_0_gguf_words(&pq2_0_gguf_bytes(&codes, &d, n, k));
                let x: Vec<$e> = (0..m * k).map(|i| $conv(i as f32 * 1e-3)).collect();
                let _ = matmul_pq2_0_gguf_bm_run_as::<$e, $r>(c, &words, &x, m, n, k, $bm);
            },
        }
    };
}

/// One PTQ1_0 matvec specialization (`28 B` GGUF blocks).
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "wgpu"
))]
macro_rules! ptq1_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $conv:expr, $nsg:literal, $nr0:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                use hanzo_kernel::ternary::*;
                let (rows, k) = (3usize, 256usize);
                let (codes, d) = ptq1_0_synth(rows, k, 1);
                let words = ptq1_0_gguf_words(&ptq1_0_gguf_bytes(&codes, &d, rows, k));
                let x: Vec<$e> = (0..k).map(|i| $conv(i as f32 * 1e-3)).collect();
                let _ = matvec_ptq1_0_gguf_run_as::<$e, $r>(c, &words, &x, rows, k, $nsg, $nr0);
            },
        }
    };
}

/// One PTQ1_0 prefill GEMM specialization (`f32` or `bf16`, `bm = 32` or `64`).
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "wgpu"
))]
macro_rules! ptq1_gemm_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $conv:expr, $bm:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                use hanzo_kernel::ternary::*;
                let (m, n, k) = (17usize, 73usize, 256usize);
                let (codes, d) = ptq1_0_synth(n, k, 1);
                let words = ptq1_0_gguf_words(&ptq1_0_gguf_bytes(&codes, &d, n, k));
                let x: Vec<$e> = (0..m * k).map(|i| $conv(i as f32 * 1e-3)).collect();
                let _ = matmul_ptq1_0_gguf_bm_run_as::<$e, $r>(c, &words, &x, m, n, k, $bm);
            },
        }
    };
}

/// All 32 ternary (PQ2_0 + PTQ1_0) decode matvec and prefill GEMM specializations for runtime `R`.
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "wgpu"
))]
fn ternary_specs<R: Runtime>() -> Vec<Spec<R>> {
    vec![
        // PQ2_0 decode matvec over native GGUF blocks: one artifact per (NSG, NR0) schedule x dtype.
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg2_nr2_f32",
            "matvec_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            2,
            2
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg2_nr4_f32",
            "matvec_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            2,
            4
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg2_nr8_f32",
            "matvec_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            2,
            8
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg2_nr2_bf16",
            "matvec_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            2,
            2
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg2_nr4_bf16",
            "matvec_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            2,
            4
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg2_nr8_bf16",
            "matvec_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            2,
            8
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg4_nr2_f32",
            "matvec_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            4,
            2
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg4_nr4_f32",
            "matvec_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            4,
            4
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg4_nr8_f32",
            "matvec_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            4,
            8
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg4_nr2_bf16",
            "matvec_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            4,
            2
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg4_nr4_bf16",
            "matvec_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            4,
            4
        ),
        pq2_spec!(
            R,
            "matvec_pq2_0_gguf_nsg4_nr8_bf16",
            "matvec_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            4,
            8
        ),
        // PQ2_0 prefill GEMM (M > 1) over native GGUF blocks.
        pq2_gemm_spec!(
            R,
            "matmul_pq2_0_gguf_bm32_f32",
            "matmul_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            32
        ),
        pq2_gemm_spec!(
            R,
            "matmul_pq2_0_gguf_bm32_bf16",
            "matmul_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            32
        ),
        pq2_gemm_spec!(
            R,
            "matmul_pq2_0_gguf_bm64_f32",
            "matmul_pq2_0_gguf_f_f32",
            f32,
            std::convert::identity,
            64
        ),
        pq2_gemm_spec!(
            R,
            "matmul_pq2_0_gguf_bm64_bf16",
            "matmul_pq2_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            64
        ),
        // PTQ1_0 decode matvec + prefill GEMM over native 28-byte GGUF blocks.
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg2_nr2_f32",
            "matvec_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            2,
            2
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg2_nr4_f32",
            "matvec_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            2,
            4
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg2_nr8_f32",
            "matvec_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            2,
            8
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg2_nr2_bf16",
            "matvec_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            2,
            2
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg2_nr4_bf16",
            "matvec_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            2,
            4
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg2_nr8_bf16",
            "matvec_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            2,
            8
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg4_nr2_f32",
            "matvec_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            4,
            2
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg4_nr4_f32",
            "matvec_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            4,
            4
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg4_nr8_f32",
            "matvec_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            4,
            8
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg4_nr2_bf16",
            "matvec_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            4,
            2
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg4_nr4_bf16",
            "matvec_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            4,
            4
        ),
        ptq1_spec!(
            R,
            "matvec_ptq1_0_gguf_nsg4_nr8_bf16",
            "matvec_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            4,
            8
        ),
        ptq1_gemm_spec!(
            R,
            "matmul_ptq1_0_gguf_bm32_f32",
            "matmul_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            32
        ),
        ptq1_gemm_spec!(
            R,
            "matmul_ptq1_0_gguf_bm32_bf16",
            "matmul_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            32
        ),
        ptq1_gemm_spec!(
            R,
            "matmul_ptq1_0_gguf_bm64_f32",
            "matmul_ptq1_0_gguf_f_f32",
            f32,
            std::convert::identity,
            64
        ),
        ptq1_gemm_spec!(
            R,
            "matmul_ptq1_0_gguf_bm64_bf16",
            "matmul_ptq1_0_gguf_f_",
            half::bf16,
            half::bf16::from_f32,
            64
        ),
    ]
}

/// Production GDN (stateful prefill, single-token decode step, typed gating, typed lane-split
/// recurrence) and Paged/Contiguous FlashAttention (`d = 64, 128, 256`) across `f32`, `f16`, `bf16`.
/// `d256_br` is `8` on Metal (`< 32 KB` threadgroup memory) and `16` on CUDA/ROCm/Vulkan (`16x16` CMMA).
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
macro_rules! gdn_conv_step_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $zero:expr) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_conv1d_step_run_as::<$e, $r>(
                    c, &vec![$zero; 4], &vec![$zero; 16], &vec![$zero; 16], 1, 4, 4,
                );
            },
        }
    };
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
macro_rules! gdn_conv_stateful_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $zero:expr) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_conv1d_stateful_run_as::<$e, $r>(
                    c, &vec![$zero; 16], &vec![$zero; 16], &vec![$zero; 16], 1, 4, 4, true, 4,
                );
            },
        }
    };
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
macro_rules! gdn_gating_io_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $zero:expr) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_gating_io_run_as::<$e, $r>(
                    c, &vec![$zero; 4], &vec![$zero; 4], &vec![0.0f32; 4], &vec![0.0f32; 4], 4,
                );
            },
        }
    };
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
macro_rules! gdn_scan_io_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $zero:expr, $kd:literal, $vd:literal, $lanes:literal, $blk:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_scan_lanes_io_run_as::<$e, $r>(
                    c,
                    &vec![$zero; $kd],
                    &vec![$zero; $kd],
                    &vec![$zero; $vd],
                    &[$zero],
                    &[$zero],
                    &vec![0.0f32; $kd * $vd],
                    1,
                    1,
                    $kd,
                    $vd,
                    $lanes,
                    $blk,
                    false,
                );
            },
        }
    };
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
macro_rules! flash_paged_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $zero:expr, $d:literal, $br:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                let _ = hanzo_kernel::flash::flash_attn_paged_run_as::<$e, $r>(
                    c,
                    &vec![$zero; $d],
                    &vec![$zero; 16 * $d],
                    &vec![$zero; 16 * $d],
                    &[0u32],
                    &[1u32],
                    1,
                    1,
                    1,
                    1,
                    $d,
                    $br,
                    16,
                    1,
                    16,
                    1,
                    0,
                    4,
                    0,
                    0,
                    1.0 / ($d as f32).sqrt(),
                    0.0,
                );
            },
        }
    };
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
macro_rules! flash_paged_split_kv_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $zero:expr, $d:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                let _ = hanzo_kernel::flash::flash_attn_paged_split_kv_run_as::<$e, $r>(
                    c,
                    &vec![$zero; $d],
                    &vec![$zero; 16 * $d],
                    &vec![$zero; 16 * $d],
                    &[0u32],
                    &[1u32],
                    1,
                    1,
                    1,
                    1,
                    $d,
                    1,
                    1,
                    16,
                    1,
                    0,
                    4,
                    0,
                    0,
                    1.0 / ($d as f32).sqrt(),
                    0.0,
                );
            },
        }
    };
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
macro_rules! flash_split_kv_reduce_spec {
    ($r:ty, $artifact:literal, $entry:literal, $e:ty, $d:literal) => {
        Spec {
            artifact: $artifact,
            entry: $entry,
            launch: |c| {
                let _ = hanzo_kernel::flash::flash_attn_split_kv_reduce_run_as::<$e, $r>(
                    c,
                    &vec![0.0f32; 2 * ($d + 2)],
                    1,
                    2,
                    $d,
                );
            },
        }
    };
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan"
))]
fn gdn_and_flash_prod_specs<R: Runtime>(is_metal: bool) -> Vec<Spec<R>> {
    let mut specs = vec![
        // Single-token GDN conv1d decode step (in-place state shift + SiLU).
        gdn_conv_step_spec!(
            R,
            "gdn_conv1d_step_k4_f32",
            "gdn_conv1d_step_f_f32",
            f32,
            0.0f32
        ),
        gdn_conv_step_spec!(
            R,
            "gdn_conv1d_step_k4_f16",
            "gdn_conv1d_step_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        gdn_conv_step_spec!(
            R,
            "gdn_conv1d_step_k4_bf16",
            "gdn_conv1d_step_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        // Stateful GDN conv1d prefill / chunked prefill + trailing state handoff.
        gdn_conv_stateful_spec!(
            R,
            "gdn_conv1d_stateful_k4_f32",
            "gdn_conv1d_stateful_f_f32",
            f32,
            0.0f32
        ),
        gdn_conv_stateful_spec!(
            R,
            "gdn_conv1d_stateful_k4_f16",
            "gdn_conv1d_stateful_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        gdn_conv_stateful_spec!(
            R,
            "gdn_conv1d_stateful_k4_bf16",
            "gdn_conv1d_stateful_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        // Typed GDN gating (f32 internal exp/softplus).
        gdn_gating_io_spec!(R, "gdn_gating_io_f32", "gdn_gating_io_f_f32", f32, 0.0f32),
        gdn_gating_io_spec!(
            R,
            "gdn_gating_io_f16",
            "gdn_gating_io_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        gdn_gating_io_spec!(
            R,
            "gdn_gating_io_bf16",
            "gdn_gating_io_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        // Typed GDN lane-split recurrence scan (f32 in-place state).
        gdn_scan_io_spec!(
            R,
            "gdn_scan_lanes_io_k128_v128_l4_f32",
            "gdn_scan_lanes_io_f_f32",
            f32,
            0.0f32,
            128,
            128,
            4,
            64
        ),
        gdn_scan_io_spec!(
            R,
            "gdn_scan_lanes_io_k128_v128_l4_f16",
            "gdn_scan_lanes_io_f_",
            half::f16,
            half::f16::from_f32(0.0),
            128,
            128,
            4,
            64
        ),
        gdn_scan_io_spec!(
            R,
            "gdn_scan_lanes_io_k128_v128_l4_bf16",
            "gdn_scan_lanes_io_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            128,
            128,
            4,
            64
        ),
        gdn_scan_io_spec!(
            R,
            "gdn_scan_lanes_io_k64_v64_l4_f32",
            "gdn_scan_lanes_io_f_f32",
            f32,
            0.0f32,
            64,
            64,
            4,
            64
        ),
        gdn_scan_io_spec!(
            R,
            "gdn_scan_lanes_io_k64_v64_l4_f16",
            "gdn_scan_lanes_io_f_",
            half::f16,
            half::f16::from_f32(0.0),
            64,
            64,
            4,
            64
        ),
        gdn_scan_io_spec!(
            R,
            "gdn_scan_lanes_io_k64_v64_l4_bf16",
            "gdn_scan_lanes_io_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            64,
            64,
            4,
            64
        ),
        // Production Paged & Contiguous FlashAttention (d=64, d=128).
        flash_paged_spec!(
            R,
            "flash_attn_paged_d64_f32",
            "flash_attn_paged_f_f32",
            f32,
            0.0f32,
            64,
            16
        ),
        flash_paged_spec!(
            R,
            "flash_attn_paged_d64_f16",
            "flash_attn_paged_f_",
            half::f16,
            half::f16::from_f32(0.0),
            64,
            16
        ),
        flash_paged_spec!(
            R,
            "flash_attn_paged_d64_bf16",
            "flash_attn_paged_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            64,
            16
        ),
        flash_paged_spec!(
            R,
            "flash_attn_paged_d128_f32",
            "flash_attn_paged_f_f32",
            f32,
            0.0f32,
            128,
            16
        ),
        flash_paged_spec!(
            R,
            "flash_attn_paged_d128_f16",
            "flash_attn_paged_f_",
            half::f16,
            half::f16::from_f32(0.0),
            128,
            16
        ),
        flash_paged_spec!(
            R,
            "flash_attn_paged_d128_bf16",
            "flash_attn_paged_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            128,
            16
        ),
    ];
    if is_metal {
        // Metal uses br=8 for d=256 to stay under the 32 KB threadgroup memory ceiling.
        specs.extend([
            flash_paged_spec!(
                R,
                "flash_attn_paged_d256_f32",
                "flash_attn_paged_f_f32",
                f32,
                0.0f32,
                256,
                8
            ),
            flash_paged_spec!(
                R,
                "flash_attn_paged_d256_f16",
                "flash_attn_paged_f_",
                half::f16,
                half::f16::from_f32(0.0),
                256,
                8
            ),
            flash_paged_spec!(
                R,
                "flash_attn_paged_d256_bf16",
                "flash_attn_paged_f_",
                half::bf16,
                half::bf16::from_f32(0.0),
                256,
                8
            ),
        ]);
    } else {
        specs.extend([
            flash_paged_spec!(
                R,
                "flash_attn_paged_d256_f32",
                "flash_attn_paged_f_f32",
                f32,
                0.0f32,
                256,
                16
            ),
            flash_paged_spec!(
                R,
                "flash_attn_paged_d256_f16",
                "flash_attn_paged_f_",
                half::f16,
                half::f16::from_f32(0.0),
                256,
                16
            ),
            flash_paged_spec!(
                R,
                "flash_attn_paged_d256_bf16",
                "flash_attn_paged_f_",
                half::bf16,
                half::bf16::from_f32(0.0),
                256,
                16
            ),
        ]);
    }
    specs.extend([
        // Canonical DSL Split-KV paged & contiguous FlashAttention decode (d=64, 128, 256).
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d64_f32",
            "flash_attn_paged_split_kv_f_f32",
            f32,
            0.0f32,
            64
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d64_f16",
            "flash_attn_paged_split_kv_f_",
            half::f16,
            half::f16::from_f32(0.0),
            64
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d64_bf16",
            "flash_attn_paged_split_kv_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            64
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d128_f32",
            "flash_attn_paged_split_kv_f_f32",
            f32,
            0.0f32,
            128
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d128_f16",
            "flash_attn_paged_split_kv_f_",
            half::f16,
            half::f16::from_f32(0.0),
            128
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d128_bf16",
            "flash_attn_paged_split_kv_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            128
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d256_f32",
            "flash_attn_paged_split_kv_f_f32",
            f32,
            0.0f32,
            256
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d256_f16",
            "flash_attn_paged_split_kv_f_",
            half::f16,
            half::f16::from_f32(0.0),
            256
        ),
        flash_paged_split_kv_spec!(
            R,
            "flash_attn_paged_split_kv_d256_bf16",
            "flash_attn_paged_split_kv_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            256
        ),
        // Second-pass online-softmax merge for Split-KV FlashAttention (d=64, 128, 256).
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d64_f32",
            "flash_attn_split_kv_reduce_f_f32",
            f32,
            64
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d64_f16",
            "flash_attn_split_kv_reduce_f_",
            half::f16,
            64
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d64_bf16",
            "flash_attn_split_kv_reduce_f_",
            half::bf16,
            64
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d128_f32",
            "flash_attn_split_kv_reduce_f_f32",
            f32,
            128
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d128_f16",
            "flash_attn_split_kv_reduce_f_",
            half::f16,
            128
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d128_bf16",
            "flash_attn_split_kv_reduce_f_",
            half::bf16,
            128
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d256_f32",
            "flash_attn_split_kv_reduce_f_f32",
            f32,
            256
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d256_f16",
            "flash_attn_split_kv_reduce_f_",
            half::f16,
            256
        ),
        flash_split_kv_reduce_spec!(
            R,
            "flash_attn_split_kv_reduce_d256_bf16",
            "flash_attn_split_kv_reduce_f_",
            half::bf16,
            256
        ),
    ]);
    macro_rules! fwht_spec {
        ($artifact:literal, $entry:literal, $e:ty, $zero:expr, $b:expr) => {
            Spec {
                artifact: $artifact,
                entry: $entry,
                launch: |c| {
                    let _ = hanzo_kernel::fwht::fwht_hadamard_run_as::<$e, R>(
                        c,
                        &vec![$zero; $b],
                        &vec![1.0f32; $b],
                        $b,
                        true,
                        false,
                    );
                },
            }
        };
    }
    specs.extend([
        fwht_spec!(
            "fwht_hadamard_b64_f32",
            "fwht_hadamard_f_f32",
            f32,
            0.0f32,
            64
        ),
        fwht_spec!(
            "fwht_hadamard_b64_f16",
            "fwht_hadamard_f_",
            half::f16,
            half::f16::from_f32(0.0),
            64
        ),
        fwht_spec!(
            "fwht_hadamard_b64_bf16",
            "fwht_hadamard_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            64
        ),
        fwht_spec!(
            "fwht_hadamard_b128_f32",
            "fwht_hadamard_f_f32",
            f32,
            0.0f32,
            128
        ),
        fwht_spec!(
            "fwht_hadamard_b128_f16",
            "fwht_hadamard_f_",
            half::f16,
            half::f16::from_f32(0.0),
            128
        ),
        fwht_spec!(
            "fwht_hadamard_b128_bf16",
            "fwht_hadamard_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            128
        ),
        fwht_spec!(
            "fwht_hadamard_b256_f32",
            "fwht_hadamard_f_f32",
            f32,
            0.0f32,
            256
        ),
        fwht_spec!(
            "fwht_hadamard_b256_f16",
            "fwht_hadamard_f_",
            half::f16,
            half::f16::from_f32(0.0),
            256
        ),
        fwht_spec!(
            "fwht_hadamard_b256_bf16",
            "fwht_hadamard_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            256
        ),
        fwht_spec!(
            "fwht_hadamard_b512_f32",
            "fwht_hadamard_f_f32",
            f32,
            0.0f32,
            512
        ),
        fwht_spec!(
            "fwht_hadamard_b512_f16",
            "fwht_hadamard_f_",
            half::f16,
            half::f16::from_f32(0.0),
            512
        ),
        fwht_spec!(
            "fwht_hadamard_b512_bf16",
            "fwht_hadamard_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            512
        ),
        fwht_spec!(
            "fwht_hadamard_b1024_f32",
            "fwht_hadamard_f_f32",
            f32,
            0.0f32,
            1024
        ),
        fwht_spec!(
            "fwht_hadamard_b1024_f16",
            "fwht_hadamard_f_",
            half::f16,
            half::f16::from_f32(0.0),
            1024
        ),
        fwht_spec!(
            "fwht_hadamard_b1024_bf16",
            "fwht_hadamard_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            1024
        ),
        fwht_spec!(
            "fwht_hadamard_b2048_f32",
            "fwht_hadamard_f_f32",
            f32,
            0.0f32,
            2048
        ),
        fwht_spec!(
            "fwht_hadamard_b2048_f16",
            "fwht_hadamard_f_",
            half::f16,
            half::f16::from_f32(0.0),
            2048
        ),
        fwht_spec!(
            "fwht_hadamard_b2048_bf16",
            "fwht_hadamard_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            2048
        ),
    ]);
    specs
}

/// Every Metal artifact hanzo-ml commits under `src/metal/dsl/`. Adding a DSL kernel to the Metal
/// path = one entry here + one `kernel_msl` arm in hanzo-ml.
#[cfg(feature = "metal")]
fn metal_specs() -> Vec<Spec<cubecl::wgpu::WgpuRuntime>> {
    use cubecl::wgpu::WgpuRuntime as R;
    let mut specs = vec![
        Spec {
            artifact: "rms_norm_blk",
            entry: "rms_norm_blk_f_f32",
            launch: |c| {
                let (rows, n) = (2usize, 128usize);
                let x = vec![0.5f32; rows * n];
                let w = vec![1.0f32; n];
                let _ =
                    hanzo_kernel::norm::rms_norm_blk_run::<f32, R>(c, &x, &w, rows, n, 1e-5, 128);
            },
        },
        Spec {
            artifact: "gemv",
            entry: "gemv_f_f32",
            launch: |c| {
                let (n, k) = (4usize, 64usize);
                let _ = hanzo_kernel::quant::gemv_run::<R>(
                    c,
                    &vec![1.0; n * k],
                    &vec![1.0; k],
                    n,
                    k,
                    32,
                );
            },
        },
    ];
    specs.extend(ternary_specs::<R>());
    specs.extend([
        // GDN linear-attention ops (zen6 / qwen3_5_moe): conv1d, gating, and lane-split recurrence scan.
        Spec {
            artifact: "gdn_conv1d_k4",
            entry: "gdn_conv1d_f_f32",
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_conv1d_run::<R>(
                    c,
                    &vec![0.0; 16],
                    &vec![0.0; 16],
                    1,
                    4,
                    4,
                    4,
                );
            },
        },
        Spec {
            artifact: "gdn_gating",
            entry: "gdn_gating_f_f32",
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_gating_run::<R>(
                    c,
                    &vec![0.0; 4],
                    &vec![0.0; 4],
                    &vec![0.0; 4],
                    &vec![0.0; 4],
                    4,
                );
            },
        },
        Spec {
            artifact: "gdn_scan_lanes_k128_v128_l4",
            entry: "gdn_scan_lanes_f_f32",
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_scan_lanes_run::<R>(
                    c,
                    &vec![0.0; 128],
                    &vec![0.0; 128],
                    &vec![0.0; 128],
                    &[0.0],
                    &[0.0],
                    &vec![0.0; 128 * 128],
                    1,
                    1,
                    128,
                    128,
                    4,
                    64,
                    false,
                );
            },
        },
        Spec {
            artifact: "gdn_scan_lanes_k128_v128_l8",
            entry: "gdn_scan_lanes_f_f32",
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_scan_lanes_run::<R>(
                    c,
                    &vec![0.0; 128],
                    &vec![0.0; 128],
                    &vec![0.0; 128],
                    &[0.0],
                    &[0.0],
                    &vec![0.0; 128 * 128],
                    1,
                    1,
                    128,
                    128,
                    8,
                    128,
                    false,
                );
            },
        },
        Spec {
            artifact: "gdn_scan_lanes_k64_v64_l4",
            entry: "gdn_scan_lanes_f_f32",
            launch: |c| {
                let _ = hanzo_kernel::gdn::gdn_scan_lanes_run::<R>(
                    c,
                    &vec![0.0; 64],
                    &vec![0.0; 64],
                    &vec![0.0; 64],
                    &[0.0],
                    &[0.0],
                    &vec![0.0; 64 * 64],
                    1,
                    1,
                    64,
                    64,
                    4,
                    64,
                    false,
                );
            },
        },
        // Tiled online-softmax FlashAttention (`8x8` simdgroup_matrix on Metal, plane=32).
        Spec {
            artifact: "flash_attn_d64_p32",
            entry: "flash_attn_f_f32",
            launch: |c| {
                let _ = hanzo_kernel::flash::flash_attn_run::<R>(
                    c,
                    &vec![0.0; 64],
                    &vec![0.0; 64],
                    &vec![0.0; 64],
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    64,
                    false,
                );
            },
        },
        Spec {
            artifact: "flash_attn_d128_p32",
            entry: "flash_attn_f_f32",
            launch: |c| {
                let _ = hanzo_kernel::flash::flash_attn_run::<R>(
                    c,
                    &vec![0.0; 128],
                    &vec![0.0; 128],
                    &vec![0.0; 128],
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    128,
                    false,
                );
            },
        },
    ]);
    specs.extend(gdn_and_flash_prod_specs::<R>(true));
    specs.extend(zen6_specs::<R>());
    specs.extend(dflash2_qsa_specs::<R>());
    specs.extend(ple_ngram_specs::<R>());
    specs.extend(moe_grouped_specs::<R>());
    specs
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    all(feature = "vulkan", feature = "spirv-dump")
))]
fn zen6_specs<R: Runtime>() -> Vec<Spec<R>> {
    use hanzo_kernel::zen6::*;
    macro_rules! mul_sig_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = mul_sigmoid_run::<$ty, R>(c, &[$z; 16], &[$z; 16]);
                },
            }
        };
    }
    macro_rules! hmean_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = hyper_mean_run::<$ty, R>(c, &[$z; 32], &[$z; 32], 1, 2, 16);
                },
            }
        };
    }
    macro_rules! hcomb_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ =
                        hyper_combine_run::<$ty, R>(c, &[$z; 32], &[$z; 16], &[$z; 2], 1, 2, 16);
                },
            }
        };
    }
    macro_rules! hcomb_gated_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = hyper_combine_gated_run::<$ty, R>(
                        c, &[$z; 32], &[$z; 16], &[$z; 2], 1, 2, 16,
                    );
                },
            }
        };
    }
    macro_rules! hsilu_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = hyper_silu_div_run::<$ty, R>(c, &[$z; 16], 0.25);
                },
            }
        };
    }
    macro_rules! hsplit_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = hyper_split_silu_inj_run::<$ty, R>(c, &[$z; 20], 1, 16, 4);
                },
            }
        };
    }
    macro_rules! hrms_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ =
                        hyper_rms_norm_run::<$ty, R>(c, &[$z; 32], &[1.0f32; 32], 1, 2, 16, 1e-6);
                },
            }
        };
    }
    macro_rules! qkrope_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = qk_norm_partial_rope_run::<$ty, R>(
                        c,
                        &[$z; 64],
                        &[1.0f32; 64],
                        &[1.0f32; 16],
                        &[0.0f32; 16],
                        1,
                        1,
                        1,
                        64,
                        16,
                        1e-6,
                    );
                },
            }
        };
    }
    macro_rules! gdn_mix_spec {
        ($art:literal, $entry:literal, $ty:ty) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = gdn_decode_mixer_128_run::<$ty, R>(
                        c,
                        &vec![0.0f32; 384],
                        &[0.0f32; 1],
                        &[0.0f32; 1],
                        &vec![0.0f32; 128],
                        &[-1.0f32; 1],
                        &[0.0f32; 1],
                        &vec![1.0f32; 128],
                        &vec![0.0f32; 128 * 128],
                        1,
                        1,
                        1e-6,
                        false,
                    );
                },
            }
        };
    }
    macro_rules! moe_swiglu_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = moe_swiglu_merged_run::<$ty, R>(c, &[$z; 32], 1, 16);
                },
            }
        };
    }
    macro_rules! moe_combine_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = moe_weighted_combine_run::<$ty, R>(
                        c,
                        &[$z; 32],
                        &[0.5f32; 2],
                        &[$z; 16],
                        1,
                        2,
                        16,
                        true,
                    );
                },
            }
        };
    }
    vec![
        mul_sig_spec!("mul_sigmoid_f32", "mul_sigmoid_f_f32", f32, 0.0f32),
        mul_sig_spec!(
            "mul_sigmoid_f16",
            "mul_sigmoid_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        mul_sig_spec!(
            "mul_sigmoid_bf16",
            "mul_sigmoid_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        hmean_spec!("hyper_mean_f32", "hyper_mean_f_f32", f32, 0.0f32),
        hmean_spec!(
            "hyper_mean_f16",
            "hyper_mean_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        hmean_spec!(
            "hyper_mean_bf16",
            "hyper_mean_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        hcomb_spec!("hyper_combine_f32", "hyper_combine_f_f32", f32, 0.0f32),
        hcomb_spec!(
            "hyper_combine_f16",
            "hyper_combine_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        hcomb_spec!(
            "hyper_combine_bf16",
            "hyper_combine_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        hcomb_gated_spec!(
            "hyper_combine_gated_f32",
            "hyper_combine_gated_f_f32",
            f32,
            0.0f32
        ),
        hcomb_gated_spec!(
            "hyper_combine_gated_f16",
            "hyper_combine_gated_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        hcomb_gated_spec!(
            "hyper_combine_gated_bf16",
            "hyper_combine_gated_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        hsilu_spec!("hyper_silu_div_f32", "hyper_silu_div_f_f32", f32, 0.0f32),
        hsilu_spec!(
            "hyper_silu_div_f16",
            "hyper_silu_div_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        hsilu_spec!(
            "hyper_silu_div_bf16",
            "hyper_silu_div_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        hsplit_spec!(
            "hyper_split_silu_inj_f32",
            "hyper_split_silu_inj_f_f32",
            f32,
            0.0f32
        ),
        hsplit_spec!(
            "hyper_split_silu_inj_f16",
            "hyper_split_silu_inj_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        hsplit_spec!(
            "hyper_split_silu_inj_bf16",
            "hyper_split_silu_inj_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        hrms_spec!("hyper_rms_norm_f32", "hyper_rms_norm_f_f32", f32, 0.0f32),
        hrms_spec!(
            "hyper_rms_norm_f16",
            "hyper_rms_norm_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        hrms_spec!(
            "hyper_rms_norm_bf16",
            "hyper_rms_norm_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        Spec {
            artifact: "moe_route_f32",
            entry: "moe_route_f32_dsl",
            launch: |c| {
                let _ = moe_route_run::<R>(c, &[0.0f32; 8], 1, 8, 2, true);
            },
        },
        Spec {
            artifact: "moe_bin_count_prefix_u32",
            entry: "moe_bin_count_prefix",
            launch: |c| {
                let _ = moe_bin_count_prefix_run::<R>(c, &[0u32, 1, 0, 2], 8);
            },
        },
        Spec {
            artifact: "moe_bin_scatter_u32",
            entry: "moe_bin_scatter",
            launch: |c| {
                let _ = moe_bin_scatter_run::<R>(
                    c,
                    &[0u32, 1, 0, 2],
                    &[0u32, 2, 3, 4, 4, 4, 4, 4],
                    2,
                    8,
                );
            },
        },
        moe_swiglu_spec!(
            "moe_swiglu_merged_f32",
            "moe_swiglu_merged_f_f32",
            f32,
            0.0f32
        ),
        moe_swiglu_spec!(
            "moe_swiglu_merged_f16",
            "moe_swiglu_merged_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        moe_swiglu_spec!(
            "moe_swiglu_merged_bf16",
            "moe_swiglu_merged_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        moe_combine_spec!(
            "moe_weighted_combine_f32",
            "moe_weighted_combine_f_f32",
            f32,
            0.0f32
        ),
        moe_combine_spec!(
            "moe_weighted_combine_f16",
            "moe_weighted_combine_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        moe_combine_spec!(
            "moe_weighted_combine_bf16",
            "moe_weighted_combine_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        qkrope_spec!(
            "qk_norm_partial_rope_f32",
            "qk_norm_partial_rope_f_f32",
            f32,
            0.0f32
        ),
        qkrope_spec!(
            "qk_norm_partial_rope_f16",
            "qk_norm_partial_rope_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        qkrope_spec!(
            "qk_norm_partial_rope_bf16",
            "qk_norm_partial_rope_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        gdn_mix_spec!(
            "gdn_decode_mixer_128_f32",
            "gdn_decode_mixer_128_f_f32",
            f32
        ),
        gdn_mix_spec!(
            "gdn_decode_mixer_128_f16",
            "gdn_decode_mixer_128_f_",
            half::f16
        ),
        gdn_mix_spec!(
            "gdn_decode_mixer_128_bf16",
            "gdn_decode_mixer_128_f_",
            half::bf16
        ),
    ]
}

#[allow(dead_code)]
fn dflash2_qsa_specs<R: Runtime>() -> Vec<Spec<R>> {
    use hanzo_kernel::dflash2_qsa::{
        dflash2_block_conv_run, dflash2_greedy_walk_run, dflash2_topk_run, gdn_scan_trail_io_run,
        qsa_gather_paged_kv_fp8_run, qsa_gather_paged_kv_run, qsa_index_score_run,
        qsa_sparse_prefill_run, qsa_topk_expand_run,
    };

    macro_rules! bconv_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = dflash2_block_conv_run::<$ty, R>(
                        c, &[$z; 32], &[$z; 16], &[$z; 32], &[$z; 32], 4, 8, 2, 4, 0, true,
                    );
                },
            }
        };
    }

    macro_rules! topk_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = dflash2_topk_run::<$ty, R>(c, &[$z; 64], 1, 64, 4);
                },
            }
        };
    }

    macro_rules! walk_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = dflash2_greedy_walk_run::<$ty, R>(
                        c,
                        &[0.0f32; 8],
                        &[0u32; 8],
                        &[$z; 16],
                        &[$z; 16],
                        &[$z; 16],
                        0,
                        2,
                        4,
                        8,
                    );
                },
            }
        };
    }

    macro_rules! qsa_score_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = qsa_index_score_run::<$ty, R>(c, &[$z; 32], &[$z; 32], 1, 2, 2, 16);
                },
            }
        };
    }

    macro_rules! qsa_gather_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = qsa_gather_paged_kv_run::<$ty, R>(
                        c, &[$z; 64], &[0u32; 2], &[0u32; 2], 0, 2, 16, 2, 4,
                    );
                },
            }
        };
    }

    macro_rules! qsa_gather_fp8_spec {
        ($art:literal, $entry:literal, $ty:ty) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = qsa_gather_paged_kv_fp8_run::<$ty, R>(
                        c,
                        &[0u32; 16],
                        &[1.0f32; 1],
                        &[0u32; 2],
                        &[0u32; 2],
                        0,
                        2,
                        16,
                        2,
                        4,
                    );
                },
            }
        };
    }

    macro_rules! qsa_sparse_prefill_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = qsa_sparse_prefill_run::<$ty, R>(
                        c,
                        &[$z; 32],
                        &[$z; 64],
                        &[$z; 64],
                        &[0u32; 2],
                        &[0u32; 2],
                        1,
                        2,
                        1,
                        16,
                        4,
                        2,
                        2,
                        2,
                        0,
                        4,
                        4,
                    );
                },
            }
        };
    }

    macro_rules! gdn_trail_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr, $kd:expr, $vd:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let q = vec![$z; $kd];
                    let k = vec![$z; $kd];
                    let v = vec![$z; $vd];
                    let g = vec![0.0f32; 1];
                    let beta = vec![0.0f32; 1];
                    let st = vec![0.0f32; $kd * $vd];
                    let _ = gdn_scan_trail_io_run::<$ty, R>(
                        c, &q, &k, &v, &g, &beta, &st, 1, 1, $kd, $vd,
                    );
                },
            }
        };
    }

    vec![
        bconv_spec!(
            "dflash2_block_conv_f32",
            "dflash2_block_conv_f_f32",
            f32,
            0.0f32
        ),
        bconv_spec!(
            "dflash2_block_conv_f16",
            "dflash2_block_conv_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        bconv_spec!(
            "dflash2_block_conv_bf16",
            "dflash2_block_conv_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        topk_spec!("dflash2_topk_f32", "dflash2_topk_f_f32", f32, 0.0f32),
        topk_spec!(
            "dflash2_topk_f16",
            "dflash2_topk_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        topk_spec!(
            "dflash2_topk_bf16",
            "dflash2_topk_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        walk_spec!(
            "dflash2_greedy_walk_f32",
            "dflash2_greedy_walk_f_f32",
            f32,
            0.0f32
        ),
        walk_spec!(
            "dflash2_greedy_walk_f16",
            "dflash2_greedy_walk_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        walk_spec!(
            "dflash2_greedy_walk_bf16",
            "dflash2_greedy_walk_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        qsa_score_spec!("qsa_index_score_f32", "qsa_index_score_f_f32", f32, 0.0f32),
        qsa_score_spec!(
            "qsa_index_score_f16",
            "qsa_index_score_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        qsa_score_spec!(
            "qsa_index_score_bf16",
            "qsa_index_score_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        Spec {
            artifact: "qsa_topk_expand_f32",
            entry: "qsa_topk_expand",
            launch: |c| {
                let _ =
                    qsa_topk_expand_run::<R>(c, &[0.0f32; 16], &[16u32, 64, 2], 1, 16, 4, 4, 18);
            },
        },
        qsa_gather_spec!(
            "qsa_gather_paged_kv_f32",
            "qsa_gather_paged_kv_f_f32",
            f32,
            0.0f32
        ),
        qsa_gather_spec!(
            "qsa_gather_paged_kv_f16",
            "qsa_gather_paged_kv_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        qsa_gather_spec!(
            "qsa_gather_paged_kv_bf16",
            "qsa_gather_paged_kv_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        qsa_gather_fp8_spec!(
            "qsa_gather_paged_kv_fp8_f32",
            "qsa_gather_paged_kv_fp8_f_f32",
            f32
        ),
        qsa_gather_fp8_spec!(
            "qsa_gather_paged_kv_fp8_f16",
            "qsa_gather_paged_kv_fp8_f_",
            half::f16
        ),
        qsa_gather_fp8_spec!(
            "qsa_gather_paged_kv_fp8_bf16",
            "qsa_gather_paged_kv_fp8_f_",
            half::bf16
        ),
        qsa_sparse_prefill_spec!(
            "qsa_sparse_prefill_f32",
            "qsa_sparse_prefill_f_f32",
            f32,
            0.0f32
        ),
        qsa_sparse_prefill_spec!(
            "qsa_sparse_prefill_f16",
            "qsa_sparse_prefill_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        qsa_sparse_prefill_spec!(
            "qsa_sparse_prefill_bf16",
            "qsa_sparse_prefill_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        gdn_trail_spec!(
            "gdn_scan_trail_io_k128_v128_f32",
            "gdn_scan_trail_io_f_f32",
            f32,
            0.0f32,
            128,
            128
        ),
        gdn_trail_spec!(
            "gdn_scan_trail_io_k128_v128_f16",
            "gdn_scan_trail_io_f_",
            half::f16,
            half::f16::from_f32(0.0),
            128,
            128
        ),
        gdn_trail_spec!(
            "gdn_scan_trail_io_k128_v128_bf16",
            "gdn_scan_trail_io_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            128,
            128
        ),
        gdn_trail_spec!(
            "gdn_scan_trail_io_k64_v64_f32",
            "gdn_scan_trail_io_f_f32",
            f32,
            0.0f32,
            64,
            64
        ),
        gdn_trail_spec!(
            "gdn_scan_trail_io_k64_v64_f16",
            "gdn_scan_trail_io_f_",
            half::f16,
            half::f16::from_f32(0.0),
            64,
            64
        ),
        gdn_trail_spec!(
            "gdn_scan_trail_io_k64_v64_bf16",
            "gdn_scan_trail_io_f_",
            half::bf16,
            half::bf16::from_f32(0.0),
            64,
            64
        ),
    ]
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    all(feature = "vulkan", feature = "spirv-dump")
))]
fn ple_ngram_specs<R: Runtime>() -> Vec<Spec<R>> {
    use hanzo_kernel::ple_ngram::*;
    macro_rules! ple_gate_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = ple_gate_norm_run::<$ty, R>(
                        c,
                        &[$z; 32],
                        &[$z; 32],
                        &[$z; 16],
                        &[1.0f32; 32],
                        &[1.0f32; 32],
                        &[1.0f32; 32],
                        1,
                        2,
                        16,
                        1e-6,
                    );
                },
            }
        };
    }
    macro_rules! ple_conv_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = ple_dilated_conv_silu_add_run::<$ty, R>(
                        c, &[$z; 32], &[$z; 32], &[$z; 32], &[$z; 64], 1, 2, 16, 2, 2, true, true,
                    );
                },
            }
        };
    }
    macro_rules! ple_fp8_spec {
        ($art:literal, $entry:literal, $ty:ty, $z:expr) => {
            Spec {
                artifact: $art,
                entry: $entry,
                launch: |c| {
                    let _ = ple_fp8_gather_overlay_run::<$ty, R>(
                        c,
                        &[0u32; 4],
                        &[0u32; 16],
                        &[0xffff_ffffu32; 4],
                        &[0u32; 4],
                        &[$z; 64],
                        16,
                        1.0,
                        1,
                        true,
                    );
                },
            }
        };
    }
    vec![
        Spec {
            artifact: "ple_ngram_hash_u32",
            entry: "ple_ngram_hash",
            launch: |c| {
                let _ = ple_ngram_hash_run::<R>(
                    c,
                    &[1u32, 2, 3, 4],
                    &[3u32, 5, 7],
                    &[0u32, 0, 0],
                    &[17u32, 19, 23, 29],
                    &[0u32, 17, 36, 59],
                    1,
                    2,
                    3,
                    2,
                    0,
                );
            },
        },
        ple_gate_spec!("ple_gate_norm_f32", "ple_gate_norm_f_f32", f32, 0.0f32),
        ple_gate_spec!(
            "ple_gate_norm_f16",
            "ple_gate_norm_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        ple_gate_spec!(
            "ple_gate_norm_bf16",
            "ple_gate_norm_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        ple_conv_spec!(
            "ple_dilated_conv_silu_add_f32",
            "ple_dilated_conv_silu_add_f_f32",
            f32,
            0.0f32
        ),
        ple_conv_spec!(
            "ple_dilated_conv_silu_add_f16",
            "ple_dilated_conv_silu_add_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        ple_conv_spec!(
            "ple_dilated_conv_silu_add_bf16",
            "ple_dilated_conv_silu_add_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        ple_fp8_spec!(
            "ple_fp8_gather_overlay_f32",
            "ple_fp8_gather_overlay_f_f32",
            f32,
            0.0f32
        ),
        ple_fp8_spec!(
            "ple_fp8_gather_overlay_f16",
            "ple_fp8_gather_overlay_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        ple_fp8_spec!(
            "ple_fp8_gather_overlay_bf16",
            "ple_fp8_gather_overlay_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
    ]
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "rocm",
    all(feature = "vulkan", feature = "spirv-dump")
))]
fn moe_grouped_specs<R: Runtime>() -> Vec<Spec<R>> {
    use hanzo_kernel::moe_grouped::*;
    macro_rules! afq_gu_spec {
        ($art:literal, $ent:literal, $ty:ty, $zero:expr) => {
            Spec {
                artifact: $art,
                entry: $ent,
                launch: |c| {
                    let _ = moe_afq_gate_up_silu_run_as::<$ty, R>(
                        c,
                        &vec![$zero; 2 * 64],
                        &vec![0u32; 2 * 4 * 8],
                        &vec![$zero; 2 * 4 * 2],
                        &vec![$zero; 2 * 4 * 2],
                        &vec![0u32; 2 * 4 * 8],
                        &vec![$zero; 2 * 4 * 2],
                        &vec![$zero; 2 * 4 * 2],
                        &[0u32, 2, 2],
                        &[0u32, 0, 0, 1],
                        2,
                        4,
                        64,
                        2,
                        1,
                        32,
                        4,
                        0,
                    );
                },
            }
        };
    }
    macro_rules! afq_down_spec {
        ($art:literal, $ent:literal, $ty:ty, $zero:expr) => {
            Spec {
                artifact: $art,
                entry: $ent,
                launch: |c| {
                    let _ = moe_afq_down_weighted_run_as::<$ty, R>(
                        c,
                        &vec![$zero; 2 * 64],
                        &vec![0u32; 2 * 4 * 8],
                        &vec![$zero; 2 * 4 * 2],
                        &vec![$zero; 2 * 4 * 2],
                        &[0u32, 1],
                        &[1.0f32, 1.0f32],
                        &vec![$zero; 2 * 4],
                        2,
                        4,
                        64,
                        1,
                        32,
                        4,
                        true,
                    );
                },
            }
        };
    }
    macro_rules! afq_proj_spec {
        ($art:literal, $ent:literal, $ty:ty, $zero:expr) => {
            Spec {
                artifact: $art,
                entry: $ent,
                launch: |c| {
                    let _ = moe_afq_grouped_proj_run_as::<$ty, R>(
                        c,
                        &vec![$zero; 2 * 64],
                        &vec![0u32; 2 * 4 * 8],
                        &vec![$zero; 2 * 4 * 2],
                        &vec![$zero; 2 * 4 * 2],
                        &[0u32, 2, 2],
                        &[0u32, 0, 0, 1],
                        2,
                        4,
                        64,
                        2,
                        1,
                        32,
                        4,
                        false,
                    );
                },
            }
        };
    }
    macro_rules! pq2_moe_spec {
        ($art:literal, $ent:literal, $ty:ty, $zero:expr) => {
            Spec {
                artifact: $art,
                entry: $ent,
                launch: |c| {
                    let _ = moe_grouped_pq2_0_run_as::<$ty, R>(
                        c,
                        &vec![0u32; 2 * 4 * 9],
                        &vec![$zero; 2 * 128],
                        &[0u32, 2, 2],
                        &[0u32, 0, 0, 1],
                        2,
                        4,
                        128,
                        2,
                        1,
                        false,
                    );
                },
            }
        };
    }
    macro_rules! q4k_moe_spec {
        ($art:literal, $ent:literal, $ty:ty, $zero:expr) => {
            Spec {
                artifact: $art,
                entry: $ent,
                launch: |c| {
                    let _ = moe_grouped_q4k_run_as::<$ty, R>(
                        c,
                        &vec![0u32; 2 * 4 * 36],
                        &vec![$zero; 2 * 256],
                        &[0u32, 2, 2],
                        &[0u32, 0, 0, 1],
                        2,
                        4,
                        256,
                        2,
                        1,
                        false,
                    );
                },
            }
        };
    }
    macro_rules! mxfp4_moe_spec {
        ($art:literal, $ent:literal, $ty:ty, $zero:expr) => {
            Spec {
                artifact: $art,
                entry: $ent,
                launch: |c| {
                    let _ = moe_mxfp4_grouped_proj_run_as::<$ty, R>(
                        c,
                        &vec![0u32; 2 * 4 * 8],
                        &vec![0x7f7f_7f7fu32; 2 * 4],
                        &vec![$zero; 2 * 64],
                        &[0u32, 2, 2],
                        &[0u32, 0, 0, 1],
                        2,
                        4,
                        64,
                        2,
                        1,
                        false,
                    );
                },
            }
        };
    }
    vec![
        afq_gu_spec!(
            "moe_afq_gate_up_silu_f32",
            "moe_afq_gate_up_silu_f_f32",
            f32,
            0.0f32
        ),
        afq_gu_spec!(
            "moe_afq_gate_up_silu_f16",
            "moe_afq_gate_up_silu_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        afq_gu_spec!(
            "moe_afq_gate_up_silu_bf16",
            "moe_afq_gate_up_silu_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        afq_down_spec!(
            "moe_afq_down_weighted_f32",
            "moe_afq_down_weighted_f_f32",
            f32,
            0.0f32
        ),
        afq_down_spec!(
            "moe_afq_down_weighted_f16",
            "moe_afq_down_weighted_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        afq_down_spec!(
            "moe_afq_down_weighted_bf16",
            "moe_afq_down_weighted_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        afq_proj_spec!(
            "moe_afq_grouped_proj_f32",
            "moe_afq_grouped_proj_f_f32",
            f32,
            0.0f32
        ),
        afq_proj_spec!(
            "moe_afq_grouped_proj_f16",
            "moe_afq_grouped_proj_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        afq_proj_spec!(
            "moe_afq_grouped_proj_bf16",
            "moe_afq_grouped_proj_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        pq2_moe_spec!(
            "moe_grouped_pq2_0_f32",
            "moe_grouped_pq2_0_f_f32",
            f32,
            0.0f32
        ),
        pq2_moe_spec!(
            "moe_grouped_pq2_0_f16",
            "moe_grouped_pq2_0_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        pq2_moe_spec!(
            "moe_grouped_pq2_0_bf16",
            "moe_grouped_pq2_0_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        q4k_moe_spec!("moe_grouped_q4k_f32", "moe_grouped_q4k_f_f32", f32, 0.0f32),
        q4k_moe_spec!(
            "moe_grouped_q4k_f16",
            "moe_grouped_q4k_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        q4k_moe_spec!(
            "moe_grouped_q4k_bf16",
            "moe_grouped_q4k_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
        mxfp4_moe_spec!(
            "moe_mxfp4_grouped_proj_f32",
            "moe_mxfp4_grouped_proj_f_f32",
            f32,
            0.0f32
        ),
        mxfp4_moe_spec!(
            "moe_mxfp4_grouped_proj_f16",
            "moe_mxfp4_grouped_proj_f_",
            half::f16,
            half::f16::from_f32(0.0)
        ),
        mxfp4_moe_spec!(
            "moe_mxfp4_grouped_proj_bf16",
            "moe_mxfp4_grouped_proj_f_",
            half::bf16,
            half::bf16::from_f32(0.0)
        ),
    ]
}

#[cfg(any(feature = "metal", feature = "cuda", feature = "rocm", feature = "wgpu"))]
fn write_or_check(dir: &Path, check: bool, ext: &str, items: &[(&str, String)]) -> bool {
    let mut ok = true;
    for (stem, raw_src) in items {
        let src = raw_src.replace("\r\n", "\n");
        let path = dir.join(format!("{stem}.{ext}"));
        if check {
            match std::fs::read_to_string(&path) {
                Ok(cur) if cur.replace("\r\n", "\n") == src => {
                    eprintln!("ok     {}", path.display())
                }
                Ok(cur) => {
                    let cur = cur.replace("\r\n", "\n");
                    ok = false;
                    let first = cur
                        .lines()
                        .zip(src.lines())
                        .position(|(a, b)| a != b)
                        .unwrap_or(cur.lines().count().min(src.lines().count()));
                    eprintln!(
                        "DRIFT  {} (first differing line {}; committed {} lines, generated {} lines)",
                        path.display(),
                        first + 1,
                        cur.lines().count(),
                        src.lines().count()
                    );
                }
                Err(e) => {
                    ok = false;
                    eprintln!("MISSING {}: {e}", path.display());
                }
            }
        } else {
            std::fs::create_dir_all(dir).expect("create out dir");
            std::fs::write(&path, &src).expect("write artifact");
            eprintln!("wrote  {}", path.display());
        }
    }
    ok
}

/// Rewrite every `OpEntryPoint` (opcode 15) in a little-endian SPIR-V module to `"main"`, so
/// `hanzo-ml`'s `VulkanDevice::pipeline` can bind it directly via `c"main"` without external
/// `spirv-dis`/`spirv-as` tools.
#[cfg(all(feature = "vulkan", feature = "spirv-dump"))]
fn rename_spv_entry_to_main(bytes: &[u8]) -> Vec<u8> {
    assert!(
        bytes.len() >= 20 && bytes.len() % 4 == 0,
        "invalid SPIR-V byte length"
    );
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(words[0], 0x0723_0203, "invalid SPIR-V magic");

    let mut out: Vec<u32> = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    let mut i = 5usize;
    let mut renamed = 0usize;
    while i < words.len() {
        let header = words[i];
        let wc = (header >> 16) as usize;
        let op = (header & 0xffff) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "corrupt SPIR-V instruction at word {i}"
        );
        if op == 15 {
            // OpEntryPoint: [header, ExecModel, EntryPointId, Name (null-term literal), Interface...]
            assert!(wc >= 4, "truncated OpEntryPoint");
            let mut name_words = 0usize;
            while 3 + name_words < wc {
                let w = words[i + 3 + name_words].to_le_bytes();
                name_words += 1;
                if w.contains(&0) {
                    break;
                }
            }
            let iface = &words[i + 3 + name_words..i + wc];
            // "main\0" packed into 2 little-endian u32 words: [b"main", 0].
            let new_wc = 3 + 2 + iface.len();
            out.push(((new_wc as u32) << 16) | 15u32);
            out.push(words[i + 1]);
            out.push(words[i + 2]);
            out.push(u32::from_le_bytes(*b"main"));
            out.push(0u32);
            out.extend_from_slice(iface);
            renamed += 1;
        } else {
            out.extend_from_slice(&words[i..i + wc]);
        }
        i += wc;
    }
    assert_eq!(
        renamed, 1,
        "expected exactly 1 OpEntryPoint in SPIR-V module, got {renamed}"
    );
    let mut out_bytes = Vec::with_capacity(out.len() * 4);
    for w in out {
        out_bytes.extend_from_slice(&w.to_le_bytes());
    }
    out_bytes
}

/// Structural SPIR-V fingerprint: `(byte_len, entry_name, opcode_counts)`.
/// CubeCL's SPIR-V emitter iterates Rust `HashSet`/`HashMap` for capabilities and shared-memory
/// offsets, so two runs on the same IR can permute header/offset order while keeping exact size,
/// entry point, and instruction opcode counts.
#[cfg(all(feature = "vulkan", feature = "spirv-dump"))]
fn spv_fingerprint(
    bytes: &[u8],
) -> Option<(usize, String, std::collections::BTreeMap<u16, usize>)> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != 0x0723_0203 {
        return None;
    }
    let mut counts = std::collections::BTreeMap::new();
    let mut entry = String::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            return None;
        }
        *counts.entry(op).or_insert(0) += 1;
        if op == 15 && wc >= 4 {
            let mut raw = Vec::new();
            for &w in &words[i + 3..i + wc] {
                let bs = w.to_le_bytes();
                if let Some(pos) = bs.iter().position(|&b| b == 0) {
                    raw.extend_from_slice(&bs[..pos]);
                    break;
                }
                raw.extend_from_slice(&bs);
            }
            entry = String::from_utf8_lossy(&raw).into_owned();
        }
        i += wc;
    }
    Some((bytes.len(), entry, counts))
}

#[cfg(all(feature = "vulkan", feature = "spirv-dump"))]
fn write_or_check_spv(dir: &Path, check: bool, items: &[(String, Vec<u8>)]) -> bool {
    let mut ok = true;
    for (stem, bytes) in items {
        let path = dir.join(format!("{stem}.spv"));
        if check {
            match std::fs::read(&path) {
                Ok(cur) => {
                    let cur_fp = spv_fingerprint(&cur);
                    let gen_fp = spv_fingerprint(bytes);
                    if cur_fp.is_some() && cur_fp == gen_fp {
                        eprintln!("ok     {} ({} bytes)", path.display(), cur.len());
                    } else {
                        ok = false;
                        eprintln!(
                            "DRIFT  {} (committed {} bytes, generated {} bytes)",
                            path.display(),
                            cur.len(),
                            bytes.len()
                        );
                    }
                }
                Err(e) => {
                    ok = false;
                    eprintln!("MISSING {}: {e}", path.display());
                }
            }
        } else {
            std::fs::create_dir_all(dir).expect("create out dir");
            std::fs::write(&path, bytes).expect("write artifact");
            eprintln!("wrote  {} ({} bytes)", path.display(), bytes.len());
        }
    }
    ok
}

#[cfg(feature = "rocm")]
fn grouped_q4k_fixture<R: Runtime>(client: &ComputeClient<R>) {
    use half::f16;
    use hanzo_kernel::grouped_q4k::moe_grouped_q4k_gfx1201;

    // Two expert tiles with an output-column tail and a one-slot tail.
    let (n, k, slots) = (5usize, 256usize, 9usize);
    let mut weights = Vec::new();
    for _ in 0..2 * n {
        weights.extend([0x0000_3c00u32, 0x0101_0101, 0, 0x0101_0101]);
        weights.extend([0x1111_1111u32; 32]);
    }
    let xq: Vec<u32> = (0..slots)
        .flat_map(|slot| {
            std::iter::repeat_n(if slot % 2 == 0 { 0x0101_0101 } else { u32::MAX }, k / 4)
        })
        .collect();
    let xd = vec![f16::ONE; slots * k / 32];
    let output = client.create_from_slice(f16::as_bytes(&vec![f16::ZERO; slots * n]));
    let upload_u32 = |data: &[u32]| client.create_from_slice(u32::as_bytes(data));
    let upload_i32 = |data: &[i32]| client.create_from_slice(i32::as_bytes(data));
    unsafe {
        moe_grouped_q4k_gfx1201::launch_unchecked::<R>(
            client,
            Grid::Static(2 * n.div_ceil(4) as u32, 1, 1),
            Block::new_1d(128),
            ArrayArg::from_raw_parts(upload_u32(&weights), weights.len() / 4),
            ArrayArg::from_raw_parts(upload_u32(&xq), xq.len() / 4),
            ArrayArg::from_raw_parts(client.create_from_slice(f16::as_bytes(&xd)), xd.len()),
            ArrayArg::from_raw_parts(upload_i32(&[8, 0, 2, 4, 6, 1, 3, 5, 7]), slots),
            ArrayArg::from_raw_parts(upload_i32(&[0, 1]), 2),
            ArrayArg::from_raw_parts(upload_i32(&[0, 5]), 2),
            ArrayArg::from_raw_parts(upload_i32(&[5, 4]), 2),
            ArrayArg::from_raw_parts(upload_i32(&[2]), 1),
            ArrayArg::from_raw_parts(upload_u32(&[n as u32, k as u32, n.div_ceil(4) as u32]), 3),
            ArrayArg::from_raw_parts(output.clone(), slots * n),
        );
    }
    let bytes = client.read_one_unchecked(output);
    for (slot, values) in f16::from_bytes(&bytes).chunks_exact(n).enumerate() {
        let expected = f16::from_f32(if slot % 2 == 0 { k as f32 } else { -(k as f32) });
        assert!(
            values.iter().all(|value| *value == expected),
            "grouped Q4_K slot {slot}"
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut target = None;
    let mut dir: Option<(PathBuf, bool)> = None;
    let mut only = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--target" => target = it.next().cloned(),
            "--out" => dir = it.next().map(|d| (PathBuf::from(d), false)),
            "--check" => dir = it.next().map(|d| (PathBuf::from(d), true)),
            "--only" => only = Some(it.next().unwrap_or_else(|| usage()).as_str()),
            _ => usage(),
        }
    }
    let (Some(target), Some((dir, check))) = (target, dir) else {
        usage()
    };
    if only.is_some() && target != "rocm" {
        usage();
    }

    // Must be set before the first client exists: cubecl reads its config once.
    let log = std::env::temp_dir().join(format!("hanzo-kernel-gen-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&log);
    std::env::set_var("CUBECL_DEBUG_LOG", &log);

    let ok = match target.as_str() {
        #[cfg(feature = "metal")]
        "metal" => {
            use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
            let client = WgpuRuntime::client(&WgpuDevice::default());
            let name = WgpuRuntime::name(&client);
            if !name.contains("msl") {
                eprintln!("runtime is `{name}`, not wgpu<msl>: refusing to write Metal artifacts");
                std::process::exit(1);
            }
            let specs = metal_specs();
            let got = capture(&client, &specs, &log).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            let items: Vec<(&str, String)> = got
                .into_iter()
                .map(|(i, s)| (specs[i].artifact, s))
                .collect();
            write_or_check(&dir, check, "metal", &items)
        }
        #[cfg(feature = "cuda")]
        "cuda" => {
            use cubecl::cuda::{CudaDevice, CudaRuntime};
            let client = CudaRuntime::client(&CudaDevice::new(0));
            let mut specs = ternary_specs::<CudaRuntime>();
            specs.extend(gdn_and_flash_prod_specs::<CudaRuntime>(false));
            specs.extend(zen6_specs::<CudaRuntime>());
            specs.extend(dflash2_qsa_specs::<CudaRuntime>());
            specs.extend(ple_ngram_specs::<CudaRuntime>());
            specs.extend(moe_grouped_specs::<CudaRuntime>());
            let got = capture(&client, &specs, &log).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            let items: Vec<(&str, String)> = got
                .into_iter()
                .map(|(i, s)| (specs[i].artifact, s))
                .collect();
            write_or_check(&dir, check, "cu", &items)
        }
        #[cfg(feature = "rocm")]
        "rocm" => {
            use hanzo_cubecl_hip::{AmdDevice, HipRuntime};
            let client = HipRuntime::client(&AmdDevice::default());
            let mut specs = ternary_specs::<HipRuntime>();
            specs.extend(gdn_and_flash_prod_specs::<HipRuntime>(false));
            specs.extend(zen6_specs::<HipRuntime>());
            specs.extend(dflash2_qsa_specs::<HipRuntime>());
            specs.extend(ple_ngram_specs::<HipRuntime>());
            specs.extend(moe_grouped_specs::<HipRuntime>());
            specs.push(Spec {
                artifact: "moe_grouped_q4k_gfx1201",
                entry: "moe_grouped_q4k_gfx1201",
                launch: grouped_q4k_fixture::<HipRuntime>,
            });
            if let Some(artifact) = only {
                specs.retain(|spec| spec.artifact == artifact);
                if specs.is_empty() {
                    eprintln!("unknown ROCm artifact: {artifact}");
                    std::process::exit(2);
                }
            }
            let got = capture(&client, &specs, &log).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            let items: Vec<(&str, String)> = got
                .into_iter()
                .map(|(i, s)| (specs[i].artifact, s))
                .collect();
            write_or_check(&dir, check, "hip", &items)
        }
        #[cfg(all(feature = "vulkan", feature = "spirv-dump"))]
        "vulkan" => {
            use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
            let spv_tmp =
                std::env::temp_dir().join(format!("hanzo-kernel-gen-spv-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&spv_tmp);
            std::fs::create_dir_all(&spv_tmp).expect("create spv temp dir");
            std::env::set_var("CUBECL_DEBUG_SPIRV", &spv_tmp);

            let client = WgpuRuntime::client(&WgpuDevice::default());
            let name = WgpuRuntime::name(&client);
            if !name.contains("spirv") {
                eprintln!("runtime is `{name}`, not wgpu<spirv>: refusing to write Vulkan SPIR-V");
                std::process::exit(1);
            }
            let hw_plane = client.properties().hardware.plane_size_max;
            let force_p64 = std::env::var_os("ML_KERNEL_GEN_P64")
                .or_else(|| std::env::var_os("HANZO_KERNEL_GEN_P64"))
                .is_some();
            let plane = if force_p64 { 64 } else { hw_plane };
            let mut all_specs = ternary_specs::<WgpuRuntime>();
            all_specs.extend(gdn_and_flash_prod_specs::<WgpuRuntime>(false));
            all_specs.extend(zen6_specs::<WgpuRuntime>());
            all_specs.extend(dflash2_qsa_specs::<WgpuRuntime>());
            all_specs.extend(ple_ngram_specs::<WgpuRuntime>());
            all_specs.extend(moe_grouped_specs::<WgpuRuntime>());
            let specs: Vec<_> = all_specs
                .into_iter()
                .filter(|s| {
                    let is_zen6_vk = (s.artifact.ends_with("_f32") || s.artifact.ends_with("_u32"))
                        && (s.artifact.starts_with("mul_sigmoid_")
                            || s.artifact.starts_with("hyper_")
                            || s.artifact.starts_with("moe_route_")
                            || s.artifact.starts_with("moe_bin_")
                            || s.artifact.starts_with("moe_swiglu_")
                            || s.artifact.starts_with("moe_weighted_")
                            || s.artifact.starts_with("moe_afq_")
                            || s.artifact.starts_with("moe_grouped_")
                            || s.artifact.starts_with("moe_mxfp4_")
                            || s.artifact.starts_with("qk_norm_partial_rope_")
                            || s.artifact.starts_with("gdn_decode_mixer_128_")
                            || s.artifact.starts_with("dflash2_")
                            || s.artifact.starts_with("qsa_")
                            || s.artifact.starts_with("gdn_scan_trail_io_")
                            || s.artifact.starts_with("ple_"));
                    if force_p64 && hw_plane != 64 {
                        return (s.artifact.ends_with("_f32")
                            && (s.artifact.starts_with("flash_attn_paged_split_kv_")
                                || s.artifact.starts_with("flash_attn_split_kv_")))
                            || is_zen6_vk;
                    }
                    // Emit f32 ternary + GDN + paged/split-KV FlashAttention + FWHT + Qwen4/Zen7 kernels.
                    is_zen6_vk
                        || (s.artifact.ends_with("_f32")
                            && (plane == 32
                                || s.artifact.starts_with("matvec_")
                                || s.artifact.starts_with("matmul_")
                                || s.artifact.starts_with("gdn_")
                                || s.artifact.starts_with("flash_attn_paged_")
                                || s.artifact.starts_with("flash_attn_split_kv_")
                                || s.artifact.starts_with("fwht_")))
                })
                .collect();
            let mut items: Vec<(String, Vec<u8>)> = Vec::with_capacity(specs.len());
            for spec in &specs {
                for ent in std::fs::read_dir(&spv_tmp)
                    .expect("read spv temp dir")
                    .flatten()
                {
                    let _ = std::fs::remove_file(ent.path());
                }
                (spec.launch)(&client);
                let spvs: Vec<PathBuf> = std::fs::read_dir(&spv_tmp)
                    .expect("read spv temp dir")
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("spv"))
                    .collect();
                if spvs.len() != 1 {
                    eprintln!(
                        "vulkan kernel-gen: expected 1 .spv for `{}`, found {}",
                        spec.artifact,
                        spvs.len()
                    );
                    std::process::exit(1);
                }
                let raw = std::fs::read(&spvs[0]).expect("read dumped spv");
                let bytes = rename_spv_entry_to_main(&raw);
                let stem = if plane == 64 {
                    format!("{}_p64", spec.artifact)
                } else {
                    spec.artifact.to_string()
                };
                items.push((stem, bytes));
            }
            let _ = std::fs::remove_dir_all(&spv_tmp);
            write_or_check_spv(&dir, check, &items)
        }
        #[cfg(feature = "wgpu")]
        "wgpu" | "wgsl" | "dx12" | "webgpu" => {
            use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
            let client = WgpuRuntime::client(&WgpuDevice::default());
            let name = WgpuRuntime::name(&client);
            if !name.contains("wgsl") {
                eprintln!(
                    "runtime is `{name}`, not wgpu<wgsl>: build with `--no-default-features --features wgpu` (without metal/vulkan) to emit portable WGSL for DX12/WebGPU"
                );
                std::process::exit(1);
            }
            let mut specs = ternary_specs::<WgpuRuntime>();
            specs.retain(|s| s.artifact.ends_with("_f32"));
            let got = capture(&client, &specs, &log).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            let items: Vec<(&str, String)> = got
                .into_iter()
                .map(|(i, s)| (specs[i].artifact, s))
                .collect();
            write_or_check(&dir, check, "wgsl", &items)
        }
        t => {
            eprintln!("target `{t}` not built in (enable its cargo feature) or not supported yet");
            std::process::exit(2);
        }
    };
    let _ = std::fs::remove_file(&log);
    std::process::exit(if ok { 0 } else { 1 });
}
