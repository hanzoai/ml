use crate::kernels::quantized::GgmlDType;
use crate::metal::{Buffer, ComputeCommandEncoder, Device};
use crate::source::Source;
use crate::utils::{EncoderProvider, Output};
use crate::{debug_group, set_params, Kernels, MetalKernelError};
use objc2_metal::MTLSize;

/// Native activation/output dtype supported by the tiled `PQ2_0` / `PTQ1_0` Metal prefill GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryPrefillDType {
    F32,
    F16,
    BF16,
}

/// Select the optimal `BM` tile height (`16`, `32`, or `64`) for a `PQ2_0` / `PTQ1_0` prefill GEMM.
///
/// Small token counts (`m <= 24`, or `m <= 48` on narrow weights) use `BM = 16` / `32` to keep all
/// Apple Silicon GPU cores saturated; larger prefills (`m > 48`) use `BM = 64` to maximize weight
/// reuse across `64 x 64` tiles.
pub fn pq2_prefill_tile_bm(m: usize, n: usize) -> usize {
    if m <= 24 {
        16
    } else if m <= 96 || n < 2048 {
        32
    } else {
        64
    }
}

/// Choose an L2-friendly tile swizzle log (`0`, `1`, or `2`) for the `(tiles_m, tiles_n)` grid.
pub fn pq2_prefill_swizzle_log(tiles_m: usize, tiles_n: usize) -> u32 {
    if tiles_m >= 4 && tiles_n >= 4 {
        2
    } else if tiles_m >= 2 && tiles_n >= 2 {
        1
    } else {
        0
    }
}

/// Resolve the Metal kernel entry point name for `(dtype, bm, act_dtype)`.
pub fn pq2_prefill_kernel_name(
    dtype: GgmlDType,
    bm: usize,
    act_dtype: TernaryPrefillDType,
) -> Result<&'static str, MetalKernelError> {
    let name = match (dtype, bm, act_dtype) {
        (GgmlDType::PQ2_0, 16, TernaryPrefillDType::F32) => "pq2_0_prefill_mm_16x64x32_f32",
        (GgmlDType::PQ2_0, 32, TernaryPrefillDType::F32) => "pq2_0_prefill_mm_32x64x32_f32",
        (GgmlDType::PQ2_0, 64, TernaryPrefillDType::F32) => "pq2_0_prefill_mm_64x64x32_f32",
        (GgmlDType::PQ2_0, 16, TernaryPrefillDType::F16) => "pq2_0_prefill_mm_16x64x32_f16",
        (GgmlDType::PQ2_0, 32, TernaryPrefillDType::F16) => "pq2_0_prefill_mm_32x64x32_f16",
        (GgmlDType::PQ2_0, 64, TernaryPrefillDType::F16) => "pq2_0_prefill_mm_64x64x32_f16",
        (GgmlDType::PQ2_0, 16, TernaryPrefillDType::BF16) => "pq2_0_prefill_mm_16x64x32_bf16",
        (GgmlDType::PQ2_0, 32, TernaryPrefillDType::BF16) => "pq2_0_prefill_mm_32x64x32_bf16",
        (GgmlDType::PQ2_0, 64, TernaryPrefillDType::BF16) => "pq2_0_prefill_mm_64x64x32_bf16",
        (GgmlDType::PTQ1_0, 16, TernaryPrefillDType::F32) => "ptq1_0_prefill_mm_16x64x32_f32",
        (GgmlDType::PTQ1_0, 32, TernaryPrefillDType::F32) => "ptq1_0_prefill_mm_32x64x32_f32",
        (GgmlDType::PTQ1_0, 64, TernaryPrefillDType::F32) => "ptq1_0_prefill_mm_64x64x32_f32",
        (GgmlDType::PTQ1_0, 16, TernaryPrefillDType::F16) => "ptq1_0_prefill_mm_16x64x32_f16",
        (GgmlDType::PTQ1_0, 32, TernaryPrefillDType::F16) => "ptq1_0_prefill_mm_32x64x32_f16",
        (GgmlDType::PTQ1_0, 64, TernaryPrefillDType::F16) => "ptq1_0_prefill_mm_64x64x32_f16",
        (GgmlDType::PTQ1_0, 16, TernaryPrefillDType::BF16) => "ptq1_0_prefill_mm_16x64x32_bf16",
        (GgmlDType::PTQ1_0, 32, TernaryPrefillDType::BF16) => "ptq1_0_prefill_mm_32x64x32_bf16",
        (GgmlDType::PTQ1_0, 64, TernaryPrefillDType::BF16) => "ptq1_0_prefill_mm_64x64x32_bf16",
        _ => {
            return Err(MetalKernelError::UnsupportedDTypeForOp(
                "non-PQ2_0/PTQ1_0",
                "pq2_prefill_mm",
            ))
        }
    };
    Ok(name)
}

/// Dispatch the native Steel `simdgroup_float8x8` tiled prefill GEMM for `PQ2_0` or `PTQ1_0`:
/// `dst[m, n] = src1[m, k] * src0[n, k]^T`.
///
/// Requires `k > 0 && k % 128 == 0`, `m > 0`, `n > 0`, and contiguous row-major `src1` / `dst`.
/// Returns the dispatched kernel name for telemetry/logging.
#[allow(clippy::too_many_arguments)]
pub fn call_pq2_ptq1_prefill_mm(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    act_dtype: TernaryPrefillDType,
    m: usize,
    n: usize,
    k: usize,
    src0: &Buffer,
    src0_offset: usize,
    src1: &Buffer,
    src1_offset: usize,
    dst: &Buffer,
    dst_offset: usize,
) -> Result<&'static str, MetalKernelError> {
    if m == 0 || n == 0 || k == 0 {
        return Ok("pq2_prefill_mm_noop");
    }
    let bm = pq2_prefill_tile_bm(m, n);
    let name = pq2_prefill_kernel_name(dtype, bm, act_dtype)?;
    let pipeline = kernels.load_pipeline(device, Source::Pq2Prefill, name)?;

    let tiles_m = m.div_ceil(bm);
    let tiles_n = n.div_ceil(64);
    let swizzle_log = pq2_prefill_swizzle_log(tiles_m, tiles_n);
    let swizzle_factor = 1usize << swizzle_log;
    let grid = MTLSize {
        width: tiles_n << swizzle_log,
        height: tiles_m.div_ceil(swizzle_factor),
        depth: 1,
    };
    let tg = MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };

    let m_u32 = m as u32;
    let n_u32 = n as u32;
    let k_u32 = k as u32;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "pq2_prefill {name} M={m} K={k} N={n}");
    set_params!(
        encoder,
        (
            (src0, src0_offset),
            (src1, src1_offset),
            Output::with_offset(dst, dst_offset),
            m_u32,
            n_u32,
            k_u32,
            swizzle_log
        )
    );
    encoder.dispatch_thread_groups(grid, tg);
    Ok(name)
}
