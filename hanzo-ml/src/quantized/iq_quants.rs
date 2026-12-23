// LOAD + DEQUANTIZE for the GGUF quant types ported verbatim from llama.cpp
// (ggml/src/ggml-quants.c dequantize_row_*), the Prism (Bonsai 2) ternary family
// PQ2_0/PTQ1_0, and the ROCmFPX fork ROCMFP4 types. Each block struct is a bit-for-bit
// replica of the matching block_<t> in ggml-common.h; the `quant_format!` macro
// re-asserts the byte size against the GGUF on-disk layout at compile time.
//
// These types are decode-only: from_float panics, and matmul is performed by
// dequantizing each super-block to f32 and dotting against a Q8_0-quantized lhs
// (the generic dequant->matmul path, native matmul is out of scope).
//
// MIGRATED (Cut 2): the per-type `struct + const _ assert + impl GgmlType` triple is
// now expressed via the `quant_format!` macro (quant_format.rs). The ONLY freeform
// part — the validated `dequantize_row_*` decode body — is pasted verbatim into the
// macro's `decode:` slot; `from_float`/`vec_dot`/`vec_dot_unopt`/the size assert are
// generated identically. See quant-macro-migration.md.
#![allow(clippy::all)]

use super::iq_grids::*;
use super::k_quants::{BlockQ8_0, QK_K};
use super::quant_format::quant_format;
use half::f16;

pub const QK1_0: usize = 128;
pub const QK2_0: usize = 64;
pub const QK_NVFP4: usize = 64;
pub const QK_NVFP4_SUB: usize = 16;
pub const QK_PQ2_0: usize = 128;
pub const QK_PTQ1_0: usize = 128;

const Q2_0_MAX_CODE: i32 = 3;
const PTQ1_0_MAX_CODE: i32 = 2;
const PTQ1_0_CEIL_MUL: u16 = 256;
const PTQ1_0_CEIL_ADD: u16 = 242;
const PTQ1_0_CEIL_DIV: u16 = 243;

// IQ1_S / IQ1_M codebook delta (llama.cpp ggml-common.h:1121, IQ1S_DELTA 0.125f).
const IQ1S_DELTA: f32 = 0.125;

// MXFP4 nibble -> value LUT, shared with NVFP4 (llama.cpp ggml-common.h kvalues_mxfp4).
// k_quants.rs keeps its copy private, so replicate here for the NVFP4 decoder.
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

// kmask_iq2xs = {1,2,4,8,16,32,64,128}: bit j of the per-8 sign byte (computed inline).
#[inline]
fn kmask(j: usize) -> u8 {
    1u8 << j
}

// UE4M3: unsigned, 4 exp bits (bias 7), 3 mantissa bits. Returns value*0.5 to match the
// kvalues_mxfp4 convention. Bit-for-bit replica of llama.cpp ggml-impl.h:502 ggml_ue4m3_to_fp32.
fn ue4m3_to_fp32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 0x7) as i32;
    // ldexpf(m, e) == m * 2^e; Rust f32::exp2 computes 2^x.
    let raw = if exp == 0 {
        (man as f32) * (-9f32).exp2()
    } else {
        (1.0 + man as f32 / 8.0) * ((exp - 7) as f32).exp2()
    };
    raw * 0.5
}

// ============================================================================
// 1. Q1_0 — 1 bit/weight, 128 elems/block. bit set -> +d, else -d.
//    llama.cpp dequantize_row_q1_0 (ggml-quants.c:381); block_q1_0 (ggml-common.h:178).
// ============================================================================
quant_format! {
    name: BlockQ1_0,
    dtype: Q1_0,
    block_elems: QK1_0,
    byte_size: 18,
    vec_dot: BlockQ8_0,
    vec_dot_fn: vec_dot_q1_0_q8_0,
    fields: {
        d: f16,
        qs: [u8; QK1_0 / 8],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK1_0), "dequantize_row_q1_0: {k} % {QK1_0} != 0");
        let nb = k / QK1_0;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let neg_d = -d;
            for j in 0..QK1_0 {
                let byte = xs[i].qs[j / 8];
                let bit = (byte >> (j % 8)) & 1;
                ys[i * QK1_0 + j] = if bit != 0 { d } else { neg_d };
            }
        }
    },
    encode: |xs, ys| {
        let k = xs.len();
        debug_assert!(k.is_multiple_of(QK1_0), "quantize_row_q1_0: {k} % {QK1_0} != 0");
        let nb = k / QK1_0;
        for i in 0..nb {
            let xb = &xs[i * QK1_0..(i + 1) * QK1_0];
            let mut sum_abs = 0.0f32;
            for &v in xb {
                sum_abs += v.abs();
            }
            ys[i].d = f16::from_f32(sum_abs / (QK1_0 as f32));
            ys[i].qs = [0u8; QK1_0 / 8];
            for (j, &v) in xb.iter().enumerate() {
                if v >= 0.0 {
                    ys[i].qs[j / 8] |= 1u8 << (j % 8);
                }
            }
        }
    },
}

quant_format! {
    name: BlockQ2_0,
    dtype: Q2_0,
    block_elems: QK2_0,
    byte_size: 18,
    vec_dot: BlockQ8_0,
    vec_dot_fn: vec_dot_q2_0_q8_0,
    fields: {
        d: f16,
        qs: [u8; QK2_0 / 4],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK2_0), "dequantize_row_q2_0: {k} % {QK2_0} != 0");
        let nb = k / QK2_0;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            for j in 0..QK2_0 {
                let byte = xs[i].qs[j / 4];
                let q = ((byte >> ((j % 4) * 2)) & 3) as i32;
                ys[i * QK2_0 + j] = (q - 1) as f32 * d;
            }
        }
    },
    encode: |xs, ys| {
        let k = xs.len();
        debug_assert!(k.is_multiple_of(QK2_0), "quantize_row_q2_0: {k} % {QK2_0} != 0");
        let nb = k / QK2_0;
        for i in 0..nb {
            let xb = &xs[i * QK2_0..(i + 1) * QK2_0];
            let mut amax = 0.0f32;
            for &v in xb {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            ys[i].d = f16::from_f32(amax);
            ys[i].qs = [0u8; QK2_0 / 4];
            for (j, &v) in xb.iter().enumerate() {
                let q = ((v * id).round() as i32 + 1).clamp(0, Q2_0_MAX_CODE) as u8;
                ys[i].qs[j / 4] |= q << ((j % 4) * 2);
            }
        }
    },
}

// ============================================================================
// 2. TQ2_0 — ternary 2.0625 bpw, 256 elems. value = (q&3 - 1) * d.
//    llama.cpp dequantize_row_tq2_0 (ggml-quants.c:2395); block_tq2_0 (ggml-common.h:273).
//    NOTE: field order is qs[64] THEN d.
// ============================================================================
quant_format! {
    name: BlockTQ2_0,
    dtype: TQ2_0,
    block_elems: QK_K,
    byte_size: 66,
    vec_dot: BlockQ8_0,
    fields: {
        qs: [u8; QK_K / 4],
        d: f16,
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_tq2_0: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            // qs has QK_K/4 = 64 bytes, processed in chunks of 32.
            let qslen = QK_K / 4;
            let mut j = 0usize;
            while j < qslen {
                for l in 0..4 {
                    for m in 0..32 {
                        let q = ((xs[i].qs[j + m] >> (l * 2)) & 3) as i32;
                        ys[yi] = (q - 1) as f32 * d;
                        yi += 1;
                    }
                }
                j += 32;
            }
        }
    },
}

// ============================================================================
// 3. TQ1_0 — ternary 1.6875 bpw, 256 elems. base-3 packing (5 elems / byte).
//    llama.cpp dequantize_row_tq1_0 (ggml-quants.c:2356); block_tq1_0 (ggml-common.h:265).
//    xi = ((q as u16 * 3) >> 8); value = (xi - 1) * d, with q = byte.wrapping_mul(pow3[n]).
// ============================================================================
quant_format! {
    name: BlockTQ1_0,
    dtype: TQ1_0,
    block_elems: QK_K,
    byte_size: 54,
    vec_dot: BlockQ8_0,
    fields: {
        qs: [u8; (QK_K - 4 * QK_K / 64) / 5],
        qh: [u8; QK_K / 64],
        d: f16,
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_tq1_0: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let pow3: [u8; 6] = [1, 3, 9, 27, 81, 243];
        let qslen = (QK_K - 4 * QK_K / 64) / 5; // 48
        let qhlen = QK_K / 64; // 4
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            // First loop: j in [0, qslen - qslen%32) step 32, 32 elems x 5 powers.
            let main_end = qslen - qslen % 32; // 32
            let mut j = 0usize;
            while j < main_end {
                for n in 0..5 {
                    for m in 0..32 {
                        let q = xs[i].qs[j + m].wrapping_mul(pow3[n]);
                        let xi = ((q as u16) * 3) >> 8;
                        ys[yi] = (xi as i32 - 1) as f32 * d;
                        yi += 1;
                    }
                }
                j += 32;
            }
            // Tail loop: j in [main_end, qslen) step 16, 16 elems x 5 powers.
            let mut j = main_end;
            while j < qslen {
                for n in 0..5 {
                    for m in 0..16 {
                        let q = xs[i].qs[j + m].wrapping_mul(pow3[n]);
                        let xi = ((q as u16) * 3) >> 8;
                        ys[yi] = (xi as i32 - 1) as f32 * d;
                        yi += 1;
                    }
                }
                j += 16;
            }
            // qh: 4 powers x qhlen bytes.
            for n in 0..4 {
                for j in 0..qhlen {
                    let q = xs[i].qh[j].wrapping_mul(pow3[n]);
                    let xi = ((q as u16) * 3) >> 8;
                    ys[yi] = (xi as i32 - 1) as f32 * d;
                    yi += 1;
                }
            }
        }
    },
}

// ============================================================================
// 4. NVFP4 — 4-bit microscaling float, 64 elems, 4 UE4M3 sub-scales of 16.
//    llama.cpp dequantize_row_nvfp4 (ggml-quants.c:531); block_nvfp4 (ggml-common.h:213).
// ============================================================================
quant_format! {
    name: BlockNVFP4,
    dtype: NVFP4,
    block_elems: QK_NVFP4,
    byte_size: 36,
    vec_dot: BlockQ8_0,
    fields: {
        d: [u8; QK_NVFP4 / QK_NVFP4_SUB],
        qs: [u8; QK_NVFP4 / 2],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_NVFP4), "dequantize_row_nvfp4: {k} % {QK_NVFP4} != 0");
        let nb = k / QK_NVFP4;
        let n_sub = QK_NVFP4 / QK_NVFP4_SUB; // 4
        for i in 0..nb {
            for s in 0..n_sub {
                let d = ue4m3_to_fp32(xs[i].d[s]);
                let yb = i * QK_NVFP4 + s * QK_NVFP4_SUB;
                for j in 0..QK_NVFP4_SUB / 2 {
                    let q = xs[i].qs[s * (QK_NVFP4_SUB / 2) + j];
                    let v0 = KVALUES_MXFP4[(q & 0x0F) as usize];
                    let v1 = KVALUES_MXFP4[(q >> 4) as usize];
                    ys[yb + j] = v0 as f32 * d;
                    ys[yb + j + QK_NVFP4_SUB / 2] = v1 as f32 * d;
                }
            }
        }
    },
}

// ============================================================================
// 5. IQ2_XXS — "true" 2-bit, 256 elems. Grid (uint8 bytes) + ksigns.
//    llama.cpp dequantize_row_iq2_xxs (ggml-quants.c:2416); block_iq2_xxs (ggml-common.h:371).
//    db = d * (0.5 + scale) * 0.25, scale = aux32[1] >> 28.
// ============================================================================
quant_format! {
    name: BlockIQ2xxs,
    dtype: IQ2_XXS,
    block_elems: QK_K,
    byte_size: 66,
    vec_dot: BlockQ8_0,
    fields: {
        d: f16,
        qs: [u16; QK_K / 8],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_iq2_xxs: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            for ib32 in 0..QK_K / 32 {
                // ggml memcpy's 8 bytes (2 u32) from qs+4*ib32 (uint16_t*) into aux32[2].
                // aux32[0] = u16[0]|u16[1]<<16, aux32[1] = u16[2]|u16[3]<<16.
                let q = &xs[i].qs[4 * ib32..4 * ib32 + 4];
                let aux32_0 = q[0] as u32 | ((q[1] as u32) << 16);
                let aux32_1 = q[2] as u32 | ((q[3] as u32) << 16);
                // aux8[l] (l in 0..4) = low 4 bytes of aux32_0 (little-endian).
                let aux8 = aux32_0.to_le_bytes();
                let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let entry = IQ2XXS_GRID[aux8[l] as usize];
                    let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        let g = (entry >> (8 * j)) as u8 as f32;
                        let sign = if signs & kmask(j) != 0 { -1.0 } else { 1.0 };
                        ys[yi + j] = db * g * sign;
                    }
                    yi += 8;
                }
            }
        }
    },
}

// ============================================================================
// 6. IQ2_XS — 2.3125 bpw, 256 elems. Grid (uint8) + ksigns + per-block scales.
//    llama.cpp dequantize_row_iq2_xs (ggml-quants.c:2444); block_iq2_xs (ggml-common.h:378).
//    idx = qs&511, signs = qs>>9; db = d*(0.5 + nibble)*0.25 (two nibbles per scales byte).
// ============================================================================
quant_format! {
    name: BlockIQ2xs,
    dtype: IQ2_XS,
    block_elems: QK_K,
    byte_size: 74,
    vec_dot: BlockQ8_0,
    fields: {
        d: f16,
        qs: [u16; QK_K / 8],
        scales: [u8; QK_K / 32],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_iq2_xs: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            for ib32 in 0..QK_K / 32 {
                let sc = xs[i].scales[ib32];
                let db = [
                    d * (0.5 + (sc & 0xf) as f32) * 0.25,
                    d * (0.5 + (sc >> 4) as f32) * 0.25,
                ];
                for l in 0..4 {
                    let qv = xs[i].qs[4 * ib32 + l];
                    let entry = IQ2XS_GRID[(qv & 511) as usize];
                    let signs = KSIGNS_IQ2XS[(qv >> 9) as usize];
                    let dl = db[l / 2];
                    for j in 0..8 {
                        let g = (entry >> (8 * j)) as u8 as f32;
                        let sign = if signs & kmask(j) != 0 { -1.0 } else { 1.0 };
                        ys[yi + j] = dl * g * sign;
                    }
                    yi += 8;
                }
            }
        }
    },
}

// ============================================================================
// 7. IQ2_S — 2.5625 bpw, 256 elems. Grid (uint8). Signs are the UPPER 32 bytes of qs.
//    llama.cpp dequantize_row_iq2_s (ggml-quants.c:2471); block_iq2_s (ggml-common.h:386).
//    idx = qs[l] | ((qh[ib32] << (8-2l)) & 0x300); signs = qs[QK_K/8 + ...].
// ============================================================================
quant_format! {
    name: BlockIQ2s,
    dtype: IQ2_S,
    block_elems: QK_K,
    byte_size: 82,
    vec_dot: BlockQ8_0,
    fields: {
        d: f16,
        qs: [u8; QK_K / 4],
        qh: [u8; QK_K / 32],
        scales: [u8; QK_K / 32],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_iq2_s: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            // qs pointer walks the low 32 bytes (4 per ib32); signs walks the upper 32 bytes.
            let mut qs_off = 0usize; // offset into the low half of qs
            let signs_base = QK_K / 8; // 32: start of signs within qs
            let mut signs_off = 0usize;
            for ib32 in 0..QK_K / 32 {
                let sc = xs[i].scales[ib32];
                let db = [
                    d * (0.5 + (sc & 0xf) as f32) * 0.25,
                    d * (0.5 + (sc >> 4) as f32) * 0.25,
                ];
                let qh = xs[i].qh[ib32];
                for l in 0..4 {
                    let dl = db[l / 2];
                    let idx = xs[i].qs[qs_off + l] as usize
                        | (((qh as usize) << (8 - 2 * l)) & 0x300);
                    let entry = IQ2S_GRID[idx];
                    let signs = xs[i].qs[signs_base + signs_off + l];
                    for j in 0..8 {
                        let g = (entry >> (8 * j)) as u8 as f32;
                        let sign = if signs & kmask(j) != 0 { -1.0 } else { 1.0 };
                        ys[yi + j] = dl * g * sign;
                    }
                    yi += 8;
                }
                qs_off += 4;
                signs_off += 4;
            }
        }
    },
}

// ============================================================================
// 8. IQ3_XXS — 3.0625 bpw, 256 elems. Grid is u32 (4 uint8 bytes each).
//    llama.cpp dequantize_row_iq3_xxs (ggml-quants.c:2503); block_iq3_xxs (ggml-common.h:397).
//    scales_and_signs = qs + QK_K/4; db = d*(0.5 + (aux32>>28))*0.5 (NOTE *0.5).
// ============================================================================
quant_format! {
    name: BlockIQ3xxs,
    dtype: IQ3_XXS,
    block_elems: QK_K,
    byte_size: 98,
    vec_dot: BlockQ8_0,
    fields: {
        d: f16,
        qs: [u8; 3 * QK_K / 8],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_iq3_xxs: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let scales_base = QK_K / 4; // 64: start of scales_and_signs within qs
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let mut qs_off = 0usize; // walks the grid-index half of qs (8 per ib32)
            for ib32 in 0..QK_K / 32 {
                // aux32 = u32 read from scales_and_signs + 4*ib32 (little-endian).
                let sb = scales_base + 4 * ib32;
                let aux32 = u32::from_le_bytes([
                    xs[i].qs[sb],
                    xs[i].qs[sb + 1],
                    xs[i].qs[sb + 2],
                    xs[i].qs[sb + 3],
                ]);
                let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[xs[i].qs[qs_off + 2 * l] as usize];
                    let g2 = IQ3XXS_GRID[xs[i].qs[qs_off + 2 * l + 1] as usize];
                    for j in 0..4 {
                        let v1 = (g1 >> (8 * j)) as u8 as f32;
                        let v2 = (g2 >> (8 * j)) as u8 as f32;
                        let s1 = if signs & kmask(j) != 0 { -1.0 } else { 1.0 };
                        let s2 = if signs & kmask(j + 4) != 0 { -1.0 } else { 1.0 };
                        ys[yi + j] = db * v1 * s1;
                        ys[yi + j + 4] = db * v2 * s2;
                    }
                    yi += 8;
                }
                qs_off += 8;
            }
        }
    },
}

// ============================================================================
// 9. IQ3_S — 3.3125 bpw, 256 elems. Grid is u32. Paired sub-blocks; qh extends idx bit8.
//    llama.cpp dequantize_row_iq3_s (ggml-quants.c:2535); block_iq3_s (ggml-common.h:405).
//    db = d * (1 + 2*scale)  (DIFFERENT formula).
// ============================================================================
quant_format! {
    name: BlockIQ3s,
    dtype: IQ3_S,
    block_elems: QK_K,
    byte_size: 110,
    vec_dot: BlockQ8_0,
    fields: {
        d: f16,
        qs: [u8; QK_K / 4],
        qh: [u8; QK_K / 32],
        signs: [u8; QK_K / 8],
        scales: [u8; QK_K / 64],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_iq3_s: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let mut qs_off = 0usize; // walks qs in steps of 8
            let mut signs_off = 0usize; // walks signs in steps of 4
            let mut qh_off = 0usize; // walks qh in steps of 2
            // ib32 runs 0,2,4,6; each iteration emits two 32-elem sub-blocks.
            let mut ib32 = 0usize;
            while ib32 < QK_K / 32 {
                let sc = xs[i].scales[ib32 / 2];
                let db1 = d * (1.0 + 2.0 * (sc & 0xf) as f32);
                let db2 = d * (1.0 + 2.0 * (sc >> 4) as f32);
                // First sub-block: qh[qh_off].
                let qh0 = xs[i].qh[qh_off] as usize;
                for l in 0..4 {
                    let idx1 = xs[i].qs[qs_off + 2 * l] as usize | ((qh0 << (8 - 2 * l)) & 256);
                    let idx2 = xs[i].qs[qs_off + 2 * l + 1] as usize | ((qh0 << (7 - 2 * l)) & 256);
                    let g1 = IQ3S_GRID[idx1];
                    let g2 = IQ3S_GRID[idx2];
                    let signs = xs[i].signs[signs_off + l];
                    for j in 0..4 {
                        let v1 = (g1 >> (8 * j)) as u8 as f32;
                        let v2 = (g2 >> (8 * j)) as u8 as f32;
                        let s1 = if signs & kmask(j) != 0 { -1.0 } else { 1.0 };
                        let s2 = if signs & kmask(j + 4) != 0 { -1.0 } else { 1.0 };
                        ys[yi + j] = db1 * v1 * s1;
                        ys[yi + j + 4] = db1 * v2 * s2;
                    }
                    yi += 8;
                }
                qs_off += 8;
                signs_off += 4;
                // Second sub-block: qh[qh_off + 1].
                let qh1 = xs[i].qh[qh_off + 1] as usize;
                for l in 0..4 {
                    let idx1 = xs[i].qs[qs_off + 2 * l] as usize | ((qh1 << (8 - 2 * l)) & 256);
                    let idx2 = xs[i].qs[qs_off + 2 * l + 1] as usize | ((qh1 << (7 - 2 * l)) & 256);
                    let g1 = IQ3S_GRID[idx1];
                    let g2 = IQ3S_GRID[idx2];
                    let signs = xs[i].signs[signs_off + l];
                    for j in 0..4 {
                        let v1 = (g1 >> (8 * j)) as u8 as f32;
                        let v2 = (g2 >> (8 * j)) as u8 as f32;
                        let s1 = if signs & kmask(j) != 0 { -1.0 } else { 1.0 };
                        let s2 = if signs & kmask(j + 4) != 0 { -1.0 } else { 1.0 };
                        ys[yi + j] = db2 * v1 * s1;
                        ys[yi + j + 4] = db2 * v2 * s2;
                    }
                    yi += 8;
                }
                qh_off += 2;
                qs_off += 8;
                signs_off += 4;
                ib32 += 2;
            }
        }
    },
}

// ============================================================================
// 10. IQ1_S — 1.5625 bpw, 256 elems. Grid bytes are SIGNED i8. qh is [u16;8].
//     llama.cpp dequantize_row_iq1_s (ggml-quants.c:2578); block_iq1_s (ggml-common.h:415).
//     dl = d*(2*((qh>>12)&7)+1); delta = +/-0.125 by qh&0x8000; y = dl*(grid_i8 + delta).
// ============================================================================
quant_format! {
    name: BlockIQ1s,
    dtype: IQ1_S,
    block_elems: QK_K,
    byte_size: 50,
    vec_dot: BlockQ8_0,
    fields: {
        d: f16,
        qs: [u8; QK_K / 8],
        qh: [u16; QK_K / 32],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_iq1_s: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let mut qs_off = 0usize; // walks qs in steps of 4
            for ib in 0..QK_K / 32 {
                let qh = xs[i].qh[ib];
                let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
                let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                for l in 0..4 {
                    let idx = xs[i].qs[qs_off + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                    let entry = IQ1S_GRID[idx];
                    for j in 0..8 {
                        // Grid bytes are SIGNED for IQ1_S/IQ1_M.
                        let g = (entry >> (8 * j)) as u8 as i8 as f32;
                        ys[yi + j] = dl * (g + delta);
                    }
                    yi += 8;
                }
                qs_off += 4;
            }
        }
    },
}

// ============================================================================
// 11. IQ1_M — 1.75 bpw, 256 elems. Grid bytes SIGNED (shared IQ1S_GRID). NO top-level d:
//     scale is reconstructed from 4 nibbles spread across scales[8] (as [u16;4]).
//     llama.cpp dequantize_row_iq1_m (ggml-quants.c:2603); block_iq1_m (ggml-common.h:423).
// ============================================================================
quant_format! {
    name: BlockIQ1m,
    dtype: IQ1_M,
    block_elems: QK_K,
    byte_size: 56,
    vec_dot: BlockQ8_0,
    fields: {
        qs: [u8; QK_K / 8],
        qh: [u8; QK_K / 16],
        scales: [u8; QK_K / 32],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_K), "dequantize_row_iq1_m: {k} % {QK_K} != 0");
        let nb = k / QK_K;
        let mut yi = 0usize;
        for i in 0..nb {
            // scales[8] reinterpreted as [u16;4] (little-endian).
            let sc: [u16; 4] = [
                u16::from_le_bytes([xs[i].scales[0], xs[i].scales[1]]),
                u16::from_le_bytes([xs[i].scales[2], xs[i].scales[3]]),
                u16::from_le_bytes([xs[i].scales[4], xs[i].scales[5]]),
                u16::from_le_bytes([xs[i].scales[6], xs[i].scales[7]]),
            ];
            let scale_u16 = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00f0)
                | ((sc[2] >> 4) & 0x0f00)
                | (sc[3] & 0xf000);
            let d = f16::from_bits(scale_u16).to_f32();
            let mut qs_off = 0usize; // walks qs in steps of 4
            let mut qh_off = 0usize; // walks qh in steps of 2
            for ib in 0..QK_K / 32 {
                let dl1 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) as f32 + 1.0);
                let dl2 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) as f32 + 1.0);
                let qh0 = xs[i].qh[qh_off] as usize;
                let qh1 = xs[i].qh[qh_off + 1] as usize;
                let idx = [
                    xs[i].qs[qs_off] as usize | ((qh0 << 8) & 0x700),
                    xs[i].qs[qs_off + 1] as usize | ((qh0 << 4) & 0x700),
                    xs[i].qs[qs_off + 2] as usize | ((qh1 << 8) & 0x700),
                    xs[i].qs[qs_off + 3] as usize | ((qh1 << 4) & 0x700),
                ];
                let delta = [
                    if qh0 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    if qh0 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    if qh1 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    if qh1 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                ];
                for l in 0..2 {
                    let entry = IQ1S_GRID[idx[l]];
                    for j in 0..8 {
                        let g = (entry >> (8 * j)) as u8 as i8 as f32;
                        ys[yi + j] = dl1 * (g + delta[l]);
                    }
                    yi += 8;
                }
                for l in 2..4 {
                    let entry = IQ1S_GRID[idx[l]];
                    for j in 0..8 {
                        let g = (entry >> (8 * j)) as u8 as i8 as f32;
                        ys[yi + j] = dl2 * (g + delta[l]);
                    }
                    yi += 8;
                }
                qs_off += 4;
                qh_off += 2;
            }
        }
    },
}

// ============================================================================
// 6. ROCMFP4 — 4-bit, 32 elems/block, UE4M3 half-scales.
//    ROCmFPX fork (charlie12345) types: GGML_TYPE_Q4_0_ROCMFP4 = 100 (dual-scale,
//    18 B), GGML_TYPE_Q4_0_ROCMFP4_FAST = 101 (single-scale, 17 B).
//    Codebook10: E2M1-derived, max level retuned 12 -> 10.
//    qs[j] = code(w_j) | code(w_j+16) << 4: low nibble uses e[0] (fast: e),
//    high nibble uses e[1]. No bias, no secondary scale.
// ============================================================================
pub const QK_ROCMFP4: usize = 32;

// kvalues_rocmfp4 (fork ggml-common.h Codebook10).
const KVALUES_ROCMFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10];

// HALF(e): the UE4M3 byte divided by two. 0x7f (NaN) and sign-set bytes are
// invalid per the fork's row validator and decode to zero.
fn rocmfp4_half_to_f32(e: u8) -> f32 {
    if e > 0x7e {
        return 0.0;
    }
    ue4m3_to_fp32(e)
}

quant_format! {
    name: BlockROCMFP4,
    dtype: ROCMFP4,
    block_elems: QK_ROCMFP4,
    byte_size: 18,
    vec_dot: BlockQ8_0,
    fields: {
        qs: [u8; 16],
        e: [u8; 2],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_ROCMFP4), "dequantize_row_rocmfp4: {k} % {QK_ROCMFP4} != 0");
        let nb = k / QK_ROCMFP4;
        for i in 0..nb {
            let d0 = rocmfp4_half_to_f32(xs[i].e[0]);
            let d1 = rocmfp4_half_to_f32(xs[i].e[1]);
            for j in 0..16 {
                let q = xs[i].qs[j];
                ys[i * QK_ROCMFP4 + j] = KVALUES_ROCMFP4[(q & 0x0F) as usize] as f32 * d0;
                ys[i * QK_ROCMFP4 + j + 16] = KVALUES_ROCMFP4[(q >> 4) as usize] as f32 * d1;
            }
        }
    },
}

quant_format! {
    name: BlockROCMFP4Fast,
    dtype: ROCMFP4_FAST,
    block_elems: QK_ROCMFP4,
    byte_size: 17,
    vec_dot: BlockQ8_0,
    fields: {
        qs: [u8; 16],
        e: u8,
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_ROCMFP4), "dequantize_row_rocmfp4_fast: {k} % {QK_ROCMFP4} != 0");
        let nb = k / QK_ROCMFP4;
        for i in 0..nb {
            let d = rocmfp4_half_to_f32(xs[i].e);
            for j in 0..16 {
                let q = xs[i].qs[j];
                ys[i * QK_ROCMFP4 + j] = KVALUES_ROCMFP4[(q & 0x0F) as usize] as f32 * d;
                ys[i * QK_ROCMFP4 + j + 16] = KVALUES_ROCMFP4[(q >> 4) as usize] as f32 * d;
            }
        }
    },
}

/// Compute the MSE-optimal symmetric ternary scale `d >= 0` for a 128-element block `xb`
/// with reconstruction levels `{-d, 0, +d}` (strictly ternary codes `q ∈ {0, 1, 2}` so both
/// `BlockPQ2_0` and `BlockPTQ1_0` stay bit-exact with each other and 100% compatible with
/// `BitcosMatrix::encode_from_pq2_0`).
///
/// Uses 4 closed-form Lloyd-Max iterations seeded from the BitNet-1.58 `absmean` scale, then
/// evaluates the exact `f16`-rounded scale against `f16(amax)` to guarantee strictly non-worse
/// MSE even on pathological single-spike blocks.
#[inline]
fn optimal_ternary_scale_f16(xb: &[f32]) -> (f16, f32) {
    let mut amax = 0.0f32;
    let mut asum = 0.0f32;
    for &v in xb {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
        asum += a;
    }
    if amax == 0.0 || !amax.is_finite() {
        return (f16::from_f32(0.0), 0.0);
    }
    let absmean = asum / (xb.len() as f32);
    let mut d = if absmean > 0.0 { absmean } else { amax };
    for _ in 0..4 {
        if d <= 0.0 || !d.is_finite() {
            d = amax;
            break;
        }
        let inv = 1.0 / d;
        let mut num = 0.0f32;
        let mut nnz = 0usize;
        for &v in xb {
            let q = (v * inv).round().clamp(-1.0, 1.0);
            if q != 0.0 {
                num += q * v;
                nnz += 1;
            }
        }
        if nnz == 0 || num <= 0.0 {
            d = amax;
            break;
        }
        d = num / (nnz as f32);
    }
    let mse_for = |df16: f16| -> f32 {
        let df = df16.to_f32();
        if df <= 0.0 || !df.is_finite() {
            return f32::INFINITY;
        }
        let inv = 1.0 / df;
        let mut err = 0.0f32;
        for &v in xb {
            let q = (v * inv).round().clamp(-1.0, 1.0);
            let diff = v - q * df;
            err += diff * diff;
        }
        err
    };
    let d_lloyd = f16::from_f32(d);
    let d_amax = f16::from_f32(amax);
    let best = if mse_for(d_lloyd) <= mse_for(d_amax) {
        d_lloyd
    } else {
        d_amax
    };
    let df = best.to_f32();
    let id = if df > 0.0 { 1.0 / df } else { 0.0 };
    (best, id)
}

/// Importance-weighted Lloyd-Max symmetric ternary scale `d >= 0` for a 128-element block `xb`
/// with per-channel positive importance weights `wb` (from an activation imatrix).
/// Minimizes `sum_j wb[j] * (xb[j] - q_j * d)^2` over `q_j in {-1, 0, +1}`, preserving
/// high-importance channels/experts without changing the on-disk PQ2_0 / PTQ1_0 block layout.
#[inline]
fn optimal_ternary_scale_f16_imatrix(xb: &[f32], wb: &[f32]) -> (f16, f32) {
    let mut amax = 0.0f32;
    let mut w_asum = 0.0f32;
    let mut w_sum = 0.0f32;
    for (&v, &w_raw) in xb.iter().zip(wb.iter()) {
        let w = if w_raw.is_finite() && w_raw > 0.0 { w_raw } else { 1e-6 };
        let a = v.abs();
        if a > amax {
            amax = a;
        }
        w_asum += w * a;
        w_sum += w;
    }
    if amax == 0.0 || !amax.is_finite() || w_sum <= 0.0 {
        return (f16::from_f32(0.0), 0.0);
    }
    let mut d = if w_asum > 0.0 { w_asum / w_sum } else { amax };
    for _ in 0..4 {
        if d <= 0.0 || !d.is_finite() {
            d = amax;
            break;
        }
        let inv = 1.0 / d;
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (&v, &w_raw) in xb.iter().zip(wb.iter()) {
            let w = if w_raw.is_finite() && w_raw > 0.0 { w_raw } else { 1e-6 };
            let q = (v * inv).round().clamp(-1.0, 1.0);
            if q != 0.0 {
                num += w * v * q;
                den += w * q * q;
            }
        }
        if den <= 0.0 {
            d = amax;
            break;
        }
        d = num / den;
    }
    let wmse_for = |cand: f16| -> f32 {
        let df = cand.to_f32();
        if df <= 0.0 || !df.is_finite() {
            return f32::INFINITY;
        }
        let inv = 1.0 / df;
        let mut err = 0.0f32;
        for (&v, &w_raw) in xb.iter().zip(wb.iter()) {
            let w = if w_raw.is_finite() && w_raw > 0.0 { w_raw } else { 1e-6 };
            let q = (v * inv).round().clamp(-1.0, 1.0);
            let diff = v - q * df;
            err += w * diff * diff;
        }
        err
    };
    let d_lloyd = f16::from_f32(d);
    let d_amax = f16::from_f32(amax);
    let best = if wmse_for(d_lloyd) <= wmse_for(d_amax) {
        d_lloyd
    } else {
        d_amax
    };
    let df = best.to_f32();
    let id = if df > 0.0 { 1.0 / df } else { 0.0 };
    (best, id)
}

quant_format! {
    name: BlockPQ2_0,
    dtype: PQ2_0,
    block_elems: QK_PQ2_0,
    byte_size: 34,
    vec_dot: BlockQ8_0,
    vec_dot_fn: vec_dot_pq2_0_q8_0,
    fields: {
        d: f16,
        qs: [u8; QK_PQ2_0 / 4],
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_PQ2_0), "dequantize_row_pq2_0: {k} % {QK_PQ2_0} != 0");
        let nb = k / QK_PQ2_0;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            for j in 0..QK_PQ2_0 {
                let byte = xs[i].qs[j / 4];
                let q = ((byte >> ((j % 4) * 2)) & 3) as i32;
                ys[i * QK_PQ2_0 + j] = (q - 1) as f32 * d;
            }
        }
    },
    encode: |xs, ys| {
        let k = xs.len();
        debug_assert!(k.is_multiple_of(QK_PQ2_0), "quantize_row_pq2_0: {k} % {QK_PQ2_0} != 0");
        let nb = k / QK_PQ2_0;
        for i in 0..nb {
            let xb = &xs[i * QK_PQ2_0..(i + 1) * QK_PQ2_0];
            let (d, id) = optimal_ternary_scale_f16(xb);
            ys[i].d = d;
            ys[i].qs = [0u8; QK_PQ2_0 / 4];
            for (j, &v) in xb.iter().enumerate() {
                // Clamp strictly to ternary codes {0, 1, 2} (-d, 0, +d) for Bitcos parity.
                let q = ((v * id).round() as i32 + 1).clamp(0, PTQ1_0_MAX_CODE) as u8;
                ys[i].qs[j / 4] |= q << ((j % 4) * 2);
            }
        }
    },
    encode_imatrix: |xs, ys, imatrix_weights, n_per_row| {
        let k = xs.len();
        debug_assert!(k.is_multiple_of(QK_PQ2_0), "quantize_row_pq2_0_imatrix: {k} % {QK_PQ2_0} != 0");
        debug_assert!(n_per_row.is_multiple_of(QK_PQ2_0) && imatrix_weights.len() == n_per_row);
        let blocks_per_row = n_per_row / QK_PQ2_0;
        let nb = k / QK_PQ2_0;
        for i in 0..nb {
            let xb = &xs[i * QK_PQ2_0..(i + 1) * QK_PQ2_0];
            let col_blk = i % blocks_per_row;
            let wb = &imatrix_weights[col_blk * QK_PQ2_0..(col_blk + 1) * QK_PQ2_0];
            let (d, id) = optimal_ternary_scale_f16_imatrix(xb, wb);
            ys[i].d = d;
            ys[i].qs = [0u8; QK_PQ2_0 / 4];
            for (j, &v) in xb.iter().enumerate() {
                let q = ((v * id).round() as i32 + 1).clamp(0, PTQ1_0_MAX_CODE) as u8;
                ys[i].qs[j / 4] |= q << ((j % 4) * 2);
            }
        }
    },
}

quant_format! {
    name: BlockPTQ1_0,
    dtype: PTQ1_0,
    block_elems: QK_PTQ1_0,
    byte_size: 28,
    vec_dot: BlockQ8_0,
    vec_dot_fn: vec_dot_ptq1_0_q8_0,
    fields: {
        qs: [u8; (QK_PTQ1_0 - 4 * QK_PTQ1_0 / 64) / 5],
        qh: [u8; QK_PTQ1_0 / 64],
        d: f16,
    },
    decode: |xs, ys| {
        let k = ys.len();
        debug_assert!(k.is_multiple_of(QK_PTQ1_0), "dequantize_row_ptq1_0: {k} % {QK_PTQ1_0} != 0");
        let nb = k / QK_PTQ1_0;
        let pow3: [u8; 6] = [1, 3, 9, 27, 81, 243];
        let mut yi = 0usize;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let mut j = 0usize;
            while j + 16 <= 24 {
                for n in 0..5 {
                    for m in 0..16 {
                        let q = xs[i].qs[j + m].wrapping_mul(pow3[n]);
                        let xi = ((q as u16) * 3) >> 8;
                        ys[yi] = (xi as i32 - 1) as f32 * d;
                        yi += 1;
                    }
                }
                j += 16;
            }
            while j + 8 <= 24 {
                for n in 0..5 {
                    for m in 0..8 {
                        let q = xs[i].qs[j + m].wrapping_mul(pow3[n]);
                        let xi = ((q as u16) * 3) >> 8;
                        ys[yi] = (xi as i32 - 1) as f32 * d;
                        yi += 1;
                    }
                }
                j += 8;
            }
            for n in 0..4 {
                for m in 0..2 {
                    let q = xs[i].qh[m].wrapping_mul(pow3[n]);
                    let xi = ((q as u16) * 3) >> 8;
                    ys[yi] = (xi as i32 - 1) as f32 * d;
                    yi += 1;
                }
            }
        }
    },
    encode: |xs, ys| {
        let k = xs.len();
        debug_assert!(k.is_multiple_of(QK_PTQ1_0), "quantize_row_ptq1_0: {k} % {QK_PTQ1_0} != 0");
        let nb = k / QK_PTQ1_0;
        for i in 0..nb {
            let xb = &xs[i * QK_PTQ1_0..(i + 1) * QK_PTQ1_0];
            let (d, id) = optimal_ternary_scale_f16(xb);
            ys[i].d = d;
            for m in 0..16 {
                let mut q = 0u8;
                for n in 0..5 {
                    let xi = ((xb[m + n * 16] * id).round() as i32 + 1).clamp(0, PTQ1_0_MAX_CODE) as u8;
                    q = q * 3 + xi;
                }
                ys[i].qs[m] = (((q as u16) * PTQ1_0_CEIL_MUL + PTQ1_0_CEIL_ADD) / PTQ1_0_CEIL_DIV) as u8;
            }
            for m in 0..8 {
                let mut q = 0u8;
                for n in 0..5 {
                    let xi = ((xb[80 + m + n * 8] * id).round() as i32 + 1).clamp(0, PTQ1_0_MAX_CODE) as u8;
                    q = q * 3 + xi;
                }
                ys[i].qs[16 + m] = (((q as u16) * PTQ1_0_CEIL_MUL + PTQ1_0_CEIL_ADD) / PTQ1_0_CEIL_DIV) as u8;
            }
            for h in 0..2 {
                let mut q = 0u8;
                for n in 0..4 {
                    let xi = ((xb[120 + h + n * 2] * id).round() as i32 + 1).clamp(0, PTQ1_0_MAX_CODE) as u8;
                    q = q * 3 + xi;
                }
                q *= 3;
                ys[i].qh[h] = (((q as u16) * PTQ1_0_CEIL_MUL + PTQ1_0_CEIL_ADD) / PTQ1_0_CEIL_DIV) as u8;
            }
        }
    },
}

#[inline]
pub(crate) fn vec_dot_q1_0_q8_0(n: usize, xs: &[BlockQ1_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK1_0),
        "vec_dot BlockQ1_0: {n} not divisible by {QK1_0}"
    );
    #[cfg(target_arch = "aarch64")]
    {
        return super::neon::vec_dot_q1_0_q8_0(n, xs, ys);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = crate::cpu::features::get();
        if f.avx2 && f.fma {
            return unsafe { super::avx::vec_dot_q1_0_q8_0(n, xs, ys) };
        }
    }
    #[allow(unreachable_code)]
    vec_dot_q1_0_q8_0_scalar(n, xs, ys)
}

#[inline]
pub(crate) fn vec_dot_q2_0_q8_0(n: usize, xs: &[BlockQ2_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK2_0),
        "vec_dot BlockQ2_0: {n} not divisible by {QK2_0}"
    );
    #[cfg(target_arch = "aarch64")]
    {
        return super::neon::vec_dot_q2_0_q8_0(n, xs, ys);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = crate::cpu::features::get();
        if f.avx2 && f.fma {
            return unsafe { super::avx::vec_dot_q2_0_q8_0(n, xs, ys) };
        }
    }
    #[allow(unreachable_code)]
    vec_dot_q2_0_q8_0_scalar(n, xs, ys)
}

#[inline]
pub(crate) fn vec_dot_pq2_0_q8_0(n: usize, xs: &[BlockPQ2_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_PQ2_0),
        "vec_dot BlockPQ2_0: {n} not divisible by {QK_PQ2_0}"
    );
    #[cfg(target_arch = "aarch64")]
    {
        return super::neon::vec_dot_pq2_0_q8_0(n, xs, ys);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = crate::cpu::features::get();
        if f.avx2 && f.fma {
            return unsafe { super::avx::vec_dot_pq2_0_q8_0(n, xs, ys) };
        }
    }
    #[allow(unreachable_code)]
    vec_dot_pq2_0_q8_0_scalar(n, xs, ys)
}

#[inline]
pub(crate) fn vec_dot_ptq1_0_q8_0(n: usize, xs: &[BlockPTQ1_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_PTQ1_0),
        "vec_dot BlockPTQ1_0: {n} not divisible by {QK_PTQ1_0}"
    );
    #[cfg(target_arch = "aarch64")]
    {
        return super::neon::vec_dot_ptq1_0_q8_0(n, xs, ys);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = crate::cpu::features::get();
        if f.avx2 && f.fma {
            return unsafe { super::avx::vec_dot_ptq1_0_q8_0(n, xs, ys) };
        }
    }
    #[allow(unreachable_code)]
    vec_dot_ptq1_0_q8_0_scalar(n, xs, ys)
}

pub(crate) fn vec_dot_q1_0_q8_0_scalar(n: usize, xs: &[BlockQ1_0], ys: &[BlockQ8_0]) -> f32 {
    let nb = n / QK1_0;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let x = &xs[i];
        let d0 = x.d.to_f32();
        let mut sumi = 0.0f32;
        for sub in 0..4 {
            let yb = &ys[i * 4 + sub];
            let qs_sub = &x.qs[sub * 4..sub * 4 + 4];
            let mut isum = 0i32;
            for b_idx in 0..4 {
                let byte = qs_sub[b_idx];
                let y8 = &yb.qs[b_idx * 8..b_idx * 8 + 8];
                for bit in 0..8 {
                    let s = if ((byte >> bit) & 1) != 0 { 1 } else { -1 };
                    isum += s * (y8[bit] as i32);
                }
            }
            sumi += yb.d.to_f32() * (isum as f32);
        }
        sumf += d0 * sumi;
    }
    sumf
}

pub(crate) fn vec_dot_q2_0_q8_0_scalar(n: usize, xs: &[BlockQ2_0], ys: &[BlockQ8_0]) -> f32 {
    let nb = n / QK2_0;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let x = &xs[i];
        let d0 = x.d.to_f32();
        let mut sumi = 0.0f32;
        for sub in 0..2 {
            let yb = &ys[i * 2 + sub];
            let qs_sub = &x.qs[sub * 8..sub * 8 + 8];
            let mut isum = 0i32;
            for b_idx in 0..8 {
                let byte = qs_sub[b_idx];
                let y4 = &yb.qs[b_idx * 4..b_idx * 4 + 4];
                isum += (((byte & 3) as i32) - 1) * (y4[0] as i32)
                    + ((((byte >> 2) & 3) as i32) - 1) * (y4[1] as i32)
                    + ((((byte >> 4) & 3) as i32) - 1) * (y4[2] as i32)
                    + ((((byte >> 6) & 3) as i32) - 1) * (y4[3] as i32);
            }
            sumi += yb.d.to_f32() * (isum as f32);
        }
        sumf += d0 * sumi;
    }
    sumf
}

pub(crate) fn vec_dot_pq2_0_q8_0_scalar(n: usize, xs: &[BlockPQ2_0], ys: &[BlockQ8_0]) -> f32 {
    let nb = n / QK_PQ2_0;
    let mut sumf = 0f32;
    for i in 0..nb {
        let x = &xs[i];
        let d0 = x.d.to_f32();
        let mut sumi = 0f32;
        for sub in 0..4 {
            let yb = &ys[i * 4 + sub];
            let qs_sub = &x.qs[sub * 8..sub * 8 + 8];
            let mut isum = 0i32;
            for b_idx in 0..8 {
                let byte = qs_sub[b_idx];
                let y4 = &yb.qs[b_idx * 4..b_idx * 4 + 4];
                isum += (((byte & 3) as i32) - 1) * (y4[0] as i32)
                    + ((((byte >> 2) & 3) as i32) - 1) * (y4[1] as i32)
                    + ((((byte >> 4) & 3) as i32) - 1) * (y4[2] as i32)
                    + ((((byte >> 6) & 3) as i32) - 1) * (y4[3] as i32);
            }
            sumi += yb.d.to_f32() * (isum as f32);
        }
        sumf += d0 * sumi;
    }
    sumf
}

pub(crate) fn vec_dot_ptq1_0_q8_0_scalar(n: usize, xs: &[BlockPTQ1_0], ys: &[BlockQ8_0]) -> f32 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let nb = n / QK_PTQ1_0;
    let mut sumf = 0f32;
    let mut q = [0i8; QK_PTQ1_0];
    for i in 0..nb {
        let x = &xs[i];
        let d0 = x.d.to_f32();
        let mut idx = 0usize;
        for &p in &POW3 {
            for m in 0..16 {
                let xi = (((x.qs[m].wrapping_mul(p) as u16) * 3) >> 8) as i8 - 1;
                q[idx + m] = xi;
            }
            idx += 16;
        }
        for &p in &POW3 {
            for m in 0..8 {
                let xi = (((x.qs[16 + m].wrapping_mul(p) as u16) * 3) >> 8) as i8 - 1;
                q[idx + m] = xi;
            }
            idx += 8;
        }
        for &p in &POW3[..4] {
            q[idx] = (((x.qh[0].wrapping_mul(p) as u16) * 3) >> 8) as i8 - 1;
            q[idx + 1] = (((x.qh[1].wrapping_mul(p) as u16) * 3) >> 8) as i8 - 1;
            idx += 2;
        }
        let mut sumi = 0f32;
        for sub in 0..4 {
            let yb = &ys[i * 4 + sub];
            let qs_sub = &q[sub * 32..sub * 32 + 32];
            let mut isum = 0i32;
            for j in 0..32 {
                isum += (qs_sub[j] as i32) * (yb.qs[j] as i32);
            }
            sumi += yb.d.to_f32() * (isum as f32);
        }
        sumf += d0 * sumi;
    }
    sumf
}

#[cfg(test)]
mod rocmfp4_tests {
    use super::*;
    use crate::quantized::k_quants::{GgmlType, QK8_0};

    // Known-answer: one dual block, one fast block, every codebook entry hit.
    #[test]
    fn rocmfp4_dual_matches_manual_decode() {
        let mut b = BlockROCMFP4 {
            qs: [0; 16],
            e: [0; 2],
        };
        // e0 = 0x50 (exp bits 6..3 = 10, man 0) -> ue4m3 = 2^3 = 8, half = 4.0
        // e1 = 0x38 (exp 7, man 0) -> ue4m3 = 1, half = 0.5
        b.e = [0x50, 0x38];
        // qs[j]: low nibble -> code j (0..15), high -> 15..0 reversed
        for j in 0..16 {
            b.qs[j] = j as u8 | (((15 - j) as u8) << 4);
        }
        let mut ys = [0f32; 32];
        BlockROCMFP4::to_float(std::slice::from_ref(&b), &mut ys);
        let d0 = rocmfp4_half_to_f32(0x50);
        let d1 = rocmfp4_half_to_f32(0x38);
        assert!((d0 - 4.0).abs() < 1e-9, "d0 {d0}");
        assert!((d1 - 0.5).abs() < 1e-9, "d1 {d1}");
        for j in 0..16 {
            assert_eq!(ys[j], KVALUES_ROCMFP4[j] as f32 * d0, "low half {j}");
            assert_eq!(
                ys[j + 16],
                KVALUES_ROCMFP4[15 - j] as f32 * d1,
                "high half {j}"
            );
        }
    }

    #[test]
    fn rocmfp4_fast_matches_manual_decode() {
        let mut b = BlockROCMFP4Fast {
            qs: [0; 16],
            e: 0x20,
        }; // exp 4, man 0 -> ue4m3 = 1/8, half = 1/16
        for j in 0..16 {
            b.qs[j] = j as u8 | ((j as u8) << 4);
        }
        let mut ys = [0f32; 32];
        BlockROCMFP4Fast::to_float(std::slice::from_ref(&b), &mut ys);
        let d = rocmfp4_half_to_f32(0x20);
        assert!((d - 0.0625).abs() < 1e-9, "d {d}");
        for j in 0..32 {
            assert_eq!(ys[j], KVALUES_ROCMFP4[j % 16] as f32 * d, "elem {j}");
        }
    }

    #[test]
    fn rocmfp4_invalid_scales_decode_zero() {
        let b = BlockROCMFP4Fast {
            qs: [0x0F; 16],
            e: 0x7F,
        };
        let mut ys = [0f32; 32];
        BlockROCMFP4Fast::to_float(std::slice::from_ref(&b), &mut ys);
        assert!(ys.iter().all(|v| *v == 0.0));
    }

    // vec_dot: dequant-dot against a Q8_0 lhs must equal the f32 dot within
    // Q8_0 lhs quantization error.
    #[test]
    fn rocmfp4_vec_dot_close_to_f32() {
        let nb = 8;
        let n = nb * QK_ROCMFP4;
        let xs: Vec<BlockROCMFP4Fast> = (0..nb)
            .map(|i| {
                let mut b = BlockROCMFP4Fast { qs: [0; 16], e: 0 };
                b.e = 0x30 + (i % 4) as u8;
                for j in 0..16 {
                    b.qs[j] = ((i * 5 + j) & 0xFF) as u8;
                }
                b
            })
            .collect();
        let wf32: Vec<f32> = {
            let mut v = vec![0f32; n];
            for (i, b) in xs.iter().enumerate() {
                BlockROCMFP4Fast::to_float(
                    std::slice::from_ref(b),
                    &mut v[i * QK_ROCMFP4..][..QK_ROCMFP4],
                );
            }
            v
        };
        let yf32: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.25 - 1.0).collect();
        let exact: f32 = wf32.iter().zip(&yf32).map(|(a, b)| a * b).sum();
        let ys_q8: Vec<BlockQ8_0> = {
            let nb8 = n / QK8_0;
            let mut v = vec![
                BlockQ8_0 {
                    d: f16::from_bits(0),
                    qs: [0; QK8_0]
                };
                nb8
            ];
            for (i, b) in v.iter_mut().enumerate() {
                BlockQ8_0::from_float(&yf32[i * QK8_0..][..QK8_0], std::slice::from_mut(b));
            }
            v
        };
        let got = BlockROCMFP4Fast::vec_dot(n, &xs, &ys_q8);
        let err = ((got - exact).abs() / exact.abs()).min(1.0);
        assert!(
            err < 2e-2,
            "vec_dot rel err {err} (got {got}, exact {exact})"
        );
    }
}

// ============================================================================
// PQ2_0 / PTQ1_0 known-answer tests.
// The .hex fixtures hold the f32 bit patterns (u32 bits, %08x) printed by
// ProCreations' own dequantize_row_pq2_0 / dequantize_row_ptq1_0
// (runtime/source/llama/ggml/src/ggml-quants.c) on 16 packed blocks:
//   pq2_real_attnqkv / pq2_real_embd: first 16 blocks of blk.0.attn_qkv.weight
//   and token_embd.weight in Ternary-Bonsai-2-27B-PQ2_0.gguf (2026-09-20);
//   pq2_synth / ptq1_synth: deterministic xorshift bytes, finite f16 scales.
// Bit-exact agreement pins the layout to the ggml-common.h blocks and the decode
// to the Prism reference.
// ============================================================================
#[cfg(test)]
mod pq_ptq_kat_tests {
    use super::*;
    use crate::quantized::k_quants::GgmlType;
    use crate::quantized::GgmlDType;

    const NBLK: usize = 16;

    // include_bytes! gives 1-aligned storage; re-back it on 16 so it can be read
    // as blocks (same trick as quant_format's proof module).
    fn aligned_copy(raw: &[u8]) -> Vec<u8> {
        let words = raw.len().div_ceil(16);
        let mut backing: Vec<u128> = vec![0u128; words];
        let out =
            unsafe { std::slice::from_raw_parts_mut(backing.as_mut_ptr() as *mut u8, words * 16) };
        out[..raw.len()].copy_from_slice(raw);
        let ptr = backing.as_ptr() as *const u8;
        std::mem::forget(backing);
        unsafe { Vec::from_raw_parts(ptr as *mut u8, raw.len(), words * 16) }
    }

    fn expected_bits(fixture: &str, block: usize, elem: usize) -> u32 {
        let tok = fixture
            .lines()
            .nth(block)
            .unwrap_or("")
            .split_whitespace()
            .nth(elem)
            .unwrap_or("0");
        u32::from_str_radix(tok, 16).unwrap()
    }

    #[test]
    fn pq2_0_block_layout_matches_ggml_common() {
        assert_eq!(std::mem::size_of::<BlockPQ2_0>(), 34);
        assert_eq!(std::mem::offset_of!(BlockPQ2_0, d), 0);
        assert_eq!(std::mem::offset_of!(BlockPQ2_0, qs), 2);
    }

    #[test]
    fn ptq1_0_block_layout_matches_ggml_common() {
        assert_eq!(std::mem::size_of::<BlockPTQ1_0>(), 28);
        assert_eq!(std::mem::offset_of!(BlockPTQ1_0, qs), 0);
        assert_eq!(std::mem::offset_of!(BlockPTQ1_0, qh), 24);
        assert_eq!(std::mem::offset_of!(BlockPTQ1_0, d), 26);
    }

    fn assert_pq2_bits(raw: &[u8], expected: &str) {
        let buf = aligned_copy(raw);
        let blocks = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const BlockPQ2_0, NBLK) };
        let mut ys = vec![0f32; NBLK * QK_PQ2_0];
        BlockPQ2_0::to_float(blocks, &mut ys);
        for b in 0..NBLK {
            for j in 0..QK_PQ2_0 {
                assert_eq!(
                    ys[b * QK_PQ2_0 + j].to_bits(),
                    expected_bits(expected, b, j),
                    "block {b} elem {j}"
                );
            }
        }
    }

    fn assert_ptq1_bits(raw: &[u8], expected: &str) {
        let buf = aligned_copy(raw);
        let blocks =
            unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const BlockPTQ1_0, NBLK) };
        let mut ys = vec![0f32; NBLK * QK_PTQ1_0];
        BlockPTQ1_0::to_float(blocks, &mut ys);
        for b in 0..NBLK {
            for j in 0..QK_PTQ1_0 {
                assert_eq!(
                    ys[b * QK_PTQ1_0 + j].to_bits(),
                    expected_bits(expected, b, j),
                    "block {b} elem {j}"
                );
            }
        }
    }

    macro_rules! kat {
        ($name:ident, $check:ident, $fixture:literal) => {
            #[test]
            fn $name() {
                $check(
                    include_bytes!(concat!("testdata/", $fixture, ".bin")),
                    include_str!(concat!("testdata/", $fixture, ".hex")),
                );
            }
        };
    }

    kat!(
        pq2_0_real_attn_qkv_bitexact,
        assert_pq2_bits,
        "pq2_real_attnqkv"
    );
    kat!(
        pq2_0_real_token_embd_bitexact,
        assert_pq2_bits,
        "pq2_real_embd"
    );
    kat!(pq2_0_synth_bitexact, assert_pq2_bits, "pq2_synth");
    kat!(ptq1_0_synth_bitexact, assert_ptq1_bits, "ptq1_synth");

    #[test]
    fn pq2_ptq1_dtype_wiring() {
        assert_eq!(GgmlDType::from_u32(142).unwrap(), GgmlDType::PQ2_0);
        assert_eq!(GgmlDType::from_u32(143).unwrap(), GgmlDType::PTQ1_0);
        assert_eq!(GgmlDType::PQ2_0.to_u32(), 142);
        assert_eq!(GgmlDType::PTQ1_0.to_u32(), 143);
        assert_eq!(GgmlDType::PQ2_0.block_size(), 128);
        assert_eq!(GgmlDType::PTQ1_0.block_size(), 128);
        assert_eq!(GgmlDType::PQ2_0.type_size(), 34);
        assert_eq!(GgmlDType::PTQ1_0.type_size(), 28);
    }

    #[test]
    fn pq2_0_vec_dot_matches_reference() {
        use crate::quantized::k_quants::QK8_0;

        let raw = include_bytes!("testdata/pq2_real_attnqkv.bin");
        let buf = aligned_copy(raw);
        let xs = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const BlockPQ2_0, NBLK) };
        let n = NBLK * QK_PQ2_0;

        let mut wf32 = vec![0f32; n];
        BlockPQ2_0::to_float(xs, &mut wf32);

        let yf32: Vec<f32> = (0..n)
            .map(|i| ((i.wrapping_mul(73).wrapping_add(19) % 251) as f32 - 125.0) * 0.013)
            .collect();
        let nb8 = n / QK8_0;
        let mut ys_q8 = vec![
            BlockQ8_0 {
                d: f16::from_bits(0),
                qs: [0; QK8_0],
            };
            nb8
        ];
        for (i, b) in ys_q8.iter_mut().enumerate() {
            BlockQ8_0::from_float(&yf32[i * QK8_0..][..QK8_0], std::slice::from_mut(b));
        }

        // Exact reference against the quantized Q8_0 rhs (`to_float(xs) . to_float(ys_q8)`).
        let mut y_deq = vec![0f32; n];
        BlockQ8_0::to_float(&ys_q8, &mut y_deq);
        let ref_q8: f32 = wf32.iter().zip(&y_deq).map(|(a, b)| a * b).sum();
        let unopt = BlockPQ2_0::vec_dot_unopt(n, xs, &ys_q8);
        let simd = BlockPQ2_0::vec_dot(n, xs, &ys_q8);
        let scalar = vec_dot_pq2_0_q8_0_scalar(n, xs, &ys_q8);

        let rel_simd = (simd - ref_q8).abs() / ref_q8.abs().max(1e-6);
        let rel_unopt = (simd - unopt).abs() / unopt.abs().max(1e-6);
        let rel_scalar = (scalar - ref_q8).abs() / ref_q8.abs().max(1e-6);
        assert!(
            rel_simd < 1e-4,
            "PQ2_0 SIMD vec_dot rel_err {rel_simd} (simd={simd}, ref_q8={ref_q8})"
        );
        assert!(
            rel_unopt < 1e-4,
            "PQ2_0 SIMD vs unopt rel_err {rel_unopt} (simd={simd}, unopt={unopt})"
        );
        assert!(
            rel_scalar < 1e-4,
            "PQ2_0 scalar vec_dot rel_err {rel_scalar} (scalar={scalar}, ref_q8={ref_q8})"
        );
    }

    #[test]
    fn ptq1_0_vec_dot_matches_reference() {
        use crate::quantized::k_quants::QK8_0;

        let raw = include_bytes!("testdata/ptq1_synth.bin");
        let buf = aligned_copy(raw);
        let xs = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const BlockPTQ1_0, NBLK) };
        let n = NBLK * QK_PTQ1_0;

        let mut wf32 = vec![0f32; n];
        BlockPTQ1_0::to_float(xs, &mut wf32);

        let yf32: Vec<f32> = (0..n)
            .map(|i| ((i.wrapping_mul(97).wrapping_add(31) % 241) as f32 - 120.0) * 0.017)
            .collect();
        let nb8 = n / QK8_0;
        let mut ys_q8 = vec![
            BlockQ8_0 {
                d: f16::from_bits(0),
                qs: [0; QK8_0],
            };
            nb8
        ];
        for (i, b) in ys_q8.iter_mut().enumerate() {
            BlockQ8_0::from_float(&yf32[i * QK8_0..][..QK8_0], std::slice::from_mut(b));
        }

        let mut y_deq = vec![0f32; n];
        BlockQ8_0::to_float(&ys_q8, &mut y_deq);
        let ref_q8: f32 = wf32.iter().zip(&y_deq).map(|(a, b)| a * b).sum();
        let unopt = BlockPTQ1_0::vec_dot_unopt(n, xs, &ys_q8);
        let simd = BlockPTQ1_0::vec_dot(n, xs, &ys_q8);
        let scalar = vec_dot_ptq1_0_q8_0_scalar(n, xs, &ys_q8);

        let rel_simd = (simd - ref_q8).abs() / ref_q8.abs().max(1e-6);
        let rel_unopt = (simd - unopt).abs() / unopt.abs().max(1e-6);
        let rel_scalar = (scalar - ref_q8).abs() / ref_q8.abs().max(1e-6);
        assert!(
            rel_simd < 1e-4,
            "PTQ1_0 SIMD vec_dot rel_err {rel_simd} (simd={simd}, ref_q8={ref_q8})"
        );
        assert!(
            rel_unopt < 1e-4,
            "PTQ1_0 SIMD vs unopt rel_err {rel_unopt} (simd={simd}, unopt={unopt})"
        );
        assert!(
            rel_scalar < 1e-4,
            "PTQ1_0 scalar vec_dot rel_err {rel_scalar} (scalar={scalar}, ref_q8={ref_q8})"
        );
    }

    #[test]
    fn pq2_0_and_ptq1_0_lloyd_max_encoder_sqnr_parity_and_bitcos_compat() {
        use crate::quantized::bitcos::BitcosMatrix;

        // 1. Pseudo-Gaussian weights across 32 blocks (4096 elems): verify SQNR > 5.8 dB
        //    (vs ~2.3 dB under naive d = amax) and bit-exact PQ2_0 == PTQ1_0 reconstruction.
        const NB: usize = 32;
        const N: usize = NB * QK_PQ2_0;
        let mut xs = vec![0f32; N];
        let mut state: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_u = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u64 << 24) as f32)
        };
        for x in &mut xs {
            // Irwin-Hall(12) ~ N(0, 1)
            let mut s = -6.0f32;
            for _ in 0..12 {
                s += next_u();
            }
            *x = s * 0.25;
        }

        let mut pq2 = vec![
            BlockPQ2_0 {
                d: f16::from_bits(0),
                qs: [0; 32]
            };
            NB
        ];
        let mut ptq1 = vec![
            BlockPTQ1_0 {
                qs: [0; 24],
                qh: [0; 2],
                d: f16::from_bits(0),
            };
            NB
        ];
        BlockPQ2_0::from_float(&xs, &mut pq2);
        BlockPTQ1_0::from_float(&xs, &mut ptq1);

        let mut y_pq2 = vec![0f32; N];
        let mut y_ptq1 = vec![0f32; N];
        BlockPQ2_0::to_float(&pq2, &mut y_pq2);
        BlockPTQ1_0::to_float(&ptq1, &mut y_ptq1);
        assert_eq!(
            y_pq2, y_ptq1,
            "PQ2_0 and PTQ1_0 must reconstruct bit-identically"
        );

        let sig: f64 = xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let err: f64 = xs
            .iter()
            .zip(&y_pq2)
            .map(|(&a, &b)| {
                let d = f64::from(a - b);
                d * d
            })
            .sum();
        let sqnr_db = 10.0 * (sig / err).log10();
        assert!(
            sqnr_db > 5.8,
            "expected MSE-optimal ternary SQNR > 5.8 dB on Gaussian weights, got {sqnr_db:.2} dB"
        );

        // 2. Bitcos lossless compatibility (no code 3 emitted).
        let bitcos = BitcosMatrix::encode_from_pq2_0(&pq2, NB, QK_PQ2_0)
            .expect("PQ2_0 encoder must emit strictly ternary codes {0,1,2} for Bitcos");
        assert_eq!(bitcos.rows(), NB);

        // 3. Exact reconstruction on pure ternary inputs (both dense and single-spike sparse).
        let mut pure = vec![0f32; QK_PQ2_0 * 2];
        for j in 0..QK_PQ2_0 {
            pure[j] = match j % 3 {
                0 => -0.5,
                1 => 0.0,
                _ => 0.5,
            };
        }
        pure[QK_PQ2_0 + 7] = 1.25; // single spike block
        let mut p_pq2 = vec![
            BlockPQ2_0 {
                d: f16::from_bits(0),
                qs: [0; 32]
            };
            2
        ];
        BlockPQ2_0::from_float(&pure, &mut p_pq2);
        let mut p_out = vec![0f32; QK_PQ2_0 * 2];
        BlockPQ2_0::to_float(&p_pq2, &mut p_out);
        for (a, b) in pure.iter().zip(&p_out) {
            assert!((a - b).abs() < 1e-3, "pure ternary mismatch: {a} vs {b}");
        }
    }
}
