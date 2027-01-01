//! Sparse Dirty-Query / Full-Cached-KV FlashAttention DSL kernels for Delta-Vision Transformers.
//!
//! Completes the 100% GPU-resident 5-stage Delta-Vision pipeline alongside
//! [`crate::vision_tile_diff::vision_tile_diff_mask`],
//! [`crate::vision_tile_diff::vision_dirty_mask_compact`],
//! [`crate::vision_delta_mrope::vision_delta_mrope_qk`], and
//! [`crate::vision_delta::vision_delta_gather_merge`]:
//!
//! - **Sparse FlashAttention (`vision_delta_sdpa` / `vision_delta_sdpa_blk`)**:
//!   Computes exact tiled online-softmax FlashAttention strictly for the `N_dirty` dirty query
//!   tokens (`dirty_idx[0..n_dirty_items]` with `tile_unit = 1` for token indices or `m*m = 4`
//!   for macro-tile indices directly from `vision_dirty_mask_compact_blk`) attending over the full
//!   cached `K_full: [N_full, n_kv_heads, d]` and `V_full: [N_full, n_kv_heads, d]`.
//! - **Fused 2×2 Macro-Tile 4-Query FlashAttention (`vision_delta_sdpa_tile4_blk`)**:
//!   Shares every coalesced `K_full`/`V_full` load across all 4 sub-patches of a dirty `2×2`
//!   macro-tile in thread-private registers (`4×` lower K/V bandwidth, zero inner barriers,
//!   reusing the exact same **`2,080 B` (`2.03 KiB`)** SRAM reduction buffer).
//! - **Paired KV Cache Refresh (`vision_delta_kv_scatter`)**:
//!   Coalesced GPU scatter-refresh copying compact `k_dirty`/`v_dirty` into persistent
//!   `K_full`/`V_full` caches before attention (`6` bindings, `0 B` shared memory).
//! - **18-Target & WebGPU Min-Spec Safe**:
//!   Strictly **`7` explicit storage bindings** (`<= 8` safe) and **`2,080 B`** (CUDA/ROCm/Metal)
//!   or **`5,376 B`–`10,240 B`** (Vulkan/DX12/WebGPU) shared memory — strictly `< 16 KiB` across
//!   all 18 [`crate::target::TargetProfile`]s!

use crate::prelude::*;

#[path = "vision_delta_sdpa_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "vision_delta_sdpa_tests.rs"]
mod vision_delta_sdpa_tests;

/// Maximum `head_dim` supported by compiled [`vision_delta_sdpa`] / [`vision_delta_sdpa_blk`].
pub const VISION_DELTA_SDPA_MAX_D: usize = 128;

/// Fixed header length before packed `cu_seqlens[0..=num_seqs]` in `meta`.
pub const VISION_DELTA_SDPA_META_HEADER: usize = 10;

/// Addressing layout for `q` and `out` in [`vision_delta_sdpa`] / [`vision_delta_sdpa_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaSdpaIoMode {
    /// Compact dirty buffers: reads `q[q_slot, h, d]` and writes `out[q_slot, h, d]`.
    Compact = 0,
    /// Compact query input, in-place full-frame scatter output: reads `q[q_slot, h, d]` and
    /// writes `out[full_tok, h, d]`.
    CompactQScatterOut = 1,
    /// Full-frame persistent GPU caches: reads `q[full_tok, h, d]` and writes `out[full_tok, h, d]`
    /// strictly for dirty tokens, leaving clean tokens untouched.
    ScatterFull = 2,
}

/// Host configuration for sparse dirty-query / full-cached-KV Vision FlashAttention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionDeltaSdpaConfig {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub causal: bool,
    /// `0` = full segment attention; `W > 0` = local sliding window `[tok - W, tok + W]`.
    pub window_radius: usize,
    pub io_mode: VisionDeltaSdpaIoMode,
    /// Tokens per entry in `dirty_idx`: `1` for direct token indices, `m * m` (e.g. `4`) for
    /// macro-tile indices emitted directly by [`crate::vision_tile_diff::vision_dirty_mask_compact`].
    pub tile_unit: usize,
}

impl VisionDeltaSdpaConfig {
    /// Canonical bidirectional ViT attention (`causal = false`, full-frame, token-level `dirty_idx`).
    pub fn vit_bidirectional(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        io_mode: VisionDeltaSdpaIoMode,
    ) -> Self {
        Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            causal: false,
            window_radius: 0,
            io_mode,
            tile_unit: 1,
        }
    }

    /// Pack kernel metadata and optional `cu_seqlens` segment boundaries into `meta`.
    /// Pass an empty `cu_seqlens` slice to attend over one unsegmented sequence `[0, n_full)`.
    pub fn pack_meta(&self, n_dirty_items: usize, n_full: usize, cu_seqlens: &[u32]) -> Vec<u32> {
        let num_seqs = cu_seqlens.len().saturating_sub(1);
        let mut meta = Vec::with_capacity(VISION_DELTA_SDPA_META_HEADER + cu_seqlens.len());
        meta.extend_from_slice(&[
            n_dirty_items as u32,
            n_full as u32,
            self.n_heads as u32,
            self.n_kv_heads as u32,
            self.head_dim as u32,
            num_seqs as u32,
            self.causal as u32,
            self.window_radius as u32,
            self.io_mode as u32,
            self.tile_unit.max(1) as u32,
        ]);
        if num_seqs > 0 {
            meta.extend_from_slice(cu_seqlens);
        }
        meta
    }
}

/// Paired GPU scatter-refresh helper: copies compact `k_dirty`/`v_dirty`
/// (`[n_dirty_items * tile_unit, n_kv_heads, d]`) in-place into persistent full-frame caches
/// `k_full`/`v_full` (`[n_full, n_kv_heads, d]`) using `dirty_idx`.
///
/// Bindings (`6` explicit storage buffers, `0 B` shared memory -> WebGPU-safe across all 18 targets):
/// `meta = [n_dirty_items, n_kv_heads, d, tile_unit]`.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_kv_scatter<F: Float>(
    k_dirty: &Array<F>,
    v_dirty: &Array<F>,
    dirty_idx: &Array<u32>,
    k_full: &mut Array<F>,
    v_full: &mut Array<F>,
    meta: &Array<u32>,
) {
    let n_dirty_items = meta[0] as usize;
    let n_kv_heads = meta[1] as usize;
    let d = meta[2] as usize;
    let tile_unit = meta[3] as usize;
    let row_elems = n_kv_heads * d;
    let total = n_dirty_items * tile_unit * row_elems;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let q_slot = idx / row_elems;
        let elem = idx - q_slot * row_elems;
        let tile_slot = q_slot / tile_unit;
        let sub = q_slot - tile_slot * tile_unit;
        let full_tok = (dirty_idx[tile_slot] as usize) * tile_unit + sub;
        let dst = full_tok * row_elems + elem;
        k_full[dst] = k_dirty[idx];
        v_full[dst] = v_dirty[idx];
    }
}

/// Resolve `[seg_start, seg_end)` for `full_tok` using packed `cu_seqlens` at `meta[10..]`,
/// optional local sliding `window_radius`, and optional `causal` masking.
#[device]
fn sdpa_resolve_bounds(
    meta: &Array<u32>,
    n_full: usize,
    num_seqs: usize,
    causal: u32,
    window_radius: usize,
    full_tok: usize,
) -> (usize, usize) {
    let mut seg_start = 0usize;
    let mut seg_end = n_full;
    if num_seqs > 0usize {
        let mut lo = 0usize;
        let mut hi = num_seqs;
        while lo + 1usize < hi {
            let mid = (lo + hi) / 2usize;
            if meta[10usize + mid] as usize <= full_tok {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        seg_start = meta[10usize + lo] as usize;
        seg_end = meta[10usize + lo + 1usize] as usize;
    }
    if window_radius > 0usize {
        if full_tok > window_radius {
            let ws = full_tok - window_radius;
            if ws > seg_start {
                seg_start = ws;
            }
        }
        let we = full_tok + window_radius + 1usize;
        if we < seg_end {
            seg_end = we;
        }
    }
    if causal == 1u32 && full_tok + 1usize < seg_end {
        seg_end = full_tok + 1usize;
    }
    (seg_start, seg_end)
}

/// Cross-warp online-softmax final reduction for one query slot (`wid == 0` reduces `s_m`, `s_l`,
/// `s_acc` across `0..n_warps` and writes coalesced `out[obase + 0..d]`).
#[device]
fn sdpa_warp_reduce_write<F: Float>(
    s_m: &SharedMemory<f32>,
    s_l: &SharedMemory<f32>,
    s_acc: &SharedMemory<f32>,
    out: &mut Array<F>,
    obase: usize,
    d: usize,
    wid: usize,
    lane: usize,
    plane: usize,
    n_warps: usize,
    #[comptime] max_d: usize,
    #[comptime] d_per_lane: usize,
) {
    if wid == 0usize {
        let mut gm = f32::new(-3.4e38f32);
        for w in 0..n_warps {
            let mw = s_m[w];
            if mw > gm {
                gm = mw;
            }
        }
        let mut ltot = f32::new(0.0f32);
        for w in 0..n_warps {
            let lw = s_l[w];
            if lw > f32::new(0.0f32) {
                ltot += lw * (s_m[w] - gm).exp();
            }
        }
        let mut inv_l = f32::new(0.0f32);
        if ltot > f32::new(0.0f32) {
            inv_l = f32::new(1.0f32) / ltot;
        }
        #[unroll]
        for j in 0..d_per_lane {
            let dd = lane + j * plane;
            if dd < d {
                let mut sum = f32::new(0.0f32);
                for w in 0..n_warps {
                    let lw = s_l[w];
                    if lw > f32::new(0.0f32) {
                        let scale_w = (s_m[w] - gm).exp() * inv_l;
                        sum += s_acc[w * max_d + dd] * scale_w;
                    }
                }
                out[obase + dd] = F::cast_from(sum);
            }
        }
    }
}

/// Portable 1-thread-per-(dirty_token, head) sparse Vision SDPA kernel (CPU + fallback).
///
/// Bindings (`7` explicit storage buffers -> WebGPU `max_bindings = 8` safe):
/// - `q`: `[n_dirty_tokens, n_heads, d]` (`Compact`/`CompactQScatterOut`) or `[n_full, n_heads, d]` (`ScatterFull`)
/// - `k`, `v`: full cached `[n_full, n_kv_heads, d]`
/// - `dirty_idx`: `[n_dirty_items]` (`u32` token indices when `tile_unit == 1`, or macro-tile indices when `tile_unit > 1`)
/// - `out`: `[n_dirty_tokens, n_heads, d]` (`Compact`) or `[n_full, n_heads, d]` (`CompactQScatterOut`/`ScatterFull`)
/// - `params`: `[scale]` (`f32`)
/// - `meta`: `[n_dirty_items, n_full, n_heads, n_kv_heads, d, num_seqs, causal, window_radius, io_mode, tile_unit, cu_seqlens...]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_sdpa<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    dirty_idx: &Array<u32>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_d: usize,
) {
    let n_dirty_items = meta[0] as usize;
    let n_full = meta[1] as usize;
    let n_heads = meta[2] as usize;
    let n_kv_heads = meta[3] as usize;
    let d = meta[4] as usize;
    let num_seqs = meta[5] as usize;
    let causal = meta[6];
    let window_radius = meta[7] as usize;
    let io_mode = meta[8];
    let tile_unit = meta[9] as usize;
    let sc = params[0];

    let n_dirty_tokens = n_dirty_items * tile_unit;
    let row = ABSOLUTE_POS;
    if row < n_dirty_tokens * n_heads {
        let q_slot = row / n_heads;
        let h = row - q_slot * n_heads;
        let kv_h = h / (n_heads / n_kv_heads);

        let tile_slot = q_slot / tile_unit;
        let sub = q_slot - tile_slot * tile_unit;
        let full_tok = (dirty_idx[tile_slot] as usize) * tile_unit + sub;
        let (seg_start, seg_end) =
            sdpa_resolve_bounds(meta, n_full, num_seqs, causal, window_radius, full_tok);

        let q_tok = if io_mode == 2u32 { full_tok } else { q_slot };
        let out_tok = if io_mode == 0u32 { q_slot } else { full_tok };
        let qbase = (q_tok * n_heads + h) * d;
        let obase = (out_tok * n_heads + h) * d;

        let mut acc = Array::<f32>::new(max_d);
        for dd in 0..d {
            acc[dd] = f32::new(0.0f32);
        }
        let mut m = f32::new(-3.4e38f32);
        let mut l = f32::new(0.0f32);

        for kk in seg_start..seg_end {
            let kbase = (kk * n_kv_heads + kv_h) * d;
            let mut score = f32::new(0.0f32);
            for dd in 0..d {
                score += f32::cast_from(q[qbase + dd]) * f32::cast_from(k[kbase + dd]);
            }
            score *= sc;
            let mut new_m = m;
            if score > new_m {
                new_m = score;
            }
            let corr = (m - new_m).exp();
            let p = (score - new_m).exp();
            l = l * corr + p;
            for dd in 0..d {
                acc[dd] = acc[dd] * corr + p * f32::cast_from(v[kbase + dd]);
            }
            m = new_m;
        }

        let mut inv = f32::new(0.0f32);
        if l > f32::new(0.0f32) {
            inv = f32::new(1.0f32) / l;
        }
        for dd in 0..d {
            out[obase + dd] = F::cast_from(acc[dd] * inv);
        }
    }
}

/// Cooperative workgroup-per-(dirty_token, head) sparse tiled online-softmax FlashAttention GPU
/// kernel (`Grid::Static(n_dirty_tokens * n_heads, 1, 1)`).
///
/// - **`cuda | rocm | metal` island**: warp-cooperative register-resident `Q` & `acc`, 100%
///   coalesced 2-key micro-tiled `K`/`V` reads, hardware `plane_sum` (zero `sync_cube()` barriers
///   inside the K/V loop), and single cross-warp combine in `2,080 B` SRAM (`nt = 128, max_d = 128`).
/// - **`default` island (Vulkan / DX12 / WebGPU)**: caches `Q` in `s_q[max_d]`, stripes `K`/`V`
///   across `nt` threads with zero inner barriers, and combines via tree `(rm, rl)` + 16-wide
///   bank-conflict-free `sacc[nt * 17]` (`5,376 B` at `nt = 64`, `10,240 B` at `nt = 128`).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_sdpa_blk<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    dirty_idx: &Array<u32>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_d: usize,
    #[comptime] nt: usize,
    #[comptime] tgt: Target,
) {
    let row = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let n_full = meta[1] as usize;
    let n_heads = meta[2] as usize;
    let n_kv_heads = meta[3] as usize;
    let d = meta[4] as usize;
    let num_seqs = meta[5] as usize;
    let causal = meta[6];
    let window_radius = meta[7] as usize;
    let io_mode = meta[8];
    let tile_unit = meta[9] as usize;
    let sc = params[0];

    let q_slot = row / n_heads;
    let h = row - q_slot * n_heads;
    let kv_h = h / (n_heads / n_kv_heads);

    let tile_slot = q_slot / tile_unit;
    let sub = q_slot - tile_slot * tile_unit;
    let full_tok = (dirty_idx[tile_slot] as usize) * tile_unit + sub;
    let (seg_start, seg_end) =
        sdpa_resolve_bounds(meta, n_full, num_seqs, causal, window_radius, full_tok);

    let q_tok = if io_mode == 2u32 { full_tok } else { q_slot };
    let out_tok = if io_mode == 0u32 { q_slot } else { full_tok };
    let qbase = (q_tok * n_heads + h) * d;
    let obase = (out_tok * n_heads + h) * d;

    island! {
        cuda | rocm | metal => {
            let plane = PLANE_DIM as usize;
            let lane = (UNIT_POS % PLANE_DIM) as usize;
            let wid = (UNIT_POS / PLANE_DIM) as usize;
            let n_warps = (CUBE_DIM / PLANE_DIM) as usize;
            let d_per_lane = comptime!((max_d + 31) / 32);
            let max_warps = comptime!((nt + 31) / 32);

            let mut q_reg = Array::<f32>::new(d_per_lane);
            let mut acc_reg = Array::<f32>::new(d_per_lane);
            #[unroll]
            for j in 0..d_per_lane {
                let dd = lane + j * plane;
                let mut qv = f32::new(0.0f32);
                if dd < d {
                    qv = f32::cast_from(q[qbase + dd]);
                }
                q_reg[j] = qv;
                acc_reg[j] = f32::new(0.0f32);
            }

            let mut m = f32::new(-3.4e38f32);
            let mut l = f32::new(0.0f32);
            let mut kk = seg_start + wid;
            let step2 = n_warps * 2usize;

            while kk + n_warps < seg_end {
                let kbase0 = (kk * n_kv_heads + kv_h) * d;
                let kbase1 = ((kk + n_warps) * n_kv_heads + kv_h) * d;
                let mut p0 = f32::new(0.0f32);
                let mut p1 = f32::new(0.0f32);
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        let qv = q_reg[j];
                        p0 += qv * f32::cast_from(k[kbase0 + dd]);
                        p1 += qv * f32::cast_from(k[kbase1 + dd]);
                    }
                }
                let s0 = plane_sum(p0) * sc;
                let s1 = plane_sum(p1) * sc;
                let mut new_m = m;
                if s0 > new_m {
                    new_m = s0;
                }
                if s1 > new_m {
                    new_m = s1;
                }
                let corr = (m - new_m).exp();
                let w0 = (s0 - new_m).exp();
                let w1 = (s1 - new_m).exp();
                l = l * corr + w0 + w1;
                m = new_m;
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        let v0 = f32::cast_from(v[kbase0 + dd]);
                        let v1 = f32::cast_from(v[kbase1 + dd]);
                        acc_reg[j] = acc_reg[j] * corr + w0 * v0 + w1 * v1;
                    }
                }
                kk += step2;
            }
            if kk < seg_end {
                let kbase = (kk * n_kv_heads + kv_h) * d;
                let mut p = f32::new(0.0f32);
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        p += q_reg[j] * f32::cast_from(k[kbase + dd]);
                    }
                }
                let s = plane_sum(p) * sc;
                let mut new_m = m;
                if s > new_m {
                    new_m = s;
                }
                let corr = (m - new_m).exp();
                let w = (s - new_m).exp();
                l = l * corr + w;
                m = new_m;
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        acc_reg[j] = acc_reg[j] * corr + w * f32::cast_from(v[kbase + dd]);
                    }
                }
            }

            let mut s_m = SharedMemory::<f32>::new(max_warps);
            let mut s_l = SharedMemory::<f32>::new(max_warps);
            let mut s_acc = SharedMemory::<f32>::new(max_warps * max_d);
            if lane == 0usize {
                s_m[wid] = m;
                s_l[wid] = l;
            }
            #[unroll]
            for j in 0..d_per_lane {
                let dd = lane + j * plane;
                if dd < d {
                    s_acc[wid * max_d + dd] = acc_reg[j];
                }
            }
            sync_cube();
            sdpa_warp_reduce_write::<F>(
                &s_m,
                &s_l,
                &s_acc,
                out,
                obase,
                d,
                wid,
                lane,
                plane,
                n_warps,
                max_d,
                d_per_lane,
            );
        }
        default => {
            let mut s_q = SharedMemory::<f32>::new(max_d);
            let mut dq = t;
            while dq < d {
                s_q[dq] = f32::cast_from(q[qbase + dq]);
                dq += nt;
            }
            sync_cube();

            let mut acc = Array::<f32>::new(max_d);
            for dd in 0..d {
                acc[dd] = f32::new(0.0f32);
            }
            let mut m = f32::new(-3.4e38f32);
            let mut l = f32::new(0.0f32);

            let mut kk = seg_start + t;
            while kk < seg_end {
                let kbase = (kk * n_kv_heads + kv_h) * d;
                let mut score = f32::new(0.0f32);
                for dd in 0..d {
                    score += s_q[dd] * f32::cast_from(k[kbase + dd]);
                }
                score *= sc;
                let mut new_m = m;
                if score > new_m {
                    new_m = score;
                }
                let corr = (m - new_m).exp();
                let p = (score - new_m).exp();
                l = l * corr + p;
                for dd in 0..d {
                    acc[dd] = acc[dd] * corr + p * f32::cast_from(v[kbase + dd]);
                }
                m = new_m;
                kk += nt;
            }

            let mut rm = SharedMemory::<f32>::new(nt);
            let mut rl = SharedMemory::<f32>::new(nt);
            rm[t] = m;
            rl[t] = l;
            sync_cube();
            let mut stride = CUBE_DIM / 2;
            while stride > 0 {
                if UNIT_POS < stride {
                    let o = (UNIT_POS + stride) as usize;
                    let mo = rm[o];
                    let lo_w = rl[o];
                    let mc = rm[t];
                    let lc = rl[t];
                    let mut gm = mc;
                    if mo > gm {
                        gm = mo;
                    }
                    let ca = (mc - gm).exp();
                    let cb = (mo - gm).exp();
                    rm[t] = gm;
                    rl[t] = lc * ca + lo_w * cb;
                }
                sync_cube();
                stride /= 2;
            }

            let gm = rm[0];
            let ltot = rl[0];
            let mut w = f32::new(0.0f32);
            if l > f32::new(0.0f32) && ltot > f32::new(0.0f32) {
                w = (m - gm).exp() / ltot;
            }

            let mut sacc = SharedMemory::<f32>::new(nt * 17);
            for ch in 0..(d + 15) / 16 {
                let base = ch * 16;
                for j in 0..16usize {
                    if base + j < d {
                        sacc[t * 17 + j] = acc[base + j] * w;
                    }
                }
                sync_cube();
                if t < 16usize && base + t < d {
                    let mut sum = f32::new(0.0f32);
                    for tt in 0..nt {
                        sum += sacc[tt * 17 + t];
                    }
                    out[obase + base + t] = F::cast_from(sum);
                }
                sync_cube();
            }
        }
    }
}

/// Fused 2×2 macro-tile 4-query sparse FlashAttention GPU kernel
/// (`Grid::Static(n_dirty_tiles * n_heads, 1, 1)`).
///
/// Shares every coalesced `K_full`/`V_full` load across all 4 sub-patches of a dirty `2×2`
/// macro-tile in thread-private registers (`4×` lower K/V bandwidth than 1-query-per-WG, zero
/// inner `sync_cube()` barriers, and the exact same **`2,080 B` (`2.03 KiB`)** SRAM reduction
/// buffer reused cleanly across the 4 sub-patches at epilogue). Used automatically by
/// [`try_vision_delta_sdpa_handles`] / [`try_vision_delta_sdpa_run`] for bidirectional `2×2`
/// macro-tile DeltaViT streams on CUDA / ROCm / Metal.
#[kernel(targets(cuda, rocm, metal), unchecked)]
pub fn vision_delta_sdpa_tile4_blk<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    dirty_idx: &Array<u32>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_d: usize,
    #[comptime] nt: usize,
) {
    let row = CUBE_POS as usize;
    let n_full = meta[1] as usize;
    let n_heads = meta[2] as usize;
    let n_kv_heads = meta[3] as usize;
    let d = meta[4] as usize;
    let num_seqs = meta[5] as usize;
    let io_mode = meta[8];
    let sc = params[0];

    let tile_slot = row / n_heads;
    let h = row - tile_slot * n_heads;
    let kv_h = h / (n_heads / n_kv_heads);
    let full_base_tok = (dirty_idx[tile_slot] as usize) * 4usize;
    let (seg_start, seg_end) = sdpa_resolve_bounds(meta, n_full, num_seqs, 0u32, 0usize, full_base_tok);

    let q_base_tok = if io_mode == 2u32 {
        full_base_tok
    } else {
        tile_slot * 4usize
    };
    let out_base_tok = if io_mode == 0u32 {
        tile_slot * 4usize
    } else {
        full_base_tok
    };
    let tok_stride = n_heads * d;
    let q0_base = (q_base_tok * n_heads + h) * d;
    let q1_base = q0_base + tok_stride;
    let q2_base = q1_base + tok_stride;
    let q3_base = q2_base + tok_stride;
    let o0_base = (out_base_tok * n_heads + h) * d;
    let o1_base = o0_base + tok_stride;
    let o2_base = o1_base + tok_stride;
    let o3_base = o2_base + tok_stride;

    let plane = PLANE_DIM as usize;
    let lane = (UNIT_POS % PLANE_DIM) as usize;
    let wid = (UNIT_POS / PLANE_DIM) as usize;
    let n_warps = (CUBE_DIM / PLANE_DIM) as usize;
    let d_per_lane = comptime!((max_d + 31) / 32);
    let max_warps = comptime!((nt + 31) / 32);

    let mut q0 = Array::<f32>::new(d_per_lane);
    let mut q1 = Array::<f32>::new(d_per_lane);
    let mut q2 = Array::<f32>::new(d_per_lane);
    let mut q3 = Array::<f32>::new(d_per_lane);
    let mut a0 = Array::<f32>::new(d_per_lane);
    let mut a1 = Array::<f32>::new(d_per_lane);
    let mut a2 = Array::<f32>::new(d_per_lane);
    let mut a3 = Array::<f32>::new(d_per_lane);

    #[unroll]
    for j in 0..d_per_lane {
        let dd = lane + j * plane;
        let mut v0 = f32::new(0.0f32);
        let mut v1 = f32::new(0.0f32);
        let mut v2 = f32::new(0.0f32);
        let mut v3 = f32::new(0.0f32);
        if dd < d {
            v0 = f32::cast_from(q[q0_base + dd]);
            v1 = f32::cast_from(q[q1_base + dd]);
            v2 = f32::cast_from(q[q2_base + dd]);
            v3 = f32::cast_from(q[q3_base + dd]);
        }
        q0[j] = v0;
        q1[j] = v1;
        q2[j] = v2;
        q3[j] = v3;
        a0[j] = f32::new(0.0f32);
        a1[j] = f32::new(0.0f32);
        a2[j] = f32::new(0.0f32);
        a3[j] = f32::new(0.0f32);
    }

    let mut m0 = f32::new(-3.4e38f32);
    let mut m1 = f32::new(-3.4e38f32);
    let mut m2 = f32::new(-3.4e38f32);
    let mut m3 = f32::new(-3.4e38f32);
    let mut l0 = f32::new(0.0f32);
    let mut l1 = f32::new(0.0f32);
    let mut l2 = f32::new(0.0f32);
    let mut l3 = f32::new(0.0f32);

    let mut kk = seg_start + wid;
    while kk < seg_end {
        let kbase = (kk * n_kv_heads + kv_h) * d;
        let mut p0 = f32::new(0.0f32);
        let mut p1 = f32::new(0.0f32);
        let mut p2 = f32::new(0.0f32);
        let mut p3 = f32::new(0.0f32);
        #[unroll]
        for j in 0..d_per_lane {
            let dd = lane + j * plane;
            if dd < d {
                let kv = f32::cast_from(k[kbase + dd]);
                p0 += q0[j] * kv;
                p1 += q1[j] * kv;
                p2 += q2[j] * kv;
                p3 += q3[j] * kv;
            }
        }
        let s0 = plane_sum(p0) * sc;
        let s1 = plane_sum(p1) * sc;
        let s2 = plane_sum(p2) * sc;
        let s3 = plane_sum(p3) * sc;

        let mut nm0 = m0;
        if s0 > nm0 {
            nm0 = s0;
        }
        let mut nm1 = m1;
        if s1 > nm1 {
            nm1 = s1;
        }
        let mut nm2 = m2;
        if s2 > nm2 {
            nm2 = s2;
        }
        let mut nm3 = m3;
        if s3 > nm3 {
            nm3 = s3;
        }
        let c0 = (m0 - nm0).exp();
        let w0 = (s0 - nm0).exp();
        l0 = l0 * c0 + w0;
        m0 = nm0;
        let c1 = (m1 - nm1).exp();
        let w1 = (s1 - nm1).exp();
        l1 = l1 * c1 + w1;
        m1 = nm1;
        let c2 = (m2 - nm2).exp();
        let w2 = (s2 - nm2).exp();
        l2 = l2 * c2 + w2;
        m2 = nm2;
        let c3 = (m3 - nm3).exp();
        let w3 = (s3 - nm3).exp();
        l3 = l3 * c3 + w3;
        m3 = nm3;

        #[unroll]
        for j in 0..d_per_lane {
            let dd = lane + j * plane;
            if dd < d {
                let vv = f32::cast_from(v[kbase + dd]);
                a0[j] = a0[j] * c0 + w0 * vv;
                a1[j] = a1[j] * c1 + w1 * vv;
                a2[j] = a2[j] * c2 + w2 * vv;
                a3[j] = a3[j] * c3 + w3 * vv;
            }
        }
        kk += n_warps;
    }

    let mut s_m = SharedMemory::<f32>::new(max_warps);
    let mut s_l = SharedMemory::<f32>::new(max_warps);
    let mut s_acc = SharedMemory::<f32>::new(max_warps * max_d);

    // Epilogue sub-patch 0
    if lane == 0usize {
        s_m[wid] = m0;
        s_l[wid] = l0;
    }
    #[unroll]
    for j in 0..d_per_lane {
        let dd = lane + j * plane;
        if dd < d {
            s_acc[wid * max_d + dd] = a0[j];
        }
    }
    sync_cube();
    sdpa_warp_reduce_write::<F>(
        &s_m, &s_l, &s_acc, out, o0_base, d, wid, lane, plane, n_warps, max_d, d_per_lane,
    );
    sync_cube();

    // Epilogue sub-patch 1
    if lane == 0usize {
        s_m[wid] = m1;
        s_l[wid] = l1;
    }
    #[unroll]
    for j in 0..d_per_lane {
        let dd = lane + j * plane;
        if dd < d {
            s_acc[wid * max_d + dd] = a1[j];
        }
    }
    sync_cube();
    sdpa_warp_reduce_write::<F>(
        &s_m, &s_l, &s_acc, out, o1_base, d, wid, lane, plane, n_warps, max_d, d_per_lane,
    );
    sync_cube();

    // Epilogue sub-patch 2
    if lane == 0usize {
        s_m[wid] = m2;
        s_l[wid] = l2;
    }
    #[unroll]
    for j in 0..d_per_lane {
        let dd = lane + j * plane;
        if dd < d {
            s_acc[wid * max_d + dd] = a2[j];
        }
    }
    sync_cube();
    sdpa_warp_reduce_write::<F>(
        &s_m, &s_l, &s_acc, out, o2_base, d, wid, lane, plane, n_warps, max_d, d_per_lane,
    );
    sync_cube();

    // Epilogue sub-patch 3
    if lane == 0usize {
        s_m[wid] = m3;
        s_l[wid] = l3;
    }
    #[unroll]
    for j in 0..d_per_lane {
        let dd = lane + j * plane;
        if dd < d {
            s_acc[wid * max_d + dd] = a3[j];
        }
    }
    sync_cube();
    sdpa_warp_reduce_write::<F>(
        &s_m, &s_l, &s_acc, out, o3_base, d, wid, lane, plane, n_warps, max_d, d_per_lane,
    );
}

/// Shared memory bytes used by [`vision_delta_sdpa_blk`] and [`vision_delta_sdpa_tile4_blk`].
///
/// - `CUDA / ROCm / Metal` (`nt = 128, max_d = 128`): **`2,080 B`** (`2.03 KiB`).
/// - `Vulkan / DX12 / WebGPU` (`nt = 64, max_d = 128`): **`5,376 B`** (`5.25 KiB`);
///   (`nt = 128, max_d = 128`): **`10,240 B`** (`10.0 KiB`).
/// Strictly `< 16 KiB` WebGPU minimum ceiling across all 18 [`crate::target::TargetProfile`]s!
#[inline]
pub const fn vision_delta_sdpa_blk_shared_bytes(max_d: usize, nt: usize, tgt: Target) -> usize {
    match tgt {
        Target::Cuda | Target::Rocm | Target::Metal => {
            let max_warps = nt.div_ceil(32);
            (2 * max_warps + max_warps * max_d) * std::mem::size_of::<f32>()
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => {
            (max_d + 2 * nt + nt * 17) * std::mem::size_of::<f32>()
        }
    }
}
