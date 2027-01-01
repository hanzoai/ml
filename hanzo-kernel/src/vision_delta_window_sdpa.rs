//! 2D Spatial Window-Restricted Sparse `DeltaViT` FlashAttention DSL kernels.
//!
//! Implements the real **Qwen3-VL / Zen 6 Nano / Zen 7** hybrid Vision Transformer local
//! attention operator strictly for dirty `2×2` macro-tiles (`dirty_idx[0..n_dirty_tiles]`):
//!
//! - **Zen 6 Nano 12L ViT (`d=768, H=12, d_head=64, d_ff=3072`)**: 9 local `8×8` (`64`-patch)
//!   2D-windowed layers + 3 global layers `{3, 7, 11}`.
//! - **Zen 7 35B 27L ViT (`d=1024, H=16, d_head=64, d_ff=4096`)**: 23 local `8×8` (`64`-patch)
//!   2D-windowed layers + 4 global layers `{7, 15, 23, 26}`.
//!
//! Each workgroup handling dirty macro-tile `tile_id = dirty_idx[slot]` decodes `(f, ty, tx)` in
//! registers, computes its exact 2D window origin `(wy0, wx0)` and clamped `(wy1, wx1)` in `O(1)`
//! register arithmetic (**ZERO extra index buffer!**), and iterates `K`/`V` strictly over the
//! `<= win_h_tiles * win_w_tiles * 4` patches inside that 2D window of frame `f` (`127.5×` fewer
//! K/V tokens per layer at 1080p vs full-frame global attention!).
//!
//! - **Fused 2×2 Macro-Tile 4-Query Window FlashAttention (`vision_delta_window_sdpa_tile4_blk`)**:
//!   - **`cuda | rocm | metal` island**: warp-cooperative register-resident `Q0..Q3` & `A0..A3`,
//!     row-contiguous zero-division 2D window K/V iteration (`4×` K/V bandwidth reuse, zero inner
//!     barriers), zero-SRAM/zero-barrier single-warp epilogue at `nt = 32` (`0 B` SRAM) and
//!     1-barrier parallel multi-warp epilogue at `nt = 64`/`128` (`2,112 B`–`8,320 B` SRAM).
//!   - **`default` island (Vulkan / DX12 / WebGPU)**: portable `s_q[max_d]` + tree `(rm, rl)` +
//!     16-wide bank-conflict-free `sacc[nt * 17]` (`5,120 B`–`5,376 B` at `nt = 64`, `10,240 B` at
//!     `nt = 128`).
//! - **18-Target & WebGPU Min-Spec Safe**: strictly **`7` explicit storage bindings** (`<= 8`
//!   WebGPU-safe) and strictly **`< 16 KiB`** shared memory across ALL 18
//!   [`crate::target::TargetProfile`]s!

use crate::prelude::*;
use crate::vision::VisionGridThw;

#[path = "vision_delta_window_sdpa_lower.rs"]
mod lower;
pub use lower::*;

#[cfg(test)]
#[path = "vision_delta_window_sdpa_tests.rs"]
mod vision_delta_window_sdpa_tests;

/// Maximum `head_dim` supported by [`vision_delta_window_sdpa`] and
/// [`vision_delta_window_sdpa_tile4_blk`].
pub const VISION_DELTA_WINDOW_SDPA_MAX_D: usize = 128;

/// Fixed metadata length (`u32`) for [`vision_delta_window_sdpa`] and
/// [`vision_delta_window_sdpa_tile4_blk`].
pub const VISION_DELTA_WINDOW_SDPA_META_LEN: usize = 10;

/// Canonical global-attention layer indices in Zen 6 Nano 12L ViT (other 9 layers use 2D `8×8`
/// spatial window attention).
pub const ZEN6_NANO_12L_GLOBAL_LAYERS: [usize; 3] = [3, 7, 11];

/// Canonical global-attention layer indices in Zen 7 35B 27L ViT (other 23 layers use 2D `8×8`
/// spatial window attention).
pub const ZEN7_27L_GLOBAL_LAYERS: [usize; 4] = [7, 15, 23, 26];

/// Returns `true` if `layer` uses global full-frame attention in Zen 6 Nano 12L ViT.
#[inline]
pub const fn is_zen6_nano_global_layer(layer: usize) -> bool {
    layer == 3 || layer == 7 || layer == 11
}

/// Returns `true` if `layer` uses global full-frame attention in Zen 7 35B 27L ViT.
#[inline]
pub const fn is_zen7_global_layer(layer: usize) -> bool {
    layer == 7 || layer == 15 || layer == 23 || layer == 26
}

/// Addressing layout for `q` and `out` in [`vision_delta_window_sdpa`] /
/// [`vision_delta_window_sdpa_tile4_blk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VisionDeltaWindowSdpaIoMode {
    /// Compact dirty buffers: reads `q[tile_slot * 4 + sub, h, d]` and writes
    /// `out[tile_slot * 4 + sub, h, d]` while attending over `dirty_idx[tile_slot]`'s 2D window.
    Compact = 0,
    /// Compact query input, in-place full-frame scatter output: reads
    /// `q[tile_slot * 4 + sub, h, d]` and writes `out[tile_id * 4 + sub, h, d]`.
    CompactQScatterOut = 1,
    /// Persistent full-frame GPU caches: reads `q[tile_id * 4 + sub, h, d]` and writes
    /// `out[tile_id * 4 + sub, h, d]` strictly for dirty tiles, leaving clean tiles untouched
    /// (`0.00e0` drift).
    ScatterFull = 2,
    /// Full-frame 100% 2D windowed attention with zero `dirty_idx` indirection (`tile_id =
    /// tile_slot`, full `[n_full, n_heads, d]` I/O).
    AllTiles = 3,
}

/// Host configuration for 2D spatial window-restricted sparse `DeltaViT` FlashAttention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionDeltaWindowSdpaConfig {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    /// Window height in `2×2` macro-tiles (`4` = `8` patches = Qwen3-VL `112px` at `patch=14`;
    /// `8` = `16` patches).
    pub win_h_tiles: usize,
    /// Window width in `2×2` macro-tiles (`4` = `8` patches; `8` = `16` patches).
    pub win_w_tiles: usize,
    pub io_mode: VisionDeltaWindowSdpaIoMode,
}

impl VisionDeltaWindowSdpaConfig {
    /// Canonical Qwen3-VL / Zen 6 Nano / Zen 7 `8×8`-patch (`4×4` macro-tile = `64`-token) 2D
    /// spatial window attention.
    pub fn window_8x8(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        io_mode: VisionDeltaWindowSdpaIoMode,
    ) -> Self {
        Self::with_window_tiles(n_heads, n_kv_heads, head_dim, 4, 4, io_mode)
    }

    /// Larger `16×16`-patch (`8×8` macro-tile = `256`-token) 2D spatial window attention.
    pub fn window_16x16(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        io_mode: VisionDeltaWindowSdpaIoMode,
    ) -> Self {
        Self::with_window_tiles(n_heads, n_kv_heads, head_dim, 8, 8, io_mode)
    }

    /// Full-frame 2D window (`win_h_tiles = grid.h / 2`, `win_w_tiles = grid.w / 2`), bit-exact
    /// equivalent to global per-frame attention using the head-coherent `max_d`-specialized
    /// 1-barrier [`vision_delta_window_sdpa_tile4_blk`] fast path.
    pub fn full_frame(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        grid: VisionGridThw,
        io_mode: VisionDeltaWindowSdpaIoMode,
    ) -> Self {
        assert!(
            grid.h % 2 == 0 && grid.w % 2 == 0,
            "full_frame requires even grid H/W, got ({},{},{})",
            grid.t,
            grid.h,
            grid.w
        );
        Self::with_window_tiles(n_heads, n_kv_heads, head_dim, grid.h / 2, grid.w / 2, io_mode)
    }

    /// Construct with arbitrary 2D window dimensions `(win_h_tiles, win_w_tiles)` in `2×2`
    /// macro-tiles.
    pub fn with_window_tiles(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        win_h_tiles: usize,
        win_w_tiles: usize,
        io_mode: VisionDeltaWindowSdpaIoMode,
    ) -> Self {
        assert!(head_dim > 0 && head_dim <= VISION_DELTA_WINDOW_SDPA_MAX_D);
        assert!(n_kv_heads > 0 && n_heads % n_kv_heads == 0);
        assert!(win_h_tiles > 0 && win_w_tiles > 0);
        Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            win_h_tiles,
            win_w_tiles,
            io_mode,
        }
    }

    /// Pack kernel metadata `[n_dirty_tiles, grid_t, grid_h_tiles, grid_w_tiles, win_h_tiles,
    /// win_w_tiles, n_heads, n_kv_heads, head_dim, io_mode]` into a 10-element `u32` array.
    pub fn pack_meta(
        &self,
        n_dirty_tiles: usize,
        grid_t: usize,
        grid_h_tiles: usize,
        grid_w_tiles: usize,
    ) -> [u32; VISION_DELTA_WINDOW_SDPA_META_LEN] {
        assert!(grid_t > 0 && grid_h_tiles > 0 && grid_w_tiles > 0);
        [
            n_dirty_tiles as u32,
            grid_t as u32,
            grid_h_tiles as u32,
            grid_w_tiles as u32,
            self.win_h_tiles.max(1) as u32,
            self.win_w_tiles.max(1) as u32,
            self.n_heads as u32,
            self.n_kv_heads as u32,
            self.head_dim as u32,
            self.io_mode as u32,
        ]
    }

    /// Convenience wrapper deriving `(grid_t, grid.h / 2, grid.w / 2)` from a [`VisionGridThw`].
    pub fn pack_meta_grid(
        &self,
        n_dirty_tiles: usize,
        grid: VisionGridThw,
    ) -> [u32; VISION_DELTA_WINDOW_SDPA_META_LEN] {
        assert!(
            grid.h % 2 == 0 && grid.w % 2 == 0,
            "2x2 macro-tile grid ({},{},{}) must have even H and W",
            grid.t,
            grid.h,
            grid.w
        );
        self.pack_meta(n_dirty_tiles, grid.t, grid.h / 2, grid.w / 2)
    }
}

/// Safe reciprocal `1.0 / l` (returning `0.0` when `l <= 0.0`).
#[device]
fn sdpa_inv_l(l: f32) -> f32 {
    let mut inv = f32::new(0.0f32);
    if l > f32::new(0.0f32) {
        inv = f32::new(1.0f32) / l;
    }
    inv
}

/// Portable 1-thread-per-(dirty_patch, head) 2D window-restricted sparse Vision SDPA kernel
/// (CPU + general fallback).
///
/// Bindings (`7` explicit storage buffers -> WebGPU `max_bindings = 8` safe):
/// - `q`: `[n_dirty_tiles * 4, n_heads, d]` (`Compact`/`CompactQScatterOut`) or
///   `[n_full, n_heads, d]` (`ScatterFull`/`AllTiles`)
/// - `k`, `v`: full cached `[n_full, n_kv_heads, d]` in `2×2` merged-tile order
/// - `dirty_idx`: `[n_dirty_tiles]` (`u32` macro-tile indices; unused when `io_mode == AllTiles`)
/// - `out`: `[n_dirty_tiles * 4, n_heads, d]` (`Compact`) or `[n_full, n_heads, d]` (others)
/// - `params`: `[scale]` (`f32`)
/// - `meta`: `[n_dirty_tiles, grid_t, grid_h_tiles, grid_w_tiles, win_h_tiles, win_w_tiles,
///   n_heads, n_kv_heads, head_dim, io_mode]`
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu, cpu), unchecked)]
pub fn vision_delta_window_sdpa<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    dirty_idx: &Array<u32>,
    out: &mut Array<F>,
    params: &Array<f32>,
    meta: &Array<u32>,
    #[comptime] max_d: usize,
) {
    let n_dirty_tiles = meta[0] as usize;
    let grid_h_tiles = meta[2] as usize;
    let grid_w_tiles = meta[3] as usize;
    let win_h = meta[4] as usize;
    let win_w = meta[5] as usize;
    let n_heads = meta[6] as usize;
    let n_kv_heads = meta[7] as usize;
    let d = meta[8] as usize;
    let io_mode = meta[9];
    let sc = params[0];

    let n_dirty_tokens = n_dirty_tiles * 4usize;
    let row = ABSOLUTE_POS;
    if row < n_dirty_tokens * n_heads {
        let q_slot = row / n_heads;
        let h = row - q_slot * n_heads;
        let kv_h = h / (n_heads / n_kv_heads);

        let tile_slot = q_slot / 4usize;
        let sub = q_slot - tile_slot * 4usize;
        let idx_pos = select(io_mode == 3u32, 0usize, tile_slot);
        let raw_idx = dirty_idx[idx_pos] as usize;
        let tile_id = select(io_mode == 3u32, tile_slot, raw_idx);
        let full_tok = tile_id * 4usize + sub;

        let per_frame = grid_h_tiles * grid_w_tiles;
        let f = tile_id / per_frame;
        let rem = tile_id - f * per_frame;
        let ty = rem / grid_w_tiles;
        let tx = rem - ty * grid_w_tiles;

        let wy0 = (ty / win_h) * win_h;
        let rem_h = grid_h_tiles - wy0;
        let w_h = select(rem_h < win_h, rem_h, win_h);
        let wx0 = (tx / win_w) * win_w;
        let rem_w = grid_w_tiles - wx0;
        let w_w = select(rem_w < win_w, rem_w, win_w);

        let q_tok = select(io_mode >= 2u32, full_tok, q_slot);
        let out_tok = select(io_mode == 0u32, q_slot, full_tok);
        let qbase = (q_tok * n_heads + h) * d;
        let obase = (out_tok * n_heads + h) * d;

        let mut acc = Array::<f32>::new(max_d);
        for dd in 0..d {
            acc[dd] = f32::new(0.0f32);
        }
        let mut m = f32::new(-1.0e30f32);
        let mut l = f32::new(0.0f32);

        let frame_row_base = f * grid_h_tiles;
        let win_tokens = w_h * w_w * 4usize;
        for local_k in 0..win_tokens {
            let local_tile = local_k / 4usize;
            let sub_k = local_k - local_tile * 4usize;
            let dy = local_tile / w_w;
            let dx = local_tile - dy * w_w;
            let kk = ((frame_row_base + wy0 + dy) * grid_w_tiles + (wx0 + dx)) * 4usize + sub_k;
            let kbase = (kk * n_kv_heads + kv_h) * d;
            let mut score = f32::new(0.0f32);
            for dd in 0..d {
                score += f32::cast_from(q[qbase + dd]) * f32::cast_from(k[kbase + dd]);
            }
            score *= sc;
            let new_m = select(score > m, score, m);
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

/// Fused 2×2 macro-tile 4-query 2D spatial window-restricted sparse FlashAttention GPU kernel
/// (`Grid::Static(n_dirty_tiles, n_heads, 1)`).
///
/// Adjacent X workgroups share the same head `h` and adjacent spatial macro-tiles, maximizing
/// L2 cache hits across dirty tiles within the same 2D window.
///
/// - **`cuda | rocm | metal` island**:
///   - Register-resident `Q0..Q3` & `A0..A3` (`d_per_lane = ceil(max_d / 32)` -> only `16` floats
///     at `max_d = 64`, `32` at `max_d = 128`).
///   - Zero-division row-contiguous 2D window K/V iteration sharing each coalesced `K`/`V` load
///     across all 4 sub-patches (`4×` lower K/V bandwidth, zero inner `sync_cube()` barriers).
///   - Single-warp `nt = 32` fast epilogue (`0 B` SRAM, `0` barriers!) and parallel multi-warp
///     1-barrier epilogue at `nt = 64`/`128` (`2,112 B`–`8,320 B` SRAM, `< 16 KiB`).
/// - **`default` island (Vulkan / DX12 / WebGPU)**:
///   - Portable `s_q[max_d]` + tree `(rm, rl)` + 16-wide bank-conflict-free `sacc[nt * 17]`
///     (`5,120 B` at `nt = 64, max_d = 64`; `5,376 B` at `nt = 64, max_d = 128`; `< 16 KiB`).
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_window_sdpa_tile4_blk<F: Float>(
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
    let tile_slot = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let grid_h_tiles = meta[2] as usize;
    let grid_w_tiles = meta[3] as usize;
    let win_h = meta[4] as usize;
    let win_w = meta[5] as usize;
    let n_heads = meta[6] as usize;
    let n_kv_heads = meta[7] as usize;
    let d = meta[8] as usize;
    let io_mode = meta[9];
    let sc = params[0];

    let kv_h = h / (n_heads / n_kv_heads);
    let idx_pos = select(io_mode == 3u32, 0usize, tile_slot);
    let raw_idx = dirty_idx[idx_pos] as usize;
    let tile_id = select(io_mode == 3u32, tile_slot, raw_idx);
    let full_base_tok = tile_id * 4usize;

    let per_frame = grid_h_tiles * grid_w_tiles;
    let f = tile_id / per_frame;
    let rem = tile_id - f * per_frame;
    let ty = rem / grid_w_tiles;
    let tx = rem - ty * grid_w_tiles;
    let wy0 = (ty / win_h) * win_h;
    let rem_h = grid_h_tiles - wy0;
    let w_h = select(rem_h < win_h, rem_h, win_h);
    let wx0 = (tx / win_w) * win_w;
    let rem_w = grid_w_tiles - wx0;
    let w_w = select(rem_w < win_w, rem_w, win_w);
    let wy1 = wy0 + w_h;
    let frame_row_base = f * grid_h_tiles;

    let q_base_tok = select(io_mode >= 2u32, full_base_tok, tile_slot * 4usize);
    let out_base_tok = select(io_mode == 0u32, tile_slot * 4usize, full_base_tok);
    let tok_stride = n_heads * d;
    let q0_base = (q_base_tok * n_heads + h) * d;
    let o0_base = (out_base_tok * n_heads + h) * d;

    island! {
        cuda | rocm | metal => {
            let plane = PLANE_DIM as usize;
            let lane = (UNIT_POS % PLANE_DIM) as usize;
            let wid = (UNIT_POS / PLANE_DIM) as usize;
            let n_warps = (CUBE_DIM / PLANE_DIM) as usize;
            let d_per_lane = comptime!((max_d + 31) / 32);
            let max_warps = comptime!((nt + 31) / 32);

            let q1_base = q0_base + tok_stride;
            let q2_base = q1_base + tok_stride;
            let q3_base = q2_base + tok_stride;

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
                let (mut v0, mut v1, mut v2, mut v3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                if dd < d {
                    v0 = f32::cast_from(q[q0_base + dd]);
                    v1 = f32::cast_from(q[q1_base + dd]);
                    v2 = f32::cast_from(q[q2_base + dd]);
                    v3 = f32::cast_from(q[q3_base + dd]);
                }
                q0[j] = v0; q1[j] = v1; q2[j] = v2; q3[j] = v3;
                a0[j] = f32::new(0.0f32); a1[j] = f32::new(0.0f32); a2[j] = f32::new(0.0f32); a3[j] = f32::new(0.0f32);
            }

            let (mut m0, mut m1, mut m2, mut m3) = (f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32));
            let (mut l0, mut l1, mut l2, mut l3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));

            let row_tok_len = w_w * 4usize;
            let kv_tok_stride = n_kv_heads * d;
            let k_step = n_warps * kv_tok_stride;
            let kv_head_off = kv_h * d;
            let mut wy = wy0;
            while wy < wy1 {
                let row_start = ((frame_row_base + wy) * grid_w_tiles + wx0) * 4usize;
                let mut kbase = (row_start + wid) * kv_tok_stride + kv_head_off;
                let kbase_end = (row_start + row_tok_len) * kv_tok_stride + kv_head_off;
                while kbase < kbase_end {
                    let (mut p0, mut p1, mut p2, mut p3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                    #[unroll]
                    for j in 0..d_per_lane {
                        let dd = lane + j * plane;
                        if dd < d {
                            let kv = f32::cast_from(k[kbase + dd]);
                            p0 += q0[j] * kv; p1 += q1[j] * kv; p2 += q2[j] * kv; p3 += q3[j] * kv;
                        }
                    }
                    let (s0, s1, s2, s3) = (plane_sum(p0) * sc, plane_sum(p1) * sc, plane_sum(p2) * sc, plane_sum(p3) * sc);
                    let (nm0, nm1, nm2, nm3) = (select(s0 > m0, s0, m0), select(s1 > m1, s1, m1), select(s2 > m2, s2, m2), select(s3 > m3, s3, m3));
                    let (c0, w0) = ((m0 - nm0).exp(), (s0 - nm0).exp()); l0 = l0 * c0 + w0; m0 = nm0;
                    let (c1, w1) = ((m1 - nm1).exp(), (s1 - nm1).exp()); l1 = l1 * c1 + w1; m1 = nm1;
                    let (c2, w2) = ((m2 - nm2).exp(), (s2 - nm2).exp()); l2 = l2 * c2 + w2; m2 = nm2;
                    let (c3, w3) = ((m3 - nm3).exp(), (s3 - nm3).exp()); l3 = l3 * c3 + w3; m3 = nm3;
                    #[unroll]
                    for j in 0..d_per_lane {
                        let dd = lane + j * plane;
                        if dd < d {
                            let vv = f32::cast_from(v[kbase + dd]);
                            a0[j] = a0[j] * c0 + w0 * vv; a1[j] = a1[j] * c1 + w1 * vv;
                            a2[j] = a2[j] * c2 + w2 * vv; a3[j] = a3[j] * c3 + w3 * vv;
                        }
                    }
                    kbase += k_step;
                }
                wy += 1usize;
            }

            if comptime!(nt <= 32usize) {
                let (inv0, inv1, inv2, inv3) = (sdpa_inv_l(l0), sdpa_inv_l(l1), sdpa_inv_l(l2), sdpa_inv_l(l3));
                let (o1_base, o2_base, o3_base) = (o0_base + tok_stride, o0_base + 2usize * tok_stride, o0_base + 3usize * tok_stride);
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        out[o0_base + dd] = F::cast_from(a0[j] * inv0);
                        out[o1_base + dd] = F::cast_from(a1[j] * inv1);
                        out[o2_base + dd] = F::cast_from(a2[j] * inv2);
                        out[o3_base + dd] = F::cast_from(a3[j] * inv3);
                    }
                }
            } else {
                let mut s_m = SharedMemory::<f32>::new(4usize * max_warps);
                let mut s_l = SharedMemory::<f32>::new(4usize * max_warps);
                let mut s_acc = SharedMemory::<f32>::new(4usize * max_warps * max_d);
                if lane == 0usize {
                    s_m[wid] = m0;
                    s_m[max_warps + wid] = m1;
                    s_m[2usize * max_warps + wid] = m2;
                    s_m[3usize * max_warps + wid] = m3;
                    s_l[wid] = l0;
                    s_l[max_warps + wid] = l1;
                    s_l[2usize * max_warps + wid] = l2;
                    s_l[3usize * max_warps + wid] = l3;
                }
                let stride_sp = max_warps * max_d;
                let w_off = wid * max_d;
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        s_acc[w_off + dd] = a0[j];
                        s_acc[stride_sp + w_off + dd] = a1[j];
                        s_acc[2usize * stride_sp + w_off + dd] = a2[j];
                        s_acc[3usize * stride_sp + w_off + dd] = a3[j];
                    }
                }
                sync_cube();

                let mut sp = wid;
                while sp < 4usize {
                    let ml_base = sp * max_warps;
                    let acc_base = sp * stride_sp;
                    let obase = o0_base + sp * tok_stride;
                    let mut gm = f32::new(-1.0e30f32);
                    for w in 0..n_warps {
                        if s_l[ml_base + w] > f32::new(0.0f32) {
                            let mw = s_m[ml_base + w];
                            if mw > gm {
                                gm = mw;
                            }
                        }
                    }
                    let mut ltot = f32::new(0.0f32);
                    for w in 0..n_warps {
                        let lw = s_l[ml_base + w];
                        if lw > f32::new(0.0f32) {
                            ltot += lw * (s_m[ml_base + w] - gm).exp();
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
                                let lw = s_l[ml_base + w];
                                if lw > f32::new(0.0f32) {
                                    let scale_w = (s_m[ml_base + w] - gm).exp() * inv_l;
                                    sum += s_acc[acc_base + w * max_d + dd] * scale_w;
                                }
                            }
                            out[obase + dd] = F::cast_from(sum);
                        }
                    }
                    sp += n_warps;
                }
            }
        }
        default => {
            let t = UNIT_POS as usize;
            let mut s_q = SharedMemory::<f32>::new(max_d);
            let mut rm = SharedMemory::<f32>::new(nt);
            let mut rl = SharedMemory::<f32>::new(nt);
            let mut sacc = SharedMemory::<f32>::new(nt * 17usize);

            let win_tokens = (wy1 - wy0) * w_w * 4usize;

            for sp in 0..4usize {
                let qbase = q0_base + sp * tok_stride;
                let obase = o0_base + sp * tok_stride;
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
                let mut m = f32::new(-1.0e30f32);
                let mut l = f32::new(0.0f32);

                let mut local_k = t;
                while local_k < win_tokens {
                    let local_tile = local_k / 4usize;
                    let sub_k = local_k - local_tile * 4usize;
                    let dy = local_tile / w_w;
                    let dx = local_tile - dy * w_w;
                    let kk =
                        ((frame_row_base + wy0 + dy) * grid_w_tiles + (wx0 + dx)) * 4usize + sub_k;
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
                    local_k += nt;
                }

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

                for ch in 0..(d + 15) / 16 {
                    let base = ch * 16;
                    for j in 0..16usize {
                        if base + j < d {
                            sacc[t * 17usize + j] = acc[base + j] * w;
                        }
                    }
                    sync_cube();
                    if t < 16usize && base + t < d {
                        let mut sum = f32::new(0.0f32);
                        for tt in 0..nt {
                            sum += sacc[tt * 17usize + t];
                        }
                        out[obase + base + t] = F::cast_from(sum);
                    }
                    sync_cube();
                }
            }
        }
    }
}

/// Shared memory bytes used by [`vision_delta_window_sdpa_tile4_blk`].
///
/// - `CUDA / ROCm / Metal`:
///   - `nt = 32` (wave32 single-warp zero-barrier mode): **`0 B`**.
///   - `nt = 64`: **`2,112 B`** (`max_d = 64`) or **`4,160 B`** (`max_d = 128`).
///   - `nt = 128`: **`4,224 B`** (`max_d = 64`) or **`8,320 B`** (`max_d = 128`).
/// - `Vulkan / DX12 / WebGPU`:
///   - `nt = 64`: **`5,120 B`** (`max_d = 64`) or **`5,376 B`** (`max_d = 128`).
///   - `nt = 128`: **`9,984 B`** (`max_d = 64`) or **`10,240 B`** (`max_d = 128`).
/// Strictly `< 16 KiB` WebGPU minimum ceiling across all 18 [`crate::target::TargetProfile`]s!
#[inline]
pub const fn vision_delta_window_sdpa_tile4_blk_shared_bytes(
    max_d: usize,
    nt: usize,
    tgt: Target,
) -> usize {
    match tgt {
        Target::Cuda | Target::Rocm | Target::Metal => {
            if nt <= 32 {
                0
            } else {
                let max_warps = nt.div_ceil(32);
                (8 * max_warps + 4 * max_warps * max_d) * std::mem::size_of::<f32>()
            }
        }
        Target::Vulkan | Target::WebGpu | Target::Cpu => {
            (max_d + 2 * nt + nt * 17) * std::mem::size_of::<f32>()
        }
    }
}

/// Multi-warp shared-KV FlashAttention-2 GPU kernel for single-frame global layers (`{3,7,11}` in
/// Zen 6 Nano 12L; `{7,15,23,26}` in Zen 7 27L) — **`8×` lower K/V DRAM traffic**!
///
/// Each workgroup processes `n_warps` dirty `2×2` macro-tiles (`8` tiles = `32` queries at
/// `nt = 256` on wave32) simultaneously for head `h = CUBE_POS_Y`, cooperatively streaming
/// `BK`-token `K`/`V` tiles (`BK = 16` at `max_d = 64`, `BK = 8` at `max_d = 128`) into exactly
/// **`8,192 B` (`8.0 KiB < 16 KiB`)** of shared memory and reusing every DRAM byte across all `32`
/// queries (`8×` DRAM reduction vs 1-tile/WG) with 2-key block-max online softmax and **zero**
/// cross-warp epilogue reduction.
#[kernel(targets(cuda, rocm, metal, vulkan, webgpu), unchecked)]
pub fn vision_delta_window_sdpa_global_blk<F: Float>(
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
    let n_dirty_tiles = meta[0] as usize;
    let grid_h_tiles = meta[2] as usize;
    let grid_w_tiles = meta[3] as usize;
    let n_heads = meta[6] as usize;
    let n_kv_heads = meta[7] as usize;
    let d = meta[8] as usize;
    let io_mode = meta[9];
    let sc = params[0];

    let h = CUBE_POS_Y as usize;
    let kv_h = h / (n_heads / n_kv_heads);
    let n_full = grid_h_tiles * grid_w_tiles * 4usize;
    let tok_stride = n_heads * d;
    let kv_tok_stride = n_kv_heads * d;
    let kv_head_off = kv_h * d;
    let bk = comptime!(if max_d <= 64usize { 16usize } else { 8usize });

    island! {
        cuda | rocm | metal => {
            let plane = PLANE_DIM as usize;
            let lane = (UNIT_POS % PLANE_DIM) as usize;
            let wid = (UNIT_POS / PLANE_DIM) as usize;
            let n_warps = (CUBE_DIM / PLANE_DIM) as usize;
            let d_per_lane = comptime!((max_d + 31) / 32);

            let tile_slot = CUBE_POS_X as usize * n_warps + wid;
            let active = tile_slot < n_dirty_tiles;
            let safe_slot = select(active, tile_slot, 0usize);
            let idx_pos = select(io_mode == 3u32, 0usize, safe_slot);
            let raw_idx = dirty_idx[idx_pos] as usize;
            let tile_id = select(io_mode == 3u32, safe_slot, raw_idx);
            let full_base_tok = tile_id * 4usize;
            let q_base_tok = select(io_mode >= 2u32, full_base_tok, safe_slot * 4usize);
            let out_base_tok = select(io_mode == 0u32, safe_slot * 4usize, full_base_tok);
            let q0_base = (q_base_tok * n_heads + h) * d;
            let o0_base = (out_base_tok * n_heads + h) * d;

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
                let (mut v0, mut v1, mut v2, mut v3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                if active && dd < d {
                    v0 = f32::cast_from(q[q0_base + dd]);
                    v1 = f32::cast_from(q[q0_base + tok_stride + dd]);
                    v2 = f32::cast_from(q[q0_base + 2usize * tok_stride + dd]);
                    v3 = f32::cast_from(q[q0_base + 3usize * tok_stride + dd]);
                }
                q0[j] = v0; q1[j] = v1; q2[j] = v2; q3[j] = v3;
                a0[j] = f32::new(0.0f32); a1[j] = f32::new(0.0f32); a2[j] = f32::new(0.0f32); a3[j] = f32::new(0.0f32);
            }

            let (mut m0, mut m1, mut m2, mut m3) = (f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32), f32::new(-1.0e30f32));
            let (mut l0, mut l1, mut l2, mut l3) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));

            let mut s_k = SharedMemory::<f32>::new(bk * max_d);
            let mut s_v = SharedMemory::<f32>::new(bk * max_d);

            let mut k0 = 0usize;
            while k0 < n_full {
                let rem_k = n_full - k0;
                let tile_len = select(rem_k < bk, rem_k, bk);
                let mut lk = wid;
                while lk < tile_len {
                    let gbase = (k0 + lk) * kv_tok_stride + kv_head_off;
                    let s_off = lk * max_d;
                    #[unroll]
                    for j in 0..d_per_lane {
                        let dd = lane + j * plane;
                        if dd < d {
                            s_k[s_off + dd] = f32::cast_from(k[gbase + dd]);
                            s_v[s_off + dd] = f32::cast_from(v[gbase + dd]);
                        }
                    }
                    lk += n_warps;
                }
                sync_cube();

                if active {
                    // n_full = grid_h_tiles * grid_w_tiles * 4 and bk in {8, 16} -> tile_len % 4 == 0
                    let mut sk = 0usize;
                    while sk < tile_len {
                        let sb0 = sk * max_d;
                        let sb1 = sb0 + max_d;
                        let (mut p0a, mut p1a, mut p2a, mut p3a) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                        let (mut p0b, mut p1b, mut p2b, mut p3b) = (f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32), f32::new(0.0f32));
                        #[unroll]
                        for j in 0..d_per_lane {
                            let dd = lane + j * plane;
                            if dd < d {
                                let kva = s_k[sb0 + dd];
                                let kvb = s_k[sb1 + dd];
                                p0a += q0[j] * kva; p1a += q1[j] * kva; p2a += q2[j] * kva; p3a += q3[j] * kva;
                                p0b += q0[j] * kvb; p1b += q1[j] * kvb; p2b += q2[j] * kvb; p3b += q3[j] * kvb;
                            }
                        }
                        let (s0a, s1a, s2a, s3a) = (plane_sum(p0a) * sc, plane_sum(p1a) * sc, plane_sum(p2a) * sc, plane_sum(p3a) * sc);
                        let (s0b, s1b, s2b, s3b) = (plane_sum(p0b) * sc, plane_sum(p1b) * sc, plane_sum(p2b) * sc, plane_sum(p3b) * sc);

                        let bm0 = select(s0a > s0b, s0a, s0b); let nm0 = select(bm0 > m0, bm0, m0);
                        let (c0, w0a, w0b) = ((m0 - nm0).exp(), (s0a - nm0).exp(), (s0b - nm0).exp());
                        l0 = l0 * c0 + w0a + w0b; m0 = nm0;

                        let bm1 = select(s1a > s1b, s1a, s1b); let nm1 = select(bm1 > m1, bm1, m1);
                        let (c1, w1a, w1b) = ((m1 - nm1).exp(), (s1a - nm1).exp(), (s1b - nm1).exp());
                        l1 = l1 * c1 + w1a + w1b; m1 = nm1;

                        let bm2 = select(s2a > s2b, s2a, s2b); let nm2 = select(bm2 > m2, bm2, m2);
                        let (c2, w2a, w2b) = ((m2 - nm2).exp(), (s2a - nm2).exp(), (s2b - nm2).exp());
                        l2 = l2 * c2 + w2a + w2b; m2 = nm2;

                        let bm3 = select(s3a > s3b, s3a, s3b); let nm3 = select(bm3 > m3, bm3, m3);
                        let (c3, w3a, w3b) = ((m3 - nm3).exp(), (s3a - nm3).exp(), (s3b - nm3).exp());
                        l3 = l3 * c3 + w3a + w3b; m3 = nm3;

                        #[unroll]
                        for j in 0..d_per_lane {
                            let dd = lane + j * plane;
                            if dd < d {
                                let (vva, vvb) = (s_v[sb0 + dd], s_v[sb1 + dd]);
                                a0[j] = a0[j] * c0 + w0a * vva + w0b * vvb;
                                a1[j] = a1[j] * c1 + w1a * vva + w1b * vvb;
                                a2[j] = a2[j] * c2 + w2a * vva + w2b * vvb;
                                a3[j] = a3[j] * c3 + w3a * vva + w3b * vvb;
                            }
                        }
                        sk += 2usize;
                    }
                }
                sync_cube();
                k0 += bk;
            }

            if active {
                let (inv0, inv1, inv2, inv3) = (sdpa_inv_l(l0), sdpa_inv_l(l1), sdpa_inv_l(l2), sdpa_inv_l(l3));
                #[unroll]
                for j in 0..d_per_lane {
                    let dd = lane + j * plane;
                    if dd < d {
                        out[o0_base + dd] = F::cast_from(a0[j] * inv0);
                        out[o0_base + tok_stride + dd] = F::cast_from(a1[j] * inv1);
                        out[o0_base + 2usize * tok_stride + dd] = F::cast_from(a2[j] * inv2);
                        out[o0_base + 3usize * tok_stride + dd] = F::cast_from(a3[j] * inv3);
                    }
                }
            }
        }
        default => {
            let t = UNIT_POS as usize;
            let q_slot = CUBE_POS_X as usize * nt + t;
            let n_dirty_tokens = n_dirty_tiles * 4usize;
            let active = q_slot < n_dirty_tokens;
            let safe_q = select(active, q_slot, 0usize);
            let tile_slot = safe_q / 4usize;
            let sub = safe_q - tile_slot * 4usize;
            let idx_pos = select(io_mode == 3u32, 0usize, tile_slot);
            let raw_idx = dirty_idx[idx_pos] as usize;
            let tile_id = select(io_mode == 3u32, tile_slot, raw_idx);
            let full_tok = tile_id * 4usize + sub;
            let q_tok = select(io_mode >= 2u32, full_tok, safe_q);
            let out_tok = select(io_mode == 0u32, safe_q, full_tok);
            let qbase = (q_tok * n_heads + h) * d;
            let obase = (out_tok * n_heads + h) * d;

            let mut q_loc = Array::<f32>::new(max_d);
            let mut acc = Array::<f32>::new(max_d);
            for dd in 0..d {
                let mut qv = f32::new(0.0f32);
                if active {
                    qv = f32::cast_from(q[qbase + dd]);
                }
                q_loc[dd] = qv;
                acc[dd] = f32::new(0.0f32);
            }
            let mut m = f32::new(-1.0e30f32);
            let mut l = f32::new(0.0f32);

            let mut s_k = SharedMemory::<f32>::new(bk * max_d);
            let mut s_v = SharedMemory::<f32>::new(bk * max_d);

            let mut k0 = 0usize;
            while k0 < n_full {
                let rem_k = n_full - k0;
                let tile_len = select(rem_k < bk, rem_k, bk);
                let total_load = tile_len * d;
                let mut idx = t;
                while idx < total_load {
                    let lk = idx / d;
                    let dd = idx - lk * d;
                    let gbase = (k0 + lk) * kv_tok_stride + kv_head_off;
                    s_k[lk * max_d + dd] = f32::cast_from(k[gbase + dd]);
                    s_v[lk * max_d + dd] = f32::cast_from(v[gbase + dd]);
                    idx += nt;
                }
                sync_cube();
                if active {
                    for lk in 0..tile_len {
                        let sb = lk * max_d;
                        let mut score = f32::new(0.0f32);
                        for dd in 0..d {
                            score += q_loc[dd] * s_k[sb + dd];
                        }
                        score *= sc;
                        let new_m = select(score > m, score, m);
                        let corr = (m - new_m).exp();
                        let p = (score - new_m).exp();
                        l = l * corr + p;
                        for dd in 0..d {
                            acc[dd] = acc[dd] * corr + p * s_v[sb + dd];
                        }
                        m = new_m;
                    }
                }
                sync_cube();
                k0 += bk;
            }
            if active {
                let mut inv = f32::new(0.0f32);
                if l > f32::new(0.0f32) {
                    inv = f32::new(1.0f32) / l;
                }
                for dd in 0..d {
                    out[obase + dd] = F::cast_from(acc[dd] * inv);
                }
            }
        }
    }
}

/// Shared memory bytes used by [`vision_delta_window_sdpa_global_blk`]: exactly **`8,192 B`
/// (`8.0 KiB`)** across ALL 18 [`crate::target::TargetProfile`]s (`BK = 16` at `max_d = 64`,
/// `BK = 8` at `max_d = 128`, strictly `< 16 KiB` WebGPU minimum ceiling).
#[inline]
pub const fn vision_delta_window_sdpa_global_blk_shared_bytes(max_d: usize) -> usize {
    let bk = if max_d <= 64 { 16 } else { 8 };
    2 * bk * max_d * std::mem::size_of::<f32>()
}
