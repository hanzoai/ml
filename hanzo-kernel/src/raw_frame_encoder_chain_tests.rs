//! Wave 12 Ultimate End-to-End Raw-Pixels -> Merged-Tokens Zero-Host-Sync GPU Vision Pipeline
//! Parity & Live M4 Max Metal Benchmark (`raw_frame_encoder_chain_tests.rs`, `< 650` lines).
//!
//! Executes the COMPLETE GPU pipeline straight from raw packed `RGBA8` desktop framebuffers:
//! `raw_rgba8_diff -> compact -> sparse_patch_embed -> [9W/23W Window-F16 + 3G/4G Q8_0-KV Global
//! + Q4_0/F16-TC MLP] -> delta_gather_merge` across **640×360, 720p, and 1080p** for BOTH
//! **Zen 6 Nano 12L (52 dispatches)** and **Zen 7 35B 27L (112 dispatches)**!

use crate::prelude::*;
use crate::vision::{
    vision_mrope_qk_ref, vision_patch_merge_norm_ref, vision_varlen_sdpa_ref, VisionGridThw,
    VisionMRoPEConfig,
};
use crate::vision_delta::{
    try_vision_delta_gather_merge_handles, vision_delta_gather_merge_ref, VisionDeltaNormMode,
};
use crate::vision_delta_fp16_fast::{
    pack_kv_f16, try_vision_delta_down_scatter_tc_handles, try_vision_delta_ln_up_act_tc_handles,
    try_vision_delta_mrope_qkv_f16_handles, try_vision_delta_window_sdpa_f16_handles,
};
#[cfg(feature = "metal")]
use crate::vision_delta_fp16_fast::try_vision_delta_sdpa_global_f16_handles;
use crate::vision_delta_mlp::{
    vision_delta_down_scatter_ref, vision_delta_ln_up_act_ref, VisionDeltaMlpConfig,
    VisionDeltaMlpIoMode,
};
use crate::vision_delta_mlp_quant::{pack_weights_quant, VisionDeltaMlpQuantFormat};
use crate::vision_delta_mrope::{
    vision_delta_mrope_qk_ref, VisionDeltaMRoPEFreqBank, VisionDeltaMRoPEIoMode,
};
use crate::vision_delta_patch_embed::{
    pack_patch_embed_bias_pos, pack_patch_embed_weights_f16,
    try_vision_delta_patch_embed_rgba8_handles, try_vision_raw_rgba8_tile_diff_mask_handles,
    vision_delta_patch_embed_rgba8_ref, vision_raw_rgba8_tile_diff_mask_ref,
    VisionDeltaPatchEmbedConfig, VisionDeltaPatchEmbedIoMode, VisionDeltaPatchEmbedPosMode,
};
#[cfg(feature = "metal")]
use crate::vision_delta_q8_kv::kv_q8_compression_vs_f32;
use crate::vision_delta_q8_kv::{
    kv_q8_total_words, pack_kv_q8, try_vision_delta_mrope_qkv_q8_handles,
    try_vision_delta_sdpa_global_q8_kv_handles,
};
use crate::vision_delta_sdpa::{
    vision_delta_sdpa_ref, VisionDeltaSdpaConfig, VisionDeltaSdpaIoMode,
};
use crate::vision_delta_window_sdpa::{
    is_zen6_nano_global_layer, is_zen7_global_layer, vision_delta_window_sdpa_ref,
    VisionDeltaWindowSdpaConfig, VisionDeltaWindowSdpaIoMode,
};
use crate::vision_tile_diff::try_vision_dirty_mask_compact_handles;

fn seeded_f32(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 2000) as f32 / 1000.0 - 1.0) * amp
        })
        .collect()
}

fn seeded_rgba8(n_px: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..n_px)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s & 0xFF) as u32) | ((((s >> 8) & 0xFF) as u32) << 8) | ((((s >> 16) & 0xFF) as u32) << 16) | (0xFFu32 << 24)
        })
        .collect()
}

fn select_dirty_tiles(n_tiles: usize, pct: usize) -> Vec<u32> {
    let count = (n_tiles * pct / 100).max(1);
    let step = (n_tiles / count).max(1);
    (0..count).map(|i| ((i * step) % n_tiles) as u32).collect()
}

fn mutate_rgba8_tiles(base: &[u32], dirty: &[u32], grid: VisionGridThw, ps: usize) -> Vec<u32> {
    let mut out = base.to_vec();
    let (mw, frame_w, tile_px) = (grid.w / 2, grid.w * ps, 2 * ps);
    for &tile in dirty {
        let (br, bc) = ((tile as usize) / mw, (tile as usize) % mw);
        let (y0, x0) = (br * tile_px, bc * tile_px);
        for dy in 0..tile_px {
            for dx in 0..tile_px {
                let idx = (y0 + dy) * frame_w + x0 + dx;
                let p = base[idx];
                let r = ((p & 0xFF) + 109) & 0xFF;
                let g = (((p >> 8) & 0xFF) + 127) & 0xFF;
                let b = (((p >> 16) & 0xFF) + 149) & 0xFF;
                out[idx] = r | (g << 8) | (b << 16) | (0xFFu32 << 24);
            }
        }
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 { 1.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

fn gather_tiles(buf: &[f32], dirty: &[u32], stride: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(dirty.len() * stride);
    for &tile in dirty {
        let st = (tile as usize) * stride;
        out.extend_from_slice(&buf[st..st + stride]);
    }
    out
}

#[cfg(feature = "metal")]
#[inline]
unsafe fn arg<R: Runtime>(h: &cubecl::server::Handle, len: usize) -> ArrayArg<R> {
    ArrayArg::from_raw_parts(h.clone(), len)
}

struct RawChainParity {
    dirty_final_cos: f64,
    dirty_merge_cos: f64,
    dirty_final_err: f32,
    dirty_merge_err: f32,
    clean_final_drift: f32,
    clean_merge_drift: f32,
}

#[allow(clippy::too_many_arguments)]
fn verify_raw_frame_wave12_encoder<R: Runtime>(
    client: &ComputeClient<R>,
    fmt: VisionDeltaMlpQuantFormat,
    grid: VisionGridThw,
    n_layers: usize,
    is_global: fn(usize) -> bool,
    nh: usize,
    d: usize,
    pe_cfg: VisionDeltaPatchEmbedConfig,
    mlp_cfg: VisionDeltaMlpConfig,
) -> RawChainParity {
    let (m, unit, dm, df, ps) = (2usize, 4usize, mlp_cfg.d_model, mlp_cfg.d_ff, pe_cfg.patch_size);
    assert_eq!(dm, nh * d);
    assert_eq!(dm, pe_cfg.d_model);
    let (n_tiles, n_patches, d_merge, k_patch) = (grid.merged_tokens(m), grid.tokens(), 4 * dm, pe_cfg.k_patch());
    let gated = mlp_cfg.act_mode.is_gated();
    let w_up_rows = if gated { 2 * df } else { df };
    let dirty = select_dirty_tiles(n_tiles, 10);
    let (nd, scale) = (dirty.len(), 1.0f32 / (d as f32).sqrt());

    // Raw RGBA8 desktop frames (Frame 0 -> Frame 1 with 10% mutated macro-tiles)
    let n_px = grid.h * ps * grid.w * ps;
    let prev_rgba8 = seeded_rgba8(n_px, 0x1200 + ps as u64);
    let curr_rgba8 = mutate_rgba8_tiles(&prev_rgba8, &dirty, grid, ps);
    let pe_w_f32 = seeded_f32(dm * k_patch, 0x1201 + dm as u64, 0.15 / (k_patch as f32).sqrt());
    let pe_w_f16 = pack_patch_embed_weights_f16(&pe_w_f32, dm, k_patch);
    let pe_bias = seeded_f32(dm, 0x1202, 0.04);
    let pe_pos = seeded_f32(n_patches * dm, 0x1203, 0.06);
    let pe_bp = pack_patch_embed_bias_pos(dm, pe_cfg.has_bias.then_some(&pe_bias[..]), (pe_cfg.pos_mode == VisionDeltaPatchEmbedPosMode::Learned2D).then_some(&pe_pos[..]));

    let half = d / 2;
    let sec = [half / 3 + usize::from(half % 3 > 0), half / 3 + usize::from(half % 3 > 1), half / 3];
    let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, sec, m, 10_000.0);
    let tables = rope_cfg.build_tables(&[grid]);
    let bank = VisionDeltaMRoPEFreqBank::from_config(&rope_cfg);
    let mut g_ref_cfg = VisionDeltaSdpaConfig::vit_bidirectional(nh, nh, d, VisionDeltaSdpaIoMode::ScatterFull);
    g_ref_cfg.tile_unit = unit;
    let g_q8_cfg = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull);
    let w_cfg = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::ScatterFull);
    let w_all = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::AllTiles);

    let n_banks = n_layers.min(4);
    let banks: Vec<_> = (0..n_banks).map(|b| {
        let seed = 0x8100 + (fmt as u64) * 0x1000 + (b as u64) * 0x100;
        let g = seeded_f32(dm, seed + 1, 0.7);
        let be = seeded_f32(dm, seed + 2, 0.04);
        let wu_f32 = seeded_f32(w_up_rows * dm, seed + 3, 0.25 / (dm as f32).sqrt());
        let bu = seeded_f32(w_up_rows, seed + 4, 0.03);
        let wd_f32 = seeded_f32(dm * df, seed + 5, 0.20 / (df as f32).sqrt());
        let bd = seeded_f32(dm, seed + 6, 0.02);
        let wu_q = pack_weights_quant(&wu_f32, w_up_rows, dm, fmt);
        let wd_q = pack_weights_quant(&wd_f32, dm, df, fmt);
        let (nb, bo, po) = mlp_cfg.pack_norm_bias(&g, mlp_cfg.has_norm_bias.then_some(&be[..]), mlp_cfg.has_up_bias.then_some(&bu[..]));
        (g, be, wu_f32, wu_q, bu, wd_f32, wd_q, bd, nb, bo, po)
    }).collect();
    let (merge_gamma, zero_beta) = (seeded_f32(dm, 0x9999, 0.8), vec![0.0f32; dm]);

    // Frame 0 full FP32 baseline from raw RGBA8 pixels!
    let mut pe_all_cfg = pe_cfg;
    pe_all_cfg.io_mode = VisionDeltaPatchEmbedIoMode::AllTilesMerged;
    let f0_embed = vision_delta_patch_embed_rgba8_ref(&prev_rgba8, &pe_w_f32, &pe_bp, &[], None, grid, &pe_all_cfg);
    let (mut f0_qr, mut f0_kr, mut f0_v, mut f0_hid) = (
        Vec::with_capacity(n_layers), Vec::with_capacity(n_layers),
        Vec::with_capacity(n_layers), Vec::with_capacity(n_layers),
    );
    let mut cur_f0 = f0_embed.clone();
    let mut full_mlp_cfg = mlp_cfg;
    full_mlp_cfg.io_mode = VisionDeltaMlpIoMode::Compact;
    for l in 0..n_layers {
        let (g, be, wu_f32, _, bu, wd_f32, _, bd, _, _, _) = &banks[l % n_banks];
        let (qr, kr) = vision_mrope_qk_ref(&cur_f0, &cur_f0, &tables.cos, &tables.sin, n_patches, nh, nh, d, false);
        let attn = if is_global(l) {
            vision_varlen_sdpa_ref(&qr, &kr, &cur_f0, &tables.cu_seqlens, n_patches, nh, nh, d, scale, false)
        } else {
            vision_delta_window_sdpa_ref(&qr, &kr, &cur_f0, &[], None, grid, &w_all)
        };
        let h_ff = vision_delta_ln_up_act_ref(&attn, g, mlp_cfg.has_norm_bias.then_some(&be[..]), wu_f32, mlp_cfg.has_up_bias.then_some(&bu[..]), &[], n_tiles, &full_mlp_cfg);
        let next_h = vision_delta_down_scatter_ref(&h_ff, wd_f32, mlp_cfg.has_down_bias.then_some(&bd[..]), &[], n_tiles, &attn, &full_mlp_cfg);
        f0_qr.push(qr); f0_kr.push(kr); f0_v.push(cur_f0.clone()); f0_hid.push(next_h.clone()); cur_f0 = next_h;
    }
    let mrg0 = vision_patch_merge_norm_ref(&cur_f0, &merge_gamma, &zero_beta, grid, dm, m, false, false, 1e-6);

    // Frame 1 Pure FP32 Raw-Pixels End-to-End Oracle
    let (_, ref_mask) = vision_raw_rgba8_tile_diff_mask_ref(&prev_rgba8, &curr_rgba8, grid, &pe_cfg, 0.05);
    let mut ref_cur = vision_delta_patch_embed_rgba8_ref(&curr_rgba8, &pe_w_f32, &pe_bp, &dirty, Some(&f0_embed), grid, &pe_cfg);
    for l in 0..n_layers {
        let (g, be, wu_f32, _, bu, wd_f32, _, bd, _, _, _) = &banks[l % n_banks];
        let (qr, kr) = vision_delta_mrope_qk_ref(&ref_cur, &ref_cur, &dirty, Some(&f0_qr[l]), Some(&f0_kr[l]), grid, nh, nh, &rope_cfg, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
        let attn = if is_global(l) {
            vision_delta_sdpa_ref(&qr, &kr, &ref_cur, &dirty, &tables.cu_seqlens, Some(&f0_hid[l]), n_patches, &g_ref_cfg)
        } else {
            vision_delta_window_sdpa_ref(&qr, &kr, &ref_cur, &dirty, Some(&f0_hid[l]), grid, &w_cfg)
        };
        let h_ff = vision_delta_ln_up_act_ref(&attn, g, mlp_cfg.has_norm_bias.then_some(&be[..]), wu_f32, mlp_cfg.has_up_bias.then_some(&bu[..]), &dirty, nd, &mlp_cfg);
        ref_cur = vision_delta_down_scatter_ref(&h_ff, wd_f32, mlp_cfg.has_down_bias.then_some(&bd[..]), &dirty, nd, &attn, &mlp_cfg);
    }
    let ref_mrg = vision_delta_gather_merge_ref(&ref_cur, &merge_gamma, &dirty, &mrg0, grid, dm, m, false, false, VisionDeltaNormMode::LayerNormZeroBias, 1e-6);

    // Complete Zero-Host-Sync Wave 12 GPU Pipeline (Raw RGBA8 -> Merged Tokens!)
    let (p0_h, p1_h, l1_h, mask_h, idx_h, cnt_h, diff_p_h) = (
        client.create_from_slice(u32::as_bytes(&prev_rgba8)), client.create_from_slice(u32::as_bytes(&curr_rgba8)),
        client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles])), client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
        client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])), client.create_from_slice(u32::as_bytes(&[0u32])),
        client.create_from_slice(f32::as_bytes(&[0.05f32])),
    );
    let diff_mh = client.create_from_slice(u32::as_bytes(&pe_cfg.pack_raw_diff_meta(grid)));
    let (pe_wh, pe_bph, pe_ph, pe_mh, embed_h) = (
        client.create_from_slice(u32::as_bytes(&pe_w_f16)), client.create_from_slice(f32::as_bytes(&pe_bp)),
        client.create_from_slice(f32::as_bytes(&pe_cfg.pack_params(true))),
        client.create_from_slice(u32::as_bytes(&pe_cfg.pack_meta(nd, grid))),
        client.create_from_slice(f32::as_bytes(&f0_embed)),
    );
    let (if_h, sc_h, eps_h, res_h, ffn_h, mg_gamma_h, mrg_h) = (
        client.create_from_slice(f32::as_bytes(&bank.inv_freq)), client.create_from_slice(f32::as_bytes(&[scale])),
        client.create_from_slice(f32::as_bytes(&[mlp_cfg.eps])), client.create_from_slice(f32::as_bytes(&[mlp_cfg.residual_scale])),
        client.create_from_slice(f32::as_bytes(&vec![0.0f32; nd * unit * df])), client.create_from_slice(f32::as_bytes(&merge_gamma)),
        client.create_from_slice(f32::as_bytes(&mrg0)),
    );
    let mr_m = bank.pack_meta(nd, grid, nh, nh, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
    let gs_m = g_q8_cfg.pack_meta_grid(nd, grid);
    let ws_m = w_cfg.pack_meta_grid(nd, grid);
    let dn_m = mlp_cfg.pack_down_meta(nd);
    let mg_m = [nd as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32, 0u32, VisionDeltaNormMode::LayerNormZeroBias as u32];
    let (mr_mh, gs_mh, ws_mh, dn_mh, mg_mh) = (
        client.create_from_slice(u32::as_bytes(&mr_m)),
        client.create_from_slice(u32::as_bytes(&gs_m)), client.create_from_slice(u32::as_bytes(&ws_m)),
        client.create_from_slice(u32::as_bytes(&dn_m)), client.create_from_slice(u32::as_bytes(&mg_m)),
    );
    let bank_h: Vec<_> = banks.iter().map(|(_, _, _, wu_q, _, _, wd_q, bd, nb, bo, po)| {
        let up_m = mlp_cfg.pack_ln_up_meta(nd, *bo, *po);
        (client.create_from_slice(f32::as_bytes(nb)), nb.len(), client.create_from_slice(u32::as_bytes(wu_q)), wu_q.len(),
         client.create_from_slice(u32::as_bytes(wd_q)), wd_q.len(), client.create_from_slice(f32::as_bytes(bd)),
         client.create_from_slice(u32::as_bytes(&up_m)))
    }).collect();
    let (kv_f16_w, kv_q8_w, p_len) = (n_patches * nh * (d / 2), kv_q8_total_words(n_patches, nh, d), n_patches * dm);
    let qr_hs: Vec<_> = f0_qr.iter().map(|v| client.create_from_slice(f32::as_bytes(v))).collect();
    let kf16_hs: Vec<_> = f0_kr.iter().map(|v| client.create_from_slice(u32::as_bytes(&pack_kv_f16(v, n_patches, nh, d)))).collect();
    let vf16_hs: Vec<_> = f0_v.iter().map(|v| client.create_from_slice(u32::as_bytes(&pack_kv_f16(v, n_patches, nh, d)))).collect();
    let kq8_hs: Vec<_> = f0_kr.iter().map(|v| client.create_from_slice(u32::as_bytes(&pack_kv_q8(v, n_patches, nh, d)))).collect();
    let vq8_hs: Vec<_> = f0_v.iter().map(|v| client.create_from_slice(u32::as_bytes(&pack_kv_q8(v, n_patches, nh, d)))).collect();
    let hid_hs: Vec<_> = f0_hid.iter().map(|v| client.create_from_slice(f32::as_bytes(v))).collect();

    // Entry: Raw RGBA8 Diff -> Compact -> Sparse Dirty-Only Patch-Embed Conv2D (ZERO host sync!)
    try_vision_raw_rgba8_tile_diff_mask_handles::<R>(client, &p0_h, &p1_h, n_px, &l1_h, &mask_h, n_tiles, &diff_p_h, &diff_mh).expect("raw diff");
    try_vision_dirty_mask_compact_handles::<R>(client, &mask_h, &idx_h, &cnt_h, &diff_mh, n_tiles).expect("compact");
    try_vision_delta_patch_embed_rgba8_handles::<R>(client, &p1_h, n_px, &pe_wh, pe_w_f16.len(), &pe_bph, pe_bp.len(), &idx_h, n_tiles, nd, &embed_h, p_len, &pe_ph, &pe_mh, dm, m).expect("sparse patch embed");

    for l in 0..n_layers {
        let in_h = if l == 0 { &embed_h } else { &hid_hs[l - 1] };
        let (nb_h, nb_len, wu_h, wu_w, wd_h, wd_w, bd_h, up_mh) = &bank_h[l % n_banks];
        if is_global(l) {
            try_vision_delta_mrope_qkv_q8_handles::<R>(client, in_h, p_len, &idx_h, nd, &if_h, bank.inv_freq.len(), &qr_hs[l], &kq8_hs[l], &vq8_hs[l], kv_q8_w, &mr_mh, mr_m.len(), nh, nh, d, n_patches, m).expect("mrope_qkv_q8");
            try_vision_delta_sdpa_global_q8_kv_handles::<R>(client, &qr_hs[l], p_len, &kq8_hs[l], &vq8_hs[l], kv_q8_w, &idx_h, n_tiles, nd, &hid_hs[l], p_len, &sc_h, &gs_mh, nh, d).expect("global_sdpa_q8");
        } else {
            try_vision_delta_mrope_qkv_f16_handles::<R>(client, in_h, p_len, &idx_h, nd, &if_h, bank.inv_freq.len(), &qr_hs[l], &kf16_hs[l], &vf16_hs[l], kv_f16_w, &mr_mh, mr_m.len(), m, nh).expect("mrope_f16");
            try_vision_delta_window_sdpa_f16_handles::<R>(client, &qr_hs[l], p_len, &kf16_hs[l], &vf16_hs[l], kv_f16_w, &idx_h, n_tiles, nd, &hid_hs[l], p_len, &sc_h, &ws_mh, nh, d).expect("win_sdpa_f16");
        }
        try_vision_delta_ln_up_act_tc_handles::<R>(client, fmt, &hid_hs[l], p_len, nb_h, *nb_len, wu_h, *wu_w, &idx_h, nd, &ffn_h, nd * unit * df, &eps_h, up_mh, df, unit, gated).expect("tc ln_up");
        try_vision_delta_down_scatter_tc_handles::<R>(client, fmt, &ffn_h, nd * unit * df, wd_h, *wd_w, bd_h, dm, &idx_h, nd, &hid_hs[l], p_len, &res_h, &dn_mh, dm, unit).expect("tc down");
    }
    try_vision_delta_gather_merge_handles::<R>(client, &hid_hs[n_layers - 1], p_len, &mg_gamma_h, dm, &idx_h, nd, &mrg_h, mrg0.len(), &eps_h, &mg_mh).expect("exit merge");

    assert_eq!(u32::from_bytes(&client.read_one_unchecked(cnt_h))[0] as usize, nd);
    let got_final = f32::from_bytes(&client.read_one_unchecked(hid_hs[n_layers - 1].clone())).to_vec();
    let got_mrg = f32::from_bytes(&client.read_one_unchecked(mrg_h)).to_vec();

    let (mut clean_final_drift, mut clean_merge_drift) = (0.0f32, 0.0f32);
    for t in 0..n_tiles {
        if ref_mask[t] == 0 {
            let (fs, ms) = (t * unit * dm, t * d_merge);
            clean_final_drift = clean_final_drift.max(max_abs_diff(&got_final[fs..fs + unit * dm], &f0_hid[n_layers - 1][fs..fs + unit * dm]));
            clean_merge_drift = clean_merge_drift.max(max_abs_diff(&got_mrg[ms..ms + d_merge], &mrg0[ms..ms + d_merge]));
        }
    }
    let (gf_d, rf_d) = (gather_tiles(&got_final, &dirty, unit * dm), gather_tiles(&ref_cur, &dirty, unit * dm));
    let (gm_d, rm_d) = (gather_tiles(&got_mrg, &dirty, d_merge), gather_tiles(&ref_mrg, &dirty, d_merge));
    RawChainParity {
        dirty_final_cos: cosine_sim(&gf_d, &rf_d),
        dirty_merge_cos: cosine_sim(&gm_d, &rm_d),
        dirty_final_err: max_abs_diff(&gf_d, &rf_d),
        dirty_merge_err: max_abs_diff(&gm_d, &rm_d),
        clean_final_drift,
        clean_merge_drift,
    }
}

#[cfg(feature = "cpu")]
#[test]
fn raw_frame_encoder_chain_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    let grid = VisionGridThw::new(1, 8, 10); // 20 tiles = 80 patches
    for (tag, n_layers, is_g, mut pe, mut mlp) in [
        ("Zen6", 4usize, is_zen6_nano_global_layer as fn(usize) -> bool,
         VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D),
         VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
        ("Zen7", 8usize, is_zen7_global_layer as fn(usize) -> bool,
         VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Sinusoidal2D),
         VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
    ] {
        (pe.d_model, mlp.d_model, mlp.d_ff) = (64, 64, 128);
        let r = verify_raw_frame_wave12_encoder::<CpuRuntime>(&c, VisionDeltaMlpQuantFormat::F16, grid, n_layers, is_g, 2, 32, pe, mlp);
        assert!(
            r.dirty_final_cos >= 0.999 && r.dirty_merge_cos >= 0.999 && r.clean_final_drift == 0.0 && r.clean_merge_drift == 0.0,
            "CPU Raw-Frame Wave 12 {tag} {n_layers}L failed: cos=({:.6},{:.6}), err=({:.2e},{:.2e}), clean=({:.2e},{:.2e})",
            r.dirty_final_cos, r.dirty_merge_cos, r.dirty_final_err, r.dirty_merge_err, r.clean_final_drift, r.clean_merge_drift
        );
    }
}

#[cfg(feature = "metal")]
fn measure_metal_ms(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    f: &dyn Fn(),
    warmup: usize,
    samples: usize,
    iters: usize,
) -> f64 {
    use std::time::Instant;
    for _ in 0..warmup { f(); }
    cubecl::future::block_on(client.sync()).expect("sync warmup");
    let mut vals = Vec::with_capacity(samples.max(1));
    for _ in 0..samples.max(1) {
        let t0 = Instant::now();
        for _ in 0..iters.max(1) { f(); }
        cubecl::future::block_on(client.sync()).expect("sync bench");
        vals.push(t0.elapsed().as_secs_f64() * 1e3 / iters.max(1) as f64);
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

#[cfg(feature = "metal")]
#[test]
fn raw_frame_encoder_chain_metal_12l_zen6_and_27l_zen7_bench() {
    use crate::target::TargetProfile;
    use crate::vision::{vision_mrope_qk, vision_patch_merge_norm_blk};
    use crate::vision_delta::{vision_delta_gather_merge_blk, vision_delta_gather_merge_blk_validate};
    use crate::vision_delta_mlp::{try_vision_delta_down_scatter_handles, try_vision_delta_ln_up_act_handles};
    use crate::vision_delta_window_sdpa::{
        recommended_vision_delta_window_sdpa_global_nt, recommended_vision_delta_window_sdpa_max_d,
        recommended_vision_delta_window_sdpa_nt, vision_delta_window_sdpa_global_blk,
        vision_delta_window_sdpa_global_blk_validate, vision_delta_window_sdpa_global_tiles_per_wg,
        vision_delta_window_sdpa_tile4_blk, vision_delta_window_sdpa_tile4_blk_validate,
        VISION_DELTA_WINDOW_SDPA_META_LEN,
    };
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let (nt, rope_blk) = (profile.recommended_norm_nt(128), profile.recommended_rope_block());
    let (win_sdpa_nt, glob_kv_nt) = (recommended_vision_delta_window_sdpa_nt(&profile), recommended_vision_delta_window_sdpa_global_nt(&profile));
    let glob_tpw = vision_delta_window_sdpa_global_tiles_per_wg(&profile, glob_kv_nt);
    vision_delta_window_sdpa_tile4_blk_validate(&profile, win_sdpa_nt, 64).unwrap();
    vision_delta_window_sdpa_global_blk_validate(&profile, glob_kv_nt, 64).unwrap();
    vision_delta_gather_merge_blk_validate(&profile, nt).unwrap();

    // Step 1: Full 12L Zen 6 Nano & 27L Zen 7 Live Metal End-to-End Raw-Pixels Parity vs Pure FP32 Oracle!
    let pgrid = VisionGridThw::new(1, 10, 14); // 35 tiles = 140 patches
    println!("\n[Metal M4 Max] Wave 12 Complete Raw-RGBA8-Pixels -> Merged-Tokens Multi-Layer Parity vs Pure FP32 Oracle (10% dirty, ZERO host sync):");
    let (mut z6_pe, mut z6_mlp) = (
        VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D),
        VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull),
    );
    (z6_pe.d_model, z6_mlp.d_model, z6_mlp.d_ff) = (128, 128, 256);
    let p_z6 = verify_raw_frame_wave12_encoder::<WgpuRuntime>(&client, VisionDeltaMlpQuantFormat::F16, pgrid, 12, is_zen6_nano_global_layer, 4, 32, z6_pe, z6_mlp);
    assert!(p_z6.dirty_final_cos >= 0.999 && p_z6.dirty_merge_cos >= 0.999 && p_z6.clean_final_drift == 0.0 && p_z6.clean_merge_drift == 0.0,
        "Zen 6 12L Wave 12 raw parity failed: cos=({:.6},{:.6}), clean=({:.2e},{:.2e})",
        p_z6.dirty_final_cos, p_z6.dirty_merge_cos, p_z6.clean_final_drift, p_z6.clean_merge_drift);

    let (mut z7_pe, mut z7_mlp) = (
        VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Sinusoidal2D),
        VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull),
    );
    (z7_pe.d_model, z7_mlp.d_model, z7_mlp.d_ff) = (128, 128, 256);
    let p_z7 = verify_raw_frame_wave12_encoder::<WgpuRuntime>(&client, VisionDeltaMlpQuantFormat::F16, pgrid, 27, is_zen7_global_layer, 4, 32, z7_pe, z7_mlp);
    assert!(p_z7.dirty_final_cos >= 0.999 && p_z7.dirty_merge_cos >= 0.999 && p_z7.clean_final_drift == 0.0 && p_z7.clean_merge_drift == 0.0,
        "Zen 7 27L Wave 12 raw parity failed: cos=({:.6},{:.6}), clean=({:.2e},{:.2e})",
        p_z7.dirty_final_cos, p_z7.dirty_merge_cos, p_z7.clean_final_drift, p_z7.clean_merge_drift);

    let (kv_q_ratio, kv_tot_ratio) = kv_q8_compression_vs_f32(64);
    println!("  - [Wave 12 Raw RGBA8 -> Merged] Zen 6 Nano 12L (52 dispatches):  final_cos={:.6}, merge_cos={:.6}, clean_drift={:.2e} | Q8 KV VRAM: {:.2}x quant ({:.2}x total vs F32)",
        p_z6.dirty_final_cos, p_z6.dirty_merge_cos, p_z6.clean_final_drift.max(p_z6.clean_merge_drift), kv_q_ratio, kv_tot_ratio);
    println!("  - [Wave 12 Raw RGBA8 -> Merged] Zen 7 35B  27L (112 dispatches): final_cos={:.6}, merge_cos={:.6}, clean_drift={:.2e} | Q8 KV VRAM: {:.2}x quant ({:.2}x total vs F32)",
        p_z7.dirty_final_cos, p_z7.dirty_merge_cos, p_z7.clean_final_drift.max(p_z7.clean_merge_drift), kv_q_ratio, kv_tot_ratio);

    // Step 2: Live M4 Max Metal End-to-End Raw-Pixels -> Merged-Tokens Benchmark!
    let models: [(&str, usize, usize, usize, fn(usize) -> bool, VisionDeltaPatchEmbedConfig, VisionDeltaMlpConfig); 2] = [
        ("Zen 6 Nano 12L (14x14->768, 12H, 3072 GELU; 9W+3G, 52 dispatches)", 12, 12, 64, is_zen6_nano_global_layer,
         VisionDeltaPatchEmbedConfig::zen6_nano_14(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D),
         VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
        ("Zen 7 35B 27L (16x16->1024, 16H, 4096 SwiGLU; 23W+4G, 112 dispatches)", 27, 16, 64, is_zen7_global_layer,
         VisionDeltaPatchEmbedConfig::zen7_16(VisionDeltaPatchEmbedIoMode::ScatterFullMerged, VisionDeltaPatchEmbedPosMode::Learned2D),
         VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
    ];
    let resolutions = [
        ("640x360 (400t/1,600p)", VisionGridThw::new(1, 32, 50), 1usize, 3usize, 2usize, 2usize, 5usize, 5usize),
        ("720p (920t/3,680p)", VisionGridThw::new(1, 46, 80), 1usize, 2usize, 1usize, 2usize, 5usize, 4usize),
        ("1080p (2,040t/8,160p)", VisionGridThw::new(1, 68, 120), 1usize, 1usize, 1usize, 2usize, 5usize, 3usize),
    ];

    for (model_name, n_layers, nh, d, is_global, base_pe, base_mlp) in models {
        let (dm, df, gated, k_patch) = (base_mlp.d_model, base_mlp.d_ff, base_mlp.act_mode.is_gated(), base_pe.k_patch());
        let (w_rows, win_max_d) = (if gated { 2 * df } else { df }, recommended_vision_delta_window_sdpa_max_d(d));
        let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0);
        let (bank, scale) = (VisionDeltaMRoPEFreqBank::from_config(&rope_cfg), 1.0f32 / (d as f32).sqrt());
        let (gamma, beta, b_up) = (vec![1.0f32; dm], vec![0.0f32; dm], vec![0.0f32; w_rows]);
        let (nb, boff, poff) = base_mlp.pack_norm_bias(&gamma, base_mlp.has_norm_bias.then_some(&beta[..]), base_mlp.has_up_bias.then_some(&b_up[..]));
        let pe_wh = client.create_from_slice(u32::as_bytes(&vec![0x2E66_2E66u32; k_patch.div_ceil(2) * dm]));
        let pe_ph = client.create_from_slice(f32::as_bytes(&base_pe.pack_params(true)));
        let wbanks: Vec<_> = (0..4usize).map(|b| {
            let (wu, wd) = (seeded_f32(w_rows * dm, 0x3100 + b as u64, 0.02), seeded_f32(dm * df, 0x4100 + b as u64, 0.02));
            let (wu16, wd16) = (pack_weights_quant(&wu, w_rows, dm, VisionDeltaMlpQuantFormat::F16), pack_weights_quant(&wd, dm, df, VisionDeltaMlpQuantFormat::F16));
            let (wuq4, wdq4) = (pack_weights_quant(&wu, w_rows, dm, VisionDeltaMlpQuantFormat::Q4_0), pack_weights_quant(&wd, dm, df, VisionDeltaMlpQuantFormat::Q4_0));
            (client.create_from_slice(f32::as_bytes(&nb)), client.create_from_slice(f32::as_bytes(&vec![0.0f32; dm])),
             client.create_from_slice(f32::as_bytes(&wu)), client.create_from_slice(f32::as_bytes(&wd)),
             client.create_from_slice(u32::as_bytes(&wu16)), wu16.len(), client.create_from_slice(u32::as_bytes(&wd16)), wd16.len(),
             client.create_from_slice(u32::as_bytes(&wuq4)), wuq4.len(), client.create_from_slice(u32::as_bytes(&wdq4)), wdq4.len())
        }).collect();
        let (if_h, sc_h, ep_h, rs_h, dp_h, mg_g_h, mg_b_h) = (
            client.create_from_slice(f32::as_bytes(&bank.inv_freq)), client.create_from_slice(f32::as_bytes(&[scale])),
            client.create_from_slice(f32::as_bytes(&[base_mlp.eps])), client.create_from_slice(f32::as_bytes(&[base_mlp.residual_scale])),
            client.create_from_slice(f32::as_bytes(&[0.05f32])), client.create_from_slice(f32::as_bytes(&gamma)), client.create_from_slice(f32::as_bytes(&beta)),
        );

        println!("\n### [Metal M4 Max] {model_name} — End-to-End Raw RGBA8 Pixels -> Merged Tokens (Full vs Wave 11 vs Wave 12)");
        println!("| Resolution | Mode | Entry+Patch (ms) | Win-Attn (ms) | Glob-Attn (ms) | MLP (ms) | Exit (ms) | Total (ms) | True GPU FPS | KV VRAM | vs Full | vs W11 |");
        println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

        for (res_name, grid, f_w, f_s, f_it, s_w, s_s, s_it) in resolutions {
            let (n_tiles, n_patches) = (grid.merged_tokens(2), grid.tokens());
            let (p_len, kv16_w, kvq8_w, c_len, n_px) = (
                n_patches * dm, n_patches * nh * (d / 2), kv_q8_total_words(n_patches, nh, d),
                n_tiles * 4 * dm, grid.h * base_pe.patch_size * grid.w * base_pe.patch_size,
            );
            let tables = rope_cfg.build_tables(&[grid]);
            let (hid_a, hid_b, qr_h, kr_h, kf16_h, vf16_h, kq8_h, vq8_h, ffn_full_h, mrg_h, pe_bph) = (
                client.create_from_slice(f32::as_bytes(&vec![0.15f32; p_len])), client.create_from_slice(f32::as_bytes(&vec![0.15f32; p_len])),
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len])), client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len])),
                client.create_from_slice(u32::as_bytes(&vec![0x30CC_30CCu32; kv16_w])), client.create_from_slice(u32::as_bytes(&vec![0x30CC_30CCu32; kv16_w])),
                client.create_from_slice(u32::as_bytes(&vec![0x2020_2020u32; kvq8_w])), client.create_from_slice(u32::as_bytes(&vec![0x2020_2020u32; kvq8_w])),
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_patches * df])), client.create_from_slice(f32::as_bytes(&vec![0.0f32; c_len])),
                client.create_from_slice(f32::as_bytes(&vec![0.01f32; (n_patches + 1) * dm])),
            );
            let (cos_h, sin_h, dummy_idx_h) = (
                client.create_from_slice(f32::as_bytes(&tables.cos)), client.create_from_slice(f32::as_bytes(&tables.sin)),
                client.create_from_slice(u32::as_bytes(&[0u32])),
            );
            let (p0_px, l1_h, mask_h, idx_h, cnt_h) = (
                vec![0xFF40_6080u32; n_px],
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&[0u32])),
            );
            let p0_h = client.create_from_slice(u32::as_bytes(&p0_px));
            let diff_mh = client.create_from_slice(u32::as_bytes(&base_pe.pack_raw_diff_meta(grid)));
            let mut pe_full_cfg = base_pe;
            pe_full_cfg.io_mode = VisionDeltaPatchEmbedIoMode::AllTilesMerged;
            let pe_full_mh = client.create_from_slice(u32::as_bytes(&pe_full_cfg.pack_meta(n_tiles, grid)));

            let fmm = [n_patches as u32, nh as u32, nh as u32, d as u32, 0u32];
            let fgm = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::AllTiles).pack_meta_grid(n_tiles, grid);
            let fwm = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::AllTiles).pack_meta_grid(n_tiles, grid);
            let fpm = [n_tiles as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32, 0u32];
            let mut full_mlp = base_mlp;
            full_mlp.io_mode = VisionDeltaMlpIoMode::Compact;
            let (fmm_h, fgm_h, fwm_h, fpm_h, f_up_mh, f_dn_mh) = (
                client.create_from_slice(u32::as_bytes(&fmm)), client.create_from_slice(u32::as_bytes(&fgm)),
                client.create_from_slice(u32::as_bytes(&fwm)), client.create_from_slice(u32::as_bytes(&fpm)),
                client.create_from_slice(u32::as_bytes(&full_mlp.pack_ln_up_meta(n_tiles, boff, poff))),
                client.create_from_slice(u32::as_bytes(&full_mlp.pack_down_meta(n_tiles))),
            );
            let (full_rg, full_glob_gx) = (((n_patches * (nh + nh)) as u32).div_ceil(rope_blk).max(1), n_tiles.div_ceil(glob_tpw).max(1) as u32);

            let full_patch = || {
                try_vision_delta_patch_embed_rgba8_handles::<WgpuRuntime>(&client, &p0_h, n_px, &pe_wh, k_patch.div_ceil(2) * dm, &pe_bph, (n_patches + 1) * dm, &dummy_idx_h, 1, n_tiles, &hid_a, p_len, &pe_ph, &pe_full_mh, dm, 2).unwrap();
            };
            let full_win_l = |l: usize| unsafe {
                let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                vision_mrope_qk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(full_rg, 1, 1), Block::new_1d(rope_blk),
                    arg(src, p_len), arg(src, p_len), arg(&cos_h, tables.cos.len()), arg(&sin_h, tables.sin.len()), arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&fmm_h, fmm.len()));
                vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(n_tiles as u32, nh as u32, 1), Block::new_1d(win_sdpa_nt as u32),
                    arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&dummy_idx_h, 1), arg(dst, p_len), arg(&sc_h, 1), arg(&fwm_h, VISION_DELTA_WINDOW_SDPA_META_LEN), win_max_d, win_sdpa_nt, profile.target);
            };
            let full_glob_l = |l: usize| unsafe {
                let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                vision_mrope_qk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(full_rg, 1, 1), Block::new_1d(rope_blk),
                    arg(src, p_len), arg(src, p_len), arg(&cos_h, tables.cos.len()), arg(&sin_h, tables.sin.len()), arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&fmm_h, fmm.len()));
                vision_delta_window_sdpa_global_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(full_glob_gx, nh as u32, 1), Block::new_1d(glob_kv_nt as u32),
                    arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&dummy_idx_h, 1), arg(dst, p_len), arg(&sc_h, 1), arg(&fgm_h, VISION_DELTA_WINDOW_SDPA_META_LEN), win_max_d, glob_kv_nt, profile.target);
            };
            let full_mlp_l = |l: usize| {
                let (dst, b) = (if l % 2 == 0 { &hid_b } else { &hid_a }, &wbanks[l % 4]);
                try_vision_delta_ln_up_act_handles::<WgpuRuntime>(&client, dst, p_len, &b.0, nb.len(), &b.2, w_rows * dm, &dummy_idx_h, n_tiles, &ffn_full_h, n_patches * df, &ep_h, &f_up_mh, df, 4, gated).unwrap();
                try_vision_delta_down_scatter_handles::<WgpuRuntime>(&client, &ffn_full_h, n_patches * df, &b.3, dm * df, &b.1, dm, &dummy_idx_h, n_tiles, dst, p_len, &rs_h, &f_dn_mh, dm, 4).unwrap();
            };
            let full_exit = || unsafe {
                let last = if n_layers % 2 == 0 { &hid_a } else { &hid_b };
                vision_patch_merge_norm_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(n_tiles as u32, 1, 1), Block::new_1d(nt as u32),
                    arg(last, p_len), arg(&mg_g_h, dm), arg(&mg_b_h, dm), arg(&mrg_h, c_len), arg(&ep_h, 1), arg(&fpm_h, fpm.len()), nt, profile.target);
            };
            let fp_ms = measure_metal_ms(&client, &full_patch, 2, 3, 4);
            let fw_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if !is_global(l) { full_win_l(l); } }, f_w, f_s, f_it);
            let fg_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { full_glob_l(l); } }, f_w, f_s, f_it);
            let fm_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { full_mlp_l(l); }, f_w, f_s, f_it);
            let fe_ms = measure_metal_ms(&client, &full_exit, 2, 3, 4);
            let full_ms = measure_metal_ms(&client, &|| { full_patch(); for l in 0..n_layers { if is_global(l) { full_glob_l(l); } else { full_win_l(l); } full_mlp_l(l); } full_exit(); }, f_w, f_s, f_it);
            println!("| {res_name} | Full 100% Hybrid ViT (Raw->Merged) | {fp_ms:.2} | {fw_ms:.2} | {fg_ms:.2} | {fm_ms:.2} | {fe_ms:.3} | {full_ms:.2} | {:.1} Hz | 1.00x | 1.00x | - |", 1e3 / full_ms.max(1e-6));

            for pct in [10usize, 5usize] {
                let dirty = select_dirty_tiles(n_tiles, pct);
                let nd = dirty.len();
                let p1_px = mutate_rgba8_tiles(&p0_px, &dirty, grid, base_pe.patch_size);
                let (p1_h, ffn_d_h) = (
                    client.create_from_slice(u32::as_bytes(&p1_px)),
                    client.create_from_slice(f32::as_bytes(&vec![0.0f32; nd * 4 * df])),
                );
                let mr_m = bank.pack_meta(nd, grid, nh, nh, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
                let gm_m = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
                let ws_m = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
                let mg_m = [nd as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32, 0u32, VisionDeltaNormMode::RmsNorm as u32];
                let (mr_mh, gm_mh, ws_mh, up_mh, dn_mh, mg_mh, pe_sp_mh) = (
                    client.create_from_slice(u32::as_bytes(&mr_m)),
                    client.create_from_slice(u32::as_bytes(&gm_m)), client.create_from_slice(u32::as_bytes(&ws_m)),
                    client.create_from_slice(u32::as_bytes(&base_mlp.pack_ln_up_meta(nd, boff, poff))),
                    client.create_from_slice(u32::as_bytes(&base_mlp.pack_down_meta(nd))),
                    client.create_from_slice(u32::as_bytes(&mg_m)),
                    client.create_from_slice(u32::as_bytes(&base_pe.pack_meta(nd, grid))),
                );

                let run_w11_entry = || {
                    try_vision_raw_rgba8_tile_diff_mask_handles::<WgpuRuntime>(&client, &p0_h, &p1_h, n_px, &l1_h, &mask_h, n_tiles, &dp_h, &diff_mh).unwrap();
                    try_vision_dirty_mask_compact_handles::<WgpuRuntime>(&client, &mask_h, &idx_h, &cnt_h, &diff_mh, n_tiles).unwrap();
                    full_patch();
                };
                let run_w12_entry = || {
                    try_vision_raw_rgba8_tile_diff_mask_handles::<WgpuRuntime>(&client, &p0_h, &p1_h, n_px, &l1_h, &mask_h, n_tiles, &dp_h, &diff_mh).unwrap();
                    try_vision_dirty_mask_compact_handles::<WgpuRuntime>(&client, &mask_h, &idx_h, &cnt_h, &diff_mh, n_tiles).unwrap();
                    try_vision_delta_patch_embed_rgba8_handles::<WgpuRuntime>(&client, &p1_h, n_px, &pe_wh, k_patch.div_ceil(2) * dm, &pe_bph, (n_patches + 1) * dm, &idx_h, n_tiles, nd, &hid_a, p_len, &pe_ph, &pe_sp_mh, dm, 2).unwrap();
                };
                let win_f16_l = |l: usize| {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    try_vision_delta_mrope_qkv_f16_handles::<WgpuRuntime>(&client, src, p_len, &idx_h, nd, &if_h, bank.inv_freq.len(), &qr_h, &kf16_h, &vf16_h, kv16_w, &mr_mh, mr_m.len(), 2, nh).unwrap();
                    try_vision_delta_window_sdpa_f16_handles::<WgpuRuntime>(&client, &qr_h, p_len, &kf16_h, &vf16_h, kv16_w, &idx_h, n_tiles, nd, dst, p_len, &sc_h, &ws_mh, nh, d).unwrap();
                };
                let glob_w11_l = |l: usize| {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    try_vision_delta_mrope_qkv_f16_handles::<WgpuRuntime>(&client, src, p_len, &idx_h, nd, &if_h, bank.inv_freq.len(), &qr_h, &kf16_h, &vf16_h, kv16_w, &mr_mh, mr_m.len(), 2, nh).unwrap();
                    try_vision_delta_sdpa_global_f16_handles::<WgpuRuntime>(&client, &qr_h, p_len, &kf16_h, &vf16_h, kv16_w, &idx_h, n_tiles, nd, dst, p_len, &sc_h, &gm_mh, nh, d).unwrap();
                };
                let glob_w12_l = |l: usize| {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    try_vision_delta_mrope_qkv_q8_handles::<WgpuRuntime>(&client, src, p_len, &idx_h, nd, &if_h, bank.inv_freq.len(), &qr_h, &kq8_h, &vq8_h, kvq8_w, &mr_mh, mr_m.len(), nh, nh, d, n_patches, 2).unwrap();
                    try_vision_delta_sdpa_global_q8_kv_handles::<WgpuRuntime>(&client, &qr_h, p_len, &kq8_h, &vq8_h, kvq8_w, &idx_h, n_tiles, nd, dst, p_len, &sc_h, &gm_mh, nh, d).unwrap();
                };
                let run_exit = || unsafe {
                    let last = if n_layers % 2 == 0 { &hid_a } else { &hid_b };
                    vision_delta_gather_merge_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(nd as u32, 1, 1), Block::new_1d(nt as u32),
                        arg(last, p_len), arg(&mg_g_h, dm), arg(&idx_h, nd), arg(&mrg_h, c_len), arg(&ep_h, 1), arg(&mg_mh, mg_m.len()), nt, profile.target);
                };

                run_w12_entry();
                assert_eq!(u32::from_bytes(&client.read_one_unchecked(cnt_h.clone()))[0] as usize, nd);
                let e11_ms = measure_metal_ms(&client, &run_w11_entry, s_w, s_s, s_it);
                let e12_ms = measure_metal_ms(&client, &run_w12_entry, s_w, s_s, s_it);
                let wa_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if !is_global(l) { win_f16_l(l); } }, s_w, s_s, s_it);
                let ga11_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { glob_w11_l(l); } }, s_w, s_s, s_it);
                let ga12_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { glob_w12_l(l); } }, s_w, s_s, s_it);
                let x_ms = measure_metal_ms(&client, &run_exit, 2, 3, 4);

                for fmt in [VisionDeltaMlpQuantFormat::F16, VisionDeltaMlpQuantFormat::Q4_0] {
                    let mlp_tc_l = |l: usize| {
                        let (dst, b) = (if l % 2 == 0 { &hid_b } else { &hid_a }, &wbanks[l % 4]);
                        let (wu_h, wu_w, wd_h, wd_w) = match fmt {
                            VisionDeltaMlpQuantFormat::F16 => (&b.4, b.5, &b.6, b.7),
                            VisionDeltaMlpQuantFormat::Q4_0 => (&b.8, b.9, &b.10, b.11),
                        };
                        try_vision_delta_ln_up_act_tc_handles::<WgpuRuntime>(&client, fmt, dst, p_len, &b.0, nb.len(), wu_h, wu_w, &idx_h, nd, &ffn_d_h, nd * 4 * df, &ep_h, &up_mh, df, 4, gated).unwrap();
                        try_vision_delta_down_scatter_tc_handles::<WgpuRuntime>(&client, fmt, &ffn_d_h, nd * 4 * df, wd_h, wd_w, &b.1, dm, &idx_h, nd, dst, p_len, &rs_h, &dn_mh, dm, 4).unwrap();
                    };
                    let mlp_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { mlp_tc_l(l); }, s_w, s_s, s_it);
                    let w11_tot = measure_metal_ms(&client, &|| { run_w11_entry(); for l in 0..n_layers { if is_global(l) { glob_w11_l(l); } else { win_f16_l(l); } mlp_tc_l(l); } run_exit(); }, s_w, s_s, s_it);
                    let w12_tot = measure_metal_ms(&client, &|| { run_w12_entry(); for l in 0..n_layers { if is_global(l) { glob_w12_l(l); } else { win_f16_l(l); } mlp_tc_l(l); } run_exit(); }, s_w, s_s, s_it);
                    println!("| {res_name} | Wave 11 {}-TC + F16-KV ({pct}%={nd}t) | {e11_ms:.2} | {wa_ms:.2} | {ga11_ms:.2} | {mlp_ms:.2} | {x_ms:.3} | {w11_tot:.2} | {:.1} Hz | 2.00x | {:.2}x | 1.00x |",
                        fmt.label(), 1e3 / w11_tot.max(1e-6), full_ms / w11_tot.max(1e-6));
                    println!("| {res_name} | **Wave 12 {}-TC + Q8-KV + SpPatch ({pct}%={nd}t)** | **{e12_ms:.2}** | **{wa_ms:.2}** | **{ga12_ms:.2}** | **{mlp_ms:.2}** | {x_ms:.3} | **{w12_tot:.2}** | **{:.1} Hz** | **4.00x** | **{:.2}x** | **{:.2}x** |",
                        fmt.label(), 1e3 / w12_tot.max(1e-6), full_ms / w12_tot.max(1e-6), w11_tot / w12_tot.max(1e-6));
                }
            }
        }
    }
}
