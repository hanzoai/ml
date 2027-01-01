//! Wave 11 Final Midnight Crown-Jewel Live M4 Max Metal Benchmarks & Multi-Layer Parity:
//! Full `FP16` Tensor-Core (`simdgroup_half8x8`) + Packed-`F16` Global/Window KV Hybrid
//! 12L Zen 6 Nano (`51` dispatches) & 27L Zen 7 35B (`111` dispatches) `DeltaViT` Encoders!
//!
//! Compares **Full 100% Hybrid `F32` ViT** vs **Wave 9 Hybrid `F32`** vs **Wave 10 Hybrid
//! `F16`/`Q4_0` (`float8x8`)** vs **Wave 11 Hybrid `F16-TC`/`Q4_0-TC` (`simdgroup_half8x8` +
//! packed `F16` Global/Window KV)** across **640×360, 720p, and 1080p** with ZERO host sync!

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
    try_vision_delta_mrope_qkv_f16_handles, try_vision_delta_sdpa_global_f16_handles,
    try_vision_delta_window_sdpa_f16_handles,
};
use crate::vision_delta_mlp::{
    vision_delta_down_scatter_ref, vision_delta_ln_up_act_ref, VisionDeltaMlpConfig,
    VisionDeltaMlpIoMode,
};
use crate::vision_delta_mlp_quant::{pack_weights_quant, VisionDeltaMlpQuantFormat};
use crate::vision_delta_mrope::{
    vision_delta_mrope_qk_ref, VisionDeltaMRoPEFreqBank, VisionDeltaMRoPEIoMode,
};
use crate::vision_delta_sdpa::{
    vision_delta_sdpa_ref, VisionDeltaSdpaConfig, VisionDeltaSdpaIoMode,
};
use crate::vision_delta_window_sdpa::{
    is_zen6_nano_global_layer, is_zen7_global_layer, vision_delta_window_sdpa_ref,
    VisionDeltaWindowSdpaConfig, VisionDeltaWindowSdpaIoMode,
};
use crate::vision_tile_diff::{
    try_vision_dirty_mask_compact_handles, try_vision_tile_diff_mask_handles,
    vision_tile_diff_mask_ref,
};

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn select_dirty_tiles(n_tiles: usize, pct: usize) -> Vec<u32> {
    let count = (n_tiles * pct / 100).max(1);
    let step = (n_tiles / count).max(1);
    (0..count).map(|i| ((i * step) % n_tiles) as u32).collect()
}

fn mutate_tiles(base: &[f32], dirty: &[u32], stride: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut out = base.to_vec();
    let delta = seeded_f32(dirty.len() * stride, seed, 1.0);
    for (slot, &tile) in dirty.iter().enumerate() {
        let (dst, src) = ((tile as usize) * stride, slot * stride);
        for c in 0..stride {
            let d = delta[src + c];
            out[dst + c] = base[dst + c] + (if d >= 0.0 { d + 0.35 } else { d - 0.35 }) * amp;
        }
    }
    out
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

struct Fp16ChainParity {
    dirty_final_err: f32,
    dirty_merge_err: f32,
    clean_final_drift: f32,
    clean_merge_drift: f32,
}

#[allow(clippy::too_many_arguments)]
fn verify_fp16_hybrid_encoder<R: Runtime>(
    client: &ComputeClient<R>,
    fmt: VisionDeltaMlpQuantFormat,
    grid: VisionGridThw,
    n_layers: usize,
    is_global: fn(usize) -> bool,
    nh: usize,
    d: usize,
    mlp_cfg: VisionDeltaMlpConfig,
) -> Fp16ChainParity {
    let (m, unit, dm, df) = (2usize, 4usize, mlp_cfg.d_model, mlp_cfg.d_ff);
    assert_eq!(dm, nh * d);
    let (n_tiles, n_patches, d_merge) = (grid.merged_tokens(m), grid.tokens(), 4 * dm);
    let gated = mlp_cfg.act_mode.is_gated();
    let w_up_rows = if gated { 2 * df } else { df };
    let dirty = select_dirty_tiles(n_tiles, 10);
    let (nd, scale) = (dirty.len(), 1.0f32 / (d as f32).sqrt());

    let half = d / 2;
    let sec = [half / 3 + usize::from(half % 3 > 0), half / 3 + usize::from(half % 3 > 1), half / 3];
    let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, sec, m, 10_000.0);
    let tables = rope_cfg.build_tables(&[grid]);
    let bank = VisionDeltaMRoPEFreqBank::from_config(&rope_cfg);
    let mut g_ref_cfg = VisionDeltaSdpaConfig::vit_bidirectional(nh, nh, d, VisionDeltaSdpaIoMode::ScatterFull);
    g_ref_cfg.tile_unit = unit;
    let g_f16_cfg = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull);
    let w_cfg = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::ScatterFull);
    let w_all = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::AllTiles);

    let n_banks = n_layers.min(4);
    let banks: Vec<_> = (0..n_banks).map(|b| {
        let seed = 0x7100 + (fmt as u64) * 0x1000 + (b as u64) * 0x100;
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

    // Frame 0 full FP32 baseline caches
    let prev = seeded_f32(n_patches * dm, 0x1010, 0.5);
    let (mut f0_qr, mut f0_kr, mut f0_v, mut f0_hid) = (
        Vec::with_capacity(n_layers), Vec::with_capacity(n_layers),
        Vec::with_capacity(n_layers), Vec::with_capacity(n_layers),
    );
    let mut cur_f0 = prev.clone();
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
        let h_ff = vision_delta_ln_up_act_ref(
            &attn, g, mlp_cfg.has_norm_bias.then_some(&be[..]), wu_f32, mlp_cfg.has_up_bias.then_some(&bu[..]), &[], n_tiles, &full_mlp_cfg,
        );
        let next_h = vision_delta_down_scatter_ref(
            &h_ff, wd_f32, mlp_cfg.has_down_bias.then_some(&bd[..]), &[], n_tiles, &attn, &full_mlp_cfg,
        );
        f0_qr.push(qr); f0_kr.push(kr); f0_v.push(cur_f0.clone()); f0_hid.push(next_h.clone()); cur_f0 = next_h;
    }
    let mrg0 = vision_patch_merge_norm_ref(&cur_f0, &merge_gamma, &zero_beta, grid, dm, m, false, false, 1e-6);

    // Frame 1 pure FP32 reference oracle (for true FP16 mixed-precision vs FP32 parity!)
    let curr = mutate_tiles(&prev, &dirty, unit * dm, 0.4, 0x2020);
    let (_, ref_mask) = vision_tile_diff_mask_ref(&prev, &curr, grid, dm, m, false, 0.05);
    let mut ref_cur = curr.clone();
    for l in 0..n_layers {
        let (g, be, wu_f32, _, bu, wd_f32, _, bd, _, _, _) = &banks[l % n_banks];
        let (qr, kr) = vision_delta_mrope_qk_ref(
            &ref_cur, &ref_cur, &dirty, Some(&f0_qr[l]), Some(&f0_kr[l]),
            grid, nh, nh, &rope_cfg, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0,
        );
        let attn = if is_global(l) {
            vision_delta_sdpa_ref(&qr, &kr, &ref_cur, &dirty, &tables.cu_seqlens, Some(&f0_hid[l]), n_patches, &g_ref_cfg)
        } else {
            vision_delta_window_sdpa_ref(&qr, &kr, &ref_cur, &dirty, Some(&f0_hid[l]), grid, &w_cfg)
        };
        let h_ff = vision_delta_ln_up_act_ref(
            &attn, g, mlp_cfg.has_norm_bias.then_some(&be[..]), wu_f32, mlp_cfg.has_up_bias.then_some(&bu[..]), &dirty, nd, &mlp_cfg,
        );
        ref_cur = vision_delta_down_scatter_ref(
            &h_ff, wd_f32, mlp_cfg.has_down_bias.then_some(&bd[..]), &dirty, nd, &attn, &mlp_cfg,
        );
    }
    let ref_mrg = vision_delta_gather_merge_ref(
        &ref_cur, &merge_gamma, &dirty, &mrg0, grid, dm, m, false, false, VisionDeltaNormMode::LayerNormZeroBias, 1e-6,
    );

    // GPU zero-host-sync Wave 11 execution (51 dispatches for 12L / 111 dispatches for 27L)
    let (prev_h, curr_h, l1_h, mask_h, idx_h, cnt_h, diff_p_h) = (
        client.create_from_slice(f32::as_bytes(&prev)), client.create_from_slice(f32::as_bytes(&curr)),
        client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles])), client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
        client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])), client.create_from_slice(u32::as_bytes(&[0u32])),
        client.create_from_slice(f32::as_bytes(&[0.05f32])),
    );
    let diff_mh = client.create_from_slice(u32::as_bytes(&[n_tiles as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32]));
    let (if_h, sc_h, eps_h, res_h, ffn_h, mg_gamma_h, mrg_h) = (
        client.create_from_slice(f32::as_bytes(&bank.inv_freq)), client.create_from_slice(f32::as_bytes(&[scale])),
        client.create_from_slice(f32::as_bytes(&[mlp_cfg.eps])), client.create_from_slice(f32::as_bytes(&[mlp_cfg.residual_scale])),
        client.create_from_slice(f32::as_bytes(&vec![0.0f32; nd * unit * df])), client.create_from_slice(f32::as_bytes(&merge_gamma)),
        client.create_from_slice(f32::as_bytes(&mrg0)),
    );
    let mr_m = bank.pack_meta(nd, grid, nh, nh, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
    let gs_m = g_f16_cfg.pack_meta_grid(nd, grid);
    let ws_m = w_cfg.pack_meta_grid(nd, grid);
    let dn_m = mlp_cfg.pack_down_meta(nd);
    let mg_m = [nd as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32, 0u32, VisionDeltaNormMode::LayerNormZeroBias as u32];
    let (mr_mh, gs_mh, ws_mh, dn_mh, mg_mh) = (
        client.create_from_slice(u32::as_bytes(&mr_m)), client.create_from_slice(u32::as_bytes(&gs_m)),
        client.create_from_slice(u32::as_bytes(&ws_m)), client.create_from_slice(u32::as_bytes(&dn_m)),
        client.create_from_slice(u32::as_bytes(&mg_m)),
    );
    let bank_h: Vec<_> = banks.iter().map(|(_, _, _, wu_q, _, _, wd_q, bd, nb, bo, po)| {
        let up_m = mlp_cfg.pack_ln_up_meta(nd, *bo, *po);
        (client.create_from_slice(f32::as_bytes(nb)), nb.len(), client.create_from_slice(u32::as_bytes(wu_q)), wu_q.len(),
         client.create_from_slice(u32::as_bytes(wd_q)), wd_q.len(), client.create_from_slice(f32::as_bytes(bd)),
         client.create_from_slice(u32::as_bytes(&up_m)))
    }).collect();
    let kv_f16_words = n_patches * nh * (d / 2);
    let qr_hs: Vec<_> = f0_qr.iter().map(|v| client.create_from_slice(f32::as_bytes(v))).collect();
    let kf16_hs: Vec<_> = f0_kr.iter().map(|v| client.create_from_slice(u32::as_bytes(&pack_kv_f16(v, n_patches, nh, d)))).collect();
    let vf16_hs: Vec<_> = f0_v.iter().map(|v| client.create_from_slice(u32::as_bytes(&pack_kv_f16(v, n_patches, nh, d)))).collect();
    let hid_hs: Vec<_> = f0_hid.iter().map(|v| client.create_from_slice(f32::as_bytes(v))).collect();

    try_vision_tile_diff_mask_handles::<R>(client, &prev_h, &curr_h, curr.len(), &l1_h, &mask_h, n_tiles, &diff_p_h, &diff_mh).expect("entry diff");
    try_vision_dirty_mask_compact_handles::<R>(client, &mask_h, &idx_h, &cnt_h, &diff_mh, n_tiles).expect("entry compact");

    for l in 0..n_layers {
        let in_h = if l == 0 { &curr_h } else { &hid_hs[l - 1] };
        let (nb_h, nb_len, wu_h, wu_w, wd_h, wd_w, bd_h, up_mh) = &bank_h[l % n_banks];
        try_vision_delta_mrope_qkv_f16_handles::<R>(
            client, in_h, curr.len(), &idx_h, nd, &if_h, bank.inv_freq.len(),
            &qr_hs[l], &kf16_hs[l], &vf16_hs[l], kv_f16_words, &mr_mh, mr_m.len(), m, nh,
        ).expect("layer mrope_qkv_f16");
        if is_global(l) {
            try_vision_delta_sdpa_global_f16_handles::<R>(
                client, &qr_hs[l], curr.len(), &kf16_hs[l], &vf16_hs[l], kv_f16_words, &idx_h, n_tiles, nd,
                &hid_hs[l], curr.len(), &sc_h, &gs_mh, nh, d,
            ).expect("layer global sdpa f16");
        } else {
            try_vision_delta_window_sdpa_f16_handles::<R>(
                client, &qr_hs[l], curr.len(), &kf16_hs[l], &vf16_hs[l], kv_f16_words, &idx_h, n_tiles, nd,
                &hid_hs[l], curr.len(), &sc_h, &ws_mh, nh, d,
            ).expect("layer window sdpa f16");
        }
        try_vision_delta_ln_up_act_tc_handles::<R>(
            client, fmt, &hid_hs[l], curr.len(), nb_h, *nb_len, wu_h, *wu_w, &idx_h, nd,
            &ffn_h, nd * unit * df, &eps_h, up_mh, df, unit, gated,
        ).expect("layer tc ln_up_act");
        try_vision_delta_down_scatter_tc_handles::<R>(
            client, fmt, &ffn_h, nd * unit * df, wd_h, *wd_w, bd_h, dm, &idx_h, nd, &hid_hs[l],
            curr.len(), &res_h, &dn_mh, dm, unit,
        ).expect("layer tc down_scatter");
    }
    try_vision_delta_gather_merge_handles::<R>(
        client, &hid_hs[n_layers - 1], curr.len(), &mg_gamma_h, dm, &idx_h, nd, &mrg_h, mrg0.len(), &eps_h, &mg_mh,
    ).expect("exit merge");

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
    Fp16ChainParity {
        dirty_final_err: max_abs_diff(&gather_tiles(&got_final, &dirty, unit * dm), &gather_tiles(&ref_cur, &dirty, unit * dm)),
        dirty_merge_err: max_abs_diff(&gather_tiles(&got_mrg, &dirty, d_merge), &gather_tiles(&ref_mrg, &dirty, d_merge)),
        clean_final_drift,
        clean_merge_drift,
    }
}

#[cfg(feature = "cpu")]
#[test]
fn fp16_encoder_chain_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    let grid = VisionGridThw::new(1, 14, 18);
    for (tag, n_layers, is_g, mut cfg) in [
        ("Zen6", 4usize, is_zen6_nano_global_layer as fn(usize) -> bool, VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
        ("Zen7", 8usize, is_zen7_global_layer as fn(usize) -> bool, VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
    ] {
        (cfg.d_model, cfg.d_ff) = (64, 128);
        let r = verify_fp16_hybrid_encoder::<CpuRuntime>(&c, VisionDeltaMlpQuantFormat::F16, grid, n_layers, is_g, 2, 32, cfg);
        assert!(
            r.dirty_final_err < 2e-3 && r.dirty_merge_err < 2e-3 && r.clean_final_drift == 0.0 && r.clean_merge_drift == 0.0,
            "CPU FP16 {tag} {n_layers}L failed: final={:.2e}, merge={:.2e}, clean=({:.2e},{:.2e})",
            r.dirty_final_err, r.dirty_merge_err, r.clean_final_drift, r.clean_merge_drift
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
fn fp16_encoder_chain_metal_12l_zen6_and_27l_zen7_bench() {
    use crate::target::TargetProfile;
    use crate::vision::{vision_mrope_qk, vision_patch_merge_norm_blk};
    use crate::vision_delta::{vision_delta_gather_merge_blk, vision_delta_gather_merge_blk_validate};
    use crate::vision_delta_mlp::{try_vision_delta_down_scatter_handles, try_vision_delta_ln_up_act_handles};
    use crate::vision_delta_mlp_quant::{try_vision_delta_down_scatter_quant_handles, try_vision_delta_ln_up_act_quant_handles};
    use crate::vision_delta_mrope::{vision_delta_mrope_qk_blk, vision_delta_mrope_qk_blk_validate, VISION_DELTA_MROPE_MAX_D, VISION_DELTA_MROPE_MAX_UNIT};
    use crate::vision_delta_window_sdpa::{
        recommended_vision_delta_window_sdpa_global_nt, recommended_vision_delta_window_sdpa_max_d,
        recommended_vision_delta_window_sdpa_nt, vision_delta_window_sdpa_global_blk,
        vision_delta_window_sdpa_global_blk_validate, vision_delta_window_sdpa_global_tiles_per_wg,
        vision_delta_window_sdpa_tile4_blk, vision_delta_window_sdpa_tile4_blk_validate,
        VISION_DELTA_WINDOW_SDPA_META_LEN,
    };
    use crate::vision_tile_diff::{vision_dirty_mask_compact_blk, vision_tile_diff_mask_blk, vision_tile_diff_mask_blk_validate};
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let (nt, rope_blk) = (profile.recommended_norm_nt(128), profile.recommended_rope_block());
    let (win_sdpa_nt, glob_kv_nt) = (recommended_vision_delta_window_sdpa_nt(&profile), recommended_vision_delta_window_sdpa_global_nt(&profile));
    let glob_tpw = vision_delta_window_sdpa_global_tiles_per_wg(&profile, glob_kv_nt);
    vision_tile_diff_mask_blk_validate(&profile, nt).unwrap();
    vision_delta_mrope_qk_blk_validate(&profile, nt, VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2).unwrap();
    vision_delta_window_sdpa_tile4_blk_validate(&profile, win_sdpa_nt, 64).unwrap();
    vision_delta_window_sdpa_global_blk_validate(&profile, glob_kv_nt, 64).unwrap();
    vision_delta_gather_merge_blk_validate(&profile, nt).unwrap();

    // Step 1: Full 12L Zen 6 Nano & 27L Zen 7 Live Metal End-to-End Parity vs Pure FP32 Reference!
    let pgrid = VisionGridThw::new(1, 14, 18);
    println!("\n[Metal M4 Max] Wave 11 Full FP16-TC + F16-KV Hybrid DeltaViT Multi-Layer Parity vs Pure FP32 Oracle (1x14x18 = 63t, 10% dirty, ZERO host sync):");
    let mut z6_p = VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull);
    (z6_p.d_model, z6_p.d_ff) = (128, 256);
    let p_z6 = verify_fp16_hybrid_encoder::<WgpuRuntime>(&client, VisionDeltaMlpQuantFormat::F16, pgrid, 12, is_zen6_nano_global_layer, 4, 32, z6_p);
    assert!(p_z6.dirty_final_err < 2e-3 && p_z6.dirty_merge_err < 2e-3 && p_z6.clean_final_drift == 0.0 && p_z6.clean_merge_drift == 0.0,
        "Zen 6 12L FP16 parity failed: final={:.2e}, merge={:.2e}, clean=({:.2e},{:.2e})",
        p_z6.dirty_final_err, p_z6.dirty_merge_err, p_z6.clean_final_drift, p_z6.clean_merge_drift);

    let mut z7_p = VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull);
    (z7_p.d_model, z7_p.d_ff) = (128, 256);
    let p_z7 = verify_fp16_hybrid_encoder::<WgpuRuntime>(&client, VisionDeltaMlpQuantFormat::F16, pgrid, 27, is_zen7_global_layer, 4, 32, z7_p);
    assert!(p_z7.dirty_final_err < 2e-3 && p_z7.dirty_merge_err < 2e-3 && p_z7.clean_final_drift == 0.0 && p_z7.clean_merge_drift == 0.0,
        "Zen 7 27L FP16 parity failed: final={:.2e}, merge={:.2e}, clean=({:.2e},{:.2e})",
        p_z7.dirty_final_err, p_z7.dirty_merge_err, p_z7.clean_final_drift, p_z7.clean_merge_drift);
    println!("  - [F16-TC + F16-KV] Zen 6 Nano 12L (51 dispatches):  dirty_final={:.2e}, dirty_merge={:.2e}, clean_drift={:.2e}",
        p_z6.dirty_final_err, p_z6.dirty_merge_err, p_z6.clean_final_drift.max(p_z6.clean_merge_drift));
    println!("  - [F16-TC + F16-KV] Zen 7 35B  27L (111 dispatches): dirty_final={:.2e}, dirty_merge={:.2e}, clean_drift={:.2e}",
        p_z7.dirty_final_err, p_z7.dirty_merge_err, p_z7.clean_final_drift.max(p_z7.clean_merge_drift));

    // Step 2: Live M4 Max Metal Complete Encoder Benchmark: Full F32 vs Wave 9 vs Wave 10 vs Wave 11!
    let models: [(&str, usize, usize, usize, fn(usize) -> bool, VisionDeltaMlpConfig); 2] = [
        ("Zen 6 Nano 12L (768, 12H, 3072 GELU; 9W+3G, 51 dispatches)", 12, 12, 64, is_zen6_nano_global_layer, VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
        ("Zen 7 35B 27L (1024, 16H, 4096 SwiGLU; 23W+4G, 111 dispatches)", 27, 16, 64, is_zen7_global_layer, VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
    ];
    let resolutions = [
        ("640x360 (400t/1,600p)", VisionGridThw::new(1, 32, 50), 1usize, 3usize, 2usize, 2usize, 3usize, 5usize),
        ("720p (920t/3,680p)", VisionGridThw::new(1, 46, 80), 1usize, 2usize, 1usize, 2usize, 3usize, 4usize),
        ("1080p (2,040t/8,160p)", VisionGridThw::new(1, 68, 120), 1usize, 1usize, 1usize, 1usize, 3usize, 3usize),
    ];

    for (model_name, n_layers, nh, d, is_global, base_mlp) in models {
        let (dm, df, gated) = (base_mlp.d_model, base_mlp.d_ff, base_mlp.act_mode.is_gated());
        let (w_rows, win_max_d) = (if gated { 2 * df } else { df }, recommended_vision_delta_window_sdpa_max_d(d));
        let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0);
        let (bank, scale) = (VisionDeltaMRoPEFreqBank::from_config(&rope_cfg), 1.0f32 / (d as f32).sqrt());
        let (gamma, beta, b_up) = (vec![1.0f32; dm], vec![0.0f32; dm], vec![0.0f32; w_rows]);
        let (nb, boff, poff) = base_mlp.pack_norm_bias(&gamma, base_mlp.has_norm_bias.then_some(&beta[..]), base_mlp.has_up_bias.then_some(&b_up[..]));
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

        println!("\n### [Metal M4 Max] {model_name} — Wave 11 (`F16-TC`/`Q4_0-TC` + `F16` KV) vs Wave 10 vs Wave 9 vs Full Hybrid `F32` ViT");
        println!("| Resolution | Mode | Entry (ms) | Win-Attn (ms) | Glob-Attn (ms) | MLP (ms) | Exit (ms) | Total (ms) | True GPU FPS | vs Full | vs W10 |");
        println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

        for (res_name, grid, f_w, f_s, f_it, s_w, s_s, s_it) in resolutions {
            let (n_tiles, n_patches) = (grid.merged_tokens(2), grid.tokens());
            let (p_len, kv16_w, c_len, tables) = (n_patches * dm, n_patches * nh * (d / 2), n_tiles * 4 * dm, rope_cfg.build_tables(&[grid]));
            let (hid_a, hid_b, qr_h, kr_h, kf16_h, vf16_h, ffn_full_h, mrg_h) = (
                client.create_from_slice(f32::as_bytes(&vec![0.15f32; p_len])), client.create_from_slice(f32::as_bytes(&vec![0.15f32; p_len])),
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len])), client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len])),
                client.create_from_slice(u32::as_bytes(&vec![0x30CC_30CCu32; kv16_w])), client.create_from_slice(u32::as_bytes(&vec![0x30CC_30CCu32; kv16_w])),
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_patches * df])), client.create_from_slice(f32::as_bytes(&vec![0.0f32; c_len])),
            );
            let (cos_h, sin_h, dummy_idx_h) = (
                client.create_from_slice(f32::as_bytes(&tables.cos)), client.create_from_slice(f32::as_bytes(&tables.sin)),
                client.create_from_slice(u32::as_bytes(&[0u32])),
            );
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
            let fw_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if !is_global(l) { full_win_l(l); } }, f_w, f_s, f_it);
            let fg_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { full_glob_l(l); } }, f_w, f_s, f_it);
            let fm_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { full_mlp_l(l); }, f_w, f_s, f_it);
            let fe_ms = measure_metal_ms(&client, &full_exit, 2, 3, 4);
            let full_ms = measure_metal_ms(&client, &|| { for l in 0..n_layers { if is_global(l) { full_glob_l(l); } else { full_win_l(l); } full_mlp_l(l); } full_exit(); }, f_w, f_s, f_it);
            println!("| {res_name} | Full 100% Hybrid F32 ViT | - | {fw_ms:.2} | {fg_ms:.2} | {fm_ms:.2} | {fe_ms:.3} | {full_ms:.2} | {:.1} Hz | 1.00x | - |", 1e3 / full_ms.max(1e-6));

            let prev = vec![0.15f32; p_len];
            let (prev_h, l1_h, mask_h, idx_h, cnt_h) = (
                client.create_from_slice(f32::as_bytes(&prev)), client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])), client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&[0u32])),
            );
            let diff_m = [n_tiles as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32];
            let diff_mh = client.create_from_slice(u32::as_bytes(&diff_m));

            for pct in [10usize, 5usize] {
                let dirty = select_dirty_tiles(n_tiles, pct);
                let nd = dirty.len();
                let mut curr = prev.clone();
                for &tile in &dirty { let st = (tile as usize) * 4 * dm; curr[st..st + 4 * dm].fill(0.85f32); }
                let (curr_h, ffn_d_h) = (client.create_from_slice(f32::as_bytes(&curr)), client.create_from_slice(f32::as_bytes(&vec![0.0f32; nd * 4 * df])));
                let mr_m = bank.pack_meta(nd, grid, nh, nh, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
                let gm_m = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
                let ws_m = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
                let mg_m = [nd as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32, 0u32, VisionDeltaNormMode::RmsNorm as u32];
                let (mr_mh, gm_mh, ws_mh, up_mh, dn_mh, mg_mh) = (
                    client.create_from_slice(u32::as_bytes(&mr_m)), client.create_from_slice(u32::as_bytes(&gm_m)),
                    client.create_from_slice(u32::as_bytes(&ws_m)), client.create_from_slice(u32::as_bytes(&base_mlp.pack_ln_up_meta(nd, boff, poff))),
                    client.create_from_slice(u32::as_bytes(&base_mlp.pack_down_meta(nd))), client.create_from_slice(u32::as_bytes(&mg_m)),
                );

                let run_entry = || unsafe {
                    vision_tile_diff_mask_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(n_tiles as u32, 1, 1), Block::new_1d(nt as u32),
                        arg(&prev_h, p_len), arg(&curr_h, p_len), arg(&l1_h, n_tiles), arg(&mask_h, n_tiles), arg(&dp_h, 1), arg(&diff_mh, diff_m.len()), nt, profile.target);
                    vision_dirty_mask_compact_blk::launch_unchecked::<WgpuRuntime>(&client, Grid::Static(1, 1, 1), Block::new_1d(nt as u32),
                        arg(&mask_h, n_tiles), arg(&idx_h, n_tiles), arg(&cnt_h, 1), arg(&diff_mh, diff_m.len()));
                };
                let delta_mrope_f32_l = |l: usize| unsafe {
                    let src = if l % 2 == 0 { &hid_a } else { &hid_b };
                    vision_delta_mrope_qk_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(nd as u32, 1, 1), Block::new_1d(nt as u32),
                        arg(src, p_len), arg(src, p_len), arg(&idx_h, nd), arg(&if_h, bank.inv_freq.len()), arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&mr_mh, mr_m.len()), VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2);
                };
                let w9_glob_gx = nd.div_ceil(glob_tpw).max(1) as u32;
                let w9_glob_l = |l: usize| unsafe {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    delta_mrope_f32_l(l);
                    vision_delta_window_sdpa_global_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(w9_glob_gx, nh as u32, 1), Block::new_1d(glob_kv_nt as u32),
                        arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&idx_h, nd), arg(dst, p_len), arg(&sc_h, 1), arg(&gm_mh, VISION_DELTA_WINDOW_SDPA_META_LEN), win_max_d, glob_kv_nt, profile.target);
                };
                let w9_win_l = |l: usize| unsafe {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    delta_mrope_f32_l(l);
                    vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(nd as u32, nh as u32, 1), Block::new_1d(win_sdpa_nt as u32),
                        arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&idx_h, nd), arg(dst, p_len), arg(&sc_h, 1), arg(&ws_mh, VISION_DELTA_WINDOW_SDPA_META_LEN), win_max_d, win_sdpa_nt, profile.target);
                };
                let w11_glob_l = |l: usize| {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    try_vision_delta_mrope_qkv_f16_handles::<WgpuRuntime>(&client, src, p_len, &idx_h, nd, &if_h, bank.inv_freq.len(), &qr_h, &kf16_h, &vf16_h, kv16_w, &mr_mh, mr_m.len(), 2, nh).unwrap();
                    try_vision_delta_sdpa_global_f16_handles::<WgpuRuntime>(&client, &qr_h, p_len, &kf16_h, &vf16_h, kv16_w, &idx_h, n_tiles, nd, dst, p_len, &sc_h, &gm_mh, nh, d).unwrap();
                };
                let w11_win_l = |l: usize| {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    try_vision_delta_mrope_qkv_f16_handles::<WgpuRuntime>(&client, src, p_len, &idx_h, nd, &if_h, bank.inv_freq.len(), &qr_h, &kf16_h, &vf16_h, kv16_w, &mr_mh, mr_m.len(), 2, nh).unwrap();
                    try_vision_delta_window_sdpa_f16_handles::<WgpuRuntime>(&client, &qr_h, p_len, &kf16_h, &vf16_h, kv16_w, &idx_h, n_tiles, nd, dst, p_len, &sc_h, &ws_mh, nh, d).unwrap();
                };
                let run_exit = || unsafe {
                    let last = if n_layers % 2 == 0 { &hid_a } else { &hid_b };
                    vision_delta_gather_merge_blk::launch_unchecked::<f32, WgpuRuntime>(&client, Grid::Static(nd as u32, 1, 1), Block::new_1d(nt as u32),
                        arg(last, p_len), arg(&mg_g_h, dm), arg(&idx_h, nd), arg(&mrg_h, c_len), arg(&ep_h, 1), arg(&mg_mh, mg_m.len()), nt, profile.target);
                };

                run_entry();
                assert_eq!(u32::from_bytes(&client.read_one_unchecked(cnt_h.clone()))[0] as usize, nd);
                let e_ms = measure_metal_ms(&client, &run_entry, s_w, s_s, s_it);
                let wa9_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if !is_global(l) { w9_win_l(l); } }, s_w, s_s, s_it);
                let ga9_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { w9_glob_l(l); } }, s_w, s_s, s_it);
                let wa11_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if !is_global(l) { w11_win_l(l); } }, s_w, s_s, s_it);
                let ga11_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { w11_glob_l(l); } }, s_w, s_s, s_it);
                let x_ms = measure_metal_ms(&client, &run_exit, 2, 3, 4);

                // Wave 9 F32
                let mlp_f32_l = |l: usize| {
                    let (dst, b) = (if l % 2 == 0 { &hid_b } else { &hid_a }, &wbanks[l % 4]);
                    try_vision_delta_ln_up_act_handles::<WgpuRuntime>(&client, dst, p_len, &b.0, nb.len(), &b.2, w_rows * dm, &idx_h, nd, &ffn_d_h, nd * 4 * df, &ep_h, &up_mh, df, 4, gated).unwrap();
                    try_vision_delta_down_scatter_handles::<WgpuRuntime>(&client, &ffn_d_h, nd * 4 * df, &b.3, dm * df, &b.1, dm, &idx_h, nd, dst, p_len, &rs_h, &dn_mh, dm, 4).unwrap();
                };
                let w9_mlp_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { mlp_f32_l(l); }, s_w, s_s, s_it);
                let w9_tot_ms = measure_metal_ms(&client, &|| { run_entry(); for l in 0..n_layers { if is_global(l) { w9_glob_l(l); } else { w9_win_l(l); } mlp_f32_l(l); } run_exit(); }, s_w, s_s, s_it);
                println!("| {res_name} | Wave 9 Hybrid F32 ({pct}%={nd}t) | {e_ms:.3} | {wa9_ms:.2} | {ga9_ms:.2} | {w9_mlp_ms:.2} | {x_ms:.3} | {w9_tot_ms:.2} | {:.1} Hz | {:.2}x | - |",
                    1e3 / w9_tot_ms.max(1e-6), full_ms / w9_tot_ms.max(1e-6));

                // Wave 10 Q4_0 (float8x8) baseline + Wave 11 F16-TC & Q4_0-TC (half8x8 + F16 Global/Win KV)
                let mlp_w10_q4_l = |l: usize| {
                    let (dst, b) = (if l % 2 == 0 { &hid_b } else { &hid_a }, &wbanks[l % 4]);
                    try_vision_delta_ln_up_act_quant_handles::<WgpuRuntime>(&client, VisionDeltaMlpQuantFormat::Q4_0, dst, p_len, &b.0, nb.len(), &b.8, b.9, &idx_h, nd, &ffn_d_h, nd * 4 * df, &ep_h, &up_mh, df, 4, gated).unwrap();
                    try_vision_delta_down_scatter_quant_handles::<WgpuRuntime>(&client, VisionDeltaMlpQuantFormat::Q4_0, &ffn_d_h, nd * 4 * df, &b.10, b.11, &b.1, dm, &idx_h, nd, dst, p_len, &rs_h, &dn_mh, dm, 4).unwrap();
                };
                let w10_mlp_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { mlp_w10_q4_l(l); }, s_w, s_s, s_it);
                let w10_tot_ms = measure_metal_ms(&client, &|| { run_entry(); for l in 0..n_layers { if is_global(l) { w9_glob_l(l); } else { w9_win_l(l); } mlp_w10_q4_l(l); } run_exit(); }, s_w, s_s, s_it);
                println!("| {res_name} | Wave 10 Q4_0 f8x8 ({pct}%={nd}t) | {e_ms:.3} | {wa9_ms:.2} | {ga9_ms:.2} | {w10_mlp_ms:.2} | {x_ms:.3} | {w10_tot_ms:.2} | {:.1} Hz | {:.2}x | 1.00x |",
                    1e3 / w10_tot_ms.max(1e-6), full_ms / w10_tot_ms.max(1e-6));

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
                    let w11_mlp_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { mlp_tc_l(l); }, s_w, s_s, s_it);
                    let w11_tot_ms = measure_metal_ms(&client, &|| { run_entry(); for l in 0..n_layers { if is_global(l) { w11_glob_l(l); } else { w11_win_l(l); } mlp_tc_l(l); } run_exit(); }, s_w, s_s, s_it);
                    let (fps, spd_full, spd_w10) = (1e3 / w11_tot_ms.max(1e-6), full_ms / w11_tot_ms.max(1e-6), w10_tot_ms / w11_tot_ms.max(1e-6));
                    println!("| {res_name} | **Wave 11 {}-TC + F16-KV ({pct}%={nd}t)** | {e_ms:.3} | **{wa11_ms:.2}** | **{ga11_ms:.2}** | **{w11_mlp_ms:.2}** | {x_ms:.3} | **{w11_tot_ms:.2}** | **{fps:.1} Hz** | **{spd_full:.2}x** | **{spd_w10:.2}x** |",
                        fmt.label());
                }
            }
        }
    }
}
