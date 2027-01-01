//! Real-Architecture Hybrid 2D-Window + Global 12L Zen 6 Nano & 27L Zen 7 GPU Encoder Benchmarks.
//!
//! Executes the TRUE **Qwen3-VL / Zen 6 Nano / Zen 7** hybrid Vision Transformer schedules in ONE
//! ZERO-HOST-SYNC Metal GPU command sequence:
//! - **Zen 6 Nano 12L (`d=768, H=12, d_head=64, d_ff=3072`, LN+GELU)**:
//!   9 local `8×8` (`64`-patch) 2D-windowed layers + 3 global layers `{3, 7, 11}`.
//! - **Zen 7 35B 27L (`d=1024, H=16, d_head=64, d_ff=4096`, RMS+SwiGLU)**:
//!   23 local `8×8` (`64`-patch) 2D-windowed layers + 4 global layers `{7, 15, 23, 26}`.
//!
//! Compares **Full 100% Hybrid ViT** vs **Wave 8 All-Global `DeltaViT`** vs **Wave 9 Hybrid
//! Window+Global `DeltaViT` (`10%` and `5%` dirty)** across **640×360 (`400t/1,600p`), 720p
//! (`920t/3,680p`), and 1080p (`2,040t/8,160p`)** with end-to-end parity verification (`0.00e0`
//! clean-tile drift).

use crate::prelude::*;
use crate::vision::{
    vision_mrope_qk_ref, vision_patch_merge_norm_ref, vision_varlen_sdpa_ref, VisionGridThw,
    VisionMRoPEConfig,
};
use crate::vision_delta::{
    try_vision_delta_gather_merge_handles, vision_delta_gather_merge_ref, VisionDeltaNormMode,
};
use crate::vision_delta_mlp::{
    try_vision_delta_down_scatter_handles, try_vision_delta_ln_up_act_handles,
    vision_delta_down_scatter_ref, vision_delta_ln_up_act_ref, VisionDeltaMlpConfig,
    VisionDeltaMlpIoMode,
};
use crate::vision_delta_mrope::{
    try_vision_delta_mrope_qk_handles, vision_delta_mrope_qk_ref, VisionDeltaMRoPEFreqBank,
    VisionDeltaMRoPEIoMode,
};
use crate::vision_delta_sdpa::{
    try_vision_delta_sdpa_handles, vision_delta_sdpa_ref, VisionDeltaSdpaConfig,
    VisionDeltaSdpaIoMode,
};
use crate::vision_delta_window_sdpa::{
    is_zen6_nano_global_layer, is_zen7_global_layer, try_vision_delta_window_sdpa_handles,
    vision_delta_window_sdpa_ref, VisionDeltaWindowSdpaConfig, VisionDeltaWindowSdpaIoMode,
};
use crate::vision_tile_diff::{
    try_vision_dirty_mask_compact_handles, try_vision_tile_diff_mask_handles,
    vision_tile_diff_mask_ref,
};

fn seeded_f32(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s % 2000) as f32 / 1000.0 - 1.0) * amp
    }).collect()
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

struct HybridParity {
    dirty_final_err: f32,
    dirty_merge_err: f32,
    clean_final_drift: f32,
    clean_merge_drift: f32,
}

#[allow(clippy::too_many_arguments)]
fn verify_hybrid_multilayer_encoder<R: Runtime>(
    client: &ComputeClient<R>,
    grid: VisionGridThw,
    n_layers: usize,
    is_global: fn(usize) -> bool,
    nh: usize,
    d: usize,
    mlp_cfg: VisionDeltaMlpConfig,
) -> HybridParity {
    let (m, unit, dm, df) = (2usize, 4usize, mlp_cfg.d_model, mlp_cfg.d_ff);
    assert_eq!(dm, nh * d);
    let (n_tiles, n_patches, d_merge) = (grid.merged_tokens(m), grid.tokens(), 4 * dm);
    let gated = mlp_cfg.act_mode.is_gated();
    let w_up_rows = if gated { 2 * df } else { df };
    let dirty = select_dirty_tiles(n_tiles, 10);
    let nd = dirty.len();
    let scale = 1.0f32 / (d as f32).sqrt();

    let half = d / 2;
    let sec = [half / 3 + usize::from(half % 3 > 0), half / 3 + usize::from(half % 3 > 1), half / 3];
    let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, sec, m, 10_000.0);
    let tables = rope_cfg.build_tables(&[grid]);
    let bank = VisionDeltaMRoPEFreqBank::from_config(&rope_cfg);
    let mut g_cfg = VisionDeltaSdpaConfig::vit_bidirectional(nh, nh, d, VisionDeltaSdpaIoMode::ScatterFull);
    g_cfg.tile_unit = unit;
    let w_cfg = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::ScatterFull);
    let w_all = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::AllTiles);

    let n_banks = n_layers.min(4);
    let banks: Vec<_> = (0..n_banks).map(|b| {
        let seed = 0x7100 + (b as u64) * 0x100;
        let g = seeded_f32(dm, seed + 1, 0.8);
        let be = seeded_f32(dm, seed + 2, 0.05);
        let wu = seeded_f32(w_up_rows * dm, seed + 3, 0.4 / (dm as f32).sqrt());
        let bu = seeded_f32(w_up_rows, seed + 4, 0.05);
        let wd = seeded_f32(dm * df, seed + 5, 0.25 / (df as f32).sqrt());
        let bd = seeded_f32(dm, seed + 6, 0.02);
        let (nb, bo, po) = mlp_cfg.pack_norm_bias(
            &g, mlp_cfg.has_norm_bias.then_some(&be[..]), mlp_cfg.has_up_bias.then_some(&bu[..]),
        );
        (g, be, wu, bu, wd, bd, nb, bo, po)
    }).collect();
    let merge_gamma = seeded_f32(dm, 0x9999, 0.9);
    let zero_beta = vec![0.0f32; dm];

    // Frame 0 full hybrid pass on CPU to seed persistent per-layer GPU caches
    let prev = seeded_f32(n_patches * dm, 0x1010, 0.6);
    let (mut f0_qr, mut f0_kr, mut f0_hid) = (Vec::with_capacity(n_layers), Vec::with_capacity(n_layers), Vec::with_capacity(n_layers));
    let mut cur_f0 = prev.clone();
    let mut full_mlp_cfg = mlp_cfg;
    full_mlp_cfg.io_mode = VisionDeltaMlpIoMode::Compact;
    for l in 0..n_layers {
        let (g, be, wu, bu, wd, bd, _, _, _) = &banks[l % n_banks];
        let (qr, kr) = vision_mrope_qk_ref(&cur_f0, &cur_f0, &tables.cos, &tables.sin, n_patches, nh, nh, d, false);
        let attn = if is_global(l) {
            vision_varlen_sdpa_ref(&qr, &kr, &cur_f0, &tables.cu_seqlens, n_patches, nh, nh, d, scale, false)
        } else {
            vision_delta_window_sdpa_ref(&qr, &kr, &cur_f0, &[], None, grid, &w_all)
        };
        let h_ff = vision_delta_ln_up_act_ref(
            &attn, g, mlp_cfg.has_norm_bias.then_some(&be[..]), wu, mlp_cfg.has_up_bias.then_some(&bu[..]), &[], n_tiles, &full_mlp_cfg,
        );
        let next_h = vision_delta_down_scatter_ref(
            &h_ff, wd, mlp_cfg.has_down_bias.then_some(&bd[..]), &[], n_tiles, &attn, &full_mlp_cfg,
        );
        f0_qr.push(qr);
        f0_kr.push(kr);
        f0_hid.push(next_h.clone());
        cur_f0 = next_h;
    }
    let mrg0 = vision_patch_merge_norm_ref(&cur_f0, &merge_gamma, &zero_beta, grid, dm, m, false, false, 1e-6);

    // Frame 1: mutate 10% dirty tiles & compute exact CPU multi-layer hybrid DeltaViT oracle
    let curr = mutate_tiles(&prev, &dirty, unit * dm, 0.5, 0x2020);
    let (_, ref_mask) = vision_tile_diff_mask_ref(&prev, &curr, grid, dm, m, false, 0.05);
    let mut ref_cur = curr.clone();
    for l in 0..n_layers {
        let (g, be, wu, bu, wd, bd, _, _, _) = &banks[l % n_banks];
        let (qr, kr) = vision_delta_mrope_qk_ref(
            &ref_cur, &ref_cur, &dirty, Some(&f0_qr[l]), Some(&f0_kr[l]),
            grid, nh, nh, &rope_cfg, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0,
        );
        let attn = if is_global(l) {
            vision_delta_sdpa_ref(&qr, &kr, &ref_cur, &dirty, &tables.cu_seqlens, Some(&f0_hid[l]), n_patches, &g_cfg)
        } else {
            vision_delta_window_sdpa_ref(&qr, &kr, &ref_cur, &dirty, Some(&f0_hid[l]), grid, &w_cfg)
        };
        let h_ff = vision_delta_ln_up_act_ref(
            &attn, g, mlp_cfg.has_norm_bias.then_some(&be[..]), wu, mlp_cfg.has_up_bias.then_some(&bu[..]), &dirty, nd, &mlp_cfg,
        );
        ref_cur = vision_delta_down_scatter_ref(
            &h_ff, wd, mlp_cfg.has_down_bias.then_some(&bd[..]), &dirty, nd, &attn, &mlp_cfg,
        );
    }
    let ref_mrg = vision_delta_gather_merge_ref(
        &ref_cur, &merge_gamma, &dirty, &mrg0, grid, dm, m, false, false, VisionDeltaNormMode::LayerNormZeroBias, 1e-6,
    );

    // Upload GPU buffers & chain ALL 2 + 4*L + 1 kernels with ZERO host sync
    let prev_h = client.create_from_slice(f32::as_bytes(&prev));
    let curr_h = client.create_from_slice(f32::as_bytes(&curr));
    let l1_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles]));
    let mask_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
    let idx_h = client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles]));
    let cnt_h = client.create_from_slice(u32::as_bytes(&[0u32]));
    let diff_p_h = client.create_from_slice(f32::as_bytes(&[0.05f32]));
    let diff_m = [n_tiles as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32];
    let diff_mh = client.create_from_slice(u32::as_bytes(&diff_m));

    let if_h = client.create_from_slice(f32::as_bytes(&bank.inv_freq));
    let sc_h = client.create_from_slice(f32::as_bytes(&[scale]));
    let eps_h = client.create_from_slice(f32::as_bytes(&[mlp_cfg.eps]));
    let res_h = client.create_from_slice(f32::as_bytes(&[mlp_cfg.residual_scale]));
    let ffn_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; nd * unit * df]));
    let mg_gamma_h = client.create_from_slice(f32::as_bytes(&merge_gamma));
    let mrg_h = client.create_from_slice(f32::as_bytes(&mrg0));

    let mr_m = bank.pack_meta(nd, grid, nh, nh, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
    let gs_m = g_cfg.pack_meta(nd, n_patches, &tables.cu_seqlens);
    let ws_m = w_cfg.pack_meta_grid(nd, grid);
    let dn_m = mlp_cfg.pack_down_meta(nd);
    let mg_m = [nd as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32, 0u32, VisionDeltaNormMode::LayerNormZeroBias as u32];
    let (mr_mh, gs_mh, ws_mh, dn_mh, mg_mh) = (
        client.create_from_slice(u32::as_bytes(&mr_m)),
        client.create_from_slice(u32::as_bytes(&gs_m)),
        client.create_from_slice(u32::as_bytes(&ws_m)),
        client.create_from_slice(u32::as_bytes(&dn_m)),
        client.create_from_slice(u32::as_bytes(&mg_m)),
    );
    let bank_h: Vec<_> = banks.iter().map(|(_, _, wu, _, wd, bd, nb, bo, po)| {
        let up_m = mlp_cfg.pack_ln_up_meta(nd, *bo, *po);
        (
            client.create_from_slice(f32::as_bytes(nb)), nb.len(),
            client.create_from_slice(f32::as_bytes(wu)),
            client.create_from_slice(f32::as_bytes(wd)),
            client.create_from_slice(f32::as_bytes(bd)),
            client.create_from_slice(u32::as_bytes(&up_m)),
        )
    }).collect();
    let qr_hs: Vec<_> = f0_qr.iter().map(|v| client.create_from_slice(f32::as_bytes(v))).collect();
    let kr_hs: Vec<_> = f0_kr.iter().map(|v| client.create_from_slice(f32::as_bytes(v))).collect();
    let hid_hs: Vec<_> = f0_hid.iter().map(|v| client.create_from_slice(f32::as_bytes(v))).collect();

    try_vision_tile_diff_mask_handles::<R>(
        client, &prev_h, &curr_h, curr.len(), &l1_h, &mask_h, n_tiles, &diff_p_h, &diff_mh,
    ).expect("entry diff");
    try_vision_dirty_mask_compact_handles::<R>(client, &mask_h, &idx_h, &cnt_h, &diff_mh, n_tiles).expect("entry compact");

    for l in 0..n_layers {
        let in_h = if l == 0 { &curr_h } else { &hid_hs[l - 1] };
        let (nb_h, nb_len, wu_h, wd_h, bd_h, up_mh) = &bank_h[l % n_banks];
        try_vision_delta_mrope_qk_handles::<R>(
            client, in_h, curr.len(), in_h, curr.len(), &idx_h, nd, &if_h, bank.inv_freq.len(),
            &qr_hs[l], &kr_hs[l], &mr_mh, mr_m.len(), m, nh, nh,
        ).expect("layer mrope");
        if is_global(l) {
            try_vision_delta_sdpa_handles::<R>(
                client, &qr_hs[l], curr.len(), &kr_hs[l], in_h, curr.len(), &idx_h, nd, &hid_hs[l],
                curr.len(), &sc_h, &gs_mh, gs_m.len(), nh, unit, true,
            ).expect("layer global sdpa");
        } else {
            try_vision_delta_window_sdpa_handles::<R>(
                client, &qr_hs[l], curr.len(), &kr_hs[l], in_h, curr.len(), &idx_h, n_tiles, nd,
                &hid_hs[l], curr.len(), &sc_h, &ws_mh, nh, d,
            ).expect("layer window sdpa");
        }
        try_vision_delta_ln_up_act_handles::<R>(
            client, &hid_hs[l], curr.len(), nb_h, *nb_len, wu_h, w_up_rows * dm, &idx_h, nd,
            &ffn_h, nd * unit * df, &eps_h, up_mh, df, unit, gated,
        ).expect("layer ln_up_act");
        try_vision_delta_down_scatter_handles::<R>(
            client, &ffn_h, nd * unit * df, wd_h, dm * df, bd_h, dm, &idx_h, nd, &hid_hs[l],
            curr.len(), &res_h, &dn_mh, dm, unit,
        ).expect("layer down_scatter");
    }
    try_vision_delta_gather_merge_handles::<R>(
        client, &hid_hs[n_layers - 1], curr.len(), &mg_gamma_h, dm, &idx_h, nd, &mrg_h, mrg0.len(),
        &eps_h, &mg_mh,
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
    HybridParity {
        dirty_final_err: max_abs_diff(&gather_tiles(&got_final, &dirty, unit * dm), &gather_tiles(&ref_cur, &dirty, unit * dm)),
        dirty_merge_err: max_abs_diff(&gather_tiles(&got_mrg, &dirty, d_merge), &gather_tiles(&ref_mrg, &dirty, d_merge)),
        clean_final_drift,
        clean_merge_drift,
    }
}

#[cfg(feature = "cpu")]
#[test]
fn hybrid_encoder_chain_cpu_parity() {
    use cubecl::cpu::{CpuDevice, CpuRuntime};
    let c = CpuRuntime::client(&CpuDevice::default());
    let grid = VisionGridThw::new(1, 14, 18); // 7x9 non-divisible macro-tiles
    for (tag, n_layers, is_g, mut cfg) in [
        ("Zen6", 4usize, is_zen6_nano_global_layer as fn(usize) -> bool, VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
        ("Zen7", 8usize, is_zen7_global_layer as fn(usize) -> bool, VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
    ] {
        cfg.d_model = 64;
        cfg.d_ff = 128;
        let r = verify_hybrid_multilayer_encoder::<CpuRuntime>(&c, grid, n_layers, is_g, 2, 32, cfg);
        assert!(
            r.dirty_final_err < 1e-4 && r.dirty_merge_err < 1e-4 && r.clean_final_drift == 0.0 && r.clean_merge_drift == 0.0,
            "CPU hybrid {tag} {n_layers}L parity failed: final={:.2e}, merge={:.2e}, clean=({:.2e},{:.2e})",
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
fn hybrid_encoder_chain_metal_12l_zen6_and_27l_zen7_bench() {
    use crate::target::TargetProfile;
    use crate::vision::{vision_mrope_qk, vision_patch_merge_norm_blk};
    use crate::vision_delta::{vision_delta_gather_merge_blk, vision_delta_gather_merge_blk_validate};
    use crate::vision_delta_mrope::{vision_delta_mrope_qk_blk, vision_delta_mrope_qk_blk_validate, VISION_DELTA_MROPE_MAX_D, VISION_DELTA_MROPE_MAX_UNIT};
    use crate::vision_delta_sdpa::{recommended_vision_delta_sdpa_nt, vision_delta_sdpa_blk_validate, vision_delta_sdpa_tile4_blk, VISION_DELTA_SDPA_MAX_D};
    use crate::vision_delta_window_sdpa::{recommended_vision_delta_window_sdpa_global_nt, recommended_vision_delta_window_sdpa_max_d, recommended_vision_delta_window_sdpa_nt, vision_delta_window_sdpa_global_blk, vision_delta_window_sdpa_global_blk_validate, vision_delta_window_sdpa_global_tiles_per_wg, vision_delta_window_sdpa_tile4_blk, vision_delta_window_sdpa_tile4_blk_validate, VISION_DELTA_WINDOW_SDPA_META_LEN};
    use crate::vision_tile_diff::{vision_dirty_mask_compact_blk, vision_tile_diff_mask_blk, vision_tile_diff_mask_blk_validate};
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let _guard = crate::vision_lower::METAL_BENCH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let profile = TargetProfile::from_runtime(&client);
    let (nt, rope_blk) = (profile.recommended_norm_nt(128), profile.recommended_rope_block());
    let (delta_sdpa_nt, win_sdpa_nt, glob_kv_nt) = (
        recommended_vision_delta_sdpa_nt(&profile),
        recommended_vision_delta_window_sdpa_nt(&profile),
        recommended_vision_delta_window_sdpa_global_nt(&profile),
    );
    let glob_tpw = vision_delta_window_sdpa_global_tiles_per_wg(&profile, glob_kv_nt);
    vision_tile_diff_mask_blk_validate(&profile, nt).unwrap();
    vision_delta_mrope_qk_blk_validate(&profile, nt, VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2).unwrap();
    vision_delta_sdpa_blk_validate(&profile, delta_sdpa_nt, VISION_DELTA_SDPA_MAX_D).unwrap();
    vision_delta_window_sdpa_tile4_blk_validate(&profile, win_sdpa_nt, 64).unwrap();
    vision_delta_window_sdpa_global_blk_validate(&profile, glob_kv_nt, 64).unwrap();
    vision_delta_gather_merge_blk_validate(&profile, nt).unwrap();

    // Step 1: Full 12L Zen 6 Nano (9W+3G) & 27L Zen 7 (23W+4G) Live Metal End-to-End Parity
    let pgrid = VisionGridThw::new(1, 14, 18); // 7x9 non-divisible macro-tiles
    let mut z6_p_cfg = VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull);
    (z6_p_cfg.d_model, z6_p_cfg.d_ff) = (128, 256);
    let p_z6 = verify_hybrid_multilayer_encoder::<WgpuRuntime>(&client, pgrid, 12, is_zen6_nano_global_layer, 4, 32, z6_p_cfg);
    assert!(p_z6.dirty_final_err < 1e-4 && p_z6.dirty_merge_err < 1e-4 && p_z6.clean_final_drift == 0.0 && p_z6.clean_merge_drift == 0.0);

    let mut z7_p_cfg = VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull);
    (z7_p_cfg.d_model, z7_p_cfg.d_ff) = (128, 256);
    let p_z7 = verify_hybrid_multilayer_encoder::<WgpuRuntime>(&client, pgrid, 27, is_zen7_global_layer, 4, 32, z7_p_cfg);
    assert!(p_z7.dirty_final_err < 1e-4 && p_z7.dirty_merge_err < 1e-4 && p_z7.clean_final_drift == 0.0 && p_z7.clean_merge_drift == 0.0);

    println!("\n[Metal M4 Max] Hybrid Window+Global Multi-Layer DeltaViT Parity (1x14x18 = 7x9 non-divisible tiles, 10% dirty, ZERO host sync):");
    println!("  - Zen 6 Nano 12L (9x 8x8 Window + 3x Global {{3,7,11}}, 51 dispatches):      dirty_final={:.2e}, dirty_merge={:.2e}, clean_drift={:.2e}",
        p_z6.dirty_final_err, p_z6.dirty_merge_err, p_z6.clean_final_drift.max(p_z6.clean_merge_drift));
    println!("  - Zen 7 35B  27L (23x 8x8 Window + 4x Global {{7,15,23,26}}, 111 dispatches): dirty_final={:.2e}, dirty_merge={:.2e}, clean_drift={:.2e}",
        p_z7.dirty_final_err, p_z7.dirty_merge_err, p_z7.clean_final_drift.max(p_z7.clean_merge_drift));

    // Step 2: Live M4 Max Metal Hybrid vs Wave 8 All-Global vs Full 100% Hybrid ViT Benchmarks
    let models: [(&str, usize, usize, usize, fn(usize) -> bool, VisionDeltaMlpConfig); 2] = [
        ("Zen 6 Nano 12L (768, 12H, 3072 GELU; 9W+3G)", 12, 12, 64, is_zen6_nano_global_layer, VisionDeltaMlpConfig::zen6_nano_vit(VisionDeltaMlpIoMode::ScatterFull)),
        ("Zen 7 35B 27L (1024, 16H, 4096 SwiGLU; 23W+4G)", 27, 16, 64, is_zen7_global_layer, VisionDeltaMlpConfig::zen7_vit(VisionDeltaMlpIoMode::ScatterFull)),
    ];
    let resolutions = [
        ("640x360 (400t/1,600p)", VisionGridThw::new(1, 32, 50), 1usize, 3usize, 2usize, 2usize, 3usize, 4usize),
        ("720p (920t/3,680p)", VisionGridThw::new(1, 46, 80), 1usize, 2usize, 1usize, 2usize, 3usize, 3usize),
        ("1080p (2,040t/8,160p)", VisionGridThw::new(1, 68, 120), 1usize, 1usize, 1usize, 1usize, 3usize, 2usize),
    ];

    for (model_name, n_layers, nh, d, is_global, base_mlp) in models {
        let (dm, df, gated) = (base_mlp.d_model, base_mlp.d_ff, base_mlp.act_mode.is_gated());
        let w_rows = if gated { 2 * df } else { df };
        let win_max_d = recommended_vision_delta_window_sdpa_max_d(d);
        let rope_cfg = VisionMRoPEConfig::mrope_3d_interleaved(d, [11, 11, 10], 2, 10_000.0);
        let bank = VisionDeltaMRoPEFreqBank::from_config(&rope_cfg);
        let scale = 1.0f32 / (d as f32).sqrt();
        let (gamma, beta, b_up) = (vec![1.0f32; dm], vec![0.0f32; dm], vec![0.0f32; w_rows]);
        let (nb, boff, poff) = base_mlp.pack_norm_bias(&gamma, base_mlp.has_norm_bias.then_some(&beta[..]), base_mlp.has_up_bias.then_some(&b_up[..]));
        let wbanks: Vec<_> = (0..4usize).map(|b| {
            let val = 0.008 + 0.001 * b as f32;
            (client.create_from_slice(f32::as_bytes(&nb)), client.create_from_slice(f32::as_bytes(&vec![val; w_rows * dm])),
             client.create_from_slice(f32::as_bytes(&vec![val; dm * df])), client.create_from_slice(f32::as_bytes(&vec![0.0f32; dm])))
        }).collect();
        let (if_h, sc_h, ep_h, rs_h, dp_h, mg_g_h, mg_b_h) = (
            client.create_from_slice(f32::as_bytes(&bank.inv_freq)), client.create_from_slice(f32::as_bytes(&[scale])),
            client.create_from_slice(f32::as_bytes(&[base_mlp.eps])), client.create_from_slice(f32::as_bytes(&[base_mlp.residual_scale])),
            client.create_from_slice(f32::as_bytes(&[0.05f32])), client.create_from_slice(f32::as_bytes(&gamma)), client.create_from_slice(f32::as_bytes(&beta)),
        );

        println!("\n### [Metal M4 Max] {model_name} — Hybrid Window+Global vs Wave 8 vs Full Hybrid ViT");
        println!("| Resolution | Mode | Entry (ms) | Win-Attn (ms) | Glob-Attn (ms) | MLP (ms) | Exit (ms) | Total (ms) | GPU FPS | vs Full | vs Wave 8 |");
        println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

        for (res_name, grid, f_w, f_s, f_it, s_w, s_s, s_it) in resolutions {
            let (n_tiles, n_patches) = (grid.merged_tokens(2), grid.tokens());
            let (p_len, c_len) = (n_patches * dm, n_tiles * 4 * dm);
            let tables = rope_cfg.build_tables(&[grid]);

            let hid_a = client.create_from_slice(f32::as_bytes(&vec![0.15f32; p_len]));
            let hid_b = client.create_from_slice(f32::as_bytes(&vec![0.15f32; p_len]));
            let qr_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len]));
            let kr_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p_len]));
            let ffn_full_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_patches * df]));
            let mrg_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; c_len]));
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
            let (f_up_m, f_dn_m) = (full_mlp.pack_ln_up_meta(n_tiles, boff, poff), full_mlp.pack_down_meta(n_tiles));
            let (fmm_h, fgm_h, fwm_h, fpm_h, f_up_mh, f_dn_mh) = (
                client.create_from_slice(u32::as_bytes(&fmm)), client.create_from_slice(u32::as_bytes(&fgm)),
                client.create_from_slice(u32::as_bytes(&fwm)), client.create_from_slice(u32::as_bytes(&fpm)),
                client.create_from_slice(u32::as_bytes(&f_up_m)), client.create_from_slice(u32::as_bytes(&f_dn_m)),
            );
            let full_rg = ((n_patches * (nh + nh)) as u32).div_ceil(rope_blk).max(1);

            let full_win_l = |l: usize| unsafe {
                let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                vision_mrope_qk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(full_rg, 1, 1), Block::new_1d(rope_blk),
                    arg(src, p_len), arg(src, p_len), arg(&cos_h, tables.cos.len()),
                    arg(&sin_h, tables.sin.len()), arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&fmm_h, fmm.len()),
                );
                vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(n_tiles as u32, nh as u32, 1), Block::new_1d(win_sdpa_nt as u32),
                    arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&dummy_idx_h, 1),
                    arg(dst, p_len), arg(&sc_h, 1), arg(&fwm_h, VISION_DELTA_WINDOW_SDPA_META_LEN),
                    win_max_d, win_sdpa_nt, profile.target,
                );
            };
            let full_glob_gx = n_tiles.div_ceil(glob_tpw).max(1) as u32;
            let full_glob_l = |l: usize| unsafe {
                let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                vision_mrope_qk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(full_rg, 1, 1), Block::new_1d(rope_blk),
                    arg(src, p_len), arg(src, p_len), arg(&cos_h, tables.cos.len()),
                    arg(&sin_h, tables.sin.len()), arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&fmm_h, fmm.len()),
                );
                vision_delta_window_sdpa_global_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(full_glob_gx, nh as u32, 1), Block::new_1d(glob_kv_nt as u32),
                    arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&dummy_idx_h, 1),
                    arg(dst, p_len), arg(&sc_h, 1), arg(&fgm_h, VISION_DELTA_WINDOW_SDPA_META_LEN),
                    win_max_d, glob_kv_nt, profile.target,
                );
            };
            let full_mlp_l = |l: usize| {
                let dst = if l % 2 == 0 { &hid_b } else { &hid_a };
                let (nb_h, wu_h, wd_h, bd_h) = &wbanks[l % 4];
                try_vision_delta_ln_up_act_handles::<WgpuRuntime>(
                    &client, dst, p_len, nb_h, nb.len(), wu_h, w_rows * dm, &dummy_idx_h,
                    n_tiles, &ffn_full_h, n_patches * df, &ep_h, &f_up_mh, df, 4, gated,
                ).unwrap();
                try_vision_delta_down_scatter_handles::<WgpuRuntime>(
                    &client, &ffn_full_h, n_patches * df, wd_h, dm * df, bd_h, dm,
                    &dummy_idx_h, n_tiles, dst, p_len, &rs_h, &f_dn_mh, dm, 4,
                ).unwrap();
            };
            let full_exit = || unsafe {
                let last = if n_layers % 2 == 0 { &hid_a } else { &hid_b };
                vision_patch_merge_norm_blk::launch_unchecked::<f32, WgpuRuntime>(
                    &client, Grid::Static(n_tiles as u32, 1, 1), Block::new_1d(nt as u32),
                    arg(last, p_len), arg(&mg_g_h, dm), arg(&mg_b_h, dm), arg(&mrg_h, c_len),
                    arg(&ep_h, 1), arg(&fpm_h, fpm.len()), nt, profile.target,
                );
            };

            let fw_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if !is_global(l) { full_win_l(l); } }, f_w, f_s, f_it);
            let fg_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { full_glob_l(l); } }, f_w, f_s, f_it);
            let fm_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { full_mlp_l(l); }, f_w, f_s, f_it);
            let fe_ms = measure_metal_ms(&client, &full_exit, 2, 3, 4);
            let full_ms = measure_metal_ms(&client, &|| {
                for l in 0..n_layers {
                    if is_global(l) { full_glob_l(l); } else { full_win_l(l); }
                    full_mlp_l(l);
                }
                full_exit();
            }, f_w, f_s, f_it);
            println!(
                "| {res_name} | Full 100% Hybrid ViT | - | {fw_ms:.2} | {fg_ms:.2} | {fm_ms:.2} | {fe_ms:.3} | {full_ms:.2} | {:.1} Hz | 1.00x | - |",
                1e3 / full_ms.max(1e-6)
            );

            let prev = vec![0.15f32; p_len];
            let (prev_h, l1_h, mask_h, idx_h, cnt_h) = (
                client.create_from_slice(f32::as_bytes(&prev)),
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&vec![0u32; n_tiles])),
                client.create_from_slice(u32::as_bytes(&[0u32])),
            );
            let diff_m = [n_tiles as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32];
            let diff_mh = client.create_from_slice(u32::as_bytes(&diff_m));

            for pct in [10usize, 5usize] {
                let dirty = select_dirty_tiles(n_tiles, pct);
                let nd = dirty.len();
                let mut curr = prev.clone();
                for &tile in &dirty {
                    let st = (tile as usize) * 4 * dm;
                    curr[st..st + 4 * dm].fill(0.85f32);
                }
                let curr_h = client.create_from_slice(f32::as_bytes(&curr));
                let ffn_d_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; nd * 4 * df]));

                let mr_m = bank.pack_meta(nd, grid, nh, nh, VisionDeltaMRoPEIoMode::ScatterFullMerged, 0);
                let mut sd_cfg = VisionDeltaSdpaConfig::vit_bidirectional(nh, nh, d, VisionDeltaSdpaIoMode::ScatterFull);
                sd_cfg.tile_unit = 4;
                let gs_m = sd_cfg.pack_meta(nd, n_patches, &tables.cu_seqlens);
                let w9g_m = VisionDeltaWindowSdpaConfig::full_frame(nh, nh, d, grid, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
                let ws_m = VisionDeltaWindowSdpaConfig::window_8x8(nh, nh, d, VisionDeltaWindowSdpaIoMode::ScatterFull).pack_meta_grid(nd, grid);
                let (up_m, dn_m) = (base_mlp.pack_ln_up_meta(nd, boff, poff), base_mlp.pack_down_meta(nd));
                let mg_m = [nd as u32, grid.h as u32, grid.w as u32, dm as u32, 2u32, 0u32, 0u32, VisionDeltaNormMode::RmsNorm as u32];
                let (mr_mh, gs_mh, w9g_mh, ws_mh, up_mh, dn_mh, mg_mh) = (
                    client.create_from_slice(u32::as_bytes(&mr_m)), client.create_from_slice(u32::as_bytes(&gs_m)),
                    client.create_from_slice(u32::as_bytes(&w9g_m)), client.create_from_slice(u32::as_bytes(&ws_m)),
                    client.create_from_slice(u32::as_bytes(&up_m)), client.create_from_slice(u32::as_bytes(&dn_m)),
                    client.create_from_slice(u32::as_bytes(&mg_m)),
                );

                let run_entry = || unsafe {
                    vision_tile_diff_mask_blk::launch_unchecked::<f32, WgpuRuntime>(
                        &client, Grid::Static(n_tiles as u32, 1, 1), Block::new_1d(nt as u32),
                        arg(&prev_h, p_len), arg(&curr_h, p_len), arg(&l1_h, n_tiles), arg(&mask_h, n_tiles),
                        arg(&dp_h, 1), arg(&diff_mh, diff_m.len()), nt, profile.target,
                    );
                    vision_dirty_mask_compact_blk::launch_unchecked::<WgpuRuntime>(
                        &client, Grid::Static(1, 1, 1), Block::new_1d(nt as u32),
                        arg(&mask_h, n_tiles), arg(&idx_h, n_tiles), arg(&cnt_h, 1), arg(&diff_mh, diff_m.len()),
                    );
                };
                let delta_mrope_l = |l: usize| unsafe {
                    let src = if l % 2 == 0 { &hid_a } else { &hid_b };
                    vision_delta_mrope_qk_blk::launch_unchecked::<f32, WgpuRuntime>(
                        &client, Grid::Static(nd as u32, 1, 1), Block::new_1d(nt as u32),
                        arg(src, p_len), arg(src, p_len), arg(&idx_h, nd), arg(&if_h, bank.inv_freq.len()),
                        arg(&qr_h, p_len), arg(&kr_h, p_len), arg(&mr_mh, mr_m.len()),
                        VISION_DELTA_MROPE_MAX_UNIT, VISION_DELTA_MROPE_MAX_D / 2,
                    );
                };
                let delta_w8_glob_l = |l: usize| unsafe {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    delta_mrope_l(l);
                    vision_delta_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                        &client, Grid::Static(nd as u32, nh as u32, 1), Block::new_1d(delta_sdpa_nt as u32),
                        arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&idx_h, nd),
                        arg(dst, p_len), arg(&sc_h, 1), arg(&gs_mh, gs_m.len()), VISION_DELTA_SDPA_MAX_D, delta_sdpa_nt,
                    );
                };
                let w9_glob_gx = nd.div_ceil(glob_tpw).max(1) as u32;
                let delta_w9_glob_l = |l: usize| unsafe {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    delta_mrope_l(l);
                    vision_delta_window_sdpa_global_blk::launch_unchecked::<f32, WgpuRuntime>(
                        &client, Grid::Static(w9_glob_gx, nh as u32, 1), Block::new_1d(glob_kv_nt as u32),
                        arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&idx_h, nd),
                        arg(dst, p_len), arg(&sc_h, 1), arg(&w9g_mh, VISION_DELTA_WINDOW_SDPA_META_LEN),
                        win_max_d, glob_kv_nt, profile.target,
                    );
                };
                let delta_win_l = |l: usize| unsafe {
                    let (src, dst) = if l % 2 == 0 { (&hid_a, &hid_b) } else { (&hid_b, &hid_a) };
                    delta_mrope_l(l);
                    vision_delta_window_sdpa_tile4_blk::launch_unchecked::<f32, WgpuRuntime>(
                        &client, Grid::Static(nd as u32, nh as u32, 1), Block::new_1d(win_sdpa_nt as u32),
                        arg(&qr_h, p_len), arg(&kr_h, p_len), arg(src, p_len), arg(&idx_h, nd),
                        arg(dst, p_len), arg(&sc_h, 1), arg(&ws_mh, VISION_DELTA_WINDOW_SDPA_META_LEN),
                        win_max_d, win_sdpa_nt, profile.target,
                    );
                };
                let delta_mlp_l = |l: usize| {
                    let dst = if l % 2 == 0 { &hid_b } else { &hid_a };
                    let (nb_h, wu_h, wd_h, bd_h) = &wbanks[l % 4];
                    try_vision_delta_ln_up_act_handles::<WgpuRuntime>(
                        &client, dst, p_len, nb_h, nb.len(), wu_h, w_rows * dm, &idx_h, nd,
                        &ffn_d_h, nd * 4 * df, &ep_h, &up_mh, df, 4, gated,
                    ).unwrap();
                    try_vision_delta_down_scatter_handles::<WgpuRuntime>(
                        &client, &ffn_d_h, nd * 4 * df, wd_h, dm * df, bd_h, dm, &idx_h, nd,
                        dst, p_len, &rs_h, &dn_mh, dm, 4,
                    ).unwrap();
                };
                let run_exit = || unsafe {
                    let last = if n_layers % 2 == 0 { &hid_a } else { &hid_b };
                    vision_delta_gather_merge_blk::launch_unchecked::<f32, WgpuRuntime>(
                        &client, Grid::Static(nd as u32, 1, 1), Block::new_1d(nt as u32),
                        arg(last, p_len), arg(&mg_g_h, dm), arg(&idx_h, nd), arg(&mrg_h, c_len),
                        arg(&ep_h, 1), arg(&mg_mh, mg_m.len()), nt, profile.target,
                    );
                };

                run_entry();
                assert_eq!(u32::from_bytes(&client.read_one_unchecked(cnt_h.clone()))[0] as usize, nd);

                let e_ms = measure_metal_ms(&client, &run_entry, s_w, s_s, s_it);
                let dm_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { delta_mlp_l(l); }, s_w, s_s, s_it);
                let x_ms = measure_metal_ms(&client, &run_exit, 2, 3, 4);

                let w8_ga_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { delta_w8_glob_l(l); }, s_w, s_s, s_it);
                let w8_tot_ms = measure_metal_ms(&client, &|| {
                    run_entry();
                    for l in 0..n_layers { delta_w8_glob_l(l); delta_mlp_l(l); }
                    run_exit();
                }, s_w, s_s, s_it);
                println!(
                    "| {res_name} | Wave 8 All-Global ({pct}%={nd}t) | {e_ms:.3} | 0.00 | {w8_ga_ms:.2} | {dm_ms:.2} | {x_ms:.3} | {w8_tot_ms:.2} | {:.1} Hz | {:.2}x | 1.00x |",
                    1e3 / w8_tot_ms.max(1e-6), full_ms / w8_tot_ms.max(1e-6)
                );

                let w9_wa_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if !is_global(l) { delta_win_l(l); } }, s_w, s_s, s_it);
                let w9_ga_ms = measure_metal_ms(&client, &|| for l in 0..n_layers { if is_global(l) { delta_w9_glob_l(l); } }, s_w, s_s, s_it);
                let w9_tot_ms = measure_metal_ms(&client, &|| {
                    run_entry();
                    for l in 0..n_layers {
                        if is_global(l) { delta_w9_glob_l(l); } else { delta_win_l(l); }
                        delta_mlp_l(l);
                    }
                    run_exit();
                }, s_w, s_s, s_it);
                let spd_full = full_ms / w9_tot_ms.max(1e-6);
                let spd_w8 = w8_tot_ms / w9_tot_ms.max(1e-6);
                assert!(
                    spd_full > 4.0 && spd_w8 > 1.3,
                    "{model_name} {res_name} {pct}% expected >4x vs Full Hybrid & >1.3x vs Wave 8, got {spd_full:.2}x / {spd_w8:.2}x"
                );
                println!(
                    "| {res_name} | **Wave 9 Hybrid ({pct}%={nd}t)** | {e_ms:.3} | {w9_wa_ms:.2} | {w9_ga_ms:.2} | {dm_ms:.2} | {x_ms:.3} | **{w9_tot_ms:.2}** | **{:.1} Hz** | **{spd_full:.2}x** | **{spd_w8:.2}x** |",
                    1e3 / w9_tot_ms.max(1e-6)
                );
            }
        }
    }
}
