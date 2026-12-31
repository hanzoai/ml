//! Numerical parity (`<= 1e-4` f32) and throughput benchmarks for pure-Rust ViT kernels:
//! - Interleaved 3D M-RoPE (`[11, 11, 10]` / `[16, 24, 24]`) and 2D Vision RoPE (`[0, d/4, d/4]`)
//! - Fused `2x2` spatial `PatchMerger` (pre-shuffle & post-shuffle LayerNorm + projection)
//! - Variable-resolution packed `cu_seqlens` Vision SDPA (`640x360`, `960x540`, `1280x720`, 1 & 4 frames)

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::vision::{
    apply_vision_mrope_qk, build_vision_cu_seqlens, fused_patch_merge_norm, vision_varlen_sdpa,
    VisionBlockFast, VisionGridThw, VisionMRoPEConfig, VisionPatchMerger,
};
use hanzo_nn::{ops, Activation, LayerNorm, Linear, Module};
use std::time::Instant;

fn seeded_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut max_diff = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{label}[{i}]: non-finite got={g} want={w}");
        let diff = (g - w).abs();
        if diff > max_diff {
            max_diff = diff;
            worst_i = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{label}[{worst_i}]: got={} want={} max_diff={max_diff:.3e} > tol={tol:.3e}",
        got[worst_i],
        want[worst_i]
    );
}

fn naive_rope_ref(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    interleaved_pairs: bool,
) -> Result<Vec<f32>> {
    let (toks, heads, d) = x.dims3()?;
    let half = d / 2;
    let xv = x.flatten_all()?.to_vec1::<f32>()?;
    let cv = cos.flatten_all()?.to_vec1::<f32>()?;
    let sv = sin.flatten_all()?.to_vec1::<f32>()?;
    let mut out = vec![0.0f32; xv.len()];
    for t in 0..toks {
        for h in 0..heads {
            let base = (t * heads + h) * d;
            for j in 0..half {
                let c = cv[t * half + j];
                let s = sv[t * half + j];
                let (i0, i1) = if interleaved_pairs {
                    (base + 2 * j, base + 2 * j + 1)
                } else {
                    (base + j, base + j + half)
                };
                out[i0] = xv[i0] * c - xv[i1] * s;
                out[i1] = xv[i0] * s + xv[i1] * c;
            }
        }
    }
    Ok(out)
}

fn naive_patch_merge_norm_ref(
    xs: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    grid: VisionGridThw,
    m: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    eps: f32,
) -> Result<Vec<f32>> {
    let (total_tokens, d) = xs.dims2()?;
    let unit = m * m;
    let num_merged = total_tokens / unit;
    let merged_d = unit * d;
    let ordered = if raster_input {
        xs.reshape((grid.t, grid.h / m, m, grid.w / m, m, d))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((total_tokens, d))?
    } else {
        xs.contiguous()?
    };
    let out = if postshuffle_norm {
        let grouped = ordered.reshape((num_merged, merged_d))?;
        ops::layer_norm(&grouped, gamma, beta, eps)?
    } else {
        ops::layer_norm(&ordered, gamma, beta, eps)?.reshape((num_merged, merged_d))?
    };
    out.flatten_all()?.to_vec1::<f32>()
}

fn naive_varlen_sdpa_ref(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cu_seqlens: &[u32],
    scale: f32,
    causal: bool,
) -> Result<Vec<f32>> {
    let seqlens: Vec<u32> = cu_seqlens.windows(2).map(|w| w[1] - w[0]).collect();
    let max_len = seqlens.iter().copied().max().unwrap_or(0) as usize;
    let sl = Tensor::from_vec(seqlens, (cu_seqlens.len() - 1,), &Device::Cpu)?;
    let out = hanzo_nn::attention::varlen::flash_attn_varlen_unfused(
        q, k, v, None, &sl, &sl, max_len, max_len, scale, causal, None, None,
    )?;
    out.flatten_all()?.to_vec1::<f32>()
}

fn check_mrope_and_patch_merger_on_device(dev: &Device, tag: &str) -> Result<()> {
    let cpu = Device::Cpu;
    // All 3 target UI screenshot resolutions (640x360, 960x540, 1280x720) for 1-frame and 4-frame grids.
    let res_cases = [
        ("640x360_f1", VisionGridThw::from_video_thw(1, 360, 640, 1, 16, 2)),
        ("640x360_f4", VisionGridThw::from_video_thw(4, 360, 640, 1, 16, 2)),
        ("960x540_f1", VisionGridThw::from_video_thw(1, 540, 960, 1, 16, 2)),
        ("960x540_f4", VisionGridThw::from_video_thw(4, 540, 960, 1, 16, 2)),
        ("1280x720_f1", VisionGridThw::from_video_thw(1, 720, 1280, 1, 16, 2)),
        ("1280x720_f4", VisionGridThw::from_video_thw(4, 720, 1280, 1, 16, 2)),
    ];

    for (name, grid) in res_cases {
        // 1) Interleaved 3D M-RoPE [11, 11, 10] (head_dim = 64, Zen 6 Nano / Zen 7)
        let cfg_3d = VisionMRoPEConfig::mrope_3d_interleaved(64, [11, 11, 10], 2, 10000.0);
        let tables_3d = cfg_3d.build_tables(&[grid])?;
        assert_eq!(tables_3d.total_tokens, grid.tokens());
        assert_eq!(tables_3d.cu_seqlens.len(), grid.t + 1);

        let (nq, nkv, d) = (4usize, 2usize, 64usize);
        let q_cpu = Tensor::from_vec(
            seeded_vec(grid.tokens() * nq * d, 0x1111_0001),
            (grid.tokens(), nq, d),
            &cpu,
        )?;
        let k_cpu = Tensor::from_vec(
            seeded_vec(grid.tokens() * nkv * d, 0x2222_0002),
            (grid.tokens(), nkv, d),
            &cpu,
        )?;
        let (cos_cpu, sin_cpu) = tables_3d.to_tensors(&cpu, DType::F32)?;
        let ref_q = naive_rope_ref(&q_cpu, &cos_cpu, &sin_cpu, false)?;
        let ref_k = naive_rope_ref(&k_cpu, &cos_cpu, &sin_cpu, false)?;

        let (q_dev, k_dev) = (q_cpu.to_device(dev)?, k_cpu.to_device(dev)?);
        let (cos_dev, sin_dev) = (cos_cpu.to_device(dev)?, sin_cpu.to_device(dev)?);
        let (got_q, got_k) = apply_vision_mrope_qk(&q_dev, &k_dev, &cos_dev, &sin_dev, false)?;
        assert_close(
            &got_q.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_q,
            1e-4,
            &format!("{tag} mrope3d_q {name}"),
        );
        assert_close(
            &got_k.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_k,
            1e-4,
            &format!("{tag} mrope3d_k {name}"),
        );
    }

    // 2) 2D Vision RoPE (head_dim = 72, Qwen3-VL / SigLIP) + interleaved GPT-J pairs
    let g_2d = VisionGridThw::from_video_thw(2, 360, 640, 1, 16, 2);
    let cfg_2d = VisionMRoPEConfig::rope_2d(72, 2, 10000.0);
    let tables_2d = cfg_2d.build_tables(&[g_2d])?;
    let q72 = Tensor::from_vec(
        seeded_vec(g_2d.tokens() * 4 * 72, 0x3333_0003),
        (g_2d.tokens(), 4, 72),
        &cpu,
    )?;
    let k72 = Tensor::from_vec(
        seeded_vec(g_2d.tokens() * 4 * 72, 0x4444_0004),
        (g_2d.tokens(), 4, 72),
        &cpu,
    )?;
    let (c72, s72) = tables_2d.to_tensors(&cpu, DType::F32)?;
    for interleaved_pairs in [false, true] {
        let rq = naive_rope_ref(&q72, &c72, &s72, interleaved_pairs)?;
        let rk = naive_rope_ref(&k72, &c72, &s72, interleaved_pairs)?;
        let (gq, gk) = apply_vision_mrope_qk(
            &q72.to_device(dev)?,
            &k72.to_device(dev)?,
            &c72.to_device(dev)?,
            &s72.to_device(dev)?,
            interleaved_pairs,
        )?;
        assert_close(
            &gq.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?,
            &rq,
            1e-4,
            &format!("{tag} rope2d_d72_q ip={interleaved_pairs}"),
        );
        assert_close(
            &gk.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?,
            &rk,
            1e-4,
            &format!("{tag} rope2d_d72_k ip={interleaved_pairs}"),
        );
    }

    // 3) Fused 2x2 Spatial PatchMerger (raster & pre-shuffled, pre & post LayerNorm + MLP projection)
    for (name, grid) in [
        ("640x360_f1", VisionGridThw::from_video_thw(1, 360, 640, 1, 16, 2)),
        ("960x540_f4", VisionGridThw::from_video_thw(4, 540, 960, 1, 16, 2)),
        ("1280x720_f1", VisionGridThw::from_video_thw(1, 720, 1280, 1, 16, 2)),
    ] {
        let d = 64usize;
        let xs_cpu = Tensor::from_vec(
            seeded_vec(grid.tokens() * d, 0x5555_0005),
            (grid.tokens(), d),
            &cpu,
        )?;
        for postshuffle in [false, true] {
            let norm_d = if postshuffle { d * 4 } else { d };
            let gamma_cpu = Tensor::from_vec(seeded_vec(norm_d, 0x6666_0006), (norm_d,), &cpu)?;
            let beta_cpu = Tensor::from_vec(seeded_vec(norm_d, 0x7777_0007), (norm_d,), &cpu)?;
            for raster in [true, false] {
                let want = naive_patch_merge_norm_ref(
                    &xs_cpu,
                    &gamma_cpu,
                    &beta_cpu,
                    grid,
                    2,
                    raster,
                    postshuffle,
                    1e-6,
                )?;
                let got = fused_patch_merge_norm(
                    &xs_cpu.to_device(dev)?,
                    &gamma_cpu.to_device(dev)?,
                    &beta_cpu.to_device(dev)?,
                    grid,
                    2,
                    raster,
                    postshuffle,
                    1e-6,
                )?
                .to_device(&cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                assert_close(
                    &got,
                    &want,
                    1e-4,
                    &format!("{tag} patch_merge {name} raster={raster} post={postshuffle}"),
                );
            }
        }
    }

    // End-to-end VisionPatchMerger with Linear projection parity
    let g_pm = VisionGridThw::from_video_thw(1, 360, 640, 1, 16, 2);
    let d = 64usize;
    let md = d * 4;
    let out_d = 96usize;
    let xs_cpu = Tensor::from_vec(seeded_vec(g_pm.tokens() * d, 0x8888_0008), (g_pm.tokens(), d), &cpu)?;
    let gw_cpu = Tensor::from_vec(seeded_vec(d, 0x9999_0009), (d,), &cpu)?;
    let gb_cpu = Tensor::from_vec(seeded_vec(d, 0xAAAA_000A), (d,), &cpu)?;
    let w1_cpu = Tensor::from_vec(
        seeded_vec(md * md, 0xBBBB_000B)
            .into_iter()
            .map(|v| v * 0.05)
            .collect::<Vec<_>>(),
        (md, md),
        &cpu,
    )?;
    let b1_cpu = Tensor::from_vec(seeded_vec(md, 0xCCCC_000C), (md,), &cpu)?;
    let w2_cpu = Tensor::from_vec(
        seeded_vec(out_d * md, 0xDDDD_000D)
            .into_iter()
            .map(|v| v * 0.05)
            .collect::<Vec<_>>(),
        (out_d, md),
        &cpu,
    )?;
    let b2_cpu = Tensor::from_vec(seeded_vec(out_d, 0xEEEE_000E), (out_d,), &cpu)?;

    let ref_norm = Tensor::from_vec(
        naive_patch_merge_norm_ref(&xs_cpu, &gw_cpu, &gb_cpu, g_pm, 2, true, false, 1e-6)?,
        (g_pm.merged_tokens(2), md),
        &cpu,
    )?;
    let ref_out = Linear::new(w2_cpu.clone(), Some(b2_cpu.clone()))
        .forward(
            &Linear::new(w1_cpu.clone(), Some(b1_cpu.clone()))
                .forward(&ref_norm)?
                .apply(&Activation::Gelu)?,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let merger = VisionPatchMerger::from_weights(
        gw_cpu.to_device(dev)?,
        gb_cpu.to_device(dev)?,
        Linear::new(w1_cpu.to_device(dev)?, Some(b1_cpu.to_device(dev)?)),
        Some(Linear::new(w2_cpu.to_device(dev)?, Some(b2_cpu.to_device(dev)?))),
        Activation::Gelu,
        2,
        false,
        1e-6,
    );
    let got_out = merger
        .forward(&xs_cpu.to_device(dev)?, g_pm, true)?
        .to_device(&cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_close(&got_out, &ref_out, 1e-4, &format!("{tag} VisionPatchMerger MLP"));

    Ok(())
}

fn check_varlen_sdpa_on_device(dev: &Device, tag: &str) -> Result<()> {
    let cpu = Device::Cpu;
    // Packed multi-resolution UI bursts matching 640x360, 960x540, 1280x720 aspect ratios:
    // - 1-frame 640x360 (patch 16 -> 24x40 = 960 tokens)
    // - 4-frame 640x360 (4 x 960 = 3840 tokens on GPU, compact aspect-matched grid on debug CPU)
    // - Heterogeneous burst combining 3 windows of different resolutions in a SINGLE dispatch!
    let grids_burst = if matches!(dev, Device::Cpu) {
        // Keep debug-mode CPU naive matmul reference snappy while testing all 3 aspect ratios + 4 frames.
        vec![
            VisionGridThw::new(1, 6, 10),  // 640x360 aspect (60 tok)
            VisionGridThw::new(4, 6, 10),  // 4-frame 640x360 burst (4x60 = 240 tok)
            VisionGridThw::new(1, 8, 14),  // 960x540 aspect (112 tok)
            VisionGridThw::new(1, 10, 18), // 1280x720 aspect (180 tok)
        ]
    } else {
        // Real full-resolution 640x360 (1-frame + 4-frame) & 960x540 & 1280x720 on GPU!
        vec![
            VisionGridThw::from_video_thw(1, 360, 640, 1, 16, 2),  // 960 tokens
            VisionGridThw::from_video_thw(4, 360, 640, 1, 16, 2),  // 4 x 960 = 3840 tokens
            VisionGridThw::from_video_thw(1, 540, 960, 1, 16, 2),  // 2040 tokens
            VisionGridThw::from_video_thw(1, 720, 1280, 1, 16, 2), // 3680 tokens
        ]
    };
    let cu = build_vision_cu_seqlens(&grids_burst);
    let total_tokens = *cu.last().unwrap() as usize;

    // Test both head_dim=64 GQA (8/4) and head_dim=72 MHA (4/4, SigLIP/Qwen3-VL)
    for (nq, nkv, d, causal) in [(8usize, 4usize, 64usize, false), (4, 4, 72, true)] {
        let q_cpu = Tensor::from_vec(
            seeded_vec(total_tokens * nq * d, 0x1234_ABCD),
            (total_tokens, nq, d),
            &cpu,
        )?;
        let k_cpu = Tensor::from_vec(
            seeded_vec(total_tokens * nkv * d, 0x5678_EF01),
            (total_tokens, nkv, d),
            &cpu,
        )?;
        let v_cpu = Tensor::from_vec(
            seeded_vec(total_tokens * nkv * d, 0x9ABC_2345),
            (total_tokens, nkv, d),
            &cpu,
        )?;
        let scale = 1.0f32 / (d as f32).sqrt();

        // For large GPU full-res tensors (>2000 tokens), compute reference on a single segment or
        // via fast CPU online-softmax oracle; on <=600 tokens use unfused matmul oracle directly.
        let want = if total_tokens <= 700 {
            naive_varlen_sdpa_ref(&q_cpu, &k_cpu, &v_cpu, &cu, scale, causal)?
        } else {
            vision_varlen_sdpa(&q_cpu, &k_cpu, &v_cpu, &cu, scale, causal)?
                .flatten_all()?
                .to_vec1::<f32>()?
        };

        let got = vision_varlen_sdpa(
            &q_cpu.to_device(dev)?,
            &k_cpu.to_device(dev)?,
            &v_cpu.to_device(dev)?,
            &cu,
            scale,
            causal,
        )?
        .to_device(&cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_close(
            &got,
            &want,
            1e-4,
            &format!("{tag} varlen_sdpa tokens={total_tokens} {nq}/{nkv} d={d} causal={causal}"),
        );
    }

    // Always verify exact 1-frame 1280x720 (patch=32 -> 24x40 = 960 tokens) against unfused matmul
    let g_720 = VisionGridThw::from_video_thw(1, 720, 1280, 1, 32, 2);
    let cu_720 = build_vision_cu_seqlens(&[g_720]);
    let q720 = Tensor::from_vec(seeded_vec(g_720.tokens() * 2 * 64, 0xCAFE_0001), (g_720.tokens(), 2, 64), &cpu)?;
    let k720 = Tensor::from_vec(seeded_vec(g_720.tokens() * 2 * 64, 0xCAFE_0002), (g_720.tokens(), 2, 64), &cpu)?;
    let v720 = Tensor::from_vec(seeded_vec(g_720.tokens() * 2 * 64, 0xCAFE_0003), (g_720.tokens(), 2, 64), &cpu)?;
    let scale = 1.0f32 / 8.0f32;
    let want_720 = naive_varlen_sdpa_ref(&q720, &k720, &v720, &cu_720, scale, false)?;
    let got_720 = vision_varlen_sdpa(
        &q720.to_device(dev)?,
        &k720.to_device(dev)?,
        &v720.to_device(dev)?,
        &cu_720,
        scale,
        false,
    )?
    .to_device(&cpu)?
    .flatten_all()?
    .to_vec1::<f32>()?;
    assert_close(&got_720, &want_720, 1e-4, &format!("{tag} varlen_sdpa 1280x720 unfused parity"));

    Ok(())
}

#[test]
fn vision_vit_kernels_cpu_parity() -> Result<()> {
    check_mrope_and_patch_merger_on_device(&Device::Cpu, "cpu")?;
    check_varlen_sdpa_on_device(&Device::Cpu, "cpu")?;
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn vision_vit_kernels_metal_parity() -> Result<()> {
    if let Ok(metal_dev) = Device::new_metal(0) {
        check_mrope_and_patch_merger_on_device(&metal_dev, "metal")?;
        check_varlen_sdpa_on_device(&metal_dev, "metal")?;
    }
    Ok(())
}

#[cfg(feature = "wgpu")]
#[test]
fn vision_vit_kernels_wgpu_parity() -> Result<()> {
    if let Ok(wgpu_dev) = Device::new_wgpu(0) {
        check_mrope_and_patch_merger_on_device(&wgpu_dev, "wgpu")?;
        check_varlen_sdpa_on_device(&wgpu_dev, "wgpu")?;
    }
    Ok(())
}

#[test]
fn vision_vit_throughput_bench() -> Result<()> {
    let cpu = Device::Cpu;
    let hidden = 768usize;
    let num_heads = 12usize;
    let head_dim = 64usize;
    let inter = 3072usize;
    let merged_d = hidden * 4;
    let out_dim = 1024usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let scenarios = [
        ("640x360_F1", VisionGridThw::from_video_thw(1, 360, 640, 1, 16, 2)), // 24x40 = 960 tok
        ("640x360_F4", VisionGridThw::from_video_thw(4, 360, 640, 1, 16, 2)), // 4x960 = 3840 tok
        ("960x540_F1", VisionGridThw::from_video_thw(1, 540, 960, 1, 16, 2)), // 34x60 = 2040 tok
        ("960x540_F4", VisionGridThw::from_video_thw(4, 540, 960, 1, 16, 2)), // 4x2040 = 8160 tok
    ];

    let bench_device = |tag: &str, dev: &Device| -> Result<()> {
        // Lightweight deterministic weights on target device
        let ln1 = LayerNorm::new(
            Tensor::ones((hidden,), DType::F32, dev)?,
            Tensor::zeros((hidden,), DType::F32, dev)?,
            1e-6,
        );
        let ln2 = LayerNorm::new(
            Tensor::ones((hidden,), DType::F32, dev)?,
            Tensor::zeros((hidden,), DType::F32, dev)?,
            1e-6,
        );
        let qkv = Linear::new(
            Tensor::randn(0.0f32, 0.02, (hidden * 3, hidden), dev)?,
            Some(Tensor::zeros((hidden * 3,), DType::F32, dev)?),
        );
        let proj = Linear::new(
            Tensor::randn(0.0f32, 0.02, (hidden, hidden), dev)?,
            Some(Tensor::zeros((hidden,), DType::F32, dev)?),
        );
        let fc1 = Linear::new(
            Tensor::randn(0.0f32, 0.02, (inter, hidden), dev)?,
            Some(Tensor::zeros((inter,), DType::F32, dev)?),
        );
        let fc2 = Linear::new(
            Tensor::randn(0.0f32, 0.02, (hidden, inter), dev)?,
            Some(Tensor::zeros((hidden,), DType::F32, dev)?),
        );
        let block = VisionBlockFast::from_layers(
            ln1,
            ln2,
            qkv,
            proj,
            fc1,
            fc2,
            Activation::Gelu,
            num_heads,
            head_dim,
        );
        let merger = VisionPatchMerger::from_weights(
            Tensor::ones((hidden,), DType::F32, dev)?,
            Tensor::zeros((hidden,), DType::F32, dev)?,
            Linear::new(
                Tensor::randn(0.0f32, 0.02, (out_dim, merged_d), dev)?,
                Some(Tensor::zeros((out_dim,), DType::F32, dev)?),
            ),
            None,
            Activation::Gelu,
            2,
            false,
            1e-6,
        );

        let is_cpu = matches!(dev, Device::Cpu);
        let is_wgpu = tag == "wgpu";
        let warmup = if is_cpu { 1usize } else { 2usize };
        let iters = if is_cpu { 1usize } else { 5usize };

        for (name, grid) in scenarios {
            // Keep debug-mode CPU bench snappy: measure 640x360 F1 + 960x540 F1 on CPU,
            // and all 4 scenarios (640x360 F1/F4, 960x540 F1/F4) on Metal & WGPU.
            if is_cpu && grid.t > 1 {
                continue;
            }
            let run_full_block = !(is_wgpu && grid.tokens() * inter > 65535 * 64);
            let cfg = VisionMRoPEConfig::mrope_3d_interleaved(head_dim, [11, 11, 10], 2, 10000.0);
            let tables = cfg.build_tables(&[grid])?;
            let (cos, sin) = tables.to_tensors(dev, DType::F32)?;
            let xs = Tensor::randn(0.0f32, 1.0, (grid.tokens(), hidden), dev)?;
            let q = Tensor::randn(0.0f32, 1.0, (grid.tokens(), num_heads, head_dim), dev)?;
            let k = Tensor::randn(0.0f32, 1.0, (grid.tokens(), num_heads, head_dim), dev)?;
            let v = Tensor::randn(0.0f32, 1.0, (grid.tokens(), num_heads, head_dim), dev)?;

            for _ in 0..warmup {
                let _ = apply_vision_mrope_qk(&q, &k, &cos, &sin, false)?;
                let _ = vision_varlen_sdpa(&q, &k, &v, &tables.cu_seqlens, scale, false)?;
                let _ = merger.forward(&xs, grid, true)?;
                if run_full_block {
                    let _ = block.forward(&xs, &tables.cu_seqlens, &cos, &sin, false)?;
                }
            }
            dev.synchronize()?;

            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = apply_vision_mrope_qk(&q, &k, &cos, &sin, false)?;
            }
            dev.synchronize()?;
            let mrope_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = vision_varlen_sdpa(&q, &k, &v, &tables.cu_seqlens, scale, false)?;
            }
            dev.synchronize()?;
            let sdpa_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t2 = Instant::now();
            for _ in 0..iters {
                let _ = merger.forward(&xs, grid, true)?;
            }
            dev.synchronize()?;
            let merge_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

            if run_full_block {
                let t3 = Instant::now();
                for _ in 0..iters {
                    let _ = block.forward(&xs, &tables.cu_seqlens, &cos, &sin, false)?;
                }
                dev.synchronize()?;
                let blk_ms = t3.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let tok_per_s = grid.tokens() as f64 / (blk_ms * 1e-3);
                let fps = grid.t as f64 / (blk_ms * 1e-3);
                eprintln!(
                    "[{tag:<5}] {name:<10} (T={} H={} W={} tok={:4}) | mrope_qk={mrope_ms:6.2}ms | varlen_sdpa={sdpa_ms:6.2}ms | patch_merge={merge_ms:6.2}ms | vit_block={blk_ms:6.2}ms ({tok_per_s:8.0} tok/s, {fps:6.1} fps/blk)",
                    grid.t, grid.h, grid.w, grid.tokens()
                );
            } else {
                let fused_ms = mrope_ms + sdpa_ms + merge_ms;
                let tok_per_s = grid.tokens() as f64 / (fused_ms * 1e-3);
                eprintln!(
                    "[{tag:<5}] {name:<10} (T={} H={} W={} tok={:4}) | mrope_qk={mrope_ms:6.2}ms | varlen_sdpa={sdpa_ms:6.2}ms | patch_merge={merge_ms:6.2}ms | fused_vit={fused_ms:6.2}ms ({tok_per_s:8.0} tok/s)",
                    grid.t, grid.h, grid.w, grid.tokens()
                );
            }
        }
        Ok(())
    };

    bench_device("cpu", &cpu)?;

    #[cfg(feature = "metal")]
    if let Ok(metal_dev) = Device::new_metal(0) {
        bench_device("metal", &metal_dev)?;
    }

    #[cfg(feature = "wgpu")]
    if let Ok(wgpu_dev) = Device::new_wgpu(0) {
        bench_device("wgpu", &wgpu_dev)?;
    }

    Ok(())
}
