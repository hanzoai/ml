//! Live GPU parity tests for canonical DSL `qsa_topk_expand`, `qsa_gather_paged_kv`
//! (BF16/F16/F32 and fused F8E4M3 dequant+scale), and CUDA `moe_gate_up` shared-Q8_1 fusion.

use hanzo_ml::dflash2_qsa::{try_qsa_gather_paged_kv, try_qsa_topk_expand};
use hanzo_ml::{DType, Device, Result, Tensor};

fn cpu_top_expand(
    scores: &[f32],
    visible_g: usize,
    blocks: usize,
    ratio: usize,
    tail_start: u32,
    tail_len: usize,
    out_width: usize,
) -> Vec<u32> {
    let mut idx: Vec<usize> = (0..visible_g).collect();
    if blocks < idx.len() {
        let key = |i: usize| {
            let v = scores[i];
            if v == 0.0 {
                0.0
            } else {
                v
            }
        };
        idx.select_nth_unstable_by(blocks - 1, |&a, &b| {
            let ka = key(a);
            let kb = key(b);
            match (ka.is_nan(), kb.is_nan()) {
                (true, true) => a.cmp(&b),
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => kb.total_cmp(&ka).then(a.cmp(&b)),
            }
        });
        idx.truncate(blocks);
        idx.sort_unstable();
    }
    let mut out = Vec::with_capacity(out_width);
    for g in idx {
        for r in 0..ratio {
            out.push((g * ratio + r) as u32);
        }
    }
    for t in 0..tail_len {
        out.push(tail_start + t as u32);
    }
    while out.len() < out_width {
        out.push(u32::MAX);
    }
    out
}

fn run_qsa_topk_parity(dev: &Device) -> Result<()> {
    // Case 1: Zen7 exact decode geometry at ctx=4617: G=1154, blocks=512, ratio=4, tail=1
    let g = 1154usize;
    let blocks = 512usize;
    let ratio = 4usize;
    let tail_start = (g * ratio) as u32;
    let tail_len = 1usize;
    let out_width = blocks * ratio + tail_len;
    let mut scores = Vec::with_capacity(g);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..g {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = if i % 37 == 0 {
            0.0f32
        } else if i % 37 == 1 {
            -0.0f32
        } else if i % 53 == 0 {
            1.25f32 // deliberate ties
        } else if i % 101 == 0 {
            -3.5f32
        } else {
            (((state >> 33) as i32) as f32) * 1e-8
        };
        scores.push(v);
    }
    let s_t = Tensor::from_vec(scores.clone(), (1, g), dev)?;
    let meta_t = Tensor::from_vec(vec![g as u32, tail_start, tail_len as u32], (3,), dev)?;
    let got_t = try_qsa_topk_expand(&s_t, &meta_t, blocks, ratio, out_width)?
        .expect("try_qsa_topk_expand must dispatch on GPU");
    let got = got_t.flatten_all()?.to_vec1::<u32>()?;
    let want = cpu_top_expand(&scores, g, blocks, ratio, tail_start, tail_len, out_width);
    assert_eq!(got, want, "qsa_topk_expand decode 512/1154 mismatch");

    // Case 2: Multi-row prefill with varying causal visible_g (including <= blocks and > blocks)
    let rows = 8usize;
    let stride_g = 700usize;
    let mut scores2 = vec![0.0f32; rows * stride_g];
    let mut meta2 = Vec::with_capacity(rows * 3);
    let vis = [100usize, 512, 513, 550, 600, 640, 699, 700];
    for r in 0..rows {
        for c in 0..stride_g {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            scores2[r * stride_g + c] = if c % 17 == 0 {
                0.5f32
            } else {
                (((state >> 40) as i32) as f32) * 1e-5
            };
        }
        meta2.extend_from_slice(&[vis[r] as u32, 0u32, 0u32]);
    }
    let s2 = Tensor::from_vec(scores2.clone(), (rows, stride_g), dev)?;
    let m2 = Tensor::from_vec(meta2, (rows * 3,), dev)?;
    let got2 = try_qsa_topk_expand(&s2, &m2, blocks, 1, blocks)?
        .expect("try_qsa_topk_expand prefill must dispatch on GPU")
        .to_vec2::<u32>()?;
    for r in 0..rows {
        let want_r = cpu_top_expand(
            &scores2[r * stride_g..(r + 1) * stride_g],
            vis[r],
            blocks,
            1,
            0,
            0,
            blocks,
        );
        assert_eq!(got2[r], want_r, "qsa_topk_expand prefill row {r} mismatch");
    }
    Ok(())
}

fn run_qsa_gather_parity(dev: &Device) -> Result<()> {
    let num_blocks = 8usize;
    let heads = 2usize;
    let dim = 256usize;
    let block_size = 16usize;
    let x_vec = 8usize;
    let chunks = dim / x_vec;
    let table: Vec<u32> = vec![5, 2, 7, 0, 4, 1, 6, 3];
    let tokens: Vec<u32> = vec![0, 3, 15, 16, 17, 45, 79, 127];
    let n_tokens = tokens.len();

    let bt_t = Tensor::from_vec(table.clone(), (table.len(),), dev)?;
    let tk_t = Tensor::from_vec(tokens.clone(), (n_tokens,), dev)?;

    // Layout 0 (Key [B,H,D/x,S,x]), 1 (Value [B,H,D,S]), 2 (Hnd [B,H,S,D]) in F32
    let total = num_blocks * heads * dim * block_size;
    let data: Vec<f32> = (0..total)
        .map(|i| ((i % 997) as f32 - 498.0) * 0.01)
        .collect();

    for layout_kind in 0u32..3 {
        let cache = match layout_kind {
            0 => Tensor::from_vec(
                data.clone(),
                (num_blocks, heads, chunks, block_size, x_vec),
                dev,
            )?,
            1 => Tensor::from_vec(data.clone(), (num_blocks, heads, dim, block_size), dev)?,
            _ => Tensor::from_vec(data.clone(), (num_blocks, heads, block_size, dim), dev)?,
        };
        let got = try_qsa_gather_paged_kv(
            &cache,
            &bt_t,
            &tk_t,
            layout_kind,
            heads,
            dim,
            block_size,
            x_vec,
            None,
            None,
        )?
        .expect("try_qsa_gather_paged_kv F32 must dispatch on GPU")
        .flatten_all()?
        .to_vec1::<f32>()?;
        for h in 0..heads {
            for (ti, &tok) in tokens.iter().enumerate() {
                let blk = table[(tok as usize) / block_size] as usize;
                let off = (tok as usize) % block_size;
                for d in 0..dim {
                    let src = match layout_kind {
                        0 => {
                            (((blk * heads + h) * chunks + d / x_vec) * block_size + off) * x_vec
                                + (d % x_vec)
                        }
                        1 => ((blk * heads + h) * dim + d) * block_size + off,
                        _ => ((blk * heads + h) * block_size + off) * dim + d,
                    };
                    let want = data[src];
                    let g = got[(h * n_tokens + ti) * dim + d];
                    assert_eq!(g, want, "layout {layout_kind} h={h} t={ti} d={d}");
                }
            }
        }
    }

    // F8E4M3 fused dequant + scale test (CUDA/ROCm/Metal)
    if !dev.is_vulkan() {
        let fp8_src: Vec<float8::F8E4M3> = (0..total)
            .map(|i| float8::F8E4M3::from_f32(((i % 61) as f32 - 30.0) * 0.25))
            .collect();
        let cache_fp8 =
            Tensor::from_vec(fp8_src.clone(), (num_blocks, heads, dim, block_size), dev)?;
        let scale = Tensor::from_vec(vec![0.375f32], (1,), dev)?;
        let got = try_qsa_gather_paged_kv(
            &cache_fp8,
            &bt_t,
            &tk_t,
            1,
            heads,
            dim,
            block_size,
            1,
            Some(&scale),
            Some(DType::BF16),
        )?
        .expect("try_qsa_gather_paged_kv FP8 must dispatch on GPU")
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        for h in 0..heads {
            for (ti, &tok) in tokens.iter().enumerate() {
                let blk = table[(tok as usize) / block_size] as usize;
                let off = (tok as usize) % block_size;
                for d in 0..dim {
                    let src = ((blk * heads + h) * dim + d) * block_size + off;
                    let want = half::bf16::from_f32(fp8_src[src].to_f32() * 0.375f32).to_f32();
                    let g = got[(h * n_tokens + ti) * dim + d];
                    assert!(
                        (g - want).abs() <= 1e-6,
                        "fp8 gather mismatch h={h} t={ti} d={d}: got={g} want={want}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn qsa_topk_and_gather_cuda_parity() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    run_qsa_topk_parity(&dev)?;
    run_qsa_gather_parity(&dev)?;

    // Also verify CUDA `moe_gate_up` shared-Q8_1 + zero-memset is bit-exact vs 2x indexed_moe_forward.
    use hanzo_ml::quantized::{moe_gate_up, GgmlDType, QMatMul, QTensor};
    let (e, n, k, topk) = (8usize, 64usize, 256usize, 4usize);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 40) as i32) as f32) * 1e-6
    };
    let gw: Vec<f32> = (0..e * n * k).map(|_| next_f32()).collect();
    let uw: Vec<f32> = (0..e * n * k).map(|_| next_f32()).collect();
    let xv: Vec<f32> = (0..k).map(|_| next_f32()).collect();
    let ids = Tensor::from_vec(vec![0u32, 3, 5, 7], (1, topk), &dev)?;
    let x = Tensor::from_vec(xv, (1, 1, k), &dev)?.to_dtype(DType::BF16)?;

    for dt in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
        let gq = QTensor::quantize(&Tensor::from_vec(gw.clone(), (e, n, k), &dev)?, dt)?;
        let uq = QTensor::quantize(&Tensor::from_vec(uw.clone(), (e, n, k), &dev)?, dt)?;
        let gmm = QMatMul::from_qtensor(gq)?;
        let umm = QMatMul::from_qtensor(uq)?;
        let (g_fused, u_fused) = moe_gate_up(&x, &ids, &gmm, &umm)?;
        let g_ref = gmm.indexed_moe_forward(&x, &ids)?;
        let u_ref = umm.indexed_moe_forward(&x, &ids)?;
        let dg = (g_fused.to_dtype(DType::F32)? - g_ref.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let du = (u_fused.to_dtype(DType::F32)? - u_ref.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(dg, 0.0, "CUDA moe_gate_up gate diff for {dt:?}: {dg}");
        assert_eq!(du, 0.0, "CUDA moe_gate_up up diff for {dt:?}: {du}");
    }
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn qsa_topk_and_gather_rocm_parity() -> Result<()> {
    let dev = Device::new_rocm(0)?;
    run_qsa_topk_parity(&dev)?;
    run_qsa_gather_parity(&dev)?;
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn qsa_topk_and_gather_metal_parity() -> Result<()> {
    let dev = Device::new_metal(0)?;
    run_qsa_topk_parity(&dev)?;
    run_qsa_gather_parity(&dev)?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn qsa_topk_and_gather_vulkan_parity() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    run_qsa_topk_parity(&dev)?;
    run_qsa_gather_parity(&dev)?;
    Ok(())
}
