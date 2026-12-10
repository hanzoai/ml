//! Cross-backend production qualification tests for canonical DSL persistent grouped quantized MoE:
//! - `try_moe_afq_gate_up_silu` (2/3/4/6/8-bit, group sizes 32/64/128, SiLU/GELU/ReLU)
//! - `try_moe_afq_down_weighted` (fused down + router-weighted reduce + optional shared residual)
//! - `try_moe_afq_grouped_proj` (persistent CSR-grouped prefill projection, shared & per-slot input)
//! - `try_moe_grouped_pq2_0` (persistent CSR-grouped ternary PQ2_0 GGUF 34-byte blocks)
//! - `try_moe_grouped_q4k` (persistent CSR-grouped GGUF Q4_K 144-byte superblocks)
//! - `try_moe_mxfp4_grouped_proj` (persistent CSR-grouped OCP MXFP4 E2M1 + E8M0 block-32)
//!
//! Runs identically on CUDA, Metal, ROCm, and Vulkan (Wave32 & Wave64).

#![cfg(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]

use hanzo_ml::moe_grouped::{
    build_moe_csr_bins, try_moe_afq_down_weighted, try_moe_afq_gate_up_silu_with_bins,
    try_moe_afq_grouped_proj_with_bins, try_moe_grouped_pq2_0_with_bins,
    try_moe_grouped_q4k_with_bins, try_moe_mxfp4_grouped_proj_with_bins,
};
use hanzo_ml::{DType, Device, Result, Tensor};

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

fn rand_f32(seed: &mut u64) -> f32 {
    let u = ((lcg(seed) >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn afq_pack_u32(codes: &[u32], rows: usize, k: usize, bits: usize) -> Vec<u32> {
    let kp = (k * bits) / 32;
    let mask = (1u32 << bits) - 1;
    let mut out = vec![0u32; rows * kp];
    for r in 0..rows {
        for j in 0..k {
            let q = codes[r * k + j] & mask;
            let bit_off = j * bits;
            let w = bit_off / 32;
            let sh = bit_off % 32;
            out[r * kp + w] |= q << sh;
            if sh + bits > 32 {
                out[r * kp + w + 1] |= q >> (32 - sh);
            }
        }
    }
    out
}

fn afq_dequant_cpu(
    wq: &[u32],
    scales: &[f32],
    biases: &[f32],
    rows: usize,
    k: usize,
    gs: usize,
    bits: usize,
) -> Vec<f32> {
    let kp = (k * bits) / 32;
    let gpr = k / gs;
    let mask = (1u32 << bits) - 1;
    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        for j in 0..k {
            let bit_off = j * bits;
            let w = bit_off / 32;
            let sh = bit_off % 32;
            let mut q = (wq[r * kp + w] >> sh) & mask;
            if sh + bits > 32 {
                q |= (wq[r * kp + w + 1] << (32 - sh)) & mask;
            }
            let g = j / gs;
            out[r * k + j] = biases[r * gpr + g] + (q as f32) * scales[r * gpr + g];
        }
    }
    out
}

fn pack_pq2_0_gguf_u32(codes: &[u8], scales: &[f32], rows: usize, k: usize) -> Vec<u32> {
    let nblk = rows * (k / 128);
    let mut bytes = Vec::with_capacity(nblk * 34);
    for b in 0..nblk {
        bytes.extend_from_slice(&half::f16::from_f32(scales[b]).to_le_bytes());
        for q in 0..32 {
            let base = b * 128 + q * 4;
            let byte = (codes[base] & 3)
                | ((codes[base + 1] & 3) << 2)
                | ((codes[base + 2] & 3) << 4)
                | ((codes[base + 3] & 3) << 6);
            bytes.push(byte);
        }
    }
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pack_q4k_gguf_u32(
    qs_nibbles: &[u8], // [rows * k], 0..15
    sc: &[u8],         // [rows * (k/256) * 8], 0..63
    mn: &[u8],         // [rows * (k/256) * 8], 0..63
    d: &[f32],         // [rows * (k/256)]
    dmin: &[f32],      // [rows * (k/256)]
    rows: usize,
    k: usize,
) -> Vec<u32> {
    let nblocks = rows * (k / 256);
    let mut words = Vec::with_capacity(nblocks * 36);
    for b in 0..nblocks {
        let d_bits = half::f16::from_f32(d[b]).to_bits() as u32;
        let dm_bits = half::f16::from_f32(dmin[b]).to_bits() as u32;
        words.push(d_bits | (dm_bits << 16));

        let mut sc_bytes = [0u8; 12];
        for j in 0..4 {
            let s = sc[b * 8 + j] & 63;
            let m = mn[b * 8 + j] & 63;
            let sh = sc[b * 8 + j + 4] & 63;
            let mh = mn[b * 8 + j + 4] & 63;
            sc_bytes[j] = s | ((sh >> 4) << 6);
            sc_bytes[j + 4] = m | ((mh >> 4) << 6);
            sc_bytes[j + 8] = (sh & 0x0F) | ((mh & 0x0F) << 4);
        }
        for c in sc_bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }

        let mut q_bytes = [0u8; 128];
        for chunk in 0..4 {
            for l in 0..32 {
                let lo = qs_nibbles[b * 256 + chunk * 64 + l] & 0x0F;
                let hi = qs_nibbles[b * 256 + chunk * 64 + 32 + l] & 0x0F;
                q_bytes[chunk * 32 + l] = lo | (hi << 4);
            }
        }
        for c in q_bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    }
    words
}

fn run_suite(dev: &Device, dtypes: &[DType]) -> Result<()> {
    let mut seed = 0x51A7_A0E0u64;
    let num_experts = 8usize;
    let num_tokens = 11usize; // empty experts + BM=4 full tiles + ragged tails
    let topk = 2usize;
    let n = 13usize; // non-multiple of 4 tests safe_col clamping
    let k = 256usize;

    // Leave experts 3 and 7 empty; assign 6+ tokens to expert 1.
    let mut ids_vec = Vec::with_capacity(num_tokens * topk);
    for t in 0..num_tokens {
        let e0 = if t < 6 { 1u32 } else { (t % 3) as u32 };
        let e1 = if e0 == 1 { 5u32 } else { 4u32 };
        ids_vec.push(e0);
        ids_vec.push(e1);
    }
    let ids = Tensor::from_vec(ids_vec.clone(), (num_tokens, topk), dev)?;
    let bins = build_moe_csr_bins(&ids, num_experts)?
        .expect("build_moe_csr_bins must succeed on GPU backend");

    let x_f32: Vec<f32> = (0..num_tokens * k)
        .map(|_| rand_f32(&mut seed) * 0.4)
        .collect();
    let act_f32: Vec<f32> = (0..num_tokens * topk * k)
        .map(|_| rand_f32(&mut seed) * 0.35)
        .collect();
    let w_router: Vec<f32> = (0..num_tokens * topk)
        .map(|i| if i % 2 == 0 { 0.7 } else { 0.3 })
        .collect();
    let shared_f32: Vec<f32> = (0..num_tokens * n)
        .map(|_| rand_f32(&mut seed) * 0.25)
        .collect();
    let w_router_t = Tensor::from_vec(w_router.clone(), (num_tokens, topk), dev)?;

    // 1. AFQ 2/3/4/6/8-bit: gate_up_silu + grouped_proj + down_weighted (with shared)
    for &dtype in dtypes {
        let tol = match dtype {
            DType::F32 => 5e-5f32,
            DType::F16 => 2e-2f32,
            DType::BF16 => 6e-2f32,
            _ => unreachable!(),
        };
        let x_t = Tensor::from_vec(x_f32.clone(), (num_tokens, k), dev)?.to_dtype(dtype)?;
        let act_t =
            Tensor::from_vec(act_f32.clone(), (num_tokens, topk, k), dev)?.to_dtype(dtype)?;
        let shared_t =
            Tensor::from_vec(shared_f32.clone(), (num_tokens, n), dev)?.to_dtype(dtype)?;

        for &(bits, gs) in &[(2usize, 32usize), (3, 64), (4, 64), (6, 32), (8, 128)] {
            let rows = num_experts * n;
            let gpr = k / gs;
            let mask = (1u32 << bits) - 1;
            let cg: Vec<u32> = (0..rows * k)
                .map(|_| (lcg(&mut seed) as u32) & mask)
                .collect();
            let cu: Vec<u32> = (0..rows * k)
                .map(|_| (lcg(&mut seed) as u32) & mask)
                .collect();
            let wg = afq_pack_u32(&cg, rows, k, bits);
            let wu = afq_pack_u32(&cu, rows, k, bits);
            let sg_f: Vec<f32> = (0..rows * gpr)
                .map(|_| rand_f32(&mut seed) * 0.08)
                .collect();
            let bg_f: Vec<f32> = (0..rows * gpr)
                .map(|_| rand_f32(&mut seed) * 0.04)
                .collect();
            let su_f: Vec<f32> = (0..rows * gpr)
                .map(|_| rand_f32(&mut seed) * 0.08)
                .collect();
            let bu_f: Vec<f32> = (0..rows * gpr)
                .map(|_| rand_f32(&mut seed) * 0.04)
                .collect();

            let kp = (k * bits) / 32;
            let wg_t = Tensor::from_vec(wg.clone(), (num_experts, n, kp), dev)?;
            let wu_t = Tensor::from_vec(wu.clone(), (num_experts, n, kp), dev)?;
            let sg_t =
                Tensor::from_vec(sg_f.clone(), (num_experts, n, gpr), dev)?.to_dtype(dtype)?;
            let bg_t =
                Tensor::from_vec(bg_f.clone(), (num_experts, n, gpr), dev)?.to_dtype(dtype)?;
            let su_t =
                Tensor::from_vec(su_f.clone(), (num_experts, n, gpr), dev)?.to_dtype(dtype)?;
            let bu_t =
                Tensor::from_vec(bu_f.clone(), (num_experts, n, gpr), dev)?.to_dtype(dtype)?;

            // Use rounded scales/biases/inputs for exact reference comparison
            let sg_r = sg_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let bg_r = bg_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let su_r = su_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let bu_r = bu_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let x_r = x_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let act_r = act_t
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let sh_r = shared_t
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let wg_ref = afq_dequant_cpu(&wg, &sg_r, &bg_r, rows, k, gs, bits);
            let wu_ref = afq_dequant_cpu(&wu, &su_r, &bu_r, rows, k, gs, bits);

            let gu_out = try_moe_afq_gate_up_silu_with_bins(
                &x_t, &wg_t, &sg_t, &bg_t, &wu_t, &su_t, &bu_t, &bins, gs, bits, 0,
            )?
            .expect("try_moe_afq_gate_up_silu_with_bins must return Some");
            let gu_got = gu_out
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let proj_out =
                try_moe_afq_grouped_proj_with_bins(&act_t, &wg_t, &sg_t, &bg_t, &bins, gs, bits)?
                    .expect("try_moe_afq_grouped_proj_with_bins must return Some");
            let proj_got = proj_out
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let down_out = try_moe_afq_down_weighted(
                &act_t,
                &wg_t,
                &sg_t,
                &bg_t,
                &ids,
                &w_router_t,
                Some(&shared_t),
                gs,
                bits,
            )?
            .expect("try_moe_afq_down_weighted must return Some");
            let down_got = down_out
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let mut gu_err = 0.0f32;
            let mut pr_err = 0.0f32;
            let mut dn_err = 0.0f32;
            for t in 0..num_tokens {
                for c in 0..n {
                    let mut want_dn = sh_r[t * n + c];
                    for sl in 0..topk {
                        let e = ids_vec[t * topk + sl] as usize;
                        let mut ga = 0.0f32;
                        let mut ua = 0.0f32;
                        let mut pa = 0.0f32;
                        for j in 0..k {
                            let wgv = wg_ref[(e * n + c) * k + j];
                            let wuv = wu_ref[(e * n + c) * k + j];
                            ga += wgv * x_r[t * k + j];
                            ua += wuv * x_r[t * k + j];
                            pa += wgv * act_r[(t * topk + sl) * k + j];
                        }
                        let want_gu = (ga / (1.0 + (-ga).exp())) * ua;
                        gu_err = gu_err.max(
                            (gu_got[(t * topk + sl) * n + c] - want_gu).abs()
                                / want_gu.abs().max(1.0),
                        );
                        pr_err = pr_err.max(
                            (proj_got[(t * topk + sl) * n + c] - pa).abs() / pa.abs().max(1.0),
                        );
                        want_dn += w_router[t * topk + sl] * pa;
                    }
                    dn_err =
                        dn_err.max((down_got[t * n + c] - want_dn).abs() / want_dn.abs().max(1.0));
                }
            }
            assert!(
                gu_err < tol,
                "AFQ gate_up_silu dtype={dtype:?} bits={bits} gs={gs}: rel_err={gu_err}"
            );
            assert!(
                pr_err < tol,
                "AFQ grouped_proj dtype={dtype:?} bits={bits} gs={gs}: rel_err={pr_err}"
            );
            assert!(
                dn_err < tol,
                "AFQ down_weighted dtype={dtype:?} bits={bits} gs={gs}: rel_err={dn_err}"
            );
        }

        // 2. Ternary PQ2_0 grouped MoE
        let rows = num_experts * n;
        let pq_codes: Vec<u8> = (0..rows * k).map(|_| (lcg(&mut seed) & 3) as u8).collect();
        let pq_scales: Vec<f32> = (0..rows * (k / 128))
            .map(|_| rand_f32(&mut seed) * 0.2)
            .collect();
        let pq_words = pack_pq2_0_gguf_u32(&pq_codes, &pq_scales, rows, k);
        let pq_t = Tensor::from_vec(pq_words, pq_codes.len() / 16 + rows * (k / 128), dev)
            .or_else(|_| {
                let w = pack_pq2_0_gguf_u32(&pq_codes, &pq_scales, rows, k);
                let len = w.len();
                Tensor::from_vec(w, len, dev)
            })?;
        let pq_out = try_moe_grouped_pq2_0_with_bins(&pq_t, &x_t, &bins, n, k)?
            .expect("try_moe_grouped_pq2_0_with_bins must return Some");
        let pq_got = pq_out
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let x_r = x_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut pq_err = 0.0f32;
        for t in 0..num_tokens {
            for sl in 0..topk {
                let e = ids_vec[t * topk + sl] as usize;
                for c in 0..n {
                    let row = e * n + c;
                    let mut want = 0.0f32;
                    for j in 0..k {
                        let d = half::f16::from_f32(pq_scales[row * (k / 128) + j / 128]).to_f32();
                        let wv = d * (pq_codes[row * k + j] as f32 - 1.0);
                        want += wv * x_r[t * k + j];
                    }
                    pq_err = pq_err
                        .max((pq_got[(t * topk + sl) * n + c] - want).abs() / want.abs().max(1.0));
                }
            }
        }
        assert!(pq_err < tol, "PQ2_0 grouped dtype={dtype:?}: err={pq_err}");

        // 3. GGUF Q4_K grouped MoE
        let nblocks = rows * (k / 256);
        let q4_qs: Vec<u8> = (0..rows * k).map(|_| (lcg(&mut seed) & 15) as u8).collect();
        let q4_sc: Vec<u8> = (0..nblocks * 8)
            .map(|_| (lcg(&mut seed) & 63) as u8)
            .collect();
        let q4_mn: Vec<u8> = (0..nblocks * 8)
            .map(|_| (lcg(&mut seed) & 63) as u8)
            .collect();
        let q4_d: Vec<f32> = (0..nblocks)
            .map(|_| rand_f32(&mut seed).abs() * 0.05)
            .collect();
        let q4_dm: Vec<f32> = (0..nblocks)
            .map(|_| rand_f32(&mut seed).abs() * 0.02)
            .collect();
        let q4_words = pack_q4k_gguf_u32(&q4_qs, &q4_sc, &q4_mn, &q4_d, &q4_dm, rows, k);
        let q4_len = q4_words.len();
        let q4_t = Tensor::from_vec(q4_words, q4_len, dev)?;
        let q4_out = try_moe_grouped_q4k_with_bins(&q4_t, &x_t, &bins, n, k)?
            .expect("try_moe_grouped_q4k_with_bins must return Some");
        let q4_got = q4_out
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut q4_err = 0.0f32;
        for t in 0..num_tokens {
            for sl in 0..topk {
                let e = ids_vec[t * topk + sl] as usize;
                for c in 0..n {
                    let row = e * n + c;
                    let mut want = 0.0f32;
                    for blk in 0..(k / 256) {
                        let bi = row * (k / 256) + blk;
                        let d = half::f16::from_f32(q4_d[bi]).to_f32();
                        let dm = half::f16::from_f32(q4_dm[bi]).to_f32();
                        for sb in 0..8 {
                            let ds = d * (q4_sc[bi * 8 + sb] as f32);
                            let ms = dm * (q4_mn[bi * 8 + sb] as f32);
                            for l in 0..32 {
                                let j = blk * 256 + sb * 32 + l;
                                let q = q4_qs[row * k + j] as f32;
                                want += (ds * q - ms) * x_r[t * k + j];
                            }
                        }
                    }
                    q4_err = q4_err
                        .max((q4_got[(t * topk + sl) * n + c] - want).abs() / want.abs().max(1.0));
                }
            }
        }
        assert!(q4_err < tol, "Q4_K grouped dtype={dtype:?}: err={q4_err}");

        // 4. OCP MXFP4 (E2M1 + E8M0) grouped MoE
        const FP4_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let mut w_fp4 = vec![0u32; rows * (k / 8)];
        for w in &mut w_fp4 {
            *w = lcg(&mut seed) as u32;
        }
        let s_bytes: Vec<u8> = (0..rows * (k / 32))
            .map(|_| 124 + ((lcg(&mut seed) % 6) as u8))
            .collect();
        let mut s_u32 = vec![0u32; s_bytes.len().div_ceil(4)];
        for (i, &b) in s_bytes.iter().enumerate() {
            s_u32[i / 4] |= (b as u32) << ((i % 4) * 8);
        }
        let wf_len = w_fp4.len();
        let sc_len = s_u32.len();
        let wf_t = Tensor::from_vec(w_fp4.clone(), wf_len, dev)?;
        let sc_t = Tensor::from_vec(s_u32, sc_len, dev)?;
        let fp4_out = try_moe_mxfp4_grouped_proj_with_bins(&wf_t, &sc_t, &x_t, &bins, n, k)?
            .expect("try_moe_mxfp4_grouped_proj_with_bins must return Some");
        let fp4_got = fp4_out
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut fp4_err = 0.0f32;
        for t in 0..num_tokens {
            for sl in 0..topk {
                let e = ids_vec[t * topk + sl] as usize;
                for c in 0..n {
                    let row = e * n + c;
                    let mut want = 0.0f32;
                    for j in 0..k {
                        let eb = s_bytes[row * (k / 32) + j / 32] as u32;
                        let sc = f32::from_bits(eb << 23);
                        let word = w_fp4[row * (k / 8) + j / 8];
                        let nib = ((word >> ((j % 8) * 4)) & 0xF) as usize;
                        want += sc * FP4_LUT[nib] * x_r[t * k + j];
                    }
                    fp4_err = fp4_err
                        .max((fp4_got[(t * topk + sl) * n + c] - want).abs() / want.abs().max(1.0));
                }
            }
        }
        assert!(
            fp4_err < tol,
            "MXFP4 grouped dtype={dtype:?}: err={fp4_err}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_moe_grouped_all_formats_prod() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    run_suite(&dev, &[DType::F32, DType::F16, DType::BF16])
}

#[cfg(feature = "metal")]
#[test]
fn metal_moe_grouped_all_formats_prod() -> Result<()> {
    let dev = Device::new_metal(0)?;
    run_suite(&dev, &[DType::F32, DType::F16, DType::BF16])
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_moe_grouped_all_formats_prod() -> Result<()> {
    let dev = Device::new_rocm(0)?;
    run_suite(&dev, &[DType::F32, DType::F16, DType::BF16])
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_moe_grouped_all_formats_prod() -> Result<()> {
    let dev = Device::new_vulkan(0)?;
    run_suite(&dev, &[DType::F32])
}
