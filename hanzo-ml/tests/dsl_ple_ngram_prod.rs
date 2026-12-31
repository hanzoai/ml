//! Cross-backend numerical parity & MVCC isolation tests for canonical DSL PR 3 operators:
//! - `ple_ngram_hash`: bit-exact 64-bit rolling hash parity (including 63-bit multipliers & EOS cutoff)
//! - `ple_gate_norm`: fused per-stream RMSNorm + signed-sqrt sigmoid gate + post-gate RMSNorm
//! - `ple_dilated_conv_silu_add`: fused dilated depthwise conv1d + SiLU + gv residual + state & trail rollback
//! - `ple_fp8_gather_overlay` + `SparseMemoryOverlay`: all 254 OCP FP8 E4M3FN byte values +
//!   EngramEdit/MoDE MVCC revision pinning & selective invalidation.

#![cfg(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]

use hanzo_ml::ple_ngram::{
    try_ple_dilated_conv_silu_add, try_ple_fp8_gather_overlay, try_ple_gate_norm,
    try_ple_ngram_hash, SparseMemoryOverlay,
};
use hanzo_ml::{DType, Device, Tensor};

fn test_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        return Device::new_cuda(0).expect("CUDA device 0");
    }
    #[cfg(all(not(feature = "cuda"), feature = "metal"))]
    {
        return Device::new_metal(0).expect("Metal device 0");
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "metal"), feature = "rocm"))]
    {
        return Device::new_rocm(0).expect("ROCm device 0");
    }
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "metal"),
        not(feature = "rocm"),
        feature = "vulkan"
    ))]
    {
        return Device::new_vulkan(0).expect("Vulkan device 0");
    }
}

fn supported_dtypes(dev: &Device) -> Vec<DType> {
    match dev {
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => vec![DType::F32],
        _ => vec![DType::F32, DType::F16, DType::BF16],
    }
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn scale_rel(want: &[f32], got: &[f32]) -> (f32, f32) {
    assert_eq!(want.len(), got.len());
    let max_ref = want.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-12);
    let max_abs = want
        .iter()
        .zip(got)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    (max_abs, max_abs / max_ref)
}

fn round_trip_f32(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn prep_offset_1d(vals: &[f32], pad: usize, dtype: DType, dev: &Device) -> Tensor {
    let mut buf = vec![42.0f32; pad];
    buf.extend_from_slice(vals);
    let full = Tensor::from_vec(buf, (pad + vals.len(),), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    full.narrow(0, pad, vals.len()).unwrap()
}

#[test]
fn dsl_ple_ngram_hash_bit_exact() {
    let dev = test_device();
    let batch = 3usize;
    let seq_len = 19usize;
    let order = 4usize;
    let heads = 4usize;
    let eos = 151645u32;
    let span = order - 1;
    let total_heads = span * heads;

    // Realistic Qwen4 63-bit odd multipliers (< 2^63 / 248320) & large primes including >2^31.
    let mult: Vec<u64> = vec![
        0x0000_2a9f_7b31_4c55u64,
        0x0000_1f43_e819_91a7u64,
        0x0000_3917_c205_7e1du64,
        0x0000_20b5_a463_d83bu64,
    ];
    let sizes: Vec<u64> = vec![
        1_000_003,
        2_000_003,
        3_000_017,
        2_147_483_647, // 2^31 - 1
        2_147_483_659, // > 2^31 (tests msb carry in mod_u64_u32!)
        5_000_011,
        7_000_003,
        9_000_011,
        11_000_003,
        13_000_027,
        17_000_017,
        19_000_009,
    ];
    let mut offsets = Vec::with_capacity(total_heads);
    let mut acc = 0u64;
    for &s in &sizes {
        offsets.push(acc % 100_000_000);
        acc += s;
    }

    let seq_stride = span + seq_len;
    let mut seq_host = Vec::with_capacity(batch * seq_stride);
    for b in 0..batch {
        for p in 0..seq_stride {
            let tok = if p < span && b == 0 {
                eos
            } else if (p + b) % 7 == 0 {
                eos
            } else {
                ((b * 10007 + p * 7919 + 12345) % 248_320) as u32
            };
            seq_host.push(tok);
        }
    }

    // Independent u64 CPU reference matching ngram.rs::Hash::rows
    let mut want = Vec::with_capacity(batch * seq_len * total_heads);
    for b in 0..batch {
        let row = &seq_host[b * seq_stride..(b + 1) * seq_stride];
        for t in span..seq_stride {
            let mut mixed = u64::from(row[t]) * mult[0];
            let mut cut = false;
            for n in 2..=order {
                let back = row[t + 1 - n];
                mixed ^= u64::from(if cut { eos } else { back }) * mult[n - 1];
                cut |= back == eos;
                for h in (n - 2) * heads..(n - 1) * heads {
                    want.push((mixed % sizes[h] + offsets[h]) as u32);
                }
            }
        }
    }

    let mult_lo: Vec<u32> = mult.iter().map(|&m| m as u32).collect();
    let mult_hi: Vec<u32> = mult.iter().map(|&m| (m >> 32) as u32).collect();
    let sizes_u32: Vec<u32> = sizes.iter().map(|&s| s as u32).collect();
    let offsets_u32: Vec<u32> = offsets.iter().map(|&o| o as u32).collect();

    let mut seq_padded = vec![99u32; 5];
    seq_padded.extend_from_slice(&seq_host);
    let seq_t = Tensor::from_vec(seq_padded, (5 + seq_host.len(),), &dev)
        .unwrap()
        .narrow(0, 5, seq_host.len())
        .unwrap()
        .reshape((batch, seq_stride))
        .unwrap();
    let ml_t = Tensor::from_vec(mult_lo, (order,), &dev).unwrap();
    let mh_t = Tensor::from_vec(mult_hi, (order,), &dev).unwrap();
    let sz_t = Tensor::from_vec(sizes_u32, (total_heads,), &dev).unwrap();
    let off_t = Tensor::from_vec(offsets_u32, (total_heads,), &dev).unwrap();

    let got_t = try_ple_ngram_hash(&seq_t, &ml_t, &mh_t, &sz_t, &off_t, order, heads, eos)
        .unwrap()
        .expect("ple_ngram_hash DSL should dispatch on GPU");
    assert_eq!(got_t.dtype(), DType::U32);
    assert_eq!(got_t.dims(), &[batch, seq_len, total_heads]);
    let got = got_t.flatten_all().unwrap().to_vec1::<u32>().unwrap();
    assert_eq!(
        got, want,
        "ple_ngram_hash must be bit-exact against u64 Hash::rows"
    );
}

#[test]
fn dsl_ple_gate_norm_and_dilated_conv_parity_and_trail() {
    let dev = test_device();
    let batch = 2usize;
    let seq_len = 7usize;
    let n_streams = 4usize;
    let hidden = 128usize;
    let channels = n_streams * hidden;
    let kernel = 4usize;
    let dilation = 3usize;
    let rows = (kernel - 1) * dilation;
    let eps = 1e-6f32;

    let x_raw = det_vec(batch * seq_len * n_streams * hidden, 601, 0.8);
    let k_raw = det_vec(batch * seq_len * n_streams * hidden, 602, 0.8);
    let v_raw = det_vec(batch * seq_len * hidden, 603, 0.8);
    let nq_raw: Vec<f32> = det_vec(channels, 604, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let nk_raw: Vec<f32> = det_vec(channels, 605, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let nc_raw: Vec<f32> = det_vec(channels, 606, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let cw_raw = det_vec(channels * kernel, 607, 0.4);
    let st_raw = det_vec(batch * channels * rows, 608, 0.5);

    for dtype in supported_dtypes(&dev) {
        let x_t = prep_offset_1d(&x_raw, 11, dtype, &dev)
            .reshape((batch, seq_len, n_streams, hidden))
            .unwrap();
        let k_t = prep_offset_1d(&k_raw, 7, dtype, &dev)
            .reshape((batch, seq_len, n_streams, hidden))
            .unwrap();
        let v_t = prep_offset_1d(&v_raw, 9, dtype, &dev)
            .reshape((batch, seq_len, hidden))
            .unwrap();
        let nq_t = Tensor::from_vec(nq_raw.clone(), (n_streams, hidden), &dev).unwrap();
        let nk_t = Tensor::from_vec(nk_raw.clone(), (n_streams, hidden), &dev).unwrap();
        let nc_t = Tensor::from_vec(nc_raw.clone(), (n_streams, hidden), &dev).unwrap();
        let cw_t = prep_offset_1d(&cw_raw, 5, dtype, &dev)
            .reshape((channels, kernel))
            .unwrap();
        let st_t = prep_offset_1d(&st_raw, 13, dtype, &dev)
            .reshape((batch, channels, rows))
            .unwrap();

        let x_q = round_trip_f32(&x_t);
        let k_q = round_trip_f32(&k_t);
        let v_q = round_trip_f32(&v_t);
        let cw_q = round_trip_f32(&cw_t);
        let st_q = round_trip_f32(&st_t);

        let (gv_t, u_t) = try_ple_gate_norm(&x_t, &k_t, &v_t, &nq_t, &nk_t, &nc_t, eps)
            .unwrap()
            .expect("ple_gate_norm DSL should dispatch");
        assert_eq!(gv_t.dtype(), dtype);
        assert_eq!(u_t.dtype(), dtype);
        assert_eq!(gv_t.dims(), &[batch, seq_len, n_streams, hidden]);

        let got_gv = round_trip_f32(&gv_t);
        let got_u = round_trip_f32(&u_t);

        // CPU f64 reference for ple_gate_norm
        let tokens = batch * seq_len;
        let mut ref_gv = vec![0f32; tokens * channels];
        let mut ref_u = vec![0f32; tokens * channels];
        for tok in 0..tokens {
            for s in 0..n_streams {
                let rb = (tok * n_streams + s) * hidden;
                let wb = s * hidden;
                let vb = tok * hidden;
                let sq_x: f64 = (0..hidden).map(|c| (x_q[rb + c] as f64).powi(2)).sum();
                let sq_k: f64 = (0..hidden).map(|c| (k_q[rb + c] as f64).powi(2)).sum();
                let rstd_x = 1.0 / (sq_x / hidden as f64 + eps as f64).sqrt();
                let rstd_k = 1.0 / (sq_k / hidden as f64 + eps as f64).sqrt();
                let dot: f64 = (0..hidden)
                    .map(|c| {
                        (x_q[rb + c] as f64 * rstd_x * nq_raw[wb + c] as f64)
                            * (k_q[rb + c] as f64 * rstd_k * nk_raw[wb + c] as f64)
                    })
                    .sum();
                let score = dot / (hidden as f64).sqrt();
                let gate = 1.0 / (1.0 + (-(score.signum() * score.abs().max(1e-6).sqrt())).exp());
                let sq_gv: f64 = (0..hidden)
                    .map(|c| (gate * v_q[vb + c] as f64).powi(2))
                    .sum();
                let rstd_gv = 1.0 / (sq_gv / hidden as f64 + eps as f64).sqrt();
                for c in 0..hidden {
                    let gvf = (gate * v_q[vb + c] as f64) as f32;
                    ref_gv[rb + c] = gvf;
                    ref_u[rb + c] = (gvf as f64 * rstd_gv * nc_raw[wb + c] as f64) as f32;
                }
            }
        }
        let tol = match dtype {
            DType::F32 => 1e-5,
            DType::F16 => 3e-3,
            DType::BF16 => 1.5e-2,
            _ => unreachable!(),
        };
        let (ma_g, mr_g) = scale_rel(&ref_gv, &got_gv);
        let (ma_u, mr_u) = scale_rel(&ref_u, &got_u);
        assert!(
            mr_g < tol && mr_u < tol,
            "ple_gate_norm dtype={dtype:?} gv=({ma_g:.2e},{mr_g:.2e}) u=({ma_u:.2e},{mr_u:.2e})"
        );

        // Chained ple_dilated_conv_silu_add with trail recording
        let u_3d = u_t.reshape((batch, seq_len, channels)).unwrap();
        let gv_3d = gv_t.reshape((batch, seq_len, channels)).unwrap();
        let (delta_t, st_out_t, trail_opt) =
            try_ple_dilated_conv_silu_add(&u_3d, &gv_3d, &cw_t, &st_t, dilation, true, true)
                .unwrap()
                .expect("ple_dilated_conv_silu_add DSL should dispatch");
        let trail_t = trail_opt.expect("trail should be returned when record_trail=true");
        assert_eq!(delta_t.dtype(), DType::F32);
        assert_eq!(delta_t.dims(), &[batch, seq_len, channels]);
        assert_eq!(st_out_t.dims(), &[batch, channels, rows]);
        assert_eq!(trail_t.dims(), &[seq_len, batch, channels, rows]);

        let got_delta = delta_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let got_st = round_trip_f32(&st_out_t);
        let got_trail = round_trip_f32(&trail_t);

        let mut ref_delta = vec![0f32; batch * seq_len * channels];
        let mut ref_st = vec![0f32; batch * channels * rows];
        for b in 0..batch {
            for c in 0..channels {
                let mut hist = Vec::with_capacity(rows + seq_len);
                for r in 0..rows {
                    hist.push(st_q[(b * channels + c) * rows + r] as f64);
                }
                for t in 0..seq_len {
                    hist.push(got_u[(b * seq_len + t) * channels + c] as f64);
                }
                for t in 0..seq_len {
                    let mut acc = 0.0f64;
                    for j in 0..kernel {
                        acc += hist[t + j * dilation] * (cw_q[c * kernel + j] as f64);
                    }
                    let silu = acc / (1.0 + (-acc).exp());
                    ref_delta[(b * seq_len + t) * channels + c] =
                        (got_gv[(b * seq_len + t) * channels + c] as f64 + silu) as f32;
                }
                for r in 0..rows {
                    ref_st[(b * channels + c) * rows + r] = hist[seq_len + r] as f32;
                }
            }
        }
        let (ma_d, mr_d) = scale_rel(&ref_delta, &got_delta);
        let (ma_s, mr_s) = scale_rel(&ref_st, &got_st);
        assert!(
            mr_d < tol && mr_s < 1e-6,
            "ple_dilated_conv dtype={dtype:?} delta=({ma_d:.2e},{mr_d:.2e}) state=({ma_s:.2e},{mr_s:.2e})"
        );
        // Last trail step must equal final state_out bit-for-bit.
        let last_trail_off = (seq_len - 1) * batch * channels * rows;
        assert_eq!(&got_trail[last_trail_off..], &got_st[..]);
    }
}

fn ref_decode_fp8_e4m3(byte: u8) -> f32 {
    let sign = (byte >> 7) & 1;
    let exp = (byte >> 3) & 0xf;
    let mant = byte & 0x7;
    let mag = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        0.0f32
    } else {
        2.0f32.powi((exp as i32) - 7) * (1.0 + (mant as f32) / 8.0)
    };
    if sign != 0 {
        -mag
    } else {
        mag
    }
}

#[test]
fn dsl_ple_fp8_gather_and_engram_mvcc_overlay() {
    let dev = test_device();
    // 16 rows x 16 cols = 256 bytes covering EVERY possible FP8 E4M3 byte 0..=255!
    let base_rows = 16usize;
    let width = 16usize;
    let scale = 0.375f32;
    let bytes: Vec<u8> = (0..256).map(|i| i as u8).collect();
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let base_t = Tensor::from_vec(words, (base_rows * width / 4,), &dev).unwrap();

    let all_ids: Vec<u32> = (0..base_rows as u32).collect();
    let ids_t = Tensor::from_vec(all_ids.clone(), (base_rows,), &dev).unwrap();

    // 1. Verify bit-exact OCP FP8 E4M3FN decoding for all 256 byte values in F32 (no overlay).
    let got_base = try_ple_fp8_gather_overlay(&ids_t, &base_t, None, width, scale, DType::F32)
        .unwrap()
        .expect("ple_fp8_gather_overlay should dispatch");
    let got_vec = got_base.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    for b in 0..256usize {
        let want = ref_decode_fp8_e4m3(b as u8) * scale;
        assert!(
            (got_vec[b] - want).abs() <= 1e-6,
            "FP8 E4M3 byte 0x{b:02x}: got={} want={want}",
            got_vec[b]
        );
    }

    // 2. Verify EngramEdit / MoDE MVCC snapshot isolation across pinned revisions & all supported dtypes.
    for dtype in supported_dtypes(&dev) {
        let mut overlay = SparseMemoryOverlay::new(width, 32, dtype, &dev).unwrap();
        assert_eq!(overlay.revision(), 0);

        let v_row3_r1 = vec![1.5f32; width];
        let v_row7_r2 = vec![-2.25f32; width];
        let v_row3_r3 = vec![4.75f32; width];

        let r1 = overlay
            .write_row(
                3,
                &Tensor::from_vec(v_row3_r1.clone(), (width,), &dev).unwrap(),
            )
            .unwrap();
        let r2 = overlay
            .write_row(
                7,
                &Tensor::from_vec(v_row7_r2.clone(), (width,), &dev).unwrap(),
            )
            .unwrap();
        let r3 = overlay
            .write_row(
                3,
                &Tensor::from_vec(v_row3_r3.clone(), (width,), &dev).unwrap(),
            )
            .unwrap();
        assert_eq!((r1, r2, r3), (1, 2, 3));
        assert_eq!(overlay.invalidated_rows_since(0), vec![3, 7]);
        assert_eq!(overlay.invalidated_rows_since(1), vec![3, 7]);
        assert_eq!(overlay.invalidated_rows_since(2), vec![3]);
        assert!(overlay.invalidated_rows_since(3).is_empty());

        let q_ids = Tensor::from_vec(vec![0u32, 3, 7, 12], (2, 2), &dev).unwrap();

        // Request pinned at rev 1 sees row 3 = 1.5, row 7 = base (NOT r2!), row 0/12 = base.
        let out_r1 =
            try_ple_fp8_gather_overlay(&q_ids, &base_t, Some((&overlay, r1)), width, scale, dtype)
                .unwrap()
                .expect("overlay rev 1 should dispatch");
        assert_eq!(out_r1.dims(), &[2, 2, width]);
        let v1 = round_trip_f32(&out_r1);
        assert!(v1[width..2 * width].iter().all(|&x| (x - 1.5).abs() < 1e-2));
        let base_row7_c0 = ref_decode_fp8_e4m3((7 * width) as u8) * scale;
        assert!((v1[2 * width] - base_row7_c0).abs() < 5e-2);

        // Request pinned at rev 3 sees row 3 = 4.75 (latest), row 7 = -2.25, row 0/12 = base.
        let out_r3 =
            try_ple_fp8_gather_overlay(&q_ids, &base_t, Some((&overlay, r3)), width, scale, dtype)
                .unwrap()
                .expect("overlay rev 3 should dispatch");
        let v3 = round_trip_f32(&out_r3);
        assert!(v3[width..2 * width]
            .iter()
            .all(|&x| (x - 4.75).abs() < 1e-2));
        assert!(v3[2 * width..3 * width]
            .iter()
            .all(|&x| (x - (-2.25)).abs() < 1e-2));
    }
}

#[test]
fn mode_memory_banks_compose_isolate_rollback_unmount() {
    use hanzo_ml::ple_ngram::{
        ModeBankRegistry, ModeMemoryBank, ModeNamespace, QWEN4_THREE_GRAM_ROW_START,
    };

    let dev = test_device();
    let width = 16usize;
    let base_rows = 16usize;
    let scale = 0.25f32;
    let bytes: Vec<u8> = (0..256).map(|i| i as u8).collect();
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let base_t = Tensor::from_vec(words, (base_rows * width / 4,), &dev).unwrap();

    // 1. 2-gram protection check on strict 3-gram bank
    let mut strict_3gram = ModeMemoryBank::new(
        "hanzo_3gram",
        ModeNamespace::Public,
        width,
        DType::F32,
        true,
    )
    .unwrap();
    assert!(
        strict_3gram.write(&[(12345, vec![1.0; width])]).is_err(),
        "2-gram row_id < 80_000_960 must be rejected"
    );
    let r_ok = strict_3gram
        .write_int4(&[(QWEN4_THREE_GRAM_ROW_START + 42, vec![2.5; width])], 8)
        .unwrap();
    assert_eq!(r_ok, 1);
    // INT4 group-8 row is strictly smaller than BF16 (width * 2 = 32 bytes -> 8 + 4 = 12 bytes)
    assert!(
        strict_3gram.memory_bytes() < width * 2,
        "INT4 compressed row ({}B) should be smaller than BF16 ({}B)",
        strict_3gram.memory_bytes(),
        width * 2
    );

    // 2. End-to-end MoDE registry: load, write, route, compose, private isolation, rollback, unmount
    let mut reg = ModeBankRegistry::new(width, DType::F32, &dev);
    let mut hanzo =
        ModeMemoryBank::new("hanzo", ModeNamespace::Public, width, DType::F32, false).unwrap();
    hanzo.write(&[(2, vec![3.0; width])]).unwrap();
    let mut coder =
        ModeMemoryBank::new("coder", ModeNamespace::Public, width, DType::F32, false).unwrap();
    coder
        .write(&[(5, vec![-1.5; width]), (2, vec![5.0; width])])
        .unwrap();
    let mut priv_bank = ModeMemoryBank::new(
        "private_hanzo_inc",
        ModeNamespace::Private("hanzo-inc".into()),
        width,
        DType::F32,
        false,
    )
    .unwrap();
    priv_bank.write(&[(9, vec![7.25; width])]).unwrap();

    reg.load(hanzo).unwrap();
    reg.load(coder).unwrap();
    reg.load(priv_bank).unwrap();

    // Unauthorized request cannot mount private_hanzo_inc
    assert!(reg.compose(&["private_hanzo_inc".into()], &[]).is_err());

    // Route zen7-coder without private auth -> mounts only public hanzo + coder
    let routed_pub = reg.route("zen7-coder", &[]);
    assert_eq!(routed_pub, vec!["hanzo".to_string(), "coder".to_string()]);
    let rep = reg.compose(&routed_pub, &[]).unwrap();
    assert_eq!(rep.cross_bank_collisions, 1); // row 2 averaged (3.0 + 5.0) / 2 = 4.0
    assert_eq!(rep.total_rows, 2);

    let q_ids = Tensor::from_vec(vec![0u32, 2, 5, 9], (4,), &dev).unwrap();
    let base_out = try_ple_fp8_gather_overlay(&q_ids, &base_t, None, width, scale, DType::F32)
        .unwrap()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let comp_out =
        try_ple_fp8_gather_overlay(&q_ids, &base_t, reg.snapshot(), width, scale, DType::F32)
            .unwrap()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    // Row 2 averaged to 4.0, Row 5 = -1.5, Row 9 untouched (private bank not mounted)
    assert!((comp_out[width] - 4.0).abs() < 1e-4);
    assert!((comp_out[2 * width] - (-1.5)).abs() < 1e-4);
    assert!((comp_out[3 * width] - base_out[3 * width]).abs() < 1e-6);

    // Authorized private mount reveals row 9 = 7.25
    let routed_priv = reg.route("zen7-coder", &["hanzo-inc"]);
    assert!(routed_priv.contains(&"private_hanzo_inc".to_string()));
    reg.compose(&routed_priv, &["hanzo-inc"]).unwrap();
    let priv_out =
        try_ple_fp8_gather_overlay(&q_ids, &base_t, reg.snapshot(), width, scale, DType::F32)
            .unwrap()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    assert!((priv_out[3 * width] - 7.25).abs() < 1e-4);

    // Independent rollback of `coder` to rev 0 restores row 2 to pure `hanzo` (3.0) and row 5 to base
    reg.rollback_bank("coder", 0).unwrap();
    reg.compose(&routed_pub, &[]).unwrap();
    let rb_out =
        try_ple_fp8_gather_overlay(&q_ids, &base_t, reg.snapshot(), width, scale, DType::F32)
            .unwrap()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    assert!((rb_out[width] - 3.0).abs() < 1e-4);
    assert!((rb_out[2 * width] - base_out[2 * width]).abs() < 1e-6);

    // Unmount restores exact bit-for-bit baseline parity (0.0 diff across all rows)
    reg.unmount();
    assert!(reg.snapshot().is_none());
    let unmounted_out =
        try_ple_fp8_gather_overlay(&q_ids, &base_t, reg.snapshot(), width, scale, DType::F32)
            .unwrap()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    assert_eq!(unmounted_out, base_out);
}
