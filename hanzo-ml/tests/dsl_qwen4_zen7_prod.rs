//! Cross-backend numerical parity & nonzero-offset verification for all 13 canonical
//! Qwen4 / Zen7 fused DSL operators in `hanzo_ml::zen6` (CUDA, Metal, ROCm, Vulkan).

use hanzo_ml::zen6;
use hanzo_ml::{DType, Device, Tensor};

fn test_device() -> Option<Device> {
    #[cfg(feature = "cuda")]
    if let Ok(d) = Device::new_cuda(0) {
        return Some(d);
    }
    #[cfg(feature = "metal")]
    if let Ok(d) = Device::new_metal(0) {
        return Some(d);
    }
    #[cfg(feature = "rocm")]
    if let Ok(d) = Device::new_rocm(0) {
        return Some(d);
    }
    #[cfg(feature = "vulkan")]
    if let Ok(d) = Device::new_vulkan(0) {
        return Some(d);
    }
    None
}

// `try_gdn_decode_mixer_128` declines where the block modules cannot load.
fn gdn_declines(dev: &Device) -> bool {
    #[cfg(feature = "vulkan")]
    if let Device::Vulkan(vk) = dev {
        return !vk.vk_dsl_loadable("gdn_decode_mixer_128_f32");
    }
    let _ = dev;
    false
}

fn supported_dtypes(dev: &Device) -> Vec<(DType, f32)> {
    if dev.is_vulkan() {
        vec![(DType::F32, 1e-4)]
    } else {
        vec![(DType::F32, 1e-4), (DType::F16, 5e-3), (DType::BF16, 2e-2)]
    }
}

fn det_vec(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            (i as f32 * 0.3713 + seed).sin() * 0.8 + (i as f32 * 0.113 + seed * 2.0).cos() * 0.4
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn qwen4_zen7_mul_sigmoid_parity() {
    let Some(dev) = test_device() else { return };
    for (dtype, tol) in supported_dtypes(&dev) {
        let a_v = det_vec(1024, 1.0);
        let b_v = det_vec(1024, 2.0);
        // Test with nonzero narrow() offset (slice 256..1024)
        let a_full = Tensor::from_vec(a_v.clone(), (4, 256), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let b_full = Tensor::from_vec(b_v.clone(), (4, 256), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let a = a_full.narrow(0, 1, 3).unwrap();
        let b = b_full.narrow(0, 1, 3).unwrap();
        assert_ne!(a.layout().start_offset(), 0);
        let out = zen6::try_mul_sigmoid(&a, &b)
            .unwrap()
            .expect("expected GPU DSL");
        assert_eq!(out.dtype(), dtype);
        assert_eq!(out.dims(), &[3, 256]);
        let got: Vec<f32> = out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let a_ref: Vec<f32> = a
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let b_ref: Vec<f32> = b
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let exp: Vec<f32> = a_ref
            .iter()
            .zip(&b_ref)
            .map(|(&x, &y)| (x as f64 * sigmoid_f64(y as f64)) as f32)
            .collect();
        let diff = max_abs_diff(&got, &exp);
        assert!(diff <= tol, "mul_sigmoid {dtype:?} diff={diff} > {tol}");
    }
}

#[test]
fn qwen4_zen7_hyper_connection_suite_parity() {
    let Some(dev) = test_device() else { return };
    let (t, s, h, rank) = (5usize, 4usize, 192usize, 16usize);
    let eps = 1e-6f32;
    for (dtype, tol) in supported_dtypes(&dev) {
        // 1. hyper_rms_norm (with nonzero offset on x)
        let x_pad = Tensor::from_vec(det_vec((t + 1) * s * h, 3.0), (t + 1, s, h), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let x = x_pad.narrow(0, 1, t).unwrap();
        let w = Tensor::from_vec(det_vec(s * h, 4.0), (s, h), &dev).unwrap();
        let xn = zen6::try_hyper_rms_norm(&x, &w, eps)
            .unwrap()
            .expect("expected GPU DSL");
        assert_eq!(xn.dims(), &[t, s, h]);
        let xn_got = xn
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let x_ref = x
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w_ref = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let mut xn_exp = vec![0.0f32; t * s * h];
        for tok in 0..t {
            for st in 0..s {
                let row = (tok * s + st) * h;
                let ms: f64 = x_ref[row..row + h]
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    / h as f64;
                let inv = 1.0 / (ms + eps as f64).sqrt();
                for j in 0..h {
                    xn_exp[row + j] =
                        (x_ref[row + j] as f64 * inv * w_ref[st * h + j] as f64) as f32;
                }
            }
        }
        let d_rms = max_abs_diff(&xn_got, &xn_exp);
        assert!(d_rms <= tol * 2.0, "hyper_rms_norm {dtype:?} diff={d_rms}");

        // 2. hyper_split_silu_inj (with nonzero offset on di)
        let di_pad = Tensor::from_vec(det_vec((t + 1) * (rank + s), 5.0), (t + 1, rank + s), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let di = di_pad.narrow(0, 1, t).unwrap();
        let (r_act, inj_gate) = zen6::try_hyper_split_silu_inj(&di, rank, s)
            .unwrap()
            .expect("expected GPU DSL");
        assert_eq!(r_act.dims(), &[t, rank]);
        assert_eq!(inj_gate.dims(), &[t, s]);
        let di_ref = di
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r_got = r_act
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let ig_got = inj_gate
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut r_exp = vec![0.0f32; t * rank];
        let mut ig_exp = vec![0.0f32; t * s];
        for tok in 0..t {
            for j in 0..rank {
                let v = di_ref[tok * (rank + s) + j] as f64 / s as f64;
                r_exp[tok * rank + j] = (v * sigmoid_f64(v)) as f32;
            }
            for st in 0..s {
                let v = di_ref[tok * (rank + s) + rank + st] as f64 / s as f64;
                ig_exp[tok * s + st] = (2.0 * sigmoid_f64(v)) as f32;
            }
        }
        assert!(
            max_abs_diff(&r_got, &r_exp) <= tol,
            "hyper_split_silu_inj r_act {dtype:?}"
        );
        assert!(
            max_abs_diff(&ig_got, &ig_exp) <= tol,
            "hyper_split_silu_inj inj_gate {dtype:?}"
        );

        // 3. hyper_silu_div
        let r_only = di.narrow(1, 0, rank).unwrap().contiguous().unwrap();
        let r_sd = zen6::try_hyper_silu_div(&r_only, s)
            .unwrap()
            .expect("expected GPU DSL");
        let r_sd_got = r_sd
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(
            max_abs_diff(&r_sd_got, &r_exp) <= tol,
            "hyper_silu_div {dtype:?}"
        );

        // 4. hyper_mean
        let g = Tensor::from_vec(det_vec(t * s * h, 6.0), (t, s, h), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let u = zen6::try_hyper_mean(&xn, &g)
            .unwrap()
            .expect("expected GPU DSL");
        assert_eq!(u.dims(), &[t, h]);
        let g_ref = g
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let u_got = u
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut u_exp = vec![0.0f32; t * h];
        for tok in 0..t {
            for j in 0..h {
                let mut acc = 0.0f64;
                for st in 0..s {
                    let idx = (tok * s + st) * h + j;
                    acc += sigmoid_f64(g_ref[idx] as f64) * xn_got[idx] as f64;
                }
                u_exp[tok * h + j] = (acc / s as f64) as f32;
            }
        }
        assert!(
            max_abs_diff(&u_got, &u_exp) <= tol * 2.0,
            "hyper_mean {dtype:?}"
        );

        // 5. hyper_combine & hyper_combine_gated
        let y = Tensor::from_vec(det_vec(t * h, 7.0), (t, h), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let inj_raw = di.narrow(1, rank, s).unwrap().contiguous().unwrap();
        let comb_raw = zen6::try_hyper_combine(&x, &y, &inj_raw)
            .unwrap()
            .expect("expected GPU DSL");
        let comb_gated = zen6::try_hyper_combine_gated(&x, &y, &inj_gate)
            .unwrap()
            .expect("expected GPU DSL");
        let c1 = comb_raw
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let c2 = comb_gated
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let y_ref = y
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut c_exp = vec![0.0f32; t * s * h];
        for tok in 0..t {
            for st in 0..s {
                let gv = ig_exp[tok * s + st] as f64;
                for j in 0..h {
                    let idx = (tok * s + st) * h + j;
                    c_exp[idx] = (x_ref[idx] as f64 + gv * y_ref[tok * h + j] as f64) as f32;
                }
            }
        }
        assert!(
            max_abs_diff(&c1, &c_exp) <= tol * 2.0,
            "hyper_combine {dtype:?}"
        );
        assert!(
            max_abs_diff(&c2, &c_exp) <= tol * 2.0,
            "hyper_combine_gated {dtype:?}"
        );
    }
}

#[test]
fn qwen4_zen7_qk_norm_partial_rope_parity() {
    let Some(dev) = test_device() else { return };
    let (b, nh, seq, hd, half_rot) = (2usize, 4usize, 7usize, 128usize, 32usize);
    let eps = 1e-6f32;
    for (dtype, tol) in supported_dtypes(&dev) {
        let x = Tensor::from_vec(det_vec(b * nh * seq * hd, 8.0), (b, nh, seq, hd), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let w = Tensor::from_vec(det_vec(hd, 9.0), hd, &dev).unwrap();
        let angles = det_vec(b * seq * half_rot, 10.0);
        let cos_v: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
        let sin_v: Vec<f32> = angles.iter().map(|a| a.sin()).collect();
        let cos = Tensor::from_vec(cos_v.clone(), (b, seq, half_rot), &dev).unwrap();
        let sin = Tensor::from_vec(sin_v.clone(), (b, seq, half_rot), &dev).unwrap();

        let out = zen6::try_qk_norm_partial_rope(&x, &w, &cos, &sin, eps)
            .unwrap()
            .expect("expected GPU DSL");
        let got = out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let x_ref = x
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w_ref = w.to_vec1::<f32>().unwrap();
        let mut exp = vec![0.0f32; b * nh * seq * hd];
        for row in 0..(b * nh * seq) {
            let t = row % seq;
            let bi = (row / seq) / nh;
            let cs_base = (bi * seq + t) * half_rot;
            let base = row * hd;
            let ms: f64 = x_ref[base..base + hd]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / hd as f64;
            let inv = 1.0 / (ms + eps as f64).sqrt();
            let normed: Vec<f64> = (0..hd)
                .map(|j| x_ref[base + j] as f64 * inv * w_ref[j] as f64)
                .collect();
            for j in 0..half_rot {
                let c = cos_v[cs_base + j] as f64;
                let s = sin_v[cs_base + j] as f64;
                let x0 = normed[j];
                let x1 = normed[j + half_rot];
                exp[base + j] = (x0 * c - x1 * s) as f32;
                exp[base + j + half_rot] = (x1 * c + x0 * s) as f32;
            }
            for j in (2 * half_rot)..hd {
                exp[base + j] = normed[j] as f32;
            }
        }
        let diff = max_abs_diff(&got, &exp);
        assert!(
            diff <= tol * 3.0,
            "qk_norm_partial_rope {dtype:?} diff={diff}"
        );
    }
}

#[test]
fn qwen4_zen7_gdn_decode_mixer_128_parity() {
    let Some(dev) = test_device() else { return };
    if gdn_declines(&dev) {
        return;
    }
    let (nk, nv, d) = (4usize, 8usize, 128usize);
    let eps = 1e-6f32;
    let qkv_v = det_vec((2 * nk + nv) * d, 11.0);
    let a_v = det_vec(nv, 12.0);
    let b_v = det_vec(nv, 13.0);
    let z_v = det_vec(nv * d, 14.0);
    let nea_v: Vec<f32> = (0..nv).map(|i| -0.2 - 0.05 * i as f32).collect();
    let dt_v = det_vec(nv, 15.0);
    let nw_v = det_vec(d, 16.0);
    let st_init = det_vec(nv * d * d, 17.0);

    for (out_dtype, tol) in supported_dtypes(&dev) {
        for use_sigmoid in [false, true] {
            let mixed_qkv =
                Tensor::from_vec(qkv_v.clone(), (1, 1, (2 * nk + nv) * d), &dev).unwrap();
            let a = Tensor::from_vec(a_v.clone(), (1, 1, nv), &dev).unwrap();
            let b = Tensor::from_vec(b_v.clone(), (1, 1, nv), &dev).unwrap();
            let z = Tensor::from_vec(z_v.clone(), (1, 1, nv * d), &dev).unwrap();
            let neg_exp_a = Tensor::from_vec(nea_v.clone(), nv, &dev).unwrap();
            let dt_bias = Tensor::from_vec(dt_v.clone(), nv, &dev).unwrap();
            let norm_w = Tensor::from_vec(nw_v.clone(), d, &dev).unwrap();
            let mut state = Tensor::from_vec(st_init.clone(), (1, nv, d, d), &dev).unwrap();

            let out = zen6::try_gdn_decode_mixer_128(
                &mixed_qkv,
                &a,
                &b,
                &z,
                &neg_exp_a,
                &dt_bias,
                &norm_w,
                &mut state,
                nk,
                nv,
                eps,
                use_sigmoid,
                out_dtype,
            )
            .unwrap()
            .expect("expected GPU DSL");
            assert_eq!(out.dtype(), out_dtype);
            assert_eq!(out.dims(), &[1, 1, nv * d]);

            let got = out
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let st_got = state.flatten_all().unwrap().to_vec1::<f32>().unwrap();

            // Independent CPU f64 reference
            let mut st_exp = st_init.clone();
            let mut out_exp = vec![0.0f32; nv * d];
            let scale = 1.0 / (d as f64).sqrt();
            for vh in 0..nv {
                let kh = vh % nk;
                let q_off = kh * d;
                let k_off = nk * d + kh * d;
                let v_off = 2 * nk * d + vh * d;
                let q_ss: f64 = qkv_v[q_off..q_off + d]
                    .iter()
                    .map(|&x| (x as f64).powi(2))
                    .sum();
                let k_ss: f64 = qkv_v[k_off..k_off + d]
                    .iter()
                    .map(|&x| (x as f64).powi(2))
                    .sum();
                let q_inv = scale / (q_ss + 1e-6).sqrt();
                let k_inv = 1.0 / (k_ss + 1e-6).sqrt();
                let q_n: Vec<f64> = (0..d).map(|i| qkv_v[q_off + i] as f64 * q_inv).collect();
                let k_n: Vec<f64> = (0..d).map(|i| qkv_v[k_off + i] as f64 * k_inv).collect();
                let ab = a_v[vh] as f64 + dt_v[vh] as f64;
                let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
                let decay = (nea_v[vh] as f64 * sp).exp();
                let beta = sigmoid_f64(b_v[vh] as f64);

                let mut y_h = vec![0.0f64; d];
                for j in 0..d {
                    let mut sk = 0.0f64;
                    for i in 0..d {
                        let s_idx = (vh * d + i) * d + j;
                        let s_dec = st_exp[s_idx] as f64 * decay;
                        st_exp[s_idx] = s_dec as f32;
                        sk += s_dec * k_n[i];
                    }
                    let delta = (qkv_v[v_off + j] as f64 - sk) * beta;
                    let mut dot = 0.0f64;
                    for i in 0..d {
                        let s_idx = (vh * d + i) * d + j;
                        let s_new = st_exp[s_idx] as f64 + k_n[i] * delta;
                        st_exp[s_idx] = s_new as f32;
                        dot += s_new * q_n[i];
                    }
                    y_h[j] = dot;
                }
                let ms: f64 = y_h.iter().map(|&v| v * v).sum::<f64>() / d as f64;
                let inv = 1.0 / (ms + eps as f64).sqrt();
                for j in 0..d {
                    let zv = z_v[vh * d + j] as f64;
                    let gate = if use_sigmoid {
                        sigmoid_f64(zv)
                    } else {
                        zv * sigmoid_f64(zv)
                    };
                    out_exp[vh * d + j] = (y_h[j] * inv * nw_v[j] as f64 * gate) as f32;
                }
            }
            let st_diff = max_abs_diff(&st_got, &st_exp);
            let out_diff = max_abs_diff(&got, &out_exp);
            assert!(st_diff <= 1e-4, "gdn_decode_mixer_128 state diff={st_diff}");
            assert!(
                out_diff <= tol * 4.0,
                "gdn_decode_mixer_128 {out_dtype:?} use_sigmoid={use_sigmoid} out_diff={out_diff}"
            );
        }
    }
}

#[test]
fn qwen4_zen7_gdn_decode_mixer_128_batched_parity() {
    let Some(dev) = test_device() else { return };
    if gdn_declines(&dev) {
        return;
    }
    let (batch, nk, nv, d) = (4usize, 4usize, 8usize, 128usize);
    let eps = 1e-6f32;
    let qkv_stride = (2 * nk + nv) * d;
    let qkv_v = det_vec(batch * qkv_stride, 41.0);
    let a_v = det_vec(batch * nv, 42.0);
    let b_v = det_vec(batch * nv, 43.0);
    let z_v = det_vec(batch * nv * d, 44.0);
    let nea_v: Vec<f32> = (0..nv).map(|i| -0.2 - 0.05 * i as f32).collect();
    let dt_v = det_vec(nv, 45.0);
    let nw_v = det_vec(d, 46.0);
    let st_init = det_vec(batch * nv * d * d, 47.0);

    for (out_dtype, tol) in supported_dtypes(&dev) {
        let mixed_qkv = Tensor::from_vec(qkv_v.clone(), (batch, 1, qkv_stride), &dev).unwrap();
        let a = Tensor::from_vec(a_v.clone(), (batch, 1, nv), &dev).unwrap();
        let b = Tensor::from_vec(b_v.clone(), (batch, 1, nv), &dev).unwrap();
        let z = Tensor::from_vec(z_v.clone(), (batch, 1, nv * d), &dev).unwrap();
        let neg_exp_a = Tensor::from_vec(nea_v.clone(), nv, &dev).unwrap();
        let dt_bias = Tensor::from_vec(dt_v.clone(), nv, &dev).unwrap();
        let norm_w = Tensor::from_vec(nw_v.clone(), d, &dev).unwrap();
        let mut state_batched = Tensor::from_vec(st_init.clone(), (batch, nv, d, d), &dev).unwrap();

        let out_batched = zen6::try_gdn_decode_mixer_128(
            &mixed_qkv,
            &a,
            &b,
            &z,
            &neg_exp_a,
            &dt_bias,
            &norm_w,
            &mut state_batched,
            nk,
            nv,
            eps,
            true,
            out_dtype,
        )
        .unwrap()
        .expect("expected batched GPU DSL");
        assert_eq!(out_batched.dtype(), out_dtype);
        assert_eq!(out_batched.dims(), &[batch, 1, nv * d]);

        let got_all = out_batched
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let st_all = state_batched
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // Compare every batch slice against an independent B=1 invocation.
        for bi in 0..batch {
            let qkv_b = Tensor::from_vec(
                qkv_v[bi * qkv_stride..(bi + 1) * qkv_stride].to_vec(),
                (1, 1, qkv_stride),
                &dev,
            )
            .unwrap();
            let a_b =
                Tensor::from_vec(a_v[bi * nv..(bi + 1) * nv].to_vec(), (1, 1, nv), &dev).unwrap();
            let b_b =
                Tensor::from_vec(b_v[bi * nv..(bi + 1) * nv].to_vec(), (1, 1, nv), &dev).unwrap();
            let z_b = Tensor::from_vec(
                z_v[bi * nv * d..(bi + 1) * nv * d].to_vec(),
                (1, 1, nv * d),
                &dev,
            )
            .unwrap();
            let mut st_b = Tensor::from_vec(
                st_init[bi * nv * d * d..(bi + 1) * nv * d * d].to_vec(),
                (1, nv, d, d),
                &dev,
            )
            .unwrap();
            let out_b = zen6::try_gdn_decode_mixer_128(
                &qkv_b, &a_b, &b_b, &z_b, &neg_exp_a, &dt_bias, &norm_w, &mut st_b, nk, nv, eps,
                true, out_dtype,
            )
            .unwrap()
            .expect("expected B=1 GPU DSL");

            let exp_out = out_b
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let exp_st = st_b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let od = max_abs_diff(&got_all[bi * nv * d..(bi + 1) * nv * d], &exp_out);
            let sd = max_abs_diff(&st_all[bi * nv * d * d..(bi + 1) * nv * d * d], &exp_st);
            assert!(
                od <= tol,
                "batched GDN {out_dtype:?} batch={bi} out_diff={od}"
            );
            assert!(
                sd <= 1e-6,
                "batched GDN {out_dtype:?} batch={bi} st_diff={sd}"
            );
        }
    }
}

#[test]
fn qwen4_zen7_moe_route_bin_swiglu_combine_parity() {
    let Some(dev) = test_device() else { return };

    // 1. moe_route (128 experts, topk=8, nonzero offset)
    let (t, n_exp, topk) = (17usize, 128usize, 8usize);
    let logits_v = det_vec((t + 1) * n_exp, 18.0);
    let logits_pad = Tensor::from_vec(logits_v.clone(), (t + 1, n_exp), &dev).unwrap();
    let logits = logits_pad.narrow(0, 1, t).unwrap();
    for norm_topk in [true, false] {
        let (ids, scores) = zen6::try_moe_route(&logits, topk, norm_topk)
            .unwrap()
            .expect("expected GPU DSL");
        assert_eq!(ids.dims(), &[t, topk]);
        assert_eq!(scores.dims(), &[t, topk]);
        let ids_v = ids.flatten_all().unwrap().to_vec1::<u32>().unwrap();
        let sc_v = scores.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for tok in 0..t {
            let row = &logits_v[(tok + 1) * n_exp..(tok + 2) * n_exp];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let exps: Vec<f64> = row.iter().map(|&v| ((v as f64) - m).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let mut probs: Vec<(usize, f64)> = exps
                .iter()
                .enumerate()
                .map(|(i, &e)| (i, e / sum))
                .collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &probs[..topk];
            let renorm: f64 = if norm_topk {
                top.iter().map(|p| p.1).sum()
            } else {
                1.0
            };
            for k in 0..topk {
                assert_eq!(
                    ids_v[tok * topk + k] as usize,
                    top[k].0,
                    "route idx tok={tok} k={k}"
                );
                let exp_sc = (top[k].1 / renorm) as f32;
                assert!(
                    (sc_v[tok * topk + k] - exp_sc).abs() <= 1e-5,
                    "route score tok={tok} k={k}"
                );
            }
        }
    }

    // 2. moe_bin_ids (256 experts, 32 tokens * topk=8 = 256 slots)
    let (bt, btopk, bexp) = (32usize, 8usize, 256usize);
    let ids_host: Vec<u32> = (0..(bt * btopk))
        .map(|i| ((i * 37 + 13) % bexp) as u32)
        .collect();
    let ids_t = Tensor::from_vec(ids_host.clone(), (bt, btopk), &dev).unwrap();
    let (counts, offsets, cursor, rowids) = zen6::try_moe_bin_ids(&ids_t, bexp)
        .unwrap()
        .expect("expected GPU DSL");
    let counts_v = counts.to_vec1::<u32>().unwrap();
    let offsets_v = offsets.to_vec1::<u32>().unwrap();
    let cursor_v = cursor.to_vec1::<u32>().unwrap();
    let rowids_v = rowids.flatten_all().unwrap().to_vec1::<u32>().unwrap();
    let mut exp_counts = vec![0u32; bexp];
    for &id in &ids_host {
        exp_counts[id as usize] += 1;
    }
    assert_eq!(counts_v, exp_counts);
    let mut acc = 0u32;
    for e in 0..bexp {
        assert_eq!(offsets_v[e], acc);
        acc += exp_counts[e];
        assert_eq!(
            cursor_v[e], acc,
            "cursor[{e}] must equal end offset after scatter"
        );
    }
    assert_eq!(offsets_v[bexp], (bt * btopk) as u32);
    // Verify every (slot, token) pair appears exactly once and belongs to its bucket's expert
    let mut seen = vec![false; bt * btopk];
    for e in 0..bexp {
        let start = offsets_v[e] as usize;
        let end = offsets_v[e + 1] as usize;
        for pos in start..end {
            let slot = rowids_v[2 * pos] as usize;
            let tok = rowids_v[2 * pos + 1] as usize;
            let flat = tok * btopk + slot;
            assert_eq!(ids_host[flat] as usize, e, "bucket mismatch at pos={pos}");
            assert!(!seen[flat], "duplicate (slot, tok) at pos={pos}");
            seen[flat] = true;
        }
    }
    assert!(seen.iter().all(|&v| v), "every slot must be scattered");

    // 3. moe_swiglu_merged & moe_weighted_combine across all dtypes
    let (rows, inter, hidden) = (24usize, 128usize, 192usize);
    for (dtype, tol) in supported_dtypes(&dev) {
        let gu_pad = Tensor::from_vec(
            det_vec((rows + 1) * 2 * inter, 19.0),
            (rows + 1, 2 * inter),
            &dev,
        )
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
        let gu = gu_pad.narrow(0, 1, rows).unwrap();
        let sw = zen6::try_moe_swiglu_merged(&gu)
            .unwrap()
            .expect("expected GPU DSL");
        assert_eq!(sw.dims(), &[rows, inter]);
        let gu_ref = gu
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let sw_got = sw
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut sw_exp = vec![0.0f32; rows * inter];
        for r in 0..rows {
            for i in 0..inter {
                let gv = gu_ref[r * 2 * inter + i] as f64;
                let uv = gu_ref[r * 2 * inter + inter + i] as f64;
                sw_exp[r * inter + i] = (gv * sigmoid_f64(gv) * uv) as f32;
            }
        }
        assert!(
            max_abs_diff(&sw_got, &sw_exp) <= tol * 2.0,
            "moe_swiglu_merged {dtype:?}"
        );

        let (ct, ck) = (6usize, 8usize);
        let exps = Tensor::from_vec(det_vec(ct * ck * hidden, 20.0), (ct, ck, hidden), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let scs = Tensor::from_vec(det_vec(ct * ck, 21.0), (ct, ck), &dev).unwrap();
        let sh = Tensor::from_vec(det_vec(ct * hidden, 22.0), (ct, hidden), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let exps_ref = exps
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let scs_ref = scs.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let sh_ref = sh
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for with_shared in [false, true] {
            let out = zen6::try_moe_weighted_combine(&exps, &scs, with_shared.then_some(&sh))
                .unwrap()
                .expect("expected GPU DSL");
            assert_eq!(out.dtype(), dtype);
            assert_eq!(out.dims(), &[ct, hidden]);
            let got = out
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut exp = vec![0.0f32; ct * hidden];
            for tok in 0..ct {
                for h in 0..hidden {
                    let mut acc = if with_shared {
                        sh_ref[tok * hidden + h] as f64
                    } else {
                        0.0
                    };
                    for k in 0..ck {
                        acc += scs_ref[tok * ck + k] as f64
                            * exps_ref[(tok * ck + k) * hidden + h] as f64;
                    }
                    exp[tok * hidden + h] = acc as f32;
                }
            }
            assert!(
                max_abs_diff(&got, &exp) <= tol * 3.0,
                "moe_weighted_combine {dtype:?} shared={with_shared}"
            );
        }
    }
}
