//! Strict, one-device F32 smoke gate for the production DSL operators.
//!
//! Build with `cargo test --offline -p hanzo-ml --features rocm --test dsl_device_parity --no-run`.
//! On the allocated worker, set HANZO_DSL_DEVICE=rocm:0 and run that test binary with
//! `--ignored --exact strict_gpu_parity --nocapture --test-threads=1`. Require exit 0
//! AND DSL_PARITY_PASS for that backend. Repeat for vulkan, cuda or metal. The ordinal
//! is backend-local. Match the physical GPU across workers using the scheduler's device
//! inventory. A numerical pass gives no throughput or end-to-end inference guarantee.

const SEED: u64 = 0x51a7_a0e0;

fn parse_device(s: &str) -> Option<(&str, usize)> {
    let (backend, ordinal) = s.split_once(':')?;
    if !matches!(backend, "cuda" | "rocm" | "metal" | "vulkan")
        || !ordinal.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((backend, ordinal.parse::<i32>().ok()?.try_into().ok()?))
}

// Dyadic inputs make the fixture independent of RNG libraries and host libm.
fn inputs(len: usize, stream: u64) -> Vec<f32> {
    let mut s = SEED ^ stream;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 56) as f32 / 128.0 - 1.0
        })
        .collect()
}

fn max_error(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len());
    assert!(!want.is_empty());
    want.iter()
        .zip(got)
        .enumerate()
        .map(|(i, (&w, &g))| {
            assert!(
                w.is_finite() && g.is_finite(),
                "nonfinite at {i}: {w} vs {g}"
            );
            (w - g).abs() / w.abs().max(1.)
        })
        .fold(0., f32::max)
}

// GGUF Q4_K, one 256-element block per row, d=1/32, dmin=1/4,
// all eight scale and min codes = 1. Compute references from unpacked codes.
fn q4k(codes: &[u8]) -> Vec<u32> {
    assert_eq!(codes.len() % 256, 0);
    let mut words = Vec::new();
    for row in codes.chunks_exact(256) {
        words.extend([0x3400_2800, 0x0101_0101, 0x0101_0101, 0x1111_1111]);
        for chunk in row.chunks_exact(64) {
            for start in (0..32).step_by(4) {
                words.push(u32::from_le_bytes(std::array::from_fn(|j| {
                    chunk[start + j] | (chunk[start + j + 32] << 4)
                })));
            }
        }
    }
    words
}

fn qsa_fixture() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q = inputs(5 * 16 * 128, 1);
    let kc = inputs(96 * 128, 2);
    let mut want = Vec::new();
    for row in q.chunks_exact(16 * 128) {
        for key in kc.chunks_exact(128) {
            let sum: f64 = row
                .chunks_exact(128)
                .map(|head| {
                    head.iter()
                        .zip(key)
                        .map(|(&x, &y)| x as f64 * y as f64)
                        .sum::<f64>()
                        .max(0.)
                })
                .sum();
            want.push((sum / 128f64.sqrt()) as f32);
        }
    }

    (q, kc, want)
}

fn moe_fixture() -> (Vec<u32>, Vec<f32>, Vec<u32>, Vec<f32>) {
    // Repeated routes, empty experts, uneven CSR bins and a ragged final column tile.
    let ids: Vec<u32> = (0..11)
        .flat_map(|t| {
            let first = if t < 6 { 1 } else { t % 3 };
            [first, if first == 1 { 5 } else { 4 }]
        })
        .collect();
    let x = inputs(11 * 256, 3);
    let codes: Vec<u8> = inputs(8 * 13 * 256, 4)
        .iter()
        .map(|v| ((v + 1.) * 8.) as u8)
        .collect();
    let mut want = Vec::new();
    for (slot, &expert) in ids.iter().enumerate() {
        let row = &x[slot / 2 * 256..][..256];
        for col in 0..13 {
            let code = &codes[(expert as usize * 13 + col) * 256..][..256];
            let dot: f64 = row
                .iter()
                .zip(code)
                .map(|(&a, &c)| a as f64 * (c as f64 - 8.) / 32.)
                .sum();
            want.push(dot as f32);
        }
    }

    (ids, x, q4k(&codes), want)
}

fn sigmoid_fixture() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let a = inputs(4 * 256, 5);
    let b = inputs(4 * 256, 6);
    let want: Vec<f32> = a[256..]
        .iter()
        .zip(&b[256..])
        .map(|(&x, &y)| (x as f64 / (1. + (-y as f64).exp())) as f32)
        .collect();

    (a, b, want)
}

#[test]
fn reference_vectors() {
    let (_, _, qsa) = qsa_fixture();
    let (_, _, words, moe) = moe_fixture();
    let (_, _, gate) = sigmoid_fixture();
    assert_eq!(words.len(), 8 * 13 * 36);
    assert_eq!((qsa.len(), moe.len(), gate.len()), (480, 286, 768));
    // Pin the seed, fixture order and first and last entries of each reference.
    assert_eq!([qsa[0], qsa[479]], [1.3626987, 2.2240858]);
    assert_eq!([moe[0], moe[285]], [2.979248, 0.58740234]);
    assert!(max_error(&[-0.42845216, 0.48347226], &[gate[0], gate[767]]) <= f32::EPSILON);
}

#[test]
fn explicit_device_required() {
    for invalid in [
        "",
        "cpu:0",
        "auto",
        "cuda",
        "metal:",
        "rocm:-1",
        "vulkan:0:1",
        "cuda:4294967296",
    ] {
        assert_eq!(parse_device(invalid), None);
    }
    for name in ["cuda", "rocm", "metal", "vulkan"] {
        assert_eq!(parse_device(&format!("{name}:2")), Some((name, 2)));
    }
}

#[test]
fn cpu_fixture_and_error() {
    let x = inputs(256, 4);

    assert_eq!(max_error(&x, &x), 0.);
    assert_eq!(max_error(&[0., -4.], &[0.25, -6.]), 0.5);
    let words = q4k(&(0..256).map(|i| (i / 32) as u8).collect::<Vec<_>>());
    assert_eq!(words.len(), 36);
    assert_eq!(words[4], 0x1010_1010);
    assert_eq!(words[35], 0x7676_7676);
}

#[test]
#[should_panic(expected = "nonfinite")]
fn nan_is_not_parity() {
    max_error(&[0.], &[f32::NAN]);
}

#[test]
#[ignore = "requires a managed GPU slot and explicit HANZO_DSL_DEVICE=backend:ordinal"]
fn strict_gpu_parity() {
    let request = std::env::var("HANZO_DSL_DEVICE").expect("missing HANZO_DSL_DEVICE");
    let (backend, ordinal) =
        parse_device(&request).expect("expected cuda|metal|rocm|vulkan:ordinal");
    #[cfg(any(
        feature = "cuda",
        feature = "metal",
        feature = "rocm",
        feature = "vulkan"
    ))]
    gpu::run(backend, ordinal).unwrap();
    #[cfg(not(any(
        feature = "cuda",
        feature = "metal",
        feature = "rocm",
        feature = "vulkan"
    )))]
    panic!("{backend}:{ordinal} requested on CPU-only build");
}

#[cfg(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
mod gpu {
    use super::*;
    use hanzo_ml::dflash2_qsa::try_qsa_index_score;
    use hanzo_ml::moe_grouped::{build_moe_csr_bins, try_moe_grouped_q4k_with_bins};
    use hanzo_ml::zen6::try_mul_sigmoid;
    use hanzo_ml::{DType, Device, DeviceLocation, Result, Tensor};

    fn device(backend: &str, ordinal: usize) -> Result<Device> {
        let (d, expected) = match backend {
            #[cfg(feature = "cuda")]
            "cuda" => (
                Device::new_cuda(ordinal)?,
                DeviceLocation::Cuda { gpu_id: ordinal },
            ),
            #[cfg(feature = "vulkan")]
            "vulkan" => (
                Device::new_vulkan(ordinal)?,
                DeviceLocation::Vulkan { gpu_id: ordinal },
            ),
            #[cfg(feature = "rocm")]
            "rocm" => (
                Device::new_rocm(ordinal)?,
                DeviceLocation::Rocm { gpu_id: ordinal },
            ),
            #[cfg(feature = "metal")]
            "metal" => {
                // Metal's location uses a registry ID rather than the requested ordinal.
                let devices = hanzo_metal_kernels::metal::Device::all();
                let gpu_id = devices
                    .get(ordinal)
                    .expect("missing Metal device")
                    .registry_id() as usize;
                (
                    Device::new_metal(ordinal)?,
                    DeviceLocation::Metal { gpu_id },
                )
            }
            _ => panic!("requested backend {backend} was not compiled"),
        };
        assert_eq!(d.location(), expected, "wrong GPU");
        Ok(d)
    }

    fn check(
        d: &Device,
        op: &str,
        out: Tensor,
        shape: &[usize],
        want: &[f32],
        tol: f32,
    ) -> Result<()> {
        assert!(
            out.device().same_device(d),
            "{op}: output moved off requested device"
        );
        assert_eq!(out.dtype(), DType::F32);
        assert_eq!(out.dims(), shape);
        let got = out.flatten_all()?.to_vec1::<f32>()?;
        let error = max_error(want, &got);
        println!("DSL_PARITY_OP op={op} location={:?} dtype=f32 shape={shape:?} max_scaled_error={error:e} tolerance={tol:e}", d.location());
        assert!(error <= tol, "{op}: {error:e} exceeds {tol:e}");
        Ok(())
    }

    pub(super) fn run(backend: &str, ordinal: usize) -> Result<()> {
        let d = device(backend, ordinal)?;
        println!(
            "DSL_PARITY_START device={backend}:{ordinal} location={:?} seed={SEED}",
            d.location()
        );

        let (q, kc, want) = qsa_fixture();
        let out = try_qsa_index_score(
            &Tensor::from_vec(q, (5, 16, 128), &d)?,
            &Tensor::from_vec(kc, (96, 128), &d)?,
        )?
        .expect("QSA dispatch declined");
        check(&d, "qsa_index_score", out, &[5, 96], &want, 1e-5)?;

        let (ids, x, words, want) = moe_fixture();
        let bins = build_moe_csr_bins(&Tensor::from_vec(ids, (11, 2), &d)?, 8)?
            .expect("CSR dispatch declined");
        assert!(
            bins.offsets.device().same_device(&d) && bins.rowids.device().same_device(&d),
            "CSR bins moved off requested device"
        );
        let weights = Tensor::from_vec(words, 8 * 13 * 36, &d)?;
        let out = try_moe_grouped_q4k_with_bins(
            &weights,
            &Tensor::from_vec(x, (11, 256), &d)?,
            &bins,
            13,
            256,
        )?
        .expect("grouped MoE dispatch declined");
        check(&d, "moe_grouped_q4k", out, &[11, 2, 13], &want, 1e-5)?;

        let (a, b, want) = sigmoid_fixture();
        let offset = |v| Tensor::from_vec(v, (4, 256), &d)?.narrow(0, 1, 3);
        let out = try_mul_sigmoid(&offset(a)?, &offset(b)?)?.expect("Qwen4/Zen7 dispatch declined");
        check(&d, "qwen4_zen7_mul_sigmoid", out, &[3, 256], &want, 1e-4)?;
        println!(
            "DSL_PARITY_PASS device={backend}:{ordinal} location={:?} seed={SEED} ops=3",
            d.location()
        );
        Ok(())
    }
}
