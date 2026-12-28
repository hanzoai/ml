//! Vector `exp` and erf-based GELU for f32 slices.
//!
//! x86-64 picks AVX-512 or AVX2+FMA at run time; every other target, and CPUs without
//! either, use the scalar functions. The tests bound the vector results against f64
//! references.
//!
//! Named hand fallback (DSL-first rule): `kernel-gen` emits no CPU source and hanzo-ml does
//! not run the DSL at run time. Measured reason: in a BGE-M3 profile (f32, 8 cores), scalar
//! `erf` took about 8% of samples and scalar `exp` about 5% on batches and long inputs.

// Published polynomial coefficients are kept verbatim.
#![allow(clippy::excessive_precision)]

/// `xs[i] = exp(xs[i])`.
pub fn exp_in_place(xs: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        // One pointer for both the loads and the stores: a second borrow of `xs` would
        // end the validity of the first.
        let (len, ptr) = (xs.len(), xs.as_mut_ptr());
        if x86::run(x86::Op::Exp, ptr, ptr, len) {
            return;
        }
    }
    xs.iter_mut().for_each(|x| *x = x.exp())
}

/// `ys[i] = 0.5 * xs[i] * (1 + erf(xs[i] / sqrt(2)))`. Panics if the lengths differ.
///
/// Evaluated as `0.5 * x * erfc(-x / sqrt(2))`, which keeps its digits in the negative
/// tail. Where the exact result is below about 1e-44 in magnitude the vector forms
/// return -0.0.
pub fn gelu_erf(xs: &[f32], ys: &mut [f32]) {
    assert_eq!(xs.len(), ys.len());
    #[cfg(target_arch = "x86_64")]
    if x86::run(x86::Op::GeluErf, xs.as_ptr(), ys.as_mut_ptr(), xs.len()) {
        return;
    }
    xs.iter()
        .zip(ys)
        .for_each(|(&x, y)| *y = gelu_erf_scalar(x))
}

#[inline(always)]
pub(crate) fn gelu_erf_scalar(v: f32) -> f32 {
    0.5 * v * super::erf::erfc_f32(-v * std::f32::consts::FRAC_1_SQRT_2)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(super) enum Op {
        Exp,
        GeluErf,
    }

    /// Applies `op` to `len` values. Returns false when the CPU has no supported vector set.
    /// `src` and `dst` may be the same pointer.
    pub(super) fn run(op: Op, src: *const f32, dst: *mut f32, len: usize) -> bool {
        let features = crate::cpu::features::get();
        // SAFETY: the callers pass pointers valid for `len` values, and the feature checks
        // match the target features of the functions called.
        unsafe {
            if features.avx512f {
                avx512::map(op, src, dst, len)
            } else if features.avx2 && features.fma {
                avx2::map(op, src, dst, len)
            } else {
                return false;
            }
        }
        true
    }

    // exp: Cephes `expf` reduction and polynomial.
    const EXP_HI: f32 = 89.;
    const EXP_LO: f32 = -104.;
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_375;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const EXP_P: [f32; 6] = [
        1.987_569_15e-4,
        1.398_199_950_7e-3,
        8.333_451_907_3e-3,
        4.166_579_589_4e-2,
        1.666_666_545_9e-1,
        5.000_000_120_1e-1,
    ];
    // erfc(z) = t * exp(-z*z + P(t)), t = 1 / (1 + z/2), for z >= 0: Numerical Recipes
    // `erfcc`, fractional error below 1.2e-7. Highest power first.
    const ERFC_P: [f32; 10] = [
        0.170_872_77,
        -0.822_152_23,
        1.488_515_87,
        -1.135_203_98,
        0.278_868_07,
        -0.186_288_06,
        0.096_784_18,
        0.374_091_96,
        1.000_023_68,
        -1.265_512_23,
    ];

    macro_rules! vector_math {
        (
            $module:ident, $feature:literal, $vec:ty, $int:ty, $lanes:literal,
            set1 = $set1:ident, set1i = $set1i:ident, load = $load:ident, store = $store:ident,
            add = $add:ident, sub = $sub:ident, mul = $mul:ident, div = $div:ident,
            min = $min:ident, max = $max:ident, fmadd = $fmadd:ident, fnmadd = $fnmadd:ident,
            round = $round:path, to_int = $to_int:ident, addi = $addi:ident,
            subi = $subi:ident, srai = $srai:ident, slli = $slli:ident, casti = $casti:ident,
            abs = $abs:path, pick_nan = $pick_nan:path, pick_neg = $pick_neg:path
        ) => {
            pub(super) mod $module {
                use super::*;

                #[inline]
                #[target_feature(enable = $feature)]
                unsafe fn pow2(n: $int) -> $vec {
                    $casti($slli::<23>($addi(n, $set1i(127))))
                }

                #[inline]
                #[target_feature(enable = $feature)]
                unsafe fn exp(x: $vec) -> $vec {
                    let clamped = $max($min(x, $set1(EXP_HI)), $set1(EXP_LO));
                    let n = $round($mul(clamped, $set1(LOG2E)));
                    let r = $fnmadd(n, $set1(LN2_HI), clamped);
                    let r = $fnmadd(n, $set1(LN2_LO), r);
                    let mut p = $set1(EXP_P[0]);
                    for c in &EXP_P[1..] {
                        p = $fmadd(p, r, $set1(*c));
                    }
                    let p = $add($fmadd(p, $mul(r, r), r), $set1(1.));
                    // Two factors keep 2^n in range for subnormal results and for overflow.
                    let n = $to_int(n);
                    let half = $srai::<1>(n);
                    let y = $mul($mul(p, pow2(half)), pow2($subi(n, half)));
                    $pick_nan(y, x)
                }

                #[inline]
                #[target_feature(enable = $feature)]
                unsafe fn gelu_erf(x: $vec) -> $vec {
                    // gelu(x) = x/2 * erfc(-x / sqrt(2))
                    let z = $mul(x, $set1(-std::f32::consts::FRAC_1_SQRT_2));
                    let a = $abs(z);
                    let t = $div($set1(1.), $fmadd(a, $set1(0.5), $set1(1.)));
                    let mut p = $set1(ERFC_P[0]);
                    for c in &ERFC_P[1..] {
                        p = $fmadd(p, t, $set1(*c));
                    }
                    let y = $mul(t, exp($fnmadd(a, a, p)));
                    let erfc = $pick_neg($sub($set1(2.), y), y, z);
                    $mul($mul(x, $set1(0.5)), erfc)
                }

                #[target_feature(enable = $feature)]
                pub(in super::super) unsafe fn map(
                    op: Op,
                    src: *const f32,
                    dst: *mut f32,
                    len: usize,
                ) {
                    let mut i = 0;
                    while i + $lanes <= len {
                        let x = $load(src.add(i));
                        let y = match op {
                            Op::Exp => exp(x),
                            Op::GeluErf => gelu_erf(x),
                        };
                        $store(dst.add(i), y);
                        i += $lanes;
                    }
                    if i < len {
                        let mut tail = [0f32; $lanes];
                        std::ptr::copy_nonoverlapping(src.add(i), tail.as_mut_ptr(), len - i);
                        let x = $load(tail.as_ptr());
                        let y = match op {
                            Op::Exp => exp(x),
                            Op::GeluErf => gelu_erf(x),
                        };
                        $store(tail.as_mut_ptr(), y);
                        std::ptr::copy_nonoverlapping(tail.as_ptr(), dst.add(i), len - i);
                    }
                }
            }
        };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn round256(x: __m256) -> __m256 {
        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn abs256(x: __m256) -> __m256 {
        _mm256_andnot_ps(_mm256_set1_ps(-0.), x)
    }

    /// `x` where it is NaN, `y` elsewhere.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pick_nan256(y: __m256, x: __m256) -> __m256 {
        _mm256_blendv_ps(y, x, _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x))
    }

    /// `neg` where the sign bit of `z` is set, `pos` elsewhere.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pick_neg256(neg: __m256, pos: __m256, z: __m256) -> __m256 {
        _mm256_blendv_ps(pos, neg, z)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn round512(x: __m512) -> __m512 {
        _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn abs512(x: __m512) -> __m512 {
        _mm512_abs_ps(x)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn pick_nan512(y: __m512, x: __m512) -> __m512 {
        _mm512_mask_mov_ps(y, _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(x, x), x)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn pick_neg512(neg: __m512, pos: __m512, z: __m512) -> __m512 {
        // The sign bit selects, as blendv does above. VPCMPD into a mask is AVX-512F.
        let negative = _mm512_cmplt_epi32_mask(_mm512_castps_si512(z), _mm512_setzero_si512());
        _mm512_mask_mov_ps(pos, negative, neg)
    }

    vector_math!(
        avx2,
        "avx2,fma",
        __m256,
        __m256i,
        8,
        set1 = _mm256_set1_ps,
        set1i = _mm256_set1_epi32,
        load = _mm256_loadu_ps,
        store = _mm256_storeu_ps,
        add = _mm256_add_ps,
        sub = _mm256_sub_ps,
        mul = _mm256_mul_ps,
        div = _mm256_div_ps,
        min = _mm256_min_ps,
        max = _mm256_max_ps,
        fmadd = _mm256_fmadd_ps,
        fnmadd = _mm256_fnmadd_ps,
        round = round256,
        to_int = _mm256_cvtps_epi32,
        addi = _mm256_add_epi32,
        subi = _mm256_sub_epi32,
        srai = _mm256_srai_epi32,
        slli = _mm256_slli_epi32,
        casti = _mm256_castsi256_ps,
        abs = abs256,
        pick_nan = pick_nan256,
        pick_neg = pick_neg256
    );

    vector_math!(
        avx512,
        "avx512f",
        __m512,
        __m512i,
        16,
        set1 = _mm512_set1_ps,
        set1i = _mm512_set1_epi32,
        load = _mm512_loadu_ps,
        store = _mm512_storeu_ps,
        add = _mm512_add_ps,
        sub = _mm512_sub_ps,
        mul = _mm512_mul_ps,
        div = _mm512_div_ps,
        min = _mm512_min_ps,
        max = _mm512_max_ps,
        fmadd = _mm512_fmadd_ps,
        fnmadd = _mm512_fnmadd_ps,
        round = round512,
        to_int = _mm512_cvtps_epi32,
        addi = _mm512_add_epi32,
        subi = _mm512_sub_epi32,
        srai = _mm512_srai_epi32,
        slli = _mm512_slli_epi32,
        casti = _mm512_castsi512_ps,
        abs = abs512,
        pick_nan = pick_nan512,
        pick_neg = pick_neg512
    );

    #[cfg(test)]
    pub(super) fn each_isa(op: Op, xs: &[f32]) -> Vec<(&'static str, Vec<f32>)> {
        let features = crate::cpu::features::get();
        let mut out = Vec::new();
        // SAFETY: each call is guarded by its feature check; the buffers hold xs.len() values.
        unsafe {
            if features.avx2 && features.fma {
                let mut ys = vec![0f32; xs.len()];
                avx2::map(op, xs.as_ptr(), ys.as_mut_ptr(), xs.len());
                out.push(("avx2", ys));
            }
            if features.avx512f {
                let mut ys = vec![0f32; xs.len()];
                avx512::map(op, xs.as_ptr(), ys.as_mut_ptr(), xs.len());
                out.push(("avx512", ys));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sweep(lo: f32, hi: f32, steps: usize) -> Vec<f32> {
        (0..=steps)
            .map(|i| lo + (hi - lo) * i as f32 / steps as f32)
            .collect()
    }

    /// Largest error against the f64 reference, in units of f32 epsilon relative to the
    /// reference (absolute for references below `floor`).
    fn worst(got: &[f32], want: &[f64], floor: f64) -> f64 {
        // `f64::max` drops NaN, so a NaN lane would otherwise pass.
        assert!(got.iter().all(|g| g.is_finite()), "non-finite output");
        got.iter()
            .zip(want)
            .map(|(&g, &w)| (f64::from(g) - w).abs() / w.abs().max(floor))
            .fold(0., f64::max)
            / f64::from(f32::EPSILON)
    }

    #[test]
    fn exp_matches_f64() {
        let xs = sweep(-87., 88.5, 400_003);
        let want: Vec<f64> = xs.iter().map(|&x| f64::from(x).exp()).collect();
        let mut ys = xs.clone();
        exp_in_place(&mut ys);
        assert!(worst(&ys, &want, 0.) < 4., "{}", worst(&ys, &want, 0.));
        #[cfg(target_arch = "x86_64")]
        for (isa, ys) in x86::each_isa(x86::Op::Exp, &xs) {
            assert!(
                worst(&ys, &want, 0.) < 4.,
                "{isa} {}",
                worst(&ys, &want, 0.)
            );
        }
    }

    #[test]
    fn exp_edge_values() {
        let xs = [
            0.,
            -0.,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            89.,
            1000.,
            -1000.,
            -10000.,
            -100.,
            -90.,
            1.,
            -1.,
            88.7,
            // odd length: exercises the tail of both vector widths
            0.5,
            2.,
            -745.,
        ];
        let check = |name: &str, ys: &[f32]| {
            for (&x, &y) in xs.iter().zip(ys) {
                let want = x.exp();
                if want.is_nan() {
                    assert!(y.is_nan(), "{name} exp({x}) = {y}");
                } else if want.is_infinite() || want == 0. {
                    assert_eq!(y, want, "{name} exp({x})");
                } else if want < f32::MIN_POSITIVE {
                    assert!(
                        (y - want).abs() <= 2e-45,
                        "{name} exp({x}) = {y} want {want}"
                    );
                } else {
                    assert!(
                        (y - want).abs() <= 4. * f32::EPSILON * want,
                        "{name} exp({x}) = {y} want {want}"
                    );
                }
            }
        };
        let mut ys = xs;
        exp_in_place(&mut ys);
        check("dispatch", &ys);
        #[cfg(target_arch = "x86_64")]
        for (isa, ys) in x86::each_isa(x86::Op::Exp, &xs) {
            check(isa, &ys);
        }
    }

    #[test]
    fn gelu_erf_matches_f64() {
        let xs = sweep(-12., 12., 480_007);
        let want: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let x = f64::from(x);
                0.5 * x * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
            })
            .collect();
        // Within a few units in the last place where the result is not tiny, and still
        // relatively accurate deep in the negative tail, where 1 + erf(x) cancels to zero.
        let check = |name: &str, ys: &[f32]| {
            let (near, tail) = (worst(ys, &want, 0.04), worst(ys, &want, 1e-30));
            assert!(near < 6. && tail < 160., "{name}: {near} {tail}");
        };
        let mut ys = vec![0f32; xs.len()];
        gelu_erf(&xs, &mut ys);
        check("dispatch", &ys);
        // The scalar form is the whole implementation off x86-64 and for strided inputs.
        let scalar: Vec<f32> = xs.iter().map(|&x| gelu_erf_scalar(x)).collect();
        check("scalar", &scalar);
        #[cfg(target_arch = "x86_64")]
        for (isa, ys) in x86::each_isa(x86::Op::GeluErf, &xs) {
            check(isa, &ys);
        }
    }

    #[test]
    fn gelu_erf_far_negative_tail_stays_tiny() {
        let xs = sweep(-16., -12., 4_001);
        let want: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let x = f64::from(x);
                0.5 * x * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
            })
            .collect();
        let check = |name: &str, ys: &[f32]| {
            for ((&x, &y), &w) in xs.iter().zip(ys).zip(&want) {
                assert!(
                    y <= 0.
                        && (f64::from(y) - w).abs()
                            <= 160. * f64::from(f32::EPSILON) * w.abs() + 1e-44,
                    "{name} gelu({x}) = {y} want {w}"
                );
            }
        };
        let mut ys = vec![0f32; xs.len()];
        gelu_erf(&xs, &mut ys);
        check("dispatch", &ys);
        let scalar: Vec<f32> = xs.iter().map(|&x| gelu_erf_scalar(x)).collect();
        check("scalar", &scalar);
        #[cfg(target_arch = "x86_64")]
        for (isa, ys) in x86::each_isa(x86::Op::GeluErf, &xs) {
            check(isa, &ys);
        }
    }

    #[test]
    fn gelu_erf_edge_values() {
        let xs = [
            0.,
            -0.,
            40.,
            -40.,
            f32::INFINITY,
            f32::NAN,
            1e-20,
            -1e-20,
            3.,
        ];
        let mut ys = [0f32; 9];
        gelu_erf(&xs, &mut ys);
        assert_eq!(ys[0], 0.);
        assert_eq!(ys[1], 0.);
        assert_eq!(ys[2], 40.);
        assert_eq!(ys[3], 0.);
        assert_eq!(ys[4], f32::INFINITY);
        assert!(ys[5].is_nan());
        assert!((ys[6] - 5e-21).abs() < 1e-26);
        assert!((ys[7] + 5e-21).abs() < 1e-26);
        assert!((ys[8] - 2.995_950_2).abs() < 1e-6);
        for (&x, &y) in xs.iter().zip(&ys) {
            let scalar = gelu_erf_scalar(x);
            assert!(
                (scalar.is_nan() && y.is_nan())
                    || scalar == y
                    || (scalar - y).abs() <= 1e-6 * y.abs(),
                "gelu({x}): scalar {scalar} vector {y}"
            );
        }
        assert!(gelu_erf_scalar(f32::NEG_INFINITY).is_nan());
    }

    #[test]
    fn exp_in_place_handles_every_tail_length() {
        for len in 0..40 {
            let xs: Vec<f32> = (0..len).map(|i| i as f32 * 0.25 - 4.).collect();
            let mut ys = xs.clone();
            exp_in_place(&mut ys);
            for (&x, &y) in xs.iter().zip(&ys) {
                assert!(
                    (y - x.exp()).abs() <= 4. * f32::EPSILON * x.exp(),
                    "len {len} x {x}"
                );
            }
        }
    }
}
