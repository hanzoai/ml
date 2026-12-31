//! Row-by-row products for linear projections on x86-64.
//!
//! `out[i][j] = dot(a[i], w[j])`, with both operands stored row-major along the reduction
//! axis: this is how a linear layer holds its input and its weight. A kernel keeps a small
//! grid of running sums in registers and reads both operands in place, so neither side is
//! packed or copied. That matters most for short inputs, where packing costs more than the
//! product itself.
//!
//! Named hand fallback (DSL-first rule): `kernel-gen` emits no CPU source and hanzo-ml does
//! not run the DSL at run time. Measured reason: the packed `gemm` path re-packs the input
//! for every 32-column block and has only an AVX2 kernel; in a BGE-M3 profile (f32, 8 cores)
//! about half the samples of a short input were packing.

use std::arch::x86_64::*;

/// Instruction set chosen at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    Avx2,
    Avx512,
}

impl Isa {
    /// The widest supported kernel, if any.
    pub(crate) fn detect() -> Option<Self> {
        let features = super::features::get();
        if features.avx512f {
            Some(Self::Avx512)
        } else if features.avx2 && features.fma {
            Some(Self::Avx2)
        } else {
            None
        }
    }

    /// Weight rows of `k` values to give each task: a whole number of kernel widths.
    pub(crate) fn weight_block(self, k: usize) -> usize {
        let width = match self {
            Self::Avx2 => avx2::RN,
            Self::Avx512 => avx512::RN,
        };
        (WEIGHT_BLOCK_BYTES / (k.max(1) * size_of::<f32>()) / width).max(1) * width
    }
}

/// Input rows kept together while one block of weight rows is applied.
const INPUT_BLOCK_BYTES: usize = 256 << 10;

/// Weight rows handed to one task. Together with an input block they stay well inside a
/// 512 KiB L2 cache, and a 1024-wide layer still splits into enough tasks to balance.
const WEIGHT_BLOCK_BYTES: usize = 80 << 10;

/// Writes `out[i * out_stride + j] = dot(a[i * k..][..k], w[j * k..][..k])` for `i < m` and
/// `j < n`.
///
/// Panics if `a` is shorter than `m * k`, `w` shorter than `n * k`, `out_stride` is less
/// than `n`, or `out` does not reach the last of the `m` rows.
///
/// # Safety
///
/// `isa` must come from [`Isa::detect`]. `a`, `w` and `out` must be valid for their lengths;
/// no other thread may touch the `n` values at each row offset `i * out_stride` of `out`.
pub(crate) unsafe fn rows_dot(
    isa: Isa,
    (m, n, k): (usize, usize, usize),
    a: *const [f32],
    w: *const [f32],
    out: *mut [f32],
    out_stride: usize,
) {
    assert!(
        a.len() >= m * k,
        "rows_dot: a holds {} values, needs m*k = {m}*{k}",
        a.len()
    );
    assert!(
        w.len() >= n * k,
        "rows_dot: w holds {} values, needs n*k = {n}*{k}",
        w.len()
    );
    assert!(
        out_stride >= n,
        "rows_dot: out_stride {out_stride} is less than n = {n}"
    );
    let need = m.checked_sub(1).map_or(0, |last| last * out_stride + n);
    assert!(
        out.len() >= need,
        "rows_dot: out holds {} values, needs {need}",
        out.len()
    );
    let (a, w, out) = (a.cast::<f32>(), w.cast::<f32>(), out.cast::<f32>());
    let block = (INPUT_BLOCK_BYTES / (k.max(1) * size_of::<f32>())).max(8);
    let mut first = 0;
    while first < m {
        let rows = block.min(m - first);
        let a = a.add(first * k);
        let out = out.add(first * out_stride);
        match isa {
            Isa::Avx2 => avx2::block((rows, n, k), a, w, out, out_stride),
            Isa::Avx512 => avx512::block((rows, n, k), a, w, out, out_stride),
        }
        first += rows;
    }
}

macro_rules! kernels {
    (
        $module:ident, $feature:literal, $vec:ty, $lanes:literal, rm = $rm:literal,
        rn = $rn:literal, zero = $zero:ident, load = $load:ident, fmadd = $fmadd:ident,
        tail = $tail:path, sum = $sum:path, sizes = [$(($m:literal, $n:literal)),+ $(,)?]
    ) => {
        mod $module {
            use super::*;

            pub(super) const RM: usize = $rm;
            pub(super) const RN: usize = $rn;

            #[target_feature(enable = $feature)]
            unsafe fn tile<const M: usize, const N: usize>(
                k: usize,
                a: *const f32,
                w: *const f32,
                out: *mut f32,
                out_stride: usize,
            ) {
                let mut acc = [[$zero(); N]; M];
                let mut av = [$zero(); M];
                let mut wv = [$zero(); N];
                let mut l = 0;
                while l + $lanes <= k {
                    for (i, v) in av.iter_mut().enumerate() {
                        *v = $load(a.add(i * k + l));
                    }
                    for (j, v) in wv.iter_mut().enumerate() {
                        *v = $load(w.add(j * k + l));
                    }
                    for i in 0..M {
                        for j in 0..N {
                            acc[i][j] = $fmadd(av[i], wv[j], acc[i][j]);
                        }
                    }
                    l += $lanes;
                }
                if l < k {
                    for (i, v) in av.iter_mut().enumerate() {
                        *v = $tail(a.add(i * k + l), k - l);
                    }
                    for (j, v) in wv.iter_mut().enumerate() {
                        *v = $tail(w.add(j * k + l), k - l);
                    }
                    for i in 0..M {
                        for j in 0..N {
                            acc[i][j] = $fmadd(av[i], wv[j], acc[i][j]);
                        }
                    }
                }
                for i in 0..M {
                    for j in 0..N {
                        *out.add(i * out_stride + j) = $sum(acc[i][j]);
                    }
                }
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn block(
                (m, n, k): (usize, usize, usize),
                a: *const f32,
                w: *const f32,
                out: *mut f32,
                out_stride: usize,
            ) {
                let mut j = 0;
                while j < n {
                    let cols = RN.min(n - j);
                    let w = w.add(j * k);
                    let mut i = 0;
                    while i < m {
                        let rows = RM.min(m - i);
                        let a = a.add(i * k);
                        let out = out.add(i * out_stride + j);
                        match (rows, cols) {
                            $(($m, $n) => tile::<$m, $n>(k, a, w, out, out_stride),)+
                            _ => unreachable!(),
                        }
                        i += rows;
                    }
                    j += cols;
                }
            }
        }
    };
}

#[target_feature(enable = "avx512f")]
unsafe fn tail512(p: *const f32, len: usize) -> __m512 {
    debug_assert!(len < 16);
    _mm512_maskz_loadu_ps((1u16 << len) - 1, p)
}

#[target_feature(enable = "avx512f")]
unsafe fn sum512(v: __m512) -> f32 {
    _mm512_reduce_add_ps(v)
}

#[target_feature(enable = "avx2")]
unsafe fn tail256(p: *const f32, len: usize) -> __m256 {
    const MASK: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
    debug_assert!(len < 8);
    let mask = _mm256_loadu_si256(MASK.as_ptr().add(8 - len).cast());
    _mm256_maskload_ps(p, mask)
}

#[target_feature(enable = "avx2")]
unsafe fn sum256(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
}

// Sixteen 256-bit registers hold 3 x 3 sums and the six operand vectors.
kernels!(
    avx2,
    "avx2,fma",
    __m256,
    8,
    rm = 3,
    rn = 3,
    zero = _mm256_setzero_ps,
    load = _mm256_loadu_ps,
    fmadd = _mm256_fmadd_ps,
    tail = tail256,
    sum = sum256,
    sizes = [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 1),
        (3, 2),
        (3, 3)
    ]
);

// Thirty-two 512-bit registers hold 4 x 5 sums and the nine operand vectors.
kernels!(
    avx512,
    "avx512f",
    __m512,
    16,
    rm = 4,
    rn = 5,
    zero = _mm512_setzero_ps,
    load = _mm512_loadu_ps,
    fmadd = _mm512_fmadd_ps,
    tail = tail512,
    sum = sum512,
    sizes = [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 1),
        (2, 2),
        (2, 3),
        (2, 4),
        (2, 5),
        (3, 1),
        (3, 2),
        (3, 3),
        (3, 4),
        (3, 5),
        (4, 1),
        (4, 2),
        (4, 3),
        (4, 4),
        (4, 5),
    ]
);

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(m: usize, n: usize, k: usize, a: &[f32], w: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] = (0..k)
                    .map(|l| f64::from(a[i * k + l]) * f64::from(w[j * k + l]))
                    .sum::<f64>() as f32;
            }
        }
        out
    }

    fn check(isa: Isa) {
        let values = |len: usize, phase: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((i * 7 + phase) % 29) as f32 / 17. - 0.8)
                .collect()
        };
        // Every tile size, vector tails, and an input taller than one cache block.
        for (m, n, k) in [
            (1, 1, 1),
            (1, 7, 15),
            (4, 5, 16),
            (5, 6, 17),
            (7, 11, 33),
            (9, 23, 100),
            (3, 4, 1024),
            (150, 3, 1024),
        ] {
            let a = values(m * k, 3);
            let w = values(n * k, 11);
            let want = reference(m, n, k, &a, &w);
            // A wider destination checks that only the n requested columns are written.
            let stride = n + 2;
            let mut got = vec![f32::NAN; m * stride];
            // SAFETY: the slices hold m*k, n*k and m*stride values.
            unsafe {
                rows_dot(
                    isa,
                    (m, n, k),
                    a.as_slice(),
                    w.as_slice(),
                    got.as_mut_slice(),
                    stride,
                )
            };
            for i in 0..m {
                for j in 0..n {
                    let (g, e) = (got[i * stride + j], want[i * n + j]);
                    assert!(
                        (g - e).abs() <= 1e-4 * e.abs().max(1.),
                        "{isa:?} m={m} n={n} k={k} [{i}][{j}] got {g} want {e}"
                    );
                }
                assert!(got[i * stride + n..(i + 1) * stride]
                    .iter()
                    .all(|v| v.is_nan()));
            }
        }
    }

    /// Calls `rows_dot` for a 2 x 4 x 3 product with the given buffer lengths.
    fn lengths(a: usize, w: usize, out: usize, out_stride: usize) {
        let (a, w) = (vec![0f32; a], vec![0f32; w]);
        let mut out = vec![0f32; out];
        // SAFETY: the pointers are valid for their lengths. Every caller passes one that is
        // too short, which is refused before any kernel runs.
        unsafe {
            rows_dot(
                Isa::Avx2,
                (2, 4, 3),
                a.as_slice(),
                w.as_slice(),
                out.as_mut_slice(),
                out_stride,
            )
        }
    }

    #[test]
    #[should_panic(expected = "rows_dot: a holds 5 values")]
    fn short_input_is_refused() {
        lengths(5, 12, 8, 4)
    }

    #[test]
    #[should_panic(expected = "rows_dot: w holds 11 values")]
    fn short_weights_are_refused() {
        lengths(6, 11, 8, 4)
    }

    #[test]
    #[should_panic(expected = "rows_dot: out_stride 3 is less than n = 4")]
    fn narrow_stride_is_refused() {
        lengths(6, 12, 8, 3)
    }

    #[test]
    #[should_panic(expected = "rows_dot: out holds 7 values, needs 8")]
    fn short_output_is_refused() {
        lengths(6, 12, 7, 4)
    }

    #[test]
    fn rows_dot_matches_reference() {
        let features = crate::cpu::features::get();
        if features.avx2 && features.fma {
            check(Isa::Avx2);
        }
        if features.avx512f {
            check(Isa::Avx512);
        }
    }
}
