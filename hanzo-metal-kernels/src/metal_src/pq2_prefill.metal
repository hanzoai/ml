// Native Apple Silicon Metal tiled `simdgroup_float8x8` prefill GEMM kernels for
// `PQ2_0` (2.125 bpw, 34 B / 128 weights) and `PTQ1_0` (1.75 bpw, 28 B / 128 weights).
//
// Computes `Y[M, N] = X[M, K] * W[N, K]^T` directly from quantized GGUF blocks with zero
// weight materialization:
//   - Tile sizes: `BM in {16, 32, 64}`, `BN = 64`, `BK = 32` inside a 128-element outer loop
//     (`nb = K / 128`, 4 sub-steps per block, hoisting block scale `d` once per 128 weights).
//   - 4 simdgroups (`WM = 2, WN = 2`, 128 threads/threadgroup) using Steel-style
//     `.thread_elements()` direct register loads, serpentine MMA ordering, and L2 tile swizzling.
//   - `+8` half-element threadgroup skew (`stride = 40`) to eliminate shared-memory bank conflicts.
//   - `PTQ1_0` decodes base-3 packed bytes via a 512-byte constant L1 LUT (`PTQ1_LUT[256]`)
//     and strictly 4-byte-aligned `uint` block loads hoisted once per 128-element block (zero
//     `floor()` / float division).
//   - Direct `.thread_elements()` epilogue with exact boundary guards for arbitrary `M, N`
//     and native `float`, `half`, and `bfloat` activation/output dtypes (FP32 accumulation).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define QK_PQ2_0 128
typedef struct {
    half d;
    uint8_t qs[QK_PQ2_0 / 4];
} block_pq2_0;
static_assert(sizeof(block_pq2_0) == 34, "wrong pq2_0 block size");

#define QK_PTQ1_0 128
typedef struct {
    uint8_t qs[24];
    uint8_t qh[2];
    half d;
} block_ptq1_0;
static_assert(sizeof(block_ptq1_0) == 28, "wrong ptq1_0 block size");

// Packed 5-trit lookup table for PTQ1_0 bytes `q in [0, 255]`.
// Bits `(2*t .. 2*t+1)` hold `floor(3^(t+1) * q / 256) - 3 * floor(3^t * q / 256) in {0, 1, 2}`.
static constant ushort PTQ1_LUT[256] = {
      0u,   0u, 256u, 512u,  64u, 320u, 576u, 128u, 384u, 640u,  16u, 272u, 528u,  80u, 336u, 592u,
    144u, 400u, 656u,  32u,  32u, 288u, 544u,  96u, 352u, 608u, 160u, 416u, 672u,   4u, 260u, 516u,
     68u, 324u, 580u, 132u, 388u, 644u,  20u, 276u, 276u, 532u,  84u, 340u, 596u, 148u, 404u, 660u,
     36u, 292u, 548u, 100u, 356u, 612u, 164u, 420u, 676u,   8u, 264u, 520u, 520u,  72u, 328u, 584u,
    136u, 392u, 648u,  24u, 280u, 536u,  88u, 344u, 600u, 152u, 408u, 664u,  40u, 296u, 552u, 552u,
    104u, 360u, 616u, 168u, 424u, 680u,   1u, 257u, 513u,  65u, 321u, 577u, 129u, 385u, 641u,  17u,
    273u, 529u,  81u,  81u, 337u, 593u, 145u, 401u, 657u,  33u, 289u, 545u,  97u, 353u, 609u, 161u,
    417u, 673u,   5u, 261u, 517u,  69u, 325u, 325u, 581u, 133u, 389u, 645u,  21u, 277u, 533u,  85u,
    341u, 597u, 149u, 405u, 661u,  37u, 293u, 549u, 101u, 357u, 357u, 613u, 165u, 421u, 677u,   9u,
    265u, 521u,  73u, 329u, 585u, 137u, 393u, 649u,  25u, 281u, 537u,  89u, 345u, 601u, 601u, 153u,
    409u, 665u,  41u, 297u, 553u, 105u, 361u, 617u, 169u, 425u, 681u,   2u, 258u, 514u,  66u, 322u,
    578u, 130u, 130u, 386u, 642u,  18u, 274u, 530u,  82u, 338u, 594u, 146u, 402u, 658u,  34u, 290u,
    546u,  98u, 354u, 610u, 162u, 162u, 418u, 674u,   6u, 262u, 518u,  70u, 326u, 582u, 134u, 390u,
    646u,  22u, 278u, 534u,  86u, 342u, 598u, 150u, 406u, 406u, 662u,  38u, 294u, 550u, 102u, 358u,
    614u, 166u, 422u, 678u,  10u, 266u, 522u,  74u, 330u, 586u, 138u, 394u, 650u, 650u,  26u, 282u,
    538u,  90u, 346u, 602u, 154u, 410u, 666u,  42u, 298u, 554u, 106u, 362u, 618u, 170u, 426u, 682u,
};

inline uint2 pq2_swizzle_tile(uint3 tid, uint swizzle_log) {
    uint tx = tid.x >> swizzle_log;
    uint ty = (tid.y << swizzle_log) + (tid.x & ((1u << swizzle_log) - 1u));
    return uint2(tx, ty);
}

template <typename X_T, int BM>
inline void stage_x_tile_32(
    const device X_T * X,
    threadgroup half * As,
    uint m0, uint M, uint K, uint k_off,
    uint x_r0, uint x_col)
{
    constexpr uint LDA = 40u;
    if (BM == 64) {
        uint gm0 = min(m0 + x_r0, M - 1u);
        uint gm1 = min(m0 + x_r0 + 32u, M - 1u);
        const device X_T * xp0 = X + ulong(gm0) * ulong(K) + k_off + x_col;
        const device X_T * xp1 = X + ulong(gm1) * ulong(K) + k_off + x_col;
        threadgroup half * sap0 = As + x_r0 * LDA + x_col;
        threadgroup half * sap1 = As + (x_r0 + 32u) * LDA + x_col;
        *(threadgroup half4 *)(sap0 + 0u) = half4(half(xp0[0]), half(xp0[1]), half(xp0[2]), half(xp0[3]));
        *(threadgroup half4 *)(sap0 + 4u) = half4(half(xp0[4]), half(xp0[5]), half(xp0[6]), half(xp0[7]));
        *(threadgroup half4 *)(sap1 + 0u) = half4(half(xp1[0]), half(xp1[1]), half(xp1[2]), half(xp1[3]));
        *(threadgroup half4 *)(sap1 + 4u) = half4(half(xp1[4]), half(xp1[5]), half(xp1[6]), half(xp1[7]));
    } else if (x_r0 < uint(BM)) {
        uint gm0 = min(m0 + x_r0, M - 1u);
        const device X_T * xp0 = X + ulong(gm0) * ulong(K) + k_off + x_col;
        threadgroup half * sap0 = As + x_r0 * LDA + x_col;
        *(threadgroup half4 *)(sap0 + 0u) = half4(half(xp0[0]), half(xp0[1]), half(xp0[2]), half(xp0[3]));
        *(threadgroup half4 *)(sap0 + 4u) = half4(half(xp0[4]), half(xp0[5]), half(xp0[6]), half(xp0[7]));
    }
}

// Inline macro (not a pointer-taking function) so Metal keeps `results[TM * TN]` strictly in
// hardware simdgroup registers with zero stack spilling.
#define STEEL_MMA_K32(AS_PTR, BS_PTR, RESULTS, TM, TN)                                       \
    do {                                                                                     \
        const threadgroup half * _a = (AS_PTR);                                              \
        const threadgroup half * _b = (BS_PTR);                                              \
        _Pragma("clang loop unroll(full)")                                                   \
        for (short _kk = 0; _kk < 32; _kk += 8) {                                            \
            simdgroup_matrix<half, 8, 8> _Asimd[(TM)];                                       \
            simdgroup_matrix<half, 8, 8> _Bsimd[(TN)];                                       \
            simdgroup_barrier(mem_flags::mem_none);                                          \
            _Pragma("clang loop unroll(full)")                                               \
            for (short _i = 0; _i < (TM); ++_i) {                                            \
                _Asimd[_i].thread_elements()[0] = _a[_i * 16 * 40 + 0];                      \
                _Asimd[_i].thread_elements()[1] = _a[_i * 16 * 40 + 1];                      \
            }                                                                                \
            simdgroup_barrier(mem_flags::mem_none);                                          \
            _Pragma("clang loop unroll(full)")                                               \
            for (short _j = 0; _j < (TN); ++_j) {                                            \
                _Bsimd[_j].thread_elements()[0] = _b[_j * 16 * 40 + 0];                      \
                _Bsimd[_j].thread_elements()[1] = _b[_j * 16 * 40 + 40];                     \
            }                                                                                \
            simdgroup_barrier(mem_flags::mem_none);                                          \
            _Pragma("clang loop unroll(full)")                                               \
            for (short _i = 0; _i < (TM); ++_i) {                                            \
                _Pragma("clang loop unroll(full)")                                           \
                for (short _j = 0; _j < (TN); ++_j) {                                        \
                    short _js = (_i & 1) ? ((TN) - 1 - _j) : _j;                             \
                    simdgroup_multiply_accumulate(                                           \
                        (RESULTS)[_i * (TN) + _js],                                          \
                        _Asimd[_i],                                                          \
                        _Bsimd[_js],                                                         \
                        (RESULTS)[_i * (TN) + _js]);                                         \
                }                                                                            \
            }                                                                                \
            _a += 8;                                                                         \
            _b += 8;                                                                         \
        }                                                                                    \
    } while (false)

#define STEEL_STORE_EPILOGUE(Y_PTR, Y_T, RESULTS, BM, BN, TM, TN)                            \
    do {                                                                                     \
        const int _rem_m = int(M) - int(m0);                                                 \
        const int _rem_n = int(N) - int(n0);                                                 \
        if (_rem_m >= (BM) && _rem_n >= (BN)) {                                              \
            device Y_T * _D = (Y_PTR) + ulong(m0 + uint(tm + sm)) * ulong(N)                 \
                                      + (n0 + uint(tn + sn));                                \
            _Pragma("clang loop unroll(full)")                                               \
            for (short _i = 0; _i < (TM); ++_i) {                                            \
                _Pragma("clang loop unroll(full)")                                           \
                for (short _j = 0; _j < (TN); ++_j) {                                        \
                    thread const auto & _acc = (RESULTS)[_i * (TN) + _j].thread_elements();  \
                    ulong _off = ulong(_i * 16) * ulong(N) + ulong(_j * 16);                 \
                    _D[_off]      = Y_T(_acc[0]);                                            \
                    _D[_off + 1u] = Y_T(_acc[1]);                                            \
                }                                                                            \
            }                                                                                \
        } else {                                                                             \
            const int _dm = _rem_m - int(tm + sm);                                           \
            const int _dn = _rem_n - int(tn + sn);                                           \
            if (_dm > 0 && _dn > 0) {                                                        \
                device Y_T * _D = (Y_PTR) + ulong(m0 + uint(tm + sm)) * ulong(N)             \
                                          + (n0 + uint(tn + sn));                            \
                _Pragma("clang loop unroll(full)")                                           \
                for (short _i = 0; _i < (TM); ++_i) {                                        \
                    if (int(_i * 16) < _dm) {                                                \
                        _Pragma("clang loop unroll(full)")                                   \
                        for (short _j = 0; _j < (TN); ++_j) {                                \
                            thread const auto & _acc =                                       \
                                (RESULTS)[_i * (TN) + _j].thread_elements();                 \
                            ulong _off = ulong(_i * 16) * ulong(N) + ulong(_j * 16);         \
                            if (int(_j * 16) < _dn)     _D[_off]      = Y_T(_acc[0]);        \
                            if (int(_j * 16) + 1 < _dn) _D[_off + 1u] = Y_T(_acc[1]);        \
                        }                                                                    \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
    } while (false)

template <typename X_T, typename Y_T, int BM>
inline void pq2_prefill_mm_impl(
    device const block_pq2_0 * W,
    device const X_T * X,
    device Y_T * Y,
    threadgroup half * As,
    threadgroup half * Bs,
    uint M, uint N, uint K,
    uint swizzle_log,
    uint3 tgpig, uint tiitg, uint sgitg, uint tiisg)
{
    constexpr int BN = 64;
    constexpr short TM = BM / 16;
    constexpr short TN = BN / 16; // 4
    constexpr short LDA = 40;
    constexpr short LDB = 40;

    uint2 tile = pq2_swizzle_tile(tgpig, swizzle_log);
    const uint m0 = tile.y * uint(BM);
    const uint n0 = tile.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const uint nb = K >> 7;
    short qid = short(tiisg) / 4;
    short sm = (qid & 4) + (short(tiisg) / 2) % 4;
    short sn = (qid & 2) * 2 + (short(tiisg) % 2) * 2;
    short tm = 8 * short(sgitg / 2);
    short tn = 8 * short(sgitg % 2);
    short As_off = (tm + sm) * LDA + sn;
    short Bs_off = (tn + sn) * LDB + sm;

    simdgroup_matrix<float, 8, 8> results[TM * TN];
    #pragma clang loop unroll(full)
    for (short i = 0; i < TM * TN; ++i) {
        results[i] = simdgroup_matrix<float, 8, 8>(0);
    }

    const uint x_col = (tiitg & 3u) * 8u;
    const uint x_r0 = tiitg >> 2;
    const uint w_row = tiitg >> 1;
    const uint w_half = tiitg & 1u;
    const uint gn = min(n0 + w_row, N - 1u);
    device const block_pq2_0 * wb = W + ulong(gn) * ulong(nb);
    threadgroup half * sbp = Bs + w_row * uint(LDB) + w_half * 16u;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_pq2_0 * blk = wb + ib;
        const half d = blk->d;
        const half md = -d;
        device const uint8_t * qs_base = blk->qs + w_half * 4u;

        #pragma clang loop unroll(full)
        for (uint sub = 0; sub < 4; ++sub) {
            const uint k_off = (ib << 7) + sub * 32u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            stage_x_tile_32<X_T, BM>(X, As, m0, M, K, k_off, x_r0, x_col);

            device const uint8_t * qp = qs_base + sub * 8u;
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 4; ++u) {
                uint8_t b = qp[u];
                *(threadgroup half4 *)(sbp + u * 4u) = fma(
                    half4(ushort4((b >> 0) & 3u, (b >> 2) & 3u, (b >> 4) & 3u, (b >> 6) & 3u)),
                    d, md);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            STEEL_MMA_K32(As + As_off, Bs + Bs_off, results, TM, TN);
        }
    }

    STEEL_STORE_EPILOGUE(Y, Y_T, results, BM, BN, TM, TN);
}

inline void ptq1_unpack_u32_to_smem(uint w, uint shift, half d, half md, threadgroup half * dst) {
    ushort p0 = PTQ1_LUT[(w >>  0) & 255u];
    ushort p1 = PTQ1_LUT[(w >>  8) & 255u];
    ushort p2 = PTQ1_LUT[(w >> 16) & 255u];
    ushort p3 = PTQ1_LUT[(w >> 24) & 255u];
    *(threadgroup half4 *)dst = fma(
        half4(ushort4((p0 >> shift) & 3u, (p1 >> shift) & 3u, (p2 >> shift) & 3u, (p3 >> shift) & 3u)),
        d, md);
}

template <typename X_T, typename Y_T, int BM>
inline void ptq1_prefill_mm_impl(
    device const block_ptq1_0 * W,
    device const X_T * X,
    device Y_T * Y,
    threadgroup half * As,
    threadgroup half * Bs,
    uint M, uint N, uint K,
    uint swizzle_log,
    uint3 tgpig, uint tiitg, uint sgitg, uint tiisg)
{
    constexpr int BN = 64;
    constexpr short TM = BM / 16;
    constexpr short TN = BN / 16; // 4
    constexpr short LDA = 40;
    constexpr short LDB = 40;

    uint2 tile = pq2_swizzle_tile(tgpig, swizzle_log);
    const uint m0 = tile.y * uint(BM);
    const uint n0 = tile.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const uint nb = K >> 7;
    short qid = short(tiisg) / 4;
    short sm = (qid & 4) + (short(tiisg) / 2) % 4;
    short sn = (qid & 2) * 2 + (short(tiisg) % 2) * 2;
    short tm = 8 * short(sgitg / 2);
    short tn = 8 * short(sgitg % 2);
    short As_off = (tm + sm) * LDA + sn;
    short Bs_off = (tn + sn) * LDB + sm;

    simdgroup_matrix<float, 8, 8> results[TM * TN];
    #pragma clang loop unroll(full)
    for (short i = 0; i < TM * TN; ++i) {
        results[i] = simdgroup_matrix<float, 8, 8>(0);
    }

    const uint x_col = (tiitg & 3u) * 8u;
    const uint x_r0 = tiitg >> 2;
    const uint w_row = tiitg >> 1;
    const uint w_half = tiitg & 1u;
    const uint gn = min(n0 + w_row, N - 1u);
    device const block_ptq1_0 * wb = W + ulong(gn) * ulong(nb);
    threadgroup half * sbp = Bs + w_row * uint(LDB) + w_half * 16u;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_ptq1_0 * blk = wb + ib;
        const half d = blk->d;
        const half md = -d;
        // `sizeof(block_ptq1_0) == 28` -> strictly 4-byte aligned `uint` loads hoisted once/block.
        device const uint * q32 = (device const uint *)(blk->qs);
        const uint q0 = q32[0];
        const uint q1 = q32[1];
        const uint q2 = q32[2];
        const uint q3 = q32[3];
        const uint q4 = q32[4];
        const uint q5 = q32[5];
        const ushort qh16 = *(device const ushort *)(blk->qh);

        #pragma clang loop unroll(full)
        for (uint sub = 0; sub < 4; ++sub) {
            const uint k_off = (ib << 7) + sub * 32u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            stage_x_tile_32<X_T, BM>(X, As, m0, M, K, k_off, x_r0, x_col);

            const uint il = sub * 2u + w_half;
            if (il < 5u) {
                const uint sh = il * 2u;
                ptq1_unpack_u32_to_smem(q0, sh, d, md, sbp +  0u);
                ptq1_unpack_u32_to_smem(q1, sh, d, md, sbp +  4u);
                ptq1_unpack_u32_to_smem(q2, sh, d, md, sbp +  8u);
                ptq1_unpack_u32_to_smem(q3, sh, d, md, sbp + 12u);
            } else if (il < 7u) {
                const uint sh0 = (il - 5u) * 4u;
                const uint sh1 = sh0 + 2u;
                ptq1_unpack_u32_to_smem(q4, sh0, d, md, sbp +  0u);
                ptq1_unpack_u32_to_smem(q5, sh0, d, md, sbp +  4u);
                ptq1_unpack_u32_to_smem(q4, sh1, d, md, sbp +  8u);
                ptq1_unpack_u32_to_smem(q5, sh1, d, md, sbp + 12u);
            } else {
                ptq1_unpack_u32_to_smem(q4, 8u, d, md, sbp + 0u);
                ptq1_unpack_u32_to_smem(q5, 8u, d, md, sbp + 4u);
                ushort p0 = PTQ1_LUT[qh16 & 255u];
                ushort p1 = PTQ1_LUT[(qh16 >> 8) & 255u];
                *(threadgroup half4 *)(sbp +  8u) = fma(
                    half4(ushort4((p0 >> 0) & 3u, (p1 >> 0) & 3u, (p0 >> 2) & 3u, (p1 >> 2) & 3u)),
                    d, md);
                *(threadgroup half4 *)(sbp + 12u) = fma(
                    half4(ushort4((p0 >> 4) & 3u, (p1 >> 4) & 3u, (p0 >> 6) & 3u, (p1 >> 6) & 3u)),
                    d, md);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            STEEL_MMA_K32(As + As_off, Bs + Bs_off, results, TM, TN);
        }
    }

    STEEL_STORE_EPILOGUE(Y, Y_T, results, BM, BN, TM, TN);
}

#define DEFINE_PQ2_PREFILL_MM(NAME, T, BM)                                                   \
[[kernel]] void NAME(                                                                        \
    device const block_pq2_0 * W [[buffer(0)]],                                              \
    device const T * X [[buffer(1)]],                                                        \
    device T * Y [[buffer(2)]],                                                              \
    constant uint & M [[buffer(3)]],                                                         \
    constant uint & N [[buffer(4)]],                                                         \
    constant uint & K [[buffer(5)]],                                                         \
    constant uint & swizzle_log [[buffer(6)]],                                               \
    uint3 tgpig [[threadgroup_position_in_grid]],                                            \
    uint tiitg [[thread_index_in_threadgroup]],                                              \
    uint sgitg [[simdgroup_index_in_threadgroup]],                                           \
    uint tiisg [[thread_index_in_simdgroup]])                                                \
{                                                                                            \
    threadgroup half As[BM * 40];                                                            \
    threadgroup half Bs[64 * 40];                                                            \
    pq2_prefill_mm_impl<T, T, BM>(                                                           \
        W, X, Y, As, Bs, M, N, K, swizzle_log, tgpig, tiitg, sgitg, tiisg);                  \
}

#define DEFINE_PTQ1_PREFILL_MM(NAME, T, BM)                                                  \
[[kernel]] void NAME(                                                                        \
    device const block_ptq1_0 * W [[buffer(0)]],                                             \
    device const T * X [[buffer(1)]],                                                        \
    device T * Y [[buffer(2)]],                                                              \
    constant uint & M [[buffer(3)]],                                                         \
    constant uint & N [[buffer(4)]],                                                         \
    constant uint & K [[buffer(5)]],                                                         \
    constant uint & swizzle_log [[buffer(6)]],                                               \
    uint3 tgpig [[threadgroup_position_in_grid]],                                            \
    uint tiitg [[thread_index_in_threadgroup]],                                              \
    uint sgitg [[simdgroup_index_in_threadgroup]],                                           \
    uint tiisg [[thread_index_in_simdgroup]])                                                \
{                                                                                            \
    threadgroup half As[BM * 40];                                                            \
    threadgroup half Bs[64 * 40];                                                            \
    ptq1_prefill_mm_impl<T, T, BM>(                                                          \
        W, X, Y, As, Bs, M, N, K, swizzle_log, tgpig, tiitg, sgitg, tiisg);                  \
}

DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_16x64x32_f32, float, 16)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_32x64x32_f32, float, 32)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_64x64x32_f32, float, 64)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_16x64x32_f16, half, 16)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_32x64x32_f16, half, 32)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_64x64x32_f16, half, 64)

DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_16x64x32_f32, float, 16)
DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_32x64x32_f32, float, 32)
DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_64x64x32_f32, float, 64)
DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_16x64x32_f16, half, 16)
DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_32x64x32_f16, half, 32)
DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_64x64x32_f16, half, 64)

#if defined(__HAVE_BFLOAT__)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_16x64x32_bf16, bfloat, 16)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_32x64x32_bf16, bfloat, 32)
DEFINE_PQ2_PREFILL_MM(pq2_0_prefill_mm_64x64x32_bf16, bfloat, 64)

DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_16x64x32_bf16, bfloat, 16)
DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_32x64x32_bf16, bfloat, 32)
DEFINE_PTQ1_PREFILL_MM(ptq1_0_prefill_mm_64x64x32_bf16, bfloat, 64)
#endif
