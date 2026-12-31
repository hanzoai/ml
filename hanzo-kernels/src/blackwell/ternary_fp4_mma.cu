// Native Blackwell SM120a/SM121a Packed Ternary -> Register-Local FP4 E2M1
// Block-Scaled Tensor Core MMA (`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`).
//
// Operates directly on packed GGUF BlockPQ2_0 (2.125 bpw) and BlockPTQ1_0 (1.750 bpw)
// weight matrices in VRAM with ZERO full-FP4 weight materialization:
//   - CTA tile: BM=64, BN=64, BK=128 (8 warps = 256 threads; 4x m16n8k64 subtiles per warp)
//   - Dynamic per-16-element E2M1/UE4M3 activation quantization into caller workspace
//   - Exact f16 BlockPQ2_0 / BlockPTQ1_0 block scale applied in FP32 epilogue
//
// Compiled with `-DHANZO_HAS_BLACKWELL_FP4_MMA -gencode arch=compute_120a,code=sm_120a` (or 121a)
// on Blackwell GPUs (CUDA >= 12.8); compiles to a lightweight stub returning 0 on older GPUs.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>

namespace hanzo_blackwell_fp4 {

struct __align__(2) BlockPQ2_0 {
    uint16_t d_bits;   // f16 block scale for 128 elements
    uint8_t qs[32];    // 128 x 2-bit codes in {0,1,2,3} => {-1,0,+1,+2}
};
static_assert(sizeof(BlockPQ2_0) == 34, "BlockPQ2_0 must be 34 bytes");

struct __align__(2) BlockPTQ1_0 {
    uint8_t qs[24];
    uint8_t qh[2];
    uint16_t d_bits;   // f16 block scale for 128 elements
};
static_assert(sizeof(BlockPTQ1_0) == 28, "BlockPTQ1_0 must be 28 bytes");

static inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

#if defined(HANZO_HAS_BLACKWELL_FP4_MMA)

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag;
    if      (ax < 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax < 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax < 2.50f) mag = 4u;
    else if (ax < 3.50f) mag = 5u;
    else if (ax < 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float s) {
    if (s <= 0.0f) return 0u;
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(fminf(s, 448.0f));
    return *reinterpret_cast<const uint8_t*>(&f8) & 0x7Fu;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = (b & 0x7Fu);
    return float(f8);
}

// Branchless register-local expansion: 8 consecutive 2-bit PQ2_0 codes -> E2M1x8 u32
__device__ __forceinline__ uint32_t pq2_8codes_to_e2m1x8(uint32_t codes16) {
    constexpr uint32_t LUT = 0x420Au; // c=0:-1(0xA), c=1:0(0x0), c=2:+1(0x2), c=3:+2(0x4)
    uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t c = (codes16 >> (2 * i)) & 3u;
        uint32_t nib = (LUT >> (c << 2)) & 0xFu;
        out |= (nib << (4 * i));
    }
    return out;
}

// Branchless SWAR base-3 unpack for BlockPTQ1_0 element `tid` in 0..127 -> {-1, 0, +1}
__device__ __forceinline__ int ptq1_0_elem_swar(const uint8_t* __restrict__ blk26, const int tid) {
    const bool seg1 = tid >= 80;
    const bool seg2 = tid >= 120;
    const int off = seg2 ? (24 + ((tid - 120) & 1))
                  : (seg1 ? (16 + ((tid - 80) & 7)) : (tid & 15));
    const int n = seg2 ? ((tid - 120) >> 1)
                : (seg1 ? ((tid - 80) >> 3) : (tid >> 4));
    const uint32_t p = (uint32_t)((0x511B090301ull >> (n * 8)) & 0xFFull);
    const uint32_t q = ((uint32_t)blk26[off] * p) & 0xFFu;
    return (int)((q * 3u) >> 8) - 1;
}

__device__ __forceinline__ uint32_t ptq1_8codes_to_e2m1x8(const uint8_t* __restrict__ blk26, int k0) {
    constexpr uint32_t LUT = 0x020Au; // q+1: 0->-1(0xA), 1->0(0x0), 2->+1(0x2)
    uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t idx = static_cast<uint32_t>(ptq1_0_elem_swar(blk26, k0 + i) + 1);
        uint32_t nib = (LUT >> (idx << 2)) & 0xFu;
        out |= (nib << (4 * i));
    }
    return out;
}

__global__ void quantize_act_nvfp4_kernel(
    const float* __restrict__ A,
    uint8_t* __restrict__ A_fp4,
    uint8_t* __restrict__ S_a,
    int M, int K
) {
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int ng = K / 16;
    if (m >= M || g >= ng) return;
    const float* row = A + (size_t)m * K + g * 16;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(row[i]));
    float raw_scale = (amax > 0.0f) ? (amax / 6.0f) : 0.0f;
    uint8_t sb = f32_to_ue4m3(raw_scale);
    float eff_scale = ue4m3_to_f32(sb);
    float inv_s = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;
    S_a[(size_t)m * ng + g] = sb;
    uint8_t* out = A_fp4 + (size_t)m * (K / 2) + g * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = f32_to_e2m1_nibble(row[2 * i] * inv_s);
        uint8_t hi = f32_to_e2m1_nibble(row[2 * i + 1] * inv_s);
        out[i] = lo | (hi << 4);
    }
}

template <bool IS_PTQ1>
__global__ __launch_bounds__(256, 4)
void gemm_ternary_blackwell_fp4_tiled(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ S_a,
    const void* __restrict__ W_raw,
    float* __restrict__ C,
    int M, int N, int K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
    __shared__ __align__(16) uint8_t smem_A[64][64];
    __shared__ __align__(8)  uint8_t smem_Sa[64][8];
    __shared__ __align__(16) uint8_t smem_W[64][32];
    __shared__ __align__(16) float   smem_Wd[64];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 16;
    const int warp_n = (warp_id & 1) * 32;

    const int cta_m = blockIdx.y * 64;
    const int cta_n = blockIdx.x * 64;
    const int nb = K / 128;
    const int ng = K / 16;

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_col0 = 2 * tid_in_grp;
    const int n_col1 = 2 * tid_in_grp + 1;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f};

    constexpr uint32_t UNIT_SCALE_B = 0x38383838u; // UE4M3(1.0) = 0x38

    const int a_row = tid >> 2;
    const int a_col16 = (tid & 3) * 16;
    const int g_m = cta_m + a_row;

    for (int ib = 0; ib < nb; ++ib) {
        if (g_m < M) {
            *reinterpret_cast<uint4*>(&smem_A[a_row][a_col16]) =
                *reinterpret_cast<const uint4*>(A_fp4 + (size_t)g_m * (K / 2) + ib * 64 + a_col16);
        } else {
            *reinterpret_cast<uint4*>(&smem_A[a_row][a_col16]) = make_uint4(0, 0, 0, 0);
        }

        if (tid < 64) {
            const int gm_s = cta_m + tid;
            if (gm_s < M) {
                *reinterpret_cast<uint2*>(&smem_Sa[tid][0]) =
                    *reinterpret_cast<const uint2*>(S_a + (size_t)gm_s * ng + ib * 8);
            } else {
                *reinterpret_cast<uint2*>(&smem_Sa[tid][0]) = make_uint2(0, 0);
            }
        }

        if (tid >= 64 && tid < 128) {
            const int nr = tid - 64;
            const int g_n = cta_n + nr;
            if (g_n < N) {
                if constexpr (!IS_PTQ1) {
                    const BlockPQ2_0* bp = reinterpret_cast<const BlockPQ2_0*>(W_raw) + (size_t)g_n * nb + ib;
                    smem_Wd[nr] = __half2float(*reinterpret_cast<const __half*>(&bp->d_bits));
                    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(bp->qs);
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(&smem_W[nr][0]);
                    #pragma unroll
                    for (int q = 0; q < 16; ++q) dst16[q] = src16[q];
                } else {
                    const BlockPTQ1_0* bp = reinterpret_cast<const BlockPTQ1_0*>(W_raw) + (size_t)g_n * nb + ib;
                    smem_Wd[nr] = __half2float(*reinterpret_cast<const __half*>(&bp->d_bits));
                    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(bp->qs);
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(&smem_W[nr][0]);
                    #pragma unroll
                    for (int q = 0; q < 13; ++q) dst16[q] = src16[q];
                }
            } else {
                smem_Wd[nr] = 0.0f;
            }
        }

        __syncthreads();

        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        float p2[4] = {0.f, 0.f, 0.f, 0.f};
        float p3[4] = {0.f, 0.f, 0.f, 0.f};

        const int sm_a0 = warp_m + group_id;
        const int sm_a1 = warp_m + group_id + 8;
        const int s_row = (tid_in_grp == 0) ? sm_a0 : sm_a1;

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int byte_a0 = kh * 32 + tid_in_grp * 4;
            const int byte_a2 = kh * 32 + 16 + tid_in_grp * 4;

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_A[sm_a0][byte_a0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_A[sm_a1][byte_a0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_A[sm_a0][byte_a2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_A[sm_a1][byte_a2]);
            uint32_t sfa = *reinterpret_cast<const uint32_t*>(&smem_Sa[s_row][kh * 4]);

            const int kb_local0 = kh * 64 + tid_in_grp * 8;
            const int kb_local1 = kh * 64 + 32 + tid_in_grp * 8;

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int sm_b = warp_n + j * 8 + group_id;
                uint32_t b0, b1;
                if constexpr (!IS_PTQ1) {
                    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&smem_W[sm_b][0]);
                    b0 = pq2_8codes_to_e2m1x8(static_cast<uint32_t>(w16[kb_local0 >> 3]));
                    b1 = pq2_8codes_to_e2m1x8(static_cast<uint32_t>(w16[kb_local1 >> 3]));
                } else {
                    const uint8_t* w26 = &smem_W[sm_b][0];
                    b0 = ptq1_8codes_to_e2m1x8(w26, kb_local0);
                    b1 = ptq1_8codes_to_e2m1x8(w26, kb_local1);
                }

                uint32_t sfb = UNIT_SCALE_B;
                asm volatile(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0, %1, %2, %3}, "
                    "{%4, %5, %6, %7}, "
                    "{%8, %9}, "
                    "{%0, %1, %2, %3}, "
                    "%10, {0, 0}, "
                    "%11, {0, 0};\n"
                    : "+f"(p0[j]), "+f"(p1[j]), "+f"(p2[j]), "+f"(p3[j])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "r"(sfa), "r"(sfb)
                );
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d0 = smem_Wd[warp_n + j * 8 + n_col0];
            float d1 = smem_Wd[warp_n + j * 8 + n_col1];
            acc0[j] += p0[j] * d0;
            acc1[j] += p1[j] * d1;
            acc2[j] += p2[j] * d0;
            acc3[j] += p3[j] * d1;
        }

        __syncthreads();
    }

    const int out_m0 = cta_m + warp_m + group_id;
    const int out_m1 = out_m0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int out_n0 = cta_n + warp_n + j * 8 + n_col0;
        const int out_n1 = cta_n + warp_n + j * 8 + n_col1;
        if (out_m0 < M) {
            if (out_n0 < N) C[(size_t)out_m0 * N + out_n0] = acc0[j];
            if (out_n1 < N) C[(size_t)out_m0 * N + out_n1] = acc1[j];
        }
        if (out_m1 < M) {
            if (out_n0 < N) C[(size_t)out_m1 * N + out_n0] = acc2[j];
            if (out_n1 < N) C[(size_t)out_m1 * N + out_n1] = acc3[j];
        }
    }
#endif
}

template <bool IS_PTQ1>
static void launch_impl(
    const void* w_raw,
    const float* a_f32,
    void* scratch,
    float* dst_f32,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int M = static_cast<int>(m);
    const int N = static_cast<int>(n);
    const int K = static_cast<int>(k);
    const int ng = K / 16;

    const size_t afp4_bytes = align256((size_t)M * (size_t)(K / 2));
    uint8_t* a_fp4 = reinterpret_cast<uint8_t*>(scratch);
    uint8_t* s_a   = a_fp4 + afp4_bytes;

    dim3 qblk(16, 16);
    dim3 qgrd((ng + 15) / 16, (M + 15) / 16);
    quantize_act_nvfp4_kernel<<<qgrd, qblk, 0, stream>>>(a_f32, a_fp4, s_a, M, K);

    dim3 mblk(256, 1, 1);
    dim3 mgrd((N + 63) / 64, (M + 63) / 64, 1);
    gemm_ternary_blackwell_fp4_tiled<IS_PTQ1><<<mgrd, mblk, 0, stream>>>(
        a_fp4, s_a, w_raw, dst_f32, M, N, K
    );
}

#endif // HANZO_HAS_BLACKWELL_FP4_MMA

} // namespace hanzo_blackwell_fp4

extern "C" int hanzo_blackwell_fp4_ternary_compiled() {
#if defined(HANZO_HAS_BLACKWELL_FP4_MMA)
    return 1;
#else
    return 0;
#endif
}

extern "C" int hanzo_blackwell_fp4_ternary_compiled_for_cc(int cc) {
#if defined(HANZO_HAS_BLACKWELL_FP4_MMA)
    if (cc == 1200) {
#if defined(HANZO_HAS_BLACKWELL_FP4_SM120A) || !defined(HANZO_HAS_BLACKWELL_FP4_SM121A)
        return 1;
#else
        return 0;
#endif
    }
    if (cc == 1210) {
#if defined(HANZO_HAS_BLACKWELL_FP4_SM121A) || !defined(HANZO_HAS_BLACKWELL_FP4_SM120A)
        return 1;
#else
        return 0;
#endif
    }
    return 0;
#else
    (void)cc;
    return 0;
#endif
}

extern "C" size_t hanzo_blackwell_fp4_ternary_scratch_bytes(int64_t m, int64_t k) {
    const size_t afp4 = hanzo_blackwell_fp4::align256((size_t)m * (size_t)(k / 2));
    const size_t sa   = hanzo_blackwell_fp4::align256((size_t)m * (size_t)(k / 16));
    return afp4 + sa;
}

extern "C" void launch_blackwell_fp4_pq2_0(
    const void* w_pq2,
    const float* a_f32,
    void* scratch,
    float* dst_f32,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream
) {
#if defined(HANZO_HAS_BLACKWELL_FP4_MMA)
    hanzo_blackwell_fp4::launch_impl<false>(w_pq2, a_f32, scratch, dst_f32, m, n, k, stream);
#else
    (void)w_pq2; (void)a_f32; (void)scratch; (void)dst_f32;
    (void)m; (void)n; (void)k; (void)stream;
#endif
}

extern "C" void launch_blackwell_fp4_ptq1_0(
    const void* w_ptq1,
    const float* a_f32,
    void* scratch,
    float* dst_f32,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream
) {
#if defined(HANZO_HAS_BLACKWELL_FP4_MMA)
    hanzo_blackwell_fp4::launch_impl<true>(w_ptq1, a_f32, scratch, dst_f32, m, n, k, stream);
#else
    (void)w_ptq1; (void)a_f32; (void)scratch; (void)dst_f32;
    (void)m; (void)n; (void)k; (void)stream;
#endif
}
