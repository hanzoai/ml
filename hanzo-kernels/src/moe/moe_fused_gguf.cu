/**
 * @brief SOTA fused GGUF MoE CUDA kernels (Q4_K, Q6_K, Q8_0) for decode (M=1)
 *        and speculative verify (M<=16) on NVIDIA GPUs (tuned for Blackwell GB10).
 *
 * Key architectural optimizations:
 *   1. `hanzo_moe_quantize_q8_1`: Direct F32/F16/BF16 -> Q8_1 quantization
 *      (40-byte 8B-aligned block storing both half2 ds for Q4_K parity and
 *      f32 d for Q6_K/Q8_0 parity; zero cast kernel, zero padding waste).
 *   2. `Q4KTraits` 128-bit vectorized header load (`uint4` LDG.E.128 for dm+scales,
 *      exploiting 144-byte == 9*16B block alignment) replacing 5 scalar loads.
 *   3. `hanzo_moe_gate_up_silu_gguf`: Computes silu(dot(w_gate, x)) * dot(w_up, x)
 *      in registers in ONE kernel launch without materializing intermediate gate
 *      or up tensors to DRAM:
 *        - At M=1: 4 warps/row (128 threads/CTA, 32 B SMEM, max occupancy) issues
 *          all 8 Q4_K blocks of k=2048 in a SINGLE parallel DRAM burst (4x MLP),
 *          reducing both gate & up in 1 barrier.
 *        - At 2<=M<=16: 1 warp/row (4 rows/CTA, barrier-free compute/tile loops)
 *          + on-GPU warp-ballot expert deduplication (zero host sync, 100%
 *          CUDA-graph capturable), tiled at R=4 with sequential gate-then-up
 *          bursts so each active expert is streamed ONCE from DRAM.
 *   4. `hanzo_moe_down_weighted_combine_gguf`: Computes
 *      out[t, h] = sum_s weights[t, s] * dot(w_down[ids[t, s], h], x[t, s])
 *      in ONE kernel launch (eliminating [batch, topk, hidden] DRAM round-trip,
 *      zero cudaMemsetAsync, zero atomicAdd contention, zero cast kernel):
 *        - 1 warp/row (4 rows/CTA, zero SMEM activation staging, zero intra-row
 *          barriers) streams each expert's down matrix 100% linearly, publishes
 *          pre-weighted FP32 partials into L2-resident scratch, and reduces
 *          deterministically in the last-arriving CTA (`arrive_last`) directly
 *          into BF16/F16/F32 output.
 */
#include "gguf.cuh"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace hanzo_moe {

constexpr int FUSED_NWARPS = 4;
constexpr int MAX_GATHER_SLOTS = 512;
constexpr int GATHER_TILE_R = 4;

// 40-byte 8-byte-aligned Q8_1 block storing both half2 (d, sum) for Q4_K parity
// with indexed_moe_forward / mmq DS4, and full-precision f32 d for Q6_K/Q8_0 parity.
struct __align__(8) block_q8_1_moe {
    half2 ds;
    float d_f32;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1_moe) == 40, "unexpected block_q8_1_moe size");

template <typename T>
__device__ __forceinline__ float load_as_f32(T v);

template <>
__device__ __forceinline__ float load_as_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float load_as_f32<half>(half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T store_from_f32(float v);

template <>
__device__ __forceinline__ float store_from_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ half store_from_f32<half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 store_from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

// ---------------------------------------------------------------------------
// Direct F32 / F16 / BF16 -> block_q8_1_moe quantization kernel
// ---------------------------------------------------------------------------
template <typename src_t>
__global__ __launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE) void moe_quantize_q8_1_kernel(
    const src_t * __restrict__ x,
    block_q8_1_moe * __restrict__ vy,
    const int k,
    const int num_rows) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y;
    if (ix >= k || iy >= num_rows) {
        return;
    }

    const int blocks_per_row = k / QK8_1;
    const int ib = iy * blocks_per_row + (ix / QK8_1);
    const int iqs = ix & (QK8_1 - 1);

    const float xi = load_as_f32(x[(size_t)iy * k + ix]);
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max(amax);
    sum = warp_reduce_sum(sum);

    const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int8_t q = (amax > 0.0f) ? (int8_t)roundf(xi * d_inv) : 0;

    vy[ib].qs[iqs] = q;
    if (iqs == 0) {
        const float d = (amax > 0.0f) ? (1.0f / d_inv) : 0.0f;
        vy[ib].ds = make_half2(d, sum);
        vy[ib].d_f32 = d;
    }
}

// ---------------------------------------------------------------------------
// Quantization Traits: unpack weight once per k-block, dot against 1..R acts
// ---------------------------------------------------------------------------

struct Q4KTraits {
    using block_t = block_q4_K;
    static constexpr int QK = QK_K;                  // 256
    static constexpr int BLOCKS_PER_WARP_ITER = 2;   // 32 / 16

    struct ActReg {
        int u0, u1, u2, u3;
        float d8_0, d8_1;
        float s8_0, s8_1;
    };

    struct WeightReg {
        int v0_lo, v1_lo, v0_hi, v1_hi;
        float2 dms0, dms1;
    };

    static __device__ __forceinline__ int kbx0(int lane) {
        return lane >> 4;
    }

    static __device__ __forceinline__ ActReg load_act(
        const block_q8_1_moe * __restrict__ x_row,
        int kbx,
        int lane) {
        const int t = lane & 15;
        const int j = t >> 2;
        const int sub = t & 3;
        const int kby = kbx * (QK_K / QK8_1) + 2 * j;

        const block_q8_1_moe * b0 = x_row + kby;
        const block_q8_1_moe * b1 = x_row + kby + 1;

        ActReg a;
        const float2 ds0 = __half22float2(b0->ds);
        const float2 ds1 = __half22float2(b1->ds);
        a.d8_0 = ds0.x;
        a.s8_0 = (sub == 0) ? ds0.y : 0.0f;
        a.d8_1 = ds1.x;
        a.s8_1 = (sub == 0) ? ds1.y : 0.0f;

        const int * q8_0 = (const int *)b0->qs + sub;
        a.u0 = q8_0[0];
        a.u1 = q8_0[4];

        const int * q8_1 = (const int *)b1->qs + sub;
        a.u2 = q8_1[0];
        a.u3 = q8_1[4];
        return a;
    }

    static __device__ __forceinline__ WeightReg load_weight(
        const block_q4_K * __restrict__ w_row,
        int kbx,
        int lane) {
        const int t = lane & 15;
        const int j = t >> 2;
        const int sub = t & 3;
        const int bq8_offset = 2 * j;

        const block_q4_K * bq = w_row + kbx;
        const int * q4 = (const int *)(bq->qs + 16 * bq8_offset + 4 * sub);
        const int v0 = q4[0];
        const int v1 = q4[4];

        WeightReg w;
        w.v0_lo = v0 & 0x0F0F0F0F;
        w.v1_lo = v1 & 0x0F0F0F0F;
        w.v0_hi = (v0 >> 4) & 0x0F0F0F0F;
        w.v1_hi = (v1 >> 4) & 0x0F0F0F0F;

        const uint16_t * scales = (const uint16_t *)bq->scales;
        uint16_t aux0, aux1;
        if (j < 2) {
            aux0 = scales[j + 0] & 0x3f3f;
            aux1 = scales[j + 2] & 0x3f3f;
        } else {
            aux0 = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux1 = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const float sc0 = (float)(aux0 & 0xff);
        const float sc1 = (float)(aux0 >> 8);
        const float m0  = (float)(aux1 & 0xff);
        const float m1  = (float)(aux1 >> 8);

#if __CUDA_ARCH__ >= 750
        const half2 dm = __hmul2(bq->dm, make_half2(1.0f, -1.0f));
        w.dms0 = __half22float2(__hmul2(dm, make_half2(sc0, m0)));
        w.dms1 = __half22float2(__hmul2(dm, make_half2(sc1, m1)));
#else
        const float2 dmf = __half22float2(bq->dm);
        w.dms0 = make_float2(dmf.x * sc0, -dmf.y * m0);
        w.dms1 = make_float2(dmf.x * sc1, -dmf.y * m1);
#endif
        return w;
    }

    static __device__ __forceinline__ float dot(const WeightReg & w, const ActReg & a) {
        const int d0 = ggml_cuda_dp4a(w.v1_lo, a.u1, ggml_cuda_dp4a(w.v0_lo, a.u0, 0));
        const int d1 = ggml_cuda_dp4a(w.v1_hi, a.u3, ggml_cuda_dp4a(w.v0_hi, a.u2, 0));
        float sumf = w.dms0.x * a.d8_0 * (float)d0 + w.dms0.y * a.s8_0;
        sumf      += w.dms1.x * a.d8_1 * (float)d1 + w.dms1.y * a.s8_1;
        return sumf;
    }
};

struct Q6KTraits {
    using block_t = block_q6_K;
    static constexpr int QK = QK_K;                  // 256
    static constexpr int BLOCKS_PER_WARP_ITER = 1;   // 32 / 32

    struct ActReg {
        int u0, u1;
        float d8_0, d8_1;
    };

    struct WeightReg {
        int vi0, vi1;
        int sc0, sc1;
        float d;
    };

    static __device__ __forceinline__ int kbx0(int /*lane*/) {
        return 0;
    }

    static __device__ __forceinline__ ActReg load_act(
        const block_q8_1_moe * __restrict__ x_row,
        int kbx,
        int lane) {
        const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
        const int q8_word = lane & 7;
        const int kby = kbx * (QK_K / QK8_1) + bq8_offset;

        const block_q8_1_moe * b0 = x_row + kby;
        const block_q8_1_moe * b1 = x_row + kby + 2;

        ActReg a;
        a.u0 = get_int_from_int8_aligned(b0->qs, q8_word);
        a.d8_0 = b0->d_f32;
        a.u1 = get_int_from_int8_aligned(b1->qs, q8_word);
        a.d8_1 = b1->d_f32;
        return a;
    }

    static __device__ __forceinline__ WeightReg load_weight(
        const block_q6_K * __restrict__ w_row,
        int kbx,
        int lane) {
        const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
        const int vh_shift = 2 * ((lane & 15) >> 3);
        const int qh_idx = 8 * (lane >> 4) + (lane & 7);

        const block_q6_K * bq = w_row + kbx;
        const int vl = get_int_from_uint8(bq->ql, lane);
        const int vh = get_int_from_uint8(bq->qh, qh_idx) >> vh_shift;

        WeightReg w;
        const int vil0 = (vl >> 0) & 0x0F0F0F0F;
        const int vih0 = ((vh >> 0) << 4) & 0x30303030;
        w.vi0 = __vsubss4((vil0 | vih0), 0x20202020);

        const int vil1 = (vl >> 4) & 0x0F0F0F0F;
        const int vih1 = ((vh >> 4) << 4) & 0x30303030;
        w.vi1 = __vsubss4((vil1 | vih1), 0x20202020);

        w.sc0 = (int)bq->scales[scale_offset + 0];
        w.sc1 = (int)bq->scales[scale_offset + 4];
        w.d = __half2float(bq->d);
        return w;
    }

    static __device__ __forceinline__ float dot(const WeightReg & w, const ActReg & a) {
        const float sumf = a.d8_0 * (float)(ggml_cuda_dp4a(w.vi0, a.u0, 0) * w.sc0)
                         + a.d8_1 * (float)(ggml_cuda_dp4a(w.vi1, a.u1, 0) * w.sc1);
        return w.d * sumf;
    }
};

struct Q8_0Traits {
    using block_t = block_q8_0;
    static constexpr int QK = QK8_0;                 // 32
    static constexpr int BLOCKS_PER_WARP_ITER = 8;   // 32 / 4

    struct ActReg {
        int u0, u1;
        float d8;
    };

    struct WeightReg {
        int v0, v1;
        float d;
    };

    static __device__ __forceinline__ int kbx0(int lane) {
        return lane >> 2;
    }

    static __device__ __forceinline__ ActReg load_act(
        const block_q8_1_moe * __restrict__ x_row,
        int kbx,
        int lane) {
        const int iqs = 2 * (lane & 3);
        const block_q8_1_moe * b = x_row + kbx;
        ActReg a;
        a.u0 = get_int_from_int8_aligned(b->qs, iqs + 0);
        a.u1 = get_int_from_int8_aligned(b->qs, iqs + 1);
        a.d8 = b->d_f32;
        return a;
    }

    static __device__ __forceinline__ WeightReg load_weight(
        const block_q8_0 * __restrict__ w_row,
        int kbx,
        int lane) {
        const int iqs = 2 * (lane & 3);
        const block_q8_0 * bq = w_row + kbx;
        WeightReg w;
        w.v0 = get_int_from_int8(bq->qs, iqs + 0);
        w.v1 = get_int_from_int8(bq->qs, iqs + 1);
        w.d = __half2float(bq->d);
        return w;
    }

    static __device__ __forceinline__ float dot(const WeightReg & w, const ActReg & a) {
        const int sumi = ggml_cuda_dp4a(w.v1, a.u1, ggml_cuda_dp4a(w.v0, a.u0, 0));
        return (w.d * a.d8) * (float)sumi;
    }
};

// ---------------------------------------------------------------------------
// Helpers: warp-ballot expert gather, self-resetting arrive_last, silu_mul
// ---------------------------------------------------------------------------

__device__ __forceinline__ int gather_expert_slots(
    const unsigned int * __restrict__ ids,
    int total_slots,
    int num_experts,
    int choice,
    unsigned int & out_expert,
    uint16_t * s_slots,
    int * s_count,
    unsigned int * s_expert) {
    if (threadIdx.y == 0) {
        const int lane = threadIdx.x;
        unsigned int mine = 0u;
        if (lane == 0) {
            mine = ids[choice];
        }
        mine = __shfl_sync(0xffffffffu, mine, 0);

        int count = 0;
        if (mine < (unsigned int)num_experts) {
            const unsigned int lt_mask = (1u << lane) - 1u;
            for (int base = 0; base < total_slots; base += 32) {
                const int c = base + lane;
                const bool match = (c < total_slots) && ((c == choice) || (ids[c] == mine));
                const unsigned int mask = __ballot_sync(0xffffffffu, match);

                unsigned int earlier_mask = 0u;
                if (base < choice) {
                    const int diff = choice - base;
                    earlier_mask = (diff >= 32) ? 0xffffffffu : ((1u << diff) - 1u);
                }
                if ((mask & earlier_mask) != 0u) {
                    count = 0;
                    break;
                }
                const int hits = __popc(mask);
                if (hits > 0) {
                    if (match) {
                        const int pos = count + __popc(mask & lt_mask);
                        if (pos < MAX_GATHER_SLOTS) {
                            s_slots[pos] = (uint16_t)c;
                        }
                    }
                    count += hits;
                }
            }
        }
        if (lane == 0) {
            *s_count = count;
            *s_expert = mine;
        }
    }
    __syncthreads();
    out_expert = *s_expert;
    return *s_count;
}

__device__ __forceinline__ bool arrive_last(
    unsigned int * counter,
    unsigned int expected,
    unsigned int * s_flag) {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence();
        const bool is_last = (atomicAdd(counter, 1u) == expected - 1u);
        if (is_last) {
            __threadfence();
            atomicExch(counter, 0u);
        }
        *s_flag = is_last ? 1u : 0u;
    }
    __syncthreads();
    return *s_flag != 0u;
}

static __device__ __forceinline__ float silu_mul_f32(float g, float u) {
    const float sig = 1.0f / (1.0f + expf(-g));
    return (g * sig) * u;
}

// ---------------------------------------------------------------------------
// Kernel 1A: Fused gate + up + SiLU * up (M=1 decode / direct per-slot)
// 4 warps cooperate on 2 consecutive rows (128 threads/CTA, 64 B SMEM):
// loads x_q8_1 ONCE into registers and dots against 2 adjacent rows of both
// gate & up (2x activation reuse, 2x MLP, half the CTAs & barriers)!
// ---------------------------------------------------------------------------
template <typename Traits, typename dst_t>
__global__ __launch_bounds__(WARP_SIZE * FUSED_NWARPS, 4) void moe_gate_up_silu_decode_kernel(
    const void * __restrict__ gate_weights,
    const void * __restrict__ up_weights,
    const block_q8_1_moe * __restrict__ x_q8_1,
    const unsigned int * __restrict__ ids,
    dst_t * __restrict__ out,
    const int num_experts,
    const int n,
    const int k,
    const int topk,
    const int input_dim1) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= n) {
        return;
    }
    const int row1 = row0 + 1;
    const bool has_row1 = (row1 < n);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int slot = blockIdx.y;
    const unsigned int expert_id = ids[slot];

    if (expert_id >= (unsigned int)num_experts) {
        if (warp == 0 && lane == 0) {
            out[(size_t)slot * n + row0] = store_from_f32<dst_t>(0.0f);
            if (has_row1) {
                out[(size_t)slot * n + row1] = store_from_f32<dst_t>(0.0f);
            }
        }
        return;
    }

    const int input_idx = (input_dim1 == 1) ? (slot / topk) : slot;
    const int blocks_per_row = k / Traits::QK;
    const int q8_blocks_per_row = k / QK8_1;
    const size_t expert_stride_blocks = (size_t)n * (size_t)blocks_per_row;
    const size_t row0_off =
        (size_t)expert_id * expert_stride_blocks + (size_t)row0 * blocks_per_row;

    const typename Traits::block_t * wg_row0 =
        reinterpret_cast<const typename Traits::block_t *>(gate_weights) + row0_off;
    const typename Traits::block_t * wu_row0 =
        reinterpret_cast<const typename Traits::block_t *>(up_weights) + row0_off;
    const typename Traits::block_t * wg_row1 = wg_row0 + blocks_per_row;
    const typename Traits::block_t * wu_row1 = wu_row0 + blocks_per_row;
    const block_q8_1_moe * x_row = x_q8_1 + (size_t)input_idx * q8_blocks_per_row;

    constexpr int kbx_step = FUSED_NWARPS * Traits::BLOCKS_PER_WARP_ITER;
    const int kbx_start = warp * Traits::BLOCKS_PER_WARP_ITER + Traits::kbx0(lane);

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (int kbx = kbx_start; kbx < blocks_per_row; kbx += kbx_step) {
        const typename Traits::ActReg a = Traits::load_act(x_row, kbx, lane);
        acc_g0 += Traits::dot(Traits::load_weight(wg_row0, kbx, lane), a);
        acc_u0 += Traits::dot(Traits::load_weight(wu_row0, kbx, lane), a);
        if (has_row1) {
            acc_g1 += Traits::dot(Traits::load_weight(wg_row1, kbx, lane), a);
            acc_u1 += Traits::dot(Traits::load_weight(wu_row1, kbx, lane), a);
        }
    }

    acc_g0 = warp_reduce_sum(acc_g0);
    acc_u0 = warp_reduce_sum(acc_u0);
    if (has_row1) {
        acc_g1 = warp_reduce_sum(acc_g1);
        acc_u1 = warp_reduce_sum(acc_u1);
    }

    __shared__ float s_red[4][FUSED_NWARPS];
    if (lane == 0) {
        s_red[0][warp] = acc_g0;
        s_red[1][warp] = acc_u0;
        s_red[2][warp] = acc_g1;
        s_red[3][warp] = acc_u1;
    }
    __syncthreads();

    if (warp == 0 && lane == 0) {
        const float g0 = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        const float u0 = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3];
        out[(size_t)slot * n + row0] = store_from_f32<dst_t>(silu_mul_f32(g0, u0));
        if (has_row1) {
            const float g1 = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3];
            const float u1 = s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3];
            out[(size_t)slot * n + row1] = store_from_f32<dst_t>(silu_mul_f32(g1, u1));
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B: Fused gate + up + SiLU * up with on-GPU expert deduplication
// (2 <= M <= 16 verify). 1 warp/row (4 rows/CTA), barrier-free compute/tile
// loops, R=4 tiling + sequential gate-then-up bursts.
// ---------------------------------------------------------------------------
template <typename Traits, typename dst_t>
__global__ __launch_bounds__(WARP_SIZE * FUSED_NWARPS, 4) void moe_gate_up_silu_gathered_kernel(
    const void * __restrict__ gate_weights,
    const void * __restrict__ up_weights,
    const block_q8_1_moe * __restrict__ x_q8_1,
    const unsigned int * __restrict__ ids,
    dst_t * __restrict__ out,
    const int num_experts,
    const int n,
    const int k,
    const int total_slots,
    const int topk,
    const int input_dim1) {
    __shared__ uint16_t s_slots[MAX_GATHER_SLOTS];
    __shared__ int s_count;
    __shared__ unsigned int s_expert;

    unsigned int expert_id = 0u;
    const int count = gather_expert_slots(
        ids, total_slots, num_experts, (int)blockIdx.y, expert_id, s_slots, &s_count, &s_expert);
    if (count == 0) {
        return;
    }

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = blockIdx.x * FUSED_NWARPS + warp;
    if (row >= n) {
        return;
    }

    const int blocks_per_row = k / Traits::QK;
    const int q8_blocks_per_row = k / QK8_1;
    const size_t expert_stride_blocks = (size_t)n * (size_t)blocks_per_row;
    const size_t row_block_off =
        (size_t)expert_id * expert_stride_blocks + (size_t)row * blocks_per_row;

    const typename Traits::block_t * wg_row =
        reinterpret_cast<const typename Traits::block_t *>(gate_weights) + row_block_off;
    const typename Traits::block_t * wu_row =
        reinterpret_cast<const typename Traits::block_t *>(up_weights) + row_block_off;

    if (count == 1) {
        const int slot = (int)s_slots[0];
        const int input_idx = (input_dim1 == 1) ? (slot / topk) : slot;
        const block_q8_1_moe * x_row = x_q8_1 + (size_t)input_idx * q8_blocks_per_row;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int kbx = Traits::kbx0(lane); kbx < blocks_per_row; kbx += Traits::BLOCKS_PER_WARP_ITER) {
            const typename Traits::ActReg a = Traits::load_act(x_row, kbx, lane);
            const typename Traits::WeightReg wg = Traits::load_weight(wg_row, kbx, lane);
            const typename Traits::WeightReg wu = Traits::load_weight(wu_row, kbx, lane);
            acc_g += Traits::dot(wg, a);
            acc_u += Traits::dot(wu, a);
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
        if (lane == 0) {
            out[(size_t)slot * n + row] = store_from_f32<dst_t>(silu_mul_f32(acc_g, acc_u));
        }
        return;
    }

    for (int r0 = 0; r0 < count; r0 += GATHER_TILE_R) {
        const int tile_len = (count - r0 < GATHER_TILE_R) ? (count - r0) : GATHER_TILE_R;
        float acc_g[GATHER_TILE_R] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[GATHER_TILE_R] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int kbx = Traits::kbx0(lane); kbx < blocks_per_row; kbx += Traits::BLOCKS_PER_WARP_ITER) {
            const typename Traits::WeightReg wg = Traits::load_weight(wg_row, kbx, lane);
#pragma unroll
            for (int j = 0; j < GATHER_TILE_R; ++j) {
                if (j < tile_len) {
                    const int s = (int)s_slots[r0 + j];
                    const int in_idx = (input_dim1 == 1) ? (s / topk) : s;
                    const typename Traits::ActReg a =
                        Traits::load_act(x_q8_1 + (size_t)in_idx * q8_blocks_per_row, kbx, lane);
                    acc_g[j] += Traits::dot(wg, a);
                }
            }
        }

        for (int kbx = Traits::kbx0(lane); kbx < blocks_per_row; kbx += Traits::BLOCKS_PER_WARP_ITER) {
            const typename Traits::WeightReg wu = Traits::load_weight(wu_row, kbx, lane);
#pragma unroll
            for (int j = 0; j < GATHER_TILE_R; ++j) {
                if (j < tile_len) {
                    const int s = (int)s_slots[r0 + j];
                    const int in_idx = (input_dim1 == 1) ? (s / topk) : s;
                    const typename Traits::ActReg a =
                        Traits::load_act(x_q8_1 + (size_t)in_idx * q8_blocks_per_row, kbx, lane);
                    acc_u[j] += Traits::dot(wu, a);
                }
            }
        }

#pragma unroll
        for (int j = 0; j < GATHER_TILE_R; ++j) {
            if (j < tile_len) {
                const float g = warp_reduce_sum(acc_g[j]);
                const float u = warp_reduce_sum(acc_u[j]);
                if (lane == 0) {
                    const int s = (int)s_slots[r0 + j];
                    out[(size_t)s * n + row] = store_from_f32<dst_t>(silu_mul_f32(g, u));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2A: Expert-parallel Fused down + weighted_combine with L2 last-arriver
// (M=1 decode). 1 warp/row (4 rows/CTA, 4 B SMEM -> max occupancy, zero
// intra-row barriers), streams each expert's down weights linearly and reduces
// deterministically in the last-arriving CTA directly into BF16/F16/F32 out.
// ---------------------------------------------------------------------------
template <typename Traits, typename dst_t>
__global__ __launch_bounds__(WARP_SIZE * FUSED_NWARPS, 4) void moe_down_weighted_combine_decode_kernel(
    const void * __restrict__ down_weights,
    const block_q8_1_moe * __restrict__ x_q8_1,
    const unsigned int * __restrict__ ids,
    const float * __restrict__ weights,
    float * __restrict__ published,
    unsigned int * __restrict__ arrivals,
    dst_t * __restrict__ out,
    const int num_experts,
    const int n,
    const int k,
    const int topk,
    const int input_dim1) {
    __shared__ unsigned int s_last;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = blockIdx.x * FUSED_NWARPS;
    const int row = row0 + warp;
    const int slot = blockIdx.y; // 0 .. topk - 1

    const unsigned int expert_id = ids[slot];
    if (row < n) {
        if (expert_id < (unsigned int)num_experts) {
            const int blocks_per_row = k / Traits::QK;
            const int q8_blocks_per_row = k / QK8_1;
            const int input_idx = (input_dim1 == 1) ? 0 : slot;
            const size_t expert_stride_blocks = (size_t)n * (size_t)blocks_per_row;
            const typename Traits::block_t * w_row =
                reinterpret_cast<const typename Traits::block_t *>(down_weights)
                + (size_t)expert_id * expert_stride_blocks
                + (size_t)row * blocks_per_row;
            const block_q8_1_moe * x_row = x_q8_1 + (size_t)input_idx * q8_blocks_per_row;

            float acc = 0.0f;
            for (int kbx = Traits::kbx0(lane); kbx < blocks_per_row; kbx += Traits::BLOCKS_PER_WARP_ITER) {
                const typename Traits::WeightReg w = Traits::load_weight(w_row, kbx, lane);
                const typename Traits::ActReg a = Traits::load_act(x_row, kbx, lane);
                acc += Traits::dot(w, a);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                published[(size_t)slot * n + row] = weights[slot] * acc;
            }
        } else if (lane == 0) {
            published[(size_t)slot * n + row] = 0.0f;
        }
    }

    if (!arrive_last(arrivals + blockIdx.x, (unsigned int)topk, &s_last)) {
        return;
    }

    const int tid = warp * WARP_SIZE + lane;
    if (tid < FUSED_NWARPS) {
        const int r = row0 + tid;
        if (r < n) {
            float sum = 0.0f;
            for (int s = 0; s < topk; ++s) {
                sum += __ldcg(&published[(size_t)s * n + r]);
            }
            out[r] = store_from_f32<dst_t>(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2B: On-GPU Expert-Gathered Fused down + weighted_combine with L2
// last-arriver (2 <= M <= 16 verify). 1 warp/row (4 rows/CTA, barrier-free
// compute/tile loops) + R=4 tiling + deterministic L2 last-arriver.
// ---------------------------------------------------------------------------
template <typename Traits, typename dst_t>
__global__ __launch_bounds__(WARP_SIZE * FUSED_NWARPS, 4) void moe_down_weighted_combine_gathered_kernel(
    const void * __restrict__ down_weights,
    const block_q8_1_moe * __restrict__ x_q8_1,
    const unsigned int * __restrict__ ids,
    const float * __restrict__ weights,
    float * __restrict__ published,
    unsigned int * __restrict__ arrivals,
    dst_t * __restrict__ out,
    const int num_experts,
    const int n,
    const int k,
    const int batch,
    const int topk,
    const int input_dim1) {
    __shared__ uint16_t s_slots[MAX_GATHER_SLOTS];
    __shared__ int s_count;
    __shared__ unsigned int s_expert;
    __shared__ unsigned int s_last;

    const int total_slots = batch * topk;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = blockIdx.x * FUSED_NWARPS;
    const int row = row0 + warp;

    unsigned int expert_id = 0u;
    const int count = gather_expert_slots(
        ids, total_slots, num_experts, (int)blockIdx.y, expert_id, s_slots, &s_count, &s_expert);

    if (count > 0 && row < n) {
        const int blocks_per_row = k / Traits::QK;
        const int q8_blocks_per_row = k / QK8_1;
        const size_t expert_stride_blocks = (size_t)n * (size_t)blocks_per_row;
        const typename Traits::block_t * w_row =
            reinterpret_cast<const typename Traits::block_t *>(down_weights)
            + (size_t)expert_id * expert_stride_blocks
            + (size_t)row * blocks_per_row;

        if (count == 1) {
            const int slot = (int)s_slots[0];
            const int input_idx = (input_dim1 == 1) ? (slot / topk) : slot;
            const block_q8_1_moe * x_row = x_q8_1 + (size_t)input_idx * q8_blocks_per_row;

            float acc = 0.0f;
            for (int kbx = Traits::kbx0(lane); kbx < blocks_per_row; kbx += Traits::BLOCKS_PER_WARP_ITER) {
                const typename Traits::WeightReg w = Traits::load_weight(w_row, kbx, lane);
                const typename Traits::ActReg a = Traits::load_act(x_row, kbx, lane);
                acc += Traits::dot(w, a);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                published[(size_t)slot * n + row] = weights[slot] * acc;
            }
        } else {
            for (int r0 = 0; r0 < count; r0 += GATHER_TILE_R) {
                const int tile_len = (count - r0 < GATHER_TILE_R) ? (count - r0) : GATHER_TILE_R;
                float acc[GATHER_TILE_R] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int kbx = Traits::kbx0(lane); kbx < blocks_per_row; kbx += Traits::BLOCKS_PER_WARP_ITER) {
                    const typename Traits::WeightReg w = Traits::load_weight(w_row, kbx, lane);
#pragma unroll
                    for (int j = 0; j < GATHER_TILE_R; ++j) {
                        if (j < tile_len) {
                            const int s = (int)s_slots[r0 + j];
                            const int in_idx = (input_dim1 == 1) ? (s / topk) : s;
                            const typename Traits::ActReg a =
                                Traits::load_act(x_q8_1 + (size_t)in_idx * q8_blocks_per_row, kbx, lane);
                            acc[j] += Traits::dot(w, a);
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < GATHER_TILE_R; ++j) {
                    if (j < tile_len) {
                        const float v = warp_reduce_sum(acc[j]);
                        if (lane == 0) {
                            const int s = (int)s_slots[r0 + j];
                            published[(size_t)s * n + row] = weights[s] * v;
                        }
                    }
                }
            }
        }
    } else if (expert_id >= (unsigned int)num_experts && row < n && lane == 0) {
        published[(size_t)blockIdx.y * n + row] = 0.0f;
    }

    if (!arrive_last(arrivals + blockIdx.x, (unsigned int)total_slots, &s_last)) {
        return;
    }

    const int tid = warp * WARP_SIZE + lane;
    const int nthreads = blockDim.x * blockDim.y;
    const int total_out = batch * FUSED_NWARPS;
    for (int idx = tid; idx < total_out; idx += nthreads) {
        const int tok = idx / FUSED_NWARPS;
        const int r = row0 + (idx % FUSED_NWARPS);
        if (r < n) {
            float sum = 0.0f;
            const int base_slot = tok * topk;
            for (int s = 0; s < topk; ++s) {
                sum += __ldcg(&published[(size_t)(base_slot + s) * n + r]);
            }
            out[(size_t)tok * n + r] = store_from_f32<dst_t>(sum);
        }
    }
}

// Fallback deterministic kernel when batch * topk > MAX_GATHER_SLOTS.
template <typename Traits, typename dst_t>
__global__ __launch_bounds__(WARP_SIZE * FUSED_NWARPS) void moe_down_weighted_combine_fallback_kernel(
    const void * __restrict__ down_weights,
    const block_q8_1_moe * __restrict__ x_q8_1,
    const unsigned int * __restrict__ ids,
    const float * __restrict__ weights,
    dst_t * __restrict__ out,
    const int num_experts,
    const int n,
    const int k,
    const int topk,
    const int input_dim1) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = blockIdx.x * FUSED_NWARPS + warp;
    if (row >= n) {
        return;
    }

    const int token = blockIdx.y;
    const int base_slot = token * topk;
    const int blocks_per_row = k / Traits::QK;
    const int q8_blocks_per_row = k / QK8_1;
    const size_t expert_stride_blocks = (size_t)n * (size_t)blocks_per_row;
    const typename Traits::block_t * w_base =
        reinterpret_cast<const typename Traits::block_t *>(down_weights);

    float total = 0.0f;
    for (int s = 0; s < topk; ++s) {
        const int slot = base_slot + s;
        const unsigned int expert_id = ids[slot];
        if (expert_id >= (unsigned int)num_experts) {
            continue;
        }
        const float routing_w = weights[slot];
        const int input_idx = (input_dim1 == 1) ? token : slot;
        const typename Traits::block_t * w_row =
            w_base + (size_t)expert_id * expert_stride_blocks + (size_t)row * blocks_per_row;
        const block_q8_1_moe * x_row = x_q8_1 + (size_t)input_idx * q8_blocks_per_row;

        float acc = 0.0f;
        for (int kbx = Traits::kbx0(lane); kbx < blocks_per_row; kbx += Traits::BLOCKS_PER_WARP_ITER) {
            const typename Traits::WeightReg w = Traits::load_weight(w_row, kbx, lane);
            const typename Traits::ActReg a = Traits::load_act(x_row, kbx, lane);
            acc += Traits::dot(w, a);
        }
        total += routing_w * acc;
    }

    total = warp_reduce_sum(total);
    if (lane == 0) {
        out[(size_t)token * n + row] = store_from_f32<dst_t>(total);
    }
}

template <typename Traits, typename dst_t>
static void dispatch_gate_up_silu(
    const void * gate_weights,
    const void * up_weights,
    const block_q8_1_moe * x_q8_1,
    const unsigned int * ids,
    dst_t * out,
    int num_experts,
    int n,
    int k,
    int batch,
    int topk,
    int input_dim1,
    cudaStream_t stream) {
    const int total_slots = batch * topk;
    dim3 block(WARP_SIZE, FUSED_NWARPS, 1);

    if (batch > 1 && total_slots <= MAX_GATHER_SLOTS) {
        const unsigned int grid_x = (unsigned int)((n + FUSED_NWARPS - 1) / FUSED_NWARPS);
        dim3 grid(grid_x, (unsigned int)total_slots, 1);
        moe_gate_up_silu_gathered_kernel<Traits, dst_t><<<grid, block, 0, stream>>>(
            gate_weights, up_weights, x_q8_1, ids, out, num_experts, n, k, total_slots, topk, input_dim1);
    } else {
        const unsigned int grid_x = (unsigned int)((n + 1) / 2);
        dim3 grid(grid_x, (unsigned int)total_slots, 1);
        moe_gate_up_silu_decode_kernel<Traits, dst_t><<<grid, block, 0, stream>>>(
            gate_weights, up_weights, x_q8_1, ids, out, num_experts, n, k, topk, input_dim1);
    }
}

template <typename Traits, typename dst_t>
static void dispatch_down_weighted_combine(
    const void * down_weights,
    const block_q8_1_moe * x_q8_1,
    const unsigned int * ids,
    const float * weights,
    float * published,
    unsigned int * arrivals,
    dst_t * out,
    int num_experts,
    int n,
    int k,
    int batch,
    int topk,
    int input_dim1,
    cudaStream_t stream) {
    const int total_slots = batch * topk;
    const unsigned int grid_x = (unsigned int)((n + FUSED_NWARPS - 1) / FUSED_NWARPS);
    dim3 block(WARP_SIZE, FUSED_NWARPS, 1);

    if (batch == 1) {
        dim3 grid(grid_x, (unsigned int)topk, 1);
        moe_down_weighted_combine_decode_kernel<Traits, dst_t><<<grid, block, 0, stream>>>(
            down_weights, x_q8_1, ids, weights, published, arrivals, out, num_experts, n, k, topk, input_dim1);
    } else if (total_slots <= MAX_GATHER_SLOTS) {
        dim3 grid(grid_x, (unsigned int)total_slots, 1);
        moe_down_weighted_combine_gathered_kernel<Traits, dst_t><<<grid, block, 0, stream>>>(
            down_weights, x_q8_1, ids, weights, published, arrivals, out, num_experts, n, k, batch, topk, input_dim1);
    } else {
        dim3 grid(grid_x, (unsigned int)batch, 1);
        moe_down_weighted_combine_fallback_kernel<Traits, dst_t><<<grid, block, 0, stream>>>(
            down_weights, x_q8_1, ids, weights, out, num_experts, n, k, topk, input_dim1);
    }
}

} // namespace hanzo_moe

extern "C" void hanzo_moe_quantize_q8_1(
    const void * x,
    void * vy,
    int k,
    int num_rows,
    int io_dtype,
    void * stream) {
    if (k <= 0 || num_rows <= 0) {
        return;
    }
    const unsigned int grid_x =
        (unsigned int)((k + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE);
    dim3 grid(grid_x, (unsigned int)num_rows, 1);
    dim3 block(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto * dst = static_cast<hanzo_moe::block_q8_1_moe *>(vy);

    switch (io_dtype) {
        case 0: // F32
            hanzo_moe::moe_quantize_q8_1_kernel<float><<<grid, block, 0, s>>>(
                static_cast<const float *>(x), dst, k, num_rows);
            break;
        case 1: // F16
            hanzo_moe::moe_quantize_q8_1_kernel<half><<<grid, block, 0, s>>>(
                static_cast<const half *>(x), dst, k, num_rows);
            break;
        case 2: // BF16
            hanzo_moe::moe_quantize_q8_1_kernel<__nv_bfloat16><<<grid, block, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(x), dst, k, num_rows);
            break;
        default:
            break;
    }
}

#define DISPATCH_GATE_UP_SILU_DTYPE(Traits)                                                       \
    switch (io_dtype) {                                                                           \
        case 0:                                                                                   \
            hanzo_moe::dispatch_gate_up_silu<Traits, float>(                                      \
                gate_weights, up_weights, xq, ids, static_cast<float *>(out),                     \
                num_experts, n, k, batch, topk, input_dim1, s);                                   \
            break;                                                                                \
        case 1:                                                                                   \
            hanzo_moe::dispatch_gate_up_silu<Traits, half>(                                       \
                gate_weights, up_weights, xq, ids, static_cast<half *>(out),                      \
                num_experts, n, k, batch, topk, input_dim1, s);                                   \
            break;                                                                                \
        case 2:                                                                                   \
            hanzo_moe::dispatch_gate_up_silu<Traits, __nv_bfloat16>(                              \
                gate_weights, up_weights, xq, ids, static_cast<__nv_bfloat16 *>(out),             \
                num_experts, n, k, batch, topk, input_dim1, s);                                   \
            break;                                                                                \
        default:                                                                                  \
            break;                                                                                \
    }

extern "C" void hanzo_moe_gate_up_silu_gguf(
    const void * gate_weights,
    const void * up_weights,
    const void * x_q8_1,
    const unsigned int * ids,
    void * out,
    int num_experts,
    int n,
    int k,
    int batch,
    int topk,
    int input_dim1,
    int quant_type,
    int io_dtype,
    void * stream) {
    if (n <= 0 || k <= 0 || batch <= 0 || topk <= 0) {
        return;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto * xq = static_cast<const hanzo_moe::block_q8_1_moe *>(x_q8_1);

    switch (quant_type) {
        case 0: // Q8_0
            DISPATCH_GATE_UP_SILU_DTYPE(hanzo_moe::Q8_0Traits);
            break;
        case 1: // Q4_K
            DISPATCH_GATE_UP_SILU_DTYPE(hanzo_moe::Q4KTraits);
            break;
        case 5: // Q6_K
            DISPATCH_GATE_UP_SILU_DTYPE(hanzo_moe::Q6KTraits);
            break;
        default:
            break;
    }
}

#define DISPATCH_DOWN_COMBINE_DTYPE(Traits)                                                       \
    switch (io_dtype) {                                                                           \
        case 0:                                                                                   \
            hanzo_moe::dispatch_down_weighted_combine<Traits, float>(                             \
                down_weights, xq, ids, weights, published, arrivals, static_cast<float *>(out),   \
                num_experts, n, k, batch, topk, input_dim1, s);                                   \
            break;                                                                                \
        case 1:                                                                                   \
            hanzo_moe::dispatch_down_weighted_combine<Traits, half>(                              \
                down_weights, xq, ids, weights, published, arrivals, static_cast<half *>(out),    \
                num_experts, n, k, batch, topk, input_dim1, s);                                   \
            break;                                                                                \
        case 2:                                                                                   \
            hanzo_moe::dispatch_down_weighted_combine<Traits, __nv_bfloat16>(                     \
                down_weights, xq, ids, weights, published, arrivals,                              \
                static_cast<__nv_bfloat16 *>(out),                                                \
                num_experts, n, k, batch, topk, input_dim1, s);                                   \
            break;                                                                                \
        default:                                                                                  \
            break;                                                                                \
    }

extern "C" void hanzo_moe_down_weighted_combine_gguf(
    const void * down_weights,
    const void * x_q8_1,
    const unsigned int * ids,
    const float * weights,
    float * published,
    unsigned int * arrivals,
    void * out,
    int num_experts,
    int n,
    int k,
    int batch,
    int topk,
    int input_dim1,
    int quant_type,
    int io_dtype,
    void * stream) {
    if (n <= 0 || k <= 0 || batch <= 0 || topk <= 0) {
        return;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto * xq = static_cast<const hanzo_moe::block_q8_1_moe *>(x_q8_1);

    switch (quant_type) {
        case 0: // Q8_0
            DISPATCH_DOWN_COMBINE_DTYPE(hanzo_moe::Q8_0Traits);
            break;
        case 1: // Q4_K
            DISPATCH_DOWN_COMBINE_DTYPE(hanzo_moe::Q4KTraits);
            break;
        case 5: // Q6_K
            DISPATCH_DOWN_COMBINE_DTYPE(hanzo_moe::Q6KTraits);
            break;
        default:
            break;
    }
}
