#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
typedef unsigned int uint;
typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int uint32;
typedef unsigned long long int uint64;
typedef signed char int8;
typedef signed short int16;
typedef signed int int32;
typedef signed long long int int64;

struct info_st {
    uint32 static_meta[8];
};


extern "C" __global__ void __launch_bounds__(256) hyper_split_silu_inj_f_(
    const __hip_bfloat16* __restrict__ buffer_0, __hip_bfloat16* buffer_1, __hip_bfloat16* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
) {
uint3 absoluteIdx = make_uint3(
    blockIdx.x * blockDim.x + threadIdx.x,
    blockIdx.y * blockDim.y + threadIdx.y,
    blockIdx.z * blockDim.z + threadIdx.z
);
uint32 idxGlobal = (
                absoluteIdx.z * gridDim.x * blockDim.x * gridDim.y * blockDim.y)
                + (absoluteIdx.y * gridDim.x * blockDim.x)
                + absoluteIdx.x;
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

const uint32 l_0 = buffer_3[uint32(0)];
const uint32 l_1 = buffer_3[uint32(1)];
const uint32 l_2 = buffer_3[uint32(2)];
const uint32 l_3 = l_1 + l_2;
const uint32 l_4 = l_0 * l_3;
const bool l_5 = idxGlobal < l_4;
if (l_5) {
const uint32 l_6 = idxGlobal / l_3;
const uint32 l_7 = idxGlobal % l_3;
const float l_8 = float(l_2);
const float l_9 = float(1.0) / l_8;
const __hip_bfloat16 l_10 = buffer_0[idxGlobal];
const float l_11 = float(l_10);
const float l_12 = l_11 * l_9;
const float l_13 = -l_12;
const float l_14 = exp(l_13);
const float l_15 = float(1.0) + l_14;
const float l_16 = float(1.0) / l_15;
const bool l_17 = l_7 < l_1;
if (l_17) {
const uint32 l_18 = l_6 * l_1;
const uint32 l_19 = l_18 + l_7;
const float l_20 = l_12 * l_16;
const __hip_bfloat16 l_21 = __hip_bfloat16(l_20);
buffer_1[l_19] = l_21;
} else {
const uint32 l_22 = l_7 - l_1;
const uint32 l_23 = l_6 * l_2;
const uint32 l_24 = l_23 + l_22;
const float l_25 = float(2.0) * l_16;
const __hip_bfloat16 l_26 = __hip_bfloat16(l_25);
buffer_2[l_24] = l_26;
}
}

}
