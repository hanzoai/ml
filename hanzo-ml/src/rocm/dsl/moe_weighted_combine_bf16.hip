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
    uint32 static_meta[10];
};


extern "C" __global__ void __launch_bounds__(256) moe_weighted_combine_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const float* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, __hip_bfloat16* buffer_3, const uint32* __restrict__ buffer_4, const info_st* __restrict__ info_ptr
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

float l_mut_8;
const uint32 l_0 = buffer_4[uint32(0)];
const uint32 l_1 = buffer_4[uint32(1)];
const uint32 l_2 = buffer_4[uint32(2)];
const uint32 l_3 = buffer_4[uint32(3)];
const uint32 l_4 = l_0 * l_2;
const bool l_5 = idxGlobal < l_4;
if (l_5) {
const uint32 l_6 = idxGlobal / l_2;
const uint32 l_7 = idxGlobal % l_2;
l_mut_8 = float(0.0);
const bool l_9 = l_3 != uint32(0);
if (l_9) {
const __hip_bfloat16 l_10 = buffer_2[idxGlobal];
const float l_11 = float(l_10);
l_mut_8 = l_11;
}
const uint32 l_12 = l_6 * l_1;
const uint32 l_13 = l_6 * l_1;
const uint32 l_14 = l_13 * l_2;
const uint32 l_15 = l_14 + l_7;

for (uint32 l_mut_16 = uint32(0); l_mut_16 < l_1; ++l_mut_16) {
const uint32 l_17 = l_12 + l_mut_16;
const float l_18 = buffer_1[l_17];
const uint32 l_19 = l_mut_16 * l_2;
const uint32 l_20 = l_15 + l_19;
const __hip_bfloat16 l_21 = buffer_0[l_20];
const float l_22 = float(l_21);
const float l_23 = l_18 * l_22;
l_mut_8 = l_mut_8 + l_23;
}
const __hip_bfloat16 l_24 = __hip_bfloat16(l_mut_8);
buffer_3[idxGlobal] = l_24;
}

}
