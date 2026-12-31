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


extern "C" __global__ void __launch_bounds__(256) hyper_mean_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, __hip_bfloat16* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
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

float l_mut_10;
const uint32 l_0 = buffer_3[uint32(0)];
const uint32 l_1 = buffer_3[uint32(1)];
const uint32 l_2 = buffer_3[uint32(2)];
const uint32 l_3 = l_0 * l_2;
const bool l_4 = idxGlobal < l_3;
if (l_4) {
const uint32 l_5 = idxGlobal / l_2;
const uint32 l_6 = idxGlobal % l_2;
const uint32 l_7 = l_5 * l_1;
const uint32 l_8 = l_7 * l_2;
const uint32 l_9 = l_8 + l_6;
l_mut_10 = float(0.0);

for (uint32 l_mut_11 = uint32(0); l_mut_11 < l_1; ++l_mut_11) {
const uint32 l_12 = l_mut_11 * l_2;
const uint32 l_13 = l_9 + l_12;
const __hip_bfloat16 l_14 = buffer_1[l_13];
const float l_15 = float(l_14);
const float l_16 = -l_15;
const float l_17 = exp(l_16);
const float l_18 = float(1.0) + l_17;
const float l_19 = float(1.0) / l_18;
const __hip_bfloat16 l_20 = buffer_0[l_13];
const float l_21 = float(l_20);
const float l_22 = l_19 * l_21;
l_mut_10 = l_mut_10 + l_22;
}
const float l_23 = float(l_1);
const float l_24 = l_mut_10 / l_23;
const __hip_bfloat16 l_25 = __hip_bfloat16(l_24);
buffer_2[idxGlobal] = l_25;
}

}
