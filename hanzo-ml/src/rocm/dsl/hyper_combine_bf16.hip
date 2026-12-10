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


extern "C" __global__ void __launch_bounds__(256) hyper_combine_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, __hip_bfloat16* buffer_3, const uint32* __restrict__ buffer_4, const info_st* __restrict__ info_ptr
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

const uint32 l_0 = buffer_4[uint32(0)];
const uint32 l_1 = buffer_4[uint32(1)];
const uint32 l_2 = buffer_4[uint32(2)];
const uint32 l_3 = l_0 * l_1;
const uint32 l_4 = l_3 * l_2;
const bool l_5 = idxGlobal < l_4;
if (l_5) {
const uint32 l_6 = idxGlobal % l_2;
const uint32 l_7 = idxGlobal / l_2;
const uint32 l_8 = l_7 / l_1;
const float l_9 = float(l_1);
const float l_10 = float(1.0) / l_9;
const __hip_bfloat16 l_11 = buffer_2[l_7];
const float l_12 = float(l_11);
const float l_13 = l_12 * l_10;
const float l_14 = -l_13;
const float l_15 = exp(l_14);
const float l_16 = float(1.0) + l_15;
const float l_17 = float(2.0) / l_16;
const uint32 l_18 = l_8 * l_2;
const uint32 l_19 = l_18 + l_6;
const __hip_bfloat16 l_20 = buffer_1[l_19];
const float l_21 = float(l_20);
const float l_22 = l_17 * l_21;
const __hip_bfloat16 l_23 = buffer_0[idxGlobal];
const float l_24 = float(l_23);
const float l_25 = l_22 + l_24;
const __hip_bfloat16 l_26 = __hip_bfloat16(l_25);
buffer_3[idxGlobal] = l_26;
}

}
