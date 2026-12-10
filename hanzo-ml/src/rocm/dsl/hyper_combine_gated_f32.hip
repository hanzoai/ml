#include <hip/hip_runtime.h>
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


extern "C" __global__ void __launch_bounds__(256) hyper_combine_gated_f_f32(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, float* buffer_3, const uint32* __restrict__ buffer_4, const info_st* __restrict__ info_ptr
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
const float l_9 = buffer_2[l_7];
const uint32 l_10 = l_8 * l_2;
const uint32 l_11 = l_10 + l_6;
const float l_12 = buffer_1[l_11];
const float l_13 = l_9 * l_12;
const float l_14 = buffer_0[idxGlobal];
const float l_15 = l_13 + l_14;
buffer_3[idxGlobal] = l_15;
}

}
