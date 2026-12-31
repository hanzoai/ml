#include <cuda_runtime.h>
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


extern "C" __global__ void __launch_bounds__(256)moe_bin_scatter (
    const uint32* __restrict__ buffer_0, uint32* buffer_1, uint32* buffer_2, const uint32* __restrict__ buffer_3, const __grid_constant__ info_st info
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
const uint32 l_0 = buffer_3[uint32(0)];
const uint32 l_1 = buffer_3[uint32(1)];
const uint32 l_2 = buffer_3[uint32(2)];
const bool l_3 = idxGlobal < l_0;
if (l_3) {
const uint32 l_4 = buffer_0[idxGlobal];
const bool l_5 = l_4 < l_2;
if (l_5) {
uint32* l_6 = &buffer_1[l_4];
const uint32 l_7 = atomicAdd(l_6, uint32(1));
const uint32 l_8 = idxGlobal / l_1;
const uint32 l_9 = idxGlobal % l_1;
const uint32 l_10 = uint32(2) * l_7;
buffer_2[l_10] = l_9;
const uint32 l_11 = uint32(2) * l_7;
const uint32 l_12 = l_11 + uint32(1);
buffer_2[l_12] = l_8;
}
}

}
