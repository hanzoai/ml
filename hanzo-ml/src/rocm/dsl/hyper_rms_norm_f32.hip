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


extern "C" __global__ void __launch_bounds__(256) hyper_rms_norm_f_f32(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, float* buffer_2, const float* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockDimGlobal = blockDim.x * blockDim.y * blockDim.z;
uint32 blockIdxGlobal = (blockIdx.z * gridDim.y * gridDim.x) + (blockIdx.y * gridDim.x) + blockIdx.x;
uint32 warpSizeChecked = min(warpSize, blockDim.x * blockDim.y * blockDim.z);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 8, 32 bytes
float *shared_memory_14 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
float l_mut_6;
uint32 l_mut_7;
uint32 l_mut_28;
const uint32 l_0 = buffer_4[uint32(0)];
const uint32 l_1 = buffer_4[uint32(1)];
const float l_2 = buffer_3[uint32(0)];
const uint32 l_3 = blockIdxGlobal % l_0;
const uint32 l_4 = blockIdxGlobal * l_1;
const uint32 l_5 = l_3 * l_1;
l_mut_6 = float(0.0);
l_mut_7 = threadIdxGlobal;
while (true) {
const bool l_8 = l_mut_7 < l_1;
const bool l_9 = !l_8;
if (l_9) {
break;}
const uint32 l_10 = l_4 + l_mut_7;
const float l_11 = buffer_0[l_10];
const float l_12 = l_11 * l_11;
l_mut_6 = l_mut_6 + l_12;
l_mut_7 = l_mut_7 + blockDimGlobal;
}
auto plane_l_13 = [&]() -> float {
    float acc = l_mut_6;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_13 = plane_l_13();
const uint32 l_15 = blockDimGlobal / warpSize;
const uint32 l_16 = threadIdxGlobal % warpSize;
const bool l_17 = l_16 == uint32(0);
if (l_17) {
const uint32 l_18 = threadIdxGlobal / warpSize;
shared_memory_14[l_18] = l_13;
}
__syncthreads();

const uint32 l_19 = threadIdxGlobal % warpSize;
l_mut_6 = float(0.0);
const bool l_20 = l_19 < l_15;
if (l_20) {
const float l_21 = shared_memory_14[l_19];
l_mut_6 = l_21;
}
auto plane_l_22 = [&]() -> float {
    float acc = l_mut_6;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_22 = plane_l_22();
const float l_23 = float(l_1);
const float l_24 = l_22 / l_23;
const float l_25 = l_24 + l_2;
const float l_26 = sqrt(l_25);
const float l_27 = float(1.0) / l_26;
l_mut_28 = threadIdxGlobal;
while (true) {
const bool l_29 = l_mut_28 < l_1;
const bool l_30 = !l_29;
if (l_30) {
break;}
const uint32 l_31 = l_4 + l_mut_28;
const float l_32 = buffer_0[l_31];
const uint32 l_33 = l_4 + l_mut_28;
const float l_34 = l_32 * l_27;
const uint32 l_35 = l_5 + l_mut_28;
const float l_36 = buffer_1[l_35];
const float l_37 = l_34 * l_36;
buffer_2[l_33] = l_37;
l_mut_28 = l_mut_28 + blockDimGlobal;
}

}
