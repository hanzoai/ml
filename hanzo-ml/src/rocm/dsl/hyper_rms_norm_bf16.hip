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


extern "C" __global__ void __launch_bounds__(256) hyper_rms_norm_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const float* __restrict__ buffer_1, __hip_bfloat16* buffer_2, const float* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, const info_st* __restrict__ info_ptr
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
float *shared_memory_15 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
float l_mut_6;
uint32 l_mut_7;
uint32 l_mut_29;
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
const __hip_bfloat16 l_11 = buffer_0[l_10];
const float l_12 = float(l_11);
const float l_13 = l_12 * l_12;
l_mut_6 = l_mut_6 + l_13;
l_mut_7 = l_mut_7 + blockDimGlobal;
}
auto plane_l_14 = [&]() -> float {
    float acc = l_mut_6;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_14 = plane_l_14();
const uint32 l_16 = blockDimGlobal / warpSize;
const uint32 l_17 = threadIdxGlobal % warpSize;
const bool l_18 = l_17 == uint32(0);
if (l_18) {
const uint32 l_19 = threadIdxGlobal / warpSize;
shared_memory_15[l_19] = l_14;
}
__syncthreads();

const uint32 l_20 = threadIdxGlobal % warpSize;
l_mut_6 = float(0.0);
const bool l_21 = l_20 < l_16;
if (l_21) {
const float l_22 = shared_memory_15[l_20];
l_mut_6 = l_22;
}
auto plane_l_23 = [&]() -> float {
    float acc = l_mut_6;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_23 = plane_l_23();
const float l_24 = float(l_1);
const float l_25 = l_23 / l_24;
const float l_26 = l_25 + l_2;
const float l_27 = sqrt(l_26);
const float l_28 = float(1.0) / l_27;
l_mut_29 = threadIdxGlobal;
while (true) {
const bool l_30 = l_mut_29 < l_1;
const bool l_31 = !l_30;
if (l_31) {
break;}
const uint32 l_32 = l_4 + l_mut_29;
const __hip_bfloat16 l_33 = buffer_0[l_32];
const float l_34 = float(l_33);
const uint32 l_35 = l_4 + l_mut_29;
const float l_36 = l_34 * l_28;
const uint32 l_37 = l_5 + l_mut_29;
const float l_38 = buffer_1[l_37];
const float l_39 = l_36 * l_38;
const __hip_bfloat16 l_40 = __hip_bfloat16(l_39);
buffer_2[l_35] = l_40;
l_mut_29 = l_mut_29 + blockDimGlobal;
}

}
