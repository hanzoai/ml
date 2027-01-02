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


extern "C" __global__ void __launch_bounds__(64) qsa_index_score_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, float* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockDimGlobal = blockDim.x * blockDim.y * blockDim.z;
uint32 warpSizeChecked = min(warpSize, blockDim.x * blockDim.y * blockDim.z);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 256, 1024 bytes
float *shared_memory_8 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 32, 128 bytes
float *shared_memory_9 = reinterpret_cast<float*>(&dynamic_shared_mem[1024]);
uint32 l_mut_11;
float l_mut_18;
float l_mut_23;
uint32 l_mut_24;
const uint32 l_0 = buffer_3[uint32(0)];
const uint32 l_1 = buffer_3[uint32(1)];
const uint32 l_2 = buffer_3[uint32(2)];
const uint32 l_3 = buffer_3[uint32(3)];
const bool l_4 = blockIdx.x >= l_2;
const bool l_5 = blockIdx.y >= l_0;
const bool l_6 = l_4 || l_5;
if (l_6) {
return;}
const uint32 l_7 = blockDimGlobal / warpSize;
const bool l_10 = threadIdxGlobal < uint32(32);
if (l_10) {
shared_memory_9[threadIdxGlobal] = float(0.0);
}
l_mut_11 = threadIdxGlobal;
while (true) {
const bool l_12 = l_mut_11 < l_3;
const bool l_13 = !l_12;
if (l_13) {
break;}
const uint32 l_14 = blockIdx.x * l_3;
const uint32 l_15 = l_14 + l_mut_11;
const __hip_bfloat16 l_16 = buffer_1[l_15];
const float l_17 = float(l_16);
shared_memory_8[l_mut_11] = l_17;
l_mut_11 = l_mut_11 + blockDimGlobal;
}
__syncthreads();

l_mut_18 = float(0.0);

for (uint32 l_mut_19 = uint32(0); l_mut_19 < l_1; ++l_mut_19) {
const uint32 l_20 = blockIdx.y * l_1;
const uint32 l_21 = l_20 + l_mut_19;
const uint32 l_22 = l_21 * l_3;
l_mut_23 = float(0.0);
l_mut_24 = threadIdxGlobal;
while (true) {
const bool l_25 = l_mut_24 < l_3;
const bool l_26 = !l_25;
if (l_26) {
break;}
const uint32 l_27 = l_22 + l_mut_24;
const __hip_bfloat16 l_28 = buffer_0[l_27];
const float l_29 = float(l_28);
const float l_30 = shared_memory_8[l_mut_24];
const float l_31 = l_29 * l_30;
l_mut_23 = l_mut_23 + l_31;
l_mut_24 = l_mut_24 + blockDimGlobal;
}
auto plane_l_32 = [&]() -> float {
    float acc = l_mut_23;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_32 = plane_l_32();
const uint32 l_33 = threadIdxGlobal % warpSize;
const bool l_34 = l_33 == uint32(0);
if (l_34) {
const uint32 l_35 = threadIdxGlobal / warpSize;
shared_memory_9[l_35] = l_32;
}
__syncthreads();

const bool l_36 = threadIdxGlobal == uint32(0);
if (l_36) {
l_mut_23 = float(0.0);

for (uint32 l_mut_37 = uint32(0); l_mut_37 < l_7; ++l_mut_37) {
const float l_38 = shared_memory_9[l_mut_37];
l_mut_23 = l_mut_23 + l_38;
}
const bool l_39 = l_mut_23 > float(0.0);
if (l_39) {
l_mut_18 = l_mut_18 + l_mut_23;
}
}
__syncthreads();

}
const bool l_40 = threadIdxGlobal == uint32(0);
if (l_40) {
const float l_41 = float(l_3);
const float l_42 = sqrt(l_41);
const float l_43 = float(1.0) / l_42;
const uint32 l_44 = blockIdx.y * l_2;
const uint32 l_45 = l_44 + blockIdx.x;
const float l_46 = l_mut_18 * l_43;
buffer_2[l_45] = l_46;
}

}
