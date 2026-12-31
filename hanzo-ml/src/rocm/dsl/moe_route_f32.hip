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
    uint32 static_meta[8];
};


extern "C" __global__ void __launch_bounds__(32) moe_route_f32_dsl(
    const float* __restrict__ buffer_0, uint32* buffer_1, float* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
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

// Shared array size: 512, 2048 bytes
float *shared_memory_5 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
float l_mut_6;
uint32 l_mut_7;
float l_mut_27;
uint32 l_mut_28;
uint32 l_mut_38;
const uint32 l_0 = buffer_3[uint32(0)];
const uint32 l_1 = buffer_3[uint32(1)];
const uint32 l_2 = buffer_3[uint32(2)];
const uint32 l_3 = blockIdxGlobal * l_0;
const uint32 l_4 = blockIdxGlobal * l_1;
l_mut_6 = float(-3.3999999521443642e38);
l_mut_7 = threadIdxGlobal;
while (true) {
const bool l_8 = l_mut_7 < l_0;
const bool l_9 = !l_8;
if (l_9) {
break;}
const uint32 l_10 = l_3 + l_mut_7;
const float l_11 = buffer_0[l_10];
const bool l_12 = l_11 > l_mut_6;
if (l_12) {
l_mut_6 = l_11;
}
l_mut_7 = l_mut_7 + blockDimGlobal;
}
auto plane_l_13 = [&]() -> float {
    float acc = l_mut_6;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
        acc = max(acc, __shfl_xor(acc, offset));
    };
    return acc;
};
const float l_13 = plane_l_13();
l_mut_6 = float(0.0);
l_mut_7 = threadIdxGlobal;
while (true) {
const bool l_14 = l_mut_7 < l_0;
const bool l_15 = !l_14;
if (l_15) {
break;}
const uint32 l_16 = l_3 + l_mut_7;
const float l_17 = buffer_0[l_16];
const float l_18 = l_17 - l_13;
const float l_19 = exp(l_18);
shared_memory_5[l_mut_7] = l_19;
l_mut_6 = l_mut_6 + l_19;
l_mut_7 = l_mut_7 + blockDimGlobal;
}
auto plane_l_20 = [&]() -> float {
    float acc = l_mut_6;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_20 = plane_l_20();
const float l_21 = float(1.0) / l_20;
l_mut_7 = threadIdxGlobal;
while (true) {
const bool l_22 = l_mut_7 < l_0;
const bool l_23 = !l_22;
if (l_23) {
break;}
const float l_24 = shared_memory_5[l_mut_7];
const float l_25 = l_24 * l_21;
shared_memory_5[l_mut_7] = l_25;
l_mut_7 = l_mut_7 + blockDimGlobal;
}
__syncthreads();

l_mut_6 = float(0.0);

for (uint32 l_mut_26 = uint32(0); l_mut_26 < l_1; ++l_mut_26) {
l_mut_27 = float(-1.0);
l_mut_28 = uint32(2147483647);
l_mut_7 = threadIdxGlobal;
while (true) {
const bool l_29 = l_mut_7 < l_0;
const bool l_30 = !l_29;
if (l_30) {
break;}
const float l_31 = shared_memory_5[l_mut_7];
const bool l_32 = l_31 > l_mut_27;
const bool l_33 = l_31 == l_mut_27;
const bool l_34 = l_mut_7 < l_mut_28;
const bool l_35 = l_33 && l_34;
const bool l_36 = l_32 || l_35;
if (l_36) {
l_mut_27 = l_31;
l_mut_28 = l_mut_7;
}
l_mut_7 = l_mut_7 + blockDimGlobal;
}
auto plane_l_37 = [&]() -> float {
    float acc = l_mut_27;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
        acc = max(acc, __shfl_xor(acc, offset));
    };
    return acc;
};
const float l_37 = plane_l_37();
l_mut_38 = uint32(2147483647);
const bool l_39 = l_mut_27 == l_37;
if (l_39) {
l_mut_38 = l_mut_28;
}
auto plane_l_40 = [&]() -> uint32 {
    uint32 acc = l_mut_38;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
        acc = min(acc, __shfl_xor(acc, offset));
    };
    return acc;
};
const uint32 l_40 = plane_l_40();
const bool l_41 = threadIdxGlobal == uint32(0);
if (l_41) {
const uint32 l_42 = l_4 + l_mut_26;
buffer_1[l_42] = l_40;
const uint32 l_43 = l_4 + l_mut_26;
buffer_2[l_43] = l_37;
shared_memory_5[l_40] = float(-2.0);
l_mut_6 = l_mut_6 + l_37;
}
__syncthreads();

}
const bool l_44 = l_2 != uint32(0);
const bool l_45 = threadIdxGlobal == uint32(0);
const bool l_46 = l_44 && l_45;
const bool l_47 = l_mut_6 > float(0.0);
const bool l_48 = l_46 && l_47;
if (l_48) {
const float l_49 = float(1.0) / l_mut_6;

for (uint32 l_mut_50 = uint32(0); l_mut_50 < l_1; ++l_mut_50) {
const uint32 l_51 = l_4 + l_mut_50;
const uint32 l_52 = l_4 + l_mut_50;
const float l_53 = buffer_2[l_52];
const float l_54 = l_53 * l_49;
buffer_2[l_51] = l_54;
}
}

}
