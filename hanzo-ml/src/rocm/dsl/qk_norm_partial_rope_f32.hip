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
    uint32 static_meta[14];
};


extern "C" __global__ void __launch_bounds__(256) qk_norm_partial_rope_f_f32(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, float* buffer_4, const float* __restrict__ buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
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
float *shared_memory_20 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 256, 1024 bytes
float *shared_memory_34 = reinterpret_cast<float*>(&dynamic_shared_mem[32]);
float l_mut_12;
uint32 l_mut_13;
uint32 l_mut_36;
uint32 l_mut_44;
const uint32 l_0 = buffer_6[uint32(0)];
const uint32 l_1 = buffer_6[uint32(1)];
const uint32 l_2 = buffer_6[uint32(2)];
const uint32 l_3 = buffer_6[uint32(3)];
const float l_4 = buffer_5[uint32(0)];
const uint32 l_5 = blockIdxGlobal % l_1;
const uint32 l_6 = blockIdxGlobal / l_1;
const uint32 l_7 = l_6 / l_0;
const uint32 l_8 = blockIdxGlobal * l_2;
const uint32 l_9 = l_7 * l_1;
const uint32 l_10 = l_9 + l_5;
const uint32 l_11 = l_10 * l_3;
l_mut_12 = float(0.0);
l_mut_13 = threadIdxGlobal;
while (true) {
const bool l_14 = l_mut_13 < l_2;
const bool l_15 = !l_14;
if (l_15) {
break;}
const uint32 l_16 = l_8 + l_mut_13;
const float l_17 = buffer_0[l_16];
const float l_18 = l_17 * l_17;
l_mut_12 = l_mut_12 + l_18;
l_mut_13 = l_mut_13 + blockDimGlobal;
}
auto plane_l_19 = [&]() -> float {
    float acc = l_mut_12;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_19 = plane_l_19();
const uint32 l_21 = blockDimGlobal / warpSize;
const uint32 l_22 = threadIdxGlobal % warpSize;
const bool l_23 = l_22 == uint32(0);
if (l_23) {
const uint32 l_24 = threadIdxGlobal / warpSize;
shared_memory_20[l_24] = l_19;
}
__syncthreads();

const uint32 l_25 = threadIdxGlobal % warpSize;
l_mut_12 = float(0.0);
const bool l_26 = l_25 < l_21;
if (l_26) {
const float l_27 = shared_memory_20[l_25];
l_mut_12 = l_27;
}
auto plane_l_28 = [&]() -> float {
    float acc = l_mut_12;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_28 = plane_l_28();
const float l_29 = float(l_2);
const float l_30 = l_28 / l_29;
const float l_31 = l_30 + l_4;
const float l_32 = sqrt(l_31);
const float l_33 = float(1.0) / l_32;
const uint32 l_35 = uint32(2) * l_3;
l_mut_36 = threadIdxGlobal;
while (true) {
const bool l_37 = l_mut_36 < l_35;
const bool l_38 = !l_37;
if (l_38) {
break;}
const uint32 l_39 = l_8 + l_mut_36;
const float l_40 = buffer_0[l_39];
const float l_41 = l_40 * l_33;
const float l_42 = buffer_1[l_mut_36];
const float l_43 = l_41 * l_42;
shared_memory_34[l_mut_36] = l_43;
l_mut_36 = l_mut_36 + blockDimGlobal;
}
__syncthreads();

l_mut_44 = threadIdxGlobal;
while (true) {
const bool l_45 = l_mut_44 < l_2;
const bool l_46 = !l_45;
if (l_46) {
break;}
const bool l_47 = l_mut_44 < l_3;
if (l_47) {
const float l_48 = shared_memory_34[l_mut_44];
const uint32 l_49 = l_mut_44 + l_3;
const float l_50 = shared_memory_34[l_49];
const uint32 l_51 = l_8 + l_mut_44;
const uint32 l_52 = l_11 + l_mut_44;
const float l_53 = buffer_2[l_52];
const float l_54 = l_48 * l_53;
const uint32 l_55 = l_11 + l_mut_44;
const float l_56 = buffer_3[l_55];
const float l_57 = l_50 * l_56;
const float l_58 = l_54 - l_57;
buffer_4[l_51] = l_58;
} else {
const bool l_59 = l_mut_44 < l_35;
if (l_59) {
const uint32 l_60 = l_mut_44 - l_3;
const float l_61 = shared_memory_34[l_60];
const float l_62 = shared_memory_34[l_mut_44];
const uint32 l_63 = l_8 + l_mut_44;
const uint32 l_64 = l_11 + l_60;
const float l_65 = buffer_2[l_64];
const float l_66 = l_62 * l_65;
const uint32 l_67 = l_11 + l_60;
const float l_68 = buffer_3[l_67];
const float l_69 = l_61 * l_68;
const float l_70 = l_66 + l_69;
buffer_4[l_63] = l_70;
} else {
const uint32 l_71 = l_8 + l_mut_44;
const uint32 l_72 = l_8 + l_mut_44;
const float l_73 = buffer_0[l_72];
const float l_74 = l_73 * l_33;
const float l_75 = buffer_1[l_mut_44];
const float l_76 = l_74 * l_75;
buffer_4[l_71] = l_76;
}
}
l_mut_44 = l_mut_44 + blockDimGlobal;
}

}
