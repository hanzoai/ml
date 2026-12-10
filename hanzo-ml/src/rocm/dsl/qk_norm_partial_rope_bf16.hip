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
    uint32 static_meta[14];
};


extern "C" __global__ void __launch_bounds__(256) qk_norm_partial_rope_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, __hip_bfloat16* buffer_4, const float* __restrict__ buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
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
float *shared_memory_21 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 256, 1024 bytes
float *shared_memory_35 = reinterpret_cast<float*>(&dynamic_shared_mem[32]);
float l_mut_12;
uint32 l_mut_13;
uint32 l_mut_37;
uint32 l_mut_48;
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
const __hip_bfloat16 l_17 = buffer_0[l_16];
const float l_18 = float(l_17);
const float l_19 = l_18 * l_18;
l_mut_12 = l_mut_12 + l_19;
l_mut_13 = l_mut_13 + blockDimGlobal;
}
auto plane_l_20 = [&]() -> float {
    float acc = l_mut_12;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_20 = plane_l_20();
const uint32 l_22 = blockDimGlobal / warpSize;
const uint32 l_23 = threadIdxGlobal % warpSize;
const bool l_24 = l_23 == uint32(0);
if (l_24) {
const uint32 l_25 = threadIdxGlobal / warpSize;
shared_memory_21[l_25] = l_20;
}
__syncthreads();

const uint32 l_26 = threadIdxGlobal % warpSize;
l_mut_12 = float(0.0);
const bool l_27 = l_26 < l_22;
if (l_27) {
const float l_28 = shared_memory_21[l_26];
l_mut_12 = l_28;
}
auto plane_l_29 = [&]() -> float {
    float acc = l_mut_12;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_29 = plane_l_29();
const float l_30 = float(l_2);
const float l_31 = l_29 / l_30;
const float l_32 = l_31 + l_4;
const float l_33 = sqrt(l_32);
const float l_34 = float(1.0) / l_33;
const uint32 l_36 = uint32(2) * l_3;
l_mut_37 = threadIdxGlobal;
while (true) {
const bool l_38 = l_mut_37 < l_36;
const bool l_39 = !l_38;
if (l_39) {
break;}
const uint32 l_40 = l_8 + l_mut_37;
const __hip_bfloat16 l_41 = buffer_0[l_40];
const float l_42 = float(l_41);
const float l_43 = l_42 * l_34;
const float l_44 = buffer_1[l_mut_37];
const float l_45 = l_43 * l_44;
const __hip_bfloat16 l_46 = __hip_bfloat16(l_45);
const float l_47 = float(l_46);
shared_memory_35[l_mut_37] = l_47;
l_mut_37 = l_mut_37 + blockDimGlobal;
}
__syncthreads();

l_mut_48 = threadIdxGlobal;
while (true) {
const bool l_49 = l_mut_48 < l_2;
const bool l_50 = !l_49;
if (l_50) {
break;}
const bool l_51 = l_mut_48 < l_3;
if (l_51) {
const float l_52 = shared_memory_35[l_mut_48];
const uint32 l_53 = l_mut_48 + l_3;
const float l_54 = shared_memory_35[l_53];
const uint32 l_55 = l_8 + l_mut_48;
const uint32 l_56 = l_11 + l_mut_48;
const float l_57 = buffer_2[l_56];
const float l_58 = l_52 * l_57;
const uint32 l_59 = l_11 + l_mut_48;
const float l_60 = buffer_3[l_59];
const float l_61 = l_54 * l_60;
const float l_62 = l_58 - l_61;
const __hip_bfloat16 l_63 = __hip_bfloat16(l_62);
buffer_4[l_55] = l_63;
} else {
const bool l_64 = l_mut_48 < l_36;
if (l_64) {
const uint32 l_65 = l_mut_48 - l_3;
const float l_66 = shared_memory_35[l_65];
const float l_67 = shared_memory_35[l_mut_48];
const uint32 l_68 = l_8 + l_mut_48;
const uint32 l_69 = l_11 + l_65;
const float l_70 = buffer_2[l_69];
const float l_71 = l_67 * l_70;
const uint32 l_72 = l_11 + l_65;
const float l_73 = buffer_3[l_72];
const float l_74 = l_66 * l_73;
const float l_75 = l_71 + l_74;
const __hip_bfloat16 l_76 = __hip_bfloat16(l_75);
buffer_4[l_68] = l_76;
} else {
const uint32 l_77 = l_8 + l_mut_48;
const uint32 l_78 = l_8 + l_mut_48;
const __hip_bfloat16 l_79 = buffer_0[l_78];
const float l_80 = float(l_79);
const float l_81 = l_80 * l_34;
const float l_82 = buffer_1[l_mut_48];
const float l_83 = l_81 * l_82;
const __hip_bfloat16 l_84 = __hip_bfloat16(l_83);
buffer_4[l_77] = l_84;
}
}
l_mut_48 = l_mut_48 + blockDimGlobal;
}

}
