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
    uint32 static_meta[22];
};


extern "C" __global__ void __launch_bounds__(128) gdn_decode_mixer_128_f_(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, const float* __restrict__ buffer_4, const float* __restrict__ buffer_5, const float* __restrict__ buffer_6, float* buffer_7, __hip_bfloat16* buffer_8, const float* __restrict__ buffer_9, const uint32* __restrict__ buffer_10, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockIdxGlobal = (blockIdx.z * gridDim.y * gridDim.x) + (blockIdx.y * gridDim.x) + blockIdx.x;
uint32 warpSizeChecked = min(warpSize, blockDim.x * blockDim.y * blockDim.z);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 128, 512 bytes
float *shared_memory_21 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
float *shared_memory_22 = reinterpret_cast<float*>(&dynamic_shared_mem[512]);
// Shared array size: 4, 16 bytes
float *shared_memory_23 = reinterpret_cast<float*>(&dynamic_shared_mem[1024]);
// Shared array size: 4, 16 bytes
float *shared_memory_24 = reinterpret_cast<float*>(&dynamic_shared_mem[1040]);
float l_mut_63;
float l_mut_70;
const uint32 l_0 = buffer_10[uint32(0)];
const uint32 l_1 = buffer_10[uint32(1)];
const float l_2 = buffer_9[uint32(0)];
const uint32 l_3 = blockIdxGlobal % l_0;
const uint32 l_4 = l_0 * uint32(128);
const uint32 l_5 = l_3 * uint32(128);
const uint32 l_6 = l_5 + threadIdxGlobal;
const float l_7 = buffer_0[l_6];
const uint32 l_8 = l_3 * uint32(128);
const uint32 l_9 = l_4 + l_8;
const uint32 l_10 = l_9 + threadIdxGlobal;
const float l_11 = buffer_0[l_10];
const uint32 l_12 = uint32(2) * l_4;
const uint32 l_13 = blockIdxGlobal * uint32(128);
const uint32 l_14 = l_12 + l_13;
const uint32 l_15 = l_14 + threadIdxGlobal;
const float l_16 = buffer_0[l_15];
const uint32 l_17 = blockIdxGlobal * uint32(128);
const uint32 l_18 = l_17 + threadIdxGlobal;
const float l_19 = buffer_3[l_18];
const uint32 l_20 = blockIdxGlobal * uint32(16384);
const bool l_25 = threadIdxGlobal < uint32(4);
if (l_25) {
shared_memory_23[threadIdxGlobal] = float(0.0);
shared_memory_24[threadIdxGlobal] = float(0.0);
}
__syncthreads();

const float l_26 = l_7 * l_7;
auto plane_l_27 = [&]() -> float {
    float acc = l_26;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_27 = plane_l_27();
const float l_28 = l_11 * l_11;
auto plane_l_29 = [&]() -> float {
    float acc = l_28;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_29 = plane_l_29();
const uint32 l_30 = threadIdxGlobal % warpSize;
const bool l_31 = l_30 == uint32(0);
if (l_31) {
const uint32 l_32 = threadIdxGlobal / warpSize;
shared_memory_23[l_32] = l_27;
shared_memory_24[l_32] = l_29;
}
__syncthreads();

const float l_33 = shared_memory_23[uint32(0)];
const float l_34 = shared_memory_23[uint32(1)];
const float l_35 = l_33 + l_34;
const float l_36 = shared_memory_23[uint32(2)];
const float l_37 = l_35 + l_36;
const float l_38 = shared_memory_23[uint32(3)];
const float l_39 = l_37 + l_38;
const float l_40 = shared_memory_24[uint32(0)];
const float l_41 = shared_memory_24[uint32(1)];
const float l_42 = l_40 + l_41;
const float l_43 = shared_memory_24[uint32(2)];
const float l_44 = l_42 + l_43;
const float l_45 = shared_memory_24[uint32(3)];
const float l_46 = l_44 + l_45;
const float l_47 = l_39 + float(9.999999974752427e-7);
const float l_48 = sqrt(l_47);
const float l_49 = l_7 / l_48;
const float l_50 = l_49 * float(0.0883883535861969);
shared_memory_21[threadIdxGlobal] = l_50;
const float l_51 = l_46 + float(9.999999974752427e-7);
const float l_52 = sqrt(l_51);
const float l_53 = l_11 / l_52;
shared_memory_22[threadIdxGlobal] = l_53;
__syncthreads();

const float l_54 = buffer_2[blockIdxGlobal];
const float l_55 = -l_54;
const float l_56 = exp(l_55);
const float l_57 = float(1.0) + l_56;
const float l_58 = float(1.0) / l_57;
const float l_59 = buffer_1[blockIdxGlobal];
const float l_60 = buffer_5[blockIdxGlobal];
const float l_61 = l_59 + l_60;
const bool l_62 = l_61 > float(20.0);
if (l_62) {
l_mut_63 = l_61;
} else {
const bool l_64 = l_61 > float(0.0);
if (l_64) {
const float l_65 = -l_61;
const float l_66 = exp(l_65);
const float l_67 = float(1.0) + l_66;
const float l_68 = log(l_67);
const float l_69 = l_61 + l_68;
l_mut_70 = l_69;
} else {
const float l_71 = exp(l_61);
const float l_72 = float(1.0) + l_71;
const float l_73 = log(l_72);
l_mut_70 = l_73;
}
l_mut_63 = l_mut_70;
}
const float l_74 = buffer_4[blockIdxGlobal];
const float l_75 = l_74 * l_mut_63;
const float l_76 = exp(l_75);
l_mut_70 = float(0.0);

for (uint32 l_mut_77 = uint32(0); l_mut_77 < uint32(128); ++l_mut_77) {
const uint32 l_78 = l_mut_77 * uint32(128);
const uint32 l_79 = l_20 + l_78;
const uint32 l_80 = l_79 + threadIdxGlobal;
const float l_81 = buffer_7[l_80];
const float l_82 = l_81 * l_76;
const float l_83 = shared_memory_22[l_mut_77];
const float l_84 = l_82 * l_83;
l_mut_70 = l_mut_70 + l_84;
}
const float l_85 = l_16 - l_mut_70;
const float l_86 = l_85 * l_58;
l_mut_70 = float(0.0);

for (uint32 l_mut_87 = uint32(0); l_mut_87 < uint32(128); ++l_mut_87) {
const uint32 l_88 = l_mut_87 * uint32(128);
const uint32 l_89 = l_20 + l_88;
const uint32 l_90 = l_89 + threadIdxGlobal;
const float l_91 = buffer_7[l_90];
const float l_92 = l_91 * l_76;
const float l_93 = shared_memory_22[l_mut_87];
const float l_94 = l_93 * l_86;
const float l_95 = l_92 + l_94;
buffer_7[l_90] = l_95;
const float l_96 = shared_memory_21[l_mut_87];
const float l_97 = l_95 * l_96;
l_mut_70 = l_mut_70 + l_97;
}
const bool l_98 = threadIdxGlobal < uint32(4);
if (l_98) {
shared_memory_23[threadIdxGlobal] = float(0.0);
}
__syncthreads();

const float l_99 = l_mut_70 * l_mut_70;
auto plane_l_100 = [&]() -> float {
    float acc = l_99;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_100 = plane_l_100();
const uint32 l_101 = threadIdxGlobal % warpSize;
const bool l_102 = l_101 == uint32(0);
if (l_102) {
const uint32 l_103 = threadIdxGlobal / warpSize;
shared_memory_23[l_103] = l_100;
}
__syncthreads();

const float l_104 = shared_memory_23[uint32(0)];
const float l_105 = shared_memory_23[uint32(1)];
const float l_106 = l_104 + l_105;
const float l_107 = shared_memory_23[uint32(2)];
const float l_108 = l_106 + l_107;
const float l_109 = shared_memory_23[uint32(3)];
const float l_110 = l_108 + l_109;
const float l_111 = l_110 / float(128.0);
const float l_112 = l_111 + l_2;
const float l_113 = sqrt(l_112);
const float l_114 = float(1.0) / l_113;
const float l_115 = -l_19;
const float l_116 = exp(l_115);
const float l_117 = float(1.0) + l_116;
const float l_118 = float(1.0) / l_117;
const bool l_119 = l_1 != uint32(0);
if (l_119) {
l_mut_63 = l_118;
} else {
const float l_120 = l_19 * l_118;
l_mut_63 = l_120;
}
const uint32 l_121 = blockIdxGlobal * uint32(128);
const uint32 l_122 = l_121 + threadIdxGlobal;
const float l_123 = l_mut_70 * l_114;
const float l_124 = buffer_6[threadIdxGlobal];
const float l_125 = l_123 * l_124;
const float l_126 = l_125 * l_mut_63;
const __hip_bfloat16 l_127 = __hip_bfloat16(l_126);
buffer_8[l_122] = l_127;

}
