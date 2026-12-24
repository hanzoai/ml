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
float *shared_memory_33 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
float *shared_memory_34 = reinterpret_cast<float*>(&dynamic_shared_mem[512]);
// Shared array size: 16, 64 bytes
float *shared_memory_36 = reinterpret_cast<float*>(&dynamic_shared_mem[1024]);
// Shared array size: 16, 64 bytes
float *shared_memory_37 = reinterpret_cast<float*>(&dynamic_shared_mem[1088]);
float l_mut_46;
float l_mut_47;
const uint32 l_0 = buffer_10[uint32(0)];
const uint32 l_1 = buffer_10[uint32(1)];
const uint32 l_2 = buffer_10[uint32(2)];
const float l_3 = buffer_9[uint32(0)];
const uint32 l_4 = blockIdxGlobal / l_2;
const uint32 l_5 = blockIdxGlobal % l_2;
const uint32 l_6 = l_5 % l_0;
const uint32 l_7 = l_0 * uint32(128);
const uint32 l_8 = l_2 * uint32(128);
const uint32 l_9 = uint32(2) * l_7;
const uint32 l_10 = l_9 + l_8;
const uint32 l_11 = l_4 * l_10;
const uint32 l_12 = l_6 * uint32(128);
const uint32 l_13 = l_11 + l_12;
const uint32 l_14 = l_13 + threadIdxGlobal;
const float l_15 = buffer_0[l_14];
const uint32 l_16 = l_11 + l_7;
const uint32 l_17 = l_6 * uint32(128);
const uint32 l_18 = l_16 + l_17;
const uint32 l_19 = l_18 + threadIdxGlobal;
const float l_20 = buffer_0[l_19];
const uint32 l_21 = uint32(2) * l_7;
const uint32 l_22 = l_11 + l_21;
const uint32 l_23 = l_5 * uint32(128);
const uint32 l_24 = l_22 + l_23;
const uint32 l_25 = l_24 + threadIdxGlobal;
const float l_26 = buffer_0[l_25];
const uint32 l_27 = l_4 * l_8;
const uint32 l_28 = l_5 * uint32(128);
const uint32 l_29 = l_27 + l_28;
const uint32 l_30 = l_29 + threadIdxGlobal;
const float l_31 = buffer_3[l_30];
const uint32 l_32 = blockIdxGlobal * uint32(16384);
const uint32 l_35 = uint32(128) / warpSize;
const bool l_38 = threadIdxGlobal < uint32(16);
if (l_38) {
shared_memory_36[threadIdxGlobal] = float(0.0);
shared_memory_37[threadIdxGlobal] = float(0.0);
}
__syncthreads();

const float l_39 = l_15 * l_15;
auto plane_l_40 = [&]() -> float {
    float acc = l_39;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_40 = plane_l_40();
const float l_41 = l_20 * l_20;
auto plane_l_42 = [&]() -> float {
    float acc = l_41;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_42 = plane_l_42();
const uint32 l_43 = threadIdxGlobal % warpSize;
const bool l_44 = l_43 == uint32(0);
if (l_44) {
const uint32 l_45 = threadIdxGlobal / warpSize;
shared_memory_36[l_45] = l_40;
shared_memory_37[l_45] = l_42;
}
__syncthreads();

l_mut_46 = float(0.0);
l_mut_47 = float(0.0);

for (uint32 l_mut_48 = uint32(0); l_mut_48 < l_35; ++l_mut_48) {
const float l_49 = shared_memory_36[l_mut_48];
l_mut_46 = l_mut_46 + l_49;
const float l_50 = shared_memory_37[l_mut_48];
l_mut_47 = l_mut_47 + l_50;
}
const float l_51 = l_mut_46 + float(9.999999974752427e-7);
const float l_52 = sqrt(l_51);
const float l_53 = l_15 / l_52;
const float l_54 = l_53 * float(0.0883883535861969);
shared_memory_33[threadIdxGlobal] = l_54;
const float l_55 = l_mut_47 + float(9.999999974752427e-7);
const float l_56 = sqrt(l_55);
const float l_57 = l_20 / l_56;
shared_memory_34[threadIdxGlobal] = l_57;
__syncthreads();

const float l_58 = buffer_2[blockIdxGlobal];
const float l_59 = -l_58;
const float l_60 = exp(l_59);
const float l_61 = float(1.0) + l_60;
const float l_62 = float(1.0) / l_61;
const float l_63 = buffer_1[blockIdxGlobal];
const float l_64 = buffer_5[l_5];
const float l_65 = l_63 + l_64;
const bool l_66 = l_65 > float(20.0);
if (l_66) {
l_mut_47 = l_65;
} else {
const bool l_67 = l_65 > float(0.0);
if (l_67) {
const float l_68 = -l_65;
const float l_69 = exp(l_68);
const float l_70 = float(1.0) + l_69;
const float l_71 = log(l_70);
const float l_72 = l_65 + l_71;
l_mut_46 = l_72;
} else {
const float l_73 = exp(l_65);
const float l_74 = float(1.0) + l_73;
const float l_75 = log(l_74);
l_mut_46 = l_75;
}
l_mut_47 = l_mut_46;
}
const float l_76 = buffer_4[l_5];
const float l_77 = l_76 * l_mut_47;
const float l_78 = exp(l_77);
l_mut_47 = float(0.0);

for (uint32 l_mut_79 = uint32(0); l_mut_79 < uint32(128); ++l_mut_79) {
const uint32 l_80 = l_mut_79 * uint32(128);
const uint32 l_81 = l_32 + l_80;
const uint32 l_82 = l_81 + threadIdxGlobal;
const float l_83 = buffer_7[l_82];
const float l_84 = l_83 * l_78;
const float l_85 = shared_memory_34[l_mut_79];
const float l_86 = l_84 * l_85;
l_mut_47 = l_mut_47 + l_86;
}
const float l_87 = l_26 - l_mut_47;
const float l_88 = l_87 * l_62;
l_mut_47 = float(0.0);

for (uint32 l_mut_89 = uint32(0); l_mut_89 < uint32(128); ++l_mut_89) {
const uint32 l_90 = l_mut_89 * uint32(128);
const uint32 l_91 = l_32 + l_90;
const uint32 l_92 = l_91 + threadIdxGlobal;
const float l_93 = buffer_7[l_92];
const float l_94 = l_93 * l_78;
const float l_95 = shared_memory_34[l_mut_89];
const float l_96 = l_95 * l_88;
const float l_97 = l_94 + l_96;
buffer_7[l_92] = l_97;
const float l_98 = shared_memory_33[l_mut_89];
const float l_99 = l_97 * l_98;
l_mut_47 = l_mut_47 + l_99;
}
const bool l_100 = threadIdxGlobal < uint32(16);
if (l_100) {
shared_memory_36[threadIdxGlobal] = float(0.0);
}
__syncthreads();

const float l_101 = l_mut_47 * l_mut_47;
auto plane_l_102 = [&]() -> float {
    float acc = l_101;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_102 = plane_l_102();
const uint32 l_103 = threadIdxGlobal % warpSize;
const bool l_104 = l_103 == uint32(0);
if (l_104) {
const uint32 l_105 = threadIdxGlobal / warpSize;
shared_memory_36[l_105] = l_102;
}
__syncthreads();

l_mut_46 = float(0.0);

for (uint32 l_mut_106 = uint32(0); l_mut_106 < l_35; ++l_mut_106) {
const float l_107 = shared_memory_36[l_mut_106];
l_mut_46 = l_mut_46 + l_107;
}
const float l_108 = l_mut_46 / float(128.0);
const float l_109 = l_108 + l_3;
const float l_110 = sqrt(l_109);
const float l_111 = float(1.0) / l_110;
const float l_112 = -l_31;
const float l_113 = exp(l_112);
const float l_114 = float(1.0) + l_113;
const float l_115 = float(1.0) / l_114;
const bool l_116 = l_1 != uint32(0);
if (l_116) {
l_mut_46 = l_115;
} else {
const float l_117 = l_31 * l_115;
l_mut_46 = l_117;
}
const uint32 l_118 = blockIdxGlobal * uint32(128);
const uint32 l_119 = l_118 + threadIdxGlobal;
const float l_120 = l_mut_47 * l_111;
const float l_121 = buffer_6[threadIdxGlobal];
const float l_122 = l_120 * l_121;
const float l_123 = l_122 * l_mut_46;
const __hip_bfloat16 l_124 = __hip_bfloat16(l_123);
buffer_8[l_119] = l_124;

}
