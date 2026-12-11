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
// Shared array size: 4, 16 bytes
float *shared_memory_35 = reinterpret_cast<float*>(&dynamic_shared_mem[1024]);
// Shared array size: 4, 16 bytes
float *shared_memory_36 = reinterpret_cast<float*>(&dynamic_shared_mem[1040]);
float l_mut_75;
float l_mut_82;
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
const bool l_37 = threadIdxGlobal < uint32(4);
if (l_37) {
shared_memory_35[threadIdxGlobal] = float(0.0);
shared_memory_36[threadIdxGlobal] = float(0.0);
}
__syncthreads();

const float l_38 = l_15 * l_15;
auto plane_l_39 = [&]() -> float {
    float acc = l_38;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_39 = plane_l_39();
const float l_40 = l_20 * l_20;
auto plane_l_41 = [&]() -> float {
    float acc = l_40;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_41 = plane_l_41();
const uint32 l_42 = threadIdxGlobal % warpSize;
const bool l_43 = l_42 == uint32(0);
if (l_43) {
const uint32 l_44 = threadIdxGlobal / warpSize;
shared_memory_35[l_44] = l_39;
shared_memory_36[l_44] = l_41;
}
__syncthreads();

const float l_45 = shared_memory_35[uint32(0)];
const float l_46 = shared_memory_35[uint32(1)];
const float l_47 = l_45 + l_46;
const float l_48 = shared_memory_35[uint32(2)];
const float l_49 = l_47 + l_48;
const float l_50 = shared_memory_35[uint32(3)];
const float l_51 = l_49 + l_50;
const float l_52 = shared_memory_36[uint32(0)];
const float l_53 = shared_memory_36[uint32(1)];
const float l_54 = l_52 + l_53;
const float l_55 = shared_memory_36[uint32(2)];
const float l_56 = l_54 + l_55;
const float l_57 = shared_memory_36[uint32(3)];
const float l_58 = l_56 + l_57;
const float l_59 = l_51 + float(9.999999974752427e-7);
const float l_60 = sqrt(l_59);
const float l_61 = l_15 / l_60;
const float l_62 = l_61 * float(0.0883883535861969);
shared_memory_33[threadIdxGlobal] = l_62;
const float l_63 = l_58 + float(9.999999974752427e-7);
const float l_64 = sqrt(l_63);
const float l_65 = l_20 / l_64;
shared_memory_34[threadIdxGlobal] = l_65;
__syncthreads();

const float l_66 = buffer_2[blockIdxGlobal];
const float l_67 = -l_66;
const float l_68 = exp(l_67);
const float l_69 = float(1.0) + l_68;
const float l_70 = float(1.0) / l_69;
const float l_71 = buffer_1[blockIdxGlobal];
const float l_72 = buffer_5[l_5];
const float l_73 = l_71 + l_72;
const bool l_74 = l_73 > float(20.0);
if (l_74) {
l_mut_75 = l_73;
} else {
const bool l_76 = l_73 > float(0.0);
if (l_76) {
const float l_77 = -l_73;
const float l_78 = exp(l_77);
const float l_79 = float(1.0) + l_78;
const float l_80 = log(l_79);
const float l_81 = l_73 + l_80;
l_mut_82 = l_81;
} else {
const float l_83 = exp(l_73);
const float l_84 = float(1.0) + l_83;
const float l_85 = log(l_84);
l_mut_82 = l_85;
}
l_mut_75 = l_mut_82;
}
const float l_86 = buffer_4[l_5];
const float l_87 = l_86 * l_mut_75;
const float l_88 = exp(l_87);
l_mut_82 = float(0.0);

for (uint32 l_mut_89 = uint32(0); l_mut_89 < uint32(128); ++l_mut_89) {
const uint32 l_90 = l_mut_89 * uint32(128);
const uint32 l_91 = l_32 + l_90;
const uint32 l_92 = l_91 + threadIdxGlobal;
const float l_93 = buffer_7[l_92];
const float l_94 = l_93 * l_88;
const float l_95 = shared_memory_34[l_mut_89];
const float l_96 = l_94 * l_95;
l_mut_82 = l_mut_82 + l_96;
}
const float l_97 = l_26 - l_mut_82;
const float l_98 = l_97 * l_70;
l_mut_82 = float(0.0);

for (uint32 l_mut_99 = uint32(0); l_mut_99 < uint32(128); ++l_mut_99) {
const uint32 l_100 = l_mut_99 * uint32(128);
const uint32 l_101 = l_32 + l_100;
const uint32 l_102 = l_101 + threadIdxGlobal;
const float l_103 = buffer_7[l_102];
const float l_104 = l_103 * l_88;
const float l_105 = shared_memory_34[l_mut_99];
const float l_106 = l_105 * l_98;
const float l_107 = l_104 + l_106;
buffer_7[l_102] = l_107;
const float l_108 = shared_memory_33[l_mut_99];
const float l_109 = l_107 * l_108;
l_mut_82 = l_mut_82 + l_109;
}
const bool l_110 = threadIdxGlobal < uint32(4);
if (l_110) {
shared_memory_35[threadIdxGlobal] = float(0.0);
}
__syncthreads();

const float l_111 = l_mut_82 * l_mut_82;
auto plane_l_112 = [&]() -> float {
    float acc = l_111;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_112 = plane_l_112();
const uint32 l_113 = threadIdxGlobal % warpSize;
const bool l_114 = l_113 == uint32(0);
if (l_114) {
const uint32 l_115 = threadIdxGlobal / warpSize;
shared_memory_35[l_115] = l_112;
}
__syncthreads();

const float l_116 = shared_memory_35[uint32(0)];
const float l_117 = shared_memory_35[uint32(1)];
const float l_118 = l_116 + l_117;
const float l_119 = shared_memory_35[uint32(2)];
const float l_120 = l_118 + l_119;
const float l_121 = shared_memory_35[uint32(3)];
const float l_122 = l_120 + l_121;
const float l_123 = l_122 / float(128.0);
const float l_124 = l_123 + l_3;
const float l_125 = sqrt(l_124);
const float l_126 = float(1.0) / l_125;
const float l_127 = -l_31;
const float l_128 = exp(l_127);
const float l_129 = float(1.0) + l_128;
const float l_130 = float(1.0) / l_129;
const bool l_131 = l_1 != uint32(0);
if (l_131) {
l_mut_75 = l_130;
} else {
const float l_132 = l_31 * l_130;
l_mut_75 = l_132;
}
const uint32 l_133 = blockIdxGlobal * uint32(128);
const uint32 l_134 = l_133 + threadIdxGlobal;
const float l_135 = l_mut_82 * l_126;
const float l_136 = buffer_6[threadIdxGlobal];
const float l_137 = l_135 * l_136;
const float l_138 = l_137 * l_mut_75;
const __hip_bfloat16 l_139 = __hip_bfloat16(l_138);
buffer_8[l_134] = l_139;

}
