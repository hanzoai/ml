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
    uint32 static_meta[18];
};


extern "C" __global__ void __launch_bounds__(128) moe_afq_down_weighted_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const __hip_bfloat16* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, const float* __restrict__ buffer_5, const __hip_bfloat16* __restrict__ buffer_6, __hip_bfloat16* buffer_7, const uint32* __restrict__ buffer_8, const info_st* __restrict__ info_ptr
) {
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 128, 512 bytes
float *shared_memory_17 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
uint32 l_mut_11;
float l_mut_18;
float l_mut_35;
float l_mut_43;
float l_mut_44;
uint32 l_mut_59;
const uint32 l_0 = threadIdx.x / uint32(32);
const uint32 l_1 = threadIdx.x % uint32(32);
const uint32 l_2 = buffer_8[uint32(1)];
const uint32 l_3 = buffer_8[uint32(2)];
const uint32 l_4 = buffer_8[uint32(3)];
const uint32 l_5 = buffer_8[uint32(4)];
const uint32 l_6 = buffer_8[uint32(5)];
const uint32 l_7 = buffer_8[uint32(6)];
const uint32 l_8 = blockIdx.x * uint32(4);
const uint32 l_9 = l_8 + l_0;
const bool l_10 = l_9 < l_2;
if (l_10) {
l_mut_11 = l_9;
} else {
const uint32 l_12 = l_2 - uint32(1);
l_mut_11 = l_12;
}
const uint32 l_13 = l_3 * l_6;
const uint32 l_14 = l_13 / uint32(32);
const uint32 l_15 = l_3 / l_5;
const uint32 l_16 = l_5 / uint32(32);
l_mut_18 = float(0.0);

for (uint32 l_mut_19 = uint32(0); l_mut_19 < l_4; ++l_mut_19) {
const uint32 l_20 = blockIdx.y * l_4;
const uint32 l_21 = l_20 + l_mut_19;
const uint32 l_22 = buffer_4[l_21];
const uint32 l_23 = blockIdx.y * l_4;
const uint32 l_24 = l_23 + l_mut_19;
const float l_25 = buffer_5[l_24];
const uint32 l_26 = l_22 * l_2;
const uint32 l_27 = l_26 + l_mut_11;
const uint32 l_28 = l_27 * l_14;
const uint32 l_29 = l_22 * l_2;
const uint32 l_30 = l_29 + l_mut_11;
const uint32 l_31 = l_30 * l_15;
const uint32 l_32 = blockIdx.y * l_4;
const uint32 l_33 = l_32 + l_mut_19;
const uint32 l_34 = l_33 * l_3;
l_mut_35 = float(0.0);

for (uint32 l_mut_36 = uint32(0); l_mut_36 < l_15; ++l_mut_36) {
const uint32 l_37 = l_31 + l_mut_36;
const __hip_bfloat16 l_38 = buffer_2[l_37];
const float l_39 = float(l_38);
const uint32 l_40 = l_31 + l_mut_36;
const __hip_bfloat16 l_41 = buffer_3[l_40];
const float l_42 = float(l_41);
l_mut_43 = float(0.0);
l_mut_44 = float(0.0);
const uint32 l_45 = l_mut_36 * l_5;

for (uint32 l_mut_46 = uint32(0); l_mut_46 < l_16; ++l_mut_46) {
const uint32 l_47 = l_mut_46 * uint32(32);
const uint32 l_48 = l_45 + l_47;
const uint32 l_49 = l_48 + l_1;
const uint32 l_50 = l_49 * l_6;
const uint32 l_51 = l_50 / uint32(32);
const uint32 l_52 = l_50 % uint32(32);
const uint32 l_53 = uint32(1) << l_6;
const uint32 l_54 = l_53 - uint32(1);
const uint32 l_55 = l_28 + l_51;
const uint32 l_56 = buffer_1[l_55];
const uint32 l_57 = l_56 >> l_52;
const uint32 l_58 = l_57 & l_54;
l_mut_59 = l_58;
const uint32 l_60 = l_52 + l_6;
const bool l_61 = l_60 > uint32(32);
if (l_61) {
const uint32 l_62 = l_28 + l_51;
const uint32 l_63 = l_62 + uint32(1);
const uint32 l_64 = buffer_1[l_63];
const uint32 l_65 = uint32(32) - l_52;
const uint32 l_66 = l_64 << l_65;
const uint32 l_67 = l_66 & l_54;
l_mut_59 = l_mut_59 | l_67;
}
const float l_68 = float(l_mut_59);
const uint32 l_69 = l_34 + l_49;
const __hip_bfloat16 l_70 = buffer_0[l_69];
const float l_71 = float(l_70);
const float l_72 = l_68 * l_71;
l_mut_43 = l_mut_43 + l_72;
l_mut_44 = l_mut_44 + l_71;
}
const float l_73 = l_39 * l_mut_43;
const float l_74 = l_42 * l_mut_44;
const float l_75 = l_73 + l_74;
l_mut_35 = l_mut_35 + l_75;
}
const uint32 l_76 = l_0 * uint32(32);
const uint32 l_77 = l_76 + l_1;
shared_memory_17[l_77] = l_mut_35;
__syncthreads();

const bool l_78 = l_1 < uint32(16);
if (l_78) {
const uint32 l_79 = l_76 + l_1;
const uint32 l_80 = l_76 + l_1;
const uint32 l_81 = l_80 + uint32(16);
const float l_82 = shared_memory_17[l_81];
const float l_83 = shared_memory_17[l_79];
const float l_84 = l_83 + l_82;
shared_memory_17[l_79] = l_84;
}
__syncthreads();

const bool l_85 = l_1 < uint32(8);
if (l_85) {
const uint32 l_86 = l_76 + l_1;
const uint32 l_87 = l_76 + l_1;
const uint32 l_88 = l_87 + uint32(8);
const float l_89 = shared_memory_17[l_88];
const float l_90 = shared_memory_17[l_86];
const float l_91 = l_90 + l_89;
shared_memory_17[l_86] = l_91;
}
__syncthreads();

const bool l_92 = l_1 < uint32(4);
if (l_92) {
const uint32 l_93 = l_76 + l_1;
const uint32 l_94 = l_76 + l_1;
const uint32 l_95 = l_94 + uint32(4);
const float l_96 = shared_memory_17[l_95];
const float l_97 = shared_memory_17[l_93];
const float l_98 = l_97 + l_96;
shared_memory_17[l_93] = l_98;
}
__syncthreads();

const bool l_99 = l_1 < uint32(2);
if (l_99) {
const uint32 l_100 = l_76 + l_1;
const uint32 l_101 = l_76 + l_1;
const uint32 l_102 = l_101 + uint32(2);
const float l_103 = shared_memory_17[l_102];
const float l_104 = shared_memory_17[l_100];
const float l_105 = l_104 + l_103;
shared_memory_17[l_100] = l_105;
}
__syncthreads();

const bool l_106 = l_1 < uint32(1);
if (l_106) {
const uint32 l_107 = l_76 + uint32(1);
const float l_108 = shared_memory_17[l_107];
const float l_109 = shared_memory_17[l_76];
const float l_110 = l_109 + l_108;
shared_memory_17[l_76] = l_110;
}
__syncthreads();

const float l_111 = shared_memory_17[l_76];
__syncthreads();

const float l_112 = l_25 * l_111;
l_mut_18 = l_mut_18 + l_112;
}
const bool l_113 = l_1 == uint32(0);
const bool l_114 = l_9 < l_2;
const bool l_115 = l_113 && l_114;
if (l_115) {
const bool l_116 = l_7 != uint32(0);
if (l_116) {
const uint32 l_117 = blockIdx.y * l_2;
const uint32 l_118 = l_117 + l_9;
const __hip_bfloat16 l_119 = buffer_6[l_118];
const float l_120 = float(l_119);
l_mut_18 = l_mut_18 + l_120;
}
const uint32 l_121 = blockIdx.y * l_2;
const uint32 l_122 = l_121 + l_9;
const __hip_bfloat16 l_123 = __hip_bfloat16(l_mut_18);
buffer_7[l_122] = l_123;
}

}
