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
    uint32 static_meta[18];
};


extern "C" __global__ void __launch_bounds__(128) moe_afq_down_weighted_f_f32(
    const float* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, const float* __restrict__ buffer_5, const float* __restrict__ buffer_6, float* buffer_7, const uint32* __restrict__ buffer_8, const info_st* __restrict__ info_ptr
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
float l_mut_41;
float l_mut_42;
uint32 l_mut_57;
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
const float l_38 = buffer_2[l_37];
const uint32 l_39 = l_31 + l_mut_36;
const float l_40 = buffer_3[l_39];
l_mut_41 = float(0.0);
l_mut_42 = float(0.0);
const uint32 l_43 = l_mut_36 * l_5;

for (uint32 l_mut_44 = uint32(0); l_mut_44 < l_16; ++l_mut_44) {
const uint32 l_45 = l_mut_44 * uint32(32);
const uint32 l_46 = l_43 + l_45;
const uint32 l_47 = l_46 + l_1;
const uint32 l_48 = l_47 * l_6;
const uint32 l_49 = l_48 / uint32(32);
const uint32 l_50 = l_48 % uint32(32);
const uint32 l_51 = uint32(1) << l_6;
const uint32 l_52 = l_51 - uint32(1);
const uint32 l_53 = l_28 + l_49;
const uint32 l_54 = buffer_1[l_53];
const uint32 l_55 = l_54 >> l_50;
const uint32 l_56 = l_55 & l_52;
l_mut_57 = l_56;
const uint32 l_58 = l_50 + l_6;
const bool l_59 = l_58 > uint32(32);
if (l_59) {
const uint32 l_60 = l_28 + l_49;
const uint32 l_61 = l_60 + uint32(1);
const uint32 l_62 = buffer_1[l_61];
const uint32 l_63 = uint32(32) - l_50;
const uint32 l_64 = l_62 << l_63;
const uint32 l_65 = l_64 & l_52;
l_mut_57 = l_mut_57 | l_65;
}
const float l_66 = float(l_mut_57);
const uint32 l_67 = l_34 + l_47;
const float l_68 = buffer_0[l_67];
const float l_69 = l_66 * l_68;
l_mut_41 = l_mut_41 + l_69;
l_mut_42 = l_mut_42 + l_68;
}
const float l_70 = l_38 * l_mut_41;
const float l_71 = l_40 * l_mut_42;
const float l_72 = l_70 + l_71;
l_mut_35 = l_mut_35 + l_72;
}
const uint32 l_73 = l_0 * uint32(32);
const uint32 l_74 = l_73 + l_1;
shared_memory_17[l_74] = l_mut_35;
__syncthreads();

const bool l_75 = l_1 < uint32(16);
if (l_75) {
const uint32 l_76 = l_73 + l_1;
const uint32 l_77 = l_73 + l_1;
const uint32 l_78 = l_77 + uint32(16);
const float l_79 = shared_memory_17[l_78];
const float l_80 = shared_memory_17[l_76];
const float l_81 = l_80 + l_79;
shared_memory_17[l_76] = l_81;
}
__syncthreads();

const bool l_82 = l_1 < uint32(8);
if (l_82) {
const uint32 l_83 = l_73 + l_1;
const uint32 l_84 = l_73 + l_1;
const uint32 l_85 = l_84 + uint32(8);
const float l_86 = shared_memory_17[l_85];
const float l_87 = shared_memory_17[l_83];
const float l_88 = l_87 + l_86;
shared_memory_17[l_83] = l_88;
}
__syncthreads();

const bool l_89 = l_1 < uint32(4);
if (l_89) {
const uint32 l_90 = l_73 + l_1;
const uint32 l_91 = l_73 + l_1;
const uint32 l_92 = l_91 + uint32(4);
const float l_93 = shared_memory_17[l_92];
const float l_94 = shared_memory_17[l_90];
const float l_95 = l_94 + l_93;
shared_memory_17[l_90] = l_95;
}
__syncthreads();

const bool l_96 = l_1 < uint32(2);
if (l_96) {
const uint32 l_97 = l_73 + l_1;
const uint32 l_98 = l_73 + l_1;
const uint32 l_99 = l_98 + uint32(2);
const float l_100 = shared_memory_17[l_99];
const float l_101 = shared_memory_17[l_97];
const float l_102 = l_101 + l_100;
shared_memory_17[l_97] = l_102;
}
__syncthreads();

const bool l_103 = l_1 < uint32(1);
if (l_103) {
const uint32 l_104 = l_73 + uint32(1);
const float l_105 = shared_memory_17[l_104];
const float l_106 = shared_memory_17[l_73];
const float l_107 = l_106 + l_105;
shared_memory_17[l_73] = l_107;
}
__syncthreads();

const float l_108 = shared_memory_17[l_73];
__syncthreads();

const float l_109 = l_25 * l_108;
l_mut_18 = l_mut_18 + l_109;
}
const bool l_110 = l_1 == uint32(0);
const bool l_111 = l_9 < l_2;
const bool l_112 = l_110 && l_111;
if (l_112) {
const bool l_113 = l_7 != uint32(0);
if (l_113) {
const uint32 l_114 = blockIdx.y * l_2;
const uint32 l_115 = l_114 + l_9;
const float l_116 = buffer_6[l_115];
l_mut_18 = l_mut_18 + l_116;
}
const uint32 l_117 = blockIdx.y * l_2;
const uint32 l_118 = l_117 + l_9;
buffer_7[l_118] = l_mut_18;
}

}
