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
    uint32 static_meta[20];
};


extern "C" __global__ void __launch_bounds__(256) ple_gate_norm_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const float* __restrict__ buffer_3, const float* __restrict__ buffer_4, const float* __restrict__ buffer_5, __hip_bfloat16* buffer_6, __hip_bfloat16* buffer_7, const float* __restrict__ buffer_8, const uint32* __restrict__ buffer_9, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockDimGlobal = blockDim.x * blockDim.y * blockDim.z;
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 256, 1024 bytes
float *shared_memory_11 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 256, 1024 bytes
float *shared_memory_12 = reinterpret_cast<float*>(&dynamic_shared_mem[1024]);
float l_mut_13;
float l_mut_14;
uint32 l_mut_15;
uint32 l_mut_28;
uint32 l_mut_70;
uint32 l_mut_99;
const uint32 l_0 = buffer_9[uint32(0)];
const uint32 l_1 = buffer_9[uint32(1)];
const uint32 l_2 = buffer_9[uint32(2)];
const float l_3 = buffer_8[uint32(0)];
const uint32 l_4 = l_0 * l_1;
const bool l_5 = blockIdx.x >= l_4;
if (l_5) {
return;}
const uint32 l_6 = blockIdx.x / l_1;
const uint32 l_7 = blockIdx.x % l_1;
const uint32 l_8 = blockIdx.x * l_2;
const uint32 l_9 = l_7 * l_2;
const uint32 l_10 = l_6 * l_2;
l_mut_13 = float(0.0);
l_mut_14 = float(0.0);
l_mut_15 = threadIdxGlobal;
while (true) {
const bool l_16 = l_mut_15 < l_2;
const bool l_17 = !l_16;
if (l_17) {
break;}
const uint32 l_18 = l_8 + l_mut_15;
const __hip_bfloat16 l_19 = buffer_0[l_18];
const float l_20 = float(l_19);
const uint32 l_21 = l_8 + l_mut_15;
const __hip_bfloat16 l_22 = buffer_1[l_21];
const float l_23 = float(l_22);
const float l_24 = l_20 * l_20;
l_mut_13 = l_mut_13 + l_24;
const float l_25 = l_23 * l_23;
l_mut_14 = l_mut_14 + l_25;
l_mut_15 = l_mut_15 + blockDimGlobal;
}
const float l_26 = float(l_2);
const float l_27 = float(1.0) / l_26;
shared_memory_11[threadIdxGlobal] = l_mut_13;
__syncthreads();

l_mut_28 = uint32(128);
while (true) {
const bool l_29 = l_mut_28 > uint32(0);
const bool l_30 = !l_29;
if (l_30) {
break;}
const bool l_31 = threadIdxGlobal < l_mut_28;
if (l_31) {
const float l_32 = shared_memory_11[threadIdxGlobal];
const uint32 l_33 = threadIdxGlobal + l_mut_28;
const float l_34 = shared_memory_11[l_33];
const float l_35 = l_32 + l_34;
shared_memory_11[threadIdxGlobal] = l_35;
}
__syncthreads();

l_mut_28 = l_mut_28 >> uint32(1);
}
const float l_36 = shared_memory_11[uint32(0)];
shared_memory_12[threadIdxGlobal] = l_mut_14;
__syncthreads();

l_mut_28 = uint32(128);
while (true) {
const bool l_37 = l_mut_28 > uint32(0);
const bool l_38 = !l_37;
if (l_38) {
break;}
const bool l_39 = threadIdxGlobal < l_mut_28;
if (l_39) {
const float l_40 = shared_memory_12[threadIdxGlobal];
const uint32 l_41 = threadIdxGlobal + l_mut_28;
const float l_42 = shared_memory_12[l_41];
const float l_43 = l_40 + l_42;
shared_memory_12[threadIdxGlobal] = l_43;
}
__syncthreads();

l_mut_28 = l_mut_28 >> uint32(1);
}
const float l_44 = shared_memory_12[uint32(0)];
const float l_45 = l_36 * l_27;
const float l_46 = l_45 + l_3;
const float l_47 = sqrt(l_46);
const float l_48 = float(1.0) / l_47;
const float l_49 = l_44 * l_27;
const float l_50 = l_49 + l_3;
const float l_51 = sqrt(l_50);
const float l_52 = float(1.0) / l_51;
l_mut_14 = float(0.0);
l_mut_28 = threadIdxGlobal;
while (true) {
const bool l_53 = l_mut_28 < l_2;
const bool l_54 = !l_53;
if (l_54) {
break;}
const uint32 l_55 = l_8 + l_mut_28;
const __hip_bfloat16 l_56 = buffer_0[l_55];
const float l_57 = float(l_56);
const float l_58 = l_57 * l_48;
const uint32 l_59 = l_9 + l_mut_28;
const float l_60 = buffer_3[l_59];
const float l_61 = l_58 * l_60;
const uint32 l_62 = l_8 + l_mut_28;
const __hip_bfloat16 l_63 = buffer_1[l_62];
const float l_64 = float(l_63);
const float l_65 = l_64 * l_52;
const uint32 l_66 = l_9 + l_mut_28;
const float l_67 = buffer_4[l_66];
const float l_68 = l_65 * l_67;
const float l_69 = l_61 * l_68;
l_mut_14 = l_mut_14 + l_69;
l_mut_28 = l_mut_28 + blockDimGlobal;
}
shared_memory_11[threadIdxGlobal] = l_mut_14;
__syncthreads();

l_mut_70 = uint32(128);
while (true) {
const bool l_71 = l_mut_70 > uint32(0);
const bool l_72 = !l_71;
if (l_72) {
break;}
const bool l_73 = threadIdxGlobal < l_mut_70;
if (l_73) {
const float l_74 = shared_memory_11[threadIdxGlobal];
const uint32 l_75 = threadIdxGlobal + l_mut_70;
const float l_76 = shared_memory_11[l_75];
const float l_77 = l_74 + l_76;
shared_memory_11[threadIdxGlobal] = l_77;
}
__syncthreads();

l_mut_70 = l_mut_70 >> uint32(1);
}
const float l_78 = shared_memory_11[uint32(0)];
const float l_79 = sqrt(l_27);
const float l_80 = l_78 * l_79;
const bool l_81 = l_80 < float(0.0);
if (l_81) {
const float l_82 = -l_80;
l_mut_14 = l_82;
} else {
l_mut_14 = l_80;
}
l_mut_13 = float(9.999999974752427e-7);
const bool l_83 = l_mut_14 > float(9.999999974752427e-7);
if (l_83) {
l_mut_13 = l_mut_14;
}
l_mut_14 = float(0.0);
const bool l_84 = l_80 > float(0.0);
if (l_84) {
l_mut_14 = float(1.0);
} else {
const bool l_85 = l_80 < float(0.0);
if (l_85) {
l_mut_14 = float(-1.0);
}
}
const float l_86 = sqrt(l_mut_13);
const float l_87 = l_mut_14 * l_86;
const float l_88 = -l_87;
const float l_89 = exp(l_88);
const float l_90 = float(1.0) + l_89;
const float l_91 = float(1.0) / l_90;
l_mut_14 = float(0.0);
l_mut_70 = threadIdxGlobal;
while (true) {
const bool l_92 = l_mut_70 < l_2;
const bool l_93 = !l_92;
if (l_93) {
break;}
const uint32 l_94 = l_10 + l_mut_70;
const __hip_bfloat16 l_95 = buffer_2[l_94];
const float l_96 = float(l_95);
const float l_97 = l_91 * l_96;
const float l_98 = l_97 * l_97;
l_mut_14 = l_mut_14 + l_98;
l_mut_70 = l_mut_70 + blockDimGlobal;
}
shared_memory_12[threadIdxGlobal] = l_mut_14;
__syncthreads();

l_mut_99 = uint32(128);
while (true) {
const bool l_100 = l_mut_99 > uint32(0);
const bool l_101 = !l_100;
if (l_101) {
break;}
const bool l_102 = threadIdxGlobal < l_mut_99;
if (l_102) {
const float l_103 = shared_memory_12[threadIdxGlobal];
const uint32 l_104 = threadIdxGlobal + l_mut_99;
const float l_105 = shared_memory_12[l_104];
const float l_106 = l_103 + l_105;
shared_memory_12[threadIdxGlobal] = l_106;
}
__syncthreads();

l_mut_99 = l_mut_99 >> uint32(1);
}
const float l_107 = shared_memory_12[uint32(0)];
const float l_108 = l_107 * l_27;
const float l_109 = l_108 + l_3;
const float l_110 = sqrt(l_109);
const float l_111 = float(1.0) / l_110;
l_mut_99 = threadIdxGlobal;
while (true) {
const bool l_112 = l_mut_99 < l_2;
const bool l_113 = !l_112;
if (l_113) {
break;}
const uint32 l_114 = l_10 + l_mut_99;
const __hip_bfloat16 l_115 = buffer_2[l_114];
const float l_116 = float(l_115);
const float l_117 = l_91 * l_116;
const __hip_bfloat16 l_118 = __hip_bfloat16(l_117);
const uint32 l_119 = l_8 + l_mut_99;
buffer_6[l_119] = l_118;
const float l_120 = float(l_118);
const float l_121 = l_120 * l_111;
const uint32 l_122 = l_9 + l_mut_99;
const float l_123 = buffer_5[l_122];
const float l_124 = l_121 * l_123;
const uint32 l_125 = l_8 + l_mut_99;
const __hip_bfloat16 l_126 = __hip_bfloat16(l_124);
buffer_7[l_125] = l_126;
l_mut_99 = l_mut_99 + blockDimGlobal;
}

}
