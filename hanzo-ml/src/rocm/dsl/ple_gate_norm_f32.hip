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
    uint32 static_meta[20];
};


extern "C" __global__ void __launch_bounds__(256) ple_gate_norm_f_f32(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, const float* __restrict__ buffer_4, const float* __restrict__ buffer_5, float* buffer_6, float* buffer_7, const float* __restrict__ buffer_8, const uint32* __restrict__ buffer_9, const info_st* __restrict__ info_ptr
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
uint32 l_mut_26;
uint32 l_mut_66;
uint32 l_mut_94;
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
const float l_19 = buffer_0[l_18];
const uint32 l_20 = l_8 + l_mut_15;
const float l_21 = buffer_1[l_20];
const float l_22 = l_19 * l_19;
l_mut_13 = l_mut_13 + l_22;
const float l_23 = l_21 * l_21;
l_mut_14 = l_mut_14 + l_23;
l_mut_15 = l_mut_15 + blockDimGlobal;
}
const float l_24 = float(l_2);
const float l_25 = float(1.0) / l_24;
shared_memory_11[threadIdxGlobal] = l_mut_13;
__syncthreads();

l_mut_26 = uint32(128);
while (true) {
const bool l_27 = l_mut_26 > uint32(0);
const bool l_28 = !l_27;
if (l_28) {
break;}
const bool l_29 = threadIdxGlobal < l_mut_26;
if (l_29) {
const float l_30 = shared_memory_11[threadIdxGlobal];
const uint32 l_31 = threadIdxGlobal + l_mut_26;
const float l_32 = shared_memory_11[l_31];
const float l_33 = l_30 + l_32;
shared_memory_11[threadIdxGlobal] = l_33;
}
__syncthreads();

l_mut_26 = l_mut_26 >> uint32(1);
}
const float l_34 = shared_memory_11[uint32(0)];
shared_memory_12[threadIdxGlobal] = l_mut_14;
__syncthreads();

l_mut_26 = uint32(128);
while (true) {
const bool l_35 = l_mut_26 > uint32(0);
const bool l_36 = !l_35;
if (l_36) {
break;}
const bool l_37 = threadIdxGlobal < l_mut_26;
if (l_37) {
const float l_38 = shared_memory_12[threadIdxGlobal];
const uint32 l_39 = threadIdxGlobal + l_mut_26;
const float l_40 = shared_memory_12[l_39];
const float l_41 = l_38 + l_40;
shared_memory_12[threadIdxGlobal] = l_41;
}
__syncthreads();

l_mut_26 = l_mut_26 >> uint32(1);
}
const float l_42 = shared_memory_12[uint32(0)];
const float l_43 = l_34 * l_25;
const float l_44 = l_43 + l_3;
const float l_45 = sqrt(l_44);
const float l_46 = float(1.0) / l_45;
const float l_47 = l_42 * l_25;
const float l_48 = l_47 + l_3;
const float l_49 = sqrt(l_48);
const float l_50 = float(1.0) / l_49;
l_mut_14 = float(0.0);
l_mut_26 = threadIdxGlobal;
while (true) {
const bool l_51 = l_mut_26 < l_2;
const bool l_52 = !l_51;
if (l_52) {
break;}
const uint32 l_53 = l_8 + l_mut_26;
const float l_54 = buffer_0[l_53];
const float l_55 = l_54 * l_46;
const uint32 l_56 = l_9 + l_mut_26;
const float l_57 = buffer_3[l_56];
const float l_58 = l_55 * l_57;
const uint32 l_59 = l_8 + l_mut_26;
const float l_60 = buffer_1[l_59];
const float l_61 = l_60 * l_50;
const uint32 l_62 = l_9 + l_mut_26;
const float l_63 = buffer_4[l_62];
const float l_64 = l_61 * l_63;
const float l_65 = l_58 * l_64;
l_mut_14 = l_mut_14 + l_65;
l_mut_26 = l_mut_26 + blockDimGlobal;
}
shared_memory_11[threadIdxGlobal] = l_mut_14;
__syncthreads();

l_mut_66 = uint32(128);
while (true) {
const bool l_67 = l_mut_66 > uint32(0);
const bool l_68 = !l_67;
if (l_68) {
break;}
const bool l_69 = threadIdxGlobal < l_mut_66;
if (l_69) {
const float l_70 = shared_memory_11[threadIdxGlobal];
const uint32 l_71 = threadIdxGlobal + l_mut_66;
const float l_72 = shared_memory_11[l_71];
const float l_73 = l_70 + l_72;
shared_memory_11[threadIdxGlobal] = l_73;
}
__syncthreads();

l_mut_66 = l_mut_66 >> uint32(1);
}
const float l_74 = shared_memory_11[uint32(0)];
const float l_75 = sqrt(l_25);
const float l_76 = l_74 * l_75;
const bool l_77 = l_76 < float(0.0);
if (l_77) {
const float l_78 = -l_76;
l_mut_14 = l_78;
} else {
l_mut_14 = l_76;
}
l_mut_13 = float(9.999999974752427e-7);
const bool l_79 = l_mut_14 > float(9.999999974752427e-7);
if (l_79) {
l_mut_13 = l_mut_14;
}
l_mut_14 = float(0.0);
const bool l_80 = l_76 > float(0.0);
if (l_80) {
l_mut_14 = float(1.0);
} else {
const bool l_81 = l_76 < float(0.0);
if (l_81) {
l_mut_14 = float(-1.0);
}
}
const float l_82 = sqrt(l_mut_13);
const float l_83 = l_mut_14 * l_82;
const float l_84 = -l_83;
const float l_85 = exp(l_84);
const float l_86 = float(1.0) + l_85;
const float l_87 = float(1.0) / l_86;
l_mut_14 = float(0.0);
l_mut_66 = threadIdxGlobal;
while (true) {
const bool l_88 = l_mut_66 < l_2;
const bool l_89 = !l_88;
if (l_89) {
break;}
const uint32 l_90 = l_10 + l_mut_66;
const float l_91 = buffer_2[l_90];
const float l_92 = l_87 * l_91;
const float l_93 = l_92 * l_92;
l_mut_14 = l_mut_14 + l_93;
l_mut_66 = l_mut_66 + blockDimGlobal;
}
shared_memory_12[threadIdxGlobal] = l_mut_14;
__syncthreads();

l_mut_94 = uint32(128);
while (true) {
const bool l_95 = l_mut_94 > uint32(0);
const bool l_96 = !l_95;
if (l_96) {
break;}
const bool l_97 = threadIdxGlobal < l_mut_94;
if (l_97) {
const float l_98 = shared_memory_12[threadIdxGlobal];
const uint32 l_99 = threadIdxGlobal + l_mut_94;
const float l_100 = shared_memory_12[l_99];
const float l_101 = l_98 + l_100;
shared_memory_12[threadIdxGlobal] = l_101;
}
__syncthreads();

l_mut_94 = l_mut_94 >> uint32(1);
}
const float l_102 = shared_memory_12[uint32(0)];
const float l_103 = l_102 * l_25;
const float l_104 = l_103 + l_3;
const float l_105 = sqrt(l_104);
const float l_106 = float(1.0) / l_105;
l_mut_94 = threadIdxGlobal;
while (true) {
const bool l_107 = l_mut_94 < l_2;
const bool l_108 = !l_107;
if (l_108) {
break;}
const uint32 l_109 = l_10 + l_mut_94;
const float l_110 = buffer_2[l_109];
const float l_111 = l_87 * l_110;
const uint32 l_112 = l_8 + l_mut_94;
buffer_6[l_112] = l_111;
const float l_113 = l_111 * l_106;
const uint32 l_114 = l_9 + l_mut_94;
const float l_115 = buffer_5[l_114];
const float l_116 = l_113 * l_115;
const uint32 l_117 = l_8 + l_mut_94;
buffer_7[l_117] = l_116;
l_mut_94 = l_mut_94 + blockDimGlobal;
}

}
