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


extern "C" __global__ void __launch_bounds__(256) qsa_topk_expand(
    const float* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, uint32* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockIdxGlobal = (blockIdx.z * gridDim.y * gridDim.x) + (blockIdx.y * gridDim.x) + blockIdx.x;
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 256, 1024 bytes
uint32 *shared_memory_16 = reinterpret_cast<uint32*>(&dynamic_shared_mem[0]);
// Shared array size: 4, 16 bytes
uint32 *shared_memory_17 = reinterpret_cast<uint32*>(&dynamic_shared_mem[1024]);
// Shared array size: 256, 1024 bytes
uint32 *shared_memory_18 = reinterpret_cast<uint32*>(&dynamic_shared_mem[1040]);
// Shared array size: 256, 1024 bytes
uint32 *shared_memory_19 = reinterpret_cast<uint32*>(&dynamic_shared_mem[2064]);
uint32 l_mut_21;
uint32 l_mut_24;
uint32 l_mut_42;
float l_mut_59;
uint32 l_mut_73;
uint32 l_mut_74;
uint32 l_mut_75;
uint32 l_mut_76;
const uint32 l_0 = buffer_3[uint32(0)];
const uint32 l_1 = buffer_3[uint32(1)];
const uint32 l_2 = buffer_3[uint32(2)];
const uint32 l_3 = buffer_3[uint32(3)];
const uint32 l_4 = buffer_3[uint32(4)];
const bool l_5 = blockIdxGlobal >= l_0;
if (l_5) {
return;}
const uint32 l_6 = blockIdxGlobal * l_1;
const uint32 l_7 = blockIdxGlobal * l_4;
const uint32 l_8 = blockIdxGlobal * uint32(3);
const uint32 l_9 = buffer_1[l_8];
const uint32 l_10 = blockIdxGlobal * uint32(3);
const uint32 l_11 = l_10 + uint32(1);
const uint32 l_12 = buffer_1[l_11];
const uint32 l_13 = blockIdxGlobal * uint32(3);
const uint32 l_14 = l_13 + uint32(2);
const uint32 l_15 = buffer_1[l_14];
const bool l_20 = l_9 <= l_2;
if (l_20) {
l_mut_21 = threadIdxGlobal;
while (true) {
const bool l_22 = l_mut_21 < l_9;
const bool l_23 = !l_22;
if (l_23) {
break;}
l_mut_24 = uint32(0);
while (true) {
const bool l_25 = l_mut_24 < l_3;
const bool l_26 = !l_25;
if (l_26) {
break;}
const uint32 l_27 = l_mut_21 * l_3;
const uint32 l_28 = l_27 + l_mut_24;
const bool l_29 = l_28 < l_4;
if (l_29) {
const uint32 l_30 = l_7 + l_28;
const uint32 l_31 = l_mut_21 * l_3;
const uint32 l_32 = l_31 + l_mut_24;
buffer_2[l_30] = l_32;
}
l_mut_24 = l_mut_24 + uint32(1);
}
l_mut_21 = l_mut_21 + uint32(256);
}
const uint32 l_33 = l_9 * l_3;
l_mut_24 = threadIdxGlobal;
while (true) {
const bool l_34 = l_mut_24 < l_15;
const bool l_35 = !l_34;
if (l_35) {
break;}
const uint32 l_36 = l_33 + l_mut_24;
const bool l_37 = l_36 < l_4;
if (l_37) {
const uint32 l_38 = l_7 + l_36;
const uint32 l_39 = l_12 + l_mut_24;
buffer_2[l_38] = l_39;
}
l_mut_24 = l_mut_24 + uint32(256);
}
const uint32 l_40 = l_33 + l_15;
const uint32 l_41 = l_40 + threadIdxGlobal;
l_mut_42 = l_41;
while (true) {
const bool l_43 = l_mut_42 < l_4;
const bool l_44 = !l_43;
if (l_44) {
break;}
const uint32 l_45 = l_7 + l_mut_42;
buffer_2[l_45] = uint32(4294967295);
l_mut_42 = l_mut_42 + uint32(256);
}
return;}
const bool l_46 = threadIdxGlobal == uint32(0);
if (l_46) {
shared_memory_17[uint32(0)] = uint32(0);
shared_memory_17[uint32(1)] = uint32(0);
shared_memory_17[uint32(2)] = l_2;
shared_memory_17[uint32(3)] = uint32(0);
}
__syncthreads();

l_mut_42 = uint32(0);
while (true) {
const bool l_47 = l_mut_42 < uint32(4);
const bool l_48 = !l_47;
if (l_48) {
break;}
const uint32 l_49 = l_mut_42 * uint32(8);
const uint32 l_50 = uint32(24) - l_49;
uint32* l_51 = &shared_memory_16[threadIdxGlobal];
uint32 _tmp_0 = atomicExch(l_51, uint32(0));
__syncthreads();

const uint32 l_52 = shared_memory_17[uint32(0)];
const uint32 l_53 = shared_memory_17[uint32(1)];
l_mut_24 = threadIdxGlobal;
while (true) {
const bool l_54 = l_mut_24 < l_9;
const bool l_55 = !l_54;
if (l_55) {
break;}
const uint32 l_56 = l_6 + l_mut_24;
const float l_57 = buffer_0[l_56];
l_mut_21 = uint32(4294967295);
const bool l_58 = l_57 == l_57;
if (l_58) {
l_mut_59 = l_57;
const bool l_60 = l_mut_59 == float(0.0);
if (l_60) {
l_mut_59 = float(0.0);
}
const uint32 l_61 = reinterpret_cast<uint32 const&>(l_mut_59);
const uint32 l_62 = l_61 & uint32(2147483648);
const bool l_63 = l_62 != uint32(0);
if (l_63) {
l_mut_21 = l_61;
} else {
const uint32 l_64 = uint32(2147483647) - l_61;
l_mut_21 = l_64;
}
}
const uint32 l_65 = l_mut_21 & l_53;
const bool l_66 = l_65 == l_52;
if (l_66) {
const uint32 l_67 = l_mut_21 >> l_50;
const uint32 l_68 = l_67 & uint32(255);
uint32* l_69 = &shared_memory_16[l_68];
const uint32 l_70 = atomicAdd(l_69, uint32(1));
}
l_mut_24 = l_mut_24 + uint32(256);
}
__syncthreads();

const bool l_71 = threadIdxGlobal == uint32(0);
if (l_71) {
const uint32 l_72 = shared_memory_17[uint32(2)];
l_mut_21 = uint32(0);
l_mut_73 = uint32(255);
l_mut_74 = uint32(0);
l_mut_75 = uint32(0);
l_mut_76 = uint32(0);
while (true) {
const bool l_77 = l_mut_76 < uint32(256);
const bool l_78 = !l_77;
if (l_78) {
break;}
const bool l_79 = l_mut_75 == uint32(0);
if (l_79) {
uint32* l_80 = &shared_memory_16[l_mut_76];
const uint32 l_81 = atomicAdd(l_80, uint32(0));
const uint32 l_82 = l_mut_21 + l_81;
const bool l_83 = l_82 >= l_72;
if (l_83) {
l_mut_73 = l_mut_76;
l_mut_74 = l_mut_21;
l_mut_75 = uint32(1);
}
l_mut_21 = l_mut_21 + l_81;
}
l_mut_76 = l_mut_76 + uint32(1);
}
const uint32 l_84 = l_mut_73 << l_50;
const uint32 l_85 = l_52 | l_84;
shared_memory_17[uint32(0)] = l_85;
const uint32 l_86 = uint32(255) << l_50;
const uint32 l_87 = l_53 | l_86;
shared_memory_17[uint32(1)] = l_87;
const uint32 l_88 = l_72 - l_mut_74;
shared_memory_17[uint32(2)] = l_88;
}
__syncthreads();

l_mut_42 = l_mut_42 + uint32(1);
}
const uint32 l_89 = shared_memory_17[uint32(0)];
l_mut_76 = uint32(0);
while (true) {
const bool l_90 = l_mut_76 < l_9;
const bool l_91 = !l_90;
if (l_91) {
break;}
const uint32 l_92 = l_mut_76 + threadIdxGlobal;
l_mut_75 = uint32(0);
const bool l_93 = l_92 < l_9;
if (l_93) {
const uint32 l_94 = l_6 + l_92;
const float l_95 = buffer_0[l_94];
l_mut_74 = uint32(4294967295);
const bool l_96 = l_95 == l_95;
if (l_96) {
l_mut_59 = l_95;
const bool l_97 = l_mut_59 == float(0.0);
if (l_97) {
l_mut_59 = float(0.0);
}
const uint32 l_98 = reinterpret_cast<uint32 const&>(l_mut_59);
const uint32 l_99 = l_98 & uint32(2147483648);
const bool l_100 = l_99 != uint32(0);
if (l_100) {
l_mut_74 = l_98;
} else {
const uint32 l_101 = uint32(2147483647) - l_98;
l_mut_74 = l_101;
}
}
const bool l_102 = l_mut_74 < l_89;
if (l_102) {
l_mut_75 = uint32(1);
} else {
const bool l_103 = l_mut_74 == l_89;
if (l_103) {
l_mut_75 = uint32(2);
}
}
}
shared_memory_18[threadIdxGlobal] = l_mut_75;
__syncthreads();

const bool l_104 = threadIdxGlobal == uint32(0);
if (l_104) {
const uint32 l_105 = shared_memory_17[uint32(3)];
l_mut_75 = l_105;
const uint32 l_106 = shared_memory_17[uint32(2)];
l_mut_74 = l_106;
l_mut_73 = uint32(0);
while (true) {
const bool l_107 = l_mut_73 < uint32(256);
const bool l_108 = !l_107;
if (l_108) {
break;}
const uint32 l_109 = shared_memory_18[l_mut_73];
const bool l_110 = l_109 == uint32(1);
if (l_110) {
shared_memory_19[l_mut_73] = l_mut_75;
l_mut_75 = l_mut_75 + uint32(1);
} else {
const bool l_111 = l_109 == uint32(2);
const bool l_112 = l_mut_74 > uint32(0);
const bool l_113 = l_111 && l_112;
if (l_113) {
shared_memory_19[l_mut_73] = l_mut_75;
l_mut_75 = l_mut_75 + uint32(1);
l_mut_74 = l_mut_74 - uint32(1);
} else {
shared_memory_19[l_mut_73] = uint32(4294967295);
}
}
l_mut_73 = l_mut_73 + uint32(1);
}
shared_memory_17[uint32(3)] = l_mut_75;
shared_memory_17[uint32(2)] = l_mut_74;
}
__syncthreads();

const uint32 l_114 = shared_memory_19[threadIdxGlobal];
const bool l_115 = l_114 != uint32(4294967295);
if (l_115) {
l_mut_75 = uint32(0);
while (true) {
const bool l_116 = l_mut_75 < l_3;
const bool l_117 = !l_116;
if (l_117) {
break;}
const uint32 l_118 = l_114 * l_3;
const uint32 l_119 = l_118 + l_mut_75;
const bool l_120 = l_119 < l_4;
if (l_120) {
const uint32 l_121 = l_7 + l_119;
const uint32 l_122 = l_92 * l_3;
const uint32 l_123 = l_122 + l_mut_75;
buffer_2[l_121] = l_123;
}
l_mut_75 = l_mut_75 + uint32(1);
}
}
__syncthreads();

l_mut_76 = l_mut_76 + uint32(256);
}
const uint32 l_124 = l_2 * l_3;
l_mut_75 = threadIdxGlobal;
while (true) {
const bool l_125 = l_mut_75 < l_15;
const bool l_126 = !l_125;
if (l_126) {
break;}
const uint32 l_127 = l_124 + l_mut_75;
const bool l_128 = l_127 < l_4;
if (l_128) {
const uint32 l_129 = l_7 + l_127;
const uint32 l_130 = l_12 + l_mut_75;
buffer_2[l_129] = l_130;
}
l_mut_75 = l_mut_75 + uint32(256);
}
const uint32 l_131 = l_124 + l_15;
const uint32 l_132 = l_131 + threadIdxGlobal;
l_mut_74 = l_132;
while (true) {
const bool l_133 = l_mut_74 < l_4;
const bool l_134 = !l_133;
if (l_134) {
break;}
const uint32 l_135 = l_7 + l_mut_74;
buffer_2[l_135] = uint32(4294967295);
l_mut_74 = l_mut_74 + uint32(256);
}

}
