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


extern "C" __global__ void __launch_bounds__(256) ple_ngram_hash(
    const uint32* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const uint32* __restrict__ buffer_2, const uint32* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, uint32* buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
) {
uint3 absoluteIdx = make_uint3(
    blockIdx.x * blockDim.x + threadIdx.x,
    blockIdx.y * blockDim.y + threadIdx.y,
    blockIdx.z * blockDim.z + threadIdx.z
);
uint32 idxGlobal = (
                absoluteIdx.z * gridDim.x * blockDim.x * gridDim.y * blockDim.y)
                + (absoluteIdx.y * gridDim.x * blockDim.x)
                + absoluteIdx.x;
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

uint32 l_mut_33;
uint32 l_mut_57;
bool l_mut_58;
uint32 l_mut_65;
const uint32 l_0 = buffer_6[uint32(0)];
const uint32 l_1 = buffer_6[uint32(1)];
const uint32 l_2 = buffer_6[uint32(2)];
const uint32 l_3 = buffer_6[uint32(3)];
const uint32 l_4 = buffer_6[uint32(4)];
const uint32 l_5 = l_0 * l_1;
const bool l_6 = idxGlobal >= l_5;
if (l_6) {
return;}
const uint32 l_7 = idxGlobal / l_1;
const uint32 l_8 = idxGlobal % l_1;
const uint32 l_9 = l_2 - uint32(1);
const uint32 l_10 = l_9 * l_3;
const uint32 l_11 = l_9 + l_1;
const uint32 l_12 = l_7 * l_11;
const uint32 l_13 = l_9 + l_8;
const uint32 l_14 = l_12 + l_13;
const uint32 l_15 = buffer_0[l_14];
const uint32 l_16 = buffer_1[uint32(0)];
const uint32 l_17 = l_15 & uint32(65535);
const uint32 l_18 = l_15 >> uint32(16);
const uint32 l_19 = l_16 & uint32(65535);
const uint32 l_20 = l_16 >> uint32(16);
const uint32 l_21 = l_17 * l_19;
const uint32 l_22 = l_17 * l_20;
const uint32 l_23 = l_18 * l_19;
const uint32 l_24 = l_21 >> uint32(16);
const uint32 l_25 = l_22 & uint32(65535);
const uint32 l_26 = l_24 + l_25;
const uint32 l_27 = l_23 & uint32(65535);
const uint32 l_28 = l_26 + l_27;
const uint32 l_29 = l_21 & uint32(65535);
const uint32 l_30 = l_28 & uint32(65535);
const uint32 l_31 = l_30 << uint32(16);
const uint32 l_32 = l_29 | l_31;
l_mut_33 = l_32;
const uint32 l_34 = buffer_1[uint32(0)];
const uint32 l_35 = buffer_2[uint32(0)];
const uint32 l_36 = l_15 & uint32(65535);
const uint32 l_37 = l_15 >> uint32(16);
const uint32 l_38 = l_34 & uint32(65535);
const uint32 l_39 = l_34 >> uint32(16);
const uint32 l_40 = l_36 * l_38;
const uint32 l_41 = l_36 * l_39;
const uint32 l_42 = l_37 * l_38;
const uint32 l_43 = l_37 * l_39;
const uint32 l_44 = l_40 >> uint32(16);
const uint32 l_45 = l_41 & uint32(65535);
const uint32 l_46 = l_44 + l_45;
const uint32 l_47 = l_42 & uint32(65535);
const uint32 l_48 = l_46 + l_47;
const uint32 l_49 = l_48 >> uint32(16);
const uint32 l_50 = l_41 >> uint32(16);
const uint32 l_51 = l_49 + l_50;
const uint32 l_52 = l_42 >> uint32(16);
const uint32 l_53 = l_51 + l_52;
const uint32 l_54 = l_53 + l_43;
const uint32 l_55 = l_15 * l_35;
const uint32 l_56 = l_54 + l_55;
l_mut_57 = l_56;
l_mut_58 = bool(false);
const uint32 l_59 = idxGlobal * l_10;

for (uint32 l_mut_60 = uint32(2); l_mut_60 <= l_2; ++l_mut_60) {
const uint32 l_61 = l_12 + l_13;
const uint32 l_62 = l_61 + uint32(1);
const uint32 l_63 = l_62 - l_mut_60;
const uint32 l_64 = buffer_0[l_63];
if (l_mut_58) {
l_mut_65 = l_4;
} else {
l_mut_65 = l_64;
}
const uint32 l_66 = l_mut_60 - uint32(1);
const uint32 l_67 = buffer_1[l_66];
const uint32 l_68 = l_mut_65 & uint32(65535);
const uint32 l_69 = l_mut_65 >> uint32(16);
const uint32 l_70 = l_67 & uint32(65535);
const uint32 l_71 = l_67 >> uint32(16);
const uint32 l_72 = l_68 * l_70;
const uint32 l_73 = l_68 * l_71;
const uint32 l_74 = l_69 * l_70;
const uint32 l_75 = l_72 >> uint32(16);
const uint32 l_76 = l_73 & uint32(65535);
const uint32 l_77 = l_75 + l_76;
const uint32 l_78 = l_74 & uint32(65535);
const uint32 l_79 = l_77 + l_78;
const uint32 l_80 = l_72 & uint32(65535);
const uint32 l_81 = l_79 & uint32(65535);
const uint32 l_82 = l_81 << uint32(16);
const uint32 l_83 = l_80 | l_82;
const uint32 l_84 = buffer_1[l_66];
const uint32 l_85 = buffer_2[l_66];
const uint32 l_86 = l_mut_65 & uint32(65535);
const uint32 l_87 = l_mut_65 >> uint32(16);
const uint32 l_88 = l_84 & uint32(65535);
const uint32 l_89 = l_84 >> uint32(16);
const uint32 l_90 = l_86 * l_88;
const uint32 l_91 = l_86 * l_89;
const uint32 l_92 = l_87 * l_88;
const uint32 l_93 = l_87 * l_89;
const uint32 l_94 = l_90 >> uint32(16);
const uint32 l_95 = l_91 & uint32(65535);
const uint32 l_96 = l_94 + l_95;
const uint32 l_97 = l_92 & uint32(65535);
const uint32 l_98 = l_96 + l_97;
const uint32 l_99 = l_98 >> uint32(16);
const uint32 l_100 = l_91 >> uint32(16);
const uint32 l_101 = l_99 + l_100;
const uint32 l_102 = l_92 >> uint32(16);
const uint32 l_103 = l_101 + l_102;
const uint32 l_104 = l_103 + l_93;
const uint32 l_105 = l_mut_65 * l_85;
const uint32 l_106 = l_104 + l_105;
l_mut_33 = l_mut_33 ^ l_83;
l_mut_57 = l_mut_57 ^ l_106;
const bool l_107 = l_64 == l_4;
if (l_107) {
l_mut_58 = bool(true);
}
const uint32 l_108 = l_mut_60 - uint32(2);
const uint32 l_109 = l_108 * l_3;
const uint32 l_110 = l_mut_60 - uint32(1);
const uint32 l_111 = l_110 * l_3;

for (uint32 l_mut_112 = l_109; l_mut_112 < l_111; ++l_mut_112) {
const uint32 l_113 = buffer_3[l_mut_112];
const uint32 l_114 = l_mut_57 % l_113;
l_mut_65 = l_114;

for (uint32 l_mut_115 = uint32(0); l_mut_115 < uint32(32); ++l_mut_115) {
const uint32 l_116 = uint32(31) - l_mut_115;
const uint32 l_117 = l_mut_33 >> l_116;
const uint32 l_118 = l_117 & uint32(1);
const uint32 l_119 = l_mut_65 >> uint32(31);
const bool l_120 = l_119 != uint32(0);
const uint32 l_121 = l_mut_65 << uint32(1);
const uint32 l_122 = l_121 | l_118;
const bool l_123 = l_122 >= l_113;
const bool l_124 = l_120 || l_123;
if (l_124) {
const uint32 l_125 = l_122 - l_113;
l_mut_65 = l_125;
} else {
l_mut_65 = l_122;
}
}
const uint32 l_126 = l_59 + l_mut_112;
const uint32 l_127 = buffer_4[l_mut_112];
const uint32 l_128 = l_mut_65 + l_127;
buffer_5[l_126] = l_128;
}
}

}
