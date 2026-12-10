#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void ple_ngram_hash(
    const device uint * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device uint * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    device uint * buffer_5 [[buffer(5)]],
    const device uint * buffer_6 [[buffer(6)]],
    constant info_st& info [[buffer(7)]],
    uint3 thread_pos_in_grid [[thread_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
uint thread_index_in_grid = (
                thread_pos_in_grid.z * threadgroups_per_grid.x * threads_per_threadgroup.x * threadgroups_per_grid.y * threads_per_threadgroup.y)
                + (thread_pos_in_grid.y * threadgroups_per_grid.x * threads_per_threadgroup.x)
                + thread_pos_in_grid.x;
uint l_mut_33;
uint l_mut_57;
bool l_mut_58;
uint l_mut_65;
const uint l_0 = buffer_6[uint(0)];
const uint l_1 = buffer_6[uint(1)];
const uint l_2 = buffer_6[uint(2)];
const uint l_3 = buffer_6[uint(3)];
const uint l_4 = buffer_6[uint(4)];
const uint l_5 = l_0 * l_1;
const bool l_6 = thread_index_in_grid >= l_5;
if (l_6) {
return;}
const uint l_7 = thread_index_in_grid / l_1;
const uint l_8 = thread_index_in_grid % l_1;
const uint l_9 = l_2 - uint(1);
const uint l_10 = l_9 * l_3;
const uint l_11 = l_9 + l_1;
const uint l_12 = l_7 * l_11;
const uint l_13 = l_9 + l_8;
const uint l_14 = l_12 + l_13;
const uint l_15 = buffer_0[l_14];
const uint l_16 = buffer_1[uint(0)];
const uint l_17 = l_15 & uint(65535);
const uint l_18 = l_15 >> uint(16);
const uint l_19 = l_16 & uint(65535);
const uint l_20 = l_16 >> uint(16);
const uint l_21 = l_17 * l_19;
const uint l_22 = l_17 * l_20;
const uint l_23 = l_18 * l_19;
const uint l_24 = l_21 >> uint(16);
const uint l_25 = l_22 & uint(65535);
const uint l_26 = l_24 + l_25;
const uint l_27 = l_23 & uint(65535);
const uint l_28 = l_26 + l_27;
const uint l_29 = l_21 & uint(65535);
const uint l_30 = l_28 & uint(65535);
const uint l_31 = l_30 << uint(16);
const uint l_32 = l_29 | l_31;
l_mut_33 = l_32;
const uint l_34 = buffer_1[uint(0)];
const uint l_35 = buffer_2[uint(0)];
const uint l_36 = l_15 & uint(65535);
const uint l_37 = l_15 >> uint(16);
const uint l_38 = l_34 & uint(65535);
const uint l_39 = l_34 >> uint(16);
const uint l_40 = l_36 * l_38;
const uint l_41 = l_36 * l_39;
const uint l_42 = l_37 * l_38;
const uint l_43 = l_37 * l_39;
const uint l_44 = l_40 >> uint(16);
const uint l_45 = l_41 & uint(65535);
const uint l_46 = l_44 + l_45;
const uint l_47 = l_42 & uint(65535);
const uint l_48 = l_46 + l_47;
const uint l_49 = l_48 >> uint(16);
const uint l_50 = l_41 >> uint(16);
const uint l_51 = l_49 + l_50;
const uint l_52 = l_42 >> uint(16);
const uint l_53 = l_51 + l_52;
const uint l_54 = l_53 + l_43;
const uint l_55 = l_15 * l_35;
const uint l_56 = l_54 + l_55;
l_mut_57 = l_56;
l_mut_58 = bool(false);
const uint l_59 = thread_index_in_grid * l_10;

for (uint l_mut_60 = uint(2); l_mut_60 <= l_2; ++l_mut_60) {
const uint l_61 = l_12 + l_13;
const uint l_62 = l_61 + uint(1);
const uint l_63 = l_62 - l_mut_60;
const uint l_64 = buffer_0[l_63];
if (l_mut_58) {
l_mut_65 = l_4;
} else {
l_mut_65 = l_64;
}
const uint l_66 = l_mut_60 - uint(1);
const uint l_67 = buffer_1[l_66];
const uint l_68 = l_mut_65 & uint(65535);
const uint l_69 = l_mut_65 >> uint(16);
const uint l_70 = l_67 & uint(65535);
const uint l_71 = l_67 >> uint(16);
const uint l_72 = l_68 * l_70;
const uint l_73 = l_68 * l_71;
const uint l_74 = l_69 * l_70;
const uint l_75 = l_72 >> uint(16);
const uint l_76 = l_73 & uint(65535);
const uint l_77 = l_75 + l_76;
const uint l_78 = l_74 & uint(65535);
const uint l_79 = l_77 + l_78;
const uint l_80 = l_72 & uint(65535);
const uint l_81 = l_79 & uint(65535);
const uint l_82 = l_81 << uint(16);
const uint l_83 = l_80 | l_82;
const uint l_84 = buffer_1[l_66];
const uint l_85 = buffer_2[l_66];
const uint l_86 = l_mut_65 & uint(65535);
const uint l_87 = l_mut_65 >> uint(16);
const uint l_88 = l_84 & uint(65535);
const uint l_89 = l_84 >> uint(16);
const uint l_90 = l_86 * l_88;
const uint l_91 = l_86 * l_89;
const uint l_92 = l_87 * l_88;
const uint l_93 = l_87 * l_89;
const uint l_94 = l_90 >> uint(16);
const uint l_95 = l_91 & uint(65535);
const uint l_96 = l_94 + l_95;
const uint l_97 = l_92 & uint(65535);
const uint l_98 = l_96 + l_97;
const uint l_99 = l_98 >> uint(16);
const uint l_100 = l_91 >> uint(16);
const uint l_101 = l_99 + l_100;
const uint l_102 = l_92 >> uint(16);
const uint l_103 = l_101 + l_102;
const uint l_104 = l_103 + l_93;
const uint l_105 = l_mut_65 * l_85;
const uint l_106 = l_104 + l_105;
l_mut_33 = l_mut_33 ^ l_83;
l_mut_57 = l_mut_57 ^ l_106;
const bool l_107 = l_64 == l_4;
if (l_107) {
l_mut_58 = bool(true);
}
const uint l_108 = l_mut_60 - uint(2);
const uint l_109 = l_108 * l_3;
const uint l_110 = l_mut_60 - uint(1);
const uint l_111 = l_110 * l_3;

for (uint l_mut_112 = l_109; l_mut_112 < l_111; ++l_mut_112) {
const uint l_113 = buffer_3[l_mut_112];
const uint l_114 = l_mut_57 % l_113;
l_mut_65 = l_114;

for (uint l_mut_115 = uint(0); l_mut_115 < uint(32); ++l_mut_115) {
const uint l_116 = uint(31) - l_mut_115;
const uint l_117 = l_mut_33 >> l_116;
const uint l_118 = l_117 & uint(1);
const uint l_119 = l_mut_65 >> uint(31);
const bool l_120 = l_119 != uint(0);
const uint l_121 = l_mut_65 << uint(1);
const uint l_122 = l_121 | l_118;
const bool l_123 = l_122 >= l_113;
const bool l_124 = l_120 || l_123;
if (l_124) {
const uint l_125 = l_122 - l_113;
l_mut_65 = l_125;
} else {
l_mut_65 = l_122;
}
}
const uint l_126 = l_59 + l_mut_112;
const uint l_127 = buffer_4[l_mut_112];
const uint l_128 = l_mut_65 + l_127;
buffer_5[l_126] = l_128;
}
}

}
