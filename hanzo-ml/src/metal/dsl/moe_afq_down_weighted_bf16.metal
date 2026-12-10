#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[18];
};

[[kernel]]
void moe_afq_down_weighted_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device bfloat * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    const device float * buffer_5 [[buffer(5)]],
    const device bfloat * buffer_6 [[buffer(6)]],
    device bfloat * buffer_7 [[buffer(7)]],
    const device uint * buffer_8 [[buffer(8)]],
    constant info_st& info [[buffer(9)]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
threadgroup uchar dynamic_shared_mem[512];
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_17 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
uint l_mut_11;
float l_mut_18;
float l_mut_35;
float l_mut_43;
float l_mut_44;
uint l_mut_59;
const uint l_0 = thread_pos_in_threadgroup.x / uint(32);
const uint l_1 = thread_pos_in_threadgroup.x % uint(32);
const uint l_2 = buffer_8[uint(1)];
const uint l_3 = buffer_8[uint(2)];
const uint l_4 = buffer_8[uint(3)];
const uint l_5 = buffer_8[uint(4)];
const uint l_6 = buffer_8[uint(5)];
const uint l_7 = buffer_8[uint(6)];
const uint l_8 = threadgroup_pos_in_grid.x * uint(4);
const uint l_9 = l_8 + l_0;
const bool l_10 = l_9 < l_2;
if (l_10) {
l_mut_11 = l_9;
} else {
const uint l_12 = l_2 - uint(1);
l_mut_11 = l_12;
}
const uint l_13 = l_3 * l_6;
const uint l_14 = l_13 / uint(32);
const uint l_15 = l_3 / l_5;
const uint l_16 = l_5 / uint(32);
l_mut_18 = float(0.0);

for (uint l_mut_19 = uint(0); l_mut_19 < l_4; ++l_mut_19) {
const uint l_20 = threadgroup_pos_in_grid.y * l_4;
const uint l_21 = l_20 + l_mut_19;
const uint l_22 = buffer_4[l_21];
const uint l_23 = threadgroup_pos_in_grid.y * l_4;
const uint l_24 = l_23 + l_mut_19;
const float l_25 = buffer_5[l_24];
const uint l_26 = l_22 * l_2;
const uint l_27 = l_26 + l_mut_11;
const uint l_28 = l_27 * l_14;
const uint l_29 = l_22 * l_2;
const uint l_30 = l_29 + l_mut_11;
const uint l_31 = l_30 * l_15;
const uint l_32 = threadgroup_pos_in_grid.y * l_4;
const uint l_33 = l_32 + l_mut_19;
const uint l_34 = l_33 * l_3;
l_mut_35 = float(0.0);

for (uint l_mut_36 = uint(0); l_mut_36 < l_15; ++l_mut_36) {
const uint l_37 = l_31 + l_mut_36;
const bfloat l_38 = buffer_2[l_37];
const float l_39 = float(l_38);
const uint l_40 = l_31 + l_mut_36;
const bfloat l_41 = buffer_3[l_40];
const float l_42 = float(l_41);
l_mut_43 = float(0.0);
l_mut_44 = float(0.0);
const uint l_45 = l_mut_36 * l_5;

for (uint l_mut_46 = uint(0); l_mut_46 < l_16; ++l_mut_46) {
const uint l_47 = l_mut_46 * uint(32);
const uint l_48 = l_45 + l_47;
const uint l_49 = l_48 + l_1;
const uint l_50 = l_49 * l_6;
const uint l_51 = l_50 / uint(32);
const uint l_52 = l_50 % uint(32);
const uint l_53 = uint(1) << l_6;
const uint l_54 = l_53 - uint(1);
const uint l_55 = l_28 + l_51;
const uint l_56 = buffer_1[l_55];
const uint l_57 = l_56 >> l_52;
const uint l_58 = l_57 & l_54;
l_mut_59 = l_58;
const uint l_60 = l_52 + l_6;
const bool l_61 = l_60 > uint(32);
if (l_61) {
const uint l_62 = l_28 + l_51;
const uint l_63 = l_62 + uint(1);
const uint l_64 = buffer_1[l_63];
const uint l_65 = uint(32) - l_52;
const uint l_66 = l_64 << l_65;
const uint l_67 = l_66 & l_54;
l_mut_59 = l_mut_59 | l_67;
}
const float l_68 = float(l_mut_59);
const uint l_69 = l_34 + l_49;
const bfloat l_70 = buffer_0[l_69];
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
const uint l_76 = l_0 * uint(32);
const uint l_77 = l_76 + l_1;
shared_memory_17[l_77] = l_mut_35;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_78 = l_1 < uint(16);
if (l_78) {
const uint l_79 = l_76 + l_1;
const uint l_80 = l_76 + l_1;
const uint l_81 = l_80 + uint(16);
const float l_82 = shared_memory_17[l_81];
const float l_83 = shared_memory_17[l_79];
const float l_84 = l_83 + l_82;
shared_memory_17[l_79] = l_84;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_85 = l_1 < uint(8);
if (l_85) {
const uint l_86 = l_76 + l_1;
const uint l_87 = l_76 + l_1;
const uint l_88 = l_87 + uint(8);
const float l_89 = shared_memory_17[l_88];
const float l_90 = shared_memory_17[l_86];
const float l_91 = l_90 + l_89;
shared_memory_17[l_86] = l_91;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_92 = l_1 < uint(4);
if (l_92) {
const uint l_93 = l_76 + l_1;
const uint l_94 = l_76 + l_1;
const uint l_95 = l_94 + uint(4);
const float l_96 = shared_memory_17[l_95];
const float l_97 = shared_memory_17[l_93];
const float l_98 = l_97 + l_96;
shared_memory_17[l_93] = l_98;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_99 = l_1 < uint(2);
if (l_99) {
const uint l_100 = l_76 + l_1;
const uint l_101 = l_76 + l_1;
const uint l_102 = l_101 + uint(2);
const float l_103 = shared_memory_17[l_102];
const float l_104 = shared_memory_17[l_100];
const float l_105 = l_104 + l_103;
shared_memory_17[l_100] = l_105;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_106 = l_1 < uint(1);
if (l_106) {
const uint l_107 = l_76 + uint(1);
const float l_108 = shared_memory_17[l_107];
const float l_109 = shared_memory_17[l_76];
const float l_110 = l_109 + l_108;
shared_memory_17[l_76] = l_110;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_111 = shared_memory_17[l_76];
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_112 = l_25 * l_111;
l_mut_18 = l_mut_18 + l_112;
}
const bool l_113 = l_1 == uint(0);
const bool l_114 = l_9 < l_2;
const bool l_115 = l_113 && l_114;
if (l_115) {
const bool l_116 = l_7 != uint(0);
if (l_116) {
const uint l_117 = threadgroup_pos_in_grid.y * l_2;
const uint l_118 = l_117 + l_9;
const bfloat l_119 = buffer_6[l_118];
const float l_120 = float(l_119);
l_mut_18 = l_mut_18 + l_120;
}
const uint l_121 = threadgroup_pos_in_grid.y * l_2;
const uint l_122 = l_121 + l_9;
const bfloat l_123 = bfloat(l_mut_18);
buffer_7[l_122] = l_123;
}

}
