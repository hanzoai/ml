#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[18];
};

[[kernel]]
void moe_afq_down_weighted_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    const device float * buffer_5 [[buffer(5)]],
    const device float * buffer_6 [[buffer(6)]],
    device float * buffer_7 [[buffer(7)]],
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
float l_mut_41;
float l_mut_42;
uint l_mut_57;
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
const float l_38 = buffer_2[l_37];
const uint l_39 = l_31 + l_mut_36;
const float l_40 = buffer_3[l_39];
l_mut_41 = float(0.0);
l_mut_42 = float(0.0);
const uint l_43 = l_mut_36 * l_5;

for (uint l_mut_44 = uint(0); l_mut_44 < l_16; ++l_mut_44) {
const uint l_45 = l_mut_44 * uint(32);
const uint l_46 = l_43 + l_45;
const uint l_47 = l_46 + l_1;
const uint l_48 = l_47 * l_6;
const uint l_49 = l_48 / uint(32);
const uint l_50 = l_48 % uint(32);
const uint l_51 = uint(1) << l_6;
const uint l_52 = l_51 - uint(1);
const uint l_53 = l_28 + l_49;
const uint l_54 = buffer_1[l_53];
const uint l_55 = l_54 >> l_50;
const uint l_56 = l_55 & l_52;
l_mut_57 = l_56;
const uint l_58 = l_50 + l_6;
const bool l_59 = l_58 > uint(32);
if (l_59) {
const uint l_60 = l_28 + l_49;
const uint l_61 = l_60 + uint(1);
const uint l_62 = buffer_1[l_61];
const uint l_63 = uint(32) - l_50;
const uint l_64 = l_62 << l_63;
const uint l_65 = l_64 & l_52;
l_mut_57 = l_mut_57 | l_65;
}
const float l_66 = float(l_mut_57);
const uint l_67 = l_34 + l_47;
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
const uint l_73 = l_0 * uint(32);
const uint l_74 = l_73 + l_1;
shared_memory_17[l_74] = l_mut_35;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_75 = l_1 < uint(16);
if (l_75) {
const uint l_76 = l_73 + l_1;
const uint l_77 = l_73 + l_1;
const uint l_78 = l_77 + uint(16);
const float l_79 = shared_memory_17[l_78];
const float l_80 = shared_memory_17[l_76];
const float l_81 = l_80 + l_79;
shared_memory_17[l_76] = l_81;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_82 = l_1 < uint(8);
if (l_82) {
const uint l_83 = l_73 + l_1;
const uint l_84 = l_73 + l_1;
const uint l_85 = l_84 + uint(8);
const float l_86 = shared_memory_17[l_85];
const float l_87 = shared_memory_17[l_83];
const float l_88 = l_87 + l_86;
shared_memory_17[l_83] = l_88;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_89 = l_1 < uint(4);
if (l_89) {
const uint l_90 = l_73 + l_1;
const uint l_91 = l_73 + l_1;
const uint l_92 = l_91 + uint(4);
const float l_93 = shared_memory_17[l_92];
const float l_94 = shared_memory_17[l_90];
const float l_95 = l_94 + l_93;
shared_memory_17[l_90] = l_95;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_96 = l_1 < uint(2);
if (l_96) {
const uint l_97 = l_73 + l_1;
const uint l_98 = l_73 + l_1;
const uint l_99 = l_98 + uint(2);
const float l_100 = shared_memory_17[l_99];
const float l_101 = shared_memory_17[l_97];
const float l_102 = l_101 + l_100;
shared_memory_17[l_97] = l_102;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_103 = l_1 < uint(1);
if (l_103) {
const uint l_104 = l_73 + uint(1);
const float l_105 = shared_memory_17[l_104];
const float l_106 = shared_memory_17[l_73];
const float l_107 = l_106 + l_105;
shared_memory_17[l_73] = l_107;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_108 = shared_memory_17[l_73];
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_109 = l_25 * l_108;
l_mut_18 = l_mut_18 + l_109;
}
const bool l_110 = l_1 == uint(0);
const bool l_111 = l_9 < l_2;
const bool l_112 = l_110 && l_111;
if (l_112) {
const bool l_113 = l_7 != uint(0);
if (l_113) {
const uint l_114 = threadgroup_pos_in_grid.y * l_2;
const uint l_115 = l_114 + l_9;
const float l_116 = buffer_6[l_115];
l_mut_18 = l_mut_18 + l_116;
}
const uint l_117 = threadgroup_pos_in_grid.y * l_2;
const uint l_118 = l_117 + l_9;
buffer_7[l_118] = l_mut_18;
}

}
