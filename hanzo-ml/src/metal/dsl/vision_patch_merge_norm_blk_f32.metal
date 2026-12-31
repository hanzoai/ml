#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[12];
};

[[kernel]]
void vision_patch_merge_norm_blk_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    device float * buffer_3 [[buffer(3)]],
    const device float * buffer_4 [[buffer(4)]],
    const device uint * buffer_5 [[buffer(5)]],
    constant info_st& info [[buffer(6)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]],
    uint simd_size [[threads_per_simdgroup]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
uint threadgroup_index_in_grid = (threadgroup_pos_in_grid.z * threadgroups_per_grid.y * threadgroups_per_grid.x) + (threadgroup_pos_in_grid.y * threadgroups_per_grid.x) + threadgroup_pos_in_grid.x;
uint threads_per_simdgroup_checked = min(simd_size, threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z);
threadgroup uchar dynamic_shared_mem[1024];
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_19 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_20 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[512]);
float l_mut_22;
float l_mut_23;
uint l_mut_24;
uint l_mut_42;
float l_mut_56;
float l_mut_57;
uint l_mut_90;
const uint l_0 = buffer_5[uint(1)];
const uint l_1 = buffer_5[uint(2)];
const uint l_2 = buffer_5[uint(3)];
const uint l_3 = buffer_5[uint(4)];
const uint l_4 = buffer_5[uint(5)];
const uint l_5 = buffer_5[uint(6)];
const uint l_6 = l_3 * l_3;
const uint l_7 = l_6 * l_2;
const uint l_8 = l_0 / l_3;
const uint l_9 = l_1 / l_3;
const uint l_10 = l_8 * l_9;
const uint l_11 = threadgroup_index_in_grid / l_10;
const uint l_12 = l_11 * l_10;
const uint l_13 = threadgroup_index_in_grid - l_12;
const uint l_14 = l_13 / l_9;
const uint l_15 = l_14 * l_9;
const uint l_16 = l_13 - l_15;
const uint l_17 = threadgroup_index_in_grid * l_7;
const float l_18 = buffer_4[uint(0)];
const bool l_21 = l_5 == uint(1);
if (l_21) {
l_mut_22 = float(0.0);
l_mut_23 = float(0.0);
l_mut_24 = thread_index_in_threadgroup;
while (true) {
const bool l_25 = l_mut_24 < l_7;
const bool l_26 = !l_25;
if (l_26) {
break;}
const uint l_27 = l_mut_24 / l_2;
const uint l_28 = l_27 * l_2;
const uint l_29 = l_mut_24 - l_28;
const uint l_30 = l_27 / l_3;
const uint l_31 = l_30 * l_3;
const uint l_32 = l_27 - l_31;
const bool l_33 = l_4 == uint(1);
if (l_33) {
const uint l_34 = l_11 * l_0;
const uint l_35 = l_14 * l_3;
const uint l_36 = l_34 + l_35;
const uint l_37 = l_36 + l_30;
const uint l_38 = l_37 * l_1;
const uint l_39 = l_16 * l_3;
const uint l_40 = l_39 + l_32;
const uint l_41 = l_38 + l_40;
l_mut_42 = l_41;
} else {
const uint l_43 = threadgroup_index_in_grid * l_6;
const uint l_44 = l_43 + l_27;
l_mut_42 = l_44;
}
const uint l_45 = l_mut_42 * l_2;
const uint l_46 = l_45 + l_29;
const float l_47 = buffer_0[l_46];
l_mut_22 = l_mut_22 + l_47;
const float l_48 = l_47 * l_47;
l_mut_23 = l_mut_23 + l_48;
l_mut_24 = l_mut_24 + total_thread_in_threadgroup;
}
const float l_49 = float {simd_sum(l_mut_22)
};
const float l_50 = float {simd_sum(l_mut_23)
};
const uint l_51 = total_thread_in_threadgroup / simd_size;
const uint l_52 = thread_index_in_threadgroup % simd_size;
const bool l_53 = l_52 == uint(0);
if (l_53) {
const uint l_54 = thread_index_in_threadgroup / simd_size;
shared_memory_19[l_54] = l_49;
shared_memory_20[l_54] = l_50;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_55 = thread_index_in_threadgroup % simd_size;
l_mut_56 = float(0.0);
l_mut_57 = float(0.0);
const bool l_58 = l_55 < l_51;
if (l_58) {
const float l_59 = shared_memory_19[l_55];
l_mut_56 = l_59;
const float l_60 = shared_memory_20[l_55];
l_mut_57 = l_60;
}
const float l_61 = float {simd_sum(l_mut_56)
};
const float l_62 = float {simd_sum(l_mut_57)
};
const float l_63 = float(l_7);
const float l_64 = float(1.0) / l_63;
const float l_65 = l_61 * l_64;
const float l_66 = l_62 * l_64;
const float l_67 = l_65 * l_65;
const float l_68 = l_66 - l_67;
l_mut_57 = l_68;
const bool l_69 = l_mut_57 < float(0.0);
if (l_69) {
l_mut_57 = float(0.0);
}
const float l_70 = l_mut_57 + l_18;
const float l_71 = sqrt(l_70);
const float l_72 = float(1.0) / l_71;
l_mut_42 = thread_index_in_threadgroup;
while (true) {
const bool l_73 = l_mut_42 < l_7;
const bool l_74 = !l_73;
if (l_74) {
break;}
const uint l_75 = l_mut_42 / l_2;
const uint l_76 = l_75 * l_2;
const uint l_77 = l_mut_42 - l_76;
const uint l_78 = l_75 / l_3;
const uint l_79 = l_78 * l_3;
const uint l_80 = l_75 - l_79;
const bool l_81 = l_4 == uint(1);
if (l_81) {
const uint l_82 = l_11 * l_0;
const uint l_83 = l_14 * l_3;
const uint l_84 = l_82 + l_83;
const uint l_85 = l_84 + l_78;
const uint l_86 = l_85 * l_1;
const uint l_87 = l_16 * l_3;
const uint l_88 = l_87 + l_80;
const uint l_89 = l_86 + l_88;
l_mut_90 = l_89;
} else {
const uint l_91 = threadgroup_index_in_grid * l_6;
const uint l_92 = l_91 + l_75;
l_mut_90 = l_92;
}
const uint l_93 = l_mut_90 * l_2;
const uint l_94 = l_93 + l_77;
const float l_95 = buffer_0[l_94];
const float l_96 = l_95 - l_65;
const float l_97 = l_96 * l_72;
const uint l_98 = l_17 + l_mut_42;
const float l_99 = buffer_1[l_mut_42];
const float l_100 = l_97 * l_99;
const float l_101 = buffer_2[l_mut_42];
const float l_102 = l_100 + l_101;
buffer_3[l_98] = l_102;
l_mut_42 = l_mut_42 + total_thread_in_threadgroup;
}
} else {

for (uint l_mut_103 = uint(0); l_mut_103 < l_6; ++l_mut_103) {
const uint l_104 = l_mut_103 / l_3;
const uint l_105 = l_104 * l_3;
const uint l_106 = l_mut_103 - l_105;
const bool l_107 = l_4 == uint(1);
if (l_107) {
const uint l_108 = l_11 * l_0;
const uint l_109 = l_14 * l_3;
const uint l_110 = l_108 + l_109;
const uint l_111 = l_110 + l_104;
const uint l_112 = l_111 * l_1;
const uint l_113 = l_16 * l_3;
const uint l_114 = l_113 + l_106;
const uint l_115 = l_112 + l_114;
l_mut_90 = l_115;
} else {
const uint l_116 = threadgroup_index_in_grid * l_6;
const uint l_117 = l_116 + l_mut_103;
l_mut_90 = l_117;
}
const uint l_118 = l_mut_90 * l_2;
l_mut_57 = float(0.0);
l_mut_56 = float(0.0);
l_mut_90 = thread_index_in_threadgroup;
while (true) {
const bool l_119 = l_mut_90 < l_2;
const bool l_120 = !l_119;
if (l_120) {
break;}
const uint l_121 = l_118 + l_mut_90;
const float l_122 = buffer_0[l_121];
l_mut_57 = l_mut_57 + l_122;
const float l_123 = l_122 * l_122;
l_mut_56 = l_mut_56 + l_123;
l_mut_90 = l_mut_90 + total_thread_in_threadgroup;
}
const float l_124 = float {simd_sum(l_mut_57)
};
const float l_125 = float {simd_sum(l_mut_56)
};
const uint l_126 = total_thread_in_threadgroup / simd_size;
const uint l_127 = thread_index_in_threadgroup % simd_size;
const bool l_128 = l_127 == uint(0);
if (l_128) {
const uint l_129 = thread_index_in_threadgroup / simd_size;
shared_memory_19[l_129] = l_124;
shared_memory_20[l_129] = l_125;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_130 = thread_index_in_threadgroup % simd_size;
l_mut_23 = float(0.0);
l_mut_22 = float(0.0);
const bool l_131 = l_130 < l_126;
if (l_131) {
const float l_132 = shared_memory_19[l_130];
l_mut_23 = l_132;
const float l_133 = shared_memory_20[l_130];
l_mut_22 = l_133;
}
const float l_134 = float {simd_sum(l_mut_23)
};
const float l_135 = float {simd_sum(l_mut_22)
};
const float l_136 = float(l_2);
const float l_137 = float(1.0) / l_136;
const float l_138 = l_134 * l_137;
const float l_139 = l_135 * l_137;
const float l_140 = l_138 * l_138;
const float l_141 = l_139 - l_140;
l_mut_23 = l_141;
const bool l_142 = l_mut_23 < float(0.0);
if (l_142) {
l_mut_23 = float(0.0);
}
const float l_143 = l_mut_23 + l_18;
const float l_144 = sqrt(l_143);
const float l_145 = float(1.0) / l_144;
const uint l_146 = l_mut_103 * l_2;
const uint l_147 = l_17 + l_146;
l_mut_42 = thread_index_in_threadgroup;
while (true) {
const bool l_148 = l_mut_42 < l_2;
const bool l_149 = !l_148;
if (l_149) {
break;}
const uint l_150 = l_118 + l_mut_42;
const float l_151 = buffer_0[l_150];
const float l_152 = l_151 - l_138;
const float l_153 = l_152 * l_145;
const uint l_154 = l_147 + l_mut_42;
const float l_155 = buffer_1[l_mut_42];
const float l_156 = l_153 * l_155;
const float l_157 = buffer_2[l_mut_42];
const float l_158 = l_156 + l_157;
buffer_3[l_154] = l_158;
l_mut_42 = l_mut_42 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
}

}
