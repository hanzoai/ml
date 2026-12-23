#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[22];
};

[[kernel]]
void gdn_decode_mixer_128_f_(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device float * buffer_4 [[buffer(4)]],
    const device float * buffer_5 [[buffer(5)]],
    const device float * buffer_6 [[buffer(6)]],
    device float * buffer_7 [[buffer(7)]],
    device bfloat * buffer_8 [[buffer(8)]],
    const device float * buffer_9 [[buffer(9)]],
    const device uint * buffer_10 [[buffer(10)]],
    constant info_st& info [[buffer(11)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]],
    uint simd_size [[threads_per_simdgroup]]
) {
uint threadgroup_index_in_grid = (threadgroup_pos_in_grid.z * threadgroups_per_grid.y * threadgroups_per_grid.x) + (threadgroup_pos_in_grid.y * threadgroups_per_grid.x) + threadgroup_pos_in_grid.x;
uint threads_per_simdgroup_checked = min(simd_size, threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z);
threadgroup uchar dynamic_shared_mem[1152];
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_33 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_34 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[512]);
// Shared array size: 16, 64 bytes
threadgroup float* shared_memory_36 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[1024]);
// Shared array size: 16, 64 bytes
threadgroup float* shared_memory_37 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[1088]);
float l_mut_46;
float l_mut_47;
const uint l_0 = buffer_10[uint(0)];
const uint l_1 = buffer_10[uint(1)];
const uint l_2 = buffer_10[uint(2)];
const float l_3 = buffer_9[uint(0)];
const uint l_4 = threadgroup_index_in_grid / l_2;
const uint l_5 = threadgroup_index_in_grid % l_2;
const uint l_6 = l_5 % l_0;
const uint l_7 = l_0 * uint(128);
const uint l_8 = l_2 * uint(128);
const uint l_9 = uint(2) * l_7;
const uint l_10 = l_9 + l_8;
const uint l_11 = l_4 * l_10;
const uint l_12 = l_6 * uint(128);
const uint l_13 = l_11 + l_12;
const uint l_14 = l_13 + thread_index_in_threadgroup;
const float l_15 = buffer_0[l_14];
const uint l_16 = l_11 + l_7;
const uint l_17 = l_6 * uint(128);
const uint l_18 = l_16 + l_17;
const uint l_19 = l_18 + thread_index_in_threadgroup;
const float l_20 = buffer_0[l_19];
const uint l_21 = uint(2) * l_7;
const uint l_22 = l_11 + l_21;
const uint l_23 = l_5 * uint(128);
const uint l_24 = l_22 + l_23;
const uint l_25 = l_24 + thread_index_in_threadgroup;
const float l_26 = buffer_0[l_25];
const uint l_27 = l_4 * l_8;
const uint l_28 = l_5 * uint(128);
const uint l_29 = l_27 + l_28;
const uint l_30 = l_29 + thread_index_in_threadgroup;
const float l_31 = buffer_3[l_30];
const uint l_32 = threadgroup_index_in_grid * uint(16384);
const uint l_35 = uint(128) / simd_size;
const bool l_38 = thread_index_in_threadgroup < uint(16);
if (l_38) {
shared_memory_36[thread_index_in_threadgroup] = float(0.0);
shared_memory_37[thread_index_in_threadgroup] = float(0.0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_39 = l_15 * l_15;
const float l_40 = float {simd_sum(l_39)
};
const float l_41 = l_20 * l_20;
const float l_42 = float {simd_sum(l_41)
};
const uint l_43 = thread_index_in_threadgroup % simd_size;
const bool l_44 = l_43 == uint(0);
if (l_44) {
const uint l_45 = thread_index_in_threadgroup / simd_size;
shared_memory_36[l_45] = l_40;
shared_memory_37[l_45] = l_42;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_46 = float(0.0);
l_mut_47 = float(0.0);

for (uint l_mut_48 = uint(0); l_mut_48 < l_35; ++l_mut_48) {
const float l_49 = shared_memory_36[l_mut_48];
l_mut_46 = l_mut_46 + l_49;
const float l_50 = shared_memory_37[l_mut_48];
l_mut_47 = l_mut_47 + l_50;
}
const float l_51 = l_mut_46 + float(9.999999974752427e-7);
const float l_52 = sqrt(l_51);
const float l_53 = l_15 / l_52;
const float l_54 = l_53 * float(0.0883883535861969);
shared_memory_33[thread_index_in_threadgroup] = l_54;
const float l_55 = l_mut_47 + float(9.999999974752427e-7);
const float l_56 = sqrt(l_55);
const float l_57 = l_20 / l_56;
shared_memory_34[thread_index_in_threadgroup] = l_57;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_58 = buffer_2[threadgroup_index_in_grid];
const float l_59 = -l_58;
const float l_60 = exp(l_59);
const float l_61 = float(1.0) + l_60;
const float l_62 = float(1.0) / l_61;
const float l_63 = buffer_1[threadgroup_index_in_grid];
const float l_64 = buffer_5[l_5];
const float l_65 = l_63 + l_64;
const bool l_66 = l_65 > float(20.0);
if (l_66) {
l_mut_47 = l_65;
} else {
const bool l_67 = l_65 > float(0.0);
if (l_67) {
const float l_68 = -l_65;
const float l_69 = exp(l_68);
const float l_70 = float(1.0) + l_69;
const float l_71 = log(l_70);
const float l_72 = l_65 + l_71;
l_mut_46 = l_72;
} else {
const float l_73 = exp(l_65);
const float l_74 = float(1.0) + l_73;
const float l_75 = log(l_74);
l_mut_46 = l_75;
}
l_mut_47 = l_mut_46;
}
const float l_76 = buffer_4[l_5];
const float l_77 = l_76 * l_mut_47;
const float l_78 = exp(l_77);
l_mut_47 = float(0.0);

for (uint l_mut_79 = uint(0); l_mut_79 < uint(128); ++l_mut_79) {
const uint l_80 = l_mut_79 * uint(128);
const uint l_81 = l_32 + l_80;
const uint l_82 = l_81 + thread_index_in_threadgroup;
const float l_83 = buffer_7[l_82];
const float l_84 = l_83 * l_78;
const float l_85 = shared_memory_34[l_mut_79];
const float l_86 = l_84 * l_85;
l_mut_47 = l_mut_47 + l_86;
}
const float l_87 = l_26 - l_mut_47;
const float l_88 = l_87 * l_62;
l_mut_47 = float(0.0);

for (uint l_mut_89 = uint(0); l_mut_89 < uint(128); ++l_mut_89) {
const uint l_90 = l_mut_89 * uint(128);
const uint l_91 = l_32 + l_90;
const uint l_92 = l_91 + thread_index_in_threadgroup;
const float l_93 = buffer_7[l_92];
const float l_94 = l_93 * l_78;
const float l_95 = shared_memory_34[l_mut_89];
const float l_96 = l_95 * l_88;
const float l_97 = l_94 + l_96;
buffer_7[l_92] = l_97;
const float l_98 = shared_memory_33[l_mut_89];
const float l_99 = l_97 * l_98;
l_mut_47 = l_mut_47 + l_99;
}
const bool l_100 = thread_index_in_threadgroup < uint(16);
if (l_100) {
shared_memory_36[thread_index_in_threadgroup] = float(0.0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_101 = l_mut_47 * l_mut_47;
const float l_102 = float {simd_sum(l_101)
};
const uint l_103 = thread_index_in_threadgroup % simd_size;
const bool l_104 = l_103 == uint(0);
if (l_104) {
const uint l_105 = thread_index_in_threadgroup / simd_size;
shared_memory_36[l_105] = l_102;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_46 = float(0.0);

for (uint l_mut_106 = uint(0); l_mut_106 < l_35; ++l_mut_106) {
const float l_107 = shared_memory_36[l_mut_106];
l_mut_46 = l_mut_46 + l_107;
}
const float l_108 = l_mut_46 / float(128.0);
const float l_109 = l_108 + l_3;
const float l_110 = sqrt(l_109);
const float l_111 = float(1.0) / l_110;
const float l_112 = -l_31;
const float l_113 = exp(l_112);
const float l_114 = float(1.0) + l_113;
const float l_115 = float(1.0) / l_114;
const bool l_116 = l_1 != uint(0);
if (l_116) {
l_mut_46 = l_115;
} else {
const float l_117 = l_31 * l_115;
l_mut_46 = l_117;
}
const uint l_118 = threadgroup_index_in_grid * uint(128);
const uint l_119 = l_118 + thread_index_in_threadgroup;
const float l_120 = l_mut_47 * l_111;
const float l_121 = buffer_6[thread_index_in_threadgroup];
const float l_122 = l_120 * l_121;
const float l_123 = l_122 * l_mut_46;
const bfloat l_124 = bfloat(l_123);
buffer_8[l_119] = l_124;

}
