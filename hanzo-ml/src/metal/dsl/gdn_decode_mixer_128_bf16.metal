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
threadgroup uchar dynamic_shared_mem[1056];
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_21 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_22 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[512]);
// Shared array size: 4, 16 bytes
threadgroup float* shared_memory_23 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[1024]);
// Shared array size: 4, 16 bytes
threadgroup float* shared_memory_24 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[1040]);
float l_mut_63;
float l_mut_70;
const uint l_0 = buffer_10[uint(0)];
const uint l_1 = buffer_10[uint(1)];
const float l_2 = buffer_9[uint(0)];
const uint l_3 = threadgroup_index_in_grid % l_0;
const uint l_4 = l_0 * uint(128);
const uint l_5 = l_3 * uint(128);
const uint l_6 = l_5 + thread_index_in_threadgroup;
const float l_7 = buffer_0[l_6];
const uint l_8 = l_3 * uint(128);
const uint l_9 = l_4 + l_8;
const uint l_10 = l_9 + thread_index_in_threadgroup;
const float l_11 = buffer_0[l_10];
const uint l_12 = uint(2) * l_4;
const uint l_13 = threadgroup_index_in_grid * uint(128);
const uint l_14 = l_12 + l_13;
const uint l_15 = l_14 + thread_index_in_threadgroup;
const float l_16 = buffer_0[l_15];
const uint l_17 = threadgroup_index_in_grid * uint(128);
const uint l_18 = l_17 + thread_index_in_threadgroup;
const float l_19 = buffer_3[l_18];
const uint l_20 = threadgroup_index_in_grid * uint(16384);
const bool l_25 = thread_index_in_threadgroup < uint(4);
if (l_25) {
shared_memory_23[thread_index_in_threadgroup] = float(0.0);
shared_memory_24[thread_index_in_threadgroup] = float(0.0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_26 = l_7 * l_7;
const float l_27 = float {simd_sum(l_26)
};
const float l_28 = l_11 * l_11;
const float l_29 = float {simd_sum(l_28)
};
const uint l_30 = thread_index_in_threadgroup % simd_size;
const bool l_31 = l_30 == uint(0);
if (l_31) {
const uint l_32 = thread_index_in_threadgroup / simd_size;
shared_memory_23[l_32] = l_27;
shared_memory_24[l_32] = l_29;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_33 = shared_memory_23[uint(0)];
const float l_34 = shared_memory_23[uint(1)];
const float l_35 = l_33 + l_34;
const float l_36 = shared_memory_23[uint(2)];
const float l_37 = l_35 + l_36;
const float l_38 = shared_memory_23[uint(3)];
const float l_39 = l_37 + l_38;
const float l_40 = shared_memory_24[uint(0)];
const float l_41 = shared_memory_24[uint(1)];
const float l_42 = l_40 + l_41;
const float l_43 = shared_memory_24[uint(2)];
const float l_44 = l_42 + l_43;
const float l_45 = shared_memory_24[uint(3)];
const float l_46 = l_44 + l_45;
const float l_47 = l_39 + float(9.999999974752427e-7);
const float l_48 = sqrt(l_47);
const float l_49 = l_7 / l_48;
const float l_50 = l_49 * float(0.0883883535861969);
shared_memory_21[thread_index_in_threadgroup] = l_50;
const float l_51 = l_46 + float(9.999999974752427e-7);
const float l_52 = sqrt(l_51);
const float l_53 = l_11 / l_52;
shared_memory_22[thread_index_in_threadgroup] = l_53;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_54 = buffer_2[threadgroup_index_in_grid];
const float l_55 = -l_54;
const float l_56 = exp(l_55);
const float l_57 = float(1.0) + l_56;
const float l_58 = float(1.0) / l_57;
const float l_59 = buffer_1[threadgroup_index_in_grid];
const float l_60 = buffer_5[threadgroup_index_in_grid];
const float l_61 = l_59 + l_60;
const bool l_62 = l_61 > float(20.0);
if (l_62) {
l_mut_63 = l_61;
} else {
const bool l_64 = l_61 > float(0.0);
if (l_64) {
const float l_65 = -l_61;
const float l_66 = exp(l_65);
const float l_67 = float(1.0) + l_66;
const float l_68 = log(l_67);
const float l_69 = l_61 + l_68;
l_mut_70 = l_69;
} else {
const float l_71 = exp(l_61);
const float l_72 = float(1.0) + l_71;
const float l_73 = log(l_72);
l_mut_70 = l_73;
}
l_mut_63 = l_mut_70;
}
const float l_74 = buffer_4[threadgroup_index_in_grid];
const float l_75 = l_74 * l_mut_63;
const float l_76 = exp(l_75);
l_mut_70 = float(0.0);

for (uint l_mut_77 = uint(0); l_mut_77 < uint(128); ++l_mut_77) {
const uint l_78 = l_mut_77 * uint(128);
const uint l_79 = l_20 + l_78;
const uint l_80 = l_79 + thread_index_in_threadgroup;
const float l_81 = buffer_7[l_80];
const float l_82 = l_81 * l_76;
const float l_83 = shared_memory_22[l_mut_77];
const float l_84 = l_82 * l_83;
l_mut_70 = l_mut_70 + l_84;
}
const float l_85 = l_16 - l_mut_70;
const float l_86 = l_85 * l_58;
l_mut_70 = float(0.0);

for (uint l_mut_87 = uint(0); l_mut_87 < uint(128); ++l_mut_87) {
const uint l_88 = l_mut_87 * uint(128);
const uint l_89 = l_20 + l_88;
const uint l_90 = l_89 + thread_index_in_threadgroup;
const float l_91 = buffer_7[l_90];
const float l_92 = l_91 * l_76;
const float l_93 = shared_memory_22[l_mut_87];
const float l_94 = l_93 * l_86;
const float l_95 = l_92 + l_94;
buffer_7[l_90] = l_95;
const float l_96 = shared_memory_21[l_mut_87];
const float l_97 = l_95 * l_96;
l_mut_70 = l_mut_70 + l_97;
}
const bool l_98 = thread_index_in_threadgroup < uint(4);
if (l_98) {
shared_memory_23[thread_index_in_threadgroup] = float(0.0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_99 = l_mut_70 * l_mut_70;
const float l_100 = float {simd_sum(l_99)
};
const uint l_101 = thread_index_in_threadgroup % simd_size;
const bool l_102 = l_101 == uint(0);
if (l_102) {
const uint l_103 = thread_index_in_threadgroup / simd_size;
shared_memory_23[l_103] = l_100;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_104 = shared_memory_23[uint(0)];
const float l_105 = shared_memory_23[uint(1)];
const float l_106 = l_104 + l_105;
const float l_107 = shared_memory_23[uint(2)];
const float l_108 = l_106 + l_107;
const float l_109 = shared_memory_23[uint(3)];
const float l_110 = l_108 + l_109;
const float l_111 = l_110 / float(128.0);
const float l_112 = l_111 + l_2;
const float l_113 = sqrt(l_112);
const float l_114 = float(1.0) / l_113;
const float l_115 = -l_19;
const float l_116 = exp(l_115);
const float l_117 = float(1.0) + l_116;
const float l_118 = float(1.0) / l_117;
const bool l_119 = l_1 != uint(0);
if (l_119) {
l_mut_63 = l_118;
} else {
const float l_120 = l_19 * l_118;
l_mut_63 = l_120;
}
const uint l_121 = threadgroup_index_in_grid * uint(128);
const uint l_122 = l_121 + thread_index_in_threadgroup;
const float l_123 = l_mut_70 * l_114;
const float l_124 = buffer_6[thread_index_in_threadgroup];
const float l_125 = l_123 * l_124;
const float l_126 = l_125 * l_mut_63;
const bfloat l_127 = bfloat(l_126);
buffer_8[l_122] = l_127;

}
