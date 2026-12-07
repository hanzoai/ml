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
float l_mut_62;
float l_mut_69;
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
const float l_25 = l_7 * l_7;
const float l_26 = float {simd_sum(l_25)
};
const float l_27 = l_11 * l_11;
const float l_28 = float {simd_sum(l_27)
};
const uint l_29 = thread_index_in_threadgroup % simd_size;
const bool l_30 = l_29 == uint(0);
if (l_30) {
const uint l_31 = thread_index_in_threadgroup / simd_size;
shared_memory_23[l_31] = l_26;
shared_memory_24[l_31] = l_28;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_32 = shared_memory_23[uint(0)];
const float l_33 = shared_memory_23[uint(1)];
const float l_34 = l_32 + l_33;
const float l_35 = shared_memory_23[uint(2)];
const float l_36 = l_34 + l_35;
const float l_37 = shared_memory_23[uint(3)];
const float l_38 = l_36 + l_37;
const float l_39 = shared_memory_24[uint(0)];
const float l_40 = shared_memory_24[uint(1)];
const float l_41 = l_39 + l_40;
const float l_42 = shared_memory_24[uint(2)];
const float l_43 = l_41 + l_42;
const float l_44 = shared_memory_24[uint(3)];
const float l_45 = l_43 + l_44;
const float l_46 = l_38 + float(9.999999974752427e-7);
const float l_47 = sqrt(l_46);
const float l_48 = l_7 / l_47;
const float l_49 = l_48 * float(0.0883883535861969);
shared_memory_21[thread_index_in_threadgroup] = l_49;
const float l_50 = l_45 + float(9.999999974752427e-7);
const float l_51 = sqrt(l_50);
const float l_52 = l_11 / l_51;
shared_memory_22[thread_index_in_threadgroup] = l_52;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_53 = buffer_2[threadgroup_index_in_grid];
const float l_54 = -l_53;
const float l_55 = exp(l_54);
const float l_56 = float(1.0) + l_55;
const float l_57 = float(1.0) / l_56;
const float l_58 = buffer_1[threadgroup_index_in_grid];
const float l_59 = buffer_5[threadgroup_index_in_grid];
const float l_60 = l_58 + l_59;
const bool l_61 = l_60 > float(20.0);
if (l_61) {
l_mut_62 = l_60;
} else {
const bool l_63 = l_60 > float(0.0);
if (l_63) {
const float l_64 = -l_60;
const float l_65 = exp(l_64);
const float l_66 = float(1.0) + l_65;
const float l_67 = log(l_66);
const float l_68 = l_60 + l_67;
l_mut_69 = l_68;
} else {
const float l_70 = exp(l_60);
const float l_71 = float(1.0) + l_70;
const float l_72 = log(l_71);
l_mut_69 = l_72;
}
l_mut_62 = l_mut_69;
}
const float l_73 = buffer_4[threadgroup_index_in_grid];
const float l_74 = l_73 * l_mut_62;
const float l_75 = exp(l_74);
l_mut_69 = float(0.0);

for (uint l_mut_76 = uint(0); l_mut_76 < uint(128); ++l_mut_76) {
const uint l_77 = l_mut_76 * uint(128);
const uint l_78 = l_20 + l_77;
const uint l_79 = l_78 + thread_index_in_threadgroup;
const float l_80 = buffer_7[l_79];
const float l_81 = l_80 * l_75;
const float l_82 = shared_memory_22[l_mut_76];
const float l_83 = l_81 * l_82;
l_mut_69 = l_mut_69 + l_83;
}
const float l_84 = l_16 - l_mut_69;
const float l_85 = l_84 * l_57;
l_mut_69 = float(0.0);

for (uint l_mut_86 = uint(0); l_mut_86 < uint(128); ++l_mut_86) {
const uint l_87 = l_mut_86 * uint(128);
const uint l_88 = l_20 + l_87;
const uint l_89 = l_88 + thread_index_in_threadgroup;
const float l_90 = buffer_7[l_89];
const float l_91 = l_90 * l_75;
const float l_92 = shared_memory_22[l_mut_86];
const float l_93 = l_92 * l_85;
const float l_94 = l_91 + l_93;
buffer_7[l_89] = l_94;
const float l_95 = shared_memory_21[l_mut_86];
const float l_96 = l_94 * l_95;
l_mut_69 = l_mut_69 + l_96;
}
const float l_97 = l_mut_69 * l_mut_69;
const float l_98 = float {simd_sum(l_97)
};
const uint l_99 = thread_index_in_threadgroup % simd_size;
const bool l_100 = l_99 == uint(0);
if (l_100) {
const uint l_101 = thread_index_in_threadgroup / simd_size;
shared_memory_23[l_101] = l_98;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_102 = shared_memory_23[uint(0)];
const float l_103 = shared_memory_23[uint(1)];
const float l_104 = l_102 + l_103;
const float l_105 = shared_memory_23[uint(2)];
const float l_106 = l_104 + l_105;
const float l_107 = shared_memory_23[uint(3)];
const float l_108 = l_106 + l_107;
const float l_109 = l_108 / float(128.0);
const float l_110 = l_109 + l_2;
const float l_111 = sqrt(l_110);
const float l_112 = float(1.0) / l_111;
const float l_113 = -l_19;
const float l_114 = exp(l_113);
const float l_115 = float(1.0) + l_114;
const float l_116 = float(1.0) / l_115;
const bool l_117 = l_1 != uint(0);
if (l_117) {
l_mut_62 = l_116;
} else {
const float l_118 = l_19 * l_116;
l_mut_62 = l_118;
}
const uint l_119 = threadgroup_index_in_grid * uint(128);
const uint l_120 = l_119 + thread_index_in_threadgroup;
const float l_121 = l_mut_69 * l_112;
const float l_122 = buffer_6[thread_index_in_threadgroup];
const float l_123 = l_121 * l_122;
const float l_124 = l_123 * l_mut_62;
const bfloat l_125 = bfloat(l_124);
buffer_8[l_120] = l_125;

}
