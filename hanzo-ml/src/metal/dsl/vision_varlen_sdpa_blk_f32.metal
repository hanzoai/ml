#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void vision_varlen_sdpa_blk_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    device float * buffer_4 [[buffer(4)]],
    const device float * buffer_5 [[buffer(5)]],
    const device uint * buffer_6 [[buffer(6)]],
    constant info_st& info [[buffer(7)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
uint threadgroup_index_in_grid = (threadgroup_pos_in_grid.z * threadgroups_per_grid.y * threadgroups_per_grid.x) + (threadgroup_pos_in_grid.y * threadgroups_per_grid.x) + threadgroup_pos_in_grid.x;
threadgroup uchar dynamic_shared_mem[17920];
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_62 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_63 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[512]);
// Shared array size: 4224, 16896 bytes
threadgroup float* shared_memory_91 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[1024]);
float l_arr_29[128];

uint l_mut_11;
uint l_mut_12;
float l_mut_31;
float l_mut_32;
uint l_mut_34;
float l_mut_40;
float l_mut_47;
uint l_mut_65;
const uint l_0 = buffer_6[uint(1)];
const uint l_1 = buffer_6[uint(2)];
const uint l_2 = buffer_6[uint(3)];
const uint l_3 = buffer_6[uint(4)];
const uint l_4 = buffer_6[uint(5)];
const float l_5 = buffer_5[uint(0)];
const uint l_6 = threadgroup_index_in_grid / l_0;
const uint l_7 = l_6 * l_0;
const uint l_8 = threadgroup_index_in_grid - l_7;
const uint l_9 = l_0 / l_1;
const uint l_10 = l_8 / l_9;
l_mut_11 = uint(0);
l_mut_12 = l_3;
while (true) {
const uint l_13 = l_mut_11 + uint(1);
const bool l_14 = l_13 < l_mut_12;
const bool l_15 = !l_14;
if (l_15) {
break;}
const uint l_16 = l_mut_11 + l_mut_12;
const uint l_17 = l_16 / uint(2);
const uint l_18 = buffer_3[l_17];
const bool l_19 = l_18 <= l_6;
if (l_19) {
l_mut_11 = l_17;
} else {
l_mut_12 = l_17;
}
}
const uint l_20 = buffer_3[l_mut_11];
const uint l_21 = l_mut_11 + uint(1);
const uint l_22 = buffer_3[l_21];
l_mut_11 = l_22;
const bool l_23 = l_4 == uint(1);
const uint l_24 = l_6 + uint(1);
const bool l_25 = l_24 < l_mut_11;
const bool l_26 = l_23 && l_25;
if (l_26) {
const uint l_27 = l_6 + uint(1);
l_mut_11 = l_27;
}
const uint l_28 = threadgroup_index_in_grid * l_2;

for (uint l_mut_30 = uint(0); l_mut_30 < l_2; ++l_mut_30) {
l_arr_29[l_mut_30] = float(0.0);
}
l_mut_31 = float(-3.3999999521443642e38);
l_mut_32 = float(0.0);
const uint l_33 = l_20 + thread_index_in_threadgroup;
l_mut_34 = l_33;
while (true) {
const bool l_35 = l_mut_34 < l_mut_11;
const bool l_36 = !l_35;
if (l_36) {
break;}
const uint l_37 = l_mut_34 * l_1;
const uint l_38 = l_37 + l_10;
const uint l_39 = l_38 * l_2;
l_mut_40 = float(0.0);

for (uint l_mut_41 = uint(0); l_mut_41 < l_2; ++l_mut_41) {
const uint l_42 = l_28 + l_mut_41;
const float l_43 = buffer_0[l_42];
const uint l_44 = l_39 + l_mut_41;
const float l_45 = buffer_1[l_44];
const float l_46 = l_43 * l_45;
l_mut_40 = l_mut_40 + l_46;
}
l_mut_40 = l_mut_40 * l_5;
l_mut_47 = l_mut_31;
const bool l_48 = l_mut_40 > l_mut_47;
if (l_48) {
l_mut_47 = l_mut_40;
}
const float l_49 = l_mut_31 - l_mut_47;
const float l_50 = exp(l_49);
const float l_51 = l_mut_40 - l_mut_47;
const float l_52 = exp(l_51);
const float l_53 = l_mut_32 * l_50;
const float l_54 = l_53 + l_52;
l_mut_32 = l_54;

for (uint l_mut_55 = uint(0); l_mut_55 < l_2; ++l_mut_55) {
const float l_56 = l_arr_29[l_mut_55];
const float l_57 = l_56 * l_50;
const uint l_58 = l_39 + l_mut_55;
const float l_59 = buffer_2[l_58];
const float l_60 = l_52 * l_59;
const float l_61 = l_57 + l_60;
l_arr_29[l_mut_55] = l_61;
}
l_mut_31 = l_mut_47;
l_mut_34 = l_mut_34 + uint(128);
}
shared_memory_62[thread_index_in_threadgroup] = l_mut_31;
shared_memory_63[thread_index_in_threadgroup] = l_mut_32;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_64 = total_thread_in_threadgroup / uint(2);
l_mut_65 = l_64;
while (true) {
const bool l_66 = l_mut_65 > uint(0);
const bool l_67 = !l_66;
if (l_67) {
break;}
const bool l_68 = thread_index_in_threadgroup < l_mut_65;
if (l_68) {
const uint l_69 = thread_index_in_threadgroup + l_mut_65;
const float l_70 = shared_memory_62[l_69];
const uint l_71 = thread_index_in_threadgroup + l_mut_65;
const float l_72 = shared_memory_63[l_71];
const float l_73 = shared_memory_62[thread_index_in_threadgroup];
const float l_74 = shared_memory_63[thread_index_in_threadgroup];
l_mut_47 = l_73;
const bool l_75 = l_70 > l_mut_47;
if (l_75) {
l_mut_47 = l_70;
}
const float l_76 = l_73 - l_mut_47;
const float l_77 = exp(l_76);
const float l_78 = l_70 - l_mut_47;
const float l_79 = exp(l_78);
shared_memory_62[thread_index_in_threadgroup] = l_mut_47;
const float l_80 = l_74 * l_77;
const float l_81 = l_72 * l_79;
const float l_82 = l_80 + l_81;
shared_memory_63[thread_index_in_threadgroup] = l_82;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_65 = l_mut_65 / uint(2);
}
const float l_83 = shared_memory_62[uint(0)];
const float l_84 = shared_memory_63[uint(0)];
l_mut_47 = float(0.0);
const bool l_85 = l_mut_32 > float(0.0);
const bool l_86 = l_84 > float(0.0);
const bool l_87 = l_85 && l_86;
if (l_87) {
const float l_88 = l_mut_31 - l_83;
const float l_89 = exp(l_88);
const float l_90 = l_89 / l_84;
l_mut_47 = l_90;
}
const uint l_92 = l_2 + uint(31);
const uint l_93 = l_92 / uint(32);

for (uint l_mut_94 = uint(0); l_mut_94 < l_93; ++l_mut_94) {
const uint l_95 = l_mut_94 * uint(32);

for (uint l_mut_96 = uint(0); l_mut_96 < uint(32); ++l_mut_96) {
const uint l_97 = l_95 + l_mut_96;
const bool l_98 = l_97 < l_2;
if (l_98) {
const uint l_99 = thread_index_in_threadgroup * uint(33);
const uint l_100 = l_99 + l_mut_96;
const uint l_101 = l_95 + l_mut_96;
const float l_102 = l_arr_29[l_101];
const float l_103 = l_102 * l_mut_47;
shared_memory_91[l_100] = l_103;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_104 = thread_index_in_threadgroup < uint(32);
const uint l_105 = l_95 + thread_index_in_threadgroup;
const bool l_106 = l_105 < l_2;
const bool l_107 = l_104 && l_106;
if (l_107) {
l_mut_40 = float(0.0);

for (uint l_mut_108 = uint(0); l_mut_108 < uint(128); ++l_mut_108) {
const uint l_109 = l_mut_108 * uint(33);
const uint l_110 = l_109 + thread_index_in_threadgroup;
const float l_111 = shared_memory_91[l_110];
l_mut_40 = l_mut_40 + l_111;
}
const uint l_112 = l_28 + l_95;
const uint l_113 = l_112 + thread_index_in_threadgroup;
buffer_4[l_113] = l_mut_40;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}

}
