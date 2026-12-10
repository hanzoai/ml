#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[20];
};

[[kernel]]
void ple_gate_norm_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device bfloat * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device float * buffer_4 [[buffer(4)]],
    const device float * buffer_5 [[buffer(5)]],
    device bfloat * buffer_6 [[buffer(6)]],
    device bfloat * buffer_7 [[buffer(7)]],
    const device float * buffer_8 [[buffer(8)]],
    const device uint * buffer_9 [[buffer(9)]],
    constant info_st& info [[buffer(10)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
threadgroup uchar dynamic_shared_mem[2048];
// Shared array size: 256, 1024 bytes
threadgroup float* shared_memory_11 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 256, 1024 bytes
threadgroup float* shared_memory_12 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[1024]);
float l_mut_13;
float l_mut_14;
uint l_mut_15;
uint l_mut_28;
uint l_mut_70;
uint l_mut_99;
const uint l_0 = buffer_9[uint(0)];
const uint l_1 = buffer_9[uint(1)];
const uint l_2 = buffer_9[uint(2)];
const float l_3 = buffer_8[uint(0)];
const uint l_4 = l_0 * l_1;
const bool l_5 = threadgroup_pos_in_grid.x >= l_4;
if (l_5) {
return;}
const uint l_6 = threadgroup_pos_in_grid.x / l_1;
const uint l_7 = threadgroup_pos_in_grid.x % l_1;
const uint l_8 = threadgroup_pos_in_grid.x * l_2;
const uint l_9 = l_7 * l_2;
const uint l_10 = l_6 * l_2;
l_mut_13 = float(0.0);
l_mut_14 = float(0.0);
l_mut_15 = thread_index_in_threadgroup;
while (true) {
const bool l_16 = l_mut_15 < l_2;
const bool l_17 = !l_16;
if (l_17) {
break;}
const uint l_18 = l_8 + l_mut_15;
const bfloat l_19 = buffer_0[l_18];
const float l_20 = float(l_19);
const uint l_21 = l_8 + l_mut_15;
const bfloat l_22 = buffer_1[l_21];
const float l_23 = float(l_22);
const float l_24 = l_20 * l_20;
l_mut_13 = l_mut_13 + l_24;
const float l_25 = l_23 * l_23;
l_mut_14 = l_mut_14 + l_25;
l_mut_15 = l_mut_15 + total_thread_in_threadgroup;
}
const float l_26 = float(l_2);
const float l_27 = float(1.0) / l_26;
shared_memory_11[thread_index_in_threadgroup] = l_mut_13;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_28 = uint(128);
while (true) {
const bool l_29 = l_mut_28 > uint(0);
const bool l_30 = !l_29;
if (l_30) {
break;}
const bool l_31 = thread_index_in_threadgroup < l_mut_28;
if (l_31) {
const float l_32 = shared_memory_11[thread_index_in_threadgroup];
const uint l_33 = thread_index_in_threadgroup + l_mut_28;
const float l_34 = shared_memory_11[l_33];
const float l_35 = l_32 + l_34;
shared_memory_11[thread_index_in_threadgroup] = l_35;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_28 = l_mut_28 >> uint(1);
}
const float l_36 = shared_memory_11[uint(0)];
shared_memory_12[thread_index_in_threadgroup] = l_mut_14;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_28 = uint(128);
while (true) {
const bool l_37 = l_mut_28 > uint(0);
const bool l_38 = !l_37;
if (l_38) {
break;}
const bool l_39 = thread_index_in_threadgroup < l_mut_28;
if (l_39) {
const float l_40 = shared_memory_12[thread_index_in_threadgroup];
const uint l_41 = thread_index_in_threadgroup + l_mut_28;
const float l_42 = shared_memory_12[l_41];
const float l_43 = l_40 + l_42;
shared_memory_12[thread_index_in_threadgroup] = l_43;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_28 = l_mut_28 >> uint(1);
}
const float l_44 = shared_memory_12[uint(0)];
const float l_45 = l_36 * l_27;
const float l_46 = l_45 + l_3;
const float l_47 = sqrt(l_46);
const float l_48 = float(1.0) / l_47;
const float l_49 = l_44 * l_27;
const float l_50 = l_49 + l_3;
const float l_51 = sqrt(l_50);
const float l_52 = float(1.0) / l_51;
l_mut_14 = float(0.0);
l_mut_28 = thread_index_in_threadgroup;
while (true) {
const bool l_53 = l_mut_28 < l_2;
const bool l_54 = !l_53;
if (l_54) {
break;}
const uint l_55 = l_8 + l_mut_28;
const bfloat l_56 = buffer_0[l_55];
const float l_57 = float(l_56);
const float l_58 = l_57 * l_48;
const uint l_59 = l_9 + l_mut_28;
const float l_60 = buffer_3[l_59];
const float l_61 = l_58 * l_60;
const uint l_62 = l_8 + l_mut_28;
const bfloat l_63 = buffer_1[l_62];
const float l_64 = float(l_63);
const float l_65 = l_64 * l_52;
const uint l_66 = l_9 + l_mut_28;
const float l_67 = buffer_4[l_66];
const float l_68 = l_65 * l_67;
const float l_69 = l_61 * l_68;
l_mut_14 = l_mut_14 + l_69;
l_mut_28 = l_mut_28 + total_thread_in_threadgroup;
}
shared_memory_11[thread_index_in_threadgroup] = l_mut_14;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_70 = uint(128);
while (true) {
const bool l_71 = l_mut_70 > uint(0);
const bool l_72 = !l_71;
if (l_72) {
break;}
const bool l_73 = thread_index_in_threadgroup < l_mut_70;
if (l_73) {
const float l_74 = shared_memory_11[thread_index_in_threadgroup];
const uint l_75 = thread_index_in_threadgroup + l_mut_70;
const float l_76 = shared_memory_11[l_75];
const float l_77 = l_74 + l_76;
shared_memory_11[thread_index_in_threadgroup] = l_77;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_70 = l_mut_70 >> uint(1);
}
const float l_78 = shared_memory_11[uint(0)];
const float l_79 = sqrt(l_27);
const float l_80 = l_78 * l_79;
const bool l_81 = l_80 < float(0.0);
if (l_81) {
const float l_82 = -l_80;
l_mut_14 = l_82;
} else {
l_mut_14 = l_80;
}
l_mut_13 = float(9.999999974752427e-7);
const bool l_83 = l_mut_14 > float(9.999999974752427e-7);
if (l_83) {
l_mut_13 = l_mut_14;
}
l_mut_14 = float(0.0);
const bool l_84 = l_80 > float(0.0);
if (l_84) {
l_mut_14 = float(1.0);
} else {
const bool l_85 = l_80 < float(0.0);
if (l_85) {
l_mut_14 = float(-1.0);
}
}
const float l_86 = sqrt(l_mut_13);
const float l_87 = l_mut_14 * l_86;
const float l_88 = -l_87;
const float l_89 = exp(l_88);
const float l_90 = float(1.0) + l_89;
const float l_91 = float(1.0) / l_90;
l_mut_14 = float(0.0);
l_mut_70 = thread_index_in_threadgroup;
while (true) {
const bool l_92 = l_mut_70 < l_2;
const bool l_93 = !l_92;
if (l_93) {
break;}
const uint l_94 = l_10 + l_mut_70;
const bfloat l_95 = buffer_2[l_94];
const float l_96 = float(l_95);
const float l_97 = l_91 * l_96;
const float l_98 = l_97 * l_97;
l_mut_14 = l_mut_14 + l_98;
l_mut_70 = l_mut_70 + total_thread_in_threadgroup;
}
shared_memory_12[thread_index_in_threadgroup] = l_mut_14;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_99 = uint(128);
while (true) {
const bool l_100 = l_mut_99 > uint(0);
const bool l_101 = !l_100;
if (l_101) {
break;}
const bool l_102 = thread_index_in_threadgroup < l_mut_99;
if (l_102) {
const float l_103 = shared_memory_12[thread_index_in_threadgroup];
const uint l_104 = thread_index_in_threadgroup + l_mut_99;
const float l_105 = shared_memory_12[l_104];
const float l_106 = l_103 + l_105;
shared_memory_12[thread_index_in_threadgroup] = l_106;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_99 = l_mut_99 >> uint(1);
}
const float l_107 = shared_memory_12[uint(0)];
const float l_108 = l_107 * l_27;
const float l_109 = l_108 + l_3;
const float l_110 = sqrt(l_109);
const float l_111 = float(1.0) / l_110;
l_mut_99 = thread_index_in_threadgroup;
while (true) {
const bool l_112 = l_mut_99 < l_2;
const bool l_113 = !l_112;
if (l_113) {
break;}
const uint l_114 = l_10 + l_mut_99;
const bfloat l_115 = buffer_2[l_114];
const float l_116 = float(l_115);
const float l_117 = l_91 * l_116;
const bfloat l_118 = bfloat(l_117);
const uint l_119 = l_8 + l_mut_99;
buffer_6[l_119] = l_118;
const float l_120 = float(l_118);
const float l_121 = l_120 * l_111;
const uint l_122 = l_9 + l_mut_99;
const float l_123 = buffer_5[l_122];
const float l_124 = l_121 * l_123;
const uint l_125 = l_8 + l_mut_99;
const bfloat l_126 = bfloat(l_124);
buffer_7[l_125] = l_126;
l_mut_99 = l_mut_99 + total_thread_in_threadgroup;
}

}
