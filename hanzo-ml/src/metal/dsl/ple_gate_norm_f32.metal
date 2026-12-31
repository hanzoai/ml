#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[20];
};

[[kernel]]
void ple_gate_norm_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device float * buffer_4 [[buffer(4)]],
    const device float * buffer_5 [[buffer(5)]],
    device float * buffer_6 [[buffer(6)]],
    device float * buffer_7 [[buffer(7)]],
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
uint l_mut_26;
uint l_mut_66;
uint l_mut_94;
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
const float l_19 = buffer_0[l_18];
const uint l_20 = l_8 + l_mut_15;
const float l_21 = buffer_1[l_20];
const float l_22 = l_19 * l_19;
l_mut_13 = l_mut_13 + l_22;
const float l_23 = l_21 * l_21;
l_mut_14 = l_mut_14 + l_23;
l_mut_15 = l_mut_15 + total_thread_in_threadgroup;
}
const float l_24 = float(l_2);
const float l_25 = float(1.0) / l_24;
shared_memory_11[thread_index_in_threadgroup] = l_mut_13;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_26 = uint(128);
while (true) {
const bool l_27 = l_mut_26 > uint(0);
const bool l_28 = !l_27;
if (l_28) {
break;}
const bool l_29 = thread_index_in_threadgroup < l_mut_26;
if (l_29) {
const float l_30 = shared_memory_11[thread_index_in_threadgroup];
const uint l_31 = thread_index_in_threadgroup + l_mut_26;
const float l_32 = shared_memory_11[l_31];
const float l_33 = l_30 + l_32;
shared_memory_11[thread_index_in_threadgroup] = l_33;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_26 = l_mut_26 >> uint(1);
}
const float l_34 = shared_memory_11[uint(0)];
shared_memory_12[thread_index_in_threadgroup] = l_mut_14;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_26 = uint(128);
while (true) {
const bool l_35 = l_mut_26 > uint(0);
const bool l_36 = !l_35;
if (l_36) {
break;}
const bool l_37 = thread_index_in_threadgroup < l_mut_26;
if (l_37) {
const float l_38 = shared_memory_12[thread_index_in_threadgroup];
const uint l_39 = thread_index_in_threadgroup + l_mut_26;
const float l_40 = shared_memory_12[l_39];
const float l_41 = l_38 + l_40;
shared_memory_12[thread_index_in_threadgroup] = l_41;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_26 = l_mut_26 >> uint(1);
}
const float l_42 = shared_memory_12[uint(0)];
const float l_43 = l_34 * l_25;
const float l_44 = l_43 + l_3;
const float l_45 = sqrt(l_44);
const float l_46 = float(1.0) / l_45;
const float l_47 = l_42 * l_25;
const float l_48 = l_47 + l_3;
const float l_49 = sqrt(l_48);
const float l_50 = float(1.0) / l_49;
l_mut_14 = float(0.0);
l_mut_26 = thread_index_in_threadgroup;
while (true) {
const bool l_51 = l_mut_26 < l_2;
const bool l_52 = !l_51;
if (l_52) {
break;}
const uint l_53 = l_8 + l_mut_26;
const float l_54 = buffer_0[l_53];
const float l_55 = l_54 * l_46;
const uint l_56 = l_9 + l_mut_26;
const float l_57 = buffer_3[l_56];
const float l_58 = l_55 * l_57;
const uint l_59 = l_8 + l_mut_26;
const float l_60 = buffer_1[l_59];
const float l_61 = l_60 * l_50;
const uint l_62 = l_9 + l_mut_26;
const float l_63 = buffer_4[l_62];
const float l_64 = l_61 * l_63;
const float l_65 = l_58 * l_64;
l_mut_14 = l_mut_14 + l_65;
l_mut_26 = l_mut_26 + total_thread_in_threadgroup;
}
shared_memory_11[thread_index_in_threadgroup] = l_mut_14;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_66 = uint(128);
while (true) {
const bool l_67 = l_mut_66 > uint(0);
const bool l_68 = !l_67;
if (l_68) {
break;}
const bool l_69 = thread_index_in_threadgroup < l_mut_66;
if (l_69) {
const float l_70 = shared_memory_11[thread_index_in_threadgroup];
const uint l_71 = thread_index_in_threadgroup + l_mut_66;
const float l_72 = shared_memory_11[l_71];
const float l_73 = l_70 + l_72;
shared_memory_11[thread_index_in_threadgroup] = l_73;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_66 = l_mut_66 >> uint(1);
}
const float l_74 = shared_memory_11[uint(0)];
const float l_75 = sqrt(l_25);
const float l_76 = l_74 * l_75;
const bool l_77 = l_76 < float(0.0);
if (l_77) {
const float l_78 = -l_76;
l_mut_14 = l_78;
} else {
l_mut_14 = l_76;
}
l_mut_13 = float(9.999999974752427e-7);
const bool l_79 = l_mut_14 > float(9.999999974752427e-7);
if (l_79) {
l_mut_13 = l_mut_14;
}
l_mut_14 = float(0.0);
const bool l_80 = l_76 > float(0.0);
if (l_80) {
l_mut_14 = float(1.0);
} else {
const bool l_81 = l_76 < float(0.0);
if (l_81) {
l_mut_14 = float(-1.0);
}
}
const float l_82 = sqrt(l_mut_13);
const float l_83 = l_mut_14 * l_82;
const float l_84 = -l_83;
const float l_85 = exp(l_84);
const float l_86 = float(1.0) + l_85;
const float l_87 = float(1.0) / l_86;
l_mut_14 = float(0.0);
l_mut_66 = thread_index_in_threadgroup;
while (true) {
const bool l_88 = l_mut_66 < l_2;
const bool l_89 = !l_88;
if (l_89) {
break;}
const uint l_90 = l_10 + l_mut_66;
const float l_91 = buffer_2[l_90];
const float l_92 = l_87 * l_91;
const float l_93 = l_92 * l_92;
l_mut_14 = l_mut_14 + l_93;
l_mut_66 = l_mut_66 + total_thread_in_threadgroup;
}
shared_memory_12[thread_index_in_threadgroup] = l_mut_14;
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_94 = uint(128);
while (true) {
const bool l_95 = l_mut_94 > uint(0);
const bool l_96 = !l_95;
if (l_96) {
break;}
const bool l_97 = thread_index_in_threadgroup < l_mut_94;
if (l_97) {
const float l_98 = shared_memory_12[thread_index_in_threadgroup];
const uint l_99 = thread_index_in_threadgroup + l_mut_94;
const float l_100 = shared_memory_12[l_99];
const float l_101 = l_98 + l_100;
shared_memory_12[thread_index_in_threadgroup] = l_101;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_94 = l_mut_94 >> uint(1);
}
const float l_102 = shared_memory_12[uint(0)];
const float l_103 = l_102 * l_25;
const float l_104 = l_103 + l_3;
const float l_105 = sqrt(l_104);
const float l_106 = float(1.0) / l_105;
l_mut_94 = thread_index_in_threadgroup;
while (true) {
const bool l_107 = l_mut_94 < l_2;
const bool l_108 = !l_107;
if (l_108) {
break;}
const uint l_109 = l_10 + l_mut_94;
const float l_110 = buffer_2[l_109];
const float l_111 = l_87 * l_110;
const uint l_112 = l_8 + l_mut_94;
buffer_6[l_112] = l_111;
const float l_113 = l_111 * l_106;
const uint l_114 = l_9 + l_mut_94;
const float l_115 = buffer_5[l_114];
const float l_116 = l_113 * l_115;
const uint l_117 = l_8 + l_mut_94;
buffer_7[l_117] = l_116;
l_mut_94 = l_mut_94 + total_thread_in_threadgroup;
}

}
