#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void qsa_topk_expand(
    const device float * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    device uint * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    constant info_st& info [[buffer(4)]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
uint threadgroup_index_in_grid = (threadgroup_pos_in_grid.z * threadgroups_per_grid.y * threadgroups_per_grid.x) + (threadgroup_pos_in_grid.y * threadgroups_per_grid.x) + threadgroup_pos_in_grid.x;
threadgroup uchar dynamic_shared_mem[3088];
// Shared array size: 256, 1024 bytes
threadgroup atomic_uint* shared_memory_16 = reinterpret_cast<threadgroup atomic_uint*>(&dynamic_shared_mem[0]);
// Shared array size: 4, 16 bytes
threadgroup uint* shared_memory_17 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[1024]);
// Shared array size: 256, 1024 bytes
threadgroup uint* shared_memory_18 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[1040]);
// Shared array size: 256, 1024 bytes
threadgroup uint* shared_memory_19 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[2064]);
uint l_mut_21;
uint l_mut_24;
uint l_mut_42;
float l_mut_59;
uint l_mut_73;
uint l_mut_74;
uint l_mut_75;
uint l_mut_76;
const uint l_0 = buffer_3[uint(0)];
const uint l_1 = buffer_3[uint(1)];
const uint l_2 = buffer_3[uint(2)];
const uint l_3 = buffer_3[uint(3)];
const uint l_4 = buffer_3[uint(4)];
const bool l_5 = threadgroup_index_in_grid >= l_0;
if (l_5) {
return;}
const uint l_6 = threadgroup_index_in_grid * l_1;
const uint l_7 = threadgroup_index_in_grid * l_4;
const uint l_8 = threadgroup_index_in_grid * uint(3);
const uint l_9 = buffer_1[l_8];
const uint l_10 = threadgroup_index_in_grid * uint(3);
const uint l_11 = l_10 + uint(1);
const uint l_12 = buffer_1[l_11];
const uint l_13 = threadgroup_index_in_grid * uint(3);
const uint l_14 = l_13 + uint(2);
const uint l_15 = buffer_1[l_14];
const bool l_20 = l_9 <= l_2;
if (l_20) {
l_mut_21 = thread_index_in_threadgroup;
while (true) {
const bool l_22 = l_mut_21 < l_9;
const bool l_23 = !l_22;
if (l_23) {
break;}
l_mut_24 = uint(0);
while (true) {
const bool l_25 = l_mut_24 < l_3;
const bool l_26 = !l_25;
if (l_26) {
break;}
const uint l_27 = l_mut_21 * l_3;
const uint l_28 = l_27 + l_mut_24;
const bool l_29 = l_28 < l_4;
if (l_29) {
const uint l_30 = l_7 + l_28;
const uint l_31 = l_mut_21 * l_3;
const uint l_32 = l_31 + l_mut_24;
buffer_2[l_30] = l_32;
}
l_mut_24 = l_mut_24 + uint(1);
}
l_mut_21 = l_mut_21 + uint(256);
}
const uint l_33 = l_9 * l_3;
l_mut_24 = thread_index_in_threadgroup;
while (true) {
const bool l_34 = l_mut_24 < l_15;
const bool l_35 = !l_34;
if (l_35) {
break;}
const uint l_36 = l_33 + l_mut_24;
const bool l_37 = l_36 < l_4;
if (l_37) {
const uint l_38 = l_7 + l_36;
const uint l_39 = l_12 + l_mut_24;
buffer_2[l_38] = l_39;
}
l_mut_24 = l_mut_24 + uint(256);
}
const uint l_40 = l_33 + l_15;
const uint l_41 = l_40 + thread_index_in_threadgroup;
l_mut_42 = l_41;
while (true) {
const bool l_43 = l_mut_42 < l_4;
const bool l_44 = !l_43;
if (l_44) {
break;}
const uint l_45 = l_7 + l_mut_42;
buffer_2[l_45] = uint(4294967295);
l_mut_42 = l_mut_42 + uint(256);
}
return;}
const bool l_46 = thread_index_in_threadgroup == uint(0);
if (l_46) {
shared_memory_17[uint(0)] = uint(0);
shared_memory_17[uint(1)] = uint(0);
shared_memory_17[uint(2)] = l_2;
shared_memory_17[uint(3)] = uint(0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_42 = uint(0);
while (true) {
const bool l_47 = l_mut_42 < uint(4);
const bool l_48 = !l_47;
if (l_48) {
break;}
const uint l_49 = l_mut_42 * uint(8);
const uint l_50 = uint(24) - l_49;
threadgroup atomic_uint* l_51 = &shared_memory_16[thread_index_in_threadgroup];
atomic_store_explicit(l_51, uint(0), memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_52 = shared_memory_17[uint(0)];
const uint l_53 = shared_memory_17[uint(1)];
l_mut_24 = thread_index_in_threadgroup;
while (true) {
const bool l_54 = l_mut_24 < l_9;
const bool l_55 = !l_54;
if (l_55) {
break;}
const uint l_56 = l_6 + l_mut_24;
const float l_57 = buffer_0[l_56];
l_mut_21 = uint(4294967295);
const bool l_58 = l_57 == l_57;
if (l_58) {
l_mut_59 = l_57;
const bool l_60 = l_mut_59 == float(0.0);
if (l_60) {
l_mut_59 = float(0.0);
}
const uint l_61 = reinterpret_cast<thread uint const&>(l_mut_59);
const uint l_62 = l_61 & uint(2147483648);
const bool l_63 = l_62 != uint(0);
if (l_63) {
l_mut_21 = l_61;
} else {
const uint l_64 = uint(2147483647) - l_61;
l_mut_21 = l_64;
}
}
const uint l_65 = l_mut_21 & l_53;
const bool l_66 = l_65 == l_52;
if (l_66) {
const uint l_67 = l_mut_21 >> l_50;
const uint l_68 = l_67 & uint(255);
threadgroup atomic_uint* l_69 = &shared_memory_16[l_68];
const uint l_70 = atomic_fetch_add_explicit(l_69, uint(1), memory_order_relaxed);
}
l_mut_24 = l_mut_24 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_71 = thread_index_in_threadgroup == uint(0);
if (l_71) {
const uint l_72 = shared_memory_17[uint(2)];
l_mut_21 = uint(0);
l_mut_73 = uint(255);
l_mut_74 = uint(0);
l_mut_75 = uint(0);
l_mut_76 = uint(0);
while (true) {
const bool l_77 = l_mut_76 < uint(256);
const bool l_78 = !l_77;
if (l_78) {
break;}
const bool l_79 = l_mut_75 == uint(0);
if (l_79) {
threadgroup atomic_uint* l_80 = &shared_memory_16[l_mut_76];
const uint l_81 = atomic_load_explicit(l_80, memory_order_relaxed);
const uint l_82 = l_mut_21 + l_81;
const bool l_83 = l_82 >= l_72;
if (l_83) {
l_mut_73 = l_mut_76;
l_mut_74 = l_mut_21;
l_mut_75 = uint(1);
}
l_mut_21 = l_mut_21 + l_81;
}
l_mut_76 = l_mut_76 + uint(1);
}
const uint l_84 = l_mut_73 << l_50;
const uint l_85 = l_52 | l_84;
shared_memory_17[uint(0)] = l_85;
const uint l_86 = uint(255) << l_50;
const uint l_87 = l_53 | l_86;
shared_memory_17[uint(1)] = l_87;
const uint l_88 = l_72 - l_mut_74;
shared_memory_17[uint(2)] = l_88;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_42 = l_mut_42 + uint(1);
}
const uint l_89 = shared_memory_17[uint(0)];
l_mut_76 = uint(0);
while (true) {
const bool l_90 = l_mut_76 < l_9;
const bool l_91 = !l_90;
if (l_91) {
break;}
const uint l_92 = l_mut_76 + thread_index_in_threadgroup;
l_mut_75 = uint(0);
const bool l_93 = l_92 < l_9;
if (l_93) {
const uint l_94 = l_6 + l_92;
const float l_95 = buffer_0[l_94];
l_mut_74 = uint(4294967295);
const bool l_96 = l_95 == l_95;
if (l_96) {
l_mut_59 = l_95;
const bool l_97 = l_mut_59 == float(0.0);
if (l_97) {
l_mut_59 = float(0.0);
}
const uint l_98 = reinterpret_cast<thread uint const&>(l_mut_59);
const uint l_99 = l_98 & uint(2147483648);
const bool l_100 = l_99 != uint(0);
if (l_100) {
l_mut_74 = l_98;
} else {
const uint l_101 = uint(2147483647) - l_98;
l_mut_74 = l_101;
}
}
const bool l_102 = l_mut_74 < l_89;
if (l_102) {
l_mut_75 = uint(1);
} else {
const bool l_103 = l_mut_74 == l_89;
if (l_103) {
l_mut_75 = uint(2);
}
}
}
shared_memory_18[thread_index_in_threadgroup] = l_mut_75;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_104 = thread_index_in_threadgroup == uint(0);
if (l_104) {
const uint l_105 = shared_memory_17[uint(3)];
l_mut_75 = l_105;
const uint l_106 = shared_memory_17[uint(2)];
l_mut_74 = l_106;
l_mut_73 = uint(0);
while (true) {
const bool l_107 = l_mut_73 < uint(256);
const bool l_108 = !l_107;
if (l_108) {
break;}
const uint l_109 = shared_memory_18[l_mut_73];
const bool l_110 = l_109 == uint(1);
if (l_110) {
shared_memory_19[l_mut_73] = l_mut_75;
l_mut_75 = l_mut_75 + uint(1);
} else {
const bool l_111 = l_109 == uint(2);
const bool l_112 = l_mut_74 > uint(0);
const bool l_113 = l_111 && l_112;
if (l_113) {
shared_memory_19[l_mut_73] = l_mut_75;
l_mut_75 = l_mut_75 + uint(1);
l_mut_74 = l_mut_74 - uint(1);
} else {
shared_memory_19[l_mut_73] = uint(4294967295);
}
}
l_mut_73 = l_mut_73 + uint(1);
}
shared_memory_17[uint(3)] = l_mut_75;
shared_memory_17[uint(2)] = l_mut_74;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_114 = shared_memory_19[thread_index_in_threadgroup];
const bool l_115 = l_114 != uint(4294967295);
if (l_115) {
l_mut_75 = uint(0);
while (true) {
const bool l_116 = l_mut_75 < l_3;
const bool l_117 = !l_116;
if (l_117) {
break;}
const uint l_118 = l_114 * l_3;
const uint l_119 = l_118 + l_mut_75;
const bool l_120 = l_119 < l_4;
if (l_120) {
const uint l_121 = l_7 + l_119;
const uint l_122 = l_92 * l_3;
const uint l_123 = l_122 + l_mut_75;
buffer_2[l_121] = l_123;
}
l_mut_75 = l_mut_75 + uint(1);
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_76 = l_mut_76 + uint(256);
}
const uint l_124 = l_2 * l_3;
l_mut_75 = thread_index_in_threadgroup;
while (true) {
const bool l_125 = l_mut_75 < l_15;
const bool l_126 = !l_125;
if (l_126) {
break;}
const uint l_127 = l_124 + l_mut_75;
const bool l_128 = l_127 < l_4;
if (l_128) {
const uint l_129 = l_7 + l_127;
const uint l_130 = l_12 + l_mut_75;
buffer_2[l_129] = l_130;
}
l_mut_75 = l_mut_75 + uint(256);
}
const uint l_131 = l_124 + l_15;
const uint l_132 = l_131 + thread_index_in_threadgroup;
l_mut_74 = l_132;
while (true) {
const bool l_133 = l_mut_74 < l_4;
const bool l_134 = !l_133;
if (l_134) {
break;}
const uint l_135 = l_7 + l_mut_74;
buffer_2[l_135] = uint(4294967295);
l_mut_74 = l_mut_74 + uint(256);
}

}
