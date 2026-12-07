#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void qk_norm_partial_rope_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    device bfloat * buffer_4 [[buffer(4)]],
    const device float * buffer_5 [[buffer(5)]],
    const device uint * buffer_6 [[buffer(6)]],
    constant info_st& info [[buffer(7)]],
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
threadgroup uchar dynamic_shared_mem[1056];
// Shared array size: 8, 32 bytes
threadgroup float* shared_memory_21 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 256, 1024 bytes
threadgroup float* shared_memory_35 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[32]);
float l_mut_12;
uint l_mut_13;
uint l_mut_37;
uint l_mut_48;
const uint l_0 = buffer_6[uint(0)];
const uint l_1 = buffer_6[uint(1)];
const uint l_2 = buffer_6[uint(2)];
const uint l_3 = buffer_6[uint(3)];
const float l_4 = buffer_5[uint(0)];
const uint l_5 = threadgroup_index_in_grid % l_1;
const uint l_6 = threadgroup_index_in_grid / l_1;
const uint l_7 = l_6 / l_0;
const uint l_8 = threadgroup_index_in_grid * l_2;
const uint l_9 = l_7 * l_1;
const uint l_10 = l_9 + l_5;
const uint l_11 = l_10 * l_3;
l_mut_12 = float(0.0);
l_mut_13 = thread_index_in_threadgroup;
while (true) {
const bool l_14 = l_mut_13 < l_2;
const bool l_15 = !l_14;
if (l_15) {
break;}
const uint l_16 = l_8 + l_mut_13;
const bfloat l_17 = buffer_0[l_16];
const float l_18 = float(l_17);
const float l_19 = l_18 * l_18;
l_mut_12 = l_mut_12 + l_19;
l_mut_13 = l_mut_13 + total_thread_in_threadgroup;
}
const float l_20 = float {simd_sum(l_mut_12)
};
const uint l_22 = total_thread_in_threadgroup / simd_size;
const uint l_23 = thread_index_in_threadgroup % simd_size;
const bool l_24 = l_23 == uint(0);
if (l_24) {
const uint l_25 = thread_index_in_threadgroup / simd_size;
shared_memory_21[l_25] = l_20;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_26 = thread_index_in_threadgroup % simd_size;
l_mut_12 = float(0.0);
const bool l_27 = l_26 < l_22;
if (l_27) {
const float l_28 = shared_memory_21[l_26];
l_mut_12 = l_28;
}
const float l_29 = float {simd_sum(l_mut_12)
};
const float l_30 = float(l_2);
const float l_31 = l_29 / l_30;
const float l_32 = l_31 + l_4;
const float l_33 = sqrt(l_32);
const float l_34 = float(1.0) / l_33;
const uint l_36 = uint(2) * l_3;
l_mut_37 = thread_index_in_threadgroup;
while (true) {
const bool l_38 = l_mut_37 < l_36;
const bool l_39 = !l_38;
if (l_39) {
break;}
const uint l_40 = l_8 + l_mut_37;
const bfloat l_41 = buffer_0[l_40];
const float l_42 = float(l_41);
const float l_43 = l_42 * l_34;
const float l_44 = buffer_1[l_mut_37];
const float l_45 = l_43 * l_44;
const bfloat l_46 = bfloat(l_45);
const float l_47 = float(l_46);
shared_memory_35[l_mut_37] = l_47;
l_mut_37 = l_mut_37 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_48 = thread_index_in_threadgroup;
while (true) {
const bool l_49 = l_mut_48 < l_2;
const bool l_50 = !l_49;
if (l_50) {
break;}
const bool l_51 = l_mut_48 < l_3;
if (l_51) {
const float l_52 = shared_memory_35[l_mut_48];
const uint l_53 = l_mut_48 + l_3;
const float l_54 = shared_memory_35[l_53];
const uint l_55 = l_8 + l_mut_48;
const uint l_56 = l_11 + l_mut_48;
const float l_57 = buffer_2[l_56];
const float l_58 = l_52 * l_57;
const uint l_59 = l_11 + l_mut_48;
const float l_60 = buffer_3[l_59];
const float l_61 = l_54 * l_60;
const float l_62 = l_58 - l_61;
const bfloat l_63 = bfloat(l_62);
buffer_4[l_55] = l_63;
} else {
const bool l_64 = l_mut_48 < l_36;
if (l_64) {
const uint l_65 = l_mut_48 - l_3;
const float l_66 = shared_memory_35[l_65];
const float l_67 = shared_memory_35[l_mut_48];
const uint l_68 = l_8 + l_mut_48;
const uint l_69 = l_11 + l_65;
const float l_70 = buffer_2[l_69];
const float l_71 = l_67 * l_70;
const uint l_72 = l_11 + l_65;
const float l_73 = buffer_3[l_72];
const float l_74 = l_66 * l_73;
const float l_75 = l_71 + l_74;
const bfloat l_76 = bfloat(l_75);
buffer_4[l_68] = l_76;
} else {
const uint l_77 = l_8 + l_mut_48;
const uint l_78 = l_8 + l_mut_48;
const bfloat l_79 = buffer_0[l_78];
const float l_80 = float(l_79);
const float l_81 = l_80 * l_34;
const float l_82 = buffer_1[l_mut_48];
const float l_83 = l_81 * l_82;
const bfloat l_84 = bfloat(l_83);
buffer_4[l_77] = l_84;
}
}
l_mut_48 = l_mut_48 + total_thread_in_threadgroup;
}

}
