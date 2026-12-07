#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void qk_norm_partial_rope_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    device float * buffer_4 [[buffer(4)]],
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
threadgroup float* shared_memory_20 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 256, 1024 bytes
threadgroup float* shared_memory_34 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[32]);
float l_mut_12;
uint l_mut_13;
uint l_mut_36;
uint l_mut_44;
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
const float l_17 = buffer_0[l_16];
const float l_18 = l_17 * l_17;
l_mut_12 = l_mut_12 + l_18;
l_mut_13 = l_mut_13 + total_thread_in_threadgroup;
}
const float l_19 = float {simd_sum(l_mut_12)
};
const uint l_21 = total_thread_in_threadgroup / simd_size;
const uint l_22 = thread_index_in_threadgroup % simd_size;
const bool l_23 = l_22 == uint(0);
if (l_23) {
const uint l_24 = thread_index_in_threadgroup / simd_size;
shared_memory_20[l_24] = l_19;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_25 = thread_index_in_threadgroup % simd_size;
l_mut_12 = float(0.0);
const bool l_26 = l_25 < l_21;
if (l_26) {
const float l_27 = shared_memory_20[l_25];
l_mut_12 = l_27;
}
const float l_28 = float {simd_sum(l_mut_12)
};
const float l_29 = float(l_2);
const float l_30 = l_28 / l_29;
const float l_31 = l_30 + l_4;
const float l_32 = sqrt(l_31);
const float l_33 = float(1.0) / l_32;
const uint l_35 = uint(2) * l_3;
l_mut_36 = thread_index_in_threadgroup;
while (true) {
const bool l_37 = l_mut_36 < l_35;
const bool l_38 = !l_37;
if (l_38) {
break;}
const uint l_39 = l_8 + l_mut_36;
const float l_40 = buffer_0[l_39];
const float l_41 = l_40 * l_33;
const float l_42 = buffer_1[l_mut_36];
const float l_43 = l_41 * l_42;
shared_memory_34[l_mut_36] = l_43;
l_mut_36 = l_mut_36 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_44 = thread_index_in_threadgroup;
while (true) {
const bool l_45 = l_mut_44 < l_2;
const bool l_46 = !l_45;
if (l_46) {
break;}
const bool l_47 = l_mut_44 < l_3;
if (l_47) {
const float l_48 = shared_memory_34[l_mut_44];
const uint l_49 = l_mut_44 + l_3;
const float l_50 = shared_memory_34[l_49];
const uint l_51 = l_8 + l_mut_44;
const uint l_52 = l_11 + l_mut_44;
const float l_53 = buffer_2[l_52];
const float l_54 = l_48 * l_53;
const uint l_55 = l_11 + l_mut_44;
const float l_56 = buffer_3[l_55];
const float l_57 = l_50 * l_56;
const float l_58 = l_54 - l_57;
buffer_4[l_51] = l_58;
} else {
const bool l_59 = l_mut_44 < l_35;
if (l_59) {
const uint l_60 = l_mut_44 - l_3;
const float l_61 = shared_memory_34[l_60];
const float l_62 = shared_memory_34[l_mut_44];
const uint l_63 = l_8 + l_mut_44;
const uint l_64 = l_11 + l_60;
const float l_65 = buffer_2[l_64];
const float l_66 = l_62 * l_65;
const uint l_67 = l_11 + l_60;
const float l_68 = buffer_3[l_67];
const float l_69 = l_61 * l_68;
const float l_70 = l_66 + l_69;
buffer_4[l_63] = l_70;
} else {
const uint l_71 = l_8 + l_mut_44;
const uint l_72 = l_8 + l_mut_44;
const float l_73 = buffer_0[l_72];
const float l_74 = l_73 * l_33;
const float l_75 = buffer_1[l_mut_44];
const float l_76 = l_74 * l_75;
buffer_4[l_71] = l_76;
}
}
l_mut_44 = l_mut_44 + total_thread_in_threadgroup;
}

}
