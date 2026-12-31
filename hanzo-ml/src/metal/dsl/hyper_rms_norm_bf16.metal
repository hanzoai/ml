#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[10];
};

[[kernel]]
void hyper_rms_norm_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    device bfloat * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    constant info_st& info [[buffer(5)]],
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
threadgroup uchar dynamic_shared_mem[32];
// Shared array size: 8, 32 bytes
threadgroup float* shared_memory_15 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
float l_mut_6;
uint l_mut_7;
uint l_mut_29;
const uint l_0 = buffer_4[uint(0)];
const uint l_1 = buffer_4[uint(1)];
const float l_2 = buffer_3[uint(0)];
const uint l_3 = threadgroup_index_in_grid % l_0;
const uint l_4 = threadgroup_index_in_grid * l_1;
const uint l_5 = l_3 * l_1;
l_mut_6 = float(0.0);
l_mut_7 = thread_index_in_threadgroup;
while (true) {
const bool l_8 = l_mut_7 < l_1;
const bool l_9 = !l_8;
if (l_9) {
break;}
const uint l_10 = l_4 + l_mut_7;
const bfloat l_11 = buffer_0[l_10];
const float l_12 = float(l_11);
const float l_13 = l_12 * l_12;
l_mut_6 = l_mut_6 + l_13;
l_mut_7 = l_mut_7 + total_thread_in_threadgroup;
}
const float l_14 = float {simd_sum(l_mut_6)
};
const uint l_16 = total_thread_in_threadgroup / simd_size;
const uint l_17 = thread_index_in_threadgroup % simd_size;
const bool l_18 = l_17 == uint(0);
if (l_18) {
const uint l_19 = thread_index_in_threadgroup / simd_size;
shared_memory_15[l_19] = l_14;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_20 = thread_index_in_threadgroup % simd_size;
l_mut_6 = float(0.0);
const bool l_21 = l_20 < l_16;
if (l_21) {
const float l_22 = shared_memory_15[l_20];
l_mut_6 = l_22;
}
const float l_23 = float {simd_sum(l_mut_6)
};
const float l_24 = float(l_1);
const float l_25 = l_23 / l_24;
const float l_26 = l_25 + l_2;
const float l_27 = sqrt(l_26);
const float l_28 = float(1.0) / l_27;
l_mut_29 = thread_index_in_threadgroup;
while (true) {
const bool l_30 = l_mut_29 < l_1;
const bool l_31 = !l_30;
if (l_31) {
break;}
const uint l_32 = l_4 + l_mut_29;
const bfloat l_33 = buffer_0[l_32];
const float l_34 = float(l_33);
const uint l_35 = l_4 + l_mut_29;
const float l_36 = l_34 * l_28;
const uint l_37 = l_5 + l_mut_29;
const float l_38 = buffer_1[l_37];
const float l_39 = l_36 * l_38;
const bfloat l_40 = bfloat(l_39);
buffer_2[l_35] = l_40;
l_mut_29 = l_mut_29 + total_thread_in_threadgroup;
}

}
