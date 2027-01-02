#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void qsa_index_score_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device bfloat * buffer_1 [[buffer(1)]],
    device float * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    constant info_st& info [[buffer(4)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]],
    uint simd_size [[threads_per_simdgroup]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
uint threads_per_simdgroup_checked = min(simd_size, threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z);
threadgroup uchar dynamic_shared_mem[1152];
// Shared array size: 256, 1024 bytes
threadgroup float* shared_memory_8 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 32, 128 bytes
threadgroup float* shared_memory_9 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[1024]);
uint l_mut_11;
float l_mut_18;
float l_mut_23;
uint l_mut_24;
const uint l_0 = buffer_3[uint(0)];
const uint l_1 = buffer_3[uint(1)];
const uint l_2 = buffer_3[uint(2)];
const uint l_3 = buffer_3[uint(3)];
const bool l_4 = threadgroup_pos_in_grid.x >= l_2;
const bool l_5 = threadgroup_pos_in_grid.y >= l_0;
const bool l_6 = l_4 || l_5;
if (l_6) {
return;}
const uint l_7 = total_thread_in_threadgroup / simd_size;
const bool l_10 = thread_index_in_threadgroup < uint(32);
if (l_10) {
shared_memory_9[thread_index_in_threadgroup] = float(0.0);
}
l_mut_11 = thread_index_in_threadgroup;
while (true) {
const bool l_12 = l_mut_11 < l_3;
const bool l_13 = !l_12;
if (l_13) {
break;}
const uint l_14 = threadgroup_pos_in_grid.x * l_3;
const uint l_15 = l_14 + l_mut_11;
const bfloat l_16 = buffer_1[l_15];
const float l_17 = float(l_16);
shared_memory_8[l_mut_11] = l_17;
l_mut_11 = l_mut_11 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_18 = float(0.0);

for (uint l_mut_19 = uint(0); l_mut_19 < l_1; ++l_mut_19) {
const uint l_20 = threadgroup_pos_in_grid.y * l_1;
const uint l_21 = l_20 + l_mut_19;
const uint l_22 = l_21 * l_3;
l_mut_23 = float(0.0);
l_mut_24 = thread_index_in_threadgroup;
while (true) {
const bool l_25 = l_mut_24 < l_3;
const bool l_26 = !l_25;
if (l_26) {
break;}
const uint l_27 = l_22 + l_mut_24;
const bfloat l_28 = buffer_0[l_27];
const float l_29 = float(l_28);
const float l_30 = shared_memory_8[l_mut_24];
const float l_31 = l_29 * l_30;
l_mut_23 = l_mut_23 + l_31;
l_mut_24 = l_mut_24 + total_thread_in_threadgroup;
}
const float l_32 = float {simd_sum(l_mut_23)
};
const uint l_33 = thread_index_in_threadgroup % simd_size;
const bool l_34 = l_33 == uint(0);
if (l_34) {
const uint l_35 = thread_index_in_threadgroup / simd_size;
shared_memory_9[l_35] = l_32;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_36 = thread_index_in_threadgroup == uint(0);
if (l_36) {
l_mut_23 = float(0.0);

for (uint l_mut_37 = uint(0); l_mut_37 < l_7; ++l_mut_37) {
const float l_38 = shared_memory_9[l_mut_37];
l_mut_23 = l_mut_23 + l_38;
}
const bool l_39 = l_mut_23 > float(0.0);
if (l_39) {
l_mut_18 = l_mut_18 + l_mut_23;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
const bool l_40 = thread_index_in_threadgroup == uint(0);
if (l_40) {
const float l_41 = float(l_3);
const float l_42 = sqrt(l_41);
const float l_43 = float(1.0) / l_42;
const uint l_44 = threadgroup_pos_in_grid.y * l_2;
const uint l_45 = l_44 + threadgroup_pos_in_grid.x;
const float l_46 = l_mut_18 * l_43;
buffer_2[l_45] = l_46;
}

}
