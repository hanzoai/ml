#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void qsa_index_score_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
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
float l_mut_17;
float l_mut_22;
uint l_mut_23;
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
const float l_16 = buffer_1[l_15];
shared_memory_8[l_mut_11] = l_16;
l_mut_11 = l_mut_11 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_17 = float(0.0);

for (uint l_mut_18 = uint(0); l_mut_18 < l_1; ++l_mut_18) {
const uint l_19 = threadgroup_pos_in_grid.y * l_1;
const uint l_20 = l_19 + l_mut_18;
const uint l_21 = l_20 * l_3;
l_mut_22 = float(0.0);
l_mut_23 = thread_index_in_threadgroup;
while (true) {
const bool l_24 = l_mut_23 < l_3;
const bool l_25 = !l_24;
if (l_25) {
break;}
const uint l_26 = l_21 + l_mut_23;
const float l_27 = buffer_0[l_26];
const float l_28 = shared_memory_8[l_mut_23];
const float l_29 = l_27 * l_28;
l_mut_22 = l_mut_22 + l_29;
l_mut_23 = l_mut_23 + total_thread_in_threadgroup;
}
const float l_30 = float {simd_sum(l_mut_22)
};
const uint l_31 = thread_index_in_threadgroup % simd_size;
const bool l_32 = l_31 == uint(0);
if (l_32) {
const uint l_33 = thread_index_in_threadgroup / simd_size;
shared_memory_9[l_33] = l_30;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_34 = thread_index_in_threadgroup == uint(0);
if (l_34) {
l_mut_22 = float(0.0);

for (uint l_mut_35 = uint(0); l_mut_35 < l_7; ++l_mut_35) {
const float l_36 = shared_memory_9[l_mut_35];
l_mut_22 = l_mut_22 + l_36;
}
const bool l_37 = l_mut_22 > float(0.0);
if (l_37) {
l_mut_17 = l_mut_17 + l_mut_22;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
const bool l_38 = thread_index_in_threadgroup == uint(0);
if (l_38) {
const float l_39 = float(l_3);
const float l_40 = sqrt(l_39);
const float l_41 = float(1.0) / l_40;
const uint l_42 = threadgroup_pos_in_grid.y * l_2;
const uint l_43 = l_42 + threadgroup_pos_in_grid.x;
const float l_44 = l_mut_17 * l_41;
buffer_2[l_43] = l_44;
}

}
