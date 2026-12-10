#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void moe_route_f32_dsl(
    const device float * buffer_0 [[buffer(0)]],
    device uint * buffer_1 [[buffer(1)]],
    device float * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    constant info_st& info [[buffer(4)]],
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
threadgroup uchar dynamic_shared_mem[2048];
// Shared array size: 512, 2048 bytes
threadgroup float* shared_memory_5 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
float l_mut_6;
uint l_mut_7;
float l_mut_27;
uint l_mut_28;
uint l_mut_38;
const uint l_0 = buffer_3[uint(0)];
const uint l_1 = buffer_3[uint(1)];
const uint l_2 = buffer_3[uint(2)];
const uint l_3 = threadgroup_index_in_grid * l_0;
const uint l_4 = threadgroup_index_in_grid * l_1;
l_mut_6 = float(-3.3999999521443642e38);
l_mut_7 = thread_index_in_threadgroup;
while (true) {
const bool l_8 = l_mut_7 < l_0;
const bool l_9 = !l_8;
if (l_9) {
break;}
const uint l_10 = l_3 + l_mut_7;
const float l_11 = buffer_0[l_10];
const bool l_12 = l_11 > l_mut_6;
if (l_12) {
l_mut_6 = l_11;
}
l_mut_7 = l_mut_7 + total_thread_in_threadgroup;
}
const float l_13 = float {simd_max(l_mut_6)
};
l_mut_6 = float(0.0);
l_mut_7 = thread_index_in_threadgroup;
while (true) {
const bool l_14 = l_mut_7 < l_0;
const bool l_15 = !l_14;
if (l_15) {
break;}
const uint l_16 = l_3 + l_mut_7;
const float l_17 = buffer_0[l_16];
const float l_18 = l_17 - l_13;
const float l_19 = exp(l_18);
shared_memory_5[l_mut_7] = l_19;
l_mut_6 = l_mut_6 + l_19;
l_mut_7 = l_mut_7 + total_thread_in_threadgroup;
}
const float l_20 = float {simd_sum(l_mut_6)
};
const float l_21 = float(1.0) / l_20;
l_mut_7 = thread_index_in_threadgroup;
while (true) {
const bool l_22 = l_mut_7 < l_0;
const bool l_23 = !l_22;
if (l_23) {
break;}
const float l_24 = shared_memory_5[l_mut_7];
const float l_25 = l_24 * l_21;
shared_memory_5[l_mut_7] = l_25;
l_mut_7 = l_mut_7 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_6 = float(0.0);

for (uint l_mut_26 = uint(0); l_mut_26 < l_1; ++l_mut_26) {
l_mut_27 = float(-1.0);
l_mut_28 = uint(2147483647);
l_mut_7 = thread_index_in_threadgroup;
while (true) {
const bool l_29 = l_mut_7 < l_0;
const bool l_30 = !l_29;
if (l_30) {
break;}
const float l_31 = shared_memory_5[l_mut_7];
const bool l_32 = l_31 > l_mut_27;
const bool l_33 = l_31 == l_mut_27;
const bool l_34 = l_mut_7 < l_mut_28;
const bool l_35 = l_33 && l_34;
const bool l_36 = l_32 || l_35;
if (l_36) {
l_mut_27 = l_31;
l_mut_28 = l_mut_7;
}
l_mut_7 = l_mut_7 + total_thread_in_threadgroup;
}
const float l_37 = float {simd_max(l_mut_27)
};
l_mut_38 = uint(2147483647);
const bool l_39 = l_mut_27 == l_37;
if (l_39) {
l_mut_38 = l_mut_28;
}
const uint l_40 = uint {simd_min(l_mut_38)
};
const bool l_41 = thread_index_in_threadgroup == uint(0);
if (l_41) {
const uint l_42 = l_4 + l_mut_26;
buffer_1[l_42] = l_40;
const uint l_43 = l_4 + l_mut_26;
buffer_2[l_43] = l_37;
shared_memory_5[l_40] = float(-2.0);
l_mut_6 = l_mut_6 + l_37;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
const bool l_44 = l_2 != uint(0);
const bool l_45 = thread_index_in_threadgroup == uint(0);
const bool l_46 = l_44 && l_45;
const bool l_47 = l_mut_6 > float(0.0);
const bool l_48 = l_46 && l_47;
if (l_48) {
const float l_49 = float(1.0) / l_mut_6;

for (uint l_mut_50 = uint(0); l_mut_50 < l_1; ++l_mut_50) {
const uint l_51 = l_4 + l_mut_50;
const uint l_52 = l_4 + l_mut_50;
const float l_53 = buffer_2[l_52];
const float l_54 = l_53 * l_49;
buffer_2[l_51] = l_54;
}
}

}
