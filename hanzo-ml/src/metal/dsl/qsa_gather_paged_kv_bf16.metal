#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[10];
};

[[kernel]]
void qsa_gather_paged_kv_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device uint * buffer_2 [[buffer(2)]],
    device bfloat * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    constant info_st& info [[buffer(5)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
uint l_mut_16;
uint l_mut_31;
uint l_mut_39;
const uint l_0 = buffer_4[uint(0)];
const uint l_1 = buffer_4[uint(1)];
const uint l_2 = buffer_4[uint(2)];
const uint l_3 = buffer_4[uint(3)];
const uint l_4 = buffer_4[uint(4)];
const uint l_5 = buffer_4[uint(5)];
const bool l_6 = threadgroup_pos_in_grid.x >= l_5;
const bool l_7 = threadgroup_pos_in_grid.y >= l_1;
const bool l_8 = l_6 || l_7;
if (l_8) {
return;}
const uint l_9 = buffer_2[threadgroup_pos_in_grid.x];
const uint l_10 = l_9 / l_3;
const uint l_11 = buffer_1[l_10];
const uint l_12 = l_9 % l_3;
const uint l_13 = threadgroup_pos_in_grid.y * l_5;
const uint l_14 = l_13 + threadgroup_pos_in_grid.x;
const uint l_15 = l_14 * l_2;
l_mut_16 = thread_index_in_threadgroup;
while (true) {
const bool l_17 = l_mut_16 < l_2;
const bool l_18 = !l_17;
if (l_18) {
break;}
const bool l_19 = l_0 == uint(0);
if (l_19) {
const uint l_20 = l_2 / l_4;
const uint l_21 = l_mut_16 / l_4;
const uint l_22 = l_mut_16 % l_4;
const uint l_23 = l_11 * l_1;
const uint l_24 = l_23 + threadgroup_pos_in_grid.y;
const uint l_25 = l_24 * l_20;
const uint l_26 = l_25 + l_21;
const uint l_27 = l_26 * l_3;
const uint l_28 = l_27 + l_12;
const uint l_29 = l_28 * l_4;
const uint l_30 = l_29 + l_22;
l_mut_31 = l_30;
} else {
const bool l_32 = l_0 == uint(1);
if (l_32) {
const uint l_33 = l_11 * l_1;
const uint l_34 = l_33 + threadgroup_pos_in_grid.y;
const uint l_35 = l_34 * l_2;
const uint l_36 = l_35 + l_mut_16;
const uint l_37 = l_36 * l_3;
const uint l_38 = l_37 + l_12;
l_mut_39 = l_38;
} else {
const uint l_40 = l_11 * l_1;
const uint l_41 = l_40 + threadgroup_pos_in_grid.y;
const uint l_42 = l_41 * l_3;
const uint l_43 = l_42 + l_12;
const uint l_44 = l_43 * l_2;
const uint l_45 = l_44 + l_mut_16;
l_mut_39 = l_45;
}
l_mut_31 = l_mut_39;
}
const uint l_46 = l_15 + l_mut_16;
const bfloat l_47 = buffer_0[l_mut_31];
buffer_3[l_46] = l_47;
l_mut_16 = l_mut_16 + total_thread_in_threadgroup;
}

}
