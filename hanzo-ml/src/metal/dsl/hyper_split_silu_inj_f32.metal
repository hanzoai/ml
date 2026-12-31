#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void hyper_split_silu_inj_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    device float * buffer_1 [[buffer(1)]],
    device float * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    constant info_st& info [[buffer(4)]],
    uint3 thread_pos_in_grid [[thread_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
uint thread_index_in_grid = (
                thread_pos_in_grid.z * threadgroups_per_grid.x * threads_per_threadgroup.x * threadgroups_per_grid.y * threads_per_threadgroup.y)
                + (thread_pos_in_grid.y * threadgroups_per_grid.x * threads_per_threadgroup.x)
                + thread_pos_in_grid.x;
const uint l_0 = buffer_3[uint(0)];
const uint l_1 = buffer_3[uint(1)];
const uint l_2 = buffer_3[uint(2)];
const uint l_3 = l_1 + l_2;
const uint l_4 = l_0 * l_3;
const bool l_5 = thread_index_in_grid < l_4;
if (l_5) {
const uint l_6 = thread_index_in_grid / l_3;
const uint l_7 = thread_index_in_grid % l_3;
const float l_8 = float(l_2);
const float l_9 = float(1.0) / l_8;
const float l_10 = buffer_0[thread_index_in_grid];
const float l_11 = l_10 * l_9;
const float l_12 = -l_11;
const float l_13 = exp(l_12);
const float l_14 = float(1.0) + l_13;
const float l_15 = float(1.0) / l_14;
const bool l_16 = l_7 < l_1;
if (l_16) {
const uint l_17 = l_6 * l_1;
const uint l_18 = l_17 + l_7;
const float l_19 = l_11 * l_15;
buffer_1[l_18] = l_19;
} else {
const uint l_20 = l_7 - l_1;
const uint l_21 = l_6 * l_2;
const uint l_22 = l_21 + l_20;
const float l_23 = float(2.0) * l_15;
buffer_2[l_22] = l_23;
}
}

}
