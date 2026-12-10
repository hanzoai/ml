#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void hyper_split_silu_inj_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    device bfloat * buffer_1 [[buffer(1)]],
    device bfloat * buffer_2 [[buffer(2)]],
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
const bfloat l_10 = buffer_0[thread_index_in_grid];
const float l_11 = float(l_10);
const float l_12 = l_11 * l_9;
const float l_13 = -l_12;
const float l_14 = exp(l_13);
const float l_15 = float(1.0) + l_14;
const float l_16 = float(1.0) / l_15;
const bool l_17 = l_7 < l_1;
if (l_17) {
const uint l_18 = l_6 * l_1;
const uint l_19 = l_18 + l_7;
const float l_20 = l_12 * l_16;
const bfloat l_21 = bfloat(l_20);
buffer_1[l_19] = l_21;
} else {
const uint l_22 = l_7 - l_1;
const uint l_23 = l_6 * l_2;
const uint l_24 = l_23 + l_22;
const float l_25 = float(2.0) * l_16;
const bfloat l_26 = bfloat(l_25);
buffer_2[l_24] = l_26;
}
}

}
