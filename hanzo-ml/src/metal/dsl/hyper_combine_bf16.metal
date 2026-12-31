#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[10];
};

[[kernel]]
void hyper_combine_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device bfloat * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    device bfloat * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    constant info_st& info [[buffer(5)]],
    uint3 thread_pos_in_grid [[thread_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
uint thread_index_in_grid = (
                thread_pos_in_grid.z * threadgroups_per_grid.x * threads_per_threadgroup.x * threadgroups_per_grid.y * threads_per_threadgroup.y)
                + (thread_pos_in_grid.y * threadgroups_per_grid.x * threads_per_threadgroup.x)
                + thread_pos_in_grid.x;
const uint l_0 = buffer_4[uint(0)];
const uint l_1 = buffer_4[uint(1)];
const uint l_2 = buffer_4[uint(2)];
const uint l_3 = l_0 * l_1;
const uint l_4 = l_3 * l_2;
const bool l_5 = thread_index_in_grid < l_4;
if (l_5) {
const uint l_6 = thread_index_in_grid % l_2;
const uint l_7 = thread_index_in_grid / l_2;
const uint l_8 = l_7 / l_1;
const float l_9 = float(l_1);
const float l_10 = float(1.0) / l_9;
const bfloat l_11 = buffer_2[l_7];
const float l_12 = float(l_11);
const float l_13 = l_12 * l_10;
const float l_14 = -l_13;
const float l_15 = exp(l_14);
const float l_16 = float(1.0) + l_15;
const float l_17 = float(2.0) / l_16;
const uint l_18 = l_8 * l_2;
const uint l_19 = l_18 + l_6;
const bfloat l_20 = buffer_1[l_19];
const float l_21 = float(l_20);
const float l_22 = l_17 * l_21;
const bfloat l_23 = buffer_0[thread_index_in_grid];
const float l_24 = float(l_23);
const float l_25 = l_22 + l_24;
const bfloat l_26 = bfloat(l_25);
buffer_3[thread_index_in_grid] = l_26;
}

}
