#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[6];
};

[[kernel]]
void moe_swiglu_merged_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    device bfloat * buffer_1 [[buffer(1)]],
    const device uint * buffer_2 [[buffer(2)]],
    constant info_st& info [[buffer(3)]],
    uint3 thread_pos_in_grid [[thread_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
uint thread_index_in_grid = (
                thread_pos_in_grid.z * threadgroups_per_grid.x * threads_per_threadgroup.x * threadgroups_per_grid.y * threads_per_threadgroup.y)
                + (thread_pos_in_grid.y * threadgroups_per_grid.x * threads_per_threadgroup.x)
                + thread_pos_in_grid.x;
const uint l_0 = buffer_2[uint(0)];
const uint l_1 = buffer_2[uint(1)];
const uint l_2 = l_0 * l_1;
const bool l_3 = thread_index_in_grid < l_2;
if (l_3) {
const uint l_4 = thread_index_in_grid / l_1;
const uint l_5 = thread_index_in_grid % l_1;
const uint l_6 = uint(2) * l_1;
const uint l_7 = l_4 * l_6;
const uint l_8 = l_7 + l_5;
const bfloat l_9 = buffer_0[l_8];
const float l_10 = float(l_9);
const uint l_11 = l_7 + l_1;
const uint l_12 = l_11 + l_5;
const bfloat l_13 = buffer_0[l_12];
const float l_14 = float(l_13);
const float l_15 = -l_10;
const float l_16 = exp(l_15);
const float l_17 = float(1.0) + l_16;
const float l_18 = float(1.0) / l_17;
const float l_19 = l_10 * l_18;
const float l_20 = l_19 * l_14;
const bfloat l_21 = bfloat(l_20);
buffer_1[thread_index_in_grid] = l_21;
}

}
