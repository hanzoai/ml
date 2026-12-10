#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[10];
};

[[kernel]]
void moe_weighted_combine_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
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
float l_mut_8;
const uint l_0 = buffer_4[uint(0)];
const uint l_1 = buffer_4[uint(1)];
const uint l_2 = buffer_4[uint(2)];
const uint l_3 = buffer_4[uint(3)];
const uint l_4 = l_0 * l_2;
const bool l_5 = thread_index_in_grid < l_4;
if (l_5) {
const uint l_6 = thread_index_in_grid / l_2;
const uint l_7 = thread_index_in_grid % l_2;
l_mut_8 = float(0.0);
const bool l_9 = l_3 != uint(0);
if (l_9) {
const bfloat l_10 = buffer_2[thread_index_in_grid];
const float l_11 = float(l_10);
l_mut_8 = l_11;
}
const uint l_12 = l_6 * l_1;
const uint l_13 = l_6 * l_1;
const uint l_14 = l_13 * l_2;
const uint l_15 = l_14 + l_7;

for (uint l_mut_16 = uint(0); l_mut_16 < l_1; ++l_mut_16) {
const uint l_17 = l_12 + l_mut_16;
const float l_18 = buffer_1[l_17];
const uint l_19 = l_mut_16 * l_2;
const uint l_20 = l_15 + l_19;
const bfloat l_21 = buffer_0[l_20];
const float l_22 = float(l_21);
const float l_23 = l_18 * l_22;
l_mut_8 = l_mut_8 + l_23;
}
const bfloat l_24 = bfloat(l_mut_8);
buffer_3[thread_index_in_grid] = l_24;
}

}
