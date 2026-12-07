#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void hyper_mean_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device bfloat * buffer_1 [[buffer(1)]],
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
float l_mut_10;
const uint l_0 = buffer_3[uint(0)];
const uint l_1 = buffer_3[uint(1)];
const uint l_2 = buffer_3[uint(2)];
const uint l_3 = l_0 * l_2;
const bool l_4 = thread_index_in_grid < l_3;
if (l_4) {
const uint l_5 = thread_index_in_grid / l_2;
const uint l_6 = thread_index_in_grid % l_2;
const uint l_7 = l_5 * l_1;
const uint l_8 = l_7 * l_2;
const uint l_9 = l_8 + l_6;
l_mut_10 = float(0.0);

for (uint l_mut_11 = uint(0); l_mut_11 < l_1; ++l_mut_11) {
const uint l_12 = l_mut_11 * l_2;
const uint l_13 = l_9 + l_12;
const bfloat l_14 = buffer_1[l_13];
const float l_15 = float(l_14);
const float l_16 = -l_15;
const float l_17 = exp(l_16);
const float l_18 = float(1.0) + l_17;
const float l_19 = float(1.0) / l_18;
const bfloat l_20 = buffer_0[l_13];
const float l_21 = float(l_20);
const float l_22 = l_19 * l_21;
l_mut_10 = l_mut_10 + l_22;
}
const float l_23 = float(l_1);
const float l_24 = l_mut_10 / l_23;
const bfloat l_25 = bfloat(l_24);
buffer_2[thread_index_in_grid] = l_25;
}

}
