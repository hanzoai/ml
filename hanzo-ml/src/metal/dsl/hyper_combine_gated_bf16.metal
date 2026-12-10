#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[10];
};

[[kernel]]
void hyper_combine_gated_f_(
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
const bfloat l_9 = buffer_2[l_7];
const float l_10 = float(l_9);
const uint l_11 = l_8 * l_2;
const uint l_12 = l_11 + l_6;
const bfloat l_13 = buffer_1[l_12];
const float l_14 = float(l_13);
const float l_15 = l_10 * l_14;
const bfloat l_16 = buffer_0[thread_index_in_grid];
const float l_17 = float(l_16);
const float l_18 = l_15 + l_17;
const bfloat l_19 = bfloat(l_18);
buffer_3[thread_index_in_grid] = l_19;
}

}
