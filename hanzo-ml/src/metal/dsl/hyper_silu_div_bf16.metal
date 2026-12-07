#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void hyper_silu_div_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    device bfloat * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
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
const bool l_1 = thread_index_in_grid < l_0;
if (l_1) {
const bfloat l_2 = buffer_0[thread_index_in_grid];
const float l_3 = float(l_2);
const float l_4 = buffer_2[uint(0)];
const float l_5 = l_3 * l_4;
const float l_6 = -l_5;
const float l_7 = exp(l_6);
const float l_8 = float(1.0) + l_7;
const float l_9 = l_5 / l_8;
const bfloat l_10 = bfloat(l_9);
buffer_1[thread_index_in_grid] = l_10;
}

}
