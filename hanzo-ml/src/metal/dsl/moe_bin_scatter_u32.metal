#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void moe_bin_scatter(
    const device uint * buffer_0 [[buffer(0)]],
    device atomic_uint * buffer_1 [[buffer(1)]],
    device uint * buffer_2 [[buffer(2)]],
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
const bool l_3 = thread_index_in_grid < l_0;
if (l_3) {
const uint l_4 = buffer_0[thread_index_in_grid];
const bool l_5 = l_4 < l_2;
if (l_5) {
device atomic_uint* l_6 = &buffer_1[l_4];
const uint l_7 = atomic_fetch_add_explicit(l_6, uint(1), memory_order_relaxed);
const uint l_8 = thread_index_in_grid / l_1;
const uint l_9 = thread_index_in_grid % l_1;
const uint l_10 = uint(2) * l_7;
buffer_2[l_10] = l_9;
const uint l_11 = uint(2) * l_7;
const uint l_12 = l_11 + uint(1);
buffer_2[l_12] = l_8;
}
}

}
