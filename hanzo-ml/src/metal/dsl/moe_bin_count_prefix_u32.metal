#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[10];
};

[[kernel]]
void moe_bin_count_prefix(
    const device uint * buffer_0 [[buffer(0)]],
    device uint * buffer_1 [[buffer(1)]],
    device uint * buffer_2 [[buffer(2)]],
    device uint * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    constant info_st& info [[buffer(5)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
threadgroup uchar dynamic_shared_mem[2048];
// Shared array size: 512, 2048 bytes
threadgroup atomic_uint* shared_memory_2 = reinterpret_cast<threadgroup atomic_uint*>(&dynamic_shared_mem[0]);
uint l_mut_3;
uint l_mut_7;
uint l_mut_15;
const uint l_0 = buffer_4[uint(0)];
const uint l_1 = buffer_4[uint(1)];
l_mut_3 = thread_index_in_threadgroup;
while (true) {
const bool l_4 = l_mut_3 < l_1;
const bool l_5 = !l_4;
if (l_5) {
break;}
threadgroup atomic_uint* l_6 = &shared_memory_2[l_mut_3];
atomic_store_explicit(l_6, uint(0), memory_order_relaxed);
l_mut_3 = l_mut_3 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_7 = thread_index_in_threadgroup;
while (true) {
const bool l_8 = l_mut_7 < l_0;
const bool l_9 = !l_8;
if (l_9) {
break;}
const uint l_10 = buffer_0[l_mut_7];
const bool l_11 = l_10 < l_1;
if (l_11) {
threadgroup atomic_uint* l_12 = &shared_memory_2[l_10];
const uint l_13 = atomic_fetch_add_explicit(l_12, uint(1), memory_order_relaxed);
}
l_mut_7 = l_mut_7 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_14 = thread_index_in_threadgroup == uint(0);
if (l_14) {
l_mut_15 = uint(0);

for (uint l_mut_16 = uint(0); l_mut_16 < l_1; ++l_mut_16) {
threadgroup atomic_uint* l_17 = &shared_memory_2[l_mut_16];
const uint l_18 = atomic_load_explicit(l_17, memory_order_relaxed);
buffer_1[l_mut_16] = l_18;
buffer_2[l_mut_16] = l_mut_15;
buffer_3[l_mut_16] = l_mut_15;
l_mut_15 = l_mut_15 + l_18;
}
buffer_2[l_1] = l_mut_15;
}

}
