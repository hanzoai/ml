#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[12];
};

[[kernel]]
void dflash2_block_conv_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    device float * buffer_4 [[buffer(4)]],
    const device uint * buffer_5 [[buffer(5)]],
    constant info_st& info [[buffer(6)]],
    uint3 thread_pos_in_grid [[thread_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
uint thread_index_in_grid = (
                thread_pos_in_grid.z * threadgroups_per_grid.x * threads_per_threadgroup.x * threadgroups_per_grid.y * threads_per_threadgroup.y)
                + (thread_pos_in_grid.y * threadgroups_per_grid.x * threads_per_threadgroup.x)
                + thread_pos_in_grid.x;
float l_mut_12;
const uint l_0 = buffer_5[uint(0)];
const uint l_1 = buffer_5[uint(1)];
const uint l_2 = buffer_5[uint(2)];
const uint l_3 = buffer_5[uint(3)];
const uint l_4 = buffer_5[uint(4)];
const uint l_5 = buffer_5[uint(5)];
const uint l_6 = l_0 * l_1;
const bool l_7 = thread_index_in_grid < l_6;
if (l_7) {
const uint l_8 = thread_index_in_grid / l_1;
const uint l_9 = thread_index_in_grid % l_1;
const uint l_10 = l_1 / l_3;
const uint l_11 = l_9 / l_3;
l_mut_12 = float(0.0);

for (uint l_mut_13 = uint(0); l_mut_13 < l_2; ++l_mut_13) {
const bool l_14 = l_mut_13 <= l_8;
if (l_14) {
const uint l_15 = l_4 * l_2;
const uint l_16 = l_15 + l_mut_13;
const uint l_17 = l_16 * l_1;
const uint l_18 = l_17 + l_9;
const float l_19 = buffer_2[l_18];
const uint l_20 = l_8 * uint(2);
const uint l_21 = l_20 + l_4;
const uint l_22 = l_21 * l_2;
const uint l_23 = l_22 + l_mut_13;
const uint l_24 = l_23 * l_10;
const uint l_25 = l_24 + l_11;
const float l_26 = buffer_1[l_25];
const float l_27 = l_19 + l_26;
const uint l_28 = l_8 - l_mut_13;
const uint l_29 = l_28 * l_1;
const uint l_30 = l_29 + l_9;
const float l_31 = buffer_0[l_30];
const float l_32 = l_27 * l_31;
const bool l_33 = l_mut_13 == uint(0);
if (l_33) {
l_mut_12 = l_32;
} else {
l_mut_12 = l_mut_12 + l_32;
}
}
}
const bool l_34 = l_5 != uint(0);
if (l_34) {
const uint l_35 = l_8 * l_1;
const uint l_36 = l_35 + l_9;
const float l_37 = buffer_3[l_36];
l_mut_12 = l_mut_12 + l_37;
}
const uint l_38 = l_8 * l_1;
const uint l_39 = l_38 + l_9;
buffer_4[l_39] = l_mut_12;
}

}
