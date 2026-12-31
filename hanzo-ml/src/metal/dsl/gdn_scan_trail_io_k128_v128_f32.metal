#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[18];
};

[[kernel]]
void gdn_scan_trail_io_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device float * buffer_4 [[buffer(4)]],
    device float * buffer_5 [[buffer(5)]],
    device float * buffer_6 [[buffer(6)]],
    device float * buffer_7 [[buffer(7)]],
    const device uint * buffer_8 [[buffer(8)]],
    constant info_st& info [[buffer(9)]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
threadgroup uchar dynamic_shared_mem[1024];
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_13 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_14 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[512]);
float l_arr_15[128];

uint l_mut_22;
float l_mut_42;
const uint l_0 = buffer_8[uint(0)];
const uint l_1 = buffer_8[uint(1)];
const uint l_2 = threadgroup_pos_in_grid.x * uint(64);
const uint l_3 = l_2 + thread_index_in_threadgroup;
const bool l_4 = threadgroup_pos_in_grid.y >= l_0;
const bool l_5 = l_3 >= uint(128);
const bool l_6 = l_4 || l_5;
if (l_6) {
return;}
const uint l_7 = threadgroup_pos_in_grid.y * l_1;
const uint l_8 = l_7 * uint(128);
const uint l_9 = threadgroup_pos_in_grid.y * l_1;
const uint l_10 = l_9 * uint(128);
const uint l_11 = threadgroup_pos_in_grid.y * l_1;
const uint l_12 = threadgroup_pos_in_grid.y * uint(16384);

for (uint l_mut_16 = uint(0); l_mut_16 < uint(128); ++l_mut_16) {
const uint l_17 = l_mut_16 * uint(128);
const uint l_18 = l_12 + l_17;
const uint l_19 = l_18 + l_3;
const float l_20 = buffer_5[l_19];
l_arr_15[l_mut_16] = l_20;
}

for (uint l_mut_21 = uint(0); l_mut_21 < l_1; ++l_mut_21) {
l_mut_22 = thread_index_in_threadgroup;
while (true) {
const bool l_23 = l_mut_22 < uint(128);
const bool l_24 = !l_23;
if (l_24) {
break;}
const uint l_25 = l_mut_21 * uint(128);
const uint l_26 = l_8 + l_25;
const uint l_27 = l_26 + l_mut_22;
const float l_28 = buffer_1[l_27];
shared_memory_13[l_mut_22] = l_28;
const uint l_29 = l_mut_21 * uint(128);
const uint l_30 = l_8 + l_29;
const uint l_31 = l_30 + l_mut_22;
const float l_32 = buffer_0[l_31];
shared_memory_14[l_mut_22] = l_32;
l_mut_22 = l_mut_22 + uint(64);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_33 = l_11 + l_mut_21;
const float l_34 = buffer_3[l_33];
const float l_35 = exp(l_34);
const uint l_36 = l_11 + l_mut_21;
const float l_37 = buffer_4[l_36];
const uint l_38 = l_mut_21 * uint(128);
const uint l_39 = l_10 + l_38;
const uint l_40 = l_39 + l_3;
const float l_41 = buffer_2[l_40];
l_mut_42 = float(0.0);

for (uint l_mut_43 = uint(0); l_mut_43 < uint(128); ++l_mut_43) {
const float l_44 = l_arr_15[l_mut_43];
const float l_45 = l_44 * l_35;
l_arr_15[l_mut_43] = l_45;
const float l_46 = shared_memory_13[l_mut_43];
const float l_47 = l_45 * l_46;
l_mut_42 = l_mut_42 + l_47;
}
const float l_48 = l_41 - l_mut_42;
const float l_49 = l_48 * l_37;
const uint l_50 = l_mut_21 * l_0;
const uint l_51 = l_50 + threadgroup_pos_in_grid.y;
const uint l_52 = l_51 * uint(16384);
l_mut_42 = float(0.0);

for (uint l_mut_53 = uint(0); l_mut_53 < uint(128); ++l_mut_53) {
const float l_54 = l_arr_15[l_mut_53];
const float l_55 = shared_memory_13[l_mut_53];
const float l_56 = l_55 * l_49;
const float l_57 = l_54 + l_56;
l_arr_15[l_mut_53] = l_57;
const float l_58 = shared_memory_14[l_mut_53];
const float l_59 = l_57 * l_58;
l_mut_42 = l_mut_42 + l_59;
const uint l_60 = l_mut_53 * uint(128);
const uint l_61 = l_52 + l_60;
const uint l_62 = l_61 + l_3;
buffer_7[l_62] = l_57;
}
const uint l_63 = l_mut_21 * uint(128);
const uint l_64 = l_10 + l_63;
const uint l_65 = l_64 + l_3;
buffer_6[l_65] = l_mut_42;
threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint l_mut_66 = uint(0); l_mut_66 < uint(128); ++l_mut_66) {
const uint l_67 = l_mut_66 * uint(128);
const uint l_68 = l_12 + l_67;
const uint l_69 = l_68 + l_3;
const float l_70 = l_arr_15[l_mut_66];
buffer_5[l_69] = l_70;
}

}
