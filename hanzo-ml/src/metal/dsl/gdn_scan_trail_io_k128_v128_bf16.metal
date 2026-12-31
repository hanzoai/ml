#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[18];
};

[[kernel]]
void gdn_scan_trail_io_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device bfloat * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device float * buffer_4 [[buffer(4)]],
    device float * buffer_5 [[buffer(5)]],
    device bfloat * buffer_6 [[buffer(6)]],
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
float l_mut_45;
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
const bfloat l_28 = buffer_1[l_27];
const float l_29 = float(l_28);
shared_memory_13[l_mut_22] = l_29;
const uint l_30 = l_mut_21 * uint(128);
const uint l_31 = l_8 + l_30;
const uint l_32 = l_31 + l_mut_22;
const bfloat l_33 = buffer_0[l_32];
const float l_34 = float(l_33);
shared_memory_14[l_mut_22] = l_34;
l_mut_22 = l_mut_22 + uint(64);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_35 = l_11 + l_mut_21;
const float l_36 = buffer_3[l_35];
const float l_37 = exp(l_36);
const uint l_38 = l_11 + l_mut_21;
const float l_39 = buffer_4[l_38];
const uint l_40 = l_mut_21 * uint(128);
const uint l_41 = l_10 + l_40;
const uint l_42 = l_41 + l_3;
const bfloat l_43 = buffer_2[l_42];
const float l_44 = float(l_43);
l_mut_45 = float(0.0);

for (uint l_mut_46 = uint(0); l_mut_46 < uint(128); ++l_mut_46) {
const float l_47 = l_arr_15[l_mut_46];
const float l_48 = l_47 * l_37;
l_arr_15[l_mut_46] = l_48;
const float l_49 = shared_memory_13[l_mut_46];
const float l_50 = l_48 * l_49;
l_mut_45 = l_mut_45 + l_50;
}
const float l_51 = l_44 - l_mut_45;
const float l_52 = l_51 * l_39;
const uint l_53 = l_mut_21 * l_0;
const uint l_54 = l_53 + threadgroup_pos_in_grid.y;
const uint l_55 = l_54 * uint(16384);
l_mut_45 = float(0.0);

for (uint l_mut_56 = uint(0); l_mut_56 < uint(128); ++l_mut_56) {
const float l_57 = l_arr_15[l_mut_56];
const float l_58 = shared_memory_13[l_mut_56];
const float l_59 = l_58 * l_52;
const float l_60 = l_57 + l_59;
l_arr_15[l_mut_56] = l_60;
const float l_61 = shared_memory_14[l_mut_56];
const float l_62 = l_60 * l_61;
l_mut_45 = l_mut_45 + l_62;
const uint l_63 = l_mut_56 * uint(128);
const uint l_64 = l_55 + l_63;
const uint l_65 = l_64 + l_3;
buffer_7[l_65] = l_60;
}
const uint l_66 = l_mut_21 * uint(128);
const uint l_67 = l_10 + l_66;
const uint l_68 = l_67 + l_3;
const bfloat l_69 = bfloat(l_mut_45);
buffer_6[l_68] = l_69;
threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint l_mut_70 = uint(0); l_mut_70 < uint(128); ++l_mut_70) {
const uint l_71 = l_mut_70 * uint(128);
const uint l_72 = l_12 + l_71;
const uint l_73 = l_72 + l_3;
const float l_74 = l_arr_15[l_mut_70];
buffer_5[l_73] = l_74;
}

}
