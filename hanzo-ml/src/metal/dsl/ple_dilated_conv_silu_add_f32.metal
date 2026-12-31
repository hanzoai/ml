#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[16];
};

[[kernel]]
void ple_dilated_conv_silu_add_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    device float * buffer_4 [[buffer(4)]],
    device float * buffer_5 [[buffer(5)]],
    device float * buffer_6 [[buffer(6)]],
    const device uint * buffer_7 [[buffer(7)]],
    constant info_st& info [[buffer(8)]],
    uint3 thread_pos_in_grid [[thread_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
uint thread_index_in_grid = (
                thread_pos_in_grid.z * threadgroups_per_grid.x * threads_per_threadgroup.x * threadgroups_per_grid.y * threads_per_threadgroup.y)
                + (thread_pos_in_grid.y * threadgroups_per_grid.x * threads_per_threadgroup.x)
                + thread_pos_in_grid.x;
float l_mut_19;
float l_mut_23;
const uint l_0 = buffer_7[uint(0)];
const uint l_1 = buffer_7[uint(1)];
const uint l_2 = buffer_7[uint(2)];
const uint l_3 = buffer_7[uint(3)];
const uint l_4 = buffer_7[uint(4)];
const uint l_5 = buffer_7[uint(5)];
const uint l_6 = buffer_7[uint(6)];
const uint l_7 = l_0 * l_1;
const uint l_8 = l_7 * l_2;
const bool l_9 = thread_index_in_grid >= l_8;
if (l_9) {
return;}
const uint l_10 = thread_index_in_grid % l_2;
const uint l_11 = thread_index_in_grid / l_2;
const uint l_12 = l_11 % l_1;
const uint l_13 = l_11 / l_1;
const uint l_14 = l_3 - uint(1);
const uint l_15 = l_14 * l_4;
const uint l_16 = l_13 * l_2;
const uint l_17 = l_16 + l_10;
const uint l_18 = l_17 * l_15;
l_mut_19 = float(0.0);

for (uint l_mut_20 = uint(0); l_mut_20 < l_3; ++l_mut_20) {
const uint l_21 = l_mut_20 * l_4;
const uint l_22 = l_12 + l_21;
l_mut_23 = float(0.0);
const bool l_24 = l_22 < l_15;
if (l_24) {
const bool l_25 = l_5 != uint(0);
if (l_25) {
const uint l_26 = l_18 + l_22;
const float l_27 = buffer_3[l_26];
l_mut_23 = l_27;
}
} else {
const uint l_28 = l_22 - l_15;
const uint l_29 = l_13 * l_1;
const uint l_30 = l_29 + l_28;
const uint l_31 = l_30 * l_2;
const uint l_32 = l_31 + l_10;
const float l_33 = buffer_0[l_32];
l_mut_23 = l_33;
}
const uint l_34 = l_10 * l_3;
const uint l_35 = l_34 + l_mut_20;
const float l_36 = buffer_2[l_35];
const float l_37 = l_mut_23 * l_36;
l_mut_19 = l_mut_19 + l_37;
}
const float l_38 = -l_mut_19;
const float l_39 = exp(l_38);
const float l_40 = float(1.0) + l_39;
const float l_41 = l_mut_19 / l_40;
const float l_42 = buffer_1[thread_index_in_grid];
const float l_43 = l_42 + l_41;
buffer_5[thread_index_in_grid] = l_43;
const uint l_44 = l_12 + uint(1);
const bool l_45 = l_44 == l_1;
if (l_45) {

for (uint l_mut_46 = uint(0); l_mut_46 < l_15; ++l_mut_46) {
const uint l_47 = l_1 + l_mut_46;
const bool l_48 = l_47 < l_15;
if (l_48) {
const bool l_49 = l_5 != uint(0);
if (l_49) {
const uint l_50 = l_18 + l_47;
const float l_51 = buffer_3[l_50];
l_mut_23 = l_51;
} else {
l_mut_23 = float(0.0);
}
l_mut_19 = l_mut_23;
} else {
const uint l_52 = l_47 - l_15;
const uint l_53 = l_13 * l_1;
const uint l_54 = l_53 + l_52;
const uint l_55 = l_54 * l_2;
const uint l_56 = l_55 + l_10;
const float l_57 = buffer_0[l_56];
l_mut_19 = l_57;
}
const uint l_58 = l_18 + l_mut_46;
buffer_4[l_58] = l_mut_19;
}
}
const bool l_59 = l_6 != uint(0);
if (l_59) {
const uint l_60 = l_12 * l_0;
const uint l_61 = l_60 + l_13;
const uint l_62 = l_61 * l_2;
const uint l_63 = l_62 + l_10;
const uint l_64 = l_63 * l_15;
const uint l_65 = l_12 + uint(1);

for (uint l_mut_66 = uint(0); l_mut_66 < l_15; ++l_mut_66) {
const uint l_67 = l_65 + l_mut_66;
const bool l_68 = l_67 < l_15;
if (l_68) {
const bool l_69 = l_5 != uint(0);
if (l_69) {
const uint l_70 = l_18 + l_67;
const float l_71 = buffer_3[l_70];
l_mut_23 = l_71;
} else {
l_mut_23 = float(0.0);
}
l_mut_19 = l_mut_23;
} else {
const uint l_72 = l_67 - l_15;
const uint l_73 = l_13 * l_1;
const uint l_74 = l_73 + l_72;
const uint l_75 = l_74 * l_2;
const uint l_76 = l_75 + l_10;
const float l_77 = buffer_0[l_76];
l_mut_19 = l_77;
}
const uint l_78 = l_64 + l_mut_66;
buffer_6[l_78] = l_mut_19;
}
}

}
