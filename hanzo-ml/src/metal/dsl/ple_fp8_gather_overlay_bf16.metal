#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[16];
};

[[kernel]]
void ple_fp8_gather_overlay_f_(
    const device uint * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device uint * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    const device bfloat * buffer_4 [[buffer(4)]],
    device bfloat * buffer_5 [[buffer(5)]],
    const device float * buffer_6 [[buffer(6)]],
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
bool l_mut_11;
uint l_mut_12;
uint l_mut_13;
uint l_mut_17;
bool l_mut_18;
float l_mut_48;
float l_mut_56;
const uint l_0 = buffer_7[uint(0)];
const uint l_1 = buffer_7[uint(1)];
const uint l_2 = buffer_7[uint(2)];
const uint l_3 = buffer_7[uint(3)];
const uint l_4 = buffer_7[uint(4)];
const float l_5 = buffer_6[uint(0)];
const uint l_6 = l_0 * l_1;
const bool l_7 = thread_index_in_grid >= l_6;
if (l_7) {
return;}
const uint l_8 = thread_index_in_grid / l_1;
const uint l_9 = thread_index_in_grid % l_1;
const uint l_10 = buffer_0[l_8];
l_mut_11 = bool(false);
l_mut_12 = uint(0);
l_mut_13 = uint(0);
const bool l_14 = l_4 != uint(0);
if (l_14) {
const uint l_15 = l_10 * uint(2654435761);
const uint l_16 = l_15 & l_2;
l_mut_17 = l_16;
l_mut_18 = bool(false);

for (uint l_mut_19 = uint(0); l_mut_19 < uint(16); ++l_mut_19) {
const bool l_20 = !l_mut_18;
if (l_20) {
const uint l_21 = buffer_2[l_mut_17];
const bool l_22 = l_21 == uint(4294967295);
if (l_22) {
l_mut_18 = bool(true);
} else {
const bool l_23 = l_21 == l_10;
if (l_23) {
const uint l_24 = buffer_3[l_mut_17];
const bool l_25 = l_24 <= l_3;
const bool l_26 = !l_mut_11;
const bool l_27 = l_24 >= l_mut_13;
const bool l_28 = l_26 || l_27;
const bool l_29 = l_25 && l_28;
if (l_29) {
l_mut_11 = bool(true);
l_mut_12 = l_mut_17;
l_mut_13 = l_24;
}
}
const uint l_30 = l_mut_17 + uint(1);
const uint l_31 = l_30 & l_2;
l_mut_17 = l_31;
}
}
}
}
if (l_mut_11) {
const uint l_32 = l_mut_12 * l_1;
const uint l_33 = l_32 + l_9;
const bfloat l_34 = buffer_4[l_33];
buffer_5[thread_index_in_grid] = l_34;
} else {
const uint l_35 = l_10 * l_1;
const uint l_36 = l_35 + l_9;
const uint l_37 = l_36 >> uint(2);
const uint l_38 = buffer_1[l_37];
const uint l_39 = l_36 & uint(3);
const uint l_40 = l_39 * uint(8);
const uint l_41 = l_38 >> l_40;
const uint l_42 = l_41 & uint(255);
const uint l_43 = l_42 >> uint(7);
const uint l_44 = l_43 & uint(1);
const uint l_45 = l_42 >> uint(3);
const uint l_46 = l_45 & uint(15);
const uint l_47 = l_42 & uint(7);
l_mut_48 = float(0.0);
const bool l_49 = l_46 == uint(0);
if (l_49) {
const float l_50 = float(l_47);
const float l_51 = l_50 * float(0.001953125);
l_mut_48 = l_51;
} else {
const bool l_52 = l_46 != uint(15);
const bool l_53 = l_47 != uint(7);
const bool l_54 = l_52 || l_53;
if (l_54) {
const uint l_55 = l_46 - uint(1);
l_mut_56 = float(0.015625);
const uint l_57 = l_55 & uint(1);
const bool l_58 = l_57 != uint(0);
if (l_58) {
l_mut_56 = l_mut_56 * float(2.0);
}
const uint l_59 = l_55 & uint(2);
const bool l_60 = l_59 != uint(0);
if (l_60) {
l_mut_56 = l_mut_56 * float(4.0);
}
const uint l_61 = l_55 & uint(4);
const bool l_62 = l_61 != uint(0);
if (l_62) {
l_mut_56 = l_mut_56 * float(16.0);
}
const uint l_63 = l_55 & uint(8);
const bool l_64 = l_63 != uint(0);
if (l_64) {
l_mut_56 = l_mut_56 * float(256.0);
}
const float l_65 = float(l_47);
const float l_66 = l_65 * float(0.125);
const float l_67 = float(1.0) + l_66;
const float l_68 = l_mut_56 * l_67;
l_mut_48 = l_68;
}
}
l_mut_56 = l_mut_48;
const bool l_69 = l_44 != uint(0);
if (l_69) {
const float l_70 = -l_mut_48;
l_mut_56 = l_70;
}
const float l_71 = l_mut_56 * l_5;
const bfloat l_72 = bfloat(l_71);
buffer_5[thread_index_in_grid] = l_72;
}

}
