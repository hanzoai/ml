#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[16];
};

[[kernel]]
void ple_dilated_conv_silu_add_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device bfloat * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device bfloat * buffer_3 [[buffer(3)]],
    device bfloat * buffer_4 [[buffer(4)]],
    device float * buffer_5 [[buffer(5)]],
    device bfloat * buffer_6 [[buffer(6)]],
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
bfloat l_mut_60;
bfloat l_mut_62;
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
const bfloat l_27 = buffer_3[l_26];
const float l_28 = float(l_27);
l_mut_23 = l_28;
}
} else {
const uint l_29 = l_22 - l_15;
const uint l_30 = l_13 * l_1;
const uint l_31 = l_30 + l_29;
const uint l_32 = l_31 * l_2;
const uint l_33 = l_32 + l_10;
const bfloat l_34 = buffer_0[l_33];
const float l_35 = float(l_34);
l_mut_23 = l_35;
}
const uint l_36 = l_10 * l_3;
const uint l_37 = l_36 + l_mut_20;
const bfloat l_38 = buffer_2[l_37];
const float l_39 = float(l_38);
const float l_40 = l_mut_23 * l_39;
l_mut_19 = l_mut_19 + l_40;
}
const bfloat l_41 = bfloat(l_mut_19);
const float l_42 = float(l_41);
const float l_43 = -l_42;
const float l_44 = exp(l_43);
const float l_45 = float(1.0) + l_44;
const float l_46 = l_42 / l_45;
const bfloat l_47 = bfloat(l_46);
const float l_48 = float(l_47);
const bfloat l_49 = buffer_1[thread_index_in_grid];
const float l_50 = float(l_49);
const float l_51 = l_50 + l_48;
buffer_5[thread_index_in_grid] = l_51;
const uint l_52 = l_12 + uint(1);
const bool l_53 = l_52 == l_1;
if (l_53) {

for (uint l_mut_54 = uint(0); l_mut_54 < l_15; ++l_mut_54) {
const uint l_55 = l_1 + l_mut_54;
const bool l_56 = l_55 < l_15;
if (l_56) {
const bool l_57 = l_5 != uint(0);
if (l_57) {
const uint l_58 = l_18 + l_55;
const bfloat l_59 = buffer_3[l_58];
l_mut_60 = l_59;
} else {
const bfloat l_61 = bfloat(float(0.0));
l_mut_60 = l_61;
}
l_mut_62 = l_mut_60;
} else {
const uint l_63 = l_55 - l_15;
const uint l_64 = l_13 * l_1;
const uint l_65 = l_64 + l_63;
const uint l_66 = l_65 * l_2;
const uint l_67 = l_66 + l_10;
const bfloat l_68 = buffer_0[l_67];
l_mut_62 = l_68;
}
const uint l_69 = l_18 + l_mut_54;
buffer_4[l_69] = l_mut_62;
}
}
const bool l_70 = l_6 != uint(0);
if (l_70) {
const uint l_71 = l_12 * l_0;
const uint l_72 = l_71 + l_13;
const uint l_73 = l_72 * l_2;
const uint l_74 = l_73 + l_10;
const uint l_75 = l_74 * l_15;
const uint l_76 = l_12 + uint(1);

for (uint l_mut_77 = uint(0); l_mut_77 < l_15; ++l_mut_77) {
const uint l_78 = l_76 + l_mut_77;
const bool l_79 = l_78 < l_15;
if (l_79) {
const bool l_80 = l_5 != uint(0);
if (l_80) {
const uint l_81 = l_18 + l_78;
const bfloat l_82 = buffer_3[l_81];
l_mut_62 = l_82;
} else {
const bfloat l_83 = bfloat(float(0.0));
l_mut_62 = l_83;
}
l_mut_60 = l_mut_62;
} else {
const uint l_84 = l_78 - l_15;
const uint l_85 = l_13 * l_1;
const uint l_86 = l_85 + l_84;
const uint l_87 = l_86 * l_2;
const uint l_88 = l_87 + l_10;
const bfloat l_89 = buffer_0[l_88];
l_mut_60 = l_89;
}
const uint l_90 = l_75 + l_mut_77;
buffer_6[l_90] = l_mut_60;
}
}

}
