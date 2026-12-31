#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void vision_mrope_qk_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    device float * buffer_4 [[buffer(4)]],
    device float * buffer_5 [[buffer(5)]],
    const device uint * buffer_6 [[buffer(6)]],
    constant info_st& info [[buffer(7)]],
    uint3 thread_pos_in_grid [[thread_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
uint thread_index_in_grid = (
                thread_pos_in_grid.z * threadgroups_per_grid.x * threads_per_threadgroup.x * threadgroups_per_grid.y * threads_per_threadgroup.y)
                + (thread_pos_in_grid.y * threadgroups_per_grid.x * threads_per_threadgroup.x)
                + thread_pos_in_grid.x;
const uint l_0 = buffer_6[uint(0)];
const uint l_1 = buffer_6[uint(1)];
const uint l_2 = buffer_6[uint(2)];
const uint l_3 = buffer_6[uint(3)];
const uint l_4 = buffer_6[uint(4)];
const uint l_5 = l_1 + l_2;
const uint l_6 = l_0 * l_5;
const bool l_7 = thread_index_in_grid < l_6;
if (l_7) {
const uint l_8 = thread_index_in_grid / l_5;
const uint l_9 = thread_index_in_grid % l_5;
const uint l_10 = l_3 / uint(2);
const uint l_11 = l_8 * l_10;
const bool l_12 = l_9 < l_1;
if (l_12) {
const uint l_13 = l_8 * l_1;
const uint l_14 = l_13 + l_9;
const uint l_15 = l_14 * l_3;

for (uint l_mut_16 = uint(0); l_mut_16 < l_10; ++l_mut_16) {
const uint l_17 = l_11 + l_mut_16;
const float l_18 = buffer_2[l_17];
const uint l_19 = l_11 + l_mut_16;
const float l_20 = buffer_3[l_19];
const bool l_21 = l_4 == uint(1);
if (l_21) {
const uint l_22 = uint(2) * l_mut_16;
const uint l_23 = l_15 + l_22;
const float l_24 = buffer_0[l_23];
const uint l_25 = uint(2) * l_mut_16;
const uint l_26 = l_15 + l_25;
const uint l_27 = l_26 + uint(1);
const float l_28 = buffer_0[l_27];
const uint l_29 = uint(2) * l_mut_16;
const uint l_30 = l_15 + l_29;
const float l_31 = l_24 * l_18;
const float l_32 = l_28 * l_20;
const float l_33 = l_31 - l_32;
buffer_4[l_30] = l_33;
const uint l_34 = uint(2) * l_mut_16;
const uint l_35 = l_15 + l_34;
const uint l_36 = l_35 + uint(1);
const float l_37 = l_24 * l_20;
const float l_38 = l_28 * l_18;
const float l_39 = l_37 + l_38;
buffer_4[l_36] = l_39;
} else {
const uint l_40 = l_15 + l_mut_16;
const float l_41 = buffer_0[l_40];
const uint l_42 = l_15 + l_mut_16;
const uint l_43 = l_42 + l_10;
const float l_44 = buffer_0[l_43];
const uint l_45 = l_15 + l_mut_16;
const float l_46 = l_41 * l_18;
const float l_47 = l_44 * l_20;
const float l_48 = l_46 - l_47;
buffer_4[l_45] = l_48;
const uint l_49 = l_15 + l_mut_16;
const uint l_50 = l_49 + l_10;
const float l_51 = l_41 * l_20;
const float l_52 = l_44 * l_18;
const float l_53 = l_51 + l_52;
buffer_4[l_50] = l_53;
}
}
} else {
const uint l_54 = l_9 - l_1;
const uint l_55 = l_8 * l_2;
const uint l_56 = l_55 + l_54;
const uint l_57 = l_56 * l_3;

for (uint l_mut_58 = uint(0); l_mut_58 < l_10; ++l_mut_58) {
const uint l_59 = l_11 + l_mut_58;
const float l_60 = buffer_2[l_59];
const uint l_61 = l_11 + l_mut_58;
const float l_62 = buffer_3[l_61];
const bool l_63 = l_4 == uint(1);
if (l_63) {
const uint l_64 = uint(2) * l_mut_58;
const uint l_65 = l_57 + l_64;
const float l_66 = buffer_1[l_65];
const uint l_67 = uint(2) * l_mut_58;
const uint l_68 = l_57 + l_67;
const uint l_69 = l_68 + uint(1);
const float l_70 = buffer_1[l_69];
const uint l_71 = uint(2) * l_mut_58;
const uint l_72 = l_57 + l_71;
const float l_73 = l_66 * l_60;
const float l_74 = l_70 * l_62;
const float l_75 = l_73 - l_74;
buffer_5[l_72] = l_75;
const uint l_76 = uint(2) * l_mut_58;
const uint l_77 = l_57 + l_76;
const uint l_78 = l_77 + uint(1);
const float l_79 = l_66 * l_62;
const float l_80 = l_70 * l_60;
const float l_81 = l_79 + l_80;
buffer_5[l_78] = l_81;
} else {
const uint l_82 = l_57 + l_mut_58;
const float l_83 = buffer_1[l_82];
const uint l_84 = l_57 + l_mut_58;
const uint l_85 = l_84 + l_10;
const float l_86 = buffer_1[l_85];
const uint l_87 = l_57 + l_mut_58;
const float l_88 = l_83 * l_60;
const float l_89 = l_86 * l_62;
const float l_90 = l_88 - l_89;
buffer_5[l_87] = l_90;
const uint l_91 = l_57 + l_mut_58;
const uint l_92 = l_91 + l_10;
const float l_93 = l_83 * l_62;
const float l_94 = l_86 * l_60;
const float l_95 = l_93 + l_94;
buffer_5[l_92] = l_95;
}
}
}
}

}
