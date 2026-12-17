#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[12];
};

[[kernel]]
void qsa_gather_paged_kv_fp8_f_(
    const device uint * buffer_0 [[buffer(0)]],
    const device float * buffer_1 [[buffer(1)]],
    const device uint * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    device bfloat * buffer_4 [[buffer(4)]],
    const device uint * buffer_5 [[buffer(5)]],
    constant info_st& info [[buffer(6)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
uint l_mut_17;
uint l_mut_32;
uint l_mut_40;
float l_mut_64;
float l_mut_65;
const uint l_0 = buffer_5[uint(0)];
const uint l_1 = buffer_5[uint(1)];
const uint l_2 = buffer_5[uint(2)];
const uint l_3 = buffer_5[uint(3)];
const uint l_4 = buffer_5[uint(4)];
const uint l_5 = buffer_5[uint(5)];
const bool l_6 = threadgroup_pos_in_grid.x >= l_5;
const bool l_7 = threadgroup_pos_in_grid.y >= l_1;
const bool l_8 = l_6 || l_7;
if (l_8) {
return;}
const uint l_9 = buffer_3[threadgroup_pos_in_grid.x];
const uint l_10 = l_9 / l_3;
const uint l_11 = buffer_2[l_10];
const uint l_12 = l_9 % l_3;
const uint l_13 = threadgroup_pos_in_grid.y * l_5;
const uint l_14 = l_13 + threadgroup_pos_in_grid.x;
const uint l_15 = l_14 * l_2;
const float l_16 = buffer_1[uint(0)];
l_mut_17 = thread_index_in_threadgroup;
while (true) {
const bool l_18 = l_mut_17 < l_2;
const bool l_19 = !l_18;
if (l_19) {
break;}
const bool l_20 = l_0 == uint(0);
if (l_20) {
const uint l_21 = l_2 / l_4;
const uint l_22 = l_mut_17 / l_4;
const uint l_23 = l_mut_17 % l_4;
const uint l_24 = l_11 * l_1;
const uint l_25 = l_24 + threadgroup_pos_in_grid.y;
const uint l_26 = l_25 * l_21;
const uint l_27 = l_26 + l_22;
const uint l_28 = l_27 * l_3;
const uint l_29 = l_28 + l_12;
const uint l_30 = l_29 * l_4;
const uint l_31 = l_30 + l_23;
l_mut_32 = l_31;
} else {
const bool l_33 = l_0 == uint(1);
if (l_33) {
const uint l_34 = l_11 * l_1;
const uint l_35 = l_34 + threadgroup_pos_in_grid.y;
const uint l_36 = l_35 * l_2;
const uint l_37 = l_36 + l_mut_17;
const uint l_38 = l_37 * l_3;
const uint l_39 = l_38 + l_12;
l_mut_40 = l_39;
} else {
const uint l_41 = l_11 * l_1;
const uint l_42 = l_41 + threadgroup_pos_in_grid.y;
const uint l_43 = l_42 * l_3;
const uint l_44 = l_43 + l_12;
const uint l_45 = l_44 * l_2;
const uint l_46 = l_45 + l_mut_17;
l_mut_40 = l_46;
}
l_mut_32 = l_mut_40;
}
const uint l_47 = l_mut_32 >> uint(2);
const uint l_48 = buffer_0[l_47];
const uint l_49 = l_mut_32 & uint(3);
const uint l_50 = l_49 * uint(8);
const uint l_51 = l_48 >> l_50;
const uint l_52 = l_51 & uint(255);
const uint l_53 = l_15 + l_mut_17;
const uint l_54 = l_52 & uint(128);
const uint l_55 = l_54 << uint(24);
const uint l_56 = l_52 >> uint(3);
const uint l_57 = l_56 & uint(15);
const uint l_58 = l_52 & uint(7);
const bool l_59 = l_57 == uint(0);
if (l_59) {
const float l_60 = float(l_58);
const float l_61 = l_60 * float(0.001953125);
const bool l_62 = l_55 != uint(0);
if (l_62) {
const float l_63 = -l_61;
l_mut_64 = l_63;
} else {
l_mut_64 = l_61;
}
l_mut_65 = l_mut_64;
} else {
const bool l_66 = l_57 == uint(15);
const bool l_67 = l_58 == uint(7);
const bool l_68 = l_66 && l_67;
if (l_68) {
const uint l_69 = l_55 | uint(2143289344);
const float l_70 = reinterpret_cast<thread float const&>(l_69);
l_mut_64 = l_70;
} else {
const uint l_71 = l_57 + uint(120);
const uint l_72 = l_71 << uint(23);
const uint l_73 = l_58 << uint(20);
const uint l_74 = l_55 | l_72;
const uint l_75 = l_74 | l_73;
const float l_76 = reinterpret_cast<thread float const&>(l_75);
l_mut_64 = l_76;
}
l_mut_65 = l_mut_64;
}
const float l_77 = l_mut_65 * l_16;
const bfloat l_78 = bfloat(l_77);
buffer_4[l_53] = l_78;
l_mut_17 = l_mut_17 + total_thread_in_threadgroup;
}

}
