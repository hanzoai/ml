#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void dflash2_greedy_walk_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device float * buffer_4 [[buffer(4)]],
    device uint * buffer_5 [[buffer(5)]],
    const device uint * buffer_6 [[buffer(6)]],
    constant info_st& info [[buffer(7)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]]
) {
uint total_thread_in_threadgroup = threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z;
uint threads_per_simdgroup_checked = min(simd_size, threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z);
threadgroup uchar dynamic_shared_mem[16900];
// Shared array size: 4096, 16384 bytes
threadgroup float* shared_memory_7 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
threadgroup float* shared_memory_8 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[16384]);
// Shared array size: 1, 4 bytes
threadgroup uint* shared_memory_9 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[16896]);
uint l_mut_17;
uint l_mut_25;
float l_mut_34;
float l_mut_41;
uint l_mut_42;
bool l_mut_53;
const uint l_0 = buffer_6[uint(0)];
const uint l_1 = buffer_6[uint(1)];
const uint l_2 = buffer_6[uint(2)];
const uint l_3 = buffer_6[uint(3)];
const uint l_4 = thread_index_in_threadgroup / simd_size;
const uint l_5 = thread_index_in_threadgroup % simd_size;
const uint l_6 = total_thread_in_threadgroup / simd_size;
const bool l_10 = thread_index_in_threadgroup == uint(0);
if (l_10) {
shared_memory_9[uint(0)] = l_0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint l_mut_11 = uint(0); l_mut_11 < l_1; ++l_mut_11) {
const uint l_12 = shared_memory_9[uint(0)];
const bool l_13 = l_12 == uint(4294967295);
if (l_13) {
const bool l_14 = thread_index_in_threadgroup == uint(0);
if (l_14) {
buffer_5[l_mut_11] = uint(4294967295);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
} else {
const uint l_15 = l_12 * l_3;
const uint l_16 = l_mut_11 * l_3;
l_mut_17 = thread_index_in_threadgroup;
while (true) {
const bool l_18 = l_mut_17 < l_3;
const bool l_19 = !l_18;
if (l_19) {
break;}
const uint l_20 = l_15 + l_mut_17;
const float l_21 = buffer_3[l_20];
const uint l_22 = l_16 + l_mut_17;
const float l_23 = buffer_2[l_22];
const float l_24 = l_21 * l_23;
shared_memory_7[l_mut_17] = l_24;
l_mut_17 = l_mut_17 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_25 = l_4;
while (true) {
const bool l_26 = l_mut_25 < l_2;
const bool l_27 = !l_26;
if (l_27) {
break;}
const uint l_28 = l_mut_11 * l_2;
const uint l_29 = l_28 + l_mut_25;
const uint l_30 = buffer_1[l_29];
const uint l_31 = l_mut_11 * l_2;
const uint l_32 = l_31 + l_mut_25;
const float l_33 = buffer_0[l_32];
l_mut_34 = float(-3.4028234663852886e38);
const bool l_35 = l_30 != uint(4294967295);
const bool l_36 = l_33 == l_33;
const bool l_37 = l_35 && l_36;
const bool l_38 = l_33 > float(-3.4028234663852886e38);
const bool l_39 = l_37 && l_38;
if (l_39) {
const uint l_40 = l_30 * l_3;
l_mut_41 = float(0.0);
l_mut_42 = l_5;
while (true) {
const bool l_43 = l_mut_42 < l_3;
const bool l_44 = !l_43;
if (l_44) {
break;}
const float l_45 = shared_memory_7[l_mut_42];
const uint l_46 = l_40 + l_mut_42;
const float l_47 = buffer_4[l_46];
const float l_48 = l_45 * l_47;
l_mut_41 = l_mut_41 + l_48;
l_mut_42 = l_mut_42 + simd_size;
}
const float l_49 = float {simd_sum(l_mut_41)
};
l_mut_41 = l_49;
const float l_50 = l_33 + l_mut_41;
l_mut_34 = l_50;
}
const bool l_51 = l_5 == uint(0);
if (l_51) {
shared_memory_8[l_mut_25] = l_mut_34;
}
l_mut_25 = l_mut_25 + l_6;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_52 = thread_index_in_threadgroup == uint(0);
if (l_52) {
l_mut_41 = float(-3.4028234663852886e38);
l_mut_42 = uint(0);
l_mut_53 = bool(false);

for (uint l_mut_54 = uint(0); l_mut_54 < l_2; ++l_mut_54) {
const float l_55 = shared_memory_8[l_mut_54];
const bool l_56 = l_55 == l_55;
const bool l_57 = l_55 > float(-3.4028234663852886e38);
const bool l_58 = l_56 && l_57;
const bool l_59 = !l_mut_53;
const bool l_60 = l_55 > l_mut_41;
const bool l_61 = l_59 || l_60;
const bool l_62 = l_55 == l_mut_41;
const bool l_63 = l_mut_54 < l_mut_42;
const bool l_64 = l_62 && l_63;
const bool l_65 = l_61 || l_64;
const bool l_66 = l_58 && l_65;
if (l_66) {
l_mut_41 = l_55;
l_mut_42 = l_mut_54;
l_mut_53 = bool(true);
}
}
if (l_mut_53) {
const uint l_67 = l_mut_11 * l_2;
const uint l_68 = l_67 + l_mut_42;
const uint l_69 = buffer_1[l_68];
shared_memory_9[uint(0)] = l_69;
buffer_5[l_mut_11] = l_69;
} else {
shared_memory_9[uint(0)] = uint(4294967295);
buffer_5[l_mut_11] = uint(4294967295);
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
}

}
