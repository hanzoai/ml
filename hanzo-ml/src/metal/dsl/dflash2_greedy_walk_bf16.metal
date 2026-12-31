#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void dflash2_greedy_walk_f_(
    const device float * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device bfloat * buffer_3 [[buffer(3)]],
    const device bfloat * buffer_4 [[buffer(4)]],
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
uint l_mut_27;
float l_mut_36;
float l_mut_43;
uint l_mut_44;
bool l_mut_56;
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
const bfloat l_21 = buffer_3[l_20];
const float l_22 = float(l_21);
const uint l_23 = l_16 + l_mut_17;
const bfloat l_24 = buffer_2[l_23];
const float l_25 = float(l_24);
const float l_26 = l_22 * l_25;
shared_memory_7[l_mut_17] = l_26;
l_mut_17 = l_mut_17 + total_thread_in_threadgroup;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_27 = l_4;
while (true) {
const bool l_28 = l_mut_27 < l_2;
const bool l_29 = !l_28;
if (l_29) {
break;}
const uint l_30 = l_mut_11 * l_2;
const uint l_31 = l_30 + l_mut_27;
const uint l_32 = buffer_1[l_31];
const uint l_33 = l_mut_11 * l_2;
const uint l_34 = l_33 + l_mut_27;
const float l_35 = buffer_0[l_34];
l_mut_36 = float(-3.4028234663852886e38);
const bool l_37 = l_32 != uint(4294967295);
const bool l_38 = l_35 == l_35;
const bool l_39 = l_37 && l_38;
const bool l_40 = l_35 > float(-3.4028234663852886e38);
const bool l_41 = l_39 && l_40;
if (l_41) {
const uint l_42 = l_32 * l_3;
l_mut_43 = float(0.0);
l_mut_44 = l_5;
while (true) {
const bool l_45 = l_mut_44 < l_3;
const bool l_46 = !l_45;
if (l_46) {
break;}
const float l_47 = shared_memory_7[l_mut_44];
const uint l_48 = l_42 + l_mut_44;
const bfloat l_49 = buffer_4[l_48];
const float l_50 = float(l_49);
const float l_51 = l_47 * l_50;
l_mut_43 = l_mut_43 + l_51;
l_mut_44 = l_mut_44 + simd_size;
}
const float l_52 = float {simd_sum(l_mut_43)
};
l_mut_43 = l_52;
const float l_53 = l_35 + l_mut_43;
l_mut_36 = l_53;
}
const bool l_54 = l_5 == uint(0);
if (l_54) {
shared_memory_8[l_mut_27] = l_mut_36;
}
l_mut_27 = l_mut_27 + l_6;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_55 = thread_index_in_threadgroup == uint(0);
if (l_55) {
l_mut_43 = float(-3.4028234663852886e38);
l_mut_44 = uint(0);
l_mut_56 = bool(false);

for (uint l_mut_57 = uint(0); l_mut_57 < l_2; ++l_mut_57) {
const float l_58 = shared_memory_8[l_mut_57];
const bool l_59 = l_58 == l_58;
const bool l_60 = l_58 > float(-3.4028234663852886e38);
const bool l_61 = l_59 && l_60;
const bool l_62 = !l_mut_56;
const bool l_63 = l_58 > l_mut_43;
const bool l_64 = l_62 || l_63;
const bool l_65 = l_58 == l_mut_43;
const bool l_66 = l_mut_57 < l_mut_44;
const bool l_67 = l_65 && l_66;
const bool l_68 = l_64 || l_67;
const bool l_69 = l_61 && l_68;
if (l_69) {
l_mut_43 = l_58;
l_mut_44 = l_mut_57;
l_mut_56 = bool(true);
}
}
if (l_mut_56) {
const uint l_70 = l_mut_11 * l_2;
const uint l_71 = l_70 + l_mut_44;
const uint l_72 = buffer_1[l_71];
shared_memory_9[uint(0)] = l_72;
buffer_5[l_mut_11] = l_72;
} else {
shared_memory_9[uint(0)] = uint(4294967295);
buffer_5[l_mut_11] = uint(4294967295);
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
}

}
