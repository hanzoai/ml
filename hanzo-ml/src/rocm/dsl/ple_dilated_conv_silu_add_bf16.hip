#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
typedef unsigned int uint;
typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int uint32;
typedef unsigned long long int uint64;
typedef signed char int8;
typedef signed short int16;
typedef signed int int32;
typedef signed long long int int64;

struct info_st {
    uint32 static_meta[16];
};


extern "C" __global__ void __launch_bounds__(256) ple_dilated_conv_silu_add_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const __hip_bfloat16* __restrict__ buffer_3, __hip_bfloat16* buffer_4, float* buffer_5, __hip_bfloat16* buffer_6, const uint32* __restrict__ buffer_7, const info_st* __restrict__ info_ptr
) {
uint3 absoluteIdx = make_uint3(
    blockIdx.x * blockDim.x + threadIdx.x,
    blockIdx.y * blockDim.y + threadIdx.y,
    blockIdx.z * blockDim.z + threadIdx.z
);
uint32 idxGlobal = (
                absoluteIdx.z * gridDim.x * blockDim.x * gridDim.y * blockDim.y)
                + (absoluteIdx.y * gridDim.x * blockDim.x)
                + absoluteIdx.x;
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

float l_mut_19;
float l_mut_23;
__hip_bfloat16 l_mut_60;
__hip_bfloat16 l_mut_62;
const uint32 l_0 = buffer_7[uint32(0)];
const uint32 l_1 = buffer_7[uint32(1)];
const uint32 l_2 = buffer_7[uint32(2)];
const uint32 l_3 = buffer_7[uint32(3)];
const uint32 l_4 = buffer_7[uint32(4)];
const uint32 l_5 = buffer_7[uint32(5)];
const uint32 l_6 = buffer_7[uint32(6)];
const uint32 l_7 = l_0 * l_1;
const uint32 l_8 = l_7 * l_2;
const bool l_9 = idxGlobal >= l_8;
if (l_9) {
return;}
const uint32 l_10 = idxGlobal % l_2;
const uint32 l_11 = idxGlobal / l_2;
const uint32 l_12 = l_11 % l_1;
const uint32 l_13 = l_11 / l_1;
const uint32 l_14 = l_3 - uint32(1);
const uint32 l_15 = l_14 * l_4;
const uint32 l_16 = l_13 * l_2;
const uint32 l_17 = l_16 + l_10;
const uint32 l_18 = l_17 * l_15;
l_mut_19 = float(0.0);

for (uint32 l_mut_20 = uint32(0); l_mut_20 < l_3; ++l_mut_20) {
const uint32 l_21 = l_mut_20 * l_4;
const uint32 l_22 = l_12 + l_21;
l_mut_23 = float(0.0);
const bool l_24 = l_22 < l_15;
if (l_24) {
const bool l_25 = l_5 != uint32(0);
if (l_25) {
const uint32 l_26 = l_18 + l_22;
const __hip_bfloat16 l_27 = buffer_3[l_26];
const float l_28 = float(l_27);
l_mut_23 = l_28;
}
} else {
const uint32 l_29 = l_22 - l_15;
const uint32 l_30 = l_13 * l_1;
const uint32 l_31 = l_30 + l_29;
const uint32 l_32 = l_31 * l_2;
const uint32 l_33 = l_32 + l_10;
const __hip_bfloat16 l_34 = buffer_0[l_33];
const float l_35 = float(l_34);
l_mut_23 = l_35;
}
const uint32 l_36 = l_10 * l_3;
const uint32 l_37 = l_36 + l_mut_20;
const __hip_bfloat16 l_38 = buffer_2[l_37];
const float l_39 = float(l_38);
const float l_40 = l_mut_23 * l_39;
l_mut_19 = l_mut_19 + l_40;
}
const __hip_bfloat16 l_41 = __hip_bfloat16(l_mut_19);
const float l_42 = float(l_41);
const float l_43 = -l_42;
const float l_44 = exp(l_43);
const float l_45 = float(1.0) + l_44;
const float l_46 = l_42 / l_45;
const __hip_bfloat16 l_47 = __hip_bfloat16(l_46);
const float l_48 = float(l_47);
const __hip_bfloat16 l_49 = buffer_1[idxGlobal];
const float l_50 = float(l_49);
const float l_51 = l_50 + l_48;
buffer_5[idxGlobal] = l_51;
const uint32 l_52 = l_12 + uint32(1);
const bool l_53 = l_52 == l_1;
if (l_53) {

for (uint32 l_mut_54 = uint32(0); l_mut_54 < l_15; ++l_mut_54) {
const uint32 l_55 = l_1 + l_mut_54;
const bool l_56 = l_55 < l_15;
if (l_56) {
const bool l_57 = l_5 != uint32(0);
if (l_57) {
const uint32 l_58 = l_18 + l_55;
const __hip_bfloat16 l_59 = buffer_3[l_58];
l_mut_60 = l_59;
} else {
const __hip_bfloat16 l_61 = __hip_bfloat16(float(0.0));
l_mut_60 = l_61;
}
l_mut_62 = l_mut_60;
} else {
const uint32 l_63 = l_55 - l_15;
const uint32 l_64 = l_13 * l_1;
const uint32 l_65 = l_64 + l_63;
const uint32 l_66 = l_65 * l_2;
const uint32 l_67 = l_66 + l_10;
const __hip_bfloat16 l_68 = buffer_0[l_67];
l_mut_62 = l_68;
}
const uint32 l_69 = l_18 + l_mut_54;
buffer_4[l_69] = l_mut_62;
}
}
const bool l_70 = l_6 != uint32(0);
if (l_70) {
const uint32 l_71 = l_12 * l_0;
const uint32 l_72 = l_71 + l_13;
const uint32 l_73 = l_72 * l_2;
const uint32 l_74 = l_73 + l_10;
const uint32 l_75 = l_74 * l_15;
const uint32 l_76 = l_12 + uint32(1);

for (uint32 l_mut_77 = uint32(0); l_mut_77 < l_15; ++l_mut_77) {
const uint32 l_78 = l_76 + l_mut_77;
const bool l_79 = l_78 < l_15;
if (l_79) {
const bool l_80 = l_5 != uint32(0);
if (l_80) {
const uint32 l_81 = l_18 + l_78;
const __hip_bfloat16 l_82 = buffer_3[l_81];
l_mut_62 = l_82;
} else {
const __hip_bfloat16 l_83 = __hip_bfloat16(float(0.0));
l_mut_62 = l_83;
}
l_mut_60 = l_mut_62;
} else {
const uint32 l_84 = l_78 - l_15;
const uint32 l_85 = l_13 * l_1;
const uint32 l_86 = l_85 + l_84;
const uint32 l_87 = l_86 * l_2;
const uint32 l_88 = l_87 + l_10;
const __hip_bfloat16 l_89 = buffer_0[l_88];
l_mut_60 = l_89;
}
const uint32 l_90 = l_75 + l_mut_77;
buffer_6[l_90] = l_mut_60;
}
}

}
