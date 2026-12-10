#include <hip/hip_runtime.h>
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


extern "C" __global__ void __launch_bounds__(256) ple_dilated_conv_silu_add_f_f32(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, float* buffer_4, float* buffer_5, float* buffer_6, const uint32* __restrict__ buffer_7, const info_st* __restrict__ info_ptr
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
const float l_27 = buffer_3[l_26];
l_mut_23 = l_27;
}
} else {
const uint32 l_28 = l_22 - l_15;
const uint32 l_29 = l_13 * l_1;
const uint32 l_30 = l_29 + l_28;
const uint32 l_31 = l_30 * l_2;
const uint32 l_32 = l_31 + l_10;
const float l_33 = buffer_0[l_32];
l_mut_23 = l_33;
}
const uint32 l_34 = l_10 * l_3;
const uint32 l_35 = l_34 + l_mut_20;
const float l_36 = buffer_2[l_35];
const float l_37 = l_mut_23 * l_36;
l_mut_19 = l_mut_19 + l_37;
}
const float l_38 = -l_mut_19;
const float l_39 = exp(l_38);
const float l_40 = float(1.0) + l_39;
const float l_41 = l_mut_19 / l_40;
const float l_42 = buffer_1[idxGlobal];
const float l_43 = l_42 + l_41;
buffer_5[idxGlobal] = l_43;
const uint32 l_44 = l_12 + uint32(1);
const bool l_45 = l_44 == l_1;
if (l_45) {

for (uint32 l_mut_46 = uint32(0); l_mut_46 < l_15; ++l_mut_46) {
const uint32 l_47 = l_1 + l_mut_46;
const bool l_48 = l_47 < l_15;
if (l_48) {
const bool l_49 = l_5 != uint32(0);
if (l_49) {
const uint32 l_50 = l_18 + l_47;
const float l_51 = buffer_3[l_50];
l_mut_23 = l_51;
} else {
l_mut_23 = float(0.0);
}
l_mut_19 = l_mut_23;
} else {
const uint32 l_52 = l_47 - l_15;
const uint32 l_53 = l_13 * l_1;
const uint32 l_54 = l_53 + l_52;
const uint32 l_55 = l_54 * l_2;
const uint32 l_56 = l_55 + l_10;
const float l_57 = buffer_0[l_56];
l_mut_19 = l_57;
}
const uint32 l_58 = l_18 + l_mut_46;
buffer_4[l_58] = l_mut_19;
}
}
const bool l_59 = l_6 != uint32(0);
if (l_59) {
const uint32 l_60 = l_12 * l_0;
const uint32 l_61 = l_60 + l_13;
const uint32 l_62 = l_61 * l_2;
const uint32 l_63 = l_62 + l_10;
const uint32 l_64 = l_63 * l_15;
const uint32 l_65 = l_12 + uint32(1);

for (uint32 l_mut_66 = uint32(0); l_mut_66 < l_15; ++l_mut_66) {
const uint32 l_67 = l_65 + l_mut_66;
const bool l_68 = l_67 < l_15;
if (l_68) {
const bool l_69 = l_5 != uint32(0);
if (l_69) {
const uint32 l_70 = l_18 + l_67;
const float l_71 = buffer_3[l_70];
l_mut_23 = l_71;
} else {
l_mut_23 = float(0.0);
}
l_mut_19 = l_mut_23;
} else {
const uint32 l_72 = l_67 - l_15;
const uint32 l_73 = l_13 * l_1;
const uint32 l_74 = l_73 + l_72;
const uint32 l_75 = l_74 * l_2;
const uint32 l_76 = l_75 + l_10;
const float l_77 = buffer_0[l_76];
l_mut_19 = l_77;
}
const uint32 l_78 = l_64 + l_mut_66;
buffer_6[l_78] = l_mut_19;
}
}

}
