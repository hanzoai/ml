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


extern "C" __global__ void __launch_bounds__(256) ple_fp8_gather_overlay_f_(
    const uint32* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const uint32* __restrict__ buffer_2, const uint32* __restrict__ buffer_3, const __hip_bfloat16* __restrict__ buffer_4, __hip_bfloat16* buffer_5, const float* __restrict__ buffer_6, const uint32* __restrict__ buffer_7, const info_st* __restrict__ info_ptr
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

bool l_mut_11;
uint32 l_mut_12;
uint32 l_mut_13;
uint32 l_mut_17;
bool l_mut_18;
float l_mut_48;
float l_mut_56;
const uint32 l_0 = buffer_7[uint32(0)];
const uint32 l_1 = buffer_7[uint32(1)];
const uint32 l_2 = buffer_7[uint32(2)];
const uint32 l_3 = buffer_7[uint32(3)];
const uint32 l_4 = buffer_7[uint32(4)];
const float l_5 = buffer_6[uint32(0)];
const uint32 l_6 = l_0 * l_1;
const bool l_7 = idxGlobal >= l_6;
if (l_7) {
return;}
const uint32 l_8 = idxGlobal / l_1;
const uint32 l_9 = idxGlobal % l_1;
const uint32 l_10 = buffer_0[l_8];
l_mut_11 = bool(false);
l_mut_12 = uint32(0);
l_mut_13 = uint32(0);
const bool l_14 = l_4 != uint32(0);
if (l_14) {
const uint32 l_15 = l_10 * uint32(2654435761);
const uint32 l_16 = l_15 & l_2;
l_mut_17 = l_16;
l_mut_18 = bool(false);

for (uint32 l_mut_19 = uint32(0); l_mut_19 < uint32(16); ++l_mut_19) {
const bool l_20 = !l_mut_18;
if (l_20) {
const uint32 l_21 = buffer_2[l_mut_17];
const bool l_22 = l_21 == uint32(4294967295);
if (l_22) {
l_mut_18 = bool(true);
} else {
const bool l_23 = l_21 == l_10;
if (l_23) {
const uint32 l_24 = buffer_3[l_mut_17];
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
const uint32 l_30 = l_mut_17 + uint32(1);
const uint32 l_31 = l_30 & l_2;
l_mut_17 = l_31;
}
}
}
}
if (l_mut_11) {
const uint32 l_32 = l_mut_12 * l_1;
const uint32 l_33 = l_32 + l_9;
const __hip_bfloat16 l_34 = buffer_4[l_33];
buffer_5[idxGlobal] = l_34;
} else {
const uint32 l_35 = l_10 * l_1;
const uint32 l_36 = l_35 + l_9;
const uint32 l_37 = l_36 >> uint32(2);
const uint32 l_38 = buffer_1[l_37];
const uint32 l_39 = l_36 & uint32(3);
const uint32 l_40 = l_39 * uint32(8);
const uint32 l_41 = l_38 >> l_40;
const uint32 l_42 = l_41 & uint32(255);
const uint32 l_43 = l_42 >> uint32(7);
const uint32 l_44 = l_43 & uint32(1);
const uint32 l_45 = l_42 >> uint32(3);
const uint32 l_46 = l_45 & uint32(15);
const uint32 l_47 = l_42 & uint32(7);
l_mut_48 = float(0.0);
const bool l_49 = l_46 == uint32(0);
if (l_49) {
const float l_50 = float(l_47);
const float l_51 = l_50 * float(0.001953125);
l_mut_48 = l_51;
} else {
const bool l_52 = l_46 != uint32(15);
const bool l_53 = l_47 != uint32(7);
const bool l_54 = l_52 || l_53;
if (l_54) {
const uint32 l_55 = l_46 - uint32(1);
l_mut_56 = float(0.015625);
const uint32 l_57 = l_55 & uint32(1);
const bool l_58 = l_57 != uint32(0);
if (l_58) {
l_mut_56 = l_mut_56 * float(2.0);
}
const uint32 l_59 = l_55 & uint32(2);
const bool l_60 = l_59 != uint32(0);
if (l_60) {
l_mut_56 = l_mut_56 * float(4.0);
}
const uint32 l_61 = l_55 & uint32(4);
const bool l_62 = l_61 != uint32(0);
if (l_62) {
l_mut_56 = l_mut_56 * float(16.0);
}
const uint32 l_63 = l_55 & uint32(8);
const bool l_64 = l_63 != uint32(0);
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
const bool l_69 = l_44 != uint32(0);
if (l_69) {
const float l_70 = -l_mut_48;
l_mut_56 = l_70;
}
const float l_71 = l_mut_56 * l_5;
const __hip_bfloat16 l_72 = __hip_bfloat16(l_71);
buffer_5[idxGlobal] = l_72;
}

}
