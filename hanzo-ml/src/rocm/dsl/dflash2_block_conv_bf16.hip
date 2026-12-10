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
    uint32 static_meta[12];
};


extern "C" __global__ void __launch_bounds__(256) dflash2_block_conv_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const __hip_bfloat16* __restrict__ buffer_3, __hip_bfloat16* buffer_4, const uint32* __restrict__ buffer_5, const info_st* __restrict__ info_ptr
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

float l_mut_12;
const uint32 l_0 = buffer_5[uint32(0)];
const uint32 l_1 = buffer_5[uint32(1)];
const uint32 l_2 = buffer_5[uint32(2)];
const uint32 l_3 = buffer_5[uint32(3)];
const uint32 l_4 = buffer_5[uint32(4)];
const uint32 l_5 = buffer_5[uint32(5)];
const uint32 l_6 = l_0 * l_1;
const bool l_7 = idxGlobal < l_6;
if (l_7) {
const uint32 l_8 = idxGlobal / l_1;
const uint32 l_9 = idxGlobal % l_1;
const uint32 l_10 = l_1 / l_3;
const uint32 l_11 = l_9 / l_3;
l_mut_12 = float(0.0);

for (uint32 l_mut_13 = uint32(0); l_mut_13 < l_2; ++l_mut_13) {
const bool l_14 = l_mut_13 <= l_8;
if (l_14) {
const uint32 l_15 = l_4 * l_2;
const uint32 l_16 = l_15 + l_mut_13;
const uint32 l_17 = l_16 * l_1;
const uint32 l_18 = l_17 + l_9;
const __hip_bfloat16 l_19 = buffer_2[l_18];
const float l_20 = float(l_19);
const uint32 l_21 = l_8 * uint32(2);
const uint32 l_22 = l_21 + l_4;
const uint32 l_23 = l_22 * l_2;
const uint32 l_24 = l_23 + l_mut_13;
const uint32 l_25 = l_24 * l_10;
const uint32 l_26 = l_25 + l_11;
const __hip_bfloat16 l_27 = buffer_1[l_26];
const float l_28 = float(l_27);
const float l_29 = l_20 + l_28;
const uint32 l_30 = l_8 - l_mut_13;
const uint32 l_31 = l_30 * l_1;
const uint32 l_32 = l_31 + l_9;
const __hip_bfloat16 l_33 = buffer_0[l_32];
const float l_34 = float(l_33);
const float l_35 = l_29 * l_34;
const bool l_36 = l_mut_13 == uint32(0);
if (l_36) {
l_mut_12 = l_35;
} else {
l_mut_12 = l_mut_12 + l_35;
}
}
}
const bool l_37 = l_5 != uint32(0);
if (l_37) {
const uint32 l_38 = l_8 * l_1;
const uint32 l_39 = l_38 + l_9;
const __hip_bfloat16 l_40 = buffer_3[l_39];
const float l_41 = float(l_40);
l_mut_12 = l_mut_12 + l_41;
}
const uint32 l_42 = l_8 * l_1;
const uint32 l_43 = l_42 + l_9;
const __hip_bfloat16 l_44 = __hip_bfloat16(l_mut_12);
buffer_4[l_43] = l_44;
}

}
