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


extern "C" __global__ void __launch_bounds__(256) qsa_gather_paged_kv_fp8_f_(
    const uint32* __restrict__ buffer_0, const float* __restrict__ buffer_1, const uint32* __restrict__ buffer_2, const uint32* __restrict__ buffer_3, __hip_bfloat16* buffer_4, const uint32* __restrict__ buffer_5, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockDimGlobal = blockDim.x * blockDim.y * blockDim.z;
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

uint32 l_mut_17;
uint32 l_mut_32;
uint32 l_mut_40;
float l_mut_64;
float l_mut_65;
const uint32 l_0 = buffer_5[uint32(0)];
const uint32 l_1 = buffer_5[uint32(1)];
const uint32 l_2 = buffer_5[uint32(2)];
const uint32 l_3 = buffer_5[uint32(3)];
const uint32 l_4 = buffer_5[uint32(4)];
const uint32 l_5 = buffer_5[uint32(5)];
const bool l_6 = blockIdx.x >= l_5;
const bool l_7 = blockIdx.y >= l_1;
const bool l_8 = l_6 || l_7;
if (l_8) {
return;}
const uint32 l_9 = buffer_3[blockIdx.x];
const uint32 l_10 = l_9 / l_3;
const uint32 l_11 = buffer_2[l_10];
const uint32 l_12 = l_9 % l_3;
const uint32 l_13 = blockIdx.y * l_5;
const uint32 l_14 = l_13 + blockIdx.x;
const uint32 l_15 = l_14 * l_2;
const float l_16 = buffer_1[uint32(0)];
l_mut_17 = threadIdxGlobal;
while (true) {
const bool l_18 = l_mut_17 < l_2;
const bool l_19 = !l_18;
if (l_19) {
break;}
const bool l_20 = l_0 == uint32(0);
if (l_20) {
const uint32 l_21 = l_2 / l_4;
const uint32 l_22 = l_mut_17 / l_4;
const uint32 l_23 = l_mut_17 % l_4;
const uint32 l_24 = l_11 * l_1;
const uint32 l_25 = l_24 + blockIdx.y;
const uint32 l_26 = l_25 * l_21;
const uint32 l_27 = l_26 + l_22;
const uint32 l_28 = l_27 * l_3;
const uint32 l_29 = l_28 + l_12;
const uint32 l_30 = l_29 * l_4;
const uint32 l_31 = l_30 + l_23;
l_mut_32 = l_31;
} else {
const bool l_33 = l_0 == uint32(1);
if (l_33) {
const uint32 l_34 = l_11 * l_1;
const uint32 l_35 = l_34 + blockIdx.y;
const uint32 l_36 = l_35 * l_2;
const uint32 l_37 = l_36 + l_mut_17;
const uint32 l_38 = l_37 * l_3;
const uint32 l_39 = l_38 + l_12;
l_mut_40 = l_39;
} else {
const uint32 l_41 = l_11 * l_1;
const uint32 l_42 = l_41 + blockIdx.y;
const uint32 l_43 = l_42 * l_3;
const uint32 l_44 = l_43 + l_12;
const uint32 l_45 = l_44 * l_2;
const uint32 l_46 = l_45 + l_mut_17;
l_mut_40 = l_46;
}
l_mut_32 = l_mut_40;
}
const uint32 l_47 = l_mut_32 >> uint32(2);
const uint32 l_48 = buffer_0[l_47];
const uint32 l_49 = l_mut_32 & uint32(3);
const uint32 l_50 = l_49 * uint32(8);
const uint32 l_51 = l_48 >> l_50;
const uint32 l_52 = l_51 & uint32(255);
const uint32 l_53 = l_15 + l_mut_17;
const uint32 l_54 = l_52 & uint32(128);
const uint32 l_55 = l_54 << uint32(24);
const uint32 l_56 = l_52 >> uint32(3);
const uint32 l_57 = l_56 & uint32(15);
const uint32 l_58 = l_52 & uint32(7);
const bool l_59 = l_57 == uint32(0);
if (l_59) {
const float l_60 = float(l_58);
const float l_61 = l_60 * float(0.001953125);
const bool l_62 = l_55 != uint32(0);
if (l_62) {
const float l_63 = -l_61;
l_mut_64 = l_63;
} else {
l_mut_64 = l_61;
}
l_mut_65 = l_mut_64;
} else {
const bool l_66 = l_57 == uint32(15);
const bool l_67 = l_58 == uint32(7);
const bool l_68 = l_66 && l_67;
if (l_68) {
const uint32 l_69 = l_55 | uint32(2143289344);
const float l_70 = reinterpret_cast<float const&>(l_69);
l_mut_64 = l_70;
} else {
const uint32 l_71 = l_57 + uint32(120);
const uint32 l_72 = l_71 << uint32(23);
const uint32 l_73 = l_58 << uint32(20);
const uint32 l_74 = l_55 | l_72;
const uint32 l_75 = l_74 | l_73;
const float l_76 = reinterpret_cast<float const&>(l_75);
l_mut_64 = l_76;
}
l_mut_65 = l_mut_64;
}
const float l_77 = l_mut_65 * l_16;
const __hip_bfloat16 l_78 = __hip_bfloat16(l_77);
buffer_4[l_53] = l_78;
l_mut_17 = l_mut_17 + blockDimGlobal;
}

}
