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
    uint32 static_meta[10];
};


extern "C" __global__ void __launch_bounds__(256) qsa_gather_paged_kv_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const uint32* __restrict__ buffer_2, __hip_bfloat16* buffer_3, const uint32* __restrict__ buffer_4, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockDimGlobal = blockDim.x * blockDim.y * blockDim.z;
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

uint32 l_mut_16;
uint32 l_mut_31;
uint32 l_mut_39;
const uint32 l_0 = buffer_4[uint32(0)];
const uint32 l_1 = buffer_4[uint32(1)];
const uint32 l_2 = buffer_4[uint32(2)];
const uint32 l_3 = buffer_4[uint32(3)];
const uint32 l_4 = buffer_4[uint32(4)];
const uint32 l_5 = buffer_4[uint32(5)];
const bool l_6 = blockIdx.x >= l_5;
const bool l_7 = blockIdx.y >= l_1;
const bool l_8 = l_6 || l_7;
if (l_8) {
return;}
const uint32 l_9 = buffer_2[blockIdx.x];
const uint32 l_10 = l_9 / l_3;
const uint32 l_11 = buffer_1[l_10];
const uint32 l_12 = l_9 % l_3;
const uint32 l_13 = blockIdx.y * l_5;
const uint32 l_14 = l_13 + blockIdx.x;
const uint32 l_15 = l_14 * l_2;
l_mut_16 = threadIdxGlobal;
while (true) {
const bool l_17 = l_mut_16 < l_2;
const bool l_18 = !l_17;
if (l_18) {
break;}
const bool l_19 = l_0 == uint32(0);
if (l_19) {
const uint32 l_20 = l_2 / l_4;
const uint32 l_21 = l_mut_16 / l_4;
const uint32 l_22 = l_mut_16 % l_4;
const uint32 l_23 = l_11 * l_1;
const uint32 l_24 = l_23 + blockIdx.y;
const uint32 l_25 = l_24 * l_20;
const uint32 l_26 = l_25 + l_21;
const uint32 l_27 = l_26 * l_3;
const uint32 l_28 = l_27 + l_12;
const uint32 l_29 = l_28 * l_4;
const uint32 l_30 = l_29 + l_22;
l_mut_31 = l_30;
} else {
const bool l_32 = l_0 == uint32(1);
if (l_32) {
const uint32 l_33 = l_11 * l_1;
const uint32 l_34 = l_33 + blockIdx.y;
const uint32 l_35 = l_34 * l_2;
const uint32 l_36 = l_35 + l_mut_16;
const uint32 l_37 = l_36 * l_3;
const uint32 l_38 = l_37 + l_12;
l_mut_39 = l_38;
} else {
const uint32 l_40 = l_11 * l_1;
const uint32 l_41 = l_40 + blockIdx.y;
const uint32 l_42 = l_41 * l_3;
const uint32 l_43 = l_42 + l_12;
const uint32 l_44 = l_43 * l_2;
const uint32 l_45 = l_44 + l_mut_16;
l_mut_39 = l_45;
}
l_mut_31 = l_mut_39;
}
const uint32 l_46 = l_15 + l_mut_16;
const __hip_bfloat16 l_47 = buffer_0[l_mut_31];
buffer_3[l_46] = l_47;
l_mut_16 = l_mut_16 + blockDimGlobal;
}

}
