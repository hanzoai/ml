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
    uint32 static_meta[18];
};


extern "C" __global__ void __launch_bounds__(64) gdn_scan_trail_io_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const float* __restrict__ buffer_3, const float* __restrict__ buffer_4, float* buffer_5, __hip_bfloat16* buffer_6, float* buffer_7, const uint32* __restrict__ buffer_8, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 128, 512 bytes
float *shared_memory_13 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
float *shared_memory_14 = reinterpret_cast<float*>(&dynamic_shared_mem[512]);
float l_arr_15[128];

uint32 l_mut_22;
float l_mut_45;
const uint32 l_0 = buffer_8[uint32(0)];
const uint32 l_1 = buffer_8[uint32(1)];
const uint32 l_2 = blockIdx.x * uint32(64);
const uint32 l_3 = l_2 + threadIdxGlobal;
const bool l_4 = blockIdx.y >= l_0;
const bool l_5 = l_3 >= uint32(128);
const bool l_6 = l_4 || l_5;
if (l_6) {
return;}
const uint32 l_7 = blockIdx.y * l_1;
const uint32 l_8 = l_7 * uint32(128);
const uint32 l_9 = blockIdx.y * l_1;
const uint32 l_10 = l_9 * uint32(128);
const uint32 l_11 = blockIdx.y * l_1;
const uint32 l_12 = blockIdx.y * uint32(16384);

for (uint32 l_mut_16 = uint32(0); l_mut_16 < uint32(128); ++l_mut_16) {
const uint32 l_17 = l_mut_16 * uint32(128);
const uint32 l_18 = l_12 + l_17;
const uint32 l_19 = l_18 + l_3;
const float l_20 = buffer_5[l_19];
l_arr_15[l_mut_16] = l_20;
}

for (uint32 l_mut_21 = uint32(0); l_mut_21 < l_1; ++l_mut_21) {
l_mut_22 = threadIdxGlobal;
while (true) {
const bool l_23 = l_mut_22 < uint32(128);
const bool l_24 = !l_23;
if (l_24) {
break;}
const uint32 l_25 = l_mut_21 * uint32(128);
const uint32 l_26 = l_8 + l_25;
const uint32 l_27 = l_26 + l_mut_22;
const __hip_bfloat16 l_28 = buffer_1[l_27];
const float l_29 = float(l_28);
shared_memory_13[l_mut_22] = l_29;
const uint32 l_30 = l_mut_21 * uint32(128);
const uint32 l_31 = l_8 + l_30;
const uint32 l_32 = l_31 + l_mut_22;
const __hip_bfloat16 l_33 = buffer_0[l_32];
const float l_34 = float(l_33);
shared_memory_14[l_mut_22] = l_34;
l_mut_22 = l_mut_22 + uint32(64);
}
__syncthreads();

const uint32 l_35 = l_11 + l_mut_21;
const float l_36 = buffer_3[l_35];
const float l_37 = exp(l_36);
const uint32 l_38 = l_11 + l_mut_21;
const float l_39 = buffer_4[l_38];
const uint32 l_40 = l_mut_21 * uint32(128);
const uint32 l_41 = l_10 + l_40;
const uint32 l_42 = l_41 + l_3;
const __hip_bfloat16 l_43 = buffer_2[l_42];
const float l_44 = float(l_43);
l_mut_45 = float(0.0);

for (uint32 l_mut_46 = uint32(0); l_mut_46 < uint32(128); ++l_mut_46) {
const float l_47 = l_arr_15[l_mut_46];
const float l_48 = l_47 * l_37;
l_arr_15[l_mut_46] = l_48;
const float l_49 = shared_memory_13[l_mut_46];
const float l_50 = l_48 * l_49;
l_mut_45 = l_mut_45 + l_50;
}
const float l_51 = l_44 - l_mut_45;
const float l_52 = l_51 * l_39;
const uint32 l_53 = l_mut_21 * l_0;
const uint32 l_54 = l_53 + blockIdx.y;
const uint32 l_55 = l_54 * uint32(16384);
l_mut_45 = float(0.0);

for (uint32 l_mut_56 = uint32(0); l_mut_56 < uint32(128); ++l_mut_56) {
const float l_57 = l_arr_15[l_mut_56];
const float l_58 = shared_memory_13[l_mut_56];
const float l_59 = l_58 * l_52;
const float l_60 = l_57 + l_59;
l_arr_15[l_mut_56] = l_60;
const float l_61 = shared_memory_14[l_mut_56];
const float l_62 = l_60 * l_61;
l_mut_45 = l_mut_45 + l_62;
const uint32 l_63 = l_mut_56 * uint32(128);
const uint32 l_64 = l_55 + l_63;
const uint32 l_65 = l_64 + l_3;
buffer_7[l_65] = l_60;
}
const uint32 l_66 = l_mut_21 * uint32(128);
const uint32 l_67 = l_10 + l_66;
const uint32 l_68 = l_67 + l_3;
const __hip_bfloat16 l_69 = __hip_bfloat16(l_mut_45);
buffer_6[l_68] = l_69;
__syncthreads();

}

for (uint32 l_mut_70 = uint32(0); l_mut_70 < uint32(128); ++l_mut_70) {
const uint32 l_71 = l_mut_70 * uint32(128);
const uint32 l_72 = l_12 + l_71;
const uint32 l_73 = l_72 + l_3;
const float l_74 = l_arr_15[l_mut_70];
buffer_5[l_73] = l_74;
}

}
