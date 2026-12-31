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
    uint32 static_meta[18];
};


extern "C" __global__ void __launch_bounds__(64) gdn_scan_trail_io_f_f32(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, const float* __restrict__ buffer_4, float* buffer_5, float* buffer_6, float* buffer_7, const uint32* __restrict__ buffer_8, const info_st* __restrict__ info_ptr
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
float l_mut_42;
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
const float l_28 = buffer_1[l_27];
shared_memory_13[l_mut_22] = l_28;
const uint32 l_29 = l_mut_21 * uint32(128);
const uint32 l_30 = l_8 + l_29;
const uint32 l_31 = l_30 + l_mut_22;
const float l_32 = buffer_0[l_31];
shared_memory_14[l_mut_22] = l_32;
l_mut_22 = l_mut_22 + uint32(64);
}
__syncthreads();

const uint32 l_33 = l_11 + l_mut_21;
const float l_34 = buffer_3[l_33];
const float l_35 = exp(l_34);
const uint32 l_36 = l_11 + l_mut_21;
const float l_37 = buffer_4[l_36];
const uint32 l_38 = l_mut_21 * uint32(128);
const uint32 l_39 = l_10 + l_38;
const uint32 l_40 = l_39 + l_3;
const float l_41 = buffer_2[l_40];
l_mut_42 = float(0.0);

for (uint32 l_mut_43 = uint32(0); l_mut_43 < uint32(128); ++l_mut_43) {
const float l_44 = l_arr_15[l_mut_43];
const float l_45 = l_44 * l_35;
l_arr_15[l_mut_43] = l_45;
const float l_46 = shared_memory_13[l_mut_43];
const float l_47 = l_45 * l_46;
l_mut_42 = l_mut_42 + l_47;
}
const float l_48 = l_41 - l_mut_42;
const float l_49 = l_48 * l_37;
const uint32 l_50 = l_mut_21 * l_0;
const uint32 l_51 = l_50 + blockIdx.y;
const uint32 l_52 = l_51 * uint32(16384);
l_mut_42 = float(0.0);

for (uint32 l_mut_53 = uint32(0); l_mut_53 < uint32(128); ++l_mut_53) {
const float l_54 = l_arr_15[l_mut_53];
const float l_55 = shared_memory_13[l_mut_53];
const float l_56 = l_55 * l_49;
const float l_57 = l_54 + l_56;
l_arr_15[l_mut_53] = l_57;
const float l_58 = shared_memory_14[l_mut_53];
const float l_59 = l_57 * l_58;
l_mut_42 = l_mut_42 + l_59;
const uint32 l_60 = l_mut_53 * uint32(128);
const uint32 l_61 = l_52 + l_60;
const uint32 l_62 = l_61 + l_3;
buffer_7[l_62] = l_57;
}
const uint32 l_63 = l_mut_21 * uint32(128);
const uint32 l_64 = l_10 + l_63;
const uint32 l_65 = l_64 + l_3;
buffer_6[l_65] = l_mut_42;
__syncthreads();

}

for (uint32 l_mut_66 = uint32(0); l_mut_66 < uint32(128); ++l_mut_66) {
const uint32 l_67 = l_mut_66 * uint32(128);
const uint32 l_68 = l_12 + l_67;
const uint32 l_69 = l_68 + l_3;
const float l_70 = l_arr_15[l_mut_66];
buffer_5[l_69] = l_70;
}

}
