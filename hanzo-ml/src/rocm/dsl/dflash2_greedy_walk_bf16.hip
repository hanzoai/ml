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
    uint32 static_meta[14];
};


extern "C" __global__ void __launch_bounds__(256) dflash2_greedy_walk_f_(
    const float* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const __hip_bfloat16* __restrict__ buffer_3, const __hip_bfloat16* __restrict__ buffer_4, uint32* buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockDimGlobal = blockDim.x * blockDim.y * blockDim.z;
uint32 warpSizeChecked = min(warpSize, blockDim.x * blockDim.y * blockDim.z);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 4096, 16384 bytes
float *shared_memory_7 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 128, 512 bytes
float *shared_memory_8 = reinterpret_cast<float*>(&dynamic_shared_mem[16384]);
// Shared array size: 1, 4 bytes
uint32 *shared_memory_9 = reinterpret_cast<uint32*>(&dynamic_shared_mem[16896]);
uint32 l_mut_17;
uint32 l_mut_27;
float l_mut_36;
float l_mut_43;
uint32 l_mut_44;
bool l_mut_56;
const uint32 l_0 = buffer_6[uint32(0)];
const uint32 l_1 = buffer_6[uint32(1)];
const uint32 l_2 = buffer_6[uint32(2)];
const uint32 l_3 = buffer_6[uint32(3)];
const uint32 l_4 = threadIdxGlobal / warpSize;
const uint32 l_5 = threadIdxGlobal % warpSize;
const uint32 l_6 = blockDimGlobal / warpSize;
const bool l_10 = threadIdxGlobal == uint32(0);
if (l_10) {
shared_memory_9[uint32(0)] = l_0;
}
__syncthreads();


for (uint32 l_mut_11 = uint32(0); l_mut_11 < l_1; ++l_mut_11) {
const uint32 l_12 = shared_memory_9[uint32(0)];
const bool l_13 = l_12 == uint32(4294967295);
if (l_13) {
const bool l_14 = threadIdxGlobal == uint32(0);
if (l_14) {
buffer_5[l_mut_11] = uint32(4294967295);
}
__syncthreads();

} else {
const uint32 l_15 = l_12 * l_3;
const uint32 l_16 = l_mut_11 * l_3;
l_mut_17 = threadIdxGlobal;
while (true) {
const bool l_18 = l_mut_17 < l_3;
const bool l_19 = !l_18;
if (l_19) {
break;}
const uint32 l_20 = l_15 + l_mut_17;
const __hip_bfloat16 l_21 = buffer_3[l_20];
const float l_22 = float(l_21);
const uint32 l_23 = l_16 + l_mut_17;
const __hip_bfloat16 l_24 = buffer_2[l_23];
const float l_25 = float(l_24);
const float l_26 = l_22 * l_25;
shared_memory_7[l_mut_17] = l_26;
l_mut_17 = l_mut_17 + blockDimGlobal;
}
__syncthreads();

l_mut_27 = l_4;
while (true) {
const bool l_28 = l_mut_27 < l_2;
const bool l_29 = !l_28;
if (l_29) {
break;}
const uint32 l_30 = l_mut_11 * l_2;
const uint32 l_31 = l_30 + l_mut_27;
const uint32 l_32 = buffer_1[l_31];
const uint32 l_33 = l_mut_11 * l_2;
const uint32 l_34 = l_33 + l_mut_27;
const float l_35 = buffer_0[l_34];
l_mut_36 = float(-3.4028234663852886e38);
const bool l_37 = l_32 != uint32(4294967295);
const bool l_38 = l_35 == l_35;
const bool l_39 = l_37 && l_38;
const bool l_40 = l_35 > float(-3.4028234663852886e38);
const bool l_41 = l_39 && l_40;
if (l_41) {
const uint32 l_42 = l_32 * l_3;
l_mut_43 = float(0.0);
l_mut_44 = l_5;
while (true) {
const bool l_45 = l_mut_44 < l_3;
const bool l_46 = !l_45;
if (l_46) {
break;}
const float l_47 = shared_memory_7[l_mut_44];
const uint32 l_48 = l_42 + l_mut_44;
const __hip_bfloat16 l_49 = buffer_4[l_48];
const float l_50 = float(l_49);
const float l_51 = l_47 * l_50;
l_mut_43 = l_mut_43 + l_51;
l_mut_44 = l_mut_44 + warpSize;
}
auto plane_l_52 = [&]() -> float {
    float acc = l_mut_43;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_52 = plane_l_52();
l_mut_43 = l_52;
const float l_53 = l_35 + l_mut_43;
l_mut_36 = l_53;
}
const bool l_54 = l_5 == uint32(0);
if (l_54) {
shared_memory_8[l_mut_27] = l_mut_36;
}
l_mut_27 = l_mut_27 + l_6;
}
__syncthreads();

const bool l_55 = threadIdxGlobal == uint32(0);
if (l_55) {
l_mut_43 = float(-3.4028234663852886e38);
l_mut_44 = uint32(0);
l_mut_56 = bool(false);

for (uint32 l_mut_57 = uint32(0); l_mut_57 < l_2; ++l_mut_57) {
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
const uint32 l_70 = l_mut_11 * l_2;
const uint32 l_71 = l_70 + l_mut_44;
const uint32 l_72 = buffer_1[l_71];
shared_memory_9[uint32(0)] = l_72;
buffer_5[l_mut_11] = l_72;
} else {
shared_memory_9[uint32(0)] = uint32(4294967295);
buffer_5[l_mut_11] = uint32(4294967295);
}
}
__syncthreads();

}
}

}
