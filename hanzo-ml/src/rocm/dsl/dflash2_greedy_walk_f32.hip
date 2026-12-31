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
    uint32 static_meta[14];
};


extern "C" __global__ void __launch_bounds__(256) dflash2_greedy_walk_f_f32(
    const float* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, const float* __restrict__ buffer_4, uint32* buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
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
uint32 l_mut_25;
float l_mut_34;
float l_mut_41;
uint32 l_mut_42;
bool l_mut_53;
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
const float l_21 = buffer_3[l_20];
const uint32 l_22 = l_16 + l_mut_17;
const float l_23 = buffer_2[l_22];
const float l_24 = l_21 * l_23;
shared_memory_7[l_mut_17] = l_24;
l_mut_17 = l_mut_17 + blockDimGlobal;
}
__syncthreads();

l_mut_25 = l_4;
while (true) {
const bool l_26 = l_mut_25 < l_2;
const bool l_27 = !l_26;
if (l_27) {
break;}
const uint32 l_28 = l_mut_11 * l_2;
const uint32 l_29 = l_28 + l_mut_25;
const uint32 l_30 = buffer_1[l_29];
const uint32 l_31 = l_mut_11 * l_2;
const uint32 l_32 = l_31 + l_mut_25;
const float l_33 = buffer_0[l_32];
l_mut_34 = float(-3.4028234663852886e38);
const bool l_35 = l_30 != uint32(4294967295);
const bool l_36 = l_33 == l_33;
const bool l_37 = l_35 && l_36;
const bool l_38 = l_33 > float(-3.4028234663852886e38);
const bool l_39 = l_37 && l_38;
if (l_39) {
const uint32 l_40 = l_30 * l_3;
l_mut_41 = float(0.0);
l_mut_42 = l_5;
while (true) {
const bool l_43 = l_mut_42 < l_3;
const bool l_44 = !l_43;
if (l_44) {
break;}
const float l_45 = shared_memory_7[l_mut_42];
const uint32 l_46 = l_40 + l_mut_42;
const float l_47 = buffer_4[l_46];
const float l_48 = l_45 * l_47;
l_mut_41 = l_mut_41 + l_48;
l_mut_42 = l_mut_42 + warpSize;
}
auto plane_l_49 = [&]() -> float {
    float acc = l_mut_41;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_49 = plane_l_49();
l_mut_41 = l_49;
const float l_50 = l_33 + l_mut_41;
l_mut_34 = l_50;
}
const bool l_51 = l_5 == uint32(0);
if (l_51) {
shared_memory_8[l_mut_25] = l_mut_34;
}
l_mut_25 = l_mut_25 + l_6;
}
__syncthreads();

const bool l_52 = threadIdxGlobal == uint32(0);
if (l_52) {
l_mut_41 = float(-3.4028234663852886e38);
l_mut_42 = uint32(0);
l_mut_53 = bool(false);

for (uint32 l_mut_54 = uint32(0); l_mut_54 < l_2; ++l_mut_54) {
const float l_55 = shared_memory_8[l_mut_54];
const bool l_56 = l_55 == l_55;
const bool l_57 = l_55 > float(-3.4028234663852886e38);
const bool l_58 = l_56 && l_57;
const bool l_59 = !l_mut_53;
const bool l_60 = l_55 > l_mut_41;
const bool l_61 = l_59 || l_60;
const bool l_62 = l_55 == l_mut_41;
const bool l_63 = l_mut_54 < l_mut_42;
const bool l_64 = l_62 && l_63;
const bool l_65 = l_61 || l_64;
const bool l_66 = l_58 && l_65;
if (l_66) {
l_mut_41 = l_55;
l_mut_42 = l_mut_54;
l_mut_53 = bool(true);
}
}
if (l_mut_53) {
const uint32 l_67 = l_mut_11 * l_2;
const uint32 l_68 = l_67 + l_mut_42;
const uint32 l_69 = buffer_1[l_68];
shared_memory_9[uint32(0)] = l_69;
buffer_5[l_mut_11] = l_69;
} else {
shared_memory_9[uint32(0)] = uint32(4294967295);
buffer_5[l_mut_11] = uint32(4294967295);
}
}
__syncthreads();

}
}

}
