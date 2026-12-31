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
    uint32 static_meta[10];
};


extern "C" __global__ void __launch_bounds__(256) moe_bin_count_prefix(
    const uint32* __restrict__ buffer_0, uint32* buffer_1, uint32* buffer_2, uint32* buffer_3, const uint32* __restrict__ buffer_4, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockDimGlobal = blockDim.x * blockDim.y * blockDim.z;
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 512, 2048 bytes
uint32 *shared_memory_2 = reinterpret_cast<uint32*>(&dynamic_shared_mem[0]);
uint32 l_mut_3;
uint32 l_mut_7;
uint32 l_mut_15;
const uint32 l_0 = buffer_4[uint32(0)];
const uint32 l_1 = buffer_4[uint32(1)];
l_mut_3 = threadIdxGlobal;
while (true) {
const bool l_4 = l_mut_3 < l_1;
const bool l_5 = !l_4;
if (l_5) {
break;}
uint32* l_6 = &shared_memory_2[l_mut_3];
uint32 _tmp_0 = atomicExch(l_6, uint32(0));
l_mut_3 = l_mut_3 + blockDimGlobal;
}
__syncthreads();

l_mut_7 = threadIdxGlobal;
while (true) {
const bool l_8 = l_mut_7 < l_0;
const bool l_9 = !l_8;
if (l_9) {
break;}
const uint32 l_10 = buffer_0[l_mut_7];
const bool l_11 = l_10 < l_1;
if (l_11) {
uint32* l_12 = &shared_memory_2[l_10];
const uint32 l_13 = atomicAdd(l_12, uint32(1));
}
l_mut_7 = l_mut_7 + blockDimGlobal;
}
__syncthreads();

const bool l_14 = threadIdxGlobal == uint32(0);
if (l_14) {
l_mut_15 = uint32(0);

for (uint32 l_mut_16 = uint32(0); l_mut_16 < l_1; ++l_mut_16) {
uint32* l_17 = &shared_memory_2[l_mut_16];
const uint32 l_18 = atomicAdd(l_17, uint32(0));
buffer_1[l_mut_16] = l_18;
buffer_2[l_mut_16] = l_mut_15;
buffer_3[l_mut_16] = l_mut_15;
l_mut_15 = l_mut_15 + l_18;
}
buffer_2[l_1] = l_mut_15;
}

}
