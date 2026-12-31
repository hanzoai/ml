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
    uint32 static_meta[8];
};


extern "C" __global__ void __launch_bounds__(256) mul_sigmoid_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, __hip_bfloat16* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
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

const uint32 l_0 = buffer_3[uint32(0)];
const bool l_1 = idxGlobal < l_0;
if (l_1) {
const __hip_bfloat16 l_2 = buffer_1[idxGlobal];
const float l_3 = float(l_2);
const float l_4 = -l_3;
const float l_5 = exp(l_4);
const float l_6 = float(1.0) + l_5;
const float l_7 = float(1.0) / l_6;
const __hip_bfloat16 l_8 = buffer_0[idxGlobal];
const float l_9 = float(l_8);
const float l_10 = l_9 * l_7;
const __hip_bfloat16 l_11 = __hip_bfloat16(l_10);
buffer_2[idxGlobal] = l_11;
}

}
