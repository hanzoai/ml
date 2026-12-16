#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
typedef unsigned int uint;
typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int uint32;
typedef unsigned long long int uint64;
typedef signed char int8;
typedef signed short int16;
typedef signed int int32;
typedef signed long long int int64;

struct __align__(4) __half_2 {
    __half i_0;
    __half i_1;
};

struct __align__(8) __hip_bfloat16_4 {
    __hip_bfloat16 i_0;
    __hip_bfloat16 i_1;
    __hip_bfloat16 i_2;
    __hip_bfloat16 i_3;
};

struct info_st {
    uint32 static_meta[8];
};

typedef __bf16 bhalf8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bhalf16_t __attribute__((ext_vector_type(16)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));

// Fill the fragment.
__device__ void wmma_fill_float_c_16x16x16_(float8_t& frag, float value) {
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
      frag[i] = value;
    }
}
        
// Load the fragment.
__device__ void wmma_load___half_b_16x16x16_col_(half16_t& frag, const __half* value_ptr, const uint stride) {
    uint wmmaLane = uint(threadIdx.x % 16);

    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
      const uint index = i + wmmaLane * stride;
      frag[i * 1] = value_ptr[index];
    }
}
        
// Load the fragment.
__device__ void wmma_load___half_a_16x16x16_row_(half16_t& frag, const __half* value_ptr, const uint stride) {
    uint wmmaLane = uint(threadIdx.x % 16);

    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
      const uint index = i + wmmaLane * stride;
      frag[i * 1] = value_ptr[index];
    }
}
        
// Execute wmma.
__device__ void wmma_execute_16x16x16___half_float(const half16_t& frag_a, const half16_t& frag_b, const float8_t& frag_c, float8_t& frag_d) {
    frag_d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(frag_a, frag_b, frag_c);
}
        
// Store the fragment.
__device__ void wmma_store_float_c_16x16x16__row(float8_t& frag, float* output_ptr, uint stride) {
    uint wmmaLane = uint(threadIdx.x % 16);

    #pragma unroll
    for (uint elemIdx = 0; elemIdx < uint(8); ++elemIdx) {
      const uint rowIdx = elemIdx * uint(2) + (threadIdx.x % uint(32)) / uint(16);
      output_ptr[wmmaLane + rowIdx * stride] = frag[elemIdx];
    }
}
        

extern "C" __global__ void __launch_bounds__(128) matmul_pq2_0_gguf_f_(
    const uint32* __restrict__ buffer_0, const __hip_bfloat16_4* __restrict__ buffer_1, __hip_bfloat16* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 512, 2048 bytes
float *shared_memory_53 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 1280, 2560 bytes
__half *shared_memory_56 = reinterpret_cast<__half*>(&dynamic_shared_mem[2048]);
// Shared array size: 2560, 5120 bytes
__half *shared_memory_57 = reinterpret_cast<__half*>(&dynamic_shared_mem[4608]);
__half l_arr_54[8];

__half l_arr_55[16];

float8_t frag_acc_63;
float8_t frag_acc_64;
uint32 l_mut_7;
uint32 l_mut_9;
uint32 l_mut_16;
uint32 l_mut_38;
__half l_mut_67;
uint32 l_mut_68;
const uint32 l_0 = threadIdxGlobal / uint32(32);
const uint32 l_1 = l_0 / uint32(2);
const uint32 l_2 = l_0 % uint32(2);
const uint32 l_3 = buffer_3[uint32(0)];
const uint32 l_4 = buffer_3[uint32(1)];
const uint32 l_5 = buffer_3[uint32(2)];
const uint32 l_6 = blockIdx.x * uint32(32);
l_mut_7 = l_6;
const uint32 l_8 = blockIdx.y * uint32(64);
l_mut_9 = l_8;
const uint32 l_10 = blockIdx.y * gridDim.x;
const uint32 l_11 = l_10 + blockIdx.x;
const uint32 l_12 = uint32(8) * gridDim.y;
const uint32 l_13 = l_11 / l_12;
const uint32 l_14 = l_13 * uint32(8);
const uint32 l_15 = gridDim.x - l_14;
l_mut_16 = l_15;
const bool l_17 = l_mut_16 > uint32(8);
if (l_17) {
l_mut_16 = uint32(8);
}
const uint32 l_18 = l_11 % l_12;
const uint32 l_19 = l_18 % l_mut_16;
const uint32 l_20 = l_14 + l_19;
const uint32 l_21 = l_20 * uint32(32);
l_mut_7 = l_21;
const uint32 l_22 = l_18 / l_mut_16;
const uint32 l_23 = l_22 * uint32(64);
l_mut_9 = l_23;
const uint32 l_24 = l_5 / uint32(128);
const uint32 l_25 = l_5 / uint32(4);
const uint32 l_26 = threadIdxGlobal % uint32(4);
const uint32 l_27 = l_26 * uint32(8);
const uint32 l_28 = threadIdxGlobal / uint32(4);
const uint32 l_29 = l_mut_7 + l_28;
const bool l_30 = l_29 < l_3;
if (l_30) {
const uint32 l_31 = l_mut_7 + l_28;
l_mut_16 = l_31;
} else {
const uint32 l_32 = l_3 - uint32(1);
l_mut_16 = l_32;
}
const uint32 l_33 = l_mut_7 + uint32(32);
const uint32 l_34 = l_33 + l_28;
const bool l_35 = l_34 < l_3;
if (l_35) {
const uint32 l_36 = l_mut_7 + uint32(32);
const uint32 l_37 = l_36 + l_28;
l_mut_38 = l_37;
} else {
const uint32 l_39 = l_3 - uint32(1);
l_mut_38 = l_39;
}
const uint32 l_40 = l_mut_16 * l_25;
const uint32 l_41 = l_26 * uint32(2);
const uint32 l_42 = l_40 + l_41;
const uint32 l_43 = l_mut_38 * l_25;
const uint32 l_44 = l_26 * uint32(2);
const uint32 l_45 = l_43 + l_44;
const uint32 l_46 = threadIdxGlobal / uint32(2);
const uint32 l_47 = threadIdxGlobal % uint32(2);
const uint32 l_48 = l_mut_9 + l_46;
const bool l_49 = l_48 < l_4;
if (l_49) {
const uint32 l_50 = l_mut_9 + l_46;
l_mut_38 = l_50;
} else {
const uint32 l_51 = l_4 - uint32(1);
l_mut_38 = l_51;
}
const uint32 l_52 = l_mut_38 * l_24;
const uint32 l_58 = l_28 * uint32(40);
const uint32 l_59 = l_58 + l_27;
const uint32 l_60 = l_46 * uint32(40);
const uint32 l_61 = l_47 * uint32(16);
const uint32 l_62 = l_60 + l_61;
wmma_fill_float_c_16x16x16_(frag_acc_63, float(0.0));
wmma_fill_float_c_16x16x16_(frag_acc_64, float(0.0));

for (uint32 l_mut_65 = uint32(0); l_mut_65 < l_24; ++l_mut_65) {
const __half l_66 = __half(float(0.0));
l_mut_67 = l_66;
l_mut_38 = uint32(0);
l_mut_16 = uint32(0);
l_mut_68 = uint32(0);
const bool l_69 = threadIdxGlobal < uint32(128);
const bool l_70 = bool(true) || l_69;
if (l_70) {
const uint32 l_71 = l_52 + l_mut_65;
const uint32 l_72 = l_71 / uint32(2);
const uint32 l_73 = l_71 % uint32(2);
const uint32 l_74 = uint32(17) * l_72;
const uint32 l_75 = uint32(8) * l_73;
const uint32 l_76 = l_74 + l_75;
const uint32 l_77 = buffer_0[l_76];
const uint32 l_78 = uint32(16) * l_73;
const uint32 l_79 = l_77 >> l_78;
const uint32 l_80 = l_79 & uint32(65535);
const __half_2 l_81 = reinterpret_cast<__half_2 const&>(l_80);
const __half l_82 = l_81.i_0;
l_mut_67 = l_82;
const uint32 l_83 = uint32(17) * l_72;
const uint32 l_84 = uint32(9) * l_73;
const uint32 l_85 = l_83 + l_84;
l_mut_38 = l_85;
const uint32 l_86 = uint32(1) - l_73;
const uint32 l_87 = uint32(16) * l_86;
l_mut_16 = l_87;
const uint32 l_88 = uint32(1) - l_73;
l_mut_68 = l_88;
}

for (uint32 l_mut_89 = uint32(0); l_mut_89 < uint32(4); ++l_mut_89) {
half16_t frag_b_266;
half16_t frag_b_272;
half16_t frag_a_278;
half16_t frag_b_284;
half16_t frag_b_290;
half16_t frag_a_296;
const uint32 l_90 = l_mut_65 * uint32(4);
const uint32 l_91 = l_90 + l_mut_89;
const uint32 l_92 = l_91 * uint32(8);
const uint32 l_93 = uint32(2) * l_mut_89;
const uint32 l_94 = l_93 + l_47;
const uint32 l_95 = l_42 + l_92;
const __hip_bfloat16_4 l_96 = buffer_1[l_95];
const uint32 l_97 = l_95 + uint32(1);
const __hip_bfloat16_4 l_98 = buffer_1[l_97];
const __hip_bfloat16 l_99 = l_96.i_0;
const float l_100 = float(l_99);
const __half l_101 = __half(l_100);
l_arr_54[uint32(0)] = l_101;
const __hip_bfloat16 l_102 = l_98.i_0;
const float l_103 = float(l_102);
const __half l_104 = __half(l_103);
l_arr_54[uint32(4)] = l_104;
const __hip_bfloat16 l_105 = l_96.i_1;
const float l_106 = float(l_105);
const __half l_107 = __half(l_106);
l_arr_54[uint32(1)] = l_107;
const __hip_bfloat16 l_108 = l_98.i_1;
const float l_109 = float(l_108);
const __half l_110 = __half(l_109);
l_arr_54[uint32(5)] = l_110;
const __hip_bfloat16 l_111 = l_96.i_2;
const float l_112 = float(l_111);
const __half l_113 = __half(l_112);
l_arr_54[uint32(2)] = l_113;
const __hip_bfloat16 l_114 = l_98.i_2;
const float l_115 = float(l_114);
const __half l_116 = __half(l_115);
l_arr_54[uint32(6)] = l_116;
const __hip_bfloat16 l_117 = l_96.i_3;
const float l_118 = float(l_117);
const __half l_119 = __half(l_118);
l_arr_54[uint32(3)] = l_119;
const __hip_bfloat16 l_120 = l_98.i_3;
const float l_121 = float(l_120);
const __half l_122 = __half(l_121);
l_arr_54[uint32(7)] = l_122;
const uint32 l_123 = l_mut_38 + l_94;
const uint32 l_124 = buffer_0[l_123];
const uint32 l_125 = l_mut_38 + l_94;
const uint32 l_126 = l_125 + l_mut_68;
const uint32 l_127 = buffer_0[l_126];
const uint32 l_128 = l_124 >> l_mut_16;
const uint32 l_129 = l_127 << uint32(15);
const uint32 l_130 = uint32(17) - l_mut_16;
const uint32 l_131 = l_129 << l_130;
const uint32 l_132 = l_128 | l_131;
const uint32 l_133 = l_132 >> uint32(0);
const uint32 l_134 = l_133 & uint32(3);
const __half l_135 = __half(l_134);
const __half l_136 = l_135 * l_mut_67;
const __half l_137 = l_136 - l_mut_67;
l_arr_55[uint32(0)] = l_137;
const uint32 l_138 = l_132 >> uint32(2);
const uint32 l_139 = l_138 & uint32(3);
const __half l_140 = __half(l_139);
const __half l_141 = l_140 * l_mut_67;
const __half l_142 = l_141 - l_mut_67;
l_arr_55[uint32(1)] = l_142;
const uint32 l_143 = l_132 >> uint32(4);
const uint32 l_144 = l_143 & uint32(3);
const __half l_145 = __half(l_144);
const __half l_146 = l_145 * l_mut_67;
const __half l_147 = l_146 - l_mut_67;
l_arr_55[uint32(2)] = l_147;
const uint32 l_148 = l_132 >> uint32(6);
const uint32 l_149 = l_148 & uint32(3);
const __half l_150 = __half(l_149);
const __half l_151 = l_150 * l_mut_67;
const __half l_152 = l_151 - l_mut_67;
l_arr_55[uint32(3)] = l_152;
const uint32 l_153 = l_132 >> uint32(8);
const uint32 l_154 = l_153 & uint32(3);
const __half l_155 = __half(l_154);
const __half l_156 = l_155 * l_mut_67;
const __half l_157 = l_156 - l_mut_67;
l_arr_55[uint32(4)] = l_157;
const uint32 l_158 = l_132 >> uint32(10);
const uint32 l_159 = l_158 & uint32(3);
const __half l_160 = __half(l_159);
const __half l_161 = l_160 * l_mut_67;
const __half l_162 = l_161 - l_mut_67;
l_arr_55[uint32(5)] = l_162;
const uint32 l_163 = l_132 >> uint32(12);
const uint32 l_164 = l_163 & uint32(3);
const __half l_165 = __half(l_164);
const __half l_166 = l_165 * l_mut_67;
const __half l_167 = l_166 - l_mut_67;
l_arr_55[uint32(6)] = l_167;
const uint32 l_168 = l_132 >> uint32(14);
const uint32 l_169 = l_168 & uint32(3);
const __half l_170 = __half(l_169);
const __half l_171 = l_170 * l_mut_67;
const __half l_172 = l_171 - l_mut_67;
l_arr_55[uint32(7)] = l_172;
const uint32 l_173 = l_132 >> uint32(16);
const uint32 l_174 = l_173 & uint32(3);
const __half l_175 = __half(l_174);
const __half l_176 = l_175 * l_mut_67;
const __half l_177 = l_176 - l_mut_67;
l_arr_55[uint32(8)] = l_177;
const uint32 l_178 = l_132 >> uint32(18);
const uint32 l_179 = l_178 & uint32(3);
const __half l_180 = __half(l_179);
const __half l_181 = l_180 * l_mut_67;
const __half l_182 = l_181 - l_mut_67;
l_arr_55[uint32(9)] = l_182;
const uint32 l_183 = l_132 >> uint32(20);
const uint32 l_184 = l_183 & uint32(3);
const __half l_185 = __half(l_184);
const __half l_186 = l_185 * l_mut_67;
const __half l_187 = l_186 - l_mut_67;
l_arr_55[uint32(10)] = l_187;
const uint32 l_188 = l_132 >> uint32(22);
const uint32 l_189 = l_188 & uint32(3);
const __half l_190 = __half(l_189);
const __half l_191 = l_190 * l_mut_67;
const __half l_192 = l_191 - l_mut_67;
l_arr_55[uint32(11)] = l_192;
const uint32 l_193 = l_132 >> uint32(24);
const uint32 l_194 = l_193 & uint32(3);
const __half l_195 = __half(l_194);
const __half l_196 = l_195 * l_mut_67;
const __half l_197 = l_196 - l_mut_67;
l_arr_55[uint32(12)] = l_197;
const uint32 l_198 = l_132 >> uint32(26);
const uint32 l_199 = l_198 & uint32(3);
const __half l_200 = __half(l_199);
const __half l_201 = l_200 * l_mut_67;
const __half l_202 = l_201 - l_mut_67;
l_arr_55[uint32(13)] = l_202;
const uint32 l_203 = l_132 >> uint32(28);
const uint32 l_204 = l_203 & uint32(3);
const __half l_205 = __half(l_204);
const __half l_206 = l_205 * l_mut_67;
const __half l_207 = l_206 - l_mut_67;
l_arr_55[uint32(14)] = l_207;
const uint32 l_208 = l_132 >> uint32(30);
const uint32 l_209 = l_208 & uint32(3);
const __half l_210 = __half(l_209);
const __half l_211 = l_210 * l_mut_67;
const __half l_212 = l_211 - l_mut_67;
l_arr_55[uint32(15)] = l_212;
__syncthreads();

const uint32 l_213 = l_59 + uint32(0);
const __half l_214 = l_arr_54[uint32(0)];
shared_memory_56[l_213] = l_214;
const uint32 l_215 = l_59 + uint32(1);
const __half l_216 = l_arr_54[uint32(1)];
shared_memory_56[l_215] = l_216;
const uint32 l_217 = l_59 + uint32(2);
const __half l_218 = l_arr_54[uint32(2)];
shared_memory_56[l_217] = l_218;
const uint32 l_219 = l_59 + uint32(3);
const __half l_220 = l_arr_54[uint32(3)];
shared_memory_56[l_219] = l_220;
const uint32 l_221 = l_59 + uint32(4);
const __half l_222 = l_arr_54[uint32(4)];
shared_memory_56[l_221] = l_222;
const uint32 l_223 = l_59 + uint32(5);
const __half l_224 = l_arr_54[uint32(5)];
shared_memory_56[l_223] = l_224;
const uint32 l_225 = l_59 + uint32(6);
const __half l_226 = l_arr_54[uint32(6)];
shared_memory_56[l_225] = l_226;
const uint32 l_227 = l_59 + uint32(7);
const __half l_228 = l_arr_54[uint32(7)];
shared_memory_56[l_227] = l_228;
const uint32 l_229 = l_62 + uint32(0);
const __half l_230 = l_arr_55[uint32(0)];
shared_memory_57[l_229] = l_230;
const uint32 l_231 = l_62 + uint32(1);
const __half l_232 = l_arr_55[uint32(1)];
shared_memory_57[l_231] = l_232;
const uint32 l_233 = l_62 + uint32(2);
const __half l_234 = l_arr_55[uint32(2)];
shared_memory_57[l_233] = l_234;
const uint32 l_235 = l_62 + uint32(3);
const __half l_236 = l_arr_55[uint32(3)];
shared_memory_57[l_235] = l_236;
const uint32 l_237 = l_62 + uint32(4);
const __half l_238 = l_arr_55[uint32(4)];
shared_memory_57[l_237] = l_238;
const uint32 l_239 = l_62 + uint32(5);
const __half l_240 = l_arr_55[uint32(5)];
shared_memory_57[l_239] = l_240;
const uint32 l_241 = l_62 + uint32(6);
const __half l_242 = l_arr_55[uint32(6)];
shared_memory_57[l_241] = l_242;
const uint32 l_243 = l_62 + uint32(7);
const __half l_244 = l_arr_55[uint32(7)];
shared_memory_57[l_243] = l_244;
const uint32 l_245 = l_62 + uint32(8);
const __half l_246 = l_arr_55[uint32(8)];
shared_memory_57[l_245] = l_246;
const uint32 l_247 = l_62 + uint32(9);
const __half l_248 = l_arr_55[uint32(9)];
shared_memory_57[l_247] = l_248;
const uint32 l_249 = l_62 + uint32(10);
const __half l_250 = l_arr_55[uint32(10)];
shared_memory_57[l_249] = l_250;
const uint32 l_251 = l_62 + uint32(11);
const __half l_252 = l_arr_55[uint32(11)];
shared_memory_57[l_251] = l_252;
const uint32 l_253 = l_62 + uint32(12);
const __half l_254 = l_arr_55[uint32(12)];
shared_memory_57[l_253] = l_254;
const uint32 l_255 = l_62 + uint32(13);
const __half l_256 = l_arr_55[uint32(13)];
shared_memory_57[l_255] = l_256;
const uint32 l_257 = l_62 + uint32(14);
const __half l_258 = l_arr_55[uint32(14)];
shared_memory_57[l_257] = l_258;
const uint32 l_259 = l_62 + uint32(15);
const __half l_260 = l_arr_55[uint32(15)];
shared_memory_57[l_259] = l_260;
__syncthreads();

const uint32 l_261 = l_2 * uint32(32);
const uint32 l_262 = l_261 + uint32(0);
const uint32 l_263 = l_262 * uint32(40);
const uint32 l_264 = l_263 + uint32(0);
const uint32 l_265 = uint32(2560) - l_264;
__half *_tmp_0 = shared_memory_57 + l_264;
wmma_load___half_b_16x16x16_col_(frag_b_266, _tmp_0, uint32(40));
const uint32 l_267 = l_2 * uint32(32);
const uint32 l_268 = l_267 + uint32(16);
const uint32 l_269 = l_268 * uint32(40);
const uint32 l_270 = l_269 + uint32(0);
const uint32 l_271 = uint32(2560) - l_270;
__half *_tmp_1 = shared_memory_57 + l_270;
wmma_load___half_b_16x16x16_col_(frag_b_272, _tmp_1, uint32(40));
const uint32 l_273 = l_1 * uint32(16);
const uint32 l_274 = l_273 + uint32(0);
const uint32 l_275 = l_274 * uint32(40);
const uint32 l_276 = l_275 + uint32(0);
const uint32 l_277 = uint32(1280) - l_276;
__half *_tmp_2 = shared_memory_56 + l_276;
wmma_load___half_a_16x16x16_row_(frag_a_278, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_278, frag_b_266, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_278, frag_b_272, frag_acc_64, frag_acc_64);
const uint32 l_279 = l_2 * uint32(32);
const uint32 l_280 = l_279 + uint32(0);
const uint32 l_281 = l_280 * uint32(40);
const uint32 l_282 = l_281 + uint32(16);
const uint32 l_283 = uint32(2560) - l_282;
__half *_tmp_3 = shared_memory_57 + l_282;
wmma_load___half_b_16x16x16_col_(frag_b_284, _tmp_3, uint32(40));
const uint32 l_285 = l_2 * uint32(32);
const uint32 l_286 = l_285 + uint32(16);
const uint32 l_287 = l_286 * uint32(40);
const uint32 l_288 = l_287 + uint32(16);
const uint32 l_289 = uint32(2560) - l_288;
__half *_tmp_4 = shared_memory_57 + l_288;
wmma_load___half_b_16x16x16_col_(frag_b_290, _tmp_4, uint32(40));
const uint32 l_291 = l_1 * uint32(16);
const uint32 l_292 = l_291 + uint32(0);
const uint32 l_293 = l_292 * uint32(40);
const uint32 l_294 = l_293 + uint32(16);
const uint32 l_295 = uint32(1280) - l_294;
__half *_tmp_5 = shared_memory_56 + l_294;
wmma_load___half_a_16x16x16_row_(frag_a_296, _tmp_5, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_296, frag_b_284, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_296, frag_b_290, frag_acc_64, frag_acc_64);
}
}
const bool l_297 = l_0 == uint32(0);
if (l_297) {
float *_tmp_6 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_6, uint32(32));
float *_tmp_7 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_7, uint32(32));
}
const uint32 l_298 = l_mut_7 + uint32(0);
const uint32 l_299 = l_298 + uint32(0);
const uint32 l_300 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_301 = threadIdxGlobal + uint32(0);
const uint32 l_302 = l_301 / uint32(32);
const uint32 l_303 = l_299 + l_302;
const uint32 l_304 = l_301 % uint32(32);
const uint32 l_305 = l_300 + l_304;
const bool l_306 = l_303 < l_3;
const bool l_307 = l_305 < l_4;
const bool l_308 = l_306 && l_307;
if (l_308) {
const uint32 l_309 = l_303 * l_4;
const uint32 l_310 = l_309 + l_305;
const float l_311 = shared_memory_53[l_301];
const __hip_bfloat16 l_312 = __hip_bfloat16(l_311);
buffer_2[l_310] = l_312;
}
const uint32 l_313 = threadIdxGlobal + uint32(128);
const uint32 l_314 = l_313 / uint32(32);
const uint32 l_315 = l_299 + l_314;
const uint32 l_316 = l_313 % uint32(32);
const uint32 l_317 = l_300 + l_316;
const bool l_318 = l_315 < l_3;
const bool l_319 = l_317 < l_4;
const bool l_320 = l_318 && l_319;
if (l_320) {
const uint32 l_321 = l_315 * l_4;
const uint32 l_322 = l_321 + l_317;
const float l_323 = shared_memory_53[l_313];
const __hip_bfloat16 l_324 = __hip_bfloat16(l_323);
buffer_2[l_322] = l_324;
}
const uint32 l_325 = threadIdxGlobal + uint32(256);
const uint32 l_326 = l_325 / uint32(32);
const uint32 l_327 = l_299 + l_326;
const uint32 l_328 = l_325 % uint32(32);
const uint32 l_329 = l_300 + l_328;
const bool l_330 = l_327 < l_3;
const bool l_331 = l_329 < l_4;
const bool l_332 = l_330 && l_331;
if (l_332) {
const uint32 l_333 = l_327 * l_4;
const uint32 l_334 = l_333 + l_329;
const float l_335 = shared_memory_53[l_325];
const __hip_bfloat16 l_336 = __hip_bfloat16(l_335);
buffer_2[l_334] = l_336;
}
const uint32 l_337 = threadIdxGlobal + uint32(384);
const uint32 l_338 = l_337 / uint32(32);
const uint32 l_339 = l_299 + l_338;
const uint32 l_340 = l_337 % uint32(32);
const uint32 l_341 = l_300 + l_340;
const bool l_342 = l_339 < l_3;
const bool l_343 = l_341 < l_4;
const bool l_344 = l_342 && l_343;
if (l_344) {
const uint32 l_345 = l_339 * l_4;
const uint32 l_346 = l_345 + l_341;
const float l_347 = shared_memory_53[l_337];
const __hip_bfloat16 l_348 = __hip_bfloat16(l_347);
buffer_2[l_346] = l_348;
}
__syncthreads();

const bool l_349 = l_0 == uint32(1);
if (l_349) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_350 = l_mut_7 + uint32(0);
const uint32 l_351 = l_350 + uint32(0);
const uint32 l_352 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_353 = threadIdxGlobal + uint32(0);
const uint32 l_354 = l_353 / uint32(32);
const uint32 l_355 = l_351 + l_354;
const uint32 l_356 = l_353 % uint32(32);
const uint32 l_357 = l_352 + l_356;
const bool l_358 = l_355 < l_3;
const bool l_359 = l_357 < l_4;
const bool l_360 = l_358 && l_359;
if (l_360) {
const uint32 l_361 = l_355 * l_4;
const uint32 l_362 = l_361 + l_357;
const float l_363 = shared_memory_53[l_353];
const __hip_bfloat16 l_364 = __hip_bfloat16(l_363);
buffer_2[l_362] = l_364;
}
const uint32 l_365 = threadIdxGlobal + uint32(128);
const uint32 l_366 = l_365 / uint32(32);
const uint32 l_367 = l_351 + l_366;
const uint32 l_368 = l_365 % uint32(32);
const uint32 l_369 = l_352 + l_368;
const bool l_370 = l_367 < l_3;
const bool l_371 = l_369 < l_4;
const bool l_372 = l_370 && l_371;
if (l_372) {
const uint32 l_373 = l_367 * l_4;
const uint32 l_374 = l_373 + l_369;
const float l_375 = shared_memory_53[l_365];
const __hip_bfloat16 l_376 = __hip_bfloat16(l_375);
buffer_2[l_374] = l_376;
}
const uint32 l_377 = threadIdxGlobal + uint32(256);
const uint32 l_378 = l_377 / uint32(32);
const uint32 l_379 = l_351 + l_378;
const uint32 l_380 = l_377 % uint32(32);
const uint32 l_381 = l_352 + l_380;
const bool l_382 = l_379 < l_3;
const bool l_383 = l_381 < l_4;
const bool l_384 = l_382 && l_383;
if (l_384) {
const uint32 l_385 = l_379 * l_4;
const uint32 l_386 = l_385 + l_381;
const float l_387 = shared_memory_53[l_377];
const __hip_bfloat16 l_388 = __hip_bfloat16(l_387);
buffer_2[l_386] = l_388;
}
const uint32 l_389 = threadIdxGlobal + uint32(384);
const uint32 l_390 = l_389 / uint32(32);
const uint32 l_391 = l_351 + l_390;
const uint32 l_392 = l_389 % uint32(32);
const uint32 l_393 = l_352 + l_392;
const bool l_394 = l_391 < l_3;
const bool l_395 = l_393 < l_4;
const bool l_396 = l_394 && l_395;
if (l_396) {
const uint32 l_397 = l_391 * l_4;
const uint32 l_398 = l_397 + l_393;
const float l_399 = shared_memory_53[l_389];
const __hip_bfloat16 l_400 = __hip_bfloat16(l_399);
buffer_2[l_398] = l_400;
}
__syncthreads();

const bool l_401 = l_0 == uint32(2);
if (l_401) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_11, uint32(32));
}
const uint32 l_402 = l_mut_7 + uint32(16);
const uint32 l_403 = l_402 + uint32(0);
const uint32 l_404 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_405 = threadIdxGlobal + uint32(0);
const uint32 l_406 = l_405 / uint32(32);
const uint32 l_407 = l_403 + l_406;
const uint32 l_408 = l_405 % uint32(32);
const uint32 l_409 = l_404 + l_408;
const bool l_410 = l_407 < l_3;
const bool l_411 = l_409 < l_4;
const bool l_412 = l_410 && l_411;
if (l_412) {
const uint32 l_413 = l_407 * l_4;
const uint32 l_414 = l_413 + l_409;
const float l_415 = shared_memory_53[l_405];
const __hip_bfloat16 l_416 = __hip_bfloat16(l_415);
buffer_2[l_414] = l_416;
}
const uint32 l_417 = threadIdxGlobal + uint32(128);
const uint32 l_418 = l_417 / uint32(32);
const uint32 l_419 = l_403 + l_418;
const uint32 l_420 = l_417 % uint32(32);
const uint32 l_421 = l_404 + l_420;
const bool l_422 = l_419 < l_3;
const bool l_423 = l_421 < l_4;
const bool l_424 = l_422 && l_423;
if (l_424) {
const uint32 l_425 = l_419 * l_4;
const uint32 l_426 = l_425 + l_421;
const float l_427 = shared_memory_53[l_417];
const __hip_bfloat16 l_428 = __hip_bfloat16(l_427);
buffer_2[l_426] = l_428;
}
const uint32 l_429 = threadIdxGlobal + uint32(256);
const uint32 l_430 = l_429 / uint32(32);
const uint32 l_431 = l_403 + l_430;
const uint32 l_432 = l_429 % uint32(32);
const uint32 l_433 = l_404 + l_432;
const bool l_434 = l_431 < l_3;
const bool l_435 = l_433 < l_4;
const bool l_436 = l_434 && l_435;
if (l_436) {
const uint32 l_437 = l_431 * l_4;
const uint32 l_438 = l_437 + l_433;
const float l_439 = shared_memory_53[l_429];
const __hip_bfloat16 l_440 = __hip_bfloat16(l_439);
buffer_2[l_438] = l_440;
}
const uint32 l_441 = threadIdxGlobal + uint32(384);
const uint32 l_442 = l_441 / uint32(32);
const uint32 l_443 = l_403 + l_442;
const uint32 l_444 = l_441 % uint32(32);
const uint32 l_445 = l_404 + l_444;
const bool l_446 = l_443 < l_3;
const bool l_447 = l_445 < l_4;
const bool l_448 = l_446 && l_447;
if (l_448) {
const uint32 l_449 = l_443 * l_4;
const uint32 l_450 = l_449 + l_445;
const float l_451 = shared_memory_53[l_441];
const __hip_bfloat16 l_452 = __hip_bfloat16(l_451);
buffer_2[l_450] = l_452;
}
__syncthreads();

const bool l_453 = l_0 == uint32(3);
if (l_453) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_454 = l_mut_7 + uint32(16);
const uint32 l_455 = l_454 + uint32(0);
const uint32 l_456 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_457 = threadIdxGlobal + uint32(0);
const uint32 l_458 = l_457 / uint32(32);
const uint32 l_459 = l_455 + l_458;
const uint32 l_460 = l_457 % uint32(32);
const uint32 l_461 = l_456 + l_460;
const bool l_462 = l_459 < l_3;
const bool l_463 = l_461 < l_4;
const bool l_464 = l_462 && l_463;
if (l_464) {
const uint32 l_465 = l_459 * l_4;
const uint32 l_466 = l_465 + l_461;
const float l_467 = shared_memory_53[l_457];
const __hip_bfloat16 l_468 = __hip_bfloat16(l_467);
buffer_2[l_466] = l_468;
}
const uint32 l_469 = threadIdxGlobal + uint32(128);
const uint32 l_470 = l_469 / uint32(32);
const uint32 l_471 = l_455 + l_470;
const uint32 l_472 = l_469 % uint32(32);
const uint32 l_473 = l_456 + l_472;
const bool l_474 = l_471 < l_3;
const bool l_475 = l_473 < l_4;
const bool l_476 = l_474 && l_475;
if (l_476) {
const uint32 l_477 = l_471 * l_4;
const uint32 l_478 = l_477 + l_473;
const float l_479 = shared_memory_53[l_469];
const __hip_bfloat16 l_480 = __hip_bfloat16(l_479);
buffer_2[l_478] = l_480;
}
const uint32 l_481 = threadIdxGlobal + uint32(256);
const uint32 l_482 = l_481 / uint32(32);
const uint32 l_483 = l_455 + l_482;
const uint32 l_484 = l_481 % uint32(32);
const uint32 l_485 = l_456 + l_484;
const bool l_486 = l_483 < l_3;
const bool l_487 = l_485 < l_4;
const bool l_488 = l_486 && l_487;
if (l_488) {
const uint32 l_489 = l_483 * l_4;
const uint32 l_490 = l_489 + l_485;
const float l_491 = shared_memory_53[l_481];
const __hip_bfloat16 l_492 = __hip_bfloat16(l_491);
buffer_2[l_490] = l_492;
}
const uint32 l_493 = threadIdxGlobal + uint32(384);
const uint32 l_494 = l_493 / uint32(32);
const uint32 l_495 = l_455 + l_494;
const uint32 l_496 = l_493 % uint32(32);
const uint32 l_497 = l_456 + l_496;
const bool l_498 = l_495 < l_3;
const bool l_499 = l_497 < l_4;
const bool l_500 = l_498 && l_499;
if (l_500) {
const uint32 l_501 = l_495 * l_4;
const uint32 l_502 = l_501 + l_497;
const float l_503 = shared_memory_53[l_493];
const __hip_bfloat16 l_504 = __hip_bfloat16(l_503);
buffer_2[l_502] = l_504;
}
__syncthreads();


}
