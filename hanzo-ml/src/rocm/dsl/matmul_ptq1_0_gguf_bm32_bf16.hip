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
        

extern "C" __global__ void __launch_bounds__(128) matmul_ptq1_0_gguf_f_(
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
uint32 l_mut_66;
uint32 l_mut_67;
uint32 l_mut_68;
uint32 l_mut_69;
uint32 l_mut_70;
__half l_mut_72;
uint32 l_mut_129;
uint32 l_mut_279;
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
l_mut_38 = uint32(0);
l_mut_16 = uint32(0);
l_mut_66 = uint32(0);
l_mut_67 = uint32(0);
l_mut_68 = uint32(0);
l_mut_69 = uint32(0);
l_mut_70 = uint32(0);
const __half l_71 = __half(float(0.0));
l_mut_72 = l_71;
const bool l_73 = threadIdxGlobal < uint32(128);
const bool l_74 = bool(true) || l_73;
if (l_74) {
const uint32 l_75 = l_52 + l_mut_65;
const uint32 l_76 = uint32(7) * l_75;
const uint32 l_77 = buffer_0[l_76];
l_mut_38 = l_77;
const uint32 l_78 = l_76 + uint32(1);
const uint32 l_79 = buffer_0[l_78];
l_mut_16 = l_79;
const uint32 l_80 = l_76 + uint32(2);
const uint32 l_81 = buffer_0[l_80];
l_mut_66 = l_81;
const uint32 l_82 = l_76 + uint32(3);
const uint32 l_83 = buffer_0[l_82];
l_mut_67 = l_83;
const uint32 l_84 = l_76 + uint32(4);
const uint32 l_85 = buffer_0[l_84];
l_mut_68 = l_85;
const uint32 l_86 = l_76 + uint32(5);
const uint32 l_87 = buffer_0[l_86];
l_mut_69 = l_87;
const uint32 l_88 = l_76 + uint32(6);
const uint32 l_89 = buffer_0[l_88];
l_mut_70 = l_89;
const uint32 l_90 = l_mut_70 >> uint32(16);
const uint32 l_91 = l_90 & uint32(65535);
const __half_2 l_92 = reinterpret_cast<__half_2 const&>(l_91);
const __half l_93 = l_92.i_0;
l_mut_72 = l_93;
}

for (uint32 l_mut_94 = uint32(0); l_mut_94 < uint32(4); ++l_mut_94) {
half16_t frag_b_593;
half16_t frag_b_599;
half16_t frag_a_605;
half16_t frag_b_611;
half16_t frag_b_617;
half16_t frag_a_623;
const uint32 l_95 = l_mut_65 * uint32(4);
const uint32 l_96 = l_95 + l_mut_94;
const uint32 l_97 = l_96 * uint32(8);
const uint32 l_98 = uint32(2) * l_mut_94;
const uint32 l_99 = l_98 + l_47;
const uint32 l_100 = l_42 + l_97;
const __hip_bfloat16_4 l_101 = buffer_1[l_100];
const uint32 l_102 = l_100 + uint32(1);
const __hip_bfloat16_4 l_103 = buffer_1[l_102];
const __hip_bfloat16 l_104 = l_101.i_0;
const float l_105 = float(l_104);
const __half l_106 = __half(l_105);
l_arr_54[uint32(0)] = l_106;
const __hip_bfloat16 l_107 = l_103.i_0;
const float l_108 = float(l_107);
const __half l_109 = __half(l_108);
l_arr_54[uint32(4)] = l_109;
const __hip_bfloat16 l_110 = l_101.i_1;
const float l_111 = float(l_110);
const __half l_112 = __half(l_111);
l_arr_54[uint32(1)] = l_112;
const __hip_bfloat16 l_113 = l_103.i_1;
const float l_114 = float(l_113);
const __half l_115 = __half(l_114);
l_arr_54[uint32(5)] = l_115;
const __hip_bfloat16 l_116 = l_101.i_2;
const float l_117 = float(l_116);
const __half l_118 = __half(l_117);
l_arr_54[uint32(2)] = l_118;
const __hip_bfloat16 l_119 = l_103.i_2;
const float l_120 = float(l_119);
const __half l_121 = __half(l_120);
l_arr_54[uint32(6)] = l_121;
const __hip_bfloat16 l_122 = l_101.i_3;
const float l_123 = float(l_122);
const __half l_124 = __half(l_123);
l_arr_54[uint32(3)] = l_124;
const __hip_bfloat16 l_125 = l_103.i_3;
const float l_126 = float(l_125);
const __half l_127 = __half(l_126);
l_arr_54[uint32(7)] = l_127;
const bool l_128 = l_99 < uint32(5);
if (l_128) {
l_mut_129 = uint32(1);
const bool l_130 = l_99 == uint32(1);
if (l_130) {
l_mut_129 = uint32(3);
} else {
const bool l_131 = l_99 == uint32(2);
if (l_131) {
l_mut_129 = uint32(9);
} else {
const bool l_132 = l_99 == uint32(3);
if (l_132) {
l_mut_129 = uint32(27);
} else {
const bool l_133 = l_99 == uint32(4);
if (l_133) {
l_mut_129 = uint32(81);
}
}
}
}
const uint32 l_134 = l_mut_38 >> uint32(0);
const uint32 l_135 = l_134 & uint32(255);
const uint32 l_136 = l_135 * l_mut_129;
const uint32 l_137 = l_136 & uint32(255);
const uint32 l_138 = l_137 * uint32(3);
const uint32 l_139 = l_138 >> uint32(8);
const __half l_140 = __half(l_139);
const __half l_141 = l_140 * l_mut_72;
const __half l_142 = l_141 - l_mut_72;
l_arr_55[uint32(0)] = l_142;
const uint32 l_143 = l_mut_16 >> uint32(0);
const uint32 l_144 = l_143 & uint32(255);
const uint32 l_145 = l_144 * l_mut_129;
const uint32 l_146 = l_145 & uint32(255);
const uint32 l_147 = l_146 * uint32(3);
const uint32 l_148 = l_147 >> uint32(8);
const __half l_149 = __half(l_148);
const __half l_150 = l_149 * l_mut_72;
const __half l_151 = l_150 - l_mut_72;
l_arr_55[uint32(4)] = l_151;
const uint32 l_152 = l_mut_66 >> uint32(0);
const uint32 l_153 = l_152 & uint32(255);
const uint32 l_154 = l_153 * l_mut_129;
const uint32 l_155 = l_154 & uint32(255);
const uint32 l_156 = l_155 * uint32(3);
const uint32 l_157 = l_156 >> uint32(8);
const __half l_158 = __half(l_157);
const __half l_159 = l_158 * l_mut_72;
const __half l_160 = l_159 - l_mut_72;
l_arr_55[uint32(8)] = l_160;
const uint32 l_161 = l_mut_67 >> uint32(0);
const uint32 l_162 = l_161 & uint32(255);
const uint32 l_163 = l_162 * l_mut_129;
const uint32 l_164 = l_163 & uint32(255);
const uint32 l_165 = l_164 * uint32(3);
const uint32 l_166 = l_165 >> uint32(8);
const __half l_167 = __half(l_166);
const __half l_168 = l_167 * l_mut_72;
const __half l_169 = l_168 - l_mut_72;
l_arr_55[uint32(12)] = l_169;
const uint32 l_170 = l_mut_38 >> uint32(8);
const uint32 l_171 = l_170 & uint32(255);
const uint32 l_172 = l_171 * l_mut_129;
const uint32 l_173 = l_172 & uint32(255);
const uint32 l_174 = l_173 * uint32(3);
const uint32 l_175 = l_174 >> uint32(8);
const __half l_176 = __half(l_175);
const __half l_177 = l_176 * l_mut_72;
const __half l_178 = l_177 - l_mut_72;
l_arr_55[uint32(1)] = l_178;
const uint32 l_179 = l_mut_16 >> uint32(8);
const uint32 l_180 = l_179 & uint32(255);
const uint32 l_181 = l_180 * l_mut_129;
const uint32 l_182 = l_181 & uint32(255);
const uint32 l_183 = l_182 * uint32(3);
const uint32 l_184 = l_183 >> uint32(8);
const __half l_185 = __half(l_184);
const __half l_186 = l_185 * l_mut_72;
const __half l_187 = l_186 - l_mut_72;
l_arr_55[uint32(5)] = l_187;
const uint32 l_188 = l_mut_66 >> uint32(8);
const uint32 l_189 = l_188 & uint32(255);
const uint32 l_190 = l_189 * l_mut_129;
const uint32 l_191 = l_190 & uint32(255);
const uint32 l_192 = l_191 * uint32(3);
const uint32 l_193 = l_192 >> uint32(8);
const __half l_194 = __half(l_193);
const __half l_195 = l_194 * l_mut_72;
const __half l_196 = l_195 - l_mut_72;
l_arr_55[uint32(9)] = l_196;
const uint32 l_197 = l_mut_67 >> uint32(8);
const uint32 l_198 = l_197 & uint32(255);
const uint32 l_199 = l_198 * l_mut_129;
const uint32 l_200 = l_199 & uint32(255);
const uint32 l_201 = l_200 * uint32(3);
const uint32 l_202 = l_201 >> uint32(8);
const __half l_203 = __half(l_202);
const __half l_204 = l_203 * l_mut_72;
const __half l_205 = l_204 - l_mut_72;
l_arr_55[uint32(13)] = l_205;
const uint32 l_206 = l_mut_38 >> uint32(16);
const uint32 l_207 = l_206 & uint32(255);
const uint32 l_208 = l_207 * l_mut_129;
const uint32 l_209 = l_208 & uint32(255);
const uint32 l_210 = l_209 * uint32(3);
const uint32 l_211 = l_210 >> uint32(8);
const __half l_212 = __half(l_211);
const __half l_213 = l_212 * l_mut_72;
const __half l_214 = l_213 - l_mut_72;
l_arr_55[uint32(2)] = l_214;
const uint32 l_215 = l_mut_16 >> uint32(16);
const uint32 l_216 = l_215 & uint32(255);
const uint32 l_217 = l_216 * l_mut_129;
const uint32 l_218 = l_217 & uint32(255);
const uint32 l_219 = l_218 * uint32(3);
const uint32 l_220 = l_219 >> uint32(8);
const __half l_221 = __half(l_220);
const __half l_222 = l_221 * l_mut_72;
const __half l_223 = l_222 - l_mut_72;
l_arr_55[uint32(6)] = l_223;
const uint32 l_224 = l_mut_66 >> uint32(16);
const uint32 l_225 = l_224 & uint32(255);
const uint32 l_226 = l_225 * l_mut_129;
const uint32 l_227 = l_226 & uint32(255);
const uint32 l_228 = l_227 * uint32(3);
const uint32 l_229 = l_228 >> uint32(8);
const __half l_230 = __half(l_229);
const __half l_231 = l_230 * l_mut_72;
const __half l_232 = l_231 - l_mut_72;
l_arr_55[uint32(10)] = l_232;
const uint32 l_233 = l_mut_67 >> uint32(16);
const uint32 l_234 = l_233 & uint32(255);
const uint32 l_235 = l_234 * l_mut_129;
const uint32 l_236 = l_235 & uint32(255);
const uint32 l_237 = l_236 * uint32(3);
const uint32 l_238 = l_237 >> uint32(8);
const __half l_239 = __half(l_238);
const __half l_240 = l_239 * l_mut_72;
const __half l_241 = l_240 - l_mut_72;
l_arr_55[uint32(14)] = l_241;
const uint32 l_242 = l_mut_38 >> uint32(24);
const uint32 l_243 = l_242 & uint32(255);
const uint32 l_244 = l_243 * l_mut_129;
const uint32 l_245 = l_244 & uint32(255);
const uint32 l_246 = l_245 * uint32(3);
const uint32 l_247 = l_246 >> uint32(8);
const __half l_248 = __half(l_247);
const __half l_249 = l_248 * l_mut_72;
const __half l_250 = l_249 - l_mut_72;
l_arr_55[uint32(3)] = l_250;
const uint32 l_251 = l_mut_16 >> uint32(24);
const uint32 l_252 = l_251 & uint32(255);
const uint32 l_253 = l_252 * l_mut_129;
const uint32 l_254 = l_253 & uint32(255);
const uint32 l_255 = l_254 * uint32(3);
const uint32 l_256 = l_255 >> uint32(8);
const __half l_257 = __half(l_256);
const __half l_258 = l_257 * l_mut_72;
const __half l_259 = l_258 - l_mut_72;
l_arr_55[uint32(7)] = l_259;
const uint32 l_260 = l_mut_66 >> uint32(24);
const uint32 l_261 = l_260 & uint32(255);
const uint32 l_262 = l_261 * l_mut_129;
const uint32 l_263 = l_262 & uint32(255);
const uint32 l_264 = l_263 * uint32(3);
const uint32 l_265 = l_264 >> uint32(8);
const __half l_266 = __half(l_265);
const __half l_267 = l_266 * l_mut_72;
const __half l_268 = l_267 - l_mut_72;
l_arr_55[uint32(11)] = l_268;
const uint32 l_269 = l_mut_67 >> uint32(24);
const uint32 l_270 = l_269 & uint32(255);
const uint32 l_271 = l_270 * l_mut_129;
const uint32 l_272 = l_271 & uint32(255);
const uint32 l_273 = l_272 * uint32(3);
const uint32 l_274 = l_273 >> uint32(8);
const __half l_275 = __half(l_274);
const __half l_276 = l_275 * l_mut_72;
const __half l_277 = l_276 - l_mut_72;
l_arr_55[uint32(15)] = l_277;
} else {
const bool l_278 = l_99 < uint32(7);
if (l_278) {
l_mut_129 = uint32(1);
l_mut_279 = uint32(3);
const bool l_280 = l_99 == uint32(6);
if (l_280) {
l_mut_129 = uint32(9);
l_mut_279 = uint32(27);
}
const uint32 l_281 = l_mut_68 >> uint32(0);
const uint32 l_282 = l_281 & uint32(255);
const uint32 l_283 = l_mut_69 >> uint32(0);
const uint32 l_284 = l_283 & uint32(255);
const uint32 l_285 = l_282 * l_mut_129;
const uint32 l_286 = l_285 & uint32(255);
const uint32 l_287 = l_286 * uint32(3);
const uint32 l_288 = l_287 >> uint32(8);
const __half l_289 = __half(l_288);
const __half l_290 = l_289 * l_mut_72;
const __half l_291 = l_290 - l_mut_72;
l_arr_55[uint32(0)] = l_291;
const uint32 l_292 = l_284 * l_mut_129;
const uint32 l_293 = l_292 & uint32(255);
const uint32 l_294 = l_293 * uint32(3);
const uint32 l_295 = l_294 >> uint32(8);
const __half l_296 = __half(l_295);
const __half l_297 = l_296 * l_mut_72;
const __half l_298 = l_297 - l_mut_72;
l_arr_55[uint32(4)] = l_298;
const uint32 l_299 = l_282 * l_mut_279;
const uint32 l_300 = l_299 & uint32(255);
const uint32 l_301 = l_300 * uint32(3);
const uint32 l_302 = l_301 >> uint32(8);
const __half l_303 = __half(l_302);
const __half l_304 = l_303 * l_mut_72;
const __half l_305 = l_304 - l_mut_72;
l_arr_55[uint32(8)] = l_305;
const uint32 l_306 = l_284 * l_mut_279;
const uint32 l_307 = l_306 & uint32(255);
const uint32 l_308 = l_307 * uint32(3);
const uint32 l_309 = l_308 >> uint32(8);
const __half l_310 = __half(l_309);
const __half l_311 = l_310 * l_mut_72;
const __half l_312 = l_311 - l_mut_72;
l_arr_55[uint32(12)] = l_312;
const uint32 l_313 = l_mut_68 >> uint32(8);
const uint32 l_314 = l_313 & uint32(255);
const uint32 l_315 = l_mut_69 >> uint32(8);
const uint32 l_316 = l_315 & uint32(255);
const uint32 l_317 = l_314 * l_mut_129;
const uint32 l_318 = l_317 & uint32(255);
const uint32 l_319 = l_318 * uint32(3);
const uint32 l_320 = l_319 >> uint32(8);
const __half l_321 = __half(l_320);
const __half l_322 = l_321 * l_mut_72;
const __half l_323 = l_322 - l_mut_72;
l_arr_55[uint32(1)] = l_323;
const uint32 l_324 = l_316 * l_mut_129;
const uint32 l_325 = l_324 & uint32(255);
const uint32 l_326 = l_325 * uint32(3);
const uint32 l_327 = l_326 >> uint32(8);
const __half l_328 = __half(l_327);
const __half l_329 = l_328 * l_mut_72;
const __half l_330 = l_329 - l_mut_72;
l_arr_55[uint32(5)] = l_330;
const uint32 l_331 = l_314 * l_mut_279;
const uint32 l_332 = l_331 & uint32(255);
const uint32 l_333 = l_332 * uint32(3);
const uint32 l_334 = l_333 >> uint32(8);
const __half l_335 = __half(l_334);
const __half l_336 = l_335 * l_mut_72;
const __half l_337 = l_336 - l_mut_72;
l_arr_55[uint32(9)] = l_337;
const uint32 l_338 = l_316 * l_mut_279;
const uint32 l_339 = l_338 & uint32(255);
const uint32 l_340 = l_339 * uint32(3);
const uint32 l_341 = l_340 >> uint32(8);
const __half l_342 = __half(l_341);
const __half l_343 = l_342 * l_mut_72;
const __half l_344 = l_343 - l_mut_72;
l_arr_55[uint32(13)] = l_344;
const uint32 l_345 = l_mut_68 >> uint32(16);
const uint32 l_346 = l_345 & uint32(255);
const uint32 l_347 = l_mut_69 >> uint32(16);
const uint32 l_348 = l_347 & uint32(255);
const uint32 l_349 = l_346 * l_mut_129;
const uint32 l_350 = l_349 & uint32(255);
const uint32 l_351 = l_350 * uint32(3);
const uint32 l_352 = l_351 >> uint32(8);
const __half l_353 = __half(l_352);
const __half l_354 = l_353 * l_mut_72;
const __half l_355 = l_354 - l_mut_72;
l_arr_55[uint32(2)] = l_355;
const uint32 l_356 = l_348 * l_mut_129;
const uint32 l_357 = l_356 & uint32(255);
const uint32 l_358 = l_357 * uint32(3);
const uint32 l_359 = l_358 >> uint32(8);
const __half l_360 = __half(l_359);
const __half l_361 = l_360 * l_mut_72;
const __half l_362 = l_361 - l_mut_72;
l_arr_55[uint32(6)] = l_362;
const uint32 l_363 = l_346 * l_mut_279;
const uint32 l_364 = l_363 & uint32(255);
const uint32 l_365 = l_364 * uint32(3);
const uint32 l_366 = l_365 >> uint32(8);
const __half l_367 = __half(l_366);
const __half l_368 = l_367 * l_mut_72;
const __half l_369 = l_368 - l_mut_72;
l_arr_55[uint32(10)] = l_369;
const uint32 l_370 = l_348 * l_mut_279;
const uint32 l_371 = l_370 & uint32(255);
const uint32 l_372 = l_371 * uint32(3);
const uint32 l_373 = l_372 >> uint32(8);
const __half l_374 = __half(l_373);
const __half l_375 = l_374 * l_mut_72;
const __half l_376 = l_375 - l_mut_72;
l_arr_55[uint32(14)] = l_376;
const uint32 l_377 = l_mut_68 >> uint32(24);
const uint32 l_378 = l_377 & uint32(255);
const uint32 l_379 = l_mut_69 >> uint32(24);
const uint32 l_380 = l_379 & uint32(255);
const uint32 l_381 = l_378 * l_mut_129;
const uint32 l_382 = l_381 & uint32(255);
const uint32 l_383 = l_382 * uint32(3);
const uint32 l_384 = l_383 >> uint32(8);
const __half l_385 = __half(l_384);
const __half l_386 = l_385 * l_mut_72;
const __half l_387 = l_386 - l_mut_72;
l_arr_55[uint32(3)] = l_387;
const uint32 l_388 = l_380 * l_mut_129;
const uint32 l_389 = l_388 & uint32(255);
const uint32 l_390 = l_389 * uint32(3);
const uint32 l_391 = l_390 >> uint32(8);
const __half l_392 = __half(l_391);
const __half l_393 = l_392 * l_mut_72;
const __half l_394 = l_393 - l_mut_72;
l_arr_55[uint32(7)] = l_394;
const uint32 l_395 = l_378 * l_mut_279;
const uint32 l_396 = l_395 & uint32(255);
const uint32 l_397 = l_396 * uint32(3);
const uint32 l_398 = l_397 >> uint32(8);
const __half l_399 = __half(l_398);
const __half l_400 = l_399 * l_mut_72;
const __half l_401 = l_400 - l_mut_72;
l_arr_55[uint32(11)] = l_401;
const uint32 l_402 = l_380 * l_mut_279;
const uint32 l_403 = l_402 & uint32(255);
const uint32 l_404 = l_403 * uint32(3);
const uint32 l_405 = l_404 >> uint32(8);
const __half l_406 = __half(l_405);
const __half l_407 = l_406 * l_mut_72;
const __half l_408 = l_407 - l_mut_72;
l_arr_55[uint32(15)] = l_408;
} else {
const uint32 l_409 = l_mut_70 & uint32(255);
const uint32 l_410 = l_mut_70 >> uint32(8);
const uint32 l_411 = l_410 & uint32(255);
l_mut_279 = uint32(1);
const uint32 l_412 = l_mut_68 >> uint32(0);
const uint32 l_413 = l_412 & uint32(255);
const uint32 l_414 = l_413 * uint32(81);
const uint32 l_415 = l_414 & uint32(255);
const uint32 l_416 = l_415 * uint32(3);
const uint32 l_417 = l_416 >> uint32(8);
const __half l_418 = __half(l_417);
const __half l_419 = l_418 * l_mut_72;
const __half l_420 = l_419 - l_mut_72;
l_arr_55[uint32(0)] = l_420;
const uint32 l_421 = l_mut_69 >> uint32(0);
const uint32 l_422 = l_421 & uint32(255);
const uint32 l_423 = l_422 * uint32(81);
const uint32 l_424 = l_423 & uint32(255);
const uint32 l_425 = l_424 * uint32(3);
const uint32 l_426 = l_425 >> uint32(8);
const __half l_427 = __half(l_426);
const __half l_428 = l_427 * l_mut_72;
const __half l_429 = l_428 - l_mut_72;
l_arr_55[uint32(4)] = l_429;
const uint32 l_430 = l_409 * l_mut_279;
const uint32 l_431 = l_430 & uint32(255);
const uint32 l_432 = l_431 * uint32(3);
const uint32 l_433 = l_432 >> uint32(8);
const __half l_434 = __half(l_433);
const __half l_435 = l_434 * l_mut_72;
const __half l_436 = l_435 - l_mut_72;
l_arr_55[uint32(8)] = l_436;
const uint32 l_437 = l_411 * l_mut_279;
const uint32 l_438 = l_437 & uint32(255);
const uint32 l_439 = l_438 * uint32(3);
const uint32 l_440 = l_439 >> uint32(8);
const __half l_441 = __half(l_440);
const __half l_442 = l_441 * l_mut_72;
const __half l_443 = l_442 - l_mut_72;
l_arr_55[uint32(9)] = l_443;
l_mut_279 = l_mut_279 * uint32(3);
const uint32 l_444 = l_mut_68 >> uint32(8);
const uint32 l_445 = l_444 & uint32(255);
const uint32 l_446 = l_445 * uint32(81);
const uint32 l_447 = l_446 & uint32(255);
const uint32 l_448 = l_447 * uint32(3);
const uint32 l_449 = l_448 >> uint32(8);
const __half l_450 = __half(l_449);
const __half l_451 = l_450 * l_mut_72;
const __half l_452 = l_451 - l_mut_72;
l_arr_55[uint32(1)] = l_452;
const uint32 l_453 = l_mut_69 >> uint32(8);
const uint32 l_454 = l_453 & uint32(255);
const uint32 l_455 = l_454 * uint32(81);
const uint32 l_456 = l_455 & uint32(255);
const uint32 l_457 = l_456 * uint32(3);
const uint32 l_458 = l_457 >> uint32(8);
const __half l_459 = __half(l_458);
const __half l_460 = l_459 * l_mut_72;
const __half l_461 = l_460 - l_mut_72;
l_arr_55[uint32(5)] = l_461;
const uint32 l_462 = l_409 * l_mut_279;
const uint32 l_463 = l_462 & uint32(255);
const uint32 l_464 = l_463 * uint32(3);
const uint32 l_465 = l_464 >> uint32(8);
const __half l_466 = __half(l_465);
const __half l_467 = l_466 * l_mut_72;
const __half l_468 = l_467 - l_mut_72;
l_arr_55[uint32(10)] = l_468;
const uint32 l_469 = l_411 * l_mut_279;
const uint32 l_470 = l_469 & uint32(255);
const uint32 l_471 = l_470 * uint32(3);
const uint32 l_472 = l_471 >> uint32(8);
const __half l_473 = __half(l_472);
const __half l_474 = l_473 * l_mut_72;
const __half l_475 = l_474 - l_mut_72;
l_arr_55[uint32(11)] = l_475;
l_mut_279 = l_mut_279 * uint32(3);
const uint32 l_476 = l_mut_68 >> uint32(16);
const uint32 l_477 = l_476 & uint32(255);
const uint32 l_478 = l_477 * uint32(81);
const uint32 l_479 = l_478 & uint32(255);
const uint32 l_480 = l_479 * uint32(3);
const uint32 l_481 = l_480 >> uint32(8);
const __half l_482 = __half(l_481);
const __half l_483 = l_482 * l_mut_72;
const __half l_484 = l_483 - l_mut_72;
l_arr_55[uint32(2)] = l_484;
const uint32 l_485 = l_mut_69 >> uint32(16);
const uint32 l_486 = l_485 & uint32(255);
const uint32 l_487 = l_486 * uint32(81);
const uint32 l_488 = l_487 & uint32(255);
const uint32 l_489 = l_488 * uint32(3);
const uint32 l_490 = l_489 >> uint32(8);
const __half l_491 = __half(l_490);
const __half l_492 = l_491 * l_mut_72;
const __half l_493 = l_492 - l_mut_72;
l_arr_55[uint32(6)] = l_493;
const uint32 l_494 = l_409 * l_mut_279;
const uint32 l_495 = l_494 & uint32(255);
const uint32 l_496 = l_495 * uint32(3);
const uint32 l_497 = l_496 >> uint32(8);
const __half l_498 = __half(l_497);
const __half l_499 = l_498 * l_mut_72;
const __half l_500 = l_499 - l_mut_72;
l_arr_55[uint32(12)] = l_500;
const uint32 l_501 = l_411 * l_mut_279;
const uint32 l_502 = l_501 & uint32(255);
const uint32 l_503 = l_502 * uint32(3);
const uint32 l_504 = l_503 >> uint32(8);
const __half l_505 = __half(l_504);
const __half l_506 = l_505 * l_mut_72;
const __half l_507 = l_506 - l_mut_72;
l_arr_55[uint32(13)] = l_507;
l_mut_279 = l_mut_279 * uint32(3);
const uint32 l_508 = l_mut_68 >> uint32(24);
const uint32 l_509 = l_508 & uint32(255);
const uint32 l_510 = l_509 * uint32(81);
const uint32 l_511 = l_510 & uint32(255);
const uint32 l_512 = l_511 * uint32(3);
const uint32 l_513 = l_512 >> uint32(8);
const __half l_514 = __half(l_513);
const __half l_515 = l_514 * l_mut_72;
const __half l_516 = l_515 - l_mut_72;
l_arr_55[uint32(3)] = l_516;
const uint32 l_517 = l_mut_69 >> uint32(24);
const uint32 l_518 = l_517 & uint32(255);
const uint32 l_519 = l_518 * uint32(81);
const uint32 l_520 = l_519 & uint32(255);
const uint32 l_521 = l_520 * uint32(3);
const uint32 l_522 = l_521 >> uint32(8);
const __half l_523 = __half(l_522);
const __half l_524 = l_523 * l_mut_72;
const __half l_525 = l_524 - l_mut_72;
l_arr_55[uint32(7)] = l_525;
const uint32 l_526 = l_409 * l_mut_279;
const uint32 l_527 = l_526 & uint32(255);
const uint32 l_528 = l_527 * uint32(3);
const uint32 l_529 = l_528 >> uint32(8);
const __half l_530 = __half(l_529);
const __half l_531 = l_530 * l_mut_72;
const __half l_532 = l_531 - l_mut_72;
l_arr_55[uint32(14)] = l_532;
const uint32 l_533 = l_411 * l_mut_279;
const uint32 l_534 = l_533 & uint32(255);
const uint32 l_535 = l_534 * uint32(3);
const uint32 l_536 = l_535 >> uint32(8);
const __half l_537 = __half(l_536);
const __half l_538 = l_537 * l_mut_72;
const __half l_539 = l_538 - l_mut_72;
l_arr_55[uint32(15)] = l_539;
l_mut_279 = l_mut_279 * uint32(3);
}
}
__syncthreads();

const uint32 l_540 = l_59 + uint32(0);
const __half l_541 = l_arr_54[uint32(0)];
shared_memory_56[l_540] = l_541;
const uint32 l_542 = l_59 + uint32(1);
const __half l_543 = l_arr_54[uint32(1)];
shared_memory_56[l_542] = l_543;
const uint32 l_544 = l_59 + uint32(2);
const __half l_545 = l_arr_54[uint32(2)];
shared_memory_56[l_544] = l_545;
const uint32 l_546 = l_59 + uint32(3);
const __half l_547 = l_arr_54[uint32(3)];
shared_memory_56[l_546] = l_547;
const uint32 l_548 = l_59 + uint32(4);
const __half l_549 = l_arr_54[uint32(4)];
shared_memory_56[l_548] = l_549;
const uint32 l_550 = l_59 + uint32(5);
const __half l_551 = l_arr_54[uint32(5)];
shared_memory_56[l_550] = l_551;
const uint32 l_552 = l_59 + uint32(6);
const __half l_553 = l_arr_54[uint32(6)];
shared_memory_56[l_552] = l_553;
const uint32 l_554 = l_59 + uint32(7);
const __half l_555 = l_arr_54[uint32(7)];
shared_memory_56[l_554] = l_555;
const uint32 l_556 = l_62 + uint32(0);
const __half l_557 = l_arr_55[uint32(0)];
shared_memory_57[l_556] = l_557;
const uint32 l_558 = l_62 + uint32(1);
const __half l_559 = l_arr_55[uint32(1)];
shared_memory_57[l_558] = l_559;
const uint32 l_560 = l_62 + uint32(2);
const __half l_561 = l_arr_55[uint32(2)];
shared_memory_57[l_560] = l_561;
const uint32 l_562 = l_62 + uint32(3);
const __half l_563 = l_arr_55[uint32(3)];
shared_memory_57[l_562] = l_563;
const uint32 l_564 = l_62 + uint32(4);
const __half l_565 = l_arr_55[uint32(4)];
shared_memory_57[l_564] = l_565;
const uint32 l_566 = l_62 + uint32(5);
const __half l_567 = l_arr_55[uint32(5)];
shared_memory_57[l_566] = l_567;
const uint32 l_568 = l_62 + uint32(6);
const __half l_569 = l_arr_55[uint32(6)];
shared_memory_57[l_568] = l_569;
const uint32 l_570 = l_62 + uint32(7);
const __half l_571 = l_arr_55[uint32(7)];
shared_memory_57[l_570] = l_571;
const uint32 l_572 = l_62 + uint32(8);
const __half l_573 = l_arr_55[uint32(8)];
shared_memory_57[l_572] = l_573;
const uint32 l_574 = l_62 + uint32(9);
const __half l_575 = l_arr_55[uint32(9)];
shared_memory_57[l_574] = l_575;
const uint32 l_576 = l_62 + uint32(10);
const __half l_577 = l_arr_55[uint32(10)];
shared_memory_57[l_576] = l_577;
const uint32 l_578 = l_62 + uint32(11);
const __half l_579 = l_arr_55[uint32(11)];
shared_memory_57[l_578] = l_579;
const uint32 l_580 = l_62 + uint32(12);
const __half l_581 = l_arr_55[uint32(12)];
shared_memory_57[l_580] = l_581;
const uint32 l_582 = l_62 + uint32(13);
const __half l_583 = l_arr_55[uint32(13)];
shared_memory_57[l_582] = l_583;
const uint32 l_584 = l_62 + uint32(14);
const __half l_585 = l_arr_55[uint32(14)];
shared_memory_57[l_584] = l_585;
const uint32 l_586 = l_62 + uint32(15);
const __half l_587 = l_arr_55[uint32(15)];
shared_memory_57[l_586] = l_587;
__syncthreads();

const uint32 l_588 = l_2 * uint32(32);
const uint32 l_589 = l_588 + uint32(0);
const uint32 l_590 = l_589 * uint32(40);
const uint32 l_591 = l_590 + uint32(0);
const uint32 l_592 = uint32(2560) - l_591;
__half *_tmp_0 = shared_memory_57 + l_591;
wmma_load___half_b_16x16x16_col_(frag_b_593, _tmp_0, uint32(40));
const uint32 l_594 = l_2 * uint32(32);
const uint32 l_595 = l_594 + uint32(16);
const uint32 l_596 = l_595 * uint32(40);
const uint32 l_597 = l_596 + uint32(0);
const uint32 l_598 = uint32(2560) - l_597;
__half *_tmp_1 = shared_memory_57 + l_597;
wmma_load___half_b_16x16x16_col_(frag_b_599, _tmp_1, uint32(40));
const uint32 l_600 = l_1 * uint32(16);
const uint32 l_601 = l_600 + uint32(0);
const uint32 l_602 = l_601 * uint32(40);
const uint32 l_603 = l_602 + uint32(0);
const uint32 l_604 = uint32(1280) - l_603;
__half *_tmp_2 = shared_memory_56 + l_603;
wmma_load___half_a_16x16x16_row_(frag_a_605, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_605, frag_b_593, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_605, frag_b_599, frag_acc_64, frag_acc_64);
const uint32 l_606 = l_2 * uint32(32);
const uint32 l_607 = l_606 + uint32(0);
const uint32 l_608 = l_607 * uint32(40);
const uint32 l_609 = l_608 + uint32(16);
const uint32 l_610 = uint32(2560) - l_609;
__half *_tmp_3 = shared_memory_57 + l_609;
wmma_load___half_b_16x16x16_col_(frag_b_611, _tmp_3, uint32(40));
const uint32 l_612 = l_2 * uint32(32);
const uint32 l_613 = l_612 + uint32(16);
const uint32 l_614 = l_613 * uint32(40);
const uint32 l_615 = l_614 + uint32(16);
const uint32 l_616 = uint32(2560) - l_615;
__half *_tmp_4 = shared_memory_57 + l_615;
wmma_load___half_b_16x16x16_col_(frag_b_617, _tmp_4, uint32(40));
const uint32 l_618 = l_1 * uint32(16);
const uint32 l_619 = l_618 + uint32(0);
const uint32 l_620 = l_619 * uint32(40);
const uint32 l_621 = l_620 + uint32(16);
const uint32 l_622 = uint32(1280) - l_621;
__half *_tmp_5 = shared_memory_56 + l_621;
wmma_load___half_a_16x16x16_row_(frag_a_623, _tmp_5, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_623, frag_b_611, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_623, frag_b_617, frag_acc_64, frag_acc_64);
}
}
const bool l_624 = l_0 == uint32(0);
if (l_624) {
float *_tmp_6 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_6, uint32(32));
float *_tmp_7 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_7, uint32(32));
}
const uint32 l_625 = l_mut_7 + uint32(0);
const uint32 l_626 = l_625 + uint32(0);
const uint32 l_627 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_628 = threadIdxGlobal + uint32(0);
const uint32 l_629 = l_628 / uint32(32);
const uint32 l_630 = l_626 + l_629;
const uint32 l_631 = l_628 % uint32(32);
const uint32 l_632 = l_627 + l_631;
const bool l_633 = l_630 < l_3;
const bool l_634 = l_632 < l_4;
const bool l_635 = l_633 && l_634;
if (l_635) {
const uint32 l_636 = l_630 * l_4;
const uint32 l_637 = l_636 + l_632;
const float l_638 = shared_memory_53[l_628];
const __hip_bfloat16 l_639 = __hip_bfloat16(l_638);
buffer_2[l_637] = l_639;
}
const uint32 l_640 = threadIdxGlobal + uint32(128);
const uint32 l_641 = l_640 / uint32(32);
const uint32 l_642 = l_626 + l_641;
const uint32 l_643 = l_640 % uint32(32);
const uint32 l_644 = l_627 + l_643;
const bool l_645 = l_642 < l_3;
const bool l_646 = l_644 < l_4;
const bool l_647 = l_645 && l_646;
if (l_647) {
const uint32 l_648 = l_642 * l_4;
const uint32 l_649 = l_648 + l_644;
const float l_650 = shared_memory_53[l_640];
const __hip_bfloat16 l_651 = __hip_bfloat16(l_650);
buffer_2[l_649] = l_651;
}
const uint32 l_652 = threadIdxGlobal + uint32(256);
const uint32 l_653 = l_652 / uint32(32);
const uint32 l_654 = l_626 + l_653;
const uint32 l_655 = l_652 % uint32(32);
const uint32 l_656 = l_627 + l_655;
const bool l_657 = l_654 < l_3;
const bool l_658 = l_656 < l_4;
const bool l_659 = l_657 && l_658;
if (l_659) {
const uint32 l_660 = l_654 * l_4;
const uint32 l_661 = l_660 + l_656;
const float l_662 = shared_memory_53[l_652];
const __hip_bfloat16 l_663 = __hip_bfloat16(l_662);
buffer_2[l_661] = l_663;
}
const uint32 l_664 = threadIdxGlobal + uint32(384);
const uint32 l_665 = l_664 / uint32(32);
const uint32 l_666 = l_626 + l_665;
const uint32 l_667 = l_664 % uint32(32);
const uint32 l_668 = l_627 + l_667;
const bool l_669 = l_666 < l_3;
const bool l_670 = l_668 < l_4;
const bool l_671 = l_669 && l_670;
if (l_671) {
const uint32 l_672 = l_666 * l_4;
const uint32 l_673 = l_672 + l_668;
const float l_674 = shared_memory_53[l_664];
const __hip_bfloat16 l_675 = __hip_bfloat16(l_674);
buffer_2[l_673] = l_675;
}
__syncthreads();

const bool l_676 = l_0 == uint32(1);
if (l_676) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_677 = l_mut_7 + uint32(0);
const uint32 l_678 = l_677 + uint32(0);
const uint32 l_679 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_680 = threadIdxGlobal + uint32(0);
const uint32 l_681 = l_680 / uint32(32);
const uint32 l_682 = l_678 + l_681;
const uint32 l_683 = l_680 % uint32(32);
const uint32 l_684 = l_679 + l_683;
const bool l_685 = l_682 < l_3;
const bool l_686 = l_684 < l_4;
const bool l_687 = l_685 && l_686;
if (l_687) {
const uint32 l_688 = l_682 * l_4;
const uint32 l_689 = l_688 + l_684;
const float l_690 = shared_memory_53[l_680];
const __hip_bfloat16 l_691 = __hip_bfloat16(l_690);
buffer_2[l_689] = l_691;
}
const uint32 l_692 = threadIdxGlobal + uint32(128);
const uint32 l_693 = l_692 / uint32(32);
const uint32 l_694 = l_678 + l_693;
const uint32 l_695 = l_692 % uint32(32);
const uint32 l_696 = l_679 + l_695;
const bool l_697 = l_694 < l_3;
const bool l_698 = l_696 < l_4;
const bool l_699 = l_697 && l_698;
if (l_699) {
const uint32 l_700 = l_694 * l_4;
const uint32 l_701 = l_700 + l_696;
const float l_702 = shared_memory_53[l_692];
const __hip_bfloat16 l_703 = __hip_bfloat16(l_702);
buffer_2[l_701] = l_703;
}
const uint32 l_704 = threadIdxGlobal + uint32(256);
const uint32 l_705 = l_704 / uint32(32);
const uint32 l_706 = l_678 + l_705;
const uint32 l_707 = l_704 % uint32(32);
const uint32 l_708 = l_679 + l_707;
const bool l_709 = l_706 < l_3;
const bool l_710 = l_708 < l_4;
const bool l_711 = l_709 && l_710;
if (l_711) {
const uint32 l_712 = l_706 * l_4;
const uint32 l_713 = l_712 + l_708;
const float l_714 = shared_memory_53[l_704];
const __hip_bfloat16 l_715 = __hip_bfloat16(l_714);
buffer_2[l_713] = l_715;
}
const uint32 l_716 = threadIdxGlobal + uint32(384);
const uint32 l_717 = l_716 / uint32(32);
const uint32 l_718 = l_678 + l_717;
const uint32 l_719 = l_716 % uint32(32);
const uint32 l_720 = l_679 + l_719;
const bool l_721 = l_718 < l_3;
const bool l_722 = l_720 < l_4;
const bool l_723 = l_721 && l_722;
if (l_723) {
const uint32 l_724 = l_718 * l_4;
const uint32 l_725 = l_724 + l_720;
const float l_726 = shared_memory_53[l_716];
const __hip_bfloat16 l_727 = __hip_bfloat16(l_726);
buffer_2[l_725] = l_727;
}
__syncthreads();

const bool l_728 = l_0 == uint32(2);
if (l_728) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_11, uint32(32));
}
const uint32 l_729 = l_mut_7 + uint32(16);
const uint32 l_730 = l_729 + uint32(0);
const uint32 l_731 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_732 = threadIdxGlobal + uint32(0);
const uint32 l_733 = l_732 / uint32(32);
const uint32 l_734 = l_730 + l_733;
const uint32 l_735 = l_732 % uint32(32);
const uint32 l_736 = l_731 + l_735;
const bool l_737 = l_734 < l_3;
const bool l_738 = l_736 < l_4;
const bool l_739 = l_737 && l_738;
if (l_739) {
const uint32 l_740 = l_734 * l_4;
const uint32 l_741 = l_740 + l_736;
const float l_742 = shared_memory_53[l_732];
const __hip_bfloat16 l_743 = __hip_bfloat16(l_742);
buffer_2[l_741] = l_743;
}
const uint32 l_744 = threadIdxGlobal + uint32(128);
const uint32 l_745 = l_744 / uint32(32);
const uint32 l_746 = l_730 + l_745;
const uint32 l_747 = l_744 % uint32(32);
const uint32 l_748 = l_731 + l_747;
const bool l_749 = l_746 < l_3;
const bool l_750 = l_748 < l_4;
const bool l_751 = l_749 && l_750;
if (l_751) {
const uint32 l_752 = l_746 * l_4;
const uint32 l_753 = l_752 + l_748;
const float l_754 = shared_memory_53[l_744];
const __hip_bfloat16 l_755 = __hip_bfloat16(l_754);
buffer_2[l_753] = l_755;
}
const uint32 l_756 = threadIdxGlobal + uint32(256);
const uint32 l_757 = l_756 / uint32(32);
const uint32 l_758 = l_730 + l_757;
const uint32 l_759 = l_756 % uint32(32);
const uint32 l_760 = l_731 + l_759;
const bool l_761 = l_758 < l_3;
const bool l_762 = l_760 < l_4;
const bool l_763 = l_761 && l_762;
if (l_763) {
const uint32 l_764 = l_758 * l_4;
const uint32 l_765 = l_764 + l_760;
const float l_766 = shared_memory_53[l_756];
const __hip_bfloat16 l_767 = __hip_bfloat16(l_766);
buffer_2[l_765] = l_767;
}
const uint32 l_768 = threadIdxGlobal + uint32(384);
const uint32 l_769 = l_768 / uint32(32);
const uint32 l_770 = l_730 + l_769;
const uint32 l_771 = l_768 % uint32(32);
const uint32 l_772 = l_731 + l_771;
const bool l_773 = l_770 < l_3;
const bool l_774 = l_772 < l_4;
const bool l_775 = l_773 && l_774;
if (l_775) {
const uint32 l_776 = l_770 * l_4;
const uint32 l_777 = l_776 + l_772;
const float l_778 = shared_memory_53[l_768];
const __hip_bfloat16 l_779 = __hip_bfloat16(l_778);
buffer_2[l_777] = l_779;
}
__syncthreads();

const bool l_780 = l_0 == uint32(3);
if (l_780) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_781 = l_mut_7 + uint32(16);
const uint32 l_782 = l_781 + uint32(0);
const uint32 l_783 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_784 = threadIdxGlobal + uint32(0);
const uint32 l_785 = l_784 / uint32(32);
const uint32 l_786 = l_782 + l_785;
const uint32 l_787 = l_784 % uint32(32);
const uint32 l_788 = l_783 + l_787;
const bool l_789 = l_786 < l_3;
const bool l_790 = l_788 < l_4;
const bool l_791 = l_789 && l_790;
if (l_791) {
const uint32 l_792 = l_786 * l_4;
const uint32 l_793 = l_792 + l_788;
const float l_794 = shared_memory_53[l_784];
const __hip_bfloat16 l_795 = __hip_bfloat16(l_794);
buffer_2[l_793] = l_795;
}
const uint32 l_796 = threadIdxGlobal + uint32(128);
const uint32 l_797 = l_796 / uint32(32);
const uint32 l_798 = l_782 + l_797;
const uint32 l_799 = l_796 % uint32(32);
const uint32 l_800 = l_783 + l_799;
const bool l_801 = l_798 < l_3;
const bool l_802 = l_800 < l_4;
const bool l_803 = l_801 && l_802;
if (l_803) {
const uint32 l_804 = l_798 * l_4;
const uint32 l_805 = l_804 + l_800;
const float l_806 = shared_memory_53[l_796];
const __hip_bfloat16 l_807 = __hip_bfloat16(l_806);
buffer_2[l_805] = l_807;
}
const uint32 l_808 = threadIdxGlobal + uint32(256);
const uint32 l_809 = l_808 / uint32(32);
const uint32 l_810 = l_782 + l_809;
const uint32 l_811 = l_808 % uint32(32);
const uint32 l_812 = l_783 + l_811;
const bool l_813 = l_810 < l_3;
const bool l_814 = l_812 < l_4;
const bool l_815 = l_813 && l_814;
if (l_815) {
const uint32 l_816 = l_810 * l_4;
const uint32 l_817 = l_816 + l_812;
const float l_818 = shared_memory_53[l_808];
const __hip_bfloat16 l_819 = __hip_bfloat16(l_818);
buffer_2[l_817] = l_819;
}
const uint32 l_820 = threadIdxGlobal + uint32(384);
const uint32 l_821 = l_820 / uint32(32);
const uint32 l_822 = l_782 + l_821;
const uint32 l_823 = l_820 % uint32(32);
const uint32 l_824 = l_783 + l_823;
const bool l_825 = l_822 < l_3;
const bool l_826 = l_824 < l_4;
const bool l_827 = l_825 && l_826;
if (l_827) {
const uint32 l_828 = l_822 * l_4;
const uint32 l_829 = l_828 + l_824;
const float l_830 = shared_memory_53[l_820];
const __hip_bfloat16 l_831 = __hip_bfloat16(l_830);
buffer_2[l_829] = l_831;
}
__syncthreads();


}
