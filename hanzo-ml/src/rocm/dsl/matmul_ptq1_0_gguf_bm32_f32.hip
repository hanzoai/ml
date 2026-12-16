#include <hip/hip_runtime.h>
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

struct __align__(16) float_4 {
    float i_0;
    float i_1;
    float i_2;
    float i_3;
};

struct __align__(4) __half_2 {
    __half i_0;
    __half i_1;
};

struct info_st {
    uint32 static_meta[8];
};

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
        

extern "C" __global__ void __launch_bounds__(128) matmul_ptq1_0_gguf_f_f32(
    const uint32* __restrict__ buffer_0, const float_4* __restrict__ buffer_1, float* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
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
uint32 l_mut_121;
uint32 l_mut_271;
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
half16_t frag_b_585;
half16_t frag_b_591;
half16_t frag_a_597;
half16_t frag_b_603;
half16_t frag_b_609;
half16_t frag_a_615;
const uint32 l_95 = l_mut_65 * uint32(4);
const uint32 l_96 = l_95 + l_mut_94;
const uint32 l_97 = l_96 * uint32(8);
const uint32 l_98 = uint32(2) * l_mut_94;
const uint32 l_99 = l_98 + l_47;
const uint32 l_100 = l_42 + l_97;
const float_4 l_101 = buffer_1[l_100];
const uint32 l_102 = l_100 + uint32(1);
const float_4 l_103 = buffer_1[l_102];
const float l_104 = l_101.i_0;
const __half l_105 = __half(l_104);
l_arr_54[uint32(0)] = l_105;
const float l_106 = l_103.i_0;
const __half l_107 = __half(l_106);
l_arr_54[uint32(4)] = l_107;
const float l_108 = l_101.i_1;
const __half l_109 = __half(l_108);
l_arr_54[uint32(1)] = l_109;
const float l_110 = l_103.i_1;
const __half l_111 = __half(l_110);
l_arr_54[uint32(5)] = l_111;
const float l_112 = l_101.i_2;
const __half l_113 = __half(l_112);
l_arr_54[uint32(2)] = l_113;
const float l_114 = l_103.i_2;
const __half l_115 = __half(l_114);
l_arr_54[uint32(6)] = l_115;
const float l_116 = l_101.i_3;
const __half l_117 = __half(l_116);
l_arr_54[uint32(3)] = l_117;
const float l_118 = l_103.i_3;
const __half l_119 = __half(l_118);
l_arr_54[uint32(7)] = l_119;
const bool l_120 = l_99 < uint32(5);
if (l_120) {
l_mut_121 = uint32(1);
const bool l_122 = l_99 == uint32(1);
if (l_122) {
l_mut_121 = uint32(3);
} else {
const bool l_123 = l_99 == uint32(2);
if (l_123) {
l_mut_121 = uint32(9);
} else {
const bool l_124 = l_99 == uint32(3);
if (l_124) {
l_mut_121 = uint32(27);
} else {
const bool l_125 = l_99 == uint32(4);
if (l_125) {
l_mut_121 = uint32(81);
}
}
}
}
const uint32 l_126 = l_mut_38 >> uint32(0);
const uint32 l_127 = l_126 & uint32(255);
const uint32 l_128 = l_127 * l_mut_121;
const uint32 l_129 = l_128 & uint32(255);
const uint32 l_130 = l_129 * uint32(3);
const uint32 l_131 = l_130 >> uint32(8);
const __half l_132 = __half(l_131);
const __half l_133 = l_132 * l_mut_72;
const __half l_134 = l_133 - l_mut_72;
l_arr_55[uint32(0)] = l_134;
const uint32 l_135 = l_mut_16 >> uint32(0);
const uint32 l_136 = l_135 & uint32(255);
const uint32 l_137 = l_136 * l_mut_121;
const uint32 l_138 = l_137 & uint32(255);
const uint32 l_139 = l_138 * uint32(3);
const uint32 l_140 = l_139 >> uint32(8);
const __half l_141 = __half(l_140);
const __half l_142 = l_141 * l_mut_72;
const __half l_143 = l_142 - l_mut_72;
l_arr_55[uint32(4)] = l_143;
const uint32 l_144 = l_mut_66 >> uint32(0);
const uint32 l_145 = l_144 & uint32(255);
const uint32 l_146 = l_145 * l_mut_121;
const uint32 l_147 = l_146 & uint32(255);
const uint32 l_148 = l_147 * uint32(3);
const uint32 l_149 = l_148 >> uint32(8);
const __half l_150 = __half(l_149);
const __half l_151 = l_150 * l_mut_72;
const __half l_152 = l_151 - l_mut_72;
l_arr_55[uint32(8)] = l_152;
const uint32 l_153 = l_mut_67 >> uint32(0);
const uint32 l_154 = l_153 & uint32(255);
const uint32 l_155 = l_154 * l_mut_121;
const uint32 l_156 = l_155 & uint32(255);
const uint32 l_157 = l_156 * uint32(3);
const uint32 l_158 = l_157 >> uint32(8);
const __half l_159 = __half(l_158);
const __half l_160 = l_159 * l_mut_72;
const __half l_161 = l_160 - l_mut_72;
l_arr_55[uint32(12)] = l_161;
const uint32 l_162 = l_mut_38 >> uint32(8);
const uint32 l_163 = l_162 & uint32(255);
const uint32 l_164 = l_163 * l_mut_121;
const uint32 l_165 = l_164 & uint32(255);
const uint32 l_166 = l_165 * uint32(3);
const uint32 l_167 = l_166 >> uint32(8);
const __half l_168 = __half(l_167);
const __half l_169 = l_168 * l_mut_72;
const __half l_170 = l_169 - l_mut_72;
l_arr_55[uint32(1)] = l_170;
const uint32 l_171 = l_mut_16 >> uint32(8);
const uint32 l_172 = l_171 & uint32(255);
const uint32 l_173 = l_172 * l_mut_121;
const uint32 l_174 = l_173 & uint32(255);
const uint32 l_175 = l_174 * uint32(3);
const uint32 l_176 = l_175 >> uint32(8);
const __half l_177 = __half(l_176);
const __half l_178 = l_177 * l_mut_72;
const __half l_179 = l_178 - l_mut_72;
l_arr_55[uint32(5)] = l_179;
const uint32 l_180 = l_mut_66 >> uint32(8);
const uint32 l_181 = l_180 & uint32(255);
const uint32 l_182 = l_181 * l_mut_121;
const uint32 l_183 = l_182 & uint32(255);
const uint32 l_184 = l_183 * uint32(3);
const uint32 l_185 = l_184 >> uint32(8);
const __half l_186 = __half(l_185);
const __half l_187 = l_186 * l_mut_72;
const __half l_188 = l_187 - l_mut_72;
l_arr_55[uint32(9)] = l_188;
const uint32 l_189 = l_mut_67 >> uint32(8);
const uint32 l_190 = l_189 & uint32(255);
const uint32 l_191 = l_190 * l_mut_121;
const uint32 l_192 = l_191 & uint32(255);
const uint32 l_193 = l_192 * uint32(3);
const uint32 l_194 = l_193 >> uint32(8);
const __half l_195 = __half(l_194);
const __half l_196 = l_195 * l_mut_72;
const __half l_197 = l_196 - l_mut_72;
l_arr_55[uint32(13)] = l_197;
const uint32 l_198 = l_mut_38 >> uint32(16);
const uint32 l_199 = l_198 & uint32(255);
const uint32 l_200 = l_199 * l_mut_121;
const uint32 l_201 = l_200 & uint32(255);
const uint32 l_202 = l_201 * uint32(3);
const uint32 l_203 = l_202 >> uint32(8);
const __half l_204 = __half(l_203);
const __half l_205 = l_204 * l_mut_72;
const __half l_206 = l_205 - l_mut_72;
l_arr_55[uint32(2)] = l_206;
const uint32 l_207 = l_mut_16 >> uint32(16);
const uint32 l_208 = l_207 & uint32(255);
const uint32 l_209 = l_208 * l_mut_121;
const uint32 l_210 = l_209 & uint32(255);
const uint32 l_211 = l_210 * uint32(3);
const uint32 l_212 = l_211 >> uint32(8);
const __half l_213 = __half(l_212);
const __half l_214 = l_213 * l_mut_72;
const __half l_215 = l_214 - l_mut_72;
l_arr_55[uint32(6)] = l_215;
const uint32 l_216 = l_mut_66 >> uint32(16);
const uint32 l_217 = l_216 & uint32(255);
const uint32 l_218 = l_217 * l_mut_121;
const uint32 l_219 = l_218 & uint32(255);
const uint32 l_220 = l_219 * uint32(3);
const uint32 l_221 = l_220 >> uint32(8);
const __half l_222 = __half(l_221);
const __half l_223 = l_222 * l_mut_72;
const __half l_224 = l_223 - l_mut_72;
l_arr_55[uint32(10)] = l_224;
const uint32 l_225 = l_mut_67 >> uint32(16);
const uint32 l_226 = l_225 & uint32(255);
const uint32 l_227 = l_226 * l_mut_121;
const uint32 l_228 = l_227 & uint32(255);
const uint32 l_229 = l_228 * uint32(3);
const uint32 l_230 = l_229 >> uint32(8);
const __half l_231 = __half(l_230);
const __half l_232 = l_231 * l_mut_72;
const __half l_233 = l_232 - l_mut_72;
l_arr_55[uint32(14)] = l_233;
const uint32 l_234 = l_mut_38 >> uint32(24);
const uint32 l_235 = l_234 & uint32(255);
const uint32 l_236 = l_235 * l_mut_121;
const uint32 l_237 = l_236 & uint32(255);
const uint32 l_238 = l_237 * uint32(3);
const uint32 l_239 = l_238 >> uint32(8);
const __half l_240 = __half(l_239);
const __half l_241 = l_240 * l_mut_72;
const __half l_242 = l_241 - l_mut_72;
l_arr_55[uint32(3)] = l_242;
const uint32 l_243 = l_mut_16 >> uint32(24);
const uint32 l_244 = l_243 & uint32(255);
const uint32 l_245 = l_244 * l_mut_121;
const uint32 l_246 = l_245 & uint32(255);
const uint32 l_247 = l_246 * uint32(3);
const uint32 l_248 = l_247 >> uint32(8);
const __half l_249 = __half(l_248);
const __half l_250 = l_249 * l_mut_72;
const __half l_251 = l_250 - l_mut_72;
l_arr_55[uint32(7)] = l_251;
const uint32 l_252 = l_mut_66 >> uint32(24);
const uint32 l_253 = l_252 & uint32(255);
const uint32 l_254 = l_253 * l_mut_121;
const uint32 l_255 = l_254 & uint32(255);
const uint32 l_256 = l_255 * uint32(3);
const uint32 l_257 = l_256 >> uint32(8);
const __half l_258 = __half(l_257);
const __half l_259 = l_258 * l_mut_72;
const __half l_260 = l_259 - l_mut_72;
l_arr_55[uint32(11)] = l_260;
const uint32 l_261 = l_mut_67 >> uint32(24);
const uint32 l_262 = l_261 & uint32(255);
const uint32 l_263 = l_262 * l_mut_121;
const uint32 l_264 = l_263 & uint32(255);
const uint32 l_265 = l_264 * uint32(3);
const uint32 l_266 = l_265 >> uint32(8);
const __half l_267 = __half(l_266);
const __half l_268 = l_267 * l_mut_72;
const __half l_269 = l_268 - l_mut_72;
l_arr_55[uint32(15)] = l_269;
} else {
const bool l_270 = l_99 < uint32(7);
if (l_270) {
l_mut_121 = uint32(1);
l_mut_271 = uint32(3);
const bool l_272 = l_99 == uint32(6);
if (l_272) {
l_mut_121 = uint32(9);
l_mut_271 = uint32(27);
}
const uint32 l_273 = l_mut_68 >> uint32(0);
const uint32 l_274 = l_273 & uint32(255);
const uint32 l_275 = l_mut_69 >> uint32(0);
const uint32 l_276 = l_275 & uint32(255);
const uint32 l_277 = l_274 * l_mut_121;
const uint32 l_278 = l_277 & uint32(255);
const uint32 l_279 = l_278 * uint32(3);
const uint32 l_280 = l_279 >> uint32(8);
const __half l_281 = __half(l_280);
const __half l_282 = l_281 * l_mut_72;
const __half l_283 = l_282 - l_mut_72;
l_arr_55[uint32(0)] = l_283;
const uint32 l_284 = l_276 * l_mut_121;
const uint32 l_285 = l_284 & uint32(255);
const uint32 l_286 = l_285 * uint32(3);
const uint32 l_287 = l_286 >> uint32(8);
const __half l_288 = __half(l_287);
const __half l_289 = l_288 * l_mut_72;
const __half l_290 = l_289 - l_mut_72;
l_arr_55[uint32(4)] = l_290;
const uint32 l_291 = l_274 * l_mut_271;
const uint32 l_292 = l_291 & uint32(255);
const uint32 l_293 = l_292 * uint32(3);
const uint32 l_294 = l_293 >> uint32(8);
const __half l_295 = __half(l_294);
const __half l_296 = l_295 * l_mut_72;
const __half l_297 = l_296 - l_mut_72;
l_arr_55[uint32(8)] = l_297;
const uint32 l_298 = l_276 * l_mut_271;
const uint32 l_299 = l_298 & uint32(255);
const uint32 l_300 = l_299 * uint32(3);
const uint32 l_301 = l_300 >> uint32(8);
const __half l_302 = __half(l_301);
const __half l_303 = l_302 * l_mut_72;
const __half l_304 = l_303 - l_mut_72;
l_arr_55[uint32(12)] = l_304;
const uint32 l_305 = l_mut_68 >> uint32(8);
const uint32 l_306 = l_305 & uint32(255);
const uint32 l_307 = l_mut_69 >> uint32(8);
const uint32 l_308 = l_307 & uint32(255);
const uint32 l_309 = l_306 * l_mut_121;
const uint32 l_310 = l_309 & uint32(255);
const uint32 l_311 = l_310 * uint32(3);
const uint32 l_312 = l_311 >> uint32(8);
const __half l_313 = __half(l_312);
const __half l_314 = l_313 * l_mut_72;
const __half l_315 = l_314 - l_mut_72;
l_arr_55[uint32(1)] = l_315;
const uint32 l_316 = l_308 * l_mut_121;
const uint32 l_317 = l_316 & uint32(255);
const uint32 l_318 = l_317 * uint32(3);
const uint32 l_319 = l_318 >> uint32(8);
const __half l_320 = __half(l_319);
const __half l_321 = l_320 * l_mut_72;
const __half l_322 = l_321 - l_mut_72;
l_arr_55[uint32(5)] = l_322;
const uint32 l_323 = l_306 * l_mut_271;
const uint32 l_324 = l_323 & uint32(255);
const uint32 l_325 = l_324 * uint32(3);
const uint32 l_326 = l_325 >> uint32(8);
const __half l_327 = __half(l_326);
const __half l_328 = l_327 * l_mut_72;
const __half l_329 = l_328 - l_mut_72;
l_arr_55[uint32(9)] = l_329;
const uint32 l_330 = l_308 * l_mut_271;
const uint32 l_331 = l_330 & uint32(255);
const uint32 l_332 = l_331 * uint32(3);
const uint32 l_333 = l_332 >> uint32(8);
const __half l_334 = __half(l_333);
const __half l_335 = l_334 * l_mut_72;
const __half l_336 = l_335 - l_mut_72;
l_arr_55[uint32(13)] = l_336;
const uint32 l_337 = l_mut_68 >> uint32(16);
const uint32 l_338 = l_337 & uint32(255);
const uint32 l_339 = l_mut_69 >> uint32(16);
const uint32 l_340 = l_339 & uint32(255);
const uint32 l_341 = l_338 * l_mut_121;
const uint32 l_342 = l_341 & uint32(255);
const uint32 l_343 = l_342 * uint32(3);
const uint32 l_344 = l_343 >> uint32(8);
const __half l_345 = __half(l_344);
const __half l_346 = l_345 * l_mut_72;
const __half l_347 = l_346 - l_mut_72;
l_arr_55[uint32(2)] = l_347;
const uint32 l_348 = l_340 * l_mut_121;
const uint32 l_349 = l_348 & uint32(255);
const uint32 l_350 = l_349 * uint32(3);
const uint32 l_351 = l_350 >> uint32(8);
const __half l_352 = __half(l_351);
const __half l_353 = l_352 * l_mut_72;
const __half l_354 = l_353 - l_mut_72;
l_arr_55[uint32(6)] = l_354;
const uint32 l_355 = l_338 * l_mut_271;
const uint32 l_356 = l_355 & uint32(255);
const uint32 l_357 = l_356 * uint32(3);
const uint32 l_358 = l_357 >> uint32(8);
const __half l_359 = __half(l_358);
const __half l_360 = l_359 * l_mut_72;
const __half l_361 = l_360 - l_mut_72;
l_arr_55[uint32(10)] = l_361;
const uint32 l_362 = l_340 * l_mut_271;
const uint32 l_363 = l_362 & uint32(255);
const uint32 l_364 = l_363 * uint32(3);
const uint32 l_365 = l_364 >> uint32(8);
const __half l_366 = __half(l_365);
const __half l_367 = l_366 * l_mut_72;
const __half l_368 = l_367 - l_mut_72;
l_arr_55[uint32(14)] = l_368;
const uint32 l_369 = l_mut_68 >> uint32(24);
const uint32 l_370 = l_369 & uint32(255);
const uint32 l_371 = l_mut_69 >> uint32(24);
const uint32 l_372 = l_371 & uint32(255);
const uint32 l_373 = l_370 * l_mut_121;
const uint32 l_374 = l_373 & uint32(255);
const uint32 l_375 = l_374 * uint32(3);
const uint32 l_376 = l_375 >> uint32(8);
const __half l_377 = __half(l_376);
const __half l_378 = l_377 * l_mut_72;
const __half l_379 = l_378 - l_mut_72;
l_arr_55[uint32(3)] = l_379;
const uint32 l_380 = l_372 * l_mut_121;
const uint32 l_381 = l_380 & uint32(255);
const uint32 l_382 = l_381 * uint32(3);
const uint32 l_383 = l_382 >> uint32(8);
const __half l_384 = __half(l_383);
const __half l_385 = l_384 * l_mut_72;
const __half l_386 = l_385 - l_mut_72;
l_arr_55[uint32(7)] = l_386;
const uint32 l_387 = l_370 * l_mut_271;
const uint32 l_388 = l_387 & uint32(255);
const uint32 l_389 = l_388 * uint32(3);
const uint32 l_390 = l_389 >> uint32(8);
const __half l_391 = __half(l_390);
const __half l_392 = l_391 * l_mut_72;
const __half l_393 = l_392 - l_mut_72;
l_arr_55[uint32(11)] = l_393;
const uint32 l_394 = l_372 * l_mut_271;
const uint32 l_395 = l_394 & uint32(255);
const uint32 l_396 = l_395 * uint32(3);
const uint32 l_397 = l_396 >> uint32(8);
const __half l_398 = __half(l_397);
const __half l_399 = l_398 * l_mut_72;
const __half l_400 = l_399 - l_mut_72;
l_arr_55[uint32(15)] = l_400;
} else {
const uint32 l_401 = l_mut_70 & uint32(255);
const uint32 l_402 = l_mut_70 >> uint32(8);
const uint32 l_403 = l_402 & uint32(255);
l_mut_271 = uint32(1);
const uint32 l_404 = l_mut_68 >> uint32(0);
const uint32 l_405 = l_404 & uint32(255);
const uint32 l_406 = l_405 * uint32(81);
const uint32 l_407 = l_406 & uint32(255);
const uint32 l_408 = l_407 * uint32(3);
const uint32 l_409 = l_408 >> uint32(8);
const __half l_410 = __half(l_409);
const __half l_411 = l_410 * l_mut_72;
const __half l_412 = l_411 - l_mut_72;
l_arr_55[uint32(0)] = l_412;
const uint32 l_413 = l_mut_69 >> uint32(0);
const uint32 l_414 = l_413 & uint32(255);
const uint32 l_415 = l_414 * uint32(81);
const uint32 l_416 = l_415 & uint32(255);
const uint32 l_417 = l_416 * uint32(3);
const uint32 l_418 = l_417 >> uint32(8);
const __half l_419 = __half(l_418);
const __half l_420 = l_419 * l_mut_72;
const __half l_421 = l_420 - l_mut_72;
l_arr_55[uint32(4)] = l_421;
const uint32 l_422 = l_401 * l_mut_271;
const uint32 l_423 = l_422 & uint32(255);
const uint32 l_424 = l_423 * uint32(3);
const uint32 l_425 = l_424 >> uint32(8);
const __half l_426 = __half(l_425);
const __half l_427 = l_426 * l_mut_72;
const __half l_428 = l_427 - l_mut_72;
l_arr_55[uint32(8)] = l_428;
const uint32 l_429 = l_403 * l_mut_271;
const uint32 l_430 = l_429 & uint32(255);
const uint32 l_431 = l_430 * uint32(3);
const uint32 l_432 = l_431 >> uint32(8);
const __half l_433 = __half(l_432);
const __half l_434 = l_433 * l_mut_72;
const __half l_435 = l_434 - l_mut_72;
l_arr_55[uint32(9)] = l_435;
l_mut_271 = l_mut_271 * uint32(3);
const uint32 l_436 = l_mut_68 >> uint32(8);
const uint32 l_437 = l_436 & uint32(255);
const uint32 l_438 = l_437 * uint32(81);
const uint32 l_439 = l_438 & uint32(255);
const uint32 l_440 = l_439 * uint32(3);
const uint32 l_441 = l_440 >> uint32(8);
const __half l_442 = __half(l_441);
const __half l_443 = l_442 * l_mut_72;
const __half l_444 = l_443 - l_mut_72;
l_arr_55[uint32(1)] = l_444;
const uint32 l_445 = l_mut_69 >> uint32(8);
const uint32 l_446 = l_445 & uint32(255);
const uint32 l_447 = l_446 * uint32(81);
const uint32 l_448 = l_447 & uint32(255);
const uint32 l_449 = l_448 * uint32(3);
const uint32 l_450 = l_449 >> uint32(8);
const __half l_451 = __half(l_450);
const __half l_452 = l_451 * l_mut_72;
const __half l_453 = l_452 - l_mut_72;
l_arr_55[uint32(5)] = l_453;
const uint32 l_454 = l_401 * l_mut_271;
const uint32 l_455 = l_454 & uint32(255);
const uint32 l_456 = l_455 * uint32(3);
const uint32 l_457 = l_456 >> uint32(8);
const __half l_458 = __half(l_457);
const __half l_459 = l_458 * l_mut_72;
const __half l_460 = l_459 - l_mut_72;
l_arr_55[uint32(10)] = l_460;
const uint32 l_461 = l_403 * l_mut_271;
const uint32 l_462 = l_461 & uint32(255);
const uint32 l_463 = l_462 * uint32(3);
const uint32 l_464 = l_463 >> uint32(8);
const __half l_465 = __half(l_464);
const __half l_466 = l_465 * l_mut_72;
const __half l_467 = l_466 - l_mut_72;
l_arr_55[uint32(11)] = l_467;
l_mut_271 = l_mut_271 * uint32(3);
const uint32 l_468 = l_mut_68 >> uint32(16);
const uint32 l_469 = l_468 & uint32(255);
const uint32 l_470 = l_469 * uint32(81);
const uint32 l_471 = l_470 & uint32(255);
const uint32 l_472 = l_471 * uint32(3);
const uint32 l_473 = l_472 >> uint32(8);
const __half l_474 = __half(l_473);
const __half l_475 = l_474 * l_mut_72;
const __half l_476 = l_475 - l_mut_72;
l_arr_55[uint32(2)] = l_476;
const uint32 l_477 = l_mut_69 >> uint32(16);
const uint32 l_478 = l_477 & uint32(255);
const uint32 l_479 = l_478 * uint32(81);
const uint32 l_480 = l_479 & uint32(255);
const uint32 l_481 = l_480 * uint32(3);
const uint32 l_482 = l_481 >> uint32(8);
const __half l_483 = __half(l_482);
const __half l_484 = l_483 * l_mut_72;
const __half l_485 = l_484 - l_mut_72;
l_arr_55[uint32(6)] = l_485;
const uint32 l_486 = l_401 * l_mut_271;
const uint32 l_487 = l_486 & uint32(255);
const uint32 l_488 = l_487 * uint32(3);
const uint32 l_489 = l_488 >> uint32(8);
const __half l_490 = __half(l_489);
const __half l_491 = l_490 * l_mut_72;
const __half l_492 = l_491 - l_mut_72;
l_arr_55[uint32(12)] = l_492;
const uint32 l_493 = l_403 * l_mut_271;
const uint32 l_494 = l_493 & uint32(255);
const uint32 l_495 = l_494 * uint32(3);
const uint32 l_496 = l_495 >> uint32(8);
const __half l_497 = __half(l_496);
const __half l_498 = l_497 * l_mut_72;
const __half l_499 = l_498 - l_mut_72;
l_arr_55[uint32(13)] = l_499;
l_mut_271 = l_mut_271 * uint32(3);
const uint32 l_500 = l_mut_68 >> uint32(24);
const uint32 l_501 = l_500 & uint32(255);
const uint32 l_502 = l_501 * uint32(81);
const uint32 l_503 = l_502 & uint32(255);
const uint32 l_504 = l_503 * uint32(3);
const uint32 l_505 = l_504 >> uint32(8);
const __half l_506 = __half(l_505);
const __half l_507 = l_506 * l_mut_72;
const __half l_508 = l_507 - l_mut_72;
l_arr_55[uint32(3)] = l_508;
const uint32 l_509 = l_mut_69 >> uint32(24);
const uint32 l_510 = l_509 & uint32(255);
const uint32 l_511 = l_510 * uint32(81);
const uint32 l_512 = l_511 & uint32(255);
const uint32 l_513 = l_512 * uint32(3);
const uint32 l_514 = l_513 >> uint32(8);
const __half l_515 = __half(l_514);
const __half l_516 = l_515 * l_mut_72;
const __half l_517 = l_516 - l_mut_72;
l_arr_55[uint32(7)] = l_517;
const uint32 l_518 = l_401 * l_mut_271;
const uint32 l_519 = l_518 & uint32(255);
const uint32 l_520 = l_519 * uint32(3);
const uint32 l_521 = l_520 >> uint32(8);
const __half l_522 = __half(l_521);
const __half l_523 = l_522 * l_mut_72;
const __half l_524 = l_523 - l_mut_72;
l_arr_55[uint32(14)] = l_524;
const uint32 l_525 = l_403 * l_mut_271;
const uint32 l_526 = l_525 & uint32(255);
const uint32 l_527 = l_526 * uint32(3);
const uint32 l_528 = l_527 >> uint32(8);
const __half l_529 = __half(l_528);
const __half l_530 = l_529 * l_mut_72;
const __half l_531 = l_530 - l_mut_72;
l_arr_55[uint32(15)] = l_531;
l_mut_271 = l_mut_271 * uint32(3);
}
}
__syncthreads();

const uint32 l_532 = l_59 + uint32(0);
const __half l_533 = l_arr_54[uint32(0)];
shared_memory_56[l_532] = l_533;
const uint32 l_534 = l_59 + uint32(1);
const __half l_535 = l_arr_54[uint32(1)];
shared_memory_56[l_534] = l_535;
const uint32 l_536 = l_59 + uint32(2);
const __half l_537 = l_arr_54[uint32(2)];
shared_memory_56[l_536] = l_537;
const uint32 l_538 = l_59 + uint32(3);
const __half l_539 = l_arr_54[uint32(3)];
shared_memory_56[l_538] = l_539;
const uint32 l_540 = l_59 + uint32(4);
const __half l_541 = l_arr_54[uint32(4)];
shared_memory_56[l_540] = l_541;
const uint32 l_542 = l_59 + uint32(5);
const __half l_543 = l_arr_54[uint32(5)];
shared_memory_56[l_542] = l_543;
const uint32 l_544 = l_59 + uint32(6);
const __half l_545 = l_arr_54[uint32(6)];
shared_memory_56[l_544] = l_545;
const uint32 l_546 = l_59 + uint32(7);
const __half l_547 = l_arr_54[uint32(7)];
shared_memory_56[l_546] = l_547;
const uint32 l_548 = l_62 + uint32(0);
const __half l_549 = l_arr_55[uint32(0)];
shared_memory_57[l_548] = l_549;
const uint32 l_550 = l_62 + uint32(1);
const __half l_551 = l_arr_55[uint32(1)];
shared_memory_57[l_550] = l_551;
const uint32 l_552 = l_62 + uint32(2);
const __half l_553 = l_arr_55[uint32(2)];
shared_memory_57[l_552] = l_553;
const uint32 l_554 = l_62 + uint32(3);
const __half l_555 = l_arr_55[uint32(3)];
shared_memory_57[l_554] = l_555;
const uint32 l_556 = l_62 + uint32(4);
const __half l_557 = l_arr_55[uint32(4)];
shared_memory_57[l_556] = l_557;
const uint32 l_558 = l_62 + uint32(5);
const __half l_559 = l_arr_55[uint32(5)];
shared_memory_57[l_558] = l_559;
const uint32 l_560 = l_62 + uint32(6);
const __half l_561 = l_arr_55[uint32(6)];
shared_memory_57[l_560] = l_561;
const uint32 l_562 = l_62 + uint32(7);
const __half l_563 = l_arr_55[uint32(7)];
shared_memory_57[l_562] = l_563;
const uint32 l_564 = l_62 + uint32(8);
const __half l_565 = l_arr_55[uint32(8)];
shared_memory_57[l_564] = l_565;
const uint32 l_566 = l_62 + uint32(9);
const __half l_567 = l_arr_55[uint32(9)];
shared_memory_57[l_566] = l_567;
const uint32 l_568 = l_62 + uint32(10);
const __half l_569 = l_arr_55[uint32(10)];
shared_memory_57[l_568] = l_569;
const uint32 l_570 = l_62 + uint32(11);
const __half l_571 = l_arr_55[uint32(11)];
shared_memory_57[l_570] = l_571;
const uint32 l_572 = l_62 + uint32(12);
const __half l_573 = l_arr_55[uint32(12)];
shared_memory_57[l_572] = l_573;
const uint32 l_574 = l_62 + uint32(13);
const __half l_575 = l_arr_55[uint32(13)];
shared_memory_57[l_574] = l_575;
const uint32 l_576 = l_62 + uint32(14);
const __half l_577 = l_arr_55[uint32(14)];
shared_memory_57[l_576] = l_577;
const uint32 l_578 = l_62 + uint32(15);
const __half l_579 = l_arr_55[uint32(15)];
shared_memory_57[l_578] = l_579;
__syncthreads();

const uint32 l_580 = l_2 * uint32(32);
const uint32 l_581 = l_580 + uint32(0);
const uint32 l_582 = l_581 * uint32(40);
const uint32 l_583 = l_582 + uint32(0);
const uint32 l_584 = uint32(2560) - l_583;
__half *_tmp_0 = shared_memory_57 + l_583;
wmma_load___half_b_16x16x16_col_(frag_b_585, _tmp_0, uint32(40));
const uint32 l_586 = l_2 * uint32(32);
const uint32 l_587 = l_586 + uint32(16);
const uint32 l_588 = l_587 * uint32(40);
const uint32 l_589 = l_588 + uint32(0);
const uint32 l_590 = uint32(2560) - l_589;
__half *_tmp_1 = shared_memory_57 + l_589;
wmma_load___half_b_16x16x16_col_(frag_b_591, _tmp_1, uint32(40));
const uint32 l_592 = l_1 * uint32(16);
const uint32 l_593 = l_592 + uint32(0);
const uint32 l_594 = l_593 * uint32(40);
const uint32 l_595 = l_594 + uint32(0);
const uint32 l_596 = uint32(1280) - l_595;
__half *_tmp_2 = shared_memory_56 + l_595;
wmma_load___half_a_16x16x16_row_(frag_a_597, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_597, frag_b_585, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_597, frag_b_591, frag_acc_64, frag_acc_64);
const uint32 l_598 = l_2 * uint32(32);
const uint32 l_599 = l_598 + uint32(0);
const uint32 l_600 = l_599 * uint32(40);
const uint32 l_601 = l_600 + uint32(16);
const uint32 l_602 = uint32(2560) - l_601;
__half *_tmp_3 = shared_memory_57 + l_601;
wmma_load___half_b_16x16x16_col_(frag_b_603, _tmp_3, uint32(40));
const uint32 l_604 = l_2 * uint32(32);
const uint32 l_605 = l_604 + uint32(16);
const uint32 l_606 = l_605 * uint32(40);
const uint32 l_607 = l_606 + uint32(16);
const uint32 l_608 = uint32(2560) - l_607;
__half *_tmp_4 = shared_memory_57 + l_607;
wmma_load___half_b_16x16x16_col_(frag_b_609, _tmp_4, uint32(40));
const uint32 l_610 = l_1 * uint32(16);
const uint32 l_611 = l_610 + uint32(0);
const uint32 l_612 = l_611 * uint32(40);
const uint32 l_613 = l_612 + uint32(16);
const uint32 l_614 = uint32(1280) - l_613;
__half *_tmp_5 = shared_memory_56 + l_613;
wmma_load___half_a_16x16x16_row_(frag_a_615, _tmp_5, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_615, frag_b_603, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_615, frag_b_609, frag_acc_64, frag_acc_64);
}
}
const bool l_616 = l_0 == uint32(0);
if (l_616) {
float *_tmp_6 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_6, uint32(32));
float *_tmp_7 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_7, uint32(32));
}
const uint32 l_617 = l_mut_7 + uint32(0);
const uint32 l_618 = l_617 + uint32(0);
const uint32 l_619 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_620 = threadIdxGlobal + uint32(0);
const uint32 l_621 = l_620 / uint32(32);
const uint32 l_622 = l_618 + l_621;
const uint32 l_623 = l_620 % uint32(32);
const uint32 l_624 = l_619 + l_623;
const bool l_625 = l_622 < l_3;
const bool l_626 = l_624 < l_4;
const bool l_627 = l_625 && l_626;
if (l_627) {
const uint32 l_628 = l_622 * l_4;
const uint32 l_629 = l_628 + l_624;
const float l_630 = shared_memory_53[l_620];
buffer_2[l_629] = l_630;
}
const uint32 l_631 = threadIdxGlobal + uint32(128);
const uint32 l_632 = l_631 / uint32(32);
const uint32 l_633 = l_618 + l_632;
const uint32 l_634 = l_631 % uint32(32);
const uint32 l_635 = l_619 + l_634;
const bool l_636 = l_633 < l_3;
const bool l_637 = l_635 < l_4;
const bool l_638 = l_636 && l_637;
if (l_638) {
const uint32 l_639 = l_633 * l_4;
const uint32 l_640 = l_639 + l_635;
const float l_641 = shared_memory_53[l_631];
buffer_2[l_640] = l_641;
}
const uint32 l_642 = threadIdxGlobal + uint32(256);
const uint32 l_643 = l_642 / uint32(32);
const uint32 l_644 = l_618 + l_643;
const uint32 l_645 = l_642 % uint32(32);
const uint32 l_646 = l_619 + l_645;
const bool l_647 = l_644 < l_3;
const bool l_648 = l_646 < l_4;
const bool l_649 = l_647 && l_648;
if (l_649) {
const uint32 l_650 = l_644 * l_4;
const uint32 l_651 = l_650 + l_646;
const float l_652 = shared_memory_53[l_642];
buffer_2[l_651] = l_652;
}
const uint32 l_653 = threadIdxGlobal + uint32(384);
const uint32 l_654 = l_653 / uint32(32);
const uint32 l_655 = l_618 + l_654;
const uint32 l_656 = l_653 % uint32(32);
const uint32 l_657 = l_619 + l_656;
const bool l_658 = l_655 < l_3;
const bool l_659 = l_657 < l_4;
const bool l_660 = l_658 && l_659;
if (l_660) {
const uint32 l_661 = l_655 * l_4;
const uint32 l_662 = l_661 + l_657;
const float l_663 = shared_memory_53[l_653];
buffer_2[l_662] = l_663;
}
__syncthreads();

const bool l_664 = l_0 == uint32(1);
if (l_664) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_665 = l_mut_7 + uint32(0);
const uint32 l_666 = l_665 + uint32(0);
const uint32 l_667 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_668 = threadIdxGlobal + uint32(0);
const uint32 l_669 = l_668 / uint32(32);
const uint32 l_670 = l_666 + l_669;
const uint32 l_671 = l_668 % uint32(32);
const uint32 l_672 = l_667 + l_671;
const bool l_673 = l_670 < l_3;
const bool l_674 = l_672 < l_4;
const bool l_675 = l_673 && l_674;
if (l_675) {
const uint32 l_676 = l_670 * l_4;
const uint32 l_677 = l_676 + l_672;
const float l_678 = shared_memory_53[l_668];
buffer_2[l_677] = l_678;
}
const uint32 l_679 = threadIdxGlobal + uint32(128);
const uint32 l_680 = l_679 / uint32(32);
const uint32 l_681 = l_666 + l_680;
const uint32 l_682 = l_679 % uint32(32);
const uint32 l_683 = l_667 + l_682;
const bool l_684 = l_681 < l_3;
const bool l_685 = l_683 < l_4;
const bool l_686 = l_684 && l_685;
if (l_686) {
const uint32 l_687 = l_681 * l_4;
const uint32 l_688 = l_687 + l_683;
const float l_689 = shared_memory_53[l_679];
buffer_2[l_688] = l_689;
}
const uint32 l_690 = threadIdxGlobal + uint32(256);
const uint32 l_691 = l_690 / uint32(32);
const uint32 l_692 = l_666 + l_691;
const uint32 l_693 = l_690 % uint32(32);
const uint32 l_694 = l_667 + l_693;
const bool l_695 = l_692 < l_3;
const bool l_696 = l_694 < l_4;
const bool l_697 = l_695 && l_696;
if (l_697) {
const uint32 l_698 = l_692 * l_4;
const uint32 l_699 = l_698 + l_694;
const float l_700 = shared_memory_53[l_690];
buffer_2[l_699] = l_700;
}
const uint32 l_701 = threadIdxGlobal + uint32(384);
const uint32 l_702 = l_701 / uint32(32);
const uint32 l_703 = l_666 + l_702;
const uint32 l_704 = l_701 % uint32(32);
const uint32 l_705 = l_667 + l_704;
const bool l_706 = l_703 < l_3;
const bool l_707 = l_705 < l_4;
const bool l_708 = l_706 && l_707;
if (l_708) {
const uint32 l_709 = l_703 * l_4;
const uint32 l_710 = l_709 + l_705;
const float l_711 = shared_memory_53[l_701];
buffer_2[l_710] = l_711;
}
__syncthreads();

const bool l_712 = l_0 == uint32(2);
if (l_712) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_11, uint32(32));
}
const uint32 l_713 = l_mut_7 + uint32(16);
const uint32 l_714 = l_713 + uint32(0);
const uint32 l_715 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_716 = threadIdxGlobal + uint32(0);
const uint32 l_717 = l_716 / uint32(32);
const uint32 l_718 = l_714 + l_717;
const uint32 l_719 = l_716 % uint32(32);
const uint32 l_720 = l_715 + l_719;
const bool l_721 = l_718 < l_3;
const bool l_722 = l_720 < l_4;
const bool l_723 = l_721 && l_722;
if (l_723) {
const uint32 l_724 = l_718 * l_4;
const uint32 l_725 = l_724 + l_720;
const float l_726 = shared_memory_53[l_716];
buffer_2[l_725] = l_726;
}
const uint32 l_727 = threadIdxGlobal + uint32(128);
const uint32 l_728 = l_727 / uint32(32);
const uint32 l_729 = l_714 + l_728;
const uint32 l_730 = l_727 % uint32(32);
const uint32 l_731 = l_715 + l_730;
const bool l_732 = l_729 < l_3;
const bool l_733 = l_731 < l_4;
const bool l_734 = l_732 && l_733;
if (l_734) {
const uint32 l_735 = l_729 * l_4;
const uint32 l_736 = l_735 + l_731;
const float l_737 = shared_memory_53[l_727];
buffer_2[l_736] = l_737;
}
const uint32 l_738 = threadIdxGlobal + uint32(256);
const uint32 l_739 = l_738 / uint32(32);
const uint32 l_740 = l_714 + l_739;
const uint32 l_741 = l_738 % uint32(32);
const uint32 l_742 = l_715 + l_741;
const bool l_743 = l_740 < l_3;
const bool l_744 = l_742 < l_4;
const bool l_745 = l_743 && l_744;
if (l_745) {
const uint32 l_746 = l_740 * l_4;
const uint32 l_747 = l_746 + l_742;
const float l_748 = shared_memory_53[l_738];
buffer_2[l_747] = l_748;
}
const uint32 l_749 = threadIdxGlobal + uint32(384);
const uint32 l_750 = l_749 / uint32(32);
const uint32 l_751 = l_714 + l_750;
const uint32 l_752 = l_749 % uint32(32);
const uint32 l_753 = l_715 + l_752;
const bool l_754 = l_751 < l_3;
const bool l_755 = l_753 < l_4;
const bool l_756 = l_754 && l_755;
if (l_756) {
const uint32 l_757 = l_751 * l_4;
const uint32 l_758 = l_757 + l_753;
const float l_759 = shared_memory_53[l_749];
buffer_2[l_758] = l_759;
}
__syncthreads();

const bool l_760 = l_0 == uint32(3);
if (l_760) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_761 = l_mut_7 + uint32(16);
const uint32 l_762 = l_761 + uint32(0);
const uint32 l_763 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_764 = threadIdxGlobal + uint32(0);
const uint32 l_765 = l_764 / uint32(32);
const uint32 l_766 = l_762 + l_765;
const uint32 l_767 = l_764 % uint32(32);
const uint32 l_768 = l_763 + l_767;
const bool l_769 = l_766 < l_3;
const bool l_770 = l_768 < l_4;
const bool l_771 = l_769 && l_770;
if (l_771) {
const uint32 l_772 = l_766 * l_4;
const uint32 l_773 = l_772 + l_768;
const float l_774 = shared_memory_53[l_764];
buffer_2[l_773] = l_774;
}
const uint32 l_775 = threadIdxGlobal + uint32(128);
const uint32 l_776 = l_775 / uint32(32);
const uint32 l_777 = l_762 + l_776;
const uint32 l_778 = l_775 % uint32(32);
const uint32 l_779 = l_763 + l_778;
const bool l_780 = l_777 < l_3;
const bool l_781 = l_779 < l_4;
const bool l_782 = l_780 && l_781;
if (l_782) {
const uint32 l_783 = l_777 * l_4;
const uint32 l_784 = l_783 + l_779;
const float l_785 = shared_memory_53[l_775];
buffer_2[l_784] = l_785;
}
const uint32 l_786 = threadIdxGlobal + uint32(256);
const uint32 l_787 = l_786 / uint32(32);
const uint32 l_788 = l_762 + l_787;
const uint32 l_789 = l_786 % uint32(32);
const uint32 l_790 = l_763 + l_789;
const bool l_791 = l_788 < l_3;
const bool l_792 = l_790 < l_4;
const bool l_793 = l_791 && l_792;
if (l_793) {
const uint32 l_794 = l_788 * l_4;
const uint32 l_795 = l_794 + l_790;
const float l_796 = shared_memory_53[l_786];
buffer_2[l_795] = l_796;
}
const uint32 l_797 = threadIdxGlobal + uint32(384);
const uint32 l_798 = l_797 / uint32(32);
const uint32 l_799 = l_762 + l_798;
const uint32 l_800 = l_797 % uint32(32);
const uint32 l_801 = l_763 + l_800;
const bool l_802 = l_799 < l_3;
const bool l_803 = l_801 < l_4;
const bool l_804 = l_802 && l_803;
if (l_804) {
const uint32 l_805 = l_799 * l_4;
const uint32 l_806 = l_805 + l_801;
const float l_807 = shared_memory_53[l_797];
buffer_2[l_806] = l_807;
}
__syncthreads();


}
