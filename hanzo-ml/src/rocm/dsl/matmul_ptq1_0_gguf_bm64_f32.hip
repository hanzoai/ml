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
// Shared array size: 2560, 5120 bytes
__half *shared_memory_56 = reinterpret_cast<__half*>(&dynamic_shared_mem[2048]);
// Shared array size: 2560, 5120 bytes
__half *shared_memory_57 = reinterpret_cast<__half*>(&dynamic_shared_mem[7168]);
__half l_arr_54[16];

__half l_arr_55[16];

float8_t frag_acc_63;
float8_t frag_acc_64;
float8_t frag_acc_65;
float8_t frag_acc_66;
uint32 l_mut_7;
uint32 l_mut_9;
uint32 l_mut_16;
uint32 l_mut_38;
uint32 l_mut_68;
uint32 l_mut_69;
uint32 l_mut_70;
uint32 l_mut_71;
uint32 l_mut_72;
__half l_mut_74;
uint32 l_mut_143;
uint32 l_mut_293;
const uint32 l_0 = threadIdxGlobal / uint32(32);
const uint32 l_1 = l_0 / uint32(2);
const uint32 l_2 = l_0 % uint32(2);
const uint32 l_3 = buffer_3[uint32(0)];
const uint32 l_4 = buffer_3[uint32(1)];
const uint32 l_5 = buffer_3[uint32(2)];
const uint32 l_6 = blockIdx.x * uint32(64);
l_mut_7 = l_6;
const uint32 l_8 = blockIdx.y * uint32(64);
l_mut_9 = l_8;
const uint32 l_10 = blockIdx.y * gridDim.x;
const uint32 l_11 = l_10 + blockIdx.x;
const uint32 l_12 = uint32(4) * gridDim.y;
const uint32 l_13 = l_11 / l_12;
const uint32 l_14 = l_13 * uint32(4);
const uint32 l_15 = gridDim.x - l_14;
l_mut_16 = l_15;
const bool l_17 = l_mut_16 > uint32(4);
if (l_17) {
l_mut_16 = uint32(4);
}
const uint32 l_18 = l_11 % l_12;
const uint32 l_19 = l_18 % l_mut_16;
const uint32 l_20 = l_14 + l_19;
const uint32 l_21 = l_20 * uint32(64);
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
wmma_fill_float_c_16x16x16_(frag_acc_65, float(0.0));
wmma_fill_float_c_16x16x16_(frag_acc_66, float(0.0));

for (uint32 l_mut_67 = uint32(0); l_mut_67 < l_24; ++l_mut_67) {
l_mut_38 = uint32(0);
l_mut_16 = uint32(0);
l_mut_68 = uint32(0);
l_mut_69 = uint32(0);
l_mut_70 = uint32(0);
l_mut_71 = uint32(0);
l_mut_72 = uint32(0);
const __half l_73 = __half(float(0.0));
l_mut_74 = l_73;
const bool l_75 = threadIdxGlobal < uint32(128);
const bool l_76 = bool(true) || l_75;
if (l_76) {
const uint32 l_77 = l_52 + l_mut_67;
const uint32 l_78 = uint32(7) * l_77;
const uint32 l_79 = buffer_0[l_78];
l_mut_38 = l_79;
const uint32 l_80 = l_78 + uint32(1);
const uint32 l_81 = buffer_0[l_80];
l_mut_16 = l_81;
const uint32 l_82 = l_78 + uint32(2);
const uint32 l_83 = buffer_0[l_82];
l_mut_68 = l_83;
const uint32 l_84 = l_78 + uint32(3);
const uint32 l_85 = buffer_0[l_84];
l_mut_69 = l_85;
const uint32 l_86 = l_78 + uint32(4);
const uint32 l_87 = buffer_0[l_86];
l_mut_70 = l_87;
const uint32 l_88 = l_78 + uint32(5);
const uint32 l_89 = buffer_0[l_88];
l_mut_71 = l_89;
const uint32 l_90 = l_78 + uint32(6);
const uint32 l_91 = buffer_0[l_90];
l_mut_72 = l_91;
const uint32 l_92 = l_mut_72 >> uint32(16);
const uint32 l_93 = l_92 & uint32(65535);
const __half_2 l_94 = reinterpret_cast<__half_2 const&>(l_93);
const __half l_95 = l_94.i_0;
l_mut_74 = l_95;
}

for (uint32 l_mut_96 = uint32(0); l_mut_96 < uint32(4); ++l_mut_96) {
half16_t frag_b_624;
half16_t frag_b_630;
half16_t frag_a_636;
half16_t frag_a_642;
half16_t frag_b_648;
half16_t frag_b_654;
half16_t frag_a_660;
half16_t frag_a_666;
const uint32 l_97 = l_mut_67 * uint32(4);
const uint32 l_98 = l_97 + l_mut_96;
const uint32 l_99 = l_98 * uint32(8);
const uint32 l_100 = uint32(2) * l_mut_96;
const uint32 l_101 = l_100 + l_47;
const uint32 l_102 = l_42 + l_99;
const float_4 l_103 = buffer_1[l_102];
const uint32 l_104 = l_102 + uint32(1);
const float_4 l_105 = buffer_1[l_104];
const float l_106 = l_103.i_0;
const __half l_107 = __half(l_106);
l_arr_54[uint32(0)] = l_107;
const float l_108 = l_105.i_0;
const __half l_109 = __half(l_108);
l_arr_54[uint32(4)] = l_109;
const float l_110 = l_103.i_1;
const __half l_111 = __half(l_110);
l_arr_54[uint32(1)] = l_111;
const float l_112 = l_105.i_1;
const __half l_113 = __half(l_112);
l_arr_54[uint32(5)] = l_113;
const float l_114 = l_103.i_2;
const __half l_115 = __half(l_114);
l_arr_54[uint32(2)] = l_115;
const float l_116 = l_105.i_2;
const __half l_117 = __half(l_116);
l_arr_54[uint32(6)] = l_117;
const float l_118 = l_103.i_3;
const __half l_119 = __half(l_118);
l_arr_54[uint32(3)] = l_119;
const float l_120 = l_105.i_3;
const __half l_121 = __half(l_120);
l_arr_54[uint32(7)] = l_121;
const uint32 l_122 = l_45 + l_99;
const float_4 l_123 = buffer_1[l_122];
const uint32 l_124 = l_122 + uint32(1);
const float_4 l_125 = buffer_1[l_124];
const float l_126 = l_123.i_0;
const __half l_127 = __half(l_126);
l_arr_54[uint32(8)] = l_127;
const float l_128 = l_125.i_0;
const __half l_129 = __half(l_128);
l_arr_54[uint32(12)] = l_129;
const float l_130 = l_123.i_1;
const __half l_131 = __half(l_130);
l_arr_54[uint32(9)] = l_131;
const float l_132 = l_125.i_1;
const __half l_133 = __half(l_132);
l_arr_54[uint32(13)] = l_133;
const float l_134 = l_123.i_2;
const __half l_135 = __half(l_134);
l_arr_54[uint32(10)] = l_135;
const float l_136 = l_125.i_2;
const __half l_137 = __half(l_136);
l_arr_54[uint32(14)] = l_137;
const float l_138 = l_123.i_3;
const __half l_139 = __half(l_138);
l_arr_54[uint32(11)] = l_139;
const float l_140 = l_125.i_3;
const __half l_141 = __half(l_140);
l_arr_54[uint32(15)] = l_141;
const bool l_142 = l_101 < uint32(5);
if (l_142) {
l_mut_143 = uint32(1);
const bool l_144 = l_101 == uint32(1);
if (l_144) {
l_mut_143 = uint32(3);
} else {
const bool l_145 = l_101 == uint32(2);
if (l_145) {
l_mut_143 = uint32(9);
} else {
const bool l_146 = l_101 == uint32(3);
if (l_146) {
l_mut_143 = uint32(27);
} else {
const bool l_147 = l_101 == uint32(4);
if (l_147) {
l_mut_143 = uint32(81);
}
}
}
}
const uint32 l_148 = l_mut_38 >> uint32(0);
const uint32 l_149 = l_148 & uint32(255);
const uint32 l_150 = l_149 * l_mut_143;
const uint32 l_151 = l_150 & uint32(255);
const uint32 l_152 = l_151 * uint32(3);
const uint32 l_153 = l_152 >> uint32(8);
const __half l_154 = __half(l_153);
const __half l_155 = l_154 * l_mut_74;
const __half l_156 = l_155 - l_mut_74;
l_arr_55[uint32(0)] = l_156;
const uint32 l_157 = l_mut_16 >> uint32(0);
const uint32 l_158 = l_157 & uint32(255);
const uint32 l_159 = l_158 * l_mut_143;
const uint32 l_160 = l_159 & uint32(255);
const uint32 l_161 = l_160 * uint32(3);
const uint32 l_162 = l_161 >> uint32(8);
const __half l_163 = __half(l_162);
const __half l_164 = l_163 * l_mut_74;
const __half l_165 = l_164 - l_mut_74;
l_arr_55[uint32(4)] = l_165;
const uint32 l_166 = l_mut_68 >> uint32(0);
const uint32 l_167 = l_166 & uint32(255);
const uint32 l_168 = l_167 * l_mut_143;
const uint32 l_169 = l_168 & uint32(255);
const uint32 l_170 = l_169 * uint32(3);
const uint32 l_171 = l_170 >> uint32(8);
const __half l_172 = __half(l_171);
const __half l_173 = l_172 * l_mut_74;
const __half l_174 = l_173 - l_mut_74;
l_arr_55[uint32(8)] = l_174;
const uint32 l_175 = l_mut_69 >> uint32(0);
const uint32 l_176 = l_175 & uint32(255);
const uint32 l_177 = l_176 * l_mut_143;
const uint32 l_178 = l_177 & uint32(255);
const uint32 l_179 = l_178 * uint32(3);
const uint32 l_180 = l_179 >> uint32(8);
const __half l_181 = __half(l_180);
const __half l_182 = l_181 * l_mut_74;
const __half l_183 = l_182 - l_mut_74;
l_arr_55[uint32(12)] = l_183;
const uint32 l_184 = l_mut_38 >> uint32(8);
const uint32 l_185 = l_184 & uint32(255);
const uint32 l_186 = l_185 * l_mut_143;
const uint32 l_187 = l_186 & uint32(255);
const uint32 l_188 = l_187 * uint32(3);
const uint32 l_189 = l_188 >> uint32(8);
const __half l_190 = __half(l_189);
const __half l_191 = l_190 * l_mut_74;
const __half l_192 = l_191 - l_mut_74;
l_arr_55[uint32(1)] = l_192;
const uint32 l_193 = l_mut_16 >> uint32(8);
const uint32 l_194 = l_193 & uint32(255);
const uint32 l_195 = l_194 * l_mut_143;
const uint32 l_196 = l_195 & uint32(255);
const uint32 l_197 = l_196 * uint32(3);
const uint32 l_198 = l_197 >> uint32(8);
const __half l_199 = __half(l_198);
const __half l_200 = l_199 * l_mut_74;
const __half l_201 = l_200 - l_mut_74;
l_arr_55[uint32(5)] = l_201;
const uint32 l_202 = l_mut_68 >> uint32(8);
const uint32 l_203 = l_202 & uint32(255);
const uint32 l_204 = l_203 * l_mut_143;
const uint32 l_205 = l_204 & uint32(255);
const uint32 l_206 = l_205 * uint32(3);
const uint32 l_207 = l_206 >> uint32(8);
const __half l_208 = __half(l_207);
const __half l_209 = l_208 * l_mut_74;
const __half l_210 = l_209 - l_mut_74;
l_arr_55[uint32(9)] = l_210;
const uint32 l_211 = l_mut_69 >> uint32(8);
const uint32 l_212 = l_211 & uint32(255);
const uint32 l_213 = l_212 * l_mut_143;
const uint32 l_214 = l_213 & uint32(255);
const uint32 l_215 = l_214 * uint32(3);
const uint32 l_216 = l_215 >> uint32(8);
const __half l_217 = __half(l_216);
const __half l_218 = l_217 * l_mut_74;
const __half l_219 = l_218 - l_mut_74;
l_arr_55[uint32(13)] = l_219;
const uint32 l_220 = l_mut_38 >> uint32(16);
const uint32 l_221 = l_220 & uint32(255);
const uint32 l_222 = l_221 * l_mut_143;
const uint32 l_223 = l_222 & uint32(255);
const uint32 l_224 = l_223 * uint32(3);
const uint32 l_225 = l_224 >> uint32(8);
const __half l_226 = __half(l_225);
const __half l_227 = l_226 * l_mut_74;
const __half l_228 = l_227 - l_mut_74;
l_arr_55[uint32(2)] = l_228;
const uint32 l_229 = l_mut_16 >> uint32(16);
const uint32 l_230 = l_229 & uint32(255);
const uint32 l_231 = l_230 * l_mut_143;
const uint32 l_232 = l_231 & uint32(255);
const uint32 l_233 = l_232 * uint32(3);
const uint32 l_234 = l_233 >> uint32(8);
const __half l_235 = __half(l_234);
const __half l_236 = l_235 * l_mut_74;
const __half l_237 = l_236 - l_mut_74;
l_arr_55[uint32(6)] = l_237;
const uint32 l_238 = l_mut_68 >> uint32(16);
const uint32 l_239 = l_238 & uint32(255);
const uint32 l_240 = l_239 * l_mut_143;
const uint32 l_241 = l_240 & uint32(255);
const uint32 l_242 = l_241 * uint32(3);
const uint32 l_243 = l_242 >> uint32(8);
const __half l_244 = __half(l_243);
const __half l_245 = l_244 * l_mut_74;
const __half l_246 = l_245 - l_mut_74;
l_arr_55[uint32(10)] = l_246;
const uint32 l_247 = l_mut_69 >> uint32(16);
const uint32 l_248 = l_247 & uint32(255);
const uint32 l_249 = l_248 * l_mut_143;
const uint32 l_250 = l_249 & uint32(255);
const uint32 l_251 = l_250 * uint32(3);
const uint32 l_252 = l_251 >> uint32(8);
const __half l_253 = __half(l_252);
const __half l_254 = l_253 * l_mut_74;
const __half l_255 = l_254 - l_mut_74;
l_arr_55[uint32(14)] = l_255;
const uint32 l_256 = l_mut_38 >> uint32(24);
const uint32 l_257 = l_256 & uint32(255);
const uint32 l_258 = l_257 * l_mut_143;
const uint32 l_259 = l_258 & uint32(255);
const uint32 l_260 = l_259 * uint32(3);
const uint32 l_261 = l_260 >> uint32(8);
const __half l_262 = __half(l_261);
const __half l_263 = l_262 * l_mut_74;
const __half l_264 = l_263 - l_mut_74;
l_arr_55[uint32(3)] = l_264;
const uint32 l_265 = l_mut_16 >> uint32(24);
const uint32 l_266 = l_265 & uint32(255);
const uint32 l_267 = l_266 * l_mut_143;
const uint32 l_268 = l_267 & uint32(255);
const uint32 l_269 = l_268 * uint32(3);
const uint32 l_270 = l_269 >> uint32(8);
const __half l_271 = __half(l_270);
const __half l_272 = l_271 * l_mut_74;
const __half l_273 = l_272 - l_mut_74;
l_arr_55[uint32(7)] = l_273;
const uint32 l_274 = l_mut_68 >> uint32(24);
const uint32 l_275 = l_274 & uint32(255);
const uint32 l_276 = l_275 * l_mut_143;
const uint32 l_277 = l_276 & uint32(255);
const uint32 l_278 = l_277 * uint32(3);
const uint32 l_279 = l_278 >> uint32(8);
const __half l_280 = __half(l_279);
const __half l_281 = l_280 * l_mut_74;
const __half l_282 = l_281 - l_mut_74;
l_arr_55[uint32(11)] = l_282;
const uint32 l_283 = l_mut_69 >> uint32(24);
const uint32 l_284 = l_283 & uint32(255);
const uint32 l_285 = l_284 * l_mut_143;
const uint32 l_286 = l_285 & uint32(255);
const uint32 l_287 = l_286 * uint32(3);
const uint32 l_288 = l_287 >> uint32(8);
const __half l_289 = __half(l_288);
const __half l_290 = l_289 * l_mut_74;
const __half l_291 = l_290 - l_mut_74;
l_arr_55[uint32(15)] = l_291;
} else {
const bool l_292 = l_101 < uint32(7);
if (l_292) {
l_mut_143 = uint32(1);
l_mut_293 = uint32(3);
const bool l_294 = l_101 == uint32(6);
if (l_294) {
l_mut_143 = uint32(9);
l_mut_293 = uint32(27);
}
const uint32 l_295 = l_mut_70 >> uint32(0);
const uint32 l_296 = l_295 & uint32(255);
const uint32 l_297 = l_mut_71 >> uint32(0);
const uint32 l_298 = l_297 & uint32(255);
const uint32 l_299 = l_296 * l_mut_143;
const uint32 l_300 = l_299 & uint32(255);
const uint32 l_301 = l_300 * uint32(3);
const uint32 l_302 = l_301 >> uint32(8);
const __half l_303 = __half(l_302);
const __half l_304 = l_303 * l_mut_74;
const __half l_305 = l_304 - l_mut_74;
l_arr_55[uint32(0)] = l_305;
const uint32 l_306 = l_298 * l_mut_143;
const uint32 l_307 = l_306 & uint32(255);
const uint32 l_308 = l_307 * uint32(3);
const uint32 l_309 = l_308 >> uint32(8);
const __half l_310 = __half(l_309);
const __half l_311 = l_310 * l_mut_74;
const __half l_312 = l_311 - l_mut_74;
l_arr_55[uint32(4)] = l_312;
const uint32 l_313 = l_296 * l_mut_293;
const uint32 l_314 = l_313 & uint32(255);
const uint32 l_315 = l_314 * uint32(3);
const uint32 l_316 = l_315 >> uint32(8);
const __half l_317 = __half(l_316);
const __half l_318 = l_317 * l_mut_74;
const __half l_319 = l_318 - l_mut_74;
l_arr_55[uint32(8)] = l_319;
const uint32 l_320 = l_298 * l_mut_293;
const uint32 l_321 = l_320 & uint32(255);
const uint32 l_322 = l_321 * uint32(3);
const uint32 l_323 = l_322 >> uint32(8);
const __half l_324 = __half(l_323);
const __half l_325 = l_324 * l_mut_74;
const __half l_326 = l_325 - l_mut_74;
l_arr_55[uint32(12)] = l_326;
const uint32 l_327 = l_mut_70 >> uint32(8);
const uint32 l_328 = l_327 & uint32(255);
const uint32 l_329 = l_mut_71 >> uint32(8);
const uint32 l_330 = l_329 & uint32(255);
const uint32 l_331 = l_328 * l_mut_143;
const uint32 l_332 = l_331 & uint32(255);
const uint32 l_333 = l_332 * uint32(3);
const uint32 l_334 = l_333 >> uint32(8);
const __half l_335 = __half(l_334);
const __half l_336 = l_335 * l_mut_74;
const __half l_337 = l_336 - l_mut_74;
l_arr_55[uint32(1)] = l_337;
const uint32 l_338 = l_330 * l_mut_143;
const uint32 l_339 = l_338 & uint32(255);
const uint32 l_340 = l_339 * uint32(3);
const uint32 l_341 = l_340 >> uint32(8);
const __half l_342 = __half(l_341);
const __half l_343 = l_342 * l_mut_74;
const __half l_344 = l_343 - l_mut_74;
l_arr_55[uint32(5)] = l_344;
const uint32 l_345 = l_328 * l_mut_293;
const uint32 l_346 = l_345 & uint32(255);
const uint32 l_347 = l_346 * uint32(3);
const uint32 l_348 = l_347 >> uint32(8);
const __half l_349 = __half(l_348);
const __half l_350 = l_349 * l_mut_74;
const __half l_351 = l_350 - l_mut_74;
l_arr_55[uint32(9)] = l_351;
const uint32 l_352 = l_330 * l_mut_293;
const uint32 l_353 = l_352 & uint32(255);
const uint32 l_354 = l_353 * uint32(3);
const uint32 l_355 = l_354 >> uint32(8);
const __half l_356 = __half(l_355);
const __half l_357 = l_356 * l_mut_74;
const __half l_358 = l_357 - l_mut_74;
l_arr_55[uint32(13)] = l_358;
const uint32 l_359 = l_mut_70 >> uint32(16);
const uint32 l_360 = l_359 & uint32(255);
const uint32 l_361 = l_mut_71 >> uint32(16);
const uint32 l_362 = l_361 & uint32(255);
const uint32 l_363 = l_360 * l_mut_143;
const uint32 l_364 = l_363 & uint32(255);
const uint32 l_365 = l_364 * uint32(3);
const uint32 l_366 = l_365 >> uint32(8);
const __half l_367 = __half(l_366);
const __half l_368 = l_367 * l_mut_74;
const __half l_369 = l_368 - l_mut_74;
l_arr_55[uint32(2)] = l_369;
const uint32 l_370 = l_362 * l_mut_143;
const uint32 l_371 = l_370 & uint32(255);
const uint32 l_372 = l_371 * uint32(3);
const uint32 l_373 = l_372 >> uint32(8);
const __half l_374 = __half(l_373);
const __half l_375 = l_374 * l_mut_74;
const __half l_376 = l_375 - l_mut_74;
l_arr_55[uint32(6)] = l_376;
const uint32 l_377 = l_360 * l_mut_293;
const uint32 l_378 = l_377 & uint32(255);
const uint32 l_379 = l_378 * uint32(3);
const uint32 l_380 = l_379 >> uint32(8);
const __half l_381 = __half(l_380);
const __half l_382 = l_381 * l_mut_74;
const __half l_383 = l_382 - l_mut_74;
l_arr_55[uint32(10)] = l_383;
const uint32 l_384 = l_362 * l_mut_293;
const uint32 l_385 = l_384 & uint32(255);
const uint32 l_386 = l_385 * uint32(3);
const uint32 l_387 = l_386 >> uint32(8);
const __half l_388 = __half(l_387);
const __half l_389 = l_388 * l_mut_74;
const __half l_390 = l_389 - l_mut_74;
l_arr_55[uint32(14)] = l_390;
const uint32 l_391 = l_mut_70 >> uint32(24);
const uint32 l_392 = l_391 & uint32(255);
const uint32 l_393 = l_mut_71 >> uint32(24);
const uint32 l_394 = l_393 & uint32(255);
const uint32 l_395 = l_392 * l_mut_143;
const uint32 l_396 = l_395 & uint32(255);
const uint32 l_397 = l_396 * uint32(3);
const uint32 l_398 = l_397 >> uint32(8);
const __half l_399 = __half(l_398);
const __half l_400 = l_399 * l_mut_74;
const __half l_401 = l_400 - l_mut_74;
l_arr_55[uint32(3)] = l_401;
const uint32 l_402 = l_394 * l_mut_143;
const uint32 l_403 = l_402 & uint32(255);
const uint32 l_404 = l_403 * uint32(3);
const uint32 l_405 = l_404 >> uint32(8);
const __half l_406 = __half(l_405);
const __half l_407 = l_406 * l_mut_74;
const __half l_408 = l_407 - l_mut_74;
l_arr_55[uint32(7)] = l_408;
const uint32 l_409 = l_392 * l_mut_293;
const uint32 l_410 = l_409 & uint32(255);
const uint32 l_411 = l_410 * uint32(3);
const uint32 l_412 = l_411 >> uint32(8);
const __half l_413 = __half(l_412);
const __half l_414 = l_413 * l_mut_74;
const __half l_415 = l_414 - l_mut_74;
l_arr_55[uint32(11)] = l_415;
const uint32 l_416 = l_394 * l_mut_293;
const uint32 l_417 = l_416 & uint32(255);
const uint32 l_418 = l_417 * uint32(3);
const uint32 l_419 = l_418 >> uint32(8);
const __half l_420 = __half(l_419);
const __half l_421 = l_420 * l_mut_74;
const __half l_422 = l_421 - l_mut_74;
l_arr_55[uint32(15)] = l_422;
} else {
const uint32 l_423 = l_mut_72 & uint32(255);
const uint32 l_424 = l_mut_72 >> uint32(8);
const uint32 l_425 = l_424 & uint32(255);
l_mut_293 = uint32(1);
const uint32 l_426 = l_mut_70 >> uint32(0);
const uint32 l_427 = l_426 & uint32(255);
const uint32 l_428 = l_427 * uint32(81);
const uint32 l_429 = l_428 & uint32(255);
const uint32 l_430 = l_429 * uint32(3);
const uint32 l_431 = l_430 >> uint32(8);
const __half l_432 = __half(l_431);
const __half l_433 = l_432 * l_mut_74;
const __half l_434 = l_433 - l_mut_74;
l_arr_55[uint32(0)] = l_434;
const uint32 l_435 = l_mut_71 >> uint32(0);
const uint32 l_436 = l_435 & uint32(255);
const uint32 l_437 = l_436 * uint32(81);
const uint32 l_438 = l_437 & uint32(255);
const uint32 l_439 = l_438 * uint32(3);
const uint32 l_440 = l_439 >> uint32(8);
const __half l_441 = __half(l_440);
const __half l_442 = l_441 * l_mut_74;
const __half l_443 = l_442 - l_mut_74;
l_arr_55[uint32(4)] = l_443;
const uint32 l_444 = l_423 * l_mut_293;
const uint32 l_445 = l_444 & uint32(255);
const uint32 l_446 = l_445 * uint32(3);
const uint32 l_447 = l_446 >> uint32(8);
const __half l_448 = __half(l_447);
const __half l_449 = l_448 * l_mut_74;
const __half l_450 = l_449 - l_mut_74;
l_arr_55[uint32(8)] = l_450;
const uint32 l_451 = l_425 * l_mut_293;
const uint32 l_452 = l_451 & uint32(255);
const uint32 l_453 = l_452 * uint32(3);
const uint32 l_454 = l_453 >> uint32(8);
const __half l_455 = __half(l_454);
const __half l_456 = l_455 * l_mut_74;
const __half l_457 = l_456 - l_mut_74;
l_arr_55[uint32(9)] = l_457;
l_mut_293 = l_mut_293 * uint32(3);
const uint32 l_458 = l_mut_70 >> uint32(8);
const uint32 l_459 = l_458 & uint32(255);
const uint32 l_460 = l_459 * uint32(81);
const uint32 l_461 = l_460 & uint32(255);
const uint32 l_462 = l_461 * uint32(3);
const uint32 l_463 = l_462 >> uint32(8);
const __half l_464 = __half(l_463);
const __half l_465 = l_464 * l_mut_74;
const __half l_466 = l_465 - l_mut_74;
l_arr_55[uint32(1)] = l_466;
const uint32 l_467 = l_mut_71 >> uint32(8);
const uint32 l_468 = l_467 & uint32(255);
const uint32 l_469 = l_468 * uint32(81);
const uint32 l_470 = l_469 & uint32(255);
const uint32 l_471 = l_470 * uint32(3);
const uint32 l_472 = l_471 >> uint32(8);
const __half l_473 = __half(l_472);
const __half l_474 = l_473 * l_mut_74;
const __half l_475 = l_474 - l_mut_74;
l_arr_55[uint32(5)] = l_475;
const uint32 l_476 = l_423 * l_mut_293;
const uint32 l_477 = l_476 & uint32(255);
const uint32 l_478 = l_477 * uint32(3);
const uint32 l_479 = l_478 >> uint32(8);
const __half l_480 = __half(l_479);
const __half l_481 = l_480 * l_mut_74;
const __half l_482 = l_481 - l_mut_74;
l_arr_55[uint32(10)] = l_482;
const uint32 l_483 = l_425 * l_mut_293;
const uint32 l_484 = l_483 & uint32(255);
const uint32 l_485 = l_484 * uint32(3);
const uint32 l_486 = l_485 >> uint32(8);
const __half l_487 = __half(l_486);
const __half l_488 = l_487 * l_mut_74;
const __half l_489 = l_488 - l_mut_74;
l_arr_55[uint32(11)] = l_489;
l_mut_293 = l_mut_293 * uint32(3);
const uint32 l_490 = l_mut_70 >> uint32(16);
const uint32 l_491 = l_490 & uint32(255);
const uint32 l_492 = l_491 * uint32(81);
const uint32 l_493 = l_492 & uint32(255);
const uint32 l_494 = l_493 * uint32(3);
const uint32 l_495 = l_494 >> uint32(8);
const __half l_496 = __half(l_495);
const __half l_497 = l_496 * l_mut_74;
const __half l_498 = l_497 - l_mut_74;
l_arr_55[uint32(2)] = l_498;
const uint32 l_499 = l_mut_71 >> uint32(16);
const uint32 l_500 = l_499 & uint32(255);
const uint32 l_501 = l_500 * uint32(81);
const uint32 l_502 = l_501 & uint32(255);
const uint32 l_503 = l_502 * uint32(3);
const uint32 l_504 = l_503 >> uint32(8);
const __half l_505 = __half(l_504);
const __half l_506 = l_505 * l_mut_74;
const __half l_507 = l_506 - l_mut_74;
l_arr_55[uint32(6)] = l_507;
const uint32 l_508 = l_423 * l_mut_293;
const uint32 l_509 = l_508 & uint32(255);
const uint32 l_510 = l_509 * uint32(3);
const uint32 l_511 = l_510 >> uint32(8);
const __half l_512 = __half(l_511);
const __half l_513 = l_512 * l_mut_74;
const __half l_514 = l_513 - l_mut_74;
l_arr_55[uint32(12)] = l_514;
const uint32 l_515 = l_425 * l_mut_293;
const uint32 l_516 = l_515 & uint32(255);
const uint32 l_517 = l_516 * uint32(3);
const uint32 l_518 = l_517 >> uint32(8);
const __half l_519 = __half(l_518);
const __half l_520 = l_519 * l_mut_74;
const __half l_521 = l_520 - l_mut_74;
l_arr_55[uint32(13)] = l_521;
l_mut_293 = l_mut_293 * uint32(3);
const uint32 l_522 = l_mut_70 >> uint32(24);
const uint32 l_523 = l_522 & uint32(255);
const uint32 l_524 = l_523 * uint32(81);
const uint32 l_525 = l_524 & uint32(255);
const uint32 l_526 = l_525 * uint32(3);
const uint32 l_527 = l_526 >> uint32(8);
const __half l_528 = __half(l_527);
const __half l_529 = l_528 * l_mut_74;
const __half l_530 = l_529 - l_mut_74;
l_arr_55[uint32(3)] = l_530;
const uint32 l_531 = l_mut_71 >> uint32(24);
const uint32 l_532 = l_531 & uint32(255);
const uint32 l_533 = l_532 * uint32(81);
const uint32 l_534 = l_533 & uint32(255);
const uint32 l_535 = l_534 * uint32(3);
const uint32 l_536 = l_535 >> uint32(8);
const __half l_537 = __half(l_536);
const __half l_538 = l_537 * l_mut_74;
const __half l_539 = l_538 - l_mut_74;
l_arr_55[uint32(7)] = l_539;
const uint32 l_540 = l_423 * l_mut_293;
const uint32 l_541 = l_540 & uint32(255);
const uint32 l_542 = l_541 * uint32(3);
const uint32 l_543 = l_542 >> uint32(8);
const __half l_544 = __half(l_543);
const __half l_545 = l_544 * l_mut_74;
const __half l_546 = l_545 - l_mut_74;
l_arr_55[uint32(14)] = l_546;
const uint32 l_547 = l_425 * l_mut_293;
const uint32 l_548 = l_547 & uint32(255);
const uint32 l_549 = l_548 * uint32(3);
const uint32 l_550 = l_549 >> uint32(8);
const __half l_551 = __half(l_550);
const __half l_552 = l_551 * l_mut_74;
const __half l_553 = l_552 - l_mut_74;
l_arr_55[uint32(15)] = l_553;
l_mut_293 = l_mut_293 * uint32(3);
}
}
__syncthreads();

const uint32 l_554 = l_59 + uint32(0);
const __half l_555 = l_arr_54[uint32(0)];
shared_memory_56[l_554] = l_555;
const uint32 l_556 = l_59 + uint32(1);
const __half l_557 = l_arr_54[uint32(1)];
shared_memory_56[l_556] = l_557;
const uint32 l_558 = l_59 + uint32(2);
const __half l_559 = l_arr_54[uint32(2)];
shared_memory_56[l_558] = l_559;
const uint32 l_560 = l_59 + uint32(3);
const __half l_561 = l_arr_54[uint32(3)];
shared_memory_56[l_560] = l_561;
const uint32 l_562 = l_59 + uint32(4);
const __half l_563 = l_arr_54[uint32(4)];
shared_memory_56[l_562] = l_563;
const uint32 l_564 = l_59 + uint32(5);
const __half l_565 = l_arr_54[uint32(5)];
shared_memory_56[l_564] = l_565;
const uint32 l_566 = l_59 + uint32(6);
const __half l_567 = l_arr_54[uint32(6)];
shared_memory_56[l_566] = l_567;
const uint32 l_568 = l_59 + uint32(7);
const __half l_569 = l_arr_54[uint32(7)];
shared_memory_56[l_568] = l_569;
const uint32 l_570 = l_59 + uint32(1280);
const uint32 l_571 = l_570 + uint32(0);
const __half l_572 = l_arr_54[uint32(8)];
shared_memory_56[l_571] = l_572;
const uint32 l_573 = l_570 + uint32(1);
const __half l_574 = l_arr_54[uint32(9)];
shared_memory_56[l_573] = l_574;
const uint32 l_575 = l_570 + uint32(2);
const __half l_576 = l_arr_54[uint32(10)];
shared_memory_56[l_575] = l_576;
const uint32 l_577 = l_570 + uint32(3);
const __half l_578 = l_arr_54[uint32(11)];
shared_memory_56[l_577] = l_578;
const uint32 l_579 = l_570 + uint32(4);
const __half l_580 = l_arr_54[uint32(12)];
shared_memory_56[l_579] = l_580;
const uint32 l_581 = l_570 + uint32(5);
const __half l_582 = l_arr_54[uint32(13)];
shared_memory_56[l_581] = l_582;
const uint32 l_583 = l_570 + uint32(6);
const __half l_584 = l_arr_54[uint32(14)];
shared_memory_56[l_583] = l_584;
const uint32 l_585 = l_570 + uint32(7);
const __half l_586 = l_arr_54[uint32(15)];
shared_memory_56[l_585] = l_586;
const uint32 l_587 = l_62 + uint32(0);
const __half l_588 = l_arr_55[uint32(0)];
shared_memory_57[l_587] = l_588;
const uint32 l_589 = l_62 + uint32(1);
const __half l_590 = l_arr_55[uint32(1)];
shared_memory_57[l_589] = l_590;
const uint32 l_591 = l_62 + uint32(2);
const __half l_592 = l_arr_55[uint32(2)];
shared_memory_57[l_591] = l_592;
const uint32 l_593 = l_62 + uint32(3);
const __half l_594 = l_arr_55[uint32(3)];
shared_memory_57[l_593] = l_594;
const uint32 l_595 = l_62 + uint32(4);
const __half l_596 = l_arr_55[uint32(4)];
shared_memory_57[l_595] = l_596;
const uint32 l_597 = l_62 + uint32(5);
const __half l_598 = l_arr_55[uint32(5)];
shared_memory_57[l_597] = l_598;
const uint32 l_599 = l_62 + uint32(6);
const __half l_600 = l_arr_55[uint32(6)];
shared_memory_57[l_599] = l_600;
const uint32 l_601 = l_62 + uint32(7);
const __half l_602 = l_arr_55[uint32(7)];
shared_memory_57[l_601] = l_602;
const uint32 l_603 = l_62 + uint32(8);
const __half l_604 = l_arr_55[uint32(8)];
shared_memory_57[l_603] = l_604;
const uint32 l_605 = l_62 + uint32(9);
const __half l_606 = l_arr_55[uint32(9)];
shared_memory_57[l_605] = l_606;
const uint32 l_607 = l_62 + uint32(10);
const __half l_608 = l_arr_55[uint32(10)];
shared_memory_57[l_607] = l_608;
const uint32 l_609 = l_62 + uint32(11);
const __half l_610 = l_arr_55[uint32(11)];
shared_memory_57[l_609] = l_610;
const uint32 l_611 = l_62 + uint32(12);
const __half l_612 = l_arr_55[uint32(12)];
shared_memory_57[l_611] = l_612;
const uint32 l_613 = l_62 + uint32(13);
const __half l_614 = l_arr_55[uint32(13)];
shared_memory_57[l_613] = l_614;
const uint32 l_615 = l_62 + uint32(14);
const __half l_616 = l_arr_55[uint32(14)];
shared_memory_57[l_615] = l_616;
const uint32 l_617 = l_62 + uint32(15);
const __half l_618 = l_arr_55[uint32(15)];
shared_memory_57[l_617] = l_618;
__syncthreads();

const uint32 l_619 = l_2 * uint32(32);
const uint32 l_620 = l_619 + uint32(0);
const uint32 l_621 = l_620 * uint32(40);
const uint32 l_622 = l_621 + uint32(0);
const uint32 l_623 = uint32(2560) - l_622;
__half *_tmp_0 = shared_memory_57 + l_622;
wmma_load___half_b_16x16x16_col_(frag_b_624, _tmp_0, uint32(40));
const uint32 l_625 = l_2 * uint32(32);
const uint32 l_626 = l_625 + uint32(16);
const uint32 l_627 = l_626 * uint32(40);
const uint32 l_628 = l_627 + uint32(0);
const uint32 l_629 = uint32(2560) - l_628;
__half *_tmp_1 = shared_memory_57 + l_628;
wmma_load___half_b_16x16x16_col_(frag_b_630, _tmp_1, uint32(40));
const uint32 l_631 = l_1 * uint32(32);
const uint32 l_632 = l_631 + uint32(0);
const uint32 l_633 = l_632 * uint32(40);
const uint32 l_634 = l_633 + uint32(0);
const uint32 l_635 = uint32(2560) - l_634;
__half *_tmp_2 = shared_memory_56 + l_634;
wmma_load___half_a_16x16x16_row_(frag_a_636, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_636, frag_b_624, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_636, frag_b_630, frag_acc_64, frag_acc_64);
const uint32 l_637 = l_1 * uint32(32);
const uint32 l_638 = l_637 + uint32(16);
const uint32 l_639 = l_638 * uint32(40);
const uint32 l_640 = l_639 + uint32(0);
const uint32 l_641 = uint32(2560) - l_640;
__half *_tmp_3 = shared_memory_56 + l_640;
wmma_load___half_a_16x16x16_row_(frag_a_642, _tmp_3, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_642, frag_b_624, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_642, frag_b_630, frag_acc_66, frag_acc_66);
const uint32 l_643 = l_2 * uint32(32);
const uint32 l_644 = l_643 + uint32(0);
const uint32 l_645 = l_644 * uint32(40);
const uint32 l_646 = l_645 + uint32(16);
const uint32 l_647 = uint32(2560) - l_646;
__half *_tmp_4 = shared_memory_57 + l_646;
wmma_load___half_b_16x16x16_col_(frag_b_648, _tmp_4, uint32(40));
const uint32 l_649 = l_2 * uint32(32);
const uint32 l_650 = l_649 + uint32(16);
const uint32 l_651 = l_650 * uint32(40);
const uint32 l_652 = l_651 + uint32(16);
const uint32 l_653 = uint32(2560) - l_652;
__half *_tmp_5 = shared_memory_57 + l_652;
wmma_load___half_b_16x16x16_col_(frag_b_654, _tmp_5, uint32(40));
const uint32 l_655 = l_1 * uint32(32);
const uint32 l_656 = l_655 + uint32(0);
const uint32 l_657 = l_656 * uint32(40);
const uint32 l_658 = l_657 + uint32(16);
const uint32 l_659 = uint32(2560) - l_658;
__half *_tmp_6 = shared_memory_56 + l_658;
wmma_load___half_a_16x16x16_row_(frag_a_660, _tmp_6, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_660, frag_b_648, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_660, frag_b_654, frag_acc_64, frag_acc_64);
const uint32 l_661 = l_1 * uint32(32);
const uint32 l_662 = l_661 + uint32(16);
const uint32 l_663 = l_662 * uint32(40);
const uint32 l_664 = l_663 + uint32(16);
const uint32 l_665 = uint32(2560) - l_664;
__half *_tmp_7 = shared_memory_56 + l_664;
wmma_load___half_a_16x16x16_row_(frag_a_666, _tmp_7, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_666, frag_b_648, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_666, frag_b_654, frag_acc_66, frag_acc_66);
}
}
const bool l_667 = l_0 == uint32(0);
if (l_667) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_668 = l_mut_7 + uint32(0);
const uint32 l_669 = l_668 + uint32(0);
const uint32 l_670 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_671 = threadIdxGlobal + uint32(0);
const uint32 l_672 = l_671 / uint32(32);
const uint32 l_673 = l_669 + l_672;
const uint32 l_674 = l_671 % uint32(32);
const uint32 l_675 = l_670 + l_674;
const bool l_676 = l_673 < l_3;
const bool l_677 = l_675 < l_4;
const bool l_678 = l_676 && l_677;
if (l_678) {
const uint32 l_679 = l_673 * l_4;
const uint32 l_680 = l_679 + l_675;
const float l_681 = shared_memory_53[l_671];
buffer_2[l_680] = l_681;
}
const uint32 l_682 = threadIdxGlobal + uint32(128);
const uint32 l_683 = l_682 / uint32(32);
const uint32 l_684 = l_669 + l_683;
const uint32 l_685 = l_682 % uint32(32);
const uint32 l_686 = l_670 + l_685;
const bool l_687 = l_684 < l_3;
const bool l_688 = l_686 < l_4;
const bool l_689 = l_687 && l_688;
if (l_689) {
const uint32 l_690 = l_684 * l_4;
const uint32 l_691 = l_690 + l_686;
const float l_692 = shared_memory_53[l_682];
buffer_2[l_691] = l_692;
}
const uint32 l_693 = threadIdxGlobal + uint32(256);
const uint32 l_694 = l_693 / uint32(32);
const uint32 l_695 = l_669 + l_694;
const uint32 l_696 = l_693 % uint32(32);
const uint32 l_697 = l_670 + l_696;
const bool l_698 = l_695 < l_3;
const bool l_699 = l_697 < l_4;
const bool l_700 = l_698 && l_699;
if (l_700) {
const uint32 l_701 = l_695 * l_4;
const uint32 l_702 = l_701 + l_697;
const float l_703 = shared_memory_53[l_693];
buffer_2[l_702] = l_703;
}
const uint32 l_704 = threadIdxGlobal + uint32(384);
const uint32 l_705 = l_704 / uint32(32);
const uint32 l_706 = l_669 + l_705;
const uint32 l_707 = l_704 % uint32(32);
const uint32 l_708 = l_670 + l_707;
const bool l_709 = l_706 < l_3;
const bool l_710 = l_708 < l_4;
const bool l_711 = l_709 && l_710;
if (l_711) {
const uint32 l_712 = l_706 * l_4;
const uint32 l_713 = l_712 + l_708;
const float l_714 = shared_memory_53[l_704];
buffer_2[l_713] = l_714;
}
__syncthreads();

const bool l_715 = l_0 == uint32(0);
if (l_715) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_11, uint32(32));
}
const uint32 l_716 = l_mut_7 + uint32(0);
const uint32 l_717 = l_716 + uint32(16);
const uint32 l_718 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_719 = threadIdxGlobal + uint32(0);
const uint32 l_720 = l_719 / uint32(32);
const uint32 l_721 = l_717 + l_720;
const uint32 l_722 = l_719 % uint32(32);
const uint32 l_723 = l_718 + l_722;
const bool l_724 = l_721 < l_3;
const bool l_725 = l_723 < l_4;
const bool l_726 = l_724 && l_725;
if (l_726) {
const uint32 l_727 = l_721 * l_4;
const uint32 l_728 = l_727 + l_723;
const float l_729 = shared_memory_53[l_719];
buffer_2[l_728] = l_729;
}
const uint32 l_730 = threadIdxGlobal + uint32(128);
const uint32 l_731 = l_730 / uint32(32);
const uint32 l_732 = l_717 + l_731;
const uint32 l_733 = l_730 % uint32(32);
const uint32 l_734 = l_718 + l_733;
const bool l_735 = l_732 < l_3;
const bool l_736 = l_734 < l_4;
const bool l_737 = l_735 && l_736;
if (l_737) {
const uint32 l_738 = l_732 * l_4;
const uint32 l_739 = l_738 + l_734;
const float l_740 = shared_memory_53[l_730];
buffer_2[l_739] = l_740;
}
const uint32 l_741 = threadIdxGlobal + uint32(256);
const uint32 l_742 = l_741 / uint32(32);
const uint32 l_743 = l_717 + l_742;
const uint32 l_744 = l_741 % uint32(32);
const uint32 l_745 = l_718 + l_744;
const bool l_746 = l_743 < l_3;
const bool l_747 = l_745 < l_4;
const bool l_748 = l_746 && l_747;
if (l_748) {
const uint32 l_749 = l_743 * l_4;
const uint32 l_750 = l_749 + l_745;
const float l_751 = shared_memory_53[l_741];
buffer_2[l_750] = l_751;
}
const uint32 l_752 = threadIdxGlobal + uint32(384);
const uint32 l_753 = l_752 / uint32(32);
const uint32 l_754 = l_717 + l_753;
const uint32 l_755 = l_752 % uint32(32);
const uint32 l_756 = l_718 + l_755;
const bool l_757 = l_754 < l_3;
const bool l_758 = l_756 < l_4;
const bool l_759 = l_757 && l_758;
if (l_759) {
const uint32 l_760 = l_754 * l_4;
const uint32 l_761 = l_760 + l_756;
const float l_762 = shared_memory_53[l_752];
buffer_2[l_761] = l_762;
}
__syncthreads();

const bool l_763 = l_0 == uint32(1);
if (l_763) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_764 = l_mut_7 + uint32(0);
const uint32 l_765 = l_764 + uint32(0);
const uint32 l_766 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_767 = threadIdxGlobal + uint32(0);
const uint32 l_768 = l_767 / uint32(32);
const uint32 l_769 = l_765 + l_768;
const uint32 l_770 = l_767 % uint32(32);
const uint32 l_771 = l_766 + l_770;
const bool l_772 = l_769 < l_3;
const bool l_773 = l_771 < l_4;
const bool l_774 = l_772 && l_773;
if (l_774) {
const uint32 l_775 = l_769 * l_4;
const uint32 l_776 = l_775 + l_771;
const float l_777 = shared_memory_53[l_767];
buffer_2[l_776] = l_777;
}
const uint32 l_778 = threadIdxGlobal + uint32(128);
const uint32 l_779 = l_778 / uint32(32);
const uint32 l_780 = l_765 + l_779;
const uint32 l_781 = l_778 % uint32(32);
const uint32 l_782 = l_766 + l_781;
const bool l_783 = l_780 < l_3;
const bool l_784 = l_782 < l_4;
const bool l_785 = l_783 && l_784;
if (l_785) {
const uint32 l_786 = l_780 * l_4;
const uint32 l_787 = l_786 + l_782;
const float l_788 = shared_memory_53[l_778];
buffer_2[l_787] = l_788;
}
const uint32 l_789 = threadIdxGlobal + uint32(256);
const uint32 l_790 = l_789 / uint32(32);
const uint32 l_791 = l_765 + l_790;
const uint32 l_792 = l_789 % uint32(32);
const uint32 l_793 = l_766 + l_792;
const bool l_794 = l_791 < l_3;
const bool l_795 = l_793 < l_4;
const bool l_796 = l_794 && l_795;
if (l_796) {
const uint32 l_797 = l_791 * l_4;
const uint32 l_798 = l_797 + l_793;
const float l_799 = shared_memory_53[l_789];
buffer_2[l_798] = l_799;
}
const uint32 l_800 = threadIdxGlobal + uint32(384);
const uint32 l_801 = l_800 / uint32(32);
const uint32 l_802 = l_765 + l_801;
const uint32 l_803 = l_800 % uint32(32);
const uint32 l_804 = l_766 + l_803;
const bool l_805 = l_802 < l_3;
const bool l_806 = l_804 < l_4;
const bool l_807 = l_805 && l_806;
if (l_807) {
const uint32 l_808 = l_802 * l_4;
const uint32 l_809 = l_808 + l_804;
const float l_810 = shared_memory_53[l_800];
buffer_2[l_809] = l_810;
}
__syncthreads();

const bool l_811 = l_0 == uint32(1);
if (l_811) {
float *_tmp_14 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_14, uint32(32));
float *_tmp_15 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_15, uint32(32));
}
const uint32 l_812 = l_mut_7 + uint32(0);
const uint32 l_813 = l_812 + uint32(16);
const uint32 l_814 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_815 = threadIdxGlobal + uint32(0);
const uint32 l_816 = l_815 / uint32(32);
const uint32 l_817 = l_813 + l_816;
const uint32 l_818 = l_815 % uint32(32);
const uint32 l_819 = l_814 + l_818;
const bool l_820 = l_817 < l_3;
const bool l_821 = l_819 < l_4;
const bool l_822 = l_820 && l_821;
if (l_822) {
const uint32 l_823 = l_817 * l_4;
const uint32 l_824 = l_823 + l_819;
const float l_825 = shared_memory_53[l_815];
buffer_2[l_824] = l_825;
}
const uint32 l_826 = threadIdxGlobal + uint32(128);
const uint32 l_827 = l_826 / uint32(32);
const uint32 l_828 = l_813 + l_827;
const uint32 l_829 = l_826 % uint32(32);
const uint32 l_830 = l_814 + l_829;
const bool l_831 = l_828 < l_3;
const bool l_832 = l_830 < l_4;
const bool l_833 = l_831 && l_832;
if (l_833) {
const uint32 l_834 = l_828 * l_4;
const uint32 l_835 = l_834 + l_830;
const float l_836 = shared_memory_53[l_826];
buffer_2[l_835] = l_836;
}
const uint32 l_837 = threadIdxGlobal + uint32(256);
const uint32 l_838 = l_837 / uint32(32);
const uint32 l_839 = l_813 + l_838;
const uint32 l_840 = l_837 % uint32(32);
const uint32 l_841 = l_814 + l_840;
const bool l_842 = l_839 < l_3;
const bool l_843 = l_841 < l_4;
const bool l_844 = l_842 && l_843;
if (l_844) {
const uint32 l_845 = l_839 * l_4;
const uint32 l_846 = l_845 + l_841;
const float l_847 = shared_memory_53[l_837];
buffer_2[l_846] = l_847;
}
const uint32 l_848 = threadIdxGlobal + uint32(384);
const uint32 l_849 = l_848 / uint32(32);
const uint32 l_850 = l_813 + l_849;
const uint32 l_851 = l_848 % uint32(32);
const uint32 l_852 = l_814 + l_851;
const bool l_853 = l_850 < l_3;
const bool l_854 = l_852 < l_4;
const bool l_855 = l_853 && l_854;
if (l_855) {
const uint32 l_856 = l_850 * l_4;
const uint32 l_857 = l_856 + l_852;
const float l_858 = shared_memory_53[l_848];
buffer_2[l_857] = l_858;
}
__syncthreads();

const bool l_859 = l_0 == uint32(2);
if (l_859) {
float *_tmp_16 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_16, uint32(32));
float *_tmp_17 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_17, uint32(32));
}
const uint32 l_860 = l_mut_7 + uint32(32);
const uint32 l_861 = l_860 + uint32(0);
const uint32 l_862 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_863 = threadIdxGlobal + uint32(0);
const uint32 l_864 = l_863 / uint32(32);
const uint32 l_865 = l_861 + l_864;
const uint32 l_866 = l_863 % uint32(32);
const uint32 l_867 = l_862 + l_866;
const bool l_868 = l_865 < l_3;
const bool l_869 = l_867 < l_4;
const bool l_870 = l_868 && l_869;
if (l_870) {
const uint32 l_871 = l_865 * l_4;
const uint32 l_872 = l_871 + l_867;
const float l_873 = shared_memory_53[l_863];
buffer_2[l_872] = l_873;
}
const uint32 l_874 = threadIdxGlobal + uint32(128);
const uint32 l_875 = l_874 / uint32(32);
const uint32 l_876 = l_861 + l_875;
const uint32 l_877 = l_874 % uint32(32);
const uint32 l_878 = l_862 + l_877;
const bool l_879 = l_876 < l_3;
const bool l_880 = l_878 < l_4;
const bool l_881 = l_879 && l_880;
if (l_881) {
const uint32 l_882 = l_876 * l_4;
const uint32 l_883 = l_882 + l_878;
const float l_884 = shared_memory_53[l_874];
buffer_2[l_883] = l_884;
}
const uint32 l_885 = threadIdxGlobal + uint32(256);
const uint32 l_886 = l_885 / uint32(32);
const uint32 l_887 = l_861 + l_886;
const uint32 l_888 = l_885 % uint32(32);
const uint32 l_889 = l_862 + l_888;
const bool l_890 = l_887 < l_3;
const bool l_891 = l_889 < l_4;
const bool l_892 = l_890 && l_891;
if (l_892) {
const uint32 l_893 = l_887 * l_4;
const uint32 l_894 = l_893 + l_889;
const float l_895 = shared_memory_53[l_885];
buffer_2[l_894] = l_895;
}
const uint32 l_896 = threadIdxGlobal + uint32(384);
const uint32 l_897 = l_896 / uint32(32);
const uint32 l_898 = l_861 + l_897;
const uint32 l_899 = l_896 % uint32(32);
const uint32 l_900 = l_862 + l_899;
const bool l_901 = l_898 < l_3;
const bool l_902 = l_900 < l_4;
const bool l_903 = l_901 && l_902;
if (l_903) {
const uint32 l_904 = l_898 * l_4;
const uint32 l_905 = l_904 + l_900;
const float l_906 = shared_memory_53[l_896];
buffer_2[l_905] = l_906;
}
__syncthreads();

const bool l_907 = l_0 == uint32(2);
if (l_907) {
float *_tmp_18 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_18, uint32(32));
float *_tmp_19 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_19, uint32(32));
}
const uint32 l_908 = l_mut_7 + uint32(32);
const uint32 l_909 = l_908 + uint32(16);
const uint32 l_910 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_911 = threadIdxGlobal + uint32(0);
const uint32 l_912 = l_911 / uint32(32);
const uint32 l_913 = l_909 + l_912;
const uint32 l_914 = l_911 % uint32(32);
const uint32 l_915 = l_910 + l_914;
const bool l_916 = l_913 < l_3;
const bool l_917 = l_915 < l_4;
const bool l_918 = l_916 && l_917;
if (l_918) {
const uint32 l_919 = l_913 * l_4;
const uint32 l_920 = l_919 + l_915;
const float l_921 = shared_memory_53[l_911];
buffer_2[l_920] = l_921;
}
const uint32 l_922 = threadIdxGlobal + uint32(128);
const uint32 l_923 = l_922 / uint32(32);
const uint32 l_924 = l_909 + l_923;
const uint32 l_925 = l_922 % uint32(32);
const uint32 l_926 = l_910 + l_925;
const bool l_927 = l_924 < l_3;
const bool l_928 = l_926 < l_4;
const bool l_929 = l_927 && l_928;
if (l_929) {
const uint32 l_930 = l_924 * l_4;
const uint32 l_931 = l_930 + l_926;
const float l_932 = shared_memory_53[l_922];
buffer_2[l_931] = l_932;
}
const uint32 l_933 = threadIdxGlobal + uint32(256);
const uint32 l_934 = l_933 / uint32(32);
const uint32 l_935 = l_909 + l_934;
const uint32 l_936 = l_933 % uint32(32);
const uint32 l_937 = l_910 + l_936;
const bool l_938 = l_935 < l_3;
const bool l_939 = l_937 < l_4;
const bool l_940 = l_938 && l_939;
if (l_940) {
const uint32 l_941 = l_935 * l_4;
const uint32 l_942 = l_941 + l_937;
const float l_943 = shared_memory_53[l_933];
buffer_2[l_942] = l_943;
}
const uint32 l_944 = threadIdxGlobal + uint32(384);
const uint32 l_945 = l_944 / uint32(32);
const uint32 l_946 = l_909 + l_945;
const uint32 l_947 = l_944 % uint32(32);
const uint32 l_948 = l_910 + l_947;
const bool l_949 = l_946 < l_3;
const bool l_950 = l_948 < l_4;
const bool l_951 = l_949 && l_950;
if (l_951) {
const uint32 l_952 = l_946 * l_4;
const uint32 l_953 = l_952 + l_948;
const float l_954 = shared_memory_53[l_944];
buffer_2[l_953] = l_954;
}
__syncthreads();

const bool l_955 = l_0 == uint32(3);
if (l_955) {
float *_tmp_20 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_20, uint32(32));
float *_tmp_21 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_21, uint32(32));
}
const uint32 l_956 = l_mut_7 + uint32(32);
const uint32 l_957 = l_956 + uint32(0);
const uint32 l_958 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_959 = threadIdxGlobal + uint32(0);
const uint32 l_960 = l_959 / uint32(32);
const uint32 l_961 = l_957 + l_960;
const uint32 l_962 = l_959 % uint32(32);
const uint32 l_963 = l_958 + l_962;
const bool l_964 = l_961 < l_3;
const bool l_965 = l_963 < l_4;
const bool l_966 = l_964 && l_965;
if (l_966) {
const uint32 l_967 = l_961 * l_4;
const uint32 l_968 = l_967 + l_963;
const float l_969 = shared_memory_53[l_959];
buffer_2[l_968] = l_969;
}
const uint32 l_970 = threadIdxGlobal + uint32(128);
const uint32 l_971 = l_970 / uint32(32);
const uint32 l_972 = l_957 + l_971;
const uint32 l_973 = l_970 % uint32(32);
const uint32 l_974 = l_958 + l_973;
const bool l_975 = l_972 < l_3;
const bool l_976 = l_974 < l_4;
const bool l_977 = l_975 && l_976;
if (l_977) {
const uint32 l_978 = l_972 * l_4;
const uint32 l_979 = l_978 + l_974;
const float l_980 = shared_memory_53[l_970];
buffer_2[l_979] = l_980;
}
const uint32 l_981 = threadIdxGlobal + uint32(256);
const uint32 l_982 = l_981 / uint32(32);
const uint32 l_983 = l_957 + l_982;
const uint32 l_984 = l_981 % uint32(32);
const uint32 l_985 = l_958 + l_984;
const bool l_986 = l_983 < l_3;
const bool l_987 = l_985 < l_4;
const bool l_988 = l_986 && l_987;
if (l_988) {
const uint32 l_989 = l_983 * l_4;
const uint32 l_990 = l_989 + l_985;
const float l_991 = shared_memory_53[l_981];
buffer_2[l_990] = l_991;
}
const uint32 l_992 = threadIdxGlobal + uint32(384);
const uint32 l_993 = l_992 / uint32(32);
const uint32 l_994 = l_957 + l_993;
const uint32 l_995 = l_992 % uint32(32);
const uint32 l_996 = l_958 + l_995;
const bool l_997 = l_994 < l_3;
const bool l_998 = l_996 < l_4;
const bool l_999 = l_997 && l_998;
if (l_999) {
const uint32 l_1000 = l_994 * l_4;
const uint32 l_1001 = l_1000 + l_996;
const float l_1002 = shared_memory_53[l_992];
buffer_2[l_1001] = l_1002;
}
__syncthreads();

const bool l_1003 = l_0 == uint32(3);
if (l_1003) {
float *_tmp_22 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_22, uint32(32));
float *_tmp_23 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_23, uint32(32));
}
const uint32 l_1004 = l_mut_7 + uint32(32);
const uint32 l_1005 = l_1004 + uint32(16);
const uint32 l_1006 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_1007 = threadIdxGlobal + uint32(0);
const uint32 l_1008 = l_1007 / uint32(32);
const uint32 l_1009 = l_1005 + l_1008;
const uint32 l_1010 = l_1007 % uint32(32);
const uint32 l_1011 = l_1006 + l_1010;
const bool l_1012 = l_1009 < l_3;
const bool l_1013 = l_1011 < l_4;
const bool l_1014 = l_1012 && l_1013;
if (l_1014) {
const uint32 l_1015 = l_1009 * l_4;
const uint32 l_1016 = l_1015 + l_1011;
const float l_1017 = shared_memory_53[l_1007];
buffer_2[l_1016] = l_1017;
}
const uint32 l_1018 = threadIdxGlobal + uint32(128);
const uint32 l_1019 = l_1018 / uint32(32);
const uint32 l_1020 = l_1005 + l_1019;
const uint32 l_1021 = l_1018 % uint32(32);
const uint32 l_1022 = l_1006 + l_1021;
const bool l_1023 = l_1020 < l_3;
const bool l_1024 = l_1022 < l_4;
const bool l_1025 = l_1023 && l_1024;
if (l_1025) {
const uint32 l_1026 = l_1020 * l_4;
const uint32 l_1027 = l_1026 + l_1022;
const float l_1028 = shared_memory_53[l_1018];
buffer_2[l_1027] = l_1028;
}
const uint32 l_1029 = threadIdxGlobal + uint32(256);
const uint32 l_1030 = l_1029 / uint32(32);
const uint32 l_1031 = l_1005 + l_1030;
const uint32 l_1032 = l_1029 % uint32(32);
const uint32 l_1033 = l_1006 + l_1032;
const bool l_1034 = l_1031 < l_3;
const bool l_1035 = l_1033 < l_4;
const bool l_1036 = l_1034 && l_1035;
if (l_1036) {
const uint32 l_1037 = l_1031 * l_4;
const uint32 l_1038 = l_1037 + l_1033;
const float l_1039 = shared_memory_53[l_1029];
buffer_2[l_1038] = l_1039;
}
const uint32 l_1040 = threadIdxGlobal + uint32(384);
const uint32 l_1041 = l_1040 / uint32(32);
const uint32 l_1042 = l_1005 + l_1041;
const uint32 l_1043 = l_1040 % uint32(32);
const uint32 l_1044 = l_1006 + l_1043;
const bool l_1045 = l_1042 < l_3;
const bool l_1046 = l_1044 < l_4;
const bool l_1047 = l_1045 && l_1046;
if (l_1047) {
const uint32 l_1048 = l_1042 * l_4;
const uint32 l_1049 = l_1048 + l_1044;
const float l_1050 = shared_memory_53[l_1040];
buffer_2[l_1049] = l_1050;
}
__syncthreads();


}
