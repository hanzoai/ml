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
uint32 l_mut_159;
uint32 l_mut_309;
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
half16_t frag_b_640;
half16_t frag_b_646;
half16_t frag_a_652;
half16_t frag_a_658;
half16_t frag_b_664;
half16_t frag_b_670;
half16_t frag_a_676;
half16_t frag_a_682;
const uint32 l_97 = l_mut_67 * uint32(4);
const uint32 l_98 = l_97 + l_mut_96;
const uint32 l_99 = l_98 * uint32(8);
const uint32 l_100 = uint32(2) * l_mut_96;
const uint32 l_101 = l_100 + l_47;
const uint32 l_102 = l_42 + l_99;
const __hip_bfloat16_4 l_103 = buffer_1[l_102];
const uint32 l_104 = l_102 + uint32(1);
const __hip_bfloat16_4 l_105 = buffer_1[l_104];
const __hip_bfloat16 l_106 = l_103.i_0;
const float l_107 = float(l_106);
const __half l_108 = __half(l_107);
l_arr_54[uint32(0)] = l_108;
const __hip_bfloat16 l_109 = l_105.i_0;
const float l_110 = float(l_109);
const __half l_111 = __half(l_110);
l_arr_54[uint32(4)] = l_111;
const __hip_bfloat16 l_112 = l_103.i_1;
const float l_113 = float(l_112);
const __half l_114 = __half(l_113);
l_arr_54[uint32(1)] = l_114;
const __hip_bfloat16 l_115 = l_105.i_1;
const float l_116 = float(l_115);
const __half l_117 = __half(l_116);
l_arr_54[uint32(5)] = l_117;
const __hip_bfloat16 l_118 = l_103.i_2;
const float l_119 = float(l_118);
const __half l_120 = __half(l_119);
l_arr_54[uint32(2)] = l_120;
const __hip_bfloat16 l_121 = l_105.i_2;
const float l_122 = float(l_121);
const __half l_123 = __half(l_122);
l_arr_54[uint32(6)] = l_123;
const __hip_bfloat16 l_124 = l_103.i_3;
const float l_125 = float(l_124);
const __half l_126 = __half(l_125);
l_arr_54[uint32(3)] = l_126;
const __hip_bfloat16 l_127 = l_105.i_3;
const float l_128 = float(l_127);
const __half l_129 = __half(l_128);
l_arr_54[uint32(7)] = l_129;
const uint32 l_130 = l_45 + l_99;
const __hip_bfloat16_4 l_131 = buffer_1[l_130];
const uint32 l_132 = l_130 + uint32(1);
const __hip_bfloat16_4 l_133 = buffer_1[l_132];
const __hip_bfloat16 l_134 = l_131.i_0;
const float l_135 = float(l_134);
const __half l_136 = __half(l_135);
l_arr_54[uint32(8)] = l_136;
const __hip_bfloat16 l_137 = l_133.i_0;
const float l_138 = float(l_137);
const __half l_139 = __half(l_138);
l_arr_54[uint32(12)] = l_139;
const __hip_bfloat16 l_140 = l_131.i_1;
const float l_141 = float(l_140);
const __half l_142 = __half(l_141);
l_arr_54[uint32(9)] = l_142;
const __hip_bfloat16 l_143 = l_133.i_1;
const float l_144 = float(l_143);
const __half l_145 = __half(l_144);
l_arr_54[uint32(13)] = l_145;
const __hip_bfloat16 l_146 = l_131.i_2;
const float l_147 = float(l_146);
const __half l_148 = __half(l_147);
l_arr_54[uint32(10)] = l_148;
const __hip_bfloat16 l_149 = l_133.i_2;
const float l_150 = float(l_149);
const __half l_151 = __half(l_150);
l_arr_54[uint32(14)] = l_151;
const __hip_bfloat16 l_152 = l_131.i_3;
const float l_153 = float(l_152);
const __half l_154 = __half(l_153);
l_arr_54[uint32(11)] = l_154;
const __hip_bfloat16 l_155 = l_133.i_3;
const float l_156 = float(l_155);
const __half l_157 = __half(l_156);
l_arr_54[uint32(15)] = l_157;
const bool l_158 = l_101 < uint32(5);
if (l_158) {
l_mut_159 = uint32(1);
const bool l_160 = l_101 == uint32(1);
if (l_160) {
l_mut_159 = uint32(3);
} else {
const bool l_161 = l_101 == uint32(2);
if (l_161) {
l_mut_159 = uint32(9);
} else {
const bool l_162 = l_101 == uint32(3);
if (l_162) {
l_mut_159 = uint32(27);
} else {
const bool l_163 = l_101 == uint32(4);
if (l_163) {
l_mut_159 = uint32(81);
}
}
}
}
const uint32 l_164 = l_mut_38 >> uint32(0);
const uint32 l_165 = l_164 & uint32(255);
const uint32 l_166 = l_165 * l_mut_159;
const uint32 l_167 = l_166 & uint32(255);
const uint32 l_168 = l_167 * uint32(3);
const uint32 l_169 = l_168 >> uint32(8);
const __half l_170 = __half(l_169);
const __half l_171 = l_170 * l_mut_74;
const __half l_172 = l_171 - l_mut_74;
l_arr_55[uint32(0)] = l_172;
const uint32 l_173 = l_mut_16 >> uint32(0);
const uint32 l_174 = l_173 & uint32(255);
const uint32 l_175 = l_174 * l_mut_159;
const uint32 l_176 = l_175 & uint32(255);
const uint32 l_177 = l_176 * uint32(3);
const uint32 l_178 = l_177 >> uint32(8);
const __half l_179 = __half(l_178);
const __half l_180 = l_179 * l_mut_74;
const __half l_181 = l_180 - l_mut_74;
l_arr_55[uint32(4)] = l_181;
const uint32 l_182 = l_mut_68 >> uint32(0);
const uint32 l_183 = l_182 & uint32(255);
const uint32 l_184 = l_183 * l_mut_159;
const uint32 l_185 = l_184 & uint32(255);
const uint32 l_186 = l_185 * uint32(3);
const uint32 l_187 = l_186 >> uint32(8);
const __half l_188 = __half(l_187);
const __half l_189 = l_188 * l_mut_74;
const __half l_190 = l_189 - l_mut_74;
l_arr_55[uint32(8)] = l_190;
const uint32 l_191 = l_mut_69 >> uint32(0);
const uint32 l_192 = l_191 & uint32(255);
const uint32 l_193 = l_192 * l_mut_159;
const uint32 l_194 = l_193 & uint32(255);
const uint32 l_195 = l_194 * uint32(3);
const uint32 l_196 = l_195 >> uint32(8);
const __half l_197 = __half(l_196);
const __half l_198 = l_197 * l_mut_74;
const __half l_199 = l_198 - l_mut_74;
l_arr_55[uint32(12)] = l_199;
const uint32 l_200 = l_mut_38 >> uint32(8);
const uint32 l_201 = l_200 & uint32(255);
const uint32 l_202 = l_201 * l_mut_159;
const uint32 l_203 = l_202 & uint32(255);
const uint32 l_204 = l_203 * uint32(3);
const uint32 l_205 = l_204 >> uint32(8);
const __half l_206 = __half(l_205);
const __half l_207 = l_206 * l_mut_74;
const __half l_208 = l_207 - l_mut_74;
l_arr_55[uint32(1)] = l_208;
const uint32 l_209 = l_mut_16 >> uint32(8);
const uint32 l_210 = l_209 & uint32(255);
const uint32 l_211 = l_210 * l_mut_159;
const uint32 l_212 = l_211 & uint32(255);
const uint32 l_213 = l_212 * uint32(3);
const uint32 l_214 = l_213 >> uint32(8);
const __half l_215 = __half(l_214);
const __half l_216 = l_215 * l_mut_74;
const __half l_217 = l_216 - l_mut_74;
l_arr_55[uint32(5)] = l_217;
const uint32 l_218 = l_mut_68 >> uint32(8);
const uint32 l_219 = l_218 & uint32(255);
const uint32 l_220 = l_219 * l_mut_159;
const uint32 l_221 = l_220 & uint32(255);
const uint32 l_222 = l_221 * uint32(3);
const uint32 l_223 = l_222 >> uint32(8);
const __half l_224 = __half(l_223);
const __half l_225 = l_224 * l_mut_74;
const __half l_226 = l_225 - l_mut_74;
l_arr_55[uint32(9)] = l_226;
const uint32 l_227 = l_mut_69 >> uint32(8);
const uint32 l_228 = l_227 & uint32(255);
const uint32 l_229 = l_228 * l_mut_159;
const uint32 l_230 = l_229 & uint32(255);
const uint32 l_231 = l_230 * uint32(3);
const uint32 l_232 = l_231 >> uint32(8);
const __half l_233 = __half(l_232);
const __half l_234 = l_233 * l_mut_74;
const __half l_235 = l_234 - l_mut_74;
l_arr_55[uint32(13)] = l_235;
const uint32 l_236 = l_mut_38 >> uint32(16);
const uint32 l_237 = l_236 & uint32(255);
const uint32 l_238 = l_237 * l_mut_159;
const uint32 l_239 = l_238 & uint32(255);
const uint32 l_240 = l_239 * uint32(3);
const uint32 l_241 = l_240 >> uint32(8);
const __half l_242 = __half(l_241);
const __half l_243 = l_242 * l_mut_74;
const __half l_244 = l_243 - l_mut_74;
l_arr_55[uint32(2)] = l_244;
const uint32 l_245 = l_mut_16 >> uint32(16);
const uint32 l_246 = l_245 & uint32(255);
const uint32 l_247 = l_246 * l_mut_159;
const uint32 l_248 = l_247 & uint32(255);
const uint32 l_249 = l_248 * uint32(3);
const uint32 l_250 = l_249 >> uint32(8);
const __half l_251 = __half(l_250);
const __half l_252 = l_251 * l_mut_74;
const __half l_253 = l_252 - l_mut_74;
l_arr_55[uint32(6)] = l_253;
const uint32 l_254 = l_mut_68 >> uint32(16);
const uint32 l_255 = l_254 & uint32(255);
const uint32 l_256 = l_255 * l_mut_159;
const uint32 l_257 = l_256 & uint32(255);
const uint32 l_258 = l_257 * uint32(3);
const uint32 l_259 = l_258 >> uint32(8);
const __half l_260 = __half(l_259);
const __half l_261 = l_260 * l_mut_74;
const __half l_262 = l_261 - l_mut_74;
l_arr_55[uint32(10)] = l_262;
const uint32 l_263 = l_mut_69 >> uint32(16);
const uint32 l_264 = l_263 & uint32(255);
const uint32 l_265 = l_264 * l_mut_159;
const uint32 l_266 = l_265 & uint32(255);
const uint32 l_267 = l_266 * uint32(3);
const uint32 l_268 = l_267 >> uint32(8);
const __half l_269 = __half(l_268);
const __half l_270 = l_269 * l_mut_74;
const __half l_271 = l_270 - l_mut_74;
l_arr_55[uint32(14)] = l_271;
const uint32 l_272 = l_mut_38 >> uint32(24);
const uint32 l_273 = l_272 & uint32(255);
const uint32 l_274 = l_273 * l_mut_159;
const uint32 l_275 = l_274 & uint32(255);
const uint32 l_276 = l_275 * uint32(3);
const uint32 l_277 = l_276 >> uint32(8);
const __half l_278 = __half(l_277);
const __half l_279 = l_278 * l_mut_74;
const __half l_280 = l_279 - l_mut_74;
l_arr_55[uint32(3)] = l_280;
const uint32 l_281 = l_mut_16 >> uint32(24);
const uint32 l_282 = l_281 & uint32(255);
const uint32 l_283 = l_282 * l_mut_159;
const uint32 l_284 = l_283 & uint32(255);
const uint32 l_285 = l_284 * uint32(3);
const uint32 l_286 = l_285 >> uint32(8);
const __half l_287 = __half(l_286);
const __half l_288 = l_287 * l_mut_74;
const __half l_289 = l_288 - l_mut_74;
l_arr_55[uint32(7)] = l_289;
const uint32 l_290 = l_mut_68 >> uint32(24);
const uint32 l_291 = l_290 & uint32(255);
const uint32 l_292 = l_291 * l_mut_159;
const uint32 l_293 = l_292 & uint32(255);
const uint32 l_294 = l_293 * uint32(3);
const uint32 l_295 = l_294 >> uint32(8);
const __half l_296 = __half(l_295);
const __half l_297 = l_296 * l_mut_74;
const __half l_298 = l_297 - l_mut_74;
l_arr_55[uint32(11)] = l_298;
const uint32 l_299 = l_mut_69 >> uint32(24);
const uint32 l_300 = l_299 & uint32(255);
const uint32 l_301 = l_300 * l_mut_159;
const uint32 l_302 = l_301 & uint32(255);
const uint32 l_303 = l_302 * uint32(3);
const uint32 l_304 = l_303 >> uint32(8);
const __half l_305 = __half(l_304);
const __half l_306 = l_305 * l_mut_74;
const __half l_307 = l_306 - l_mut_74;
l_arr_55[uint32(15)] = l_307;
} else {
const bool l_308 = l_101 < uint32(7);
if (l_308) {
l_mut_159 = uint32(1);
l_mut_309 = uint32(3);
const bool l_310 = l_101 == uint32(6);
if (l_310) {
l_mut_159 = uint32(9);
l_mut_309 = uint32(27);
}
const uint32 l_311 = l_mut_70 >> uint32(0);
const uint32 l_312 = l_311 & uint32(255);
const uint32 l_313 = l_mut_71 >> uint32(0);
const uint32 l_314 = l_313 & uint32(255);
const uint32 l_315 = l_312 * l_mut_159;
const uint32 l_316 = l_315 & uint32(255);
const uint32 l_317 = l_316 * uint32(3);
const uint32 l_318 = l_317 >> uint32(8);
const __half l_319 = __half(l_318);
const __half l_320 = l_319 * l_mut_74;
const __half l_321 = l_320 - l_mut_74;
l_arr_55[uint32(0)] = l_321;
const uint32 l_322 = l_314 * l_mut_159;
const uint32 l_323 = l_322 & uint32(255);
const uint32 l_324 = l_323 * uint32(3);
const uint32 l_325 = l_324 >> uint32(8);
const __half l_326 = __half(l_325);
const __half l_327 = l_326 * l_mut_74;
const __half l_328 = l_327 - l_mut_74;
l_arr_55[uint32(4)] = l_328;
const uint32 l_329 = l_312 * l_mut_309;
const uint32 l_330 = l_329 & uint32(255);
const uint32 l_331 = l_330 * uint32(3);
const uint32 l_332 = l_331 >> uint32(8);
const __half l_333 = __half(l_332);
const __half l_334 = l_333 * l_mut_74;
const __half l_335 = l_334 - l_mut_74;
l_arr_55[uint32(8)] = l_335;
const uint32 l_336 = l_314 * l_mut_309;
const uint32 l_337 = l_336 & uint32(255);
const uint32 l_338 = l_337 * uint32(3);
const uint32 l_339 = l_338 >> uint32(8);
const __half l_340 = __half(l_339);
const __half l_341 = l_340 * l_mut_74;
const __half l_342 = l_341 - l_mut_74;
l_arr_55[uint32(12)] = l_342;
const uint32 l_343 = l_mut_70 >> uint32(8);
const uint32 l_344 = l_343 & uint32(255);
const uint32 l_345 = l_mut_71 >> uint32(8);
const uint32 l_346 = l_345 & uint32(255);
const uint32 l_347 = l_344 * l_mut_159;
const uint32 l_348 = l_347 & uint32(255);
const uint32 l_349 = l_348 * uint32(3);
const uint32 l_350 = l_349 >> uint32(8);
const __half l_351 = __half(l_350);
const __half l_352 = l_351 * l_mut_74;
const __half l_353 = l_352 - l_mut_74;
l_arr_55[uint32(1)] = l_353;
const uint32 l_354 = l_346 * l_mut_159;
const uint32 l_355 = l_354 & uint32(255);
const uint32 l_356 = l_355 * uint32(3);
const uint32 l_357 = l_356 >> uint32(8);
const __half l_358 = __half(l_357);
const __half l_359 = l_358 * l_mut_74;
const __half l_360 = l_359 - l_mut_74;
l_arr_55[uint32(5)] = l_360;
const uint32 l_361 = l_344 * l_mut_309;
const uint32 l_362 = l_361 & uint32(255);
const uint32 l_363 = l_362 * uint32(3);
const uint32 l_364 = l_363 >> uint32(8);
const __half l_365 = __half(l_364);
const __half l_366 = l_365 * l_mut_74;
const __half l_367 = l_366 - l_mut_74;
l_arr_55[uint32(9)] = l_367;
const uint32 l_368 = l_346 * l_mut_309;
const uint32 l_369 = l_368 & uint32(255);
const uint32 l_370 = l_369 * uint32(3);
const uint32 l_371 = l_370 >> uint32(8);
const __half l_372 = __half(l_371);
const __half l_373 = l_372 * l_mut_74;
const __half l_374 = l_373 - l_mut_74;
l_arr_55[uint32(13)] = l_374;
const uint32 l_375 = l_mut_70 >> uint32(16);
const uint32 l_376 = l_375 & uint32(255);
const uint32 l_377 = l_mut_71 >> uint32(16);
const uint32 l_378 = l_377 & uint32(255);
const uint32 l_379 = l_376 * l_mut_159;
const uint32 l_380 = l_379 & uint32(255);
const uint32 l_381 = l_380 * uint32(3);
const uint32 l_382 = l_381 >> uint32(8);
const __half l_383 = __half(l_382);
const __half l_384 = l_383 * l_mut_74;
const __half l_385 = l_384 - l_mut_74;
l_arr_55[uint32(2)] = l_385;
const uint32 l_386 = l_378 * l_mut_159;
const uint32 l_387 = l_386 & uint32(255);
const uint32 l_388 = l_387 * uint32(3);
const uint32 l_389 = l_388 >> uint32(8);
const __half l_390 = __half(l_389);
const __half l_391 = l_390 * l_mut_74;
const __half l_392 = l_391 - l_mut_74;
l_arr_55[uint32(6)] = l_392;
const uint32 l_393 = l_376 * l_mut_309;
const uint32 l_394 = l_393 & uint32(255);
const uint32 l_395 = l_394 * uint32(3);
const uint32 l_396 = l_395 >> uint32(8);
const __half l_397 = __half(l_396);
const __half l_398 = l_397 * l_mut_74;
const __half l_399 = l_398 - l_mut_74;
l_arr_55[uint32(10)] = l_399;
const uint32 l_400 = l_378 * l_mut_309;
const uint32 l_401 = l_400 & uint32(255);
const uint32 l_402 = l_401 * uint32(3);
const uint32 l_403 = l_402 >> uint32(8);
const __half l_404 = __half(l_403);
const __half l_405 = l_404 * l_mut_74;
const __half l_406 = l_405 - l_mut_74;
l_arr_55[uint32(14)] = l_406;
const uint32 l_407 = l_mut_70 >> uint32(24);
const uint32 l_408 = l_407 & uint32(255);
const uint32 l_409 = l_mut_71 >> uint32(24);
const uint32 l_410 = l_409 & uint32(255);
const uint32 l_411 = l_408 * l_mut_159;
const uint32 l_412 = l_411 & uint32(255);
const uint32 l_413 = l_412 * uint32(3);
const uint32 l_414 = l_413 >> uint32(8);
const __half l_415 = __half(l_414);
const __half l_416 = l_415 * l_mut_74;
const __half l_417 = l_416 - l_mut_74;
l_arr_55[uint32(3)] = l_417;
const uint32 l_418 = l_410 * l_mut_159;
const uint32 l_419 = l_418 & uint32(255);
const uint32 l_420 = l_419 * uint32(3);
const uint32 l_421 = l_420 >> uint32(8);
const __half l_422 = __half(l_421);
const __half l_423 = l_422 * l_mut_74;
const __half l_424 = l_423 - l_mut_74;
l_arr_55[uint32(7)] = l_424;
const uint32 l_425 = l_408 * l_mut_309;
const uint32 l_426 = l_425 & uint32(255);
const uint32 l_427 = l_426 * uint32(3);
const uint32 l_428 = l_427 >> uint32(8);
const __half l_429 = __half(l_428);
const __half l_430 = l_429 * l_mut_74;
const __half l_431 = l_430 - l_mut_74;
l_arr_55[uint32(11)] = l_431;
const uint32 l_432 = l_410 * l_mut_309;
const uint32 l_433 = l_432 & uint32(255);
const uint32 l_434 = l_433 * uint32(3);
const uint32 l_435 = l_434 >> uint32(8);
const __half l_436 = __half(l_435);
const __half l_437 = l_436 * l_mut_74;
const __half l_438 = l_437 - l_mut_74;
l_arr_55[uint32(15)] = l_438;
} else {
const uint32 l_439 = l_mut_72 & uint32(255);
const uint32 l_440 = l_mut_72 >> uint32(8);
const uint32 l_441 = l_440 & uint32(255);
l_mut_309 = uint32(1);
const uint32 l_442 = l_mut_70 >> uint32(0);
const uint32 l_443 = l_442 & uint32(255);
const uint32 l_444 = l_443 * uint32(81);
const uint32 l_445 = l_444 & uint32(255);
const uint32 l_446 = l_445 * uint32(3);
const uint32 l_447 = l_446 >> uint32(8);
const __half l_448 = __half(l_447);
const __half l_449 = l_448 * l_mut_74;
const __half l_450 = l_449 - l_mut_74;
l_arr_55[uint32(0)] = l_450;
const uint32 l_451 = l_mut_71 >> uint32(0);
const uint32 l_452 = l_451 & uint32(255);
const uint32 l_453 = l_452 * uint32(81);
const uint32 l_454 = l_453 & uint32(255);
const uint32 l_455 = l_454 * uint32(3);
const uint32 l_456 = l_455 >> uint32(8);
const __half l_457 = __half(l_456);
const __half l_458 = l_457 * l_mut_74;
const __half l_459 = l_458 - l_mut_74;
l_arr_55[uint32(4)] = l_459;
const uint32 l_460 = l_439 * l_mut_309;
const uint32 l_461 = l_460 & uint32(255);
const uint32 l_462 = l_461 * uint32(3);
const uint32 l_463 = l_462 >> uint32(8);
const __half l_464 = __half(l_463);
const __half l_465 = l_464 * l_mut_74;
const __half l_466 = l_465 - l_mut_74;
l_arr_55[uint32(8)] = l_466;
const uint32 l_467 = l_441 * l_mut_309;
const uint32 l_468 = l_467 & uint32(255);
const uint32 l_469 = l_468 * uint32(3);
const uint32 l_470 = l_469 >> uint32(8);
const __half l_471 = __half(l_470);
const __half l_472 = l_471 * l_mut_74;
const __half l_473 = l_472 - l_mut_74;
l_arr_55[uint32(9)] = l_473;
l_mut_309 = l_mut_309 * uint32(3);
const uint32 l_474 = l_mut_70 >> uint32(8);
const uint32 l_475 = l_474 & uint32(255);
const uint32 l_476 = l_475 * uint32(81);
const uint32 l_477 = l_476 & uint32(255);
const uint32 l_478 = l_477 * uint32(3);
const uint32 l_479 = l_478 >> uint32(8);
const __half l_480 = __half(l_479);
const __half l_481 = l_480 * l_mut_74;
const __half l_482 = l_481 - l_mut_74;
l_arr_55[uint32(1)] = l_482;
const uint32 l_483 = l_mut_71 >> uint32(8);
const uint32 l_484 = l_483 & uint32(255);
const uint32 l_485 = l_484 * uint32(81);
const uint32 l_486 = l_485 & uint32(255);
const uint32 l_487 = l_486 * uint32(3);
const uint32 l_488 = l_487 >> uint32(8);
const __half l_489 = __half(l_488);
const __half l_490 = l_489 * l_mut_74;
const __half l_491 = l_490 - l_mut_74;
l_arr_55[uint32(5)] = l_491;
const uint32 l_492 = l_439 * l_mut_309;
const uint32 l_493 = l_492 & uint32(255);
const uint32 l_494 = l_493 * uint32(3);
const uint32 l_495 = l_494 >> uint32(8);
const __half l_496 = __half(l_495);
const __half l_497 = l_496 * l_mut_74;
const __half l_498 = l_497 - l_mut_74;
l_arr_55[uint32(10)] = l_498;
const uint32 l_499 = l_441 * l_mut_309;
const uint32 l_500 = l_499 & uint32(255);
const uint32 l_501 = l_500 * uint32(3);
const uint32 l_502 = l_501 >> uint32(8);
const __half l_503 = __half(l_502);
const __half l_504 = l_503 * l_mut_74;
const __half l_505 = l_504 - l_mut_74;
l_arr_55[uint32(11)] = l_505;
l_mut_309 = l_mut_309 * uint32(3);
const uint32 l_506 = l_mut_70 >> uint32(16);
const uint32 l_507 = l_506 & uint32(255);
const uint32 l_508 = l_507 * uint32(81);
const uint32 l_509 = l_508 & uint32(255);
const uint32 l_510 = l_509 * uint32(3);
const uint32 l_511 = l_510 >> uint32(8);
const __half l_512 = __half(l_511);
const __half l_513 = l_512 * l_mut_74;
const __half l_514 = l_513 - l_mut_74;
l_arr_55[uint32(2)] = l_514;
const uint32 l_515 = l_mut_71 >> uint32(16);
const uint32 l_516 = l_515 & uint32(255);
const uint32 l_517 = l_516 * uint32(81);
const uint32 l_518 = l_517 & uint32(255);
const uint32 l_519 = l_518 * uint32(3);
const uint32 l_520 = l_519 >> uint32(8);
const __half l_521 = __half(l_520);
const __half l_522 = l_521 * l_mut_74;
const __half l_523 = l_522 - l_mut_74;
l_arr_55[uint32(6)] = l_523;
const uint32 l_524 = l_439 * l_mut_309;
const uint32 l_525 = l_524 & uint32(255);
const uint32 l_526 = l_525 * uint32(3);
const uint32 l_527 = l_526 >> uint32(8);
const __half l_528 = __half(l_527);
const __half l_529 = l_528 * l_mut_74;
const __half l_530 = l_529 - l_mut_74;
l_arr_55[uint32(12)] = l_530;
const uint32 l_531 = l_441 * l_mut_309;
const uint32 l_532 = l_531 & uint32(255);
const uint32 l_533 = l_532 * uint32(3);
const uint32 l_534 = l_533 >> uint32(8);
const __half l_535 = __half(l_534);
const __half l_536 = l_535 * l_mut_74;
const __half l_537 = l_536 - l_mut_74;
l_arr_55[uint32(13)] = l_537;
l_mut_309 = l_mut_309 * uint32(3);
const uint32 l_538 = l_mut_70 >> uint32(24);
const uint32 l_539 = l_538 & uint32(255);
const uint32 l_540 = l_539 * uint32(81);
const uint32 l_541 = l_540 & uint32(255);
const uint32 l_542 = l_541 * uint32(3);
const uint32 l_543 = l_542 >> uint32(8);
const __half l_544 = __half(l_543);
const __half l_545 = l_544 * l_mut_74;
const __half l_546 = l_545 - l_mut_74;
l_arr_55[uint32(3)] = l_546;
const uint32 l_547 = l_mut_71 >> uint32(24);
const uint32 l_548 = l_547 & uint32(255);
const uint32 l_549 = l_548 * uint32(81);
const uint32 l_550 = l_549 & uint32(255);
const uint32 l_551 = l_550 * uint32(3);
const uint32 l_552 = l_551 >> uint32(8);
const __half l_553 = __half(l_552);
const __half l_554 = l_553 * l_mut_74;
const __half l_555 = l_554 - l_mut_74;
l_arr_55[uint32(7)] = l_555;
const uint32 l_556 = l_439 * l_mut_309;
const uint32 l_557 = l_556 & uint32(255);
const uint32 l_558 = l_557 * uint32(3);
const uint32 l_559 = l_558 >> uint32(8);
const __half l_560 = __half(l_559);
const __half l_561 = l_560 * l_mut_74;
const __half l_562 = l_561 - l_mut_74;
l_arr_55[uint32(14)] = l_562;
const uint32 l_563 = l_441 * l_mut_309;
const uint32 l_564 = l_563 & uint32(255);
const uint32 l_565 = l_564 * uint32(3);
const uint32 l_566 = l_565 >> uint32(8);
const __half l_567 = __half(l_566);
const __half l_568 = l_567 * l_mut_74;
const __half l_569 = l_568 - l_mut_74;
l_arr_55[uint32(15)] = l_569;
l_mut_309 = l_mut_309 * uint32(3);
}
}
__syncthreads();

const uint32 l_570 = l_59 + uint32(0);
const __half l_571 = l_arr_54[uint32(0)];
shared_memory_56[l_570] = l_571;
const uint32 l_572 = l_59 + uint32(1);
const __half l_573 = l_arr_54[uint32(1)];
shared_memory_56[l_572] = l_573;
const uint32 l_574 = l_59 + uint32(2);
const __half l_575 = l_arr_54[uint32(2)];
shared_memory_56[l_574] = l_575;
const uint32 l_576 = l_59 + uint32(3);
const __half l_577 = l_arr_54[uint32(3)];
shared_memory_56[l_576] = l_577;
const uint32 l_578 = l_59 + uint32(4);
const __half l_579 = l_arr_54[uint32(4)];
shared_memory_56[l_578] = l_579;
const uint32 l_580 = l_59 + uint32(5);
const __half l_581 = l_arr_54[uint32(5)];
shared_memory_56[l_580] = l_581;
const uint32 l_582 = l_59 + uint32(6);
const __half l_583 = l_arr_54[uint32(6)];
shared_memory_56[l_582] = l_583;
const uint32 l_584 = l_59 + uint32(7);
const __half l_585 = l_arr_54[uint32(7)];
shared_memory_56[l_584] = l_585;
const uint32 l_586 = l_59 + uint32(1280);
const uint32 l_587 = l_586 + uint32(0);
const __half l_588 = l_arr_54[uint32(8)];
shared_memory_56[l_587] = l_588;
const uint32 l_589 = l_586 + uint32(1);
const __half l_590 = l_arr_54[uint32(9)];
shared_memory_56[l_589] = l_590;
const uint32 l_591 = l_586 + uint32(2);
const __half l_592 = l_arr_54[uint32(10)];
shared_memory_56[l_591] = l_592;
const uint32 l_593 = l_586 + uint32(3);
const __half l_594 = l_arr_54[uint32(11)];
shared_memory_56[l_593] = l_594;
const uint32 l_595 = l_586 + uint32(4);
const __half l_596 = l_arr_54[uint32(12)];
shared_memory_56[l_595] = l_596;
const uint32 l_597 = l_586 + uint32(5);
const __half l_598 = l_arr_54[uint32(13)];
shared_memory_56[l_597] = l_598;
const uint32 l_599 = l_586 + uint32(6);
const __half l_600 = l_arr_54[uint32(14)];
shared_memory_56[l_599] = l_600;
const uint32 l_601 = l_586 + uint32(7);
const __half l_602 = l_arr_54[uint32(15)];
shared_memory_56[l_601] = l_602;
const uint32 l_603 = l_62 + uint32(0);
const __half l_604 = l_arr_55[uint32(0)];
shared_memory_57[l_603] = l_604;
const uint32 l_605 = l_62 + uint32(1);
const __half l_606 = l_arr_55[uint32(1)];
shared_memory_57[l_605] = l_606;
const uint32 l_607 = l_62 + uint32(2);
const __half l_608 = l_arr_55[uint32(2)];
shared_memory_57[l_607] = l_608;
const uint32 l_609 = l_62 + uint32(3);
const __half l_610 = l_arr_55[uint32(3)];
shared_memory_57[l_609] = l_610;
const uint32 l_611 = l_62 + uint32(4);
const __half l_612 = l_arr_55[uint32(4)];
shared_memory_57[l_611] = l_612;
const uint32 l_613 = l_62 + uint32(5);
const __half l_614 = l_arr_55[uint32(5)];
shared_memory_57[l_613] = l_614;
const uint32 l_615 = l_62 + uint32(6);
const __half l_616 = l_arr_55[uint32(6)];
shared_memory_57[l_615] = l_616;
const uint32 l_617 = l_62 + uint32(7);
const __half l_618 = l_arr_55[uint32(7)];
shared_memory_57[l_617] = l_618;
const uint32 l_619 = l_62 + uint32(8);
const __half l_620 = l_arr_55[uint32(8)];
shared_memory_57[l_619] = l_620;
const uint32 l_621 = l_62 + uint32(9);
const __half l_622 = l_arr_55[uint32(9)];
shared_memory_57[l_621] = l_622;
const uint32 l_623 = l_62 + uint32(10);
const __half l_624 = l_arr_55[uint32(10)];
shared_memory_57[l_623] = l_624;
const uint32 l_625 = l_62 + uint32(11);
const __half l_626 = l_arr_55[uint32(11)];
shared_memory_57[l_625] = l_626;
const uint32 l_627 = l_62 + uint32(12);
const __half l_628 = l_arr_55[uint32(12)];
shared_memory_57[l_627] = l_628;
const uint32 l_629 = l_62 + uint32(13);
const __half l_630 = l_arr_55[uint32(13)];
shared_memory_57[l_629] = l_630;
const uint32 l_631 = l_62 + uint32(14);
const __half l_632 = l_arr_55[uint32(14)];
shared_memory_57[l_631] = l_632;
const uint32 l_633 = l_62 + uint32(15);
const __half l_634 = l_arr_55[uint32(15)];
shared_memory_57[l_633] = l_634;
__syncthreads();

const uint32 l_635 = l_2 * uint32(32);
const uint32 l_636 = l_635 + uint32(0);
const uint32 l_637 = l_636 * uint32(40);
const uint32 l_638 = l_637 + uint32(0);
const uint32 l_639 = uint32(2560) - l_638;
__half *_tmp_0 = shared_memory_57 + l_638;
wmma_load___half_b_16x16x16_col_(frag_b_640, _tmp_0, uint32(40));
const uint32 l_641 = l_2 * uint32(32);
const uint32 l_642 = l_641 + uint32(16);
const uint32 l_643 = l_642 * uint32(40);
const uint32 l_644 = l_643 + uint32(0);
const uint32 l_645 = uint32(2560) - l_644;
__half *_tmp_1 = shared_memory_57 + l_644;
wmma_load___half_b_16x16x16_col_(frag_b_646, _tmp_1, uint32(40));
const uint32 l_647 = l_1 * uint32(32);
const uint32 l_648 = l_647 + uint32(0);
const uint32 l_649 = l_648 * uint32(40);
const uint32 l_650 = l_649 + uint32(0);
const uint32 l_651 = uint32(2560) - l_650;
__half *_tmp_2 = shared_memory_56 + l_650;
wmma_load___half_a_16x16x16_row_(frag_a_652, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_652, frag_b_640, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_652, frag_b_646, frag_acc_64, frag_acc_64);
const uint32 l_653 = l_1 * uint32(32);
const uint32 l_654 = l_653 + uint32(16);
const uint32 l_655 = l_654 * uint32(40);
const uint32 l_656 = l_655 + uint32(0);
const uint32 l_657 = uint32(2560) - l_656;
__half *_tmp_3 = shared_memory_56 + l_656;
wmma_load___half_a_16x16x16_row_(frag_a_658, _tmp_3, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_658, frag_b_640, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_658, frag_b_646, frag_acc_66, frag_acc_66);
const uint32 l_659 = l_2 * uint32(32);
const uint32 l_660 = l_659 + uint32(0);
const uint32 l_661 = l_660 * uint32(40);
const uint32 l_662 = l_661 + uint32(16);
const uint32 l_663 = uint32(2560) - l_662;
__half *_tmp_4 = shared_memory_57 + l_662;
wmma_load___half_b_16x16x16_col_(frag_b_664, _tmp_4, uint32(40));
const uint32 l_665 = l_2 * uint32(32);
const uint32 l_666 = l_665 + uint32(16);
const uint32 l_667 = l_666 * uint32(40);
const uint32 l_668 = l_667 + uint32(16);
const uint32 l_669 = uint32(2560) - l_668;
__half *_tmp_5 = shared_memory_57 + l_668;
wmma_load___half_b_16x16x16_col_(frag_b_670, _tmp_5, uint32(40));
const uint32 l_671 = l_1 * uint32(32);
const uint32 l_672 = l_671 + uint32(0);
const uint32 l_673 = l_672 * uint32(40);
const uint32 l_674 = l_673 + uint32(16);
const uint32 l_675 = uint32(2560) - l_674;
__half *_tmp_6 = shared_memory_56 + l_674;
wmma_load___half_a_16x16x16_row_(frag_a_676, _tmp_6, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_676, frag_b_664, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_676, frag_b_670, frag_acc_64, frag_acc_64);
const uint32 l_677 = l_1 * uint32(32);
const uint32 l_678 = l_677 + uint32(16);
const uint32 l_679 = l_678 * uint32(40);
const uint32 l_680 = l_679 + uint32(16);
const uint32 l_681 = uint32(2560) - l_680;
__half *_tmp_7 = shared_memory_56 + l_680;
wmma_load___half_a_16x16x16_row_(frag_a_682, _tmp_7, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_682, frag_b_664, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_682, frag_b_670, frag_acc_66, frag_acc_66);
}
}
const bool l_683 = l_0 == uint32(0);
if (l_683) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_684 = l_mut_7 + uint32(0);
const uint32 l_685 = l_684 + uint32(0);
const uint32 l_686 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_687 = threadIdxGlobal + uint32(0);
const uint32 l_688 = l_687 / uint32(32);
const uint32 l_689 = l_685 + l_688;
const uint32 l_690 = l_687 % uint32(32);
const uint32 l_691 = l_686 + l_690;
const bool l_692 = l_689 < l_3;
const bool l_693 = l_691 < l_4;
const bool l_694 = l_692 && l_693;
if (l_694) {
const uint32 l_695 = l_689 * l_4;
const uint32 l_696 = l_695 + l_691;
const float l_697 = shared_memory_53[l_687];
const __hip_bfloat16 l_698 = __hip_bfloat16(l_697);
buffer_2[l_696] = l_698;
}
const uint32 l_699 = threadIdxGlobal + uint32(128);
const uint32 l_700 = l_699 / uint32(32);
const uint32 l_701 = l_685 + l_700;
const uint32 l_702 = l_699 % uint32(32);
const uint32 l_703 = l_686 + l_702;
const bool l_704 = l_701 < l_3;
const bool l_705 = l_703 < l_4;
const bool l_706 = l_704 && l_705;
if (l_706) {
const uint32 l_707 = l_701 * l_4;
const uint32 l_708 = l_707 + l_703;
const float l_709 = shared_memory_53[l_699];
const __hip_bfloat16 l_710 = __hip_bfloat16(l_709);
buffer_2[l_708] = l_710;
}
const uint32 l_711 = threadIdxGlobal + uint32(256);
const uint32 l_712 = l_711 / uint32(32);
const uint32 l_713 = l_685 + l_712;
const uint32 l_714 = l_711 % uint32(32);
const uint32 l_715 = l_686 + l_714;
const bool l_716 = l_713 < l_3;
const bool l_717 = l_715 < l_4;
const bool l_718 = l_716 && l_717;
if (l_718) {
const uint32 l_719 = l_713 * l_4;
const uint32 l_720 = l_719 + l_715;
const float l_721 = shared_memory_53[l_711];
const __hip_bfloat16 l_722 = __hip_bfloat16(l_721);
buffer_2[l_720] = l_722;
}
const uint32 l_723 = threadIdxGlobal + uint32(384);
const uint32 l_724 = l_723 / uint32(32);
const uint32 l_725 = l_685 + l_724;
const uint32 l_726 = l_723 % uint32(32);
const uint32 l_727 = l_686 + l_726;
const bool l_728 = l_725 < l_3;
const bool l_729 = l_727 < l_4;
const bool l_730 = l_728 && l_729;
if (l_730) {
const uint32 l_731 = l_725 * l_4;
const uint32 l_732 = l_731 + l_727;
const float l_733 = shared_memory_53[l_723];
const __hip_bfloat16 l_734 = __hip_bfloat16(l_733);
buffer_2[l_732] = l_734;
}
__syncthreads();

const bool l_735 = l_0 == uint32(0);
if (l_735) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_11, uint32(32));
}
const uint32 l_736 = l_mut_7 + uint32(0);
const uint32 l_737 = l_736 + uint32(16);
const uint32 l_738 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_739 = threadIdxGlobal + uint32(0);
const uint32 l_740 = l_739 / uint32(32);
const uint32 l_741 = l_737 + l_740;
const uint32 l_742 = l_739 % uint32(32);
const uint32 l_743 = l_738 + l_742;
const bool l_744 = l_741 < l_3;
const bool l_745 = l_743 < l_4;
const bool l_746 = l_744 && l_745;
if (l_746) {
const uint32 l_747 = l_741 * l_4;
const uint32 l_748 = l_747 + l_743;
const float l_749 = shared_memory_53[l_739];
const __hip_bfloat16 l_750 = __hip_bfloat16(l_749);
buffer_2[l_748] = l_750;
}
const uint32 l_751 = threadIdxGlobal + uint32(128);
const uint32 l_752 = l_751 / uint32(32);
const uint32 l_753 = l_737 + l_752;
const uint32 l_754 = l_751 % uint32(32);
const uint32 l_755 = l_738 + l_754;
const bool l_756 = l_753 < l_3;
const bool l_757 = l_755 < l_4;
const bool l_758 = l_756 && l_757;
if (l_758) {
const uint32 l_759 = l_753 * l_4;
const uint32 l_760 = l_759 + l_755;
const float l_761 = shared_memory_53[l_751];
const __hip_bfloat16 l_762 = __hip_bfloat16(l_761);
buffer_2[l_760] = l_762;
}
const uint32 l_763 = threadIdxGlobal + uint32(256);
const uint32 l_764 = l_763 / uint32(32);
const uint32 l_765 = l_737 + l_764;
const uint32 l_766 = l_763 % uint32(32);
const uint32 l_767 = l_738 + l_766;
const bool l_768 = l_765 < l_3;
const bool l_769 = l_767 < l_4;
const bool l_770 = l_768 && l_769;
if (l_770) {
const uint32 l_771 = l_765 * l_4;
const uint32 l_772 = l_771 + l_767;
const float l_773 = shared_memory_53[l_763];
const __hip_bfloat16 l_774 = __hip_bfloat16(l_773);
buffer_2[l_772] = l_774;
}
const uint32 l_775 = threadIdxGlobal + uint32(384);
const uint32 l_776 = l_775 / uint32(32);
const uint32 l_777 = l_737 + l_776;
const uint32 l_778 = l_775 % uint32(32);
const uint32 l_779 = l_738 + l_778;
const bool l_780 = l_777 < l_3;
const bool l_781 = l_779 < l_4;
const bool l_782 = l_780 && l_781;
if (l_782) {
const uint32 l_783 = l_777 * l_4;
const uint32 l_784 = l_783 + l_779;
const float l_785 = shared_memory_53[l_775];
const __hip_bfloat16 l_786 = __hip_bfloat16(l_785);
buffer_2[l_784] = l_786;
}
__syncthreads();

const bool l_787 = l_0 == uint32(1);
if (l_787) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_788 = l_mut_7 + uint32(0);
const uint32 l_789 = l_788 + uint32(0);
const uint32 l_790 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_791 = threadIdxGlobal + uint32(0);
const uint32 l_792 = l_791 / uint32(32);
const uint32 l_793 = l_789 + l_792;
const uint32 l_794 = l_791 % uint32(32);
const uint32 l_795 = l_790 + l_794;
const bool l_796 = l_793 < l_3;
const bool l_797 = l_795 < l_4;
const bool l_798 = l_796 && l_797;
if (l_798) {
const uint32 l_799 = l_793 * l_4;
const uint32 l_800 = l_799 + l_795;
const float l_801 = shared_memory_53[l_791];
const __hip_bfloat16 l_802 = __hip_bfloat16(l_801);
buffer_2[l_800] = l_802;
}
const uint32 l_803 = threadIdxGlobal + uint32(128);
const uint32 l_804 = l_803 / uint32(32);
const uint32 l_805 = l_789 + l_804;
const uint32 l_806 = l_803 % uint32(32);
const uint32 l_807 = l_790 + l_806;
const bool l_808 = l_805 < l_3;
const bool l_809 = l_807 < l_4;
const bool l_810 = l_808 && l_809;
if (l_810) {
const uint32 l_811 = l_805 * l_4;
const uint32 l_812 = l_811 + l_807;
const float l_813 = shared_memory_53[l_803];
const __hip_bfloat16 l_814 = __hip_bfloat16(l_813);
buffer_2[l_812] = l_814;
}
const uint32 l_815 = threadIdxGlobal + uint32(256);
const uint32 l_816 = l_815 / uint32(32);
const uint32 l_817 = l_789 + l_816;
const uint32 l_818 = l_815 % uint32(32);
const uint32 l_819 = l_790 + l_818;
const bool l_820 = l_817 < l_3;
const bool l_821 = l_819 < l_4;
const bool l_822 = l_820 && l_821;
if (l_822) {
const uint32 l_823 = l_817 * l_4;
const uint32 l_824 = l_823 + l_819;
const float l_825 = shared_memory_53[l_815];
const __hip_bfloat16 l_826 = __hip_bfloat16(l_825);
buffer_2[l_824] = l_826;
}
const uint32 l_827 = threadIdxGlobal + uint32(384);
const uint32 l_828 = l_827 / uint32(32);
const uint32 l_829 = l_789 + l_828;
const uint32 l_830 = l_827 % uint32(32);
const uint32 l_831 = l_790 + l_830;
const bool l_832 = l_829 < l_3;
const bool l_833 = l_831 < l_4;
const bool l_834 = l_832 && l_833;
if (l_834) {
const uint32 l_835 = l_829 * l_4;
const uint32 l_836 = l_835 + l_831;
const float l_837 = shared_memory_53[l_827];
const __hip_bfloat16 l_838 = __hip_bfloat16(l_837);
buffer_2[l_836] = l_838;
}
__syncthreads();

const bool l_839 = l_0 == uint32(1);
if (l_839) {
float *_tmp_14 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_14, uint32(32));
float *_tmp_15 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_15, uint32(32));
}
const uint32 l_840 = l_mut_7 + uint32(0);
const uint32 l_841 = l_840 + uint32(16);
const uint32 l_842 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_843 = threadIdxGlobal + uint32(0);
const uint32 l_844 = l_843 / uint32(32);
const uint32 l_845 = l_841 + l_844;
const uint32 l_846 = l_843 % uint32(32);
const uint32 l_847 = l_842 + l_846;
const bool l_848 = l_845 < l_3;
const bool l_849 = l_847 < l_4;
const bool l_850 = l_848 && l_849;
if (l_850) {
const uint32 l_851 = l_845 * l_4;
const uint32 l_852 = l_851 + l_847;
const float l_853 = shared_memory_53[l_843];
const __hip_bfloat16 l_854 = __hip_bfloat16(l_853);
buffer_2[l_852] = l_854;
}
const uint32 l_855 = threadIdxGlobal + uint32(128);
const uint32 l_856 = l_855 / uint32(32);
const uint32 l_857 = l_841 + l_856;
const uint32 l_858 = l_855 % uint32(32);
const uint32 l_859 = l_842 + l_858;
const bool l_860 = l_857 < l_3;
const bool l_861 = l_859 < l_4;
const bool l_862 = l_860 && l_861;
if (l_862) {
const uint32 l_863 = l_857 * l_4;
const uint32 l_864 = l_863 + l_859;
const float l_865 = shared_memory_53[l_855];
const __hip_bfloat16 l_866 = __hip_bfloat16(l_865);
buffer_2[l_864] = l_866;
}
const uint32 l_867 = threadIdxGlobal + uint32(256);
const uint32 l_868 = l_867 / uint32(32);
const uint32 l_869 = l_841 + l_868;
const uint32 l_870 = l_867 % uint32(32);
const uint32 l_871 = l_842 + l_870;
const bool l_872 = l_869 < l_3;
const bool l_873 = l_871 < l_4;
const bool l_874 = l_872 && l_873;
if (l_874) {
const uint32 l_875 = l_869 * l_4;
const uint32 l_876 = l_875 + l_871;
const float l_877 = shared_memory_53[l_867];
const __hip_bfloat16 l_878 = __hip_bfloat16(l_877);
buffer_2[l_876] = l_878;
}
const uint32 l_879 = threadIdxGlobal + uint32(384);
const uint32 l_880 = l_879 / uint32(32);
const uint32 l_881 = l_841 + l_880;
const uint32 l_882 = l_879 % uint32(32);
const uint32 l_883 = l_842 + l_882;
const bool l_884 = l_881 < l_3;
const bool l_885 = l_883 < l_4;
const bool l_886 = l_884 && l_885;
if (l_886) {
const uint32 l_887 = l_881 * l_4;
const uint32 l_888 = l_887 + l_883;
const float l_889 = shared_memory_53[l_879];
const __hip_bfloat16 l_890 = __hip_bfloat16(l_889);
buffer_2[l_888] = l_890;
}
__syncthreads();

const bool l_891 = l_0 == uint32(2);
if (l_891) {
float *_tmp_16 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_16, uint32(32));
float *_tmp_17 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_17, uint32(32));
}
const uint32 l_892 = l_mut_7 + uint32(32);
const uint32 l_893 = l_892 + uint32(0);
const uint32 l_894 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_895 = threadIdxGlobal + uint32(0);
const uint32 l_896 = l_895 / uint32(32);
const uint32 l_897 = l_893 + l_896;
const uint32 l_898 = l_895 % uint32(32);
const uint32 l_899 = l_894 + l_898;
const bool l_900 = l_897 < l_3;
const bool l_901 = l_899 < l_4;
const bool l_902 = l_900 && l_901;
if (l_902) {
const uint32 l_903 = l_897 * l_4;
const uint32 l_904 = l_903 + l_899;
const float l_905 = shared_memory_53[l_895];
const __hip_bfloat16 l_906 = __hip_bfloat16(l_905);
buffer_2[l_904] = l_906;
}
const uint32 l_907 = threadIdxGlobal + uint32(128);
const uint32 l_908 = l_907 / uint32(32);
const uint32 l_909 = l_893 + l_908;
const uint32 l_910 = l_907 % uint32(32);
const uint32 l_911 = l_894 + l_910;
const bool l_912 = l_909 < l_3;
const bool l_913 = l_911 < l_4;
const bool l_914 = l_912 && l_913;
if (l_914) {
const uint32 l_915 = l_909 * l_4;
const uint32 l_916 = l_915 + l_911;
const float l_917 = shared_memory_53[l_907];
const __hip_bfloat16 l_918 = __hip_bfloat16(l_917);
buffer_2[l_916] = l_918;
}
const uint32 l_919 = threadIdxGlobal + uint32(256);
const uint32 l_920 = l_919 / uint32(32);
const uint32 l_921 = l_893 + l_920;
const uint32 l_922 = l_919 % uint32(32);
const uint32 l_923 = l_894 + l_922;
const bool l_924 = l_921 < l_3;
const bool l_925 = l_923 < l_4;
const bool l_926 = l_924 && l_925;
if (l_926) {
const uint32 l_927 = l_921 * l_4;
const uint32 l_928 = l_927 + l_923;
const float l_929 = shared_memory_53[l_919];
const __hip_bfloat16 l_930 = __hip_bfloat16(l_929);
buffer_2[l_928] = l_930;
}
const uint32 l_931 = threadIdxGlobal + uint32(384);
const uint32 l_932 = l_931 / uint32(32);
const uint32 l_933 = l_893 + l_932;
const uint32 l_934 = l_931 % uint32(32);
const uint32 l_935 = l_894 + l_934;
const bool l_936 = l_933 < l_3;
const bool l_937 = l_935 < l_4;
const bool l_938 = l_936 && l_937;
if (l_938) {
const uint32 l_939 = l_933 * l_4;
const uint32 l_940 = l_939 + l_935;
const float l_941 = shared_memory_53[l_931];
const __hip_bfloat16 l_942 = __hip_bfloat16(l_941);
buffer_2[l_940] = l_942;
}
__syncthreads();

const bool l_943 = l_0 == uint32(2);
if (l_943) {
float *_tmp_18 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_18, uint32(32));
float *_tmp_19 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_19, uint32(32));
}
const uint32 l_944 = l_mut_7 + uint32(32);
const uint32 l_945 = l_944 + uint32(16);
const uint32 l_946 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_947 = threadIdxGlobal + uint32(0);
const uint32 l_948 = l_947 / uint32(32);
const uint32 l_949 = l_945 + l_948;
const uint32 l_950 = l_947 % uint32(32);
const uint32 l_951 = l_946 + l_950;
const bool l_952 = l_949 < l_3;
const bool l_953 = l_951 < l_4;
const bool l_954 = l_952 && l_953;
if (l_954) {
const uint32 l_955 = l_949 * l_4;
const uint32 l_956 = l_955 + l_951;
const float l_957 = shared_memory_53[l_947];
const __hip_bfloat16 l_958 = __hip_bfloat16(l_957);
buffer_2[l_956] = l_958;
}
const uint32 l_959 = threadIdxGlobal + uint32(128);
const uint32 l_960 = l_959 / uint32(32);
const uint32 l_961 = l_945 + l_960;
const uint32 l_962 = l_959 % uint32(32);
const uint32 l_963 = l_946 + l_962;
const bool l_964 = l_961 < l_3;
const bool l_965 = l_963 < l_4;
const bool l_966 = l_964 && l_965;
if (l_966) {
const uint32 l_967 = l_961 * l_4;
const uint32 l_968 = l_967 + l_963;
const float l_969 = shared_memory_53[l_959];
const __hip_bfloat16 l_970 = __hip_bfloat16(l_969);
buffer_2[l_968] = l_970;
}
const uint32 l_971 = threadIdxGlobal + uint32(256);
const uint32 l_972 = l_971 / uint32(32);
const uint32 l_973 = l_945 + l_972;
const uint32 l_974 = l_971 % uint32(32);
const uint32 l_975 = l_946 + l_974;
const bool l_976 = l_973 < l_3;
const bool l_977 = l_975 < l_4;
const bool l_978 = l_976 && l_977;
if (l_978) {
const uint32 l_979 = l_973 * l_4;
const uint32 l_980 = l_979 + l_975;
const float l_981 = shared_memory_53[l_971];
const __hip_bfloat16 l_982 = __hip_bfloat16(l_981);
buffer_2[l_980] = l_982;
}
const uint32 l_983 = threadIdxGlobal + uint32(384);
const uint32 l_984 = l_983 / uint32(32);
const uint32 l_985 = l_945 + l_984;
const uint32 l_986 = l_983 % uint32(32);
const uint32 l_987 = l_946 + l_986;
const bool l_988 = l_985 < l_3;
const bool l_989 = l_987 < l_4;
const bool l_990 = l_988 && l_989;
if (l_990) {
const uint32 l_991 = l_985 * l_4;
const uint32 l_992 = l_991 + l_987;
const float l_993 = shared_memory_53[l_983];
const __hip_bfloat16 l_994 = __hip_bfloat16(l_993);
buffer_2[l_992] = l_994;
}
__syncthreads();

const bool l_995 = l_0 == uint32(3);
if (l_995) {
float *_tmp_20 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_20, uint32(32));
float *_tmp_21 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_21, uint32(32));
}
const uint32 l_996 = l_mut_7 + uint32(32);
const uint32 l_997 = l_996 + uint32(0);
const uint32 l_998 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_999 = threadIdxGlobal + uint32(0);
const uint32 l_1000 = l_999 / uint32(32);
const uint32 l_1001 = l_997 + l_1000;
const uint32 l_1002 = l_999 % uint32(32);
const uint32 l_1003 = l_998 + l_1002;
const bool l_1004 = l_1001 < l_3;
const bool l_1005 = l_1003 < l_4;
const bool l_1006 = l_1004 && l_1005;
if (l_1006) {
const uint32 l_1007 = l_1001 * l_4;
const uint32 l_1008 = l_1007 + l_1003;
const float l_1009 = shared_memory_53[l_999];
const __hip_bfloat16 l_1010 = __hip_bfloat16(l_1009);
buffer_2[l_1008] = l_1010;
}
const uint32 l_1011 = threadIdxGlobal + uint32(128);
const uint32 l_1012 = l_1011 / uint32(32);
const uint32 l_1013 = l_997 + l_1012;
const uint32 l_1014 = l_1011 % uint32(32);
const uint32 l_1015 = l_998 + l_1014;
const bool l_1016 = l_1013 < l_3;
const bool l_1017 = l_1015 < l_4;
const bool l_1018 = l_1016 && l_1017;
if (l_1018) {
const uint32 l_1019 = l_1013 * l_4;
const uint32 l_1020 = l_1019 + l_1015;
const float l_1021 = shared_memory_53[l_1011];
const __hip_bfloat16 l_1022 = __hip_bfloat16(l_1021);
buffer_2[l_1020] = l_1022;
}
const uint32 l_1023 = threadIdxGlobal + uint32(256);
const uint32 l_1024 = l_1023 / uint32(32);
const uint32 l_1025 = l_997 + l_1024;
const uint32 l_1026 = l_1023 % uint32(32);
const uint32 l_1027 = l_998 + l_1026;
const bool l_1028 = l_1025 < l_3;
const bool l_1029 = l_1027 < l_4;
const bool l_1030 = l_1028 && l_1029;
if (l_1030) {
const uint32 l_1031 = l_1025 * l_4;
const uint32 l_1032 = l_1031 + l_1027;
const float l_1033 = shared_memory_53[l_1023];
const __hip_bfloat16 l_1034 = __hip_bfloat16(l_1033);
buffer_2[l_1032] = l_1034;
}
const uint32 l_1035 = threadIdxGlobal + uint32(384);
const uint32 l_1036 = l_1035 / uint32(32);
const uint32 l_1037 = l_997 + l_1036;
const uint32 l_1038 = l_1035 % uint32(32);
const uint32 l_1039 = l_998 + l_1038;
const bool l_1040 = l_1037 < l_3;
const bool l_1041 = l_1039 < l_4;
const bool l_1042 = l_1040 && l_1041;
if (l_1042) {
const uint32 l_1043 = l_1037 * l_4;
const uint32 l_1044 = l_1043 + l_1039;
const float l_1045 = shared_memory_53[l_1035];
const __hip_bfloat16 l_1046 = __hip_bfloat16(l_1045);
buffer_2[l_1044] = l_1046;
}
__syncthreads();

const bool l_1047 = l_0 == uint32(3);
if (l_1047) {
float *_tmp_22 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_22, uint32(32));
float *_tmp_23 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_23, uint32(32));
}
const uint32 l_1048 = l_mut_7 + uint32(32);
const uint32 l_1049 = l_1048 + uint32(16);
const uint32 l_1050 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_1051 = threadIdxGlobal + uint32(0);
const uint32 l_1052 = l_1051 / uint32(32);
const uint32 l_1053 = l_1049 + l_1052;
const uint32 l_1054 = l_1051 % uint32(32);
const uint32 l_1055 = l_1050 + l_1054;
const bool l_1056 = l_1053 < l_3;
const bool l_1057 = l_1055 < l_4;
const bool l_1058 = l_1056 && l_1057;
if (l_1058) {
const uint32 l_1059 = l_1053 * l_4;
const uint32 l_1060 = l_1059 + l_1055;
const float l_1061 = shared_memory_53[l_1051];
const __hip_bfloat16 l_1062 = __hip_bfloat16(l_1061);
buffer_2[l_1060] = l_1062;
}
const uint32 l_1063 = threadIdxGlobal + uint32(128);
const uint32 l_1064 = l_1063 / uint32(32);
const uint32 l_1065 = l_1049 + l_1064;
const uint32 l_1066 = l_1063 % uint32(32);
const uint32 l_1067 = l_1050 + l_1066;
const bool l_1068 = l_1065 < l_3;
const bool l_1069 = l_1067 < l_4;
const bool l_1070 = l_1068 && l_1069;
if (l_1070) {
const uint32 l_1071 = l_1065 * l_4;
const uint32 l_1072 = l_1071 + l_1067;
const float l_1073 = shared_memory_53[l_1063];
const __hip_bfloat16 l_1074 = __hip_bfloat16(l_1073);
buffer_2[l_1072] = l_1074;
}
const uint32 l_1075 = threadIdxGlobal + uint32(256);
const uint32 l_1076 = l_1075 / uint32(32);
const uint32 l_1077 = l_1049 + l_1076;
const uint32 l_1078 = l_1075 % uint32(32);
const uint32 l_1079 = l_1050 + l_1078;
const bool l_1080 = l_1077 < l_3;
const bool l_1081 = l_1079 < l_4;
const bool l_1082 = l_1080 && l_1081;
if (l_1082) {
const uint32 l_1083 = l_1077 * l_4;
const uint32 l_1084 = l_1083 + l_1079;
const float l_1085 = shared_memory_53[l_1075];
const __hip_bfloat16 l_1086 = __hip_bfloat16(l_1085);
buffer_2[l_1084] = l_1086;
}
const uint32 l_1087 = threadIdxGlobal + uint32(384);
const uint32 l_1088 = l_1087 / uint32(32);
const uint32 l_1089 = l_1049 + l_1088;
const uint32 l_1090 = l_1087 % uint32(32);
const uint32 l_1091 = l_1050 + l_1090;
const bool l_1092 = l_1089 < l_3;
const bool l_1093 = l_1091 < l_4;
const bool l_1094 = l_1092 && l_1093;
if (l_1094) {
const uint32 l_1095 = l_1089 * l_4;
const uint32 l_1096 = l_1095 + l_1091;
const float l_1097 = shared_memory_53[l_1087];
const __hip_bfloat16 l_1098 = __hip_bfloat16(l_1097);
buffer_2[l_1096] = l_1098;
}
__syncthreads();


}
