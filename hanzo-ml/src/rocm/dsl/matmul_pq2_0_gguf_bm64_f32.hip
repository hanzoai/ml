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
        

extern "C" __global__ void __launch_bounds__(128) matmul_pq2_0_gguf_f_f32(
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
__half l_mut_69;
uint32 l_mut_70;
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
const __half l_68 = __half(float(0.0));
l_mut_69 = l_68;
l_mut_38 = uint32(0);
l_mut_16 = uint32(0);
l_mut_70 = uint32(0);
const bool l_71 = threadIdxGlobal < uint32(128);
const bool l_72 = bool(true) || l_71;
if (l_72) {
const uint32 l_73 = l_52 + l_mut_67;
const uint32 l_74 = l_73 / uint32(2);
const uint32 l_75 = l_73 % uint32(2);
const uint32 l_76 = uint32(17) * l_74;
const uint32 l_77 = uint32(8) * l_75;
const uint32 l_78 = l_76 + l_77;
const uint32 l_79 = buffer_0[l_78];
const uint32 l_80 = uint32(16) * l_75;
const uint32 l_81 = l_79 >> l_80;
const uint32 l_82 = l_81 & uint32(65535);
const __half_2 l_83 = reinterpret_cast<__half_2 const&>(l_82);
const __half l_84 = l_83.i_0;
l_mut_69 = l_84;
const uint32 l_85 = uint32(17) * l_74;
const uint32 l_86 = uint32(9) * l_75;
const uint32 l_87 = l_85 + l_86;
l_mut_38 = l_87;
const uint32 l_88 = uint32(1) - l_75;
const uint32 l_89 = uint32(16) * l_88;
l_mut_16 = l_89;
const uint32 l_90 = uint32(1) - l_75;
l_mut_70 = l_90;
}

for (uint32 l_mut_91 = uint32(0); l_mut_91 < uint32(4); ++l_mut_91) {
half16_t frag_b_297;
half16_t frag_b_303;
half16_t frag_a_309;
half16_t frag_a_315;
half16_t frag_b_321;
half16_t frag_b_327;
half16_t frag_a_333;
half16_t frag_a_339;
const uint32 l_92 = l_mut_67 * uint32(4);
const uint32 l_93 = l_92 + l_mut_91;
const uint32 l_94 = l_93 * uint32(8);
const uint32 l_95 = uint32(2) * l_mut_91;
const uint32 l_96 = l_95 + l_47;
const uint32 l_97 = l_42 + l_94;
const float_4 l_98 = buffer_1[l_97];
const uint32 l_99 = l_97 + uint32(1);
const float_4 l_100 = buffer_1[l_99];
const float l_101 = l_98.i_0;
const __half l_102 = __half(l_101);
l_arr_54[uint32(0)] = l_102;
const float l_103 = l_100.i_0;
const __half l_104 = __half(l_103);
l_arr_54[uint32(4)] = l_104;
const float l_105 = l_98.i_1;
const __half l_106 = __half(l_105);
l_arr_54[uint32(1)] = l_106;
const float l_107 = l_100.i_1;
const __half l_108 = __half(l_107);
l_arr_54[uint32(5)] = l_108;
const float l_109 = l_98.i_2;
const __half l_110 = __half(l_109);
l_arr_54[uint32(2)] = l_110;
const float l_111 = l_100.i_2;
const __half l_112 = __half(l_111);
l_arr_54[uint32(6)] = l_112;
const float l_113 = l_98.i_3;
const __half l_114 = __half(l_113);
l_arr_54[uint32(3)] = l_114;
const float l_115 = l_100.i_3;
const __half l_116 = __half(l_115);
l_arr_54[uint32(7)] = l_116;
const uint32 l_117 = l_45 + l_94;
const float_4 l_118 = buffer_1[l_117];
const uint32 l_119 = l_117 + uint32(1);
const float_4 l_120 = buffer_1[l_119];
const float l_121 = l_118.i_0;
const __half l_122 = __half(l_121);
l_arr_54[uint32(8)] = l_122;
const float l_123 = l_120.i_0;
const __half l_124 = __half(l_123);
l_arr_54[uint32(12)] = l_124;
const float l_125 = l_118.i_1;
const __half l_126 = __half(l_125);
l_arr_54[uint32(9)] = l_126;
const float l_127 = l_120.i_1;
const __half l_128 = __half(l_127);
l_arr_54[uint32(13)] = l_128;
const float l_129 = l_118.i_2;
const __half l_130 = __half(l_129);
l_arr_54[uint32(10)] = l_130;
const float l_131 = l_120.i_2;
const __half l_132 = __half(l_131);
l_arr_54[uint32(14)] = l_132;
const float l_133 = l_118.i_3;
const __half l_134 = __half(l_133);
l_arr_54[uint32(11)] = l_134;
const float l_135 = l_120.i_3;
const __half l_136 = __half(l_135);
l_arr_54[uint32(15)] = l_136;
const uint32 l_137 = l_mut_38 + l_96;
const uint32 l_138 = buffer_0[l_137];
const uint32 l_139 = l_mut_38 + l_96;
const uint32 l_140 = l_139 + l_mut_70;
const uint32 l_141 = buffer_0[l_140];
const uint32 l_142 = l_138 >> l_mut_16;
const uint32 l_143 = l_141 << uint32(15);
const uint32 l_144 = uint32(17) - l_mut_16;
const uint32 l_145 = l_143 << l_144;
const uint32 l_146 = l_142 | l_145;
const uint32 l_147 = l_146 >> uint32(0);
const uint32 l_148 = l_147 & uint32(3);
const __half l_149 = __half(l_148);
const __half l_150 = l_149 * l_mut_69;
const __half l_151 = l_150 - l_mut_69;
l_arr_55[uint32(0)] = l_151;
const uint32 l_152 = l_146 >> uint32(2);
const uint32 l_153 = l_152 & uint32(3);
const __half l_154 = __half(l_153);
const __half l_155 = l_154 * l_mut_69;
const __half l_156 = l_155 - l_mut_69;
l_arr_55[uint32(1)] = l_156;
const uint32 l_157 = l_146 >> uint32(4);
const uint32 l_158 = l_157 & uint32(3);
const __half l_159 = __half(l_158);
const __half l_160 = l_159 * l_mut_69;
const __half l_161 = l_160 - l_mut_69;
l_arr_55[uint32(2)] = l_161;
const uint32 l_162 = l_146 >> uint32(6);
const uint32 l_163 = l_162 & uint32(3);
const __half l_164 = __half(l_163);
const __half l_165 = l_164 * l_mut_69;
const __half l_166 = l_165 - l_mut_69;
l_arr_55[uint32(3)] = l_166;
const uint32 l_167 = l_146 >> uint32(8);
const uint32 l_168 = l_167 & uint32(3);
const __half l_169 = __half(l_168);
const __half l_170 = l_169 * l_mut_69;
const __half l_171 = l_170 - l_mut_69;
l_arr_55[uint32(4)] = l_171;
const uint32 l_172 = l_146 >> uint32(10);
const uint32 l_173 = l_172 & uint32(3);
const __half l_174 = __half(l_173);
const __half l_175 = l_174 * l_mut_69;
const __half l_176 = l_175 - l_mut_69;
l_arr_55[uint32(5)] = l_176;
const uint32 l_177 = l_146 >> uint32(12);
const uint32 l_178 = l_177 & uint32(3);
const __half l_179 = __half(l_178);
const __half l_180 = l_179 * l_mut_69;
const __half l_181 = l_180 - l_mut_69;
l_arr_55[uint32(6)] = l_181;
const uint32 l_182 = l_146 >> uint32(14);
const uint32 l_183 = l_182 & uint32(3);
const __half l_184 = __half(l_183);
const __half l_185 = l_184 * l_mut_69;
const __half l_186 = l_185 - l_mut_69;
l_arr_55[uint32(7)] = l_186;
const uint32 l_187 = l_146 >> uint32(16);
const uint32 l_188 = l_187 & uint32(3);
const __half l_189 = __half(l_188);
const __half l_190 = l_189 * l_mut_69;
const __half l_191 = l_190 - l_mut_69;
l_arr_55[uint32(8)] = l_191;
const uint32 l_192 = l_146 >> uint32(18);
const uint32 l_193 = l_192 & uint32(3);
const __half l_194 = __half(l_193);
const __half l_195 = l_194 * l_mut_69;
const __half l_196 = l_195 - l_mut_69;
l_arr_55[uint32(9)] = l_196;
const uint32 l_197 = l_146 >> uint32(20);
const uint32 l_198 = l_197 & uint32(3);
const __half l_199 = __half(l_198);
const __half l_200 = l_199 * l_mut_69;
const __half l_201 = l_200 - l_mut_69;
l_arr_55[uint32(10)] = l_201;
const uint32 l_202 = l_146 >> uint32(22);
const uint32 l_203 = l_202 & uint32(3);
const __half l_204 = __half(l_203);
const __half l_205 = l_204 * l_mut_69;
const __half l_206 = l_205 - l_mut_69;
l_arr_55[uint32(11)] = l_206;
const uint32 l_207 = l_146 >> uint32(24);
const uint32 l_208 = l_207 & uint32(3);
const __half l_209 = __half(l_208);
const __half l_210 = l_209 * l_mut_69;
const __half l_211 = l_210 - l_mut_69;
l_arr_55[uint32(12)] = l_211;
const uint32 l_212 = l_146 >> uint32(26);
const uint32 l_213 = l_212 & uint32(3);
const __half l_214 = __half(l_213);
const __half l_215 = l_214 * l_mut_69;
const __half l_216 = l_215 - l_mut_69;
l_arr_55[uint32(13)] = l_216;
const uint32 l_217 = l_146 >> uint32(28);
const uint32 l_218 = l_217 & uint32(3);
const __half l_219 = __half(l_218);
const __half l_220 = l_219 * l_mut_69;
const __half l_221 = l_220 - l_mut_69;
l_arr_55[uint32(14)] = l_221;
const uint32 l_222 = l_146 >> uint32(30);
const uint32 l_223 = l_222 & uint32(3);
const __half l_224 = __half(l_223);
const __half l_225 = l_224 * l_mut_69;
const __half l_226 = l_225 - l_mut_69;
l_arr_55[uint32(15)] = l_226;
__syncthreads();

const uint32 l_227 = l_59 + uint32(0);
const __half l_228 = l_arr_54[uint32(0)];
shared_memory_56[l_227] = l_228;
const uint32 l_229 = l_59 + uint32(1);
const __half l_230 = l_arr_54[uint32(1)];
shared_memory_56[l_229] = l_230;
const uint32 l_231 = l_59 + uint32(2);
const __half l_232 = l_arr_54[uint32(2)];
shared_memory_56[l_231] = l_232;
const uint32 l_233 = l_59 + uint32(3);
const __half l_234 = l_arr_54[uint32(3)];
shared_memory_56[l_233] = l_234;
const uint32 l_235 = l_59 + uint32(4);
const __half l_236 = l_arr_54[uint32(4)];
shared_memory_56[l_235] = l_236;
const uint32 l_237 = l_59 + uint32(5);
const __half l_238 = l_arr_54[uint32(5)];
shared_memory_56[l_237] = l_238;
const uint32 l_239 = l_59 + uint32(6);
const __half l_240 = l_arr_54[uint32(6)];
shared_memory_56[l_239] = l_240;
const uint32 l_241 = l_59 + uint32(7);
const __half l_242 = l_arr_54[uint32(7)];
shared_memory_56[l_241] = l_242;
const uint32 l_243 = l_59 + uint32(1280);
const uint32 l_244 = l_243 + uint32(0);
const __half l_245 = l_arr_54[uint32(8)];
shared_memory_56[l_244] = l_245;
const uint32 l_246 = l_243 + uint32(1);
const __half l_247 = l_arr_54[uint32(9)];
shared_memory_56[l_246] = l_247;
const uint32 l_248 = l_243 + uint32(2);
const __half l_249 = l_arr_54[uint32(10)];
shared_memory_56[l_248] = l_249;
const uint32 l_250 = l_243 + uint32(3);
const __half l_251 = l_arr_54[uint32(11)];
shared_memory_56[l_250] = l_251;
const uint32 l_252 = l_243 + uint32(4);
const __half l_253 = l_arr_54[uint32(12)];
shared_memory_56[l_252] = l_253;
const uint32 l_254 = l_243 + uint32(5);
const __half l_255 = l_arr_54[uint32(13)];
shared_memory_56[l_254] = l_255;
const uint32 l_256 = l_243 + uint32(6);
const __half l_257 = l_arr_54[uint32(14)];
shared_memory_56[l_256] = l_257;
const uint32 l_258 = l_243 + uint32(7);
const __half l_259 = l_arr_54[uint32(15)];
shared_memory_56[l_258] = l_259;
const uint32 l_260 = l_62 + uint32(0);
const __half l_261 = l_arr_55[uint32(0)];
shared_memory_57[l_260] = l_261;
const uint32 l_262 = l_62 + uint32(1);
const __half l_263 = l_arr_55[uint32(1)];
shared_memory_57[l_262] = l_263;
const uint32 l_264 = l_62 + uint32(2);
const __half l_265 = l_arr_55[uint32(2)];
shared_memory_57[l_264] = l_265;
const uint32 l_266 = l_62 + uint32(3);
const __half l_267 = l_arr_55[uint32(3)];
shared_memory_57[l_266] = l_267;
const uint32 l_268 = l_62 + uint32(4);
const __half l_269 = l_arr_55[uint32(4)];
shared_memory_57[l_268] = l_269;
const uint32 l_270 = l_62 + uint32(5);
const __half l_271 = l_arr_55[uint32(5)];
shared_memory_57[l_270] = l_271;
const uint32 l_272 = l_62 + uint32(6);
const __half l_273 = l_arr_55[uint32(6)];
shared_memory_57[l_272] = l_273;
const uint32 l_274 = l_62 + uint32(7);
const __half l_275 = l_arr_55[uint32(7)];
shared_memory_57[l_274] = l_275;
const uint32 l_276 = l_62 + uint32(8);
const __half l_277 = l_arr_55[uint32(8)];
shared_memory_57[l_276] = l_277;
const uint32 l_278 = l_62 + uint32(9);
const __half l_279 = l_arr_55[uint32(9)];
shared_memory_57[l_278] = l_279;
const uint32 l_280 = l_62 + uint32(10);
const __half l_281 = l_arr_55[uint32(10)];
shared_memory_57[l_280] = l_281;
const uint32 l_282 = l_62 + uint32(11);
const __half l_283 = l_arr_55[uint32(11)];
shared_memory_57[l_282] = l_283;
const uint32 l_284 = l_62 + uint32(12);
const __half l_285 = l_arr_55[uint32(12)];
shared_memory_57[l_284] = l_285;
const uint32 l_286 = l_62 + uint32(13);
const __half l_287 = l_arr_55[uint32(13)];
shared_memory_57[l_286] = l_287;
const uint32 l_288 = l_62 + uint32(14);
const __half l_289 = l_arr_55[uint32(14)];
shared_memory_57[l_288] = l_289;
const uint32 l_290 = l_62 + uint32(15);
const __half l_291 = l_arr_55[uint32(15)];
shared_memory_57[l_290] = l_291;
__syncthreads();

const uint32 l_292 = l_2 * uint32(32);
const uint32 l_293 = l_292 + uint32(0);
const uint32 l_294 = l_293 * uint32(40);
const uint32 l_295 = l_294 + uint32(0);
const uint32 l_296 = uint32(2560) - l_295;
__half *_tmp_0 = shared_memory_57 + l_295;
wmma_load___half_b_16x16x16_col_(frag_b_297, _tmp_0, uint32(40));
const uint32 l_298 = l_2 * uint32(32);
const uint32 l_299 = l_298 + uint32(16);
const uint32 l_300 = l_299 * uint32(40);
const uint32 l_301 = l_300 + uint32(0);
const uint32 l_302 = uint32(2560) - l_301;
__half *_tmp_1 = shared_memory_57 + l_301;
wmma_load___half_b_16x16x16_col_(frag_b_303, _tmp_1, uint32(40));
const uint32 l_304 = l_1 * uint32(32);
const uint32 l_305 = l_304 + uint32(0);
const uint32 l_306 = l_305 * uint32(40);
const uint32 l_307 = l_306 + uint32(0);
const uint32 l_308 = uint32(2560) - l_307;
__half *_tmp_2 = shared_memory_56 + l_307;
wmma_load___half_a_16x16x16_row_(frag_a_309, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_309, frag_b_297, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_309, frag_b_303, frag_acc_64, frag_acc_64);
const uint32 l_310 = l_1 * uint32(32);
const uint32 l_311 = l_310 + uint32(16);
const uint32 l_312 = l_311 * uint32(40);
const uint32 l_313 = l_312 + uint32(0);
const uint32 l_314 = uint32(2560) - l_313;
__half *_tmp_3 = shared_memory_56 + l_313;
wmma_load___half_a_16x16x16_row_(frag_a_315, _tmp_3, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_315, frag_b_297, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_315, frag_b_303, frag_acc_66, frag_acc_66);
const uint32 l_316 = l_2 * uint32(32);
const uint32 l_317 = l_316 + uint32(0);
const uint32 l_318 = l_317 * uint32(40);
const uint32 l_319 = l_318 + uint32(16);
const uint32 l_320 = uint32(2560) - l_319;
__half *_tmp_4 = shared_memory_57 + l_319;
wmma_load___half_b_16x16x16_col_(frag_b_321, _tmp_4, uint32(40));
const uint32 l_322 = l_2 * uint32(32);
const uint32 l_323 = l_322 + uint32(16);
const uint32 l_324 = l_323 * uint32(40);
const uint32 l_325 = l_324 + uint32(16);
const uint32 l_326 = uint32(2560) - l_325;
__half *_tmp_5 = shared_memory_57 + l_325;
wmma_load___half_b_16x16x16_col_(frag_b_327, _tmp_5, uint32(40));
const uint32 l_328 = l_1 * uint32(32);
const uint32 l_329 = l_328 + uint32(0);
const uint32 l_330 = l_329 * uint32(40);
const uint32 l_331 = l_330 + uint32(16);
const uint32 l_332 = uint32(2560) - l_331;
__half *_tmp_6 = shared_memory_56 + l_331;
wmma_load___half_a_16x16x16_row_(frag_a_333, _tmp_6, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_333, frag_b_321, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_333, frag_b_327, frag_acc_64, frag_acc_64);
const uint32 l_334 = l_1 * uint32(32);
const uint32 l_335 = l_334 + uint32(16);
const uint32 l_336 = l_335 * uint32(40);
const uint32 l_337 = l_336 + uint32(16);
const uint32 l_338 = uint32(2560) - l_337;
__half *_tmp_7 = shared_memory_56 + l_337;
wmma_load___half_a_16x16x16_row_(frag_a_339, _tmp_7, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_339, frag_b_321, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_339, frag_b_327, frag_acc_66, frag_acc_66);
}
}
const bool l_340 = l_0 == uint32(0);
if (l_340) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_341 = l_mut_7 + uint32(0);
const uint32 l_342 = l_341 + uint32(0);
const uint32 l_343 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_344 = threadIdxGlobal + uint32(0);
const uint32 l_345 = l_344 / uint32(32);
const uint32 l_346 = l_342 + l_345;
const uint32 l_347 = l_344 % uint32(32);
const uint32 l_348 = l_343 + l_347;
const bool l_349 = l_346 < l_3;
const bool l_350 = l_348 < l_4;
const bool l_351 = l_349 && l_350;
if (l_351) {
const uint32 l_352 = l_346 * l_4;
const uint32 l_353 = l_352 + l_348;
const float l_354 = shared_memory_53[l_344];
buffer_2[l_353] = l_354;
}
const uint32 l_355 = threadIdxGlobal + uint32(128);
const uint32 l_356 = l_355 / uint32(32);
const uint32 l_357 = l_342 + l_356;
const uint32 l_358 = l_355 % uint32(32);
const uint32 l_359 = l_343 + l_358;
const bool l_360 = l_357 < l_3;
const bool l_361 = l_359 < l_4;
const bool l_362 = l_360 && l_361;
if (l_362) {
const uint32 l_363 = l_357 * l_4;
const uint32 l_364 = l_363 + l_359;
const float l_365 = shared_memory_53[l_355];
buffer_2[l_364] = l_365;
}
const uint32 l_366 = threadIdxGlobal + uint32(256);
const uint32 l_367 = l_366 / uint32(32);
const uint32 l_368 = l_342 + l_367;
const uint32 l_369 = l_366 % uint32(32);
const uint32 l_370 = l_343 + l_369;
const bool l_371 = l_368 < l_3;
const bool l_372 = l_370 < l_4;
const bool l_373 = l_371 && l_372;
if (l_373) {
const uint32 l_374 = l_368 * l_4;
const uint32 l_375 = l_374 + l_370;
const float l_376 = shared_memory_53[l_366];
buffer_2[l_375] = l_376;
}
const uint32 l_377 = threadIdxGlobal + uint32(384);
const uint32 l_378 = l_377 / uint32(32);
const uint32 l_379 = l_342 + l_378;
const uint32 l_380 = l_377 % uint32(32);
const uint32 l_381 = l_343 + l_380;
const bool l_382 = l_379 < l_3;
const bool l_383 = l_381 < l_4;
const bool l_384 = l_382 && l_383;
if (l_384) {
const uint32 l_385 = l_379 * l_4;
const uint32 l_386 = l_385 + l_381;
const float l_387 = shared_memory_53[l_377];
buffer_2[l_386] = l_387;
}
__syncthreads();

const bool l_388 = l_0 == uint32(0);
if (l_388) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_11, uint32(32));
}
const uint32 l_389 = l_mut_7 + uint32(0);
const uint32 l_390 = l_389 + uint32(16);
const uint32 l_391 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_392 = threadIdxGlobal + uint32(0);
const uint32 l_393 = l_392 / uint32(32);
const uint32 l_394 = l_390 + l_393;
const uint32 l_395 = l_392 % uint32(32);
const uint32 l_396 = l_391 + l_395;
const bool l_397 = l_394 < l_3;
const bool l_398 = l_396 < l_4;
const bool l_399 = l_397 && l_398;
if (l_399) {
const uint32 l_400 = l_394 * l_4;
const uint32 l_401 = l_400 + l_396;
const float l_402 = shared_memory_53[l_392];
buffer_2[l_401] = l_402;
}
const uint32 l_403 = threadIdxGlobal + uint32(128);
const uint32 l_404 = l_403 / uint32(32);
const uint32 l_405 = l_390 + l_404;
const uint32 l_406 = l_403 % uint32(32);
const uint32 l_407 = l_391 + l_406;
const bool l_408 = l_405 < l_3;
const bool l_409 = l_407 < l_4;
const bool l_410 = l_408 && l_409;
if (l_410) {
const uint32 l_411 = l_405 * l_4;
const uint32 l_412 = l_411 + l_407;
const float l_413 = shared_memory_53[l_403];
buffer_2[l_412] = l_413;
}
const uint32 l_414 = threadIdxGlobal + uint32(256);
const uint32 l_415 = l_414 / uint32(32);
const uint32 l_416 = l_390 + l_415;
const uint32 l_417 = l_414 % uint32(32);
const uint32 l_418 = l_391 + l_417;
const bool l_419 = l_416 < l_3;
const bool l_420 = l_418 < l_4;
const bool l_421 = l_419 && l_420;
if (l_421) {
const uint32 l_422 = l_416 * l_4;
const uint32 l_423 = l_422 + l_418;
const float l_424 = shared_memory_53[l_414];
buffer_2[l_423] = l_424;
}
const uint32 l_425 = threadIdxGlobal + uint32(384);
const uint32 l_426 = l_425 / uint32(32);
const uint32 l_427 = l_390 + l_426;
const uint32 l_428 = l_425 % uint32(32);
const uint32 l_429 = l_391 + l_428;
const bool l_430 = l_427 < l_3;
const bool l_431 = l_429 < l_4;
const bool l_432 = l_430 && l_431;
if (l_432) {
const uint32 l_433 = l_427 * l_4;
const uint32 l_434 = l_433 + l_429;
const float l_435 = shared_memory_53[l_425];
buffer_2[l_434] = l_435;
}
__syncthreads();

const bool l_436 = l_0 == uint32(1);
if (l_436) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_437 = l_mut_7 + uint32(0);
const uint32 l_438 = l_437 + uint32(0);
const uint32 l_439 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_440 = threadIdxGlobal + uint32(0);
const uint32 l_441 = l_440 / uint32(32);
const uint32 l_442 = l_438 + l_441;
const uint32 l_443 = l_440 % uint32(32);
const uint32 l_444 = l_439 + l_443;
const bool l_445 = l_442 < l_3;
const bool l_446 = l_444 < l_4;
const bool l_447 = l_445 && l_446;
if (l_447) {
const uint32 l_448 = l_442 * l_4;
const uint32 l_449 = l_448 + l_444;
const float l_450 = shared_memory_53[l_440];
buffer_2[l_449] = l_450;
}
const uint32 l_451 = threadIdxGlobal + uint32(128);
const uint32 l_452 = l_451 / uint32(32);
const uint32 l_453 = l_438 + l_452;
const uint32 l_454 = l_451 % uint32(32);
const uint32 l_455 = l_439 + l_454;
const bool l_456 = l_453 < l_3;
const bool l_457 = l_455 < l_4;
const bool l_458 = l_456 && l_457;
if (l_458) {
const uint32 l_459 = l_453 * l_4;
const uint32 l_460 = l_459 + l_455;
const float l_461 = shared_memory_53[l_451];
buffer_2[l_460] = l_461;
}
const uint32 l_462 = threadIdxGlobal + uint32(256);
const uint32 l_463 = l_462 / uint32(32);
const uint32 l_464 = l_438 + l_463;
const uint32 l_465 = l_462 % uint32(32);
const uint32 l_466 = l_439 + l_465;
const bool l_467 = l_464 < l_3;
const bool l_468 = l_466 < l_4;
const bool l_469 = l_467 && l_468;
if (l_469) {
const uint32 l_470 = l_464 * l_4;
const uint32 l_471 = l_470 + l_466;
const float l_472 = shared_memory_53[l_462];
buffer_2[l_471] = l_472;
}
const uint32 l_473 = threadIdxGlobal + uint32(384);
const uint32 l_474 = l_473 / uint32(32);
const uint32 l_475 = l_438 + l_474;
const uint32 l_476 = l_473 % uint32(32);
const uint32 l_477 = l_439 + l_476;
const bool l_478 = l_475 < l_3;
const bool l_479 = l_477 < l_4;
const bool l_480 = l_478 && l_479;
if (l_480) {
const uint32 l_481 = l_475 * l_4;
const uint32 l_482 = l_481 + l_477;
const float l_483 = shared_memory_53[l_473];
buffer_2[l_482] = l_483;
}
__syncthreads();

const bool l_484 = l_0 == uint32(1);
if (l_484) {
float *_tmp_14 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_14, uint32(32));
float *_tmp_15 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_15, uint32(32));
}
const uint32 l_485 = l_mut_7 + uint32(0);
const uint32 l_486 = l_485 + uint32(16);
const uint32 l_487 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_488 = threadIdxGlobal + uint32(0);
const uint32 l_489 = l_488 / uint32(32);
const uint32 l_490 = l_486 + l_489;
const uint32 l_491 = l_488 % uint32(32);
const uint32 l_492 = l_487 + l_491;
const bool l_493 = l_490 < l_3;
const bool l_494 = l_492 < l_4;
const bool l_495 = l_493 && l_494;
if (l_495) {
const uint32 l_496 = l_490 * l_4;
const uint32 l_497 = l_496 + l_492;
const float l_498 = shared_memory_53[l_488];
buffer_2[l_497] = l_498;
}
const uint32 l_499 = threadIdxGlobal + uint32(128);
const uint32 l_500 = l_499 / uint32(32);
const uint32 l_501 = l_486 + l_500;
const uint32 l_502 = l_499 % uint32(32);
const uint32 l_503 = l_487 + l_502;
const bool l_504 = l_501 < l_3;
const bool l_505 = l_503 < l_4;
const bool l_506 = l_504 && l_505;
if (l_506) {
const uint32 l_507 = l_501 * l_4;
const uint32 l_508 = l_507 + l_503;
const float l_509 = shared_memory_53[l_499];
buffer_2[l_508] = l_509;
}
const uint32 l_510 = threadIdxGlobal + uint32(256);
const uint32 l_511 = l_510 / uint32(32);
const uint32 l_512 = l_486 + l_511;
const uint32 l_513 = l_510 % uint32(32);
const uint32 l_514 = l_487 + l_513;
const bool l_515 = l_512 < l_3;
const bool l_516 = l_514 < l_4;
const bool l_517 = l_515 && l_516;
if (l_517) {
const uint32 l_518 = l_512 * l_4;
const uint32 l_519 = l_518 + l_514;
const float l_520 = shared_memory_53[l_510];
buffer_2[l_519] = l_520;
}
const uint32 l_521 = threadIdxGlobal + uint32(384);
const uint32 l_522 = l_521 / uint32(32);
const uint32 l_523 = l_486 + l_522;
const uint32 l_524 = l_521 % uint32(32);
const uint32 l_525 = l_487 + l_524;
const bool l_526 = l_523 < l_3;
const bool l_527 = l_525 < l_4;
const bool l_528 = l_526 && l_527;
if (l_528) {
const uint32 l_529 = l_523 * l_4;
const uint32 l_530 = l_529 + l_525;
const float l_531 = shared_memory_53[l_521];
buffer_2[l_530] = l_531;
}
__syncthreads();

const bool l_532 = l_0 == uint32(2);
if (l_532) {
float *_tmp_16 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_16, uint32(32));
float *_tmp_17 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_17, uint32(32));
}
const uint32 l_533 = l_mut_7 + uint32(32);
const uint32 l_534 = l_533 + uint32(0);
const uint32 l_535 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_536 = threadIdxGlobal + uint32(0);
const uint32 l_537 = l_536 / uint32(32);
const uint32 l_538 = l_534 + l_537;
const uint32 l_539 = l_536 % uint32(32);
const uint32 l_540 = l_535 + l_539;
const bool l_541 = l_538 < l_3;
const bool l_542 = l_540 < l_4;
const bool l_543 = l_541 && l_542;
if (l_543) {
const uint32 l_544 = l_538 * l_4;
const uint32 l_545 = l_544 + l_540;
const float l_546 = shared_memory_53[l_536];
buffer_2[l_545] = l_546;
}
const uint32 l_547 = threadIdxGlobal + uint32(128);
const uint32 l_548 = l_547 / uint32(32);
const uint32 l_549 = l_534 + l_548;
const uint32 l_550 = l_547 % uint32(32);
const uint32 l_551 = l_535 + l_550;
const bool l_552 = l_549 < l_3;
const bool l_553 = l_551 < l_4;
const bool l_554 = l_552 && l_553;
if (l_554) {
const uint32 l_555 = l_549 * l_4;
const uint32 l_556 = l_555 + l_551;
const float l_557 = shared_memory_53[l_547];
buffer_2[l_556] = l_557;
}
const uint32 l_558 = threadIdxGlobal + uint32(256);
const uint32 l_559 = l_558 / uint32(32);
const uint32 l_560 = l_534 + l_559;
const uint32 l_561 = l_558 % uint32(32);
const uint32 l_562 = l_535 + l_561;
const bool l_563 = l_560 < l_3;
const bool l_564 = l_562 < l_4;
const bool l_565 = l_563 && l_564;
if (l_565) {
const uint32 l_566 = l_560 * l_4;
const uint32 l_567 = l_566 + l_562;
const float l_568 = shared_memory_53[l_558];
buffer_2[l_567] = l_568;
}
const uint32 l_569 = threadIdxGlobal + uint32(384);
const uint32 l_570 = l_569 / uint32(32);
const uint32 l_571 = l_534 + l_570;
const uint32 l_572 = l_569 % uint32(32);
const uint32 l_573 = l_535 + l_572;
const bool l_574 = l_571 < l_3;
const bool l_575 = l_573 < l_4;
const bool l_576 = l_574 && l_575;
if (l_576) {
const uint32 l_577 = l_571 * l_4;
const uint32 l_578 = l_577 + l_573;
const float l_579 = shared_memory_53[l_569];
buffer_2[l_578] = l_579;
}
__syncthreads();

const bool l_580 = l_0 == uint32(2);
if (l_580) {
float *_tmp_18 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_18, uint32(32));
float *_tmp_19 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_19, uint32(32));
}
const uint32 l_581 = l_mut_7 + uint32(32);
const uint32 l_582 = l_581 + uint32(16);
const uint32 l_583 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_584 = threadIdxGlobal + uint32(0);
const uint32 l_585 = l_584 / uint32(32);
const uint32 l_586 = l_582 + l_585;
const uint32 l_587 = l_584 % uint32(32);
const uint32 l_588 = l_583 + l_587;
const bool l_589 = l_586 < l_3;
const bool l_590 = l_588 < l_4;
const bool l_591 = l_589 && l_590;
if (l_591) {
const uint32 l_592 = l_586 * l_4;
const uint32 l_593 = l_592 + l_588;
const float l_594 = shared_memory_53[l_584];
buffer_2[l_593] = l_594;
}
const uint32 l_595 = threadIdxGlobal + uint32(128);
const uint32 l_596 = l_595 / uint32(32);
const uint32 l_597 = l_582 + l_596;
const uint32 l_598 = l_595 % uint32(32);
const uint32 l_599 = l_583 + l_598;
const bool l_600 = l_597 < l_3;
const bool l_601 = l_599 < l_4;
const bool l_602 = l_600 && l_601;
if (l_602) {
const uint32 l_603 = l_597 * l_4;
const uint32 l_604 = l_603 + l_599;
const float l_605 = shared_memory_53[l_595];
buffer_2[l_604] = l_605;
}
const uint32 l_606 = threadIdxGlobal + uint32(256);
const uint32 l_607 = l_606 / uint32(32);
const uint32 l_608 = l_582 + l_607;
const uint32 l_609 = l_606 % uint32(32);
const uint32 l_610 = l_583 + l_609;
const bool l_611 = l_608 < l_3;
const bool l_612 = l_610 < l_4;
const bool l_613 = l_611 && l_612;
if (l_613) {
const uint32 l_614 = l_608 * l_4;
const uint32 l_615 = l_614 + l_610;
const float l_616 = shared_memory_53[l_606];
buffer_2[l_615] = l_616;
}
const uint32 l_617 = threadIdxGlobal + uint32(384);
const uint32 l_618 = l_617 / uint32(32);
const uint32 l_619 = l_582 + l_618;
const uint32 l_620 = l_617 % uint32(32);
const uint32 l_621 = l_583 + l_620;
const bool l_622 = l_619 < l_3;
const bool l_623 = l_621 < l_4;
const bool l_624 = l_622 && l_623;
if (l_624) {
const uint32 l_625 = l_619 * l_4;
const uint32 l_626 = l_625 + l_621;
const float l_627 = shared_memory_53[l_617];
buffer_2[l_626] = l_627;
}
__syncthreads();

const bool l_628 = l_0 == uint32(3);
if (l_628) {
float *_tmp_20 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_20, uint32(32));
float *_tmp_21 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_21, uint32(32));
}
const uint32 l_629 = l_mut_7 + uint32(32);
const uint32 l_630 = l_629 + uint32(0);
const uint32 l_631 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_632 = threadIdxGlobal + uint32(0);
const uint32 l_633 = l_632 / uint32(32);
const uint32 l_634 = l_630 + l_633;
const uint32 l_635 = l_632 % uint32(32);
const uint32 l_636 = l_631 + l_635;
const bool l_637 = l_634 < l_3;
const bool l_638 = l_636 < l_4;
const bool l_639 = l_637 && l_638;
if (l_639) {
const uint32 l_640 = l_634 * l_4;
const uint32 l_641 = l_640 + l_636;
const float l_642 = shared_memory_53[l_632];
buffer_2[l_641] = l_642;
}
const uint32 l_643 = threadIdxGlobal + uint32(128);
const uint32 l_644 = l_643 / uint32(32);
const uint32 l_645 = l_630 + l_644;
const uint32 l_646 = l_643 % uint32(32);
const uint32 l_647 = l_631 + l_646;
const bool l_648 = l_645 < l_3;
const bool l_649 = l_647 < l_4;
const bool l_650 = l_648 && l_649;
if (l_650) {
const uint32 l_651 = l_645 * l_4;
const uint32 l_652 = l_651 + l_647;
const float l_653 = shared_memory_53[l_643];
buffer_2[l_652] = l_653;
}
const uint32 l_654 = threadIdxGlobal + uint32(256);
const uint32 l_655 = l_654 / uint32(32);
const uint32 l_656 = l_630 + l_655;
const uint32 l_657 = l_654 % uint32(32);
const uint32 l_658 = l_631 + l_657;
const bool l_659 = l_656 < l_3;
const bool l_660 = l_658 < l_4;
const bool l_661 = l_659 && l_660;
if (l_661) {
const uint32 l_662 = l_656 * l_4;
const uint32 l_663 = l_662 + l_658;
const float l_664 = shared_memory_53[l_654];
buffer_2[l_663] = l_664;
}
const uint32 l_665 = threadIdxGlobal + uint32(384);
const uint32 l_666 = l_665 / uint32(32);
const uint32 l_667 = l_630 + l_666;
const uint32 l_668 = l_665 % uint32(32);
const uint32 l_669 = l_631 + l_668;
const bool l_670 = l_667 < l_3;
const bool l_671 = l_669 < l_4;
const bool l_672 = l_670 && l_671;
if (l_672) {
const uint32 l_673 = l_667 * l_4;
const uint32 l_674 = l_673 + l_669;
const float l_675 = shared_memory_53[l_665];
buffer_2[l_674] = l_675;
}
__syncthreads();

const bool l_676 = l_0 == uint32(3);
if (l_676) {
float *_tmp_22 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_22, uint32(32));
float *_tmp_23 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_23, uint32(32));
}
const uint32 l_677 = l_mut_7 + uint32(32);
const uint32 l_678 = l_677 + uint32(16);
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
buffer_2[l_689] = l_690;
}
const uint32 l_691 = threadIdxGlobal + uint32(128);
const uint32 l_692 = l_691 / uint32(32);
const uint32 l_693 = l_678 + l_692;
const uint32 l_694 = l_691 % uint32(32);
const uint32 l_695 = l_679 + l_694;
const bool l_696 = l_693 < l_3;
const bool l_697 = l_695 < l_4;
const bool l_698 = l_696 && l_697;
if (l_698) {
const uint32 l_699 = l_693 * l_4;
const uint32 l_700 = l_699 + l_695;
const float l_701 = shared_memory_53[l_691];
buffer_2[l_700] = l_701;
}
const uint32 l_702 = threadIdxGlobal + uint32(256);
const uint32 l_703 = l_702 / uint32(32);
const uint32 l_704 = l_678 + l_703;
const uint32 l_705 = l_702 % uint32(32);
const uint32 l_706 = l_679 + l_705;
const bool l_707 = l_704 < l_3;
const bool l_708 = l_706 < l_4;
const bool l_709 = l_707 && l_708;
if (l_709) {
const uint32 l_710 = l_704 * l_4;
const uint32 l_711 = l_710 + l_706;
const float l_712 = shared_memory_53[l_702];
buffer_2[l_711] = l_712;
}
const uint32 l_713 = threadIdxGlobal + uint32(384);
const uint32 l_714 = l_713 / uint32(32);
const uint32 l_715 = l_678 + l_714;
const uint32 l_716 = l_713 % uint32(32);
const uint32 l_717 = l_679 + l_716;
const bool l_718 = l_715 < l_3;
const bool l_719 = l_717 < l_4;
const bool l_720 = l_718 && l_719;
if (l_720) {
const uint32 l_721 = l_715 * l_4;
const uint32 l_722 = l_721 + l_717;
const float l_723 = shared_memory_53[l_713];
buffer_2[l_722] = l_723;
}
__syncthreads();


}
