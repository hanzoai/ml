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
half16_t frag_b_313;
half16_t frag_b_319;
half16_t frag_a_325;
half16_t frag_a_331;
half16_t frag_b_337;
half16_t frag_b_343;
half16_t frag_a_349;
half16_t frag_a_355;
const uint32 l_92 = l_mut_67 * uint32(4);
const uint32 l_93 = l_92 + l_mut_91;
const uint32 l_94 = l_93 * uint32(8);
const uint32 l_95 = uint32(2) * l_mut_91;
const uint32 l_96 = l_95 + l_47;
const uint32 l_97 = l_42 + l_94;
const __hip_bfloat16_4 l_98 = buffer_1[l_97];
const uint32 l_99 = l_97 + uint32(1);
const __hip_bfloat16_4 l_100 = buffer_1[l_99];
const __hip_bfloat16 l_101 = l_98.i_0;
const float l_102 = float(l_101);
const __half l_103 = __half(l_102);
l_arr_54[uint32(0)] = l_103;
const __hip_bfloat16 l_104 = l_100.i_0;
const float l_105 = float(l_104);
const __half l_106 = __half(l_105);
l_arr_54[uint32(4)] = l_106;
const __hip_bfloat16 l_107 = l_98.i_1;
const float l_108 = float(l_107);
const __half l_109 = __half(l_108);
l_arr_54[uint32(1)] = l_109;
const __hip_bfloat16 l_110 = l_100.i_1;
const float l_111 = float(l_110);
const __half l_112 = __half(l_111);
l_arr_54[uint32(5)] = l_112;
const __hip_bfloat16 l_113 = l_98.i_2;
const float l_114 = float(l_113);
const __half l_115 = __half(l_114);
l_arr_54[uint32(2)] = l_115;
const __hip_bfloat16 l_116 = l_100.i_2;
const float l_117 = float(l_116);
const __half l_118 = __half(l_117);
l_arr_54[uint32(6)] = l_118;
const __hip_bfloat16 l_119 = l_98.i_3;
const float l_120 = float(l_119);
const __half l_121 = __half(l_120);
l_arr_54[uint32(3)] = l_121;
const __hip_bfloat16 l_122 = l_100.i_3;
const float l_123 = float(l_122);
const __half l_124 = __half(l_123);
l_arr_54[uint32(7)] = l_124;
const uint32 l_125 = l_45 + l_94;
const __hip_bfloat16_4 l_126 = buffer_1[l_125];
const uint32 l_127 = l_125 + uint32(1);
const __hip_bfloat16_4 l_128 = buffer_1[l_127];
const __hip_bfloat16 l_129 = l_126.i_0;
const float l_130 = float(l_129);
const __half l_131 = __half(l_130);
l_arr_54[uint32(8)] = l_131;
const __hip_bfloat16 l_132 = l_128.i_0;
const float l_133 = float(l_132);
const __half l_134 = __half(l_133);
l_arr_54[uint32(12)] = l_134;
const __hip_bfloat16 l_135 = l_126.i_1;
const float l_136 = float(l_135);
const __half l_137 = __half(l_136);
l_arr_54[uint32(9)] = l_137;
const __hip_bfloat16 l_138 = l_128.i_1;
const float l_139 = float(l_138);
const __half l_140 = __half(l_139);
l_arr_54[uint32(13)] = l_140;
const __hip_bfloat16 l_141 = l_126.i_2;
const float l_142 = float(l_141);
const __half l_143 = __half(l_142);
l_arr_54[uint32(10)] = l_143;
const __hip_bfloat16 l_144 = l_128.i_2;
const float l_145 = float(l_144);
const __half l_146 = __half(l_145);
l_arr_54[uint32(14)] = l_146;
const __hip_bfloat16 l_147 = l_126.i_3;
const float l_148 = float(l_147);
const __half l_149 = __half(l_148);
l_arr_54[uint32(11)] = l_149;
const __hip_bfloat16 l_150 = l_128.i_3;
const float l_151 = float(l_150);
const __half l_152 = __half(l_151);
l_arr_54[uint32(15)] = l_152;
const uint32 l_153 = l_mut_38 + l_96;
const uint32 l_154 = buffer_0[l_153];
const uint32 l_155 = l_mut_38 + l_96;
const uint32 l_156 = l_155 + l_mut_70;
const uint32 l_157 = buffer_0[l_156];
const uint32 l_158 = l_154 >> l_mut_16;
const uint32 l_159 = l_157 << uint32(15);
const uint32 l_160 = uint32(17) - l_mut_16;
const uint32 l_161 = l_159 << l_160;
const uint32 l_162 = l_158 | l_161;
const uint32 l_163 = l_162 >> uint32(0);
const uint32 l_164 = l_163 & uint32(3);
const __half l_165 = __half(l_164);
const __half l_166 = l_165 * l_mut_69;
const __half l_167 = l_166 - l_mut_69;
l_arr_55[uint32(0)] = l_167;
const uint32 l_168 = l_162 >> uint32(2);
const uint32 l_169 = l_168 & uint32(3);
const __half l_170 = __half(l_169);
const __half l_171 = l_170 * l_mut_69;
const __half l_172 = l_171 - l_mut_69;
l_arr_55[uint32(1)] = l_172;
const uint32 l_173 = l_162 >> uint32(4);
const uint32 l_174 = l_173 & uint32(3);
const __half l_175 = __half(l_174);
const __half l_176 = l_175 * l_mut_69;
const __half l_177 = l_176 - l_mut_69;
l_arr_55[uint32(2)] = l_177;
const uint32 l_178 = l_162 >> uint32(6);
const uint32 l_179 = l_178 & uint32(3);
const __half l_180 = __half(l_179);
const __half l_181 = l_180 * l_mut_69;
const __half l_182 = l_181 - l_mut_69;
l_arr_55[uint32(3)] = l_182;
const uint32 l_183 = l_162 >> uint32(8);
const uint32 l_184 = l_183 & uint32(3);
const __half l_185 = __half(l_184);
const __half l_186 = l_185 * l_mut_69;
const __half l_187 = l_186 - l_mut_69;
l_arr_55[uint32(4)] = l_187;
const uint32 l_188 = l_162 >> uint32(10);
const uint32 l_189 = l_188 & uint32(3);
const __half l_190 = __half(l_189);
const __half l_191 = l_190 * l_mut_69;
const __half l_192 = l_191 - l_mut_69;
l_arr_55[uint32(5)] = l_192;
const uint32 l_193 = l_162 >> uint32(12);
const uint32 l_194 = l_193 & uint32(3);
const __half l_195 = __half(l_194);
const __half l_196 = l_195 * l_mut_69;
const __half l_197 = l_196 - l_mut_69;
l_arr_55[uint32(6)] = l_197;
const uint32 l_198 = l_162 >> uint32(14);
const uint32 l_199 = l_198 & uint32(3);
const __half l_200 = __half(l_199);
const __half l_201 = l_200 * l_mut_69;
const __half l_202 = l_201 - l_mut_69;
l_arr_55[uint32(7)] = l_202;
const uint32 l_203 = l_162 >> uint32(16);
const uint32 l_204 = l_203 & uint32(3);
const __half l_205 = __half(l_204);
const __half l_206 = l_205 * l_mut_69;
const __half l_207 = l_206 - l_mut_69;
l_arr_55[uint32(8)] = l_207;
const uint32 l_208 = l_162 >> uint32(18);
const uint32 l_209 = l_208 & uint32(3);
const __half l_210 = __half(l_209);
const __half l_211 = l_210 * l_mut_69;
const __half l_212 = l_211 - l_mut_69;
l_arr_55[uint32(9)] = l_212;
const uint32 l_213 = l_162 >> uint32(20);
const uint32 l_214 = l_213 & uint32(3);
const __half l_215 = __half(l_214);
const __half l_216 = l_215 * l_mut_69;
const __half l_217 = l_216 - l_mut_69;
l_arr_55[uint32(10)] = l_217;
const uint32 l_218 = l_162 >> uint32(22);
const uint32 l_219 = l_218 & uint32(3);
const __half l_220 = __half(l_219);
const __half l_221 = l_220 * l_mut_69;
const __half l_222 = l_221 - l_mut_69;
l_arr_55[uint32(11)] = l_222;
const uint32 l_223 = l_162 >> uint32(24);
const uint32 l_224 = l_223 & uint32(3);
const __half l_225 = __half(l_224);
const __half l_226 = l_225 * l_mut_69;
const __half l_227 = l_226 - l_mut_69;
l_arr_55[uint32(12)] = l_227;
const uint32 l_228 = l_162 >> uint32(26);
const uint32 l_229 = l_228 & uint32(3);
const __half l_230 = __half(l_229);
const __half l_231 = l_230 * l_mut_69;
const __half l_232 = l_231 - l_mut_69;
l_arr_55[uint32(13)] = l_232;
const uint32 l_233 = l_162 >> uint32(28);
const uint32 l_234 = l_233 & uint32(3);
const __half l_235 = __half(l_234);
const __half l_236 = l_235 * l_mut_69;
const __half l_237 = l_236 - l_mut_69;
l_arr_55[uint32(14)] = l_237;
const uint32 l_238 = l_162 >> uint32(30);
const uint32 l_239 = l_238 & uint32(3);
const __half l_240 = __half(l_239);
const __half l_241 = l_240 * l_mut_69;
const __half l_242 = l_241 - l_mut_69;
l_arr_55[uint32(15)] = l_242;
__syncthreads();

const uint32 l_243 = l_59 + uint32(0);
const __half l_244 = l_arr_54[uint32(0)];
shared_memory_56[l_243] = l_244;
const uint32 l_245 = l_59 + uint32(1);
const __half l_246 = l_arr_54[uint32(1)];
shared_memory_56[l_245] = l_246;
const uint32 l_247 = l_59 + uint32(2);
const __half l_248 = l_arr_54[uint32(2)];
shared_memory_56[l_247] = l_248;
const uint32 l_249 = l_59 + uint32(3);
const __half l_250 = l_arr_54[uint32(3)];
shared_memory_56[l_249] = l_250;
const uint32 l_251 = l_59 + uint32(4);
const __half l_252 = l_arr_54[uint32(4)];
shared_memory_56[l_251] = l_252;
const uint32 l_253 = l_59 + uint32(5);
const __half l_254 = l_arr_54[uint32(5)];
shared_memory_56[l_253] = l_254;
const uint32 l_255 = l_59 + uint32(6);
const __half l_256 = l_arr_54[uint32(6)];
shared_memory_56[l_255] = l_256;
const uint32 l_257 = l_59 + uint32(7);
const __half l_258 = l_arr_54[uint32(7)];
shared_memory_56[l_257] = l_258;
const uint32 l_259 = l_59 + uint32(1280);
const uint32 l_260 = l_259 + uint32(0);
const __half l_261 = l_arr_54[uint32(8)];
shared_memory_56[l_260] = l_261;
const uint32 l_262 = l_259 + uint32(1);
const __half l_263 = l_arr_54[uint32(9)];
shared_memory_56[l_262] = l_263;
const uint32 l_264 = l_259 + uint32(2);
const __half l_265 = l_arr_54[uint32(10)];
shared_memory_56[l_264] = l_265;
const uint32 l_266 = l_259 + uint32(3);
const __half l_267 = l_arr_54[uint32(11)];
shared_memory_56[l_266] = l_267;
const uint32 l_268 = l_259 + uint32(4);
const __half l_269 = l_arr_54[uint32(12)];
shared_memory_56[l_268] = l_269;
const uint32 l_270 = l_259 + uint32(5);
const __half l_271 = l_arr_54[uint32(13)];
shared_memory_56[l_270] = l_271;
const uint32 l_272 = l_259 + uint32(6);
const __half l_273 = l_arr_54[uint32(14)];
shared_memory_56[l_272] = l_273;
const uint32 l_274 = l_259 + uint32(7);
const __half l_275 = l_arr_54[uint32(15)];
shared_memory_56[l_274] = l_275;
const uint32 l_276 = l_62 + uint32(0);
const __half l_277 = l_arr_55[uint32(0)];
shared_memory_57[l_276] = l_277;
const uint32 l_278 = l_62 + uint32(1);
const __half l_279 = l_arr_55[uint32(1)];
shared_memory_57[l_278] = l_279;
const uint32 l_280 = l_62 + uint32(2);
const __half l_281 = l_arr_55[uint32(2)];
shared_memory_57[l_280] = l_281;
const uint32 l_282 = l_62 + uint32(3);
const __half l_283 = l_arr_55[uint32(3)];
shared_memory_57[l_282] = l_283;
const uint32 l_284 = l_62 + uint32(4);
const __half l_285 = l_arr_55[uint32(4)];
shared_memory_57[l_284] = l_285;
const uint32 l_286 = l_62 + uint32(5);
const __half l_287 = l_arr_55[uint32(5)];
shared_memory_57[l_286] = l_287;
const uint32 l_288 = l_62 + uint32(6);
const __half l_289 = l_arr_55[uint32(6)];
shared_memory_57[l_288] = l_289;
const uint32 l_290 = l_62 + uint32(7);
const __half l_291 = l_arr_55[uint32(7)];
shared_memory_57[l_290] = l_291;
const uint32 l_292 = l_62 + uint32(8);
const __half l_293 = l_arr_55[uint32(8)];
shared_memory_57[l_292] = l_293;
const uint32 l_294 = l_62 + uint32(9);
const __half l_295 = l_arr_55[uint32(9)];
shared_memory_57[l_294] = l_295;
const uint32 l_296 = l_62 + uint32(10);
const __half l_297 = l_arr_55[uint32(10)];
shared_memory_57[l_296] = l_297;
const uint32 l_298 = l_62 + uint32(11);
const __half l_299 = l_arr_55[uint32(11)];
shared_memory_57[l_298] = l_299;
const uint32 l_300 = l_62 + uint32(12);
const __half l_301 = l_arr_55[uint32(12)];
shared_memory_57[l_300] = l_301;
const uint32 l_302 = l_62 + uint32(13);
const __half l_303 = l_arr_55[uint32(13)];
shared_memory_57[l_302] = l_303;
const uint32 l_304 = l_62 + uint32(14);
const __half l_305 = l_arr_55[uint32(14)];
shared_memory_57[l_304] = l_305;
const uint32 l_306 = l_62 + uint32(15);
const __half l_307 = l_arr_55[uint32(15)];
shared_memory_57[l_306] = l_307;
__syncthreads();

const uint32 l_308 = l_2 * uint32(32);
const uint32 l_309 = l_308 + uint32(0);
const uint32 l_310 = l_309 * uint32(40);
const uint32 l_311 = l_310 + uint32(0);
const uint32 l_312 = uint32(2560) - l_311;
__half *_tmp_0 = shared_memory_57 + l_311;
wmma_load___half_b_16x16x16_col_(frag_b_313, _tmp_0, uint32(40));
const uint32 l_314 = l_2 * uint32(32);
const uint32 l_315 = l_314 + uint32(16);
const uint32 l_316 = l_315 * uint32(40);
const uint32 l_317 = l_316 + uint32(0);
const uint32 l_318 = uint32(2560) - l_317;
__half *_tmp_1 = shared_memory_57 + l_317;
wmma_load___half_b_16x16x16_col_(frag_b_319, _tmp_1, uint32(40));
const uint32 l_320 = l_1 * uint32(32);
const uint32 l_321 = l_320 + uint32(0);
const uint32 l_322 = l_321 * uint32(40);
const uint32 l_323 = l_322 + uint32(0);
const uint32 l_324 = uint32(2560) - l_323;
__half *_tmp_2 = shared_memory_56 + l_323;
wmma_load___half_a_16x16x16_row_(frag_a_325, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_325, frag_b_313, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_325, frag_b_319, frag_acc_64, frag_acc_64);
const uint32 l_326 = l_1 * uint32(32);
const uint32 l_327 = l_326 + uint32(16);
const uint32 l_328 = l_327 * uint32(40);
const uint32 l_329 = l_328 + uint32(0);
const uint32 l_330 = uint32(2560) - l_329;
__half *_tmp_3 = shared_memory_56 + l_329;
wmma_load___half_a_16x16x16_row_(frag_a_331, _tmp_3, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_331, frag_b_313, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_331, frag_b_319, frag_acc_66, frag_acc_66);
const uint32 l_332 = l_2 * uint32(32);
const uint32 l_333 = l_332 + uint32(0);
const uint32 l_334 = l_333 * uint32(40);
const uint32 l_335 = l_334 + uint32(16);
const uint32 l_336 = uint32(2560) - l_335;
__half *_tmp_4 = shared_memory_57 + l_335;
wmma_load___half_b_16x16x16_col_(frag_b_337, _tmp_4, uint32(40));
const uint32 l_338 = l_2 * uint32(32);
const uint32 l_339 = l_338 + uint32(16);
const uint32 l_340 = l_339 * uint32(40);
const uint32 l_341 = l_340 + uint32(16);
const uint32 l_342 = uint32(2560) - l_341;
__half *_tmp_5 = shared_memory_57 + l_341;
wmma_load___half_b_16x16x16_col_(frag_b_343, _tmp_5, uint32(40));
const uint32 l_344 = l_1 * uint32(32);
const uint32 l_345 = l_344 + uint32(0);
const uint32 l_346 = l_345 * uint32(40);
const uint32 l_347 = l_346 + uint32(16);
const uint32 l_348 = uint32(2560) - l_347;
__half *_tmp_6 = shared_memory_56 + l_347;
wmma_load___half_a_16x16x16_row_(frag_a_349, _tmp_6, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_349, frag_b_337, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_349, frag_b_343, frag_acc_64, frag_acc_64);
const uint32 l_350 = l_1 * uint32(32);
const uint32 l_351 = l_350 + uint32(16);
const uint32 l_352 = l_351 * uint32(40);
const uint32 l_353 = l_352 + uint32(16);
const uint32 l_354 = uint32(2560) - l_353;
__half *_tmp_7 = shared_memory_56 + l_353;
wmma_load___half_a_16x16x16_row_(frag_a_355, _tmp_7, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_355, frag_b_337, frag_acc_65, frag_acc_65);
wmma_execute_16x16x16___half_float(frag_a_355, frag_b_343, frag_acc_66, frag_acc_66);
}
}
const bool l_356 = l_0 == uint32(0);
if (l_356) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_357 = l_mut_7 + uint32(0);
const uint32 l_358 = l_357 + uint32(0);
const uint32 l_359 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_360 = threadIdxGlobal + uint32(0);
const uint32 l_361 = l_360 / uint32(32);
const uint32 l_362 = l_358 + l_361;
const uint32 l_363 = l_360 % uint32(32);
const uint32 l_364 = l_359 + l_363;
const bool l_365 = l_362 < l_3;
const bool l_366 = l_364 < l_4;
const bool l_367 = l_365 && l_366;
if (l_367) {
const uint32 l_368 = l_362 * l_4;
const uint32 l_369 = l_368 + l_364;
const float l_370 = shared_memory_53[l_360];
const __hip_bfloat16 l_371 = __hip_bfloat16(l_370);
buffer_2[l_369] = l_371;
}
const uint32 l_372 = threadIdxGlobal + uint32(128);
const uint32 l_373 = l_372 / uint32(32);
const uint32 l_374 = l_358 + l_373;
const uint32 l_375 = l_372 % uint32(32);
const uint32 l_376 = l_359 + l_375;
const bool l_377 = l_374 < l_3;
const bool l_378 = l_376 < l_4;
const bool l_379 = l_377 && l_378;
if (l_379) {
const uint32 l_380 = l_374 * l_4;
const uint32 l_381 = l_380 + l_376;
const float l_382 = shared_memory_53[l_372];
const __hip_bfloat16 l_383 = __hip_bfloat16(l_382);
buffer_2[l_381] = l_383;
}
const uint32 l_384 = threadIdxGlobal + uint32(256);
const uint32 l_385 = l_384 / uint32(32);
const uint32 l_386 = l_358 + l_385;
const uint32 l_387 = l_384 % uint32(32);
const uint32 l_388 = l_359 + l_387;
const bool l_389 = l_386 < l_3;
const bool l_390 = l_388 < l_4;
const bool l_391 = l_389 && l_390;
if (l_391) {
const uint32 l_392 = l_386 * l_4;
const uint32 l_393 = l_392 + l_388;
const float l_394 = shared_memory_53[l_384];
const __hip_bfloat16 l_395 = __hip_bfloat16(l_394);
buffer_2[l_393] = l_395;
}
const uint32 l_396 = threadIdxGlobal + uint32(384);
const uint32 l_397 = l_396 / uint32(32);
const uint32 l_398 = l_358 + l_397;
const uint32 l_399 = l_396 % uint32(32);
const uint32 l_400 = l_359 + l_399;
const bool l_401 = l_398 < l_3;
const bool l_402 = l_400 < l_4;
const bool l_403 = l_401 && l_402;
if (l_403) {
const uint32 l_404 = l_398 * l_4;
const uint32 l_405 = l_404 + l_400;
const float l_406 = shared_memory_53[l_396];
const __hip_bfloat16 l_407 = __hip_bfloat16(l_406);
buffer_2[l_405] = l_407;
}
__syncthreads();

const bool l_408 = l_0 == uint32(0);
if (l_408) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_11, uint32(32));
}
const uint32 l_409 = l_mut_7 + uint32(0);
const uint32 l_410 = l_409 + uint32(16);
const uint32 l_411 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_412 = threadIdxGlobal + uint32(0);
const uint32 l_413 = l_412 / uint32(32);
const uint32 l_414 = l_410 + l_413;
const uint32 l_415 = l_412 % uint32(32);
const uint32 l_416 = l_411 + l_415;
const bool l_417 = l_414 < l_3;
const bool l_418 = l_416 < l_4;
const bool l_419 = l_417 && l_418;
if (l_419) {
const uint32 l_420 = l_414 * l_4;
const uint32 l_421 = l_420 + l_416;
const float l_422 = shared_memory_53[l_412];
const __hip_bfloat16 l_423 = __hip_bfloat16(l_422);
buffer_2[l_421] = l_423;
}
const uint32 l_424 = threadIdxGlobal + uint32(128);
const uint32 l_425 = l_424 / uint32(32);
const uint32 l_426 = l_410 + l_425;
const uint32 l_427 = l_424 % uint32(32);
const uint32 l_428 = l_411 + l_427;
const bool l_429 = l_426 < l_3;
const bool l_430 = l_428 < l_4;
const bool l_431 = l_429 && l_430;
if (l_431) {
const uint32 l_432 = l_426 * l_4;
const uint32 l_433 = l_432 + l_428;
const float l_434 = shared_memory_53[l_424];
const __hip_bfloat16 l_435 = __hip_bfloat16(l_434);
buffer_2[l_433] = l_435;
}
const uint32 l_436 = threadIdxGlobal + uint32(256);
const uint32 l_437 = l_436 / uint32(32);
const uint32 l_438 = l_410 + l_437;
const uint32 l_439 = l_436 % uint32(32);
const uint32 l_440 = l_411 + l_439;
const bool l_441 = l_438 < l_3;
const bool l_442 = l_440 < l_4;
const bool l_443 = l_441 && l_442;
if (l_443) {
const uint32 l_444 = l_438 * l_4;
const uint32 l_445 = l_444 + l_440;
const float l_446 = shared_memory_53[l_436];
const __hip_bfloat16 l_447 = __hip_bfloat16(l_446);
buffer_2[l_445] = l_447;
}
const uint32 l_448 = threadIdxGlobal + uint32(384);
const uint32 l_449 = l_448 / uint32(32);
const uint32 l_450 = l_410 + l_449;
const uint32 l_451 = l_448 % uint32(32);
const uint32 l_452 = l_411 + l_451;
const bool l_453 = l_450 < l_3;
const bool l_454 = l_452 < l_4;
const bool l_455 = l_453 && l_454;
if (l_455) {
const uint32 l_456 = l_450 * l_4;
const uint32 l_457 = l_456 + l_452;
const float l_458 = shared_memory_53[l_448];
const __hip_bfloat16 l_459 = __hip_bfloat16(l_458);
buffer_2[l_457] = l_459;
}
__syncthreads();

const bool l_460 = l_0 == uint32(1);
if (l_460) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_461 = l_mut_7 + uint32(0);
const uint32 l_462 = l_461 + uint32(0);
const uint32 l_463 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_464 = threadIdxGlobal + uint32(0);
const uint32 l_465 = l_464 / uint32(32);
const uint32 l_466 = l_462 + l_465;
const uint32 l_467 = l_464 % uint32(32);
const uint32 l_468 = l_463 + l_467;
const bool l_469 = l_466 < l_3;
const bool l_470 = l_468 < l_4;
const bool l_471 = l_469 && l_470;
if (l_471) {
const uint32 l_472 = l_466 * l_4;
const uint32 l_473 = l_472 + l_468;
const float l_474 = shared_memory_53[l_464];
const __hip_bfloat16 l_475 = __hip_bfloat16(l_474);
buffer_2[l_473] = l_475;
}
const uint32 l_476 = threadIdxGlobal + uint32(128);
const uint32 l_477 = l_476 / uint32(32);
const uint32 l_478 = l_462 + l_477;
const uint32 l_479 = l_476 % uint32(32);
const uint32 l_480 = l_463 + l_479;
const bool l_481 = l_478 < l_3;
const bool l_482 = l_480 < l_4;
const bool l_483 = l_481 && l_482;
if (l_483) {
const uint32 l_484 = l_478 * l_4;
const uint32 l_485 = l_484 + l_480;
const float l_486 = shared_memory_53[l_476];
const __hip_bfloat16 l_487 = __hip_bfloat16(l_486);
buffer_2[l_485] = l_487;
}
const uint32 l_488 = threadIdxGlobal + uint32(256);
const uint32 l_489 = l_488 / uint32(32);
const uint32 l_490 = l_462 + l_489;
const uint32 l_491 = l_488 % uint32(32);
const uint32 l_492 = l_463 + l_491;
const bool l_493 = l_490 < l_3;
const bool l_494 = l_492 < l_4;
const bool l_495 = l_493 && l_494;
if (l_495) {
const uint32 l_496 = l_490 * l_4;
const uint32 l_497 = l_496 + l_492;
const float l_498 = shared_memory_53[l_488];
const __hip_bfloat16 l_499 = __hip_bfloat16(l_498);
buffer_2[l_497] = l_499;
}
const uint32 l_500 = threadIdxGlobal + uint32(384);
const uint32 l_501 = l_500 / uint32(32);
const uint32 l_502 = l_462 + l_501;
const uint32 l_503 = l_500 % uint32(32);
const uint32 l_504 = l_463 + l_503;
const bool l_505 = l_502 < l_3;
const bool l_506 = l_504 < l_4;
const bool l_507 = l_505 && l_506;
if (l_507) {
const uint32 l_508 = l_502 * l_4;
const uint32 l_509 = l_508 + l_504;
const float l_510 = shared_memory_53[l_500];
const __hip_bfloat16 l_511 = __hip_bfloat16(l_510);
buffer_2[l_509] = l_511;
}
__syncthreads();

const bool l_512 = l_0 == uint32(1);
if (l_512) {
float *_tmp_14 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_14, uint32(32));
float *_tmp_15 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_15, uint32(32));
}
const uint32 l_513 = l_mut_7 + uint32(0);
const uint32 l_514 = l_513 + uint32(16);
const uint32 l_515 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_516 = threadIdxGlobal + uint32(0);
const uint32 l_517 = l_516 / uint32(32);
const uint32 l_518 = l_514 + l_517;
const uint32 l_519 = l_516 % uint32(32);
const uint32 l_520 = l_515 + l_519;
const bool l_521 = l_518 < l_3;
const bool l_522 = l_520 < l_4;
const bool l_523 = l_521 && l_522;
if (l_523) {
const uint32 l_524 = l_518 * l_4;
const uint32 l_525 = l_524 + l_520;
const float l_526 = shared_memory_53[l_516];
const __hip_bfloat16 l_527 = __hip_bfloat16(l_526);
buffer_2[l_525] = l_527;
}
const uint32 l_528 = threadIdxGlobal + uint32(128);
const uint32 l_529 = l_528 / uint32(32);
const uint32 l_530 = l_514 + l_529;
const uint32 l_531 = l_528 % uint32(32);
const uint32 l_532 = l_515 + l_531;
const bool l_533 = l_530 < l_3;
const bool l_534 = l_532 < l_4;
const bool l_535 = l_533 && l_534;
if (l_535) {
const uint32 l_536 = l_530 * l_4;
const uint32 l_537 = l_536 + l_532;
const float l_538 = shared_memory_53[l_528];
const __hip_bfloat16 l_539 = __hip_bfloat16(l_538);
buffer_2[l_537] = l_539;
}
const uint32 l_540 = threadIdxGlobal + uint32(256);
const uint32 l_541 = l_540 / uint32(32);
const uint32 l_542 = l_514 + l_541;
const uint32 l_543 = l_540 % uint32(32);
const uint32 l_544 = l_515 + l_543;
const bool l_545 = l_542 < l_3;
const bool l_546 = l_544 < l_4;
const bool l_547 = l_545 && l_546;
if (l_547) {
const uint32 l_548 = l_542 * l_4;
const uint32 l_549 = l_548 + l_544;
const float l_550 = shared_memory_53[l_540];
const __hip_bfloat16 l_551 = __hip_bfloat16(l_550);
buffer_2[l_549] = l_551;
}
const uint32 l_552 = threadIdxGlobal + uint32(384);
const uint32 l_553 = l_552 / uint32(32);
const uint32 l_554 = l_514 + l_553;
const uint32 l_555 = l_552 % uint32(32);
const uint32 l_556 = l_515 + l_555;
const bool l_557 = l_554 < l_3;
const bool l_558 = l_556 < l_4;
const bool l_559 = l_557 && l_558;
if (l_559) {
const uint32 l_560 = l_554 * l_4;
const uint32 l_561 = l_560 + l_556;
const float l_562 = shared_memory_53[l_552];
const __hip_bfloat16 l_563 = __hip_bfloat16(l_562);
buffer_2[l_561] = l_563;
}
__syncthreads();

const bool l_564 = l_0 == uint32(2);
if (l_564) {
float *_tmp_16 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_16, uint32(32));
float *_tmp_17 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_17, uint32(32));
}
const uint32 l_565 = l_mut_7 + uint32(32);
const uint32 l_566 = l_565 + uint32(0);
const uint32 l_567 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_568 = threadIdxGlobal + uint32(0);
const uint32 l_569 = l_568 / uint32(32);
const uint32 l_570 = l_566 + l_569;
const uint32 l_571 = l_568 % uint32(32);
const uint32 l_572 = l_567 + l_571;
const bool l_573 = l_570 < l_3;
const bool l_574 = l_572 < l_4;
const bool l_575 = l_573 && l_574;
if (l_575) {
const uint32 l_576 = l_570 * l_4;
const uint32 l_577 = l_576 + l_572;
const float l_578 = shared_memory_53[l_568];
const __hip_bfloat16 l_579 = __hip_bfloat16(l_578);
buffer_2[l_577] = l_579;
}
const uint32 l_580 = threadIdxGlobal + uint32(128);
const uint32 l_581 = l_580 / uint32(32);
const uint32 l_582 = l_566 + l_581;
const uint32 l_583 = l_580 % uint32(32);
const uint32 l_584 = l_567 + l_583;
const bool l_585 = l_582 < l_3;
const bool l_586 = l_584 < l_4;
const bool l_587 = l_585 && l_586;
if (l_587) {
const uint32 l_588 = l_582 * l_4;
const uint32 l_589 = l_588 + l_584;
const float l_590 = shared_memory_53[l_580];
const __hip_bfloat16 l_591 = __hip_bfloat16(l_590);
buffer_2[l_589] = l_591;
}
const uint32 l_592 = threadIdxGlobal + uint32(256);
const uint32 l_593 = l_592 / uint32(32);
const uint32 l_594 = l_566 + l_593;
const uint32 l_595 = l_592 % uint32(32);
const uint32 l_596 = l_567 + l_595;
const bool l_597 = l_594 < l_3;
const bool l_598 = l_596 < l_4;
const bool l_599 = l_597 && l_598;
if (l_599) {
const uint32 l_600 = l_594 * l_4;
const uint32 l_601 = l_600 + l_596;
const float l_602 = shared_memory_53[l_592];
const __hip_bfloat16 l_603 = __hip_bfloat16(l_602);
buffer_2[l_601] = l_603;
}
const uint32 l_604 = threadIdxGlobal + uint32(384);
const uint32 l_605 = l_604 / uint32(32);
const uint32 l_606 = l_566 + l_605;
const uint32 l_607 = l_604 % uint32(32);
const uint32 l_608 = l_567 + l_607;
const bool l_609 = l_606 < l_3;
const bool l_610 = l_608 < l_4;
const bool l_611 = l_609 && l_610;
if (l_611) {
const uint32 l_612 = l_606 * l_4;
const uint32 l_613 = l_612 + l_608;
const float l_614 = shared_memory_53[l_604];
const __hip_bfloat16 l_615 = __hip_bfloat16(l_614);
buffer_2[l_613] = l_615;
}
__syncthreads();

const bool l_616 = l_0 == uint32(2);
if (l_616) {
float *_tmp_18 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_18, uint32(32));
float *_tmp_19 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_19, uint32(32));
}
const uint32 l_617 = l_mut_7 + uint32(32);
const uint32 l_618 = l_617 + uint32(16);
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
const __hip_bfloat16 l_631 = __hip_bfloat16(l_630);
buffer_2[l_629] = l_631;
}
const uint32 l_632 = threadIdxGlobal + uint32(128);
const uint32 l_633 = l_632 / uint32(32);
const uint32 l_634 = l_618 + l_633;
const uint32 l_635 = l_632 % uint32(32);
const uint32 l_636 = l_619 + l_635;
const bool l_637 = l_634 < l_3;
const bool l_638 = l_636 < l_4;
const bool l_639 = l_637 && l_638;
if (l_639) {
const uint32 l_640 = l_634 * l_4;
const uint32 l_641 = l_640 + l_636;
const float l_642 = shared_memory_53[l_632];
const __hip_bfloat16 l_643 = __hip_bfloat16(l_642);
buffer_2[l_641] = l_643;
}
const uint32 l_644 = threadIdxGlobal + uint32(256);
const uint32 l_645 = l_644 / uint32(32);
const uint32 l_646 = l_618 + l_645;
const uint32 l_647 = l_644 % uint32(32);
const uint32 l_648 = l_619 + l_647;
const bool l_649 = l_646 < l_3;
const bool l_650 = l_648 < l_4;
const bool l_651 = l_649 && l_650;
if (l_651) {
const uint32 l_652 = l_646 * l_4;
const uint32 l_653 = l_652 + l_648;
const float l_654 = shared_memory_53[l_644];
const __hip_bfloat16 l_655 = __hip_bfloat16(l_654);
buffer_2[l_653] = l_655;
}
const uint32 l_656 = threadIdxGlobal + uint32(384);
const uint32 l_657 = l_656 / uint32(32);
const uint32 l_658 = l_618 + l_657;
const uint32 l_659 = l_656 % uint32(32);
const uint32 l_660 = l_619 + l_659;
const bool l_661 = l_658 < l_3;
const bool l_662 = l_660 < l_4;
const bool l_663 = l_661 && l_662;
if (l_663) {
const uint32 l_664 = l_658 * l_4;
const uint32 l_665 = l_664 + l_660;
const float l_666 = shared_memory_53[l_656];
const __hip_bfloat16 l_667 = __hip_bfloat16(l_666);
buffer_2[l_665] = l_667;
}
__syncthreads();

const bool l_668 = l_0 == uint32(3);
if (l_668) {
float *_tmp_20 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_20, uint32(32));
float *_tmp_21 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_21, uint32(32));
}
const uint32 l_669 = l_mut_7 + uint32(32);
const uint32 l_670 = l_669 + uint32(0);
const uint32 l_671 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_672 = threadIdxGlobal + uint32(0);
const uint32 l_673 = l_672 / uint32(32);
const uint32 l_674 = l_670 + l_673;
const uint32 l_675 = l_672 % uint32(32);
const uint32 l_676 = l_671 + l_675;
const bool l_677 = l_674 < l_3;
const bool l_678 = l_676 < l_4;
const bool l_679 = l_677 && l_678;
if (l_679) {
const uint32 l_680 = l_674 * l_4;
const uint32 l_681 = l_680 + l_676;
const float l_682 = shared_memory_53[l_672];
const __hip_bfloat16 l_683 = __hip_bfloat16(l_682);
buffer_2[l_681] = l_683;
}
const uint32 l_684 = threadIdxGlobal + uint32(128);
const uint32 l_685 = l_684 / uint32(32);
const uint32 l_686 = l_670 + l_685;
const uint32 l_687 = l_684 % uint32(32);
const uint32 l_688 = l_671 + l_687;
const bool l_689 = l_686 < l_3;
const bool l_690 = l_688 < l_4;
const bool l_691 = l_689 && l_690;
if (l_691) {
const uint32 l_692 = l_686 * l_4;
const uint32 l_693 = l_692 + l_688;
const float l_694 = shared_memory_53[l_684];
const __hip_bfloat16 l_695 = __hip_bfloat16(l_694);
buffer_2[l_693] = l_695;
}
const uint32 l_696 = threadIdxGlobal + uint32(256);
const uint32 l_697 = l_696 / uint32(32);
const uint32 l_698 = l_670 + l_697;
const uint32 l_699 = l_696 % uint32(32);
const uint32 l_700 = l_671 + l_699;
const bool l_701 = l_698 < l_3;
const bool l_702 = l_700 < l_4;
const bool l_703 = l_701 && l_702;
if (l_703) {
const uint32 l_704 = l_698 * l_4;
const uint32 l_705 = l_704 + l_700;
const float l_706 = shared_memory_53[l_696];
const __hip_bfloat16 l_707 = __hip_bfloat16(l_706);
buffer_2[l_705] = l_707;
}
const uint32 l_708 = threadIdxGlobal + uint32(384);
const uint32 l_709 = l_708 / uint32(32);
const uint32 l_710 = l_670 + l_709;
const uint32 l_711 = l_708 % uint32(32);
const uint32 l_712 = l_671 + l_711;
const bool l_713 = l_710 < l_3;
const bool l_714 = l_712 < l_4;
const bool l_715 = l_713 && l_714;
if (l_715) {
const uint32 l_716 = l_710 * l_4;
const uint32 l_717 = l_716 + l_712;
const float l_718 = shared_memory_53[l_708];
const __hip_bfloat16 l_719 = __hip_bfloat16(l_718);
buffer_2[l_717] = l_719;
}
__syncthreads();

const bool l_720 = l_0 == uint32(3);
if (l_720) {
float *_tmp_22 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_65, _tmp_22, uint32(32));
float *_tmp_23 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_66, _tmp_23, uint32(32));
}
const uint32 l_721 = l_mut_7 + uint32(32);
const uint32 l_722 = l_721 + uint32(16);
const uint32 l_723 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_724 = threadIdxGlobal + uint32(0);
const uint32 l_725 = l_724 / uint32(32);
const uint32 l_726 = l_722 + l_725;
const uint32 l_727 = l_724 % uint32(32);
const uint32 l_728 = l_723 + l_727;
const bool l_729 = l_726 < l_3;
const bool l_730 = l_728 < l_4;
const bool l_731 = l_729 && l_730;
if (l_731) {
const uint32 l_732 = l_726 * l_4;
const uint32 l_733 = l_732 + l_728;
const float l_734 = shared_memory_53[l_724];
const __hip_bfloat16 l_735 = __hip_bfloat16(l_734);
buffer_2[l_733] = l_735;
}
const uint32 l_736 = threadIdxGlobal + uint32(128);
const uint32 l_737 = l_736 / uint32(32);
const uint32 l_738 = l_722 + l_737;
const uint32 l_739 = l_736 % uint32(32);
const uint32 l_740 = l_723 + l_739;
const bool l_741 = l_738 < l_3;
const bool l_742 = l_740 < l_4;
const bool l_743 = l_741 && l_742;
if (l_743) {
const uint32 l_744 = l_738 * l_4;
const uint32 l_745 = l_744 + l_740;
const float l_746 = shared_memory_53[l_736];
const __hip_bfloat16 l_747 = __hip_bfloat16(l_746);
buffer_2[l_745] = l_747;
}
const uint32 l_748 = threadIdxGlobal + uint32(256);
const uint32 l_749 = l_748 / uint32(32);
const uint32 l_750 = l_722 + l_749;
const uint32 l_751 = l_748 % uint32(32);
const uint32 l_752 = l_723 + l_751;
const bool l_753 = l_750 < l_3;
const bool l_754 = l_752 < l_4;
const bool l_755 = l_753 && l_754;
if (l_755) {
const uint32 l_756 = l_750 * l_4;
const uint32 l_757 = l_756 + l_752;
const float l_758 = shared_memory_53[l_748];
const __hip_bfloat16 l_759 = __hip_bfloat16(l_758);
buffer_2[l_757] = l_759;
}
const uint32 l_760 = threadIdxGlobal + uint32(384);
const uint32 l_761 = l_760 / uint32(32);
const uint32 l_762 = l_722 + l_761;
const uint32 l_763 = l_760 % uint32(32);
const uint32 l_764 = l_723 + l_763;
const bool l_765 = l_762 < l_3;
const bool l_766 = l_764 < l_4;
const bool l_767 = l_765 && l_766;
if (l_767) {
const uint32 l_768 = l_762 * l_4;
const uint32 l_769 = l_768 + l_764;
const float l_770 = shared_memory_53[l_760];
const __hip_bfloat16 l_771 = __hip_bfloat16(l_770);
buffer_2[l_769] = l_771;
}
__syncthreads();


}
