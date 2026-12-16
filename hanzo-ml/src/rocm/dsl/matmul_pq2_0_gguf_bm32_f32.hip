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
half16_t frag_b_258;
half16_t frag_b_264;
half16_t frag_a_270;
half16_t frag_b_276;
half16_t frag_b_282;
half16_t frag_a_288;
const uint32 l_90 = l_mut_65 * uint32(4);
const uint32 l_91 = l_90 + l_mut_89;
const uint32 l_92 = l_91 * uint32(8);
const uint32 l_93 = uint32(2) * l_mut_89;
const uint32 l_94 = l_93 + l_47;
const uint32 l_95 = l_42 + l_92;
const float_4 l_96 = buffer_1[l_95];
const uint32 l_97 = l_95 + uint32(1);
const float_4 l_98 = buffer_1[l_97];
const float l_99 = l_96.i_0;
const __half l_100 = __half(l_99);
l_arr_54[uint32(0)] = l_100;
const float l_101 = l_98.i_0;
const __half l_102 = __half(l_101);
l_arr_54[uint32(4)] = l_102;
const float l_103 = l_96.i_1;
const __half l_104 = __half(l_103);
l_arr_54[uint32(1)] = l_104;
const float l_105 = l_98.i_1;
const __half l_106 = __half(l_105);
l_arr_54[uint32(5)] = l_106;
const float l_107 = l_96.i_2;
const __half l_108 = __half(l_107);
l_arr_54[uint32(2)] = l_108;
const float l_109 = l_98.i_2;
const __half l_110 = __half(l_109);
l_arr_54[uint32(6)] = l_110;
const float l_111 = l_96.i_3;
const __half l_112 = __half(l_111);
l_arr_54[uint32(3)] = l_112;
const float l_113 = l_98.i_3;
const __half l_114 = __half(l_113);
l_arr_54[uint32(7)] = l_114;
const uint32 l_115 = l_mut_38 + l_94;
const uint32 l_116 = buffer_0[l_115];
const uint32 l_117 = l_mut_38 + l_94;
const uint32 l_118 = l_117 + l_mut_68;
const uint32 l_119 = buffer_0[l_118];
const uint32 l_120 = l_116 >> l_mut_16;
const uint32 l_121 = l_119 << uint32(15);
const uint32 l_122 = uint32(17) - l_mut_16;
const uint32 l_123 = l_121 << l_122;
const uint32 l_124 = l_120 | l_123;
const uint32 l_125 = l_124 >> uint32(0);
const uint32 l_126 = l_125 & uint32(3);
const __half l_127 = __half(l_126);
const __half l_128 = l_127 * l_mut_67;
const __half l_129 = l_128 - l_mut_67;
l_arr_55[uint32(0)] = l_129;
const uint32 l_130 = l_124 >> uint32(2);
const uint32 l_131 = l_130 & uint32(3);
const __half l_132 = __half(l_131);
const __half l_133 = l_132 * l_mut_67;
const __half l_134 = l_133 - l_mut_67;
l_arr_55[uint32(1)] = l_134;
const uint32 l_135 = l_124 >> uint32(4);
const uint32 l_136 = l_135 & uint32(3);
const __half l_137 = __half(l_136);
const __half l_138 = l_137 * l_mut_67;
const __half l_139 = l_138 - l_mut_67;
l_arr_55[uint32(2)] = l_139;
const uint32 l_140 = l_124 >> uint32(6);
const uint32 l_141 = l_140 & uint32(3);
const __half l_142 = __half(l_141);
const __half l_143 = l_142 * l_mut_67;
const __half l_144 = l_143 - l_mut_67;
l_arr_55[uint32(3)] = l_144;
const uint32 l_145 = l_124 >> uint32(8);
const uint32 l_146 = l_145 & uint32(3);
const __half l_147 = __half(l_146);
const __half l_148 = l_147 * l_mut_67;
const __half l_149 = l_148 - l_mut_67;
l_arr_55[uint32(4)] = l_149;
const uint32 l_150 = l_124 >> uint32(10);
const uint32 l_151 = l_150 & uint32(3);
const __half l_152 = __half(l_151);
const __half l_153 = l_152 * l_mut_67;
const __half l_154 = l_153 - l_mut_67;
l_arr_55[uint32(5)] = l_154;
const uint32 l_155 = l_124 >> uint32(12);
const uint32 l_156 = l_155 & uint32(3);
const __half l_157 = __half(l_156);
const __half l_158 = l_157 * l_mut_67;
const __half l_159 = l_158 - l_mut_67;
l_arr_55[uint32(6)] = l_159;
const uint32 l_160 = l_124 >> uint32(14);
const uint32 l_161 = l_160 & uint32(3);
const __half l_162 = __half(l_161);
const __half l_163 = l_162 * l_mut_67;
const __half l_164 = l_163 - l_mut_67;
l_arr_55[uint32(7)] = l_164;
const uint32 l_165 = l_124 >> uint32(16);
const uint32 l_166 = l_165 & uint32(3);
const __half l_167 = __half(l_166);
const __half l_168 = l_167 * l_mut_67;
const __half l_169 = l_168 - l_mut_67;
l_arr_55[uint32(8)] = l_169;
const uint32 l_170 = l_124 >> uint32(18);
const uint32 l_171 = l_170 & uint32(3);
const __half l_172 = __half(l_171);
const __half l_173 = l_172 * l_mut_67;
const __half l_174 = l_173 - l_mut_67;
l_arr_55[uint32(9)] = l_174;
const uint32 l_175 = l_124 >> uint32(20);
const uint32 l_176 = l_175 & uint32(3);
const __half l_177 = __half(l_176);
const __half l_178 = l_177 * l_mut_67;
const __half l_179 = l_178 - l_mut_67;
l_arr_55[uint32(10)] = l_179;
const uint32 l_180 = l_124 >> uint32(22);
const uint32 l_181 = l_180 & uint32(3);
const __half l_182 = __half(l_181);
const __half l_183 = l_182 * l_mut_67;
const __half l_184 = l_183 - l_mut_67;
l_arr_55[uint32(11)] = l_184;
const uint32 l_185 = l_124 >> uint32(24);
const uint32 l_186 = l_185 & uint32(3);
const __half l_187 = __half(l_186);
const __half l_188 = l_187 * l_mut_67;
const __half l_189 = l_188 - l_mut_67;
l_arr_55[uint32(12)] = l_189;
const uint32 l_190 = l_124 >> uint32(26);
const uint32 l_191 = l_190 & uint32(3);
const __half l_192 = __half(l_191);
const __half l_193 = l_192 * l_mut_67;
const __half l_194 = l_193 - l_mut_67;
l_arr_55[uint32(13)] = l_194;
const uint32 l_195 = l_124 >> uint32(28);
const uint32 l_196 = l_195 & uint32(3);
const __half l_197 = __half(l_196);
const __half l_198 = l_197 * l_mut_67;
const __half l_199 = l_198 - l_mut_67;
l_arr_55[uint32(14)] = l_199;
const uint32 l_200 = l_124 >> uint32(30);
const uint32 l_201 = l_200 & uint32(3);
const __half l_202 = __half(l_201);
const __half l_203 = l_202 * l_mut_67;
const __half l_204 = l_203 - l_mut_67;
l_arr_55[uint32(15)] = l_204;
__syncthreads();

const uint32 l_205 = l_59 + uint32(0);
const __half l_206 = l_arr_54[uint32(0)];
shared_memory_56[l_205] = l_206;
const uint32 l_207 = l_59 + uint32(1);
const __half l_208 = l_arr_54[uint32(1)];
shared_memory_56[l_207] = l_208;
const uint32 l_209 = l_59 + uint32(2);
const __half l_210 = l_arr_54[uint32(2)];
shared_memory_56[l_209] = l_210;
const uint32 l_211 = l_59 + uint32(3);
const __half l_212 = l_arr_54[uint32(3)];
shared_memory_56[l_211] = l_212;
const uint32 l_213 = l_59 + uint32(4);
const __half l_214 = l_arr_54[uint32(4)];
shared_memory_56[l_213] = l_214;
const uint32 l_215 = l_59 + uint32(5);
const __half l_216 = l_arr_54[uint32(5)];
shared_memory_56[l_215] = l_216;
const uint32 l_217 = l_59 + uint32(6);
const __half l_218 = l_arr_54[uint32(6)];
shared_memory_56[l_217] = l_218;
const uint32 l_219 = l_59 + uint32(7);
const __half l_220 = l_arr_54[uint32(7)];
shared_memory_56[l_219] = l_220;
const uint32 l_221 = l_62 + uint32(0);
const __half l_222 = l_arr_55[uint32(0)];
shared_memory_57[l_221] = l_222;
const uint32 l_223 = l_62 + uint32(1);
const __half l_224 = l_arr_55[uint32(1)];
shared_memory_57[l_223] = l_224;
const uint32 l_225 = l_62 + uint32(2);
const __half l_226 = l_arr_55[uint32(2)];
shared_memory_57[l_225] = l_226;
const uint32 l_227 = l_62 + uint32(3);
const __half l_228 = l_arr_55[uint32(3)];
shared_memory_57[l_227] = l_228;
const uint32 l_229 = l_62 + uint32(4);
const __half l_230 = l_arr_55[uint32(4)];
shared_memory_57[l_229] = l_230;
const uint32 l_231 = l_62 + uint32(5);
const __half l_232 = l_arr_55[uint32(5)];
shared_memory_57[l_231] = l_232;
const uint32 l_233 = l_62 + uint32(6);
const __half l_234 = l_arr_55[uint32(6)];
shared_memory_57[l_233] = l_234;
const uint32 l_235 = l_62 + uint32(7);
const __half l_236 = l_arr_55[uint32(7)];
shared_memory_57[l_235] = l_236;
const uint32 l_237 = l_62 + uint32(8);
const __half l_238 = l_arr_55[uint32(8)];
shared_memory_57[l_237] = l_238;
const uint32 l_239 = l_62 + uint32(9);
const __half l_240 = l_arr_55[uint32(9)];
shared_memory_57[l_239] = l_240;
const uint32 l_241 = l_62 + uint32(10);
const __half l_242 = l_arr_55[uint32(10)];
shared_memory_57[l_241] = l_242;
const uint32 l_243 = l_62 + uint32(11);
const __half l_244 = l_arr_55[uint32(11)];
shared_memory_57[l_243] = l_244;
const uint32 l_245 = l_62 + uint32(12);
const __half l_246 = l_arr_55[uint32(12)];
shared_memory_57[l_245] = l_246;
const uint32 l_247 = l_62 + uint32(13);
const __half l_248 = l_arr_55[uint32(13)];
shared_memory_57[l_247] = l_248;
const uint32 l_249 = l_62 + uint32(14);
const __half l_250 = l_arr_55[uint32(14)];
shared_memory_57[l_249] = l_250;
const uint32 l_251 = l_62 + uint32(15);
const __half l_252 = l_arr_55[uint32(15)];
shared_memory_57[l_251] = l_252;
__syncthreads();

const uint32 l_253 = l_2 * uint32(32);
const uint32 l_254 = l_253 + uint32(0);
const uint32 l_255 = l_254 * uint32(40);
const uint32 l_256 = l_255 + uint32(0);
const uint32 l_257 = uint32(2560) - l_256;
__half *_tmp_0 = shared_memory_57 + l_256;
wmma_load___half_b_16x16x16_col_(frag_b_258, _tmp_0, uint32(40));
const uint32 l_259 = l_2 * uint32(32);
const uint32 l_260 = l_259 + uint32(16);
const uint32 l_261 = l_260 * uint32(40);
const uint32 l_262 = l_261 + uint32(0);
const uint32 l_263 = uint32(2560) - l_262;
__half *_tmp_1 = shared_memory_57 + l_262;
wmma_load___half_b_16x16x16_col_(frag_b_264, _tmp_1, uint32(40));
const uint32 l_265 = l_1 * uint32(16);
const uint32 l_266 = l_265 + uint32(0);
const uint32 l_267 = l_266 * uint32(40);
const uint32 l_268 = l_267 + uint32(0);
const uint32 l_269 = uint32(1280) - l_268;
__half *_tmp_2 = shared_memory_56 + l_268;
wmma_load___half_a_16x16x16_row_(frag_a_270, _tmp_2, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_270, frag_b_258, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_270, frag_b_264, frag_acc_64, frag_acc_64);
const uint32 l_271 = l_2 * uint32(32);
const uint32 l_272 = l_271 + uint32(0);
const uint32 l_273 = l_272 * uint32(40);
const uint32 l_274 = l_273 + uint32(16);
const uint32 l_275 = uint32(2560) - l_274;
__half *_tmp_3 = shared_memory_57 + l_274;
wmma_load___half_b_16x16x16_col_(frag_b_276, _tmp_3, uint32(40));
const uint32 l_277 = l_2 * uint32(32);
const uint32 l_278 = l_277 + uint32(16);
const uint32 l_279 = l_278 * uint32(40);
const uint32 l_280 = l_279 + uint32(16);
const uint32 l_281 = uint32(2560) - l_280;
__half *_tmp_4 = shared_memory_57 + l_280;
wmma_load___half_b_16x16x16_col_(frag_b_282, _tmp_4, uint32(40));
const uint32 l_283 = l_1 * uint32(16);
const uint32 l_284 = l_283 + uint32(0);
const uint32 l_285 = l_284 * uint32(40);
const uint32 l_286 = l_285 + uint32(16);
const uint32 l_287 = uint32(1280) - l_286;
__half *_tmp_5 = shared_memory_56 + l_286;
wmma_load___half_a_16x16x16_row_(frag_a_288, _tmp_5, uint32(40));
wmma_execute_16x16x16___half_float(frag_a_288, frag_b_276, frag_acc_63, frag_acc_63);
wmma_execute_16x16x16___half_float(frag_a_288, frag_b_282, frag_acc_64, frag_acc_64);
}
}
const bool l_289 = l_0 == uint32(0);
if (l_289) {
float *_tmp_6 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_6, uint32(32));
float *_tmp_7 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_7, uint32(32));
}
const uint32 l_290 = l_mut_7 + uint32(0);
const uint32 l_291 = l_290 + uint32(0);
const uint32 l_292 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_293 = threadIdxGlobal + uint32(0);
const uint32 l_294 = l_293 / uint32(32);
const uint32 l_295 = l_291 + l_294;
const uint32 l_296 = l_293 % uint32(32);
const uint32 l_297 = l_292 + l_296;
const bool l_298 = l_295 < l_3;
const bool l_299 = l_297 < l_4;
const bool l_300 = l_298 && l_299;
if (l_300) {
const uint32 l_301 = l_295 * l_4;
const uint32 l_302 = l_301 + l_297;
const float l_303 = shared_memory_53[l_293];
buffer_2[l_302] = l_303;
}
const uint32 l_304 = threadIdxGlobal + uint32(128);
const uint32 l_305 = l_304 / uint32(32);
const uint32 l_306 = l_291 + l_305;
const uint32 l_307 = l_304 % uint32(32);
const uint32 l_308 = l_292 + l_307;
const bool l_309 = l_306 < l_3;
const bool l_310 = l_308 < l_4;
const bool l_311 = l_309 && l_310;
if (l_311) {
const uint32 l_312 = l_306 * l_4;
const uint32 l_313 = l_312 + l_308;
const float l_314 = shared_memory_53[l_304];
buffer_2[l_313] = l_314;
}
const uint32 l_315 = threadIdxGlobal + uint32(256);
const uint32 l_316 = l_315 / uint32(32);
const uint32 l_317 = l_291 + l_316;
const uint32 l_318 = l_315 % uint32(32);
const uint32 l_319 = l_292 + l_318;
const bool l_320 = l_317 < l_3;
const bool l_321 = l_319 < l_4;
const bool l_322 = l_320 && l_321;
if (l_322) {
const uint32 l_323 = l_317 * l_4;
const uint32 l_324 = l_323 + l_319;
const float l_325 = shared_memory_53[l_315];
buffer_2[l_324] = l_325;
}
const uint32 l_326 = threadIdxGlobal + uint32(384);
const uint32 l_327 = l_326 / uint32(32);
const uint32 l_328 = l_291 + l_327;
const uint32 l_329 = l_326 % uint32(32);
const uint32 l_330 = l_292 + l_329;
const bool l_331 = l_328 < l_3;
const bool l_332 = l_330 < l_4;
const bool l_333 = l_331 && l_332;
if (l_333) {
const uint32 l_334 = l_328 * l_4;
const uint32 l_335 = l_334 + l_330;
const float l_336 = shared_memory_53[l_326];
buffer_2[l_335] = l_336;
}
__syncthreads();

const bool l_337 = l_0 == uint32(1);
if (l_337) {
float *_tmp_8 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_8, uint32(32));
float *_tmp_9 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_9, uint32(32));
}
const uint32 l_338 = l_mut_7 + uint32(0);
const uint32 l_339 = l_338 + uint32(0);
const uint32 l_340 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_341 = threadIdxGlobal + uint32(0);
const uint32 l_342 = l_341 / uint32(32);
const uint32 l_343 = l_339 + l_342;
const uint32 l_344 = l_341 % uint32(32);
const uint32 l_345 = l_340 + l_344;
const bool l_346 = l_343 < l_3;
const bool l_347 = l_345 < l_4;
const bool l_348 = l_346 && l_347;
if (l_348) {
const uint32 l_349 = l_343 * l_4;
const uint32 l_350 = l_349 + l_345;
const float l_351 = shared_memory_53[l_341];
buffer_2[l_350] = l_351;
}
const uint32 l_352 = threadIdxGlobal + uint32(128);
const uint32 l_353 = l_352 / uint32(32);
const uint32 l_354 = l_339 + l_353;
const uint32 l_355 = l_352 % uint32(32);
const uint32 l_356 = l_340 + l_355;
const bool l_357 = l_354 < l_3;
const bool l_358 = l_356 < l_4;
const bool l_359 = l_357 && l_358;
if (l_359) {
const uint32 l_360 = l_354 * l_4;
const uint32 l_361 = l_360 + l_356;
const float l_362 = shared_memory_53[l_352];
buffer_2[l_361] = l_362;
}
const uint32 l_363 = threadIdxGlobal + uint32(256);
const uint32 l_364 = l_363 / uint32(32);
const uint32 l_365 = l_339 + l_364;
const uint32 l_366 = l_363 % uint32(32);
const uint32 l_367 = l_340 + l_366;
const bool l_368 = l_365 < l_3;
const bool l_369 = l_367 < l_4;
const bool l_370 = l_368 && l_369;
if (l_370) {
const uint32 l_371 = l_365 * l_4;
const uint32 l_372 = l_371 + l_367;
const float l_373 = shared_memory_53[l_363];
buffer_2[l_372] = l_373;
}
const uint32 l_374 = threadIdxGlobal + uint32(384);
const uint32 l_375 = l_374 / uint32(32);
const uint32 l_376 = l_339 + l_375;
const uint32 l_377 = l_374 % uint32(32);
const uint32 l_378 = l_340 + l_377;
const bool l_379 = l_376 < l_3;
const bool l_380 = l_378 < l_4;
const bool l_381 = l_379 && l_380;
if (l_381) {
const uint32 l_382 = l_376 * l_4;
const uint32 l_383 = l_382 + l_378;
const float l_384 = shared_memory_53[l_374];
buffer_2[l_383] = l_384;
}
__syncthreads();

const bool l_385 = l_0 == uint32(2);
if (l_385) {
float *_tmp_10 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_10, uint32(32));
float *_tmp_11 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_11, uint32(32));
}
const uint32 l_386 = l_mut_7 + uint32(16);
const uint32 l_387 = l_386 + uint32(0);
const uint32 l_388 = l_mut_9 + uint32(0);
__syncthreads();

const uint32 l_389 = threadIdxGlobal + uint32(0);
const uint32 l_390 = l_389 / uint32(32);
const uint32 l_391 = l_387 + l_390;
const uint32 l_392 = l_389 % uint32(32);
const uint32 l_393 = l_388 + l_392;
const bool l_394 = l_391 < l_3;
const bool l_395 = l_393 < l_4;
const bool l_396 = l_394 && l_395;
if (l_396) {
const uint32 l_397 = l_391 * l_4;
const uint32 l_398 = l_397 + l_393;
const float l_399 = shared_memory_53[l_389];
buffer_2[l_398] = l_399;
}
const uint32 l_400 = threadIdxGlobal + uint32(128);
const uint32 l_401 = l_400 / uint32(32);
const uint32 l_402 = l_387 + l_401;
const uint32 l_403 = l_400 % uint32(32);
const uint32 l_404 = l_388 + l_403;
const bool l_405 = l_402 < l_3;
const bool l_406 = l_404 < l_4;
const bool l_407 = l_405 && l_406;
if (l_407) {
const uint32 l_408 = l_402 * l_4;
const uint32 l_409 = l_408 + l_404;
const float l_410 = shared_memory_53[l_400];
buffer_2[l_409] = l_410;
}
const uint32 l_411 = threadIdxGlobal + uint32(256);
const uint32 l_412 = l_411 / uint32(32);
const uint32 l_413 = l_387 + l_412;
const uint32 l_414 = l_411 % uint32(32);
const uint32 l_415 = l_388 + l_414;
const bool l_416 = l_413 < l_3;
const bool l_417 = l_415 < l_4;
const bool l_418 = l_416 && l_417;
if (l_418) {
const uint32 l_419 = l_413 * l_4;
const uint32 l_420 = l_419 + l_415;
const float l_421 = shared_memory_53[l_411];
buffer_2[l_420] = l_421;
}
const uint32 l_422 = threadIdxGlobal + uint32(384);
const uint32 l_423 = l_422 / uint32(32);
const uint32 l_424 = l_387 + l_423;
const uint32 l_425 = l_422 % uint32(32);
const uint32 l_426 = l_388 + l_425;
const bool l_427 = l_424 < l_3;
const bool l_428 = l_426 < l_4;
const bool l_429 = l_427 && l_428;
if (l_429) {
const uint32 l_430 = l_424 * l_4;
const uint32 l_431 = l_430 + l_426;
const float l_432 = shared_memory_53[l_422];
buffer_2[l_431] = l_432;
}
__syncthreads();

const bool l_433 = l_0 == uint32(3);
if (l_433) {
float *_tmp_12 = shared_memory_53 + uint32(0);
wmma_store_float_c_16x16x16__row(frag_acc_63, _tmp_12, uint32(32));
float *_tmp_13 = shared_memory_53 + uint32(16);
wmma_store_float_c_16x16x16__row(frag_acc_64, _tmp_13, uint32(32));
}
const uint32 l_434 = l_mut_7 + uint32(16);
const uint32 l_435 = l_434 + uint32(0);
const uint32 l_436 = l_mut_9 + uint32(32);
__syncthreads();

const uint32 l_437 = threadIdxGlobal + uint32(0);
const uint32 l_438 = l_437 / uint32(32);
const uint32 l_439 = l_435 + l_438;
const uint32 l_440 = l_437 % uint32(32);
const uint32 l_441 = l_436 + l_440;
const bool l_442 = l_439 < l_3;
const bool l_443 = l_441 < l_4;
const bool l_444 = l_442 && l_443;
if (l_444) {
const uint32 l_445 = l_439 * l_4;
const uint32 l_446 = l_445 + l_441;
const float l_447 = shared_memory_53[l_437];
buffer_2[l_446] = l_447;
}
const uint32 l_448 = threadIdxGlobal + uint32(128);
const uint32 l_449 = l_448 / uint32(32);
const uint32 l_450 = l_435 + l_449;
const uint32 l_451 = l_448 % uint32(32);
const uint32 l_452 = l_436 + l_451;
const bool l_453 = l_450 < l_3;
const bool l_454 = l_452 < l_4;
const bool l_455 = l_453 && l_454;
if (l_455) {
const uint32 l_456 = l_450 * l_4;
const uint32 l_457 = l_456 + l_452;
const float l_458 = shared_memory_53[l_448];
buffer_2[l_457] = l_458;
}
const uint32 l_459 = threadIdxGlobal + uint32(256);
const uint32 l_460 = l_459 / uint32(32);
const uint32 l_461 = l_435 + l_460;
const uint32 l_462 = l_459 % uint32(32);
const uint32 l_463 = l_436 + l_462;
const bool l_464 = l_461 < l_3;
const bool l_465 = l_463 < l_4;
const bool l_466 = l_464 && l_465;
if (l_466) {
const uint32 l_467 = l_461 * l_4;
const uint32 l_468 = l_467 + l_463;
const float l_469 = shared_memory_53[l_459];
buffer_2[l_468] = l_469;
}
const uint32 l_470 = threadIdxGlobal + uint32(384);
const uint32 l_471 = l_470 / uint32(32);
const uint32 l_472 = l_435 + l_471;
const uint32 l_473 = l_470 % uint32(32);
const uint32 l_474 = l_436 + l_473;
const bool l_475 = l_472 < l_3;
const bool l_476 = l_474 < l_4;
const bool l_477 = l_475 && l_476;
if (l_477) {
const uint32 l_478 = l_472 * l_4;
const uint32 l_479 = l_478 + l_474;
const float l_480 = shared_memory_53[l_470];
buffer_2[l_479] = l_480;
}
__syncthreads();


}
