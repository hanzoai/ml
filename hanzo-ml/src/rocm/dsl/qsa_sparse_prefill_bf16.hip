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
    uint32 static_meta[14];
};


extern "C" __global__ void __launch_bounds__(64) qsa_sparse_prefill_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const __hip_bfloat16* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const uint32* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, __hip_bfloat16* buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 warpSizeChecked = min(warpSize, blockDim.x * blockDim.y * blockDim.z);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 8, 32 bytes
uint32 *shared_memory_56 = reinterpret_cast<uint32*>(&dynamic_shared_mem[0]);
// Shared array size: 1, 4 bytes
uint32 *shared_memory_57 = reinterpret_cast<uint32*>(&dynamic_shared_mem[32]);
// Shared array size: 64, 256 bytes
float *shared_memory_58 = reinterpret_cast<float*>(&dynamic_shared_mem[36]);
float l_mut_26;
float l_mut_32;
float l_mut_38;
float l_mut_44;
float l_mut_50;
float l_mut_51;
float l_mut_52;
float l_mut_53;
float l_mut_54;
float l_mut_55;
uint32 l_mut_66;
uint32 l_mut_67;
uint32 l_mut_68;
uint32 l_mut_72;
uint32 l_mut_97;
float l_mut_102;
uint32 l_mut_109;
uint32 l_mut_122;
float l_mut_220;
const uint32 l_0 = buffer_6[uint32(0)];
const uint32 l_1 = buffer_6[uint32(1)];
const uint32 l_2 = buffer_6[uint32(2)];
const uint32 l_3 = buffer_6[uint32(3)];
const uint32 l_4 = buffer_6[uint32(4)];
const uint32 l_5 = buffer_6[uint32(5)];
const uint32 l_6 = buffer_6[uint32(6)];
const uint32 l_7 = buffer_6[uint32(7)];
const uint32 l_8 = buffer_6[uint32(8)];
const uint32 l_9 = buffer_6[uint32(9)];
const uint32 l_10 = buffer_6[uint32(10)];
const bool l_11 = blockIdx.x >= l_1;
const bool l_12 = blockIdx.y >= l_0;
const bool l_13 = l_11 || l_12;
if (l_13) {
return;}
const uint32 l_14 = uint32(64) / warpSize;
const uint32 l_15 = l_1 / l_2;
const uint32 l_16 = blockIdx.x / l_15;
const float l_17 = float(l_3);
const float l_18 = sqrt(l_17);
const float l_19 = float(1.0) / l_18;
const uint32 l_20 = blockIdx.x * l_0;
const uint32 l_21 = l_20 + blockIdx.y;
const uint32 l_22 = l_21 * l_3;
const uint32 l_23 = threadIdxGlobal + uint32(64);
const uint32 l_24 = threadIdxGlobal + uint32(128);
const uint32 l_25 = threadIdxGlobal + uint32(192);
l_mut_26 = float(0.0);
const bool l_27 = threadIdxGlobal < l_3;
if (l_27) {
const uint32 l_28 = l_22 + threadIdxGlobal;
const __hip_bfloat16 l_29 = buffer_0[l_28];
const float l_30 = float(l_29);
const float l_31 = l_30 * l_19;
l_mut_26 = l_31;
}
l_mut_32 = float(0.0);
const bool l_33 = l_23 < l_3;
if (l_33) {
const uint32 l_34 = l_22 + l_23;
const __hip_bfloat16 l_35 = buffer_0[l_34];
const float l_36 = float(l_35);
const float l_37 = l_36 * l_19;
l_mut_32 = l_37;
}
l_mut_38 = float(0.0);
const bool l_39 = l_24 < l_3;
if (l_39) {
const uint32 l_40 = l_22 + l_24;
const __hip_bfloat16 l_41 = buffer_0[l_40];
const float l_42 = float(l_41);
const float l_43 = l_42 * l_19;
l_mut_38 = l_43;
}
l_mut_44 = float(0.0);
const bool l_45 = l_25 < l_3;
if (l_45) {
const uint32 l_46 = l_22 + l_25;
const __hip_bfloat16 l_47 = buffer_0[l_46];
const float l_48 = float(l_47);
const float l_49 = l_48 * l_19;
l_mut_44 = l_49;
}
l_mut_50 = float(0.0);
l_mut_51 = float(0.0);
l_mut_52 = float(0.0);
l_mut_53 = float(0.0);
l_mut_54 = float(-3.3999999521443642e38);
l_mut_55 = float(0.0);
const uint32 l_59 = blockIdx.y * l_5;
const uint32 l_60 = l_7 + blockIdx.y;
const uint32 l_61 = l_60 + uint32(1);
const uint32 l_62 = l_61 / l_6;
const uint32 l_63 = l_62 * l_6;
const uint32 l_64 = l_60 + uint32(1);
const uint32 l_65 = l_64 - l_63;
l_mut_66 = uint32(0);
l_mut_67 = uint32(0);
l_mut_68 = uint32(0);
while (true) {
const bool l_69 = l_mut_68 == uint32(0);
const bool l_70 = !l_69;
if (l_70) {
break;}
const bool l_71 = threadIdxGlobal == uint32(0);
if (l_71) {
l_mut_72 = uint32(0);
while (true) {
const bool l_73 = l_mut_66 < l_5;
const uint32 l_74 = l_mut_72 + l_6;
const bool l_75 = l_74 <= uint32(8);
const bool l_76 = l_73 && l_75;
const bool l_77 = !l_76;
if (l_77) {
break;}
const uint32 l_78 = l_59 + l_mut_66;
const uint32 l_79 = buffer_3[l_78];
const bool l_80 = l_79 == uint32(4294967295);
if (l_80) {
l_mut_66 = l_5;
} else {
const uint32 l_81 = l_79 * l_6;

for (uint32 l_mut_82 = uint32(0); l_mut_82 < l_6; ++l_mut_82) {
const uint32 l_83 = l_mut_72 + l_mut_82;
const uint32 l_84 = l_81 + l_mut_82;
shared_memory_56[l_83] = l_84;
}
l_mut_72 = l_mut_72 + l_6;
l_mut_66 = l_mut_66 + uint32(1);
}
}
const bool l_85 = l_mut_66 >= l_5;
const bool l_86 = l_mut_67 < l_65;
const bool l_87 = l_85 && l_86;
if (l_87) {
while (true) {
const bool l_88 = l_mut_67 < l_65;
const bool l_89 = l_mut_72 < uint32(8);
const bool l_90 = l_88 && l_89;
const bool l_91 = !l_90;
if (l_91) {
break;}
const uint32 l_92 = l_63 + l_mut_67;
shared_memory_56[l_mut_72] = l_92;
l_mut_72 = l_mut_72 + uint32(1);
l_mut_67 = l_mut_67 + uint32(1);
}
}
shared_memory_57[uint32(0)] = l_mut_72;
}
__syncthreads();

const uint32 l_93 = shared_memory_57[uint32(0)];
const bool l_94 = l_93 == uint32(0);
if (l_94) {
l_mut_68 = uint32(1);
} else {

for (uint32 l_mut_95 = uint32(0); l_mut_95 < l_93; ++l_mut_95) {
const uint32 l_96 = shared_memory_56[l_mut_95];
l_mut_72 = uint32(0);
l_mut_97 = uint32(0);
const bool l_98 = l_8 != uint32(0);
if (l_98) {
const uint32 l_99 = l_96 / l_9;
const uint32 l_100 = buffer_4[l_99];
l_mut_72 = l_100;
const uint32 l_101 = l_96 % l_9;
l_mut_97 = l_101;
}
l_mut_102 = float(0.0);
const bool l_103 = threadIdxGlobal < l_3;
if (l_103) {
const bool l_104 = l_8 == uint32(0);
if (l_104) {
const uint32 l_105 = l_16 * l_4;
const uint32 l_106 = l_105 + l_96;
const uint32 l_107 = l_106 * l_3;
const uint32 l_108 = l_107 + threadIdxGlobal;
l_mut_109 = l_108;
} else {
const bool l_110 = l_8 == uint32(1);
if (l_110) {
const uint32 l_111 = l_3 / l_10;
const uint32 l_112 = threadIdxGlobal / l_10;
const uint32 l_113 = threadIdxGlobal % l_10;
const uint32 l_114 = l_mut_72 * l_2;
const uint32 l_115 = l_114 + l_16;
const uint32 l_116 = l_115 * l_111;
const uint32 l_117 = l_116 + l_112;
const uint32 l_118 = l_117 * l_9;
const uint32 l_119 = l_118 + l_mut_97;
const uint32 l_120 = l_119 * l_10;
const uint32 l_121 = l_120 + l_113;
l_mut_122 = l_121;
} else {
const uint32 l_123 = l_mut_72 * l_2;
const uint32 l_124 = l_123 + l_16;
const uint32 l_125 = l_124 * l_9;
const uint32 l_126 = l_125 + l_mut_97;
const uint32 l_127 = l_126 * l_3;
const uint32 l_128 = l_127 + threadIdxGlobal;
l_mut_122 = l_128;
}
l_mut_109 = l_mut_122;
}
const __hip_bfloat16 l_129 = buffer_1[l_mut_109];
const float l_130 = float(l_129);
const float l_131 = l_mut_26 * l_130;
l_mut_102 = l_mut_102 + l_131;
}
const bool l_132 = l_23 < l_3;
if (l_132) {
const bool l_133 = l_8 == uint32(0);
if (l_133) {
const uint32 l_134 = l_16 * l_4;
const uint32 l_135 = l_134 + l_96;
const uint32 l_136 = l_135 * l_3;
const uint32 l_137 = l_136 + l_23;
l_mut_122 = l_137;
} else {
const bool l_138 = l_8 == uint32(1);
if (l_138) {
const uint32 l_139 = l_3 / l_10;
const uint32 l_140 = l_23 / l_10;
const uint32 l_141 = l_23 % l_10;
const uint32 l_142 = l_mut_72 * l_2;
const uint32 l_143 = l_142 + l_16;
const uint32 l_144 = l_143 * l_139;
const uint32 l_145 = l_144 + l_140;
const uint32 l_146 = l_145 * l_9;
const uint32 l_147 = l_146 + l_mut_97;
const uint32 l_148 = l_147 * l_10;
const uint32 l_149 = l_148 + l_141;
l_mut_109 = l_149;
} else {
const uint32 l_150 = l_mut_72 * l_2;
const uint32 l_151 = l_150 + l_16;
const uint32 l_152 = l_151 * l_9;
const uint32 l_153 = l_152 + l_mut_97;
const uint32 l_154 = l_153 * l_3;
const uint32 l_155 = l_154 + l_23;
l_mut_109 = l_155;
}
l_mut_122 = l_mut_109;
}
const __hip_bfloat16 l_156 = buffer_1[l_mut_122];
const float l_157 = float(l_156);
const float l_158 = l_mut_32 * l_157;
l_mut_102 = l_mut_102 + l_158;
}
const bool l_159 = l_24 < l_3;
if (l_159) {
const bool l_160 = l_8 == uint32(0);
if (l_160) {
const uint32 l_161 = l_16 * l_4;
const uint32 l_162 = l_161 + l_96;
const uint32 l_163 = l_162 * l_3;
const uint32 l_164 = l_163 + l_24;
l_mut_122 = l_164;
} else {
const bool l_165 = l_8 == uint32(1);
if (l_165) {
const uint32 l_166 = l_3 / l_10;
const uint32 l_167 = l_24 / l_10;
const uint32 l_168 = l_24 % l_10;
const uint32 l_169 = l_mut_72 * l_2;
const uint32 l_170 = l_169 + l_16;
const uint32 l_171 = l_170 * l_166;
const uint32 l_172 = l_171 + l_167;
const uint32 l_173 = l_172 * l_9;
const uint32 l_174 = l_173 + l_mut_97;
const uint32 l_175 = l_174 * l_10;
const uint32 l_176 = l_175 + l_168;
l_mut_109 = l_176;
} else {
const uint32 l_177 = l_mut_72 * l_2;
const uint32 l_178 = l_177 + l_16;
const uint32 l_179 = l_178 * l_9;
const uint32 l_180 = l_179 + l_mut_97;
const uint32 l_181 = l_180 * l_3;
const uint32 l_182 = l_181 + l_24;
l_mut_109 = l_182;
}
l_mut_122 = l_mut_109;
}
const __hip_bfloat16 l_183 = buffer_1[l_mut_122];
const float l_184 = float(l_183);
const float l_185 = l_mut_38 * l_184;
l_mut_102 = l_mut_102 + l_185;
}
const bool l_186 = l_25 < l_3;
if (l_186) {
const bool l_187 = l_8 == uint32(0);
if (l_187) {
const uint32 l_188 = l_16 * l_4;
const uint32 l_189 = l_188 + l_96;
const uint32 l_190 = l_189 * l_3;
const uint32 l_191 = l_190 + l_25;
l_mut_122 = l_191;
} else {
const bool l_192 = l_8 == uint32(1);
if (l_192) {
const uint32 l_193 = l_3 / l_10;
const uint32 l_194 = l_25 / l_10;
const uint32 l_195 = l_25 % l_10;
const uint32 l_196 = l_mut_72 * l_2;
const uint32 l_197 = l_196 + l_16;
const uint32 l_198 = l_197 * l_193;
const uint32 l_199 = l_198 + l_194;
const uint32 l_200 = l_199 * l_9;
const uint32 l_201 = l_200 + l_mut_97;
const uint32 l_202 = l_201 * l_10;
const uint32 l_203 = l_202 + l_195;
l_mut_109 = l_203;
} else {
const uint32 l_204 = l_mut_72 * l_2;
const uint32 l_205 = l_204 + l_16;
const uint32 l_206 = l_205 * l_9;
const uint32 l_207 = l_206 + l_mut_97;
const uint32 l_208 = l_207 * l_3;
const uint32 l_209 = l_208 + l_25;
l_mut_109 = l_209;
}
l_mut_122 = l_mut_109;
}
const __hip_bfloat16 l_210 = buffer_1[l_mut_122];
const float l_211 = float(l_210);
const float l_212 = l_mut_44 * l_211;
l_mut_102 = l_mut_102 + l_212;
}
auto plane_l_213 = [&]() -> float {
    float acc = l_mut_102;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_213 = plane_l_213();
const uint32 l_214 = threadIdxGlobal % warpSize;
const bool l_215 = l_214 == uint32(0);
if (l_215) {
const uint32 l_216 = threadIdxGlobal / warpSize;
const uint32 l_217 = l_216 * uint32(8);
const uint32 l_218 = l_217 + l_mut_95;
shared_memory_58[l_218] = l_213;
}
}
__syncthreads();

l_mut_102 = float(-3.3999999521443642e38);

for (uint32 l_mut_219 = uint32(0); l_mut_219 < l_93; ++l_mut_219) {
l_mut_220 = float(0.0);

for (uint32 l_mut_221 = uint32(0); l_mut_221 < l_14; ++l_mut_221) {
const uint32 l_222 = l_mut_221 * uint32(8);
const uint32 l_223 = l_222 + l_mut_219;
const float l_224 = shared_memory_58[l_223];
l_mut_220 = l_mut_220 + l_224;
}
const bool l_225 = l_mut_220 > l_mut_102;
if (l_225) {
l_mut_102 = l_mut_220;
}
}
l_mut_220 = l_mut_102;
const bool l_226 = l_mut_54 > l_mut_220;
if (l_226) {
l_mut_220 = l_mut_54;
}
l_mut_102 = float(0.0);
const bool l_227 = l_mut_54 > float(-3.0000000054977558e38);
if (l_227) {
const float l_228 = l_mut_54 - l_mut_220;
const float l_229 = exp(l_228);
l_mut_102 = l_229;
}
l_mut_55 = l_mut_55 * l_mut_102;
l_mut_50 = l_mut_50 * l_mut_102;
l_mut_51 = l_mut_51 * l_mut_102;
l_mut_52 = l_mut_52 * l_mut_102;
l_mut_53 = l_mut_53 * l_mut_102;

for (uint32 l_mut_230 = uint32(0); l_mut_230 < l_93; ++l_mut_230) {
l_mut_102 = float(0.0);

for (uint32 l_mut_231 = uint32(0); l_mut_231 < l_14; ++l_mut_231) {
const uint32 l_232 = l_mut_231 * uint32(8);
const uint32 l_233 = l_232 + l_mut_230;
const float l_234 = shared_memory_58[l_233];
l_mut_102 = l_mut_102 + l_234;
}
const float l_235 = l_mut_102 - l_mut_220;
const float l_236 = exp(l_235);
l_mut_55 = l_mut_55 + l_236;
const uint32 l_237 = shared_memory_56[l_mut_230];
l_mut_122 = uint32(0);
l_mut_109 = uint32(0);
const bool l_238 = l_8 != uint32(0);
if (l_238) {
const uint32 l_239 = l_237 / l_9;
const uint32 l_240 = buffer_4[l_239];
l_mut_122 = l_240;
const uint32 l_241 = l_237 % l_9;
l_mut_109 = l_241;
}
const bool l_242 = threadIdxGlobal < l_3;
if (l_242) {
const bool l_243 = l_8 == uint32(0);
if (l_243) {
const uint32 l_244 = l_16 * l_4;
const uint32 l_245 = l_244 + l_237;
const uint32 l_246 = l_245 * l_3;
const uint32 l_247 = l_246 + threadIdxGlobal;
l_mut_97 = l_247;
} else {
const bool l_248 = l_8 == uint32(1);
if (l_248) {
const uint32 l_249 = l_mut_122 * l_2;
const uint32 l_250 = l_249 + l_16;
const uint32 l_251 = l_250 * l_3;
const uint32 l_252 = l_251 + threadIdxGlobal;
const uint32 l_253 = l_252 * l_9;
const uint32 l_254 = l_253 + l_mut_109;
l_mut_72 = l_254;
} else {
const uint32 l_255 = l_mut_122 * l_2;
const uint32 l_256 = l_255 + l_16;
const uint32 l_257 = l_256 * l_9;
const uint32 l_258 = l_257 + l_mut_109;
const uint32 l_259 = l_258 * l_3;
const uint32 l_260 = l_259 + threadIdxGlobal;
l_mut_72 = l_260;
}
l_mut_97 = l_mut_72;
}
const __hip_bfloat16 l_261 = buffer_2[l_mut_97];
const float l_262 = float(l_261);
const float l_263 = l_236 * l_262;
l_mut_50 = l_mut_50 + l_263;
}
const bool l_264 = l_23 < l_3;
if (l_264) {
const bool l_265 = l_8 == uint32(0);
if (l_265) {
const uint32 l_266 = l_16 * l_4;
const uint32 l_267 = l_266 + l_237;
const uint32 l_268 = l_267 * l_3;
const uint32 l_269 = l_268 + l_23;
l_mut_97 = l_269;
} else {
const bool l_270 = l_8 == uint32(1);
if (l_270) {
const uint32 l_271 = l_mut_122 * l_2;
const uint32 l_272 = l_271 + l_16;
const uint32 l_273 = l_272 * l_3;
const uint32 l_274 = l_273 + l_23;
const uint32 l_275 = l_274 * l_9;
const uint32 l_276 = l_275 + l_mut_109;
l_mut_72 = l_276;
} else {
const uint32 l_277 = l_mut_122 * l_2;
const uint32 l_278 = l_277 + l_16;
const uint32 l_279 = l_278 * l_9;
const uint32 l_280 = l_279 + l_mut_109;
const uint32 l_281 = l_280 * l_3;
const uint32 l_282 = l_281 + l_23;
l_mut_72 = l_282;
}
l_mut_97 = l_mut_72;
}
const __hip_bfloat16 l_283 = buffer_2[l_mut_97];
const float l_284 = float(l_283);
const float l_285 = l_236 * l_284;
l_mut_51 = l_mut_51 + l_285;
}
const bool l_286 = l_24 < l_3;
if (l_286) {
const bool l_287 = l_8 == uint32(0);
if (l_287) {
const uint32 l_288 = l_16 * l_4;
const uint32 l_289 = l_288 + l_237;
const uint32 l_290 = l_289 * l_3;
const uint32 l_291 = l_290 + l_24;
l_mut_97 = l_291;
} else {
const bool l_292 = l_8 == uint32(1);
if (l_292) {
const uint32 l_293 = l_mut_122 * l_2;
const uint32 l_294 = l_293 + l_16;
const uint32 l_295 = l_294 * l_3;
const uint32 l_296 = l_295 + l_24;
const uint32 l_297 = l_296 * l_9;
const uint32 l_298 = l_297 + l_mut_109;
l_mut_72 = l_298;
} else {
const uint32 l_299 = l_mut_122 * l_2;
const uint32 l_300 = l_299 + l_16;
const uint32 l_301 = l_300 * l_9;
const uint32 l_302 = l_301 + l_mut_109;
const uint32 l_303 = l_302 * l_3;
const uint32 l_304 = l_303 + l_24;
l_mut_72 = l_304;
}
l_mut_97 = l_mut_72;
}
const __hip_bfloat16 l_305 = buffer_2[l_mut_97];
const float l_306 = float(l_305);
const float l_307 = l_236 * l_306;
l_mut_52 = l_mut_52 + l_307;
}
const bool l_308 = l_25 < l_3;
if (l_308) {
const bool l_309 = l_8 == uint32(0);
if (l_309) {
const uint32 l_310 = l_16 * l_4;
const uint32 l_311 = l_310 + l_237;
const uint32 l_312 = l_311 * l_3;
const uint32 l_313 = l_312 + l_25;
l_mut_97 = l_313;
} else {
const bool l_314 = l_8 == uint32(1);
if (l_314) {
const uint32 l_315 = l_mut_122 * l_2;
const uint32 l_316 = l_315 + l_16;
const uint32 l_317 = l_316 * l_3;
const uint32 l_318 = l_317 + l_25;
const uint32 l_319 = l_318 * l_9;
const uint32 l_320 = l_319 + l_mut_109;
l_mut_72 = l_320;
} else {
const uint32 l_321 = l_mut_122 * l_2;
const uint32 l_322 = l_321 + l_16;
const uint32 l_323 = l_322 * l_9;
const uint32 l_324 = l_323 + l_mut_109;
const uint32 l_325 = l_324 * l_3;
const uint32 l_326 = l_325 + l_25;
l_mut_72 = l_326;
}
l_mut_97 = l_mut_72;
}
const __hip_bfloat16 l_327 = buffer_2[l_mut_97];
const float l_328 = float(l_327);
const float l_329 = l_236 * l_328;
l_mut_53 = l_mut_53 + l_329;
}
}
l_mut_54 = l_mut_220;
__syncthreads();

}
}
l_mut_220 = float(0.0);
const bool l_330 = l_mut_55 > float(0.0);
if (l_330) {
const float l_331 = float(1.0) / l_mut_55;
l_mut_220 = l_331;
}
const bool l_332 = threadIdxGlobal < l_3;
if (l_332) {
const uint32 l_333 = l_22 + threadIdxGlobal;
const float l_334 = l_mut_50 * l_mut_220;
const __hip_bfloat16 l_335 = __hip_bfloat16(l_334);
buffer_5[l_333] = l_335;
}
const bool l_336 = l_23 < l_3;
if (l_336) {
const uint32 l_337 = l_22 + l_23;
const float l_338 = l_mut_51 * l_mut_220;
const __hip_bfloat16 l_339 = __hip_bfloat16(l_338);
buffer_5[l_337] = l_339;
}
const bool l_340 = l_24 < l_3;
if (l_340) {
const uint32 l_341 = l_22 + l_24;
const float l_342 = l_mut_52 * l_mut_220;
const __hip_bfloat16 l_343 = __hip_bfloat16(l_342);
buffer_5[l_341] = l_343;
}
const bool l_344 = l_25 < l_3;
if (l_344) {
const uint32 l_345 = l_22 + l_25;
const float l_346 = l_mut_53 * l_mut_220;
const __hip_bfloat16 l_347 = __hip_bfloat16(l_346);
buffer_5[l_345] = l_347;
}

}
