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
    uint32 static_meta[22];
};


extern "C" __global__ void __launch_bounds__(128) moe_afq_gate_up_silu_f_(
    const __hip_bfloat16* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const __hip_bfloat16* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, const __hip_bfloat16* __restrict__ buffer_5, const __hip_bfloat16* __restrict__ buffer_6, const uint32* __restrict__ buffer_7, const uint32* __restrict__ buffer_8, __hip_bfloat16* buffer_9, const uint32* __restrict__ buffer_10, const info_st* __restrict__ info_ptr
) {
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 512, 2048 bytes
float *shared_memory_11 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
uint32 l_mut_16;
float l_mut_57;
float l_mut_58;
float l_mut_59;
float l_mut_60;
float l_mut_61;
float l_mut_62;
float l_mut_63;
float l_mut_64;
float l_mut_78;
float l_mut_79;
float l_mut_80;
float l_mut_81;
float l_mut_82;
float l_mut_83;
float l_mut_84;
float l_mut_85;
float l_mut_86;
float l_mut_87;
float l_mut_88;
float l_mut_89;
uint32 l_mut_104;
const uint32 l_0 = threadIdx.x / uint32(32);
const uint32 l_1 = threadIdx.x % uint32(32);
const uint32 l_2 = buffer_10[uint32(1)];
const uint32 l_3 = buffer_10[uint32(2)];
const uint32 l_4 = buffer_10[uint32(3)];
const uint32 l_5 = buffer_10[uint32(4)];
const uint32 l_6 = buffer_10[uint32(5)];
const uint32 l_7 = buffer_10[uint32(6)];
const uint32 l_8 = buffer_7[blockIdx.y];
const uint32 l_9 = blockIdx.y + uint32(1);
const uint32 l_10 = buffer_7[l_9];
const bool l_12 = l_8 < l_10;
if (l_12) {
const uint32 l_13 = blockIdx.x * uint32(4);
const uint32 l_14 = l_13 + l_0;
const bool l_15 = l_14 < l_2;
if (l_15) {
l_mut_16 = l_14;
} else {
const uint32 l_17 = l_2 - uint32(1);
l_mut_16 = l_17;
}
const uint32 l_18 = l_3 * l_6;
const uint32 l_19 = l_18 / uint32(32);
const uint32 l_20 = l_3 / l_5;
const uint32 l_21 = blockIdx.y * l_2;
const uint32 l_22 = l_21 + l_mut_16;
const uint32 l_23 = l_22 * l_19;
const uint32 l_24 = blockIdx.y * l_2;
const uint32 l_25 = l_24 + l_mut_16;
const uint32 l_26 = l_25 * l_20;
const uint32 l_27 = l_5 / uint32(32);
l_mut_16 = l_8;
while (true) {
const uint32 l_28 = l_mut_16 + uint32(4);
const bool l_29 = l_28 <= l_10;
const bool l_30 = !l_29;
if (l_30) {
break;}
const uint32 l_31 = l_mut_16 * uint32(2);
const uint32 l_32 = buffer_8[l_31];
const uint32 l_33 = l_mut_16 * uint32(2);
const uint32 l_34 = l_33 + uint32(1);
const uint32 l_35 = buffer_8[l_34];
const uint32 l_36 = l_mut_16 + uint32(1);
const uint32 l_37 = l_36 * uint32(2);
const uint32 l_38 = buffer_8[l_37];
const uint32 l_39 = l_mut_16 + uint32(1);
const uint32 l_40 = l_39 * uint32(2);
const uint32 l_41 = l_40 + uint32(1);
const uint32 l_42 = buffer_8[l_41];
const uint32 l_43 = l_mut_16 + uint32(2);
const uint32 l_44 = l_43 * uint32(2);
const uint32 l_45 = buffer_8[l_44];
const uint32 l_46 = l_mut_16 + uint32(2);
const uint32 l_47 = l_46 * uint32(2);
const uint32 l_48 = l_47 + uint32(1);
const uint32 l_49 = buffer_8[l_48];
const uint32 l_50 = l_mut_16 + uint32(3);
const uint32 l_51 = l_50 * uint32(2);
const uint32 l_52 = buffer_8[l_51];
const uint32 l_53 = l_mut_16 + uint32(3);
const uint32 l_54 = l_53 * uint32(2);
const uint32 l_55 = l_54 + uint32(1);
const uint32 l_56 = buffer_8[l_55];
l_mut_57 = float(0.0);
l_mut_58 = float(0.0);
l_mut_59 = float(0.0);
l_mut_60 = float(0.0);
l_mut_61 = float(0.0);
l_mut_62 = float(0.0);
l_mut_63 = float(0.0);
l_mut_64 = float(0.0);

for (uint32 l_mut_65 = uint32(0); l_mut_65 < l_20; ++l_mut_65) {
const uint32 l_66 = l_26 + l_mut_65;
const __hip_bfloat16 l_67 = buffer_2[l_66];
const float l_68 = float(l_67);
const uint32 l_69 = l_26 + l_mut_65;
const __hip_bfloat16 l_70 = buffer_3[l_69];
const float l_71 = float(l_70);
const uint32 l_72 = l_26 + l_mut_65;
const __hip_bfloat16 l_73 = buffer_5[l_72];
const float l_74 = float(l_73);
const uint32 l_75 = l_26 + l_mut_65;
const __hip_bfloat16 l_76 = buffer_6[l_75];
const float l_77 = float(l_76);
l_mut_78 = float(0.0);
l_mut_79 = float(0.0);
l_mut_80 = float(0.0);
l_mut_81 = float(0.0);
l_mut_82 = float(0.0);
l_mut_83 = float(0.0);
l_mut_84 = float(0.0);
l_mut_85 = float(0.0);
l_mut_86 = float(0.0);
l_mut_87 = float(0.0);
l_mut_88 = float(0.0);
l_mut_89 = float(0.0);
const uint32 l_90 = l_mut_65 * l_5;

for (uint32 l_mut_91 = uint32(0); l_mut_91 < l_27; ++l_mut_91) {
const uint32 l_92 = l_mut_91 * uint32(32);
const uint32 l_93 = l_90 + l_92;
const uint32 l_94 = l_93 + l_1;
const uint32 l_95 = l_94 * l_6;
const uint32 l_96 = l_95 / uint32(32);
const uint32 l_97 = l_95 % uint32(32);
const uint32 l_98 = uint32(1) << l_6;
const uint32 l_99 = l_98 - uint32(1);
const uint32 l_100 = l_23 + l_96;
const uint32 l_101 = buffer_1[l_100];
const uint32 l_102 = l_101 >> l_97;
const uint32 l_103 = l_102 & l_99;
l_mut_104 = l_103;
const uint32 l_105 = l_97 + l_6;
const bool l_106 = l_105 > uint32(32);
if (l_106) {
const uint32 l_107 = l_23 + l_96;
const uint32 l_108 = l_107 + uint32(1);
const uint32 l_109 = buffer_1[l_108];
const uint32 l_110 = uint32(32) - l_97;
const uint32 l_111 = l_109 << l_110;
const uint32 l_112 = l_111 & l_99;
l_mut_104 = l_mut_104 | l_112;
}
const float l_113 = float(l_mut_104);
const uint32 l_114 = l_94 * l_6;
const uint32 l_115 = l_114 / uint32(32);
const uint32 l_116 = l_114 % uint32(32);
const uint32 l_117 = uint32(1) << l_6;
const uint32 l_118 = l_117 - uint32(1);
const uint32 l_119 = l_23 + l_115;
const uint32 l_120 = buffer_4[l_119];
const uint32 l_121 = l_120 >> l_116;
const uint32 l_122 = l_121 & l_118;
l_mut_104 = l_122;
const uint32 l_123 = l_116 + l_6;
const bool l_124 = l_123 > uint32(32);
if (l_124) {
const uint32 l_125 = l_23 + l_115;
const uint32 l_126 = l_125 + uint32(1);
const uint32 l_127 = buffer_4[l_126];
const uint32 l_128 = uint32(32) - l_116;
const uint32 l_129 = l_127 << l_128;
const uint32 l_130 = l_129 & l_118;
l_mut_104 = l_mut_104 | l_130;
}
const float l_131 = float(l_mut_104);
const uint32 l_132 = l_35 * l_3;
const uint32 l_133 = l_132 + l_94;
const __hip_bfloat16 l_134 = buffer_0[l_133];
const float l_135 = float(l_134);
const uint32 l_136 = l_42 * l_3;
const uint32 l_137 = l_136 + l_94;
const __hip_bfloat16 l_138 = buffer_0[l_137];
const float l_139 = float(l_138);
const uint32 l_140 = l_49 * l_3;
const uint32 l_141 = l_140 + l_94;
const __hip_bfloat16 l_142 = buffer_0[l_141];
const float l_143 = float(l_142);
const uint32 l_144 = l_56 * l_3;
const uint32 l_145 = l_144 + l_94;
const __hip_bfloat16 l_146 = buffer_0[l_145];
const float l_147 = float(l_146);
const float l_148 = l_113 * l_135;
l_mut_78 = l_mut_78 + l_148;
const float l_149 = l_113 * l_139;
l_mut_79 = l_mut_79 + l_149;
const float l_150 = l_113 * l_143;
l_mut_80 = l_mut_80 + l_150;
const float l_151 = l_113 * l_147;
l_mut_81 = l_mut_81 + l_151;
const float l_152 = l_131 * l_135;
l_mut_82 = l_mut_82 + l_152;
const float l_153 = l_131 * l_139;
l_mut_83 = l_mut_83 + l_153;
const float l_154 = l_131 * l_143;
l_mut_84 = l_mut_84 + l_154;
const float l_155 = l_131 * l_147;
l_mut_85 = l_mut_85 + l_155;
l_mut_86 = l_mut_86 + l_135;
l_mut_87 = l_mut_87 + l_139;
l_mut_88 = l_mut_88 + l_143;
l_mut_89 = l_mut_89 + l_147;
}
const float l_156 = l_68 * l_mut_78;
const float l_157 = l_71 * l_mut_86;
const float l_158 = l_156 + l_157;
l_mut_57 = l_mut_57 + l_158;
const float l_159 = l_68 * l_mut_79;
const float l_160 = l_71 * l_mut_87;
const float l_161 = l_159 + l_160;
l_mut_58 = l_mut_58 + l_161;
const float l_162 = l_68 * l_mut_80;
const float l_163 = l_71 * l_mut_88;
const float l_164 = l_162 + l_163;
l_mut_59 = l_mut_59 + l_164;
const float l_165 = l_68 * l_mut_81;
const float l_166 = l_71 * l_mut_89;
const float l_167 = l_165 + l_166;
l_mut_60 = l_mut_60 + l_167;
const float l_168 = l_74 * l_mut_82;
const float l_169 = l_77 * l_mut_86;
const float l_170 = l_168 + l_169;
l_mut_61 = l_mut_61 + l_170;
const float l_171 = l_74 * l_mut_83;
const float l_172 = l_77 * l_mut_87;
const float l_173 = l_171 + l_172;
l_mut_62 = l_mut_62 + l_173;
const float l_174 = l_74 * l_mut_84;
const float l_175 = l_77 * l_mut_88;
const float l_176 = l_174 + l_175;
l_mut_63 = l_mut_63 + l_176;
const float l_177 = l_74 * l_mut_85;
const float l_178 = l_77 * l_mut_89;
const float l_179 = l_177 + l_178;
l_mut_64 = l_mut_64 + l_179;
}
const uint32 l_180 = l_0 * uint32(32);
const uint32 l_181 = l_0 * uint32(32);
const uint32 l_182 = l_181 + l_1;
shared_memory_11[l_182] = l_mut_57;
const uint32 l_183 = uint32(128) + l_181;
const uint32 l_184 = l_183 + l_1;
shared_memory_11[l_184] = l_mut_58;
const uint32 l_185 = uint32(256) + l_181;
const uint32 l_186 = l_185 + l_1;
shared_memory_11[l_186] = l_mut_59;
const uint32 l_187 = uint32(384) + l_181;
const uint32 l_188 = l_187 + l_1;
shared_memory_11[l_188] = l_mut_60;
__syncthreads();

const bool l_189 = l_1 < uint32(16);
if (l_189) {
const uint32 l_190 = l_181 + l_1;
const uint32 l_191 = l_181 + l_1;
const uint32 l_192 = l_191 + uint32(16);
const float l_193 = shared_memory_11[l_192];
const float l_194 = shared_memory_11[l_190];
const float l_195 = l_194 + l_193;
shared_memory_11[l_190] = l_195;
const uint32 l_196 = uint32(128) + l_181;
const uint32 l_197 = l_196 + l_1;
const uint32 l_198 = uint32(128) + l_181;
const uint32 l_199 = l_198 + l_1;
const uint32 l_200 = l_199 + uint32(16);
const float l_201 = shared_memory_11[l_200];
const float l_202 = shared_memory_11[l_197];
const float l_203 = l_202 + l_201;
shared_memory_11[l_197] = l_203;
const uint32 l_204 = uint32(256) + l_181;
const uint32 l_205 = l_204 + l_1;
const uint32 l_206 = uint32(256) + l_181;
const uint32 l_207 = l_206 + l_1;
const uint32 l_208 = l_207 + uint32(16);
const float l_209 = shared_memory_11[l_208];
const float l_210 = shared_memory_11[l_205];
const float l_211 = l_210 + l_209;
shared_memory_11[l_205] = l_211;
const uint32 l_212 = uint32(384) + l_181;
const uint32 l_213 = l_212 + l_1;
const uint32 l_214 = uint32(384) + l_181;
const uint32 l_215 = l_214 + l_1;
const uint32 l_216 = l_215 + uint32(16);
const float l_217 = shared_memory_11[l_216];
const float l_218 = shared_memory_11[l_213];
const float l_219 = l_218 + l_217;
shared_memory_11[l_213] = l_219;
}
__syncthreads();

const bool l_220 = l_1 < uint32(8);
if (l_220) {
const uint32 l_221 = l_181 + l_1;
const uint32 l_222 = l_181 + l_1;
const uint32 l_223 = l_222 + uint32(8);
const float l_224 = shared_memory_11[l_223];
const float l_225 = shared_memory_11[l_221];
const float l_226 = l_225 + l_224;
shared_memory_11[l_221] = l_226;
const uint32 l_227 = uint32(128) + l_181;
const uint32 l_228 = l_227 + l_1;
const uint32 l_229 = uint32(128) + l_181;
const uint32 l_230 = l_229 + l_1;
const uint32 l_231 = l_230 + uint32(8);
const float l_232 = shared_memory_11[l_231];
const float l_233 = shared_memory_11[l_228];
const float l_234 = l_233 + l_232;
shared_memory_11[l_228] = l_234;
const uint32 l_235 = uint32(256) + l_181;
const uint32 l_236 = l_235 + l_1;
const uint32 l_237 = uint32(256) + l_181;
const uint32 l_238 = l_237 + l_1;
const uint32 l_239 = l_238 + uint32(8);
const float l_240 = shared_memory_11[l_239];
const float l_241 = shared_memory_11[l_236];
const float l_242 = l_241 + l_240;
shared_memory_11[l_236] = l_242;
const uint32 l_243 = uint32(384) + l_181;
const uint32 l_244 = l_243 + l_1;
const uint32 l_245 = uint32(384) + l_181;
const uint32 l_246 = l_245 + l_1;
const uint32 l_247 = l_246 + uint32(8);
const float l_248 = shared_memory_11[l_247];
const float l_249 = shared_memory_11[l_244];
const float l_250 = l_249 + l_248;
shared_memory_11[l_244] = l_250;
}
__syncthreads();

const bool l_251 = l_1 < uint32(4);
if (l_251) {
const uint32 l_252 = l_181 + l_1;
const uint32 l_253 = l_181 + l_1;
const uint32 l_254 = l_253 + uint32(4);
const float l_255 = shared_memory_11[l_254];
const float l_256 = shared_memory_11[l_252];
const float l_257 = l_256 + l_255;
shared_memory_11[l_252] = l_257;
const uint32 l_258 = uint32(128) + l_181;
const uint32 l_259 = l_258 + l_1;
const uint32 l_260 = uint32(128) + l_181;
const uint32 l_261 = l_260 + l_1;
const uint32 l_262 = l_261 + uint32(4);
const float l_263 = shared_memory_11[l_262];
const float l_264 = shared_memory_11[l_259];
const float l_265 = l_264 + l_263;
shared_memory_11[l_259] = l_265;
const uint32 l_266 = uint32(256) + l_181;
const uint32 l_267 = l_266 + l_1;
const uint32 l_268 = uint32(256) + l_181;
const uint32 l_269 = l_268 + l_1;
const uint32 l_270 = l_269 + uint32(4);
const float l_271 = shared_memory_11[l_270];
const float l_272 = shared_memory_11[l_267];
const float l_273 = l_272 + l_271;
shared_memory_11[l_267] = l_273;
const uint32 l_274 = uint32(384) + l_181;
const uint32 l_275 = l_274 + l_1;
const uint32 l_276 = uint32(384) + l_181;
const uint32 l_277 = l_276 + l_1;
const uint32 l_278 = l_277 + uint32(4);
const float l_279 = shared_memory_11[l_278];
const float l_280 = shared_memory_11[l_275];
const float l_281 = l_280 + l_279;
shared_memory_11[l_275] = l_281;
}
__syncthreads();

const bool l_282 = l_1 < uint32(2);
if (l_282) {
const uint32 l_283 = l_181 + l_1;
const uint32 l_284 = l_181 + l_1;
const uint32 l_285 = l_284 + uint32(2);
const float l_286 = shared_memory_11[l_285];
const float l_287 = shared_memory_11[l_283];
const float l_288 = l_287 + l_286;
shared_memory_11[l_283] = l_288;
const uint32 l_289 = uint32(128) + l_181;
const uint32 l_290 = l_289 + l_1;
const uint32 l_291 = uint32(128) + l_181;
const uint32 l_292 = l_291 + l_1;
const uint32 l_293 = l_292 + uint32(2);
const float l_294 = shared_memory_11[l_293];
const float l_295 = shared_memory_11[l_290];
const float l_296 = l_295 + l_294;
shared_memory_11[l_290] = l_296;
const uint32 l_297 = uint32(256) + l_181;
const uint32 l_298 = l_297 + l_1;
const uint32 l_299 = uint32(256) + l_181;
const uint32 l_300 = l_299 + l_1;
const uint32 l_301 = l_300 + uint32(2);
const float l_302 = shared_memory_11[l_301];
const float l_303 = shared_memory_11[l_298];
const float l_304 = l_303 + l_302;
shared_memory_11[l_298] = l_304;
const uint32 l_305 = uint32(384) + l_181;
const uint32 l_306 = l_305 + l_1;
const uint32 l_307 = uint32(384) + l_181;
const uint32 l_308 = l_307 + l_1;
const uint32 l_309 = l_308 + uint32(2);
const float l_310 = shared_memory_11[l_309];
const float l_311 = shared_memory_11[l_306];
const float l_312 = l_311 + l_310;
shared_memory_11[l_306] = l_312;
}
__syncthreads();

const bool l_313 = l_1 < uint32(1);
if (l_313) {
const uint32 l_314 = l_181 + uint32(1);
const float l_315 = shared_memory_11[l_314];
const float l_316 = shared_memory_11[l_181];
const float l_317 = l_316 + l_315;
shared_memory_11[l_181] = l_317;
const uint32 l_318 = uint32(128) + l_181;
const uint32 l_319 = uint32(128) + l_181;
const uint32 l_320 = l_319 + uint32(1);
const float l_321 = shared_memory_11[l_320];
const float l_322 = shared_memory_11[l_318];
const float l_323 = l_322 + l_321;
shared_memory_11[l_318] = l_323;
const uint32 l_324 = uint32(256) + l_181;
const uint32 l_325 = uint32(256) + l_181;
const uint32 l_326 = l_325 + uint32(1);
const float l_327 = shared_memory_11[l_326];
const float l_328 = shared_memory_11[l_324];
const float l_329 = l_328 + l_327;
shared_memory_11[l_324] = l_329;
const uint32 l_330 = uint32(384) + l_181;
const uint32 l_331 = uint32(384) + l_181;
const uint32 l_332 = l_331 + uint32(1);
const float l_333 = shared_memory_11[l_332];
const float l_334 = shared_memory_11[l_330];
const float l_335 = l_334 + l_333;
shared_memory_11[l_330] = l_335;
}
__syncthreads();

const float l_336 = shared_memory_11[l_180];
const uint32 l_337 = uint32(128) + l_180;
const float l_338 = shared_memory_11[l_337];
const uint32 l_339 = uint32(256) + l_180;
const float l_340 = shared_memory_11[l_339];
const uint32 l_341 = uint32(384) + l_180;
const float l_342 = shared_memory_11[l_341];
__syncthreads();

const uint32 l_343 = l_0 * uint32(32);
const uint32 l_344 = l_343 + l_1;
shared_memory_11[l_344] = l_mut_61;
const uint32 l_345 = uint32(128) + l_343;
const uint32 l_346 = l_345 + l_1;
shared_memory_11[l_346] = l_mut_62;
const uint32 l_347 = uint32(256) + l_343;
const uint32 l_348 = l_347 + l_1;
shared_memory_11[l_348] = l_mut_63;
const uint32 l_349 = uint32(384) + l_343;
const uint32 l_350 = l_349 + l_1;
shared_memory_11[l_350] = l_mut_64;
__syncthreads();

const bool l_351 = l_1 < uint32(16);
if (l_351) {
const uint32 l_352 = l_343 + l_1;
const uint32 l_353 = l_343 + l_1;
const uint32 l_354 = l_353 + uint32(16);
const float l_355 = shared_memory_11[l_354];
const float l_356 = shared_memory_11[l_352];
const float l_357 = l_356 + l_355;
shared_memory_11[l_352] = l_357;
const uint32 l_358 = uint32(128) + l_343;
const uint32 l_359 = l_358 + l_1;
const uint32 l_360 = uint32(128) + l_343;
const uint32 l_361 = l_360 + l_1;
const uint32 l_362 = l_361 + uint32(16);
const float l_363 = shared_memory_11[l_362];
const float l_364 = shared_memory_11[l_359];
const float l_365 = l_364 + l_363;
shared_memory_11[l_359] = l_365;
const uint32 l_366 = uint32(256) + l_343;
const uint32 l_367 = l_366 + l_1;
const uint32 l_368 = uint32(256) + l_343;
const uint32 l_369 = l_368 + l_1;
const uint32 l_370 = l_369 + uint32(16);
const float l_371 = shared_memory_11[l_370];
const float l_372 = shared_memory_11[l_367];
const float l_373 = l_372 + l_371;
shared_memory_11[l_367] = l_373;
const uint32 l_374 = uint32(384) + l_343;
const uint32 l_375 = l_374 + l_1;
const uint32 l_376 = uint32(384) + l_343;
const uint32 l_377 = l_376 + l_1;
const uint32 l_378 = l_377 + uint32(16);
const float l_379 = shared_memory_11[l_378];
const float l_380 = shared_memory_11[l_375];
const float l_381 = l_380 + l_379;
shared_memory_11[l_375] = l_381;
}
__syncthreads();

const bool l_382 = l_1 < uint32(8);
if (l_382) {
const uint32 l_383 = l_343 + l_1;
const uint32 l_384 = l_343 + l_1;
const uint32 l_385 = l_384 + uint32(8);
const float l_386 = shared_memory_11[l_385];
const float l_387 = shared_memory_11[l_383];
const float l_388 = l_387 + l_386;
shared_memory_11[l_383] = l_388;
const uint32 l_389 = uint32(128) + l_343;
const uint32 l_390 = l_389 + l_1;
const uint32 l_391 = uint32(128) + l_343;
const uint32 l_392 = l_391 + l_1;
const uint32 l_393 = l_392 + uint32(8);
const float l_394 = shared_memory_11[l_393];
const float l_395 = shared_memory_11[l_390];
const float l_396 = l_395 + l_394;
shared_memory_11[l_390] = l_396;
const uint32 l_397 = uint32(256) + l_343;
const uint32 l_398 = l_397 + l_1;
const uint32 l_399 = uint32(256) + l_343;
const uint32 l_400 = l_399 + l_1;
const uint32 l_401 = l_400 + uint32(8);
const float l_402 = shared_memory_11[l_401];
const float l_403 = shared_memory_11[l_398];
const float l_404 = l_403 + l_402;
shared_memory_11[l_398] = l_404;
const uint32 l_405 = uint32(384) + l_343;
const uint32 l_406 = l_405 + l_1;
const uint32 l_407 = uint32(384) + l_343;
const uint32 l_408 = l_407 + l_1;
const uint32 l_409 = l_408 + uint32(8);
const float l_410 = shared_memory_11[l_409];
const float l_411 = shared_memory_11[l_406];
const float l_412 = l_411 + l_410;
shared_memory_11[l_406] = l_412;
}
__syncthreads();

const bool l_413 = l_1 < uint32(4);
if (l_413) {
const uint32 l_414 = l_343 + l_1;
const uint32 l_415 = l_343 + l_1;
const uint32 l_416 = l_415 + uint32(4);
const float l_417 = shared_memory_11[l_416];
const float l_418 = shared_memory_11[l_414];
const float l_419 = l_418 + l_417;
shared_memory_11[l_414] = l_419;
const uint32 l_420 = uint32(128) + l_343;
const uint32 l_421 = l_420 + l_1;
const uint32 l_422 = uint32(128) + l_343;
const uint32 l_423 = l_422 + l_1;
const uint32 l_424 = l_423 + uint32(4);
const float l_425 = shared_memory_11[l_424];
const float l_426 = shared_memory_11[l_421];
const float l_427 = l_426 + l_425;
shared_memory_11[l_421] = l_427;
const uint32 l_428 = uint32(256) + l_343;
const uint32 l_429 = l_428 + l_1;
const uint32 l_430 = uint32(256) + l_343;
const uint32 l_431 = l_430 + l_1;
const uint32 l_432 = l_431 + uint32(4);
const float l_433 = shared_memory_11[l_432];
const float l_434 = shared_memory_11[l_429];
const float l_435 = l_434 + l_433;
shared_memory_11[l_429] = l_435;
const uint32 l_436 = uint32(384) + l_343;
const uint32 l_437 = l_436 + l_1;
const uint32 l_438 = uint32(384) + l_343;
const uint32 l_439 = l_438 + l_1;
const uint32 l_440 = l_439 + uint32(4);
const float l_441 = shared_memory_11[l_440];
const float l_442 = shared_memory_11[l_437];
const float l_443 = l_442 + l_441;
shared_memory_11[l_437] = l_443;
}
__syncthreads();

const bool l_444 = l_1 < uint32(2);
if (l_444) {
const uint32 l_445 = l_343 + l_1;
const uint32 l_446 = l_343 + l_1;
const uint32 l_447 = l_446 + uint32(2);
const float l_448 = shared_memory_11[l_447];
const float l_449 = shared_memory_11[l_445];
const float l_450 = l_449 + l_448;
shared_memory_11[l_445] = l_450;
const uint32 l_451 = uint32(128) + l_343;
const uint32 l_452 = l_451 + l_1;
const uint32 l_453 = uint32(128) + l_343;
const uint32 l_454 = l_453 + l_1;
const uint32 l_455 = l_454 + uint32(2);
const float l_456 = shared_memory_11[l_455];
const float l_457 = shared_memory_11[l_452];
const float l_458 = l_457 + l_456;
shared_memory_11[l_452] = l_458;
const uint32 l_459 = uint32(256) + l_343;
const uint32 l_460 = l_459 + l_1;
const uint32 l_461 = uint32(256) + l_343;
const uint32 l_462 = l_461 + l_1;
const uint32 l_463 = l_462 + uint32(2);
const float l_464 = shared_memory_11[l_463];
const float l_465 = shared_memory_11[l_460];
const float l_466 = l_465 + l_464;
shared_memory_11[l_460] = l_466;
const uint32 l_467 = uint32(384) + l_343;
const uint32 l_468 = l_467 + l_1;
const uint32 l_469 = uint32(384) + l_343;
const uint32 l_470 = l_469 + l_1;
const uint32 l_471 = l_470 + uint32(2);
const float l_472 = shared_memory_11[l_471];
const float l_473 = shared_memory_11[l_468];
const float l_474 = l_473 + l_472;
shared_memory_11[l_468] = l_474;
}
__syncthreads();

const bool l_475 = l_1 < uint32(1);
if (l_475) {
const uint32 l_476 = l_343 + uint32(1);
const float l_477 = shared_memory_11[l_476];
const float l_478 = shared_memory_11[l_343];
const float l_479 = l_478 + l_477;
shared_memory_11[l_343] = l_479;
const uint32 l_480 = uint32(128) + l_343;
const uint32 l_481 = uint32(128) + l_343;
const uint32 l_482 = l_481 + uint32(1);
const float l_483 = shared_memory_11[l_482];
const float l_484 = shared_memory_11[l_480];
const float l_485 = l_484 + l_483;
shared_memory_11[l_480] = l_485;
const uint32 l_486 = uint32(256) + l_343;
const uint32 l_487 = uint32(256) + l_343;
const uint32 l_488 = l_487 + uint32(1);
const float l_489 = shared_memory_11[l_488];
const float l_490 = shared_memory_11[l_486];
const float l_491 = l_490 + l_489;
shared_memory_11[l_486] = l_491;
const uint32 l_492 = uint32(384) + l_343;
const uint32 l_493 = uint32(384) + l_343;
const uint32 l_494 = l_493 + uint32(1);
const float l_495 = shared_memory_11[l_494];
const float l_496 = shared_memory_11[l_492];
const float l_497 = l_496 + l_495;
shared_memory_11[l_492] = l_497;
}
__syncthreads();

const float l_498 = shared_memory_11[l_180];
const uint32 l_499 = uint32(128) + l_180;
const float l_500 = shared_memory_11[l_499];
const uint32 l_501 = uint32(256) + l_180;
const float l_502 = shared_memory_11[l_501];
const uint32 l_503 = uint32(384) + l_180;
const float l_504 = shared_memory_11[l_503];
__syncthreads();

const bool l_505 = l_1 == uint32(0);
const bool l_506 = l_14 < l_2;
const bool l_507 = l_505 && l_506;
if (l_507) {
const uint32 l_508 = l_35 * l_4;
const uint32 l_509 = l_508 + l_32;
const uint32 l_510 = l_509 * l_2;
const uint32 l_511 = l_510 + l_14;
l_mut_89 = float(0.0);
const bool l_512 = l_7 == uint32(0);
if (l_512) {
const float l_513 = -l_336;
const float l_514 = exp(l_513);
const float l_515 = float(1.0) + l_514;
const float l_516 = l_336 / l_515;
l_mut_89 = l_516;
} else {
const bool l_517 = l_7 == uint32(1);
if (l_517) {
const float l_518 = float(0.044714998453855515) * l_336;
const float l_519 = l_518 * l_336;
const float l_520 = l_519 * l_336;
const float l_521 = l_336 + l_520;
const float l_522 = float(0.7978845834732056) * l_521;
const float l_523 = float(0.5) * l_336;
const float l_524 = tanh(l_522);
const float l_525 = float(1.0) + l_524;
const float l_526 = l_523 * l_525;
l_mut_89 = l_526;
} else {
const bool l_527 = l_336 > float(0.0);
if (l_527) {
l_mut_89 = l_336;
}
}
}
const float l_528 = l_mut_89 * l_498;
const __hip_bfloat16 l_529 = __hip_bfloat16(l_528);
buffer_9[l_511] = l_529;
const uint32 l_530 = l_42 * l_4;
const uint32 l_531 = l_530 + l_38;
const uint32 l_532 = l_531 * l_2;
const uint32 l_533 = l_532 + l_14;
l_mut_89 = float(0.0);
const bool l_534 = l_7 == uint32(0);
if (l_534) {
const float l_535 = -l_338;
const float l_536 = exp(l_535);
const float l_537 = float(1.0) + l_536;
const float l_538 = l_338 / l_537;
l_mut_89 = l_538;
} else {
const bool l_539 = l_7 == uint32(1);
if (l_539) {
const float l_540 = float(0.044714998453855515) * l_338;
const float l_541 = l_540 * l_338;
const float l_542 = l_541 * l_338;
const float l_543 = l_338 + l_542;
const float l_544 = float(0.7978845834732056) * l_543;
const float l_545 = float(0.5) * l_338;
const float l_546 = tanh(l_544);
const float l_547 = float(1.0) + l_546;
const float l_548 = l_545 * l_547;
l_mut_89 = l_548;
} else {
const bool l_549 = l_338 > float(0.0);
if (l_549) {
l_mut_89 = l_338;
}
}
}
const float l_550 = l_mut_89 * l_500;
const __hip_bfloat16 l_551 = __hip_bfloat16(l_550);
buffer_9[l_533] = l_551;
const uint32 l_552 = l_49 * l_4;
const uint32 l_553 = l_552 + l_45;
const uint32 l_554 = l_553 * l_2;
const uint32 l_555 = l_554 + l_14;
l_mut_89 = float(0.0);
const bool l_556 = l_7 == uint32(0);
if (l_556) {
const float l_557 = -l_340;
const float l_558 = exp(l_557);
const float l_559 = float(1.0) + l_558;
const float l_560 = l_340 / l_559;
l_mut_89 = l_560;
} else {
const bool l_561 = l_7 == uint32(1);
if (l_561) {
const float l_562 = float(0.044714998453855515) * l_340;
const float l_563 = l_562 * l_340;
const float l_564 = l_563 * l_340;
const float l_565 = l_340 + l_564;
const float l_566 = float(0.7978845834732056) * l_565;
const float l_567 = float(0.5) * l_340;
const float l_568 = tanh(l_566);
const float l_569 = float(1.0) + l_568;
const float l_570 = l_567 * l_569;
l_mut_89 = l_570;
} else {
const bool l_571 = l_340 > float(0.0);
if (l_571) {
l_mut_89 = l_340;
}
}
}
const float l_572 = l_mut_89 * l_502;
const __hip_bfloat16 l_573 = __hip_bfloat16(l_572);
buffer_9[l_555] = l_573;
const uint32 l_574 = l_56 * l_4;
const uint32 l_575 = l_574 + l_52;
const uint32 l_576 = l_575 * l_2;
const uint32 l_577 = l_576 + l_14;
l_mut_89 = float(0.0);
const bool l_578 = l_7 == uint32(0);
if (l_578) {
const float l_579 = -l_342;
const float l_580 = exp(l_579);
const float l_581 = float(1.0) + l_580;
const float l_582 = l_342 / l_581;
l_mut_89 = l_582;
} else {
const bool l_583 = l_7 == uint32(1);
if (l_583) {
const float l_584 = float(0.044714998453855515) * l_342;
const float l_585 = l_584 * l_342;
const float l_586 = l_585 * l_342;
const float l_587 = l_342 + l_586;
const float l_588 = float(0.7978845834732056) * l_587;
const float l_589 = float(0.5) * l_342;
const float l_590 = tanh(l_588);
const float l_591 = float(1.0) + l_590;
const float l_592 = l_589 * l_591;
l_mut_89 = l_592;
} else {
const bool l_593 = l_342 > float(0.0);
if (l_593) {
l_mut_89 = l_342;
}
}
}
const float l_594 = l_mut_89 * l_504;
const __hip_bfloat16 l_595 = __hip_bfloat16(l_594);
buffer_9[l_577] = l_595;
}
l_mut_16 = l_mut_16 + uint32(4);
}
while (true) {
const bool l_596 = l_mut_16 < l_10;
const bool l_597 = !l_596;
if (l_597) {
break;}
const uint32 l_598 = l_mut_16 * uint32(2);
const uint32 l_599 = buffer_8[l_598];
const uint32 l_600 = l_mut_16 * uint32(2);
const uint32 l_601 = l_600 + uint32(1);
const uint32 l_602 = buffer_8[l_601];
l_mut_89 = float(0.0);
l_mut_88 = float(0.0);

for (uint32 l_mut_603 = uint32(0); l_mut_603 < l_20; ++l_mut_603) {
const uint32 l_604 = l_26 + l_mut_603;
const __hip_bfloat16 l_605 = buffer_2[l_604];
const float l_606 = float(l_605);
const uint32 l_607 = l_26 + l_mut_603;
const __hip_bfloat16 l_608 = buffer_3[l_607];
const float l_609 = float(l_608);
const uint32 l_610 = l_26 + l_mut_603;
const __hip_bfloat16 l_611 = buffer_5[l_610];
const float l_612 = float(l_611);
const uint32 l_613 = l_26 + l_mut_603;
const __hip_bfloat16 l_614 = buffer_6[l_613];
const float l_615 = float(l_614);
l_mut_87 = float(0.0);
l_mut_86 = float(0.0);
l_mut_85 = float(0.0);
const uint32 l_616 = l_mut_603 * l_5;

for (uint32 l_mut_617 = uint32(0); l_mut_617 < l_27; ++l_mut_617) {
const uint32 l_618 = l_mut_617 * uint32(32);
const uint32 l_619 = l_616 + l_618;
const uint32 l_620 = l_619 + l_1;
const uint32 l_621 = l_620 * l_6;
const uint32 l_622 = l_621 / uint32(32);
const uint32 l_623 = l_621 % uint32(32);
const uint32 l_624 = uint32(1) << l_6;
const uint32 l_625 = l_624 - uint32(1);
const uint32 l_626 = l_23 + l_622;
const uint32 l_627 = buffer_1[l_626];
const uint32 l_628 = l_627 >> l_623;
const uint32 l_629 = l_628 & l_625;
l_mut_104 = l_629;
const uint32 l_630 = l_623 + l_6;
const bool l_631 = l_630 > uint32(32);
if (l_631) {
const uint32 l_632 = l_23 + l_622;
const uint32 l_633 = l_632 + uint32(1);
const uint32 l_634 = buffer_1[l_633];
const uint32 l_635 = uint32(32) - l_623;
const uint32 l_636 = l_634 << l_635;
const uint32 l_637 = l_636 & l_625;
l_mut_104 = l_mut_104 | l_637;
}
const float l_638 = float(l_mut_104);
const uint32 l_639 = l_620 * l_6;
const uint32 l_640 = l_639 / uint32(32);
const uint32 l_641 = l_639 % uint32(32);
const uint32 l_642 = uint32(1) << l_6;
const uint32 l_643 = l_642 - uint32(1);
const uint32 l_644 = l_23 + l_640;
const uint32 l_645 = buffer_4[l_644];
const uint32 l_646 = l_645 >> l_641;
const uint32 l_647 = l_646 & l_643;
l_mut_104 = l_647;
const uint32 l_648 = l_641 + l_6;
const bool l_649 = l_648 > uint32(32);
if (l_649) {
const uint32 l_650 = l_23 + l_640;
const uint32 l_651 = l_650 + uint32(1);
const uint32 l_652 = buffer_4[l_651];
const uint32 l_653 = uint32(32) - l_641;
const uint32 l_654 = l_652 << l_653;
const uint32 l_655 = l_654 & l_643;
l_mut_104 = l_mut_104 | l_655;
}
const float l_656 = float(l_mut_104);
const uint32 l_657 = l_602 * l_3;
const uint32 l_658 = l_657 + l_620;
const __hip_bfloat16 l_659 = buffer_0[l_658];
const float l_660 = float(l_659);
const float l_661 = l_638 * l_660;
l_mut_87 = l_mut_87 + l_661;
const float l_662 = l_656 * l_660;
l_mut_86 = l_mut_86 + l_662;
l_mut_85 = l_mut_85 + l_660;
}
const float l_663 = l_606 * l_mut_87;
const float l_664 = l_609 * l_mut_85;
const float l_665 = l_663 + l_664;
l_mut_89 = l_mut_89 + l_665;
const float l_666 = l_612 * l_mut_86;
const float l_667 = l_615 * l_mut_85;
const float l_668 = l_666 + l_667;
l_mut_88 = l_mut_88 + l_668;
}
const uint32 l_669 = l_0 * uint32(32);
const uint32 l_670 = l_669 + l_1;
shared_memory_11[l_670] = l_mut_89;
__syncthreads();

const bool l_671 = l_1 < uint32(16);
if (l_671) {
const uint32 l_672 = l_669 + l_1;
const uint32 l_673 = l_669 + l_1;
const uint32 l_674 = l_673 + uint32(16);
const float l_675 = shared_memory_11[l_674];
const float l_676 = shared_memory_11[l_672];
const float l_677 = l_676 + l_675;
shared_memory_11[l_672] = l_677;
}
__syncthreads();

const bool l_678 = l_1 < uint32(8);
if (l_678) {
const uint32 l_679 = l_669 + l_1;
const uint32 l_680 = l_669 + l_1;
const uint32 l_681 = l_680 + uint32(8);
const float l_682 = shared_memory_11[l_681];
const float l_683 = shared_memory_11[l_679];
const float l_684 = l_683 + l_682;
shared_memory_11[l_679] = l_684;
}
__syncthreads();

const bool l_685 = l_1 < uint32(4);
if (l_685) {
const uint32 l_686 = l_669 + l_1;
const uint32 l_687 = l_669 + l_1;
const uint32 l_688 = l_687 + uint32(4);
const float l_689 = shared_memory_11[l_688];
const float l_690 = shared_memory_11[l_686];
const float l_691 = l_690 + l_689;
shared_memory_11[l_686] = l_691;
}
__syncthreads();

const bool l_692 = l_1 < uint32(2);
if (l_692) {
const uint32 l_693 = l_669 + l_1;
const uint32 l_694 = l_669 + l_1;
const uint32 l_695 = l_694 + uint32(2);
const float l_696 = shared_memory_11[l_695];
const float l_697 = shared_memory_11[l_693];
const float l_698 = l_697 + l_696;
shared_memory_11[l_693] = l_698;
}
__syncthreads();

const bool l_699 = l_1 < uint32(1);
if (l_699) {
const uint32 l_700 = l_669 + uint32(1);
const float l_701 = shared_memory_11[l_700];
const float l_702 = shared_memory_11[l_669];
const float l_703 = l_702 + l_701;
shared_memory_11[l_669] = l_703;
}
__syncthreads();

const float l_704 = shared_memory_11[l_669];
__syncthreads();

const uint32 l_705 = l_0 * uint32(32);
const uint32 l_706 = l_705 + l_1;
shared_memory_11[l_706] = l_mut_88;
__syncthreads();

const bool l_707 = l_1 < uint32(16);
if (l_707) {
const uint32 l_708 = l_705 + l_1;
const uint32 l_709 = l_705 + l_1;
const uint32 l_710 = l_709 + uint32(16);
const float l_711 = shared_memory_11[l_710];
const float l_712 = shared_memory_11[l_708];
const float l_713 = l_712 + l_711;
shared_memory_11[l_708] = l_713;
}
__syncthreads();

const bool l_714 = l_1 < uint32(8);
if (l_714) {
const uint32 l_715 = l_705 + l_1;
const uint32 l_716 = l_705 + l_1;
const uint32 l_717 = l_716 + uint32(8);
const float l_718 = shared_memory_11[l_717];
const float l_719 = shared_memory_11[l_715];
const float l_720 = l_719 + l_718;
shared_memory_11[l_715] = l_720;
}
__syncthreads();

const bool l_721 = l_1 < uint32(4);
if (l_721) {
const uint32 l_722 = l_705 + l_1;
const uint32 l_723 = l_705 + l_1;
const uint32 l_724 = l_723 + uint32(4);
const float l_725 = shared_memory_11[l_724];
const float l_726 = shared_memory_11[l_722];
const float l_727 = l_726 + l_725;
shared_memory_11[l_722] = l_727;
}
__syncthreads();

const bool l_728 = l_1 < uint32(2);
if (l_728) {
const uint32 l_729 = l_705 + l_1;
const uint32 l_730 = l_705 + l_1;
const uint32 l_731 = l_730 + uint32(2);
const float l_732 = shared_memory_11[l_731];
const float l_733 = shared_memory_11[l_729];
const float l_734 = l_733 + l_732;
shared_memory_11[l_729] = l_734;
}
__syncthreads();

const bool l_735 = l_1 < uint32(1);
if (l_735) {
const uint32 l_736 = l_705 + uint32(1);
const float l_737 = shared_memory_11[l_736];
const float l_738 = shared_memory_11[l_705];
const float l_739 = l_738 + l_737;
shared_memory_11[l_705] = l_739;
}
__syncthreads();

const float l_740 = shared_memory_11[l_705];
__syncthreads();

const bool l_741 = l_1 == uint32(0);
const bool l_742 = l_14 < l_2;
const bool l_743 = l_741 && l_742;
if (l_743) {
const uint32 l_744 = l_602 * l_4;
const uint32 l_745 = l_744 + l_599;
const uint32 l_746 = l_745 * l_2;
const uint32 l_747 = l_746 + l_14;
l_mut_89 = float(0.0);
const bool l_748 = l_7 == uint32(0);
if (l_748) {
const float l_749 = -l_704;
const float l_750 = exp(l_749);
const float l_751 = float(1.0) + l_750;
const float l_752 = l_704 / l_751;
l_mut_89 = l_752;
} else {
const bool l_753 = l_7 == uint32(1);
if (l_753) {
const float l_754 = float(0.044714998453855515) * l_704;
const float l_755 = l_754 * l_704;
const float l_756 = l_755 * l_704;
const float l_757 = l_704 + l_756;
const float l_758 = float(0.7978845834732056) * l_757;
const float l_759 = float(0.5) * l_704;
const float l_760 = tanh(l_758);
const float l_761 = float(1.0) + l_760;
const float l_762 = l_759 * l_761;
l_mut_89 = l_762;
} else {
const bool l_763 = l_704 > float(0.0);
if (l_763) {
l_mut_89 = l_704;
}
}
}
const float l_764 = l_mut_89 * l_740;
const __hip_bfloat16 l_765 = __hip_bfloat16(l_764);
buffer_9[l_747] = l_765;
}
l_mut_16 = l_mut_16 + uint32(1);
}
}

}
