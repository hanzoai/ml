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


extern "C" __global__ void __launch_bounds__(128) moe_mxfp4_grouped_proj_f_(
    const uint32* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const __hip_bfloat16* __restrict__ buffer_2, const uint32* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, __hip_bfloat16* buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
) {
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 512, 2048 bytes
float *shared_memory_9 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
uint32 l_mut_14;
uint32 l_mut_57;
uint32 l_mut_63;
uint32 l_mut_69;
uint32 l_mut_75;
float l_mut_77;
float l_mut_78;
float l_mut_79;
float l_mut_80;
float l_mut_89;
float l_mut_111;
float l_mut_119;
const uint32 l_0 = threadIdx.x / uint32(32);
const uint32 l_1 = threadIdx.x % uint32(32);
const uint32 l_2 = buffer_6[uint32(1)];
const uint32 l_3 = buffer_6[uint32(2)];
const uint32 l_4 = buffer_6[uint32(3)];
const uint32 l_5 = buffer_6[uint32(4)];
const uint32 l_6 = buffer_3[blockIdx.y];
const uint32 l_7 = blockIdx.y + uint32(1);
const uint32 l_8 = buffer_3[l_7];
const bool l_10 = l_6 < l_8;
if (l_10) {
const uint32 l_11 = blockIdx.x * uint32(4);
const uint32 l_12 = l_11 + l_0;
const bool l_13 = l_12 < l_2;
if (l_13) {
l_mut_14 = l_12;
} else {
const uint32 l_15 = l_2 - uint32(1);
l_mut_14 = l_15;
}
const uint32 l_16 = l_3 / uint32(8);
const uint32 l_17 = l_3 / uint32(32);
const uint32 l_18 = blockIdx.y * l_2;
const uint32 l_19 = l_18 + l_mut_14;
const uint32 l_20 = l_19 * l_16;
const uint32 l_21 = blockIdx.y * l_2;
const uint32 l_22 = l_21 + l_mut_14;
const uint32 l_23 = l_22 * l_17;
l_mut_14 = l_6;
while (true) {
const uint32 l_24 = l_mut_14 + uint32(4);
const bool l_25 = l_24 <= l_8;
const bool l_26 = !l_25;
if (l_26) {
break;}
const uint32 l_27 = l_mut_14 * uint32(2);
const uint32 l_28 = buffer_4[l_27];
const uint32 l_29 = l_mut_14 * uint32(2);
const uint32 l_30 = l_29 + uint32(1);
const uint32 l_31 = buffer_4[l_30];
const uint32 l_32 = l_mut_14 + uint32(1);
const uint32 l_33 = l_32 * uint32(2);
const uint32 l_34 = buffer_4[l_33];
const uint32 l_35 = l_mut_14 + uint32(1);
const uint32 l_36 = l_35 * uint32(2);
const uint32 l_37 = l_36 + uint32(1);
const uint32 l_38 = buffer_4[l_37];
const uint32 l_39 = l_mut_14 + uint32(2);
const uint32 l_40 = l_39 * uint32(2);
const uint32 l_41 = buffer_4[l_40];
const uint32 l_42 = l_mut_14 + uint32(2);
const uint32 l_43 = l_42 * uint32(2);
const uint32 l_44 = l_43 + uint32(1);
const uint32 l_45 = buffer_4[l_44];
const uint32 l_46 = l_mut_14 + uint32(3);
const uint32 l_47 = l_46 * uint32(2);
const uint32 l_48 = buffer_4[l_47];
const uint32 l_49 = l_mut_14 + uint32(3);
const uint32 l_50 = l_49 * uint32(2);
const uint32 l_51 = l_50 + uint32(1);
const uint32 l_52 = buffer_4[l_51];
const bool l_53 = l_5 != uint32(0);
if (l_53) {
const uint32 l_54 = l_31 * l_4;
const uint32 l_55 = l_54 + l_28;
const uint32 l_56 = l_55 * l_3;
l_mut_57 = l_56;
} else {
const uint32 l_58 = l_31 * l_3;
l_mut_57 = l_58;
}
const bool l_59 = l_5 != uint32(0);
if (l_59) {
const uint32 l_60 = l_38 * l_4;
const uint32 l_61 = l_60 + l_34;
const uint32 l_62 = l_61 * l_3;
l_mut_63 = l_62;
} else {
const uint32 l_64 = l_38 * l_3;
l_mut_63 = l_64;
}
const bool l_65 = l_5 != uint32(0);
if (l_65) {
const uint32 l_66 = l_45 * l_4;
const uint32 l_67 = l_66 + l_41;
const uint32 l_68 = l_67 * l_3;
l_mut_69 = l_68;
} else {
const uint32 l_70 = l_45 * l_3;
l_mut_69 = l_70;
}
const bool l_71 = l_5 != uint32(0);
if (l_71) {
const uint32 l_72 = l_52 * l_4;
const uint32 l_73 = l_72 + l_48;
const uint32 l_74 = l_73 * l_3;
l_mut_75 = l_74;
} else {
const uint32 l_76 = l_52 * l_3;
l_mut_75 = l_76;
}
l_mut_77 = float(0.0);
l_mut_78 = float(0.0);
l_mut_79 = float(0.0);
l_mut_80 = float(0.0);

for (uint32 l_mut_81 = uint32(0); l_mut_81 < l_17; ++l_mut_81) {
const uint32 l_82 = l_23 + l_mut_81;
const uint32 l_83 = l_82 / uint32(4);
const uint32 l_84 = buffer_1[l_83];
const uint32 l_85 = l_82 % uint32(4);
const uint32 l_86 = l_85 * uint32(8);
const uint32 l_87 = l_84 >> l_86;
const uint32 l_88 = l_87 & uint32(255);
l_mut_89 = float(0.0);
const bool l_90 = l_88 == uint32(0);
if (l_90) {
const uint32 l_91_bits = uint32(4194304);
const float l_91 = reinterpret_cast<float const&>(l_91_bits);
l_mut_89 = l_91;
} else {
const bool l_92 = l_88 < uint32(255);
if (l_92) {
const uint32 l_93 = l_88 << uint32(23);
const float l_94 = reinterpret_cast<float const&>(l_93);
l_mut_89 = l_94;
}
}
const uint32 l_95 = l_mut_81 * uint32(32);
const uint32 l_96 = l_95 + l_1;
const uint32 l_97 = l_96 / uint32(8);
const uint32 l_98 = l_20 + l_97;
const uint32 l_99 = buffer_0[l_98];
const uint32 l_100 = l_96 % uint32(8);
const uint32 l_101 = l_100 * uint32(4);
const uint32 l_102 = l_99 >> l_101;
const uint32 l_103 = l_102 & uint32(15);
const uint32 l_104 = l_103 & uint32(7);
const uint32 l_105 = l_104 >> uint32(1);
const uint32 l_106 = l_105 & uint32(3);
const uint32 l_107 = l_104 & uint32(1);
const bool l_108 = l_106 == uint32(0);
if (l_108) {
const float l_109 = float(l_107);
const float l_110 = l_109 * float(0.5);
l_mut_111 = l_110;
} else {
const uint32 l_112 = l_106 - uint32(1);
const uint32 l_113 = uint32(1) << l_112;
const float l_114 = float(l_113);
const float l_115 = float(l_107);
const float l_116 = float(0.5) * l_115;
const float l_117 = float(1.0) + l_116;
const float l_118 = l_114 * l_117;
l_mut_111 = l_118;
}
l_mut_119 = l_mut_111;
const uint32 l_120 = l_103 & uint32(8);
const bool l_121 = l_120 != uint32(0);
if (l_121) {
const float l_122 = -l_mut_119;
l_mut_119 = l_122;
}
const float l_123 = l_mut_89 * l_mut_119;
const uint32 l_124 = l_mut_57 + l_96;
const __hip_bfloat16 l_125 = buffer_2[l_124];
const float l_126 = float(l_125);
const float l_127 = l_123 * l_126;
l_mut_77 = l_mut_77 + l_127;
const uint32 l_128 = l_mut_63 + l_96;
const __hip_bfloat16 l_129 = buffer_2[l_128];
const float l_130 = float(l_129);
const float l_131 = l_123 * l_130;
l_mut_78 = l_mut_78 + l_131;
const uint32 l_132 = l_mut_69 + l_96;
const __hip_bfloat16 l_133 = buffer_2[l_132];
const float l_134 = float(l_133);
const float l_135 = l_123 * l_134;
l_mut_79 = l_mut_79 + l_135;
const uint32 l_136 = l_mut_75 + l_96;
const __hip_bfloat16 l_137 = buffer_2[l_136];
const float l_138 = float(l_137);
const float l_139 = l_123 * l_138;
l_mut_80 = l_mut_80 + l_139;
}
const uint32 l_140 = l_0 * uint32(32);
const uint32 l_141 = l_0 * uint32(32);
const uint32 l_142 = l_141 + l_1;
shared_memory_9[l_142] = l_mut_77;
const uint32 l_143 = uint32(128) + l_141;
const uint32 l_144 = l_143 + l_1;
shared_memory_9[l_144] = l_mut_78;
const uint32 l_145 = uint32(256) + l_141;
const uint32 l_146 = l_145 + l_1;
shared_memory_9[l_146] = l_mut_79;
const uint32 l_147 = uint32(384) + l_141;
const uint32 l_148 = l_147 + l_1;
shared_memory_9[l_148] = l_mut_80;
__syncthreads();

const bool l_149 = l_1 < uint32(16);
if (l_149) {
const uint32 l_150 = l_141 + l_1;
const uint32 l_151 = l_141 + l_1;
const uint32 l_152 = l_151 + uint32(16);
const float l_153 = shared_memory_9[l_152];
const float l_154 = shared_memory_9[l_150];
const float l_155 = l_154 + l_153;
shared_memory_9[l_150] = l_155;
const uint32 l_156 = uint32(128) + l_141;
const uint32 l_157 = l_156 + l_1;
const uint32 l_158 = uint32(128) + l_141;
const uint32 l_159 = l_158 + l_1;
const uint32 l_160 = l_159 + uint32(16);
const float l_161 = shared_memory_9[l_160];
const float l_162 = shared_memory_9[l_157];
const float l_163 = l_162 + l_161;
shared_memory_9[l_157] = l_163;
const uint32 l_164 = uint32(256) + l_141;
const uint32 l_165 = l_164 + l_1;
const uint32 l_166 = uint32(256) + l_141;
const uint32 l_167 = l_166 + l_1;
const uint32 l_168 = l_167 + uint32(16);
const float l_169 = shared_memory_9[l_168];
const float l_170 = shared_memory_9[l_165];
const float l_171 = l_170 + l_169;
shared_memory_9[l_165] = l_171;
const uint32 l_172 = uint32(384) + l_141;
const uint32 l_173 = l_172 + l_1;
const uint32 l_174 = uint32(384) + l_141;
const uint32 l_175 = l_174 + l_1;
const uint32 l_176 = l_175 + uint32(16);
const float l_177 = shared_memory_9[l_176];
const float l_178 = shared_memory_9[l_173];
const float l_179 = l_178 + l_177;
shared_memory_9[l_173] = l_179;
}
__syncthreads();

const bool l_180 = l_1 < uint32(8);
if (l_180) {
const uint32 l_181 = l_141 + l_1;
const uint32 l_182 = l_141 + l_1;
const uint32 l_183 = l_182 + uint32(8);
const float l_184 = shared_memory_9[l_183];
const float l_185 = shared_memory_9[l_181];
const float l_186 = l_185 + l_184;
shared_memory_9[l_181] = l_186;
const uint32 l_187 = uint32(128) + l_141;
const uint32 l_188 = l_187 + l_1;
const uint32 l_189 = uint32(128) + l_141;
const uint32 l_190 = l_189 + l_1;
const uint32 l_191 = l_190 + uint32(8);
const float l_192 = shared_memory_9[l_191];
const float l_193 = shared_memory_9[l_188];
const float l_194 = l_193 + l_192;
shared_memory_9[l_188] = l_194;
const uint32 l_195 = uint32(256) + l_141;
const uint32 l_196 = l_195 + l_1;
const uint32 l_197 = uint32(256) + l_141;
const uint32 l_198 = l_197 + l_1;
const uint32 l_199 = l_198 + uint32(8);
const float l_200 = shared_memory_9[l_199];
const float l_201 = shared_memory_9[l_196];
const float l_202 = l_201 + l_200;
shared_memory_9[l_196] = l_202;
const uint32 l_203 = uint32(384) + l_141;
const uint32 l_204 = l_203 + l_1;
const uint32 l_205 = uint32(384) + l_141;
const uint32 l_206 = l_205 + l_1;
const uint32 l_207 = l_206 + uint32(8);
const float l_208 = shared_memory_9[l_207];
const float l_209 = shared_memory_9[l_204];
const float l_210 = l_209 + l_208;
shared_memory_9[l_204] = l_210;
}
__syncthreads();

const bool l_211 = l_1 < uint32(4);
if (l_211) {
const uint32 l_212 = l_141 + l_1;
const uint32 l_213 = l_141 + l_1;
const uint32 l_214 = l_213 + uint32(4);
const float l_215 = shared_memory_9[l_214];
const float l_216 = shared_memory_9[l_212];
const float l_217 = l_216 + l_215;
shared_memory_9[l_212] = l_217;
const uint32 l_218 = uint32(128) + l_141;
const uint32 l_219 = l_218 + l_1;
const uint32 l_220 = uint32(128) + l_141;
const uint32 l_221 = l_220 + l_1;
const uint32 l_222 = l_221 + uint32(4);
const float l_223 = shared_memory_9[l_222];
const float l_224 = shared_memory_9[l_219];
const float l_225 = l_224 + l_223;
shared_memory_9[l_219] = l_225;
const uint32 l_226 = uint32(256) + l_141;
const uint32 l_227 = l_226 + l_1;
const uint32 l_228 = uint32(256) + l_141;
const uint32 l_229 = l_228 + l_1;
const uint32 l_230 = l_229 + uint32(4);
const float l_231 = shared_memory_9[l_230];
const float l_232 = shared_memory_9[l_227];
const float l_233 = l_232 + l_231;
shared_memory_9[l_227] = l_233;
const uint32 l_234 = uint32(384) + l_141;
const uint32 l_235 = l_234 + l_1;
const uint32 l_236 = uint32(384) + l_141;
const uint32 l_237 = l_236 + l_1;
const uint32 l_238 = l_237 + uint32(4);
const float l_239 = shared_memory_9[l_238];
const float l_240 = shared_memory_9[l_235];
const float l_241 = l_240 + l_239;
shared_memory_9[l_235] = l_241;
}
__syncthreads();

const bool l_242 = l_1 < uint32(2);
if (l_242) {
const uint32 l_243 = l_141 + l_1;
const uint32 l_244 = l_141 + l_1;
const uint32 l_245 = l_244 + uint32(2);
const float l_246 = shared_memory_9[l_245];
const float l_247 = shared_memory_9[l_243];
const float l_248 = l_247 + l_246;
shared_memory_9[l_243] = l_248;
const uint32 l_249 = uint32(128) + l_141;
const uint32 l_250 = l_249 + l_1;
const uint32 l_251 = uint32(128) + l_141;
const uint32 l_252 = l_251 + l_1;
const uint32 l_253 = l_252 + uint32(2);
const float l_254 = shared_memory_9[l_253];
const float l_255 = shared_memory_9[l_250];
const float l_256 = l_255 + l_254;
shared_memory_9[l_250] = l_256;
const uint32 l_257 = uint32(256) + l_141;
const uint32 l_258 = l_257 + l_1;
const uint32 l_259 = uint32(256) + l_141;
const uint32 l_260 = l_259 + l_1;
const uint32 l_261 = l_260 + uint32(2);
const float l_262 = shared_memory_9[l_261];
const float l_263 = shared_memory_9[l_258];
const float l_264 = l_263 + l_262;
shared_memory_9[l_258] = l_264;
const uint32 l_265 = uint32(384) + l_141;
const uint32 l_266 = l_265 + l_1;
const uint32 l_267 = uint32(384) + l_141;
const uint32 l_268 = l_267 + l_1;
const uint32 l_269 = l_268 + uint32(2);
const float l_270 = shared_memory_9[l_269];
const float l_271 = shared_memory_9[l_266];
const float l_272 = l_271 + l_270;
shared_memory_9[l_266] = l_272;
}
__syncthreads();

const bool l_273 = l_1 < uint32(1);
if (l_273) {
const uint32 l_274 = l_141 + uint32(1);
const float l_275 = shared_memory_9[l_274];
const float l_276 = shared_memory_9[l_141];
const float l_277 = l_276 + l_275;
shared_memory_9[l_141] = l_277;
const uint32 l_278 = uint32(128) + l_141;
const uint32 l_279 = uint32(128) + l_141;
const uint32 l_280 = l_279 + uint32(1);
const float l_281 = shared_memory_9[l_280];
const float l_282 = shared_memory_9[l_278];
const float l_283 = l_282 + l_281;
shared_memory_9[l_278] = l_283;
const uint32 l_284 = uint32(256) + l_141;
const uint32 l_285 = uint32(256) + l_141;
const uint32 l_286 = l_285 + uint32(1);
const float l_287 = shared_memory_9[l_286];
const float l_288 = shared_memory_9[l_284];
const float l_289 = l_288 + l_287;
shared_memory_9[l_284] = l_289;
const uint32 l_290 = uint32(384) + l_141;
const uint32 l_291 = uint32(384) + l_141;
const uint32 l_292 = l_291 + uint32(1);
const float l_293 = shared_memory_9[l_292];
const float l_294 = shared_memory_9[l_290];
const float l_295 = l_294 + l_293;
shared_memory_9[l_290] = l_295;
}
__syncthreads();

const float l_296 = shared_memory_9[l_140];
const uint32 l_297 = uint32(128) + l_140;
const float l_298 = shared_memory_9[l_297];
const uint32 l_299 = uint32(256) + l_140;
const float l_300 = shared_memory_9[l_299];
const uint32 l_301 = uint32(384) + l_140;
const float l_302 = shared_memory_9[l_301];
__syncthreads();

const bool l_303 = l_1 == uint32(0);
const bool l_304 = l_12 < l_2;
const bool l_305 = l_303 && l_304;
if (l_305) {
const uint32 l_306 = l_31 * l_4;
const uint32 l_307 = l_306 + l_28;
const uint32 l_308 = l_307 * l_2;
const uint32 l_309 = l_308 + l_12;
const __hip_bfloat16 l_310 = __hip_bfloat16(l_296);
buffer_5[l_309] = l_310;
const uint32 l_311 = l_38 * l_4;
const uint32 l_312 = l_311 + l_34;
const uint32 l_313 = l_312 * l_2;
const uint32 l_314 = l_313 + l_12;
const __hip_bfloat16 l_315 = __hip_bfloat16(l_298);
buffer_5[l_314] = l_315;
const uint32 l_316 = l_45 * l_4;
const uint32 l_317 = l_316 + l_41;
const uint32 l_318 = l_317 * l_2;
const uint32 l_319 = l_318 + l_12;
const __hip_bfloat16 l_320 = __hip_bfloat16(l_300);
buffer_5[l_319] = l_320;
const uint32 l_321 = l_52 * l_4;
const uint32 l_322 = l_321 + l_48;
const uint32 l_323 = l_322 * l_2;
const uint32 l_324 = l_323 + l_12;
const __hip_bfloat16 l_325 = __hip_bfloat16(l_302);
buffer_5[l_324] = l_325;
}
l_mut_14 = l_mut_14 + uint32(4);
}
while (true) {
const bool l_326 = l_mut_14 < l_8;
const bool l_327 = !l_326;
if (l_327) {
break;}
const uint32 l_328 = l_mut_14 * uint32(2);
const uint32 l_329 = buffer_4[l_328];
const uint32 l_330 = l_mut_14 * uint32(2);
const uint32 l_331 = l_330 + uint32(1);
const uint32 l_332 = buffer_4[l_331];
const bool l_333 = l_5 != uint32(0);
if (l_333) {
const uint32 l_334 = l_332 * l_4;
const uint32 l_335 = l_334 + l_329;
const uint32 l_336 = l_335 * l_3;
l_mut_75 = l_336;
} else {
const uint32 l_337 = l_332 * l_3;
l_mut_75 = l_337;
}
l_mut_119 = float(0.0);

for (uint32 l_mut_338 = uint32(0); l_mut_338 < l_17; ++l_mut_338) {
const uint32 l_339 = l_23 + l_mut_338;
const uint32 l_340 = l_339 / uint32(4);
const uint32 l_341 = buffer_1[l_340];
const uint32 l_342 = l_339 % uint32(4);
const uint32 l_343 = l_342 * uint32(8);
const uint32 l_344 = l_341 >> l_343;
const uint32 l_345 = l_344 & uint32(255);
l_mut_111 = float(0.0);
const bool l_346 = l_345 == uint32(0);
if (l_346) {
const uint32 l_347_bits = uint32(4194304);
const float l_347 = reinterpret_cast<float const&>(l_347_bits);
l_mut_111 = l_347;
} else {
const bool l_348 = l_345 < uint32(255);
if (l_348) {
const uint32 l_349 = l_345 << uint32(23);
const float l_350 = reinterpret_cast<float const&>(l_349);
l_mut_111 = l_350;
}
}
const uint32 l_351 = l_mut_338 * uint32(32);
const uint32 l_352 = l_351 + l_1;
const uint32 l_353 = l_352 / uint32(8);
const uint32 l_354 = l_20 + l_353;
const uint32 l_355 = buffer_0[l_354];
const uint32 l_356 = l_352 % uint32(8);
const uint32 l_357 = l_356 * uint32(4);
const uint32 l_358 = l_355 >> l_357;
const uint32 l_359 = l_358 & uint32(15);
const uint32 l_360 = l_359 & uint32(7);
const uint32 l_361 = l_360 >> uint32(1);
const uint32 l_362 = l_361 & uint32(3);
const uint32 l_363 = l_360 & uint32(1);
const bool l_364 = l_362 == uint32(0);
if (l_364) {
const float l_365 = float(l_363);
const float l_366 = l_365 * float(0.5);
l_mut_89 = l_366;
} else {
const uint32 l_367 = l_362 - uint32(1);
const uint32 l_368 = uint32(1) << l_367;
const float l_369 = float(l_368);
const float l_370 = float(l_363);
const float l_371 = float(0.5) * l_370;
const float l_372 = float(1.0) + l_371;
const float l_373 = l_369 * l_372;
l_mut_89 = l_373;
}
l_mut_80 = l_mut_89;
const uint32 l_374 = l_359 & uint32(8);
const bool l_375 = l_374 != uint32(0);
if (l_375) {
const float l_376 = -l_mut_80;
l_mut_80 = l_376;
}
const float l_377 = l_mut_111 * l_mut_80;
const uint32 l_378 = l_mut_75 + l_352;
const __hip_bfloat16 l_379 = buffer_2[l_378];
const float l_380 = float(l_379);
const float l_381 = l_377 * l_380;
l_mut_119 = l_mut_119 + l_381;
}
const uint32 l_382 = l_0 * uint32(32);
const uint32 l_383 = l_382 + l_1;
shared_memory_9[l_383] = l_mut_119;
__syncthreads();

const bool l_384 = l_1 < uint32(16);
if (l_384) {
const uint32 l_385 = l_382 + l_1;
const uint32 l_386 = l_382 + l_1;
const uint32 l_387 = l_386 + uint32(16);
const float l_388 = shared_memory_9[l_387];
const float l_389 = shared_memory_9[l_385];
const float l_390 = l_389 + l_388;
shared_memory_9[l_385] = l_390;
}
__syncthreads();

const bool l_391 = l_1 < uint32(8);
if (l_391) {
const uint32 l_392 = l_382 + l_1;
const uint32 l_393 = l_382 + l_1;
const uint32 l_394 = l_393 + uint32(8);
const float l_395 = shared_memory_9[l_394];
const float l_396 = shared_memory_9[l_392];
const float l_397 = l_396 + l_395;
shared_memory_9[l_392] = l_397;
}
__syncthreads();

const bool l_398 = l_1 < uint32(4);
if (l_398) {
const uint32 l_399 = l_382 + l_1;
const uint32 l_400 = l_382 + l_1;
const uint32 l_401 = l_400 + uint32(4);
const float l_402 = shared_memory_9[l_401];
const float l_403 = shared_memory_9[l_399];
const float l_404 = l_403 + l_402;
shared_memory_9[l_399] = l_404;
}
__syncthreads();

const bool l_405 = l_1 < uint32(2);
if (l_405) {
const uint32 l_406 = l_382 + l_1;
const uint32 l_407 = l_382 + l_1;
const uint32 l_408 = l_407 + uint32(2);
const float l_409 = shared_memory_9[l_408];
const float l_410 = shared_memory_9[l_406];
const float l_411 = l_410 + l_409;
shared_memory_9[l_406] = l_411;
}
__syncthreads();

const bool l_412 = l_1 < uint32(1);
if (l_412) {
const uint32 l_413 = l_382 + uint32(1);
const float l_414 = shared_memory_9[l_413];
const float l_415 = shared_memory_9[l_382];
const float l_416 = l_415 + l_414;
shared_memory_9[l_382] = l_416;
}
__syncthreads();

const float l_417 = shared_memory_9[l_382];
__syncthreads();

const bool l_418 = l_1 == uint32(0);
const bool l_419 = l_12 < l_2;
const bool l_420 = l_418 && l_419;
if (l_420) {
const uint32 l_421 = l_332 * l_4;
const uint32 l_422 = l_421 + l_329;
const uint32 l_423 = l_422 * l_2;
const uint32 l_424 = l_423 + l_12;
const __hip_bfloat16 l_425 = __hip_bfloat16(l_417);
buffer_5[l_424] = l_425;
}
l_mut_14 = l_mut_14 + uint32(1);
}
}

}
