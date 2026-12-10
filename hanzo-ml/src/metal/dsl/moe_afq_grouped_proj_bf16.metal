#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[16];
};

[[kernel]]
void moe_afq_grouped_proj_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device bfloat * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    const device uint * buffer_5 [[buffer(5)]],
    device bfloat * buffer_6 [[buffer(6)]],
    const device uint * buffer_7 [[buffer(7)]],
    constant info_st& info [[buffer(8)]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
threadgroup uchar dynamic_shared_mem[2048];
// Shared array size: 512, 2048 bytes
threadgroup float* shared_memory_11 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
uint l_mut_16;
uint l_mut_61;
uint l_mut_67;
uint l_mut_73;
uint l_mut_79;
float l_mut_81;
float l_mut_82;
float l_mut_83;
float l_mut_84;
float l_mut_92;
float l_mut_93;
float l_mut_94;
float l_mut_95;
float l_mut_96;
float l_mut_97;
float l_mut_98;
float l_mut_99;
uint l_mut_114;
const uint l_0 = thread_pos_in_threadgroup.x / uint(32);
const uint l_1 = thread_pos_in_threadgroup.x % uint(32);
const uint l_2 = buffer_7[uint(1)];
const uint l_3 = buffer_7[uint(2)];
const uint l_4 = buffer_7[uint(3)];
const uint l_5 = buffer_7[uint(4)];
const uint l_6 = buffer_7[uint(5)];
const uint l_7 = buffer_7[uint(6)];
const uint l_8 = buffer_4[threadgroup_pos_in_grid.y];
const uint l_9 = threadgroup_pos_in_grid.y + uint(1);
const uint l_10 = buffer_4[l_9];
const bool l_12 = l_8 < l_10;
if (l_12) {
const uint l_13 = threadgroup_pos_in_grid.x * uint(4);
const uint l_14 = l_13 + l_0;
const bool l_15 = l_14 < l_2;
if (l_15) {
l_mut_16 = l_14;
} else {
const uint l_17 = l_2 - uint(1);
l_mut_16 = l_17;
}
const uint l_18 = l_3 * l_6;
const uint l_19 = l_18 / uint(32);
const uint l_20 = l_3 / l_5;
const uint l_21 = threadgroup_pos_in_grid.y * l_2;
const uint l_22 = l_21 + l_mut_16;
const uint l_23 = l_22 * l_19;
const uint l_24 = threadgroup_pos_in_grid.y * l_2;
const uint l_25 = l_24 + l_mut_16;
const uint l_26 = l_25 * l_20;
const uint l_27 = l_5 / uint(32);
l_mut_16 = l_8;
while (true) {
const uint l_28 = l_mut_16 + uint(4);
const bool l_29 = l_28 <= l_10;
const bool l_30 = !l_29;
if (l_30) {
break;}
const uint l_31 = l_mut_16 * uint(2);
const uint l_32 = buffer_5[l_31];
const uint l_33 = l_mut_16 * uint(2);
const uint l_34 = l_33 + uint(1);
const uint l_35 = buffer_5[l_34];
const uint l_36 = l_mut_16 + uint(1);
const uint l_37 = l_36 * uint(2);
const uint l_38 = buffer_5[l_37];
const uint l_39 = l_mut_16 + uint(1);
const uint l_40 = l_39 * uint(2);
const uint l_41 = l_40 + uint(1);
const uint l_42 = buffer_5[l_41];
const uint l_43 = l_mut_16 + uint(2);
const uint l_44 = l_43 * uint(2);
const uint l_45 = buffer_5[l_44];
const uint l_46 = l_mut_16 + uint(2);
const uint l_47 = l_46 * uint(2);
const uint l_48 = l_47 + uint(1);
const uint l_49 = buffer_5[l_48];
const uint l_50 = l_mut_16 + uint(3);
const uint l_51 = l_50 * uint(2);
const uint l_52 = buffer_5[l_51];
const uint l_53 = l_mut_16 + uint(3);
const uint l_54 = l_53 * uint(2);
const uint l_55 = l_54 + uint(1);
const uint l_56 = buffer_5[l_55];
const bool l_57 = l_7 != uint(0);
if (l_57) {
const uint l_58 = l_35 * l_4;
const uint l_59 = l_58 + l_32;
const uint l_60 = l_59 * l_3;
l_mut_61 = l_60;
} else {
const uint l_62 = l_35 * l_3;
l_mut_61 = l_62;
}
const bool l_63 = l_7 != uint(0);
if (l_63) {
const uint l_64 = l_42 * l_4;
const uint l_65 = l_64 + l_38;
const uint l_66 = l_65 * l_3;
l_mut_67 = l_66;
} else {
const uint l_68 = l_42 * l_3;
l_mut_67 = l_68;
}
const bool l_69 = l_7 != uint(0);
if (l_69) {
const uint l_70 = l_49 * l_4;
const uint l_71 = l_70 + l_45;
const uint l_72 = l_71 * l_3;
l_mut_73 = l_72;
} else {
const uint l_74 = l_49 * l_3;
l_mut_73 = l_74;
}
const bool l_75 = l_7 != uint(0);
if (l_75) {
const uint l_76 = l_56 * l_4;
const uint l_77 = l_76 + l_52;
const uint l_78 = l_77 * l_3;
l_mut_79 = l_78;
} else {
const uint l_80 = l_56 * l_3;
l_mut_79 = l_80;
}
l_mut_81 = float(0.0);
l_mut_82 = float(0.0);
l_mut_83 = float(0.0);
l_mut_84 = float(0.0);

for (uint l_mut_85 = uint(0); l_mut_85 < l_20; ++l_mut_85) {
const uint l_86 = l_26 + l_mut_85;
const bfloat l_87 = buffer_2[l_86];
const float l_88 = float(l_87);
const uint l_89 = l_26 + l_mut_85;
const bfloat l_90 = buffer_3[l_89];
const float l_91 = float(l_90);
l_mut_92 = float(0.0);
l_mut_93 = float(0.0);
l_mut_94 = float(0.0);
l_mut_95 = float(0.0);
l_mut_96 = float(0.0);
l_mut_97 = float(0.0);
l_mut_98 = float(0.0);
l_mut_99 = float(0.0);
const uint l_100 = l_mut_85 * l_5;

for (uint l_mut_101 = uint(0); l_mut_101 < l_27; ++l_mut_101) {
const uint l_102 = l_mut_101 * uint(32);
const uint l_103 = l_100 + l_102;
const uint l_104 = l_103 + l_1;
const uint l_105 = l_104 * l_6;
const uint l_106 = l_105 / uint(32);
const uint l_107 = l_105 % uint(32);
const uint l_108 = uint(1) << l_6;
const uint l_109 = l_108 - uint(1);
const uint l_110 = l_23 + l_106;
const uint l_111 = buffer_1[l_110];
const uint l_112 = l_111 >> l_107;
const uint l_113 = l_112 & l_109;
l_mut_114 = l_113;
const uint l_115 = l_107 + l_6;
const bool l_116 = l_115 > uint(32);
if (l_116) {
const uint l_117 = l_23 + l_106;
const uint l_118 = l_117 + uint(1);
const uint l_119 = buffer_1[l_118];
const uint l_120 = uint(32) - l_107;
const uint l_121 = l_119 << l_120;
const uint l_122 = l_121 & l_109;
l_mut_114 = l_mut_114 | l_122;
}
const float l_123 = float(l_mut_114);
const uint l_124 = l_mut_61 + l_104;
const bfloat l_125 = buffer_0[l_124];
const float l_126 = float(l_125);
const uint l_127 = l_mut_67 + l_104;
const bfloat l_128 = buffer_0[l_127];
const float l_129 = float(l_128);
const uint l_130 = l_mut_73 + l_104;
const bfloat l_131 = buffer_0[l_130];
const float l_132 = float(l_131);
const uint l_133 = l_mut_79 + l_104;
const bfloat l_134 = buffer_0[l_133];
const float l_135 = float(l_134);
const float l_136 = l_123 * l_126;
l_mut_92 = l_mut_92 + l_136;
const float l_137 = l_123 * l_129;
l_mut_93 = l_mut_93 + l_137;
const float l_138 = l_123 * l_132;
l_mut_94 = l_mut_94 + l_138;
const float l_139 = l_123 * l_135;
l_mut_95 = l_mut_95 + l_139;
l_mut_96 = l_mut_96 + l_126;
l_mut_97 = l_mut_97 + l_129;
l_mut_98 = l_mut_98 + l_132;
l_mut_99 = l_mut_99 + l_135;
}
const float l_140 = l_88 * l_mut_92;
const float l_141 = l_91 * l_mut_96;
const float l_142 = l_140 + l_141;
l_mut_81 = l_mut_81 + l_142;
const float l_143 = l_88 * l_mut_93;
const float l_144 = l_91 * l_mut_97;
const float l_145 = l_143 + l_144;
l_mut_82 = l_mut_82 + l_145;
const float l_146 = l_88 * l_mut_94;
const float l_147 = l_91 * l_mut_98;
const float l_148 = l_146 + l_147;
l_mut_83 = l_mut_83 + l_148;
const float l_149 = l_88 * l_mut_95;
const float l_150 = l_91 * l_mut_99;
const float l_151 = l_149 + l_150;
l_mut_84 = l_mut_84 + l_151;
}
const uint l_152 = l_0 * uint(32);
const uint l_153 = l_0 * uint(32);
const uint l_154 = l_153 + l_1;
shared_memory_11[l_154] = l_mut_81;
const uint l_155 = uint(128) + l_153;
const uint l_156 = l_155 + l_1;
shared_memory_11[l_156] = l_mut_82;
const uint l_157 = uint(256) + l_153;
const uint l_158 = l_157 + l_1;
shared_memory_11[l_158] = l_mut_83;
const uint l_159 = uint(384) + l_153;
const uint l_160 = l_159 + l_1;
shared_memory_11[l_160] = l_mut_84;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_161 = l_1 < uint(16);
if (l_161) {
const uint l_162 = l_153 + l_1;
const uint l_163 = l_153 + l_1;
const uint l_164 = l_163 + uint(16);
const float l_165 = shared_memory_11[l_164];
const float l_166 = shared_memory_11[l_162];
const float l_167 = l_166 + l_165;
shared_memory_11[l_162] = l_167;
const uint l_168 = uint(128) + l_153;
const uint l_169 = l_168 + l_1;
const uint l_170 = uint(128) + l_153;
const uint l_171 = l_170 + l_1;
const uint l_172 = l_171 + uint(16);
const float l_173 = shared_memory_11[l_172];
const float l_174 = shared_memory_11[l_169];
const float l_175 = l_174 + l_173;
shared_memory_11[l_169] = l_175;
const uint l_176 = uint(256) + l_153;
const uint l_177 = l_176 + l_1;
const uint l_178 = uint(256) + l_153;
const uint l_179 = l_178 + l_1;
const uint l_180 = l_179 + uint(16);
const float l_181 = shared_memory_11[l_180];
const float l_182 = shared_memory_11[l_177];
const float l_183 = l_182 + l_181;
shared_memory_11[l_177] = l_183;
const uint l_184 = uint(384) + l_153;
const uint l_185 = l_184 + l_1;
const uint l_186 = uint(384) + l_153;
const uint l_187 = l_186 + l_1;
const uint l_188 = l_187 + uint(16);
const float l_189 = shared_memory_11[l_188];
const float l_190 = shared_memory_11[l_185];
const float l_191 = l_190 + l_189;
shared_memory_11[l_185] = l_191;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_192 = l_1 < uint(8);
if (l_192) {
const uint l_193 = l_153 + l_1;
const uint l_194 = l_153 + l_1;
const uint l_195 = l_194 + uint(8);
const float l_196 = shared_memory_11[l_195];
const float l_197 = shared_memory_11[l_193];
const float l_198 = l_197 + l_196;
shared_memory_11[l_193] = l_198;
const uint l_199 = uint(128) + l_153;
const uint l_200 = l_199 + l_1;
const uint l_201 = uint(128) + l_153;
const uint l_202 = l_201 + l_1;
const uint l_203 = l_202 + uint(8);
const float l_204 = shared_memory_11[l_203];
const float l_205 = shared_memory_11[l_200];
const float l_206 = l_205 + l_204;
shared_memory_11[l_200] = l_206;
const uint l_207 = uint(256) + l_153;
const uint l_208 = l_207 + l_1;
const uint l_209 = uint(256) + l_153;
const uint l_210 = l_209 + l_1;
const uint l_211 = l_210 + uint(8);
const float l_212 = shared_memory_11[l_211];
const float l_213 = shared_memory_11[l_208];
const float l_214 = l_213 + l_212;
shared_memory_11[l_208] = l_214;
const uint l_215 = uint(384) + l_153;
const uint l_216 = l_215 + l_1;
const uint l_217 = uint(384) + l_153;
const uint l_218 = l_217 + l_1;
const uint l_219 = l_218 + uint(8);
const float l_220 = shared_memory_11[l_219];
const float l_221 = shared_memory_11[l_216];
const float l_222 = l_221 + l_220;
shared_memory_11[l_216] = l_222;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_223 = l_1 < uint(4);
if (l_223) {
const uint l_224 = l_153 + l_1;
const uint l_225 = l_153 + l_1;
const uint l_226 = l_225 + uint(4);
const float l_227 = shared_memory_11[l_226];
const float l_228 = shared_memory_11[l_224];
const float l_229 = l_228 + l_227;
shared_memory_11[l_224] = l_229;
const uint l_230 = uint(128) + l_153;
const uint l_231 = l_230 + l_1;
const uint l_232 = uint(128) + l_153;
const uint l_233 = l_232 + l_1;
const uint l_234 = l_233 + uint(4);
const float l_235 = shared_memory_11[l_234];
const float l_236 = shared_memory_11[l_231];
const float l_237 = l_236 + l_235;
shared_memory_11[l_231] = l_237;
const uint l_238 = uint(256) + l_153;
const uint l_239 = l_238 + l_1;
const uint l_240 = uint(256) + l_153;
const uint l_241 = l_240 + l_1;
const uint l_242 = l_241 + uint(4);
const float l_243 = shared_memory_11[l_242];
const float l_244 = shared_memory_11[l_239];
const float l_245 = l_244 + l_243;
shared_memory_11[l_239] = l_245;
const uint l_246 = uint(384) + l_153;
const uint l_247 = l_246 + l_1;
const uint l_248 = uint(384) + l_153;
const uint l_249 = l_248 + l_1;
const uint l_250 = l_249 + uint(4);
const float l_251 = shared_memory_11[l_250];
const float l_252 = shared_memory_11[l_247];
const float l_253 = l_252 + l_251;
shared_memory_11[l_247] = l_253;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_254 = l_1 < uint(2);
if (l_254) {
const uint l_255 = l_153 + l_1;
const uint l_256 = l_153 + l_1;
const uint l_257 = l_256 + uint(2);
const float l_258 = shared_memory_11[l_257];
const float l_259 = shared_memory_11[l_255];
const float l_260 = l_259 + l_258;
shared_memory_11[l_255] = l_260;
const uint l_261 = uint(128) + l_153;
const uint l_262 = l_261 + l_1;
const uint l_263 = uint(128) + l_153;
const uint l_264 = l_263 + l_1;
const uint l_265 = l_264 + uint(2);
const float l_266 = shared_memory_11[l_265];
const float l_267 = shared_memory_11[l_262];
const float l_268 = l_267 + l_266;
shared_memory_11[l_262] = l_268;
const uint l_269 = uint(256) + l_153;
const uint l_270 = l_269 + l_1;
const uint l_271 = uint(256) + l_153;
const uint l_272 = l_271 + l_1;
const uint l_273 = l_272 + uint(2);
const float l_274 = shared_memory_11[l_273];
const float l_275 = shared_memory_11[l_270];
const float l_276 = l_275 + l_274;
shared_memory_11[l_270] = l_276;
const uint l_277 = uint(384) + l_153;
const uint l_278 = l_277 + l_1;
const uint l_279 = uint(384) + l_153;
const uint l_280 = l_279 + l_1;
const uint l_281 = l_280 + uint(2);
const float l_282 = shared_memory_11[l_281];
const float l_283 = shared_memory_11[l_278];
const float l_284 = l_283 + l_282;
shared_memory_11[l_278] = l_284;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_285 = l_1 < uint(1);
if (l_285) {
const uint l_286 = l_153 + uint(1);
const float l_287 = shared_memory_11[l_286];
const float l_288 = shared_memory_11[l_153];
const float l_289 = l_288 + l_287;
shared_memory_11[l_153] = l_289;
const uint l_290 = uint(128) + l_153;
const uint l_291 = uint(128) + l_153;
const uint l_292 = l_291 + uint(1);
const float l_293 = shared_memory_11[l_292];
const float l_294 = shared_memory_11[l_290];
const float l_295 = l_294 + l_293;
shared_memory_11[l_290] = l_295;
const uint l_296 = uint(256) + l_153;
const uint l_297 = uint(256) + l_153;
const uint l_298 = l_297 + uint(1);
const float l_299 = shared_memory_11[l_298];
const float l_300 = shared_memory_11[l_296];
const float l_301 = l_300 + l_299;
shared_memory_11[l_296] = l_301;
const uint l_302 = uint(384) + l_153;
const uint l_303 = uint(384) + l_153;
const uint l_304 = l_303 + uint(1);
const float l_305 = shared_memory_11[l_304];
const float l_306 = shared_memory_11[l_302];
const float l_307 = l_306 + l_305;
shared_memory_11[l_302] = l_307;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_308 = shared_memory_11[l_152];
const uint l_309 = uint(128) + l_152;
const float l_310 = shared_memory_11[l_309];
const uint l_311 = uint(256) + l_152;
const float l_312 = shared_memory_11[l_311];
const uint l_313 = uint(384) + l_152;
const float l_314 = shared_memory_11[l_313];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_315 = l_1 == uint(0);
const bool l_316 = l_14 < l_2;
const bool l_317 = l_315 && l_316;
if (l_317) {
const uint l_318 = l_35 * l_4;
const uint l_319 = l_318 + l_32;
const uint l_320 = l_319 * l_2;
const uint l_321 = l_320 + l_14;
const bfloat l_322 = bfloat(l_308);
buffer_6[l_321] = l_322;
const uint l_323 = l_42 * l_4;
const uint l_324 = l_323 + l_38;
const uint l_325 = l_324 * l_2;
const uint l_326 = l_325 + l_14;
const bfloat l_327 = bfloat(l_310);
buffer_6[l_326] = l_327;
const uint l_328 = l_49 * l_4;
const uint l_329 = l_328 + l_45;
const uint l_330 = l_329 * l_2;
const uint l_331 = l_330 + l_14;
const bfloat l_332 = bfloat(l_312);
buffer_6[l_331] = l_332;
const uint l_333 = l_56 * l_4;
const uint l_334 = l_333 + l_52;
const uint l_335 = l_334 * l_2;
const uint l_336 = l_335 + l_14;
const bfloat l_337 = bfloat(l_314);
buffer_6[l_336] = l_337;
}
l_mut_16 = l_mut_16 + uint(4);
}
while (true) {
const bool l_338 = l_mut_16 < l_10;
const bool l_339 = !l_338;
if (l_339) {
break;}
const uint l_340 = l_mut_16 * uint(2);
const uint l_341 = buffer_5[l_340];
const uint l_342 = l_mut_16 * uint(2);
const uint l_343 = l_342 + uint(1);
const uint l_344 = buffer_5[l_343];
const bool l_345 = l_7 != uint(0);
if (l_345) {
const uint l_346 = l_344 * l_4;
const uint l_347 = l_346 + l_341;
const uint l_348 = l_347 * l_3;
l_mut_114 = l_348;
} else {
const uint l_349 = l_344 * l_3;
l_mut_114 = l_349;
}
l_mut_99 = float(0.0);

for (uint l_mut_350 = uint(0); l_mut_350 < l_20; ++l_mut_350) {
const uint l_351 = l_26 + l_mut_350;
const bfloat l_352 = buffer_2[l_351];
const float l_353 = float(l_352);
const uint l_354 = l_26 + l_mut_350;
const bfloat l_355 = buffer_3[l_354];
const float l_356 = float(l_355);
l_mut_98 = float(0.0);
l_mut_97 = float(0.0);
const uint l_357 = l_mut_350 * l_5;

for (uint l_mut_358 = uint(0); l_mut_358 < l_27; ++l_mut_358) {
const uint l_359 = l_mut_358 * uint(32);
const uint l_360 = l_357 + l_359;
const uint l_361 = l_360 + l_1;
const uint l_362 = l_361 * l_6;
const uint l_363 = l_362 / uint(32);
const uint l_364 = l_362 % uint(32);
const uint l_365 = uint(1) << l_6;
const uint l_366 = l_365 - uint(1);
const uint l_367 = l_23 + l_363;
const uint l_368 = buffer_1[l_367];
const uint l_369 = l_368 >> l_364;
const uint l_370 = l_369 & l_366;
l_mut_79 = l_370;
const uint l_371 = l_364 + l_6;
const bool l_372 = l_371 > uint(32);
if (l_372) {
const uint l_373 = l_23 + l_363;
const uint l_374 = l_373 + uint(1);
const uint l_375 = buffer_1[l_374];
const uint l_376 = uint(32) - l_364;
const uint l_377 = l_375 << l_376;
const uint l_378 = l_377 & l_366;
l_mut_79 = l_mut_79 | l_378;
}
const float l_379 = float(l_mut_79);
const uint l_380 = l_mut_114 + l_361;
const bfloat l_381 = buffer_0[l_380];
const float l_382 = float(l_381);
const float l_383 = l_379 * l_382;
l_mut_98 = l_mut_98 + l_383;
l_mut_97 = l_mut_97 + l_382;
}
const float l_384 = l_353 * l_mut_98;
const float l_385 = l_356 * l_mut_97;
const float l_386 = l_384 + l_385;
l_mut_99 = l_mut_99 + l_386;
}
const uint l_387 = l_0 * uint(32);
const uint l_388 = l_387 + l_1;
shared_memory_11[l_388] = l_mut_99;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_389 = l_1 < uint(16);
if (l_389) {
const uint l_390 = l_387 + l_1;
const uint l_391 = l_387 + l_1;
const uint l_392 = l_391 + uint(16);
const float l_393 = shared_memory_11[l_392];
const float l_394 = shared_memory_11[l_390];
const float l_395 = l_394 + l_393;
shared_memory_11[l_390] = l_395;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_396 = l_1 < uint(8);
if (l_396) {
const uint l_397 = l_387 + l_1;
const uint l_398 = l_387 + l_1;
const uint l_399 = l_398 + uint(8);
const float l_400 = shared_memory_11[l_399];
const float l_401 = shared_memory_11[l_397];
const float l_402 = l_401 + l_400;
shared_memory_11[l_397] = l_402;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_403 = l_1 < uint(4);
if (l_403) {
const uint l_404 = l_387 + l_1;
const uint l_405 = l_387 + l_1;
const uint l_406 = l_405 + uint(4);
const float l_407 = shared_memory_11[l_406];
const float l_408 = shared_memory_11[l_404];
const float l_409 = l_408 + l_407;
shared_memory_11[l_404] = l_409;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_410 = l_1 < uint(2);
if (l_410) {
const uint l_411 = l_387 + l_1;
const uint l_412 = l_387 + l_1;
const uint l_413 = l_412 + uint(2);
const float l_414 = shared_memory_11[l_413];
const float l_415 = shared_memory_11[l_411];
const float l_416 = l_415 + l_414;
shared_memory_11[l_411] = l_416;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_417 = l_1 < uint(1);
if (l_417) {
const uint l_418 = l_387 + uint(1);
const float l_419 = shared_memory_11[l_418];
const float l_420 = shared_memory_11[l_387];
const float l_421 = l_420 + l_419;
shared_memory_11[l_387] = l_421;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_422 = shared_memory_11[l_387];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_423 = l_1 == uint(0);
const bool l_424 = l_14 < l_2;
const bool l_425 = l_423 && l_424;
if (l_425) {
const uint l_426 = l_344 * l_4;
const uint l_427 = l_426 + l_341;
const uint l_428 = l_427 * l_2;
const uint l_429 = l_428 + l_14;
const bfloat l_430 = bfloat(l_422);
buffer_6[l_429] = l_430;
}
l_mut_16 = l_mut_16 + uint(1);
}
}

}
