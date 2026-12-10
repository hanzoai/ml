#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void moe_mxfp4_grouped_proj_f_f32(
    const device uint * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    device float * buffer_5 [[buffer(5)]],
    const device uint * buffer_6 [[buffer(6)]],
    constant info_st& info [[buffer(7)]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
threadgroup uchar dynamic_shared_mem[2048];
// Shared array size: 512, 2048 bytes
threadgroup float* shared_memory_9 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
uint l_mut_14;
uint l_mut_57;
uint l_mut_63;
uint l_mut_69;
uint l_mut_75;
float l_mut_77;
float l_mut_78;
float l_mut_79;
float l_mut_80;
float l_mut_89;
float l_mut_111;
float l_mut_119;
const uint l_0 = thread_pos_in_threadgroup.x / uint(32);
const uint l_1 = thread_pos_in_threadgroup.x % uint(32);
const uint l_2 = buffer_6[uint(1)];
const uint l_3 = buffer_6[uint(2)];
const uint l_4 = buffer_6[uint(3)];
const uint l_5 = buffer_6[uint(4)];
const uint l_6 = buffer_3[threadgroup_pos_in_grid.y];
const uint l_7 = threadgroup_pos_in_grid.y + uint(1);
const uint l_8 = buffer_3[l_7];
const bool l_10 = l_6 < l_8;
if (l_10) {
const uint l_11 = threadgroup_pos_in_grid.x * uint(4);
const uint l_12 = l_11 + l_0;
const bool l_13 = l_12 < l_2;
if (l_13) {
l_mut_14 = l_12;
} else {
const uint l_15 = l_2 - uint(1);
l_mut_14 = l_15;
}
const uint l_16 = l_3 / uint(8);
const uint l_17 = l_3 / uint(32);
const uint l_18 = threadgroup_pos_in_grid.y * l_2;
const uint l_19 = l_18 + l_mut_14;
const uint l_20 = l_19 * l_16;
const uint l_21 = threadgroup_pos_in_grid.y * l_2;
const uint l_22 = l_21 + l_mut_14;
const uint l_23 = l_22 * l_17;
l_mut_14 = l_6;
while (true) {
const uint l_24 = l_mut_14 + uint(4);
const bool l_25 = l_24 <= l_8;
const bool l_26 = !l_25;
if (l_26) {
break;}
const uint l_27 = l_mut_14 * uint(2);
const uint l_28 = buffer_4[l_27];
const uint l_29 = l_mut_14 * uint(2);
const uint l_30 = l_29 + uint(1);
const uint l_31 = buffer_4[l_30];
const uint l_32 = l_mut_14 + uint(1);
const uint l_33 = l_32 * uint(2);
const uint l_34 = buffer_4[l_33];
const uint l_35 = l_mut_14 + uint(1);
const uint l_36 = l_35 * uint(2);
const uint l_37 = l_36 + uint(1);
const uint l_38 = buffer_4[l_37];
const uint l_39 = l_mut_14 + uint(2);
const uint l_40 = l_39 * uint(2);
const uint l_41 = buffer_4[l_40];
const uint l_42 = l_mut_14 + uint(2);
const uint l_43 = l_42 * uint(2);
const uint l_44 = l_43 + uint(1);
const uint l_45 = buffer_4[l_44];
const uint l_46 = l_mut_14 + uint(3);
const uint l_47 = l_46 * uint(2);
const uint l_48 = buffer_4[l_47];
const uint l_49 = l_mut_14 + uint(3);
const uint l_50 = l_49 * uint(2);
const uint l_51 = l_50 + uint(1);
const uint l_52 = buffer_4[l_51];
const bool l_53 = l_5 != uint(0);
if (l_53) {
const uint l_54 = l_31 * l_4;
const uint l_55 = l_54 + l_28;
const uint l_56 = l_55 * l_3;
l_mut_57 = l_56;
} else {
const uint l_58 = l_31 * l_3;
l_mut_57 = l_58;
}
const bool l_59 = l_5 != uint(0);
if (l_59) {
const uint l_60 = l_38 * l_4;
const uint l_61 = l_60 + l_34;
const uint l_62 = l_61 * l_3;
l_mut_63 = l_62;
} else {
const uint l_64 = l_38 * l_3;
l_mut_63 = l_64;
}
const bool l_65 = l_5 != uint(0);
if (l_65) {
const uint l_66 = l_45 * l_4;
const uint l_67 = l_66 + l_41;
const uint l_68 = l_67 * l_3;
l_mut_69 = l_68;
} else {
const uint l_70 = l_45 * l_3;
l_mut_69 = l_70;
}
const bool l_71 = l_5 != uint(0);
if (l_71) {
const uint l_72 = l_52 * l_4;
const uint l_73 = l_72 + l_48;
const uint l_74 = l_73 * l_3;
l_mut_75 = l_74;
} else {
const uint l_76 = l_52 * l_3;
l_mut_75 = l_76;
}
l_mut_77 = float(0.0);
l_mut_78 = float(0.0);
l_mut_79 = float(0.0);
l_mut_80 = float(0.0);

for (uint l_mut_81 = uint(0); l_mut_81 < l_17; ++l_mut_81) {
const uint l_82 = l_23 + l_mut_81;
const uint l_83 = l_82 / uint(4);
const uint l_84 = buffer_1[l_83];
const uint l_85 = l_82 % uint(4);
const uint l_86 = l_85 * uint(8);
const uint l_87 = l_84 >> l_86;
const uint l_88 = l_87 & uint(255);
l_mut_89 = float(0.0);
const bool l_90 = l_88 == uint(0);
if (l_90) {
const uint l_91_bits = uint(4194304);
const float l_91 = reinterpret_cast<thread float const&>(l_91_bits);
l_mut_89 = l_91;
} else {
const bool l_92 = l_88 < uint(255);
if (l_92) {
const uint l_93 = l_88 << uint(23);
const float l_94 = reinterpret_cast<thread float const&>(l_93);
l_mut_89 = l_94;
}
}
const uint l_95 = l_mut_81 * uint(32);
const uint l_96 = l_95 + l_1;
const uint l_97 = l_96 / uint(8);
const uint l_98 = l_20 + l_97;
const uint l_99 = buffer_0[l_98];
const uint l_100 = l_96 % uint(8);
const uint l_101 = l_100 * uint(4);
const uint l_102 = l_99 >> l_101;
const uint l_103 = l_102 & uint(15);
const uint l_104 = l_103 & uint(7);
const uint l_105 = l_104 >> uint(1);
const uint l_106 = l_105 & uint(3);
const uint l_107 = l_104 & uint(1);
const bool l_108 = l_106 == uint(0);
if (l_108) {
const float l_109 = float(l_107);
const float l_110 = l_109 * float(0.5);
l_mut_111 = l_110;
} else {
const uint l_112 = l_106 - uint(1);
const uint l_113 = uint(1) << l_112;
const float l_114 = float(l_113);
const float l_115 = float(l_107);
const float l_116 = float(0.5) * l_115;
const float l_117 = float(1.0) + l_116;
const float l_118 = l_114 * l_117;
l_mut_111 = l_118;
}
l_mut_119 = l_mut_111;
const uint l_120 = l_103 & uint(8);
const bool l_121 = l_120 != uint(0);
if (l_121) {
const float l_122 = -l_mut_119;
l_mut_119 = l_122;
}
const float l_123 = l_mut_89 * l_mut_119;
const uint l_124 = l_mut_57 + l_96;
const float l_125 = buffer_2[l_124];
const float l_126 = l_123 * l_125;
l_mut_77 = l_mut_77 + l_126;
const uint l_127 = l_mut_63 + l_96;
const float l_128 = buffer_2[l_127];
const float l_129 = l_123 * l_128;
l_mut_78 = l_mut_78 + l_129;
const uint l_130 = l_mut_69 + l_96;
const float l_131 = buffer_2[l_130];
const float l_132 = l_123 * l_131;
l_mut_79 = l_mut_79 + l_132;
const uint l_133 = l_mut_75 + l_96;
const float l_134 = buffer_2[l_133];
const float l_135 = l_123 * l_134;
l_mut_80 = l_mut_80 + l_135;
}
const uint l_136 = l_0 * uint(32);
const uint l_137 = l_0 * uint(32);
const uint l_138 = l_137 + l_1;
shared_memory_9[l_138] = l_mut_77;
const uint l_139 = uint(128) + l_137;
const uint l_140 = l_139 + l_1;
shared_memory_9[l_140] = l_mut_78;
const uint l_141 = uint(256) + l_137;
const uint l_142 = l_141 + l_1;
shared_memory_9[l_142] = l_mut_79;
const uint l_143 = uint(384) + l_137;
const uint l_144 = l_143 + l_1;
shared_memory_9[l_144] = l_mut_80;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_145 = l_1 < uint(16);
if (l_145) {
const uint l_146 = l_137 + l_1;
const uint l_147 = l_137 + l_1;
const uint l_148 = l_147 + uint(16);
const float l_149 = shared_memory_9[l_148];
const float l_150 = shared_memory_9[l_146];
const float l_151 = l_150 + l_149;
shared_memory_9[l_146] = l_151;
const uint l_152 = uint(128) + l_137;
const uint l_153 = l_152 + l_1;
const uint l_154 = uint(128) + l_137;
const uint l_155 = l_154 + l_1;
const uint l_156 = l_155 + uint(16);
const float l_157 = shared_memory_9[l_156];
const float l_158 = shared_memory_9[l_153];
const float l_159 = l_158 + l_157;
shared_memory_9[l_153] = l_159;
const uint l_160 = uint(256) + l_137;
const uint l_161 = l_160 + l_1;
const uint l_162 = uint(256) + l_137;
const uint l_163 = l_162 + l_1;
const uint l_164 = l_163 + uint(16);
const float l_165 = shared_memory_9[l_164];
const float l_166 = shared_memory_9[l_161];
const float l_167 = l_166 + l_165;
shared_memory_9[l_161] = l_167;
const uint l_168 = uint(384) + l_137;
const uint l_169 = l_168 + l_1;
const uint l_170 = uint(384) + l_137;
const uint l_171 = l_170 + l_1;
const uint l_172 = l_171 + uint(16);
const float l_173 = shared_memory_9[l_172];
const float l_174 = shared_memory_9[l_169];
const float l_175 = l_174 + l_173;
shared_memory_9[l_169] = l_175;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_176 = l_1 < uint(8);
if (l_176) {
const uint l_177 = l_137 + l_1;
const uint l_178 = l_137 + l_1;
const uint l_179 = l_178 + uint(8);
const float l_180 = shared_memory_9[l_179];
const float l_181 = shared_memory_9[l_177];
const float l_182 = l_181 + l_180;
shared_memory_9[l_177] = l_182;
const uint l_183 = uint(128) + l_137;
const uint l_184 = l_183 + l_1;
const uint l_185 = uint(128) + l_137;
const uint l_186 = l_185 + l_1;
const uint l_187 = l_186 + uint(8);
const float l_188 = shared_memory_9[l_187];
const float l_189 = shared_memory_9[l_184];
const float l_190 = l_189 + l_188;
shared_memory_9[l_184] = l_190;
const uint l_191 = uint(256) + l_137;
const uint l_192 = l_191 + l_1;
const uint l_193 = uint(256) + l_137;
const uint l_194 = l_193 + l_1;
const uint l_195 = l_194 + uint(8);
const float l_196 = shared_memory_9[l_195];
const float l_197 = shared_memory_9[l_192];
const float l_198 = l_197 + l_196;
shared_memory_9[l_192] = l_198;
const uint l_199 = uint(384) + l_137;
const uint l_200 = l_199 + l_1;
const uint l_201 = uint(384) + l_137;
const uint l_202 = l_201 + l_1;
const uint l_203 = l_202 + uint(8);
const float l_204 = shared_memory_9[l_203];
const float l_205 = shared_memory_9[l_200];
const float l_206 = l_205 + l_204;
shared_memory_9[l_200] = l_206;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_207 = l_1 < uint(4);
if (l_207) {
const uint l_208 = l_137 + l_1;
const uint l_209 = l_137 + l_1;
const uint l_210 = l_209 + uint(4);
const float l_211 = shared_memory_9[l_210];
const float l_212 = shared_memory_9[l_208];
const float l_213 = l_212 + l_211;
shared_memory_9[l_208] = l_213;
const uint l_214 = uint(128) + l_137;
const uint l_215 = l_214 + l_1;
const uint l_216 = uint(128) + l_137;
const uint l_217 = l_216 + l_1;
const uint l_218 = l_217 + uint(4);
const float l_219 = shared_memory_9[l_218];
const float l_220 = shared_memory_9[l_215];
const float l_221 = l_220 + l_219;
shared_memory_9[l_215] = l_221;
const uint l_222 = uint(256) + l_137;
const uint l_223 = l_222 + l_1;
const uint l_224 = uint(256) + l_137;
const uint l_225 = l_224 + l_1;
const uint l_226 = l_225 + uint(4);
const float l_227 = shared_memory_9[l_226];
const float l_228 = shared_memory_9[l_223];
const float l_229 = l_228 + l_227;
shared_memory_9[l_223] = l_229;
const uint l_230 = uint(384) + l_137;
const uint l_231 = l_230 + l_1;
const uint l_232 = uint(384) + l_137;
const uint l_233 = l_232 + l_1;
const uint l_234 = l_233 + uint(4);
const float l_235 = shared_memory_9[l_234];
const float l_236 = shared_memory_9[l_231];
const float l_237 = l_236 + l_235;
shared_memory_9[l_231] = l_237;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_238 = l_1 < uint(2);
if (l_238) {
const uint l_239 = l_137 + l_1;
const uint l_240 = l_137 + l_1;
const uint l_241 = l_240 + uint(2);
const float l_242 = shared_memory_9[l_241];
const float l_243 = shared_memory_9[l_239];
const float l_244 = l_243 + l_242;
shared_memory_9[l_239] = l_244;
const uint l_245 = uint(128) + l_137;
const uint l_246 = l_245 + l_1;
const uint l_247 = uint(128) + l_137;
const uint l_248 = l_247 + l_1;
const uint l_249 = l_248 + uint(2);
const float l_250 = shared_memory_9[l_249];
const float l_251 = shared_memory_9[l_246];
const float l_252 = l_251 + l_250;
shared_memory_9[l_246] = l_252;
const uint l_253 = uint(256) + l_137;
const uint l_254 = l_253 + l_1;
const uint l_255 = uint(256) + l_137;
const uint l_256 = l_255 + l_1;
const uint l_257 = l_256 + uint(2);
const float l_258 = shared_memory_9[l_257];
const float l_259 = shared_memory_9[l_254];
const float l_260 = l_259 + l_258;
shared_memory_9[l_254] = l_260;
const uint l_261 = uint(384) + l_137;
const uint l_262 = l_261 + l_1;
const uint l_263 = uint(384) + l_137;
const uint l_264 = l_263 + l_1;
const uint l_265 = l_264 + uint(2);
const float l_266 = shared_memory_9[l_265];
const float l_267 = shared_memory_9[l_262];
const float l_268 = l_267 + l_266;
shared_memory_9[l_262] = l_268;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_269 = l_1 < uint(1);
if (l_269) {
const uint l_270 = l_137 + uint(1);
const float l_271 = shared_memory_9[l_270];
const float l_272 = shared_memory_9[l_137];
const float l_273 = l_272 + l_271;
shared_memory_9[l_137] = l_273;
const uint l_274 = uint(128) + l_137;
const uint l_275 = uint(128) + l_137;
const uint l_276 = l_275 + uint(1);
const float l_277 = shared_memory_9[l_276];
const float l_278 = shared_memory_9[l_274];
const float l_279 = l_278 + l_277;
shared_memory_9[l_274] = l_279;
const uint l_280 = uint(256) + l_137;
const uint l_281 = uint(256) + l_137;
const uint l_282 = l_281 + uint(1);
const float l_283 = shared_memory_9[l_282];
const float l_284 = shared_memory_9[l_280];
const float l_285 = l_284 + l_283;
shared_memory_9[l_280] = l_285;
const uint l_286 = uint(384) + l_137;
const uint l_287 = uint(384) + l_137;
const uint l_288 = l_287 + uint(1);
const float l_289 = shared_memory_9[l_288];
const float l_290 = shared_memory_9[l_286];
const float l_291 = l_290 + l_289;
shared_memory_9[l_286] = l_291;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_292 = shared_memory_9[l_136];
const uint l_293 = uint(128) + l_136;
const float l_294 = shared_memory_9[l_293];
const uint l_295 = uint(256) + l_136;
const float l_296 = shared_memory_9[l_295];
const uint l_297 = uint(384) + l_136;
const float l_298 = shared_memory_9[l_297];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_299 = l_1 == uint(0);
const bool l_300 = l_12 < l_2;
const bool l_301 = l_299 && l_300;
if (l_301) {
const uint l_302 = l_31 * l_4;
const uint l_303 = l_302 + l_28;
const uint l_304 = l_303 * l_2;
const uint l_305 = l_304 + l_12;
buffer_5[l_305] = l_292;
const uint l_306 = l_38 * l_4;
const uint l_307 = l_306 + l_34;
const uint l_308 = l_307 * l_2;
const uint l_309 = l_308 + l_12;
buffer_5[l_309] = l_294;
const uint l_310 = l_45 * l_4;
const uint l_311 = l_310 + l_41;
const uint l_312 = l_311 * l_2;
const uint l_313 = l_312 + l_12;
buffer_5[l_313] = l_296;
const uint l_314 = l_52 * l_4;
const uint l_315 = l_314 + l_48;
const uint l_316 = l_315 * l_2;
const uint l_317 = l_316 + l_12;
buffer_5[l_317] = l_298;
}
l_mut_14 = l_mut_14 + uint(4);
}
while (true) {
const bool l_318 = l_mut_14 < l_8;
const bool l_319 = !l_318;
if (l_319) {
break;}
const uint l_320 = l_mut_14 * uint(2);
const uint l_321 = buffer_4[l_320];
const uint l_322 = l_mut_14 * uint(2);
const uint l_323 = l_322 + uint(1);
const uint l_324 = buffer_4[l_323];
const bool l_325 = l_5 != uint(0);
if (l_325) {
const uint l_326 = l_324 * l_4;
const uint l_327 = l_326 + l_321;
const uint l_328 = l_327 * l_3;
l_mut_75 = l_328;
} else {
const uint l_329 = l_324 * l_3;
l_mut_75 = l_329;
}
l_mut_119 = float(0.0);

for (uint l_mut_330 = uint(0); l_mut_330 < l_17; ++l_mut_330) {
const uint l_331 = l_23 + l_mut_330;
const uint l_332 = l_331 / uint(4);
const uint l_333 = buffer_1[l_332];
const uint l_334 = l_331 % uint(4);
const uint l_335 = l_334 * uint(8);
const uint l_336 = l_333 >> l_335;
const uint l_337 = l_336 & uint(255);
l_mut_111 = float(0.0);
const bool l_338 = l_337 == uint(0);
if (l_338) {
const uint l_339_bits = uint(4194304);
const float l_339 = reinterpret_cast<thread float const&>(l_339_bits);
l_mut_111 = l_339;
} else {
const bool l_340 = l_337 < uint(255);
if (l_340) {
const uint l_341 = l_337 << uint(23);
const float l_342 = reinterpret_cast<thread float const&>(l_341);
l_mut_111 = l_342;
}
}
const uint l_343 = l_mut_330 * uint(32);
const uint l_344 = l_343 + l_1;
const uint l_345 = l_344 / uint(8);
const uint l_346 = l_20 + l_345;
const uint l_347 = buffer_0[l_346];
const uint l_348 = l_344 % uint(8);
const uint l_349 = l_348 * uint(4);
const uint l_350 = l_347 >> l_349;
const uint l_351 = l_350 & uint(15);
const uint l_352 = l_351 & uint(7);
const uint l_353 = l_352 >> uint(1);
const uint l_354 = l_353 & uint(3);
const uint l_355 = l_352 & uint(1);
const bool l_356 = l_354 == uint(0);
if (l_356) {
const float l_357 = float(l_355);
const float l_358 = l_357 * float(0.5);
l_mut_89 = l_358;
} else {
const uint l_359 = l_354 - uint(1);
const uint l_360 = uint(1) << l_359;
const float l_361 = float(l_360);
const float l_362 = float(l_355);
const float l_363 = float(0.5) * l_362;
const float l_364 = float(1.0) + l_363;
const float l_365 = l_361 * l_364;
l_mut_89 = l_365;
}
l_mut_80 = l_mut_89;
const uint l_366 = l_351 & uint(8);
const bool l_367 = l_366 != uint(0);
if (l_367) {
const float l_368 = -l_mut_80;
l_mut_80 = l_368;
}
const float l_369 = l_mut_111 * l_mut_80;
const uint l_370 = l_mut_75 + l_344;
const float l_371 = buffer_2[l_370];
const float l_372 = l_369 * l_371;
l_mut_119 = l_mut_119 + l_372;
}
const uint l_373 = l_0 * uint(32);
const uint l_374 = l_373 + l_1;
shared_memory_9[l_374] = l_mut_119;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_375 = l_1 < uint(16);
if (l_375) {
const uint l_376 = l_373 + l_1;
const uint l_377 = l_373 + l_1;
const uint l_378 = l_377 + uint(16);
const float l_379 = shared_memory_9[l_378];
const float l_380 = shared_memory_9[l_376];
const float l_381 = l_380 + l_379;
shared_memory_9[l_376] = l_381;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_382 = l_1 < uint(8);
if (l_382) {
const uint l_383 = l_373 + l_1;
const uint l_384 = l_373 + l_1;
const uint l_385 = l_384 + uint(8);
const float l_386 = shared_memory_9[l_385];
const float l_387 = shared_memory_9[l_383];
const float l_388 = l_387 + l_386;
shared_memory_9[l_383] = l_388;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_389 = l_1 < uint(4);
if (l_389) {
const uint l_390 = l_373 + l_1;
const uint l_391 = l_373 + l_1;
const uint l_392 = l_391 + uint(4);
const float l_393 = shared_memory_9[l_392];
const float l_394 = shared_memory_9[l_390];
const float l_395 = l_394 + l_393;
shared_memory_9[l_390] = l_395;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_396 = l_1 < uint(2);
if (l_396) {
const uint l_397 = l_373 + l_1;
const uint l_398 = l_373 + l_1;
const uint l_399 = l_398 + uint(2);
const float l_400 = shared_memory_9[l_399];
const float l_401 = shared_memory_9[l_397];
const float l_402 = l_401 + l_400;
shared_memory_9[l_397] = l_402;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_403 = l_1 < uint(1);
if (l_403) {
const uint l_404 = l_373 + uint(1);
const float l_405 = shared_memory_9[l_404];
const float l_406 = shared_memory_9[l_373];
const float l_407 = l_406 + l_405;
shared_memory_9[l_373] = l_407;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_408 = shared_memory_9[l_373];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_409 = l_1 == uint(0);
const bool l_410 = l_12 < l_2;
const bool l_411 = l_409 && l_410;
if (l_411) {
const uint l_412 = l_324 * l_4;
const uint l_413 = l_412 + l_321;
const uint l_414 = l_413 * l_2;
const uint l_415 = l_414 + l_12;
buffer_5[l_415] = l_408;
}
l_mut_14 = l_mut_14 + uint(1);
}
}

}
