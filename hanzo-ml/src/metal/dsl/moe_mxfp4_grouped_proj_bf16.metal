#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void moe_mxfp4_grouped_proj_f_(
    const device uint * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    device bfloat * buffer_5 [[buffer(5)]],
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
const bfloat l_125 = buffer_2[l_124];
const float l_126 = float(l_125);
const float l_127 = l_123 * l_126;
l_mut_77 = l_mut_77 + l_127;
const uint l_128 = l_mut_63 + l_96;
const bfloat l_129 = buffer_2[l_128];
const float l_130 = float(l_129);
const float l_131 = l_123 * l_130;
l_mut_78 = l_mut_78 + l_131;
const uint l_132 = l_mut_69 + l_96;
const bfloat l_133 = buffer_2[l_132];
const float l_134 = float(l_133);
const float l_135 = l_123 * l_134;
l_mut_79 = l_mut_79 + l_135;
const uint l_136 = l_mut_75 + l_96;
const bfloat l_137 = buffer_2[l_136];
const float l_138 = float(l_137);
const float l_139 = l_123 * l_138;
l_mut_80 = l_mut_80 + l_139;
}
const uint l_140 = l_0 * uint(32);
const uint l_141 = l_0 * uint(32);
const uint l_142 = l_141 + l_1;
shared_memory_9[l_142] = l_mut_77;
const uint l_143 = uint(128) + l_141;
const uint l_144 = l_143 + l_1;
shared_memory_9[l_144] = l_mut_78;
const uint l_145 = uint(256) + l_141;
const uint l_146 = l_145 + l_1;
shared_memory_9[l_146] = l_mut_79;
const uint l_147 = uint(384) + l_141;
const uint l_148 = l_147 + l_1;
shared_memory_9[l_148] = l_mut_80;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_149 = l_1 < uint(16);
if (l_149) {
const uint l_150 = l_141 + l_1;
const uint l_151 = l_141 + l_1;
const uint l_152 = l_151 + uint(16);
const float l_153 = shared_memory_9[l_152];
const float l_154 = shared_memory_9[l_150];
const float l_155 = l_154 + l_153;
shared_memory_9[l_150] = l_155;
const uint l_156 = uint(128) + l_141;
const uint l_157 = l_156 + l_1;
const uint l_158 = uint(128) + l_141;
const uint l_159 = l_158 + l_1;
const uint l_160 = l_159 + uint(16);
const float l_161 = shared_memory_9[l_160];
const float l_162 = shared_memory_9[l_157];
const float l_163 = l_162 + l_161;
shared_memory_9[l_157] = l_163;
const uint l_164 = uint(256) + l_141;
const uint l_165 = l_164 + l_1;
const uint l_166 = uint(256) + l_141;
const uint l_167 = l_166 + l_1;
const uint l_168 = l_167 + uint(16);
const float l_169 = shared_memory_9[l_168];
const float l_170 = shared_memory_9[l_165];
const float l_171 = l_170 + l_169;
shared_memory_9[l_165] = l_171;
const uint l_172 = uint(384) + l_141;
const uint l_173 = l_172 + l_1;
const uint l_174 = uint(384) + l_141;
const uint l_175 = l_174 + l_1;
const uint l_176 = l_175 + uint(16);
const float l_177 = shared_memory_9[l_176];
const float l_178 = shared_memory_9[l_173];
const float l_179 = l_178 + l_177;
shared_memory_9[l_173] = l_179;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_180 = l_1 < uint(8);
if (l_180) {
const uint l_181 = l_141 + l_1;
const uint l_182 = l_141 + l_1;
const uint l_183 = l_182 + uint(8);
const float l_184 = shared_memory_9[l_183];
const float l_185 = shared_memory_9[l_181];
const float l_186 = l_185 + l_184;
shared_memory_9[l_181] = l_186;
const uint l_187 = uint(128) + l_141;
const uint l_188 = l_187 + l_1;
const uint l_189 = uint(128) + l_141;
const uint l_190 = l_189 + l_1;
const uint l_191 = l_190 + uint(8);
const float l_192 = shared_memory_9[l_191];
const float l_193 = shared_memory_9[l_188];
const float l_194 = l_193 + l_192;
shared_memory_9[l_188] = l_194;
const uint l_195 = uint(256) + l_141;
const uint l_196 = l_195 + l_1;
const uint l_197 = uint(256) + l_141;
const uint l_198 = l_197 + l_1;
const uint l_199 = l_198 + uint(8);
const float l_200 = shared_memory_9[l_199];
const float l_201 = shared_memory_9[l_196];
const float l_202 = l_201 + l_200;
shared_memory_9[l_196] = l_202;
const uint l_203 = uint(384) + l_141;
const uint l_204 = l_203 + l_1;
const uint l_205 = uint(384) + l_141;
const uint l_206 = l_205 + l_1;
const uint l_207 = l_206 + uint(8);
const float l_208 = shared_memory_9[l_207];
const float l_209 = shared_memory_9[l_204];
const float l_210 = l_209 + l_208;
shared_memory_9[l_204] = l_210;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_211 = l_1 < uint(4);
if (l_211) {
const uint l_212 = l_141 + l_1;
const uint l_213 = l_141 + l_1;
const uint l_214 = l_213 + uint(4);
const float l_215 = shared_memory_9[l_214];
const float l_216 = shared_memory_9[l_212];
const float l_217 = l_216 + l_215;
shared_memory_9[l_212] = l_217;
const uint l_218 = uint(128) + l_141;
const uint l_219 = l_218 + l_1;
const uint l_220 = uint(128) + l_141;
const uint l_221 = l_220 + l_1;
const uint l_222 = l_221 + uint(4);
const float l_223 = shared_memory_9[l_222];
const float l_224 = shared_memory_9[l_219];
const float l_225 = l_224 + l_223;
shared_memory_9[l_219] = l_225;
const uint l_226 = uint(256) + l_141;
const uint l_227 = l_226 + l_1;
const uint l_228 = uint(256) + l_141;
const uint l_229 = l_228 + l_1;
const uint l_230 = l_229 + uint(4);
const float l_231 = shared_memory_9[l_230];
const float l_232 = shared_memory_9[l_227];
const float l_233 = l_232 + l_231;
shared_memory_9[l_227] = l_233;
const uint l_234 = uint(384) + l_141;
const uint l_235 = l_234 + l_1;
const uint l_236 = uint(384) + l_141;
const uint l_237 = l_236 + l_1;
const uint l_238 = l_237 + uint(4);
const float l_239 = shared_memory_9[l_238];
const float l_240 = shared_memory_9[l_235];
const float l_241 = l_240 + l_239;
shared_memory_9[l_235] = l_241;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_242 = l_1 < uint(2);
if (l_242) {
const uint l_243 = l_141 + l_1;
const uint l_244 = l_141 + l_1;
const uint l_245 = l_244 + uint(2);
const float l_246 = shared_memory_9[l_245];
const float l_247 = shared_memory_9[l_243];
const float l_248 = l_247 + l_246;
shared_memory_9[l_243] = l_248;
const uint l_249 = uint(128) + l_141;
const uint l_250 = l_249 + l_1;
const uint l_251 = uint(128) + l_141;
const uint l_252 = l_251 + l_1;
const uint l_253 = l_252 + uint(2);
const float l_254 = shared_memory_9[l_253];
const float l_255 = shared_memory_9[l_250];
const float l_256 = l_255 + l_254;
shared_memory_9[l_250] = l_256;
const uint l_257 = uint(256) + l_141;
const uint l_258 = l_257 + l_1;
const uint l_259 = uint(256) + l_141;
const uint l_260 = l_259 + l_1;
const uint l_261 = l_260 + uint(2);
const float l_262 = shared_memory_9[l_261];
const float l_263 = shared_memory_9[l_258];
const float l_264 = l_263 + l_262;
shared_memory_9[l_258] = l_264;
const uint l_265 = uint(384) + l_141;
const uint l_266 = l_265 + l_1;
const uint l_267 = uint(384) + l_141;
const uint l_268 = l_267 + l_1;
const uint l_269 = l_268 + uint(2);
const float l_270 = shared_memory_9[l_269];
const float l_271 = shared_memory_9[l_266];
const float l_272 = l_271 + l_270;
shared_memory_9[l_266] = l_272;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_273 = l_1 < uint(1);
if (l_273) {
const uint l_274 = l_141 + uint(1);
const float l_275 = shared_memory_9[l_274];
const float l_276 = shared_memory_9[l_141];
const float l_277 = l_276 + l_275;
shared_memory_9[l_141] = l_277;
const uint l_278 = uint(128) + l_141;
const uint l_279 = uint(128) + l_141;
const uint l_280 = l_279 + uint(1);
const float l_281 = shared_memory_9[l_280];
const float l_282 = shared_memory_9[l_278];
const float l_283 = l_282 + l_281;
shared_memory_9[l_278] = l_283;
const uint l_284 = uint(256) + l_141;
const uint l_285 = uint(256) + l_141;
const uint l_286 = l_285 + uint(1);
const float l_287 = shared_memory_9[l_286];
const float l_288 = shared_memory_9[l_284];
const float l_289 = l_288 + l_287;
shared_memory_9[l_284] = l_289;
const uint l_290 = uint(384) + l_141;
const uint l_291 = uint(384) + l_141;
const uint l_292 = l_291 + uint(1);
const float l_293 = shared_memory_9[l_292];
const float l_294 = shared_memory_9[l_290];
const float l_295 = l_294 + l_293;
shared_memory_9[l_290] = l_295;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_296 = shared_memory_9[l_140];
const uint l_297 = uint(128) + l_140;
const float l_298 = shared_memory_9[l_297];
const uint l_299 = uint(256) + l_140;
const float l_300 = shared_memory_9[l_299];
const uint l_301 = uint(384) + l_140;
const float l_302 = shared_memory_9[l_301];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_303 = l_1 == uint(0);
const bool l_304 = l_12 < l_2;
const bool l_305 = l_303 && l_304;
if (l_305) {
const uint l_306 = l_31 * l_4;
const uint l_307 = l_306 + l_28;
const uint l_308 = l_307 * l_2;
const uint l_309 = l_308 + l_12;
const bfloat l_310 = bfloat(l_296);
buffer_5[l_309] = l_310;
const uint l_311 = l_38 * l_4;
const uint l_312 = l_311 + l_34;
const uint l_313 = l_312 * l_2;
const uint l_314 = l_313 + l_12;
const bfloat l_315 = bfloat(l_298);
buffer_5[l_314] = l_315;
const uint l_316 = l_45 * l_4;
const uint l_317 = l_316 + l_41;
const uint l_318 = l_317 * l_2;
const uint l_319 = l_318 + l_12;
const bfloat l_320 = bfloat(l_300);
buffer_5[l_319] = l_320;
const uint l_321 = l_52 * l_4;
const uint l_322 = l_321 + l_48;
const uint l_323 = l_322 * l_2;
const uint l_324 = l_323 + l_12;
const bfloat l_325 = bfloat(l_302);
buffer_5[l_324] = l_325;
}
l_mut_14 = l_mut_14 + uint(4);
}
while (true) {
const bool l_326 = l_mut_14 < l_8;
const bool l_327 = !l_326;
if (l_327) {
break;}
const uint l_328 = l_mut_14 * uint(2);
const uint l_329 = buffer_4[l_328];
const uint l_330 = l_mut_14 * uint(2);
const uint l_331 = l_330 + uint(1);
const uint l_332 = buffer_4[l_331];
const bool l_333 = l_5 != uint(0);
if (l_333) {
const uint l_334 = l_332 * l_4;
const uint l_335 = l_334 + l_329;
const uint l_336 = l_335 * l_3;
l_mut_75 = l_336;
} else {
const uint l_337 = l_332 * l_3;
l_mut_75 = l_337;
}
l_mut_119 = float(0.0);

for (uint l_mut_338 = uint(0); l_mut_338 < l_17; ++l_mut_338) {
const uint l_339 = l_23 + l_mut_338;
const uint l_340 = l_339 / uint(4);
const uint l_341 = buffer_1[l_340];
const uint l_342 = l_339 % uint(4);
const uint l_343 = l_342 * uint(8);
const uint l_344 = l_341 >> l_343;
const uint l_345 = l_344 & uint(255);
l_mut_111 = float(0.0);
const bool l_346 = l_345 == uint(0);
if (l_346) {
const uint l_347_bits = uint(4194304);
const float l_347 = reinterpret_cast<thread float const&>(l_347_bits);
l_mut_111 = l_347;
} else {
const bool l_348 = l_345 < uint(255);
if (l_348) {
const uint l_349 = l_345 << uint(23);
const float l_350 = reinterpret_cast<thread float const&>(l_349);
l_mut_111 = l_350;
}
}
const uint l_351 = l_mut_338 * uint(32);
const uint l_352 = l_351 + l_1;
const uint l_353 = l_352 / uint(8);
const uint l_354 = l_20 + l_353;
const uint l_355 = buffer_0[l_354];
const uint l_356 = l_352 % uint(8);
const uint l_357 = l_356 * uint(4);
const uint l_358 = l_355 >> l_357;
const uint l_359 = l_358 & uint(15);
const uint l_360 = l_359 & uint(7);
const uint l_361 = l_360 >> uint(1);
const uint l_362 = l_361 & uint(3);
const uint l_363 = l_360 & uint(1);
const bool l_364 = l_362 == uint(0);
if (l_364) {
const float l_365 = float(l_363);
const float l_366 = l_365 * float(0.5);
l_mut_89 = l_366;
} else {
const uint l_367 = l_362 - uint(1);
const uint l_368 = uint(1) << l_367;
const float l_369 = float(l_368);
const float l_370 = float(l_363);
const float l_371 = float(0.5) * l_370;
const float l_372 = float(1.0) + l_371;
const float l_373 = l_369 * l_372;
l_mut_89 = l_373;
}
l_mut_80 = l_mut_89;
const uint l_374 = l_359 & uint(8);
const bool l_375 = l_374 != uint(0);
if (l_375) {
const float l_376 = -l_mut_80;
l_mut_80 = l_376;
}
const float l_377 = l_mut_111 * l_mut_80;
const uint l_378 = l_mut_75 + l_352;
const bfloat l_379 = buffer_2[l_378];
const float l_380 = float(l_379);
const float l_381 = l_377 * l_380;
l_mut_119 = l_mut_119 + l_381;
}
const uint l_382 = l_0 * uint(32);
const uint l_383 = l_382 + l_1;
shared_memory_9[l_383] = l_mut_119;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_384 = l_1 < uint(16);
if (l_384) {
const uint l_385 = l_382 + l_1;
const uint l_386 = l_382 + l_1;
const uint l_387 = l_386 + uint(16);
const float l_388 = shared_memory_9[l_387];
const float l_389 = shared_memory_9[l_385];
const float l_390 = l_389 + l_388;
shared_memory_9[l_385] = l_390;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_391 = l_1 < uint(8);
if (l_391) {
const uint l_392 = l_382 + l_1;
const uint l_393 = l_382 + l_1;
const uint l_394 = l_393 + uint(8);
const float l_395 = shared_memory_9[l_394];
const float l_396 = shared_memory_9[l_392];
const float l_397 = l_396 + l_395;
shared_memory_9[l_392] = l_397;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_398 = l_1 < uint(4);
if (l_398) {
const uint l_399 = l_382 + l_1;
const uint l_400 = l_382 + l_1;
const uint l_401 = l_400 + uint(4);
const float l_402 = shared_memory_9[l_401];
const float l_403 = shared_memory_9[l_399];
const float l_404 = l_403 + l_402;
shared_memory_9[l_399] = l_404;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_405 = l_1 < uint(2);
if (l_405) {
const uint l_406 = l_382 + l_1;
const uint l_407 = l_382 + l_1;
const uint l_408 = l_407 + uint(2);
const float l_409 = shared_memory_9[l_408];
const float l_410 = shared_memory_9[l_406];
const float l_411 = l_410 + l_409;
shared_memory_9[l_406] = l_411;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_412 = l_1 < uint(1);
if (l_412) {
const uint l_413 = l_382 + uint(1);
const float l_414 = shared_memory_9[l_413];
const float l_415 = shared_memory_9[l_382];
const float l_416 = l_415 + l_414;
shared_memory_9[l_382] = l_416;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_417 = shared_memory_9[l_382];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_418 = l_1 == uint(0);
const bool l_419 = l_12 < l_2;
const bool l_420 = l_418 && l_419;
if (l_420) {
const uint l_421 = l_332 * l_4;
const uint l_422 = l_421 + l_329;
const uint l_423 = l_422 * l_2;
const uint l_424 = l_423 + l_12;
const bfloat l_425 = bfloat(l_417);
buffer_5[l_424] = l_425;
}
l_mut_14 = l_mut_14 + uint(1);
}
}

}
