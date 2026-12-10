#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[16];
};

[[kernel]]
void moe_afq_grouped_proj_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    const device uint * buffer_1 [[buffer(1)]],
    const device float * buffer_2 [[buffer(2)]],
    const device float * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    const device uint * buffer_5 [[buffer(5)]],
    device float * buffer_6 [[buffer(6)]],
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
float l_mut_90;
float l_mut_91;
float l_mut_92;
float l_mut_93;
float l_mut_94;
float l_mut_95;
float l_mut_96;
float l_mut_97;
uint l_mut_112;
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
const float l_87 = buffer_2[l_86];
const uint l_88 = l_26 + l_mut_85;
const float l_89 = buffer_3[l_88];
l_mut_90 = float(0.0);
l_mut_91 = float(0.0);
l_mut_92 = float(0.0);
l_mut_93 = float(0.0);
l_mut_94 = float(0.0);
l_mut_95 = float(0.0);
l_mut_96 = float(0.0);
l_mut_97 = float(0.0);
const uint l_98 = l_mut_85 * l_5;

for (uint l_mut_99 = uint(0); l_mut_99 < l_27; ++l_mut_99) {
const uint l_100 = l_mut_99 * uint(32);
const uint l_101 = l_98 + l_100;
const uint l_102 = l_101 + l_1;
const uint l_103 = l_102 * l_6;
const uint l_104 = l_103 / uint(32);
const uint l_105 = l_103 % uint(32);
const uint l_106 = uint(1) << l_6;
const uint l_107 = l_106 - uint(1);
const uint l_108 = l_23 + l_104;
const uint l_109 = buffer_1[l_108];
const uint l_110 = l_109 >> l_105;
const uint l_111 = l_110 & l_107;
l_mut_112 = l_111;
const uint l_113 = l_105 + l_6;
const bool l_114 = l_113 > uint(32);
if (l_114) {
const uint l_115 = l_23 + l_104;
const uint l_116 = l_115 + uint(1);
const uint l_117 = buffer_1[l_116];
const uint l_118 = uint(32) - l_105;
const uint l_119 = l_117 << l_118;
const uint l_120 = l_119 & l_107;
l_mut_112 = l_mut_112 | l_120;
}
const float l_121 = float(l_mut_112);
const uint l_122 = l_mut_61 + l_102;
const float l_123 = buffer_0[l_122];
const uint l_124 = l_mut_67 + l_102;
const float l_125 = buffer_0[l_124];
const uint l_126 = l_mut_73 + l_102;
const float l_127 = buffer_0[l_126];
const uint l_128 = l_mut_79 + l_102;
const float l_129 = buffer_0[l_128];
const float l_130 = l_121 * l_123;
l_mut_90 = l_mut_90 + l_130;
const float l_131 = l_121 * l_125;
l_mut_91 = l_mut_91 + l_131;
const float l_132 = l_121 * l_127;
l_mut_92 = l_mut_92 + l_132;
const float l_133 = l_121 * l_129;
l_mut_93 = l_mut_93 + l_133;
l_mut_94 = l_mut_94 + l_123;
l_mut_95 = l_mut_95 + l_125;
l_mut_96 = l_mut_96 + l_127;
l_mut_97 = l_mut_97 + l_129;
}
const float l_134 = l_87 * l_mut_90;
const float l_135 = l_89 * l_mut_94;
const float l_136 = l_134 + l_135;
l_mut_81 = l_mut_81 + l_136;
const float l_137 = l_87 * l_mut_91;
const float l_138 = l_89 * l_mut_95;
const float l_139 = l_137 + l_138;
l_mut_82 = l_mut_82 + l_139;
const float l_140 = l_87 * l_mut_92;
const float l_141 = l_89 * l_mut_96;
const float l_142 = l_140 + l_141;
l_mut_83 = l_mut_83 + l_142;
const float l_143 = l_87 * l_mut_93;
const float l_144 = l_89 * l_mut_97;
const float l_145 = l_143 + l_144;
l_mut_84 = l_mut_84 + l_145;
}
const uint l_146 = l_0 * uint(32);
const uint l_147 = l_0 * uint(32);
const uint l_148 = l_147 + l_1;
shared_memory_11[l_148] = l_mut_81;
const uint l_149 = uint(128) + l_147;
const uint l_150 = l_149 + l_1;
shared_memory_11[l_150] = l_mut_82;
const uint l_151 = uint(256) + l_147;
const uint l_152 = l_151 + l_1;
shared_memory_11[l_152] = l_mut_83;
const uint l_153 = uint(384) + l_147;
const uint l_154 = l_153 + l_1;
shared_memory_11[l_154] = l_mut_84;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_155 = l_1 < uint(16);
if (l_155) {
const uint l_156 = l_147 + l_1;
const uint l_157 = l_147 + l_1;
const uint l_158 = l_157 + uint(16);
const float l_159 = shared_memory_11[l_158];
const float l_160 = shared_memory_11[l_156];
const float l_161 = l_160 + l_159;
shared_memory_11[l_156] = l_161;
const uint l_162 = uint(128) + l_147;
const uint l_163 = l_162 + l_1;
const uint l_164 = uint(128) + l_147;
const uint l_165 = l_164 + l_1;
const uint l_166 = l_165 + uint(16);
const float l_167 = shared_memory_11[l_166];
const float l_168 = shared_memory_11[l_163];
const float l_169 = l_168 + l_167;
shared_memory_11[l_163] = l_169;
const uint l_170 = uint(256) + l_147;
const uint l_171 = l_170 + l_1;
const uint l_172 = uint(256) + l_147;
const uint l_173 = l_172 + l_1;
const uint l_174 = l_173 + uint(16);
const float l_175 = shared_memory_11[l_174];
const float l_176 = shared_memory_11[l_171];
const float l_177 = l_176 + l_175;
shared_memory_11[l_171] = l_177;
const uint l_178 = uint(384) + l_147;
const uint l_179 = l_178 + l_1;
const uint l_180 = uint(384) + l_147;
const uint l_181 = l_180 + l_1;
const uint l_182 = l_181 + uint(16);
const float l_183 = shared_memory_11[l_182];
const float l_184 = shared_memory_11[l_179];
const float l_185 = l_184 + l_183;
shared_memory_11[l_179] = l_185;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_186 = l_1 < uint(8);
if (l_186) {
const uint l_187 = l_147 + l_1;
const uint l_188 = l_147 + l_1;
const uint l_189 = l_188 + uint(8);
const float l_190 = shared_memory_11[l_189];
const float l_191 = shared_memory_11[l_187];
const float l_192 = l_191 + l_190;
shared_memory_11[l_187] = l_192;
const uint l_193 = uint(128) + l_147;
const uint l_194 = l_193 + l_1;
const uint l_195 = uint(128) + l_147;
const uint l_196 = l_195 + l_1;
const uint l_197 = l_196 + uint(8);
const float l_198 = shared_memory_11[l_197];
const float l_199 = shared_memory_11[l_194];
const float l_200 = l_199 + l_198;
shared_memory_11[l_194] = l_200;
const uint l_201 = uint(256) + l_147;
const uint l_202 = l_201 + l_1;
const uint l_203 = uint(256) + l_147;
const uint l_204 = l_203 + l_1;
const uint l_205 = l_204 + uint(8);
const float l_206 = shared_memory_11[l_205];
const float l_207 = shared_memory_11[l_202];
const float l_208 = l_207 + l_206;
shared_memory_11[l_202] = l_208;
const uint l_209 = uint(384) + l_147;
const uint l_210 = l_209 + l_1;
const uint l_211 = uint(384) + l_147;
const uint l_212 = l_211 + l_1;
const uint l_213 = l_212 + uint(8);
const float l_214 = shared_memory_11[l_213];
const float l_215 = shared_memory_11[l_210];
const float l_216 = l_215 + l_214;
shared_memory_11[l_210] = l_216;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_217 = l_1 < uint(4);
if (l_217) {
const uint l_218 = l_147 + l_1;
const uint l_219 = l_147 + l_1;
const uint l_220 = l_219 + uint(4);
const float l_221 = shared_memory_11[l_220];
const float l_222 = shared_memory_11[l_218];
const float l_223 = l_222 + l_221;
shared_memory_11[l_218] = l_223;
const uint l_224 = uint(128) + l_147;
const uint l_225 = l_224 + l_1;
const uint l_226 = uint(128) + l_147;
const uint l_227 = l_226 + l_1;
const uint l_228 = l_227 + uint(4);
const float l_229 = shared_memory_11[l_228];
const float l_230 = shared_memory_11[l_225];
const float l_231 = l_230 + l_229;
shared_memory_11[l_225] = l_231;
const uint l_232 = uint(256) + l_147;
const uint l_233 = l_232 + l_1;
const uint l_234 = uint(256) + l_147;
const uint l_235 = l_234 + l_1;
const uint l_236 = l_235 + uint(4);
const float l_237 = shared_memory_11[l_236];
const float l_238 = shared_memory_11[l_233];
const float l_239 = l_238 + l_237;
shared_memory_11[l_233] = l_239;
const uint l_240 = uint(384) + l_147;
const uint l_241 = l_240 + l_1;
const uint l_242 = uint(384) + l_147;
const uint l_243 = l_242 + l_1;
const uint l_244 = l_243 + uint(4);
const float l_245 = shared_memory_11[l_244];
const float l_246 = shared_memory_11[l_241];
const float l_247 = l_246 + l_245;
shared_memory_11[l_241] = l_247;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_248 = l_1 < uint(2);
if (l_248) {
const uint l_249 = l_147 + l_1;
const uint l_250 = l_147 + l_1;
const uint l_251 = l_250 + uint(2);
const float l_252 = shared_memory_11[l_251];
const float l_253 = shared_memory_11[l_249];
const float l_254 = l_253 + l_252;
shared_memory_11[l_249] = l_254;
const uint l_255 = uint(128) + l_147;
const uint l_256 = l_255 + l_1;
const uint l_257 = uint(128) + l_147;
const uint l_258 = l_257 + l_1;
const uint l_259 = l_258 + uint(2);
const float l_260 = shared_memory_11[l_259];
const float l_261 = shared_memory_11[l_256];
const float l_262 = l_261 + l_260;
shared_memory_11[l_256] = l_262;
const uint l_263 = uint(256) + l_147;
const uint l_264 = l_263 + l_1;
const uint l_265 = uint(256) + l_147;
const uint l_266 = l_265 + l_1;
const uint l_267 = l_266 + uint(2);
const float l_268 = shared_memory_11[l_267];
const float l_269 = shared_memory_11[l_264];
const float l_270 = l_269 + l_268;
shared_memory_11[l_264] = l_270;
const uint l_271 = uint(384) + l_147;
const uint l_272 = l_271 + l_1;
const uint l_273 = uint(384) + l_147;
const uint l_274 = l_273 + l_1;
const uint l_275 = l_274 + uint(2);
const float l_276 = shared_memory_11[l_275];
const float l_277 = shared_memory_11[l_272];
const float l_278 = l_277 + l_276;
shared_memory_11[l_272] = l_278;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_279 = l_1 < uint(1);
if (l_279) {
const uint l_280 = l_147 + uint(1);
const float l_281 = shared_memory_11[l_280];
const float l_282 = shared_memory_11[l_147];
const float l_283 = l_282 + l_281;
shared_memory_11[l_147] = l_283;
const uint l_284 = uint(128) + l_147;
const uint l_285 = uint(128) + l_147;
const uint l_286 = l_285 + uint(1);
const float l_287 = shared_memory_11[l_286];
const float l_288 = shared_memory_11[l_284];
const float l_289 = l_288 + l_287;
shared_memory_11[l_284] = l_289;
const uint l_290 = uint(256) + l_147;
const uint l_291 = uint(256) + l_147;
const uint l_292 = l_291 + uint(1);
const float l_293 = shared_memory_11[l_292];
const float l_294 = shared_memory_11[l_290];
const float l_295 = l_294 + l_293;
shared_memory_11[l_290] = l_295;
const uint l_296 = uint(384) + l_147;
const uint l_297 = uint(384) + l_147;
const uint l_298 = l_297 + uint(1);
const float l_299 = shared_memory_11[l_298];
const float l_300 = shared_memory_11[l_296];
const float l_301 = l_300 + l_299;
shared_memory_11[l_296] = l_301;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_302 = shared_memory_11[l_146];
const uint l_303 = uint(128) + l_146;
const float l_304 = shared_memory_11[l_303];
const uint l_305 = uint(256) + l_146;
const float l_306 = shared_memory_11[l_305];
const uint l_307 = uint(384) + l_146;
const float l_308 = shared_memory_11[l_307];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_309 = l_1 == uint(0);
const bool l_310 = l_14 < l_2;
const bool l_311 = l_309 && l_310;
if (l_311) {
const uint l_312 = l_35 * l_4;
const uint l_313 = l_312 + l_32;
const uint l_314 = l_313 * l_2;
const uint l_315 = l_314 + l_14;
buffer_6[l_315] = l_302;
const uint l_316 = l_42 * l_4;
const uint l_317 = l_316 + l_38;
const uint l_318 = l_317 * l_2;
const uint l_319 = l_318 + l_14;
buffer_6[l_319] = l_304;
const uint l_320 = l_49 * l_4;
const uint l_321 = l_320 + l_45;
const uint l_322 = l_321 * l_2;
const uint l_323 = l_322 + l_14;
buffer_6[l_323] = l_306;
const uint l_324 = l_56 * l_4;
const uint l_325 = l_324 + l_52;
const uint l_326 = l_325 * l_2;
const uint l_327 = l_326 + l_14;
buffer_6[l_327] = l_308;
}
l_mut_16 = l_mut_16 + uint(4);
}
while (true) {
const bool l_328 = l_mut_16 < l_10;
const bool l_329 = !l_328;
if (l_329) {
break;}
const uint l_330 = l_mut_16 * uint(2);
const uint l_331 = buffer_5[l_330];
const uint l_332 = l_mut_16 * uint(2);
const uint l_333 = l_332 + uint(1);
const uint l_334 = buffer_5[l_333];
const bool l_335 = l_7 != uint(0);
if (l_335) {
const uint l_336 = l_334 * l_4;
const uint l_337 = l_336 + l_331;
const uint l_338 = l_337 * l_3;
l_mut_112 = l_338;
} else {
const uint l_339 = l_334 * l_3;
l_mut_112 = l_339;
}
l_mut_97 = float(0.0);

for (uint l_mut_340 = uint(0); l_mut_340 < l_20; ++l_mut_340) {
const uint l_341 = l_26 + l_mut_340;
const float l_342 = buffer_2[l_341];
const uint l_343 = l_26 + l_mut_340;
const float l_344 = buffer_3[l_343];
l_mut_96 = float(0.0);
l_mut_95 = float(0.0);
const uint l_345 = l_mut_340 * l_5;

for (uint l_mut_346 = uint(0); l_mut_346 < l_27; ++l_mut_346) {
const uint l_347 = l_mut_346 * uint(32);
const uint l_348 = l_345 + l_347;
const uint l_349 = l_348 + l_1;
const uint l_350 = l_349 * l_6;
const uint l_351 = l_350 / uint(32);
const uint l_352 = l_350 % uint(32);
const uint l_353 = uint(1) << l_6;
const uint l_354 = l_353 - uint(1);
const uint l_355 = l_23 + l_351;
const uint l_356 = buffer_1[l_355];
const uint l_357 = l_356 >> l_352;
const uint l_358 = l_357 & l_354;
l_mut_79 = l_358;
const uint l_359 = l_352 + l_6;
const bool l_360 = l_359 > uint(32);
if (l_360) {
const uint l_361 = l_23 + l_351;
const uint l_362 = l_361 + uint(1);
const uint l_363 = buffer_1[l_362];
const uint l_364 = uint(32) - l_352;
const uint l_365 = l_363 << l_364;
const uint l_366 = l_365 & l_354;
l_mut_79 = l_mut_79 | l_366;
}
const float l_367 = float(l_mut_79);
const uint l_368 = l_mut_112 + l_349;
const float l_369 = buffer_0[l_368];
const float l_370 = l_367 * l_369;
l_mut_96 = l_mut_96 + l_370;
l_mut_95 = l_mut_95 + l_369;
}
const float l_371 = l_342 * l_mut_96;
const float l_372 = l_344 * l_mut_95;
const float l_373 = l_371 + l_372;
l_mut_97 = l_mut_97 + l_373;
}
const uint l_374 = l_0 * uint(32);
const uint l_375 = l_374 + l_1;
shared_memory_11[l_375] = l_mut_97;
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_376 = l_1 < uint(16);
if (l_376) {
const uint l_377 = l_374 + l_1;
const uint l_378 = l_374 + l_1;
const uint l_379 = l_378 + uint(16);
const float l_380 = shared_memory_11[l_379];
const float l_381 = shared_memory_11[l_377];
const float l_382 = l_381 + l_380;
shared_memory_11[l_377] = l_382;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_383 = l_1 < uint(8);
if (l_383) {
const uint l_384 = l_374 + l_1;
const uint l_385 = l_374 + l_1;
const uint l_386 = l_385 + uint(8);
const float l_387 = shared_memory_11[l_386];
const float l_388 = shared_memory_11[l_384];
const float l_389 = l_388 + l_387;
shared_memory_11[l_384] = l_389;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_390 = l_1 < uint(4);
if (l_390) {
const uint l_391 = l_374 + l_1;
const uint l_392 = l_374 + l_1;
const uint l_393 = l_392 + uint(4);
const float l_394 = shared_memory_11[l_393];
const float l_395 = shared_memory_11[l_391];
const float l_396 = l_395 + l_394;
shared_memory_11[l_391] = l_396;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_397 = l_1 < uint(2);
if (l_397) {
const uint l_398 = l_374 + l_1;
const uint l_399 = l_374 + l_1;
const uint l_400 = l_399 + uint(2);
const float l_401 = shared_memory_11[l_400];
const float l_402 = shared_memory_11[l_398];
const float l_403 = l_402 + l_401;
shared_memory_11[l_398] = l_403;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_404 = l_1 < uint(1);
if (l_404) {
const uint l_405 = l_374 + uint(1);
const float l_406 = shared_memory_11[l_405];
const float l_407 = shared_memory_11[l_374];
const float l_408 = l_407 + l_406;
shared_memory_11[l_374] = l_408;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_409 = shared_memory_11[l_374];
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool l_410 = l_1 == uint(0);
const bool l_411 = l_14 < l_2;
const bool l_412 = l_410 && l_411;
if (l_412) {
const uint l_413 = l_334 * l_4;
const uint l_414 = l_413 + l_331;
const uint l_415 = l_414 * l_2;
const uint l_416 = l_415 + l_14;
buffer_6[l_416] = l_409;
}
l_mut_16 = l_mut_16 + uint(1);
}
}

}
