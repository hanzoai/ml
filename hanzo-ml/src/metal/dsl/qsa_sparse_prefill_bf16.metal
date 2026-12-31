#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[14];
};

[[kernel]]
void qsa_sparse_prefill_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
    const device bfloat * buffer_1 [[buffer(1)]],
    const device bfloat * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    const device uint * buffer_4 [[buffer(4)]],
    device bfloat * buffer_5 [[buffer(5)]],
    const device uint * buffer_6 [[buffer(6)]],
    constant info_st& info [[buffer(7)]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]],
    uint simd_size [[threads_per_simdgroup]]
) {
uint threads_per_simdgroup_checked = min(simd_size, threads_per_threadgroup.x * threads_per_threadgroup.y * threads_per_threadgroup.z);
threadgroup uchar dynamic_shared_mem[292];
// Shared array size: 8, 32 bytes
threadgroup uint* shared_memory_56 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[0]);
// Shared array size: 1, 4 bytes
threadgroup uint* shared_memory_57 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[32]);
// Shared array size: 64, 256 bytes
threadgroup float* shared_memory_58 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[36]);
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
uint l_mut_66;
uint l_mut_67;
uint l_mut_68;
uint l_mut_72;
uint l_mut_97;
float l_mut_102;
uint l_mut_109;
uint l_mut_122;
float l_mut_220;
const uint l_0 = buffer_6[uint(0)];
const uint l_1 = buffer_6[uint(1)];
const uint l_2 = buffer_6[uint(2)];
const uint l_3 = buffer_6[uint(3)];
const uint l_4 = buffer_6[uint(4)];
const uint l_5 = buffer_6[uint(5)];
const uint l_6 = buffer_6[uint(6)];
const uint l_7 = buffer_6[uint(7)];
const uint l_8 = buffer_6[uint(8)];
const uint l_9 = buffer_6[uint(9)];
const uint l_10 = buffer_6[uint(10)];
const bool l_11 = threadgroup_pos_in_grid.x >= l_1;
const bool l_12 = threadgroup_pos_in_grid.y >= l_0;
const bool l_13 = l_11 || l_12;
if (l_13) {
return;}
const uint l_14 = uint(64) / simd_size;
const uint l_15 = l_1 / l_2;
const uint l_16 = threadgroup_pos_in_grid.x / l_15;
const float l_17 = float(l_3);
const float l_18 = sqrt(l_17);
const float l_19 = float(1.0) / l_18;
const uint l_20 = threadgroup_pos_in_grid.x * l_0;
const uint l_21 = l_20 + threadgroup_pos_in_grid.y;
const uint l_22 = l_21 * l_3;
const uint l_23 = thread_index_in_threadgroup + uint(64);
const uint l_24 = thread_index_in_threadgroup + uint(128);
const uint l_25 = thread_index_in_threadgroup + uint(192);
l_mut_26 = float(0.0);
const bool l_27 = thread_index_in_threadgroup < l_3;
if (l_27) {
const uint l_28 = l_22 + thread_index_in_threadgroup;
const bfloat l_29 = buffer_0[l_28];
const float l_30 = float(l_29);
const float l_31 = l_30 * l_19;
l_mut_26 = l_31;
}
l_mut_32 = float(0.0);
const bool l_33 = l_23 < l_3;
if (l_33) {
const uint l_34 = l_22 + l_23;
const bfloat l_35 = buffer_0[l_34];
const float l_36 = float(l_35);
const float l_37 = l_36 * l_19;
l_mut_32 = l_37;
}
l_mut_38 = float(0.0);
const bool l_39 = l_24 < l_3;
if (l_39) {
const uint l_40 = l_22 + l_24;
const bfloat l_41 = buffer_0[l_40];
const float l_42 = float(l_41);
const float l_43 = l_42 * l_19;
l_mut_38 = l_43;
}
l_mut_44 = float(0.0);
const bool l_45 = l_25 < l_3;
if (l_45) {
const uint l_46 = l_22 + l_25;
const bfloat l_47 = buffer_0[l_46];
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
const uint l_59 = threadgroup_pos_in_grid.y * l_5;
const uint l_60 = l_7 + threadgroup_pos_in_grid.y;
const uint l_61 = l_60 + uint(1);
const uint l_62 = l_61 / l_6;
const uint l_63 = l_62 * l_6;
const uint l_64 = l_60 + uint(1);
const uint l_65 = l_64 - l_63;
l_mut_66 = uint(0);
l_mut_67 = uint(0);
l_mut_68 = uint(0);
while (true) {
const bool l_69 = l_mut_68 == uint(0);
const bool l_70 = !l_69;
if (l_70) {
break;}
const bool l_71 = thread_index_in_threadgroup == uint(0);
if (l_71) {
l_mut_72 = uint(0);
while (true) {
const bool l_73 = l_mut_66 < l_5;
const uint l_74 = l_mut_72 + l_6;
const bool l_75 = l_74 <= uint(8);
const bool l_76 = l_73 && l_75;
const bool l_77 = !l_76;
if (l_77) {
break;}
const uint l_78 = l_59 + l_mut_66;
const uint l_79 = buffer_3[l_78];
const bool l_80 = l_79 == uint(4294967295);
if (l_80) {
l_mut_66 = l_5;
} else {
const uint l_81 = l_79 * l_6;

for (uint l_mut_82 = uint(0); l_mut_82 < l_6; ++l_mut_82) {
const uint l_83 = l_mut_72 + l_mut_82;
const uint l_84 = l_81 + l_mut_82;
shared_memory_56[l_83] = l_84;
}
l_mut_72 = l_mut_72 + l_6;
l_mut_66 = l_mut_66 + uint(1);
}
}
const bool l_85 = l_mut_66 >= l_5;
const bool l_86 = l_mut_67 < l_65;
const bool l_87 = l_85 && l_86;
if (l_87) {
while (true) {
const bool l_88 = l_mut_67 < l_65;
const bool l_89 = l_mut_72 < uint(8);
const bool l_90 = l_88 && l_89;
const bool l_91 = !l_90;
if (l_91) {
break;}
const uint l_92 = l_63 + l_mut_67;
shared_memory_56[l_mut_72] = l_92;
l_mut_72 = l_mut_72 + uint(1);
l_mut_67 = l_mut_67 + uint(1);
}
}
shared_memory_57[uint(0)] = l_mut_72;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l_93 = shared_memory_57[uint(0)];
const bool l_94 = l_93 == uint(0);
if (l_94) {
l_mut_68 = uint(1);
} else {

for (uint l_mut_95 = uint(0); l_mut_95 < l_93; ++l_mut_95) {
const uint l_96 = shared_memory_56[l_mut_95];
l_mut_72 = uint(0);
l_mut_97 = uint(0);
const bool l_98 = l_8 != uint(0);
if (l_98) {
const uint l_99 = l_96 / l_9;
const uint l_100 = buffer_4[l_99];
l_mut_72 = l_100;
const uint l_101 = l_96 % l_9;
l_mut_97 = l_101;
}
l_mut_102 = float(0.0);
const bool l_103 = thread_index_in_threadgroup < l_3;
if (l_103) {
const bool l_104 = l_8 == uint(0);
if (l_104) {
const uint l_105 = l_16 * l_4;
const uint l_106 = l_105 + l_96;
const uint l_107 = l_106 * l_3;
const uint l_108 = l_107 + thread_index_in_threadgroup;
l_mut_109 = l_108;
} else {
const bool l_110 = l_8 == uint(1);
if (l_110) {
const uint l_111 = l_3 / l_10;
const uint l_112 = thread_index_in_threadgroup / l_10;
const uint l_113 = thread_index_in_threadgroup % l_10;
const uint l_114 = l_mut_72 * l_2;
const uint l_115 = l_114 + l_16;
const uint l_116 = l_115 * l_111;
const uint l_117 = l_116 + l_112;
const uint l_118 = l_117 * l_9;
const uint l_119 = l_118 + l_mut_97;
const uint l_120 = l_119 * l_10;
const uint l_121 = l_120 + l_113;
l_mut_122 = l_121;
} else {
const uint l_123 = l_mut_72 * l_2;
const uint l_124 = l_123 + l_16;
const uint l_125 = l_124 * l_9;
const uint l_126 = l_125 + l_mut_97;
const uint l_127 = l_126 * l_3;
const uint l_128 = l_127 + thread_index_in_threadgroup;
l_mut_122 = l_128;
}
l_mut_109 = l_mut_122;
}
const bfloat l_129 = buffer_1[l_mut_109];
const float l_130 = float(l_129);
const float l_131 = l_mut_26 * l_130;
l_mut_102 = l_mut_102 + l_131;
}
const bool l_132 = l_23 < l_3;
if (l_132) {
const bool l_133 = l_8 == uint(0);
if (l_133) {
const uint l_134 = l_16 * l_4;
const uint l_135 = l_134 + l_96;
const uint l_136 = l_135 * l_3;
const uint l_137 = l_136 + l_23;
l_mut_122 = l_137;
} else {
const bool l_138 = l_8 == uint(1);
if (l_138) {
const uint l_139 = l_3 / l_10;
const uint l_140 = l_23 / l_10;
const uint l_141 = l_23 % l_10;
const uint l_142 = l_mut_72 * l_2;
const uint l_143 = l_142 + l_16;
const uint l_144 = l_143 * l_139;
const uint l_145 = l_144 + l_140;
const uint l_146 = l_145 * l_9;
const uint l_147 = l_146 + l_mut_97;
const uint l_148 = l_147 * l_10;
const uint l_149 = l_148 + l_141;
l_mut_109 = l_149;
} else {
const uint l_150 = l_mut_72 * l_2;
const uint l_151 = l_150 + l_16;
const uint l_152 = l_151 * l_9;
const uint l_153 = l_152 + l_mut_97;
const uint l_154 = l_153 * l_3;
const uint l_155 = l_154 + l_23;
l_mut_109 = l_155;
}
l_mut_122 = l_mut_109;
}
const bfloat l_156 = buffer_1[l_mut_122];
const float l_157 = float(l_156);
const float l_158 = l_mut_32 * l_157;
l_mut_102 = l_mut_102 + l_158;
}
const bool l_159 = l_24 < l_3;
if (l_159) {
const bool l_160 = l_8 == uint(0);
if (l_160) {
const uint l_161 = l_16 * l_4;
const uint l_162 = l_161 + l_96;
const uint l_163 = l_162 * l_3;
const uint l_164 = l_163 + l_24;
l_mut_122 = l_164;
} else {
const bool l_165 = l_8 == uint(1);
if (l_165) {
const uint l_166 = l_3 / l_10;
const uint l_167 = l_24 / l_10;
const uint l_168 = l_24 % l_10;
const uint l_169 = l_mut_72 * l_2;
const uint l_170 = l_169 + l_16;
const uint l_171 = l_170 * l_166;
const uint l_172 = l_171 + l_167;
const uint l_173 = l_172 * l_9;
const uint l_174 = l_173 + l_mut_97;
const uint l_175 = l_174 * l_10;
const uint l_176 = l_175 + l_168;
l_mut_109 = l_176;
} else {
const uint l_177 = l_mut_72 * l_2;
const uint l_178 = l_177 + l_16;
const uint l_179 = l_178 * l_9;
const uint l_180 = l_179 + l_mut_97;
const uint l_181 = l_180 * l_3;
const uint l_182 = l_181 + l_24;
l_mut_109 = l_182;
}
l_mut_122 = l_mut_109;
}
const bfloat l_183 = buffer_1[l_mut_122];
const float l_184 = float(l_183);
const float l_185 = l_mut_38 * l_184;
l_mut_102 = l_mut_102 + l_185;
}
const bool l_186 = l_25 < l_3;
if (l_186) {
const bool l_187 = l_8 == uint(0);
if (l_187) {
const uint l_188 = l_16 * l_4;
const uint l_189 = l_188 + l_96;
const uint l_190 = l_189 * l_3;
const uint l_191 = l_190 + l_25;
l_mut_122 = l_191;
} else {
const bool l_192 = l_8 == uint(1);
if (l_192) {
const uint l_193 = l_3 / l_10;
const uint l_194 = l_25 / l_10;
const uint l_195 = l_25 % l_10;
const uint l_196 = l_mut_72 * l_2;
const uint l_197 = l_196 + l_16;
const uint l_198 = l_197 * l_193;
const uint l_199 = l_198 + l_194;
const uint l_200 = l_199 * l_9;
const uint l_201 = l_200 + l_mut_97;
const uint l_202 = l_201 * l_10;
const uint l_203 = l_202 + l_195;
l_mut_109 = l_203;
} else {
const uint l_204 = l_mut_72 * l_2;
const uint l_205 = l_204 + l_16;
const uint l_206 = l_205 * l_9;
const uint l_207 = l_206 + l_mut_97;
const uint l_208 = l_207 * l_3;
const uint l_209 = l_208 + l_25;
l_mut_109 = l_209;
}
l_mut_122 = l_mut_109;
}
const bfloat l_210 = buffer_1[l_mut_122];
const float l_211 = float(l_210);
const float l_212 = l_mut_44 * l_211;
l_mut_102 = l_mut_102 + l_212;
}
const float l_213 = float {simd_sum(l_mut_102)
};
const uint l_214 = thread_index_in_threadgroup % simd_size;
const bool l_215 = l_214 == uint(0);
if (l_215) {
const uint l_216 = thread_index_in_threadgroup / simd_size;
const uint l_217 = l_216 * uint(8);
const uint l_218 = l_217 + l_mut_95;
shared_memory_58[l_218] = l_213;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_102 = float(-3.3999999521443642e38);

for (uint l_mut_219 = uint(0); l_mut_219 < l_93; ++l_mut_219) {
l_mut_220 = float(0.0);

for (uint l_mut_221 = uint(0); l_mut_221 < l_14; ++l_mut_221) {
const uint l_222 = l_mut_221 * uint(8);
const uint l_223 = l_222 + l_mut_219;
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

for (uint l_mut_230 = uint(0); l_mut_230 < l_93; ++l_mut_230) {
l_mut_102 = float(0.0);

for (uint l_mut_231 = uint(0); l_mut_231 < l_14; ++l_mut_231) {
const uint l_232 = l_mut_231 * uint(8);
const uint l_233 = l_232 + l_mut_230;
const float l_234 = shared_memory_58[l_233];
l_mut_102 = l_mut_102 + l_234;
}
const float l_235 = l_mut_102 - l_mut_220;
const float l_236 = exp(l_235);
l_mut_55 = l_mut_55 + l_236;
const uint l_237 = shared_memory_56[l_mut_230];
l_mut_122 = uint(0);
l_mut_109 = uint(0);
const bool l_238 = l_8 != uint(0);
if (l_238) {
const uint l_239 = l_237 / l_9;
const uint l_240 = buffer_4[l_239];
l_mut_122 = l_240;
const uint l_241 = l_237 % l_9;
l_mut_109 = l_241;
}
const bool l_242 = thread_index_in_threadgroup < l_3;
if (l_242) {
const bool l_243 = l_8 == uint(0);
if (l_243) {
const uint l_244 = l_16 * l_4;
const uint l_245 = l_244 + l_237;
const uint l_246 = l_245 * l_3;
const uint l_247 = l_246 + thread_index_in_threadgroup;
l_mut_97 = l_247;
} else {
const bool l_248 = l_8 == uint(1);
if (l_248) {
const uint l_249 = l_mut_122 * l_2;
const uint l_250 = l_249 + l_16;
const uint l_251 = l_250 * l_3;
const uint l_252 = l_251 + thread_index_in_threadgroup;
const uint l_253 = l_252 * l_9;
const uint l_254 = l_253 + l_mut_109;
l_mut_72 = l_254;
} else {
const uint l_255 = l_mut_122 * l_2;
const uint l_256 = l_255 + l_16;
const uint l_257 = l_256 * l_9;
const uint l_258 = l_257 + l_mut_109;
const uint l_259 = l_258 * l_3;
const uint l_260 = l_259 + thread_index_in_threadgroup;
l_mut_72 = l_260;
}
l_mut_97 = l_mut_72;
}
const bfloat l_261 = buffer_2[l_mut_97];
const float l_262 = float(l_261);
const float l_263 = l_236 * l_262;
l_mut_50 = l_mut_50 + l_263;
}
const bool l_264 = l_23 < l_3;
if (l_264) {
const bool l_265 = l_8 == uint(0);
if (l_265) {
const uint l_266 = l_16 * l_4;
const uint l_267 = l_266 + l_237;
const uint l_268 = l_267 * l_3;
const uint l_269 = l_268 + l_23;
l_mut_97 = l_269;
} else {
const bool l_270 = l_8 == uint(1);
if (l_270) {
const uint l_271 = l_mut_122 * l_2;
const uint l_272 = l_271 + l_16;
const uint l_273 = l_272 * l_3;
const uint l_274 = l_273 + l_23;
const uint l_275 = l_274 * l_9;
const uint l_276 = l_275 + l_mut_109;
l_mut_72 = l_276;
} else {
const uint l_277 = l_mut_122 * l_2;
const uint l_278 = l_277 + l_16;
const uint l_279 = l_278 * l_9;
const uint l_280 = l_279 + l_mut_109;
const uint l_281 = l_280 * l_3;
const uint l_282 = l_281 + l_23;
l_mut_72 = l_282;
}
l_mut_97 = l_mut_72;
}
const bfloat l_283 = buffer_2[l_mut_97];
const float l_284 = float(l_283);
const float l_285 = l_236 * l_284;
l_mut_51 = l_mut_51 + l_285;
}
const bool l_286 = l_24 < l_3;
if (l_286) {
const bool l_287 = l_8 == uint(0);
if (l_287) {
const uint l_288 = l_16 * l_4;
const uint l_289 = l_288 + l_237;
const uint l_290 = l_289 * l_3;
const uint l_291 = l_290 + l_24;
l_mut_97 = l_291;
} else {
const bool l_292 = l_8 == uint(1);
if (l_292) {
const uint l_293 = l_mut_122 * l_2;
const uint l_294 = l_293 + l_16;
const uint l_295 = l_294 * l_3;
const uint l_296 = l_295 + l_24;
const uint l_297 = l_296 * l_9;
const uint l_298 = l_297 + l_mut_109;
l_mut_72 = l_298;
} else {
const uint l_299 = l_mut_122 * l_2;
const uint l_300 = l_299 + l_16;
const uint l_301 = l_300 * l_9;
const uint l_302 = l_301 + l_mut_109;
const uint l_303 = l_302 * l_3;
const uint l_304 = l_303 + l_24;
l_mut_72 = l_304;
}
l_mut_97 = l_mut_72;
}
const bfloat l_305 = buffer_2[l_mut_97];
const float l_306 = float(l_305);
const float l_307 = l_236 * l_306;
l_mut_52 = l_mut_52 + l_307;
}
const bool l_308 = l_25 < l_3;
if (l_308) {
const bool l_309 = l_8 == uint(0);
if (l_309) {
const uint l_310 = l_16 * l_4;
const uint l_311 = l_310 + l_237;
const uint l_312 = l_311 * l_3;
const uint l_313 = l_312 + l_25;
l_mut_97 = l_313;
} else {
const bool l_314 = l_8 == uint(1);
if (l_314) {
const uint l_315 = l_mut_122 * l_2;
const uint l_316 = l_315 + l_16;
const uint l_317 = l_316 * l_3;
const uint l_318 = l_317 + l_25;
const uint l_319 = l_318 * l_9;
const uint l_320 = l_319 + l_mut_109;
l_mut_72 = l_320;
} else {
const uint l_321 = l_mut_122 * l_2;
const uint l_322 = l_321 + l_16;
const uint l_323 = l_322 * l_9;
const uint l_324 = l_323 + l_mut_109;
const uint l_325 = l_324 * l_3;
const uint l_326 = l_325 + l_25;
l_mut_72 = l_326;
}
l_mut_97 = l_mut_72;
}
const bfloat l_327 = buffer_2[l_mut_97];
const float l_328 = float(l_327);
const float l_329 = l_236 * l_328;
l_mut_53 = l_mut_53 + l_329;
}
}
l_mut_54 = l_mut_220;
threadgroup_barrier(mem_flags::mem_threadgroup);
}
}
l_mut_220 = float(0.0);
const bool l_330 = l_mut_55 > float(0.0);
if (l_330) {
const float l_331 = float(1.0) / l_mut_55;
l_mut_220 = l_331;
}
const bool l_332 = thread_index_in_threadgroup < l_3;
if (l_332) {
const uint l_333 = l_22 + thread_index_in_threadgroup;
const float l_334 = l_mut_50 * l_mut_220;
const bfloat l_335 = bfloat(l_334);
buffer_5[l_333] = l_335;
}
const bool l_336 = l_23 < l_3;
if (l_336) {
const uint l_337 = l_22 + l_23;
const float l_338 = l_mut_51 * l_mut_220;
const bfloat l_339 = bfloat(l_338);
buffer_5[l_337] = l_339;
}
const bool l_340 = l_24 < l_3;
if (l_340) {
const uint l_341 = l_22 + l_24;
const float l_342 = l_mut_52 * l_mut_220;
const bfloat l_343 = bfloat(l_342);
buffer_5[l_341] = l_343;
}
const bool l_344 = l_25 < l_3;
if (l_344) {
const uint l_345 = l_22 + l_25;
const float l_346 = l_mut_53 * l_mut_220;
const bfloat l_347 = bfloat(l_346);
buffer_5[l_345] = l_347;
}

}
