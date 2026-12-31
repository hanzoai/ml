#include <hip/hip_runtime.h>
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


extern "C" __global__ void __launch_bounds__(128) moe_afq_gate_up_silu_f_f32(
    const float* __restrict__ buffer_0, const uint32* __restrict__ buffer_1, const float* __restrict__ buffer_2, const float* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, const float* __restrict__ buffer_5, const float* __restrict__ buffer_6, const uint32* __restrict__ buffer_7, const uint32* __restrict__ buffer_8, float* buffer_9, const uint32* __restrict__ buffer_10, const info_st* __restrict__ info_ptr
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
float l_mut_74;
float l_mut_75;
float l_mut_76;
float l_mut_77;
float l_mut_78;
float l_mut_79;
float l_mut_80;
float l_mut_81;
float l_mut_82;
float l_mut_83;
float l_mut_84;
float l_mut_85;
uint32 l_mut_100;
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
const float l_67 = buffer_2[l_66];
const uint32 l_68 = l_26 + l_mut_65;
const float l_69 = buffer_3[l_68];
const uint32 l_70 = l_26 + l_mut_65;
const float l_71 = buffer_5[l_70];
const uint32 l_72 = l_26 + l_mut_65;
const float l_73 = buffer_6[l_72];
l_mut_74 = float(0.0);
l_mut_75 = float(0.0);
l_mut_76 = float(0.0);
l_mut_77 = float(0.0);
l_mut_78 = float(0.0);
l_mut_79 = float(0.0);
l_mut_80 = float(0.0);
l_mut_81 = float(0.0);
l_mut_82 = float(0.0);
l_mut_83 = float(0.0);
l_mut_84 = float(0.0);
l_mut_85 = float(0.0);
const uint32 l_86 = l_mut_65 * l_5;

for (uint32 l_mut_87 = uint32(0); l_mut_87 < l_27; ++l_mut_87) {
const uint32 l_88 = l_mut_87 * uint32(32);
const uint32 l_89 = l_86 + l_88;
const uint32 l_90 = l_89 + l_1;
const uint32 l_91 = l_90 * l_6;
const uint32 l_92 = l_91 / uint32(32);
const uint32 l_93 = l_91 % uint32(32);
const uint32 l_94 = uint32(1) << l_6;
const uint32 l_95 = l_94 - uint32(1);
const uint32 l_96 = l_23 + l_92;
const uint32 l_97 = buffer_1[l_96];
const uint32 l_98 = l_97 >> l_93;
const uint32 l_99 = l_98 & l_95;
l_mut_100 = l_99;
const uint32 l_101 = l_93 + l_6;
const bool l_102 = l_101 > uint32(32);
if (l_102) {
const uint32 l_103 = l_23 + l_92;
const uint32 l_104 = l_103 + uint32(1);
const uint32 l_105 = buffer_1[l_104];
const uint32 l_106 = uint32(32) - l_93;
const uint32 l_107 = l_105 << l_106;
const uint32 l_108 = l_107 & l_95;
l_mut_100 = l_mut_100 | l_108;
}
const float l_109 = float(l_mut_100);
const uint32 l_110 = l_90 * l_6;
const uint32 l_111 = l_110 / uint32(32);
const uint32 l_112 = l_110 % uint32(32);
const uint32 l_113 = uint32(1) << l_6;
const uint32 l_114 = l_113 - uint32(1);
const uint32 l_115 = l_23 + l_111;
const uint32 l_116 = buffer_4[l_115];
const uint32 l_117 = l_116 >> l_112;
const uint32 l_118 = l_117 & l_114;
l_mut_100 = l_118;
const uint32 l_119 = l_112 + l_6;
const bool l_120 = l_119 > uint32(32);
if (l_120) {
const uint32 l_121 = l_23 + l_111;
const uint32 l_122 = l_121 + uint32(1);
const uint32 l_123 = buffer_4[l_122];
const uint32 l_124 = uint32(32) - l_112;
const uint32 l_125 = l_123 << l_124;
const uint32 l_126 = l_125 & l_114;
l_mut_100 = l_mut_100 | l_126;
}
const float l_127 = float(l_mut_100);
const uint32 l_128 = l_35 * l_3;
const uint32 l_129 = l_128 + l_90;
const float l_130 = buffer_0[l_129];
const uint32 l_131 = l_42 * l_3;
const uint32 l_132 = l_131 + l_90;
const float l_133 = buffer_0[l_132];
const uint32 l_134 = l_49 * l_3;
const uint32 l_135 = l_134 + l_90;
const float l_136 = buffer_0[l_135];
const uint32 l_137 = l_56 * l_3;
const uint32 l_138 = l_137 + l_90;
const float l_139 = buffer_0[l_138];
const float l_140 = l_109 * l_130;
l_mut_74 = l_mut_74 + l_140;
const float l_141 = l_109 * l_133;
l_mut_75 = l_mut_75 + l_141;
const float l_142 = l_109 * l_136;
l_mut_76 = l_mut_76 + l_142;
const float l_143 = l_109 * l_139;
l_mut_77 = l_mut_77 + l_143;
const float l_144 = l_127 * l_130;
l_mut_78 = l_mut_78 + l_144;
const float l_145 = l_127 * l_133;
l_mut_79 = l_mut_79 + l_145;
const float l_146 = l_127 * l_136;
l_mut_80 = l_mut_80 + l_146;
const float l_147 = l_127 * l_139;
l_mut_81 = l_mut_81 + l_147;
l_mut_82 = l_mut_82 + l_130;
l_mut_83 = l_mut_83 + l_133;
l_mut_84 = l_mut_84 + l_136;
l_mut_85 = l_mut_85 + l_139;
}
const float l_148 = l_67 * l_mut_74;
const float l_149 = l_69 * l_mut_82;
const float l_150 = l_148 + l_149;
l_mut_57 = l_mut_57 + l_150;
const float l_151 = l_67 * l_mut_75;
const float l_152 = l_69 * l_mut_83;
const float l_153 = l_151 + l_152;
l_mut_58 = l_mut_58 + l_153;
const float l_154 = l_67 * l_mut_76;
const float l_155 = l_69 * l_mut_84;
const float l_156 = l_154 + l_155;
l_mut_59 = l_mut_59 + l_156;
const float l_157 = l_67 * l_mut_77;
const float l_158 = l_69 * l_mut_85;
const float l_159 = l_157 + l_158;
l_mut_60 = l_mut_60 + l_159;
const float l_160 = l_71 * l_mut_78;
const float l_161 = l_73 * l_mut_82;
const float l_162 = l_160 + l_161;
l_mut_61 = l_mut_61 + l_162;
const float l_163 = l_71 * l_mut_79;
const float l_164 = l_73 * l_mut_83;
const float l_165 = l_163 + l_164;
l_mut_62 = l_mut_62 + l_165;
const float l_166 = l_71 * l_mut_80;
const float l_167 = l_73 * l_mut_84;
const float l_168 = l_166 + l_167;
l_mut_63 = l_mut_63 + l_168;
const float l_169 = l_71 * l_mut_81;
const float l_170 = l_73 * l_mut_85;
const float l_171 = l_169 + l_170;
l_mut_64 = l_mut_64 + l_171;
}
const uint32 l_172 = l_0 * uint32(32);
const uint32 l_173 = l_0 * uint32(32);
const uint32 l_174 = l_173 + l_1;
shared_memory_11[l_174] = l_mut_57;
const uint32 l_175 = uint32(128) + l_173;
const uint32 l_176 = l_175 + l_1;
shared_memory_11[l_176] = l_mut_58;
const uint32 l_177 = uint32(256) + l_173;
const uint32 l_178 = l_177 + l_1;
shared_memory_11[l_178] = l_mut_59;
const uint32 l_179 = uint32(384) + l_173;
const uint32 l_180 = l_179 + l_1;
shared_memory_11[l_180] = l_mut_60;
__syncthreads();

const bool l_181 = l_1 < uint32(16);
if (l_181) {
const uint32 l_182 = l_173 + l_1;
const uint32 l_183 = l_173 + l_1;
const uint32 l_184 = l_183 + uint32(16);
const float l_185 = shared_memory_11[l_184];
const float l_186 = shared_memory_11[l_182];
const float l_187 = l_186 + l_185;
shared_memory_11[l_182] = l_187;
const uint32 l_188 = uint32(128) + l_173;
const uint32 l_189 = l_188 + l_1;
const uint32 l_190 = uint32(128) + l_173;
const uint32 l_191 = l_190 + l_1;
const uint32 l_192 = l_191 + uint32(16);
const float l_193 = shared_memory_11[l_192];
const float l_194 = shared_memory_11[l_189];
const float l_195 = l_194 + l_193;
shared_memory_11[l_189] = l_195;
const uint32 l_196 = uint32(256) + l_173;
const uint32 l_197 = l_196 + l_1;
const uint32 l_198 = uint32(256) + l_173;
const uint32 l_199 = l_198 + l_1;
const uint32 l_200 = l_199 + uint32(16);
const float l_201 = shared_memory_11[l_200];
const float l_202 = shared_memory_11[l_197];
const float l_203 = l_202 + l_201;
shared_memory_11[l_197] = l_203;
const uint32 l_204 = uint32(384) + l_173;
const uint32 l_205 = l_204 + l_1;
const uint32 l_206 = uint32(384) + l_173;
const uint32 l_207 = l_206 + l_1;
const uint32 l_208 = l_207 + uint32(16);
const float l_209 = shared_memory_11[l_208];
const float l_210 = shared_memory_11[l_205];
const float l_211 = l_210 + l_209;
shared_memory_11[l_205] = l_211;
}
__syncthreads();

const bool l_212 = l_1 < uint32(8);
if (l_212) {
const uint32 l_213 = l_173 + l_1;
const uint32 l_214 = l_173 + l_1;
const uint32 l_215 = l_214 + uint32(8);
const float l_216 = shared_memory_11[l_215];
const float l_217 = shared_memory_11[l_213];
const float l_218 = l_217 + l_216;
shared_memory_11[l_213] = l_218;
const uint32 l_219 = uint32(128) + l_173;
const uint32 l_220 = l_219 + l_1;
const uint32 l_221 = uint32(128) + l_173;
const uint32 l_222 = l_221 + l_1;
const uint32 l_223 = l_222 + uint32(8);
const float l_224 = shared_memory_11[l_223];
const float l_225 = shared_memory_11[l_220];
const float l_226 = l_225 + l_224;
shared_memory_11[l_220] = l_226;
const uint32 l_227 = uint32(256) + l_173;
const uint32 l_228 = l_227 + l_1;
const uint32 l_229 = uint32(256) + l_173;
const uint32 l_230 = l_229 + l_1;
const uint32 l_231 = l_230 + uint32(8);
const float l_232 = shared_memory_11[l_231];
const float l_233 = shared_memory_11[l_228];
const float l_234 = l_233 + l_232;
shared_memory_11[l_228] = l_234;
const uint32 l_235 = uint32(384) + l_173;
const uint32 l_236 = l_235 + l_1;
const uint32 l_237 = uint32(384) + l_173;
const uint32 l_238 = l_237 + l_1;
const uint32 l_239 = l_238 + uint32(8);
const float l_240 = shared_memory_11[l_239];
const float l_241 = shared_memory_11[l_236];
const float l_242 = l_241 + l_240;
shared_memory_11[l_236] = l_242;
}
__syncthreads();

const bool l_243 = l_1 < uint32(4);
if (l_243) {
const uint32 l_244 = l_173 + l_1;
const uint32 l_245 = l_173 + l_1;
const uint32 l_246 = l_245 + uint32(4);
const float l_247 = shared_memory_11[l_246];
const float l_248 = shared_memory_11[l_244];
const float l_249 = l_248 + l_247;
shared_memory_11[l_244] = l_249;
const uint32 l_250 = uint32(128) + l_173;
const uint32 l_251 = l_250 + l_1;
const uint32 l_252 = uint32(128) + l_173;
const uint32 l_253 = l_252 + l_1;
const uint32 l_254 = l_253 + uint32(4);
const float l_255 = shared_memory_11[l_254];
const float l_256 = shared_memory_11[l_251];
const float l_257 = l_256 + l_255;
shared_memory_11[l_251] = l_257;
const uint32 l_258 = uint32(256) + l_173;
const uint32 l_259 = l_258 + l_1;
const uint32 l_260 = uint32(256) + l_173;
const uint32 l_261 = l_260 + l_1;
const uint32 l_262 = l_261 + uint32(4);
const float l_263 = shared_memory_11[l_262];
const float l_264 = shared_memory_11[l_259];
const float l_265 = l_264 + l_263;
shared_memory_11[l_259] = l_265;
const uint32 l_266 = uint32(384) + l_173;
const uint32 l_267 = l_266 + l_1;
const uint32 l_268 = uint32(384) + l_173;
const uint32 l_269 = l_268 + l_1;
const uint32 l_270 = l_269 + uint32(4);
const float l_271 = shared_memory_11[l_270];
const float l_272 = shared_memory_11[l_267];
const float l_273 = l_272 + l_271;
shared_memory_11[l_267] = l_273;
}
__syncthreads();

const bool l_274 = l_1 < uint32(2);
if (l_274) {
const uint32 l_275 = l_173 + l_1;
const uint32 l_276 = l_173 + l_1;
const uint32 l_277 = l_276 + uint32(2);
const float l_278 = shared_memory_11[l_277];
const float l_279 = shared_memory_11[l_275];
const float l_280 = l_279 + l_278;
shared_memory_11[l_275] = l_280;
const uint32 l_281 = uint32(128) + l_173;
const uint32 l_282 = l_281 + l_1;
const uint32 l_283 = uint32(128) + l_173;
const uint32 l_284 = l_283 + l_1;
const uint32 l_285 = l_284 + uint32(2);
const float l_286 = shared_memory_11[l_285];
const float l_287 = shared_memory_11[l_282];
const float l_288 = l_287 + l_286;
shared_memory_11[l_282] = l_288;
const uint32 l_289 = uint32(256) + l_173;
const uint32 l_290 = l_289 + l_1;
const uint32 l_291 = uint32(256) + l_173;
const uint32 l_292 = l_291 + l_1;
const uint32 l_293 = l_292 + uint32(2);
const float l_294 = shared_memory_11[l_293];
const float l_295 = shared_memory_11[l_290];
const float l_296 = l_295 + l_294;
shared_memory_11[l_290] = l_296;
const uint32 l_297 = uint32(384) + l_173;
const uint32 l_298 = l_297 + l_1;
const uint32 l_299 = uint32(384) + l_173;
const uint32 l_300 = l_299 + l_1;
const uint32 l_301 = l_300 + uint32(2);
const float l_302 = shared_memory_11[l_301];
const float l_303 = shared_memory_11[l_298];
const float l_304 = l_303 + l_302;
shared_memory_11[l_298] = l_304;
}
__syncthreads();

const bool l_305 = l_1 < uint32(1);
if (l_305) {
const uint32 l_306 = l_173 + uint32(1);
const float l_307 = shared_memory_11[l_306];
const float l_308 = shared_memory_11[l_173];
const float l_309 = l_308 + l_307;
shared_memory_11[l_173] = l_309;
const uint32 l_310 = uint32(128) + l_173;
const uint32 l_311 = uint32(128) + l_173;
const uint32 l_312 = l_311 + uint32(1);
const float l_313 = shared_memory_11[l_312];
const float l_314 = shared_memory_11[l_310];
const float l_315 = l_314 + l_313;
shared_memory_11[l_310] = l_315;
const uint32 l_316 = uint32(256) + l_173;
const uint32 l_317 = uint32(256) + l_173;
const uint32 l_318 = l_317 + uint32(1);
const float l_319 = shared_memory_11[l_318];
const float l_320 = shared_memory_11[l_316];
const float l_321 = l_320 + l_319;
shared_memory_11[l_316] = l_321;
const uint32 l_322 = uint32(384) + l_173;
const uint32 l_323 = uint32(384) + l_173;
const uint32 l_324 = l_323 + uint32(1);
const float l_325 = shared_memory_11[l_324];
const float l_326 = shared_memory_11[l_322];
const float l_327 = l_326 + l_325;
shared_memory_11[l_322] = l_327;
}
__syncthreads();

const float l_328 = shared_memory_11[l_172];
const uint32 l_329 = uint32(128) + l_172;
const float l_330 = shared_memory_11[l_329];
const uint32 l_331 = uint32(256) + l_172;
const float l_332 = shared_memory_11[l_331];
const uint32 l_333 = uint32(384) + l_172;
const float l_334 = shared_memory_11[l_333];
__syncthreads();

const uint32 l_335 = l_0 * uint32(32);
const uint32 l_336 = l_335 + l_1;
shared_memory_11[l_336] = l_mut_61;
const uint32 l_337 = uint32(128) + l_335;
const uint32 l_338 = l_337 + l_1;
shared_memory_11[l_338] = l_mut_62;
const uint32 l_339 = uint32(256) + l_335;
const uint32 l_340 = l_339 + l_1;
shared_memory_11[l_340] = l_mut_63;
const uint32 l_341 = uint32(384) + l_335;
const uint32 l_342 = l_341 + l_1;
shared_memory_11[l_342] = l_mut_64;
__syncthreads();

const bool l_343 = l_1 < uint32(16);
if (l_343) {
const uint32 l_344 = l_335 + l_1;
const uint32 l_345 = l_335 + l_1;
const uint32 l_346 = l_345 + uint32(16);
const float l_347 = shared_memory_11[l_346];
const float l_348 = shared_memory_11[l_344];
const float l_349 = l_348 + l_347;
shared_memory_11[l_344] = l_349;
const uint32 l_350 = uint32(128) + l_335;
const uint32 l_351 = l_350 + l_1;
const uint32 l_352 = uint32(128) + l_335;
const uint32 l_353 = l_352 + l_1;
const uint32 l_354 = l_353 + uint32(16);
const float l_355 = shared_memory_11[l_354];
const float l_356 = shared_memory_11[l_351];
const float l_357 = l_356 + l_355;
shared_memory_11[l_351] = l_357;
const uint32 l_358 = uint32(256) + l_335;
const uint32 l_359 = l_358 + l_1;
const uint32 l_360 = uint32(256) + l_335;
const uint32 l_361 = l_360 + l_1;
const uint32 l_362 = l_361 + uint32(16);
const float l_363 = shared_memory_11[l_362];
const float l_364 = shared_memory_11[l_359];
const float l_365 = l_364 + l_363;
shared_memory_11[l_359] = l_365;
const uint32 l_366 = uint32(384) + l_335;
const uint32 l_367 = l_366 + l_1;
const uint32 l_368 = uint32(384) + l_335;
const uint32 l_369 = l_368 + l_1;
const uint32 l_370 = l_369 + uint32(16);
const float l_371 = shared_memory_11[l_370];
const float l_372 = shared_memory_11[l_367];
const float l_373 = l_372 + l_371;
shared_memory_11[l_367] = l_373;
}
__syncthreads();

const bool l_374 = l_1 < uint32(8);
if (l_374) {
const uint32 l_375 = l_335 + l_1;
const uint32 l_376 = l_335 + l_1;
const uint32 l_377 = l_376 + uint32(8);
const float l_378 = shared_memory_11[l_377];
const float l_379 = shared_memory_11[l_375];
const float l_380 = l_379 + l_378;
shared_memory_11[l_375] = l_380;
const uint32 l_381 = uint32(128) + l_335;
const uint32 l_382 = l_381 + l_1;
const uint32 l_383 = uint32(128) + l_335;
const uint32 l_384 = l_383 + l_1;
const uint32 l_385 = l_384 + uint32(8);
const float l_386 = shared_memory_11[l_385];
const float l_387 = shared_memory_11[l_382];
const float l_388 = l_387 + l_386;
shared_memory_11[l_382] = l_388;
const uint32 l_389 = uint32(256) + l_335;
const uint32 l_390 = l_389 + l_1;
const uint32 l_391 = uint32(256) + l_335;
const uint32 l_392 = l_391 + l_1;
const uint32 l_393 = l_392 + uint32(8);
const float l_394 = shared_memory_11[l_393];
const float l_395 = shared_memory_11[l_390];
const float l_396 = l_395 + l_394;
shared_memory_11[l_390] = l_396;
const uint32 l_397 = uint32(384) + l_335;
const uint32 l_398 = l_397 + l_1;
const uint32 l_399 = uint32(384) + l_335;
const uint32 l_400 = l_399 + l_1;
const uint32 l_401 = l_400 + uint32(8);
const float l_402 = shared_memory_11[l_401];
const float l_403 = shared_memory_11[l_398];
const float l_404 = l_403 + l_402;
shared_memory_11[l_398] = l_404;
}
__syncthreads();

const bool l_405 = l_1 < uint32(4);
if (l_405) {
const uint32 l_406 = l_335 + l_1;
const uint32 l_407 = l_335 + l_1;
const uint32 l_408 = l_407 + uint32(4);
const float l_409 = shared_memory_11[l_408];
const float l_410 = shared_memory_11[l_406];
const float l_411 = l_410 + l_409;
shared_memory_11[l_406] = l_411;
const uint32 l_412 = uint32(128) + l_335;
const uint32 l_413 = l_412 + l_1;
const uint32 l_414 = uint32(128) + l_335;
const uint32 l_415 = l_414 + l_1;
const uint32 l_416 = l_415 + uint32(4);
const float l_417 = shared_memory_11[l_416];
const float l_418 = shared_memory_11[l_413];
const float l_419 = l_418 + l_417;
shared_memory_11[l_413] = l_419;
const uint32 l_420 = uint32(256) + l_335;
const uint32 l_421 = l_420 + l_1;
const uint32 l_422 = uint32(256) + l_335;
const uint32 l_423 = l_422 + l_1;
const uint32 l_424 = l_423 + uint32(4);
const float l_425 = shared_memory_11[l_424];
const float l_426 = shared_memory_11[l_421];
const float l_427 = l_426 + l_425;
shared_memory_11[l_421] = l_427;
const uint32 l_428 = uint32(384) + l_335;
const uint32 l_429 = l_428 + l_1;
const uint32 l_430 = uint32(384) + l_335;
const uint32 l_431 = l_430 + l_1;
const uint32 l_432 = l_431 + uint32(4);
const float l_433 = shared_memory_11[l_432];
const float l_434 = shared_memory_11[l_429];
const float l_435 = l_434 + l_433;
shared_memory_11[l_429] = l_435;
}
__syncthreads();

const bool l_436 = l_1 < uint32(2);
if (l_436) {
const uint32 l_437 = l_335 + l_1;
const uint32 l_438 = l_335 + l_1;
const uint32 l_439 = l_438 + uint32(2);
const float l_440 = shared_memory_11[l_439];
const float l_441 = shared_memory_11[l_437];
const float l_442 = l_441 + l_440;
shared_memory_11[l_437] = l_442;
const uint32 l_443 = uint32(128) + l_335;
const uint32 l_444 = l_443 + l_1;
const uint32 l_445 = uint32(128) + l_335;
const uint32 l_446 = l_445 + l_1;
const uint32 l_447 = l_446 + uint32(2);
const float l_448 = shared_memory_11[l_447];
const float l_449 = shared_memory_11[l_444];
const float l_450 = l_449 + l_448;
shared_memory_11[l_444] = l_450;
const uint32 l_451 = uint32(256) + l_335;
const uint32 l_452 = l_451 + l_1;
const uint32 l_453 = uint32(256) + l_335;
const uint32 l_454 = l_453 + l_1;
const uint32 l_455 = l_454 + uint32(2);
const float l_456 = shared_memory_11[l_455];
const float l_457 = shared_memory_11[l_452];
const float l_458 = l_457 + l_456;
shared_memory_11[l_452] = l_458;
const uint32 l_459 = uint32(384) + l_335;
const uint32 l_460 = l_459 + l_1;
const uint32 l_461 = uint32(384) + l_335;
const uint32 l_462 = l_461 + l_1;
const uint32 l_463 = l_462 + uint32(2);
const float l_464 = shared_memory_11[l_463];
const float l_465 = shared_memory_11[l_460];
const float l_466 = l_465 + l_464;
shared_memory_11[l_460] = l_466;
}
__syncthreads();

const bool l_467 = l_1 < uint32(1);
if (l_467) {
const uint32 l_468 = l_335 + uint32(1);
const float l_469 = shared_memory_11[l_468];
const float l_470 = shared_memory_11[l_335];
const float l_471 = l_470 + l_469;
shared_memory_11[l_335] = l_471;
const uint32 l_472 = uint32(128) + l_335;
const uint32 l_473 = uint32(128) + l_335;
const uint32 l_474 = l_473 + uint32(1);
const float l_475 = shared_memory_11[l_474];
const float l_476 = shared_memory_11[l_472];
const float l_477 = l_476 + l_475;
shared_memory_11[l_472] = l_477;
const uint32 l_478 = uint32(256) + l_335;
const uint32 l_479 = uint32(256) + l_335;
const uint32 l_480 = l_479 + uint32(1);
const float l_481 = shared_memory_11[l_480];
const float l_482 = shared_memory_11[l_478];
const float l_483 = l_482 + l_481;
shared_memory_11[l_478] = l_483;
const uint32 l_484 = uint32(384) + l_335;
const uint32 l_485 = uint32(384) + l_335;
const uint32 l_486 = l_485 + uint32(1);
const float l_487 = shared_memory_11[l_486];
const float l_488 = shared_memory_11[l_484];
const float l_489 = l_488 + l_487;
shared_memory_11[l_484] = l_489;
}
__syncthreads();

const float l_490 = shared_memory_11[l_172];
const uint32 l_491 = uint32(128) + l_172;
const float l_492 = shared_memory_11[l_491];
const uint32 l_493 = uint32(256) + l_172;
const float l_494 = shared_memory_11[l_493];
const uint32 l_495 = uint32(384) + l_172;
const float l_496 = shared_memory_11[l_495];
__syncthreads();

const bool l_497 = l_1 == uint32(0);
const bool l_498 = l_14 < l_2;
const bool l_499 = l_497 && l_498;
if (l_499) {
const uint32 l_500 = l_35 * l_4;
const uint32 l_501 = l_500 + l_32;
const uint32 l_502 = l_501 * l_2;
const uint32 l_503 = l_502 + l_14;
l_mut_85 = float(0.0);
const bool l_504 = l_7 == uint32(0);
if (l_504) {
const float l_505 = -l_328;
const float l_506 = exp(l_505);
const float l_507 = float(1.0) + l_506;
const float l_508 = l_328 / l_507;
l_mut_85 = l_508;
} else {
const bool l_509 = l_7 == uint32(1);
if (l_509) {
const float l_510 = float(0.044714998453855515) * l_328;
const float l_511 = l_510 * l_328;
const float l_512 = l_511 * l_328;
const float l_513 = l_328 + l_512;
const float l_514 = float(0.7978845834732056) * l_513;
const float l_515 = float(0.5) * l_328;
const float l_516 = tanh(l_514);
const float l_517 = float(1.0) + l_516;
const float l_518 = l_515 * l_517;
l_mut_85 = l_518;
} else {
const bool l_519 = l_328 > float(0.0);
if (l_519) {
l_mut_85 = l_328;
}
}
}
const float l_520 = l_mut_85 * l_490;
buffer_9[l_503] = l_520;
const uint32 l_521 = l_42 * l_4;
const uint32 l_522 = l_521 + l_38;
const uint32 l_523 = l_522 * l_2;
const uint32 l_524 = l_523 + l_14;
l_mut_85 = float(0.0);
const bool l_525 = l_7 == uint32(0);
if (l_525) {
const float l_526 = -l_330;
const float l_527 = exp(l_526);
const float l_528 = float(1.0) + l_527;
const float l_529 = l_330 / l_528;
l_mut_85 = l_529;
} else {
const bool l_530 = l_7 == uint32(1);
if (l_530) {
const float l_531 = float(0.044714998453855515) * l_330;
const float l_532 = l_531 * l_330;
const float l_533 = l_532 * l_330;
const float l_534 = l_330 + l_533;
const float l_535 = float(0.7978845834732056) * l_534;
const float l_536 = float(0.5) * l_330;
const float l_537 = tanh(l_535);
const float l_538 = float(1.0) + l_537;
const float l_539 = l_536 * l_538;
l_mut_85 = l_539;
} else {
const bool l_540 = l_330 > float(0.0);
if (l_540) {
l_mut_85 = l_330;
}
}
}
const float l_541 = l_mut_85 * l_492;
buffer_9[l_524] = l_541;
const uint32 l_542 = l_49 * l_4;
const uint32 l_543 = l_542 + l_45;
const uint32 l_544 = l_543 * l_2;
const uint32 l_545 = l_544 + l_14;
l_mut_85 = float(0.0);
const bool l_546 = l_7 == uint32(0);
if (l_546) {
const float l_547 = -l_332;
const float l_548 = exp(l_547);
const float l_549 = float(1.0) + l_548;
const float l_550 = l_332 / l_549;
l_mut_85 = l_550;
} else {
const bool l_551 = l_7 == uint32(1);
if (l_551) {
const float l_552 = float(0.044714998453855515) * l_332;
const float l_553 = l_552 * l_332;
const float l_554 = l_553 * l_332;
const float l_555 = l_332 + l_554;
const float l_556 = float(0.7978845834732056) * l_555;
const float l_557 = float(0.5) * l_332;
const float l_558 = tanh(l_556);
const float l_559 = float(1.0) + l_558;
const float l_560 = l_557 * l_559;
l_mut_85 = l_560;
} else {
const bool l_561 = l_332 > float(0.0);
if (l_561) {
l_mut_85 = l_332;
}
}
}
const float l_562 = l_mut_85 * l_494;
buffer_9[l_545] = l_562;
const uint32 l_563 = l_56 * l_4;
const uint32 l_564 = l_563 + l_52;
const uint32 l_565 = l_564 * l_2;
const uint32 l_566 = l_565 + l_14;
l_mut_85 = float(0.0);
const bool l_567 = l_7 == uint32(0);
if (l_567) {
const float l_568 = -l_334;
const float l_569 = exp(l_568);
const float l_570 = float(1.0) + l_569;
const float l_571 = l_334 / l_570;
l_mut_85 = l_571;
} else {
const bool l_572 = l_7 == uint32(1);
if (l_572) {
const float l_573 = float(0.044714998453855515) * l_334;
const float l_574 = l_573 * l_334;
const float l_575 = l_574 * l_334;
const float l_576 = l_334 + l_575;
const float l_577 = float(0.7978845834732056) * l_576;
const float l_578 = float(0.5) * l_334;
const float l_579 = tanh(l_577);
const float l_580 = float(1.0) + l_579;
const float l_581 = l_578 * l_580;
l_mut_85 = l_581;
} else {
const bool l_582 = l_334 > float(0.0);
if (l_582) {
l_mut_85 = l_334;
}
}
}
const float l_583 = l_mut_85 * l_496;
buffer_9[l_566] = l_583;
}
l_mut_16 = l_mut_16 + uint32(4);
}
while (true) {
const bool l_584 = l_mut_16 < l_10;
const bool l_585 = !l_584;
if (l_585) {
break;}
const uint32 l_586 = l_mut_16 * uint32(2);
const uint32 l_587 = buffer_8[l_586];
const uint32 l_588 = l_mut_16 * uint32(2);
const uint32 l_589 = l_588 + uint32(1);
const uint32 l_590 = buffer_8[l_589];
l_mut_85 = float(0.0);
l_mut_84 = float(0.0);

for (uint32 l_mut_591 = uint32(0); l_mut_591 < l_20; ++l_mut_591) {
const uint32 l_592 = l_26 + l_mut_591;
const float l_593 = buffer_2[l_592];
const uint32 l_594 = l_26 + l_mut_591;
const float l_595 = buffer_3[l_594];
const uint32 l_596 = l_26 + l_mut_591;
const float l_597 = buffer_5[l_596];
const uint32 l_598 = l_26 + l_mut_591;
const float l_599 = buffer_6[l_598];
l_mut_83 = float(0.0);
l_mut_82 = float(0.0);
l_mut_81 = float(0.0);
const uint32 l_600 = l_mut_591 * l_5;

for (uint32 l_mut_601 = uint32(0); l_mut_601 < l_27; ++l_mut_601) {
const uint32 l_602 = l_mut_601 * uint32(32);
const uint32 l_603 = l_600 + l_602;
const uint32 l_604 = l_603 + l_1;
const uint32 l_605 = l_604 * l_6;
const uint32 l_606 = l_605 / uint32(32);
const uint32 l_607 = l_605 % uint32(32);
const uint32 l_608 = uint32(1) << l_6;
const uint32 l_609 = l_608 - uint32(1);
const uint32 l_610 = l_23 + l_606;
const uint32 l_611 = buffer_1[l_610];
const uint32 l_612 = l_611 >> l_607;
const uint32 l_613 = l_612 & l_609;
l_mut_100 = l_613;
const uint32 l_614 = l_607 + l_6;
const bool l_615 = l_614 > uint32(32);
if (l_615) {
const uint32 l_616 = l_23 + l_606;
const uint32 l_617 = l_616 + uint32(1);
const uint32 l_618 = buffer_1[l_617];
const uint32 l_619 = uint32(32) - l_607;
const uint32 l_620 = l_618 << l_619;
const uint32 l_621 = l_620 & l_609;
l_mut_100 = l_mut_100 | l_621;
}
const float l_622 = float(l_mut_100);
const uint32 l_623 = l_604 * l_6;
const uint32 l_624 = l_623 / uint32(32);
const uint32 l_625 = l_623 % uint32(32);
const uint32 l_626 = uint32(1) << l_6;
const uint32 l_627 = l_626 - uint32(1);
const uint32 l_628 = l_23 + l_624;
const uint32 l_629 = buffer_4[l_628];
const uint32 l_630 = l_629 >> l_625;
const uint32 l_631 = l_630 & l_627;
l_mut_100 = l_631;
const uint32 l_632 = l_625 + l_6;
const bool l_633 = l_632 > uint32(32);
if (l_633) {
const uint32 l_634 = l_23 + l_624;
const uint32 l_635 = l_634 + uint32(1);
const uint32 l_636 = buffer_4[l_635];
const uint32 l_637 = uint32(32) - l_625;
const uint32 l_638 = l_636 << l_637;
const uint32 l_639 = l_638 & l_627;
l_mut_100 = l_mut_100 | l_639;
}
const float l_640 = float(l_mut_100);
const uint32 l_641 = l_590 * l_3;
const uint32 l_642 = l_641 + l_604;
const float l_643 = buffer_0[l_642];
const float l_644 = l_622 * l_643;
l_mut_83 = l_mut_83 + l_644;
const float l_645 = l_640 * l_643;
l_mut_82 = l_mut_82 + l_645;
l_mut_81 = l_mut_81 + l_643;
}
const float l_646 = l_593 * l_mut_83;
const float l_647 = l_595 * l_mut_81;
const float l_648 = l_646 + l_647;
l_mut_85 = l_mut_85 + l_648;
const float l_649 = l_597 * l_mut_82;
const float l_650 = l_599 * l_mut_81;
const float l_651 = l_649 + l_650;
l_mut_84 = l_mut_84 + l_651;
}
const uint32 l_652 = l_0 * uint32(32);
const uint32 l_653 = l_652 + l_1;
shared_memory_11[l_653] = l_mut_85;
__syncthreads();

const bool l_654 = l_1 < uint32(16);
if (l_654) {
const uint32 l_655 = l_652 + l_1;
const uint32 l_656 = l_652 + l_1;
const uint32 l_657 = l_656 + uint32(16);
const float l_658 = shared_memory_11[l_657];
const float l_659 = shared_memory_11[l_655];
const float l_660 = l_659 + l_658;
shared_memory_11[l_655] = l_660;
}
__syncthreads();

const bool l_661 = l_1 < uint32(8);
if (l_661) {
const uint32 l_662 = l_652 + l_1;
const uint32 l_663 = l_652 + l_1;
const uint32 l_664 = l_663 + uint32(8);
const float l_665 = shared_memory_11[l_664];
const float l_666 = shared_memory_11[l_662];
const float l_667 = l_666 + l_665;
shared_memory_11[l_662] = l_667;
}
__syncthreads();

const bool l_668 = l_1 < uint32(4);
if (l_668) {
const uint32 l_669 = l_652 + l_1;
const uint32 l_670 = l_652 + l_1;
const uint32 l_671 = l_670 + uint32(4);
const float l_672 = shared_memory_11[l_671];
const float l_673 = shared_memory_11[l_669];
const float l_674 = l_673 + l_672;
shared_memory_11[l_669] = l_674;
}
__syncthreads();

const bool l_675 = l_1 < uint32(2);
if (l_675) {
const uint32 l_676 = l_652 + l_1;
const uint32 l_677 = l_652 + l_1;
const uint32 l_678 = l_677 + uint32(2);
const float l_679 = shared_memory_11[l_678];
const float l_680 = shared_memory_11[l_676];
const float l_681 = l_680 + l_679;
shared_memory_11[l_676] = l_681;
}
__syncthreads();

const bool l_682 = l_1 < uint32(1);
if (l_682) {
const uint32 l_683 = l_652 + uint32(1);
const float l_684 = shared_memory_11[l_683];
const float l_685 = shared_memory_11[l_652];
const float l_686 = l_685 + l_684;
shared_memory_11[l_652] = l_686;
}
__syncthreads();

const float l_687 = shared_memory_11[l_652];
__syncthreads();

const uint32 l_688 = l_0 * uint32(32);
const uint32 l_689 = l_688 + l_1;
shared_memory_11[l_689] = l_mut_84;
__syncthreads();

const bool l_690 = l_1 < uint32(16);
if (l_690) {
const uint32 l_691 = l_688 + l_1;
const uint32 l_692 = l_688 + l_1;
const uint32 l_693 = l_692 + uint32(16);
const float l_694 = shared_memory_11[l_693];
const float l_695 = shared_memory_11[l_691];
const float l_696 = l_695 + l_694;
shared_memory_11[l_691] = l_696;
}
__syncthreads();

const bool l_697 = l_1 < uint32(8);
if (l_697) {
const uint32 l_698 = l_688 + l_1;
const uint32 l_699 = l_688 + l_1;
const uint32 l_700 = l_699 + uint32(8);
const float l_701 = shared_memory_11[l_700];
const float l_702 = shared_memory_11[l_698];
const float l_703 = l_702 + l_701;
shared_memory_11[l_698] = l_703;
}
__syncthreads();

const bool l_704 = l_1 < uint32(4);
if (l_704) {
const uint32 l_705 = l_688 + l_1;
const uint32 l_706 = l_688 + l_1;
const uint32 l_707 = l_706 + uint32(4);
const float l_708 = shared_memory_11[l_707];
const float l_709 = shared_memory_11[l_705];
const float l_710 = l_709 + l_708;
shared_memory_11[l_705] = l_710;
}
__syncthreads();

const bool l_711 = l_1 < uint32(2);
if (l_711) {
const uint32 l_712 = l_688 + l_1;
const uint32 l_713 = l_688 + l_1;
const uint32 l_714 = l_713 + uint32(2);
const float l_715 = shared_memory_11[l_714];
const float l_716 = shared_memory_11[l_712];
const float l_717 = l_716 + l_715;
shared_memory_11[l_712] = l_717;
}
__syncthreads();

const bool l_718 = l_1 < uint32(1);
if (l_718) {
const uint32 l_719 = l_688 + uint32(1);
const float l_720 = shared_memory_11[l_719];
const float l_721 = shared_memory_11[l_688];
const float l_722 = l_721 + l_720;
shared_memory_11[l_688] = l_722;
}
__syncthreads();

const float l_723 = shared_memory_11[l_688];
__syncthreads();

const bool l_724 = l_1 == uint32(0);
const bool l_725 = l_14 < l_2;
const bool l_726 = l_724 && l_725;
if (l_726) {
const uint32 l_727 = l_590 * l_4;
const uint32 l_728 = l_727 + l_587;
const uint32 l_729 = l_728 * l_2;
const uint32 l_730 = l_729 + l_14;
l_mut_85 = float(0.0);
const bool l_731 = l_7 == uint32(0);
if (l_731) {
const float l_732 = -l_687;
const float l_733 = exp(l_732);
const float l_734 = float(1.0) + l_733;
const float l_735 = l_687 / l_734;
l_mut_85 = l_735;
} else {
const bool l_736 = l_7 == uint32(1);
if (l_736) {
const float l_737 = float(0.044714998453855515) * l_687;
const float l_738 = l_737 * l_687;
const float l_739 = l_738 * l_687;
const float l_740 = l_687 + l_739;
const float l_741 = float(0.7978845834732056) * l_740;
const float l_742 = float(0.5) * l_687;
const float l_743 = tanh(l_741);
const float l_744 = float(1.0) + l_743;
const float l_745 = l_742 * l_744;
l_mut_85 = l_745;
} else {
const bool l_746 = l_687 > float(0.0);
if (l_746) {
l_mut_85 = l_687;
}
}
}
const float l_747 = l_mut_85 * l_723;
buffer_9[l_730] = l_747;
}
l_mut_16 = l_mut_16 + uint32(1);
}
}

}
