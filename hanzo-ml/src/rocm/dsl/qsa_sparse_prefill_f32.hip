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
    uint32 static_meta[14];
};


extern "C" __global__ void __launch_bounds__(64) qsa_sparse_prefill_f_f32(
    const float* __restrict__ buffer_0, const float* __restrict__ buffer_1, const float* __restrict__ buffer_2, const uint32* __restrict__ buffer_3, const uint32* __restrict__ buffer_4, float* buffer_5, const uint32* __restrict__ buffer_6, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 warpSizeChecked = min(warpSize, blockDim.x * blockDim.y * blockDim.z);
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 8, 32 bytes
uint32 *shared_memory_52 = reinterpret_cast<uint32*>(&dynamic_shared_mem[0]);
// Shared array size: 1, 4 bytes
uint32 *shared_memory_53 = reinterpret_cast<uint32*>(&dynamic_shared_mem[32]);
// Shared array size: 64, 256 bytes
float *shared_memory_54 = reinterpret_cast<float*>(&dynamic_shared_mem[36]);
float l_mut_26;
float l_mut_31;
float l_mut_36;
float l_mut_41;
float l_mut_46;
float l_mut_47;
float l_mut_48;
float l_mut_49;
float l_mut_50;
float l_mut_51;
uint32 l_mut_62;
uint32 l_mut_63;
uint32 l_mut_64;
uint32 l_mut_68;
uint32 l_mut_93;
float l_mut_98;
uint32 l_mut_105;
uint32 l_mut_118;
float l_mut_212;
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
const float l_29 = buffer_0[l_28];
const float l_30 = l_29 * l_19;
l_mut_26 = l_30;
}
l_mut_31 = float(0.0);
const bool l_32 = l_23 < l_3;
if (l_32) {
const uint32 l_33 = l_22 + l_23;
const float l_34 = buffer_0[l_33];
const float l_35 = l_34 * l_19;
l_mut_31 = l_35;
}
l_mut_36 = float(0.0);
const bool l_37 = l_24 < l_3;
if (l_37) {
const uint32 l_38 = l_22 + l_24;
const float l_39 = buffer_0[l_38];
const float l_40 = l_39 * l_19;
l_mut_36 = l_40;
}
l_mut_41 = float(0.0);
const bool l_42 = l_25 < l_3;
if (l_42) {
const uint32 l_43 = l_22 + l_25;
const float l_44 = buffer_0[l_43];
const float l_45 = l_44 * l_19;
l_mut_41 = l_45;
}
l_mut_46 = float(0.0);
l_mut_47 = float(0.0);
l_mut_48 = float(0.0);
l_mut_49 = float(0.0);
l_mut_50 = float(-3.3999999521443642e38);
l_mut_51 = float(0.0);
const uint32 l_55 = blockIdx.y * l_5;
const uint32 l_56 = l_7 + blockIdx.y;
const uint32 l_57 = l_56 + uint32(1);
const uint32 l_58 = l_57 / l_6;
const uint32 l_59 = l_58 * l_6;
const uint32 l_60 = l_56 + uint32(1);
const uint32 l_61 = l_60 - l_59;
l_mut_62 = uint32(0);
l_mut_63 = uint32(0);
l_mut_64 = uint32(0);
while (true) {
const bool l_65 = l_mut_64 == uint32(0);
const bool l_66 = !l_65;
if (l_66) {
break;}
const bool l_67 = threadIdxGlobal == uint32(0);
if (l_67) {
l_mut_68 = uint32(0);
while (true) {
const bool l_69 = l_mut_62 < l_5;
const uint32 l_70 = l_mut_68 + l_6;
const bool l_71 = l_70 <= uint32(8);
const bool l_72 = l_69 && l_71;
const bool l_73 = !l_72;
if (l_73) {
break;}
const uint32 l_74 = l_55 + l_mut_62;
const uint32 l_75 = buffer_3[l_74];
const bool l_76 = l_75 == uint32(4294967295);
if (l_76) {
l_mut_62 = l_5;
} else {
const uint32 l_77 = l_75 * l_6;

for (uint32 l_mut_78 = uint32(0); l_mut_78 < l_6; ++l_mut_78) {
const uint32 l_79 = l_mut_68 + l_mut_78;
const uint32 l_80 = l_77 + l_mut_78;
shared_memory_52[l_79] = l_80;
}
l_mut_68 = l_mut_68 + l_6;
l_mut_62 = l_mut_62 + uint32(1);
}
}
const bool l_81 = l_mut_62 >= l_5;
const bool l_82 = l_mut_63 < l_61;
const bool l_83 = l_81 && l_82;
if (l_83) {
while (true) {
const bool l_84 = l_mut_63 < l_61;
const bool l_85 = l_mut_68 < uint32(8);
const bool l_86 = l_84 && l_85;
const bool l_87 = !l_86;
if (l_87) {
break;}
const uint32 l_88 = l_59 + l_mut_63;
shared_memory_52[l_mut_68] = l_88;
l_mut_68 = l_mut_68 + uint32(1);
l_mut_63 = l_mut_63 + uint32(1);
}
}
shared_memory_53[uint32(0)] = l_mut_68;
}
__syncthreads();

const uint32 l_89 = shared_memory_53[uint32(0)];
const bool l_90 = l_89 == uint32(0);
if (l_90) {
l_mut_64 = uint32(1);
} else {

for (uint32 l_mut_91 = uint32(0); l_mut_91 < l_89; ++l_mut_91) {
const uint32 l_92 = shared_memory_52[l_mut_91];
l_mut_68 = uint32(0);
l_mut_93 = uint32(0);
const bool l_94 = l_8 != uint32(0);
if (l_94) {
const uint32 l_95 = l_92 / l_9;
const uint32 l_96 = buffer_4[l_95];
l_mut_68 = l_96;
const uint32 l_97 = l_92 % l_9;
l_mut_93 = l_97;
}
l_mut_98 = float(0.0);
const bool l_99 = threadIdxGlobal < l_3;
if (l_99) {
const bool l_100 = l_8 == uint32(0);
if (l_100) {
const uint32 l_101 = l_16 * l_4;
const uint32 l_102 = l_101 + l_92;
const uint32 l_103 = l_102 * l_3;
const uint32 l_104 = l_103 + threadIdxGlobal;
l_mut_105 = l_104;
} else {
const bool l_106 = l_8 == uint32(1);
if (l_106) {
const uint32 l_107 = l_3 / l_10;
const uint32 l_108 = threadIdxGlobal / l_10;
const uint32 l_109 = threadIdxGlobal % l_10;
const uint32 l_110 = l_mut_68 * l_2;
const uint32 l_111 = l_110 + l_16;
const uint32 l_112 = l_111 * l_107;
const uint32 l_113 = l_112 + l_108;
const uint32 l_114 = l_113 * l_9;
const uint32 l_115 = l_114 + l_mut_93;
const uint32 l_116 = l_115 * l_10;
const uint32 l_117 = l_116 + l_109;
l_mut_118 = l_117;
} else {
const uint32 l_119 = l_mut_68 * l_2;
const uint32 l_120 = l_119 + l_16;
const uint32 l_121 = l_120 * l_9;
const uint32 l_122 = l_121 + l_mut_93;
const uint32 l_123 = l_122 * l_3;
const uint32 l_124 = l_123 + threadIdxGlobal;
l_mut_118 = l_124;
}
l_mut_105 = l_mut_118;
}
const float l_125 = buffer_1[l_mut_105];
const float l_126 = l_mut_26 * l_125;
l_mut_98 = l_mut_98 + l_126;
}
const bool l_127 = l_23 < l_3;
if (l_127) {
const bool l_128 = l_8 == uint32(0);
if (l_128) {
const uint32 l_129 = l_16 * l_4;
const uint32 l_130 = l_129 + l_92;
const uint32 l_131 = l_130 * l_3;
const uint32 l_132 = l_131 + l_23;
l_mut_118 = l_132;
} else {
const bool l_133 = l_8 == uint32(1);
if (l_133) {
const uint32 l_134 = l_3 / l_10;
const uint32 l_135 = l_23 / l_10;
const uint32 l_136 = l_23 % l_10;
const uint32 l_137 = l_mut_68 * l_2;
const uint32 l_138 = l_137 + l_16;
const uint32 l_139 = l_138 * l_134;
const uint32 l_140 = l_139 + l_135;
const uint32 l_141 = l_140 * l_9;
const uint32 l_142 = l_141 + l_mut_93;
const uint32 l_143 = l_142 * l_10;
const uint32 l_144 = l_143 + l_136;
l_mut_105 = l_144;
} else {
const uint32 l_145 = l_mut_68 * l_2;
const uint32 l_146 = l_145 + l_16;
const uint32 l_147 = l_146 * l_9;
const uint32 l_148 = l_147 + l_mut_93;
const uint32 l_149 = l_148 * l_3;
const uint32 l_150 = l_149 + l_23;
l_mut_105 = l_150;
}
l_mut_118 = l_mut_105;
}
const float l_151 = buffer_1[l_mut_118];
const float l_152 = l_mut_31 * l_151;
l_mut_98 = l_mut_98 + l_152;
}
const bool l_153 = l_24 < l_3;
if (l_153) {
const bool l_154 = l_8 == uint32(0);
if (l_154) {
const uint32 l_155 = l_16 * l_4;
const uint32 l_156 = l_155 + l_92;
const uint32 l_157 = l_156 * l_3;
const uint32 l_158 = l_157 + l_24;
l_mut_118 = l_158;
} else {
const bool l_159 = l_8 == uint32(1);
if (l_159) {
const uint32 l_160 = l_3 / l_10;
const uint32 l_161 = l_24 / l_10;
const uint32 l_162 = l_24 % l_10;
const uint32 l_163 = l_mut_68 * l_2;
const uint32 l_164 = l_163 + l_16;
const uint32 l_165 = l_164 * l_160;
const uint32 l_166 = l_165 + l_161;
const uint32 l_167 = l_166 * l_9;
const uint32 l_168 = l_167 + l_mut_93;
const uint32 l_169 = l_168 * l_10;
const uint32 l_170 = l_169 + l_162;
l_mut_105 = l_170;
} else {
const uint32 l_171 = l_mut_68 * l_2;
const uint32 l_172 = l_171 + l_16;
const uint32 l_173 = l_172 * l_9;
const uint32 l_174 = l_173 + l_mut_93;
const uint32 l_175 = l_174 * l_3;
const uint32 l_176 = l_175 + l_24;
l_mut_105 = l_176;
}
l_mut_118 = l_mut_105;
}
const float l_177 = buffer_1[l_mut_118];
const float l_178 = l_mut_36 * l_177;
l_mut_98 = l_mut_98 + l_178;
}
const bool l_179 = l_25 < l_3;
if (l_179) {
const bool l_180 = l_8 == uint32(0);
if (l_180) {
const uint32 l_181 = l_16 * l_4;
const uint32 l_182 = l_181 + l_92;
const uint32 l_183 = l_182 * l_3;
const uint32 l_184 = l_183 + l_25;
l_mut_118 = l_184;
} else {
const bool l_185 = l_8 == uint32(1);
if (l_185) {
const uint32 l_186 = l_3 / l_10;
const uint32 l_187 = l_25 / l_10;
const uint32 l_188 = l_25 % l_10;
const uint32 l_189 = l_mut_68 * l_2;
const uint32 l_190 = l_189 + l_16;
const uint32 l_191 = l_190 * l_186;
const uint32 l_192 = l_191 + l_187;
const uint32 l_193 = l_192 * l_9;
const uint32 l_194 = l_193 + l_mut_93;
const uint32 l_195 = l_194 * l_10;
const uint32 l_196 = l_195 + l_188;
l_mut_105 = l_196;
} else {
const uint32 l_197 = l_mut_68 * l_2;
const uint32 l_198 = l_197 + l_16;
const uint32 l_199 = l_198 * l_9;
const uint32 l_200 = l_199 + l_mut_93;
const uint32 l_201 = l_200 * l_3;
const uint32 l_202 = l_201 + l_25;
l_mut_105 = l_202;
}
l_mut_118 = l_mut_105;
}
const float l_203 = buffer_1[l_mut_118];
const float l_204 = l_mut_41 * l_203;
l_mut_98 = l_mut_98 + l_204;
}
auto plane_l_205 = [&]() -> float {
    float acc = l_mut_98;
    for (uint offset = 1; offset < warpSizeChecked; offset *=2 ) {
acc += __shfl_xor(acc, offset);
    };
    return acc;
};
const float l_205 = plane_l_205();
const uint32 l_206 = threadIdxGlobal % warpSize;
const bool l_207 = l_206 == uint32(0);
if (l_207) {
const uint32 l_208 = threadIdxGlobal / warpSize;
const uint32 l_209 = l_208 * uint32(8);
const uint32 l_210 = l_209 + l_mut_91;
shared_memory_54[l_210] = l_205;
}
}
__syncthreads();

l_mut_98 = float(-3.3999999521443642e38);

for (uint32 l_mut_211 = uint32(0); l_mut_211 < l_89; ++l_mut_211) {
l_mut_212 = float(0.0);

for (uint32 l_mut_213 = uint32(0); l_mut_213 < l_14; ++l_mut_213) {
const uint32 l_214 = l_mut_213 * uint32(8);
const uint32 l_215 = l_214 + l_mut_211;
const float l_216 = shared_memory_54[l_215];
l_mut_212 = l_mut_212 + l_216;
}
const bool l_217 = l_mut_212 > l_mut_98;
if (l_217) {
l_mut_98 = l_mut_212;
}
}
l_mut_212 = l_mut_98;
const bool l_218 = l_mut_50 > l_mut_212;
if (l_218) {
l_mut_212 = l_mut_50;
}
l_mut_98 = float(0.0);
const bool l_219 = l_mut_50 > float(-3.0000000054977558e38);
if (l_219) {
const float l_220 = l_mut_50 - l_mut_212;
const float l_221 = exp(l_220);
l_mut_98 = l_221;
}
l_mut_51 = l_mut_51 * l_mut_98;
l_mut_46 = l_mut_46 * l_mut_98;
l_mut_47 = l_mut_47 * l_mut_98;
l_mut_48 = l_mut_48 * l_mut_98;
l_mut_49 = l_mut_49 * l_mut_98;

for (uint32 l_mut_222 = uint32(0); l_mut_222 < l_89; ++l_mut_222) {
l_mut_98 = float(0.0);

for (uint32 l_mut_223 = uint32(0); l_mut_223 < l_14; ++l_mut_223) {
const uint32 l_224 = l_mut_223 * uint32(8);
const uint32 l_225 = l_224 + l_mut_222;
const float l_226 = shared_memory_54[l_225];
l_mut_98 = l_mut_98 + l_226;
}
const float l_227 = l_mut_98 - l_mut_212;
const float l_228 = exp(l_227);
l_mut_51 = l_mut_51 + l_228;
const uint32 l_229 = shared_memory_52[l_mut_222];
l_mut_118 = uint32(0);
l_mut_105 = uint32(0);
const bool l_230 = l_8 != uint32(0);
if (l_230) {
const uint32 l_231 = l_229 / l_9;
const uint32 l_232 = buffer_4[l_231];
l_mut_118 = l_232;
const uint32 l_233 = l_229 % l_9;
l_mut_105 = l_233;
}
const bool l_234 = threadIdxGlobal < l_3;
if (l_234) {
const bool l_235 = l_8 == uint32(0);
if (l_235) {
const uint32 l_236 = l_16 * l_4;
const uint32 l_237 = l_236 + l_229;
const uint32 l_238 = l_237 * l_3;
const uint32 l_239 = l_238 + threadIdxGlobal;
l_mut_93 = l_239;
} else {
const bool l_240 = l_8 == uint32(1);
if (l_240) {
const uint32 l_241 = l_mut_118 * l_2;
const uint32 l_242 = l_241 + l_16;
const uint32 l_243 = l_242 * l_3;
const uint32 l_244 = l_243 + threadIdxGlobal;
const uint32 l_245 = l_244 * l_9;
const uint32 l_246 = l_245 + l_mut_105;
l_mut_68 = l_246;
} else {
const uint32 l_247 = l_mut_118 * l_2;
const uint32 l_248 = l_247 + l_16;
const uint32 l_249 = l_248 * l_9;
const uint32 l_250 = l_249 + l_mut_105;
const uint32 l_251 = l_250 * l_3;
const uint32 l_252 = l_251 + threadIdxGlobal;
l_mut_68 = l_252;
}
l_mut_93 = l_mut_68;
}
const float l_253 = buffer_2[l_mut_93];
const float l_254 = l_228 * l_253;
l_mut_46 = l_mut_46 + l_254;
}
const bool l_255 = l_23 < l_3;
if (l_255) {
const bool l_256 = l_8 == uint32(0);
if (l_256) {
const uint32 l_257 = l_16 * l_4;
const uint32 l_258 = l_257 + l_229;
const uint32 l_259 = l_258 * l_3;
const uint32 l_260 = l_259 + l_23;
l_mut_93 = l_260;
} else {
const bool l_261 = l_8 == uint32(1);
if (l_261) {
const uint32 l_262 = l_mut_118 * l_2;
const uint32 l_263 = l_262 + l_16;
const uint32 l_264 = l_263 * l_3;
const uint32 l_265 = l_264 + l_23;
const uint32 l_266 = l_265 * l_9;
const uint32 l_267 = l_266 + l_mut_105;
l_mut_68 = l_267;
} else {
const uint32 l_268 = l_mut_118 * l_2;
const uint32 l_269 = l_268 + l_16;
const uint32 l_270 = l_269 * l_9;
const uint32 l_271 = l_270 + l_mut_105;
const uint32 l_272 = l_271 * l_3;
const uint32 l_273 = l_272 + l_23;
l_mut_68 = l_273;
}
l_mut_93 = l_mut_68;
}
const float l_274 = buffer_2[l_mut_93];
const float l_275 = l_228 * l_274;
l_mut_47 = l_mut_47 + l_275;
}
const bool l_276 = l_24 < l_3;
if (l_276) {
const bool l_277 = l_8 == uint32(0);
if (l_277) {
const uint32 l_278 = l_16 * l_4;
const uint32 l_279 = l_278 + l_229;
const uint32 l_280 = l_279 * l_3;
const uint32 l_281 = l_280 + l_24;
l_mut_93 = l_281;
} else {
const bool l_282 = l_8 == uint32(1);
if (l_282) {
const uint32 l_283 = l_mut_118 * l_2;
const uint32 l_284 = l_283 + l_16;
const uint32 l_285 = l_284 * l_3;
const uint32 l_286 = l_285 + l_24;
const uint32 l_287 = l_286 * l_9;
const uint32 l_288 = l_287 + l_mut_105;
l_mut_68 = l_288;
} else {
const uint32 l_289 = l_mut_118 * l_2;
const uint32 l_290 = l_289 + l_16;
const uint32 l_291 = l_290 * l_9;
const uint32 l_292 = l_291 + l_mut_105;
const uint32 l_293 = l_292 * l_3;
const uint32 l_294 = l_293 + l_24;
l_mut_68 = l_294;
}
l_mut_93 = l_mut_68;
}
const float l_295 = buffer_2[l_mut_93];
const float l_296 = l_228 * l_295;
l_mut_48 = l_mut_48 + l_296;
}
const bool l_297 = l_25 < l_3;
if (l_297) {
const bool l_298 = l_8 == uint32(0);
if (l_298) {
const uint32 l_299 = l_16 * l_4;
const uint32 l_300 = l_299 + l_229;
const uint32 l_301 = l_300 * l_3;
const uint32 l_302 = l_301 + l_25;
l_mut_93 = l_302;
} else {
const bool l_303 = l_8 == uint32(1);
if (l_303) {
const uint32 l_304 = l_mut_118 * l_2;
const uint32 l_305 = l_304 + l_16;
const uint32 l_306 = l_305 * l_3;
const uint32 l_307 = l_306 + l_25;
const uint32 l_308 = l_307 * l_9;
const uint32 l_309 = l_308 + l_mut_105;
l_mut_68 = l_309;
} else {
const uint32 l_310 = l_mut_118 * l_2;
const uint32 l_311 = l_310 + l_16;
const uint32 l_312 = l_311 * l_9;
const uint32 l_313 = l_312 + l_mut_105;
const uint32 l_314 = l_313 * l_3;
const uint32 l_315 = l_314 + l_25;
l_mut_68 = l_315;
}
l_mut_93 = l_mut_68;
}
const float l_316 = buffer_2[l_mut_93];
const float l_317 = l_228 * l_316;
l_mut_49 = l_mut_49 + l_317;
}
}
l_mut_50 = l_mut_212;
__syncthreads();

}
}
l_mut_212 = float(0.0);
const bool l_318 = l_mut_51 > float(0.0);
if (l_318) {
const float l_319 = float(1.0) / l_mut_51;
l_mut_212 = l_319;
}
const bool l_320 = threadIdxGlobal < l_3;
if (l_320) {
const uint32 l_321 = l_22 + threadIdxGlobal;
const float l_322 = l_mut_46 * l_mut_212;
buffer_5[l_321] = l_322;
}
const bool l_323 = l_23 < l_3;
if (l_323) {
const uint32 l_324 = l_22 + l_23;
const float l_325 = l_mut_47 * l_mut_212;
buffer_5[l_324] = l_325;
}
const bool l_326 = l_24 < l_3;
if (l_326) {
const uint32 l_327 = l_22 + l_24;
const float l_328 = l_mut_48 * l_mut_212;
buffer_5[l_327] = l_328;
}
const bool l_329 = l_25 < l_3;
if (l_329) {
const uint32 l_330 = l_22 + l_25;
const float l_331 = l_mut_49 * l_mut_212;
buffer_5[l_330] = l_331;
}

}
