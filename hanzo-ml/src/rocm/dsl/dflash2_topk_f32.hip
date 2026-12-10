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
    uint32 static_meta[8];
};


extern "C" __global__ void __launch_bounds__(256) dflash2_topk_f_f32(
    const float* __restrict__ buffer_0, float* buffer_1, uint32* buffer_2, const uint32* __restrict__ buffer_3, const info_st* __restrict__ info_ptr
) {
uint32 threadIdxGlobal = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * (blockDim.x * blockDim.y);
uint32 blockIdxGlobal = (blockIdx.z * gridDim.y * gridDim.x) + (blockIdx.y * gridDim.x) + blockIdx.x;
extern __shared__ __align__(4) uchar dynamic_shared_mem[];
const info_st& info = *info_ptr;
const uint32* dynamic_meta = reinterpret_cast<const uint32*>(
                    reinterpret_cast<const char*>(info_ptr) + sizeof(info_st)
                );

// Shared array size: 512, 2048 bytes
float *shared_memory_5 = reinterpret_cast<float*>(&dynamic_shared_mem[0]);
// Shared array size: 512, 2048 bytes
uint32 *shared_memory_6 = reinterpret_cast<uint32*>(&dynamic_shared_mem[2048]);
// Shared array size: 2, 8 bytes
uint32 *shared_memory_7 = reinterpret_cast<uint32*>(&dynamic_shared_mem[4096]);
// Shared array size: 1, 4 bytes
float *shared_memory_8 = reinterpret_cast<float*>(&dynamic_shared_mem[4104]);
// Shared array size: 1, 4 bytes
uint32 *shared_memory_9 = reinterpret_cast<uint32*>(&dynamic_shared_mem[4108]);
float l_mut_10;
uint32 l_mut_11;
uint32 l_mut_12;
bool l_mut_18;
uint32 l_mut_31;
bool l_mut_52;
uint32 l_mut_106;
uint32 l_mut_110;
uint32 l_mut_183;
bool l_mut_198;
bool l_mut_205;
const uint32 l_0 = buffer_3[uint32(0)];
const uint32 l_1 = buffer_3[uint32(1)];
const uint32 l_2 = buffer_3[uint32(2)];
const bool l_3 = blockIdxGlobal >= l_0;
if (l_3) {
return;}
const uint32 l_4 = blockIdxGlobal * l_1;
l_mut_10 = float(-3.4028234663852886e38);
l_mut_11 = uint32(4294967295);
l_mut_12 = threadIdxGlobal;
while (true) {
const bool l_13 = l_mut_12 < l_1;
const bool l_14 = !l_13;
if (l_14) {
break;}
const uint32 l_15 = l_4 + l_mut_12;
const float l_16 = buffer_0[l_15];
const bool l_17 = l_16 == l_16;
l_mut_18 = bool(false);
const bool l_19 = l_mut_12 == uint32(4294967295);
if (l_19) {
l_mut_18 = bool(false);
} else {
const bool l_20 = l_mut_11 == uint32(4294967295);
if (l_20) {
l_mut_18 = bool(true);
} else {
const bool l_21 = l_16 > l_mut_10;
if (l_21) {
l_mut_18 = bool(true);
} else {
const bool l_22 = l_16 == l_mut_10;
const bool l_23 = l_mut_12 < l_mut_11;
const bool l_24 = l_22 && l_23;
if (l_24) {
l_mut_18 = bool(true);
}
}
}
}
const bool l_25 = l_17 && l_mut_18;
if (l_25) {
l_mut_10 = l_16;
l_mut_11 = l_mut_12;
}
l_mut_12 = l_mut_12 + uint32(256);
}
shared_memory_5[threadIdxGlobal] = l_mut_10;
shared_memory_6[threadIdxGlobal] = l_mut_11;
const uint32 l_26 = threadIdxGlobal + uint32(256);
shared_memory_5[l_26] = float(-3.4028234663852886e38);
const uint32 l_27 = threadIdxGlobal + uint32(256);
shared_memory_6[l_27] = uint32(4294967295);
__syncthreads();

l_mut_11 = uint32(2);
while (true) {
const bool l_28 = l_mut_11 <= uint32(512);
const bool l_29 = !l_28;
if (l_29) {
break;}
const uint32 l_30 = l_mut_11 >> uint32(1);
l_mut_31 = l_30;
while (true) {
const bool l_32 = l_mut_31 > uint32(0);
const bool l_33 = !l_32;
if (l_33) {
break;}
const uint32 l_34 = uint32(2) * threadIdxGlobal;
const uint32 l_35 = l_mut_31 - uint32(1);
const uint32 l_36 = threadIdxGlobal & l_35;
const uint32 l_37 = l_34 - l_36;
const uint32 l_38 = l_37 & l_mut_11;
const bool l_39 = l_38 != uint32(0);
const float l_40 = shared_memory_5[l_37];
const uint32 l_41 = shared_memory_6[l_37];
const uint32 l_42 = l_37 + l_mut_31;
const float l_43 = shared_memory_5[l_42];
const uint32 l_44 = l_37 + l_mut_31;
const uint32 l_45 = shared_memory_6[l_44];
if (l_39) {
l_mut_18 = bool(false);
const bool l_46 = l_41 == uint32(4294967295);
if (l_46) {
l_mut_18 = bool(false);
} else {
const bool l_47 = l_45 == uint32(4294967295);
if (l_47) {
l_mut_18 = bool(true);
} else {
const bool l_48 = l_40 > l_43;
if (l_48) {
l_mut_18 = bool(true);
} else {
const bool l_49 = l_40 == l_43;
const bool l_50 = l_41 < l_45;
const bool l_51 = l_49 && l_50;
if (l_51) {
l_mut_18 = bool(true);
}
}
}
}
l_mut_52 = l_mut_18;
} else {
l_mut_18 = bool(false);
const bool l_53 = l_45 == uint32(4294967295);
if (l_53) {
l_mut_18 = bool(false);
} else {
const bool l_54 = l_41 == uint32(4294967295);
if (l_54) {
l_mut_18 = bool(true);
} else {
const bool l_55 = l_43 > l_40;
if (l_55) {
l_mut_18 = bool(true);
} else {
const bool l_56 = l_43 == l_40;
const bool l_57 = l_45 < l_41;
const bool l_58 = l_56 && l_57;
if (l_58) {
l_mut_18 = bool(true);
}
}
}
}
l_mut_52 = l_mut_18;
}
if (l_mut_52) {
shared_memory_5[l_37] = l_43;
const uint32 l_59 = l_37 + l_mut_31;
shared_memory_5[l_59] = l_40;
shared_memory_6[l_37] = l_45;
const uint32 l_60 = l_37 + l_mut_31;
shared_memory_6[l_60] = l_41;
}
__syncthreads();

l_mut_31 = l_mut_31 >> uint32(1);
}
l_mut_11 = l_mut_11 << uint32(1);
}
const bool l_61 = l_1 <= uint32(256);
const uint32 l_62 = l_2 - uint32(1);
const uint32 l_63 = shared_memory_6[l_62];
const bool l_64 = l_63 == uint32(4294967295);
const bool l_65 = l_61 || l_64;
if (l_65) {
const bool l_66 = threadIdxGlobal < l_2;
if (l_66) {
const uint32 l_67 = blockIdxGlobal * l_2;
const uint32 l_68 = l_67 + threadIdxGlobal;
const float l_69 = shared_memory_5[threadIdxGlobal];
buffer_1[l_68] = l_69;
const uint32 l_70 = blockIdxGlobal * l_2;
const uint32 l_71 = l_70 + threadIdxGlobal;
const uint32 l_72 = shared_memory_6[threadIdxGlobal];
buffer_2[l_71] = l_72;
}
return;}
const bool l_73 = threadIdxGlobal == uint32(0);
if (l_73) {
const uint32 l_74 = l_2 - uint32(1);
const float l_75 = shared_memory_5[l_74];
shared_memory_8[uint32(0)] = l_75;
const uint32 l_76 = l_2 - uint32(1);
const uint32 l_77 = shared_memory_6[l_76];
shared_memory_9[uint32(0)] = l_77;
uint32* l_78 = &shared_memory_7[uint32(0)];
uint32 _tmp_0 = atomicExch(l_78, uint32(0));
}
__syncthreads();

const float l_79 = shared_memory_8[uint32(0)];
const uint32 l_80 = shared_memory_9[uint32(0)];
l_mut_31 = threadIdxGlobal;
while (true) {
const bool l_81 = l_mut_31 < l_1;
const bool l_82 = !l_81;
if (l_82) {
break;}
const uint32 l_83 = l_4 + l_mut_31;
const float l_84 = buffer_0[l_83];
const bool l_85 = l_84 == l_84;
l_mut_52 = bool(false);
const bool l_86 = l_mut_31 == uint32(4294967295);
if (l_86) {
l_mut_52 = bool(false);
} else {
const bool l_87 = l_80 == uint32(4294967295);
if (l_87) {
l_mut_52 = bool(true);
} else {
const bool l_88 = l_84 > l_79;
if (l_88) {
l_mut_52 = bool(true);
} else {
const bool l_89 = l_84 == l_79;
const bool l_90 = l_mut_31 < l_80;
const bool l_91 = l_89 && l_90;
if (l_91) {
l_mut_52 = bool(true);
}
}
}
}
const bool l_92 = l_84 == l_79;
const bool l_93 = l_mut_31 == l_80;
const bool l_94 = l_92 && l_93;
const bool l_95 = l_mut_52 || l_94;
const bool l_96 = l_85 && l_95;
if (l_96) {
uint32* l_97 = &shared_memory_7[uint32(0)];
const uint32 l_98 = atomicAdd(l_97, uint32(1));
const bool l_99 = l_98 < uint32(512);
if (l_99) {
shared_memory_5[l_98] = l_84;
shared_memory_6[l_98] = l_mut_31;
}
}
l_mut_31 = l_mut_31 + uint32(256);
}
__syncthreads();

uint32* l_100 = &shared_memory_7[uint32(0)];
const uint32 l_101 = atomicAdd(l_100, uint32(0));
const bool l_102 = l_101 <= uint32(512);
if (l_102) {
l_mut_11 = threadIdxGlobal;
while (true) {
const bool l_103 = l_mut_11 < uint32(512);
const bool l_104 = !l_103;
if (l_104) {
break;}
const bool l_105 = l_mut_11 >= l_101;
if (l_105) {
shared_memory_5[l_mut_11] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_11] = uint32(4294967295);
}
l_mut_11 = l_mut_11 + uint32(256);
}
__syncthreads();

l_mut_106 = uint32(2);
while (true) {
const bool l_107 = l_mut_106 <= uint32(512);
const bool l_108 = !l_107;
if (l_108) {
break;}
const uint32 l_109 = l_mut_106 >> uint32(1);
l_mut_110 = l_109;
while (true) {
const bool l_111 = l_mut_110 > uint32(0);
const bool l_112 = !l_111;
if (l_112) {
break;}
const uint32 l_113 = uint32(2) * threadIdxGlobal;
const uint32 l_114 = l_mut_110 - uint32(1);
const uint32 l_115 = threadIdxGlobal & l_114;
const uint32 l_116 = l_113 - l_115;
const uint32 l_117 = l_116 & l_mut_106;
const bool l_118 = l_117 != uint32(0);
const float l_119 = shared_memory_5[l_116];
const uint32 l_120 = shared_memory_6[l_116];
const uint32 l_121 = l_116 + l_mut_110;
const float l_122 = shared_memory_5[l_121];
const uint32 l_123 = l_116 + l_mut_110;
const uint32 l_124 = shared_memory_6[l_123];
if (l_118) {
l_mut_52 = bool(false);
const bool l_125 = l_120 == uint32(4294967295);
if (l_125) {
l_mut_52 = bool(false);
} else {
const bool l_126 = l_124 == uint32(4294967295);
if (l_126) {
l_mut_52 = bool(true);
} else {
const bool l_127 = l_119 > l_122;
if (l_127) {
l_mut_52 = bool(true);
} else {
const bool l_128 = l_119 == l_122;
const bool l_129 = l_120 < l_124;
const bool l_130 = l_128 && l_129;
if (l_130) {
l_mut_52 = bool(true);
}
}
}
}
l_mut_18 = l_mut_52;
} else {
l_mut_52 = bool(false);
const bool l_131 = l_124 == uint32(4294967295);
if (l_131) {
l_mut_52 = bool(false);
} else {
const bool l_132 = l_120 == uint32(4294967295);
if (l_132) {
l_mut_52 = bool(true);
} else {
const bool l_133 = l_122 > l_119;
if (l_133) {
l_mut_52 = bool(true);
} else {
const bool l_134 = l_122 == l_119;
const bool l_135 = l_124 < l_120;
const bool l_136 = l_134 && l_135;
if (l_136) {
l_mut_52 = bool(true);
}
}
}
}
l_mut_18 = l_mut_52;
}
if (l_mut_18) {
shared_memory_5[l_116] = l_122;
const uint32 l_137 = l_116 + l_mut_110;
shared_memory_5[l_137] = l_119;
shared_memory_6[l_116] = l_124;
const uint32 l_138 = l_116 + l_mut_110;
shared_memory_6[l_138] = l_120;
}
__syncthreads();

l_mut_110 = l_mut_110 >> uint32(1);
}
l_mut_106 = l_mut_106 << uint32(1);
}
const bool l_139 = threadIdxGlobal < l_2;
if (l_139) {
const uint32 l_140 = blockIdxGlobal * l_2;
const uint32 l_141 = l_140 + threadIdxGlobal;
const float l_142 = shared_memory_5[threadIdxGlobal];
buffer_1[l_141] = l_142;
const uint32 l_143 = blockIdxGlobal * l_2;
const uint32 l_144 = l_143 + threadIdxGlobal;
const uint32 l_145 = shared_memory_6[threadIdxGlobal];
buffer_2[l_144] = l_145;
}
return;}
shared_memory_5[threadIdxGlobal] = float(-3.4028234663852886e38);
shared_memory_6[threadIdxGlobal] = uint32(4294967295);
const uint32 l_146 = threadIdxGlobal + uint32(256);
shared_memory_5[l_146] = float(-3.4028234663852886e38);
const uint32 l_147 = threadIdxGlobal + uint32(256);
shared_memory_6[l_147] = uint32(4294967295);
const bool l_148 = threadIdxGlobal == uint32(0);
if (l_148) {
uint32* l_149 = &shared_memory_7[uint32(0)];
uint32 _tmp_1 = atomicExch(l_149, uint32(0));
shared_memory_8[uint32(0)] = float(-3.4028234663852886e38);
shared_memory_9[uint32(0)] = uint32(4294967295);
}
__syncthreads();

l_mut_110 = uint32(0);
while (true) {
const bool l_150 = l_mut_110 < l_1;
const bool l_151 = !l_150;
if (l_151) {
break;}
const uint32 l_152 = l_mut_110 + threadIdxGlobal;
l_mut_10 = float(-3.4028234663852886e38);
l_mut_52 = bool(false);
const bool l_153 = l_152 < l_1;
if (l_153) {
const uint32 l_154 = l_4 + l_152;
const float l_155 = buffer_0[l_154];
l_mut_10 = l_155;
const bool l_156 = l_mut_10 == l_mut_10;
l_mut_52 = l_156;
}
const float l_157 = shared_memory_8[uint32(0)];
const uint32 l_158 = shared_memory_9[uint32(0)];
l_mut_18 = bool(false);
const bool l_159 = l_152 == uint32(4294967295);
if (l_159) {
l_mut_18 = bool(false);
} else {
const bool l_160 = l_158 == uint32(4294967295);
if (l_160) {
l_mut_18 = bool(true);
} else {
const bool l_161 = l_mut_10 > l_157;
if (l_161) {
l_mut_18 = bool(true);
} else {
const bool l_162 = l_mut_10 == l_157;
const bool l_163 = l_152 < l_158;
const bool l_164 = l_162 && l_163;
if (l_164) {
l_mut_18 = bool(true);
}
}
}
}
const bool l_165 = l_mut_52 && l_mut_18;
l_mut_18 = l_165;
const bool l_166 = threadIdxGlobal == uint32(0);
if (l_166) {
uint32* l_167 = &shared_memory_7[uint32(1)];
uint32 _tmp_2 = atomicExch(l_167, uint32(0));
}
__syncthreads();

if (l_mut_18) {
uint32* l_168 = &shared_memory_7[uint32(1)];
const uint32 l_169 = atomicAdd(l_168, uint32(1));
}
__syncthreads();

uint32* l_170 = &shared_memory_7[uint32(1)];
const uint32 l_171 = atomicAdd(l_170, uint32(0));
const bool l_172 = l_171 > uint32(0);
if (l_172) {
uint32* l_173 = &shared_memory_7[uint32(0)];
const uint32 l_174 = atomicAdd(l_173, uint32(0));
const uint32 l_175 = l_174 + l_171;
const bool l_176 = l_175 > uint32(512);
if (l_176) {
l_mut_106 = threadIdxGlobal;
while (true) {
const bool l_177 = l_mut_106 < uint32(512);
const bool l_178 = !l_177;
if (l_178) {
break;}
const bool l_179 = l_mut_106 >= l_174;
if (l_179) {
shared_memory_5[l_mut_106] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_106] = uint32(4294967295);
}
l_mut_106 = l_mut_106 + uint32(256);
}
__syncthreads();

l_mut_11 = uint32(2);
while (true) {
const bool l_180 = l_mut_11 <= uint32(512);
const bool l_181 = !l_180;
if (l_181) {
break;}
const uint32 l_182 = l_mut_11 >> uint32(1);
l_mut_183 = l_182;
while (true) {
const bool l_184 = l_mut_183 > uint32(0);
const bool l_185 = !l_184;
if (l_185) {
break;}
const uint32 l_186 = uint32(2) * threadIdxGlobal;
const uint32 l_187 = l_mut_183 - uint32(1);
const uint32 l_188 = threadIdxGlobal & l_187;
const uint32 l_189 = l_186 - l_188;
const uint32 l_190 = l_189 & l_mut_11;
const bool l_191 = l_190 != uint32(0);
const float l_192 = shared_memory_5[l_189];
const uint32 l_193 = shared_memory_6[l_189];
const uint32 l_194 = l_189 + l_mut_183;
const float l_195 = shared_memory_5[l_194];
const uint32 l_196 = l_189 + l_mut_183;
const uint32 l_197 = shared_memory_6[l_196];
if (l_191) {
l_mut_198 = bool(false);
const bool l_199 = l_193 == uint32(4294967295);
if (l_199) {
l_mut_198 = bool(false);
} else {
const bool l_200 = l_197 == uint32(4294967295);
if (l_200) {
l_mut_198 = bool(true);
} else {
const bool l_201 = l_192 > l_195;
if (l_201) {
l_mut_198 = bool(true);
} else {
const bool l_202 = l_192 == l_195;
const bool l_203 = l_193 < l_197;
const bool l_204 = l_202 && l_203;
if (l_204) {
l_mut_198 = bool(true);
}
}
}
}
l_mut_205 = l_mut_198;
} else {
l_mut_198 = bool(false);
const bool l_206 = l_197 == uint32(4294967295);
if (l_206) {
l_mut_198 = bool(false);
} else {
const bool l_207 = l_193 == uint32(4294967295);
if (l_207) {
l_mut_198 = bool(true);
} else {
const bool l_208 = l_195 > l_192;
if (l_208) {
l_mut_198 = bool(true);
} else {
const bool l_209 = l_195 == l_192;
const bool l_210 = l_197 < l_193;
const bool l_211 = l_209 && l_210;
if (l_211) {
l_mut_198 = bool(true);
}
}
}
}
l_mut_205 = l_mut_198;
}
if (l_mut_205) {
shared_memory_5[l_189] = l_195;
const uint32 l_212 = l_189 + l_mut_183;
shared_memory_5[l_212] = l_192;
shared_memory_6[l_189] = l_197;
const uint32 l_213 = l_189 + l_mut_183;
shared_memory_6[l_213] = l_193;
}
__syncthreads();

l_mut_183 = l_mut_183 >> uint32(1);
}
l_mut_11 = l_mut_11 << uint32(1);
}
const bool l_214 = threadIdxGlobal == uint32(0);
if (l_214) {
uint32* l_215 = &shared_memory_7[uint32(0)];
uint32 _tmp_3 = atomicExch(l_215, l_2);
const uint32 l_216 = l_2 - uint32(1);
const float l_217 = shared_memory_5[l_216];
shared_memory_8[uint32(0)] = l_217;
const uint32 l_218 = l_2 - uint32(1);
const uint32 l_219 = shared_memory_6[l_218];
shared_memory_9[uint32(0)] = l_219;
}
__syncthreads();

const float l_220 = shared_memory_8[uint32(0)];
const uint32 l_221 = shared_memory_9[uint32(0)];
l_mut_205 = bool(false);
const bool l_222 = l_152 == uint32(4294967295);
if (l_222) {
l_mut_205 = bool(false);
} else {
const bool l_223 = l_221 == uint32(4294967295);
if (l_223) {
l_mut_205 = bool(true);
} else {
const bool l_224 = l_mut_10 > l_220;
if (l_224) {
l_mut_205 = bool(true);
} else {
const bool l_225 = l_mut_10 == l_220;
const bool l_226 = l_152 < l_221;
const bool l_227 = l_225 && l_226;
if (l_227) {
l_mut_205 = bool(true);
}
}
}
}
const bool l_228 = l_mut_52 && l_mut_205;
l_mut_18 = l_228;
}
if (l_mut_18) {
uint32* l_229 = &shared_memory_7[uint32(0)];
const uint32 l_230 = atomicAdd(l_229, uint32(1));
const bool l_231 = l_230 < uint32(512);
if (l_231) {
shared_memory_5[l_230] = l_mut_10;
shared_memory_6[l_230] = l_152;
}
}
__syncthreads();

uint32* l_232 = &shared_memory_7[uint32(0)];
const uint32 l_233 = atomicAdd(l_232, uint32(0));
const uint32 l_234 = shared_memory_9[uint32(0)];
const bool l_235 = l_234 == uint32(4294967295);
const bool l_236 = l_233 >= l_2;
const bool l_237 = l_235 && l_236;
if (l_237) {
l_mut_183 = threadIdxGlobal;
while (true) {
const bool l_238 = l_mut_183 < uint32(512);
const bool l_239 = !l_238;
if (l_239) {
break;}
const bool l_240 = l_mut_183 >= l_233;
if (l_240) {
shared_memory_5[l_mut_183] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_183] = uint32(4294967295);
}
l_mut_183 = l_mut_183 + uint32(256);
}
__syncthreads();

l_mut_106 = uint32(2);
while (true) {
const bool l_241 = l_mut_106 <= uint32(512);
const bool l_242 = !l_241;
if (l_242) {
break;}
const uint32 l_243 = l_mut_106 >> uint32(1);
l_mut_11 = l_243;
while (true) {
const bool l_244 = l_mut_11 > uint32(0);
const bool l_245 = !l_244;
if (l_245) {
break;}
const uint32 l_246 = uint32(2) * threadIdxGlobal;
const uint32 l_247 = l_mut_11 - uint32(1);
const uint32 l_248 = threadIdxGlobal & l_247;
const uint32 l_249 = l_246 - l_248;
const uint32 l_250 = l_249 & l_mut_106;
const bool l_251 = l_250 != uint32(0);
const float l_252 = shared_memory_5[l_249];
const uint32 l_253 = shared_memory_6[l_249];
const uint32 l_254 = l_249 + l_mut_11;
const float l_255 = shared_memory_5[l_254];
const uint32 l_256 = l_249 + l_mut_11;
const uint32 l_257 = shared_memory_6[l_256];
if (l_251) {
l_mut_205 = bool(false);
const bool l_258 = l_253 == uint32(4294967295);
if (l_258) {
l_mut_205 = bool(false);
} else {
const bool l_259 = l_257 == uint32(4294967295);
if (l_259) {
l_mut_205 = bool(true);
} else {
const bool l_260 = l_252 > l_255;
if (l_260) {
l_mut_205 = bool(true);
} else {
const bool l_261 = l_252 == l_255;
const bool l_262 = l_253 < l_257;
const bool l_263 = l_261 && l_262;
if (l_263) {
l_mut_205 = bool(true);
}
}
}
}
l_mut_198 = l_mut_205;
} else {
l_mut_205 = bool(false);
const bool l_264 = l_257 == uint32(4294967295);
if (l_264) {
l_mut_205 = bool(false);
} else {
const bool l_265 = l_253 == uint32(4294967295);
if (l_265) {
l_mut_205 = bool(true);
} else {
const bool l_266 = l_255 > l_252;
if (l_266) {
l_mut_205 = bool(true);
} else {
const bool l_267 = l_255 == l_252;
const bool l_268 = l_257 < l_253;
const bool l_269 = l_267 && l_268;
if (l_269) {
l_mut_205 = bool(true);
}
}
}
}
l_mut_198 = l_mut_205;
}
if (l_mut_198) {
shared_memory_5[l_249] = l_255;
const uint32 l_270 = l_249 + l_mut_11;
shared_memory_5[l_270] = l_252;
shared_memory_6[l_249] = l_257;
const uint32 l_271 = l_249 + l_mut_11;
shared_memory_6[l_271] = l_253;
}
__syncthreads();

l_mut_11 = l_mut_11 >> uint32(1);
}
l_mut_106 = l_mut_106 << uint32(1);
}
const bool l_272 = threadIdxGlobal == uint32(0);
if (l_272) {
uint32* l_273 = &shared_memory_7[uint32(0)];
uint32 _tmp_4 = atomicExch(l_273, l_2);
const uint32 l_274 = l_2 - uint32(1);
const float l_275 = shared_memory_5[l_274];
shared_memory_8[uint32(0)] = l_275;
const uint32 l_276 = l_2 - uint32(1);
const uint32 l_277 = shared_memory_6[l_276];
shared_memory_9[uint32(0)] = l_277;
}
__syncthreads();

}
}
l_mut_110 = l_mut_110 + uint32(256);
}
uint32* l_278 = &shared_memory_7[uint32(0)];
const uint32 l_279 = atomicAdd(l_278, uint32(0));
l_mut_183 = threadIdxGlobal;
while (true) {
const bool l_280 = l_mut_183 < uint32(512);
const bool l_281 = !l_280;
if (l_281) {
break;}
const bool l_282 = l_mut_183 >= l_279;
if (l_282) {
shared_memory_5[l_mut_183] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_183] = uint32(4294967295);
}
l_mut_183 = l_mut_183 + uint32(256);
}
__syncthreads();

l_mut_106 = uint32(2);
while (true) {
const bool l_283 = l_mut_106 <= uint32(512);
const bool l_284 = !l_283;
if (l_284) {
break;}
const uint32 l_285 = l_mut_106 >> uint32(1);
l_mut_11 = l_285;
while (true) {
const bool l_286 = l_mut_11 > uint32(0);
const bool l_287 = !l_286;
if (l_287) {
break;}
const uint32 l_288 = uint32(2) * threadIdxGlobal;
const uint32 l_289 = l_mut_11 - uint32(1);
const uint32 l_290 = threadIdxGlobal & l_289;
const uint32 l_291 = l_288 - l_290;
const uint32 l_292 = l_291 & l_mut_106;
const bool l_293 = l_292 != uint32(0);
const float l_294 = shared_memory_5[l_291];
const uint32 l_295 = shared_memory_6[l_291];
const uint32 l_296 = l_291 + l_mut_11;
const float l_297 = shared_memory_5[l_296];
const uint32 l_298 = l_291 + l_mut_11;
const uint32 l_299 = shared_memory_6[l_298];
if (l_293) {
l_mut_205 = bool(false);
const bool l_300 = l_295 == uint32(4294967295);
if (l_300) {
l_mut_205 = bool(false);
} else {
const bool l_301 = l_299 == uint32(4294967295);
if (l_301) {
l_mut_205 = bool(true);
} else {
const bool l_302 = l_294 > l_297;
if (l_302) {
l_mut_205 = bool(true);
} else {
const bool l_303 = l_294 == l_297;
const bool l_304 = l_295 < l_299;
const bool l_305 = l_303 && l_304;
if (l_305) {
l_mut_205 = bool(true);
}
}
}
}
l_mut_198 = l_mut_205;
} else {
l_mut_205 = bool(false);
const bool l_306 = l_299 == uint32(4294967295);
if (l_306) {
l_mut_205 = bool(false);
} else {
const bool l_307 = l_295 == uint32(4294967295);
if (l_307) {
l_mut_205 = bool(true);
} else {
const bool l_308 = l_297 > l_294;
if (l_308) {
l_mut_205 = bool(true);
} else {
const bool l_309 = l_297 == l_294;
const bool l_310 = l_299 < l_295;
const bool l_311 = l_309 && l_310;
if (l_311) {
l_mut_205 = bool(true);
}
}
}
}
l_mut_198 = l_mut_205;
}
if (l_mut_198) {
shared_memory_5[l_291] = l_297;
const uint32 l_312 = l_291 + l_mut_11;
shared_memory_5[l_312] = l_294;
shared_memory_6[l_291] = l_299;
const uint32 l_313 = l_291 + l_mut_11;
shared_memory_6[l_313] = l_295;
}
__syncthreads();

l_mut_11 = l_mut_11 >> uint32(1);
}
l_mut_106 = l_mut_106 << uint32(1);
}
const bool l_314 = threadIdxGlobal < l_2;
if (l_314) {
const uint32 l_315 = blockIdxGlobal * l_2;
const uint32 l_316 = l_315 + threadIdxGlobal;
const float l_317 = shared_memory_5[threadIdxGlobal];
buffer_1[l_316] = l_317;
const uint32 l_318 = blockIdxGlobal * l_2;
const uint32 l_319 = l_318 + threadIdxGlobal;
const uint32 l_320 = shared_memory_6[threadIdxGlobal];
buffer_2[l_319] = l_320;
}

}
