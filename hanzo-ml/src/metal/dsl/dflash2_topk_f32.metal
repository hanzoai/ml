#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void dflash2_topk_f_f32(
    const device float * buffer_0 [[buffer(0)]],
    device float * buffer_1 [[buffer(1)]],
    device uint * buffer_2 [[buffer(2)]],
    const device uint * buffer_3 [[buffer(3)]],
    constant info_st& info [[buffer(4)]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 thread_pos_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_pos_in_grid [[threadgroup_position_in_grid]]
) {
uint threadgroup_index_in_grid = (threadgroup_pos_in_grid.z * threadgroups_per_grid.y * threadgroups_per_grid.x) + (threadgroup_pos_in_grid.y * threadgroups_per_grid.x) + threadgroup_pos_in_grid.x;
threadgroup uchar dynamic_shared_mem[4112];
// Shared array size: 512, 2048 bytes
threadgroup float* shared_memory_5 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[0]);
// Shared array size: 512, 2048 bytes
threadgroup uint* shared_memory_6 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[2048]);
// Shared array size: 2, 8 bytes
threadgroup atomic_uint* shared_memory_7 = reinterpret_cast<threadgroup atomic_uint*>(&dynamic_shared_mem[4096]);
// Shared array size: 1, 4 bytes
threadgroup float* shared_memory_8 = reinterpret_cast<threadgroup float*>(&dynamic_shared_mem[4104]);
// Shared array size: 1, 4 bytes
threadgroup uint* shared_memory_9 = reinterpret_cast<threadgroup uint*>(&dynamic_shared_mem[4108]);
float l_mut_10;
uint l_mut_11;
uint l_mut_12;
bool l_mut_18;
uint l_mut_31;
bool l_mut_52;
uint l_mut_106;
uint l_mut_110;
uint l_mut_183;
bool l_mut_198;
bool l_mut_205;
const uint l_0 = buffer_3[uint(0)];
const uint l_1 = buffer_3[uint(1)];
const uint l_2 = buffer_3[uint(2)];
const bool l_3 = threadgroup_index_in_grid >= l_0;
if (l_3) {
return;}
const uint l_4 = threadgroup_index_in_grid * l_1;
l_mut_10 = float(-3.4028234663852886e38);
l_mut_11 = uint(4294967295);
l_mut_12 = thread_index_in_threadgroup;
while (true) {
const bool l_13 = l_mut_12 < l_1;
const bool l_14 = !l_13;
if (l_14) {
break;}
const uint l_15 = l_4 + l_mut_12;
const float l_16 = buffer_0[l_15];
const bool l_17 = l_16 == l_16;
l_mut_18 = bool(false);
const bool l_19 = l_mut_12 == uint(4294967295);
if (l_19) {
l_mut_18 = bool(false);
} else {
const bool l_20 = l_mut_11 == uint(4294967295);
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
l_mut_12 = l_mut_12 + uint(256);
}
shared_memory_5[thread_index_in_threadgroup] = l_mut_10;
shared_memory_6[thread_index_in_threadgroup] = l_mut_11;
const uint l_26 = thread_index_in_threadgroup + uint(256);
shared_memory_5[l_26] = float(-3.4028234663852886e38);
const uint l_27 = thread_index_in_threadgroup + uint(256);
shared_memory_6[l_27] = uint(4294967295);
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = uint(2);
while (true) {
const bool l_28 = l_mut_11 <= uint(512);
const bool l_29 = !l_28;
if (l_29) {
break;}
const uint l_30 = l_mut_11 >> uint(1);
l_mut_31 = l_30;
while (true) {
const bool l_32 = l_mut_31 > uint(0);
const bool l_33 = !l_32;
if (l_33) {
break;}
const uint l_34 = uint(2) * thread_index_in_threadgroup;
const uint l_35 = l_mut_31 - uint(1);
const uint l_36 = thread_index_in_threadgroup & l_35;
const uint l_37 = l_34 - l_36;
const uint l_38 = l_37 & l_mut_11;
const bool l_39 = l_38 != uint(0);
const float l_40 = shared_memory_5[l_37];
const uint l_41 = shared_memory_6[l_37];
const uint l_42 = l_37 + l_mut_31;
const float l_43 = shared_memory_5[l_42];
const uint l_44 = l_37 + l_mut_31;
const uint l_45 = shared_memory_6[l_44];
if (l_39) {
l_mut_18 = bool(false);
const bool l_46 = l_41 == uint(4294967295);
if (l_46) {
l_mut_18 = bool(false);
} else {
const bool l_47 = l_45 == uint(4294967295);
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
const bool l_53 = l_45 == uint(4294967295);
if (l_53) {
l_mut_18 = bool(false);
} else {
const bool l_54 = l_41 == uint(4294967295);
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
const uint l_59 = l_37 + l_mut_31;
shared_memory_5[l_59] = l_40;
shared_memory_6[l_37] = l_45;
const uint l_60 = l_37 + l_mut_31;
shared_memory_6[l_60] = l_41;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_31 = l_mut_31 >> uint(1);
}
l_mut_11 = l_mut_11 << uint(1);
}
const bool l_61 = l_1 <= uint(256);
const uint l_62 = l_2 - uint(1);
const uint l_63 = shared_memory_6[l_62];
const bool l_64 = l_63 == uint(4294967295);
const bool l_65 = l_61 || l_64;
if (l_65) {
const bool l_66 = thread_index_in_threadgroup < l_2;
if (l_66) {
const uint l_67 = threadgroup_index_in_grid * l_2;
const uint l_68 = l_67 + thread_index_in_threadgroup;
const float l_69 = shared_memory_5[thread_index_in_threadgroup];
buffer_1[l_68] = l_69;
const uint l_70 = threadgroup_index_in_grid * l_2;
const uint l_71 = l_70 + thread_index_in_threadgroup;
const uint l_72 = shared_memory_6[thread_index_in_threadgroup];
buffer_2[l_71] = l_72;
}
return;}
const bool l_73 = thread_index_in_threadgroup == uint(0);
if (l_73) {
const uint l_74 = l_2 - uint(1);
const float l_75 = shared_memory_5[l_74];
shared_memory_8[uint(0)] = l_75;
const uint l_76 = l_2 - uint(1);
const uint l_77 = shared_memory_6[l_76];
shared_memory_9[uint(0)] = l_77;
threadgroup atomic_uint* l_78 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_78, uint(0), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_79 = shared_memory_8[uint(0)];
const uint l_80 = shared_memory_9[uint(0)];
l_mut_31 = thread_index_in_threadgroup;
while (true) {
const bool l_81 = l_mut_31 < l_1;
const bool l_82 = !l_81;
if (l_82) {
break;}
const uint l_83 = l_4 + l_mut_31;
const float l_84 = buffer_0[l_83];
const bool l_85 = l_84 == l_84;
l_mut_52 = bool(false);
const bool l_86 = l_mut_31 == uint(4294967295);
if (l_86) {
l_mut_52 = bool(false);
} else {
const bool l_87 = l_80 == uint(4294967295);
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
threadgroup atomic_uint* l_97 = &shared_memory_7[uint(0)];
const uint l_98 = atomic_fetch_add_explicit(l_97, uint(1), memory_order_relaxed);
const bool l_99 = l_98 < uint(512);
if (l_99) {
shared_memory_5[l_98] = l_84;
shared_memory_6[l_98] = l_mut_31;
}
}
l_mut_31 = l_mut_31 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup atomic_uint* l_100 = &shared_memory_7[uint(0)];
const uint l_101 = atomic_load_explicit(l_100, memory_order_relaxed);
const bool l_102 = l_101 <= uint(512);
if (l_102) {
l_mut_11 = thread_index_in_threadgroup;
while (true) {
const bool l_103 = l_mut_11 < uint(512);
const bool l_104 = !l_103;
if (l_104) {
break;}
const bool l_105 = l_mut_11 >= l_101;
if (l_105) {
shared_memory_5[l_mut_11] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_11] = uint(4294967295);
}
l_mut_11 = l_mut_11 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_106 = uint(2);
while (true) {
const bool l_107 = l_mut_106 <= uint(512);
const bool l_108 = !l_107;
if (l_108) {
break;}
const uint l_109 = l_mut_106 >> uint(1);
l_mut_110 = l_109;
while (true) {
const bool l_111 = l_mut_110 > uint(0);
const bool l_112 = !l_111;
if (l_112) {
break;}
const uint l_113 = uint(2) * thread_index_in_threadgroup;
const uint l_114 = l_mut_110 - uint(1);
const uint l_115 = thread_index_in_threadgroup & l_114;
const uint l_116 = l_113 - l_115;
const uint l_117 = l_116 & l_mut_106;
const bool l_118 = l_117 != uint(0);
const float l_119 = shared_memory_5[l_116];
const uint l_120 = shared_memory_6[l_116];
const uint l_121 = l_116 + l_mut_110;
const float l_122 = shared_memory_5[l_121];
const uint l_123 = l_116 + l_mut_110;
const uint l_124 = shared_memory_6[l_123];
if (l_118) {
l_mut_52 = bool(false);
const bool l_125 = l_120 == uint(4294967295);
if (l_125) {
l_mut_52 = bool(false);
} else {
const bool l_126 = l_124 == uint(4294967295);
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
const bool l_131 = l_124 == uint(4294967295);
if (l_131) {
l_mut_52 = bool(false);
} else {
const bool l_132 = l_120 == uint(4294967295);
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
const uint l_137 = l_116 + l_mut_110;
shared_memory_5[l_137] = l_119;
shared_memory_6[l_116] = l_124;
const uint l_138 = l_116 + l_mut_110;
shared_memory_6[l_138] = l_120;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_110 = l_mut_110 >> uint(1);
}
l_mut_106 = l_mut_106 << uint(1);
}
const bool l_139 = thread_index_in_threadgroup < l_2;
if (l_139) {
const uint l_140 = threadgroup_index_in_grid * l_2;
const uint l_141 = l_140 + thread_index_in_threadgroup;
const float l_142 = shared_memory_5[thread_index_in_threadgroup];
buffer_1[l_141] = l_142;
const uint l_143 = threadgroup_index_in_grid * l_2;
const uint l_144 = l_143 + thread_index_in_threadgroup;
const uint l_145 = shared_memory_6[thread_index_in_threadgroup];
buffer_2[l_144] = l_145;
}
return;}
shared_memory_5[thread_index_in_threadgroup] = float(-3.4028234663852886e38);
shared_memory_6[thread_index_in_threadgroup] = uint(4294967295);
const uint l_146 = thread_index_in_threadgroup + uint(256);
shared_memory_5[l_146] = float(-3.4028234663852886e38);
const uint l_147 = thread_index_in_threadgroup + uint(256);
shared_memory_6[l_147] = uint(4294967295);
const bool l_148 = thread_index_in_threadgroup == uint(0);
if (l_148) {
threadgroup atomic_uint* l_149 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_149, uint(0), memory_order_relaxed);
shared_memory_8[uint(0)] = float(-3.4028234663852886e38);
shared_memory_9[uint(0)] = uint(4294967295);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_110 = uint(0);
while (true) {
const bool l_150 = l_mut_110 < l_1;
const bool l_151 = !l_150;
if (l_151) {
break;}
const uint l_152 = l_mut_110 + thread_index_in_threadgroup;
l_mut_10 = float(-3.4028234663852886e38);
l_mut_52 = bool(false);
const bool l_153 = l_152 < l_1;
if (l_153) {
const uint l_154 = l_4 + l_152;
const float l_155 = buffer_0[l_154];
l_mut_10 = l_155;
const bool l_156 = l_mut_10 == l_mut_10;
l_mut_52 = l_156;
}
const float l_157 = shared_memory_8[uint(0)];
const uint l_158 = shared_memory_9[uint(0)];
l_mut_18 = bool(false);
const bool l_159 = l_152 == uint(4294967295);
if (l_159) {
l_mut_18 = bool(false);
} else {
const bool l_160 = l_158 == uint(4294967295);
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
const bool l_166 = thread_index_in_threadgroup == uint(0);
if (l_166) {
threadgroup atomic_uint* l_167 = &shared_memory_7[uint(1)];
atomic_store_explicit(l_167, uint(0), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (l_mut_18) {
threadgroup atomic_uint* l_168 = &shared_memory_7[uint(1)];
const uint l_169 = atomic_fetch_add_explicit(l_168, uint(1), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup atomic_uint* l_170 = &shared_memory_7[uint(1)];
const uint l_171 = atomic_load_explicit(l_170, memory_order_relaxed);
const bool l_172 = l_171 > uint(0);
if (l_172) {
threadgroup atomic_uint* l_173 = &shared_memory_7[uint(0)];
const uint l_174 = atomic_load_explicit(l_173, memory_order_relaxed);
const uint l_175 = l_174 + l_171;
const bool l_176 = l_175 > uint(512);
if (l_176) {
l_mut_106 = thread_index_in_threadgroup;
while (true) {
const bool l_177 = l_mut_106 < uint(512);
const bool l_178 = !l_177;
if (l_178) {
break;}
const bool l_179 = l_mut_106 >= l_174;
if (l_179) {
shared_memory_5[l_mut_106] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_106] = uint(4294967295);
}
l_mut_106 = l_mut_106 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = uint(2);
while (true) {
const bool l_180 = l_mut_11 <= uint(512);
const bool l_181 = !l_180;
if (l_181) {
break;}
const uint l_182 = l_mut_11 >> uint(1);
l_mut_183 = l_182;
while (true) {
const bool l_184 = l_mut_183 > uint(0);
const bool l_185 = !l_184;
if (l_185) {
break;}
const uint l_186 = uint(2) * thread_index_in_threadgroup;
const uint l_187 = l_mut_183 - uint(1);
const uint l_188 = thread_index_in_threadgroup & l_187;
const uint l_189 = l_186 - l_188;
const uint l_190 = l_189 & l_mut_11;
const bool l_191 = l_190 != uint(0);
const float l_192 = shared_memory_5[l_189];
const uint l_193 = shared_memory_6[l_189];
const uint l_194 = l_189 + l_mut_183;
const float l_195 = shared_memory_5[l_194];
const uint l_196 = l_189 + l_mut_183;
const uint l_197 = shared_memory_6[l_196];
if (l_191) {
l_mut_198 = bool(false);
const bool l_199 = l_193 == uint(4294967295);
if (l_199) {
l_mut_198 = bool(false);
} else {
const bool l_200 = l_197 == uint(4294967295);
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
const bool l_206 = l_197 == uint(4294967295);
if (l_206) {
l_mut_198 = bool(false);
} else {
const bool l_207 = l_193 == uint(4294967295);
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
const uint l_212 = l_189 + l_mut_183;
shared_memory_5[l_212] = l_192;
shared_memory_6[l_189] = l_197;
const uint l_213 = l_189 + l_mut_183;
shared_memory_6[l_213] = l_193;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_183 = l_mut_183 >> uint(1);
}
l_mut_11 = l_mut_11 << uint(1);
}
const bool l_214 = thread_index_in_threadgroup == uint(0);
if (l_214) {
threadgroup atomic_uint* l_215 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_215, l_2, memory_order_relaxed);
const uint l_216 = l_2 - uint(1);
const float l_217 = shared_memory_5[l_216];
shared_memory_8[uint(0)] = l_217;
const uint l_218 = l_2 - uint(1);
const uint l_219 = shared_memory_6[l_218];
shared_memory_9[uint(0)] = l_219;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_220 = shared_memory_8[uint(0)];
const uint l_221 = shared_memory_9[uint(0)];
l_mut_205 = bool(false);
const bool l_222 = l_152 == uint(4294967295);
if (l_222) {
l_mut_205 = bool(false);
} else {
const bool l_223 = l_221 == uint(4294967295);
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
threadgroup atomic_uint* l_229 = &shared_memory_7[uint(0)];
const uint l_230 = atomic_fetch_add_explicit(l_229, uint(1), memory_order_relaxed);
const bool l_231 = l_230 < uint(512);
if (l_231) {
shared_memory_5[l_230] = l_mut_10;
shared_memory_6[l_230] = l_152;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup atomic_uint* l_232 = &shared_memory_7[uint(0)];
const uint l_233 = atomic_load_explicit(l_232, memory_order_relaxed);
const uint l_234 = shared_memory_9[uint(0)];
const bool l_235 = l_234 == uint(4294967295);
const bool l_236 = l_233 >= l_2;
const bool l_237 = l_235 && l_236;
if (l_237) {
l_mut_183 = thread_index_in_threadgroup;
while (true) {
const bool l_238 = l_mut_183 < uint(512);
const bool l_239 = !l_238;
if (l_239) {
break;}
const bool l_240 = l_mut_183 >= l_233;
if (l_240) {
shared_memory_5[l_mut_183] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_183] = uint(4294967295);
}
l_mut_183 = l_mut_183 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_106 = uint(2);
while (true) {
const bool l_241 = l_mut_106 <= uint(512);
const bool l_242 = !l_241;
if (l_242) {
break;}
const uint l_243 = l_mut_106 >> uint(1);
l_mut_11 = l_243;
while (true) {
const bool l_244 = l_mut_11 > uint(0);
const bool l_245 = !l_244;
if (l_245) {
break;}
const uint l_246 = uint(2) * thread_index_in_threadgroup;
const uint l_247 = l_mut_11 - uint(1);
const uint l_248 = thread_index_in_threadgroup & l_247;
const uint l_249 = l_246 - l_248;
const uint l_250 = l_249 & l_mut_106;
const bool l_251 = l_250 != uint(0);
const float l_252 = shared_memory_5[l_249];
const uint l_253 = shared_memory_6[l_249];
const uint l_254 = l_249 + l_mut_11;
const float l_255 = shared_memory_5[l_254];
const uint l_256 = l_249 + l_mut_11;
const uint l_257 = shared_memory_6[l_256];
if (l_251) {
l_mut_205 = bool(false);
const bool l_258 = l_253 == uint(4294967295);
if (l_258) {
l_mut_205 = bool(false);
} else {
const bool l_259 = l_257 == uint(4294967295);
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
const bool l_264 = l_257 == uint(4294967295);
if (l_264) {
l_mut_205 = bool(false);
} else {
const bool l_265 = l_253 == uint(4294967295);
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
const uint l_270 = l_249 + l_mut_11;
shared_memory_5[l_270] = l_252;
shared_memory_6[l_249] = l_257;
const uint l_271 = l_249 + l_mut_11;
shared_memory_6[l_271] = l_253;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = l_mut_11 >> uint(1);
}
l_mut_106 = l_mut_106 << uint(1);
}
const bool l_272 = thread_index_in_threadgroup == uint(0);
if (l_272) {
threadgroup atomic_uint* l_273 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_273, l_2, memory_order_relaxed);
const uint l_274 = l_2 - uint(1);
const float l_275 = shared_memory_5[l_274];
shared_memory_8[uint(0)] = l_275;
const uint l_276 = l_2 - uint(1);
const uint l_277 = shared_memory_6[l_276];
shared_memory_9[uint(0)] = l_277;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
}
l_mut_110 = l_mut_110 + uint(256);
}
threadgroup atomic_uint* l_278 = &shared_memory_7[uint(0)];
const uint l_279 = atomic_load_explicit(l_278, memory_order_relaxed);
l_mut_183 = thread_index_in_threadgroup;
while (true) {
const bool l_280 = l_mut_183 < uint(512);
const bool l_281 = !l_280;
if (l_281) {
break;}
const bool l_282 = l_mut_183 >= l_279;
if (l_282) {
shared_memory_5[l_mut_183] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_183] = uint(4294967295);
}
l_mut_183 = l_mut_183 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_106 = uint(2);
while (true) {
const bool l_283 = l_mut_106 <= uint(512);
const bool l_284 = !l_283;
if (l_284) {
break;}
const uint l_285 = l_mut_106 >> uint(1);
l_mut_11 = l_285;
while (true) {
const bool l_286 = l_mut_11 > uint(0);
const bool l_287 = !l_286;
if (l_287) {
break;}
const uint l_288 = uint(2) * thread_index_in_threadgroup;
const uint l_289 = l_mut_11 - uint(1);
const uint l_290 = thread_index_in_threadgroup & l_289;
const uint l_291 = l_288 - l_290;
const uint l_292 = l_291 & l_mut_106;
const bool l_293 = l_292 != uint(0);
const float l_294 = shared_memory_5[l_291];
const uint l_295 = shared_memory_6[l_291];
const uint l_296 = l_291 + l_mut_11;
const float l_297 = shared_memory_5[l_296];
const uint l_298 = l_291 + l_mut_11;
const uint l_299 = shared_memory_6[l_298];
if (l_293) {
l_mut_205 = bool(false);
const bool l_300 = l_295 == uint(4294967295);
if (l_300) {
l_mut_205 = bool(false);
} else {
const bool l_301 = l_299 == uint(4294967295);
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
const bool l_306 = l_299 == uint(4294967295);
if (l_306) {
l_mut_205 = bool(false);
} else {
const bool l_307 = l_295 == uint(4294967295);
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
const uint l_312 = l_291 + l_mut_11;
shared_memory_5[l_312] = l_294;
shared_memory_6[l_291] = l_299;
const uint l_313 = l_291 + l_mut_11;
shared_memory_6[l_313] = l_295;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = l_mut_11 >> uint(1);
}
l_mut_106 = l_mut_106 << uint(1);
}
const bool l_314 = thread_index_in_threadgroup < l_2;
if (l_314) {
const uint l_315 = threadgroup_index_in_grid * l_2;
const uint l_316 = l_315 + thread_index_in_threadgroup;
const float l_317 = shared_memory_5[thread_index_in_threadgroup];
buffer_1[l_316] = l_317;
const uint l_318 = threadgroup_index_in_grid * l_2;
const uint l_319 = l_318 + thread_index_in_threadgroup;
const uint l_320 = shared_memory_6[thread_index_in_threadgroup];
buffer_2[l_319] = l_320;
}

}
