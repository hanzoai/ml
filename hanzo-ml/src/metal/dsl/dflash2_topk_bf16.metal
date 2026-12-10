#include <metal_stdlib>
using namespace metal;

struct info_st {
    uint static_meta[8];
};

[[kernel]]
void dflash2_topk_f_(
    const device bfloat * buffer_0 [[buffer(0)]],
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
bool l_mut_19;
uint l_mut_32;
bool l_mut_53;
uint l_mut_108;
uint l_mut_112;
uint l_mut_186;
bool l_mut_201;
bool l_mut_208;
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
const bfloat l_16 = buffer_0[l_15];
const float l_17 = float(l_16);
const bool l_18 = l_17 == l_17;
l_mut_19 = bool(false);
const bool l_20 = l_mut_12 == uint(4294967295);
if (l_20) {
l_mut_19 = bool(false);
} else {
const bool l_21 = l_mut_11 == uint(4294967295);
if (l_21) {
l_mut_19 = bool(true);
} else {
const bool l_22 = l_17 > l_mut_10;
if (l_22) {
l_mut_19 = bool(true);
} else {
const bool l_23 = l_17 == l_mut_10;
const bool l_24 = l_mut_12 < l_mut_11;
const bool l_25 = l_23 && l_24;
if (l_25) {
l_mut_19 = bool(true);
}
}
}
}
const bool l_26 = l_18 && l_mut_19;
if (l_26) {
l_mut_10 = l_17;
l_mut_11 = l_mut_12;
}
l_mut_12 = l_mut_12 + uint(256);
}
shared_memory_5[thread_index_in_threadgroup] = l_mut_10;
shared_memory_6[thread_index_in_threadgroup] = l_mut_11;
const uint l_27 = thread_index_in_threadgroup + uint(256);
shared_memory_5[l_27] = float(-3.4028234663852886e38);
const uint l_28 = thread_index_in_threadgroup + uint(256);
shared_memory_6[l_28] = uint(4294967295);
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = uint(2);
while (true) {
const bool l_29 = l_mut_11 <= uint(512);
const bool l_30 = !l_29;
if (l_30) {
break;}
const uint l_31 = l_mut_11 >> uint(1);
l_mut_32 = l_31;
while (true) {
const bool l_33 = l_mut_32 > uint(0);
const bool l_34 = !l_33;
if (l_34) {
break;}
const uint l_35 = uint(2) * thread_index_in_threadgroup;
const uint l_36 = l_mut_32 - uint(1);
const uint l_37 = thread_index_in_threadgroup & l_36;
const uint l_38 = l_35 - l_37;
const uint l_39 = l_38 & l_mut_11;
const bool l_40 = l_39 != uint(0);
const float l_41 = shared_memory_5[l_38];
const uint l_42 = shared_memory_6[l_38];
const uint l_43 = l_38 + l_mut_32;
const float l_44 = shared_memory_5[l_43];
const uint l_45 = l_38 + l_mut_32;
const uint l_46 = shared_memory_6[l_45];
if (l_40) {
l_mut_19 = bool(false);
const bool l_47 = l_42 == uint(4294967295);
if (l_47) {
l_mut_19 = bool(false);
} else {
const bool l_48 = l_46 == uint(4294967295);
if (l_48) {
l_mut_19 = bool(true);
} else {
const bool l_49 = l_41 > l_44;
if (l_49) {
l_mut_19 = bool(true);
} else {
const bool l_50 = l_41 == l_44;
const bool l_51 = l_42 < l_46;
const bool l_52 = l_50 && l_51;
if (l_52) {
l_mut_19 = bool(true);
}
}
}
}
l_mut_53 = l_mut_19;
} else {
l_mut_19 = bool(false);
const bool l_54 = l_46 == uint(4294967295);
if (l_54) {
l_mut_19 = bool(false);
} else {
const bool l_55 = l_42 == uint(4294967295);
if (l_55) {
l_mut_19 = bool(true);
} else {
const bool l_56 = l_44 > l_41;
if (l_56) {
l_mut_19 = bool(true);
} else {
const bool l_57 = l_44 == l_41;
const bool l_58 = l_46 < l_42;
const bool l_59 = l_57 && l_58;
if (l_59) {
l_mut_19 = bool(true);
}
}
}
}
l_mut_53 = l_mut_19;
}
if (l_mut_53) {
shared_memory_5[l_38] = l_44;
const uint l_60 = l_38 + l_mut_32;
shared_memory_5[l_60] = l_41;
shared_memory_6[l_38] = l_46;
const uint l_61 = l_38 + l_mut_32;
shared_memory_6[l_61] = l_42;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_32 = l_mut_32 >> uint(1);
}
l_mut_11 = l_mut_11 << uint(1);
}
const bool l_62 = l_1 <= uint(256);
const uint l_63 = l_2 - uint(1);
const uint l_64 = shared_memory_6[l_63];
const bool l_65 = l_64 == uint(4294967295);
const bool l_66 = l_62 || l_65;
if (l_66) {
const bool l_67 = thread_index_in_threadgroup < l_2;
if (l_67) {
const uint l_68 = threadgroup_index_in_grid * l_2;
const uint l_69 = l_68 + thread_index_in_threadgroup;
const float l_70 = shared_memory_5[thread_index_in_threadgroup];
buffer_1[l_69] = l_70;
const uint l_71 = threadgroup_index_in_grid * l_2;
const uint l_72 = l_71 + thread_index_in_threadgroup;
const uint l_73 = shared_memory_6[thread_index_in_threadgroup];
buffer_2[l_72] = l_73;
}
return;}
const bool l_74 = thread_index_in_threadgroup == uint(0);
if (l_74) {
const uint l_75 = l_2 - uint(1);
const float l_76 = shared_memory_5[l_75];
shared_memory_8[uint(0)] = l_76;
const uint l_77 = l_2 - uint(1);
const uint l_78 = shared_memory_6[l_77];
shared_memory_9[uint(0)] = l_78;
threadgroup atomic_uint* l_79 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_79, uint(0), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_80 = shared_memory_8[uint(0)];
const uint l_81 = shared_memory_9[uint(0)];
l_mut_32 = thread_index_in_threadgroup;
while (true) {
const bool l_82 = l_mut_32 < l_1;
const bool l_83 = !l_82;
if (l_83) {
break;}
const uint l_84 = l_4 + l_mut_32;
const bfloat l_85 = buffer_0[l_84];
const float l_86 = float(l_85);
const bool l_87 = l_86 == l_86;
l_mut_53 = bool(false);
const bool l_88 = l_mut_32 == uint(4294967295);
if (l_88) {
l_mut_53 = bool(false);
} else {
const bool l_89 = l_81 == uint(4294967295);
if (l_89) {
l_mut_53 = bool(true);
} else {
const bool l_90 = l_86 > l_80;
if (l_90) {
l_mut_53 = bool(true);
} else {
const bool l_91 = l_86 == l_80;
const bool l_92 = l_mut_32 < l_81;
const bool l_93 = l_91 && l_92;
if (l_93) {
l_mut_53 = bool(true);
}
}
}
}
const bool l_94 = l_86 == l_80;
const bool l_95 = l_mut_32 == l_81;
const bool l_96 = l_94 && l_95;
const bool l_97 = l_mut_53 || l_96;
const bool l_98 = l_87 && l_97;
if (l_98) {
threadgroup atomic_uint* l_99 = &shared_memory_7[uint(0)];
const uint l_100 = atomic_fetch_add_explicit(l_99, uint(1), memory_order_relaxed);
const bool l_101 = l_100 < uint(512);
if (l_101) {
shared_memory_5[l_100] = l_86;
shared_memory_6[l_100] = l_mut_32;
}
}
l_mut_32 = l_mut_32 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup atomic_uint* l_102 = &shared_memory_7[uint(0)];
const uint l_103 = atomic_load_explicit(l_102, memory_order_relaxed);
const bool l_104 = l_103 <= uint(512);
if (l_104) {
l_mut_11 = thread_index_in_threadgroup;
while (true) {
const bool l_105 = l_mut_11 < uint(512);
const bool l_106 = !l_105;
if (l_106) {
break;}
const bool l_107 = l_mut_11 >= l_103;
if (l_107) {
shared_memory_5[l_mut_11] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_11] = uint(4294967295);
}
l_mut_11 = l_mut_11 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_108 = uint(2);
while (true) {
const bool l_109 = l_mut_108 <= uint(512);
const bool l_110 = !l_109;
if (l_110) {
break;}
const uint l_111 = l_mut_108 >> uint(1);
l_mut_112 = l_111;
while (true) {
const bool l_113 = l_mut_112 > uint(0);
const bool l_114 = !l_113;
if (l_114) {
break;}
const uint l_115 = uint(2) * thread_index_in_threadgroup;
const uint l_116 = l_mut_112 - uint(1);
const uint l_117 = thread_index_in_threadgroup & l_116;
const uint l_118 = l_115 - l_117;
const uint l_119 = l_118 & l_mut_108;
const bool l_120 = l_119 != uint(0);
const float l_121 = shared_memory_5[l_118];
const uint l_122 = shared_memory_6[l_118];
const uint l_123 = l_118 + l_mut_112;
const float l_124 = shared_memory_5[l_123];
const uint l_125 = l_118 + l_mut_112;
const uint l_126 = shared_memory_6[l_125];
if (l_120) {
l_mut_53 = bool(false);
const bool l_127 = l_122 == uint(4294967295);
if (l_127) {
l_mut_53 = bool(false);
} else {
const bool l_128 = l_126 == uint(4294967295);
if (l_128) {
l_mut_53 = bool(true);
} else {
const bool l_129 = l_121 > l_124;
if (l_129) {
l_mut_53 = bool(true);
} else {
const bool l_130 = l_121 == l_124;
const bool l_131 = l_122 < l_126;
const bool l_132 = l_130 && l_131;
if (l_132) {
l_mut_53 = bool(true);
}
}
}
}
l_mut_19 = l_mut_53;
} else {
l_mut_53 = bool(false);
const bool l_133 = l_126 == uint(4294967295);
if (l_133) {
l_mut_53 = bool(false);
} else {
const bool l_134 = l_122 == uint(4294967295);
if (l_134) {
l_mut_53 = bool(true);
} else {
const bool l_135 = l_124 > l_121;
if (l_135) {
l_mut_53 = bool(true);
} else {
const bool l_136 = l_124 == l_121;
const bool l_137 = l_126 < l_122;
const bool l_138 = l_136 && l_137;
if (l_138) {
l_mut_53 = bool(true);
}
}
}
}
l_mut_19 = l_mut_53;
}
if (l_mut_19) {
shared_memory_5[l_118] = l_124;
const uint l_139 = l_118 + l_mut_112;
shared_memory_5[l_139] = l_121;
shared_memory_6[l_118] = l_126;
const uint l_140 = l_118 + l_mut_112;
shared_memory_6[l_140] = l_122;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_112 = l_mut_112 >> uint(1);
}
l_mut_108 = l_mut_108 << uint(1);
}
const bool l_141 = thread_index_in_threadgroup < l_2;
if (l_141) {
const uint l_142 = threadgroup_index_in_grid * l_2;
const uint l_143 = l_142 + thread_index_in_threadgroup;
const float l_144 = shared_memory_5[thread_index_in_threadgroup];
buffer_1[l_143] = l_144;
const uint l_145 = threadgroup_index_in_grid * l_2;
const uint l_146 = l_145 + thread_index_in_threadgroup;
const uint l_147 = shared_memory_6[thread_index_in_threadgroup];
buffer_2[l_146] = l_147;
}
return;}
shared_memory_5[thread_index_in_threadgroup] = float(-3.4028234663852886e38);
shared_memory_6[thread_index_in_threadgroup] = uint(4294967295);
const uint l_148 = thread_index_in_threadgroup + uint(256);
shared_memory_5[l_148] = float(-3.4028234663852886e38);
const uint l_149 = thread_index_in_threadgroup + uint(256);
shared_memory_6[l_149] = uint(4294967295);
const bool l_150 = thread_index_in_threadgroup == uint(0);
if (l_150) {
threadgroup atomic_uint* l_151 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_151, uint(0), memory_order_relaxed);
shared_memory_8[uint(0)] = float(-3.4028234663852886e38);
shared_memory_9[uint(0)] = uint(4294967295);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_112 = uint(0);
while (true) {
const bool l_152 = l_mut_112 < l_1;
const bool l_153 = !l_152;
if (l_153) {
break;}
const uint l_154 = l_mut_112 + thread_index_in_threadgroup;
l_mut_10 = float(-3.4028234663852886e38);
l_mut_53 = bool(false);
const bool l_155 = l_154 < l_1;
if (l_155) {
const uint l_156 = l_4 + l_154;
const bfloat l_157 = buffer_0[l_156];
const float l_158 = float(l_157);
l_mut_10 = l_158;
const bool l_159 = l_mut_10 == l_mut_10;
l_mut_53 = l_159;
}
const float l_160 = shared_memory_8[uint(0)];
const uint l_161 = shared_memory_9[uint(0)];
l_mut_19 = bool(false);
const bool l_162 = l_154 == uint(4294967295);
if (l_162) {
l_mut_19 = bool(false);
} else {
const bool l_163 = l_161 == uint(4294967295);
if (l_163) {
l_mut_19 = bool(true);
} else {
const bool l_164 = l_mut_10 > l_160;
if (l_164) {
l_mut_19 = bool(true);
} else {
const bool l_165 = l_mut_10 == l_160;
const bool l_166 = l_154 < l_161;
const bool l_167 = l_165 && l_166;
if (l_167) {
l_mut_19 = bool(true);
}
}
}
}
const bool l_168 = l_mut_53 && l_mut_19;
l_mut_19 = l_168;
const bool l_169 = thread_index_in_threadgroup == uint(0);
if (l_169) {
threadgroup atomic_uint* l_170 = &shared_memory_7[uint(1)];
atomic_store_explicit(l_170, uint(0), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (l_mut_19) {
threadgroup atomic_uint* l_171 = &shared_memory_7[uint(1)];
const uint l_172 = atomic_fetch_add_explicit(l_171, uint(1), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup atomic_uint* l_173 = &shared_memory_7[uint(1)];
const uint l_174 = atomic_load_explicit(l_173, memory_order_relaxed);
const bool l_175 = l_174 > uint(0);
if (l_175) {
threadgroup atomic_uint* l_176 = &shared_memory_7[uint(0)];
const uint l_177 = atomic_load_explicit(l_176, memory_order_relaxed);
const uint l_178 = l_177 + l_174;
const bool l_179 = l_178 > uint(512);
if (l_179) {
l_mut_108 = thread_index_in_threadgroup;
while (true) {
const bool l_180 = l_mut_108 < uint(512);
const bool l_181 = !l_180;
if (l_181) {
break;}
const bool l_182 = l_mut_108 >= l_177;
if (l_182) {
shared_memory_5[l_mut_108] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_108] = uint(4294967295);
}
l_mut_108 = l_mut_108 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = uint(2);
while (true) {
const bool l_183 = l_mut_11 <= uint(512);
const bool l_184 = !l_183;
if (l_184) {
break;}
const uint l_185 = l_mut_11 >> uint(1);
l_mut_186 = l_185;
while (true) {
const bool l_187 = l_mut_186 > uint(0);
const bool l_188 = !l_187;
if (l_188) {
break;}
const uint l_189 = uint(2) * thread_index_in_threadgroup;
const uint l_190 = l_mut_186 - uint(1);
const uint l_191 = thread_index_in_threadgroup & l_190;
const uint l_192 = l_189 - l_191;
const uint l_193 = l_192 & l_mut_11;
const bool l_194 = l_193 != uint(0);
const float l_195 = shared_memory_5[l_192];
const uint l_196 = shared_memory_6[l_192];
const uint l_197 = l_192 + l_mut_186;
const float l_198 = shared_memory_5[l_197];
const uint l_199 = l_192 + l_mut_186;
const uint l_200 = shared_memory_6[l_199];
if (l_194) {
l_mut_201 = bool(false);
const bool l_202 = l_196 == uint(4294967295);
if (l_202) {
l_mut_201 = bool(false);
} else {
const bool l_203 = l_200 == uint(4294967295);
if (l_203) {
l_mut_201 = bool(true);
} else {
const bool l_204 = l_195 > l_198;
if (l_204) {
l_mut_201 = bool(true);
} else {
const bool l_205 = l_195 == l_198;
const bool l_206 = l_196 < l_200;
const bool l_207 = l_205 && l_206;
if (l_207) {
l_mut_201 = bool(true);
}
}
}
}
l_mut_208 = l_mut_201;
} else {
l_mut_201 = bool(false);
const bool l_209 = l_200 == uint(4294967295);
if (l_209) {
l_mut_201 = bool(false);
} else {
const bool l_210 = l_196 == uint(4294967295);
if (l_210) {
l_mut_201 = bool(true);
} else {
const bool l_211 = l_198 > l_195;
if (l_211) {
l_mut_201 = bool(true);
} else {
const bool l_212 = l_198 == l_195;
const bool l_213 = l_200 < l_196;
const bool l_214 = l_212 && l_213;
if (l_214) {
l_mut_201 = bool(true);
}
}
}
}
l_mut_208 = l_mut_201;
}
if (l_mut_208) {
shared_memory_5[l_192] = l_198;
const uint l_215 = l_192 + l_mut_186;
shared_memory_5[l_215] = l_195;
shared_memory_6[l_192] = l_200;
const uint l_216 = l_192 + l_mut_186;
shared_memory_6[l_216] = l_196;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_186 = l_mut_186 >> uint(1);
}
l_mut_11 = l_mut_11 << uint(1);
}
const bool l_217 = thread_index_in_threadgroup == uint(0);
if (l_217) {
threadgroup atomic_uint* l_218 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_218, l_2, memory_order_relaxed);
const uint l_219 = l_2 - uint(1);
const float l_220 = shared_memory_5[l_219];
shared_memory_8[uint(0)] = l_220;
const uint l_221 = l_2 - uint(1);
const uint l_222 = shared_memory_6[l_221];
shared_memory_9[uint(0)] = l_222;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float l_223 = shared_memory_8[uint(0)];
const uint l_224 = shared_memory_9[uint(0)];
l_mut_208 = bool(false);
const bool l_225 = l_154 == uint(4294967295);
if (l_225) {
l_mut_208 = bool(false);
} else {
const bool l_226 = l_224 == uint(4294967295);
if (l_226) {
l_mut_208 = bool(true);
} else {
const bool l_227 = l_mut_10 > l_223;
if (l_227) {
l_mut_208 = bool(true);
} else {
const bool l_228 = l_mut_10 == l_223;
const bool l_229 = l_154 < l_224;
const bool l_230 = l_228 && l_229;
if (l_230) {
l_mut_208 = bool(true);
}
}
}
}
const bool l_231 = l_mut_53 && l_mut_208;
l_mut_19 = l_231;
}
if (l_mut_19) {
threadgroup atomic_uint* l_232 = &shared_memory_7[uint(0)];
const uint l_233 = atomic_fetch_add_explicit(l_232, uint(1), memory_order_relaxed);
const bool l_234 = l_233 < uint(512);
if (l_234) {
shared_memory_5[l_233] = l_mut_10;
shared_memory_6[l_233] = l_154;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup atomic_uint* l_235 = &shared_memory_7[uint(0)];
const uint l_236 = atomic_load_explicit(l_235, memory_order_relaxed);
const uint l_237 = shared_memory_9[uint(0)];
const bool l_238 = l_237 == uint(4294967295);
const bool l_239 = l_236 >= l_2;
const bool l_240 = l_238 && l_239;
if (l_240) {
l_mut_186 = thread_index_in_threadgroup;
while (true) {
const bool l_241 = l_mut_186 < uint(512);
const bool l_242 = !l_241;
if (l_242) {
break;}
const bool l_243 = l_mut_186 >= l_236;
if (l_243) {
shared_memory_5[l_mut_186] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_186] = uint(4294967295);
}
l_mut_186 = l_mut_186 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_108 = uint(2);
while (true) {
const bool l_244 = l_mut_108 <= uint(512);
const bool l_245 = !l_244;
if (l_245) {
break;}
const uint l_246 = l_mut_108 >> uint(1);
l_mut_11 = l_246;
while (true) {
const bool l_247 = l_mut_11 > uint(0);
const bool l_248 = !l_247;
if (l_248) {
break;}
const uint l_249 = uint(2) * thread_index_in_threadgroup;
const uint l_250 = l_mut_11 - uint(1);
const uint l_251 = thread_index_in_threadgroup & l_250;
const uint l_252 = l_249 - l_251;
const uint l_253 = l_252 & l_mut_108;
const bool l_254 = l_253 != uint(0);
const float l_255 = shared_memory_5[l_252];
const uint l_256 = shared_memory_6[l_252];
const uint l_257 = l_252 + l_mut_11;
const float l_258 = shared_memory_5[l_257];
const uint l_259 = l_252 + l_mut_11;
const uint l_260 = shared_memory_6[l_259];
if (l_254) {
l_mut_208 = bool(false);
const bool l_261 = l_256 == uint(4294967295);
if (l_261) {
l_mut_208 = bool(false);
} else {
const bool l_262 = l_260 == uint(4294967295);
if (l_262) {
l_mut_208 = bool(true);
} else {
const bool l_263 = l_255 > l_258;
if (l_263) {
l_mut_208 = bool(true);
} else {
const bool l_264 = l_255 == l_258;
const bool l_265 = l_256 < l_260;
const bool l_266 = l_264 && l_265;
if (l_266) {
l_mut_208 = bool(true);
}
}
}
}
l_mut_201 = l_mut_208;
} else {
l_mut_208 = bool(false);
const bool l_267 = l_260 == uint(4294967295);
if (l_267) {
l_mut_208 = bool(false);
} else {
const bool l_268 = l_256 == uint(4294967295);
if (l_268) {
l_mut_208 = bool(true);
} else {
const bool l_269 = l_258 > l_255;
if (l_269) {
l_mut_208 = bool(true);
} else {
const bool l_270 = l_258 == l_255;
const bool l_271 = l_260 < l_256;
const bool l_272 = l_270 && l_271;
if (l_272) {
l_mut_208 = bool(true);
}
}
}
}
l_mut_201 = l_mut_208;
}
if (l_mut_201) {
shared_memory_5[l_252] = l_258;
const uint l_273 = l_252 + l_mut_11;
shared_memory_5[l_273] = l_255;
shared_memory_6[l_252] = l_260;
const uint l_274 = l_252 + l_mut_11;
shared_memory_6[l_274] = l_256;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = l_mut_11 >> uint(1);
}
l_mut_108 = l_mut_108 << uint(1);
}
const bool l_275 = thread_index_in_threadgroup == uint(0);
if (l_275) {
threadgroup atomic_uint* l_276 = &shared_memory_7[uint(0)];
atomic_store_explicit(l_276, l_2, memory_order_relaxed);
const uint l_277 = l_2 - uint(1);
const float l_278 = shared_memory_5[l_277];
shared_memory_8[uint(0)] = l_278;
const uint l_279 = l_2 - uint(1);
const uint l_280 = shared_memory_6[l_279];
shared_memory_9[uint(0)] = l_280;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
}
l_mut_112 = l_mut_112 + uint(256);
}
threadgroup atomic_uint* l_281 = &shared_memory_7[uint(0)];
const uint l_282 = atomic_load_explicit(l_281, memory_order_relaxed);
l_mut_186 = thread_index_in_threadgroup;
while (true) {
const bool l_283 = l_mut_186 < uint(512);
const bool l_284 = !l_283;
if (l_284) {
break;}
const bool l_285 = l_mut_186 >= l_282;
if (l_285) {
shared_memory_5[l_mut_186] = float(-3.4028234663852886e38);
shared_memory_6[l_mut_186] = uint(4294967295);
}
l_mut_186 = l_mut_186 + uint(256);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_108 = uint(2);
while (true) {
const bool l_286 = l_mut_108 <= uint(512);
const bool l_287 = !l_286;
if (l_287) {
break;}
const uint l_288 = l_mut_108 >> uint(1);
l_mut_11 = l_288;
while (true) {
const bool l_289 = l_mut_11 > uint(0);
const bool l_290 = !l_289;
if (l_290) {
break;}
const uint l_291 = uint(2) * thread_index_in_threadgroup;
const uint l_292 = l_mut_11 - uint(1);
const uint l_293 = thread_index_in_threadgroup & l_292;
const uint l_294 = l_291 - l_293;
const uint l_295 = l_294 & l_mut_108;
const bool l_296 = l_295 != uint(0);
const float l_297 = shared_memory_5[l_294];
const uint l_298 = shared_memory_6[l_294];
const uint l_299 = l_294 + l_mut_11;
const float l_300 = shared_memory_5[l_299];
const uint l_301 = l_294 + l_mut_11;
const uint l_302 = shared_memory_6[l_301];
if (l_296) {
l_mut_208 = bool(false);
const bool l_303 = l_298 == uint(4294967295);
if (l_303) {
l_mut_208 = bool(false);
} else {
const bool l_304 = l_302 == uint(4294967295);
if (l_304) {
l_mut_208 = bool(true);
} else {
const bool l_305 = l_297 > l_300;
if (l_305) {
l_mut_208 = bool(true);
} else {
const bool l_306 = l_297 == l_300;
const bool l_307 = l_298 < l_302;
const bool l_308 = l_306 && l_307;
if (l_308) {
l_mut_208 = bool(true);
}
}
}
}
l_mut_201 = l_mut_208;
} else {
l_mut_208 = bool(false);
const bool l_309 = l_302 == uint(4294967295);
if (l_309) {
l_mut_208 = bool(false);
} else {
const bool l_310 = l_298 == uint(4294967295);
if (l_310) {
l_mut_208 = bool(true);
} else {
const bool l_311 = l_300 > l_297;
if (l_311) {
l_mut_208 = bool(true);
} else {
const bool l_312 = l_300 == l_297;
const bool l_313 = l_302 < l_298;
const bool l_314 = l_312 && l_313;
if (l_314) {
l_mut_208 = bool(true);
}
}
}
}
l_mut_201 = l_mut_208;
}
if (l_mut_201) {
shared_memory_5[l_294] = l_300;
const uint l_315 = l_294 + l_mut_11;
shared_memory_5[l_315] = l_297;
shared_memory_6[l_294] = l_302;
const uint l_316 = l_294 + l_mut_11;
shared_memory_6[l_316] = l_298;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
l_mut_11 = l_mut_11 >> uint(1);
}
l_mut_108 = l_mut_108 << uint(1);
}
const bool l_317 = thread_index_in_threadgroup < l_2;
if (l_317) {
const uint l_318 = threadgroup_index_in_grid * l_2;
const uint l_319 = l_318 + thread_index_in_threadgroup;
const float l_320 = shared_memory_5[thread_index_in_threadgroup];
buffer_1[l_319] = l_320;
const uint l_321 = threadgroup_index_in_grid * l_2;
const uint l_322 = l_321 + thread_index_in_threadgroup;
const uint l_323 = shared_memory_6[thread_index_in_threadgroup];
buffer_2[l_322] = l_323;
}

}
