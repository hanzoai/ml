// GQA-capable fused online-softmax SDPA for WGPU / DX12 / WebGPU / Metal:
//   q: [B, H, Lq, D], k/v: [B, Hkv, Lk, D], out: [B, H, Lq, D], H % Hkv == 0, D <= 256.
// Uses 0 bytes of workgroup shared memory and @workgroup_size(64, 1, 1) for universal
// DX12 / Xbox / Intel / PS5 / Metal / WebGPU compliance.
struct Params {
    b: u32,
    h: u32,
    hkv: u32,
    lq: u32,
    lk: u32,
    d: u32,
    scale: f32,
    causal: u32,
    softcap: f32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q: array<f32>;
@group(0) @binding(2) var<storage, read>       k: array<f32>;
@group(0) @binding(3) var<storage, read>       v: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    let total = p.b * p.h * p.lq;
    if (g >= total) { return; }

    let per_b = p.h * p.lq;
    let b_i = g / per_b;
    let rem = g % per_b;
    let h_i = rem / p.lq;
    let qi = rem % p.lq;

    let gqa_group = p.h / p.hkv;
    let kv_h = h_i / gqa_group;
    let qbase = g * p.d;
    let kv_slice = (b_i * p.hkv + kv_h) * p.lk * p.d;

    var last_key = p.lk;
    if (p.causal != 0u) {
        last_key = qi + (p.lk - p.lq) + 1u;
        if (last_key > p.lk) { last_key = p.lk; }
    }

    var acc: array<f32, 256>;
    for (var t: u32 = 0u; t < p.d; t = t + 1u) { acc[t] = 0.0; }
    var m: f32 = -3.402823466e38;
    var l: f32 = 0.0;

    for (var j: u32 = 0u; j < last_key; j = j + 1u) {
        let kbase = kv_slice + j * p.d;
        var s: f32 = 0.0;
        for (var t: u32 = 0u; t < p.d; t = t + 1u) {
            s = s + q[qbase + t] * k[kbase + t];
        }
        s = s * p.scale;
        if (p.softcap != 1.0) {
            s = tanh(s / p.softcap) * p.softcap;
        }
        let mnew = max(m, s);
        let corr = exp(m - mnew);
        let pr = exp(s - mnew);
        for (var t: u32 = 0u; t < p.d; t = t + 1u) {
            acc[t] = acc[t] * corr + pr * v[kbase + t];
        }
        l = l * corr + pr;
        m = mnew;
    }

    var inv: f32 = 0.0;
    if (l > 0.0) { inv = 1.0 / l; }
    for (var t: u32 = 0u; t < p.d; t = t + 1u) {
        o[qbase + t] = acc[t] * inv;
    }
}
