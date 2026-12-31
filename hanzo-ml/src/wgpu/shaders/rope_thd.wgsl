// [b, t, h, d] layout GPT-NeoX rotary embedding (hanzo-nn RotaryEmbThd).
// src is [b, t, h, d] contiguous; cos/sin are [t, d/2] or [b, t, d/2].
struct Params { b: u32, t: u32, h: u32, d: u32, batched_cs: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       src:  array<f32>;
@group(0) @binding(2) var<storage, read>       cosb: array<f32>;
@group(0) @binding(3) var<storage, read>       sinb: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst:  array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    let hd = p.d / 2u;
    let per_bt = p.h * hd;
    let total = p.b * p.t * per_bt;
    if (g >= total) { return; }
    let bt = g / per_bt;
    let rem = g % per_bt;
    let i_h = rem / hd;
    let i_d = rem % hd;
    let i_b = bt / p.t;
    let i_t = bt % p.t;
    let i1 = (bt * p.h + i_h) * p.d + i_d;
    let i2 = i1 + hd;
    var i_cs = i_t * hd + i_d;
    if (p.batched_cs != 0u) {
        i_cs = i_cs + i_b * p.t * hd;
    }
    let c = cosb[i_cs];
    let s = sinb[i_cs];
    let x1 = src[i1];
    let x2 = src[i2];
    dst[i1] = x1 * c - x2 * s;
    dst[i2] = x1 * s + x2 * c;
}
