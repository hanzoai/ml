// LayerNorm over the last dim: y = (x - mean(x)) / sqrt(var(x) + eps) * alpha + beta.
// One invocation per row; 0 bytes of workgroup shared memory.
struct Params { nrows: u32, m: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:     array<f32>;
@group(0) @binding(2) var<storage, read>       alpha: array<f32>;
@group(0) @binding(3) var<storage, read>       beta:  array<f32>;
@group(0) @binding(4) var<storage, read_write> y:     array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= p.nrows) { return; }
    let base = row * p.m;
    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < p.m; i = i + 1u) {
        sum = sum + x[base + i];
    }
    let mean = sum / f32(p.m);
    var sq: f32 = 0.0;
    for (var i: u32 = 0u; i < p.m; i = i + 1u) {
        let d = x[base + i] - mean;
        sq = sq + d * d;
    }
    let inv_std = 1.0 / sqrt(sq / f32(p.m) + p.eps);
    for (var i: u32 = 0u; i < p.m; i = i + 1u) {
        y[base + i] = (x[base + i] - mean) * inv_std * alpha[i] + beta[i];
    }
}
