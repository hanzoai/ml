// Fused Vision M-RoPE / 2D Vision RoPE on packed Q [total_tokens, n_q_heads, d]
// and K [total_tokens, n_kv_heads, d] in a single dispatch, 0 shared memory.
struct Params {
    total_tokens: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    d: u32,
    interleaved: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:     array<f32>;
@group(0) @binding(2) var<storage, read>       k:     array<f32>;
@group(0) @binding(3) var<storage, read>       cosb:  array<f32>;
@group(0) @binding(4) var<storage, read>       sinb:  array<f32>;
@group(0) @binding(5) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> k_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = gid.y * (nwg.x * 64u) + gid.x;
    let total_heads = p.n_q_heads + p.n_kv_heads;
    if (row >= p.total_tokens * total_heads) { return; }

    let tok = row / total_heads;
    let head = row - tok * total_heads;
    let d2 = p.d / 2u;
    let cb = tok * d2;

    if (head < p.n_q_heads) {
        let qb = (tok * p.n_q_heads + head) * p.d;
        for (var j: u32 = 0u; j < d2; j = j + 1u) {
            let c = cosb[cb + j];
            let s = sinb[cb + j];
            if (p.interleaved != 0u) {
                let i0 = qb + 2u * j;
                let a = q[i0];
                let b = q[i0 + 1u];
                q_out[i0] = a * c - b * s;
                q_out[i0 + 1u] = a * s + b * c;
            } else {
                let i0 = qb + j;
                let i1 = i0 + d2;
                let a = q[i0];
                let b = q[i1];
                q_out[i0] = a * c - b * s;
                q_out[i1] = a * s + b * c;
            }
        }
    } else {
        let kv = head - p.n_q_heads;
        let kb = (tok * p.n_kv_heads + kv) * p.d;
        for (var j: u32 = 0u; j < d2; j = j + 1u) {
            let c = cosb[cb + j];
            let s = sinb[cb + j];
            if (p.interleaved != 0u) {
                let i0 = kb + 2u * j;
                let a = k[i0];
                let b = k[i0 + 1u];
                k_out[i0] = a * c - b * s;
                k_out[i0 + 1u] = a * s + b * c;
            } else {
                let i0 = kb + j;
                let i1 = i0 + d2;
                let a = k[i0];
                let b = k[i1];
                k_out[i0] = a * c - b * s;
                k_out[i1] = a * s + b * c;
            }
        }
    }
}
