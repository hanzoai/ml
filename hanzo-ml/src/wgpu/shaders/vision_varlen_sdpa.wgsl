// Variable-resolution packed cu_seqlens Vision SDPA for WGPU / DX12 / Vulkan / Metal / WebGPU.
// q: [total_tokens, n_heads, d], k/v: [total_tokens, n_kv_heads, d], cu_seqlens: [num_seqs + 1].
// Zero padding, single dispatch, 0 bytes shared memory, D <= 256.
struct Params {
    total_tokens: u32,
    n_heads: u32,
    n_kv_heads: u32,
    d: u32,
    num_seqs: u32,
    causal: u32,
    scale: f32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:          array<f32>;
@group(0) @binding(2) var<storage, read>       k:          array<f32>;
@group(0) @binding(3) var<storage, read>       v:          array<f32>;
@group(0) @binding(4) var<storage, read>       cu_seqlens: array<u32>;
@group(0) @binding(5) var<storage, read_write> out:        array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = gid.y * (nwg.x * 64u) + gid.x;
    if (row >= p.total_tokens * p.n_heads) { return; }

    let tok = row / p.n_heads;
    let h = row - tok * p.n_heads;
    let kv_h = h / (p.n_heads / p.n_kv_heads);

    var lo: u32 = 0u;
    var hi: u32 = p.num_seqs;
    while (lo + 1u < hi) {
        let mid = (lo + hi) / 2u;
        if (cu_seqlens[mid] <= tok) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let seg_start = cu_seqlens[lo];
    var seg_end = cu_seqlens[lo + 1u];
    if (p.causal != 0u && tok + 1u < seg_end) {
        seg_end = tok + 1u;
    }

    let qbase = row * p.d;
    var acc: array<f32, 256>;
    for (var dd: u32 = 0u; dd < p.d; dd = dd + 1u) { acc[dd] = 0.0; }
    var m: f32 = -3.402823466e38;
    var l: f32 = 0.0;

    for (var kk: u32 = seg_start; kk < seg_end; kk = kk + 1u) {
        let kbase = (kk * p.n_kv_heads + kv_h) * p.d;
        var s: f32 = 0.0;
        for (var dd: u32 = 0u; dd < p.d; dd = dd + 1u) {
            s = s + q[qbase + dd] * k[kbase + dd];
        }
        s = s * p.scale;
        let mnew = max(m, s);
        let corr = exp(m - mnew);
        let pr = exp(s - mnew);
        for (var dd: u32 = 0u; dd < p.d; dd = dd + 1u) {
            acc[dd] = acc[dd] * corr + pr * v[kbase + dd];
        }
        l = l * corr + pr;
        m = mnew;
    }

    var inv: f32 = 0.0;
    if (l > 0.0) { inv = 1.0 / l; }
    for (var dd: u32 = 0u; dd < p.d; dd = dd + 1u) {
        out[qbase + dd] = acc[dd] * inv;
    }
}
