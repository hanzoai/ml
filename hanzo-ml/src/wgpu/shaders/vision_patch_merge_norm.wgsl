// Fused m x m Spatial PatchMerger + pre/post-shuffle LayerNorm (1 thread per merged token).
// Folds (t, h, w, d) -> (t * (h/m) * (w/m), m*m*d), 0 shared memory for universal WGPU compliance.
struct Params {
    num_merged: u32,
    h: u32,
    w: u32,
    d: u32,
    merge_size: u32,
    raster: u32,
    postshuffle: u32,
    eps: f32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:     array<f32>;
@group(0) @binding(2) var<storage, read>       gamma: array<f32>;
@group(0) @binding(3) var<storage, read>       beta:  array<f32>;
@group(0) @binding(4) var<storage, read_write> out:   array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let out_row = gid.y * (nwg.x * 64u) + gid.x;
    if (out_row >= p.num_merged) { return; }

    let m = p.merge_size;
    let unit = m * m;
    let merged_d = unit * p.d;
    let mh = p.h / m;
    let mw = p.w / m;
    let per_frame = mh * mw;
    let ti = out_row / per_frame;
    let rem = out_row - ti * per_frame;
    let br = rem / mw;
    let bc = rem - br * mw;
    let obase = out_row * merged_d;

    if (p.postshuffle != 0u) {
        var sum: f32 = 0.0;
        for (var sub: u32 = 0u; sub < unit; sub = sub + 1u) {
            let ir = sub / m;
            let ic = sub - ir * m;
            var in_tok = out_row * unit + sub;
            if (p.raster != 0u) {
                in_tok = (ti * p.h + br * m + ir) * p.w + (bc * m + ic);
            }
            let ibase = in_tok * p.d;
            for (var c: u32 = 0u; c < p.d; c = c + 1u) {
                sum = sum + x[ibase + c];
            }
        }
        let mean = sum / f32(merged_d);
        var var_sum: f32 = 0.0;
        for (var sub: u32 = 0u; sub < unit; sub = sub + 1u) {
            let ir = sub / m;
            let ic = sub - ir * m;
            var in_tok = out_row * unit + sub;
            if (p.raster != 0u) {
                in_tok = (ti * p.h + br * m + ir) * p.w + (bc * m + ic);
            }
            let ibase = in_tok * p.d;
            for (var c: u32 = 0u; c < p.d; c = c + 1u) {
                let diff = x[ibase + c] - mean;
                var_sum = var_sum + diff * diff;
            }
        }
        let inv_std = 1.0 / sqrt(var_sum / f32(merged_d) + p.eps);
        for (var sub: u32 = 0u; sub < unit; sub = sub + 1u) {
            let ir = sub / m;
            let ic = sub - ir * m;
            var in_tok = out_row * unit + sub;
            if (p.raster != 0u) {
                in_tok = (ti * p.h + br * m + ir) * p.w + (bc * m + ic);
            }
            let ibase = in_tok * p.d;
            let osub = sub * p.d;
            for (var c: u32 = 0u; c < p.d; c = c + 1u) {
                let k = osub + c;
                out[obase + k] = (x[ibase + c] - mean) * inv_std * gamma[k] + beta[k];
            }
        }
    } else {
        for (var sub: u32 = 0u; sub < unit; sub = sub + 1u) {
            let ir = sub / m;
            let ic = sub - ir * m;
            var in_tok = out_row * unit + sub;
            if (p.raster != 0u) {
                in_tok = (ti * p.h + br * m + ir) * p.w + (bc * m + ic);
            }
            let ibase = in_tok * p.d;
            var sum: f32 = 0.0;
            for (var c: u32 = 0u; c < p.d; c = c + 1u) {
                sum = sum + x[ibase + c];
            }
            let mean = sum / f32(p.d);
            var var_sum: f32 = 0.0;
            for (var c: u32 = 0u; c < p.d; c = c + 1u) {
                let diff = x[ibase + c] - mean;
                var_sum = var_sum + diff * diff;
            }
            let inv_std = 1.0 / sqrt(var_sum / f32(p.d) + p.eps);
            let osub = obase + sub * p.d;
            for (var c: u32 = 0u; c < p.d; c = c + 1u) {
                out[osub + c] = (x[ibase + c] - mean) * inv_std * gamma[c] + beta[c];
            }
        }
    }
}
