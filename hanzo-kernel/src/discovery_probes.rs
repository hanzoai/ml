//! Live CPU and Apple Metal GPU micro-probes + host OS hardware detection for [`crate::discovery`].

use std::time::Instant;

use crate::discovery::{DeviceCapabilities, MeasuredPhysics, PhysicsProbe, KERNEL_REV};
#[cfg(feature = "metal")]
use crate::prelude::*;

/// Live host CPU micro-probe measuring streaming memory bandwidth, FMA compute, and dispatch latency.
#[derive(Clone, Debug)]
pub struct CpuPhysicsProbe {
    pub kernel_rev: String,
}

impl Default for CpuPhysicsProbe {
    fn default() -> Self {
        Self {
            kernel_rev: KERNEL_REV.into(),
        }
    }
}

impl PhysicsProbe for CpuPhysicsProbe {
    fn probe_capabilities(&self) -> DeviceCapabilities {
        let (brand, isa, amx) = detect_host_cpu_isa();
        let mut caps = DeviceCapabilities::cpu_preset(&isa, amx);
        caps.device_name = brand;
        caps.driver_version = detect_os_version();
        caps.kernel_rev = self.kernel_rev.clone();
        caps
    }

    fn measure_physics(&self, _caps: &DeviceCapabilities) -> MeasuredPhysics {
        let (n, passes) = (2 * 1024 * 1024usize, 4usize);
        let (src, mut dst) = (vec![1.25f32; n], vec![0.0f32; n]);
        let mut sweep = || {
            for (d, &s) in dst.iter_mut().zip(&src) {
                *d = s * 1.0001 + 0.0001;
            }
            std::hint::black_box(dst[0]);
        };
        sweep();
        let t0 = Instant::now();
        for _ in 0..passes {
            sweep();
        }
        let bw = (passes * n * 8) as f64 / (t0.elapsed().as_secs_f64().max(1e-9) * 1e9);

        let iters = 250_000usize;
        let (mut acc, m, a) = (
            [1.0f32, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
            std::hint::black_box(0.999_999f32),
            std::hint::black_box(0.000_001f32),
        );
        let t1 = Instant::now();
        for _ in 0..iters {
            for x in &mut acc {
                *x = x.mul_add(m, a);
            }
        }
        std::hint::black_box(acc);
        let tflops = (iters * 16) as f64 / (t1.elapsed().as_secs_f64().max(1e-9) * 1e12);

        let (dispatches, mut sink) = (10_000usize, 0u64);
        let t2 = Instant::now();
        for i in 0..dispatches {
            sink = sink.wrapping_add(std::hint::black_box(i as u64));
        }
        std::hint::black_box(sink);
        let cb_us = (t2.elapsed().as_secs_f64() * 1e6 / dispatches as f64).max(0.01);
        MeasuredPhysics::new(bw, tflops, cb_us, None)
    }
}

#[cfg(feature = "metal")]
#[kernel(targets(metal, cpu), unchecked)]
fn metal_bw_stream_probe<F: Float>(src: &Array<F>, dst: &mut Array<F>) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        dst[i] = src[i] * F::new(1.0001f32) + F::new(0.0001f32);
    }
}

#[cfg(feature = "metal")]
#[kernel(targets(metal, cpu), unchecked)]
fn metal_fma_compute_probe<F: Float>(inp: &Array<F>, out: &mut Array<F>) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let (mut a0, mut a1) = (inp[i], inp[i] + F::new(0.1f32));
        let (m, b) = (F::new(0.9999f32), F::new(0.0001f32));
        for _ in 0..256usize {
            a0 = a0 * m + b;
            a1 = a1 * m + b;
        }
        out[i] = a0 + a1;
    }
}

#[cfg(feature = "metal")]
#[kernel(targets(metal, cpu), unchecked)]
fn metal_noop_submit_probe<F: Float>(buf: &mut Array<F>) {
    if ABSOLUTE_POS == 0 {
        buf[0] = buf[0] + F::new(1.0f32);
    }
}

/// Live Apple Metal GPU micro-probe executing CubeCL MSL kernels via `WgpuRuntime`.
#[cfg(feature = "metal")]
#[derive(Clone, Debug)]
pub struct MetalPhysicsProbe {
    pub kernel_rev: String,
}

#[cfg(feature = "metal")]
impl Default for MetalPhysicsProbe {
    fn default() -> Self {
        Self {
            kernel_rev: KERNEL_REV.into(),
        }
    }
}

#[cfg(feature = "metal")]
impl PhysicsProbe for MetalPhysicsProbe {
    fn probe_capabilities(&self) -> DeviceCapabilities {
        let (brand, isa, cores) = detect_apple_metal_silicon();
        let mut caps =
            DeviceCapabilities::apple_metal(&isa, &brand, cores, detect_host_memory_bytes());
        caps.driver_version = format!("metal-{}", detect_os_version());
        caps.kernel_rev = self.kernel_rev.clone();
        caps
    }

    fn measure_physics(&self, _caps: &DeviceCapabilities) -> MeasuredPhysics {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let c = WgpuRuntime::client(&WgpuDevice::default());
        let (block, iters) = (256u32, 16usize);

        let n_bw = 4 * 1024 * 1024usize;
        let sh = c.create_from_slice(f32::as_bytes(&vec![1.0f32; n_bw]));
        let dh = c.create_from_slice(f32::as_bytes(&vec![0.0f32; n_bw]));
        let run_bw = || unsafe {
            metal_bw_stream_probe::launch_unchecked::<f32, WgpuRuntime>(
                &c,
                Grid::Static((n_bw as u32).div_ceil(block), 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(sh.clone(), n_bw),
                ArrayArg::from_raw_parts(dh.clone(), n_bw),
            );
        };
        for _ in 0..3 {
            run_bw();
        }
        let _ = c.read_one_unchecked(dh.clone());
        let bw_secs = measure_gpu_secs(&c, || {
            for _ in 0..iters {
                run_bw();
            }
        });
        let _ = c.read_one_unchecked(dh.clone());
        let bw = (iters * n_bw * 8) as f64 / (bw_secs * 1e9);

        let n_fma = 262_144usize;
        let ih = c.create_from_slice(f32::as_bytes(&vec![0.5f32; n_fma]));
        let oh = c.create_from_slice(f32::as_bytes(&vec![0.0f32; n_fma]));
        let run_fma = || unsafe {
            metal_fma_compute_probe::launch_unchecked::<f32, WgpuRuntime>(
                &c,
                Grid::Static((n_fma as u32).div_ceil(block), 1, 1),
                Block::new_1d(block),
                ArrayArg::from_raw_parts(ih.clone(), n_fma),
                ArrayArg::from_raw_parts(oh.clone(), n_fma),
            );
        };
        for _ in 0..3 {
            run_fma();
        }
        let _ = c.read_one_unchecked(oh.clone());
        let fma_secs = measure_gpu_secs(&c, || {
            for _ in 0..iters {
                run_fma();
            }
        });
        let _ = c.read_one_unchecked(oh.clone());
        let tflops = (iters * n_fma * 1024) as f64 / (fma_secs * 1e12);

        let nh = c.create_from_slice(f32::as_bytes(&[0.0f32; 4]));
        let run_noop = || unsafe {
            metal_noop_submit_probe::launch_unchecked::<f32, WgpuRuntime>(
                &c,
                Grid::Static(1, 1, 1),
                Block::new_1d(32),
                ArrayArg::from_raw_parts(nh.clone(), 4),
            );
        };
        for _ in 0..3 {
            run_noop();
            let _ = c.read_one_unchecked(nh.clone());
        }
        let sub_iters = 20usize;
        let t_sub = Instant::now();
        for _ in 0..sub_iters {
            run_noop();
            let _ = c.read_one_unchecked(nh.clone());
        }
        let cb_us = (t_sub.elapsed().as_secs_f64() * 1e6) / sub_iters as f64;
        MeasuredPhysics::new(bw, tflops, cb_us, None)
    }
}

#[cfg(feature = "metal")]
fn measure_gpu_secs<R: Runtime>(client: &ComputeClient<R>, f: impl FnOnce() + Send) -> f64 {
    let t0 = Instant::now();
    if let Ok((_, prof)) = client.profile(f, "hw_probe") {
        let s = cubecl::future::block_on(prof.resolve())
            .duration()
            .as_secs_f64();
        if s > 1e-7 {
            return s;
        }
    }
    t0.elapsed().as_secs_f64().max(1e-7)
}

fn cmd_out(prog: &str, args: &[&str]) -> Option<String> {
    let o = std::process::Command::new(prog).args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn detect_host_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    if let Some(v) = cmd_out("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.parse().ok()) {
        return v;
    }
    #[cfg(target_os = "linux")]
    if let Ok(t) = std::fs::read_to_string("/proc/meminfo") {
        if let Some(kb) = t.lines().find_map(|l| {
            l.strip_prefix("MemTotal:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        }) {
            return kb.saturating_mul(1024);
        }
    }
    16u64 << 30
}

fn detect_os_version() -> String {
    #[cfg(target_os = "macos")]
    if let Some(v) = cmd_out("sw_vers", &["-productVersion"]) {
        return format!("macos-{v}");
    }
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

fn detect_host_cpu_isa() -> (String, String, bool) {
    #[cfg(target_os = "macos")]
    {
        let brand = cmd_out("sysctl", &["-n", "machdep.cpu.brand_string"])
            .unwrap_or_else(|| "Apple Silicon CPU".into());
        let arm = cfg!(target_arch = "aarch64");
        return (brand, if arm { "amx" } else { "avx2" }.into(), arm);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let a = std::env::consts::ARCH;
        let isa = match a {
            "aarch64" => "neon",
            "x86_64" => "avx512",
            _ => a,
        };
        (format!("Host CPU ({a})"), isa.into(), false)
    }
}

#[cfg(feature = "metal")]
fn detect_apple_metal_silicon() -> (String, String, u32) {
    let brand = cmd_out("sysctl", &["-n", "machdep.cpu.brand_string"])
        .unwrap_or_else(|| "Apple Silicon GPU".into());
    let isa = if brand.contains("M4") {
        "Apple10"
    } else if brand.contains("M3") {
        "Apple9"
    } else if brand.contains("M2") {
        "Apple8"
    } else {
        "Apple7"
    };
    let cores = cmd_out("system_profiler", &["SPDisplaysDataType"])
        .and_then(|t| {
            t.lines().find_map(|l| {
                l.split("Total Number of Cores:")
                    .nth(1)?
                    .trim()
                    .parse()
                    .ok()
            })
        })
        .unwrap_or(if brand.contains("Max") { 32 } else { 16 });
    (brand, isa.into(), cores)
}

pub(crate) fn sha256_hex_fields(fields: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for f in fields {
        h.update(&(f.len() as u64).to_le_bytes());
        h.update(f);
    }
    h.finalize_hex()
}

#[cfg(test)]
pub(crate) fn sha256_hex_raw(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

struct Sha256 {
    st: [u32; 8],
    buf: [u8; 64],
    len: usize,
    bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            st: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            len: 0,
            bits: 0,
        }
    }

    fn compress(&mut self, blk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(blk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.st;
        for i in 0..64 {
            let t1 = h
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ ((!e) & g))
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (dst, add) in self.st.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(add);
        }
    }

    fn update(&mut self, mut d: &[u8]) {
        self.bits = self.bits.wrapping_add((d.len() as u64) * 8);
        if self.len > 0 {
            let n = (64 - self.len).min(d.len());
            self.buf[self.len..self.len + n].copy_from_slice(&d[..n]);
            self.len += n;
            d = &d[n..];
            if self.len == 64 {
                let b = self.buf;
                self.compress(&b);
                self.len = 0;
            }
        }
        while d.len() >= 64 {
            self.compress(d[..64].try_into().unwrap());
            d = &d[64..];
        }
        if !d.is_empty() {
            self.buf[..d.len()].copy_from_slice(d);
            self.len = d.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bits = self.bits;
        self.buf[self.len] = 0x80;
        self.len += 1;
        if self.len > 56 {
            self.buf[self.len..64].fill(0);
            let b = self.buf;
            self.compress(&b);
            self.len = 0;
        }
        self.buf[self.len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let b = self.buf;
        self.compress(&b);
        self.st.iter().map(|w| format!("{w:08x}")).collect()
    }
}
