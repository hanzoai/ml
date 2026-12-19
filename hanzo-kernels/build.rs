use std::collections::hash_map::DefaultHasher;
use std::env;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const CUTILE_FEATURE: &str = "CARGO_FEATURE_CUTILE";

/// Canonical multi-SM CUDA architecture table (Ampere through Blackwell & IGX Thor).
/// Filtered gracefully against the installed `nvcc --version` so CUDA 12.8/12.9/13.0+
/// toolkits emit every supported cubin plus forward-compatible `compute_80` PTX.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CudaArchSpec {
    base: usize,
    sm_arch: &'static str,
    compute_arch: &'static str,
    min_cuda: (u32, u32),
    emit_ptx: bool,
}

const UNIVERSAL_CUDA_ARCHS: &[CudaArchSpec] = &[
    CudaArchSpec {
        base: 80,
        sm_arch: "sm_80",
        compute_arch: "compute_80",
        min_cuda: (11, 4),
        emit_ptx: true,
    },
    CudaArchSpec {
        base: 86,
        sm_arch: "sm_86",
        compute_arch: "compute_86",
        min_cuda: (11, 4),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 89,
        sm_arch: "sm_89",
        compute_arch: "compute_89",
        min_cuda: (11, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 90,
        sm_arch: "sm_90a",
        compute_arch: "compute_90a",
        min_cuda: (12, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 100,
        sm_arch: "sm_100a",
        compute_arch: "compute_100a",
        min_cuda: (12, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 103,
        sm_arch: "sm_103a",
        compute_arch: "compute_103a",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 110,
        sm_arch: "sm_110",
        compute_arch: "compute_110",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 120,
        sm_arch: "sm_120a",
        compute_arch: "compute_120a",
        min_cuda: (12, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 121,
        sm_arch: "sm_121a",
        compute_arch: "compute_121a",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
];

#[derive(Clone, Debug)]
struct ResolvedCudaArch {
    base: usize,
    sm_arch: String,
    compute_arch: String,
    emit_ptx: bool,
    min_cuda: Option<(u32, u32)>,
}

impl ResolvedCudaArch {
    fn from_spec(spec: &CudaArchSpec) -> Self {
        Self {
            base: spec.base,
            sm_arch: spec.sm_arch.to_string(),
            compute_arch: spec.compute_arch.to_string(),
            emit_ptx: spec.emit_ptx,
            min_cuda: Some(spec.min_cuda),
        }
    }

    fn gencode_cubin(&self) -> String {
        format!("-gencode=arch={},code={}", self.compute_arch, self.sm_arch)
    }

    fn gencode_ptx(&self) -> String {
        format!(
            "-gencode=arch={},code={}",
            self.compute_arch, self.compute_arch
        )
    }
}

fn cuda_ver_ge(actual: (u32, u32), required: (u32, u32)) -> bool {
    actual.0 > required.0 || (actual.0 == required.0 && actual.1 >= required.1)
}

fn parse_cuda_arch_token(raw: &str) -> Option<ResolvedCudaArch> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("compute_"))
        .unwrap_or(&trimmed);
    let suffix = if stripped.ends_with('a') {
        "a"
    } else if stripped.ends_with('f') {
        "f"
    } else {
        ""
    };
    let digits = stripped.trim_end_matches(['a', 'f']).replace('.', "");
    let raw_num = digits.parse::<usize>().ok()?;
    let base = if raw_num < 20 { raw_num * 10 } else { raw_num };
    if let Some(spec) = UNIVERSAL_CUDA_ARCHS.iter().find(|s| s.base == base) {
        return Some(ResolvedCudaArch::from_spec(spec));
    }
    Some(ResolvedCudaArch {
        base,
        sm_arch: format!("sm_{base}{suffix}"),
        compute_arch: format!("compute_{base}{suffix}"),
        emit_ptx: false,
        min_cuda: None,
    })
}

fn parse_cuda_arch_list(raw: &str, cuda_ver: Option<(u32, u32)>) -> Vec<ResolvedCudaArch> {
    let mut archs: Vec<ResolvedCudaArch> = raw
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter_map(parse_cuda_arch_token)
        .filter(|arch| match (cuda_ver, arch.min_cuda) {
            (Some(ver), Some(req)) if !cuda_ver_ge(ver, req) => {
                println!(
                    "cargo::warning=hanzo-kernels: skipping {} (requires CUDA >= {}.{}, found {}.{})",
                    arch.sm_arch, req.0, req.1, ver.0, ver.1
                );
                false
            }
            _ => true,
        })
        .collect();
    archs.sort_by_key(|a| a.base);
    archs.dedup_by_key(|a| a.base);
    archs
}

fn is_fatbin_enabled() -> bool {
    matches!(
        env::var("HANZO_CUDA_FATBIN").as_deref(),
        Ok("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

fn detect_nvidia_smi_archs(cuda_ver: Option<(u32, u32)>) -> Vec<ResolvedCudaArch> {
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_cuda_arch_list(&String::from_utf8_lossy(&out.stdout), cuda_ver)
}

fn resolve_cuda_archs(
    cuda_ver: Option<(u32, u32)>,
    fallback_cap: Option<usize>,
) -> Vec<ResolvedCudaArch> {
    println!("cargo::rerun-if-env-changed=HANZO_CUDA_ARCHS");
    println!("cargo::rerun-if-env-changed=HANZO_CUDA_FATBIN");
    println!("cargo::rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo::rerun-if-env-changed=CUDA_HOME");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-env-changed=CUDA_ROOT");
    println!("cargo::rerun-if-env-changed=NVCC");

    if let Ok(raw) = env::var("HANZO_CUDA_ARCHS") {
        let archs = parse_cuda_arch_list(&raw, cuda_ver);
        if !archs.is_empty() {
            return archs;
        }
    }
    if is_fatbin_enabled() {
        let archs: Vec<ResolvedCudaArch> = UNIVERSAL_CUDA_ARCHS
            .iter()
            .filter(|s| cuda_ver.is_none_or(|ver| cuda_ver_ge(ver, s.min_cuda)))
            .map(ResolvedCudaArch::from_spec)
            .collect();
        if !archs.is_empty() {
            return archs;
        }
    }
    if let Ok(raw) = env::var("CUDA_COMPUTE_CAP") {
        let archs = parse_cuda_arch_list(&raw, cuda_ver);
        if !archs.is_empty() {
            return archs;
        }
    }
    let detected = detect_nvidia_smi_archs(cuda_ver);
    if !detected.is_empty() {
        return detected;
    }
    if let Some(cap) = fallback_cap {
        let archs = parse_cuda_arch_list(&cap.to_string(), cuda_ver);
        if !archs.is_empty() {
            return archs;
        }
    }
    vec![ResolvedCudaArch::from_spec(&UNIVERSAL_CUDA_ARCHS[0])]
}

fn find_nvcc() -> PathBuf {
    if let Some(nvcc) = env::var_os("NVCC") {
        let p = PathBuf::from(nvcc);
        if p.exists() {
            return p;
        }
    }
    for var in [
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_ROOT",
        "CUDA_TOOLKIT_ROOT_DIR",
    ] {
        if let Ok(root) = env::var(var) {
            let p = PathBuf::from(root).join("bin").join("nvcc");
            if p.exists() {
                return p;
            }
        }
    }
    PathBuf::from("nvcc")
}

fn detect_nvcc_version(nvcc: &Path) -> Option<(u32, u32)> {
    let out = Command::new(nvcc).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if let Some(idx) = line.find("release ") {
            let rest = &line[idx + "release ".len()..];
            let ver = rest.split([',', ' ']).next().unwrap_or("");
            let mut parts = ver.split('.');
            if let (Some(maj), Some(min)) = (
                parts.next().and_then(|s| s.parse::<u32>().ok()),
                parts.next().and_then(|s| s.parse::<u32>().ok()),
            ) {
                return Some((maj, min));
            }
        }
    }
    None
}

fn gencode_args_for_static_lib(archs: &[ResolvedCudaArch]) -> Vec<String> {
    let mut args = Vec::new();
    let mut emitted_ptx = false;
    for arch in archs {
        args.push(arch.gencode_cubin());
        if arch.emit_ptx {
            args.push(arch.gencode_ptx());
            emitted_ptx = true;
        }
    }
    // Always include a forward-compatible PTX target for the lowest SM if none was flagged.
    if !emitted_ptx {
        if let Some(first) = archs.first() {
            args.push(first.gencode_ptx());
        }
    }
    args
}

fn build_static_kernels_fatbin(
    nvcc: &Path,
    static_kernels: &[PathBuf],
    out_dir: &Path,
    out_lib: &Path,
    archs: &[ResolvedCudaArch],
    is_target_msvc: bool,
) {
    let gencode_args = gencode_args_for_static_lib(archs);
    let ccbin_env = env::var("NVCC_CCBIN").ok();
    let obj_dir = out_dir.join("static_moe_objs");
    std::fs::create_dir_all(&obj_dir).expect("create static_moe_objs dir");

    let pairs: Vec<(&PathBuf, PathBuf)> = static_kernels
        .iter()
        .map(|src| {
            let mut h = DefaultHasher::new();
            src.display().to_string().hash(&mut h);
            for g in &gencode_args {
                g.hash(&mut h);
            }
            let stem = src.file_stem().expect("kernel filename").to_string_lossy();
            let ext = if is_target_msvc { "obj" } else { "o" };
            (src, obj_dir.join(format!("{stem}-{:x}.{ext}", h.finish())))
        })
        .collect();

    let jobs = env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(4)
        .clamp(1, pairs.len().max(1));

    let next_idx = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                let Some((src, obj)) = pairs.get(i) else {
                    break;
                };
                let mut cmd = Command::new(nvcc);
                cmd.arg("-c")
                    .arg(src)
                    .arg("-o")
                    .arg(obj)
                    .args(["--default-stream", "per-thread"])
                    .arg("--expt-relaxed-constexpr")
                    .arg("-std=c++17")
                    .arg("-O3")
                    .arg("--use_fast_math");
                if is_target_msvc {
                    cmd.arg("-D_USE_MATH_DEFINES");
                } else {
                    cmd.arg("-Xcompiler").arg("-fPIC");
                }
                if let Some(ref ccbin) = ccbin_env {
                    cmd.arg("-allow-unsupported-compiler")
                        .args(["-ccbin", ccbin]);
                }
                for g in &gencode_args {
                    cmd.arg(g);
                }
                let output = cmd
                    .output()
                    .unwrap_or_else(|e| panic!("failed spawning nvcc for {}: {e}", src.display()));
                assert!(
                    output.status.success(),
                    "nvcc failed compiling {}:\nstdout:\n{}\nstderr:\n{}",
                    src.display(),
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr),
                );
            });
        }
    });

    let _ = std::fs::remove_file(out_lib);
    let mut link = Command::new(nvcc);
    link.arg("--lib").arg("-o").arg(out_lib);
    for (_, obj) in &pairs {
        link.arg(obj);
    }
    let output = link.output().expect("failed spawning nvcc --lib");
    assert!(
        output.status.success(),
        "nvcc --lib failed archiving {}:\nstdout:\n{}\nstderr:\n{}",
        out_lib.display(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // Recompile when ANY CUDA source or header changes. The statically-compiled kernels live in
    // subdirs (src/mmq_gguf, src/moe) and #include shared headers (mmq_gguf.cuh, mmq_common.cuh, ...);
    // without a rerun-if-changed for each, cargo silently reuses stale objects when only a .cu/.cuh
    // changes (build.rs itself is unchanged), so an edited kernel never recompiles.
    for pat in ["src/**/*.cu", "src/**/*.cuh"] {
        for entry in glob::glob(pat).expect("invalid glob").flatten() {
            println!("cargo::rerun-if-changed={}", entry.display());
        }
    }

    // Statically-compiled kernels. These provide `extern "C"` host launchers
    // (consumed via `hanzo-kernels/src/ffi.rs`) rather than standalone PTX
    // entry points, so they are compiled into `libmoe.a` and excluded from the
    // PTX build below.
    let static_kernels: Vec<PathBuf> = {
        let mut v = vec![
            PathBuf::from("src/moe/moe_gguf.cu"),
            PathBuf::from("src/moe/moe_wmma.cu"),
            PathBuf::from("src/moe/moe_wmma_gguf.cu"),
            PathBuf::from("src/moe/moe_fused_gguf.cu"),
            PathBuf::from("src/mmvq_gguf.cu"),
            PathBuf::from("src/fattn_ds4.cu"),
        ];
        if env::var_os(CUTILE_FEATURE).is_some() {
            v.push(PathBuf::from("src/moe/moe_align.cu"));
        }
        // Dense GGUF MMQ kernels (one matmul instance per quant type + quantize).
        let mut mmq: Vec<PathBuf> = glob::glob("src/mmq_gguf/*.cu")
            .expect("invalid glob")
            .map(|p| p.expect("invalid path"))
            .collect();
        mmq.sort();
        v.append(&mut mmq);
        v
    };

    // PTX kernels: every top-level `src/*.cu` that is not statically compiled.
    let ptx_kernels: Vec<PathBuf> = {
        let mut v: Vec<PathBuf> = glob::glob("src/*.cu")
            .expect("invalid glob")
            .map(|p| p.expect("invalid path"))
            .filter(|p| !static_kernels.iter().any(|s| s == p))
            .collect();
        v.sort();
        v
    };

    let nvcc = find_nvcc();
    let cuda_ver = detect_nvcc_version(&nvcc);

    // Build for PTX (only the standalone kernels above).
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("ptx.rs");
    let mut builder = bindgen_cuda::Builder::default()
        .kernel_paths(ptx_kernels)
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3")
        .arg("--use_fast_math");

    let cuda_archs = resolve_cuda_archs(cuda_ver, builder.get_compute_cap());
    let ptx_cap = cuda_archs.first().map(|a| a.base).unwrap_or(80);
    // Pin standalone PTX emission to the lowest target SM (e.g. compute_80 in fatbin mode)
    // so the PTX is forward-compatible across Ampere..Blackwell/Thor.
    builder.set_compute_cap(ptx_cap);

    if cuda_archs.len() > 1 {
        let list: Vec<&str> = cuda_archs.iter().map(|a| a.sm_arch.as_str()).collect();
        println!(
            "cargo::warning=hanzo-kernels: building multi-SM CUDA fat binary for {} (PTX compute_{ptx_cap})",
            list.join(", ")
        );
    }

    println!("cargo::warning={builder:?}");
    let bindings = builder.build_ptx().unwrap();
    bindings.write(&ptx_path).unwrap();

    // Build for FFI binding (libmoe.a).
    let mut is_target_msvc = false;
    if let Ok(target) = env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
            builder = builder.arg("-D_USE_MATH_DEFINES");
        }
    }

    if !is_target_msvc {
        builder = builder.arg("-Xcompiler").arg("-fPIC");
    }

    let moe_lib = out_dir.join(if is_target_msvc {
        "moe.lib"
    } else {
        "libmoe.a"
    });
    if cuda_archs.len() > 1 || is_fatbin_enabled() {
        build_static_kernels_fatbin(
            &nvcc,
            &static_kernels,
            &out_dir,
            &moe_lib,
            &cuda_archs,
            is_target_msvc,
        );
    } else {
        let builder = builder.kernel_paths(static_kernels);
        println!("cargo::warning={builder:?}");
        builder.build_lib(moe_lib);
    }

    // Build native Blackwell SM120a / SM121a packed PQ2_0 / PTQ1_0 -> FP4 Tensor Core MMA unit.
    // On Blackwell SM12x targets (sm_120a with CUDA >= 12.8, sm_121a with CUDA >= 13.0), emits
    // hardware `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` SASS into a single multi-SM fatbin object;
    // excludes sm_110 (Thor) and sm_100a/sm_103a (B200/B300), and compiles a lightweight stub
    // when no SM12x target is enabled.
    build_blackwell_ternary_fp4(&nvcc, cuda_ver, &out_dir, &cuda_archs, is_target_msvc);

    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    println!("cargo:rustc-link-lib=static=blackwell_ternary_fp4");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !is_target_msvc {
        println!("cargo:rustc-link-lib=stdc++");
    }
}

fn build_blackwell_ternary_fp4(
    nvcc: &Path,
    cuda_ver: Option<(u32, u32)>,
    out_dir: &Path,
    cuda_archs: &[ResolvedCudaArch],
    is_target_msvc: bool,
) {
    let src = PathBuf::from("src/blackwell/ternary_fp4_mma.cu");
    let obj = out_dir.join(if is_target_msvc {
        "blackwell_ternary_fp4.obj"
    } else {
        "blackwell_ternary_fp4.o"
    });
    let lib = out_dir.join(if is_target_msvc {
        "blackwell_ternary_fp4.lib"
    } else {
        "libblackwell_ternary_fp4.a"
    });

    let has_sm120 = cuda_archs.iter().any(|a| a.base == 120)
        && cuda_ver.is_some_and(|v| cuda_ver_ge(v, (12, 8)));
    let has_sm121 = cuda_archs.iter().any(|a| a.base == 121)
        && cuda_ver.is_some_and(|v| cuda_ver_ge(v, (13, 0)));
    let enable_fp4 = has_sm120 || has_sm121;

    let mut cmd = Command::new(nvcc);
    cmd.arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .arg("-std=c++17")
        .arg("-O3")
        .arg("--expt-relaxed-constexpr");
    if !is_target_msvc {
        cmd.arg("-Xcompiler").arg("-fPIC");
    }
    if enable_fp4 {
        cmd.arg("-DHANZO_HAS_BLACKWELL_FP4_MMA");
        if has_sm120 {
            cmd.arg("-DHANZO_HAS_BLACKWELL_FP4_SM120A")
                .arg("-gencode=arch=compute_120a,code=sm_120a");
        }
        if has_sm121 {
            cmd.arg("-DHANZO_HAS_BLACKWELL_FP4_SM121A")
                .arg("-gencode=arch=compute_121a,code=sm_121a");
        }
    }
    let status = cmd.status().unwrap_or_else(|e| {
        panic!(
            "Failed to run nvcc ({}) for {}: {e}",
            nvcc.display(),
            src.display()
        )
    });
    assert!(
        status.success(),
        "nvcc failed compiling {} (has_sm120={has_sm120}, has_sm121={has_sm121})",
        src.display()
    );

    if is_target_msvc {
        let status = Command::new("lib.exe")
            .arg(format!("/OUT:{}", lib.display()))
            .arg(&obj)
            .status()
            .expect("Failed to run lib.exe");
        assert!(
            status.success(),
            "lib.exe failed archiving {}",
            lib.display()
        );
    } else {
        let status = Command::new("ar")
            .arg("crs")
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("Failed to run ar");
        assert!(status.success(), "ar failed archiving {}", lib.display());
    }
}
