// Build script to run nvcc and generate the C glue code for launching the flash-attention kernel.
// The cuda build time is very long so one can set the FLASH_ATTN_BUILD_DIR environment
// variable in order to cache the compiled artifacts and avoid recompiling too often.
use anyhow::{Context, Result};
use hanzo_flash_attn_build::{cutlass_include_arg, fetch_cutlass};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{env, fs};
const CUTLASS_COMMIT: &str = "7d49e6c7e2f8896c47f586706e67e1fb215529dc";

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
                    "cargo::warning=hanzo-flash-attn: skipping {} (requires CUDA >= {}.{}, found {}.{})",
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

fn resolve_multi_cuda_archs(cuda_ver: Option<(u32, u32)>) -> Option<Vec<ResolvedCudaArch>> {
    println!("cargo::rerun-if-env-changed=HANZO_CUDA_ARCHS");
    println!("cargo::rerun-if-env-changed=HANZO_CUDA_FATBIN");
    println!("cargo::rerun-if-env-changed=CUDA_COMPUTE_CAP");
    if let Ok(raw) = env::var("HANZO_CUDA_ARCHS") {
        let archs = parse_cuda_arch_list(&raw, cuda_ver);
        if !archs.is_empty() {
            return Some(archs);
        }
    }
    if is_fatbin_enabled() {
        let archs: Vec<ResolvedCudaArch> = UNIVERSAL_CUDA_ARCHS
            .iter()
            .filter(|s| cuda_ver.is_none_or(|ver| cuda_ver_ge(ver, s.min_cuda)))
            .map(ResolvedCudaArch::from_spec)
            .collect();
        if !archs.is_empty() {
            return Some(archs);
        }
    }
    None
}

fn build_flash_attn_fatbin(
    nvcc: &Path,
    build_dir: &Path,
    out_file: &Path,
    cutlass_include: &str,
    header_hash_arg: &str,
    archs: &[ResolvedCudaArch],
    is_target_msvc: bool,
) -> Result<()> {
    let mut gencode_args = Vec::new();
    let mut emitted_ptx = false;
    for arch in archs {
        gencode_args.push(arch.gencode_cubin());
        if arch.emit_ptx {
            gencode_args.push(arch.gencode_ptx());
            emitted_ptx = true;
        }
    }
    if !emitted_ptx {
        if let Some(first) = archs.first() {
            gencode_args.push(first.gencode_ptx());
        }
    }
    let ccbin_env = env::var("NVCC_CCBIN").ok();
    let obj_dir = build_dir.join("flash_attn_fatbin_objs");
    fs::create_dir_all(&obj_dir)?;

    let pairs: Vec<(&str, PathBuf)> = KERNEL_FILES
        .iter()
        .map(|&src| {
            let mut h = DefaultHasher::new();
            src.hash(&mut h);
            header_hash_arg.hash(&mut h);
            for g in &gencode_args {
                g.hash(&mut h);
            }
            let stem = Path::new(src)
                .file_stem()
                .expect("kernel filename")
                .to_string_lossy();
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
                if obj.exists() {
                    continue;
                }
                let mut cmd = Command::new(nvcc);
                cmd.arg("-c")
                    .arg(src)
                    .arg("-o")
                    .arg(obj)
                    .args(["--default-stream", "per-thread"])
                    .arg("-std=c++17")
                    .arg("-O3")
                    .arg("-U__CUDA_NO_HALF_OPERATORS__")
                    .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
                    .arg("-U__CUDA_NO_HALF2_OPERATORS__")
                    .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
                    .arg(cutlass_include)
                    .arg("--expt-relaxed-constexpr")
                    .arg("--expt-extended-lambda")
                    .arg("--use_fast_math")
                    .arg(header_hash_arg);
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
                    .unwrap_or_else(|e| panic!("failed spawning nvcc for {src}: {e}"));
                assert!(
                    output.status.success(),
                    "nvcc failed compiling {src}:\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr),
                );
            });
        }
    });

    let _ = fs::remove_file(out_file);
    let mut link = Command::new(nvcc);
    link.arg("--lib").arg("-o").arg(out_file);
    for (_, obj) in &pairs {
        link.arg(obj);
    }
    let output = link.output().context("failed spawning nvcc --lib")?;
    assert!(
        output.status.success(),
        "nvcc --lib failed archiving {}:\nstdout:\n{}\nstderr:\n{}",
        out_file.display(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

const KERNEL_FILES: [&str; 53] = [
    "kernels/flash_api.cu",
    "kernels/flash_fwd_splitkv_hdim512_fp16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim512_bf16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim512_fp16_causal_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim512_bf16_causal_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim64_fp16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim128_fp16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim256_fp16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim64_bf16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim128_bf16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim256_bf16_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim64_fp16_causal_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim128_fp16_causal_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim256_fp16_causal_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim64_bf16_causal_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim128_bf16_causal_sm80.cu",
    "kernels/flash_fwd_splitkv_hdim256_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim128_fp16_sm80.cu",
    "kernels/flash_fwd_hdim160_fp16_sm80.cu",
    "kernels/flash_fwd_hdim192_fp16_sm80.cu",
    "kernels/flash_fwd_hdim224_fp16_sm80.cu",
    "kernels/flash_fwd_hdim256_fp16_sm80.cu",
    "kernels/flash_fwd_hdim512_fp16_sm80.cu",
    "kernels/flash_fwd_hdim32_fp16_sm80.cu",
    "kernels/flash_fwd_hdim64_fp16_sm80.cu",
    "kernels/flash_fwd_hdim96_fp16_sm80.cu",
    "kernels/flash_fwd_hdim128_bf16_sm80.cu",
    "kernels/flash_fwd_hdim160_bf16_sm80.cu",
    "kernels/flash_fwd_hdim192_bf16_sm80.cu",
    "kernels/flash_fwd_hdim224_bf16_sm80.cu",
    "kernels/flash_fwd_hdim256_bf16_sm80.cu",
    "kernels/flash_fwd_hdim512_bf16_sm80.cu",
    "kernels/flash_fwd_hdim32_bf16_sm80.cu",
    "kernels/flash_fwd_hdim64_bf16_sm80.cu",
    "kernels/flash_fwd_hdim96_bf16_sm80.cu",
    "kernels/flash_fwd_hdim128_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim160_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim192_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim224_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim256_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim512_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim32_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim64_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim96_fp16_causal_sm80.cu",
    "kernels/flash_fwd_hdim128_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim160_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim192_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim224_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim256_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim512_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim32_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim64_bf16_causal_sm80.cu",
    "kernels/flash_fwd_hdim96_bf16_causal_sm80.cu",
];

const HEADER_FILES: [&str; 18] = [
    "kernels/alibi.h",
    "kernels/block_info.h",
    "kernels/dropout.h",
    "kernels/error.h",
    "kernels/flash.h",
    "kernels/flash_fwd_kernel.h",
    "kernels/flash_fwd_launch_template.h",
    "kernels/hardware_info.h",
    "kernels/kernel_helpers.h",
    "kernels/kernel_traits.h",
    "kernels/kernel_traits_sm90.h",
    "kernels/kernels.h",
    "kernels/mask.h",
    "kernels/philox.cuh",
    "kernels/rotary.h",
    "kernels/softmax.h",
    "kernels/static_switch.h",
    "kernels/utils.h",
];

fn update_hash(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 1099511628211;
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn header_hash() -> Result<u64> {
    let mut hash = 14695981039346656037;
    for file in HEADER_FILES {
        update_hash(&mut hash, file.as_bytes());
        update_hash(&mut hash, &fs::read(file)?);
    }
    Ok(hash)
}

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    for kernel_file in KERNEL_FILES.iter() {
        println!("cargo::rerun-if-changed={kernel_file}");
    }
    for header_file in HEADER_FILES.iter() {
        println!("cargo::rerun-if-changed={header_file}");
    }
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").context("OUT_DIR not set")?);
    let build_dir = match std::env::var("ML_FLASH_ATTN_BUILD_DIR")
        .or_else(|_| std::env::var("FLASH_ATTN_BUILD_DIR"))
        .or_else(|_| std::env::var("HANZO_FLASH_ATTN_BUILD_DIR"))
    {
        Err(_) =>
        {
            #[allow(clippy::redundant_clone)]
            out_dir.clone()
        }
        Ok(build_dir) => {
            let path = PathBuf::from(build_dir);
            path.canonicalize().expect(&format!(
                "Directory doesn't exists: {} (the current directory is {})",
                &path.display(),
                std::env::current_dir()?.display()
            ))
        }
    };

    // Fetch cutlass headers on-demand
    let cutlass_dir = fetch_cutlass(&out_dir, CUTLASS_COMMIT)?;
    let cutlass_include: &'static str =
        Box::leak(cutlass_include_arg(&cutlass_dir).into_boxed_str());
    // Kernel objects cached in FLASH_ATTN_BUILD_DIR must rebuild when a shared header changes.
    let header_hash_arg: &'static str =
        Box::leak(format!("-DFLASH_ATTN_HEADER_HASH=0x{:016x}", header_hash()?).into_boxed_str());

    let mut is_target_msvc = false;
    if let Ok(target) = std::env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
        }
    }

    let out_file = build_dir.join("libflashattention.a");
    let nvcc = find_nvcc();
    let cuda_ver = detect_nvcc_version(&nvcc);
    if let Some(cuda_archs) = resolve_multi_cuda_archs(cuda_ver) {
        let list: Vec<&str> = cuda_archs.iter().map(|a| a.sm_arch.as_str()).collect();
        println!(
            "cargo::warning=hanzo-flash-attn: building multi-SM CUDA fat binary for {}",
            list.join(", ")
        );
        build_flash_attn_fatbin(
            &nvcc,
            &build_dir,
            &out_file,
            cutlass_include,
            header_hash_arg,
            &cuda_archs,
            is_target_msvc,
        )?;
    } else {
        let kernels = KERNEL_FILES.iter().collect();
        let mut builder = bindgen_cuda::Builder::default()
            .kernel_paths(kernels)
            .out_dir(build_dir.clone())
            .arg("-std=c++17")
            .arg("-O3")
            .arg("-U__CUDA_NO_HALF_OPERATORS__")
            .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
            .arg("-U__CUDA_NO_HALF2_OPERATORS__")
            .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
            .arg(cutlass_include)
            .arg("--expt-relaxed-constexpr")
            .arg("--expt-extended-lambda")
            .arg("--use_fast_math")
            .arg("--verbose")
            .arg(header_hash_arg);

        if is_target_msvc {
            builder = builder.arg("-D_USE_MATH_DEFINES");
        } else {
            builder = builder.arg("-Xcompiler").arg("-fPIC");
        }
        builder.build_lib(out_file);
    }

    println!("cargo::rustc-link-search={}", build_dir.display());
    println!("cargo::rustc-link-lib=flashattention");
    println!("cargo::rustc-link-lib=dylib=cudart");
    if !is_target_msvc {
        println!("cargo::rustc-link-lib=dylib=stdc++");
    }
    Ok(())
}
