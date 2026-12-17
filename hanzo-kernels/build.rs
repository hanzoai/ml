use std::env;
use std::path::PathBuf;

const CUTILE_FEATURE: &str = "CARGO_FEATURE_CUTILE";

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

    // Build for PTX (only the standalone kernels above).
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("ptx.rs");
    let mut builder = bindgen_cuda::Builder::default()
        .kernel_paths(ptx_kernels)
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3")
        .arg("--use_fast_math");
    println!("cargo::warning={builder:?}");
    let bindings = builder.build_ptx().unwrap();
    bindings.write(&ptx_path).unwrap();

    // Build for FFI binding (must use custom bindgen_cuda, which supports simutanously build PTX and lib)
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut is_target_msvc = false;
    if let Ok(target) = std::env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
            builder = builder.arg("-D_USE_MATH_DEFINES");
        }
    }

    if !is_target_msvc {
        builder = builder.arg("-Xcompiler").arg("-fPIC");
    }

    let compute_cap = builder.get_compute_cap().unwrap_or(80);
    let builder = builder.kernel_paths(static_kernels);
    println!("cargo::warning={builder:?}");
    builder.build_lib(out_dir.join("libmoe.a"));

    // Build native Blackwell SM120a/SM121a packed PQ2_0 / PTQ1_0 -> FP4 Tensor Core MMA unit.
    // On Blackwell (cc >= 120, CUDA >= 12.8), emits hardware `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`
    // SASS directly over packed 2.125/1.75 bpw weights; on older GPUs compiles a lightweight stub.
    build_blackwell_ternary_fp4(&out_dir, compute_cap, is_target_msvc);

    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    println!("cargo:rustc-link-lib=static=blackwell_ternary_fp4");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !is_target_msvc {
        println!("cargo:rustc-link-lib=stdc++");
    }
}

fn find_nvcc() -> PathBuf {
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

fn nvcc_supports_blackwell_fp4(nvcc: &PathBuf) -> bool {
    let Ok(out) = std::process::Command::new(nvcc).arg("--version").output() else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // Look for "release XX.Y"
    for line in text.lines() {
        if let Some(idx) = line.find("release ") {
            let rest = &line[idx + "release ".len()..];
            let ver = rest.split([',', ' ']).next().unwrap_or("");
            let mut parts = ver.split('.');
            if let (Some(maj), Some(min)) = (
                parts.next().and_then(|s| s.parse::<u32>().ok()),
                parts.next().and_then(|s| s.parse::<u32>().ok()),
            ) {
                return maj > 12 || (maj == 12 && min >= 8);
            }
        }
    }
    false
}

fn build_blackwell_ternary_fp4(out_dir: &PathBuf, compute_cap: usize, is_target_msvc: bool) {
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
    let nvcc = find_nvcc();
    let enable_fp4 = compute_cap >= 120 && nvcc_supports_blackwell_fp4(&nvcc);

    let mut cmd = std::process::Command::new(&nvcc);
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
        match compute_cap {
            121 => {
                cmd.arg("-gencode=arch=compute_121a,code=sm_121a");
            }
            120 => {
                cmd.arg("-gencode=arch=compute_120a,code=sm_120a");
            }
            _ => {
                cmd.arg("-gencode=arch=compute_120a,code=sm_120a")
                    .arg("-gencode=arch=compute_120a,code=compute_120a");
            }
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
        "nvcc failed compiling {} (compute_cap={compute_cap}, enable_fp4={enable_fp4})",
        src.display()
    );

    if is_target_msvc {
        let status = std::process::Command::new("lib.exe")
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
        let status = std::process::Command::new("ar")
            .arg("crs")
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("Failed to run ar");
        assert!(status.success(), "ar failed archiving {}", lib.display());
    }
}
