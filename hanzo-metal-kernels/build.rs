use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::SystemTime;

struct MetalSource {
    stem: &'static str,
    rel_path: &'static str,
}

/// Ordered heaviest-first so worker threads start the slowest compilations immediately.
const METAL_SOURCES: &[MetalSource] = &[
    MetalSource {
        stem: "quantized",
        rel_path: "src/metal_src/quantized.metal",
    },
    MetalSource {
        stem: "scaled_dot_product_attention",
        rel_path: "src/metal_src/scaled_dot_product_attention.metal",
    },
    MetalSource {
        stem: "reduce",
        rel_path: "src/metal_src/reduce.metal",
    },
    MetalSource {
        stem: "mlx_gemm",
        rel_path: "src/metal_src/mlx_gemm.metal",
    },
    MetalSource {
        stem: "mlx_sort",
        rel_path: "src/metal_src/mlx_sort.metal",
    },
    MetalSource {
        stem: "pq2_prefill",
        rel_path: "src/metal_src/pq2_prefill.metal",
    },
    MetalSource {
        stem: "conv",
        rel_path: "src/metal_src/conv.metal",
    },
    MetalSource {
        stem: "gemv",
        rel_path: "src/metal_src/gemv.metal",
    },
    MetalSource {
        stem: "indexing",
        rel_path: "src/metal_src/indexing.metal",
    },
    MetalSource {
        stem: "unary",
        rel_path: "src/metal_src/unary.metal",
    },
    MetalSource {
        stem: "random",
        rel_path: "src/metal_src/random.metal",
    },
    MetalSource {
        stem: "binary",
        rel_path: "src/metal_src/binary.metal",
    },
    MetalSource {
        stem: "backward",
        rel_path: "src/metal_src/backward.metal",
    },
    MetalSource {
        stem: "affine",
        rel_path: "src/metal_src/affine.metal",
    },
    MetalSource {
        stem: "ternary",
        rel_path: "src/metal_src/ternary.metal",
    },
    MetalSource {
        stem: "sort",
        rel_path: "src/metal_src/sort.metal",
    },
    MetalSource {
        stem: "cast",
        rel_path: "src/metal_src/cast.metal",
    },
    MetalSource {
        stem: "optim",
        rel_path: "src/metal_src/optim.metal",
    },
    MetalSource {
        stem: "fill",
        rel_path: "src/metal_src/fill.metal",
    },
];

#[derive(Clone, Copy, Debug)]
enum Platform {
    MacOS,
    Ios,
    TvOS,
}

fn is_simulator() -> bool {
    env::var("TARGET").is_ok_and(|t| t.ends_with("-sim"))
}

impl Platform {
    fn from_target_os() -> Option<Self> {
        let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| env::consts::OS.to_string());
        match os.as_str() {
            "macos" => Some(Self::MacOS),
            "ios" => Some(Self::Ios),
            "tvos" => Some(Self::TvOS),
            _ => None,
        }
    }

    fn sdk(self) -> &'static str {
        match self {
            Self::MacOS => "macosx",
            Self::Ios if is_simulator() => "iphonesimulator",
            Self::Ios => "iphoneos",
            Self::TvOS if is_simulator() => "appletvsimulator",
            Self::TvOS => "appletvos",
        }
    }

    fn min_os(self) -> &'static str {
        match self {
            Self::MacOS => "-mmacosx-version-min=14.0",
            Self::Ios if is_simulator() => "-mios-simulator-version-min=18.0",
            Self::Ios => "-mios-version-min=18.0",
            Self::TvOS if is_simulator() => "-mtvos-simulator-version-min=18.0",
            Self::TvOS => "-mtvos-version-min=18.0",
        }
    }

    fn metal_std(self) -> &'static str {
        "metal3.1"
    }
}

enum MetalToolchain {
    Xcrun {
        sdk: &'static str,
        version: String,
    },
    Direct {
        metal_bin: PathBuf,
        sysroot: Option<PathBuf>,
        version: String,
    },
}

impl MetalToolchain {
    fn command(&self) -> Command {
        match self {
            Self::Xcrun { sdk, .. } => {
                let mut cmd = Command::new("xcrun");
                cmd.arg("--sdk").arg(sdk).arg("metal");
                cmd
            }
            Self::Direct {
                metal_bin, sysroot, ..
            } => {
                let mut cmd = Command::new(metal_bin);
                if let Some(root) = sysroot {
                    cmd.arg("-isysroot").arg(root);
                }
                cmd
            }
        }
    }

    fn fingerprint(&self, platform: Platform) -> String {
        match self {
            Self::Xcrun { sdk, version } => {
                format!(
                    "xcrun:{sdk}:{}:{}:{version}",
                    platform.metal_std(),
                    platform.min_os()
                )
            }
            Self::Direct {
                metal_bin,
                sysroot,
                version,
            } => {
                let root = sysroot
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                format!(
                    "direct:{}:{root}:{}:{}:{version}",
                    metal_bin.display(),
                    platform.metal_std(),
                    platform.min_os()
                )
            }
        }
    }
}

fn resolve_sdk_path(sdk: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun")
        .args(["--sdk", sdk, "--show-sdk-path"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let trimmed = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let path = PathBuf::from(trimmed);
    path.is_dir().then_some(path)
}

fn parse_version_key(name: &str) -> Vec<u32> {
    name.split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u32>().ok())
        .collect()
}

fn probe_direct_metal(bin: &Path) -> Option<String> {
    if !bin.is_file() {
        return None;
    }
    let out = Command::new(bin).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let ver = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    Some(ver)
}

fn find_mounted_metal_toolchain() -> Option<(PathBuf, String)> {
    let mut candidates: Vec<(Vec<u32>, PathBuf)> = Vec::new();

    let cryptex_dir = Path::new("/private/var/run/com.apple.security.cryptexd/mnt");
    if let Ok(entries) = std::fs::read_dir(cryptex_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("com.apple.MobileAsset.MetalToolchain-") {
                let bin = entry.path().join("Metal.xctoolchain/usr/bin/metal");
                if bin.is_file() {
                    candidates.push((parse_version_key(&name), bin));
                }
            }
        }
    }

    let local_toolchains = Path::new("/Library/Developer/Toolchains");
    if let Ok(entries) = std::fs::read_dir(local_toolchains) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let bin = entry.path().join("usr/bin/metal");
            if bin.is_file() {
                candidates.push((parse_version_key(&name), bin));
            }
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    candidates
        .into_iter()
        .find_map(|(_, bin)| probe_direct_metal(&bin).map(|ver| (bin, ver)))
}

fn resolve_metal_toolchain(platform: Platform) -> Result<MetalToolchain, String> {
    let sdk = platform.sdk();

    if let Ok(custom) = env::var("METAL_COMPILER") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let bin = PathBuf::from(trimmed);
            if let Some(version) = probe_direct_metal(&bin) {
                return Ok(MetalToolchain::Direct {
                    metal_bin: bin,
                    sysroot: resolve_sdk_path(sdk),
                    version,
                });
            }
            return Err(format!(
                "METAL_COMPILER={trimmed} is not executable or failed `--version`"
            ));
        }
    }

    let xcrun_probe = Command::new("xcrun")
        .args(["--sdk", sdk, "metal", "--version"])
        .output();
    match xcrun_probe {
        Ok(out) if out.status.success() => {
            let version = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            Ok(MetalToolchain::Xcrun { sdk, version })
        }
        Ok(out) => {
            if let Some((metal_bin, version)) = find_mounted_metal_toolchain() {
                return Ok(MetalToolchain::Direct {
                    metal_bin,
                    sysroot: resolve_sdk_path(sdk),
                    version,
                });
            }
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(format!(
                "Metal compiler unavailable (`xcrun --sdk {sdk} metal` failed: {stderr}). \
                 Run `xcodebuild -downloadComponent MetalToolchain`, set METAL_COMPILER=/path/to/metal, \
                 or set METAL_PRECOMPILE=0 to compile Metal shaders at runtime."
            ))
        }
        Err(e) => {
            if let Some((metal_bin, version)) = find_mounted_metal_toolchain() {
                return Ok(MetalToolchain::Direct {
                    metal_bin,
                    sysroot: resolve_sdk_path(sdk),
                    version,
                });
            }
            Err(format!(
                "Failed to execute `xcrun`: {e}. Set METAL_COMPILER=/path/to/metal or METAL_PRECOMPILE=0."
            ))
        }
    }
}

fn write_empty_stubs(metallib_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(metallib_dir)
        .map_err(|e| format!("Failed to create {}: {e}", metallib_dir.display()))?;
    for src in METAL_SOURCES {
        let path = metallib_dir.join(format!("{}.metallib", src.stem));
        std::fs::write(&path, [])
            .map_err(|e| format!("Failed to write stub {}: {e}", path.display()))?;
    }
    let _ = std::fs::remove_file(metallib_dir.join(".fingerprint"));
    Ok(())
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

fn is_up_to_date(
    src_path: &Path,
    build_rs_mtime: Option<SystemTime>,
    metallib_path: &Path,
) -> bool {
    let Ok(meta) = std::fs::metadata(metallib_path) else {
        return false;
    };
    if meta.len() == 0 {
        return false;
    }
    let Ok(out_mtime) = meta.modified() else {
        return false;
    };
    let Some(src_mtime) = file_mtime(src_path) else {
        return false;
    };
    if out_mtime < src_mtime {
        return false;
    }
    if let Some(bm) = build_rs_mtime {
        if out_mtime < bm {
            return false;
        }
    }
    true
}

fn compile_one(
    toolchain: &MetalToolchain,
    platform: Platform,
    src_path: &Path,
    metallib_dir: &Path,
    stem: &str,
) -> Result<(), String> {
    let air_path = metallib_dir.join(format!("{stem}.air"));
    let tmp_path = metallib_dir.join(format!("{stem}.metallib.tmp"));
    let final_path = metallib_dir.join(format!("{stem}.metallib"));

    let mut compile_cmd = toolchain.command();
    compile_cmd
        .arg(format!("-std={}", platform.metal_std()))
        .arg(platform.min_os())
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-O3")
        .arg("-c")
        .arg("-w")
        .arg(src_path)
        .arg("-o")
        .arg(&air_path);

    let compile_out = compile_cmd
        .output()
        .map_err(|e| format!("Failed to invoke metal compiler for {stem}: {e}"))?;
    if !compile_out.status.success() {
        let stderr = String::from_utf8_lossy(&compile_out.stderr);
        return Err(format!(
            "Compiling {}.metal -> .air failed ({}):\n{stderr}",
            stem, compile_out.status
        ));
    }

    let mut link_cmd = toolchain.command();
    link_cmd
        .arg(format!("-std={}", platform.metal_std()))
        .arg(platform.min_os())
        .arg(&air_path)
        .arg("-o")
        .arg(&tmp_path);

    let link_out = link_cmd
        .output()
        .map_err(|e| format!("Failed to invoke metal linker for {stem}: {e}"))?;
    let _ = std::fs::remove_file(&air_path);

    if !link_out.status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        let stderr = String::from_utf8_lossy(&link_out.stderr);
        return Err(format!(
            "Linking {stem}.air -> {stem}.metallib failed ({}):\n{stderr}",
            link_out.status
        ));
    }

    let meta = std::fs::metadata(&tmp_path).map_err(|e| {
        format!(
            "Precompiled metallib missing at {}: {e}",
            tmp_path.display()
        )
    })?;
    if meta.len() == 0 {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "Precompiled metallib at {} is unexpectedly empty",
            tmp_path.display()
        ));
    }

    std::fs::rename(&tmp_path, &final_path).map_err(|e| {
        format!(
            "Failed to move {} -> {}: {e}",
            tmp_path.display(),
            final_path.display()
        )
    })
}

fn compile_all() -> Result<(), String> {
    for src in METAL_SOURCES {
        println!("cargo:rerun-if-changed={}", src.rel_path);
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=METAL_PRECOMPILE");
    println!("cargo:rerun-if-env-changed=METAL_COMPILER");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");

    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|_| "OUT_DIR not set")?);
    let metallib_dir = out_dir.join("metallib");

    let skip_precompile = env::var("METAL_PRECOMPILE")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    if skip_precompile {
        return write_empty_stubs(&metallib_dir);
    }

    let Some(platform) = Platform::from_target_os() else {
        return write_empty_stubs(&metallib_dir);
    };

    std::fs::create_dir_all(&metallib_dir)
        .map_err(|e| format!("Failed to create {}: {e}", metallib_dir.display()))?;

    let toolchain = resolve_metal_toolchain(platform)?;
    let current_dir = env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;
    let build_rs_mtime = file_mtime(&current_dir.join("build.rs"));

    let fingerprint = toolchain.fingerprint(platform);
    let fp_path = metallib_dir.join(".fingerprint");
    let fingerprint_matches = std::fs::read_to_string(&fp_path)
        .ok()
        .is_some_and(|existing| existing == fingerprint);

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(METAL_SOURCES.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if first_err.lock().unwrap().is_some() {
                    return;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                let Some(src) = METAL_SOURCES.get(idx) else {
                    return;
                };
                let src_path = current_dir.join(src.rel_path);
                let final_path = metallib_dir.join(format!("{}.metallib", src.stem));
                if fingerprint_matches && is_up_to_date(&src_path, build_rs_mtime, &final_path) {
                    continue;
                }
                if let Err(err) =
                    compile_one(&toolchain, platform, &src_path, &metallib_dir, src.stem)
                {
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    return;
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }

    for src in METAL_SOURCES {
        let path = metallib_dir.join(format!("{}.metallib", src.stem));
        let meta = std::fs::metadata(&path)
            .map_err(|e| format!("Missing precompiled metallib {}: {e}", path.display()))?;
        if meta.len() == 0 {
            return Err(format!("Precompiled metallib {} is empty", path.display()));
        }
    }

    std::fs::write(&fp_path, fingerprint)
        .map_err(|e| format!("Failed to write {}: {e}", fp_path.display()))?;

    Ok(())
}

fn main() {
    if let Err(err) = compile_all() {
        panic!("hanzo-metal-kernels Metal precompilation failed: {err}");
    }
}
