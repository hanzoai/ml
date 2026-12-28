//! Offline native HIP (ROCm) DSL kernel generator & drift checker.
//!
//! Uses `hanzo_kernel::offline_hip` (`cubecl-cpp` `HipDialect<WmmaIntrinsicCompiler>`) to lower
//! DSL `#[kernel]` sources to canonical `.hip` artifacts without requiring a local AMD GPU.
//!
//! Usage:
//!   cargo run --release --bin kernel-gen-offline -- --target rocm --out ../hanzo-ml/src/rocm/dsl
//!   cargo run --release --bin kernel-gen-offline -- --target rocm --check ../hanzo-ml/src/rocm/dsl

use cubecl_cpp::hip::arch::AMDArchitecture;
use hanzo_kernel::offline_hip::{
    lower_qsa_gather_paged_kv_hip, lower_qsa_index_score_hip, lower_qsa_sparse_prefill_hip,
};
use std::path::{Path, PathBuf};

fn usage() -> ! {
    eprintln!(
        "usage: kernel-gen-offline --target rocm (--out DIR | --check DIR) [--only ARTIFACT] [--verify-parity DIR]"
    );
    std::process::exit(2);
}

fn write_or_check(dir: &Path, check: bool, items: &[(&str, String)]) -> bool {
    let mut ok = true;
    for (stem, raw_src) in items {
        let src = raw_src.replace("\r\n", "\n");
        let path = dir.join(format!("{stem}.hip"));
        if check {
            match std::fs::read_to_string(&path) {
                Ok(cur) if cur.replace("\r\n", "\n") == src => {
                    eprintln!("ok     {}", path.display());
                }
                Ok(cur) => {
                    let cur = cur.replace("\r\n", "\n");
                    ok = false;
                    let first = cur
                        .lines()
                        .zip(src.lines())
                        .position(|(a, b)| a != b)
                        .unwrap_or(cur.lines().count().min(src.lines().count()));
                    eprintln!(
                        "DRIFT  {} (first differing line {}; committed {} lines, generated {} lines)",
                        path.display(),
                        first + 1,
                        cur.lines().count(),
                        src.lines().count()
                    );
                }
                Err(e) => {
                    ok = false;
                    eprintln!("MISSING {}: {e}", path.display());
                }
            }
        } else {
            std::fs::create_dir_all(dir).expect("create out dir");
            std::fs::write(&path, &src).expect("write artifact");
            eprintln!("wrote  {}", path.display());
        }
    }
    ok
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut target = None;
    let mut dir: Option<(PathBuf, bool)> = None;
    let mut only: Option<String> = None;
    let mut verify_dir: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--target" => target = it.next().cloned(),
            "--out" => dir = it.next().map(|d| (PathBuf::from(d), false)),
            "--check" => dir = it.next().map(|d| (PathBuf::from(d), true)),
            "--only" => only = it.next().cloned(),
            "--verify-parity" => verify_dir = it.next().map(PathBuf::from),
            _ => usage(),
        }
    }
    if target.as_deref() != Some("rocm") {
        usage();
    }

    let arch = &AMDArchitecture::GFX12;

    if let Some(vdir) = verify_dir {
        let parity_items = vec![
            (
                "qsa_index_score_f32",
                lower_qsa_index_score_hip::<f32>(arch).expect("lower qsa_index_score_f32"),
            ),
            (
                "qsa_index_score_f16",
                lower_qsa_index_score_hip::<half::f16>(arch).expect("lower qsa_index_score_f16"),
            ),
            (
                "qsa_index_score_bf16",
                lower_qsa_index_score_hip::<half::bf16>(arch).expect("lower qsa_index_score_bf16"),
            ),
            (
                "qsa_gather_paged_kv_f32",
                lower_qsa_gather_paged_kv_hip::<f32>(arch).expect("lower qsa_gather_paged_kv_f32"),
            ),
            (
                "qsa_gather_paged_kv_f16",
                lower_qsa_gather_paged_kv_hip::<half::f16>(arch)
                    .expect("lower qsa_gather_paged_kv_f16"),
            ),
            (
                "qsa_gather_paged_kv_bf16",
                lower_qsa_gather_paged_kv_hip::<half::bf16>(arch)
                    .expect("lower qsa_gather_paged_kv_bf16"),
            ),
        ];
        if !write_or_check(&vdir, true, &parity_items) {
            eprintln!("offline HIP parity check FAILED against committed artifacts");
            std::process::exit(1);
        }
        eprintln!(
            "ALL 6 offline HIP parity checks matched committed HipRuntime artifacts BYTE-FOR-BYTE!"
        );
    }

    if let Some((out_dir, check)) = dir {
        let mut items = vec![
            (
                "qsa_sparse_prefill_f32",
                lower_qsa_sparse_prefill_hip::<f32>(arch).expect("lower qsa_sparse_prefill_f32"),
            ),
            (
                "qsa_sparse_prefill_f16",
                lower_qsa_sparse_prefill_hip::<half::f16>(arch)
                    .expect("lower qsa_sparse_prefill_f16"),
            ),
            (
                "qsa_sparse_prefill_bf16",
                lower_qsa_sparse_prefill_hip::<half::bf16>(arch)
                    .expect("lower qsa_sparse_prefill_bf16"),
            ),
        ];
        if let Some(ref filter) = only {
            items.retain(|(name, _)| *name == filter.as_str());
            if items.is_empty() {
                eprintln!("unknown artifact: {filter}");
                std::process::exit(2);
            }
        }
        if !write_or_check(&out_dir, check, &items) {
            std::process::exit(1);
        }
    }
}
