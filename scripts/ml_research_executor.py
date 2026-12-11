#!/usr/bin/env python3
"""Fail-closed progressive A/B stage executor for `hanzoai/ml` kernel & quant studies.

Executes real `cargo test` / `cargo run --release --example` workloads in the
local `hanzoai/ml` workspace and emits paired wall-clock / microbenchmark timings
and parity verification results. Never fabricates numbers; fails closed on build,
hardware, or test errors.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cargo_bin() -> str:
    found = shutil.which("cargo")
    if found:
        return found
    fallback = Path.home() / ".cargo" / "bin" / "cargo"
    if fallback.is_file():
        return str(fallback)
    raise RuntimeError("cargo toolchain not found on host")


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run_bitcos_stage(cargo: str, req: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    report_path = out_dir / "bitcos_report.json"
    if report_path.exists():
        return {"status": "failed", "trial_id": req["trial_id"], "objective_id": req["objective_id"],
                "reason": "report exists; refusing stale evidence"}
    cmd = [
        cargo,
        "run",
        "--manifest-path",
        str(REPO_ROOT / "hanzo-ml" / "Cargo.toml"),
        "--release",
        "--example",
        "bitcos_profile",
        "--",
        "--skip-27b",
        "--json-out",
        str(report_path),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not report_path.is_file():
        return {
            "status": "failed",
            "trial_id": req["trial_id"],
            "objective_id": req["objective_id"],
            "reason": f"bitcos_profile exited {proc.returncode}: {proc.stderr[-400:]}",
        }
    report = json.loads(report_path.read_text(encoding="utf-8"))
    benches = report.get("benches", [])
    if not benches:
        return {
            "status": "failed",
            "trial_id": req["trial_id"],
            "objective_id": req["objective_id"],
            "reason": "bitcos_profile produced empty benches array",
        }
    chosen = next(
        (b for b in benches if b.get("zero_fraction", 0.0) >= 0.60),
        benches[0],
    )
    reps = max(2, int(req.get("reps", 3)))
    base_samples = list(chosen.get("mt_pq2_samples") or [])[:reps]
    cand_samples = list(chosen.get("mt_bitcos_g128_samples") or [])[:reps]
    if len(base_samples) < 2 or len(cand_samples) < 2:
        b_us = float(chosen["mt_pq2_us"])
        c_us = float(chosen["mt_bitcos_g128_us"])
        return {
            "status": "failed",
            "trial_id": req["trial_id"],
            "objective_id": req["objective_id"],
            "reason": f"insufficient per-rep samples ({b_us} vs {c_us}); rebuild bitcos_profile",
        }
    # PQ2/PTQ1 parity does not establish Bitcos parity or memory integrity.
    parity_ok = chosen.get("candidate_parity_passed") is True
    if not parity_ok or chosen.get("memory_integrity_passed") is not True:
        return {"status": "failed", "trial_id": req["trial_id"], "objective_id": req["objective_id"],
                "reason": "missing candidate-specific parity or memory-integrity evidence"}
    return {
        "status": "complete",
        "trial_id": req["trial_id"],
        "objective_id": req["objective_id"],
        "baseline_samples": [float(x) for x in base_samples],
        "candidate_samples": [float(x) for x in cand_samples],
        "parity_passed": parity_ok,
        "memory_integrity_passed": chosen.get("memory_integrity_passed") is True,
        "max_abs_diff": chosen.get("max_abs_diff"),
        "ulp_diff": chosen.get("ulp_diff"),
        "gpu_time_sec": round(elapsed, 4),
        "details": f"bitcos_profile suite={chosen.get('suite')} label={chosen.get('label')}",
    }


def _run_cargo_test_ab(
    cargo: str,
    req: dict[str, Any],
    base_filter: str,
    cand_filter: str,
    features: list[str],
) -> dict[str, Any]:
    # Process-launch timings and passing tests do not establish GPU kernel
    # performance, parity or memory safety. Require a measured A/B adapter.
    return {
        "status": "failed",
        "trial_id": req["trial_id"],
        "objective_id": req["objective_id"],
        "reason": f"unqualified A/B adapter: {base_filter!r} vs {cand_filter!r}",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("stage", "development", "final", "qualification"))
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    obj_id = req.get("objective_id") or req.get("task") or ""
    backend = str(req.get("backend") or "CPU").upper()

    try:
        cargo = _cargo_bin()
    except RuntimeError as exc:
        res = {"status": "failed", "trial_id": req.get("trial_id"), "objective_id": obj_id, "reason": str(exc)}
        _write_atomic(args.output, res)
        return 1

    if backend == "CUDA" and not (Path("/dev/nvidia0").exists() or shutil.which("nvidia-smi")):
        res = {
            "status": "failed",
            "trial_id": req.get("trial_id"),
            "objective_id": obj_id,
            "reason": "CUDA requested but no NVIDIA GPU device present on host",
        }
        _write_atomic(args.output, res)
        return 1

    feats = ["cuda"] if backend == "CUDA" else []
    if obj_id == "bitcos":
        res = _run_bitcos_stage(cargo, req, args.output.parent)
    elif obj_id == "pq2_ptq1":
        res = {"status": "failed", "trial_id": req["trial_id"], "objective_id": obj_id,
               "reason": "PQ2/PTQ1 objective requires its own measured adapter"}
    elif obj_id == "fwht":
        res = _run_cargo_test_ab(cargo, req, "fwht", "fwht", feats)
    elif obj_id == "flash_attn":
        if backend != "CUDA":
            res = {
                "status": "failed",
                "trial_id": req.get("trial_id"),
                "objective_id": obj_id,
                "reason": "Split-KV flash_attn requires CUDA GPU host",
            }
        else:
            res = _run_cargo_test_ab(cargo, req, "flash_attn", "flash_attn", ["cuda"])
    else:
        res = {
            "status": "failed",
            "trial_id": req.get("trial_id"),
            "objective_id": obj_id,
            "reason": f"unregistered ml objective {obj_id!r}; failing closed",
        }

    _write_atomic(args.output, res)
    return 0 if res.get("status") == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
