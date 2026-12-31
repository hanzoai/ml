"""Validate candidate evidence before ingestion into the existing research ledger.

This is an evidence completeness gate, not an attestation or ledger writer.
"""
import argparse
import json
import math
from pathlib import Path
import re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    a = p.parse_args()
    e = json.loads(a.evidence.read_text())
    for key in ("hardware", "isa", "driver", "firmware", "workload", "quant"):
        if not isinstance(e.get(key), str) or not e[key].strip():
            p.error(f"missing {key}")
    for key in ("model_sha256", "baseline_sha256", "candidate_sha256", "input_sha256",
                "parity_report_sha256", "benchmark_report_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", str(e.get(key, ""))):
            p.error(f"invalid {key}")
    if e.get("parity_pass") is not True or e.get("regression_pass") is not True:
        p.error("correctness qualification failed")
    for key in ("baseline_tps", "candidate_tps", "baseline_joules_per_token",
                "candidate_joules_per_token", "baseline_peak_bytes", "candidate_peak_bytes"):
        if not isinstance(e.get(key), (int, float)) or not math.isfinite(e[key]) or e[key] <= 0:
            p.error(f"missing or invalid {key}")
    if not isinstance(e.get("repetitions"), int) or e["repetitions"] < 3:
        p.error("at least three repetitions required")
    print(json.dumps({"evidence_complete": True,
                      "throughput_ratio": e["candidate_tps"]/e["baseline_tps"],
                      "energy_ratio": e["candidate_joules_per_token"]/e["baseline_joules_per_token"],
                      "memory_ratio": e["candidate_peak_bytes"]/e["baseline_peak_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
