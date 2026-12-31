"""Evaluate effective weight bandwidth for quantized GEMV measurements.

Input JSONL rows: name, weight_bytes_read, seconds, peak_gbps, device,
quant, rows, cols, batch. Bytes must represent actual weight reads per
invocation (including metadata/padding), not nominal parameter bits.
"""
import argparse
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    a = p.parse_args()
    output = []
    for line in a.measurements.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("weight_bytes_read", "seconds", "peak_gbps", "rows", "cols", "batch"):
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"invalid {key}")
        rate = row["weight_bytes_read"] / row["seconds"] / 1e9
        output.append(dict(row, effective_gbps=rate, fraction_of_peak=rate/row["peak_gbps"]))
    if not output:
        p.error("no measurements")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
