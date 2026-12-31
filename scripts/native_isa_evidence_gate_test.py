import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import native_isa_evidence_gate as m

class EvidenceTests(unittest.TestCase):
    def run_evidence(self, **overrides):
        e = dict.fromkeys(("hardware", "isa", "driver", "firmware", "workload", "quant"), "test")
        e.update(dict.fromkeys(("model_sha256", "baseline_sha256", "candidate_sha256",
                   "input_sha256", "parity_report_sha256", "benchmark_report_sha256"), "a"*64))
        e.update(parity_pass=True, regression_pass=True, repetitions=3, baseline_tps=100,
                 candidate_tps=150, baseline_joules_per_token=1, candidate_joules_per_token=0.5,
                 baseline_peak_bytes=100, candidate_peak_bytes=100)
        e.update(overrides)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"evidence.json"
            p.write_text(json.dumps(e))
            return subprocess.run([sys.executable, m.__file__, str(p)], capture_output=True, text=True)

    def test_complete(self):
        r = self.run_evidence()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["throughput_ratio"], 1.5)

    def test_fail_closed(self):
        for kw in ({"parity_pass": False}, {"regression_pass": False}, {"repetitions": 2},
                   {"model_sha256": "bad"}, {"candidate_tps": float("inf")}):
            with self.subTest(kw=kw):
                self.assertEqual(self.run_evidence(**kw).returncode, 2)
