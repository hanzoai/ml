import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import native_isa_gemv_roofline as m

class RooflineTests(unittest.TestCase):
    def run_row(self, **overrides):
        row = dict(name="q8", weight_bytes_read=800_000_000, seconds=0.001,
                   peak_gbps=1000, device="test", quant="q8", rows=4, cols=4, batch=1)
        row.update(overrides)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"sample.jsonl"
            p.write_text(json.dumps(row))
            return subprocess.run([sys.executable, m.__file__, str(p)], capture_output=True, text=True)

    def test_bandwidth(self):
        r = self.run_row()
        self.assertEqual(r.returncode, 0, r.stderr)
        result = json.loads(r.stdout)[0]
        self.assertAlmostEqual(result["effective_gbps"], 800)
        self.assertAlmostEqual(result["fraction_of_peak"], 0.8)

    def test_invalid_measurements(self):
        for kwargs in ({"seconds": 0}, {"peak_gbps": -1}, {"weight_bytes_read": float("nan")}):
            with self.subTest(kwargs=kwargs):
                self.assertNotEqual(self.run_row(**kwargs).returncode, 0)
