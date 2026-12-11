import unittest
from unittest.mock import patch
from ml_research_executor import _run_cargo_test_ab, _run_bitcos_stage
from pathlib import Path
import tempfile

class EvidenceIntegrityTests(unittest.TestCase):
    def test_unqualified_ab_rejected(self):
        with patch("ml_research_executor.subprocess.run") as run:
            result = _run_cargo_test_ab("cargo", {"trial_id":"t","objective_id":"fwht"}, "fwht", "fwht", [])
            self.assertEqual(result["status"], "failed")
            run.assert_not_called()

    def test_stale_bitcos_report_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"bitcos_report.json").touch()
            with patch("ml_research_executor.subprocess.run") as run:
                result = _run_bitcos_stage("cargo", {"trial_id":"t","objective_id":"bitcos"}, root)
                self.assertEqual(result["status"], "failed")
                run.assert_not_called()

if __name__ == "__main__":
    unittest.main()
