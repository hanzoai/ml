import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import native_isa_sass_audit as m

class SassAuditTests(unittest.TestCase):
    def test_reject_bad_commit(self):
        r = subprocess.run([sys.executable, m.__file__, "--checkout", ".",
                            "--commit", "bad", "--arch", "SM86", "--nvdisasm", "unused", "file.o"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)

    def test_pinned_clean_checkout_and_failure_propagation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo = root/"repo"
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
            git("init", "-q")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "test")
            verifier = repo/"00-engine/tools/sass-toolchain/sass.py"
            verifier.parent.mkdir(parents=True)
            verifier.write_text("import sys\nraise SystemExit(0 if sys.argv[-1].endswith('good.o') else 1)\n")
            git("add", ".")
            git("commit", "-qm", "test fixture")
            sha = git("rev-parse", "HEAD")
            cmd = [sys.executable, m.__file__, "--checkout", str(repo), "--commit", sha,
                   "--arch", "SM86", "--nvdisasm", "unused"]
            self.assertEqual(subprocess.run(cmd+[str(root/"good.o")], capture_output=True).returncode, 0)
            self.assertNotEqual(subprocess.run(cmd+[str(root/"bad.o")], capture_output=True).returncode, 0)
            (repo/"dirty").write_text("dirty")
            self.assertEqual(subprocess.run(cmd+[str(root/"good.o")], capture_output=True).returncode, 2)
