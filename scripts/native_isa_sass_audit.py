"""Invoke llm.asm's MIT-licensed verifier from an explicitly pinned checkout.

No upstream source is vendored. Obtain llm.asm separately; retain its license
and attribution if code is later incorporated. Only SM86/SM89 supported here.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--arch", choices=["SM86", "SM89"], required=True)
    p.add_argument("--nvdisasm", required=True)
    p.add_argument("objects", type=Path, nargs="+")
    a = p.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", a.commit):
        p.error("provide a full Git commit SHA")
    checkout = a.checkout.resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()
    if git("rev-parse", "HEAD") != a.commit or git("status", "--porcelain", "--untracked-files=all"):
        p.error("upstream checkout must be clean and match pinned commit")
    verifier = checkout / "00-engine/tools/sass-toolchain/sass.py"
    for obj in a.objects:
        subprocess.run([sys.executable, str(verifier), "verify", "--arch", a.arch,
                        "--nvdisasm", a.nvdisasm, str(obj.resolve())], check=True)


if __name__ == "__main__":
    main()
