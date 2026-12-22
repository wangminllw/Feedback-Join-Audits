"""Check the DBLP–ACM replay, support scans and residual examples."""

import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive = parser.parse_args().archive.resolve(strict=True)
    if not __debug__:
        parser.error("Enable Python assertions for verification.")
    src = Path(__file__).resolve().parent
    for script in ("check_scans.py", "verify_link.py", "explain_link.py"):
        subprocess.run(
            [sys.executable, str(src / script), str(archive)], cwd=src.parent / "data", check=True
        )
