"""Compare the round frontier and observed read counts with the reference tables."""

import argparse
import sys
import tempfile
import shutil
import subprocess
from pathlib import Path

src = Path(__file__).resolve().parent
reference = src.parent / "data"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("taxi", type=Path)
path = parser.parse_args().taxi.resolve(strict=True)
if not __debug__:
    parser.error("Enable Python assertions for verification.")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    shutil.copy(reference / "taxi-threshold-metrics.csv", root)
    for script, out in [
        ("frontier", "frontier.csv"),
        ("replay_rounds", "actual.csv"),
        ("split", "split.csv"),
        ("audit_rounds", "rounds.json"),
        ("compare_split", "split.json"),
    ]:
        args = [sys.executable, str(src / (script + ".py"))]
        if out.endswith(".csv"):
            subprocess.run(args + [str(path), out], cwd=root, check=True)
        else:
            (root / out).write_bytes(
                subprocess.check_output(
                    args + ["." if script == "audit_rounds" else "split.csv"], cwd=root
                )
            )
        assert (root / out).read_text() == (reference / out).read_text(), out
        print(out, "exact match", flush=True)
    subprocess.run([sys.executable, str(src / "check_split.py"), str(path)], cwd=root, check=True)
