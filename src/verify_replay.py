"""Check finite games and optionally replay the TPC-H and taxi benchmarks."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

CHECKS = {
    "check_count_gaps": "count-gap-check",
    "check_proof": "proof-check",
    "check_threshold_policy": "threshold-policy-check",
    "check_weighted_audit": "weighted-audit-check",
}
BENCHES = {
    "bench_tpch": "tpch",
    "bench_budget": "budget",
    "bench_taxi_join": "taxi-join",
    "bench_taxi_shared_budget": "taxi-global",
    "bench_weighted_budgets": "weighted-taxi",
    "bench_certificates": "certificate-replay",
    "bench_threeway": "threeway",
    "bench_erased_audits": "erased-audit",
    "bench_grouped_randomization": "grouped-lp",
}
DATA_SHA256 = "32df6f67578fa86c484a6b5ef23a5281992ff085521082340b0f9e5889e9a572"


def compare(ref, new):
    def load(path):
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    expected, replay = load(ref), load(new)
    if len(expected) != len(replay) or not expected:
        raise ValueError(f"{ref.name}: unexpected row count")
    tolerance_only = 0
    for n, (a, b) in enumerate(zip(expected, replay), 2):
        if a.keys() != b.keys():
            raise ValueError(f"{ref.name}: different schema")
        for column, value in a.items():
            if column.endswith(("_ms", "_seconds")) or value == b[column]:
                continue
            if column in ("grouped_value", "expanded_value") and math.isclose(
                float(value), float(b[column]), rel_tol=1e-8, abs_tol=1e-6
            ):
                tolerance_only += 1
                continue
            raise ValueError(f"{ref.name}, line {n}, {column}: expected {value}, got {b[column]}")
    print(
        f"{ref.name}: {len(replay)} rows match excluding timings, "
        f"{tolerance_only} LP cells equal only within tolerance.",
        flush=True,
    )
    return len(replay)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", nargs="?", type=Path)
    ap.add_argument("--finite-only", action="store_true")
    args = ap.parse_args()
    if not args.finite_only:
        if not args.data or not args.data.is_file():
            ap.error("Supply the NYC TLC Parquet path, or --finite-only.")
        args.data = args.data.resolve()
        if hashlib.sha256(args.data.read_bytes()).hexdigest() != DATA_SHA256:
            ap.error("Unexpected NYC TLC file SHA-256.")
    src = Path(__file__).resolve().parent
    reference = src.parent / "data"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    with TemporaryDirectory(prefix="join-audit-") as root:
        work = Path(root)
        # Stage the archived auxiliary benchmarks alongside their shared imports.
        for folder in (src, src / "regression"):
            for script in folder.glob("*.py"):
                shutil.copyfile(script, work / script.name)

        def run(script, *arguments):
            print("Running " + script, flush=True)
            subprocess.run(
                [sys.executable, str(work / f"{script}.py"), *arguments],
                env=env,
                cwd=work,
                check=True,
                stdout=subprocess.DEVNULL,
            )

        for script, stem in CHECKS.items():
            f = f"{stem}.json"
            run(script, str(work / f))
            if json.loads((reference / f).read_text()) != json.loads((work / f).read_text()):
                raise ValueError(f"{f} differs from reference")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from bench_erased_audits import checked_cases; assert checked_cases() == 946",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        print("Finite game summaries and 946 reply-erasure comparisons passed.", flush=True)
        for script, result in [
            ("check_phase", "phase-check.json"),
        ]:
            run(script, str(work / result))
            if json.loads((work / result).read_text()) != json.loads(
                (reference / result).read_text()
            ):
                raise ValueError(result)
        shutil.copyfile(reference / "budget-metrics.csv", work / "budget-metrics.csv")
        run("check_endpoints")
        print(
            "Phase, reductions, figure intervals and SQL cap comparisons passed.",
            flush=True,
        )
        for script in ("check_batches", "batch_scores"):
            subprocess.run(
                [sys.executable, str(work / f"{script}.py")], env=env, cwd=work, check=True
            )
        choice = subprocess.check_output(
            [sys.executable, str(work / "check_choice.py")], cwd=work, env=env
        )
        if json.loads(choice) != json.loads((reference / "choice.json").read_text()):
            raise ValueError("choice.json differs from reference")
        print("Single-choice games matched.", flush=True)
        if args.finite_only:
            return
        total = 0
        for script, stem in BENCHES.items():
            arguments = [] if script in ("bench_tpch", "bench_budget") else [str(args.data)]
            run(script, *arguments)
            f = f"{stem}-metrics.csv"
            total += compare(reference / f, work / f)
        if total != 4420:
            raise ValueError(f"Section 5.1 expects 4,420 rows, got {total}")
        print(f"Benchmark rows compared: {total}.", flush=True)
        run("bench_taxi_threshold", str(args.data))
        f = "taxi-threshold-metrics.csv"
        compare(reference / f, work / f)
        f = "taxi-threshold-summary.json"
        if json.loads((reference / f).read_text()) != json.loads((work / f).read_text()):
            raise ValueError(f"{f} differs from reference")

        run("diagnostic", str(args.data))
        compare(reference / "diagnostic.csv", work / "diagnostic.csv")
        if json.loads((work / "diagnostic.json").read_text()) != json.loads(
            (reference / "diagnostic.json").read_text()
        ):
            raise ValueError("diagnostic.json")
        run(
            "bench_phase",
            str(args.data),
            str(reference / "weighted-taxi-metrics.csv"),
            str(work / "phase-taxi.json"),
        )
        rerun, phase_reference = [
            json.loads((p / "phase-taxi.json").read_text()) for p in (work, reference)
        ]
        for key in (
            "direct_chaining",
            "local_bucket_cap_cells",
            "caps_matching_frozen_width",
            "caps_with_same_realized_endpoints",
        ):
            if rerun[key] != phase_reference[key]:
                raise ValueError(key)
        print("Phase scan matches direct chaining and local widths.", flush=True)
        run("scale_scan", str(args.data))
        compare(reference / "scale-scan.csv", work / "scale-scan.csv")
        print("Benchmark replay complete.", flush=True)


if __name__ == "__main__":
    main()
