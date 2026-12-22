"""Matched timing on all four date pairs, using one designated bucket per layout."""

from pathlib import Path
import sys
import csv
import hashlib
import statistics
from time import perf_counter_ns
from bench_weighted_budgets import views
from weighted_audit import weighted_plans
from phase_audit import weighted_phase_plans


def run(taxi):
    if (
        hashlib.sha256(taxi.read_bytes()).hexdigest()
        != "32df6f67578fa86c484a6b5ef23a5281992ff085521082340b0f9e5889e9a572"
    ):
        raise ValueError("Unexpected January 2023 input")
    left, right = views(taxi)
    days = sorted(left)
    records = []
    for d in (32, 16, 8, 4):
        keys = tuple(range(d, 264, d))
        prices = {i: 1 + (37 * i + 11) % 5 for i in keys}
        cap = sum(prices.values()) // 4
        for ix, (x, y) in enumerate(zip(days, days[1:] + days[:1])):
            a = {i: left[x].get(i, 0) for i in keys}
            b = tuple(sorted(right[y].get(i, 0) for i in keys))
            methods = [("ref", weighted_plans), ("phase", weighted_phase_plans)]
            for repeat in range(-1, 3):
                scores = []
                row = dict(day=x, other=y, divisor=d, bucket=0, n=len(a), cap=cap, repeat=repeat)
                for name, solver in methods if (repeat + ix) % 2 else methods[::-1]:
                    t = perf_counter_ns()
                    result = solver(a, b, prices, cap)
                    row[name + "_ms"] = (perf_counter_ns() - t) / 1e6
                    scores.append([s.worst_width for s in result])
                    del result
                assert scores[0] == scores[1]
                row["width"] = scores[0][-1]
                if repeat >= 0:
                    records.append(row)
        print(
            len(keys),
            cap,
            *(
                statistics.median(
                    statistics.median(
                        e[k] for e in records if e["day"] == day and e["divisor"] == d
                    )
                    for day in days
                )
                for k in ("ref_ms", "phase_ms")
            ),
            flush=True,
        )
    with Path(__file__).with_name("scale-scan.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
