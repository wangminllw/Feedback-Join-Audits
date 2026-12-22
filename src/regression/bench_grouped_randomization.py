"""Compare the grouped private audit LP with the original dense matching LP."""

from argparse import ArgumentParser
import csv
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter

from bench_weighted_budgets import views


def run(dataset, output):
    from grouped_randomization import solve_grouped
    from randomized_audit import payoff, solve

    rng = Random(321780)
    left, right = views(dataset)
    dates = sorted(left)
    scenarios = []
    for (day, other), divisor in product(zip(dates, dates[1:] + dates[:1]), (16, 32, 64)):
        for b in range(divisor):
            eligible = tuple(key for key in range(1, 264) if key % divisor == b)
            a = [left[day].get(key, 0) for key in eligible]
            c = [right[other].get(key, 0) for key in eligible]
            scenarios.append(("taxi", f"{day}-{other}-{divisor}-{b}", a, c))
    for n, levels in product((16, 32, 64, 128), (2, 4, 8, 16)):
        for repeat in range(3):
            a = rng.choices(range(levels), k=n)
            b = rng.choices(range(levels), k=n)
            scenarios.append(("synthetic", f"{n}-{levels}-{repeat}", a, b))
    rows = []
    for label, case, a, b in scenarios:
        t0 = perf_counter()
        _, original = solve(payoff(a, b))
        expanded_ms = 1000 * (perf_counter() - t0)
        t0 = perf_counter()
        p, condensed, payoffs = solve_grouped(a, b)
        grouped_ms = 1000 * (perf_counter() - t0)
        assert abs(original - condensed) <= 1e-6 * max(1, original)
        assert abs(sum(p.values()) - 1) < 1e-8
        deterministic = float(payoffs.max(axis=1).min())
        assert condensed <= deterministic + 1e-6
        rows.append(
            dict(
                source=label,
                case=case,
                keys=len(a),
                left_types=payoffs.shape[0],
                right_types=payoffs.shape[1],
                expanded_ms=expanded_ms,
                grouped_ms=grouped_ms,
                expanded_value=original,
                grouped_value=condensed,
                deterministic_value=deterministic,
            )
        )
    with (output / "grouped-lp-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    summary = {
        group: dict(
            tested=len(items),
            gains=sum(row["grouped_value"] < row["deterministic_value"] - 1e-6 for row in items),
            median_constraint_ratio=median(
                (row["left_types"] * row["right_types"]) / row["keys"] ** 2 for row in items
            ),
            median_expanded_ms=median(row["expanded_ms"] for row in items),
            median_grouped_ms=median(row["grouped_ms"] for row in items),
            faster_cases=sum(row["grouped_ms"] < row["expanded_ms"] for row in items),
        )
        for group in ("taxi", "synthetic")
        for items in [[row for row in rows if row["source"] == group]]
    }
    (output / "grouped-lp-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    run(args.data, Path(__file__).parent)
