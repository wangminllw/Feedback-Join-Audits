"""An equijoin audit on real skewed trip-zone degree distributions."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median
import sys

from bench_tpch import styles
from join_audit import audit, extreme_weights, folded_width, observed_interval


def run(path):
    import duckdb

    layers = ["PULocationID", "DOLocationID"]
    with duckdb.connect() as con:
        projection = []
        for field in layers:
            projection.append(
                con.execute(
                    f"""
                SELECT CAST(tpep_pickup_datetime AS DATE), {field} AS zone, COUNT(*)
                FROM read_parquet(?)
                WHERE CAST(tpep_pickup_datetime AS DATE) IN
                        (DATE '2023-01-03', DATE '2023-01-07', DATE '2023-01-16', DATE '2023-01-29')
                  AND {field} BETWEEN 1 AND 263
                GROUP BY ALL ORDER BY 1,2
            """,
                    [str(path)],
                ).fetchall()
            )
    pickup, dropoff = [
        {str(date): dict((k, n) for d, k, n in source if d == date) for date, _, _ in source}
        for source in projection
    ]
    cases = sorted(pickup)
    rows = []
    rng = Random(32398)
    for (date, following), buckets, q in product(
        zip(cases, cases[1:] + cases[:1]), (4, 8, 16, 32), (0.1, 0.25, 0.5)
    ):
        modes = defaultdict(lambda: [0, 0, 0, 0])
        truth = sum(pickup[date].get(k, 0) * dropoff[following].get(k, 0) for k in range(1, 264))
        for shard in range(buckets):
            keys = [k for k in range(1, 264) if k % buckets == shard]
            left = {k: pickup[date].get(k, 0) for k in keys}
            right = {k: dropoff[following].get(k, 0) for k in keys}
            catalog = tuple(right.values())
            budget = int(len(keys) * q)
            policy = audit(left, catalog, budget)
            weights = extreme_weights(catalog, len(keys) - budget)
            for method, asks in styles(left, budget, policy.inspected, rng).items():
                lower, upper = observed_interval(left, catalog, {k: right[k] for k in asks})
                left_rest = sorted(value for k, value in left.items() if k not in asks)
                w = folded_width(left_rest, weights)
                assert w >= policy.worst_width and upper - lower <= w
                totals = modes[method]
                for slot, v in enumerate((lower, upper, w, budget)):
                    totals[slot] += v
        for method, (lower, upper, worst, spent) in modes.items():
            assert lower <= truth <= upper
            rows.append(
                dict(
                    pickup_date=date,
                    dropoff_date=following,
                    buckets=buckets,
                    fraction=q,
                    method=method,
                    lower=lower,
                    upper=upper,
                    worst=worst,
                    truth=truth,
                    observed_width=upper - lower,
                    audits=spent,
                )
            )
    optimal = {
        (r["pickup_date"], r["buckets"], r["fraction"]): r for r in rows if r["method"] == "minimax"
    }
    reductions = {}
    for method in ("largest_left", "smallest_left", "largest_median_deviation", "uniform_random"):
        paired = [
            (r, optimal[(r["pickup_date"], r["buckets"], r["fraction"])])
            for r in rows
            if r["method"] == method
        ]
        reductions[method] = dict(
            strictly_smaller_worst=sum(r["worst"] > o["worst"] for r, o in paired),
            median_worst_width_reduction=median(
                (r["worst"] - o["worst"]) / max(1, r["worst"]) for r, o in paired
            ),
            strictly_smaller_realized=sum(
                r["observed_width"] > o["observed_width"] for r, o in paired
            ),
        )
    summary = dict(
        seed=32398,
        matched_configs=len(optimal),
        matched_comparisons=reductions,
        data_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    output = Path(__file__).parent
    with (output / "taxi-join-metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "taxi-join-summary.json").write_text(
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
    run(args.data)
