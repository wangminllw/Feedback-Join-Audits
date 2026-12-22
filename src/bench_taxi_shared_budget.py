"""Compare exact global quotas for both minimax and largest-left controls."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

from bench_budget import allocate_all
from join_audit import largest_options, observed_interval, policies


def evaluate(db, data):
    projection = []
    for name in ("PULocationID", "DOLocationID"):
        rows = db.execute(
            f"""
            SELECT CAST(tpep_pickup_datetime AS DATE), {name}, COUNT(*)
            FROM read_parquet(?)
            WHERE CAST(tpep_pickup_datetime AS DATE) IN
                 (DATE '2023-01-03',DATE '2023-01-07',DATE '2023-01-16',DATE '2023-01-29')
            AND {name} BETWEEN 1 AND 263 GROUP BY ALL ORDER BY 1,2
        """,
            [str(data)],
        ).fetchall()
        view = defaultdict(dict)
        for day, key, count in rows:
            view[str(day)][key] = count
        projection.append(view)
    left, right = projection
    days = sorted(left)
    results = []
    for (a, b), divisor in product(zip(days, days[1:] + days[:1]), (4, 8, 16, 32)):
        left_buckets = []
        right_buckets = []
        for i in range(divisor):
            keys = range(i if i > 0 else divisor, 264, divisor)
            keys = tuple(keys)
            left_buckets.append({k: left[a].get(k, 0) for k in keys})
            right_buckets.append({k: right[b].get(k, 0) for k in keys})
        truth = sum(x[k] * y[k] for x, y in zip(left_buckets, right_buckets) for k in x)
        minimax = [policies(x, tuple(y.values())) for x, y in zip(left_buckets, right_buckets)]
        high = [largest_options(x, tuple(y.values())) for x, y in zip(left_buckets, right_buckets)]
        for frac in (0.10, 0.25, 0.50):
            proportions = [int(len(x) * frac) for x in left_buckets]
            options = dict(
                minimax_proportional=(minimax, proportions),
                minimax_global=(minimax, allocate_all(minimax, sum(proportions))),
                largest_global=(high, allocate_all(high, sum(proportions))),
            )
            for name, (plans, quota) in options.items():
                lower = upper = declared = 0
                for x, y, plan, n in zip(left_buckets, right_buckets, plans, quota):
                    answers = {key: y[key] for key in plan[n].inspected}
                    lo, hi = observed_interval(x, tuple(y.values()), answers)
                    lower += lo
                    upper += hi
                    declared += plan[n].worst_width
                assert lower <= truth <= upper
                results.append(
                    dict(
                        left_day=a,
                        right_day=b,
                        bucket_count=divisor,
                        fraction=frac,
                        method=name,
                        lower=lower,
                        upper=upper,
                        declared=declared,
                        truth=truth,
                        spent=sum(quota),
                    )
                )
    out = Path(__file__).parent
    with (out / "taxi-global-metrics.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    triples = list(zip(results[::3], results[1::3], results[2::3]))
    assert all(
        g["declared"] <= p["declared"] and g["declared"] <= b["declared"] for p, g, b in triples
    )
    summary = dict(
        cases=len(triples),
        global_better_than_proportional=sum(g["declared"] < p["declared"] for p, g, _ in triples),
        global_better_than_largest_global=sum(g["declared"] < b["declared"] for _, g, b in triples),
        proportional_median_reduction=median(
            (p["declared"] - g["declared"]) / max(1, p["declared"]) for p, g, _ in triples
        ),
        realized_better_vs_largest_global=sum(
            g["upper"] - g["lower"] < b["upper"] - b["lower"] for _, g, b in triples
        ),
        realized_worse_vs_largest_global=sum(
            g["upper"] - g["lower"] > b["upper"] - b["lower"] for _, g, b in triples
        ),
    )
    (out / "taxi-global-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    import duckdb

    with duckdb.connect() as connection:
        evaluate(connection, args.data)
