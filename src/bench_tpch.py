"""Execute bag equijoins in DuckDB and audit degraded degree releases."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
import sys

from join_audit import audit, extreme_weights, folded_width, observed_interval


periods = (
    ("1992-01-01", "1994-01-01", "1994-01-01", "1996-01-01"),
    ("1992-01-01", "1995-01-01", "1995-01-01", "1998-01-01"),
    ("1995-01-01", "1996-01-01", "1996-01-01", "1997-01-01"),
    ("1993-01-01", "1994-01-01", "1997-01-01", "1998-01-01"),
)


def per_customer(connection, dates):
    """Return key degrees; validation truth comes from a separate bag join."""
    a, b, c, d = dates
    conditions = (
        f"o_orderdate >= DATE '{a}' AND o_orderdate < DATE '{b}'",
        f"o_orderdate >= DATE '{c}' AND o_orderdate < DATE '{d}'",
    )
    for table, condition in zip(("window_a", "window_b"), conditions):
        connection.execute(
            f"CREATE OR REPLACE TEMP TABLE {table} AS SELECT o_custkey AS key FROM orders WHERE {condition}"
        )
    degrees = connection.execute("""
        WITH a AS (SELECT key, COUNT(*) AS v FROM window_a GROUP BY key),
             b AS (SELECT key, COUNT(*) AS v FROM window_b GROUP BY key)
        SELECT c.c_custkey AS key, COALESCE(a.v,0), COALESCE(b.v,0)
        FROM customer c LEFT JOIN a ON a.key=c.c_custkey
        LEFT JOIN b ON b.key=c.c_custkey ORDER BY key
    """).fetchall()
    actual = connection.execute(
        "SELECT COUNT(*) FROM window_a JOIN window_b USING (key)"
    ).fetchone()[0]
    assert actual == sum(left * right for _, left, right in degrees)
    return degrees, actual


def styles(left, budget, minimax, rng):
    ascending = tuple(sorted(left, key=lambda k: (left[k], k)))
    middle = sorted(
        ascending, key=lambda k: (abs(left[k] - left[ascending[len(ascending) // 2]]), k)
    )
    return {
        "minimax": minimax,
        "largest_left": ascending[-budget:] if budget else (),
        "smallest_left": ascending[:budget],
        "largest_median_deviation": tuple(middle[-budget:]) if budget else (),
        "uniform_random": tuple(rng.sample(ascending, budget)),
    }


def run(connection, scale, output):
    rng = Random(321271)
    rows = []
    for case, dates in enumerate(periods, 1):
        degrees, true_join = per_customer(connection, dates)
        for divisor in (32, 64, 128):
            buckets = defaultdict(list)
            for key, left, right in degrees:
                buckets[key % divisor].append((key, left, right))
            for fraction in (0.10, 0.25, 0.50):
                totals = defaultdict(lambda: dict(lower=0, upper=0, worst=0, disclosures=0))
                for bucket in buckets.values():
                    if len(bucket) <= 1:
                        continue
                    left = {key: value for key, value, _ in bucket}
                    truth = {key: value for key, _, value in bucket}
                    right = tuple(truth.values())
                    budget = int(fraction * len(left))
                    optimal = audit(left, right, budget)
                    weights = extreme_weights(right, len(left) - budget)
                    for method, keys in styles(left, budget, optimal.inspected, rng).items():
                        lo, hi = observed_interval(left, right, {key: truth[key] for key in keys})
                        remaining = sorted(value for key, value in left.items() if key not in keys)
                        declared = folded_width(remaining, weights)
                        assert declared >= optimal.worst_width and hi - lo <= declared
                        totals[method]["lower"] += lo
                        totals[method]["upper"] += hi
                        totals[method]["worst"] += declared
                        totals[method]["disclosures"] += budget
                singleton = sum(
                    bucket[0][1] * bucket[0][2] for bucket in buckets.values() if len(bucket) == 1
                )
                for method, value in totals.items():
                    value["lower"] += singleton
                    value["upper"] += singleton
                    assert value["lower"] <= true_join <= value["upper"]
                    rows.append(
                        dict(
                            case=case,
                            buckets=divisor,
                            fraction=fraction,
                            method=method,
                            keys=len(degrees),
                            truth=true_join,
                            realized=value["upper"] - value["lower"],
                            **value,
                        )
                    )
    with (output / "tpch-metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparisons = {}
    optimal = {
        (r["case"], r["buckets"], r["fraction"]): r for r in rows if r["method"] == "minimax"
    }
    for name in ("largest_left", "smallest_left", "largest_median_deviation", "uniform_random"):
        reference = [r for r in rows if r["method"] == name]
        matched = [(optimal[(r["case"], r["buckets"], r["fraction"])], r) for r in reference]
        ratios = sorted((r["worst"] - o["worst"]) / max(1, r["worst"]) for o, r in matched)
        comparisons[name] = dict(
            lower_worst_width=sum(o["worst"] < r["worst"] for o, r in matched),
            smaller_realized=sum(o["realized"] < r["realized"] for o, r in matched),
            median_worst_reduction=(ratios[17] + ratios[18]) / 2,
        )
    summary = dict(
        duckdb=connection.execute("PRAGMA version").fetchone(),
        tpc_h_scale=scale,
        seed=321271,
        paired_cases=len(optimal),
        rows=len(rows),
        matched_controls=comparisons,
    )
    (output / "tpch-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    import duckdb

    with duckdb.connect(":memory:") as connection:
        connection.execute("INSTALL tpch")
        connection.execute("LOAD tpch")
        connection.execute("CALL dbgen(sf=?)", [args.scale])
        run(connection, args.scale, args.output)
