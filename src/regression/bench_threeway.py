"""Measure conservative lower endpoints on public three-way count-view joins."""

from argparse import ArgumentParser
from itertools import permutations, product
import csv
import json
from pathlib import Path
from statistics import median
import sys

from bench_weighted_budgets import views
from threeway_bounds import threeway_bounds


def run(dataset, output):
    pickup, dropoff = views(dataset)
    days = sorted(pickup)
    rows = []
    for position, divisor in product(range(len(days)), (64, 128)):
        a = pickup[days[position]]
        b = dropoff[days[(position + 1) % len(days)]]
        c = pickup[days[(position + 2) % len(days)]]
        for bucket in range(divisor):
            keys = [key for key in range(1, 264) if key % divisor == bucket]
            x, y, z = ([dictionary.get(key, 0) for key in keys] for dictionary in (a, b, c))
            truth = sum(i * j * k for i, j, k in zip(x, y, z))
            simple, shift, layer, mx = threeway_bounds(x, y, z)
            true_lower = min(
                sum(i * j * k for i, j, k in zip(x, p, q))
                for p, q in product(set(permutations(y)), set(permutations(z)))
            )
            assert simple <= shift <= layer <= true_lower <= truth <= mx
            rows.append(
                dict(
                    case=position + 1,
                    buckets=divisor,
                    bucket=bucket,
                    keys=len(keys),
                    independent_floor=simple,
                    expanded_floor=shift,
                    layered_floor=layer,
                    exact_lower=true_lower,
                    exact_upper=mx,
                    actual=truth,
                )
            )
    with (output / "threeway-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        buckets=len(rows),
        expanded_improves=sum(r["expanded_floor"] > r["independent_floor"] for r in rows),
        layer_improves_expansion=sum(r["layered_floor"] > r["expanded_floor"] for r in rows),
        layered_exact=sum(r["layered_floor"] == r["exact_lower"] for r in rows),
        simple_exact=sum(r["independent_floor"] == r["exact_lower"] for r in rows),
        maximum_bucket_size=max(r["keys"] for r in rows),
        median_exact_lower=median(r["exact_lower"] for r in rows),
    )
    (output / "threeway-summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("taxi", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    run(args.taxi, Path(__file__).parent)
