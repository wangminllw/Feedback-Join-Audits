"""Validate loss robustness and compare fixed policies on real degree inventories."""

from argparse import ArgumentParser
import csv
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from statistics import median
import sys

from bench_weighted_budgets import views
from erased_audits import erased_width
from join_audit import audit, extreme_weights, folded_width


def checked_cases():
    rng = Random(321622)
    checked = 0
    for size in range(1, 11):
        for _ in range(24):
            left = {i: rng.randrange(12) for i in range(size)}
            right = [rng.randrange(12) for _ in range(size)]
            requested = tuple(rng.sample(range(size), rng.randrange(size + 1)))
            for count in range(len(requested) + 1):
                worlds = []
                for unanswered in combinations(requested, count):
                    successful = set(requested) - set(unanswered)
                    still_hidden = sorted(a for k, a in left.items() if k not in successful)
                    worlds.append(
                        folded_width(still_hidden, extreme_weights(right, len(still_hidden)))
                    )
                assert erased_width(left, right, requested, count) == max(worlds)
                checked += 1
    return checked


def run(dataset, output):
    a, b = views(dataset)
    days = sorted(a)
    rows = []
    for (day, other), divisor, fraction in product(
        zip(days, days[1:] + days[:1]), (32, 64), (0.25, 0.50)
    ):
        for dead in (1, 2):
            batch = []
            for j in range(divisor):
                common = tuple(key for key in range(1, 264) if key % divisor == j)
                left = {key: a[day].get(key, 0) for key in common}
                right = [b[other].get(key, 0) for key in common]
                count = int(len(common) * fraction)
                if count <= dead:
                    continue
                plain = audit(left, right, count).inspected
                biggest = tuple(sorted(common, key=lambda k: (-left[k], k))[:count])
                optimal = min(
                    (erased_width(left, right, names, dead), names)
                    for names in combinations(common, count)
                )
                loss = erased_width(left, right, plain, dead)
                largest = erased_width(left, right, biggest, dead)
                assert optimal[0] <= min(loss, largest)
                batch.append((optimal[0], loss, largest))
            if batch:
                opt, base, high = map(sum, zip(*batch))
                rows.append(
                    dict(
                        left_day=day,
                        right_day=other,
                        buckets=divisor,
                        fraction=fraction,
                        losses=dead,
                        eligible_buckets=len(batch),
                        erasure_optimal=opt,
                        no_loss_optimal=base,
                        largest_left=high,
                    )
                )
    with (output / "erased-audit-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    s = dict(
        finite_sweep_checks=checked_cases(),
        panels=len(rows),
        improves_no_loss=sum(r["erasure_optimal"] < r["no_loss_optimal"] for r in rows),
        median_reduction_vs_no_loss=median(
            (r["no_loss_optimal"] - r["erasure_optimal"]) / max(1, r["no_loss_optimal"])
            for r in rows
        ),
        improves_largest_left=sum(r["erasure_optimal"] < r["largest_left"] for r in rows),
    )
    (output / "erased-audit-summary.json").write_text(
        json.dumps(s, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(s))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    run(args.data, Path(__file__).parent)
