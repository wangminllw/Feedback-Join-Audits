"""Compare published one-sided certificates on real degree inventories."""

from argparse import ArgumentParser
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from bench_weighted_budgets import views
from join_audit import interval, observed_interval
from threshold_certificate import opposite_world, threshold_certificate


def informed_greedy(left, world, costs, threshold, proves_buffer):
    """Try the cheapest decisive lookup, then rank by bound gain per credit."""
    inventory = tuple(world.values())
    chosen = {}
    direction = 1 if proves_buffer else -1
    limit = threshold if proves_buffer else -(threshold + 1)

    def remaining_bound(answers):
        lower, upper = observed_interval(left, inventory, answers)
        return direction * (upper if proves_buffer else lower)

    bound = remaining_bound(chosen)
    while bound > limit:
        options = {
            key: remaining_bound({**chosen, key: world[key]}) for key in left if key not in chosen
        }
        decisive = [key for key, value in options.items() if value <= limit]
        if decisive:
            best = min(decisive, key=lambda key: (costs[key], options[key], key))
        else:
            best = min(
                options,
                key=lambda key: (-Fraction(bound - options[key], costs[key]), costs[key], key),
            )
        chosen[best] = world[best]
        bound = options[best]
    return set(chosen)


def run(dataset, output):
    left, right = views(dataset)
    days = sorted(left)
    rows = []
    for day, other in zip(days, days[1:] + days[:1]):
        for divisor in (16, 32):
            for residue in range(divisor):
                keys = [key for key in range(1, 264) if key % divisor == residue]
                a = {key: left[day].get(key, 0) for key in keys}
                b = {key: right[other].get(key, 0) for key in keys}
                low, high = interval(tuple(a.values()), tuple(b.values()))
                if low == high:
                    continue
                powers = [1 << p for p in range(high.bit_length()) if low <= 1 << p < high]
                candidates = {("powers_of_two", powers[len(powers) // 2])} if powers else set()
                if divisor == 32:
                    candidates |= {
                        ("metadata_quartile", low + (high - low) * q // 4) for q in (1, 3)
                    }
                costs = {key: 1 + (37 * key + 11) % 5 for key in keys}
                buckets = [(a, b)]
                real = sum(a[key] * b[key] for key in keys)
                for family, threshold in sorted(candidates):
                    answer = real <= threshold
                    optimal, cuts = threshold_certificate(buckets, threshold, costs)
                    for label, selector in (
                        ("optimal", None),
                        ("informed_greedy", None),
                        ("degree", lambda k: (-a[k], costs[k], k)),
                        ("degree_per_credit", lambda k: (-Fraction(a[k], costs[k]), costs[k], k)),
                        ("cheap", lambda k: (costs[k], -a[k], k)),
                    ):
                        if label == "optimal":
                            chosen = set(optimal)
                        elif label == "informed_greedy":
                            chosen = informed_greedy(a, b, costs, threshold, answer)
                        else:
                            chosen = set()
                            for key in sorted(keys, key=selector):
                                chosen.add(key)
                                if opposite_world(buckets, chosen, threshold, answer) is None:
                                    break
                        assert opposite_world(buckets, chosen, threshold, answer) is None
                        rows.append(
                            dict(
                                left_day=day,
                                right_day=other,
                                buckets=divisor,
                                bucket=residue,
                                method=label,
                                known_keys=len(keys),
                                threshold_family=family,
                                threshold=threshold,
                                actual=real,
                                initial_lower=low,
                                initial_upper=high,
                                proves_buffer=answer,
                                lookups=len(chosen),
                                charged_cost=sum(costs[key] for key in chosen),
                                solver_cuts=cuts if label == "optimal" else "",
                            )
                        )
        print(f"Checked certificate families for {day} paired with {other}.", flush=True)
    with (output / "certificate-replay-metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    methods = len({row["method"] for row in rows})
    panels = [rows[start : start + methods] for start in range(0, len(rows), methods)]
    assert all(g[0]["charged_cost"] == min(r["charged_cost"] for r in g) for g in panels)
    report = dict(
        dataset_sha256=sha256(dataset.read_bytes()).hexdigest(),
        by_family={
            family: dict(
                panels=len(matched),
                proves_buffer=sum(g[0]["proves_buffer"] for g in matched),
                median_optimal_cuts=median(g[0]["solver_cuts"] for g in matched),
                by_method={
                    matched[0][i]["method"]: dict(
                        median_lookups=median(g[i]["lookups"] for g in matched),
                        median_cost=median(g[i]["charged_cost"] for g in matched),
                        more_expensive_than_optimal=sum(
                            g[i]["charged_cost"] > g[0]["charged_cost"] for g in matched
                        ),
                        max_excess=max(
                            g[i]["charged_cost"] - g[0]["charged_cost"] for g in matched
                        ),
                    )
                    for i in range(methods)
                },
            )
            for family in ("powers_of_two", "metadata_quartile")
            for matched in [[p for p in panels if p[0]["threshold_family"] == family]]
        },
    )
    (output / "certificate-replay-summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    run(args.data, Path(__file__).parent)
