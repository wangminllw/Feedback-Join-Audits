"""Evaluate additive heterogeneous lookup costs on public taxi degrees."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from fractions import Fraction
from functools import cache
from statistics import median
import sys
from time import perf_counter

from bench_budget import allocate_all
from join_audit import Audit, extreme_weights, folded_width, observed_interval
from weighted_audit import weighted_plans


def comparator(left, right, cost, ordering):
    keys = sorted(left, key=ordering)
    plans = []
    for cap in range(sum(cost.values()) + 1):
        remaining = cap
        inspected = []
        for key in keys:
            if cost[key] <= remaining:
                inspected.append(key)
                remaining -= cost[key]
        looked = set(inspected)
        survivors = sorted(left[key] for key in keys if key not in looked)
        plans.append(
            Audit(tuple(inspected), folded_width(survivors, extreme_weights(right, len(survivors))))
        )
    return plans


def greedy_width(left, inventory, costs):
    """Choose each next lookup by reduction in the sharp worst width."""
    keys = tuple(sorted(left, key=lambda key: (left[key], key)))

    @cache
    def width(survivors):
        return folded_width(
            [left[key] for key in survivors], extreme_weights(inventory, len(survivors))
        )

    plans = []
    for cap in range(sum(costs.values()) + 1):
        remaining = cap
        survivors = keys
        bought = []
        while width(survivors):
            options = [
                (key, survivors[:i] + survivors[i + 1 :])
                for i, key in enumerate(survivors)
                if costs[key] <= remaining
            ]
            if not options:
                break
            key, updated = min(
                options,
                key=lambda item: (
                    -Fraction(width(survivors) - width(item[1]), costs[item[0]]),
                    costs[item[0]],
                    item[0],
                ),
            )
            bought.append(key)
            remaining -= costs[key]
            survivors = updated
        plans.append(Audit(tuple(bought), width(survivors)))
    return plans


def views(dataset):
    import duckdb

    with duckdb.connect(config={"threads": "1"}) as con:
        for variable in ("PULocationID", "DOLocationID"):
            by_date = defaultdict(dict)
            observed = con.execute(
                f"""
                SELECT tpep_pickup_datetime::DATE::VARCHAR, {variable}, count(*)
                FROM read_parquet(?)
                WHERE tpep_pickup_datetime::DATE IN
                      (DATE '2023-01-03',DATE '2023-01-07',DATE '2023-01-16',DATE '2023-01-29')
                  AND {variable} BETWEEN 1 AND 263 GROUP BY ALL ORDER BY ALL
            """,
                [str(dataset)],
            ).fetchall()
            for date, key, value in observed:
                by_date[date][key] = value
            yield by_date


def run(dataset, output):
    a, b = views(dataset)
    days = sorted(a)
    records = []
    for (day, other), divisor, tariff in product(
        zip(days, days[1:] + days[:1]), (32, 64), ("graded", "two_tier")
    ):
        left, hidden, costs = [], [], []
        for i in range(divisor):
            keys = tuple(key for key in range(1, 264) if key % divisor == i)
            left.append({key: a[day].get(key, 0) for key in keys})
            hidden.append({key: b[other].get(key, 0) for key in keys})
            if tariff == "graded":
                costs.append({key: 1 + (37 * key + 11) % 5 for key in keys})
            else:
                costs.append({key: 8 if (29 * key + 7) % 11 < 3 else 1 for key in keys})
        exact = sum(left[i][key] * hidden[i][key] for i in range(divisor) for key in left[i])
        maximum = sum(sum(items.values()) for items in costs)
        methods = defaultdict(list)
        prep = defaultdict(float)
        for labeled, world, cost in zip(left, hidden, costs):
            released = tuple(world.values())
            t0 = perf_counter()
            methods["weighted_optimal"].append(
                weighted_plans(labeled, released, cost, sum(cost.values()))
            )
            prep["weighted_optimal"] += perf_counter() - t0
            t0 = perf_counter()
            methods["greedy_width"].append(greedy_width(labeled, released, cost))
            prep["greedy_width"] += perf_counter() - t0
            for name, order in (
                ("largest_left", lambda key: (-labeled[key], cost[key], key)),
                (
                    "degree_over_cost",
                    lambda key: (-Fraction(labeled[key], cost[key]), cost[key], key),
                ),
                ("cheapest", lambda key: (cost[key], -labeled[key], key)),
            ):
                t0 = perf_counter()
                methods[name].append(comparator(labeled, released, cost, order))
                prep[name] += perf_counter() - t0
        for fraction in (0.10, 0.25, 0.50):
            cap = int(fraction * maximum)
            panel = []
            for name, menu in methods.items():
                t0 = perf_counter()
                counts = allocate_all(menu, cap)
                allocation_ms = 1000 * (perf_counter() - t0)
                width = lower = upper = spend = 0
                for options, level, dictionary, world, cost in zip(
                    menu, counts, left, hidden, costs
                ):
                    selected = options[level].inspected
                    width += options[level].worst_width
                    lo, hi = observed_interval(
                        dictionary, tuple(world.values()), {key: world[key] for key in selected}
                    )
                    lower += lo
                    upper += hi
                    spend += sum(cost[key] for key in selected)
                assert spend <= cap and lower <= exact <= upper and upper - lower <= width
                panel.append(
                    dict(
                        left_day=day,
                        right_day=other,
                        buckets=divisor,
                        tariff=tariff,
                        fraction=fraction,
                        method=name,
                        credit_cap=cap,
                        credits=spend,
                        declared_width=width,
                        lower=lower,
                        upper=upper,
                        true=exact,
                        prep_ms=1000 * prep[name],
                        allocation_ms=allocation_ms,
                    )
                )
            assert panel[0]["declared_width"] == min(row["declared_width"] for row in panel)
            records.extend(panel)
    with (output / "weighted-taxi-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    methods = len({row["method"] for row in records})
    panels = [records[start : start + methods] for start in range(0, len(records), methods)]

    def comparison(groups, index):
        gains = [
            (g[index]["declared_width"] - g[0]["declared_width"])
            / max(1, g[index]["declared_width"])
            for g in groups
        ]
        realized = [
            (g[index]["upper"] - g[index]["lower"]) - (g[0]["upper"] - g[0]["lower"])
            for g in groups
        ]
        return dict(
            panels=len(groups),
            strict=sum(gain > 0 for gain in gains),
            median_fraction=median(gains),
            max_fraction=max(gains),
            realized_better=sum(gain > 0 for gain in realized),
            realized_worse=sum(gain < 0 for gain in realized),
        )

    summary = dict(
        dataset_sha256=sha256(dataset.read_bytes()).hexdigest(),
        panels=len(panels),
        improvement={panels[0][i]["method"]: comparison(panels, i) for i in range(1, methods)},
        greedy_by_tariff={
            tariff: comparison([group for group in panels if group[0]["tariff"] == tariff], 1)
            for tariff in ("graded", "two_tier")
        },
        median_planning_ms={
            name: median(r["prep_ms"] for r in records if r["method"] == name)
            for name in {row["method"] for row in records}
        },
    )
    (output / "weighted-taxi-summary.json").write_text(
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
