"""Replay the two-phase audit on the frozen weighted taxi grid.

The two local menu timings exclude data reads, global allocation, checking,
and retrieval. Direct chaining is checked separately for objective equality.
Multiple optimal plans can have different realized intervals.
"""

from argparse import ArgumentParser
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from platform import python_version, machine
from statistics import median
import sys
from time import perf_counter_ns

from bench_weighted_budgets import views
from join_audit import observed_interval, folded_width, extreme_weights
from phase_audit import weighted_phase_plans, phase_plans
from weighted_audit import weighted_plans


def require(ok, context):
    if not ok:
        raise AssertionError(context)


def build_menus(solver, buckets):
    return [solver(a, b, prices, sum(prices.values())) for a, b, prices in buckets]


def matched_preparation(buckets, index):
    """One warm-up and five measurements per solver, alternating order."""
    solvers = dict(original=weighted_plans, phase=weighted_phase_plans)
    samples = {key: [] for key in solvers}
    menus = {key: build_menus(fn, buckets) for key, fn in solvers.items()}
    widths = {key: [[x.worst_width for x in row] for row in value] for key, value in menus.items()}
    require(widths["original"] == widths["phase"], ("menu mismatch", index))
    for j in range(5):
        order = list(solvers)
        if (j + index) % 2:
            order.reverse()
        for key in order:
            fn = solvers[key]
            t0 = perf_counter_ns()
            value = build_menus(fn, buckets)
            dt = perf_counter_ns() - t0
            samples[key].append(dt / 1_000_000)
            del value
    return samples, sum(len(row) for row in widths["original"])


def run(dataset, reference):
    import duckdb

    actual_hash = sha256(dataset.read_bytes()).hexdigest()
    require(
        actual_hash == "32df6f67578fa86c484a6b5ef23a5281992ff085521082340b0f9e5889e9a572",
        "Expected the January 2023 NYC yellow taxi data release.",
    )
    with reference.open(newline="", encoding="utf-8") as src:
        rows = [row for row in csv.DictReader(src) if row["method"] == "weighted_optimal"]
    frozen = {
        (r["left_day"], r["right_day"], int(r["buckets"]), r["tariff"], float(r["fraction"])): r
        for r in rows
    }
    require(len(frozen) == len(rows) == 48, "Expected 48 distinct weighted optimal panels.")
    left, right = views(dataset)
    days = sorted(left)
    checks, timings, menu_cells = [], [], 0
    panels = product(zip(days, days[1:] + days[:1]), (32, 64), ("graded", "two_tier"))
    for index, ((day, other), divisor, tariff) in enumerate(panels):
        buckets, actual = [], {}
        for i in range(divisor):
            keys = [k for k in range(1, 264) if k % divisor == i]
            a = {k: left[day].get(k, 0) for k in keys}
            actual.update({k: right[other].get(k, 0) for k in keys})
            if tariff == "graded":
                prices = {k: 1 + (37 * k + 11) % 5 for k in keys}
            else:
                prices = {k: 8 if (29 * k + 7) % 11 < 3 else 1 for k in keys}
            buckets.append((a, tuple(actual[k] for k in keys), prices))
        descriptor = dict(left_day=day, right_day=other, buckets=divisor, tariff=tariff)
        samples, cells = matched_preparation(buckets, index)
        menu_cells += cells
        timings.append(dict(**descriptor, samples_ms=samples))
        maximum = sum(sum(cost.values()) for _, _, cost in buckets)
        plans = phase_plans(buckets, maximum // 2)
        for fraction in (0.1, 0.25, 0.5):
            cap = int(fraction * maximum)
            original = frozen[(day, other, divisor, tariff, fraction)]
            answer = plans[cap]
            chosen = set(answer.inspected)
            require(
                len(chosen) == len(answer.inspected) and chosen <= actual.keys(),
                "Unexpected key or duplicate request.",
            )
            cost = score = lower = upper = truth = 0
            for a, b, prices in buckets:
                selected = {key: actual[key] for key in a if key in chosen}
                cost += sum(prices[key] for key in selected)
                keep = sorted(a[key] for key in a if key not in chosen)
                score += folded_width(keep, extreme_weights(b, len(keep)))
                lo, hi = observed_interval(a, b, selected)
                lower += lo
                upper += hi
                truth += sum(a[key] * actual[key] for key in a)
            require(
                cost <= cap == int(original["credit_cap"])
                and score == answer.worst_width == int(original["declared_width"])
                and lower <= truth <= upper
                and upper - lower <= score
                and truth == int(original["true"]),
                (descriptor, cap, score),
            )
            checks.append(
                dict(
                    **descriptor,
                    fraction=fraction,
                    cap=cap,
                    cost=cost,
                    worst_width=score,
                    lower=lower,
                    upper=upper,
                    true=truth,
                    same_endpoints=(lower, upper)
                    == (int(original["lower"]), int(original["upper"])),
                )
            )
    return dict(
        dataset_sha256=actual_hash,
        reference_sha256=sha256(reference.read_bytes()).hexdigest(),
        python=python_version(),
        duckdb=duckdb.__version__,
        architecture=machine(),
        status="all checks passed",
        caps_matching_frozen_width=len(checks),
        caps_with_same_realized_endpoints=sum(c["same_endpoints"] for c in checks),
        local_bucket_cap_cells=menu_cells,
        local_settings=len(timings),
        timing_protocol="Same process, one warm-up and five alternating paired builds. "
        "Median of 16 configuration medians. Local menus with recovery only.",
        median_menu_ms={
            name: median(median(x["samples_ms"][name]) for x in timings)
            for name in ("original", "phase")
        },
        timings=timings,
        direct_chaining=checks,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    report = run(args.data, args.reference)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("timings", "direct_chaining")}))
