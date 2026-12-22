"""Compare blind unit-cost fixed and adaptive row-cap audits.

Run this script alongside decision_audit.py and bench_weighted_budgets.py.
The input is the unmodified January 2023 NYC TLC yellow taxi Parquet file.
"""

import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

from bench_weighted_budgets import views
from decision_audit import adaptive_threshold, fixed_threshold

DATA_SHA256 = "32df6f67578fa86c484a6b5ef23a5281992ff085521082340b0f9e5889e9a572"


def oracle(worlds, totals, threshold):
    """Enumerate complete worlds directly, independently of the interval DP."""
    n = len(worlds[0])
    labels = tuple(value <= threshold for value in totals)

    @lru_cache(maxsize=None)
    def depth(pool, unused):
        if len({labels[w] for w in pool}) == 1:
            return 0
        costs = []
        for key in unused:
            groups = {}
            for w in pool:
                groups.setdefault(worlds[w][key], []).append(w)
            tail = tuple(i for i in unused if i != key)
            costs.append(1 + max(depth(tuple(group), tail) for group in groups.values()))
        return min(costs)

    def resolves(subset):
        verdicts = {}
        for w, verdict in zip(worlds, labels):
            observed = tuple(w[i] for i in subset)
            if verdicts.setdefault(observed, verdict) != verdict:
                return False
        return True

    keys = tuple(range(n))
    fixed = next(k for k in range(n + 1) if any(resolves(s) for s in combinations(keys, k)))
    adaptive = depth(tuple(range(len(worlds))), keys)
    return adaptive, fixed


def summarize(rows):
    pairs = sorted({(r["adaptive"], r["fixed"]) for r in rows})
    inventory = lambda r: (r["left_day"], r["bucket"])
    return dict(
        inventories=len({inventory(r) for r in rows}),
        decisions=len(rows),
        strict=sum(r["adaptive"] < r["fixed"] for r in rows),
        inventories_with_gain=len({inventory(r) for r in rows if r["adaptive"] < r["fixed"]}),
        max_saving=max((r["fixed"] - r["adaptive"] for r in rows), default=0),
        cost_pairs=[
            dict(
                adaptive=a, fixed=f, count=sum((r["adaptive"], r["fixed"]) == (a, f) for r in rows)
            )
            for a, f in pairs
        ],
    )


def run(path, out):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError("January 2023 NYC yellow taxi file SHA-256 mismatch.")
    left, right = views(path)
    days = sorted(left)
    rows = []
    constant = duplicates = 0
    for day, other in zip(days, days[1:] + days[:1]):
        for residue in range(64):
            keys = [k for k in range(1, 264) if k % 64 == residue]
            a = {k: left[day].get(k, 0) for k in keys}
            b = tuple(sorted(right[other].get(k, 0) for k in keys))
            worlds = tuple(sorted(set(permutations(b))))
            totals = tuple(sum(x * y for x, y in zip(a.values(), w)) for w in worlds)
            lo, hi = min(totals), max(totals)
            if lo == hi:
                constant += 1
                continue
            thresholds = {}
            for q in (1, 2, 3):
                t = lo + (hi - lo) * q // 4
                thresholds.setdefault(t, []).append(str(q))
            duplicates += 3 - len(thresholds)
            for threshold, positions in thresholds.items():
                adaptive = adaptive_threshold(a, b, threshold)[0]
                fixed = fixed_threshold(a, b, threshold)[0]
                if not (
                    adaptive <= fixed and (adaptive, fixed) == oracle(worlds, totals, threshold)
                ):
                    raise ArithmeticError((day, residue, threshold, adaptive, fixed))
                rows.append(
                    dict(
                        left_day=day,
                        right_day=other,
                        bucket=residue,
                        keys=len(keys),
                        worlds=len(worlds),
                        lower=lo,
                        upper=hi,
                        quarter_index="+".join(positions),
                        threshold=threshold,
                        adaptive=adaptive,
                        fixed=fixed,
                        saving=fixed - adaptive,
                    )
                )

    result = dict(
        data_sha256=digest,
        total_inventories=len(days) * 64,
        constant=constant,
        duplicate_caps_removed=duplicates,
        all=summarize(rows),
        by_size={n: summarize([r for r in rows if r["keys"] == n]) for n in (4, 5)},
        by_quarter={
            q: summarize([r for r in rows if str(q) in r["quarter_index"].split("+")])
            for q in (1, 2, 3)
        },
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "taxi-threshold-metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = json.dumps(result, indent=2)
    (out / "taxi-threshold-summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    run(args.data, args.out)
