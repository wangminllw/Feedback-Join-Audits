"""Inventory-independent optimality of querying the largest left degrees."""

from pathlib import Path
import sys
import csv
import json
from collections import Counter
from itertools import accumulate, combinations, combinations_with_replacement
from bench_tpch import periods, per_customer
from bench_weighted_budgets import views
from join_audit import audit, interval


def gaps(a):
    return [a[-1 - i] - a[i] for i in range(len(a) // 2)]


def diagnose(a, m):
    d = list(accumulate(gaps(a[:m])))
    for s in range(1, len(a) - m + 1):
        for h, (u, w) in enumerate(zip(d, accumulate(gaps(a[s : s + m]))), 1):
            if u > w:
                return h
    return 0


def finite():
    count = 0
    for n in range(2, 8):
        for a in combinations_with_replacement(range(4), n):
            for m in range(2, n):
                failure = diagnose(a, m)
                # Explicitly try every survivor subsequence and binary right multiset,
                # using the actual endpoint difference on a worst remaining inventory.
                bad = set()
                for h in range(1, 1 + m // 2):
                    b = (0,) * (m - h) + (1,) * h

                    def width(x):
                        lower, u = interval(x, b)
                        return u - lower

                    if width(a[:m]) > min(map(width, combinations(a, m))):
                        bad.add(h)
                assert bool(failure) == bool(bad) and (not failure or failure in bad)
                count += 1
    return count


def run(taxi):
    import duckdb

    results = []

    def record(name, case, values, divisors):
        for d in divisors:
            for t in (0.1, 0.25, 0.5):
                for residue in range(d):
                    data = [(i, x, y) for i, x, y in values if i % d == residue]
                    a = sorted(x for _, x, _ in data)
                    b = sorted(y for _, _, y in data)
                    k = int(t * len(a))
                    if not k:
                        continue
                    m = len(a) - k
                    h = diagnose(a, m)
                    score = sum(u * w for u, w in zip(gaps(a[:m]), gaps(b)))
                    exact = audit(dict(enumerate(a)), b, k).worst_width
                    assert score >= exact and (h or score == exact)
                    kind = (
                        "universal"
                        if not h
                        else "tie_on_release"
                        if score == exact
                        else "suboptimal"
                    )
                    results.append(
                        dict(
                            data=name,
                            case=case,
                            buckets=d,
                            fraction=t,
                            bucket=residue,
                            k=k,
                            largest=score,
                            optimal=exact,
                            witness_ones=h,
                            kind=kind,
                        )
                    )

    with duckdb.connect() as con:
        con.execute("INSTALL tpch")
        con.execute("LOAD tpch")
        con.execute("CALL dbgen(sf=0.05)")
        for j, period in enumerate(periods, 1):
            record("tpch", j, per_customer(con, period)[0], (32, 64, 128))
    left, right = views(taxi)
    days = sorted(left)
    for x, y in zip(days, days[1:] + days[:1]):
        record(
            "taxi",
            x,
            [(i, left[x].get(i, 0), right[y].get(i, 0)) for i in range(1, 264)],
            (4, 8, 16, 32),
        )
    out = Path(__file__).parent
    with (out / "diagnostic.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    summary = {
        name: dict(Counter(row["kind"] for row in results if row["data"] == name))
        for name in ("tpch", "taxi")
    }
    summary["finite"] = finite()
    (out / "diagnostic.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
