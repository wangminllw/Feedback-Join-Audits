"""Scan every survivor block via the breakpoints of a sorted degree list."""

import csv, json, random, sys
import numpy as np
from pathlib import Path
from join_audit import audit


def scores(left, right, k):
    n = len(left)
    m = n - k
    q = m // 2
    sums = np.r_[0, np.cumsum(right[::-1][:q] - right[:q])]
    offsets = np.arange(k + 1)
    values = np.zeros(k + 1, dtype=np.int64)
    delta = np.diff(left)
    for i in np.flatnonzero(delta):
        count = np.clip(i + 1 - offsets, 0, m)
        values += delta[i] * sums[np.minimum(count, m - count)]
    return values


def bounds(left, hidden, start, k, truth):
    keep = slice(start, start + len(left) - k)
    l = left[keep]
    r = np.sort(hidden[keep])
    base = truth - int(l @ hidden[keep])
    lo, hi = base + int(l @ r[::-1]), base + int(l @ r)
    assert lo <= truth <= hi
    return lo, hi


def run(src, out):
    rng = random.Random(32205)
    for _ in range(1000):
        n = rng.randint(1, 35)
        a = np.array(sorted(rng.choices(range(11), k=n)))
        b = np.array(sorted(rng.choices(range(13), k=n)))
        k = rng.randint(0, n)
        v = scores(a, b, k)
        assert v.min() == audit(dict(enumerate(a.tolist())), b.tolist(), k).worst_width
        for s, c in enumerate(v):
            p = a[s : s + n - k]
            assert c == sum((p[-1 - i] - p[i]) * (b[-1 - i] - b[i]) for i in range(len(p) // 2))
    rows = []
    for sf in (1, 10):
        for info in json.loads((src / f"sf{sf}.json").read_text()):
            case = info["case"]
            z = np.fromfile(src / f"{sf}-{case}.bin", np.uint8).reshape(-1, 2).astype(np.int64)
            for d in (32, 64, 128):
                for pct in (10, 25, 50):
                    metrics = np.zeros((3, 3), dtype=np.int64)
                    budget = total = 0
                    for j in range(d):
                        bucket = z[j::d]
                        n = len(bucket)
                        k = n * pct // 100
                        budget += k
                        a, h = bucket[np.argsort(bucket[:, 0], kind="stable")].T
                        truth = int(a @ h)
                        total += truth
                        vals = scores(a, np.sort(h), k)
                        for v, s in enumerate([np.argmin(vals), 0, k]):
                            lo, hi = bounds(a, h, s, k, truth)
                            assert hi - lo <= vals[s]
                            metrics[v] += [vals[s], lo, hi]
                    assert total == info["truth"]
                    for method, (worst, lo, hi) in zip(("optimal", "largest", "smallest"), metrics):
                        rows.append(
                            dict(
                                sf=sf,
                                case=case,
                                buckets=d,
                                pct=pct,
                                budget=budget,
                                method=method,
                                worst=worst,
                                lo=lo,
                                hi=hi,
                                truth=total,
                            )
                        )
            print(sf, case, flush=True)
    with (out / "blocks.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
