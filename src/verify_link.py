"""Replay and certify every pinned key using independently recomputed attainable sums."""

from link import data, bench
from functools import lru_cache
from pathlib import Path
import tempfile
import csv
import sys


@lru_cache(2048)
def support(types):
    P = {0}
    for vals in types:
        P = {x + y for x in P for y in vals}
    return sorted(P)


def verify(A, t):
    from bisect import bisect_right

    if t < 0:
        return [set() for a in A]
    T = tuple(sorted(tuple(sorted(set(a))) for a in A))
    thresholds = {}
    for vals in set(T):
        Q = list(T)
        Q.remove(vals)
        S = support(tuple(Q))
        thresholds[vals] = t - S[bisect_right(S, t) - 1]
    return [{j for j, x in enumerate(a) if x > thresholds[tuple(sorted(set(a)))]} for a in A]


if __name__ == "__main__":
    path = sys.argv[1]
    D = {y: (a, g) for y, a, g in data(path)}
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "tmp.csv"
        bench(path, dest)

        def read(p):
            with open(p) as f:
                return [
                    {k: v for k, v in x.items() if not k.endswith("_us")} for x in csv.DictReader(f)
                ]

        R = read(dest)
        assert R == read("link.csv")
    for z in R:
        a, G = D[z["year"]]
        i, B, k, t = map(int, [z["offset"], z["B"], z["rank"], z["cap_per_source"]])
        t *= B
        g = G[i : i + B]
        F = verify([a] * B, t)
        assert sum(map(len, F)) == int(z["fixed"])
        first = [set([j for j in order if j in f][:k]) for (order, _), f in zip(g, F)]
        for (_, j), s in zip(g, first):
            if j in s:
                t -= a[j]
        H = [
            [v for j, v in enumerate(a) if j not in s]
            for s, (_, hit) in zip(first, g)
            if hit not in s
        ]
        Q = verify(H, t)
        assert sum(map(len, Q)) + sum(map(len, first)) == int(z["feedback"])
        assert sum(a[j] for _, j in g) == int(z["count"])
    print(
        len(R),
        "non-time rows reproduced. Explicit attainable sets confirm both minimum prices for every residual and initial batch.",
    )
