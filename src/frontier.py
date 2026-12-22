"""Exact turn/lookup tradeoff. No sample of permutations or caps."""

from itertools import permutations, combinations
from functools import cache
import csv
import sys
import hashlib
from bench_weighted_budgets import views
from bench_taxi_threshold import DATA_SHA256


def sweep(a, b):
    n = len(a)
    W = sorted(set(permutations(b)))
    T = [sum(x * y for x, y in zip(a, w)) for w in W]

    @cache
    def groups(P, S):
        d = {}
        for i in P:
            d.setdefault(tuple(W[i][j] for j in S), []).append(i)
        return tuple(map(tuple, d.values()))

    @cache
    def bounds(P):
        return min(T[i] for i in P), max(T[i] for i in P)

    def sets(remaining):
        for j in range(1, len(remaining)):
            yield from combinations(remaining, j)

    totals = sorted(set(T))
    root = tuple(range(len(W)))
    keys = tuple(range(n))
    for t, u in zip(totals, totals[1:]):

        @cache
        def solve(P, remaining):
            low, h = bounds(P)
            if t < low or t >= h:
                return (0,) * 4
            sums = [sum(W[i][j] for i in P if T[i] > t) for j in remaining]
            fixed = len(remaining) - max(sums.count(s) for s in sums)
            # independent subset test by transcript
            brute = next(
                len(S)
                for S in sets(remaining)
                if all(not (bounds(g)[0] <= t < bounds(g)[1]) for g in groups(P, S))
            )
            assert brute == fixed
            two = pivot = adaptive = fixed
            for S in sets(remaining):
                if len(S) >= two and len(S) > 1:
                    break
                J = tuple(j for j in remaining if j not in S)
                vals = [solve(g, J) for g in groups(P, S)]
                two = min(two, len(S) + max(v[0] for v in vals))
                if len(S) == 1:
                    pivot = min(pivot, 1 + max(v[0] for v in vals))
                    adaptive = min(adaptive, 1 + max(v[3] for v in vals))
            assert adaptive <= two <= pivot <= fixed
            return fixed, pivot, two, adaptive

        yield (t, u - 1, *solve(root, keys))
        solve.cache_clear()
    groups.cache_clear()
    bounds.cache_clear()


def run(path, out):
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == DATA_SHA256
    A, B = views(path)
    days = sorted(A)
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow("date other residue n low high fixed pivot two adaptive".split())
        for d, e in zip(days, days[1:] + days[:1]):
            for r in range(64):
                keys = [i for i in range(1, 264) if i % 64 == r]
                for row in sweep([A[d].get(i, 0) for i in keys], [B[e].get(i, 0) for i in keys]):
                    w.writerow((d, e, r, len(keys), *row))


if __name__ == "__main__":
    run(*sys.argv[1:])
