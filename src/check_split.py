"""Rebuild the tied-plan choices by feasible reply groups and brute-force second sets."""

from itertools import combinations, permutations
from collections import defaultdict
import sys
import csv
from bench_weighted_budgets import views

A, B = views(sys.argv[1])
last = None
tested = 0
for x, y in zip(
    csv.DictReader(open("frontier.csv")), csv.DictReader(open("split.csv")), strict=True
):
    d, e, r, t = x["date"], x["other"], int(x["residue"]), int(x["low"])
    if last != (d, r):
        last = d, r
        zone_ids = tuple(i for i in range(1, 264) if i % 64 == r)
        true = tuple(B[e].get(i, 0) for i in zone_ids)
        W = sorted(set(permutations(true)))
        idx = W.index(true)
        J = [sum(A[d].get(i, 0) * v for i, v in zip(zone_ids, w)) for w in W]
        part = {}
        children = {}
        for size in range(1, len(zone_ids) + 1):
            for S in combinations(range(len(zone_ids)), size):
                G = defaultdict(list)
                for i, w in enumerate(W):
                    G[tuple(w[j] for j in S)].append(i)
                part[S] = [set(z) for z in G.values()]
        for S, P in part.items():
            if len(S) >= len(zone_ids):
                continue
            for h, z in enumerate(P):
                children[S, h] = [
                    (len(F), [(min(J[i] for i in g), max(J[i] for i in g)) for g in G if g <= z])
                    for F, G in part.items()
                    if set(S) <= set(F)
                ]
    cost = {}
    fixed = []
    for S, P in part.items():
        if len(S) == len(zone_ids):
            continue
        cost[S] = [
            next(k for k, bounds in children[S, h] if all(t < u or t >= v for u, v in bounds))
            for h in range(len(P))
        ]
        if max(cost[S]) == len(S):
            fixed.append(S)
    k = min(map(len, fixed))
    assert k == int(x["fixed"])

    def best(split, limit):
        vals = []
        for S, C in cost.items():
            if max(C) > limit:
                continue
            if split:
                if not any(len(F) == k and set(S) <= set(F) for F in fixed):
                    continue
                C = [len(S) if c == len(S) else k for c in C]
            vals.append(
                (
                    sum(c * len(z) for c, z in zip(C, part[S])),
                    S,
                    next(c for c, z in zip(C, part[S]) if idx in z),
                )
            )
        return min(vals)[2]

    assert [best(True, k), best(False, int(x["two"])), best(False, k)] == [
        int(y[v]) for v in ["split_reads", "aligned_reads", "relaxed_reads"]
    ]
    tested += 1
print(tested, "cut-level split and adaptive counts independently matched by enumeration.")
