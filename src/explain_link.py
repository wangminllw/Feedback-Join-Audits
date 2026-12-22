from link import data
import csv
import sys

A = {y: (a, g) for y, a, g in data(sys.argv[1])}
for r in csv.DictReader(open("link.csv")):
    if r["rank"] != "1" or r["envelope"] == r["feedback"]:
        continue
    a, G = A[r["year"]]
    i = int(r["offset"])
    n = int(r["B"])
    g = G[i : i + n]
    assert int(r["fixed"]) == n * (len(a) - 1)
    t = n * int(r["cap_per_source"]) - sum(a[j] for o, j in g if j == o[0])
    H = [a[: o[0]] + a[o[0] + 1 :] for o, j in g if j != o[0]]
    assert len(H) == 2
    gaps = [t - max(y for y in h if y <= t) for h in H]
    q = [sum(v > g for v in h) for h, g in zip(H, gaps[::-1])]
    assert n + sum(q) == int(r["feedback"])
    print(r["year"], n, i, "residual", t, "gaps", gaps, "probes", q, "total", n + sum(q))
