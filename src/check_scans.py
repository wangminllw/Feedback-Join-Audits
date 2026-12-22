from link import data
from support import plan, scan
import csv
import sys

D = {y: (a, g) for y, a, g in data(sys.argv[1])}
n = 0
for z in csv.DictReader(open("link.csv")):
    a, G = D[z["year"]]
    i, B, k, t = map(int, [z["offset"], z["B"], z["rank"], z["cap_per_source"]])
    t *= B
    g = G[i : i + B]
    F = plan([a] * B, t, [-1] * B)
    if k == 1:
        assert scan([a] * B, t, [-1] * B) == F
    first = [set([j for j in order if j in f][:k]) for (order, _), f in zip(g, F)]
    for (_, j), s in zip(g, first):
        if j in s:
            t -= a[j]
    H = [
        [v for j, v in enumerate(a) if j not in s] for s, (_, hit) in zip(first, g) if hit not in s
    ]
    assert plan(H, t, [-1] * len(H)) == scan(H, t, [-1] * len(H))
    n += 1
print(
    n, "endpoint scans agree on requested indices (one initial scan per task plus all residuals)."
)
