"""Self-contained finite checks and counting conventions for the round frontier."""

from itertools import permutations, product, combinations
from collections import Counter, defaultdict
import csv
import json
import sys
import statistics
from pathlib import Path


def gadget():
    W = set(permutations((0, 0, 1, 2)))
    J = lambda w: sum(i * x for i, x in enumerate(w))
    for i, j in combinations(range(4), 2):
        assert any(
            (J(w) > 6)
            != (J(tuple(w[j] if k == i else w[i] if k == j else w[k] for k in range(4))) > 6)
            for w in W
        )
    for w in W:
        z = w[3]
        s = -1 if z == 0 else (1 if w[2] == 2 else -1) if z == 1 else int(w[0] == 0)
        assert s == int(J(w) > 6) - int(J(w) < 6)
    for m in range(1, 5):
        for v in product(W, repeat=m):
            assert (sum((J(w) - 6) * 9**i for i, w in enumerate(v)) > 0) == (
                next((J(w) for w in v[::-1] if J(w) != 6), 6) > 6
            )
    for m in range(1, 9):
        coeff = sum(
            (-1) ** sum(bits)
            for bits in product([0, 1], repeat=2 * m)
            if sum((bits[2 * i] - 2 * bits[2 * i + 1]) * 9**i for i in range(m)) > 0
        )
        assert coeff == -1


def summary(root):
    R = list(csv.DictReader(open(root / "frontier.csv")))
    V = list(csv.DictReader(open(root / "actual.csv")))
    assert len(R) == len(V)
    G = defaultdict(list)
    C = Counter()
    A = Counter()
    for x, y in zip(R, V):
        assert (x["date"], x["residue"], x["low"]) == (y["date"], y["residue"], y["cap"])
        G[x["date"], x["residue"]].append(x)
        C[tuple(x[j] for j in ["n", "fixed", "pivot", "two", "adaptive"])] += 1
        assert x["fixed"] == y["fixed_reads"]
        A[int(y["fixed_reads"]) - int(y["two_reads"])] += 1
    for g in G.values():
        assert all(int(x["high"]) + 1 == int(y["low"]) for x, y in zip(g, g[1:]))
    for x in csv.DictReader(open(root / "taxi-threshold-metrics.csv")):
        (z,) = [
            z
            for z in G[x["left_day"], x["bucket"]]
            if int(z["low"]) <= int(x["threshold"]) <= int(z["high"])
        ]
        assert (z["adaptive"], z["fixed"]) == (x["adaptive"], x["fixed"])
    ans = dict(
        buckets=len(G),
        cuts=len(R),
        n_fixed_pivot_two_adaptive={"/".join(k): v for k, v in sorted(C.items())},
        actual_saved=dict(A),
        actual_rounds=dict(Counter(x["rounds"] for x in V)),
        approved=sum(int(x["approve"]) for x in V),
    )
    for j in ("pivot", "two", "adaptive"):
        p = lambda x: int(x[j]) < int(x["fixed"])
        width = lambda x: int(x["high"]) - int(x["low"]) + 1
        ans[j] = dict(
            wins=sum(map(p, R)),
            buckets=sum(any(map(p, g)) for g in G.values()),
            uniform_integer=statistics.mean(
                sum(width(x) * p(x) for x in g) / sum(map(width, g)) for g in G.values()
            ),
        )
    return ans


if __name__ == "__main__":
    gadget()
    print(json.dumps(summary(Path(sys.argv[1])), indent=2, sort_keys=True))
