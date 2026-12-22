"""Split the same optimal fixed set into two batches with early stopping.
Choose fixed set and split by uniform-world average among worst-optimal fixed batches.
This assumption only breaks ties; actual labels are held out until scoring.
"""

from itertools import combinations, permutations
from bench_weighted_budgets import views
import csv
import sys


def run(path, out):
    A, B = views(path)
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow(
            "date bucket cap split_reads reactive_reads split_rounds aligned_reads relaxed_reads".split()
        )
        last = None
        for x, y in zip(
            csv.DictReader(open("frontier.csv")), csv.DictReader(open("actual.csv")), strict=True
        ):
            d, e, r, t, k = x["date"], x["other"], int(x["residue"]), int(x["low"]), int(x["fixed"])
            if last != (d, r):
                last = d, r
                K = [i for i in range(1, 264) if i % 64 == r]
                a = [A[d].get(i, 0) for i in K]
                real = tuple(B[e].get(i, 0) for i in K)
                W = sorted(set(permutations(real)))
                indices = range(len(K))
                T = [sum(i * j for i, j in zip(a, b)) for b in W]
                code = {}
                parts = {}
                for h in range(1, len(K)):
                    for S in combinations(indices, h):
                        groups = {}
                        for i, b in enumerate(W):
                            groups.setdefault(tuple(b[j] for j in S), []).append(i)
                        parts[S] = list(groups.values())
                        code[S] = [
                            (min(T[i] for i in v), max(T[i] for i in v), len(v))
                            for v in groups.values()
                        ]
            undec = {S: sum(n for low, u, n in v if low <= t < u) for S, v in code.items()}
            score, first, F = min(
                (len(S) * len(W) + (k - len(S)) * undec[S], S, F)
                for F in combinations(indices, k)
                if not undec[F]
                for h in range(1, k + 1)
                for S in combinations(F, h)
            )
            # For a first transcript, count the largest equal-moment class.
            menus = []
            for S in code:
                if len(S) > k:
                    continue
                J = [i for i in indices if i not in S]
                costs = []
                for v in parts[S]:
                    M = [sum(W[i][j] for i in v if T[i] > t) for j in J]
                    costs.append(len(K) - max(M.count(z) for z in M))
                menus.append(
                    (max(costs), sum(q * len(v) for q, v in zip(costs, parts[S])), S, costs)
                )

            def choose(limit):
                avg, Z, cost = min(
                    (avg, Z, cost) for worst, avg, Z, cost in menus if worst <= limit
                )
                return next(
                    q for v, q in zip(parts[Z], cost) if all(W[v[0]][j] == real[j] for j in Z)
                )

            assert min(z[0] for z in menus) == int(x["two"])
            S = first
            assert set(S) <= set(F)
            P = [T[i] for i, b in enumerate(W) if all(b[j] == real[j] for j in S)]
            wait = min(P) <= t < max(P)
            assert not wait or len(S) < k
            w.writerow(
                (
                    d,
                    r,
                    t,
                    k if wait else len(S),
                    y["two_reads"],
                    1 + int(wait),
                    choose(int(x["two"])),
                    choose(k),
                )
            )


if __name__ == "__main__":
    run(*sys.argv[1:])
