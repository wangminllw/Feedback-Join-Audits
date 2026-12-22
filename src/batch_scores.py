"""Compile exact fixed plans across all ambiguous integer caps, for small explicit games.
Provide an iterable of buckets, each (left dict, right multiset, charges dict).
Bucket keys must be disjoint. Time after enumeration O(N log N + n N).
"""

from itertools import groupby, product, permutations, combinations
from operator import itemgetter


def compile_batches(buckets):
    keys = []
    left = []
    charges = []
    domains = []
    ranges = []
    for A, B, c in buckets:
        B = tuple(B)
        if len(A) != len(B) or not A or any(c[i] < 0 for i in A):
            raise ValueError("invalid bucket")
        ranges.append(range(len(keys), len(keys) + len(A)))
        for i in sorted(A, key=A.get):
            keys.append(i)
            left.append(A[i])
            charges.append(c[i])
        domains.append(distinct(B))
    if len(keys) != len(set(keys)):
        raise ValueError("keys overlap")
    W = []
    mom = [0] * len(keys)
    for v in product(*domains):
        w = tuple(x for b in v for x in b)
        W.append((sum(x * y for x, y in zip(w, left)), w))
        for i, x in enumerate(w):
            mom[i] += x
    W.sort(key=itemgetter(0))
    count = 0
    for cap, G in groupby(W, key=itemgetter(0)):
        for _, w in G:
            count += 1
            for i, x in enumerate(w):
                mom[i] -= x
        if count == len(W):
            return
        keep = set()
        for R in ranges:
            classes = [tuple(g) for _, g in groupby(R, key=mom.__getitem__)]
            keep.update(max(classes, key=lambda cls: sum(charges[i] for i in cls)))
        yield (
            cap,
            W[count][0] - 1,
            tuple(k for i, k in enumerate(keys) if i not in keep),
            sum(c for i, c in enumerate(charges) if i not in keep),
        )


def distinct(B):
    from collections import Counter

    counts = Counter(B)

    def dfs(prefix):
        if len(prefix) == len(B):
            yield tuple(prefix)
            return
        for k in counts:
            if counts[k]:
                counts[k] -= 1
                prefix.append(k)
                yield from dfs(prefix)
                prefix.pop()
                counts[k] += 1

    yield from dfs([])


if __name__ == "__main__":
    import random

    rng = random.Random(74)
    m = 0
    for _ in range(100):
        a = rng.choices(range(6), k=6)
        b = rng.choices(range(4), k=6)
        c = dict(enumerate(rng.choices(range(5), k=6)))
        buckets = [({i: a[i] for i in range(j, j + 3)}, b[j : j + 3], c) for j in (0, 3)]
        worlds = [x + y for x, y in product(set(permutations(b[:3])), set(permutations(b[3:])))]
        J = {w: sum(i * j for i, j in zip(a, w)) for w in worlds}
        cuts = sorted(set(J.values()))
        res = list(compile_batches(buckets))
        assert [(low, h + 1) for low, h, S, z in res] == list(zip(cuts, cuts[1:]))
        for t, u, S, cost in res:

            def ok(P):
                z = {}
                for w, j in J.items():
                    if z.setdefault(tuple(w[i] for i in P), j > t) != (j > t):
                        return False
                return True

            assert ok(S) and cost == sum(c[i] for i in S) == min(
                sum(c[i] for i in P) for k in range(7) for P in combinations(range(6), k) if ok(P)
            )
            m += 1
    print(m, "cuts across 100 two-bucket games passed, including ties and zero charges")
