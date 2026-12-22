"""Independent checks of weighted batches, minimum cost of two rounds, and the worked example."""

from itertools import combinations, permutations
import random
from collections import defaultdict


def subsets(indices):
    for k in range(len(indices) + 1):
        yield from combinations(indices, k)


def grouping(W, S):
    d = defaultdict(list)
    for w in W:
        d[tuple(w[i] for i in S)].append(w)
    return list(d.values())


def check(a, b, c, t):
    indices = tuple(range(len(a)))
    W = tuple(set(permutations(b)))
    label = {w: sum(i * j for i, j in zip(a, w)) > t for w in W}

    def price(S):
        return sum(c[j] for j in S)

    def both(P, J):
        z = defaultdict(int)
        for i in J:
            z[sum(w[i] for w in P if label[w])] += c[i]
        opt = price(J) - max(z.values(), default=0)
        brute = min(
            price(S)
            for S in subsets(J)
            if all(len({label[w] for w in g}) == 1 for g in grouping(P, S))
        )
        assert opt == brute
        return opt

    f = both(W, indices)
    V = {}
    for S in subsets(indices):
        J = tuple(i for i in indices if i not in S)
        V[S] = price(S) + max(both(P, J) for P in grouping(W, S))
    assert V[()] == f
    return f, V


if __name__ == "__main__":
    rng = random.Random(3227)
    for n in range(2, 7):
        for _ in range(24):
            a = sorted(rng.choices(range(7), k=n))
            b = sorted(rng.choices(range(4), k=n))
            c = rng.choices(range(5), k=n)
            t = rng.randint(
                sum(i * j for i, j in zip(a, b[::-1])) - 1, sum(i * j for i, j in zip(a, b))
            )
            check(a, b, c, t)
    a = (27, 47, 13, 84, 2)
    b = (39, 60, 135, 153, 231)
    for t in [16845, 16874]:
        f, V = check(a, b, (1,) * 5, t)
        assert (
            f == 4
            and min(v for S, v in V.items() if len(S) == 1) == 4
            and V[(0, 1)] == min(V.values()) == 3
        )
        label = {w: sum(i * j for i, j in zip(a, w)) > t for w in permutations(b)}
        counts = [0, 0, 0]
        for g in grouping(label, (0, 1)):
            if len({label[w] for w in g}) == 1:
                counts[0] += 1
                continue
            j = 4 if set(g[0][:2]) == {135, 153} else 3
            counts[j - 2] += 1
            assert all(len({label[w] for w in h}) == 1 for h in grouping(g, (j,)))
        assert counts == [8, 10, 2]
    print(
        "120 weighted games including zero prices passed. Worked example verified at both endpoints: 8 stops, 10 query 193, 2 query 257."
    )
