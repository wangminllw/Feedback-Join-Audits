"""Direct minimax search independent of the support routine."""

from itertools import product, combinations
from functools import cache
from support import plan, scan
import random
import json


def game(a, t, pins, c):
    probes = [(i, j) for i, b in enumerate(a) for j in range(len(b)) if j != pins[i]]
    worlds = list(product(*(range(len(b)) for b in a)))
    label = [sum(b[j] for b, j in zip(a, w)) > t for w in worlds]
    W = tuple(range(len(worlds)))

    @cache
    def d(P):
        if len({label[i] for i in P}) == 1:
            return 0
        return 1 + min(
            max(d(Y), d(N))
            for b, j in probes
            if (Y := tuple(i for i in P if worlds[i][b] == j))
            and (N := tuple(i for i in P if worlds[i][b] != j))
        )

    def ok(S):
        M = {}
        for w, g in zip(worlds, label):
            if M.setdefault(tuple(w[b] == j for b, j in S), g) != g:
                return False
        return True

    def cost(S):
        return sum(c[i][j] for i, j in S)

    S = [(b, j) for b, p in enumerate(plan(a, t, pins, c)) for j in p]
    assert scan(a, t, pins, c) == plan(a, t, pins, c)
    assert ok(S) and set(S) <= set(probes)
    assert not any(
        cost(z) < cost(S) and ok(z) for r in range(1 + len(probes)) for z in combinations(probes, r)
    )
    F = sum(map(len, plan(a, t, pins)))
    D = d(W)
    assert F <= 4 * D * D and D <= F
    return F, D


if __name__ == "__main__":
    r = random.Random(3253)
    tests = 0
    for i in range(300):
        a = [[r.randrange(7) for j in range(r.randint(2, 4))] for b in range(r.randint(1, 3))]
        pins = [r.choice([None] + list(range(len(b)))) for b in a]
        c = [[r.randrange(5) for v in b] for b in a]
        for t in set(
            [sum(map(min, a)) - 1, sum(map(max, a)), r.randint(sum(map(min, a)), sum(map(max, a)))]
        ):
            game(a, t, pins, c)
            tests += 1
    checks = []
    for B, k in [(2, 2), (2, 3), (3, 2)]:
        for pin in [None, -1]:
            a = [[2] + [1] * k + [0] * k for _ in range(B)]
            F, D = game(
                a, 2 * B - 2, [pin if pin is None else 2 * k] * B, [[1] * len(b) for b in a]
            )
            assert (F, D) == (B * (k + 1), B + k)
            for w in product(*[range(2 * k + 1) for _ in range(B)]):
                miss = [j for j, i in enumerate(w) if i]
                val = not miss or len(miss) == 1 and w[miss[0]] <= k
                assert val == (sum(b[i] for b, i in zip(a, w)) > 2 * B - 2)
            checks.append([B, k, pin, F, D])
    print(json.dumps(dict(caps=tests, checks=checks)))
