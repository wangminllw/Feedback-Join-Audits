"""Held-out Leipzig DBLP-ACM mapping; no-match is not a pair probe."""

import csv
import zipfile
import hashlib
import re
import sys
import itertools
import time
from fractions import Fraction
from support import plan


def tokens(s):
    return set(re.findall("[a-z0-9]+", s.lower()))


def data(path):
    assert (
        hashlib.sha256(open(path, "rb").read()).hexdigest()
        == "e37e7ed8e06722499e6d9e94583fdec279207b13ce6270a37595b6a5d594bc40"
    )
    z = zipfile.ZipFile(path)

    def read(n):
        return list(csv.DictReader(z.read(n + ".csv").decode("latin1").splitlines()))

    M = read("DBLP-ACM_perfectMapping")
    A = read("ACM")
    D = read("DBLP2")
    gold = {x["idACM"]: x["idDBLP"] for x in M}
    assert len(gold) == len(M) == 2224 and len(A) == 2294 and len(D) == 2616
    for year in sorted(set(x["year"] for x in A)):
        targets = sorted([x for x in D if x["year"] == year], key=lambda x: x["id"])
        domain = [x["id"] for x in targets] + [None]
        deg = [len([v for v in x["authors"].split(",") if v.strip()]) for x in targets] + [0]
        U = [tokens(x["title"]) for x in targets]
        group = []
        for x in sorted((x for x in A if x["year"] == year), key=lambda x: int(x["id"])):
            T = tokens(x["title"])
            order = sorted(
                range(len(U)), key=lambda i: -Fraction(len(T & U[i]), max(1, len(T | U[i])))
            )
            group.append((order, domain.index(gold.get(x["id"]))))
        yield year, deg, group


def bench(path, out):
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow(
            "year size offset B candidates cap_per_source rank first hits full fixed early local feedback count envelope fixed_us feedback_us".split()
        )
        for y, a, G in data(path):
            for size in (8, 32, 128, 0):
                for start in range(0, len(G), size or len(G)):
                    R = G[start : start + size] if size else G
                    B = len(R)
                    A = [a] * B
                    for rate in (1, 2, 3, 4):
                        cap = rate * B
                        s = time.perf_counter_ns()
                        F = plan(A, cap, [-1] * B)
                        us = (time.perf_counter_ns() - s) // 1000
                        fixed = sum(map(len, F))
                        for k in (1, 4, 16):
                            G1 = [
                                set(itertools.islice(filter(set(S).__contains__, r[0]), k))
                                for S, r in zip(F, R)
                            ]
                            initial = sum(map(len, G1))
                            hits = [t in s for s, (_, t) in zip(G1, R)]
                            t = cap - sum(a[r[1]] for h, r in zip(hits, R) if h)
                            J = [
                                [j for j in range(len(a)) if j not in s]
                                for s, h in zip(G1, hits)
                                if not h
                            ]
                            H = [[a[j] for j in g] for g in J]
                            stop = t < 0 or sum(max(b) for b in H) <= t
                            local = initial + (
                                0
                                if stop
                                else sum(len(S) - len(q) for S, h, q in zip(F, hits, G1) if not h)
                            )
                            s = time.perf_counter_ns()
                            L = plan(H, t, [-1] * len(H))
                            v = (time.perf_counter_ns() - s) // 1000
                            reads = initial + sum(map(len, L))
                            assert reads <= local <= fixed
                            top = sum(max(b) for b in H)
                            envelope = initial + (
                                0
                                if stop
                                else sum(sum(v + top - max(b) > t for v in b[:-1]) for b in H)
                            )
                            assert reads <= envelope
                            truth = [r[1] for r, h in zip(R, hits) if not h]
                            # simulate second answers and prove verdict from remaining intervals
                            lo = hi = cap - t
                            for g, b, requested, p in zip(J, H, L, truth):
                                S = {g[i] for i in requested}
                                hi += a[p] if p in S else max(a[j] for j in g if j not in S)
                                lo += a[p] if p in S else 0
                            actual = sum(a[t0] for _, t0 in R)
                            assert lo <= actual <= hi and (hi <= cap or lo > cap)
                            w.writerow(
                                [
                                    y,
                                    size,
                                    start,
                                    B,
                                    len(a) - 1,
                                    rate,
                                    k,
                                    initial,
                                    sum(hits),
                                    B * (len(a) - 1),
                                    fixed,
                                    int(stop),
                                    local,
                                    reads,
                                    actual,
                                    envelope,
                                    us,
                                    v,
                                ]
                            )


if __name__ == "__main__":
    bench(*sys.argv[1:])
