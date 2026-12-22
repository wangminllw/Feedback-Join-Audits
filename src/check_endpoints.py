"""Recompute the introductory figure, threshold witness, and cap differences."""

from pathlib import Path
import csv
from itertools import permutations
from collections import Counter


def products(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    a = (0, 6, 7, 8)
    worlds = {b: products(a, b) for b in permutations((0, 1, 3, 5))}
    for i in (0, 3):
        pairs = []
        for x in (0, 1, 3, 5):
            v = [j for b, j in worlds.items() if b[i] == x]
            pairs.append((min(v), max(v)))
        assert pairs == (
            [(59, 67), (51, 61), (37, 47), (25, 31)]
            if i == 0
            else [(25, 53), (26, 61), (30, 65), (46, 67)]
        )
        print("Figure 1:", i, pairs)
    for b in set(permutations((4, 4, 6, 7))):
        assert (products((1, 3, 4, 7), b) <= 72) == (
            (b[0] == 6 and b[1] == 7) or (b[0] == 7 and b[3] == 4)
        )
    with Path(__file__).with_name("budget-metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    compare = Counter()
    for a, b in zip(rows[1::3], rows[2::3]):
        assert a["method"] == "minimax_dp" and b["method"] == "largest_dp"
        assert all(
            a[k] == b[k] for k in ("case", "buckets", "fraction", "matched_budget", "join_count")
        )

        def verdict(r, t):
            if int(r["upper"]) <= t:
                return "buffer"
            if int(r["lower"]) > t:
                return "excess"
            return "open"

        for i in range(15, 21):
            v = verdict(a, 2**i)
            assert v == verdict(b, 2**i)
            compare[v] += 1
        if (a["lower"], a["upper"]) != (b["lower"], b["upper"]):
            print(
                "Different endpoints:",
                a["case"],
                a["buckets"],
                a["spent"],
                a["lower"],
                a["upper"],
                b["lower"],
                b["upper"],
            )
            assert (
                int(a["lower"]) - int(b["lower"]) == 405
                and int(a["upper"]) - int(b["upper"]) == 111
            )
            compare["different"] += 1
    assert compare == Counter(buffer=138, excess=29, open=25, different=1)
    print("TPC-H comparison:", compare)


if __name__ == "__main__":
    main()
