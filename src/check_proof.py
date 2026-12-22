"""Independent finite game enumeration for the join audit theorem."""

from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random
import json
import sys

from join_audit import allocate, interval, observed_interval, policies


@lru_cache(maxsize=None)
def game(left, right, budget):
    """Exhaust both first-query and reply choices in a deterministic game."""
    if not budget or len(left) <= 1:
        lo, hi = interval(left, right)
        return hi - lo
    return min(
        max(
            game(left[:i] + left[i + 1 :], right[:j] + right[j + 1 :], budget - 1)
            for j in range(len(right))
            if not j or right[j] != right[j - 1]
        )
        for i in range(len(left))
        if not i or left[i] != left[i - 1]
    )


def oblivious_oracle(left, right, k):
    n = len(left)
    ranges = []
    for left_indices in combinations(range(n), n - k):
        kept_left = tuple(left[i] for i in left_indices)
        worst_width = 0
        for right_indices in combinations(range(n), n - k):
            lo, hi = interval(kept_left, tuple(right[j] for j in right_indices))
            worst_width = max(worst_width, hi - lo)
        ranges.append(worst_width)
    return min(ranges)


def main(path):
    rng = Random(310327)
    evidence = dict(
        seed=310327,
        inventory_pairs=0,
        audit_budget_cells=0,
        full_permutation_cells=0,
        cross_bucket_cells=0,
        realized_audit_intervals=0,
    )
    for n in range(1, 8):
        for replication in range(28):
            left = tuple(sorted(rng.choices(range(1, 31), k=n)))
            right = tuple(sorted(rng.choices(range(1, 31), k=n)))
            named = dict(enumerate(left))
            plans = policies(named, right)
            actual = dict(zip(named, rng.sample(right, n)))
            true = sum(named[i] * actual[i] for i in named)
            if n <= 6 and replication < 7:
                options = [sum(x * y for x, y in zip(left, order)) for order in permutations(right)]
                assert interval(left, right) == (min(options), max(options))
                evidence["full_permutation_cells"] += 1
            for k, plan in enumerate(plans):
                assert plan.worst_width == game(left, right, k) == oblivious_oracle(left, right, k)
                lower, upper = observed_interval(
                    named, right, {key: actual[key] for key in plan.inspected}
                )
                assert lower <= true <= upper and upper - lower <= plan.worst_width
                evidence["audit_budget_cells"] += 1
                evidence["realized_audit_intervals"] += 1
            evidence["inventory_pairs"] += 1

    for i in range(30):
        cases = []
        for n in (3, 4, 5):
            left = dict(enumerate(rng.choices(range(1, 20), k=n)))
            right = rng.choices(range(1, 20), k=n)
            cases.append(policies(left, right))
        for budget in range(13):
            predicted, sizes = allocate(cases, budget)
            brute = min(
                sum(case[k].worst_width for case, k in zip(cases, selection))
                for selection in product(*(range(len(case)) for case in cases))
                if sum(selection) <= budget
            )
            assert predicted == brute and sum(sizes) <= budget
            evidence["cross_bucket_cells"] += 1
    path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
