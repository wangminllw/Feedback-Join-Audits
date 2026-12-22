"""Independent full-assignment oracle for adaptive and fixed threshold decisions."""

from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations, permutations
import json
from pathlib import Path
from random import Random

from decision_audit import adaptive_threshold, fixed_threshold


def check(output):
    rng = Random(321312)
    cases = strict = 0
    witness = None
    for n in range(3, 7):
        for _ in range(45):
            left = tuple(sorted(rng.randrange(8) for _ in range(n)))
            right = tuple(sorted(rng.randrange(8) for _ in range(n)))
            worlds = tuple(sorted(set(permutations(right))))
            totals = tuple(sum(a * b for a, b in zip(left, world)) for world in worlds)
            threshold = rng.randint(min(totals), max(totals))
            suits = tuple(count <= threshold for count in totals)
            if cases % 2:
                charges = tuple(rng.randrange(1, 6) for _ in range(n))
            else:
                charges = (1,) * n

            @lru_cache(maxsize=None)
            def minimax(outcomes, taken):
                if len({suits[i] for i in outcomes}) <= 1:
                    return 0
                answers = []
                for key in range(n):
                    if taken & (1 << key):
                        continue
                    distinct = set(worlds[i][key] for i in outcomes)
                    answers.append(
                        charges[key]
                        + max(
                            minimax(
                                tuple(i for i in outcomes if worlds[i][key] == degree),
                                taken | (1 << key),
                            )
                            for degree in distinct
                        )
                    )
                return min(answers)

            expected_adaptive = minimax(tuple(range(len(worlds))), 0)
            expected_fixed = sum(charges)
            for budget in range(n + 1):
                for queried in combinations(range(n), budget):
                    classes = {}
                    for i, world in enumerate(worlds):
                        label = tuple(world[key] for key in queried)
                        classes.setdefault(label, set()).add(suits[i])
                    if all(len(labels) == 1 for labels in classes.values()):
                        expected_fixed = min(expected_fixed, sum(charges[i] for i in queried))
            adaptive = adaptive_threshold(
                dict(enumerate(left)), right, threshold, dict(enumerate(charges))
            )
            fixed = fixed_threshold(
                dict(enumerate(left)), right, threshold, dict(enumerate(charges))
            )
            assert (adaptive[0], fixed[0]) == (expected_adaptive, expected_fixed)
            cases += 1
            strict += adaptive[0] < fixed[0]
            if adaptive[0] < fixed[0] and charges == (1,) * n and witness is None:
                witness = dict(
                    left=left, right=right, threshold=threshold, adaptive=adaptive, fixed=fixed
                )
    value = dict(seed=321312, cases=cases, strict_adaptive_improvements=strict, witness=witness)
    output.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(value))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    check(parser.parse_args().output)
