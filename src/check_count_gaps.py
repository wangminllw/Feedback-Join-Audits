"""Verify the binary reachability method and the general sorted-swap bound."""

from argparse import ArgumentParser
from itertools import combinations, permutations
import json
from pathlib import Path
from random import Random

from attainable_counts import binary_equality


def verify(output):
    rng = Random(321510)
    binary = permutations_checked = holes = 0
    for n in range(2, 8):
        for _ in range(18):
            a = sorted(rng.randrange(12) for _ in range(n))
            b = sorted(rng.randrange(8) for _ in range(n))
            totals = sorted(
                {sum(x * y for x, y in zip(a, ordering)) for ordering in set(permutations(b))}
            )
            step_limit = max(y - x for x, y in zip(a, a[1:])) * (b[-1] - b[0])
            assert all(right - left <= step_limit for left, right in zip(totals, totals[1:]))
            permutations_checked += 1
            holes += len(totals) != totals[-1] - totals[0] + 1
            for count in range(n + 1):
                attainable = {sum(keys) for keys in combinations(a, count)}
                for target in range(sum(a) + 1):
                    assert binary_equality(a, count, target) == (target in attainable)
                    binary += 1
    summary = dict(
        seed=321510,
        binary_queries=binary,
        permutation_cases=permutations_checked,
        cases_with_holes=holes,
    )
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
