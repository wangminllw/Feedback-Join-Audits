"""Check weighted static and adaptive worst cases independently in small worlds."""

from argparse import ArgumentParser
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path
from random import Random

from weighted_audit import weighted_plans


def verify(output):
    rng = Random(321214)
    cases = 0
    for n in range(1, 7):
        for _ in range(28):
            left = tuple(sorted(rng.randrange(5) for _ in range(n)))
            right = tuple(rng.randrange(5) for _ in range(n))
            costs = tuple(rng.randrange(5) for _ in range(n))
            worlds = tuple(sorted(set(permutations(right))))
            targets = tuple(sum(a * b for a, b in zip(left, world)) for world in worlds)
            budget = min(8, sum(costs))

            @lru_cache(maxsize=None)
            def optimize(choices, paid, mask):
                values = [targets[w] for w in choices]
                best = max(values) - min(values)
                for i in range(n):
                    if mask & (1 << i) or costs[i] > paid:
                        continue
                    answers = set(worlds[w][i] for w in choices)
                    best = min(
                        best,
                        max(
                            optimize(
                                tuple(w for w in choices if worlds[w][i] == answer),
                                paid - costs[i],
                                mask | (1 << i),
                            )
                            for answer in answers
                        ),
                    )
                return best

            public = dict(enumerate(left))
            options = weighted_plans(public, right, dict(enumerate(costs)), budget)
            for cap, plan in enumerate(options):
                names = plan.inspected
                assert sum(costs[i] for i in names) <= cap
                groups = {}
                for world, target in zip(worlds, targets):
                    answers = tuple(world[i] for i in names)
                    groups.setdefault(answers, []).append(target)
                realized = max(max(totals) - min(totals) for totals in groups.values())
                assert realized == plan.worst_width == optimize(tuple(range(len(worlds))), cap, 0)
                cases += 1
    base = {0: 0, 1: 1, 2: 2, 3: 3}
    witness = weighted_plans(base, [0, 1, 2, 3], {0: 3, 1: 1, 2: 1, 3: 3}, 2)
    assert witness[0].worst_width == 10 and witness[2].worst_width == 9
    assert set(witness[2].inspected) <= {1, 2} and witness[2].inspected
    summary = dict(seed=321214, exact_adaptive_cells=cases, noncontiguous_witness=[10, 9])
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
