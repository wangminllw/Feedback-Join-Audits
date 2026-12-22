"""Finite validation of the two-phase DP and two complexity reductions.

Run "python check_phase.py result.json" in this directory. No external
libraries or data files are needed. The reference oracle constructs all
hidden assignments, partitions them by actual observed transcripts and
computes exact widths from the resulting possible join totals. It never
calls a folded-width, endpoint, or central-deletion routine.
"""

from argparse import ArgumentParser
from itertools import combinations, permutations
import json
from math import comb
from pathlib import Path
from random import Random

from phase_audit import phase_widths, phase_plans, weighted_phase_plans


def require(ok, context):
    if not ok:
        raise AssertionError(context)


def subsets(n, k):
    for j in range(k + 1):
        yield from combinations(range(n), j)


def transcript_widths(left, worlds, requests):
    """Compute every requested plan's worst width by direct possible worlds."""
    targets = tuple(sum(a * b for a, b in zip(left, w)) for w in worlds)
    out = {}
    for names in requests:
        groups = {}
        for w, target in zip(worlds, targets):
            transcript = tuple(w[i] for i in names)
            groups.setdefault(transcript, []).append(target)
        out[names] = max(max(t) - min(t) for t in groups.values())
    return out


def check_phase():
    rng = Random(32001)
    cells = 0
    plans = 0
    for n in range(1, 7):
        for trial in range(40):
            a = tuple(rng.randrange(5) for _ in range(n))
            b = tuple(rng.randrange(5) for _ in range(n))
            gamma = tuple(rng.randrange(5) for _ in range(n))
            worlds = sorted(set(permutations(b)))
            widths = transcript_widths(a, worlds, subsets(n, n))
            plans += len(widths)
            costs = {p: sum(gamma[i] for i in p) for p in widths}
            keys = tuple("key_%d" % i for i in range(n))
            bucket = (dict(zip(keys, a)), b, dict(zip(keys, gamma)))
            options = weighted_phase_plans(*bucket, 8)
            scores = phase_widths([bucket], 8)
            for cap in range(9):
                best = min(w for p, w in widths.items() if costs[p] <= cap)
                answer = options[cap]
                chosen = tuple(sorted(keys.index(k) for k in answer.inspected))
                require(
                    chosen in costs
                    and costs[chosen] <= cap
                    and widths[chosen] == answer.worst_width == scores[cap] == best,
                    ("two-phase", n, trial, cap, chosen, answer, best),
                )
                cells += 1
    return dict(
        seed=32001,
        sizes=[1, 2, 3, 4, 5, 6],
        trials_per_size=40,
        degrees_and_costs="uniform integers 0..4",
        caps=list(range(9)),
        distinct_instance_plan_pairs=plans,
        tested_caps=cells,
    )


def check_knapsack():
    rng = Random(32002)
    publisher_cells = 0
    cells = 0
    plans = 0
    for n in range(1, 6):
        right = (0,) * n + (1,) * n
        worlds = [
            tuple(int(i in ones) for i in range(2 * n)) for ones in combinations(range(2 * n), n)
        ]
        for trial in range(20):
            values = tuple(rng.randint(1, 12) for _ in range(n))
            prices = tuple(rng.randint(1, 5) for _ in range(n))
            a = values + (0,) * n
            widths = transcript_widths(a, worlds, subsets(n, n))
            # Publisher's true world has zeros on the items and ones
            # on the dummies. Compute every packet's upper endpoint
            # directly, conditioning on the reported item zeros.
            totals = [sum(x * y for x, y in zip(a, world)) for world in worlds]
            upper = {
                s: max(t for w, t in zip(worlds, totals) if all(w[i] == 0 for i in s))
                for s in widths
            }
            for names, width in widths.items():
                require(
                    upper[names] == width == sum(v for i, v in enumerate(values) if i not in names),
                    ("knapsack plan", n, trial, names),
                )
                plans += 1
            for cap in range(9):
                item_sets = (s for s in subsets(n, n) if sum(prices[i] for i in s) <= cap)
                best = max(sum(values[i] for i in s) for s in item_sets)
                gamma = prices + (cap + 1,) * n
                answer = weighted_phase_plans(
                    dict(enumerate(a)), right, dict(enumerate(gamma)), cap
                )[cap]
                chosen = tuple(sorted(answer.inspected))
                require(
                    chosen in widths
                    and sum(gamma[i] for i in chosen) <= cap
                    and widths[chosen] == answer.worst_width == sum(values) - best,
                    ("knapsack decision", n, trial, cap, chosen, answer, best),
                )
                # Try each nontrivial knapsack profit goal P at cap B:
                # a publisher packet certifies J <= sum(values)-P iff
                # the corresponding knapsack decision has a solution.
                cheapest_upper = min(upper[s] for s in upper if sum(prices[i] for i in s) <= cap)
                for target in range(1, sum(values) + 1):
                    require(
                        (cheapest_upper <= sum(values) - target) == (best >= target),
                        ("publisher", n, trial, cap, target),
                    )
                    publisher_cells += 1
                cells += 1
    return dict(
        publisher_threshold_cells=publisher_cells,
        seed=32002,
        item_counts=[1, 2, 3, 4, 5],
        trials_per_size=20,
        values="uniform integers 1..12",
        prices="uniform integers 1..5",
        caps=list(range(9)),
        distinct_instance_item_subsets=plans,
        tested_caps=cells,
    )


def check_chain():
    from itertools import product

    rng = Random(32003)
    cells = 0
    for trial in range(100):
        buckets, options, prices = [], [], {}
        offset = 0
        for j in range(2 + (trial % 2)):
            size = rng.randint(1, 4)
            a = tuple(rng.randrange(5) for _ in range(size))
            b = tuple(rng.randrange(5) for _ in range(size))
            keys = tuple(range(offset, offset + size))
            offset += size
            gamma = {key: rng.randrange(5) for key in keys}
            prices.update(gamma)
            buckets.append((dict(zip(keys, a)), b, gamma))
            local = transcript_widths(a, sorted(set(permutations(b))), subsets(size, size))
            options.append({tuple(keys[i] for i in s): w for s, w in local.items()})
        # Enumerate the Cartesian product of independently chosen plans.
        widths = {
            sum(s, ()): sum(menu[names] for menu, names in zip(options, s))
            for s in product(*options)
        }
        costs = {p: sum(prices[i] for i in p) for p in widths}
        answers = phase_plans(buckets, 8)
        scores = phase_widths(buckets, 8)
        for cap in range(9):
            best = min(w for p, w in widths.items() if costs[p] <= cap)
            chosen = tuple(sorted(answers[cap].inspected))
            require(
                chosen in costs
                and costs[chosen] <= cap
                and widths[chosen] == scores[cap] == answers[cap].worst_width == best,
                ("chain", trial, cap, chosen, best),
            )
            cells += 1
    return dict(
        seed=32003,
        trials=100,
        alternating_buckets=[2, 3],
        sizes="1..4",
        degrees_and_costs="uniform integers 0..4",
        caps=list(range(9)),
        tested_caps=cells,
    )


def check_clique():
    # Group the possible worlds once per graph size. Every edge induces a
    # binary consumer. For a particular graph, sum its consumers' marginal
    # widths *within a single transcript*, then maximize over transcripts.
    graphs = cells = plans = 0
    for n in range(2, 6):
        m = n + 3
        edges = list(combinations(range(n), 2))
        worlds = [tuple(int(i == j) for i in range(m)) for j in range(m)]
        totals = [tuple(w[u] + w[v] for u, v in edges) for w in worlds]
        table = {}
        for names in subsets(m, n):
            groups = {}
            for w, targets in zip(worlds, totals):
                groups.setdefault(tuple(w[i] for i in names), []).append(targets)
            table[names] = [
                tuple(max(t) - min(t) for t in zip(*group)) for group in groups.values()
            ]
        for edge_ids in subsets(len(edges), len(edges)):
            graphs += 1
            graph = {edges[i] for i in edge_ids}
            optimum = [len(graph)] * (n + 1)
            for names, widths in table.items():
                value = max(sum(row[i] for i in edge_ids) for row in widths)
                internal = sum(u in names and v in names for u, v in graph)
                require(value == len(graph) - internal, ("edge identity", n, edge_ids, names))
                optimum[len(names)] = min(optimum[len(names)], value)
                plans += 1
            for k in range(2, n + 1):
                exists = any(
                    all(pair in graph for pair in combinations(vertices, 2))
                    for vertices in combinations(range(n), k)
                )
                target = len(graph) - comb(k, 2)
                require(
                    (min(optimum[: k + 1]) <= target) == exists, ("clique decision", n, edge_ids, k)
                )
                cells += 1
    return dict(
        vertices=[2, 3, 4, 5],
        isolated_padding_keys=3,
        all_labeled_graphs=graphs,
        budgets="2..number of original vertices",
        graph_plan_pairs=plans,
        graph_budget_pairs=cells,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = dict(
        phase=check_phase(),
        chained=check_chain(),
        knapsack=check_knapsack(),
        clique=check_clique(),
        status="all checks passed",
    )
    data = json.dumps(report, indent=2) + "\n"
    args.out.write_text(data, encoding="utf-8")
    print(data, end="")
