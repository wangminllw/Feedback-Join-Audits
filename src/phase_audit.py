"""All-cap deterministic minimax audit via a two-phase degree scan.

The DP handles any number of independent buckets. After sorting, its time in
arithmetic operations is O((cap+1) * sum_b n_b^2) for nonempty buckets.
Use phase_widths for rolling score storage or phase_plans for recovery.
There are no external dependencies.
"""

from dataclasses import dataclass
from operator import index


@dataclass(frozen=True)
class Audit:
    inspected: tuple
    worst_width: int


def _natural(x):
    x = index(x)
    if x < 0:
        raise ValueError("All degrees, charges and caps must be nonnegative integers.")
    return x


def _improve(table, state, score, path):
    if state not in table or score < table[state][0]:
        table[state] = (score, path)


def _scan_bucket(start, labeled, inventory, costs, cap, recover):
    if labeled.keys() != costs.keys():
        raise ValueError("Each key must have one charge.")
    keys = sorted(labeled, key=lambda k: _natural(labeled[k]))
    n = len(keys)
    b = sorted(_natural(y) for y in inventory)
    if len(b) != n:
        raise ValueError("Inventory length must equal the number of keys.")
    v = tuple(b[-1 - i] - b[i] for i in range(n // 2))

    # Each dictionary maps (depth, exact spend) to (score, path).
    # We only store predecessor records for an audit transition. The
    # retained names are the complement of these recorded requests.
    low, high = start, {}
    for pos, key in enumerate(keys):
        a, charge = _natural(labeled[key]), _natural(costs[key])
        remaining = n - pos - 1
        next_low, next_high = {}, {}
        for (h, c), (score, path) in low.items():
            _improve(high, (h, c), score, path)  # switch at the preceding gap
            if h <= remaining:
                if c + charge <= cap:
                    parent = (key, path) if recover else None
                    _improve(next_low, (h, c + charge), score, parent)
                _improve(next_high, (h, c), score, path)  # keep a median
            if h < len(v) and h + 1 <= remaining:
                _improve(next_low, (h + 1, c), score - v[h] * a, path)
        for (h, c), (score, path) in high.items():
            if h <= remaining and c + charge <= cap:
                parent = (key, path) if recover else None
                _improve(next_high, (h, c + charge), score, parent)
            if h:
                _improve(next_high, (h - 1, c), score + v[h - 1] * a, path)
        low, high = next_low, next_high
    for (h, c), (score, path) in low.items():
        if h == 0:  # final gap, including the all-audited option
            _improve(high, (0, c), score, path)
    return {state: result for state, result in high.items() if state[0] == 0}


def _menu(buckets, cap, recover):
    cap = _natural(cap)
    scores = {(0, 0): (0, None)}
    for labeled, inventory, costs in buckets:
        # Exact-spend terminals directly initialize the next bucket.
        scores = _scan_bucket(scores, labeled, inventory, costs, cap, recover)
    best = None
    for c in range(cap + 1):
        result = scores.get((0, c))
        if result is not None and (best is None or result[0] < best):
            best = result[0]
            if recover:
                path = result[1]
                chosen = []
                while path is not None:
                    key, path = path
                    chosen.append(key)
                solution = Audit(tuple(reversed(chosen)), best)
        yield solution if recover else best


def phase_widths(buckets, cap):
    """Return optimal widths for caps 0..cap, without storing witnesses.

    Supply an iterable of (left_by_key, right_inventory, cost_by_key).
    Keys identify disjoint buckets. Equal degrees follow mapping order.
    """
    return tuple(_menu(buckets, cap, False))


def phase_plans(buckets, cap):
    """Like phase_widths, returning a plan for each cap. Keys must be disjoint."""
    return tuple(_menu(buckets, cap, True))


def weighted_phase_plans(left_by_key, inventory, costs, cap):
    """One-bucket wrapper returning all caps with witness plans."""
    return phase_plans([(left_by_key, inventory, costs)], cap)
