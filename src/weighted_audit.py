"""Deterministic audits when named-key requests have unequal integer costs."""

from join_audit import Audit, extreme_weights, ordered_inventory


def weighted_plans(left_by_key, inventory, costs, budget):
    """Exact minimax plans for every integral cap, allowing noncontiguous survivors."""
    keys, left, right = ordered_inventory(left_by_key, inventory)
    if (
        costs.keys() != left_by_key.keys()
        or any(c < 0 or int(c) != c for c in costs.values())
        or budget < 0
    ):
        raise ValueError(
            "Every key needs a nonnegative integral cost and the audit cap must be nonnegative."
        )
    plans = {}
    n = len(keys)
    for remaining in range(n + 1):
        weights = extreme_weights(right, remaining)
        coeff = tuple(-w for w in weights) + (0,) * (remaining % 2) + tuple(reversed(weights))
        states = {(0, 0): (0, 0)}
        for at, key in enumerate(keys):
            updated = {}
            for (selected, paid), (width, mask) in states.items():
                if selected < remaining:
                    destination = (selected + 1, paid)
                    candidate = (width + coeff[selected] * left[at], mask)
                    if destination not in updated or candidate < updated[destination]:
                        updated[destination] = candidate
                cost = paid + costs[key]
                if cost <= budget:
                    destination = (selected, cost)
                    candidate = (width, mask | (1 << at))
                    if destination not in updated or candidate < updated[destination]:
                        updated[destination] = candidate
            states = updated
        for (selected, paid), (width, mask) in states.items():
            if selected == remaining and (paid not in plans or (width, mask) < plans[paid]):
                plans[paid] = (width, mask)
    best = None
    result = []
    for paid in range(budget + 1):
        if paid in plans and (best is None or plans[paid] < best):
            best = plans[paid]
        score, mask = best
        result.append(Audit(tuple(key for i, key in enumerate(keys) if mask & (1 << i)), score))
    return tuple(result)
