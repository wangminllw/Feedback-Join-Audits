"""Exact small-instance minimax threshold certification."""

from functools import lru_cache
from itertools import combinations

from join_audit import interval


def adaptive_threshold(left, inventory, threshold, costs=None):
    """Return minimum worst bill and one optimal first probe for join count <= T."""
    keys = tuple(left)
    values = tuple(left.values())
    charges = tuple(1 if costs is None else costs[key] for key in keys)
    if len(keys) != len(inventory) or any(cost < 0 for cost in charges):
        raise ValueError("A common fixed key domain and nonnegative costs are required.")

    @lru_cache(maxsize=None)
    def solve(active, anonymous, residual):
        low, high = interval(tuple(values[i] for i in active), anonymous)
        if high <= residual or low > residual:
            return 0, -1
        limits = []
        for i in active:
            tail = tuple(j for j in active if j != i)
            branches = []
            previous = None
            for pos, degree in enumerate(anonymous):
                if pos and degree == previous:
                    continue
                previous = degree
                remaining = anonymous[:pos] + anonymous[pos + 1 :]
                value, _ = solve(tail, remaining, residual - values[i] * degree)
                branches.append(value)
            limits.append((charges[i] + max(branches), i))
        return min(limits)

    cost, first = solve(tuple(range(len(keys))), tuple(sorted(inventory)), threshold)
    return cost, keys[first] if first >= 0 else None


def fixed_threshold(left, inventory, threshold, costs=None):
    """Find a cheapest fixed set of names that resolves every hidden assignment."""
    keys = tuple(left)
    charges = {key: 1 for key in keys} if costs is None else costs
    if len(keys) != len(inventory) or any(charges[key] < 0 for key in keys):
        raise ValueError("A common fixed key domain and nonnegative costs are required.")

    def resolves(chosen):
        values = [left[key] for key in keys if key not in chosen]
        stack = [(tuple(sorted(inventory)), threshold)]
        for key in chosen:
            branches = set()
            for catalog, remaining in stack:
                for pos, degree in enumerate(catalog):
                    if pos and degree == catalog[pos - 1]:
                        continue
                    branches.add(
                        (catalog[:pos] + catalog[pos + 1 :], remaining - left[key] * degree)
                    )
            stack = branches
        for catalog, remainder in stack:
            low, high = interval(values, catalog)
            if low <= remainder < high:
                return False
        return True

    plans = (
        (sum(charges[key] for key in selected), selected)
        for n in range(len(keys) + 1)
        for selected in combinations(keys, n)
    )
    for price, selection in sorted(plans, key=lambda option: option[0]):
        if resolves(selection):
            return price, selection
