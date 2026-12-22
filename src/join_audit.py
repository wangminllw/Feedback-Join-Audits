"""Sharp finite join counts and minimax named-key audits within buckets."""

from dataclasses import dataclass


def interval(left, right):
    """Return attainable bounds for hidden pairing of two public degree lists."""
    if len(left) != len(right):
        raise ValueError("Degree inventories must cover the same key set.")
    left, right = sorted(left), sorted(right)
    lower = sum(x * y for x, y in zip(left, reversed(right)))
    upper = sum(x * y for x, y in zip(left, right))
    return lower, upper


def extreme_weights(right, remaining):
    """Fold the widest remaining right inventory into symmetric range weights."""
    ordered = sorted(right)
    return tuple(ordered[-1 - i] - ordered[i] for i in range(remaining // 2))


def folded_width(ordered, weights):
    return sum(weight * (ordered[-1 - i] - ordered[i]) for i, weight in enumerate(weights))


@dataclass(frozen=True)
class Audit:
    inspected: tuple
    worst_width: int


def ordered_plan(keys, left, right, budget):
    n = len(keys)
    m = n - budget
    weights = extreme_weights(right, m)
    width, start = min((folded_width(left[s : s + m], weights), s) for s in range(n - m + 1))
    return Audit(keys[:start] + keys[start + m :], width)


def ordered_inventory(left_by_key, right):
    if len(left_by_key) != len(right):
        raise ValueError("Degree inventories must cover the same key set.")
    keys = tuple(sorted(left_by_key, key=lambda key: (left_by_key[key], key)))
    return keys, tuple(left_by_key[key] for key in keys), tuple(sorted(right))


def audit(left_by_key, right, budget):
    """Inspect the complement of the widest-range-minimizing sorted block."""
    if not 0 <= budget <= len(left_by_key):
        raise ValueError("The lookup budget must fit the key set.")
    return ordered_plan(*ordered_inventory(left_by_key, right), budget)


def policies(left_by_key, right):
    """Compute the deterministic minimax plan for every integral lookup count."""
    keys, left, right = ordered_inventory(left_by_key, right)
    return tuple(ordered_plan(keys, left, right, budget) for budget in range(len(keys) + 1))


def largest_options(left_by_key, right):
    """Compute largest-left comparison bounds for every allowed lookup count."""
    keys, left, right = ordered_inventory(left_by_key, right)
    return tuple(
        Audit(keys[remaining:], folded_width(left[:remaining], extreme_weights(right, remaining)))
        for remaining in range(len(keys), -1, -1)
    )


def observed_interval(left_by_key, right, answers):
    """Shift the residual interval by the now-known audited contributions."""
    counts = list(right)
    known = 0
    for key, degree in answers.items():
        counts.remove(degree)
        known += left_by_key[key] * degree
    left = [degree for key, degree in left_by_key.items() if key not in answers]
    lower, upper = interval(left, counts)
    return known + lower, known + upper


def allocate(plans, budget):
    """Allocate at most a total budget across buckets, with exact backtracking."""
    budget = min(budget, sum(len(options) - 1 for options in plans))
    best = {0: (0, ())}
    for options in plans:
        candidates = {}
        for used, (width, allocation) in best.items():
            for k, option in enumerate(options[: budget - used + 1]):
                spend = used + k
                value = width + option.worst_width, allocation + (k,)
                if spend not in candidates or value < candidates[spend]:
                    candidates[spend] = value
        best = candidates
    return min(best.values())
