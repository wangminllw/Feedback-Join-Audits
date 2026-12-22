"""Exact worst width of a fixed named audit with missing replies."""

from join_audit import extreme_weights, folded_width


def erased_width(left, right, requested, maximum_erased):
    if len(left) != len(right) or not 0 <= maximum_erased:
        raise ValueError("Invalid inventory or reply-erasure allowance.")
    fixed = set(requested)
    if not fixed <= left.keys():
        raise ValueError("Every requested key must occur in the catalog.")
    erased = min(maximum_erased, len(fixed))
    rest = [degree for key, degree in left.items() if key not in fixed]
    audit = sorted(left[key] for key in fixed)
    weights = extreme_weights(right, len(rest) + erased)
    return max(
        folded_width(sorted(rest + audit[:low] + audit[len(audit) - erased + low :]), weights)
        for low in range(erased + 1)
    )
