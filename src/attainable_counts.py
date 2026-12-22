"""Exact equality certificates for a binary right degree inventory."""


def binary_equality(left, ones, target):
    """Return whether a target sum uses exactly the indicated number of keys."""
    if target < 0 or not 0 <= ones <= len(left) or any(n < 0 for n in left):
        return False
    reached = [0] * (ones + 1)
    reached[0] = 1
    mask = (1 << (target + 1)) - 1
    for at, degree in enumerate(left, 1):
        if degree <= target:
            for chosen in range(min(at, ones), 0, -1):
                reached[chosen] |= (reached[chosen - 1] << degree) & mask
    return bool(reached[ones] & (1 << target))
