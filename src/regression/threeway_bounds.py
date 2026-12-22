"""Exact upper and inexpensive safe lower bounds for three anonymous join inputs."""

from bisect import bisect_left
from itertools import accumulate
from math import prod

from join_audit import interval


def weighted_levels(values):
    ordered = sorted(values)
    levels = sorted(set(ordered) - {0})
    widths = [this - previous for previous, this in zip((0, *levels), levels)]
    counts = [len(ordered) - bisect_left(ordered, degree) for degree in levels]
    return widths, counts


def threeway_bounds(a, b, c):
    """Return pairwise, floor-shift, and layer-count lower bounds and exact upper."""
    arrays = [sorted(row) for row in (a, b, c)]
    if len({len(row) for row in arrays}) != 1 or any(row and row[0] < 0 for row in arrays):
        raise ValueError("Degree lists must share a nonnegative fixed domain.")
    size = len(arrays[0])
    if not size:
        return 0, 0, 0, 0
    upper = sum(map(prod, zip(*arrays)))
    minima = [row[0] for row in arrays]
    p, q, r = minima
    pairwise = max(
        p * interval(arrays[1], arrays[2])[0],
        q * interval(arrays[0], arrays[2])[0],
        r * interval(arrays[0], arrays[1])[0],
    )
    x, y, z = [[value - minimum for value in row] for row, minimum in zip(arrays, minima)]
    shifted = (
        size * p * q * r
        + q * r * sum(x)
        + p * r * sum(y)
        + p * q * sum(z)
        + r * interval(x, y)[0]
        + q * interval(x, z)[0]
        + p * interval(y, z)[0]
    )
    (d1, k1), (d2, k2), (d3, k3) = map(weighted_levels, arrays)
    negatives = [-count for count in k3]
    weight_prefix = tuple(accumulate(d3, initial=0))
    count_prefix = tuple(accumulate((w * k for w, k in zip(d3, k3)), initial=0))
    layered = 0
    for w1, n1 in zip(d1, k1):
        for w2, n2 in zip(d2, k2):
            deficit = 2 * size - n1 - n2
            index = bisect_left(negatives, -deficit)
            layered += w1 * w2 * (count_prefix[index] - deficit * weight_prefix[index])
    return pairwise, shifted, layered, upper
