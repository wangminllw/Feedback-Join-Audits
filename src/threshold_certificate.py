"""Minimum disclosure certificates for a fixed hidden assignment and row cap."""

from itertools import chain


def opposite_world(buckets, inspected, threshold, within_cap):
    """Return a compatible opposite-verdict assignment, or None if certified."""
    candidate = {}
    joined = 0
    for left, actual in buckets:
        survivors = sorted(
            (key for key in left if key not in inspected), key=lambda key: (left[key], key)
        )
        remaining = sorted((actual[key] for key in survivors), reverse=not within_cap)
        finished = [(key, actual[key]) for key in left if key in inspected]
        for key, degree in chain(finished, zip(survivors, remaining)):
            candidate[key] = degree
            joined += left[key] * degree
    return candidate if (joined <= threshold) != within_cap else None


def threshold_certificate(buckets, threshold, costs):
    """Find a minimum-cost subset whose named degrees prove the actual verdict."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    buckets = tuple(buckets)
    keys = tuple(key for left, _ in buckets for key in left)
    if len(set(keys)) != len(keys) or set(keys) != set(costs) or any(c < 0 for c in costs.values()):
        raise ValueError("Buckets must partition the charged key universe.")
    actual = {key: degree for _, known in buckets for key, degree in known.items()}
    value = sum(left[key] * actual[key] for left, _ in buckets for key in left)
    within_cap = value <= threshold
    constraints = []
    selected = set()
    while (counterexample := opposite_world(buckets, selected, threshold, within_cap)) is not None:
        differs = {key for key in keys if actual[key] != counterexample[key]}
        assert differs and selected.isdisjoint(differs)
        constraints.append(tuple(int(key in differs) for key in keys))
        fit = milp(
            np.asarray([costs[key] for key in keys], dtype=float),
            integrality=np.ones(len(keys)),
            bounds=Bounds(np.zeros(len(keys)), np.ones(len(keys))),
            constraints=LinearConstraint(csr_matrix(constraints), 1, np.inf),
            options={"mip_rel_gap": 0},
        )
        if not fit.success:
            raise ValueError(fit.message)
        selected = {key for key, choice in zip(keys, fit.x) if choice > 0.5}
        assert all(
            any(key in selected and bit for key, bit in zip(keys, row)) for row in constraints
        )
    return tuple(key for key in keys if key in selected), len(constraints)
