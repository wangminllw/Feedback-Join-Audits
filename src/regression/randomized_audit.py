"""Private-randomized, one-lookup minimax audit against a fixed hidden join."""

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix

from join_audit import folded_width


def payoff(left, right):
    """Width after looking up named key i and finding anonymous degree j."""
    if len(left) != len(right) or not left:
        raise ValueError("Nonempty left and right inventories must share a key domain.")
    n = len(left)
    discarded_right = [sorted(right[:j] + right[j + 1 :]) for j in range(n)]
    weights = [tuple(row[-1 - i] - row[i] for i in range((n - 1) // 2)) for row in discarded_right]
    result = np.empty((n, n), dtype=float)
    for i in range(n):
        row = sorted(left[:i] + left[i + 1 :])
        result[i] = [folded_width(row, w) for w in weights]
    return result


def solve(matrix):
    """Return the probability distribution and its separately verified game value."""
    n = matrix.shape[0]
    i, j = np.indices(matrix.shape)
    pairs = np.arange(n * n)
    mat = coo_matrix(
        (
            np.r_[matrix.ravel(), -np.ones(2 * n * n)],
            (np.tile(pairs, 3), np.r_[i.ravel(), n + i.ravel(), 2 * n + j.ravel()]),
        ),
        shape=(n * n, 3 * n),
    ).tocsr()
    fit = linprog(
        np.r_[np.zeros(n), np.ones(2 * n)],
        A_ub=mat,
        b_ub=np.zeros(n * n),
        A_eq=[np.r_[np.ones(n), np.zeros(2 * n)]],
        b_eq=[1],
        bounds=[(0, 1)] * n + [(None, None)] * (2 * n),
        method="highs",
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    probability = np.maximum(0, fit.x[:n])
    probability /= probability.sum()
    gain = matrix * probability[:, None]
    rows, columns = linear_sum_assignment(gain, maximize=True)
    value = float(gain[rows, columns].sum())
    if abs(value - fit.fun) > 1e-6 * max(1.0, value):
        raise ArithmeticError("Assignment witness disagrees with the claimed LP value.")
    return probability, value
