"""Solve one private lookup using an exact quotient for repeated degree values."""

from collections import Counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from join_audit import folded_width


def solve_grouped(left, right):
    if not left or len(left) != len(right):
        raise ValueError("Nonempty left and right inventories must share a key domain.")
    a = tuple(sorted(Counter(left).items()))
    b = tuple(sorted(Counter(right).items()))
    alpha = np.array([count for _, count in a], dtype=int)
    beta = np.array([count for _, count in b], dtype=int)
    a_sorted, b_sorted = sorted(left), sorted(right)
    remaining = len(left) - 1
    b_without = []
    for degree, _ in b:
        residual = b_sorted.copy()
        residual.remove(degree)
        b_without.append(tuple(residual[-1 - i] - residual[i] for i in range(remaining // 2)))
    widths = []
    for degree, _ in a:
        residual = a_sorted.copy()
        residual.remove(degree)
        widths.append([folded_width(residual, weight) for weight in b_without])
    widths = np.asarray(widths, dtype=float)
    groups, types = widths.shape
    i, j = np.indices(widths.shape)
    row = np.arange(groups * types)
    cols = np.r_[i.ravel(), groups + i.ravel(), 2 * groups + j.ravel()]
    matrix = coo_matrix(
        (
            np.r_[(widths / alpha[:, None]).ravel(), -np.ones(2 * groups * types)],
            (np.tile(row, 3), cols),
        ),
        shape=(row.size, 2 * groups + types),
    ).tocsr()
    fit = linprog(
        np.r_[np.zeros(groups), alpha, beta],
        A_ub=matrix,
        b_ub=np.zeros(row.size),
        A_eq=[np.r_[np.ones(groups), np.zeros(groups + types)]],
        b_eq=[1],
        bounds=[(0, 1)] * groups + [(None, None)] * (groups + types),
        method="highs",
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    return dict(zip((value for value, _ in a), fit.x[:groups])), float(fit.fun), widths
