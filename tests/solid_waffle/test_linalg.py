"""Tests for various linear algebra utilities."""


import numpy as np
from solid_waffle.linearity_run import solve_with_constraint


def test_solve_with_constraint():
    """Set of tests for solve_with_constraint."""

    # pass-through
    a = np.zeros((5, 6, 4, 4))
    b = np.zeros((5, 6, 4, 2))

    for i in range(5):
        for j in range(6):
            for k in range(4):
                a[i, j, k, k] = 1.0 + 0.2 * k
            a[i, j, 0, 1] = a[i, j, 1, 0] = -0.05 * j
            a[i, j, 2, 3] = a[i, j, 3, 2] = -0.05 * i
            for k in range(2):
                b[i, j, 2 * k, k] = 1.0
                b[i, j, 2 * k + 1, k] = 0.05 * i

    x0 = np.linalg.solve(a, b)
    x1 = solve_with_constraint(a, b)
    assert np.shape(x1) == (5, 6, 4, 2)
    assert np.allclose(x0, x1)

    # now try with one constraint
    constraint = np.array([[0.6], [-0.8], [0.0], [0.0]])
    a2 = np.copy(a)
    for i in range(5):
        for j in range(6):
            a2[i, j, ...] += 1.0e5 * constraint @ constraint.T
    x2 = np.linalg.solve(a2, b)
    x3 = solve_with_constraint(a, b, constraint=constraint)
    assert np.shape(x3) == (5, 6, 4, 2)
    # won't meet the tolerance because we used 1e5 above
    assert not np.allclose(x2, x3)
    assert np.allclose(x2, x3, rtol=1.0e-4)
    # and this time we should meet the tolerance
    a2 = np.copy(a)
    for i in range(5):
        for j in range(6):
            a2[i, j, ...] += 1.0e8 * constraint @ constraint.T
    x2 = np.linalg.solve(a2, b)
    assert np.allclose(x2, x3)

    # now try with 2 constraints, not orthogonal
    constraint = np.array([[0.6, 0.0], [-0.8, 0.6], [0.0, -0.36], [0.0, 0.64]])
    a2 = np.copy(a)
    for i in range(5):
        for j in range(6):
            a2[i, j, ...] += 1.0e5 * constraint @ constraint.T
    x2 = np.linalg.solve(a2, b)
    x3 = solve_with_constraint(a, b, constraint=constraint)
    assert np.shape(x3) == (5, 6, 4, 2)
    # won't meet the tolerance because we used 1e5 above
    assert not np.allclose(x2, x3)
    assert np.allclose(x2, x3, rtol=1.0e-4)
    # and this time we should meet the tolerance
    a2 = np.copy(a)
    for i in range(5):
        for j in range(6):
            a2[i, j, ...] += 1.0e8 * constraint @ constraint.T
    x2 = np.linalg.solve(a2, b)
    assert np.allclose(x2, x3)
