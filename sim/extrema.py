"""Polynomial kinematic extrema on cubic paths with affine squared speed."""

import numpy as np

from panda import PLANNING_ACCELERATION, PLANNING_VELOCITY


def divide(numerator, denominator):
    return np.divide(
        numerator, denominator,
        out=np.full_like(denominator, np.nan, dtype=float),
        where=denominator != 0,
    )


def quadratic_roots(constant, linear, quadratic):
    """Real candidate roots, using the cancellation-resistant quadratic formula."""
    discriminant = linear**2 - 4 * quadratic * constant
    radical = np.sqrt(np.where(discriminant >= 0, discriminant, np.nan))
    term = -0.5 * (linear + np.copysign(radical, linear))
    first = np.where(quadratic != 0, divide(term, quadratic), divide(-constant, linear))
    second = np.where(quadratic != 0, divide(constant, term), np.nan)
    return first, second


def interior(candidate):
    """Replace out-of-piece candidates with the left endpoint."""
    return np.where((candidate > 0) & (candidate < 1), candidate, 0.0)


def kinematic_extrema(path, trajectory):
    """Peak normalized |q_dot| and |q_ddot| for every trajectory stage.

    Split at both spline and stage knots. Evaluate both one-sided values
    at a stage boundary. Polynomial roots are computed in float64.
    """
    grid = trajectory.grid
    knots = path.x[(path.x > grid[0]) & (path.x < grid[-1])]
    breaks = np.union1d(grid, knots)
    left, right = breaks[:-1], breaks[1:]
    stage = grid.searchsorted(left, side="right") - 1
    h = (right - left)[:, None]

    u = trajectory.acceleration[stage, None]
    x0 = trajectory.speed[stage, None] ** 2 + 2 * u * (left - grid[stage])[:, None]
    x1 = 2 * u * h
    # z = (s - left) / h in [0, 1]. q' and q'' remain derivatives with
    # respect to the original s. Only their evaluation variable changes.
    tangent_start = path(left, 1)
    curvature_start = path(left, 2)
    pieces = path.x.searchsorted(left, side="right") - 1
    curvature_delta = 6 * path.c[0, pieces] * h
    tangent_linear = curvature_start * h
    tangent_quadratic = 0.5 * curvature_delta * h
    acc_constant = curvature_start * x0 + tangent_start * u
    acc_linear = curvature_start * x1 + curvature_delta * x0 + tangent_linear * u
    acc_quadratic = curvature_delta * x1 + tangent_quadratic * u

    def velocity(z):
        tangent = tangent_start + z * (tangent_linear + z * tangent_quadratic)
        return abs(tangent) * np.sqrt(np.maximum(0, x0 + z * x1))

    def acceleration(z):
        return abs(acc_constant + z * (acc_linear + z * acc_quadratic))

    # d(q_dot²)/ds = 2*q'*q_ddot. Where q' vanishes the speed is zero.
    roots = quadratic_roots(acc_constant, acc_linear, acc_quadratic)
    peak_v = np.maximum.reduce([velocity(z) for z in (0, 1, *map(interior, roots))])
    vertex = interior(divide(-acc_linear, 2 * acc_quadratic))
    peak_a = np.maximum.reduce([acceleration(z) for z in (0, 1, vertex)])

    ratios = np.column_stack((
        np.max(peak_v / PLANNING_VELOCITY, axis=1),
        np.max(peak_a / PLANNING_ACCELERATION, axis=1),
    ))
    per_stage = np.zeros((len(grid) - 1, 2))
    np.maximum.at(per_stage, stage, ratios)
    return per_stage
