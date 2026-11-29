"""Check interior extrema independently of the torque audit grid."""

import unittest

import numpy as np
from scipy.interpolate import CubicSpline

from extrema import kinematic_extrema
from panda import PLANNING_ACCELERATION, PLANNING_VELOCITY
from planning import Trajectory


def spline_of_polynomial(fn):
    knots = np.array([0.0, 0.13, 0.56, 1.0])
    values = np.zeros((len(knots), 7))
    values[:, 0] = fn(knots)
    return CubicSpline(knots, values)


class ExtremaChecks(unittest.TestCase):
    def test_velocity_extremum_inside_segment_with_spline_knots(self):
        path = spline_of_polynomial(lambda s: 0.2 * s + 2 * s**2 - 4 * s**3 / 3)
        profile = Trajectory.from_speeds(np.array([0.0, 1.0]), np.array([1.0, 1.0]))
        ratios = kinematic_extrema(path, profile)
        self.assertAlmostEqual(ratios[0, 0] * PLANNING_VELOCITY[0], 1.2, places=12)

    def test_acceleration_extremum_inside_segment(self):
        path = spline_of_polynomial(lambda s: 0.2 * s + 2 * s**2 - 2 * s**3 / 3)
        profile = Trajectory.from_speeds(np.array([0.0, 1.0]), np.array([1.0, np.sqrt(2)]))
        ratios = kinematic_extrema(path, profile)
        self.assertAlmostEqual(ratios[0, 1] * PLANNING_ACCELERATION[0], 4.3, places=12)

    def test_agrees_with_independent_dense_reference_on_nonuniform_stages(self):
        rng = np.random.default_rng(836)
        knots = [0.0, 0.17, 0.34, 0.61, 0.9, 1.0]
        grid = np.array([0.0, 0.21, 0.34, 0.76, 1.0])
        for _ in range(5):
            path = CubicSpline(knots, rng.normal(0, 1, size=(len(knots), 7)))
            speeds = np.r_[0, rng.uniform(0.1, 2.0, size=len(grid) - 2), 0]
            profile = Trajectory.from_speeds(grid, speeds)
            extrema = kinematic_extrema(path, profile)
            for i, u in enumerate(profile.acceleration):
                points = np.linspace(grid[i], grid[i + 1], 16001)
                points = np.union1d(points, [k for k in knots if grid[i] < k < grid[i + 1]])
                x = np.maximum(0, speeds[i]**2 + 2 * u * (points - grid[i]))[:, None]
                qd = path(points, 1) * np.sqrt(x)
                qdd = path(points, 2) * x + path(points, 1) * u
                dense = np.array([
                    np.max(abs(qd) / PLANNING_VELOCITY),
                    np.max(abs(qdd) / PLANNING_ACCELERATION),
                ])
                self.assertTrue(np.all(extrema[i] >= dense - 1e-12))
                np.testing.assert_allclose(extrema[i], dense, rtol=3e-7)


if __name__ == "__main__":
    unittest.main()
