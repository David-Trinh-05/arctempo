"""Numerical regressions across Rust, TOPPRA and the simulator's dynamics."""

import unittest

import numpy as np

from panda import Dynamics, OVERLOAD, PATH, make_model
from planning import audit, evaluate, prepare, reference_solve, refined_solve, rust_solve, static_violation


class PlanningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dynamics = Dynamics(make_model(7.0))

    def test_affine_torque_matches_inverse_dynamics(self):
        for s in np.linspace(0, 1, 11):
            for speed, acceleration in [(0.0, -0.45), (1.4, 0.63), (0.8, -1.0)]:
                a, b, c = self.dynamics.coefficients(s)
                torque = evaluate(self.dynamics, s, speed, acceleration)[3]
                np.testing.assert_allclose(a * acceleration + b * speed**2 + c, torque, atol=1e-10)
        q = PATH(np.linspace(0, 1, 1001))
        limits = self.dynamics.model.jnt_range
        self.assertTrue(np.all((limits[:, 0] < q) & (q < limits[:, 1])))

    def test_reachability_agrees_with_reference(self):
        grid = np.linspace(0, 1, 65)
        candidate, _ = rust_solve(prepare(self.dynamics, grid))
        reference, _ = reference_solve(self.dynamics, grid)
        self.assertAlmostEqual(candidate.duration, reference.duration, places=5)
        np.testing.assert_allclose(candidate.speed, reference.speed, atol=2e-6)

    def test_midpoint_refinement_resolves_between_node_violation(self):
        grid = np.linspace(0, 1, 9)
        coarse, _ = rust_solve(prepare(self.dynamics, grid))
        self.assertLessEqual(audit(self.dynamics, coarse, interior=0).max(), 1 + 1e-8)
        self.assertGreater(audit(self.dynamics, coarse).max(), 1.04)
        final, _, history = refined_solve(self.dynamics, grid)
        self.assertGreater(len(history), 1)
        self.assertLessEqual(audit(self.dynamics, final, interior=31).max(), 1.002)

    def test_final_hold_rejects_excess_load(self):
        info = static_violation(Dynamics(make_model(OVERLOAD)))
        self.assertEqual(info["s"], 1.0)
        self.assertEqual(info["joint"], 2)
        self.assertGreater(info["required_nm"], 87.0)


if __name__ == "__main__":
    unittest.main()
