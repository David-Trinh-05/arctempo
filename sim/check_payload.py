"""Regressions for interval constraints and the rigid payload mass model."""

import unittest

import numpy as np

from panda import Dynamics, OVERLOAD, make_model
from planning import audit, evaluate, plan_payload_interval, prepare, rust_solve


class PayloadChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.low, cls.middle, cls.high = [
            Dynamics(make_model(mass)) for mass in (2, 5, 7)
        ]
        cls.grid = np.linspace(0, 1, 65)

    def test_mass_interpolation_matches_inverse_dynamics(self):
        for s in np.linspace(0, 1, 11):
            for speed, acceleration in [(0, 0), (0.8, -1.0), (1.2, 0.6)]:
                torques = [evaluate(model, s, speed, acceleration)[3]
                           for model in (self.low, self.middle, self.high)]
                np.testing.assert_allclose(torques[1], 0.4 * torques[0] + 0.6 * torques[2], atol=1e-10)

    def test_interval_profile_satisfies_endpoint_and_interior_masses(self):
        robust, result = plan_payload_interval(self.low, self.high, self.grid)
        self.assertIsNotNone(robust, result)
        nominal, _ = rust_solve(prepare(self.low, self.grid))
        self.assertGreater(robust.duration, nominal.duration)
        self.assertGreater(audit(self.high, nominal)[:, 2].max(), 1.05)
        for model in (self.low, self.middle, self.high):
            self.assertLessEqual(audit(model, robust, interior=31).max(), 1.002)

    def test_degenerate_interval_matches_nominal(self):
        actual, _ = plan_payload_interval(self.high, self.high, self.grid)
        expected, _ = rust_solve(prepare(self.high, self.grid))
        np.testing.assert_array_equal(actual.speed, expected.speed)

    def test_invalid_order_and_infeasible_hold(self):
        with self.assertRaises(ValueError):
            plan_payload_interval(self.high, self.low, self.grid)
        overload = Dynamics(make_model(OVERLOAD))
        plan, result = plan_payload_interval(self.low, overload, self.grid)
        self.assertIsNone(plan)
        self.assertEqual(result["status"], "static_hold")
        self.assertEqual(result["joint"], 2)
        self.assertEqual(result["payload_kg"], OVERLOAD)


if __name__ == "__main__":
    unittest.main()
