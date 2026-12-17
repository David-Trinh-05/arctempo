"""Failure cases for calibration, IK and bounded search."""
import unittest

import numpy as np

from obstacles import Scene, connect
from panda import Dynamics, PATH, make_model
from tracking import identify


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()
        cls.low, cls.high = (Dynamics(make_model(m)) for m in (1.2, 3.0))

    def test_estimator_rejects_unobservable_or_invalid_readings(self):
        with self.assertRaises(ValueError):
            identify(self.low, self.low, np.zeros(7))
        with self.assertRaises(ValueError):
            identify(self.low, self.high, np.full(7, np.nan))

    def test_estimator_interpolates_and_clamps(self):
        a, b = [m.coefficients(0.)[2] for m in (self.low, self.high)]
        for f in (-1., 0.37, 2.):
            self.assertAlmostEqual(identify(self.low, self.high, a + f*(b-a)),
                                   1.2 + 1.8*np.clip(f, 0., 1.))

    def test_invalid_target_and_exhausted_search(self):
        a, b = PATH(0), PATH(1)
        self.assertIsNone(connect(self.scene, a, b, 1, budget=0))
        with self.assertRaises(ValueError):
            connect(self.scene, a, (a+b)/2, 1)
        with self.assertRaises(ValueError):
            connect(self.scene, a, b+10, 1)
        with self.assertRaises(ValueError):
            self.scene.ik(np.full(3, 10.), self.scene.fk(a)[1], a)

    def test_direct_path(self):
        start = PATH(0)
        result = connect(self.scene, start, start+0.01, 1)
        self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
