import unittest

import numpy as np

from robophysics.liquid import Boundary, Liquid


def block():
    x = 0.04 + np.indices((3, 3, 3)).reshape(3, -1).T * 0.005
    return Liquid(x, 0.005**3, (12, 12, 12), 0.01)


class LiquidTests(unittest.TestCase):
    def test_freefall_translation(self):
        water = block()
        initial = water.x.copy()
        water.v[:, 0] = 0.2
        dt = 0.00025
        for _ in range(8):
            water.step(dt)
        self.assertAlmostEqual(water.mass, 27 * 1000 * 0.005**3)
        np.testing.assert_allclose(water.v[:, 2], -9.81 * dt * 8, atol=1e-12)
        np.testing.assert_allclose(water.x[:, 0], initial[:, 0] + 0.2 * dt * 8)
        np.testing.assert_allclose(water.ratio, 1.0, atol=1e-12)

    def test_pressure_is_internal(self):
        water = block()
        water.ratio.fill(0.98)
        water.step(0.0002, gravity=(0, 0, 0))
        np.testing.assert_allclose(water.v.sum(axis=0), 0.0, atol=1e-12)
        self.assertGreater(np.sum((water.x - water.x.mean(axis=0)) * water.v), 0.0)

    def test_reaction(self):
        water = block()
        b = Boundary((0.02, 0.045, 0.045), 0.025, (0.2, 0.0, 0.0))
        reaction = water.step(0.0002, gravity=(0, 0, 0), boundaries=[b])
        self.assertLess(reaction[0, 0], 0.0)
        np.testing.assert_allclose(water.mass * water.v.mean(axis=0), -reaction[0], atol=1e-14)

    def test_stability_guard(self):
        water = block()
        old = water.x.copy()
        with self.assertRaises(ValueError):
            water.step(0.002)
        np.testing.assert_array_equal(water.x, old)
        water.x[0, 0] = -0.001
        with self.assertRaises(ValueError):
            water.step(0.0001)

    def test_wall_interpolation(self):
        water = Liquid([[0.04, 0.04, 0.0]], 0.005**3, (10, 10, 10), 0.01)
        water.v[0] = [0.01, 0.0, -0.2]
        water.step(0.0002)
        self.assertEqual(water.x[0, 2], 0.0)
        self.assertEqual(water.v[0, 2], 0.0)
        self.assertAlmostEqual(water.v[0, 0], 0.01)

    def test_bed_drag(self):
        water = Liquid([[0.04, 0.04, 0.0]], 0.005**3, (10, 10, 10), 0.01, bed_drag=0.05)
        water.v[0] = [0.1, -0.1, 0.0]
        water.step(0.0002, gravity=(0, 0, 0))
        self.assertTrue(0 < water.v[0, 0] < 0.1)
        self.assertAlmostEqual(water.v[0, 0], -water.v[0, 1])
