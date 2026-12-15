import unittest

import numpy as np

from robophysics.liquid import Boundary, Liquid


def block():
    x = .04 + np.indices((3, 3, 3)).reshape(3, -1).T * .005
    return Liquid(x, .005**3, (12, 12, 12), .01)


class LiquidTests(unittest.TestCase):
    def test_freefall_translation(self):
        water = block()
        initial = water.x.copy()
        water.v[:, 0] = .2
        dt = .00025
        for _ in range(8):
            water.step(dt)
        self.assertAlmostEqual(water.mass, 27 * 1000 * .005**3)
        np.testing.assert_allclose(water.v[:, 2], -9.81 * dt * 8, atol=1e-12)
        np.testing.assert_allclose(water.x[:, 0], initial[:, 0] + .2 * dt * 8)
        np.testing.assert_allclose(water.ratio, 1., atol=1e-12)

    def test_pressure_is_internal(self):
        water = block()
        water.ratio.fill(.98)
        water.step(.0002, gravity=(0, 0, 0))
        np.testing.assert_allclose(water.v.sum(axis=0), 0., atol=1e-12)
        self.assertGreater(np.sum((water.x - water.x.mean(axis=0)) * water.v), 0.)

    def test_reaction(self):
        water = block()
        b = Boundary((.02, .045, .045), .025, (.2, 0., 0.))
        reaction = water.step(.0002, gravity=(0, 0, 0), boundaries=[b])
        self.assertLess(reaction[0, 0], 0.)
        np.testing.assert_allclose(water.mass * water.v.mean(axis=0), -reaction[0], atol=1e-14)

    def test_stability_guard(self):
        water = block()
        old = water.x.copy()
        with self.assertRaises(ValueError):
            water.step(.002)
        np.testing.assert_array_equal(water.x, old)
        water.x[0, 0] = -.001
        with self.assertRaises(ValueError):
            water.step(.0001)
