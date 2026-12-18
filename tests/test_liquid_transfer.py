"""Conservation and damping checks for retained affine particle motion."""

import unittest

import numpy as np

from robophysics.liquid import Liquid

ZERO = (0, 0, 0)


def angular(w):
    g = w.gradient
    spin = np.column_stack(
        (g[:, 2, 1] - g[:, 1, 2], g[:, 0, 2] - g[:, 2, 0], g[:, 1, 0] - g[:, 0, 1])
    )
    return w.mass * (np.cross(w.x, w.v) + spin * w.dx**2 / 4).mean(axis=0)


def energy(w):
    return 0.5 * w.mass * np.mean((w.v**2).sum(1) + w.dx**2 / 4 * (w.gradient**2).sum((1, 2)))


class LiquidTransfer(unittest.TestCase):
    def test_equal_opposite_unresolved_modes(self):
        # Co-located samples cancel in both old grid fields. Only the retained
        # part of their relative motion and spin should survive.
        for dt in (0.0001, 0.0002):
            for tau in (0.0, 0.002):
                water = Liquid(
                    [[0.045] * 3] * 2, 0.005**3, (10,) * 3, 0.01, viscosity=0, residual_time=tau
                )
                water.v[:, 0] = [-0.3, 0.3]
                water.gradient[:, 1, 0] = [3.0, -3.0]
                before = water.v.copy(), water.gradient.copy()
                water.step(dt, gravity=(0.0, 0.0, -9.81))
                alpha = np.exp(-dt / tau) if tau else 0.0
                np.testing.assert_allclose(
                    water.v, alpha * before[0] + [0, 0, -9.81 * dt], atol=1e-14
                )
                np.testing.assert_allclose(water.gradient, alpha * before[1], atol=1e-13)

    def test_conservation_with_pressure_and_viscosity(self):
        rng = np.random.default_rng(113)
        for tau in (0.0, 0.0005, 0.004):
            w = Liquid(
                rng.uniform(0.04, 0.08, (36, 3)), 0.005**3, (12,) * 3, 0.01, residual_time=tau
            )
            w.v[:] = rng.uniform(-0.1, 0.1, w.v.shape)
            w.gradient[:] = rng.uniform(-5, 5, w.gradient.shape)
            w.ratio[:] = rng.uniform(0.998, 1.0, w.ratio.shape)
            initial = w.v.mean(0)
            spin = angular(w)
            for _ in range(10):
                w.step(0.0001, gravity=ZERO)
            np.testing.assert_allclose(w.v.mean(0), initial, atol=1e-14, rtol=0)
            np.testing.assert_allclose(angular(w), spin, atol=1e-16, rtol=0)

    def test_single_unforced_transfer_does_not_add_energy(self):
        rng = np.random.default_rng(7)
        points = rng.uniform(0.035, 0.065, (24, 3))
        v = rng.uniform(-0.1, 0.1, points.shape)
        grad = rng.uniform(-5, 5, (len(points), 3, 3))
        last = 0.0
        for tau in (0.0, 0.0005, 0.003):
            w = Liquid(points, 0.005**3, (10,) * 3, 0.01, viscosity=0, residual_time=tau)
            w.v[:] = v
            w.gradient[:] = grad
            initial = energy(w)
            w.step(0.0001, gravity=ZERO)
            self.assertGreater(energy(w), last)
            self.assertLess(energy(w), initial)
            last = energy(w)

    def test_invalid_times(self):
        for bad in (-1.0, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "residual time"):
                Liquid([[0.04] * 3], 0.005**3, (8,) * 3, 0.01, residual_time=bad)
