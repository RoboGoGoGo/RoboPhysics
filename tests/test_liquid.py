import unittest

import numpy as np

from robophysics.liquid import Boundary, Liquid


def block():
    x = 0.04 + np.indices((3, 3, 3)).reshape(3, -1).T * 0.005
    return Liquid(x, 0.005**3, (12, 12, 12), 0.01)


class LiquidTests(unittest.TestCase):
    def test_repeated_emission(self):
        water = block()
        water.v[:, 0] = 0.3
        water.gradient[:, 0, 1] = 0.2
        water.ratio[:] = 1.01
        for _ in range(45):
            previous = [a.copy() for a in (water.x, water.v, water.gradient, water.ratio)]
            added = water.emit([[0.08, 0.06, 0.09]], [0, 0, -0.5])
            for old, a in zip(
                previous, (water.x, water.v, water.gradient, water.ratio), strict=True
            ):
                np.testing.assert_array_equal(a[:-1], old)
            np.testing.assert_equal(water.gradient[added], 0)
            np.testing.assert_equal(water.ratio[added], 1)
            np.testing.assert_equal(water.v[added], [[0, 0, -0.5]])
        self.assertAlmostEqual(water.mass, 72 * water.volume * water.density)
        water.step(0.0001)
        self.assertTrue(np.isfinite(water.x).all())

    def test_emission_validation(self):
        water = block()
        for points, velocity in (
            ([], [0, 0, 0]),
            ([[0, 0, 0.2]], [0, 0, 0]),
            ([[0, 0, 0]], [0, np.nan, 0]),
            ([[0, 0, 0]], [1, 2]),
        ):
            with self.assertRaises(ValueError):
                water.emit(points, velocity)
        self.assertEqual(len(water.x), 27)
        points = [[0.03, 0.02, 0.04], [0.07, 0.08, 0.09]]
        water.emit(points, points)
        np.testing.assert_equal(water.v[-2:], points)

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

    def test_affine_flow_survives_grid_roundtrip(self):
        # A full velocity gradient catches transposed rows and interchanged
        # grid offsets even when total momentum is unchanged.
        rng = np.random.default_rng(180)
        points = rng.uniform(0.03, 0.07, (32, 3))
        liquid = Liquid(points, 0.005**3, (10, 11, 12), 0.01, viscosity=0)
        gradient = np.array([[2, -4, 0.3], [0.5, -3, 0.7], [-0.9, 2.1, 1.2]])
        initial = points @ gradient.T + [0.03, 0.08, -0.1]
        liquid.gradient[:] = gradient
        liquid.v[:] = initial
        dt = 0.0002
        liquid.step(dt, gravity=(0, 0, 0))
        np.testing.assert_allclose(liquid.v, initial, atol=1e-14, rtol=0)
        np.testing.assert_allclose(liquid.x, points + dt * initial, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            liquid.gradient, np.broadcast_to(gradient, liquid.gradient.shape), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(liquid.ratio, 1 + dt * np.trace(gradient), atol=1e-14, rtol=0)

    def test_pressure_is_internal(self):
        water = block()
        water.ratio.fill(0.98)
        water.step(0.0002, gravity=(0, 0, 0))
        np.testing.assert_allclose(water.v.sum(axis=0), 0.0, atol=1e-12)
        self.assertGreater(np.sum((water.x - water.x.mean(axis=0)) * water.v), 0.0)

    def test_bounded_tension_only_affects_expansion(self):
        def response(ratio, limit):
            water = Liquid(block().x, 0.005**3, (12, 12, 12), 0.01, tensile_limit=limit)
            water.ratio.fill(ratio)
            water.step(0.0001, gravity=(0, 0, 0))
            np.testing.assert_allclose(water.v.sum(axis=0), 0, atol=1e-14)
            return water.v

        # At 2% expansion both limits bind. The velocity increment is
        # proportional to the cap and directed toward the center.
        inward = response(1.02, 100)
        self.assertLess(np.sum(inward * (block().x - 0.045)), 0)
        np.testing.assert_allclose(response(1.02, 50), inward / 2, atol=1e-15)
        np.testing.assert_array_equal(response(1.02, 0), 0)
        np.testing.assert_array_equal(response(0.98, 0), response(0.98, 100))
        # At 0.01% expansion the uncapped tensile stress is below both limits.
        np.testing.assert_array_equal(response(1.0001, 50), response(1.0001, 100))
        for bad in (-1, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "tensile"):
                response(1, bad)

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
