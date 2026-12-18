"""Conservation, resolved contact time, tool loads and rejection paths."""

import unittest

import numpy as np

from robophysics.grains import Grains
from robophysics.scene import Fixed

ZERO = (0.0, 0.0, 0.0)


def momentum(g):
    p = g.mass[:, None] * g.v
    angular = np.cross(g.x, p) + g.inertia[:, None] * g.omega
    return np.r_[p.sum(axis=0), angular.sum(axis=0)]


class GrainTests(unittest.TestCase):
    def test_elastic_impact_and_resolution(self):
        # For an undamped pair the compressed distance is a half sine wave.
        errors, drift = [], []
        for samples in (32, 64, 128):
            g = Grains([[-0.01, 0, 0], [0.01, 0, 0]], 0.01, damping=0, friction=0)
            g.v[:, 0] = [0.25, -0.25]
            w = np.sqrt(2 * g.stiffness / g.mass[0])
            dt = np.pi / (samples * w)
            energy = g.kinetic()
            g.step(dt, steps=samples // 2, gravity=ZERO)
            errors.append(abs(0.02 - 2 * g.x[1, 0] - 0.5 / w))
            g.step(dt, steps=samples // 2 + 1, gravity=ZERO)
            drift.append(abs(g.kinetic() / energy - 1))
        np.testing.assert_allclose(g.v[:, 0], [-0.25, 0.25], atol=3e-7)
        self.assertLess(drift[-1], 2e-6)
        self.assertLess(drift[-1], 0.03 * drift[0])
        self.assertLess(errors[-1], 0.1 * errors[0])

    def test_off_axis_spin_and_momentum(self):
        g = Grains([[-0.012, 0.005, 0.01], [0.013, 0, 0.01]], [0.01, 0.012])
        g.v[0] = [1, 0, 0]
        p, energy = momentum(g), g.kinetic()
        g.step(0.0001, steps=120, gravity=ZERO)
        self.assertTrue((abs(g.omega[:, 2]) > 1).all())
        np.testing.assert_allclose(momentum(g), p, atol=1e-15)
        self.assertLess(g.kinetic(), energy)
        self.assertGreater(g.x[1, 0], 0.013)

    def test_dense_cloud_and_sweep_order(self):
        centers = np.indices((4, 3, 2)).reshape(3, -1).T * 0.0202
        g = Grains(centers, 0.01)
        g.v[:] = 3 * (centers.mean(axis=0) - centers)
        g.omega[:, 2] = np.linspace(-5, 5, len(centers))
        start, energy = momentum(g), g.kinetic()
        g.step(0.0001, steps=150, gravity=ZERO)
        np.testing.assert_allclose(momentum(g), start, atol=1e-15)
        self.assertGreater(g.overlap, 0.001)
        self.assertLess(g.overlap, 0.02)
        self.assertLess(g.kinetic(), energy)

    def test_weight_on_platform(self):
        g = Grains([[0.03, 0, 0.02]], 0.01)
        plate = Fixed([0, 0, -0.01], half_extents=[0.12, 0.12, 0.01])
        g.step(0.0001, steps=1800, walls=[plate])
        impulse = g.step(0.0001, steps=500, walls=[plate])[0]
        weight = g.mass[0] * 9.81
        np.testing.assert_allclose(impulse / 0.05, [0, 0, -weight, 0, 0.03 * weight, 0], atol=1e-9)
        self.assertLess(g.overlap, 0.003)

    def test_moving_wall_and_yawed_box(self):
        rot = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        for w in (
            Fixed([-0.032, 0, 0], radius=0.015),
            Fixed([-0.032, 0, 0], rotation=rot, half_extents=(0.05, 0.015, 0.02)),
        ):
            g = Grains([[0, 0, 0]], 0.01)
            impulse = g.step(0.0001, steps=300, gravity=ZERO, walls=[w], velocity=[[0.5, 0, 0]])
            self.assertGreater(g.v[0, 0], 0.5)
            np.testing.assert_allclose(momentum(g) + impulse[0], 0, atol=1e-14)

    def test_no_slip_rolling_limit(self):
        # An initially sliding uniform sphere should settle at 5/7 of its speed.
        g = Grains([[0, 0, 0.01]], 0.01)
        g.v[0, 0] = 1.0
        plate = Fixed([0, 0, -0.01], half_extents=[0.4, 0.1, 0.01])
        g.step(0.00008, steps=1500, walls=[plate])
        self.assertAlmostEqual(g.v[0, 0], 5 / 7, delta=0.002)
        self.assertAlmostEqual(g.omega[0, 1] * g.x[0, 2], g.v[0, 0], places=6)

    def test_invalid_settings_and_rollback(self):
        for key in ({"density": 0}, {"stiffness": np.nan}, {"friction": -1}, {"damping": np.inf}):
            with self.assertRaises(ValueError):
                Grains([ZERO], 0.01, **key)
        g = Grains([ZERO], 0.01)
        for args in ({"steps": -1}, {"walls": [object()]}, {"gravity": [0, 0, np.nan]}):
            with self.assertRaises(ValueError):
                g.step(0.0001, **args)
        with self.assertRaises(ValueError):
            g.step(g.max_dt * 1.01)
        with self.assertRaises(FloatingPointError):
            g.step(0.0001, steps=5, gravity=(1.6e5, 0, 0))
        np.testing.assert_array_equal(g.x, 0)
        np.testing.assert_array_equal(g.v, 0)
        with self.assertRaises(FloatingPointError):
            g.step(0.0001, walls=[Fixed(ZERO, radius=0.1)])
        np.testing.assert_array_equal(g.v, 0)
