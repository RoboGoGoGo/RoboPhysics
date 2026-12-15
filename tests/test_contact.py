import unittest

import numpy as np

from robophysics.arm import Arm
from robophysics.contact import Sphere, step, step_liquid
from robophysics.liquid import Liquid
from robophysics.sheet import Material, Sheet


def slider():
    return Arm(
        np.array([0, 0]),
        np.array([-1, 0]),
        np.zeros((2, 3)),
        np.array([np.eye(3)] * 2),
        np.array([[0.0, 0.0, 1.0]]),
        np.zeros((2, 3)),
        np.zeros((2, 3, 3)),
        np.array([0.0, 0.1]),
        np.zeros(1),
        np.zeros(1),
        np.zeros(3),
        np.array([True]),
    )


def sheet():
    return Sheet(
        [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.2, 0.0]],
        [[0, 1, 2]],
        Material(1.0, 0.001, 1000.0, 0.005),
    )


class ContactTests(unittest.TestCase):
    def test_liquid_reaction(self):
        points = 0.04 + np.indices((3, 3, 3)).reshape(3, -1).T * 0.005
        water = Liquid(points, 0.005**3, (12, 12, 12), 0.01)
        arm = slider()
        spheres = [Sphere(1, (0.0, 0.0, 0.0), 0.025), Sphere(1, (0.015, 0.0, 0.0), 0.02)]
        _, v, impulses = step_liquid(
            arm, [0.0], [0.2], [0.0], 0.0002, water, spheres, tank_origin=(-0.045, -0.045, -0.02)
        )
        self.assertLess(v[0], 0.2)
        self.assertAlmostEqual(impulses[:, 2].sum(), 0.1 * (v[0] - 0.2))
        self.assertAlmostEqual(water.mass * water.v[:, 2].mean() + 0.1 * v[0], 0.02)
        energy = water.mass * np.mean((water.v**2).sum(axis=1)) + 0.1 * v[0] ** 2
        self.assertLessEqual(energy, 0.1 * 0.2**2)

    def test_impact(self):
        s = sheet()
        pad = Sphere(1, (0.0, 0.0, 0.0), 0.01)
        # The contact is at the triangle centroid, away from all three vertices.
        q, v, contacts = step(slider(), [0.0105], [-1.0], [0.0], 0.001, s, [pad])
        self.assertEqual(len(contacts), 1)
        expected = -0.1 / (0.1 + s.mass.sum())
        self.assertAlmostEqual(v[0], expected)
        self.assertAlmostEqual(q[0], 0.0105 + 0.001 * expected)
        np.testing.assert_allclose(s.v[:, 2], expected, atol=1e-12)
        np.testing.assert_allclose(s.mass @ s.v, contacts[0].impulse, atol=1e-12)
        self.assertAlmostEqual(0.1 * v[0] + s.mass @ s.v[:, 2], -0.1)

    def test_no_attraction_and_no_ghost_contact(self):
        for offset, speed in ((0.0, 1.0), (0.5, -1.0)):
            s = sheet()
            sphere = Sphere(1, (offset, 0.0, 0.0), 0.01)
            _, v, contacts = step(slider(), [0.0105], [speed], [0.0], 0.001, s, [sphere])
            self.assertEqual(contacts, [])
            self.assertAlmostEqual(v[0], speed)
            np.testing.assert_allclose(s.v, 0.0, atol=1e-12)

    def test_coulomb_slip(self):
        s = sheet()
        s.v[:, 0] = 1.0
        sphere = Sphere(1, (0.0, 0.0, 0.0), 0.01, 0.2)
        _, _, contacts = step(slider(), [0.0105], [-1.0], [0.0], 0.001, s, [sphere])
        p = contacts[0].impulse
        self.assertLess(p[0], 0)
        self.assertAlmostEqual(abs(p[0]), 0.2 * abs(p[2]))
        np.testing.assert_allclose(s.v[:, 0], 1 + p[0] / s.mass.sum())

    def test_dry_friction_and_limits(self):
        for effort, expected in ((0.5, 0.0), (2.0, 0.01), (20.0, 0.05)):
            _, v, _ = step(
                slider(),
                [0.0],
                [0.0],
                [effort],
                0.001,
                sheet(),
                [],
                frictionloss=[1.0],
                limits=[[-1.0, 0.00005]],
            )
            self.assertAlmostEqual(v[0], expected)
