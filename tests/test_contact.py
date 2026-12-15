import unittest

import numpy as np

from robophysics.arm import Arm
from robophysics.contact import Sphere, step
from robophysics.sheet import Material, Sheet


def slider():
    return Arm(np.array([0, 0]), np.array([-1, 0]), np.zeros((2, 3)),
               np.array([np.eye(3)] * 2), np.array([[0., 0., 1.]]), np.zeros((2, 3)),
               np.zeros((2, 3, 3)), np.array([0., .1]), np.zeros(1), np.zeros(1),
               np.zeros(3), np.array([True]))


def sheet():
    return Sheet([[-.1, -.1, 0.], [.1, -.1, 0.], [0., .2, 0.]],
                 [[0, 1, 2]], Material(1., .001, 1000., .005))


class ContactTests(unittest.TestCase):
    def test_impact(self):
        s = sheet()
        pad = Sphere(1, (0., 0., 0.), .01)
        # The contact is at the triangle centroid, away from all three vertices.
        q, v, contacts = step(slider(), [.0105], [-1.], [0.], .001, s, [pad])
        self.assertEqual(len(contacts), 1)
        expected = -.1 / (.1 + s.mass.sum())
        self.assertAlmostEqual(v[0], expected)
        self.assertAlmostEqual(q[0], .0105 + .001 * expected)
        np.testing.assert_allclose(s.v[:, 2], expected, atol=1e-12)
        np.testing.assert_allclose(s.mass @ s.v, contacts[0].impulse, atol=1e-12)
        self.assertAlmostEqual(.1 * v[0] + s.mass @ s.v[:, 2], -.1)

    def test_no_attraction_and_no_ghost_contact(self):
        for offset, speed in ((0., 1.), (.5, -1.)):
            s = sheet()
            sphere = Sphere(1, (offset, 0., 0.), .01)
            _, v, contacts = step(slider(), [.0105], [speed], [0.], .001, s, [sphere])
            self.assertEqual(contacts, [])
            self.assertAlmostEqual(v[0], speed)
            np.testing.assert_allclose(s.v, 0., atol=1e-12)

    def test_coulomb_slip(self):
        s = sheet()
        s.v[:, 0] = 1.
        sphere = Sphere(1, (0., 0., 0.), .01, .2)
        _, _, contacts = step(slider(), [.0105], [-1.], [0.], .001, s, [sphere])
        p = contacts[0].impulse
        self.assertLess(p[0], 0)
        self.assertAlmostEqual(abs(p[0]), .2 * abs(p[2]))
        np.testing.assert_allclose(s.v[:, 0], 1 + p[0] / s.mass.sum())

    def test_dry_friction_and_limits(self):
        for effort, expected in ((.5, 0.), (2., .01), (20., .05)):
            _, v, _ = step(slider(), [0.], [0.], [effort], .001, sheet(), [],
                           frictionloss=[1.], limits=[[-1., .00005]])
            self.assertAlmostEqual(v[0], expected)
