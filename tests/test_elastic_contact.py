"""Tests for two-way coupling, moving boundaries and independent contact accounting."""

import unittest

import numpy as np

from robophysics.arm import Arm
from robophysics.contact import Sphere, step_elastic
from robophysics.elastic import Elastic, Plane, SoftBody

ZERO = (0.0, 0.0, 0.0)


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


def block():
    return SoftBody.block(
        (0.04, 0.04, 0.04),
        (2, 2, 2),
        Elastic(700, 16000, 45000),
        split="alternating",
        origin=(-0.02, -0.02, 0),
    )


class ElasticContact(unittest.TestCase):
    def test_resolved_interior_hit(self):
        b = block()
        faces = b.surface[0]
        face = np.flatnonzero((b.x[faces, 2] == 0.04).all(1))[0]
        ids = faces[face]
        center = b.x[ids].mean(0)
        pad = Sphere(1, (center[0], center[1], 0.0), 0.005)
        q, v = np.array([0.045]), np.array([-0.2])
        dt = b.max_dt / 2
        position, velocity, contacts = step_elastic(slider(), q, v, [0.0], dt, b, [pad])
        self.assertEqual(len(contacts), 1)
        self.assertEqual(contacts[0].face, face)
        # Effective inverse mass at the triangle centroid with equal weights.
        expected = 0.2 / (1 / 0.1 + (1 / b.mass[ids]).sum() / 9)
        self.assertAlmostEqual(contacts[0].impulse[2], -expected)
        self.assertAlmostEqual(0.1 * (velocity[0] - v[0]), expected)
        self.assertAlmostEqual(position[0], q[0] + dt * velocity[0])
        np.testing.assert_allclose(b.mass @ b.v, [0, 0, -expected], atol=1e-14)
        np.testing.assert_allclose(b.mass[ids] * b.v[ids, 2], -expected / 3)
        np.testing.assert_array_equal(q, [0.045])
        np.testing.assert_array_equal(v, [-0.2])

    def test_sliding_contact_cone_and_separation(self):
        b = block()
        b.v[:, 0] = 0.3
        sphere = Sphere(1, ZERO, 0.01, 0.2)
        dt = b.max_dt / 3
        p = b.mass @ b.v
        _, v, hits = step_elastic(slider(), [0.05], [-0.15], [0.0], dt, b, [sphere])
        self.assertTrue(hits)
        impulse = np.sum([h.impulse for h in hits], axis=0)
        self.assertAlmostEqual(impulse[0], 0.2 * impulse[2])
        self.assertAlmostEqual(0.1 * (v[0] + 0.15), -impulse[2])
        np.testing.assert_allclose(b.mass @ b.v - p, impulse, atol=1.0e-14)
        _, _, hits = step_elastic(slider(), [0.05], [0.2], [0.0], dt, block(), [sphere])
        self.assertEqual(hits, [])

    def test_floor_equivalence_and_prescribed_motion(self):
        a, b = block(), block()
        a.v[:] = b.v[:] = [0.4, 0.0, -0.1]
        dt = a.max_dt
        a.step(dt, floor=0.0, friction=0.4)
        b.step(dt, planes=[Plane(ZERO, (0, 0, 1), friction=0.4)])
        for name in ("x", "v", "plane_impulses", "reaction"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1.0e-13)
        pad = Plane((0, 0, 0.04), (0, 0, -1), (0.3, 0, -0.05), friction=0.4)
        b = block()
        impulses = b.step(dt, planes=[pad], gravity=ZERO)
        top = b.x[:, 2] > 0.03
        np.testing.assert_allclose(b.v[top, 2], -0.05)
        np.testing.assert_allclose(b.v[top, 0], 0.02)
        np.testing.assert_allclose(impulses.sum(0) + b.plane_impulses[0], 0, atol=1e-14)

    def test_shared_pad_and_floor_momentum(self):
        b = block()
        arm = slider()._replace(gravity=np.array([0.0, 0.0, -9.81]))
        q, v = [0.05], [-0.01]
        dt = b.max_dt / 2
        reaction = 0.0
        for _ in range(75):
            q, v, _ = step_elastic(arm, q, v, [-0.8], dt, b, [Sphere(1, ZERO, 0.01)], floor=0.0)
            reaction += b.plane_impulses[0, 2]
            self.assertGreaterEqual(b.x[:, 2].min(), -1e-14)
        expected = -0.001 + 75 * dt * (-0.8 - 9.81 * (0.1 + b.mass.sum()))
        self.assertAlmostEqual(0.1 * v[0] + b.mass @ b.v[:, 2] + reaction, expected, places=11)
        self.assertLess(reaction, 0.0)

    def test_rejected_step_preserves_impulses(self):
        b = block()
        dt = b.max_dt
        b.step(dt, floor=0)
        snapshot = [v.copy() for v in (b.x, b.v, b.reaction, b.plane_impulses)]
        with self.assertRaises(ValueError):
            Plane(ZERO, (0, 0, 4))
        with self.assertRaises(ValueError):
            b.step(dt, planes=[None])
        with self.assertRaises(ValueError):
            step_elastic(slider(), [0.07], [0], [0], dt, b, [], iterations=0)
        b.pinned[:] = b.rest[:, 2] == 0.04
        b.targets[b.pinned, 2] = -0.002
        with self.assertRaises(FloatingPointError):
            step_elastic(slider(), [0.07], [0], [0], dt, b, [], floor=0.0)
        for current, old in zip((b.x, b.v, b.reaction, b.plane_impulses), snapshot, strict=True):
            np.testing.assert_array_equal(current, old)
