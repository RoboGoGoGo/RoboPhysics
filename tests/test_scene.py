import unittest

import numpy as np
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.rigid import Body, step_bodies, step_scene


def advance(objects, dt=0.001, floor=-np.inf, **options):
    return step_scene(
        jaws(), [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], dt, objects, [], floor=floor, **options
    )[2]


def cube(center, mass=0.2):
    return Body(mass, center, half_extents=[0.02] * 3)


class SceneTests(unittest.TestCase):
    def test_sparse_pad_contact_uses_correct_body_in_large_scene(self):
        def pinch(size, index):
            bodies = [cube([i + 1.0, 0.0, 0.0]) for i in range(size)]
            b = cube([0.0, 0.0, 0.0])
            bodies[index] = b
            pads = [Sphere(i, (0.0, 0.0, 0.0), 0.005) for i in (1, 2)]
            q, v = [-0.025, 0.025], [0.0, 0.0]
            for _ in range(10):
                q, v, hits = step_scene(jaws(), q, v, [3.0, -3.0], 0.001, bodies, pads)
            self.assertEqual([h.body for h in hits], [index, index])
            for other in bodies:
                if other is not b:
                    np.testing.assert_allclose(other.velocity, [0.0, 0.0, -0.0981], atol=1e-14)
            return np.r_[q, v, b.position, b.velocity, b.angular_momentum]

        np.testing.assert_allclose(pinch(17, 16), pinch(1, 0), atol=1e-12)

    def test_sparse_off_center_pair_and_free_flight(self):
        def run(extra):
            a = cube([0.0, 0.0, 0.0], 0.13)
            b = Body(0.27, [0.041, 0.01, 0.0], radius=0.02)
            b.velocity[0] = -2.0
            bodies = [a] + extra + [b]
            hits = advance(bodies)
            self.assertEqual(len(hits), 1)
            self.assertEqual((hits[0].body, hits[0].other), (len(bodies) - 1, 0))
            return np.r_[a.velocity, b.velocity, a.angular_momentum, b.angular_momentum]

        isolated = [cube([i + 1.0, 0.0, 0.0]) for i in range(12)]
        np.testing.assert_allclose(run(isolated), run([]), atol=1e-12)
        self.assertEqual(advance(isolated), [])

    def test_unactuated_stack_and_external_load(self):
        boxes = [cube([0.0, 0.0, 0.02]), cube([0.0, 0.0, 0.06])]
        for _ in range(40):
            hits = step_bodies(
                boxes,
                0.001,
                gravity=(0.0, 0.0, -10.0),
                floor=0.0,
                forces=[[0.0, 0.0, 0.0], [0.0, 0.0, -2.0]],
            )
        loads = [sum(h.impulse[2] for h in hits if h.body == i) / 0.001 for i in range(2)]
        np.testing.assert_allclose(loads, [6.0, 4.0], rtol=0.001)
        for dt in (-1.0, np.inf, 0.0):
            with self.assertRaises(ValueError):
                step_bodies(boxes, dt)

    def test_inelastic_impacts_in_both_orders(self):
        for shape_a, shape_b in (("sphere", "sphere"), ("box", "sphere"), ("box", "box")):
            for reverse in (False, True):
                a, b = [
                    cube([x, 0.0, 0.0], m) if kind == "box" else Body(m, [x, 0.0, 0.0], radius=0.02)
                    for kind, x, m in ((shape_a, 0.0, 0.1), (shape_b, 0.04, 0.3))
                ]
                a.velocity[0] = 1.0
                objects = [b, a] if reverse else [a, b]
                hits = advance(objects)
                self.assertGreater(len(hits), 0)
                for obj in objects:
                    self.assertAlmostEqual(obj.velocity[0], 0.25, places=6)
                np.testing.assert_allclose(
                    sum(h.impulse for h in hits),
                    [0.075 * (-1 if reverse else 1), 0.0, 0.0],
                    atol=1e-7,
                )
                for hit in hits:
                    self.assertEqual((hit.other, hit.body), (0, 1))

    def test_three_box_stack(self):
        objects = [cube([0.0, 0.0, 0.02 + i * 0.04]) for i in range(3)]
        for _ in range(300):
            contacts = advance(objects, floor=0.0, iterations=64)
        np.testing.assert_allclose([b.position[2] for b in objects], [0.02, 0.06, 0.10], atol=5e-5)
        for obj in objects:
            self.assertLess(np.linalg.norm(obj.velocity), 0.002)
        loads = [sum(c.impulse[2] for c in contacts if c.body == i) / 0.001 for i in range(3)]
        np.testing.assert_allclose(loads, np.array([3, 2, 1]) * 0.2 * 9.81, rtol=0.01)

    def test_swept_spheres_and_distant_body(self):
        a, b, c = [Body(0.1, [x, 0.0, 0.0], radius=0.02) for x in (0.0, 0.041, 0.15)]
        a.velocity[0] = 2.0
        hits = advance([a, b, c])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(b.position[0] - a.position[0], 0.04)
        self.assertAlmostEqual(c.velocity[0], 0.0)

    def test_rotated_box_and_sphere(self):
        a = cube([0.0, 0.0, 0.0])
        s = np.sqrt(0.5)
        a.rotation[:] = [[s, -s, 0.0], [s, s, 0.0], [0.0, 0.0, 1.0]]
        b = Body(0.1, [0.04 * s, 0.04 * s, 0.0], radius=0.02)
        b.velocity[:] = [-s, -s, 0.0]
        hits = advance([a, b])
        self.assertEqual(len(hits), 1)
        np.testing.assert_allclose(hits[0].normal, [s, s, 0.0], atol=1e-10)
        np.testing.assert_allclose(a.velocity[:2], b.velocity[:2], atol=1e-9)

    def test_rotating_box_closes_gap_before_center_moves(self):
        a, b = cube([0.0, 0.0, 0.0]), cube([0.0401, 0.0, 0.0])
        a.angular_momentum[2] = a.inertia[2] * 10
        hits = advance([a, b])
        self.assertGreater(len(hits), 0)
        self.assertGreater(b.velocity[0], 0.0)
        self.assertLess(a.angular_momentum[2], a.inertia[2] * 10)

    def test_rotated_face_clipping(self):
        a, b = cube([0.0, 0.0, 0.0]), cube([0.0, 0.0, 0.04])
        s = np.sqrt(0.5)
        b.rotation[:] = [[s, -s, 0.0], [s, s, 0.0], [0.0, 0.0, 1.0]]
        b.velocity[2] = -1.0
        hits = advance([a, b])
        self.assertEqual(len(hits), 8)
        for hit in hits:
            for obj in (a, b):
                local = obj.rotation.T @ (hit.point - (obj.position - obj.velocity * 0.001))
                self.assertLessEqual(max(abs(local)), 0.020001)
        np.testing.assert_allclose(a.velocity, b.velocity, atol=1e-6)

    def test_duplicate_or_bad_state_rejected_before_mutation(self):
        a = cube([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            advance([a, a])
        b = cube([0.0, 0.2, 0.0])
        b.rotation[0, 0] = -1
        with self.assertRaises(ValueError):
            advance([a, b])
        np.testing.assert_array_equal(a.velocity, 0.0)

    def test_off_center_collision_conserves_angular_momentum(self):
        a, b = cube([0.0, 0.0, 0.0]), Body(0.1, [0.04, 0.01, 0.0], radius=0.02)
        b.velocity[0] = -1.0

        def angular():
            return sum(
                o.angular_momentum + np.cross(o.position, o.mass * o.velocity) for o in (a, b)
            )

        before = angular()
        advance([a, b])
        self.assertGreater(abs(a.angular_momentum[2]), 1e-5)
        self.assertAlmostEqual(angular()[2], before[2], places=11)
