import unittest

import numpy as np

from robophysics.rigid import Body, step_bodies
from robophysics.scene import Fixed, StaticScene
from robophysics.solid import Solid, solid_contacts


class CompoundBoxes(unittest.TestCase):
    def test_mass_frame_and_impulse(self):
        centers = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.75]])
        half = np.array([[0.5, 0.25, 0.5], [0.5, 0.25, 0.25]])
        solid = Solid.from_boxes(centers, half)
        centers[:] = half[:] = 0
        self.assertAlmostEqual(solid.volume, 0.75)
        np.testing.assert_allclose(solid.center, [1, 0, 0.25], atol=1e-14)
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        body = Body.from_solid(3, [2, 3, 4], solid, rotation=R)
        np.testing.assert_allclose(body.position, [2, 4, 4.25])
        np.testing.assert_allclose(
            body.inertia, np.sort(Body(3, [0] * 3, half_extents=[0.5, 0.25, 0.75]).inertia)
        )
        position, frame = body.authored_pose()
        np.testing.assert_allclose(position, [2, 3, 4])
        np.testing.assert_allclose(frame, R, atol=1e-14)
        body.apply_impulse([0, 0, 3], point=body.position + [1, 0, 0])
        body.apply_impulse([0, 3, 0])
        np.testing.assert_allclose(body.angular_momentum, [0, -3, 0])
        np.testing.assert_allclose(body.velocity, [0, 1, 1])
        step_bodies([body], 0.001, gravity=[0] * 3)
        p, r = body.authored_pose()
        np.testing.assert_allclose(p + r @ solid.center, body.position)
        np.testing.assert_allclose(r @ solid.axes, body.rotation)

    def test_swept_contact_and_partial_support_match_mesh(self):
        from robophysics.mesh import TriangleMesh

        boxes = Solid.from_boxes([[-0.2, 0, 0.1], [0.2, 0, 0.1]], [[0.05, 0.1, 0.1]] * 2)
        mesh = Solid(TriangleMesh(boxes.vertices @ boxes.axes.T + boxes.center, boxes.faces))
        for width in (0.22, 1.0):
            support = Fixed([0, 0, -0.1], half_extents=[width, 1, 0.1])
            for height in (0.0, 0.1):
                patches = []
                for shape in (boxes, mesh):
                    b = Body.from_solid(1, [0, 0, height], shape)
                    hits = solid_contacts(support, b, np.array([0.0, 0.0, -0.15]), 0.0)
                    patches.append(sorted(tuple(np.round(np.r_[p, n, d], 8)) for p, n, d in hits))
                self.assertEqual(len(patches[0]), 8)
                np.testing.assert_allclose(*patches)
            scene = StaticScene([support])
            body = Body.from_solid(1, [0, 0, 0.1], boxes)
            body.velocity[2] = -20
            step_bodies([body], 0.01, scene=scene)
            self.assertGreaterEqual(body.authored_pose()[0][2], -1e-6)

    def test_invalid_inputs(self):
        for centers, half in [
            ([], []),
            ([[0] * 3], [[1, 0, 1]]),
            ([[0] * 3], [[1] * 3] * 2),
            ([[np.nan] * 3], [[1] * 3]),
        ]:
            with self.assertRaises(ValueError):
                Solid.from_boxes(centers, half)
        solid = Solid.from_boxes([[0] * 3], [[1] * 3])
        with self.assertRaises(ValueError):
            Body.from_solid(1, [0] * 3, solid, rotation=-np.eye(3))
        b = Body.from_solid(1, [0] * 3, solid)
        with self.assertRaises(ValueError):
            b.apply_impulse([1, 2, 3], point=[0, np.inf, 0])
        np.testing.assert_array_equal(b.velocity, [0] * 3)
