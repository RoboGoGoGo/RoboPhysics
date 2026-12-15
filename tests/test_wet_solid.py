import unittest

import numpy as np
from test_liquid import block
from test_solid import blocks
from test_wet_contact import advance

from robophysics.liquid import Liquid
from robophysics.mesh import TriangleMesh
from robophysics.rigid import Body, step_bodies
from robophysics.solid import Solid


class WetSolidTests(unittest.TestCase):
    def test_offset_rotated_mesh_matches_box_with_angular_response(self):
        origin = np.array([0.55, -0.25, 0.12])
        half = [0.028, 0.039, 0.042]
        hull = Solid(blocks(([0.01, 0.02, 0.03], half)))
        angle = 0.21
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        results = []
        for shape in ({"half_extents": half}, {"solid": hull}):
            water = Liquid(block().x, 0.005**3, (12, 12, 12), 0.01, mesh_margin=0)
            body = Body(0.01, origin + [0.018, 0.032, 0.045], **shape)
            body.rotation = rotation @ body.rotation
            body.velocity[0] = 0.3
            body.angular_momentum[2] = 0.00001
            p0 = body.mass * body.velocity
            spin = body.angular_momentum.copy()
            # A second, remote mesh and a primitive precede the active body.
            other = Body(0.02, origin + [0.2, 0, 0], solid=hull)
            ball = Body(0.01, origin + [0.1, 0.1, 0.1], radius=0.01)
            advance(water, [other, ball, body], origin=origin)
            np.testing.assert_array_equal(water.body_impulses[:2], 0)
            impulse = water.body_impulses[2]
            self.assertLess(impulse[0], 0)
            self.assertGreater(abs(impulse[5]), 1e-9)
            np.testing.assert_allclose(body.angular_momentum - spin, impulse[3:], atol=1e-16)
            np.testing.assert_allclose(
                body.mass * body.velocity + water.mass * water.v.mean(0), p0, atol=1e-15
            )
            results.append((water.v, water.gradient, impulse))
        for actual, expected in zip(*results, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_open_channel_and_inner_wall(self):
        walls = Solid(
            blocks(([-0.04, 0, 0], [0.01, 0.05, 0.04]), ([0.04, 0, 0], [0.01, 0.05, 0.04]))
        )
        for center_x, direction, contact in [(0.045, 1, False), (0.02, 1, True), (0.02, -1, False)]:
            water = block()
            water.v[:, 0] = direction * 0.2
            b = Body(0.1, [center_x, 0.045, 0.045], solid=walls)
            step_bodies([b], 0.0002, gravity=(0, 0, 0), liquid=water)
            if contact:
                self.assertGreater(b.velocity[0], 0)
            else:
                np.testing.assert_array_equal(water.body_impulses, 0)
                np.testing.assert_allclose(water.v[:, 0], direction * 0.2)

    def test_sloped_face_and_mesh_margin(self):
        # The tetrahedron's slanted face is x+y+z=0.151. Only the
        # (0.05, 0.05, 0.05) grid node lies inside the unexpanded hull
        # near that face for a particle centered at (0.055, 0.055, 0.055).
        mesh = TriangleMesh(
            np.vstack([np.eye(3), np.zeros(3)]) * 0.151,
            [[0, 1, 2], [0, 1, 3], [0, 2, 3], [3, 2, 1]],
        )
        hull = Solid(mesh)

        def hit(margin):
            water = Liquid([[0.055] * 3], 0.005**3, (12,) * 3, 0.01, mesh_margin=margin)
            water.v[0, 0] = -0.2
            b = Body(0.2, hull.center, solid=hull)
            step_bodies([b], 0.0002, gravity=(0, 0, 0), liquid=water)
            np.testing.assert_allclose(b.velocity, b.velocity[0], atol=1e-15)
            return b.velocity[0]

        self.assertLess(hit(0), 0)
        self.assertLess(hit(0.006), hit(0))
        with self.assertRaisesRegex(ValueError, "margin"):
            hit(-1)

    def test_rim_speed_guard_preserves_liquid_and_body(self):
        s = Solid(blocks(([0, 0, 0], [0.01, 0.02, 0.03])))
        b = Body(0.1, [0.04] * 3, solid=s)
        b.angular_momentum[0] = 1
        w = block()
        initial = w.x.copy()
        with self.assertRaisesRegex(ValueError, "timestep"):
            step_bodies([b], 0.0002, liquid=w)
        np.testing.assert_array_equal(w.x, initial)
        np.testing.assert_array_equal(b.velocity, 0)
