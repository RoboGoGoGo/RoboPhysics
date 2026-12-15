import unittest
from itertools import product

import numpy as np

from robophysics.mesh import TriangleMesh
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera
from robophysics.rigid import Body, step_bodies
from robophysics.scene import Fixed, StaticScene
from robophysics.solid import Solid


def blocks(*parts):
    corners = np.array(list(product((-1.0, 1.0), repeat=3)))
    vertices = []
    faces = []
    for center, half in parts:
        offset = len(vertices)
        vertices.extend(center + corners * half)
        for axis in range(3):
            for sign in (-1, 1):
                a, b, c, d = np.flatnonzero(corners[:, axis] == sign) + offset
                faces.extend([[a, b, c], [c, b, d]])
    return TriangleMesh(vertices, faces)


class SolidTests(unittest.TestCase):
    def test_tetrahedron_mass_frame_and_distances(self):
        v = np.vstack([np.eye(3), np.zeros(3)]) + [12, 23, -2]
        f = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [3, 2, 1]]
        s = Solid(TriangleMesh(v, f))
        self.assertAlmostEqual(s.volume, 1 / 6)
        np.testing.assert_allclose(s.center, v[3] + 0.25)
        body = Body(2, s.center, solid=s)
        np.testing.assert_allclose(s.vertices @ body.rotation.T + body.position, v)
        np.testing.assert_allclose(body.inertia, [0.125, 0.125, 0.2])
        d, n = body._distance(v[3] + 0.4)
        self.assertAlmostEqual(d, 0.2 / np.sqrt(3))
        np.testing.assert_allclose(n, -np.ones(3) / np.sqrt(3))
        self.assertAlmostEqual(body._distance(v[3] + 0.1)[0], -0.1)
        with self.assertRaisesRegex(ValueError, "Open"):
            Solid(TriangleMesh(v, f[:-1]))
        with self.assertRaises(ValueError):
            Solid(TriangleMesh(v, f + [f[0]]))
        mesh = blocks(([0, 0, 0], 1))
        v = mesh.vertices.copy()
        v[0] = 0
        with self.assertRaises(ValueError):
            Solid(TriangleMesh(v, mesh.faces))

    def test_swept_solid_floor_box_triangle(self):
        s = Solid(blocks(([0, 0, 0], [0.03, 0.02, 0.01])))
        floor = Fixed([0, 0, -0.01], half_extents=[1, 1, 0.01])
        tri = TriangleMesh([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], [[0, 1, 2]])
        for options in (
            {"floor": 0},
            {"scene": StaticScene([floor])},
            {"scene": StaticScene([tri])},
        ):
            b = Body(0.7, [0, 0, 0.05], solid=s)
            b.velocity[2] = -100.0
            for _ in range(10):
                hits = step_bodies([b], 0.001, **options)
                self.assertGreaterEqual(b.position[2], 0.01 - 1e-6)
            self.assertAlmostEqual(sum(h.impulse[2] for h in hits) * 1000, 0.7 * 9.81, places=4)
            np.testing.assert_allclose(b.velocity, 0, atol=1e-6)

    def test_compound_opening_and_dynamic_impulse(self):
        s = Solid(blocks(([-0.03, 0, 0], [0.01, 0.05, 0.01]), ([0.03, 0, 0], [0.01, 0.05, 0.01])))
        for x, hit in ((0, False), (0.03, True)):
            for swap in (True, False):
                b = Body(0.2, [0, 0, 0], solid=s)
                sphere = Body(0.02, [x, 0, 0.05], radius=0.006)
                sphere.velocity[2] = -100
                pair = [b, sphere] if swap else [sphere, b]
                hits = step_bodies(pair, 0.001, gravity=[0, 0, 0])
                self.assertEqual(bool(hits), hit)
                np.testing.assert_allclose(
                    b.mass * b.velocity + sphere.mass * sphere.velocity, [0, 0, -2], atol=1e-11
                )
                if hit:
                    self.assertLess(b.velocity[2], 0)
                else:
                    self.assertLess(sphere.position[2], 0)

    def test_pair_resting_and_sliding(self):
        s = Solid(blocks(([0, 0, 0], [0.02, 0.02, 0.02])))
        for other in ({"solid": s}, {"half_extents": [0.02] * 3}):
            bottom = Body(0.2, [0, 0, 0.02], solid=s)
            top = Body(0.1, [0.01, 0, 0.06], **other)
            top.velocity[0] = 0.05
            for _ in range(30):
                step_bodies([top, bottom], 0.001, floor=0)
            self.assertAlmostEqual(top.position[2], 0.06, places=5)
            self.assertLess(abs(top.velocity[0]), 0.005)

    def test_panda_grip_and_slip(self):
        s = Solid(blocks(([0, 0, 0], [0.016, 0.020, 0.025])))
        env = Panda()
        env.reset(solid=s, xy=(0.32, -0.015))
        state = env.snapshot()
        for force, expected in ((12.0, True), (0.5, False)):
            env.restore(state)
            for height, grip, count in ((0.385, -6.0, 15), (0.385, force, 9), (0.465, force, 12)):
                for _ in range(count):
                    obs, _ = env.advance([0.32, -0.015, height, grip])
            self.assertEqual(obs["object"][2] > 0.45, expected)

    def test_panda_mesh_pose_and_camera(self):
        s = Solid(blocks(([-0.03, 0, 0], [0.01, 0.05, 0.01]), ([0.03, 0, 0], [0.01, 0.05, 0.01])))
        env = Panda()
        obs = env.reset(solid=s)
        self.assertAlmostEqual(obs["object"][2], env.floor + 0.01)
        camera = PandaCamera(env)
        camera.configure(None)
        frame = camera.capture(obs)
        self.assertGreater((frame.instance == 10).sum(), 5)
        with self.assertRaisesRegex(ValueError, "Liquid"):
            step_bodies([env.payload], 0.001, liquid=object())
