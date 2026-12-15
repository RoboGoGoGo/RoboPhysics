import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera
from robophysics.rigid import Body, step_bodies, step_scene
from robophysics.room import load_room
from robophysics.scene import Fixed, StaticScene


class SceneTests(unittest.TestCase):
    def test_room_frame_visibility_and_movable_hierarchy(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "room.npz"
            np.savez(
                file,
                geom_type=[6, 5, 2, 6],
                geom_size=[[1, 1, 0.05], [0.03, 0.25, 0], [0.04, 0, 0], [0.2] * 3],
                geom_bodyid=[0, 1, 2, 0],
                body_parentid=[0, 0, 1],
                body_jntnum=[0, 1, 0],
                geom_names=["shelf", "handle", "cap", "decoration"],
                geom_xpos=[[0, 1, 0], [1, 2, 0], [1, 2, 0.3], [2, 3, 0]],
                geom_xmat=np.tile(np.eye(3), (4, 1, 1)),
                geom_contype=[1, 0, 1, 0],
                geom_conaffinity=[0, 1, 0, 0],
            )
            fixed = load_room(file, origin=[0, 0, 1], yaw=np.pi / 2)
            self.assertEqual(fixed.geometry_ids, (0,))
            self.assertEqual(fixed.movable, (1, 2))
            np.testing.assert_allclose(fixed.scene.shapes[0].position, [1, 0, -1], atol=1e-12)
            with self.assertRaises(ValueError):
                load_room(file, freeze=True)
            frozen = load_room(file, freeze=True, approximate=True)
            self.assertEqual(frozen.approximated, (1,))
            self.assertEqual(frozen.geometry_ids, (0, 1, 2))
            self.assertEqual(frozen.scene.shapes[2].name, "cap")

    def test_queries_match_brute_force(self):
        rng = np.random.default_rng(42)
        centers = rng.normal(size=(1024, 3))
        half = rng.uniform(0.01, 0.2, size=centers.shape)
        shapes = [Fixed(x, half_extents=h) for x, h in zip(centers, half, strict=True)]
        scene = StaticScene(shapes)
        for center in rng.normal(size=(100, 3)):
            lo, hi = center - 0.25, center + 0.25
            expected = np.flatnonzero(
                np.all((centers + half >= lo) & (centers - half <= hi), axis=1)
            )
            np.testing.assert_array_equal(scene.query(lo, hi), expected)
        with self.assertRaises(ValueError):
            shapes[0].position[0] = 0
        with self.assertRaises(ValueError):
            Fixed([0, 0, 0], radius=1.0, rotation=-np.eye(3))

    def test_box_sphere_rays_parallel_inside_and_range(self):
        rotation = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
        scene = StaticScene(
            [
                Fixed([2.0, 0.0, 0.0], rotation=rotation, half_extents=[0.25, 0.5, 0.5]),
                Fixed([0.0, 3.0, 0.0], radius=0.2),
            ]
        )
        dist, idx = scene.raycast([0.0, 0.0, 0.0], [[2, 0, 0], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_allclose(dist, [2 - np.sqrt(2) * 0.25, 2.8, np.inf])
        np.testing.assert_array_equal(idx, [0, 1, -1])
        dist, idx = scene.raycast([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]], [0, 1, 0], far=1)
        np.testing.assert_allclose(dist, [0.2, np.inf])
        np.testing.assert_array_equal(idx, [1, -1])
        with self.assertRaises(ValueError):
            scene.raycast([0, 0, 0], [0, 0, 0])

    def test_finite_shelf_support_and_overhang(self):
        scene = StaticScene([Fixed([0, 0, 0.2], half_extents=[0.3, 0.4, 0.02])])
        bodies = [Body(0.2, [x, 0, 0.24], half_extents=[0.02] * 3) for x in (0.0, 0.5, -0.5)]
        for _ in range(40):
            hits = step_bodies(bodies, 0.001, scene=scene)
        self.assertTrue(all(h.body == 0 and h.fixed == 0 and not h.pad_table for h in hits))
        self.assertAlmostEqual(sum(h.impulse[2] for h in hits), 0.2 * 9.81 * 0.001, places=8)
        self.assertAlmostEqual(bodies[0].position[2], 0.24, places=7)
        self.assertAlmostEqual(bodies[-1].velocity[2], -0.3924)

    def test_wall_stops_swept_robot_pad_and_sphere(self):
        scene = StaticScene([Fixed([0.02, 0, 0], half_extents=[0.02, 0.4, 0.4])])
        ball = Body(0.5, [-0.011, 0.2, 0.0], radius=0.01)
        ball.velocity[0] = 2.0
        q, v, hits = step_scene(
            jaws(),
            [-0.005, 0.2],
            [2.0, 0.0],
            [0.0, 0.0],
            0.001,
            [ball],
            [Sphere(1, (0.0, 0.0, 0.0), 0.005)],
            scene=scene,
        )
        self.assertAlmostEqual(q[0], -0.005)
        self.assertAlmostEqual(v[0], 0.0)
        self.assertAlmostEqual(ball.position[0], -0.01)
        self.assertEqual({h.body for h in hits}, {None, 0})
        for h in hits:
            self.assertEqual(h.fixed, 0)
            self.assertFalse(h.pad_table)
            self.assertLess(h.impulse[0], 0)

    def test_camera_sees_the_same_fixture_as_raycast(self):
        scene = StaticScene([Fixed([0.34, 0, 0.43], half_extents=[0.01, 0.06, 0.035])])
        env = Panda(scene=scene)
        obs = env.reset()
        sensor = PandaCamera(env)
        sensor.configure({"blue": (0.3, 0.1), "orange": (0.3, -0.1)})
        frame = sensor.capture(obs)
        y, x = np.where(frame.instance == 1000)
        self.assertGreater(len(y), 50)
        cam = sensor.camera
        world = cam.unproject(np.column_stack((x, y, frame.depth[y, x])))
        distances, idx = scene.raycast(cam.eye, world - cam.eye)
        np.testing.assert_array_equal(idx, 0)
        np.testing.assert_allclose(distances, np.linalg.norm(world - cam.eye, axis=1), atol=1e-6)
