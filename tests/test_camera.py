import unittest

import numpy as np

from robophysics.camera import Pinhole
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera
from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.cam = Pinhole(
            65, 65, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), up=(0.0, -1.0, 0.0), fovy=90.0, near=0.1
        )

    def render(self, vertices, faces, ids, samples=1):
        return self.cam.render(
            vertices,
            faces,
            np.tile(np.array([230, 80, 40], np.uint8), (len(ids), 1)),
            np.asarray(ids, np.uint16),
            samples=samples,
        )

    def test_calibration_and_perspective_depth(self):
        points = np.array([[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 1.0, 2.0]])
        np.testing.assert_allclose(self.cam.unproject(self.cam.project(points)), points)
        # The sloped plane cuts the central ray halfway between 1 m and 2 m.
        for samples in (1, 3):
            frame = self.render(points, [[0, 1, 2]], [37], samples)
            self.assertEqual(frame.instance[32, 32], 37)
            self.assertAlmostEqual(frame.depth[32, 32], 1.5, places=6)
            # At row zero, y = -32 z / focal and z = 1.5 + 0.5 y.
            self.assertAlmostEqual(frame.depth[0, 64], 1.5 / (1 + 16 / self.cam.focal), places=6)
            np.testing.assert_array_equal(frame.depth == 0, frame.instance == 0)

    def test_occlusion_clipping_and_winding(self):
        vertices = [
            [-1, -1, 2],
            [1, -1, 2],
            [0, 1, 2],
            [-0.3, -0.3, 1.0],
            [0.3, -0.3, 1.0],
            [0, 0.5, -0.1],
        ]
        front = self.render(vertices, [[0, 1, 2], [3, 4, 5]], [1, 2])
        reverse = self.render(vertices, [[5, 4, 3], [0, 2, 1]], [2, 1])
        self.assertEqual(front.instance[32, 32], 2)
        self.assertGreaterEqual(front.depth[32, 32], 0.1)
        np.testing.assert_array_equal(front.instance, reverse.instance)
        mask = self.cam._coverage(np.array(vertices), np.array([[0, 1, 2], [3, 4, 5]]))
        np.testing.assert_array_equal(mask, front.instance > 0)
        np.testing.assert_allclose(front.depth, reverse.depth, atol=1e-6)
        with self.assertRaises(ValueError):
            self.render(vertices, [[1, 2, 6]], [2])
        with self.assertRaises(ValueError):
            self.render(vertices, [[1, 2, 3]], [2], samples=3.0)
        with self.assertRaises(ValueError):
            self.cam.project([[1]])

    def test_virtual_goal_cannot_hide_a_missing_surface(self):
        scene = StaticScene(
            [
                Fixed((0.32, 0.1, 0.34), half_extents=(0.2, 0.15, 0.02)),
                Fixed((0.32, 0, -0.02), half_extents=(1, 1, 0.02)),
            ]
        )
        env = Panda(ground_plane=False, scene=scene)
        obs = env.reset(xy=(0.31, 0.0))
        sensor = PandaCamera(env, 128)
        cam = sensor.camera
        targets = {"blue": [0.3, 0.1], "orange": [0.31, -0.1]}
        sensor.configure(targets)
        painted = sensor.capture(obs)
        self.assertTrue(np.any(painted.instance == 2))
        sensor.configure(targets, virtual_targets=True)
        rgb, depth, labels = sensor.capture(obs)
        np.testing.assert_array_equal(rgb, painted.rgb)
        for y, label, channel in [(0.1, 1000, 2), (-0.1, 1001, 0)]:
            u, v = np.rint(cam.project([0.31, y, 0.36])[:2]).astype(int)
            self.assertEqual(labels[v, u], label)
            self.assertGreater(rgb[v, u, channel], 150)

        def check(y):
            return cam.check_support(depth, [0.31, y, 0.36], [0.016, 0.022], yaw=0.3)

        self.assertEqual(check(0.1), "clear")
        self.assertEqual(check(0), "obstructed")
        self.assertEqual(check(-0.1), "lower")
        self.assertEqual(check(-0.04), "lower")
        self.assertEqual(check(2), "unknown")
        depth.fill(0)
        self.assertEqual(check(0.1), "unknown")
        depth.fill(np.nan)
        self.assertEqual(check(0.1), "unknown")

    def test_sensor_labels_follow_joint_and_payload_motion(self):
        env = Panda()
        start = env.reset(
            xy=(0.265, 0.0),
            extra_bodies=[Body(0.12, [0.365, 0.0, 0.385], half_extents=[0.016, 0.02, 0.025])],
        )
        camera = PandaCamera(env, 128)
        camera.configure({"blue": [0.3, 0.1], "orange": [0.31, -0.1]})
        initial = camera.capture(start)
        for i in [1, 2, 3, 10, 11, 100 + env.fingers[0], 100 + env.fingers[1]]:
            self.assertTrue(np.any(initial.instance == i), i)
        y, x = np.where(initial.instance == 10)
        xyz = camera.camera.unproject(np.column_stack((x, y, initial.depth[y, x])))
        delta = abs(xyz - start["object"]) - env.payload.half
        np.testing.assert_allclose(delta.max(axis=1), 0.0, atol=1e-6)
        moved = env.advance([0.31, 0.10, 0.465, -6.0])[0]
        after = camera.capture(moved)
        self.assertFalse(np.array_equal(initial.instance, after.instance))
        # Capture uses the supplied observation, even if live state has advanced.
        for field, recorded in zip(camera.capture(start), initial, strict=True):
            np.testing.assert_array_equal(field, recorded)
