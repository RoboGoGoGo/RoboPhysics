import unittest
from importlib.util import find_spec

import numpy as np

import robophysics
from robophysics.camera import Pinhole
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera
from robophysics.scene import Fixed, StaticScene


class StudioCameraTests(unittest.TestCase):
    def test_shadow_from_hidden_geometry(self):
        # A small plate casts a shadow on the centre of the receiver.
        # The plate itself lies entirely outside the field of view.
        points = np.array(
            [
                [-1, -1, 0],
                [1, -1, 0],
                [1, 1, 0],
                [-1, 1, 0],
                [0.32, -0.16, 0.5],
                [0.68, -0.16, 0.5],
                [0.68, 0.16, 0.5],
                [0.32, 0.16, 0.5],
            ]
        )
        faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        camera = Pinhole(
            7, 7, [0, 0, 1], [0, 0, 0], up=[0, 1, 0], light=[1, 0, 1], lighting="studio"
        )

        def render(n):
            return camera.render(points, faces[:n], np.full((n, 3), 160, np.uint8), [65535] * n)

        clear = render(2)
        shaded = render(4)
        np.testing.assert_array_equal(shaded.depth, clear.depth)
        np.testing.assert_array_equal(shaded.instance, 65535)
        self.assertTrue(np.all(shaded.rgb[3, 3].astype(int) + 20 < clear.rgb[3, 3]))
        with self.assertRaises(ValueError):
            Pinhole(7, 7, [1, 0, 0], [0, 0, 0], lighting="unknown")

    def test_clipped_triangle_and_materials(self):
        args = (7, 7, [0, 0, 0], [0, 0, 1])
        vertices = [[-0.15, -0.2, 1], [0.15, -0.2, 1], [0, 0.21, -0.1]]
        params = (vertices, [[0, 1, 2]], np.array([[97, 73, 51]], np.uint8), [32])
        for samples in (1, 3):
            lens = Pinhole(*args, up=[0, -1, 0], near=0.1, lighting="studio")
            studio = lens.render(*params, samples=samples)
            metal = lens.render(*params, samples=samples, materials={32: "metal"})
            flat = Pinhole(*args, up=[0, -1, 0], near=0.1).render(*params, samples=samples)
            np.testing.assert_array_equal(studio.depth, flat.depth)
            np.testing.assert_array_equal(studio.instance, flat.instance)
            self.assertFalse(np.array_equal(metal.rgb, studio.rgb))

    @unittest.skipUnless(
        find_spec("numba"), "full scene ray tracing needs the fast extra for tests"
    )
    def test_camera_cache_and_replay(self):
        for task in ("gripper", "pinch"):
            env = robophysics.make(task)
            flat = env.render()
            studio = env.render(lighting="studio")
            self.assertFalse(np.array_equal(flat.rgb, studio.rgb))
            np.testing.assert_array_equal(flat.instance, studio.instance)
            np.testing.assert_array_equal(flat.depth, studio.depth)
            np.testing.assert_array_equal(flat.rgb, env.render().rgb)
            np.testing.assert_array_equal(studio.rgb, env.render(lighting="studio").rgb)
            self.assertEqual(env.batch.sample, 0)

    @unittest.skipUnless(
        find_spec("numba"), "full scene ray tracing needs the fast extra for tests"
    )
    def test_panda_fixed_geometry_and_virtual_targets(self):
        scene = StaticScene([Fixed((0.3, 0, 0.33), half_extents=(0.35, 0.3, 0.03))])
        env = Panda(ground_plane=False, scene=scene)
        obs = env.reset(xy=(0.31, 0))

        def capture(mode, targets):
            lens = Pinhole(64, 64, (0.70, 0, 0.91), (0.315, 0, 0.36), lighting=mode)
            sensor = PandaCamera(env, camera=lens)
            sensor.configure(targets, virtual_targets=True)
            return sensor.capture(obs)

        targets = {"blue": [0.3, 0.1], "orange": [0.31, -0.1]}
        flat = capture("flat", targets)
        studio = capture("studio", targets)
        clean = capture("studio", None)
        self.assertIn(1000, studio.instance)
        self.assertFalse(np.array_equal(studio.rgb, clean.rgb))
        for ref in (flat, clean):
            np.testing.assert_array_equal(studio.instance, ref.instance)
            np.testing.assert_array_equal(studio.depth, ref.depth)
