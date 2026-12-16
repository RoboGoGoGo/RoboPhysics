import unittest
from importlib.util import find_spec

import numpy as np

from robophysics import objects
from robophysics.camera import Pinhole
from robophysics.fill import make_station
from robophysics.scene import Fixed, StaticScene
from robophysics.world_batch import WorldBatch
from robophysics.world_camera import WorldCamera


def station_camera(env):
    lens = Pinhole(160, 120, [0.3, -0.6, 0.65], [0, 0, 0.23], fovy=52)
    return WorldCamera(env, lens, colors={"tap.handle": [255, 100, 0]})


def check_lanes(case, device):
    w = make_station()
    b = WorldBatch(w, 2, device=device)
    camera = station_camera(b)
    reference = station_camera(w)
    with case.assertRaises(ValueError):
        camera.render()
    initial = camera.render(lane=1)
    b.step({"arm.effort": [[0.1], [0]]}, steps=35)
    w.step({"arm.effort": [0.1]}, steps=35)
    state = b.state_dict()
    moved = camera.render(lane=0)
    same = camera.render(lane=1)
    case.assertEqual(b.state_dict(), state)
    case.assertEqual(camera.instances, reference.instances)
    for actual, expected in zip(moved, reference.render(), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_array_equal(same.instance, initial.instance)
    case.assertFalse(np.array_equal(moved.instance, initial.instance))
    for name in ("tap.handle", "platform.plate", "probe.0", "probe.1"):
        case.assertTrue((initial.instance == camera.instance_id(name)).any())
    b.reset([0])
    np.testing.assert_array_equal(camera.render(lane=0).rgb, initial.rgb)


class CameraTests(unittest.TestCase):
    def test_depth_occlusion_instance_and_reset(self):
        w = objects.ball(radius=0.1).world(
            dt=0.01,
            gravity=[0.0, 0.0, 0.0],
            scene=StaticScene([Fixed([0, 0, -0.3], half_extents=[0.3, 0.3, 0.05])]),
        )
        camera = WorldCamera(
            w,
            Pinhole(81, 81, [0, 0, 1], [0, 0, 0], up=[0, 1, 0], fovy=60),
            colors={"body": [255, 0, 0], "fixed.0": [0, 255, 0]},
            samples=3,
        )
        frame = camera.render()
        self.assertEqual(frame.instance.dtype, np.uint16)
        self.assertEqual(frame.instance[40, 40], camera.instance_id("body"))
        self.assertAlmostEqual(frame.depth[40, 40], 0.9, places=6)
        self.assertEqual(frame.rgb[40, 40, 1], 0)
        self.assertEqual(frame.depth[0, 0], 0)
        w.step({"forces": [[2, 0, 0]]}, steps=16)
        shifted = camera.render()
        self.assertEqual(shifted.instance[40, 40], camera.instance_id("fixed.0"))
        self.assertAlmostEqual(shifted.depth[40, 40], 1.25)
        w.reset()
        np.testing.assert_array_equal(camera.render().rgb, frame.rgb)
        with self.assertRaises(ValueError):
            camera.render(lane=0)

    def test_lanes_cpu(self):
        check_lanes(self, "cpu")

    @unittest.skipUnless(find_spec("torch"), "requires CUDA extra")
    def test_lanes_cuda(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        check_lanes(self, "cuda")

    def test_bad_palette(self):
        w = make_station()
        lens = Pinhole(16, 16, [1, 0, 0], [0, 0, 0])
        for colors in (
            {"tap.handle": [256, 0, 0]},
            {"invalid": [0, 0, 0]},
            {"tap.handle": [0, 0, 0], "fixture.0": [1, 1, 1]},
        ):
            with self.assertRaises(ValueError):
                WorldCamera(w, lens, colors=colors)
