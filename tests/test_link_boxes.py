import unittest

import numpy as np
from test_rigid import jaws
from test_urdf import MODEL, read

from robophysics.contact import LinkBox
from robophysics.rigid import Body, LinkPairs
from robophysics.scene import Fixed, StaticScene
from robophysics.world import World


def squeeze():
    pads = [LinkBox(i, (0, 0, 0), (0.01, 0.02, 0.02)) for i in (1, 2)]
    return World(
        arm=jaws()._replace(gravity=np.zeros(3)),
        dt=0.001,
        q=[-0.03, 0.03],
        spheres=pads,
        link_pairs=LinkPairs(pads, [(0, 1)]),
        bodies=[Body(0.12, [0, 0, 0], half_extents=[0.02, 0.015, 0.015])],
    )


class LinkBoxes(unittest.TestCase):
    def test_urdf_and_flat_contact(self):
        robot = read(
            MODEL.replace('<sphere radius=".05"/>', '<box size=".2 .2 .02"/>'), exact_boxes=True
        )
        self.assertIsInstance(robot.spheres[0], LinkBox)
        scene = StaticScene([Fixed([1, 0, -0.06], half_extents=[0.2, 0.2, 0.05])])
        q, v, hits = robot.step([0], [0], [0], 0.001, scene=scene)
        self.assertTrue(hits)
        np.testing.assert_allclose(v, 0, atol=1e-10)
        self.assertAlmostEqual(q[0], 0)

    def test_squeeze(self):
        w = squeeze()
        state = w.step({"arm.effort": [1, -1]}, steps=4)
        self.assertEqual({h.sphere for h in w.contacts}, {0, 1})
        np.testing.assert_allclose(state["arm.q"], [-0.03, 0.03], atol=1e-8)


def check_boxes(device):
    from robophysics.world_batch import WorldBatch

    batch = WorldBatch(squeeze(), 2, device=device)
    if device == "cuda":
        batch.capture()
    batch.step({"arm.effort": [[1, -1], [-1, 1]]}, steps=3)
    closed, opened = batch.state_dict()
    np.testing.assert_allclose(closed["state"]["arm.q"], [-0.03, 0.03], atol=1e-9)
    assert opened["state"]["arm.q"][0] < -0.03
    payload = Body(0.15, [0, 0, 0.05], half_extents=[0.04, 0.02, 0.05])
    payload.angular_momentum[:] = [0.0001, 0.0002, 0.0003]
    free = World(dt=0.001, bodies=[payload], gravity=[0, 0, 0])
    batch = WorldBatch(free, 2, device=device)
    batch.step(steps=8)
    expected = free.step(steps=8)
    for k, v in batch.state_dict()[0]["state"].items():
        np.testing.assert_allclose(v, expected[k], atol=1e-12)
    payload.angular_momentum[:] = 0
    floor = StaticScene([Fixed([0, 0, -0.01], half_extents=[0.5, 0.5, 0.01])])
    batch = WorldBatch(World(dt=0.001, bodies=[payload], scene=floor), 2, device=device)
    batch.step(steps=4)
    np.testing.assert_allclose(
        batch.state_dict()[0]["state"]["body.0.position"], payload.position, atol=1e-9
    )


class BatchBoxes(unittest.TestCase):
    def test_cpu(self):
        check_boxes("cpu")

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        check_boxes("cuda")
