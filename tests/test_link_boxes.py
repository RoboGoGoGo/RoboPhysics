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
