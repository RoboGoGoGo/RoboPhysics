import unittest
from xml.etree import ElementTree as ET

import numpy as np

from robophysics.articulation import Articulation

TREE = """<mujoco><compiler angle="radian"/><worldbody>
<body name="rail" pos="0 0 .3" quat="1 0 0 1">
<joint type="slide" name="motor" axis="2 0 0" range="0 .1" frictionloss="2"/>
<inertial pos="0 0 .1" mass=".4" diaginertia=".1 .1 .1"/>
</body></worldbody></mujoco>"""


class ArticulationTests(unittest.TestCase):
    def test_explicit_tree(self):
        model = Articulation.from_mjcf(ET.fromstring(TREE))
        np.testing.assert_allclose(
            model.arm.rotation[1] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-14
        )
        np.testing.assert_array_equal(model.arm.axis, [[1.0, 0.0, 0.0]])
        np.testing.assert_array_equal(model.arm.slide, [True])
        np.testing.assert_array_equal(model.frictionloss, [2.0])
        np.testing.assert_array_equal(model.limits, [[0.0, 0.1]])

    def test_rejects_silent_changes_to_dynamics(self):
        for key, value in (
            ("type", "ball"),
            ("axis", "0 0 0"),
            ("stiffness", "2"),
            ("pos", "0 .2 0"),
            ("range", "0 nan"),
            ("armature", "-1"),
            ("limited", "false"),
        ):
            with self.subTest(key=key):
                tree = ET.fromstring(TREE)
                tree.find(".//joint").set(key, value)
                with self.assertRaises(ValueError):
                    Articulation.from_mjcf(tree)
        tree = ET.fromstring(TREE)
        ET.SubElement(tree, "default")
        with self.assertRaises(ValueError):
            Articulation.from_mjcf(tree)
