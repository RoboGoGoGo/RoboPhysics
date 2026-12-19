import unittest
from xml.etree import ElementTree as ET

import numpy as np

from robophysics.arm import dynamics
from robophysics.scene import Fixed, StaticScene
from robophysics.urdf import load_urdf
from robophysics.world import World
from robophysics.world_batch import WorldBatch

MODEL = """<robot name="hinge">
<joint name="axis" type="revolute"><child link="rod"/><parent link="base"/>
<axis xyz="0 2 0"/><limit effort="12" velocity="1" lower="-1" upper="1"/>
<dynamics damping=".25"/></joint>
<link name="rod"><inertial>
<origin xyz=".5 0 0" rpy="0 0 1.5707963267948966"/>
<mass value="2"/><inertia ixx=".2" iyy=".1" izz=".25" ixy=".01" ixz="0" iyz="0"/>
</inertial><collision><origin xyz="1 0 0"/><geometry><sphere radius=".05"/></geometry></collision></link>
<link name="base"/>
</robot>"""


def read(source=MODEL, **kw):
    return load_urdf(ET.fromstring(source), **kw)


class URDFTests(unittest.TestCase):
    def test_world_enforces_imported_effort_on_step_and_restore(self):
        robot = read()
        world = World(dt=0.001, **robot.world_options())
        robot.effort[0] = 24
        stronger = World(dt=0.001, **robot.world_options())
        self.assertNotEqual(world.model_id, stronger.model_id)
        with self.assertRaises(ValueError):
            world.restore(stronger.state_dict())
        for sim, invalid in (
            (world, [12.01]),
            (WorldBatch(world, 2), [[0], [-12.01]]),
        ):
            sim.step({"arm.effort": [-12]})
            sim.step({"arm.effort": [12]})
            before = sim.state_dict()
            with self.assertRaisesRegex(ValueError, "effort"):
                sim.step({"arm.effort": invalid}, steps=2)
            bad = sim.state_dict()
            lane = bad[-1] if isinstance(bad, list) else bad
            lane["state"]["arm.effort"] = [-13]
            with self.assertRaisesRegex(ValueError, "effort"):
                sim.restore(bad)
            self.assertEqual(sim.state_dict(), before)

    def test_effort_limit_configuration(self):
        arm = read().arm
        for limits in ([], [1, 2], [-1], [True], [np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                World(arm=arm, dt=0.001, effort_limits=limits)
        passive = World(arm=arm, dt=0.001, effort_limits=[0])
        passive.step({"arm.effort": [0]})
        with self.assertRaisesRegex(ValueError, "effort"):
            passive.step({"arm.effort": [1e-6]})

    def test_continuous_joint_in_batch_respects_velocity(self):
        robot = read(MODEL.replace("revolute", "continuous"))
        world = World(dt=0.001, q=[7], v=[1], **robot.world_options())
        batch = WorldBatch(world, 2)
        batch.step({"arm.effort": [[12], [-12]]})
        for snap, effort in zip(batch.state_dict(), (12, -12), strict=True):
            q, v, _ = robot.step([7], [1], [effort], 0.001)
            np.testing.assert_allclose(snap["state"]["arm.q"], q)
            np.testing.assert_allclose(snap["state"]["arm.v"], v)

    def test_angular_inertia_and_gravity(self):
        model = read()
        self.assertEqual(model.body_names, ("world", "base", "rod"))
        np.testing.assert_allclose(
            model.arm.inertia[2], [[0.1, -0.01, 0], [-0.01, 0.2, 0], [0, 0, 0.25]], atol=1e-15
        )
        for q in (0, 0.6, -0.3):
            M, b, _, _ = dynamics(model.arm, [q], [0.2])
            self.assertAlmostEqual(M[0, 0], 0.2 + 2 * 0.5**2)
            self.assertAlmostEqual(b[0], -9.81 * np.cos(q) + 0.05)
        q, v, hits = model.step([0], [0], [0], 0.001)
        self.assertAlmostEqual(v[0], 0.001 * 9.81 / 0.7)
        self.assertAlmostEqual(q[0], 0.001 * v[0])
        self.assertEqual(hits, [])

    def test_unloaded_arm_reacts_to_fixed_surface(self):
        model = read()
        bench = StaticScene([Fixed([1.0, 0.0, -0.1], half_extents=[0.3, 0.3, 0.05])])
        q, v, hits = model.step([0], [0], [0], 0.001, scene=bench)
        np.testing.assert_allclose(q, [0], atol=1e-11)
        np.testing.assert_allclose(v, [0], atol=1e-11)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].fixed, 0)
        self.assertAlmostEqual(hits[0].impulse[2], 0.00981)

    def test_prismatic_velocity_position_and_effort(self):
        m = read(MODEL.replace("revolute", "prismatic"))
        q, v, _ = m.step([0], [0], [12], 0.001)
        self.assertAlmostEqual(v[0], 0.006)
        q, v, _ = m.step([0], [1], [12], 0.001)
        self.assertAlmostEqual(v[0], 1.0)
        q, v, _ = m.step([0.9999], [1], [12], 0.001)
        self.assertAlmostEqual(q[0], 1.0)
        with self.assertRaises(ValueError):
            m.step([0], [0], [12.01], 0.001)
        m = read(MODEL.replace("revolute", "continuous"))
        q, v, _ = m.step([7.0], [1.0], [12], 0.001)
        self.assertAlmostEqual(q[0], 7.001)

    def test_fixed_tool_frame_and_geometry_opt_in(self):
        xml = MODEL.replace(
            "</robot>",
            """<link name="tool">
           <visual name="tip"><geometry><box size=".2 .04 .04"/></geometry></visual></link>
           <joint name="mount" type="fixed"><origin xyz="1 0 0"/>
           <parent link="rod"/><child link="tool"/></joint></robot>""",
        )
        self.assertEqual(len(read(xml).spheres), 1)
        self.assertEqual(read(xml).sphere_names, (None,))
        self.assertEqual(read(xml, geometry="none").sphere_names, ())
        with self.assertRaises(ValueError):
            read(xml, geometry="visual")
        m = read(xml, geometry="visual", approximate=True)
        self.assertGreater(len(m.spheres), 1)
        self.assertEqual(m.sphere_names, ("tip",) * len(m.spheres))
        _, _, pos, _ = dynamics(m.arm, [0.5], [0.0])
        np.testing.assert_allclose(pos[-1], [np.cos(0.5), 0.0, -np.sin(0.5)])
        self.assertTrue(all(p.body == 3 for p in m.spheres))

    def test_rejects_unsupported_or_invalid_dynamics(self):
        for source in (
            MODEL.replace("</joint>", '<mimic joint="other"/></joint>'),
            MODEL.replace("revolute", "floating"),
            MODEL.replace('ixx=".2"', 'ixx="-1"'),
            MODEL.replace('xyz="0 2 0"', 'xyz="0 0 0"'),
            MODEL.replace("base", "rod"),
            MODEL.replace('velocity="1"', 'velocity="nan"'),
            MODEL.replace("</robot>", '<link name="isolated"/></robot>'),
        ):
            with self.assertRaises(ValueError):
                read(source)
