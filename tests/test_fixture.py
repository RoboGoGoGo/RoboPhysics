import unittest

import numpy as np
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.fixture import Fixture
from robophysics.rigid import Body, PadCompliance, step_bodies, step_scene
from robophysics.scene import Fixed


def slide(**kwargs):
    return Fixture(
        [Fixed([0, 0, 0], half_extents=[0.01, 0.1, 0.1], friction=0.0)],
        [0.5],
        [1, 0, 0],
        [0, 0.12],
        **kwargs,
    )


class FixtureTests(unittest.TestCase):
    def test_fixed_body_shares_fixture_frame_without_duplicating_the_slider(self):
        from xml.etree import ElementTree as ET

        from robophysics.fixture_xml import load_fixed_body, load_fixture
        from robophysics.scene import StaticScene

        root = ET.fromstring("""<mujoco><worldbody><body pos="1 0 0"><body name="base" pos="0 2 0">
        <geom type="mesh" contype="0" conaffinity="0"/>
        <geom type="box" name="shelf" size=".5 .1 .02" pos=".2 0 0" friction=".9 .1 .1"/>
        <geom type="sphere" size=".025"/>
        <body name="slider">
          <joint name="open" type="slide" axis="1 0 0" range="0 .2"/>
          <geom type="box" pos=".2 0 .2" size=".4 .1 .04" mass="1"/>
        </body></body></body></worldbody></mujoco>""")
        pose = {"yaw": np.pi / 2, "origin": [2.0, 0.0, 1.0]}
        fixed = load_fixed_body(root, "base", **pose)
        drawer = load_fixture(root, "open", **pose)
        self.assertEqual(len(StaticScene(fixed).shapes), 2)
        self.assertEqual(fixed[0].name, "shelf")
        self.assertEqual(fixed[0].friction, 0.9)
        self.assertAlmostEqual(fixed[1].radius, 0.025)
        np.testing.assert_allclose(fixed[0].position, [0, 1.2, 1], atol=1e-12)
        np.testing.assert_allclose(fixed[0].rotation[:, 0], drawer.axis, atol=1e-12)
        np.testing.assert_allclose(drawer.parts[0].position - fixed[0].position, [0, 0, 0.2])
        with self.assertRaisesRegex(ValueError, "hierarchy"):
            load_fixed_body(root, "slider")
        with self.assertRaisesRegex(ValueError, "unique"):
            load_fixed_body(root, "absent")
        ET.SubElement(root.find(".//body"), "freejoint")
        with self.assertRaisesRegex(ValueError, "hierarchy"):
            load_fixed_body(root, "base")

    def test_fixed_body_rejects_ambiguous_or_empty_geometry(self):
        from xml.etree import ElementTree as ET

        from robophysics.fixture_xml import load_fixed_body

        root = ET.fromstring('<mujoco><worldbody><body name="base"/></worldbody></mujoco>')
        with self.assertRaisesRegex(ValueError, "geometry"):
            load_fixed_body(root, "base")
        ET.SubElement(root.find("worldbody"), "body", name="base")
        with self.assertRaisesRegex(ValueError, "unique"):
            load_fixed_body(root, "base")

    def test_import_joint_axis_and_inertial_frame(self):
        from xml.etree import ElementTree as ET

        from robophysics.fixture_xml import load_fixture

        root = ET.fromstring("""<mujoco><worldbody><body pos="1 0 0"><body>
        <inertial pos=".5 0 0" mass="2" diaginertia=".1 .2 .2"/>
        <joint type="hinge" name="swing" axis="0 0 1" range="-1 1"/>
        <geom type="box" size=".5 .01 .2" pos=".5 0 0"/>
        <geom type="mesh" contype="0" conaffinity="0"/>
        </body></body></worldbody></mujoco>""")
        f = load_fixture(root, "swing", yaw=np.pi / 2)
        self.assertAlmostEqual(f.inertia, 0.7)
        np.testing.assert_allclose(f.com, [0, 1.5, 0], atol=1e-12)
        np.testing.assert_allclose(f.pivot, [0, 1, 0], atol=1e-12)
        root.find(".//geom").set("type", "mesh")
        with self.assertRaisesRegex(ValueError, "box"):
            load_fixture(root, "swing")

    def test_payload_slide_impulse_and_stop(self):
        for n in (0, 5):
            for x, expected in [(0.0, 0.2), (0.12, 0.0)]:
                f = slide(q=x)
                b = Body(0.125, [x - 0.03, 0, 0], radius=0.02)
                b.velocity[0] = 1
                extras = [Body(1, [i, 1, 0], radius=0.01) for i in range(n)]
                hits = step_bodies(extras + [b], 0.001, fixtures=[f], gravity=[0, 0, 0])
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].fixture, 0)
                self.assertAlmostEqual(b.velocity[0], expected)
                self.assertAlmostEqual(f.v, expected)
                self.assertAlmostEqual(f.q, x + 0.001 * expected)

    def test_arm_coupling_and_damping(self):
        f = slide(damping=2.0)
        s = Sphere(1, [0, 0, 0], 0.02)
        _, v, hits = step_scene(
            jaws(), [-0.03, 0.2], [0.5, 0], [0, 0], 0.001, [], [s], fixtures=[f]
        )
        self.assertFalse(hits[0].pad_table)
        self.assertAlmostEqual(0.08 * v[0] + 0.502 * f.v, 0.04)
        self.assertAlmostEqual(f.v, v[0])
        self.assertGreater(f.q, 0)
        u = f.v
        step_bodies([], 0.001, fixtures=[f])
        self.assertAlmostEqual(f.v, 0.5 * u / 0.502)

    def test_door_torque_and_contact(self):
        f = Fixture(
            [Fixed([0.3, 0, 0], half_extents=[0.3, 0.01, 0.4])],
            [2],
            [0, 0, 1],
            [0, 1.5],
            pivot=[0, 0, 0],
        )
        self.assertAlmostEqual(f.inertia, 2 * (0.3**2 + (0.3**2 + 0.01**2) / 3))
        b = Body(0.12, [0.5, -0.03, 0], radius=0.02)
        b.velocity[1] = 1
        step_bodies([b], 0.001, fixtures=[f], gravity=[0, 0, 0])
        angular = np.cross(b.position, b.mass * b.velocity) + b.angular_momentum
        self.assertAlmostEqual(angular[2] + f.inertia * f.v, 0.06)
        self.assertAlmostEqual(b.velocity[1], 0.5 * f.v)
        self.assertGreater(f.shapes()[0].position[1], 0)

    def test_panda_fixture_camera_and_checkpoint(self):
        from robophysics.panda import Panda
        from robophysics.panda_camera import PandaCamera

        drawer = Fixture(
            [Fixed([0.36, 0.14, 0.395], half_extents=[0.03, 0.02, 0.04])],
            [0.2],
            [1, 0, 0],
            [0, 0.15],
            v=0.3,
        )
        env = Panda(fixtures=[drawer], pad_compliance=PadCompliance(40000.0, 20.0, 0.002))
        obs = env.observe()
        sensor = PandaCamera(env)
        sensor.configure({"blue": (0.3, 0.1), "orange": (0.3, -0.1)})
        first = sensor.capture(obs)
        self.assertTrue(np.any(first.instance == 200))
        state = env.snapshot()
        after, _ = env.advance([*obs["tcp"], 0.0])
        self.assertAlmostEqual(after["fixture_q"][0], 0.012)
        self.assertFalse(
            np.array_equal(sensor.capture(after).instance == 200, first.instance == 200)
        )
        np.testing.assert_array_equal(sensor.capture(obs).depth, first.depth)
        np.testing.assert_array_equal(env.restore(state)["fixture_q"], [0.0])

    def test_failed_step_preserves_state(self):
        f = slide(v=0.1)
        b = Body(0.1, [1, 0, 0], half_extents=[0.01, 0.02, 0.02])
        with self.assertRaises(ValueError):
            step_bodies([b], 0.002, fixtures=[f], torques=[[1e6, 0, 0]])
        self.assertEqual((f.q, f.v), (0, 0.1))
        with self.assertRaises(ValueError):
            step_bodies([], 0.001, fixtures=[f, f])
