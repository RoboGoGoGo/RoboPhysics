import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.panda import Panda
from robophysics.rigid import Body


class PandaIntegration(unittest.TestCase):
    @unittest.skipUnless(find_spec("robosuite") and find_spec("mujoco"), "optional reference data")
    def test_native_parameters_against_compiled_reference(self):
        from xml.etree import ElementTree as ET

        import mujoco as mj

        from robophysics.arm import Arm
        from robophysics.articulation import Articulation
        from scripts.panda_reference import reference_xml

        xml = reference_xml()
        ref = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        native = Panda().articulation
        for data in (native, Articulation.from_mjcf(xml)):
            for name, got, expected in zip(
                Arm._fields, data.arm, Arm.from_mujoco(ref, ignore_frictionloss=True), strict=True
            ):
                np.testing.assert_array_equal(got, expected, err_msg=name)
            np.testing.assert_array_equal(data.limits, ref.jnt_range)
            np.testing.assert_array_equal(data.frictionloss, ref.dof_frictionloss)
            self.assertEqual(data.body_names, tuple(ref.body(i).name for i in range(ref.nbody)))
            self.assertEqual(data.joint_names, tuple(ref.joint(i).name for i in range(ref.njnt)))

    def test_open_gripper_transfer_and_slip_from_same_state(self):
        env = Panda()
        initial = env.reset(xy=(0.32, -0.015))
        self.assertGreater(initial["tcp"][2] - initial["object"][2], 0.10)
        self.assertGreater(initial["q"][7], 0.035)
        state = env.snapshot()
        for force, success in ((12.0, True), (0.5, False)):
            obs = env.restore(state)
            for name in initial:
                np.testing.assert_array_equal(obs[name], initial[name])
            peak = 0.0
            for x, y, z, grip, steps in [
                (0.32, -0.015, 0.385, -6.0, 15),
                (0.32, -0.015, 0.385, force, 9),
                (0.32, -0.015, 0.465, force, 12),
                (0.32, 0.095, 0.465, force, 15),
                (0.32, 0.095, 0.386, force, 12),
                (0.32, 0.095, 0.386, -7.0, 10),
                (0.32, 0.095, 0.46, -7.0, 13),
            ]:
                for _ in range(steps):
                    obs, trace = env.advance([x, y, z, grip])
                    peak = max(peak, obs["object"][2] - 0.385)
                    self.assertEqual(trace.shape, (20, 9))
                    self.assertLess(obs["forces"][3], 0.01)
            self.assertEqual(peak > 0.05, success)
            self.assertLess(np.linalg.norm(obs["velocity"]), 0.005)
            self.assertGreater(obs["forces"][2], 1.0)
            self.assertLess(np.linalg.norm(obs["forces"][:2]), 0.01)
            self.assertEqual(abs(obs["object"][1] - 0.095) < 0.01, success)

    def test_both_packages_selectable_from_same_state(self):
        env = Panda()
        other = Body(0.12, [0.365, 0.0, 0.385], half_extents=(0.016, 0.02, 0.025), friction=0.65)
        start = env.reset(xy=(0.265, 0.0), extra_bodies=[other])
        state = env.snapshot()
        other.position[:] = 0
        for selected in (0, 1):
            obs = env.restore(state)
            np.testing.assert_array_equal(obs["body_position"], start["body_position"])
            x = obs["body_position"][selected, 0]
            for y, z, grip, n in [
                (0.0, 0.385, -6.0, 16),
                (0.0, 0.385, 12.0, 10),
                (0.0, 0.465, 12.0, 12),
                (0.1, 0.465, 12.0, 17),
                (0.1, 0.386, 12.0, 12),
                (0.1, 0.386, -7.0, 11),
                (0.1, 0.47, -7.0, 14),
            ]:
                for _ in range(n):
                    obs, _ = env.advance([x, y, z, grip])
                    np.testing.assert_allclose(
                        obs["body_position"][1 - selected],
                        start["body_position"][1 - selected],
                        atol=1e-4,
                    )
                    self.assertEqual(obs["body_forces"][1 - selected, :2].sum(), 0.0)
                if n == 12 and y == 0.0:
                    self.assertGreater(obs["body_position"][selected, 2], 0.445)
                    self.assertGreater(obs["body_forces"][selected, :2].min(), 1.0)
            np.testing.assert_allclose(obs["body_position"][selected], [x, 0.1, 0.385], atol=0.006)
            self.assertGreater(obs["body_forces"][:, 2].min(), 1.0)
            self.assertLess(np.linalg.norm(obs["body_velocity"]), 0.005)

    def test_pair_load_and_branch_replay(self):
        env = Panda()
        stacked = Body(0.08, [0.31, 0.0, 0.435], half_extents=(0.016, 0.02, 0.025))
        env.reset(extra_bodies=[stacked])
        state = env.snapshot()
        action = [0.31, 0.0, 0.5, 0.0]
        obs, trace = env.advance(action)
        np.testing.assert_allclose(obs["body_forces"][:, 3], 0.08 * 9.81, rtol=0.01)
        np.testing.assert_allclose(obs["body_forces"][:, 2], [0.20 * 9.81, 0.0], rtol=0.01)
        env.reset()
        env.restore(state)
        replay, repeat = env.advance(action)
        for name in obs:
            np.testing.assert_array_equal(obs[name], replay[name])
        np.testing.assert_array_equal(trace, repeat)

    @unittest.skipUnless(
        find_spec("robosuite") and find_spec("mujoco"), "requires optional comparison"
    )
    def test_independent_solver_supports_two_body_stack(self):
        from scripts.panda_reference import simulate

        env = Panda()
        b = Body(0.08, [0.31, 0.0, 0.435], half_extents=(0.016, 0.02, 0.025))
        env.reset(extra_bodies=[b])
        trace = simulate(env, np.tile([0.31, 0.0, 0.5, 0.0], (5, 1)))
        np.testing.assert_allclose(trace["body_forces"][-1, :, 3], 0.08 * 9.81, rtol=0.01)
        np.testing.assert_allclose(trace["body_forces"][-1, :, 2], [0.2 * 9.81, 0.0], rtol=0.01)
        np.testing.assert_allclose(
            trace["body_position"][-1], trace["body_position"][0], atol=0.001
        )

    def test_invalid_effort_does_not_advance(self):
        env = Panda()
        with self.assertRaises(ValueError):
            env.advance([1000.0] * 9, mode="effort")
        self.assertEqual(env.ticks, 0)
