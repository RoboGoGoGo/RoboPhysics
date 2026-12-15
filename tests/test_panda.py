import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.panda import Panda


@unittest.skipUnless(find_spec("robosuite") and find_spec("mujoco"), "requires panda extra")
class PandaIntegration(unittest.TestCase):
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

    def test_invalid_effort_does_not_advance(self):
        env = Panda()
        with self.assertRaises(ValueError):
            env.advance([1000.0] * 9, mode="effort")
        self.assertEqual(env.ticks, 0)
