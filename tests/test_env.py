import unittest
from importlib.util import find_spec

import numpy as np

import robophysics
from robophysics.task_config import TaskConfig, host
from robophysics.tasks import example

CONTROLS = {"door": 0.36, "drawer": 3, "gripper": 4}


class EpisodeTests(unittest.TestCase):
    def test_matched_starts_contact_and_replay(self):
        for name, effort in CONTROLS.items():
            with self.subTest(task=name):
                env = robophysics.make(name, terminate_on_success=True)
                first, info = env.reset()
                start = env.render().rgb
                self.assertEqual(info["time"], 0)
                self.assertEqual(start.shape, (120, 160, 3))
                self.assertFalse(env.step([0])[4]["success"])
                np.testing.assert_array_equal(first, env.reset()[0])
                batch, _ = env.config.build(2)
                for i in range(env.config.max_steps):
                    state, reward, done, limit, info = env.step([effort])
                    states, rewards, goals = batch.step([[effort], [0]])
                    self.assertEqual(info["time"], (i + 1) / 25)
                    np.testing.assert_allclose(state, states[0], atol=1e-9)
                    self.assertAlmostEqual(reward, rewards[0])
                    self.assertFalse(goals[1])
                    self.assertFalse(limit)
                    if done:
                        break
                self.assertTrue(done and info["success"])
                self.assertGreater(state[-1], 0)
                self.assertFalse(np.array_equal(start, env.render().rgb))
                with self.assertRaises(RuntimeError):
                    env.step([effort])
                env.reset()
                np.testing.assert_array_equal(start, env.render().rgb)

    def test_horizon_and_seeded_sensors(self):
        task = example("gripper")
        task["max_steps"] = 3
        task["kwargs"]["scene"]["sensors"][0].update(noise=0.001)
        env = robophysics.make(TaskConfig.from_dict(task), seed=7)
        start = env.reset()[0]
        for bad in [4, [], [7], [np.nan], [True], [[1]]]:
            with self.assertRaises(ValueError):
                env.step(bad)
        for i in range(3):
            _, _, terminated, truncated, info = env.step([4])
            self.assertEqual(info["step"], i + 1)
            self.assertFalse(terminated)
            self.assertEqual(truncated, i == 2)
        self.assertTrue(info["success"])
        with self.assertRaises(RuntimeError):
            env.step([0])
        self.assertFalse(np.array_equal(start, env.reset(seed=8)[0]))
        np.testing.assert_array_equal(start, env.reset(seed=7)[0])

    def test_unscored_and_no_camera(self):
        task = example("push")
        del task["kwargs"]["scene"]["goal"]
        task["cameras"] = []
        env = robophysics.make(task)
        self.assertIsNone(env.step([1])[4]["success"])
        with self.assertRaises(ValueError):
            env.render()

    @unittest.skipUnless(find_spec("torch"), "torch unavailable")
    def test_parallel_manipulation(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        for name, effort in CONTROLS.items():
            task = example(name)
            cpu, _ = TaskConfig.from_dict(task).build(32)
            task["kwargs"]["device"] = "cuda"
            gpu, _ = TaskConfig.from_dict(task).build(32)
            action = np.array([[0], [effort]] * 16)
            for _ in range(task["max_steps"]):
                expected = cpu.step(action)
                actual = gpu.step(action)
                for x, y in zip(expected, actual, strict=True):
                    np.testing.assert_allclose(x, host(y), atol=1e-7, rtol=1e-6, err_msg=name)
            np.testing.assert_array_equal(host(actual[2]), [False, True] * 16)
