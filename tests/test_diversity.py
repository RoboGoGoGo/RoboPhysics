import unittest

import numpy as np

from robophysics.diversity import TASKS, sample_task, simulate
from robophysics.tasks import example
from robophysics.viewer import record


class DiversityTests(unittest.TestCase):
    def test_identity_and_seed(self):
        for name in TASKS:
            self.assertEqual(sample_task(name, seed=11, dynamics=False, reset=False), example(name))
            for mode in ({"dynamics": False}, {"reset": False}):
                a = sample_task(name, seed=11, **mode)
                self.assertEqual(a, sample_task(name, seed=11, **mode))
                self.assertNotEqual(a, sample_task(name, seed=12, **mode))
                self.assertEqual(
                    a["kwargs"]["scene"]["cameras"], example(name)["kwargs"]["scene"]["cameras"]
                )
        for seed in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                sample_task("gripper", seed=seed)

    def test_paired_rollout(self):
        a, b = simulate("curved_pick", seed=42)
        self.assertEqual(a["frames"][0], b["frames"][0])
        self.assertNotEqual(a["frames"][-1]["success"], b["frames"][-1]["success"])
        self.assertTrue(any(f["contacts"] for f in a["frames"]))
        for run in (a, b):
            replay = record(
                run["physics"]["config"], [f["action"] for f in run["frames"][1:]], seed=run["seed"]
            )
            for f, g in zip(run["frames"], replay["frames"], strict=True):
                np.testing.assert_allclose(f["poses"], g["poses"], atol=1e-10)
                self.assertEqual(f["success"], g["success"])
        c = simulate("curved_pick", seed=42, paired=False, dynamics=False)[0]
        self.assertEqual(c["frames"][0]["poses"], a["frames"][0]["poses"])
        self.assertNotEqual([f["state"] for f in a["frames"]], [f["state"] for f in c["frames"]])
