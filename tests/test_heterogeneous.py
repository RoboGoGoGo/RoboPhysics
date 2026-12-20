import unittest

import numpy as np

from robophysics.rigid import Body
from robophysics.surfaces import ContactPair, pair_key
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.world import World
from robophysics.world_batch import BatchFailure, WorldBatch


def world(density=1, friction=1):
    ball = Body(0.23 * density, [0, 0, 0.05], radius=0.05)
    ball.velocity[0] = 1
    box = Body(0.4 / density, [0.4, 0, 0.3], half_extents=[0.015, 0.02, 0.04])
    return World(
        dt=0.001,
        bodies=[ball, box],
        floor=0,
        surfaces={pair_key("body.0", "floor"): ContactPair(0.2 * friction)},
        iterations=6,
    )


class LaneTests(unittest.TestCase):
    def exercise(self, device):
        scales = np.array([0.55, 1.0, 1.75])
        batch = WorldBatch(
            world(),
            3,
            device=device,
            fused=device == "cuda",
            body_density=np.column_stack((scales, 1 / scales)),
            friction_scale=scales,
        )
        if device == "cuda":
            batch.capture()
        actions = {
            "forces": [[0, 0.3, 0], [0.4, 0, 0]],
            "torques": [[0, 0, 0.01], [0.04, -0.01, 0.03]],
        }
        before = batch.state_dict()
        batch.step(actions, steps=5)
        after = batch.state_dict()
        for s, item in zip(scales, after, strict=True):
            solo = world(s, s).step(actions, steps=5)
            for key in solo:
                np.testing.assert_allclose(item["state"][key], solo[key], atol=2e-11)
        batch.reset([2])
        self.assertEqual(batch.state_dict(), [after[0], after[1], before[2]])
        with self.assertRaises(ValueError):
            batch.restore(after[::-1])
        batch.restore(before)
        batch.step(actions, steps=5)
        self.assertEqual(batch.state_dict(), after)

    def test_all_failed_lanes(self):
        b = WorldBatch(World(dt=0.01, bodies=[Body(1, [x, 0, 0], radius=0.1) for x in (0, 1)]), 16)
        states = b.state_dict()
        for s in states[1:]:
            s["state"]["body.1.position"] = [0, 0, 0]
        b.restore(states)
        with self.assertRaises(BatchFailure) as err:
            b.step()
        self.assertEqual(err.exception.lanes, tuple(range(1, 16)))
        self.assertEqual(b.state_dict(), states)

    def test_cpu(self):
        self.exercise("cpu")

    def test_gpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires torch")
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        self.exercise("cuda")

    def test_robots(self):
        task = TaskConfig.from_dict(example("team_lift"))
        batch, meta = task.build(2, dynamics={"link_density": [1, 2]})
        obs = batch.world.step({"arm.target_q": [0.006, 0.01, 0.006, 0.01]})
        self.assertGreater(obs["arm.v"][0, 0], obs["arm.v"][1, 0])
        self.assertEqual(meta["dynamics"]["link_density"], [1, 2])
        for bad in ([-1, 1], [1, np.inf], [1], [[1, 1], [1, 1]]):
            with self.assertRaises(ValueError):
                WorldBatch(world(), 2, friction_scale=bad)
