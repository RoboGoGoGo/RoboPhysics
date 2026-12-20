import unittest

import numpy as np

from robophysics.rigid import Body
from robophysics.surfaces import ContactPair, Surface, pair_key
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def impacts(device):
    bodies = [Body(1, [x, 0, 0.1], radius=0.1) for x in (0, 1, 2)]
    for body in bodies:
        body.velocity[:] = [1, 0, -1]
    bodies[2].velocity[2] = -0.03
    pair = ContactPair(0.8, kinetic=0.1, restitution=0.5, threshold=0.1)
    surface = {
        "floor": Surface(0),
        pair_key("floor", "body.0"): pair,
        pair_key("body.2", "floor"): pair,
    }
    w = World(dt=0.001, floor=0, bodies=bodies, surfaces=surface)
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    actual = w.step()
    batch.step()
    speed = 1 + 0.00981
    np.testing.assert_allclose(actual["body.0.velocity"], [1 - 0.15 * speed, 0, 0.5 * speed])
    np.testing.assert_allclose(actual["body.1.velocity"], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(actual["body.2.velocity"][2], 0, atol=1e-12)
    for lane in batch.state_dict():
        for j in range(3):
            key = f"body.{j}.velocity"
            np.testing.assert_allclose(lane["state"][key], actual[key], atol=1e-10)


class PairTests(unittest.TestCase):
    def test_cpu(self):
        impacts("cpu")

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        impacts("cuda")

    def test_speed_failure_identifies_lane_and_rolls_back(self):
        from unittest.mock import patch

        task = TaskConfig.from_dict(example("push"))
        batch, _ = task.build(2)
        world = batch.world
        before = world.state_dict()
        solve = world._contact._solve

        def over_speed(*args):
            v = solve(*args)
            v[1, 0] = 0.401
            return v

        with patch.object(world._contact, "_solve", over_speed):
            with self.assertRaisesRegex(
                FloatingPointError, "lane 1 joint 0 speed limit exceeded by 0.001"
            ):
                world.step()
        self.assertEqual(before, world.state_dict())
        world.step()
        self.assertEqual(world._contact.residuals["speed"].max(), 0)

    def test_config(self):
        task = example("push")
        model = task["kwargs"]["scene"]["model"]
        rule = {"sites": ["floor", "body.0"], "friction": 0.1}
        model["contact_pairs"] = [rule]
        batch, _ = TaskConfig.from_dict(task).build()
        model["contact_pairs"] = [dict(rule, sites=rule["sites"][::-1])]
        reverse, _ = TaskConfig.from_dict(task).build()
        self.assertEqual(batch.model_id, reverse.model_id)
        model["contact_pairs"].append(rule)
        with self.assertRaises(ValueError):
            TaskConfig.from_dict(task).build()
        for sites in (["body.4", "floor"], ["floor", "floor"], ["floor"]):
            model["contact_pairs"] = [dict(rule, sites=sites)]
            with self.assertRaises(ValueError):
                TaskConfig.from_dict(task).build()
        for k in [{"restitution": 1.01}, {"threshold": -1}, {"kinetic": 0.9}]:
            with self.assertRaises(ValueError):
                ContactPair(0.2, **k)
