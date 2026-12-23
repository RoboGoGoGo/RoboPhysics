import unittest

import numpy as np

from robophysics.rigid import Body
from robophysics.surfaces import ContactPair, Surface, pair_key
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.world import World
from robophysics.world_batch import BatchFailure, WorldBatch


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
    def check_budget(self, device, fused=False):
        bodies = [Body(0.2, [0, 0, 0.025 + i * 0.05], radius=0.025) for i in range(4)]
        w = World(dt=0.002, bodies=bodies, iterations=2, floor=0)
        b = WorldBatch(w, 2, device=device, fused=fused)
        saved = b.state_dict()
        for i in range(4):
            saved[0]["state"][f"body.{i}.position"][2] += 1
        b.restore(saved)
        if device == "cuda":
            b.capture()
        with self.assertRaisesRegex(BatchFailure, "lane 1 contact_error") as failure:
            b.step_adaptive(max_contact_error=1e-4, max_iterations=5)
        self.assertEqual(failure.exception.lanes, (1,))
        self.assertEqual(saved, b.state_dict())
        self.assertFalse(b.contacts)
        options = {"max_contact_error": 1e-4, "max_iterations": 128}
        _, report = b.step_adaptive(**options)
        actual = b.state_dict()[1]["state"]
        reference, _ = w.step_adaptive(**options)
        d = w.diagnostics()
        self.assertEqual(report.solver_iterations, d.solver_iterations)
        self.assertEqual(float(report.contact_error[0]), 0)
        self.assertAlmostEqual(float(report.contact_error[1]), d.contact_error, places=12)
        for key in reference:
            np.testing.assert_allclose(actual[key], reference[key], atol=1e-12)
        previous = b.contacts
        checkpoint = b.state_dict()
        with self.assertRaises(BatchFailure):
            b.step_adaptive(max_contact_error=1e-12, max_iterations=3)
        self.assertEqual(checkpoint, b.state_dict())
        for hit, old in zip(b.contacts, previous, strict=True):
            self.assertTrue((hit.impulse == old.impulse).all())
        b.step()
        w.step()
        for key, value in b.state_dict()[1]["state"].items():
            np.testing.assert_allclose(value, w.observe()[key], atol=1e-12)

    def test_adaptive(self):
        self.check_budget("cpu")
        b = WorldBatch(World(dt=0.002, bodies=[Body(0.2, [0, 0, 1], radius=0.1)], iterations=4), 2)
        for tol, maximum in [(None, 8), (np.nan, 4), (0, 3), (False, 4)]:
            with self.assertRaises(ValueError):
                b.step_adaptive(max_contact_error=tol, max_iterations=maximum)
        _, report = b.step_adaptive(max_contact_error=0, max_iterations=8)
        self.assertEqual(report.solver_iterations, 4)
        np.testing.assert_array_equal(report.contact_error, 0)

    def test_adaptive_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        self.check_budget("cuda")
        self.check_budget("cuda", fused=True)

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


def _stack_gap(device):
    # The free-fall speed is identical on both sides. Only a supported
    # lower box should cause contact across the initial ten-micron gap.
    for floor in [0.0, -np.inf]:
        boxes = [
            Body(0.2, [0, 0, z], half_extents=[0.04, 0.04, 0.025], friction=0)
            for z in [0.025, 0.07501]
        ]
        world = World(dt=0.002, bodies=boxes, floor=floor, iterations=64)
        batch = WorldBatch(world, 2, device=device, fused=device == "cuda")
        if device == "cuda":
            batch.capture()
        batch.step()
        for state in (world.step(), batch.state_dict()[0]["state"]):
            expected = [0, -0.005] if floor == 0 else [-0.01962, -0.01962]
            np.testing.assert_allclose(
                [state[f"body.{i}.velocity"][2] for i in range(2)], expected, atol=1e-9
            )
        if floor == 0:
            assert world.diagnostics().max_penetration < 1e-9
        else:
            assert not world.contacts


def test_stack_gap():
    _stack_gap("cpu")


def test_stack_gap_cuda():
    import pytest

    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    _stack_gap("cuda")
