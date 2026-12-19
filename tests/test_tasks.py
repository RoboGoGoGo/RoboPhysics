import json
import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.tasks import TaskBatch, _model, example


class TaskTests(unittest.TestCase):
    def test_urdf_limits_contact_and_replay(self):
        scene = example("push")["kwargs"]["scene"]
        batch = TaskBatch(scene, 2, control_hz=25)
        self.assertEqual(batch.action_names, ("arm.slide.effort",))
        camera = batch.camera("side", 64, 80)
        start = camera.render(lane=0)
        self.assertEqual(start.depth.shape, (64, 80))
        actions = [[2], [0]]
        history = [batch.step(actions) for _ in range(15)]
        self.assertTrue(any(s[0, -1] > 0 for s, _, _ in history))
        self.assertTrue(any(goal[0] for _, _, goal in history))
        for state, reward, goal in history:
            self.assertLessEqual(abs(state[0, 1]), 0.400000001)
            self.assertAlmostEqual(state[1, 2], 0.095)
            self.assertAlmostEqual(reward[0], -abs(state[0, 2] - 0.22))
            self.assertFalse(goal[1])
        self.assertAlmostEqual(state[0, 0], 0.2)
        self.assertFalse(np.array_equal(camera.render(lane=0).rgb, start.rgb))
        batch.reset()
        np.testing.assert_array_equal(camera.render(lane=0).rgb, start.rgb)
        for expected in history:
            for x, y in zip(expected, batch.step(actions), strict=True):
                np.testing.assert_array_equal(x, y)

    def test_scalar_speed_limits(self):
        model = example("push")["kwargs"]["scene"]["model"]
        model["objects"] = []
        world, *_ = _model(model, 0.002)
        with self.assertRaisesRegex(ValueError, "effort"):
            world.step({"arm.effort": [1e6]})
        state = world.step({"arm.effort": [2]}, steps=50)
        self.assertAlmostEqual(state["arm.v"][0], 0.4)
        snap = world.state_dict()
        snap["state"]["arm.v"] = [1.2]
        with self.assertRaises(ValueError):
            world.restore(snap)
        model["robot"]["v"] = [-0.5]
        with self.assertRaises(ValueError):
            _model(model, 0.002)

    def test_named_controls_and_seeded_delay(self):
        scene = {
            "format": "robophysics.scene/1",
            "model": {"type": "assembly", "objects": [{"type": "drawer", "name": "tray"}]},
            "sensors": [
                {"name": "displacement", "source": "tray.panel.q", "noise": 0.001, "delay": 1}
            ],
            "actions": [{"field": "tray.panel.effort", "low": -5, "high": 5, "unit": "N"}],
        }
        b = TaskBatch(scene, 3, control_hz=100, seed=2)
        a = [[2], [0], [1]]
        start = b.observe()
        s, r, g = b.step(a)
        np.testing.assert_array_equal(start, s)
        self.assertIsNone(g)
        np.testing.assert_array_equal(r, np.zeros(3))
        next_state = b.step(a)[0]
        self.assertFalse(np.array_equal(start, next_state))
        b.reset()
        b.step(a)
        np.testing.assert_array_equal(next_state, b.step(a)[0])
        scene["actions"].append(dict(scene["actions"][0], field="fixture.0.effort"))
        with self.assertRaises(ValueError):
            TaskBatch(scene, 1, control_hz=100)

    def test_bad_task_inputs(self):
        scene = example("station")["kwargs"]["scene"]
        for x in [
            dict(scene, format="unknown"),
            dict(scene, script="bad"),
            dict(scene, goal={}),
            dict(scene, physics_hz=501),
            dict(scene, sensors=scene["sensors"] * 2),
            dict(scene, model={"type": "assembly", "robot": {"urdf": "some/path"}}),
        ]:
            with self.subTest(model=x["model"]), self.assertRaises(ValueError):
                TaskBatch(x, 1, control_hz=20)
        b = TaskBatch(scene, 1, control_hz=20)
        for bad in [[], [0], [[1]], [[np.nan]], [[True]], [[0.1, 0.2]]]:
            with self.assertRaises(ValueError):
                b.step(bad)
        self.assertEqual(b.suite.sample, 0)
        self.assertEqual(
            b.scene_id,
            TaskBatch(json.loads(json.dumps(scene, sort_keys=True)), 1, control_hz=20).scene_id,
        )

    @unittest.skipUnless(find_spec("torch"), "torch unavailable")
    def test_cuda_tasks(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        for name in ("push", "station"):
            config = example(name)

            def build(device, config=config):
                return TaskBatch(
                    config["kwargs"]["scene"], 32, device=device, control_hz=config["control_hz"]
                )

            cpu, gpu = build("cpu"), build("cuda")
            a = np.linspace(0.05, 0.5, 32)[:, None]
            action = torch.as_tensor(a, device="cuda")
            for _ in range(10):
                for x, y in zip(cpu.step(a), gpu.step(action), strict=True):
                    np.testing.assert_allclose(x, y.cpu().numpy(), rtol=1e-7, atol=1e-8)
            gpu.reset()
            np.testing.assert_array_equal(cpu.reset(), gpu.observe().cpu().numpy())
