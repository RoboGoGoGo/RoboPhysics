"""Check forces, shared starts, stress mapping and genuinely coupled grasp outcomes."""

import unittest

import numpy as np

from robophysics import make
from robophysics.elastic_trials import PressTest, ToolTest
from robophysics.material_trials import Rubber
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import record


class ElasticTrials(unittest.TestCase):
    def test_solid_snapshots_and_loads(self):
        for name in (*PressTest.controls, *ToolTest.controls, *Rubber.controls):
            with self.subTest(name=name):
                run = record(name)
                last = run["frames"][-1]
                self.assertTrue(last["success"])
                index = run["names"].index("stress_kPa")
                self.assertGreater(max(frame["state"][index] for frame in run["frames"]), 0.01)
                for frame in run["frames"]:
                    for key, values in frame["stress"].items():
                        self.assertEqual(len(values) * 3, len(run["mesh"][int(key)]["faces"]))
                        self.assertGreaterEqual(min(values), 0.0)
                        self.assertLessEqual(max(values), frame["state"][index] + 0.00001)
                if name in ToolTest.controls:
                    self.assertTrue(any(f["contacts"] for f in run["frames"]))
                values = dict(zip(run["names"], last["state"], strict=True))
                if name == "squeeze":
                    self.assertAlmostEqual(values["sliding_N"], 12.288, delta=0.01)
                    self.assertAlmostEqual(values["bonded_N"], 13.950, delta=0.01)
                if name == "stiffening":
                    self.assertAlmostEqual(values["rubber_N"], 10.535, delta=0.01)
                    self.assertAlmostEqual(values["foam_N"], 16.514, delta=0.01)

    def test_weak_grip_loses_the_same_payload(self):
        config = TaskConfig.from_dict(example("pinch"))
        batch, spec = config.build(size=2)
        self.assertEqual(spec["action_names"], ("finger force", "lift speed"))
        a, b = batch.lanes
        np.testing.assert_array_equal(a.b.x, b.b.x)
        np.testing.assert_array_equal(a.q, b.q)
        camera = batch.camera("front", *config.camera_size)
        np.testing.assert_array_equal(camera.render(lane=0).rgb, camera.render(lane=1).rgb)
        for _ in range(config.max_steps):
            state, _, success = batch.step([[0.75, 0.35], [0.2, 0.35]])
        np.testing.assert_array_equal(success, [True, False])
        self.assertTrue((state[:, batch.state_names.index("carriage_mm")] > 70).all())
        self.assertGreater(a.b.x[:, 2].min(), 0.067)
        self.assertAlmostEqual(b.b.x[:, 2].min(), 0.0, places=7)
        self.assertFalse(np.array_equal(camera.render(lane=0).rgb, camera.render(lane=1).rgb))
        self.assertTrue((a.b.fields().volume_ratio > 0).all())
        batch.reset()
        with self.assertRaises(ValueError):
            batch.step([[0.75, 0.35], [0.20, 1.0]])
        self.assertEqual(batch.sample, 0)
        np.testing.assert_array_equal(batch.lanes[0].b.x, batch.lanes[1].b.x)

    def test_centered_beam_and_boundary_values(self):
        env = make("beam")
        for _ in range(env.config.max_steps):
            env.step([0.6])
        lane = env.batch.lanes[0]
        self.assertAlmostEqual(lane.body.x[lane.tip, 1].mean(), 0.03, places=10)
        frame = lane.geometry()
        faces, owner = lane.body.surface
        self.assertEqual(len(faces), len(owner))
        np.testing.assert_allclose(
            frame["stress"]["0"], lane.body.fields().von_mises[owner] / 1000, atol=1.0e-5
        )
