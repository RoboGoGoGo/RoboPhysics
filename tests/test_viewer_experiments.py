"""Exercise the same inputs in Studio and in matched lanes of the batch API."""

import unittest

import numpy as np

from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import record


class StudioExperiments(unittest.TestCase):
    def test_replay_and_counterfactual_from_the_same_state(self):
        # Pull without releasing the catch, extend without aiming, or leave
        # the drive unpowered. The physical goal must distinguish each pair.
        for name, control in {
            "latch": [0, 2],
            "turret": [0, 2],
            "catch": [0],
            "gears": [0],
            "balance": [0],
            "cart": [0, 0],
            "launch": [0],
            "pump": [0],
            "tap": [0],
            "burner": [0],
            "fan": [0],
            "fridge": [0],
        }.items():
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=2, seed=42)
                frames = record(name, seed=42)["frames"]
                self.assertEqual(len(frames), config.max_steps + 1)
                self.assertTrue(frames[-1]["success"])
                start = batch.reset()
                np.testing.assert_array_equal(start[0], start[1])
                np.testing.assert_allclose(start[0], frames[0]["state"])
                camera = batch.camera("front", *config.camera_size)
                self.assertTrue(camera.render(lane=0).instance.any())
                history = [batch.step([f["action"], control]) for f in frames[1:]]
                state = np.stack([step[0] for step in history])
                np.testing.assert_allclose(state[:, 0], [f["state"] for f in frames[1:]], atol=1e-8)
                np.testing.assert_array_equal(history[-1][2], [True, False])
                np.testing.assert_array_equal(batch.reset(), start)

    def test_tank_inventory_and_flow(self):
        for name in ("pump", "tap"):
            with self.subTest(name=name):
                run = record(name)
                state = np.array([frame["state"] for frame in run["frames"]])
                source, receiver, flow = state[:, :3].T
                np.testing.assert_allclose(source + receiver, 250, atol=1e-9)
                self.assertTrue(np.all(np.diff(receiver) >= 0))
                if name == "tap":
                    self.assertEqual(flow[-1], 0)
                    self.assertGreater(max(flow), 0)
                else:
                    self.assertGreater(flow[-1], 0)
                    self.assertGreater(state[-1, run["names"].index("pressure_Pa")], 1962)

    def test_gear_ratio_and_burner_energy(self):
        for frame in record("gears")["frames"]:
            driver, output, _ = frame["state"]
            self.assertAlmostEqual(output, -2 * driver)
        for frame in record("burner")["frames"]:
            _, _, fuel, temperature = frame["state"]
            self.assertAlmostEqual((1000 - fuel) * 0.6, 40 * (temperature - 300))

    def test_transient_and_sustained_contacts(self):
        launch = record("launch")["frames"]
        self.assertTrue(any(frame["contacts"] for frame in launch))
        self.assertFalse(launch[-1]["contacts"])
        catch = record("catch")["frames"]
        self.assertFalse(catch[0]["contacts"])
        self.assertAlmostEqual(catch[-1]["state"][-1], 0.08 * 9.81, places=4)
