"""Drive work, free-body momentum and feedback from matched starts."""

import unittest

import numpy as np

from robophysics.drive_trials import Drive
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import record


class DriveTests(unittest.TestCase):
    def test_presets_under_refinement(self):
        for name in Drive.controls:
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=3)
                start = batch.observe()
                batch.lanes[2].substeps *= 2
                trial = batch.lanes[0]
                selected = [batch.state_names.index(k) for k in ("stored_mJ", "heat_mJ", "work_mJ")]
                for frame in record(name)["frames"][1:]:
                    u = frame["action"]
                    state, _, success = batch.step([u, np.zeros_like(u), u])
                    np.testing.assert_allclose(state[0], frame["state"])
                    stored, loss, work = state[:, selected].T
                    np.testing.assert_allclose(stored + loss, work, atol=1.0e-8, rtol=0)
                    self.assertGreaterEqual(loss.min(), 0.0)
                    if name == "reaction":
                        self.assertAlmostEqual(
                            trial.system.mass.diagonal()[:2] @ trial.system.v[:2], 0.0, places=13
                        )
                    if name == "winch":
                        self.assertGreater(trial.weight.position[2], 0.042)
                        self.assertAlmostEqual(
                            trial.rope.xyz[:, 2].min(), trial.weight.position[2] + 0.028
                        )
                np.testing.assert_array_equal(success, [True, False, True])
                self.assertAlmostEqual(state[0, batch.index], state[2, batch.index], delta=0.05)
                self.assertTrue(
                    batch.camera("front", *config.camera_size).render(lane=0).instance.any()
                )
                np.testing.assert_array_equal(batch.reset(), start)

    def test_steering_symmetry_and_rolling(self):
        config = TaskConfig.from_dict(example("differential"))
        batch, _ = config.build(size=3)
        for _ in range(config.max_steps):
            batch.step([[2.1, 3.4], [3.4, 2.1], [3.0, 3.0]])
        left, right, straight = batch.lanes
        self.assertAlmostEqual(left.heading, -right.heading)
        np.testing.assert_allclose(left.position, right.position * [1, -1], atol=1e-12)
        self.assertAlmostEqual(straight.heading, 0.0, places=12)
        self.assertAlmostEqual(straight.position[1], 0.0, places=12)
        self.assertAlmostEqual(
            straight.position[0], straight.system.q[0] * straight.radius, places=12
        )
        self.assertAlmostEqual(
            left.heading, np.diff(left.system.q[:2])[0] * left.radius / left.track_width
        )

    def test_speed_feedback_reduces_overshoot(self):
        config = TaskConfig.from_dict(example("servo"))
        batch, _ = config.build(size=2)
        for _ in range(config.max_steps):
            state, _, ok = batch.step([[48, 0.45], [48, 0]])
        np.testing.assert_array_equal(ok, [True, False])
        with_feedback, without = state[:, batch.state_names.index("peak_link_deg")]
        self.assertLess(with_feedback, 50)
        self.assertGreater(without, 80)

    def test_electrical_load_and_capacitor_accounting(self):
        for name in ("generator", "regen"):
            frames = record(name)
            final = dict(zip(frames["names"], frames["frames"][-1]["state"], strict=True))
            self.assertLess(final["conversion_mJ"], 0.0)
            if name == "generator":
                self.assertAlmostEqual(final["output_V"], -3 * final["current_A"])
                self.assertLessEqual(final["load_mJ"], final["heat_mJ"])
            else:
                self.assertAlmostEqual(final["capacitor_mJ"], 0.5 * 35 * final["capacitor_V"] ** 2)
                self.assertLess(final["capacitor_mJ"], final["recovered_mJ"])
                self.assertLess(final["recovered_mJ"], final["work_mJ"])
