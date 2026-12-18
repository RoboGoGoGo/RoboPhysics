"""Check bench dynamics independently of phase and replay frame rate."""

import unittest

import numpy as np

from robophysics.oscillator_trials import Vibration
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import record


class VibrationTests(unittest.TestCase):
    def test_control_response_and_work_balance_under_refinement(self):
        for name in Vibration.controls:
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=3)
                start = batch.observe()
                batch.lanes[2].substeps *= 2
                indices = [batch.state_names.index(k) for k in ("energy_mJ", "heat_mJ", "work_mJ")]
                frames = record(name)["frames"]
                for frame in frames[1:]:
                    command = frame["action"]
                    state, _, success = batch.step([command, [0], command])
                    np.testing.assert_allclose(state[0], frame["state"])
                    stored, heat, work = state[:, indices].T
                    np.testing.assert_allclose(stored + heat, work, atol=1e-8, rtol=0)
                    self.assertGreaterEqual(heat.min(), 0.0)
                    np.testing.assert_array_equal(state[1], start[1])
                np.testing.assert_array_equal(success, [True, False, True])
                self.assertAlmostEqual(state[0, batch.index], state[2, batch.index], delta=0.05)
                self.assertTrue(
                    batch.camera("front", *config.camera_size).render(lane=0).instance.any()
                )
                np.testing.assert_array_equal(batch.reset(), start)

    def test_absorber_changes_sign_off_design(self):
        # The two main carriages see the same drive. Compare RMS using the
        # recorded positions, independently of the solver's rolling window.
        for hz, expected in ((4, 96.0), (3, -133.35)):
            config = TaskConfig.from_dict(example("absorber"))
            trial = Vibration("absorber", 50)
            positions = []
            for _ in range(config.max_steps):
                trial.advance(hz)
                positions.append(
                    [sled.position[0] - x for sled, x in zip(trial.sleds, trial.rest, strict=True)]
                )
            bare, fitted, _ = np.sqrt(np.mean(np.square(positions[-25:]), axis=0))
            self.assertAlmostEqual(trial.measure()["reduction_pct"], 100 * (1 - fitted / bare))
            self.assertAlmostEqual(trial.measure()["reduction_pct"], expected, delta=0.05)
