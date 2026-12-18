"""Tension and deforming cable geometry in the Studio experiments."""

import unittest

import numpy as np

from robophysics.cable_trials import CableTrial
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import record


class CableTests(unittest.TestCase):
    def test_presets_and_unloaded_lanes(self):
        for name in CableTrial.controls:
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=2)
                start = batch.observe()
                frames = record(name)["frames"]
                previous_peak = start[:, batch.state_names.index("peak_tension_N")]
                for frame in frames[1:]:
                    state, _, success = batch.step([frame["action"], [0]])
                    np.testing.assert_allclose(state[0], frame["state"])
                    trial = batch.lanes[0]
                    peak = state[:, batch.state_names.index("peak_tension_N")]
                    self.assertTrue((peak >= previous_peak).all())
                    previous_peak = peak
                    (tube,) = frame["vertices"].values()
                    centers = np.asarray(tube).reshape(-1, 8, 3).mean(1)
                    np.testing.assert_allclose(centers, trial.line.x, atol=5e-7)
                    self.assertTrue(np.isfinite(state).all())
                    self.assertGreaterEqual(trial.line.energy(), 0)
                    if trial.line.pinned.any():
                        np.testing.assert_allclose(
                            trial.line.x[trial.line.pinned], trial.line.targets[trial.line.pinned]
                        )
                np.testing.assert_array_equal(success, [True, False])
                self.assertTrue(
                    batch.camera("front", *config.camera_size).render(lane=0).instance.any()
                )
                np.testing.assert_array_equal(batch.reset(), start)

    def test_static_support_matches_load(self):
        trial = CableTrial("sag", 50)
        for _ in range(55):
            trial.advance(0.7)
        state = trial.measure()
        self.assertAlmostEqual(state["support_N"], trial.line.mass.sum() * 9.81 + 0.7, delta=0.0001)
        # Horizontal reactions cancel in the net force but still load the clips.
        self.assertGreater(state["anchor_N"], 3 * state["support_N"])

    def test_drop_duration_keeps_point_weights_clear_of_guides(self):
        # A visible weight is a marker for a point mass. Only the line itself
        # participates in guide contact.
        config = TaskConfig.from_dict(example("drape"))
        for force in np.linspace(0, CableTrial.controls["drape"][2], 8):
            trial = CableTrial("drape", 50)
            for _ in range(config.max_steps):
                trial.advance(force)
                for guide in trial.guides:
                    offsets = trial.line.x[[0, -1]] - guide.position
                    self.assertGreater(np.linalg.norm(offsets, axis=1).min(), guide.radius + 0.019)
