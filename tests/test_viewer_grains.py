"""Bulk measurements are derived from recorded particle positions."""

import unittest

import numpy as np

from robophysics.grain_trials import GrainTrial
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import record


class GranularTests(unittest.TestCase):
    def test_gates_tools_and_grain_inventory(self):
        for name in GrainTrial.controls:
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=2)
                baseline = batch.observe()
                run = record(name)
                frames = run["frames"]
                for frame in frames[1:]:
                    state, _, success = batch.step([frame["action"], [0]])
                    np.testing.assert_allclose(state[0], frame["state"])
                    index = batch.state_names.index("total_g")
                    np.testing.assert_array_equal(state[:, index], baseline[:, index])
                    self.assertLess(batch.lanes[0].grains.overlap, 0.15)
                np.testing.assert_array_equal(success, [True, False])
                self.assertTrue(
                    batch.camera("front", *config.camera_size).render(lane=0).instance.any()
                )
                for cloud in batch.lanes[0].clouds:
                    self.assertIn(
                        cloud.xyz.round(6).ravel().tolist(), frames[-1]["vertices"].values()
                    )
                np.testing.assert_array_equal(batch.reset(), baseline)

    def test_separation_and_feed(self):
        run = record("sieve")
        fine, coarse = [np.reshape(x, (-1, 3)) for x in run["frames"][-1]["vertices"].values()]
        self.assertEqual(len(coarse), 25)
        self.assertTrue((coarse[:, 2] > 0.1).all())
        self.assertGreater((fine[:, 2] < 0.1).sum(), 50)
        run = record("hopper")
        mass = run["names"].index("dispensed_g")
        (center,) = run["frames"][-1]["vertices"].values()
        n = np.count_nonzero(np.array(center[2::3]) < 0.095)
        self.assertAlmostEqual(
            run["frames"][-1]["state"][mass], n * 4 * np.pi / 3 * 0.0085**3 * 1400 * 1000
        )
