"""Matched impulse, energy, relaxation and refinement checks for soft pads."""

import unittest

import numpy as np

from benchmarks.force_hold import trial
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import _demo
from robophysics.visco_trials import DrivenPad, ForceGrip, FreePad, Probe


class ViscoTrials(unittest.TestCase):
    def test_response_and_refinement(self):
        for name in (*ForceGrip.controls, *DrivenPad.controls, *FreePad.controls, *Probe.controls):
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=2)
                ordinary, refined = batch.lanes
                refined.substeps *= 2
                start = batch.observe()
                log = []
                for u in _demo(name, batch, config.max_steps):
                    state, _, success = batch.step([u, u])
                    log.append(state[0])
                    if name == "forcehold":
                        self.assertLessEqual(
                            abs(ordinary.upward), 2 * ordinary.friction * ordinary.load + 1e-8
                        )
                        self.assertGreaterEqual(
                            ordinary.body.x[:, 2].min(), ordinary.support - 1e-10
                        )
                        for jaw in ordinary.jaws:
                            self.assertLess(jaw.position[2] - 0.068, ordinary.body.x[:, 2].min())
                            self.assertGreater(jaw.position[2] + 0.068, ordinary.body.x[:, 2].max())
                self.assertTrue(success.all(), state)
                self.assertAlmostEqual(
                    state[0, batch.index], state[1, batch.index], delta=batch.goal["tolerance"] / 3
                )
                values = dict(zip(batch.state_names, np.array(log).T, strict=True))
                self.assertGreater(values["stress_kPa"].max(), 0.01)
                self.assertGreater(values["loss_mJ"][-1], 0)
                self.assertGreaterEqual(np.diff(values["loss_mJ"]).min(), -1e-12)
                for b in ordinary.solids.values():
                    self.assertGreater(b.fields().volume_ratio.min(), 0.8)
                self.assertTrue(
                    batch.camera("front", *config.camera_size).render(lane=0).instance.any()
                )
                if name == "forcehold":
                    self.assertAlmostEqual(values["carriage_mm"][-1], 40.0)
                    self.assertLess(values["gap_mm"][-1], 47.2)
                    self.assertGreater(values["grip_N"][-1], 2.3)
                    self.assertEqual(len(ordinary.contacts), 2)
                elif name == "relax":
                    np.testing.assert_allclose(values["compression_pct"][3:], 12, atol=1e-10)
                    self.assertGreater(values["reaction_N"][3], 1.8 * values["reaction_N"][-1])
                elif name == "creep":
                    work = u[0] * values["extension_mm"][-1]
                    self.assertAlmostEqual(
                        work, values["loss_mJ"][-1] + values["energy_mJ"][-1], delta=0.05
                    )
                    self.assertGreater(values["extension_mm"][-1], values["extension_mm"][5])
                elif name == "hysteresis":
                    self.assertAlmostEqual(values["top_shift_mm"][-1], 0.0, places=9)
                    self.assertGreater(values["shear_N"][-1], 1)
                elif name == "twistrate":
                    self.assertAlmostEqual(values["fast_deg"][-1], values["slow_deg"][-1])
                    self.assertGreater(values["fast_mNm"].max(), values["slow_mNm"].max())
                elif name == "recovery":
                    self.assertEqual(values["reaction_N"][-1], 0)
                    self.assertGreater(values["peak_dent_mm"][-1], 2 * values["dent_mm"][-1])
                    self.assertGreater(ordinary.probe.position[2] - ordinary.pad.radius, 0.04)
                elif name == "ringdown":
                    balance = values["loss_mJ"] + values["energy_mJ"]
                    self.assertLess(np.ptp(balance[3:]), 0.02)
                    self.assertLess(values["energy_mJ"][-1], values["elastic_mJ"][-1] * 0.05)
                elif name == "rebound":
                    self.assertGreater(values["difference_mm"][-1], 1.0)
                    self.assertLessEqual(
                        values["elastic_peak_mm"][-1], 16 + 1000 * u[0] ** 2 / (2 * 9.81)
                    )
                np.testing.assert_array_equal(batch.reset(), start)

    def test_material_memory_and_friction_limit(self):
        fixed = trial(0)
        self.assertGreater(fixed["jaw_N_at_40ms"], 2 * fixed["end_jaw_N"])
        self.assertAlmostEqual(fixed["end_gap_mm"], 48.9)
        self.assertFalse(fixed["lifted"])
        # Force feedback cannot lift the pad if 2 mu N is below its weight.
        slick = trial(16, friction=0.18)
        self.assertLess(2 * 0.18 * slick["peak_jaw_N"], 850 * 0.05**3 * 9.81)
        self.assertFalse(slick["lifted"])
