"""Check cylinder loads, mass and energy, stroke limits and time refinement."""

import unittest

import numpy as np

from robophysics.air_trials import AirBench
from robophysics.pneumatic import AIR
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import _demo


class PneumaticTrials(unittest.TestCase):
    def test_response_and_refinement(self):
        for name in AirBench.controls:
            with self.subTest(name=name):
                config = TaskConfig.from_dict(example(name))
                batch, _ = config.build(size=2)
                normal, fine = batch.lanes
                fine.substeps *= 2
                start = batch.observe()
                log = []
                errors = np.zeros(2)
                for u in _demo(name, batch, config.max_steps):
                    state, _, success = batch.step([u, u])
                    self.assertTrue(np.isfinite(state).all())
                    log.append(state[0])
                    for i, lane in enumerate(batch.lanes):
                        s = lane.system.state
                        self.assertLess(abs(lane.system.balance()), 1e-10)
                        self.assertAlmostEqual(
                            s.mass.sum() - lane.initial_mass.sum(), s.exchanged, delta=1e-16
                        )
                        for piston, q in zip(lane.system.cylinders, s.q, strict=True):
                            self.assertTrue(0 <= q <= piston.stroke)
                        if name == "airclamp":
                            body = lane.pad
                            np.testing.assert_allclose(body.x[lane.top, 2], 0.04 - s.q[0])
                            # Piston energy already includes the moving surface nodes.
                            top = 0.5 * np.sum(body.mass[lane.top] * body.v[lane.top, 2] ** 2)
                            residual = body.energy() - top + body.dissipated + s.work
                            errors[i] = max(errors[i], abs(residual))
                self.assertTrue(success.all(), state)
                self.assertAlmostEqual(
                    state[0, batch.index], state[1, batch.index], delta=batch.goal["tolerance"] / 3
                )
                v = dict(zip(batch.state_names, np.array(log).T, strict=True))
                self.assertTrue(
                    batch.camera("front", *config.camera_size).render(lane=0).instance.any()
                )
                if name == "airlift":
                    np.testing.assert_allclose(v["potential_mJ"], -v["work_mJ"], atol=1e-9)
                elif name == "airclamp":
                    self.assertLess(errors[0], 4e-6)
                    self.assertLess(errors[1], 0.6 * errors[0])
                    self.assertGreater(v["loss_mJ"][-1], 0)
                    self.assertGreater(v["stress_kPa"][-1], 1)
                    mass = normal.system.state.mass[0]
                    normal.advance(-100)
                    self.assertLess(normal.flow, 0)
                    self.assertAlmostEqual(normal.system.state.mass[0] - mass, normal.flow / 100)
                elif name == "vacuum":
                    self.assertLess(v["chamber_kPa"][-1], AIR.pressure / 2000)
                    self.assertGreater(v["suction_N"][-1], 1.5 * 9.81)
                    np.testing.assert_allclose(v["rise_mm"] * 1.5 * 9.81, -v["work_mJ"], atol=1e-9)
                elif name == "meterout":
                    self.assertGreater(v["second_kPa"][-1], 250)
                    np.testing.assert_allclose(
                        v["thrust_N"], 0.45 * (v["chamber_kPa"] - v["second_kPa"])
                    )
                elif name == "tandem":
                    self.assertLess(np.ptp(v["mass_g"]), 1e-13)
                    self.assertLess(v["stroke_mm"][-1], 40)
                    self.assertGreater(v["follower_mm"][-1], 30)
                elif name == "airspring":
                    self.assertAlmostEqual(v["chamber_kPa"][-1], v["second_kPa"][-1], delta=0.01)
                    self.assertGreater(v["air_K"][-1] - v["second_K"][-1], 25)
                    self.assertLess(v["wall_mJ"][-1], 0)
                elif name == "compressor":
                    self.assertTrue((np.diff(v["pumped_mg"]) >= 0).all())
                    np.testing.assert_allclose(
                        np.cumsum(v["flow_g_s"]) * 10, v["pumped_mg"], atol=1e-10
                    )
                elif name == "cushion":
                    self.assertEqual(v["impact_mJ"][-1], 0)
                np.testing.assert_array_equal(batch.reset(), start)

    def test_closing_or_opening_bleed_fully_can_cause_impact(self):
        sealed = AirBench("cushion", 100)
        open_port = AirBench("cushion", 100)
        for _ in range(example("cushion")["max_steps"]):
            sealed.advance(0)
            open_port.advance(100)
        self.assertGreater(sealed.peak, 1.3)
        self.assertGreater(sealed.system.state.impact, 0.5)
        self.assertLess(open_port.peak, 0.002)
        self.assertGreater(open_port.system.state.impact, 0.3)
        self.assertEqual(open_port.system.state.q[0], 0)
