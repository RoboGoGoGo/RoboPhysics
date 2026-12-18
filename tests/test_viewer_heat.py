"""Check temperature fields, thermometry, energy and elastic response in Studio."""

import unittest

import numpy as np

from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.thermal_trials import ROOM, Brake, HeatFlow, HeatStrip, TouchBench
from robophysics.viewer import _demo


class ThermalTrials(unittest.TestCase):
    def test_maps_energy_and_refinement(self):
        for name in (
            *HeatFlow.controls,
            *TouchBench.controls,
            *HeatStrip.controls,
            *Brake.controls,
        ):
            with self.subTest(name=name):
                self.check_run(name)

    def check_run(self, name):
        config = TaskConfig.from_dict(example(name))
        batch, _ = config.build(size=2)
        initial = batch.observe()
        a, fine = batch.lanes
        fine.substeps *= 2
        readings = []
        for action in _demo(name, batch, config.max_steps):
            state, _, success = batch.step([action, action])
            self.assertTrue(np.isfinite(state).all())
            readings.append(state[0])
            for lane, row in zip(batch.lanes, state, strict=True):
                s = dict(zip(batch.state_names, row, strict=True))
                if name == "heatprobe":
                    for patch in lane.patches:
                        self.assertTrue(
                            np.all((patch.temperature >= 286) & (patch.temperature <= 310))
                        )
                elif name == "brakeheat":
                    self.assertAlmostEqual(s["heat_J"], s["friction_J"], places=8)
                    self.assertAlmostEqual(s["kinetic_J"] + s["heat_J"], 24.2, places=8)
                else:
                    self.assertAlmostEqual(
                        s["heat_J"], s["supplied_J"] - s.get("rejected_J", 0), places=8
                    )
            self.assertAlmostEqual(
                state[0, batch.index], state[1, batch.index], delta=batch.goal["tolerance"] / 5
            )
        self.assertTrue(success.all())
        temperature = a.geometry()["temperature"]
        self.assertTrue(temperature)
        for key, values in temperature.items():
            part = a.parts[int(key)]
            self.assertEqual(len(values), len(part.faces))
            self.assertTrue(np.isfinite(values).all())
            # Surface triangles should enclose a positive oriented volume.
            x, y, z = part.xyz[part.faces].transpose(1, 0, 2)
            self.assertGreater(np.sum(x * np.cross(y, z)), 0)
        self.assertTrue(batch.camera("front", *config.camera_size).render(lane=0).instance.any())
        v = dict(zip(batch.state_names, np.array(readings).T, strict=True))
        if name == "heatprobe":
            self.assertLess(v["warm_gap_K"][-1], 0.002)
            self.assertGreater(v["second_gap_K"][-1], 4)
            self.assertAlmostEqual(v["fraction_a_pct"][-1], 100 / 3, delta=0.05)
            self.assertAlmostEqual(v["fraction_b_pct"][-1], 80, delta=0.05)
        elif name == "heatbend":
            self.assertLess(v["bend_mm"][29], 0)
            self.assertGreater(v["bend_mm"][-1], 1.5)
            self.assertLess(v["uniform_mm"][-1], 0)
            self.assertTrue(np.all(v["top_K"] > v["base_K"]))
        elif name == "heatgrip":
            # Load appears only after contact. Tip stiffness is 750 N/m.
            np.testing.assert_allclose(v["gap_mm"], np.maximum(6, 10 - 2 * v["free_mm"]))
            np.testing.assert_allclose(v["grip_N"], 0.75 * np.maximum(0, v["free_mm"] - 2))
        elif name == "brakeheat":
            stop = a.inertia * 110 / (action[0] * a.friction * a.radius)
            self.assertAlmostEqual(v["turns"][-1], 55 * stop / (2 * np.pi))
            self.assertTrue(np.all(np.diff(v["spin_rad_s"]) <= 0))
            self.assertEqual(v["spin_rad_s"][-1], 0)
        elif name == "insulation":
            self.assertAlmostEqual(v["heat_J"][-1], 2 * 2 * action[0])
            self.assertGreater(v["coating_K"][-1], v["bare_skin_K"][-1])
        elif name == "scanheat":
            self.assertAlmostEqual(v["head_mm"][-1], 6 + 2.5 * action[0])
            self.assertAlmostEqual(v["heat_J"][-1], 45 * 2.5)
        elif name == "fin":
            self.assertGreater(v["forced_K"][-1], ROOM)
            self.assertTrue(np.all(v["passive_K"] > v["forced_K"]))
        elif name == "cutout":
            opened = v["opened"].astype(bool)
            self.assertTrue(opened.any() and not opened.all())
            self.assertTrue(np.all(v["peak_K"][~opened] < 360))
            self.assertTrue(np.all(v["current_A"][opened] == 0))
            self.assertGreater(v["peak_K"][-1], v["center_K"][-1])
        np.testing.assert_array_equal(batch.reset(), initial)

    def test_warm_start_contrast_is_an_initial_condition(self):
        equal = TouchBench("heatprobe", 50)
        for u in [0, 12, 14, 9]:
            equal.advance(u)
        frame = equal.measure()
        self.assertEqual(frame["observed"], 0)
        self.assertEqual(frame["warm_gap_K"], frame["second_gap_K"])

    def test_same_energy_different_exposure(self):
        slow, fast = [HeatFlow("scanheat", 10) for _ in range(2)]
        for _ in range(25):
            slow.advance(16)
            fast.advance(32)
        self.assertAlmostEqual(slow.measure()["heat_J"], fast.measure()["heat_J"])
        self.assertGreater(slow.measure()["hottest_K"], fast.measure()["hottest_K"])
        self.assertLess(slow.measure()["track_K"], fast.measure()["track_K"])
