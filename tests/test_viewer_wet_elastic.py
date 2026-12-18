"""Cross-check fluid, solid and sensor signals against independent balances."""

import unittest

import numpy as np

from benchmarks.dynamic_scale import compare
from robophysics.task_config import TaskConfig
from robophysics.tasks import example
from robophysics.viewer import _demo
from robophysics.wet_elastic_trials import WetDrive, WetImpact


def flooded(body, water):
    """Check liquid centers inside deformed tetrahedra without using contact queries."""
    tet = body.x[body.cells]
    lo, hi = tet.min(1), tet.max(1)
    inside = np.ones((len(tet), len(water)), bool)
    for k in range(3):
        inside &= (lo[:, k, None] < water[:, k]) & (water[:, k] < hi[:, k, None])
    t, p = np.where(inside)
    if not len(t):
        return False
    basis = (tet[t, 1:] - tet[t, :1]).transpose(0, 2, 1)
    u = np.linalg.solve(basis, (water[p] - tet[t, 0])[:, :, None])[:, :, 0]
    return np.any((u.min(1) > 1e-9) & (u.sum(1) < 1 - 1e-9))


class WetElasticTests(unittest.TestCase):
    def test_wet_experiments(self):
        for name in (*WetImpact.controls, *WetDrive.controls):
            with self.subTest(name=name):
                self.check_run(name)

    def check_run(self, name):
        config = TaskConfig.from_dict(example(name))
        batch, _ = config.build(size=2)
        a, fine = batch.lanes
        fine.substeps *= 2
        before = batch.observe()
        b, w = a.pad, a.water
        m = 0.064 if name == "softscale" else w.mass
        loss = 0.0
        peak = 0.0
        readings = []
        for action in _demo(name, batch, config.max_steps):
            state, _, success = batch.step([action, action])
            self.assertTrue(np.isfinite(state).all())
            s = dict(zip(batch.state_names, state[0], strict=True))
            u = action[0]
            self.assertAlmostEqual(w.mass, m)
            self.assertLess(abs(w.ratio.mean() - 1), 0.04)
            self.assertGreaterEqual(s["loss_mJ"], loss)
            loss = s["loss_mJ"]
            peak = max(peak, s["stress_kPa"])
            for body in a.solids.values():
                self.assertFalse(flooded(body, w.x))
                self.assertGreater(body.fields().volume_ratio.min(), 0.7)
                np.testing.assert_array_equal(body.x[body.pinned], body.targets[body.pinned])
            momentum = w.v.mean(0) * m
            balance = momentum + a.transfer
            if name == "touchjet":
                # The water only pushes the probe through the floating pad.
                self.assertAlmostEqual(balance[0], m * u, places=12)
                total = momentum[0] + b.mass @ b.v[:, 0] + a.arm.mass[1] * a.v[0]
                self.assertAlmostEqual(total, m * u, places=12)
            elif name == "hammer":
                self.assertAlmostEqual(balance[0], m * u, places=12)
            elif name in ("twistflow", "wetbeam"):
                np.testing.assert_allclose(balance, 0, atol=1e-12)
                if name == "wetbeam":
                    self.assertLess(w.x[:, 1].max(), a.dry.x[:, 1].min())
            elif name in ("splashpad", "deflector"):
                initial = -u if name == "deflector" else 0
                np.testing.assert_allclose(
                    balance, [0, 0, m * (initial - 9.81 * a.time)], atol=1e-12
                )
            elif name == "softscale":
                if a.time < 0.075:
                    self.assertEqual(s["observed"], 0)
                    self.assertFalse(success.any())
                readings.append([s["load_N"], s["water_shift_mm"], s["pad_shift_mm"]])
        self.assertGreater(peak, 0.0)
        self.assertGreater(loss, 0.0)
        np.testing.assert_array_equal(success, [True, True])
        if name == "twistflow":
            self.assertGreater(s["root_uNms"], 800)
        elif name == "hammer":
            self.assertLess(s["water_m_s"], -0.5)
        elif name == "wetpaddle":
            self.assertAlmostEqual(s["carriage_mm"], 1000 * u * (a.time - 0.012))
            self.assertGreater(s["blade_mm"], 0)
        elif name == "splashpad":
            self.assertAlmostEqual(s["plate_mm"], 1000 * u * 0.016)
        elif name == "softscale":
            self.assertEqual(s["observed"], 1)
            result = compare(np.array(readings), b.mass.sum(), np.random.default_rng(131))
            self.assertAlmostEqual(result["motion"], s["estimated_g"])
            self.assertAlmostEqual(result["last_40_ms"], s["apparent_g"])
            self.assertLess(s["apparent_g"], 10)
            self.assertAlmostEqual(result["motion"], 1000 * m, delta=0.01)
            self.assertLess(result["motion_force_8_ms_late"], 61)
            self.assertAlmostEqual(result["motion_aligned_at_252_ms"], 1000 * m, delta=0.01)
            self.assertLess(abs(result["motion_noisy"] - 1000 * m).mean(), 0.5)
        self.assertTrue(batch.camera("front", *config.camera_size).render(lane=0).instance.any())
        np.testing.assert_array_equal(batch.reset(), before)
