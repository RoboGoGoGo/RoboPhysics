"""Independent checks for the offline physical validation protocol."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.validation import hardware, run
from robophysics.calibration import HingeFit
from robophysics.elastic import Elastic


class HardwareValidationTests(unittest.TestCase):
    def test_missing_and_corrupted_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "ilqr.csv").write_bytes(b"time,position,velocity,torque")
            report = run(["hardware"], data_dir=tmp)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["counts"]["fail"], 2)
        self.assertIn("digest", report["cases"][0]["error"])

    def test_causal_controls_and_interpolated_targets(self):
        t = np.array([0.0, 0.003, 0.005, 0.008, 0.01])
        data = np.array([t, 2 * t, 3 * t, [10, 20, 30, 40, 50]])
        initial, actions, target = hardware._windows(data, 0.002, 2)
        np.testing.assert_allclose(initial, [[0, 0], [0.01, 0.015]])
        np.testing.assert_array_equal(actions, [[10, 30], [10, 30]])
        np.testing.assert_allclose(target, [[0.008, 0.012], [0.018, 0.027]])
        for dt, steps in ((0, 1), (0.01, 0), (0.01, 2)):
            with self.assertRaises(ValueError):
                hardware._windows(data, dt, steps)

    def test_impulse_balance_and_unmodeled_kick(self):
        fit = HingeFit(2.0, 0.0, 0.0, 0.0, 0.0)
        t = np.arange(21) * 0.025
        data = np.array([t, t * t, 2 * t, np.full_like(t, 4.0)])
        self.assertLess(hardware._balance(fit, data)["peak_abs_Nm_s"], 1e-12)
        data[2, 11:] += 0.25
        self.assertAlmostEqual(hardware._balance(fit, data)["peak_abs_Nm_s"], 0.5)

    def test_static_joint_with_known_torque(self):
        fit = HingeFit(0.2, 2.0, 0.0, 0.0, 0.0)
        t = np.arange(21) * 0.01
        data = np.array([t, np.full_like(t, np.pi / 2), 0 * t, 0 * t + 2])
        trial = hardware._replay(fit.model(), data, 0.002, 50)
        self.assertEqual(trial["windows"], 2)
        np.testing.assert_allclose(trial["measured_torque"]["rmse"], 0.0, atol=1e-12)
        self.assertGreater(trial["zero_torque"]["rmse"][0], 0.04)

    def test_force_recovery_on_a_stretched_cube(self):
        mat = Elastic(1000.0, 2e5, 1.0e9)
        F = hardware._plane_stress(mat, "biaxial", np.array([1.0, 1.25]))
        for gradient in F:
            stress, net = hardware._coupon(mat, gradient)
            expected = mat.stress(gradient) @ gradient.T / np.linalg.det(gradient)
            np.testing.assert_allclose(stress, np.diag(expected), atol=1e-5)
            np.testing.assert_allclose(net, 0.0, atol=1e-10)
            self.assertAlmostEqual(stress[2], 0.0, delta=1e-5)
        self.assertGreater(stress[0], 0.0)
