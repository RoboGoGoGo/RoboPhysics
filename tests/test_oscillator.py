"""Energy, reciprocity, frequency and time-domain checks."""

import unittest

import numpy as np

from robophysics.oscillator import Oscillator, connections


class OscillatorTests(unittest.TestCase):
    def test_undamped_phase_and_second_order(self):
        errors = []
        for dt in (0.01, 0.005, 0.0025):
            s = Oscillator([0.5], [50])
            s.q[0] = 0.2
            for _ in range(round(0.4 / dt)):
                s.step(dt)
            self.assertAlmostEqual(s.energy(), 1.0, places=12)
            errors.append(abs(s.q[0] - 0.2 * np.cos(4)))
        np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.01)

    def test_connections_and_momentum(self):
        K = connections(3, [(0, 1, 10.0), (0, 1, 20.0), (1, 2, 15.0)])
        np.testing.assert_allclose(K, [[30, -30, 0], [-30, 45, -15], [0, -15, 15]])
        s = Oscillator([1, 2, 3], K, connections(3, [(0, 1, 1)]))
        s.v[0] = 1.0
        for _ in range(120):
            s.step(0.01)
        self.assertAlmostEqual(sum(s.mass @ s.v), 1.0, places=12)
        self.assertAlmostEqual(s.energy() + s.dissipated, 0.5, places=12)
        self.assertEqual(s.modes()[0][0], 0.0)

    def test_motor_power_balance_and_generator(self):
        motor = Oscillator([0.002, 0.015], damping=[0.001, 2.0], coupling=[[0, -0.1], [0.1, 0]])
        shaft_work = 0.0
        friction = 0.0
        for i in range(600):
            dt = 0.001 if i < 400 else 0.0005
            speed, current = motor.step(dt, [-0.04, 5])
            shaft_work += dt * speed * (0.1 * current - 0.04)
            friction += dt * 0.001 * speed**2
        self.assertAlmostEqual(motor.energy() + motor.dissipated, motor.work, places=11)
        self.assertAlmostEqual(0.001 * motor.v[0] ** 2 + friction, shaft_work, places=11)
        self.assertGreater(motor.v[0], 0)
        before = motor.energy()
        for _ in range(100):
            motor.step(0.001)
        self.assertLess(motor.v[1], 0)
        self.assertLess(motor.energy(), before)
        self.assertAlmostEqual(motor.energy() + motor.dissipated, motor.work, places=11)

    def test_modes_nondiagonal_inertia(self):
        s = Oscillator([[2, 0.2], [0.2, 1]], [[20, -4], [-4, 15]])
        freq, modes = s.modes()
        self.assertTrue((freq > 0).all())
        np.testing.assert_allclose(modes.T @ s.mass @ modes, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(s.stiffness @ modes, (s.mass @ modes) * (2 * np.pi * freq) ** 2)

    def test_tuned_absorber_and_complex_response(self):
        s = Oscillator([2, 0.5], connections(2, [(0, None, 200), (0, 1, 50)]), [1, 0])
        amplitudes = s.response(10 / (2 * np.pi), [2j, 0])
        np.testing.assert_allclose(amplitudes, [0, -0.04j], atol=1e-15)
        self.assertGreater(abs(s.response(1.0, [2, 0])[0]), 0.01)

    def test_resonant_exchange_in_a_series_circuit(self):
        # Start with a charged 1 mF capacitor. Current peaks 1/4 cycle later.
        s = Oscillator([0.1], [1000])
        s.q[0] = 0.005
        dt = np.pi / 2 / 100 / 150
        for _ in range(150):
            s.step(dt)
        self.assertAlmostEqual(s.energy(), 0.0125, places=12)
        self.assertAlmostEqual(s.v[0], -0.5, places=8)
        self.assertLess(abs(s.q[0]), 1.0e-7)

    def test_rejections_before_mutation(self):
        for params in (
            {"mass": []},
            {"mass": [-1]},
            {"mass": [[1, 2], [2, 1]]},
            {"mass": [1, 2], "stiffness": [[1, 2], [0, 1]]},
            {"mass": [1], "damping": [-1]},
            {"mass": [1, 1], "coupling": [[0, 0.1], [0.1, 0]]},
        ):
            with self.assertRaises(ValueError):
                Oscillator(**params)
        for link in ((0, 0, 1), (1, 2, 1), (0, None, -1), (0, None, np.nan)):
            with self.assertRaises(ValueError):
                connections(2, [link])
        s = Oscillator([1])
        for dt, f in ((0, [0]), (0.01, [np.nan]), (0.02, [0, 1])):
            with self.assertRaises(ValueError):
                s.step(dt, f)
        self.assertEqual(s.energy(), 0)
        with self.assertRaisesRegex(ValueError, "Singular"):
            s.response(0, [1])
