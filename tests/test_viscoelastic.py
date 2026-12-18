"""Independent checks of material memory, loss and work-conjugate stress."""

import unittest

import numpy as np

from robophysics.elastic import Elastic, Maxwell, SoftBody

ZERO = (0.0, 0.0, 0.0)
BASE = Elastic(900, 6000, 16000)
MODES = (Maxwell(0.0015, 4000), Maxwell(0.012, 3000, 8000))


def block(branches=MODES):
    return SoftBody.block((0.04,) * 3, (2,) * 3, BASE, split="alternating", branches=branches)


class MaxwellTests(unittest.TestCase):
    def test_long_hold_integrates_supports_and_matches_short_steps(self):
        a, b = block(), block()
        for sample in (a, b):
            sample.pinned[:] = True
            sample.x[:, 2] *= 0.9
            sample.targets[:] = sample.x
        impulse = a.hold(0.02, gravity=ZERO)
        for _ in range(100):
            b.step(0.0002, gravity=ZERO)
        np.testing.assert_allclose(a.relaxed_strain, b.relaxed_strain, atol=1e-14)
        self.assertAlmostEqual(a.dissipated, b.dissipated, places=14)
        integral = BASE.stress(np.diag([1, 1, 0.9]))[2, 2] * 0.02
        for mode in MODES:
            peak = 0.9 * (0.9**2 - 1) / 2 * (mode.bulk + 4 * mode.shear / 3)
            integral += peak * mode.tau * (1 - np.exp(-0.02 / mode.tau))
        self.assertAlmostEqual(impulse[a.rest[:, 2] == 0.04, 2].sum(), integral * 0.04**2)
        initial = a.energy() + a.dissipated
        forces = np.ones_like(a.x) * 0.1
        impulse = a.hold(10800, forces=forces)
        np.testing.assert_allclose(
            impulse.sum(0) / 10800, [0, 0, 9.81 * a.mass.sum()] - forces.sum(0)
        )
        self.assertAlmostEqual(a.energy() + a.dissipated, initial)
        b.equilibrate()
        np.testing.assert_allclose(a.fields().cauchy, b.fields().cauchy, atol=1e-10)

    def test_hold_never_skips_free_motion(self):
        a = block()
        with self.assertRaises(ValueError):
            a.hold(1)
        a.pinned[:] = True
        for duration in [0, -1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                a.hold(duration)
        a.targets[0, 0] += 0.001
        with self.assertRaises(ValueError):
            a.hold(1)
        a.targets[:] = a.x
        a.v[0, 0] = 0.1
        with self.assertRaises(ValueError):
            a.hold(1)
        self.assertEqual(a.dissipated, 0)

    def test_held_compression_two_rates_and_exact_heat(self):
        b = block()
        stretch = 0.87
        b.pinned[:] = True
        b.x[:, 2] *= stretch
        b.targets[:] = b.x
        equilibrium = BASE.stress(np.diag([1, 1, stretch]))[2, 2]
        strain = (stretch**2 - 1) / 2
        initial = b.energy()
        dt = 0.0002
        for i in range(151):
            stress = equilibrium
            loss = 0
            for mode in MODES:
                modulus = mode.bulk + 4 * mode.shear / 3
                decay = np.exp(-i * dt / mode.tau)
                stress += stretch * strain * modulus * decay
                loss += 0.5 * modulus * strain**2 * (1 - decay**2)
            np.testing.assert_allclose(b.fields().cauchy[:, 2, 2], stress, atol=1e-10)
            self.assertAlmostEqual(b.dissipated, loss * 0.04**3, places=14)
            self.assertAlmostEqual(initial, b.energy() + b.dissipated, places=14)
            reaction = b.step(dt, gravity=ZERO)
            force = reaction[b.rest[:, 2] == 0.04, 2].sum() / dt
            self.assertAlmostEqual(force, stress * 0.04**2, places=11)
        b.equilibrate()
        self.assertEqual(b.dissipated, 0)
        np.testing.assert_allclose(b.fields().cauchy[:, 2, 2], equilibrium)

    def test_linear_strain_ramp_is_independent_of_subdivision(self):
        # Compress in increments of Green strain, not displacement. The
        # exact branch state for the ramp is E_final * (1 - (1-exp(-h))/h).
        duration = 0.0002
        for h in [1e-7, 0.003, 1.0, 30.0, 1e5]:
            history = []
            for count in [1, 7, 25]:
                b = block([Maxwell(duration / h, 0, 9000)])
                b.pinned[:] = True
                for i in range(1, count + 1):
                    b.targets[:, 2] = b.rest[:, 2] * np.sqrt(1 - 0.2 * i / count)
                    b.step(duration / count, gravity=ZERO)
                q = b.relaxed_strain[0, 0, 2, 2]
                self.assertAlmostEqual(q, -0.1 * (1 + np.expm1(-h) / h), places=13)
                self.assertGreater(b.dissipated, 0)
                history.append(b.dissipated)
            np.testing.assert_allclose(history, history[0], rtol=1e-9, atol=1e-16)

    def test_energy_gradient_and_frame_indifference_after_loading(self):
        b = block()
        b.pinned[:] = True
        b.targets[:, 0] += 0.13 * b.rest[:, 2]
        for _ in range(10):
            b.step(0.0002, gravity=ZERO)
        b.x[:, 1] *= 0.93
        force = b.internal_forces()
        energy = b.energy()
        direction = np.random.default_rng(7).standard_normal(b.x.shape)
        original = b.x.copy()
        eps = 1e-8
        b.x[:] = original + eps * direction
        positive = b.energy()
        b.x[:] = original - eps * direction
        self.assertAlmostEqual(
            (b.energy() - positive) / (2 * eps), (direction * force).sum(), places=8
        )
        b.x[:] = original
        sigma = b.fields().cauchy
        rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
        b.x[:] = original @ rotation.T + [0.3, -0.1, 0.2]
        self.assertAlmostEqual(energy, b.energy(), places=14)
        np.testing.assert_allclose(b.internal_forces(), force @ rotation.T, atol=1e-12)
        np.testing.assert_allclose(b.fields().cauchy, rotation @ sigma @ rotation.T, atol=1e-9)
        np.testing.assert_allclose(force.sum(0), 0, atol=1e-13)
        np.testing.assert_allclose(np.cross(original, force).sum(0), 0, atol=1e-13)

    def test_unloaded_motion_converges_in_energy_and_momentum(self):
        errors = []
        for count in [60, 120, 240]:
            b = block()
            b.x[:, 2] *= 0.94
            initial = b.energy()
            for _ in range(count):
                b.step(0.012 / count, gravity=ZERO)
            np.testing.assert_allclose(b.mass @ b.v, 0, atol=1e-14)
            self.assertGreater(b.dissipated, 0.3 * initial)
            errors.append(abs((b.energy() + b.dissipated) / initial - 1))
        self.assertLess(errors[2], 0.35 * errors[0])
        self.assertLess(errors[2], 0.005)

    def test_invalid_update_preserves_state(self):
        b = block()
        b.pinned[:] = True
        b.targets[:, 2] *= 0.97
        b.step(b.max_dt)
        past = b.dissipated
        state = (b.x, b.v, b.reaction, b.relaxed_strain)
        before = [a.copy() for a in state]
        b.targets[:, 2] *= -1
        with self.assertRaises(FloatingPointError):
            b.step(b.max_dt)
        self.assertGreater(past, 0)
        self.assertEqual(b.dissipated, past)
        for x, y in zip(state, before, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_invalid_parameters_and_fast_wave_speed(self):
        for args in [(0, 1), (np.inf, 1), (1, 0), (1, -1), (1, 1, np.nan), (1, 1, -1)]:
            with self.assertRaises(ValueError):
                Maxwell(*args)
        with self.assertRaises(ValueError):
            block([BASE])
        b = block()
        instant = BASE.bulk + 4 * BASE.shear / 3
        total = instant + sum(m.bulk + 4 * m.shear / 3 for m in MODES)
        self.assertAlmostEqual(b.max_dt / block([]).max_dt, np.sqrt(instant / total))
