import unittest

import numpy as np

from robophysics.elastic import Elastic, SoftBody


def sample(material):
    return SoftBody.block([0.04, 0.02, 0.02], [2, 1, 1], material)


class ElasticTests(unittest.TestCase):
    def test_energy_derivative_and_internal_balance(self):
        for m in (
            Elastic(1000, 4000, 20000),
            Elastic(1000, 4000, 20000, 4),
            Elastic.blatz_ko(90, 3000),
        ):
            b = sample(m)
            self.assertAlmostEqual(b.mass.sum(), 0.04 * 0.02**2 * m.density)
            b.x[:] = b.x @ np.array([[1.2, 0.2, -0.01], [0, 0.84, 0.15], [0.03, 0, 1.12]])
            f = b.internal_forces()
            np.testing.assert_allclose(f.sum(0), 0, atol=1e-12)
            np.testing.assert_allclose(np.cross(b.x, f).sum(0), 0, atol=1e-12)
            for node in (0, 5, 10):
                for j in range(3):
                    h = 1e-7
                    old = b.x[node, j]
                    b.x[node, j] = old + h
                    hi = b.energy()
                    b.x[node, j] = old - h
                    lo = b.energy()
                    b.x[node, j] = old
                    self.assertAlmostEqual(f[node, j], (lo - hi) / (2 * h), places=7)

    def test_rotation_and_dynamic_momentum(self):
        b = sample(Elastic(900, 3000, 12000))
        b.x[:] = b.x[:, [1, 2, 0]] + [0.4, -0.3, 0.5]
        np.testing.assert_allclose(b.internal_forces(), 0, atol=1e-11)
        b.v[0] = [0.02, 0.03, 0.01]
        p = b.mass @ b.v
        L = b.mass @ np.cross(b.x, b.v)
        E = b.energy()
        for _ in range(100):
            b.step(b.max_dt / 5, gravity=[0] * 3)
        np.testing.assert_allclose(b.mass @ b.v, p, atol=1e-13)
        np.testing.assert_allclose(b.mass @ np.cross(b.x, b.v), L, atol=1e-13)
        self.assertLess(abs(b.energy() / E - 1), 0.05)

    def test_loading_constraints_and_rollback(self):
        b = sample(Elastic.blatz_ko(120, 1200))
        b.pinned[:] = b.x[:, 2] > 0
        b.targets[b.pinned, 2] -= 0.0001
        load = np.zeros_like(b.x)
        load[:, 0] = 0.01
        dt = b.max_dt / 2
        impulse = b.step(dt, forces=load, floor=0)
        np.testing.assert_allclose(
            b.mass @ b.v,
            impulse.sum(0) + dt * (load.sum(0) + [0, 0, -9.81 * b.mass.sum()]),
            atol=1e-12,
        )
        np.testing.assert_array_equal(b.x[b.pinned], b.targets[b.pinned])
        self.assertGreaterEqual(b.x[:, 2].min(), 0)
        before = [a.copy() for a in (b.x, b.v, b.reaction)]
        b.targets[b.pinned, 2] = -0.02
        with self.assertRaises(FloatingPointError):
            b.step(dt)
        for a, old in zip((b.x, b.v, b.reaction), before, strict=True):
            np.testing.assert_array_equal(a, old)
        with self.assertRaises(ValueError):
            b.step(2 * b.max_dt)

    def test_input_and_chain_limits(self):
        m = Elastic(1000, 2000, 10000, 1)
        with self.assertRaises(FloatingPointError):
            m.stress(np.diag([2, 1, 0.5]))
        with self.assertRaises(ValueError):
            SoftBody(np.zeros((4, 3)), [[0, 1, 2, 3]], m)
        with self.assertRaises(ValueError):
            Elastic.blatz_ko(0, 10)
