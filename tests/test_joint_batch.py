import unittest

import numpy as np
from test_urdf import MODEL, read

from robophysics._bounds import _resolve
from robophysics.arm import rollout
from robophysics.joint_batch import joint_rollout
from robophysics.panda import Panda


class ConstrainedBatch(unittest.TestCase):
    def test_simultaneous_stops_satisfy_optimality_conditions(self):
        rng = np.random.default_rng(194)
        for n in (2, 6, 31):
            for _ in range(20):
                a = rng.standard_normal((n, n))
                inverse = a @ a.T + 0.05 * np.eye(n)
                lower = -rng.uniform(0.1, 1.0, n)
                upper = rng.uniform(0.1, 1.0, n)
                free = rng.standard_normal(n) * 3
                provisional = rng.normal(0, 0.1, n)
                v = free + inverse @ provisional
                _resolve(v, lower, upper, inverse, provisional)
                self.assertTrue(np.all((v >= lower - 1e-10) & (v <= upper + 1e-10)))
                impulse = np.linalg.solve(inverse, v - free)
                self.assertTrue(np.all(impulse[v > lower + 1e-9] <= 1e-8))
                self.assertTrue(np.all(impulse[v < upper - 1e-9] >= -1e-8))

    def test_limits_friction_and_independent_trajectories(self):
        model = read(MODEL.replace('damping=".25"', 'damping=".25" friction=".8"'), geometry="none")
        q = np.array([[0.99], [-0.99], [0.1]])
        v = np.array([[0.99], [-0.99], [0.0]])
        tau = np.zeros((3, 45, 1))
        tau[0, :, 0] = 12.0
        tau[1, :, 0] = -12.0
        tau[2, :, 0] = -9.5
        result = joint_rollout(model, q, v, tau, 0.002)
        for b in range(len(q)):
            x, u = q[b], v[b]
            for t, cmd in enumerate(tau[b]):
                x, u, _ = model.step(x, u, cmd, 0.002)
                np.testing.assert_allclose(result[b, t], [x, u], rtol=1e-11, atol=1e-11)
        self.assertEqual(result[0, -1, 0, 0], 1.0)
        self.assertEqual(result[1, -1, 0, 0], -1.0)
        self.assertAlmostEqual(result[2, -1, 0, 0], 0.1)
        np.testing.assert_array_equal(q[:, 0], [0.99, -0.99, 0.1])
        tau[1, -1, 0] = -13.0
        with self.assertRaises(ValueError):
            joint_rollout(model, q, v, tau, 0.002)

    def test_free_dynamics_and_refresh_match(self):
        model = read(geometry="none")
        q = np.array([[0.2], [-0.3]])
        v = np.zeros_like(q)
        tau = np.zeros((2, 10, 1))
        for refresh in (1, 4, 10):
            result = joint_rollout(model, q, v, tau, 0.001, refresh=refresh)
            reference = rollout(model.arm, q, v, tau, 0.001, refresh)
            np.testing.assert_allclose(result, reference, atol=1e-14)

    def test_coupled_panda_stops_and_dry_friction(self):
        env = Panda(substeps=1)
        env.reset()
        env.q[-2:] = [0.03999, -0.03999]
        tau = np.random.default_rng(10).uniform(-1, 1, (1, 32, 9))
        tau[:, :10, 7:] = [8.0, -8.0]
        states = joint_rollout(
            env.articulation, env.q[None], env.v[None], tau, env.dt, iterations=env.iterations
        )
        for t, cmd in enumerate(tau[0]):
            obs, _ = env.advance(cmd, mode="effort")
            np.testing.assert_allclose(states[0, t], [obs["q"], obs["v"]], atol=1e-10)
