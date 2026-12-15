import unittest

import numpy as np

from robophysics.arm import Arm, dynamics, rollout


class ArmTests(unittest.TestCase):
    def setUp(self):
        # Uniform 1 m rod pivoted at its end, rotating about +y.
        self.arm = Arm(
            np.array([0, 0]),
            np.array([-1, 0]),
            np.zeros((2, 3)),
            np.array([np.eye(3)] * 2),
            np.array([[0.0, 1.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
            np.array([np.zeros((3, 3)), np.diag([0.0, 0.25, 0.25])]),
            np.array([0.0, 3.0]),
            np.array([0.1]),
            np.array([0.2]),
            np.array([0.0, 0.0, -9.81]),
            np.array([False]),
        )

    def test_invalid_tree_is_rejected_before_compiled_dynamics(self):
        for field, values in [
            ("joint", [-1, 2]),
            ("joint", [-1, -1]),
            ("parent", [1, 0]),
            ("parent", [0, 1]),
            ("axis", [[0.0, 0.0, 0.0]]),
            ("axis", [[np.nan, 1.0, 0.0]]),
            ("offset", [[0.0, 0.0, 0.0], [np.inf, 0.0, 0.0]]),
        ]:
            with self.subTest(field=field, values=values):
                m = self.arm._replace(**{field: np.array(values)})
                with self.assertRaises(ValueError):
                    dynamics(m, [0.0], [0.0])

    def test_pendulum(self):
        for angle in (0, 0.3, np.pi / 2, np.pi):
            mass, bias, _, _ = dynamics(self.arm, [angle], [2])
            np.testing.assert_allclose(mass, [[1.1]])
            np.testing.assert_allclose(bias, [0.4 - 1.5 * 9.81 * np.cos(angle)])

    def test_independent_rollouts(self):
        q = np.array([[0.0], [np.pi]])
        tau = np.zeros((2, 9, 1))
        out = rollout(self.arm, q, np.zeros_like(q), tau, 0.001, refresh=4)
        self.assertEqual(out.shape, (2, 9, 2, 1))
        np.testing.assert_allclose(out[0, :, 1], -out[1, :, 1])
        self.assertAlmostEqual(out[0, 0, 1, 0], 0.001 * 1.5 * 9.81 / 1.1)
        np.testing.assert_array_equal(q, [[0.0], [np.pi]])
        for dt, refresh in ((0, 1), (0.1, -1)):
            with self.assertRaises(ValueError):
                rollout(self.arm, q, q, tau, dt, refresh)

    def test_rotating_slider(self):
        # A point mass on a radial slider. Check centripetal and Coriolis terms.
        arm = Arm(
            np.array([0, 0, 1]),
            np.array([-1, 0, 1]),
            np.zeros((3, 3)),
            np.array([np.eye(3)] * 3),
            np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            np.zeros((3, 3)),
            np.zeros((3, 3, 3)),
            np.array([0.0, 0.0, 2.0]),
            np.zeros(2),
            np.zeros(2),
            np.zeros(3),
            np.array([False, True]),
        )
        M, bias, pos, _ = dynamics(arm, [np.pi / 2, 0.3], [4.0, 0.5])
        np.testing.assert_allclose(pos[2], [0.0, 0.3, 0.0], atol=1e-12)
        np.testing.assert_allclose(M, np.diag([0.18, 2.0]), atol=1e-12)
        np.testing.assert_allclose(bias, [2.4, -9.6])
