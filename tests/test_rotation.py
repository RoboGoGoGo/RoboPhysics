import unittest

import numpy as np

from robophysics.rigid import Body, step_bodies


def axis_angle(v):
    angle = np.linalg.norm(v)
    x, y, z = v / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


class RotationTests(unittest.TestCase):
    def test_symmetric_top_matches_analytical_precession(self):
        errors = []
        for dt in (0.004, 0.002, 0.001):
            b = Body(0.25, [0, 0, 0], half_extents=[0.01, 0.01, 0.04])
            initial = axis_angle(np.array([0.2, 0.3, -0.8]))
            b.rotation[:] = initial
            a, _, c = b.inertia
            angular = b.inertia * [2, 3, -6]
            momentum = initial @ angular
            b.angular_momentum[:] = momentum
            t = 0.4
            # World precession about L and a second rotation about the body symmetry axis.
            spin = np.array([0, 0, angular[2] * (1 / c - 1 / a)])
            exact = axis_angle(t * momentum / a) @ initial @ axis_angle(t * spin)
            for _ in range(round(t / dt)):
                step_bodies([b], dt)
            errors.append(np.linalg.norm(b.rotation - exact))
        self.assertLess(errors[-1], 1e-4)
        for coarse, fine in zip(errors[:-1], errors[1:], strict=True):
            self.assertAlmostEqual(coarse / fine, 4.0, delta=0.03)

    def test_asymmetric_tumbling_keeps_energy_and_reverses(self):
        b = Body(0.25, [0, 0, 0], half_extents=[0.01, 0.03, 0.04])
        l0 = b.inertia * [6, 13, -10]
        b.angular_momentum[:] = l0
        e0 = l0 @ b._inverse_inertia() @ l0
        for _ in range(2):
            for _ in range(400):
                step_bodies([b], 0.002)
            np.testing.assert_array_equal(abs(b.angular_momentum), abs(l0))
            self.assertAlmostEqual(l0 @ b._inverse_inertia() @ l0 / e0, 1.0, places=12)
            b.angular_momentum *= -1
        np.testing.assert_allclose(b.rotation, np.eye(3), atol=1e-10)

    def test_large_torque_rolls_back_all_bodies(self):
        with self.assertRaises(ValueError):
            Body(1, [0, 0, 0], radius=0.02, rotation_method="unknown")
        first = Body(1, [0, 0, 0], radius=0.02)
        second = Body(1, [0, 0, 1], half_extents=[0.01, 0.02, 0.04])
        with self.assertRaisesRegex(ValueError, "angular displacement"):
            step_bodies([first, second], 0.002, torques=[[0, 0, 0], [1e6, 0, 0]])
        np.testing.assert_array_equal(first.position, [0, 0, 0])
        np.testing.assert_array_equal(second.angular_momentum, np.zeros(3))
        torque = np.array([0.5, -0.2, 0.1])
        step_bodies([second], 0.002, torques=[torque])
        np.testing.assert_array_equal(second.angular_momentum, 0.002 * torque)
