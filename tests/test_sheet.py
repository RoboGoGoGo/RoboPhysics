import unittest

import numpy as np

from robophysics.sheet import Material, Sheet, _angle


def sample(yield_angle=np.inf):
    return Sheet(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0]],
        [[0, 1, 2], [1, 0, 3]],
        Material(0.1, 0.0001, 1000, 0.005, yield_angle),
    )


class SheetTests(unittest.TestCase):
    def test_hinge_gradient(self):
        s = sample()
        s.x[3] += [0.02, 0.03, -0.04]
        grad = np.empty((4, 3))
        _angle(s.x, s.hinges[0], grad)
        for i, j in np.ndindex(4, 3):
            old = s.x[i, j]
            s.x[i, j] = old + 1e-7
            plus = s.angles()[0]
            s.x[i, j] = old - 1e-7
            minus = s.angles()[0]
            s.x[i, j] = old
            self.assertAlmostEqual(grad[i, j], (plus - minus) / 2e-7, places=6)

    def test_freefall_floor_and_mass(self):
        s = sample()
        self.assertAlmostEqual(s.mass.sum(), 0.001)
        s.step(0.01)
        np.testing.assert_allclose(s.v[:, 2], -0.0981)
        s.step(0.01, floor=-0.001)
        np.testing.assert_allclose(s.x[:, 2], -0.001)

    def test_plastic_memory(self):
        for limit, residual in ((np.inf, 0.0), (0.2, 0.8)):
            s = sample(limit)
            s.pinned[:] = True
            s.targets[3] = [0, -0.1 * np.cos(1.0), -0.1 * np.sin(1.0)]
            s.step(0.001)
            self.assertAlmostEqual(s.rest_angles[0], residual)
            s.step(0.001)
            s.pinned[3] = False
            for _ in range(100):
                s.step(0.002, gravity=(0, 0, 0), iterations=3)
            self.assertLess(abs(s.angles()[0] - residual), 0.25)

    def test_invalid_mesh(self):
        with self.assertRaises(ValueError):
            Sheet(sample().x, [[0, 1, 2], [0, 1, 3]], sample().material)

    def test_force_prediction(self):
        s = sample()
        with self.assertRaises(ValueError):
            s.warm_start = 1.1
        s.warm_start = 1.0
        s.v[0] = [0.01, -0.01, 0.1]
        initial = s.mass @ s.v
        for dt in [0.001, 0.0005, 0.001] * 4:
            s.step(dt, gravity=(0, 0, 0), iterations=4)
            np.testing.assert_allclose(s.mass @ s.v, initial, atol=1e-12)
        s.clear_forces()
        np.testing.assert_array_equal(s._hinge_force, 0)
        np.testing.assert_array_equal(s._edge_force, 0)
