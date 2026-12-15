import unittest

import numpy as np

from robophysics.sheet import Material, Sheet, _angle


def sample(yield_angle=np.inf):
    return Sheet([[0, 0, 0], [.1, 0, 0], [0, .1, 0], [0, -.1, 0]],
                 [[0, 1, 2], [1, 0, 3]], Material(.1, .0001, 1000, .005, yield_angle))


class SheetTests(unittest.TestCase):
    def test_hinge_gradient(self):
        s = sample()
        s.x[3] += [.02, .03, -.04]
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
        self.assertAlmostEqual(s.mass.sum(), .001)
        s.step(.01)
        np.testing.assert_allclose(s.v[:, 2], -.0981)
        s.step(.01, floor=-.001)
        np.testing.assert_allclose(s.x[:, 2], -.001)

    def test_plastic_memory(self):
        for limit, residual in ((np.inf, 0.), (.2, .8)):
            s = sample(limit)
            s.pinned[:] = True
            s.targets[3] = [0, -.1 * np.cos(1.), -.1 * np.sin(1.)]
            s.step(.001)
            self.assertAlmostEqual(s.rest_angles[0], residual)
            s.step(.001)
            s.pinned[3] = False
            for _ in range(100):
                s.step(.002, gravity=(0, 0, 0), iterations=3)
            self.assertLess(abs(s.angles()[0] - residual), .25)

    def test_invalid_mesh(self):
        with self.assertRaises(ValueError):
            Sheet(sample().x, [[0, 1, 2], [0, 1, 3]], sample().material)

    def test_force_prediction(self):
        s = sample()
        with self.assertRaises(ValueError):
            s.warm_start = 1.1
        s.warm_start = 1.
        s.v[0] = [.01, -.01, .1]
        initial = s.mass @ s.v
        for dt in [.001, .0005, .001] * 4:
            s.step(dt, gravity=(0, 0, 0), iterations=4)
            np.testing.assert_allclose(s.mass @ s.v, initial, atol=1e-12)
        s.clear_forces()
        np.testing.assert_array_equal(s._hinge_force, 0)
        np.testing.assert_array_equal(s._edge_force, 0)
