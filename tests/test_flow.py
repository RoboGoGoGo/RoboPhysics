import unittest

import numpy as np

from robophysics.flow import Current, Fluid
from robophysics.sheet import Material, Sheet


def membrane():
    return Sheet(
        [[0.01, 0.01, 0.01], [0.03, 0.01, 0.01], [0.01, 0.03, 0.01]],
        [[0, 1, 2]],
        Material(0.1, 0.0001, 1000, 0.005),
    )


class FlowTests(unittest.TestCase):
    def test_buoyancy_and_air_drag(self):
        s = membrane()
        s.step(0.001, fluid=Current(1000, level=0.02))
        np.testing.assert_allclose(s.v, 0.0, atol=1e-12)
        s.step(0.001, fluid=Current(1000, level=0.0))
        np.testing.assert_allclose(s.v[:, 2], -0.00981)
        s = membrane()
        s.step(0.001, fluid=Current(1.2, (0, 0, 2)), gravity=(0, 0, 0))
        self.assertTrue(np.all(s.v[:, 2] > 0.0))

    def test_mass_and_shear_wave(self):
        # A transverse Fourier mode decays as exp(-nu k^2 t).
        n, dx, dt, nu = 24, 0.01, 0.001, 0.01
        init = np.zeros((3, n, 3, 3))
        init[:, :, :, 0] = 0.05 * np.sin(np.arange(n) * 2 * np.pi / n)[:, None]
        grid = Fluid(init.shape[:3], dx, dt, 1.2, nu, init)
        for _ in range(40):
            grid.step()
        rho, velocity = grid.fields()
        self.assertAlmostEqual(rho.mean(), 1.2, places=11)
        decay = np.exp(-nu * (2 * np.pi / (n * dx)) ** 2 * 40 * dt)
        np.testing.assert_allclose(velocity, init * decay, atol=0.0004)

    def test_two_way_momentum(self):
        for density in (1.2, 1000.0):
            grid = Fluid((5, 4, 3), 0.01, 0.001, density, 0.001, (0, 0, 0.05))
            s = membrane()

            def momentum(grid=grid, s=s):
                rho, u = grid.fields()
                p = (rho[..., None] * u).sum(axis=(0, 1, 2)) * grid.dx**3
                return p + s.mass @ s.v

            before = momentum()
            for _ in range(4):
                s.step(0.001, gravity=(0, 0, 0), fluid=grid)
            self.assertGreater(s.v[0, 2], 0.0)
            np.testing.assert_allclose(momentum(), before, atol=1e-14)

    def test_bad_timestep(self):
        with self.assertRaises(ValueError):
            Fluid((4, 4, 4), 0.001, 0.1, 1, 0.001, (1, 0, 0))
