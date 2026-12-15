import unittest
from importlib.util import find_spec

import numpy as np
from test_flow import membrane

from robophysics.flow import Fluid


@unittest.skipUnless(find_spec("torch") and find_spec("triton"), "requires CUDA extra")
class CudaFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")
        from robophysics.cuda_flow import CudaFluid

        cls.grid = CudaFluid

    def test_rectangular_periodic_streaming(self):
        shape = (7, 6, 5)
        init = np.random.default_rng(107).uniform(-0.1, 0.1, (*shape, 3))
        args = (shape, 0.01, 0.001, 1.2, 0.003, init)
        cpu = Fluid(*args)
        for _ in range(12):
            cpu.step()
        for precision, tol in (("float64", 2e-12), ("float32", 1e-5)):
            gpu = self.grid(*args, precision=precision)
            for _ in range(12):
                gpu.step()
            for expected, actual in zip(cpu.fields(), gpu.fields(), strict=True):
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tol)

    def test_periodic_drag_reaction(self):
        args = ((5, 4, 3), 0.01, 0.001, 1000.0, 0.001, (0.0, 0.0, 0.05))
        # The triangle straddles both periodic seams.
        cpu, gpu = Fluid(*args), self.grid(*args)
        a, b = membrane(), membrane()
        for s in (a, b):
            s.x[:, :2] -= 0.017

        def momentum():
            rho, u = gpu.fields()
            return gpu.dx**3 * (rho[..., None] * u).sum(axis=(0, 1, 2)) + b.mass @ b.v

        initial = momentum()
        for _ in range(8):
            a.step(0.001, gravity=(0, 0, 0), fluid=cpu)
            b.step(0.001, gravity=(0, 0, 0), fluid=gpu)
        self.assertGreater(b.v[0, 2], 0.0)
        np.testing.assert_allclose(a.v, b.v, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(momentum(), initial, atol=1e-14, rtol=0.0)
        for ref, actual in zip(cpu.fields(), gpu.fields(), strict=True):
            np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)

    def test_shear_decay_and_mass(self):
        n = 24
        init = np.zeros((3, n, 3, 3))
        init[:, :, :, 0] = 0.05 * np.sin(np.arange(n) * 2 * np.pi / n)[:, None]
        gpu = self.grid(init.shape[:3], 0.01, 0.001, 1.2, 0.01, init)
        for _ in range(40):
            gpu.step()
        rho, u = gpu.fields()
        self.assertAlmostEqual(rho.mean(), 1.2, places=11)
        np.testing.assert_allclose(
            u, init * np.exp(-0.01 * (2 * np.pi / 0.24) ** 2 * 0.04), atol=0.0004
        )

    def test_invalid_update_preserves_last_valid_field(self):
        gpu = self.grid((5, 4, 3), 0.01, 0.001, 1.2, 0.003)
        start = gpu.fields()
        gpu._kick[:, 2] = 10.0
        with self.assertRaises(FloatingPointError):
            gpu._step(True)
        for old, new in zip(start, gpu.fields(), strict=True):
            np.testing.assert_array_equal(old, new)
