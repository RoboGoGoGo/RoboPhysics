import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.elastic import Elastic, Maxwell, SoftBody
from robophysics.liquid import Liquid


@unittest.skipUnless(find_spec("torch"), "requires CUDA extra")
class CudaMaterials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")

    def test_elastic_forces_floor_and_pins(self):
        from robophysics.cuda_elastic import CudaElastic

        for mat in (
            Elastic(900, 3000, 18000),
            Elastic(1000, 5000, 18000, 2),
            Elastic.blatz_ko(120, 1200),
        ):
            b = SoftBody.block([0.04, 0.02, 0.02], [2, 1, 1], mat)
            b.pinned[:] = b.x[:, 2] > 0
            b.targets[b.pinned, 0] += 0.00005
            b.v[:, 0] = 0.05
            dt = b.max_dt / 4
            group = CudaElastic(b, 3, dt, floor=0, precision="float64")
            group.capture()
            np.testing.assert_array_equal(group.x[0].cpu(), b.x)
            for _ in range(8):
                b.step(dt, floor=0)
                group.step()
            for a, c in zip((b.x, b.v, b.reaction), group._state, strict=True):
                np.testing.assert_allclose(c[0].cpu(), a, atol=1e-10)
            before = group.x[1].clone()
            group.targets[1, :, 2] = -0.01
            with self.assertRaises(FloatingPointError):
                group.step()
            self.assertEqual(group.invalid.tolist(), [False, True, False])
            np.testing.assert_array_equal(before.cpu(), group.x[1].cpu())

    def test_relaxation_history_and_heat_survive_graph_capture_and_bad_lane(self):
        from robophysics.cuda_elastic import CudaElastic

        for precision, tol in (("float64", 1e-10), ("float32", 1e-5)):
            b = SoftBody.block(
                (0.04,) * 3,
                (2,) * 3,
                Elastic(900, 6000, 16000),
                split="alternating",
                branches=(Maxwell(0.01, 5000), Maxwell(0.0001, 3000, 5000)),
            )
            bottom = b.x[:, 2] == 0
            top = b.x[:, 2] == 0.04
            b.pinned[:] = top | bottom
            b.targets[top, 2] -= 0.0002
            dt = b.max_dt / 2
            b.step(dt)
            group = CudaElastic(b, 3, dt, precision=precision)
            before = [x.clone() for x in group._state]
            group.capture()
            for actual, expected in zip(group._state, before, strict=True):
                np.testing.assert_array_equal(actual.cpu(), expected.cpu())
            for i in range(24):
                if i == 12:
                    b.targets[:] = b.rest
                    group.targets.copy_(group._repeat(b.rest))
                b.step(dt)
                group.step()
            expected = (b.x, b.v, b.reaction, b.relaxed_strain, [b.dissipated])
            fields = (group.x, group.v, group.reaction, group.relaxed_strain, group.dissipated)
            for actual, ref in zip(fields, expected, strict=True):
                np.testing.assert_allclose(actual[0].cpu(), ref, atol=tol)
            self.assertGreater(group.dissipated[0].item(), 0)
            before = [x[1].clone() for x in group._state]
            group.targets[1, :, 2] *= -1
            with self.assertRaises(FloatingPointError):
                group.step()
            self.assertEqual(group.invalid.tolist(), [False, True, False])
            for active, frozen in zip(group._state, before, strict=True):
                np.testing.assert_array_equal(active[1].cpu(), frozen.cpu())
            self.assertGreater(group.dissipated[0].item(), group.dissipated[1].item())

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_liquid_pressure_drag_wall_and_capture(self):
        from robophysics.cuda_liquid import CudaLiquid

        points = (np.indices((4, 4, 6)).reshape(3, -1).T + 0.25) * 0.005
        for precision, tol in (("float64", 1e-10), ("float32", 3e-4)):
            w = Liquid(points, 0.005**3, (8, 5, 7), 0.01, bed_drag=0.05, tensile_limit=30)
            w.v[:] = [0.1, -0.03, -0.1]
            w.ratio[:] = np.linspace(0.997, 1.003, len(w.x))
            group = CudaLiquid(w, 3, 0.0001, precision=precision)
            group.capture()
            for _ in range(8):
                group.step()
                w.step(0.0001)
            for a, c in zip(w._state(), group._state, strict=True):
                np.testing.assert_allclose(c[0].cpu(), a, atol=tol, rtol=tol)
            group.x[1, 0, 0] = 1e30
            group.v[2, 0, 0] = 50
            old = group.v.clone()
            group.step(check=False)
            self.assertEqual(group.invalid.tolist(), [False, True, True])
            np.testing.assert_array_equal(old[1:].cpu(), group.v[1:].cpu())
            survivor = group.x[0].clone()
            group.reset(group.invalid)
            self.assertFalse(group.invalid.any())
            np.testing.assert_array_equal(group.x[0].cpu(), survivor.cpu())
            np.testing.assert_allclose(group.x[1].cpu(), points, atol=tol)
            group.step()

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_liquid_affine_residual(self):
        from robophysics.cuda_liquid import CudaLiquid

        rng = np.random.default_rng(19)
        points = rng.uniform(0.005, 0.048, (70, 3))
        for precision, tol in (("float64", 1e-10), ("float32", 5e-4)):
            w = Liquid(points, 0.005**3, (7, 8, 6), 0.01, residual_time=0.002, bed_drag=0.02)
            w.v[:] = rng.normal(0, 0.05, w.v.shape)
            w.gradient[:] = rng.normal(0, 1.5, w.gradient.shape)
            w.ratio[:] = np.linspace(0.998, 1.002, len(w.x))
            group = CudaLiquid(w, 3, 0.0001, precision=precision)
            group.capture()
            for _ in range(8):
                group.step()
                w.step(0.0001)
            for host, device in zip(w._state(), group._state, strict=True):
                for lane in device:
                    np.testing.assert_allclose(lane.cpu(), host, atol=tol, rtol=tol)

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_liquid_partial_warp_and_distinct_worlds(self):
        from robophysics.cuda_liquid import CudaLiquid

        # Nine particles across three grids. Include both halo extrema.
        points = [[0.0, 0.0, 0.0], [0.07, 0.05, 0.06], [0.025, 0.02, 0.035]]
        w = Liquid(points, 0.005**3, (7, 5, 6), 0.01)
        group = CudaLiquid(w, 3, 0.0001, precision="float64")
        for i in range(3):
            group.v[i, :, 0] = 0.1 * (i - 1)
        group.step()
        for i in range(3):
            ref = Liquid(points, 0.005**3, (7, 5, 6), 0.01)
            ref.v[:, 0] = 0.1 * (i - 1)
            ref.step(0.0001)
            for a, b in zip(group._state, ref._state(), strict=True):
                np.testing.assert_allclose(a[i].cpu(), b, atol=1e-12)

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_sphere_pairs_backspin_and_stack(self):
        from robophysics.cuda_spheres import CudaSpheres
        from robophysics.rigid import Body, step_bodies

        bodies = [
            Body(m, [0, 0, 0.02 + 0.04 * i], radius=0.02) for i, m in enumerate([0.2, 0.1, 0.15])
        ]
        bodies[2].velocity[:] = [0.03, -0.01, -0.1]
        dt = 0.001
        group = CudaSpheres(bodies, 131, dt, precision="float64", floor=0, iterations=48)
        group.capture()
        for _ in range(12):
            group.step()
            step_bodies(bodies, dt, floor=0, iterations=48)
            for field in ("position", "velocity", "angular_momentum", "rotation"):
                expected = np.array([getattr(b, field) for b in bodies])
                np.testing.assert_allclose(getattr(group, field)[-1].cpu(), expected, atol=1e-10)
        group.position[0, 1] = group.position[0, 0]
        group.rotation[1, 2, 0] *= -1
        with self.assertRaises(FloatingPointError):
            group.step()
        self.assertEqual(group.invalid.sum().item(), 2)
        group.force[0] = float("nan")
        group.torque[1] = float("nan")
        survivor = group.position[-1].clone()
        group.reset(group.invalid)
        np.testing.assert_array_equal(group.position[-1].cpu(), survivor.cpu())
        np.testing.assert_array_equal(group.impulse[:2].cpu(), 0.0)
        group.step()

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_free_sphere_impact_momentum(self):
        from robophysics.cuda_spheres import CudaSpheres
        from robophysics.rigid import Body

        bodies = [Body(0.3, [0, 0, 0], radius=0.02), Body(0.1, [0.05, 0, 0], radius=0.03)]
        bodies[0].velocity[:] = [1, 0.2, 0]
        group = CudaSpheres(bodies, 3, 0.001, gravity=[0, 0, 0])
        group.step()
        vel = group.velocity[0].cpu().numpy()
        np.testing.assert_allclose(vel[:, 0], 0.75, atol=1e-6)
        np.testing.assert_allclose([0.3, 0.1] @ vel, [0.3, 0.06, 0], atol=1e-6)

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_sparse_spheres(self):
        import torch

        from robophysics.cuda_spheres import CudaSpheres
        from robophysics.rigid import Body

        bodies = [Body(0.2, [0, 0, 0.02 + 0.04 * i], radius=0.02) for i in range(5)]
        bodies[3].velocity[0] = 0.03
        for precision in ("float32", "float64"):
            config = {"floor": 0, "iterations": 16, "precision": precision}
            dense = CudaSpheres(bodies, 3, 0.001, **config)
            sparse = CudaSpheres(bodies, 3, 0.001, pair_capacity=10, **config)
            for group in (dense, sparse):
                group.position[1, 1, 0] = -0.12
                group.velocity[1, 1, 0] = 115
                group.position[2, :, 2] *= 10
                group.capture()
            for _ in range(4):
                dense.step()
                sparse.step()
                for field in ("position", "velocity", "angular_momentum", "rotation"):
                    torch.testing.assert_close(
                        getattr(sparse, field), getattr(dense, field), rtol=0, atol=0
                    )
                mapped = torch.zeros_like(dense.impulse)
                for lane, pairs in enumerate(sparse.pair_indices.tolist()):
                    for slot, (i, j) in enumerate(pairs):
                        if j:
                            mapped[lane, i * (11 - i) // 2 + j - i - 1] = sparse.impulse[lane, slot]
                torch.testing.assert_close(mapped, dense.impulse, rtol=0, atol=0)

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_sparse_capacity_and_scale(self):
        from robophysics.cuda_spheres import CudaSpheres
        from robophysics.rigid import Body

        bodies = [Body(0.1, [i * 0.25, 0, 0], radius=0.03125) for i in range(2048)]
        group = CudaSpheres(bodies, 2, 0.001, pair_capacity=1024, iterations=4, gravity=[0, 0, 0])
        group.capture()
        group.position[0, :50, 0] *= 0.001
        group.position[1, 1::2, 0] = group.position[1, ::2, 0] + 0.0625
        group.velocity[1, ::2, 0] = 1
        before = group.position[0].clone()
        with self.assertRaises(FloatingPointError):
            group.step()
        self.assertEqual(group.invalid.tolist(), [True, False])
        self.assertEqual(group.candidate_count.tolist(), [1225, 1024])
        self.assertTrue((group.position[0] == before).all())
        np.testing.assert_allclose(group.velocity[1, :, 0].cpu(), 0.5, atol=1e-6)
        self.assertEqual(group.pair_indices[1, 0].tolist(), [1, 2])
        group.reset(group.invalid)
        group.step()
        self.assertEqual(group.candidate_count[0].item(), 0)
