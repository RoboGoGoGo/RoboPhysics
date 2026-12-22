import unittest
from importlib.util import find_spec

import numpy as np
from test_fracture import DT, ZERO, specimen

from robophysics.elastic import Elastic, SoftBody


@unittest.skipUnless(find_spec("torch"), "requires CUDA extra")
class CudaFracture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")

    def test_release_and_compression_share_graph(self):
        from robophysics.cuda_elastic import CudaElastic

        body = specimen().with_fracture(5)
        body.v[:, 2] = np.sign(body.x[:, 2]) * 0.1
        batch = CudaElastic(body, 35, DT, gravity=ZERO, precision="float64")
        batch.capture()
        batch.v[1] *= -1
        batch.v[2] = 0
        for _ in range(6):
            body.step(DT, gravity=ZERO)
            batch.step()
            for expected, tensor in [
                (body.x, batch.x),
                (body.v, batch.v),
                (body.fracture.traction, batch.fracture.traction),
                (body.fracture.intact, batch.fracture.intact),
            ]:
                np.testing.assert_allclose(tensor[-1].cpu(), expected, atol=1e-9)
        self.assertEqual(batch.fracture.intact[:3, 0].tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(batch.fracture.exposed().sum(1)[:3].tolist(), [8, 6, 6])

    def test_recontact(self):
        from robophysics.cuda_elastic import CudaElastic

        body = specimen().with_fracture(5)
        body.fracture.intact[:] = 0
        sign = np.repeat([1.0, -1.0], 4)
        body.x[:, 2] += 1e-5 * sign
        body.v[:, 2] = -0.2 * sign
        for precision in ("float64", "float32"):
            batch = CudaElastic(body, 3, DT, gravity=ZERO, precision=precision)
            batch.step()
            x, v = batch.x[0].cpu().numpy(), batch.v[0].cpu().numpy()
            self.assertGreaterEqual(x[:4, 2].min() - x[4:, 2].max(), -1e-9)
            np.testing.assert_allclose(body.mass @ v, 0.0, atol=1e-8)
            self.assertEqual(batch.fracture.intact[0, 0].item(), 0.0)

    def test_multicell_pins_and_floor(self):
        from robophysics.cuda_elastic import CudaElastic

        body = SoftBody.block((0.02,) * 3, (2, 1, 1), Elastic(700, 16000, 45000)).with_fracture(1e7)
        body.pinned[:] = body.x[:, 2] == 0.02
        body.targets[body.pinned, 2] -= 0.00001
        batch = CudaElastic(body, 2, DT, floor=0, precision="float64")
        for _ in range(4):
            body.step(DT, floor=0)
            batch.step()
            np.testing.assert_allclose(batch.v[0].cpu(), body.v, atol=1e-8)

    def test_viscoelastic_damage_and_conflicting_pins_are_lane_local(self):
        from robophysics.cuda_elastic import CudaElastic
        from robophysics.elastic import Maxwell

        ref = specimen()
        b = SoftBody(
            ref.rest, ref.cells, ref.material, branches=[Maxwell(0.01, 5000)]
        ).with_fracture(5.0)
        b.pinned[:] = True
        b.targets[:, 2] *= 1.001
        batch = CudaElastic(b, 3, DT, gravity=ZERO, precision="float64")
        batch.capture()
        batch.targets[1, 0, 2] = 0.0001
        batch.targets[2] = batch.x[2]
        b.step(DT, gravity=ZERO)
        with self.assertRaises(FloatingPointError):
            batch.step()
        self.assertEqual(batch.invalid.tolist(), [False, True, False])
        self.assertEqual(batch.fracture.intact[:, 0].tolist(), [0.0, 1.0, 1.0])
        np.testing.assert_allclose(batch.fracture.traction[0].cpu(), b.fracture.traction, atol=1e-9)
        np.testing.assert_allclose(batch.relaxed_strain[0].cpu(), b.relaxed_strain, atol=1e-12)
        np.testing.assert_array_equal(batch.x[1].cpu(), b.rest)
        np.testing.assert_array_equal(batch.relaxed_strain[1].cpu(), 0.0)

    def test_tool_load_and_exposed_face(self):
        from robophysics.contact import Sphere
        from robophysics.cuda_mixed import CudaMixed
        from robophysics.experiments import sliders
        from robophysics.world import World

        b = specimen().with_fracture(5.0)
        b.v[:, 2] = np.sign(b.x[:, 2]) * 0.1
        b.v[b.x[:, 2] < 0, 2] = -0.3
        w = World(
            arm=sliders([0], [[0, 0, 1]], [0.1], 0),
            q=[0.025],
            v=[-0.1],
            spheres=[Sphere(1, (0.0, 0.0, 0.0), 0.005)],
            materials={"pad": b},
            dt=DT,
            iterations=32,
        )
        batch = CudaMixed(w, 2)
        batch.capture()
        for _ in range(4):
            state = w.step()
            batch.step()
            for key, tensor in [
                ("arm.v", batch.v_joint),
                ("material.pad.velocity", batch.v),
                ("material.pad.probe_impulses", batch.probe_impulses),
                ("material.pad.intact", batch.fracture.intact),
                ("material.pad.traction", batch.fracture.traction),
            ]:
                np.testing.assert_allclose(tensor[0].cpu(), state[key], atol=1e-8, err_msg=key)
        self.assertEqual(batch.fracture.intact[0, 0].item(), 0.0)
        self.assertGreater(float(batch.probe_impulses[0, 0, 2]), 0.0)

    def test_probe_inside_open_crack_hits_new_face(self):
        from robophysics.contact import Sphere
        from robophysics.cuda_mixed import CudaMixed
        from robophysics.experiments import sliders
        from robophysics.world import World

        b = specimen().with_fracture(5)
        b.fracture.intact[:] = 0
        b.x[:4, 2] += 0.02
        w = World(
            arm=sliders([0], [[0, 0, 1]], [0.1], 0),
            q=[0.005],
            v=[-0.1],
            spheres=[Sphere(1, (0.0, 0.0, 0.0), 0.005)],
            materials={"pad": b},
            dt=DT,
            iterations=32,
        )
        batch = CudaMixed(w, 3)
        batch.step()
        state = w.step()
        self.assertGreater(float(batch.probe_impulses[0, 0, 2]), 0.0)
        np.testing.assert_allclose(batch.v[0].cpu(), state["material.pad.velocity"], atol=1e-9)
        np.testing.assert_allclose(batch.v[0, :4].cpu(), 0.0, atol=1e-10)

    def test_sweep_matches_exhaustive_overlapping_bounds(self):
        import torch

        from robophysics._cuda_sweep import sweep

        rng = np.random.default_rng(534)
        n = 293
        # Include equal endpoints, masked features, an unsplit lane and
        # intervals spanning more than two scan tiles.
        kind = rng.integers(1, 4, size=n)
        parts = rng.integers(0, 4, size=(4, n))
        low = rng.integers(0, 12, size=(4, n, 3)).astype(float)
        high = low + rng.integers(0, 4, size=low.shape)
        high[:, 0, :] = 16
        low[:, 0, :] = 0
        low[1, ::5, :] = np.inf
        low[2, :, 0] = 0
        active = np.array([True, True, True, False])
        args = [torch.tensor(v, device="cuda") for v in (low, high, kind, parts, active)]
        bounds = []
        for lane in range(4):
            ok = (kind[:, None] + kind == 4) & (parts[lane, :, None] != parts[lane]) & active[lane]
            ok &= (low[lane, :, None] <= high[lane]).all(2)
            ok &= (low[lane] <= high[lane, :, None]).all(2)
            bounds.append(set(zip(*np.nonzero(np.triu(ok, 1)), strict=True)))
        pairs, count = sweep(*args, max(map(len, bounds)))
        self.assertEqual(count.tolist(), list(map(len, bounds)))
        for i, expected in enumerate(bounds):
            indices = pairs[i, : len(expected)].cpu().numpy()
            self.assertTrue((kind[indices[:, 0]] <= kind[indices[:, 1]]).all())
            self.assertEqual({tuple(sorted(pair)) for pair in indices}, expected)
        small, counts = sweep(*args, 3)
        self.assertTrue(torch.equal(counts, count))
        self.assertTrue(torch.equal(small, pairs[:, :3]))

    def test_capacity_overflow_rolls_back_only_affected_lane(self):
        import torch

        from robophysics.cuda_elastic import CudaElastic

        body = specimen().with_fracture(5)
        batch = CudaElastic(body, 3, DT, precision="float64", fragment_capacity=1)
        batch.fracture.intact[1] = 0
        batch.capture()
        self.assertEqual(batch.fracture.candidate_count.tolist(), [0, 0, 0])
        self.assertFalse(batch.invalid.any())
        before = [x[1].clone() for x in batch._state]
        with self.assertRaises(FloatingPointError):
            batch.step()
        self.assertEqual(batch.invalid.tolist(), [False, True, False])
        self.assertGreater(batch.fracture.candidate_count[1].item(), 1)
        for old, actual in zip(before, batch._state, strict=True):
            self.assertTrue(torch.equal(old, actual[1]))
        self.assertLess(float(batch.v[0, 0, 2]), 0.0)
        self.assertTrue(torch.equal(batch.x[0], batch.x[2]))

    def test_reset_restores_damage_and_contacts_in_place(self):
        import torch

        from robophysics.cuda_elastic import CudaElastic

        body = specimen().with_fracture(5)
        body.v[:, 2] = np.sign(body.x[:, 2]) * 0.1
        batch = CudaElastic(body, 3, DT, gravity=ZERO, precision="float64")
        batch.capture()
        batch.step()
        expected = batch.x[0].clone()
        batch.step()
        active = batch.x[1].clone()
        batch.forces[0] = torch.nan
        batch.reset([0, 2])
        self.assertEqual(batch.fracture.intact[:, 0].tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(float(batch.fracture.traction[0, 0]), 0.0)
        self.assertEqual(batch.fracture.candidate_count[0].item(), 0)
        self.assertTrue(torch.equal(active, batch.x[1]))
        batch.step()
        self.assertTrue(torch.equal(expected, batch.x[0]))
        self.assertEqual(batch.fracture.intact[:, 0].tolist(), [0.0, 0.0, 0.0])

    def test_slow_translation_survives_small_steps_away_from_origin(self):
        from robophysics.contact import Sphere
        from robophysics.cuda_elastic import CudaElastic
        from robophysics.cuda_mixed import CudaMixed
        from robophysics.experiments import sliders
        from robophysics.world import World

        b = SoftBody.block(
            (0.03125,) * 3, (1, 1, 1), Elastic(700, 16000, 45000), origin=(0.0, 0.0, 4.0)
        )
        b.v[:, 2] = 1e-4
        cracked = b.with_fracture(1e6)
        w = World(
            arm=sliders([0], [[0, 0, 1]], [0.1], 0),
            q=[5.0],
            spheres=[Sphere(1, (0.0, 0.0, 0.0), 0.005)],
            materials={"pad": b},
            dt=DT,
        )
        for label, model, group in (
            ("mixed", b, CudaMixed(w, 3, precision="float32")),
            ("fracturable", cracked, CudaElastic(cracked, 3, DT, gravity=ZERO)),
            ("elastic", b, CudaElastic(b, 3, DT, gravity=ZERO)),
        ):
            with self.subTest(solver=label):
                group.capture()
                for _ in range(1024):
                    group.step(check=False)
                self.assertFalse(group.invalid.any())
                np.testing.assert_allclose(group.v[0].cpu(), model.v, atol=2e-7)
                np.testing.assert_allclose(
                    group.x[0].cpu(), model.x + 1024 * DT * model.v, atol=3e-7, rtol=0.0
                )
                group.reset()
                np.testing.assert_array_equal(group.x[0].cpu(), model.x)
