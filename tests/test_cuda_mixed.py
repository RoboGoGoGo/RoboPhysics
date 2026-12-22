import unittest

import numpy as np
from test_elastic_contact import block
from test_node_materials import grains

from robophysics.world import World


def mixed():
    b = block()
    b.pinned[:] = b.x[:, 2] == 0
    mat = grains([[-0.006, 0.001, 0.045], [0.006, 0.001, 0.045]], [[0, 1]])
    return World(dt=0.0001, gravity=(0, 0, 0), material=mat, materials={"pad": b}, iterations=8)


class MixedBatchTests(unittest.TestCase):
    def test_gpu_contact_and_fracture(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from robophysics.cuda_mixed import CudaMixed

        w = mixed()
        batch = CudaMixed(w, 35)
        batch.capture()
        force = [[-20.0, 0.0, -1.0], [20.0, 0.0, -1.0]]
        batch.nodes["material.force"][34] = torch.tensor(force, device="cuda", dtype=batch.dtype)
        for _ in range(4):
            state = w.step({"material.force": force})
            batch.step()
            for field, actual in [
                ("material.pad.position", batch.x),
                ("material.pad.velocity", batch.v),
                ("material.pad.node_impulses", batch.node_impulses),
                *batch.nodes.items(),
            ]:
                np.testing.assert_allclose(
                    actual[34].cpu(), state[field], atol=2e-10, err_msg=field
                )
        self.assertEqual(batch.nodes["material.intact"][34, 0], 0)
        self.assertEqual(batch.nodes["material.intact"][0, 0], 1)
        initial = batch.x.clone()
        batch.nodes["material.force"][2, 0, 0] = torch.nan
        with self.assertRaises(FloatingPointError):
            batch.step()
        self.assertEqual(batch.invalid.nonzero().flatten().tolist(), [2])
        self.assertTrue(torch.equal(batch.x[2], initial[2]))

    def test_shared_vertices_and_empty_bonds(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from robophysics.cuda_mixed import CudaMixed

        for precision, tol in [("float64", 1e-9), ("float32", 3e-4)]:
            world = World(
                dt=0.0001,
                materials={"pad": block()},
                material=grains([[0, 0, 0.045], [0.011, 0, 0.045]]),
                iterations=12,
            )
            batch = CudaMixed(world, 3, precision=precision)
            for _ in range(5):
                state = world.step()
                batch.step()
                for key, tensor in [
                    ("material.pad.velocity", batch.v),
                    ("material.velocity", batch.nodes["material.velocity"]),
                ]:
                    np.testing.assert_allclose(tensor[1].cpu(), state[key], atol=tol)
