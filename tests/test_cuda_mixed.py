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

    def test_articulated_tool_and_particle_network(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from robophysics.contact import Sphere
        from robophysics.cuda_mixed import CudaMixed
        from robophysics.experiments import sliders

        for particles in (None, grains([[0.008, 0.004, 0.045]])):
            w = World(
                dt=0.0001,
                arm=sliders([0, 1], [[1, 0, 0], [0, 0, 1]], [0.1, 0.1], 0),
                q=[0, 0.045],
                v=[0.1, -0.2],
                spheres=[
                    Sphere(2, (-0.005, 0.004, 0), 0.005),
                    Sphere(2, (0.008, 0.004, 0.0099), 0.005),
                ],
                materials={"pad": block()},
                material=particles,
                iterations=12,
            )
            batch = CudaMixed(w, 35)
            batch.capture()
            batch.effort[-1, 1] = -2.0
            for i in range(6):
                state = w.step({"arm.effort": [0, -2.0]})
                batch.step()
                for key, tensor in [
                    ("arm.q", batch.q),
                    ("arm.v", batch.v_joint),
                    ("material.pad.velocity", batch.v),
                    ("material.pad.probe_impulses", batch.probe_impulses),
                    *batch.nodes.items(),
                ]:
                    np.testing.assert_allclose(
                        tensor[-1].cpu(), state[key], atol=1e-9, err_msg=f"{key} at {i}"
                    )
            self.assertGreater(float(batch.probe_impulses[-1, 0, 2]), 0)
            self.assertNotEqual(float(batch.q[-1, 1]), float(batch.q[0, 1]))

    def test_rotating_probe_and_invalid_effort(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from robophysics.contact import Sphere
        from robophysics.cuda_mixed import CudaMixed
        from robophysics.experiments import sliders

        arm = sliders([0], [[0, 1, 0]], [0.1], 0)._replace(
            slide=np.array([False]), armature=np.array([0.01])
        )
        w = World(
            arm=arm,
            q=[0.0],
            v=[1.0],
            spheres=[Sphere(1, (0.013, 0.005, 0.045), 0.005)],
            materials={"pad": block()},
            iterations=10,
            dt=0.0001,
            effort_limits=[3.0],
        )
        batch = CudaMixed(w, 3)
        batch.effort[1, 0] = 4
        for _ in range(5):
            state = w.step()
            batch.step(check=False)
            np.testing.assert_allclose(batch.v_joint[0].cpu(), state["arm.v"], atol=1e-10)
            np.testing.assert_allclose(
                batch.probe_impulses[0].cpu(), state["material.pad.probe_impulses"], atol=1e-10
            )
            np.testing.assert_allclose(batch.v[0].cpu(), state["material.pad.velocity"], atol=1e-9)
        self.assertLess(float(batch.v_joint[0, 0]), 1.0)
        self.assertEqual(batch.invalid.tolist(), [False, True, False])
        self.assertEqual(float(batch.q[1, 0]), 0.0)

    def test_selective_reset_and_live_pin_masks(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from robophysics.contact import Sphere
        from robophysics.cuda_mixed import CudaMixed
        from robophysics.experiments import sliders

        pad = block()

        def world(pad):
            return World(
                dt=0.0001,
                arm=sliders([0], [[0, 0, 1]], [0.1], 0),
                q=[0.045],
                v=[-0.2],
                spheres=[Sphere(1, (0.006, 0.004, 0), 0.005)],
                materials={"pad": pad},
                material=grains([[-0.015, 0, 0.045]]),
            )

        batch = CudaMixed(world(pad), 4)
        batch.capture()
        batch.pinned[1] = True
        batch.effort[2] = torch.nan
        batch.nodes["material.force"][2] = torch.nan
        batch.gravity[2] = 0.0
        batch.step(check=False)
        self.assertEqual(batch.invalid.tolist(), [False, False, True, False])
        pad.pinned[:] = True
        expected = world(pad).step()
        np.testing.assert_allclose(batch.v_joint[1].cpu(), expected["arm.v"], atol=1e-10)
        np.testing.assert_allclose(batch.v[1].cpu(), 0.0, atol=1e-10)
        self.assertGreater(float(batch.v[0].abs().max()), 0.0)
        survivor = batch.q[0].clone()
        batch.reset(batch.invalid)
        self.assertFalse(batch.invalid.any())
        self.assertTrue(torch.equal(batch.q[0], survivor))
        batch.step()
        self.assertTrue(torch.equal(batch.q[2], survivor))
        self.assertTrue(batch.pinned[1].all())
        self.assertFalse(torch.equal(batch.q[2], batch.q[0]))
        batch.reset([0, 1, 3])
        self.assertFalse(batch.pinned.any())
        self.assertTrue(torch.equal(batch.q[2], survivor))
        before = batch.q.clone()
        for bad in ([-1], [4], [True], [[1]], [0.5]):
            with self.assertRaises(ValueError):
                batch.reset(bad)
            self.assertTrue(torch.equal(before, batch.q))
        batch.reset()
        batch.step()
        self.assertTrue(torch.equal(batch.q, survivor.expand_as(batch.q)))
