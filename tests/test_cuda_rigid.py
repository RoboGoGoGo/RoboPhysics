import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.rigid import Body, step_bodies


@unittest.skipUnless(find_spec("torch") and find_spec("triton"), "requires CUDA extra")
class CudaRigidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")
        from robophysics.cuda_rigid import CudaBoxes

        cls.batch = CudaBoxes

    def test_device_pose_export(self):
        import torch

        boxes = self.batch([1.0, 2.0], [0.1, 0.2, 0.3])
        boxes.position[:, 2] = 0.6
        poses = boxes.transforms()
        self.assertTrue(poses.is_cuda and poses.is_contiguous())
        torch.testing.assert_close(poses[:, :3, :3], boxes.rotation)
        torch.testing.assert_close(poses[:, :3, 3], boxes.position)
        self.assertIs(boxes.transforms(out=poses), poses)
        with self.assertRaises(ValueError):
            boxes.transforms(poses[:1])

    def test_corner_order_and_torque_response_match_cpu(self):
        for precision, tol in (("float64", 1e-10), ("float32", 5e-5)):
            boxes = self.batch(
                [0.1, 0.2], [[0.02, 0.02, 0.025], [0.018, 0.015, 0.021]], precision=precision
            )
            bodies = [
                Body(0.1, [0.0, 0.0, 0.025], half_extents=[0.02, 0.02, 0.025]),
                Body(0.2, [0.0, 0.0, 0.1], half_extents=[0.018, 0.015, 0.021]),
            ]
            bodies[0].velocity[:] = [0.1, 0.02, 0.0]
            bodies[1].angular_momentum[:] = bodies[1].inertia * [10.0, -4.0, 7.0]
            for i, b in enumerate(bodies):
                for field in ("position", "velocity", "angular_momentum"):
                    x = getattr(boxes, field)
                    x[i] = x.new_tensor(getattr(b, field))
            boxes.capture()
            for i in range(14):
                torque = np.array([0.0002, 0.0, -0.0001]) * (1 if i < 7 else -1)
                boxes.torque[:] = boxes.torque.new_tensor(torque)
                boxes.step()
                for j, b in enumerate(bodies):
                    hits = step_bodies([b], 0.002, iterations=24, torques=[torque], floor=0.0)
                    impulse = sum((h.impulse for h in hits), np.zeros(3))
                    np.testing.assert_allclose(boxes.impulse[j].sum(0).cpu(), impulse, atol=tol)
                    for field in ("position", "velocity", "angular_momentum", "rotation"):
                        np.testing.assert_allclose(
                            getattr(boxes, field)[j].cpu(), getattr(b, field), atol=tol, rtol=0
                        )

    def test_input_motion_and_bad_world_isolation(self):
        batch = self.batch(
            [0.2] * 137,
            [0.02] * 3,
            gravity=[0, 0, 0],
            radii=[0.01],
            friction=0,
            floor=-0.3,
            precision="float64",
        )
        batch.probes[:, :, 0] = -0.03
        batch.probes[:, :, 3] = 0.12
        batch.capture()
        self.assertEqual(batch.position.abs().max().item(), 0.0)
        batch.torque[27, 0] = 1e5
        with self.assertRaises(FloatingPointError):
            batch.step()
        self.assertEqual(batch.invalid.sum().item(), 1)
        self.assertEqual(batch.position[27].abs().max().item(), 0.0)
        for i in [0, 136]:
            self.assertAlmostEqual(batch.velocity[i, 0].item(), 0.12, places=11)
            self.assertAlmostEqual(batch.impulse[i, -1, 0].item(), 0.024, places=11)
            self.assertAlmostEqual(batch.position[i, 0].item(), 0.00024, places=11)
        batch.probes[:, :, 3] = 0.25
        batch.step(check=False)
        self.assertAlmostEqual(batch.velocity[136, 0].item(), 0.13, places=11)
        self.assertTrue(batch.invalid[27])

    def test_free_rotation_and_external_impulse(self):
        b = self.batch(
            [0.25], [0.01, 0.03, 0.04], gravity=[0, 0, 0], floor=-1.0, precision="float64"
        )
        b.angular_momentum[:] = b.angular_momentum.new_tensor([6.0, 13.0, -10.0]) / b.inverse
        initial = b.angular_momentum.clone()
        energy = (initial.square() * b.inverse).sum()
        b.capture()
        b.force[:, 0] = 0.25
        for _ in range(300):
            b.step(check=False)
        self.assertFalse(b.invalid.any())
        local = (b.rotation.transpose(1, 2) * b.angular_momentum[:, None]).sum(-1)
        self.assertAlmostEqual(((local.square() * b.inverse).sum() / energy).item(), 1.0, places=10)
        self.assertAlmostEqual(b.velocity[0, 0].item(), 0.6, places=10)
        np.testing.assert_array_equal(b.angular_momentum.cpu(), initial.cpu())
