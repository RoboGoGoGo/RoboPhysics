import unittest

import numpy as np
from test_elastic_contact import block
from test_urdf import MODEL, read

from robophysics.calibration import Variation, fit_passive, fit_surface
from robophysics.rigid import Body
from robophysics.world import World


class Calibration(unittest.TestCase):
    def test_fit(self):
        nominal = read(gravity=(0, 0, 0))
        known = read(
            MODEL.replace('damping=".25"', 'damping=".45" friction=".18"'), gravity=(0, 0, 0)
        )
        data = [([0.0], [0.0])]
        efforts = np.full((50, 1), 3.0)
        for u in efforts:
            q, v, _ = known.step(*data[-1], u, 0.002)
            data.append((q, v))
        q, v = zip(*data, strict=True)
        result = fit_passive(nominal, q, v, efforts, 0.002)
        np.testing.assert_allclose(result.robot.arm.damping, [0.45])
        np.testing.assert_allclose(result.robot.frictionloss, [0.18])
        layer, rms = fit_surface(
            [0.001, 0.002, 0.003], [0.05, 0, -0.05], [1.5, 2, 2.5], friction=0.5
        )
        self.assertAlmostEqual(layer.stiffness, 1000)
        self.assertAlmostEqual(layer.damping, 10)
        self.assertLess(rms, 1.0e-12)

    def test_variation(self):
        robot = read()
        item = Body(0.2, [0, 0, 0], half_extents=[0.01, 0.02, 0.03])

        def sample(seed):
            return Variation(mass=0.2, damping=0.2, friction=0.1).sample(
                robot, bodies=[item], seed=seed
            )

        opts = sample(42)
        body = opts["bodies"][0]
        np.testing.assert_allclose(body.inertia / body.mass, item.inertia / item.mass)
        w = World(dt=0.002, **opts)
        self.assertEqual(w.model_id, World(dt=0.002, **sample(42)).model_id)
        self.assertNotEqual(w.model_id, World(dt=0.002, **sample(43)).model_id)

    def test_soft_contact(self):
        robot = read(
            MODEL.replace("revolute", "prismatic")
            .replace("0 2 0", "0 0 1")
            .replace("1 0 0", "0 0 0")
            .replace('radius=".05"', 'radius=".005"'),
            gravity=(0, 0, 0),
        )
        soft = block()
        _, v, hits = robot.step_material([0.045], [-0.2], [0], soft.max_dt / 2, soft)
        self.assertTrue(hits)
        self.assertGreater(v[0], -0.2)
