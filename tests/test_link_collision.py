import unittest

import numpy as np
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.panda import Panda
from robophysics.rigid import Body, LinkPairs, PadCompliance, step
from robophysics.scene import Fixed, StaticScene


class LinkCollisionTests(unittest.TestCase):
    def test_closing_links_exchange_momentum(self):
        arm = jaws()._replace(gravity=np.zeros(3))
        probes = [Sphere(i, (0.0, 0.0, 0.0), 0.01) for i in (1, 2)]
        pairs = LinkPairs(probes, [(1, 0), (0, 1)])
        free = Body(0.2, [0.0, 1.0, 0.0], radius=0.01)
        q, v, hits = step(
            arm,
            [-0.01, 0.01],
            [2.0, -1.0],
            [0.0, 0.0],
            0.001,
            free,
            probes,
            link_pairs=pairs,
            pad_compliance=PadCompliance(1000.0, 10.0, 0.003),
        )
        np.testing.assert_allclose(v, [0.5, 0.5], atol=1e-12)
        self.assertAlmostEqual(q[1] - q[0], 0.02)
        self.assertEqual(len(hits), 1)
        self.assertEqual((hits[0].sphere, hits[0].other_sphere), (0, 1))
        self.assertFalse(hits[0].pad_table)
        self.assertAlmostEqual(hits[0].impulse[0], -0.12)
        self.assertEqual(hits[0].spin_impulse, 0.0)
        np.testing.assert_array_equal(free.velocity, 0.0)
        for pair in ((0, 0), (-1, 1), (1, 3)):
            with self.assertRaises(ValueError):
                LinkPairs(probes, [pair])
        with self.assertRaises(ValueError):
            step(arm, q, v, [0.0, 0.0], 0.001, free, probes[::-1], link_pairs=pairs)

    def test_paired_transfer_and_backstop(self):
        table = Fixed([0.35, 0.0, 0.34], half_extents=[0.25, 0.32, 0.02])
        wall = Fixed([0.32, -0.098, 0.54], half_extents=[0.09, 0.01, 0.10])
        for blocked in (False, True):
            env = Panda(
                scene=StaticScene([table, wall] if blocked else [table]),
                ground_plane=False,
                link_collisions=True,
                pad_compliance=PadCompliance(40000.0, 20.0, 0.002),
            )
            env.reset(xy=(0.30, -0.012))
            history = []
            for y, z, force, count in [
                (-0.012, 0.385, -6.0, 16),
                (-0.012, 0.385, 12.0, 10),
                (-0.012, 0.465, 12.0, 12),
                (-0.10, 0.465, 12.0, 17),
            ]:
                for _ in range(count):
                    obs, _ = env.advance([0.30, y, z, force])
                    history.append(obs)
            self.assertGreater(min(history[36]["forces"][:2]), 1.0)
            self.assertGreater(history[36]["object"][2], 0.44)
            loads = np.stack([s["link_loads"] for s in history])
            self.assertEqual(loads[:, :, 3].max(), 0)
            if blocked:
                self.assertGreater(loads[:, :, 1].max(), 1.0)
                self.assertGreater(obs["tcp"][1], -0.05)
            else:
                self.assertLess(abs(obs["object"][1] + 0.10), 0.004)
                self.assertEqual(loads[:, :, 1].max(), 0.0)
            saved = env.snapshot()
            env.reset()
            np.testing.assert_array_equal(env.restore(saved)["link_loads"], obs["link_loads"])
