import unittest

import numpy as np

from robophysics.elastic import Elastic, SoftBody
from robophysics.world import World

DT = 1e-4
ZERO = (0, 0, 0)


def specimen():
    return SoftBody(
        np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]) * 0.02,
        [[0, 1, 2, 3], [0, 2, 1, 4]],
        Elastic(700, 16000, 45000),
    )


class TetrahedralFracture(unittest.TestCase):
    def test_intact_mesh_reproduces_original_dynamics(self):
        original = specimen()
        original.v[3, 2] = 0.1
        body = original.with_fracture(1e8)
        self.assertEqual(len(body.surface[0]), 6)
        self.assertAlmostEqual(original.mass.sum(), body.mass.sum())
        for _ in range(30):
            original.step(DT, gravity=ZERO)
            body.step(DT, gravity=ZERO)
        np.testing.assert_allclose(body.x, original.x[body.fracture.source], atol=1e-14)
        np.testing.assert_allclose(body.v, original.v[body.fracture.source], atol=1e-11)
        np.testing.assert_array_equal(body.fracture.intact, 1.0)

    def test_tensile_opening_conserves_momentum(self):
        b = specimen().with_fracture(5)
        b.v[:, 2] = np.sign(b.x[:, 2]) * 0.1
        initial = b.mass @ b.v
        b.step(DT, gravity=ZERO)
        np.testing.assert_array_equal(b.fracture.intact, 0.0)
        self.assertEqual(len(b.surface[0]), 8)
        for _ in range(5):
            b.step(DT, gravity=ZERO)
        a, c = b.fracture.links[0].T
        self.assertGreater(np.min(abs(b.x[a, 2] - b.x[c, 2])), 0)
        np.testing.assert_allclose(b.mass @ b.v, initial, atol=1e-13)
        np.testing.assert_allclose(b.mass @ np.cross(b.x, b.v), 0, atol=1e-14)

    def test_open_fragments_recontact_without_healing(self):
        b = specimen().with_fracture(5)
        b.fracture.intact[:] = 0
        sign = np.repeat([1.0, -1.0], 4)
        b.x[:, 2] += sign * 1e-5
        b.v[:, 2] = -sign * 0.2
        b.step(DT, gravity=ZERO)
        self.assertGreaterEqual(b.x[:4, 2].min() - b.x[4:, 2].max(), -1e-12)
        np.testing.assert_allclose(b.mass @ b.v, 0, atol=1e-13)
        np.testing.assert_array_equal(b.fracture.intact, 0.0)

    def test_compression_keeps_face(self):
        b = specimen().with_fracture(5)
        b.v[:, 2] = -np.sign(b.x[:, 2]) * 0.1
        b.step(DT, gravity=ZERO)
        self.assertLess(b.fracture.traction[0], -5)
        np.testing.assert_array_equal(b.fracture.intact, 1.0)

    def test_world_checkpoint_and_threshold(self):
        b = specimen().with_fracture(5)
        b.v[:, 2] = np.sign(b.x[:, 2]) * 0.1
        w = World(dt=DT, gravity=ZERO, materials={"part": b})
        start = w.state_dict()
        out = w.step()
        self.assertEqual(out["material.part.intact"][0], 0)
        self.assertGreater(out["material.part.traction"][0], 5)
        saved = w.state_dict()
        end = w.step(steps=10)
        w.reset()
        self.assertEqual(start, w.state_dict())
        w.restore(saved)
        for k, x in w.step(steps=10).items():
            np.testing.assert_array_equal(x, end[k])
        invalid = w.state_dict()
        invalid["state"]["material.part.intact"] = [1.0]
        with self.assertRaises(ValueError):
            w.restore(invalid)
        with self.assertRaises(ValueError):
            World(dt=DT, gravity=ZERO, materials={"part": specimen().with_fracture(10)}).restore(
                saved
            )

    def test_detached_block_corners_do_not_pass_through_each_other(self):
        body = SoftBody.block((0.04,) * 3, (4, 3, 3), Elastic(700, 16000, 45000)).with_fracture(1e8)
        side = np.sign(body.rest[body.cells, 0].mean(1) - 0.02)
        cut = np.diff(side[body.fracture.cells], axis=1).ravel() != 0
        a, b = body.fracture.links[cut].reshape(-1, 2).T
        body.fracture.intact[cut] = 0
        body.x[:, 0] += side.repeat(4) * 1.5e-6
        body.v[:, 0] = -side.repeat(4) * 0.1
        for _ in range(32):
            body.step(1e-5, gravity=ZERO)
            gap = (body.x[a, 0] - body.x[b, 0]) * side.repeat(4)[a]
            self.assertGreaterEqual(gap.min(), -1e-8)
        np.testing.assert_allclose(body.mass @ body.v, 0.0, atol=1e-10)

    def test_broken_corners_do_not_resist_opening_or_sliding(self):
        b = specimen().with_fracture(5)
        b.fracture.intact[:] = 0
        sign = np.repeat([1.0, -1.0], 4)
        b.x[:, 2] += sign * 1e-7
        b.v[:, 2] = sign * 0.1
        b.v[:, 0] = sign * 0.02
        initial = b.v.copy()
        b.step(DT, gravity=ZERO)
        np.testing.assert_allclose(b.v, initial, atol=1e-11)
