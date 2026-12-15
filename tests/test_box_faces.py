import unittest

import numpy as np

from robophysics._collision import _boxes, _interior_face, _separating_axes
from robophysics.arm import _quat_matrix
from robophysics.rigid import Body


def supporting_face(a, b, motion):
    return _interior_face(a.position, a.rotation, a.half, b.position, b.rotation, b.half, motion)


class BoxTests(unittest.TestCase):
    def test_interior_contacts_match_full_clipping(self):
        rng = np.random.default_rng(57)

        def orientation():
            q = rng.normal(size=4)
            return _quat_matrix(q / np.linalg.norm(q))

        covered = set()
        for k in range(600):
            a = Body(1, rng.normal(size=3), half_extents=rng.uniform(0.13, 0.24, 3))
            b = Body(1, [0, 0, 0], half_extents=rng.uniform(0.01, 0.04, 3))
            a.rotation, b.rotation = orientation(), orientation()
            i = k % 3
            s = -1 if k % 2 else 1
            extent = abs(a.rotation[:, i] @ b.rotation) @ b.half
            offset = rng.uniform(-0.04, 0.04, 3)
            offset[i] = s * (a.half[i] + extent + rng.uniform(-0.005, 0.002))
            b.position = a.position + a.rotation @ offset
            motion = -s * 0.003 * a.rotation[:, i]
            face = supporting_face(a, b, motion)
            self.assertEqual(face, s * (i + 1))
            covered.add(face)
            observed = list(_boxes(a, b, motion, 0))
            expected = list(_separating_axes(a, b, motion, 0))
            self.assertEqual(len(observed), 4)
            for hit, ref in zip(observed, expected, strict=True):
                for x, y in zip(hit, ref, strict=True):
                    np.testing.assert_array_equal(x, y)
        self.assertEqual(covered, {-3, -2, -1, 1, 2, 3})

    def test_overhang_and_fast_sweep_use_general_contact(self):
        a = Body(1, [0, 0, 0], half_extents=[0.3, 0.3, 0.05])
        b = Body(1, [0.29, 0.0, 0.07], half_extents=[0.02] * 3)
        self.assertEqual(supporting_face(a, b, np.zeros(3)), 0)
        hits = list(_boxes(a, b, np.zeros(3), 0))
        self.assertEqual(len(hits), 4)
        self.assertLessEqual(max(p[0] for p, _, _ in hits), 0.3)
        b.position[0] = 0
        self.assertEqual(supporting_face(a, b, np.array([0.35, 0, -0.01])), 0)
        b.position[2] = 0.08
        self.assertEqual(supporting_face(a, b, np.zeros(3)), 0)
        self.assertEqual(list(_boxes(a, b, np.zeros(3), 0)), [])
