import unittest

import numpy as np

from robophysics.sheet import Material, Sheet

MATERIAL = Material(0.1, 0.001, 1000.0, 0.001)


def layers(mu=0.0, height=0.01):
    return Sheet(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [0, 0.1, 0],
            [0.01, 0.01, height],
            [0.04, 0.01, height],
            [0.01, 0.04, height],
        ],
        [[0, 1, 2], [3, 4, 5]],
        MATERIAL,
        self_friction=mu,
    )


class LayerContact(unittest.TestCase):
    def test_connected_fold_stops_at_material_thickness(self):
        for mu in (0.0, None):
            s = Sheet(
                [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.01, 0.05, 0.002]],
                [[0, 1, 2], [1, 0, 3]],
                MATERIAL,
                self_friction=mu,
            )
            s.pinned[:3] = True
            s.v[3, 2] = -1.0
            heights = []
            for _ in range(50):
                s.step(0.001, iterations=12)
                heights.append(s.x[3, 2])
            if mu is None:
                self.assertLess(min(heights), 0.0)
            else:
                self.assertGreaterEqual(min(heights), MATERIAL.thickness - 1e-10)
                self.assertAlmostEqual(s.x[3, 2], MATERIAL.thickness, places=8)
                self.assertLess(np.linalg.norm(s.v[3]), 1e-5)

    def test_swept_triangle_lands_on_pinned_layer(self):
        s = layers()
        s.pinned[:3] = True
        s.v[3:, 2] = -2.0
        s.step(0.01)
        np.testing.assert_allclose(s.x[3:, 2], 0.001, atol=1e-9)
        for _ in range(20):
            s.step(0.001)
        np.testing.assert_allclose(s.x[3:, 2], 0.001, atol=1e-9)
        np.testing.assert_allclose(s.x[:3], s.targets[:3], atol=1e-12)

    def test_friction_bound_on_supported_layer(self):
        for mu in (0.0, 0.2, 0.8):
            s = layers(mu, 0.001)
            s.pinned[:3] = True
            s.v[3:, 0] = 0.1
            s.step(0.002)
            np.testing.assert_allclose(s.v[3:, 0], 0.1 - mu * 9.81 * 0.002, atol=1e-8)

    def test_free_layers_conserve_momentum(self):
        s = layers(0.4, 0.0015)
        s.v[3:] = [0.1, 0.0, -1.0]
        initial = s.mass @ s.v
        energy = s.mass @ (s.v**2).sum(axis=1)
        s.step(0.001, gravity=(0.0, 0.0, 0.0), iterations=32)
        np.testing.assert_allclose(s.mass @ s.v, initial, atol=1e-13)
        self.assertLess(s.v[:3, 2].mean(), 0.0)
        self.assertLess(s.mass @ (s.v**2).sum(axis=1), energy)

    def test_crossing_edges_without_any_vertex_over_other_face(self):
        s = Sheet(
            [
                [-0.1, -0.01, 0.0],
                [0.1, -0.01, 0.0],
                [0.0, 0.01, 0.0],
                [-0.01, -0.1, 0.004],
                [-0.01, 0.1, 0.004],
                [0.01, 0.0, 0.004],
            ],
            [[0, 1, 2], [3, 4, 5]],
            MATERIAL,
            self_friction=0.0,
        )
        s.pinned[:3] = True
        s.v[3:, 2] = -2.0
        s.step(0.004, gravity=(0.0, 0.0, 0.0), iterations=64)
        self.assertGreaterEqual(s.x[3:, 2].mean(), 0.00099)

    def test_invalid_friction(self):
        for mu in (-0.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                layers(mu)
