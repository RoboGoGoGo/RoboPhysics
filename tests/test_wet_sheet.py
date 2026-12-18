import unittest

import numpy as np
from test_contact import slider
from test_liquid import block

from robophysics.contact import Sphere, step
from robophysics.liquid import Liquid
from robophysics.sheet import Material, Sheet


def panel(origin, reverse=False):
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    return Sheet(
        np.asarray(
            [[0.02, 0.02, 0.054], [0.07, 0.02, 0.054], [0.02, 0.07, 0.054], [0.07, 0.07, 0.054]]
        )
        + origin,
        faces[:, ::-1] if reverse else faces,
        Material(0.3, 0.001, 1000, 0.01),
    )


def momentum(s, w):
    return s.mass @ s.v + w.mass * w.v.mean(axis=0)


class WetSheetTests(unittest.TestCase):
    def test_off_grid_impacts_from_both_sides_and_separation(self):
        for height in (0.05, 0.052, 0.056, 0.059):
            for sign in (-1, 1):
                with self.subTest(height=height, sign=sign):
                    s = panel([0, 0, height - 0.054])
                    s.pinned[:] = True
                    point = [0.045, 0.045, height - sign * 0.003]
                    w = Liquid([point], 0.005**3, (12, 12, 12), 0.01)
                    w.v[0] = [0.1, 0, -0.2 * sign]
                    # The support of a separating point extends across the sheet.
                    s.step(0.0002, liquid=w, gravity=(0, 0, 0))
                    np.testing.assert_allclose(w.v[0], [0.1, 0, -0.2 * sign], atol=1e-14)
                    np.testing.assert_array_equal(s.liquid_impulses, 0)
                    w.v[0, 2] *= -1
                    initial = momentum(s, w)
                    s.step(0.0002, liquid=w, gravity=(0, 0, 0))
                    impulse = s.liquid_impulses.sum(0)
                    self.assertGreater(impulse[2] * sign, 0.0)
                    np.testing.assert_allclose(impulse[:2], 0, atol=1e-14)
                    np.testing.assert_allclose(initial, momentum(s, w) + impulse, atol=1e-14)

    def test_impact_conserves_linear_and_angular_momentum(self):
        for reverse in [True, False]:
            w = block()
            w.v[:, 2] = 0.2
            s = panel(np.zeros(3), reverse)
            initial = momentum(s, w)
            angular = w.mass * np.cross(w.x, w.v).mean(axis=0)
            s.step(0.0002, liquid=w, gravity=(0, 0, 0))
            self.assertGreater(s.liquid_impulses[:, 2].sum(), 0.0)
            np.testing.assert_allclose(momentum(s, w), initial, atol=1e-14)
            C = w.gradient
            spin = (
                np.column_stack(
                    (C[:, 2, 1] - C[:, 1, 2], C[:, 0, 2] - C[:, 2, 0], C[:, 1, 0] - C[:, 0, 1])
                )
                * w.dx**2
                / 4
            )
            final = w.mass * (np.cross(w.x, w.v) + spin).mean(axis=0) + s.mass @ np.cross(s.x, s.v)
            np.testing.assert_allclose(angular, final, atol=1e-11)

    def test_robot_sheet_and_liquid_share_one_step(self):
        origin = np.array([0.1, -0.2, 0.3])
        s = panel(origin)
        w = block()
        w.v[:, 2] = 0.2
        initial = momentum(s, w)
        pad = Sphere(1, tuple(origin + [0.045, 0.045, 0.065]), 0.0105)
        q, v, hits = step(
            slider(), [0.0], [0.0], [0.0], 0.0002, s, [pad], liquid=w, tank_origin=origin
        )
        self.assertTrue(hits)
        self.assertEqual(w.boundary_impulses.shape, (1, 3))
        self.assertGreater(s.liquid_impulses[:, 2].sum(), 0.0)
        self.assertGreater(q[0], 0.0)
        self.assertAlmostEqual(initial[2], momentum(s, w)[2] + 0.1 * v[0], places=12)

    def test_pin_reaction_and_rejected_timestep(self):
        w = block()
        w.v[:, 2] = 0.2
        s = panel(np.zeros(3))
        s.pinned[:] = True
        before = momentum(s, w)
        s.step(0.0002, gravity=(0, 0, 0), liquid=w)
        np.testing.assert_allclose(
            before - momentum(s, w), s.liquid_impulses.sum(axis=0), atol=1e-14
        )
        self.assertGreater(s.liquid_impulses[:, 2].sum(), 0.0)
        saved = [x.copy() for x in (s.x, s.v, s.liquid_impulses, *w._state())]
        with self.assertRaises(ValueError):
            s.step(0.5, liquid=w)
        for old, new in zip(saved, (s.x, s.v, s.liquid_impulses, *w._state()), strict=True):
            np.testing.assert_array_equal(old, new)
