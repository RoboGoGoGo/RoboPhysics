import unittest
from unittest.mock import patch

import numpy as np
from test_contact import sheet, slider
from test_elastic_contact import block
from test_wet_elastic import pad, water
from test_wet_sheet import panel

from robophysics.contact import Sphere, Stitch, step_materials


def mixed_contact(reverse):
    cloth = sheet()
    # Make the contact centroid lie on its mid-surface at z=.0395.
    cloth.x += np.array([-0.25, 0, 0.0395])
    rubber = block()
    faces = rubber.surface[0]
    top = faces[np.flatnonzero((rubber.x[faces, 2] == 0.04).all(1))[0]]
    center = rubber.x[top].mean(0)
    probes = [Sphere(1, (-0.25, 0.0, 0.0), 0.005), Sphere(1, (center[0], center[1], 0.0), 0.005)]
    items = {"cloth": cloth, "rubber": rubber}
    if reverse:
        items = dict(reversed(items.items()))
    q, v, contacts = step_materials(
        slider(), [0.045], [-0.2], [0.0], 0.0001, items, probes, iterations=30
    )
    for name, m in items.items():
        assert len(contacts[name]) == 1
        np.testing.assert_allclose(m.mass @ m.v, contacts[name][0].impulse, atol=1e-13)
    # The common robot velocity matches both material contact points.
    np.testing.assert_allclose(cloth.v[:, 2], v[0], atol=1e-10)
    np.testing.assert_allclose(rubber.v[top, 2].mean(), v[0], atol=1e-10)
    np.testing.assert_allclose(
        0.1 * v[0] + sum(m.mass @ m.v[:, 2] for m in items.values()), -0.02, atol=1e-12
    )
    return q, v


class MixedTests(unittest.TestCase):
    def test_contacts(self):
        np.testing.assert_allclose(mixed_contact(False), mixed_contact(True), atol=1e-12)

    def test_seam(self):
        s, b = sheet(), block()
        s.x += b.x[0] - s.x[0]
        s.v[:, 0] = 0.3
        initial = s.mass @ s.v
        _, _, out = step_materials(
            slider(), [0], [0], [0], 0.0001, {"s": s, "b": b}, [], stitches=[Stitch("s", 0, "b", 0)]
        )
        np.testing.assert_allclose(s.x[0], b.x[0], atol=1e-14)
        np.testing.assert_allclose(s.mass @ s.v + b.mass @ b.v, initial, atol=1e-13)
        np.testing.assert_allclose(b.mass @ b.v, -out.stitch_impulses[0], atol=1e-13)
        self.assertGreater(b.v[0, 0], 0)

    def test_shared_grid(self):
        s = panel([0, 0, -0.014])
        b = pad()
        w = water([[0.045, 0.045, 0.037], [0.06, 0.06, 0.0825]])
        w.v[:, 2] = [0.25, -0.35]
        before = w.mass * w.v.mean(0)
        models = {"film": s, "pad": b}
        with patch.object(w, "_advance", wraps=w._advance) as update:
            step_materials(
                slider(),
                [0],
                [0],
                [0],
                0.0001,
                models,
                [Sphere(1, (0.11, 0.11, 0.11), 0.005)],
                liquid=w,
            )
            self.assertEqual(update.call_count, 1)
        self.assertGreater(s.liquid_impulses[:, 2].sum(), 0)
        self.assertLess(b.liquid_impulses[:, 2].sum(), 0)
        np.testing.assert_allclose(
            w.mass * w.v.mean(0) + s.mass @ s.v + b.mass @ b.v, before, atol=1e-13
        )

    def test_rollback(self):
        s, b = panel([0, 0, -0.014]), pad()
        w = water([[0.045, 0.045, 0.037]])
        w.v[:, 2] = 0.25
        arrays = [s.x, s.v, s.liquid_impulses, b.x, b.v, *w._state()]
        before = [x.copy() for x in arrays]
        with (
            patch.object(type(b.material), "stress", side_effect=FloatingPointError("inversion")),
            self.assertRaisesRegex(FloatingPointError, "inversion"),
        ):
            step_materials(
                slider(),
                [0],
                [0],
                [0],
                0.0001,
                {"cloth": s, "block": b},
                [Sphere(1, (0.11, 0.11, 0.11), 0.005)],
                liquid=w,
            )
        for initial, final in zip(before, arrays, strict=True):
            np.testing.assert_array_equal(initial, final)
