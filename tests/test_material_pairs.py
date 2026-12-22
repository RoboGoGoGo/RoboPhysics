import unittest

import numpy as np
from test_contact import sheet
from test_elastic_contact import ZERO, block

from robophysics.world import World


class PairTests(unittest.TestCase):
    def test_sheet_impact_sliding_and_replay(self):
        a, b = sheet(), sheet()
        a.x[:, 2] = 0.00101
        a.v[:] = [0.4, 0, -0.2]
        w = World(
            dt=1e-4,
            gravity=ZERO,
            materials={"top": a, "bottom": b},
            material_contacts=[("top", "bottom", 0.3)],
            iterations=40,
        )
        state = w.step()
        j = state["material.contact_impulses"][0]
        self.assertGreater(j[2], 0)
        self.assertLess(j[0], 0)
        self.assertLessEqual(abs(j[0]), 0.300001 * j[2])
        np.testing.assert_allclose(a.mass @ (state["material.top.velocity"] - a.v), j, atol=1e-12)
        np.testing.assert_allclose(b.mass @ state["material.bottom.velocity"], -j, atol=1e-12)
        saved = w.state_dict()
        w.step()
        w.restore(saved)
        self.assertEqual(saved, w.state_dict())

    def test_block_strikes_sheet_and_solid(self):
        for support in (sheet(), block()):
            z = 0.0005 if hasattr(support, "faces") else 0.04
            a = block()
            a.x[:, 2] += z + 1e-5
            a.v[:, 2] = -0.2
            w = World(
                dt=1e-4,
                gravity=ZERO,
                materials={"a": a, "b": support},
                material_contacts=[("b", "a", 0.0)],
            )
            out = w.step()
            j = out["material.contact_impulses"][0]
            self.assertLess(j[2], 0)
            np.testing.assert_allclose(support.mass @ out["material.b.velocity"], j, atol=1e-12)
            np.testing.assert_allclose(a.mass @ (out["material.a.velocity"] - a.v), -j, atol=1e-12)

    def test_initial_face_contact(self):
        for direction in (-1, 0, 1):
            a, b = block(), block()
            a.x[:, 2] += 0.04
            a.v[:, 2] = direction * 0.1
            w = World(
                dt=1e-4,
                gravity=ZERO,
                materials={"a": a, "b": b},
                material_contacts=[("a", "b", 0.0)],
            )
            out = w.step()
            j = out["material.contact_impulses"][0]
            if direction < 0:
                self.assertGreater(j[2], 0)
            else:
                np.testing.assert_allclose(j, 0, atol=1e-13)
            np.testing.assert_allclose(j[:2], 0, atol=1e-14)
            np.testing.assert_allclose(b.mass @ out["material.b.velocity"], -j, atol=1e-13)
            w.step(steps=10)

    def test_loaded_patch_can_curve_and_replay(self):
        a, b = block(), block()
        a.x[:, 2] += 0.04
        b.pinned[:] = b.x[:, 2] == 0
        world = World(
            dt=1e-4, materials={"a": a, "b": b}, material_contacts=[("a", "b", 0.3)], iterations=12
        )
        world.step(steps=12)
        saved = world.state_dict()
        out = world.step(steps=3)
        self.assertGreater(out["material.contact_impulses"][0, 2], 0)
        self.assertGreater(np.ptp(out["material.b.position"][b.x[:, 2] == 0.04, 2]), 1e-10)
        world.restore(saved)
        for key, value in world.step(steps=3).items():
            np.testing.assert_array_equal(out[key], value)

    def test_invalid_pair(self):
        for pair in [
            [("a", "a", 0)],
            [("a", "x", 0)],
            [("a", "b", 0), ("b", "a", 0)],
            [("a", "b", -1)],
        ]:
            with self.assertRaises(ValueError):
                World(dt=1e-4, materials={"a": sheet(), "b": sheet()}, material_contacts=pair)
