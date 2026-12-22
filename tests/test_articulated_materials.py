import unittest

import numpy as np
from test_contact import sheet, slider
from test_wet_elastic import DT, water

from robophysics.contact import LinkBox
from robophysics.fixture import Fixture
from robophysics.functional import Machine
from robophysics.link_geometry import LinkMesh, round_link
from robophysics.scene import Fixed
from robophysics.world import World

CENTER = (0.06, 0.06, 0.06)
HALF = (0.025, 0.025, 0.015)
Z = (0, 0, 1)


def jet():
    w = water([[0.07, 0.06, 0.077]])
    w.v[0, 2] = -0.4
    return w


class ArticulatedTests(unittest.TestCase):
    def test_mesh_and_box_receive_off_center_impulse(self):
        for probe in [
            LinkBox(1, CENTER, HALF),
            LinkMesh(1, round_link(0.026, 0.03, capsule=False, sides=12), origin=CENTER),
        ]:
            liquid = jet()
            w = World(dt=DT, arm=slider(), spheres=[probe], liquid=liquid)
            out = w.step()
            j = out["liquid.boundary_impulses"][0]
            self.assertLess(j[2], 0)
            self.assertGreater(out["liquid.boundary_moments"][0, 1], 0)
            np.testing.assert_allclose(j[2], 0.1 * out["arm.v"][0], atol=1e-14)
            np.testing.assert_allclose(
                j, liquid.mass * (liquid.v[0] - out["liquid.velocity"][0]), atol=1e-14
            )
            saved = w.state_dict()
            w.reset()
            w.step()
            self.assertEqual(w.state_dict(), saved)

    def test_slide_and_compound_fixture(self):
        for sphere in (False, True):
            options = {"radius": 0.005} if sphere else {"half_extents": (0.03, 0.02, 0.005)}
            tool = Fixture(
                [Fixed((0, 0, 0.0055), **options), Fixed((0, 0.5, 0), radius=0.01)],
                [0.05, 0.05],
                Z,
                (-1, 1),
                v=-0.2,
            )
            cloth = sheet()
            w = World(
                Machine(fixtures=[tool]),
                gravity=(0, 0, 0),
                dt=DT,
                materials={"s": cloth},
                iterations=40,
            )
            state = w.step()
            j = state["material.s.fixture_impulses"][0]
            self.assertGreater(j[2], 0)
            self.assertAlmostEqual(j[2], tool.mass * (state["fixture.0.v"] + 0.2))
            np.testing.assert_allclose(j, -cloth.mass @ state["material.s.velocity"], atol=1e-12)

    def test_jet_backdrives_coupled_slider(self):
        from robophysics.experiments import sliders
        from robophysics.mechanisms import JointCoupling

        # Reflect the second slider through a reversing transmission.
        liquid = jet()
        arm = sliders([0, 0], [Z, Z], [0.1, 0.05], gravity=0)
        w = World(
            dt=DT,
            arm=arm,
            spheres=[LinkBox(1, CENTER, HALF)],
            liquid=liquid,
            constraints=[JointCoupling(0, 1, -2)],
            iterations=1,
        )
        state = w.step()
        impulse = state["liquid.boundary_impulses"][0]
        self.assertLess(impulse[2], 0)
        expected = impulse[2] / (0.1 + 4 * 0.05)
        np.testing.assert_allclose(state["arm.v"], [expected, -2 * expected], atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            impulse, liquid.mass * (liquid.v[0] - state["liquid.velocity"][0]), atol=1e-14
        )

    def test_water_drives_hinge(self):
        hinge = Fixture([Fixed(CENTER, half_extents=HALF)], [0.1], (0, 1, 0), (-1, 1), pivot=CENTER)
        w = World(Machine(fixtures=[hinge]), dt=DT, gravity=(0, 0, 0), liquid=jet())
        state = w.step()
        self.assertLess(state["liquid.fixture_impulses"][0, 2], 0)
        self.assertGreater(state["fixture.0.v"], 0)
