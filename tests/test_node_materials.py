import unittest

import numpy as np
from test_contact import sheet
from test_elastic_contact import block
from test_wet_elastic import DT, water

from robophysics.bonded import BondedMaterial
from robophysics.world import World


def grains(points, bonds=(), radius=0.005):
    return BondedMaterial(
        points,
        bonds,
        0.01,
        radius,
        100.0,
        0.2,
        500.0,
        1.0,
        break_strain=0.001,
        particle_contacts=True,
    )


class NodeTests(unittest.TestCase):
    def test_loose_particle_and_film(self):
        s = sheet()
        w = World(
            dt=DT, gravity=(0, 0, 0), material=grains([[0, 0, 0.0055]]), materials={"film": s}
        )
        state = w.step({"material.force": [[0, 0, -1]]})
        j = state["material.film.node_impulses"][0]
        self.assertGreater(j[2], 0)
        np.testing.assert_allclose(j, -s.mass @ state["material.film.velocity"], atol=1e-13)
        self.assertAlmostEqual(0.01 * state["material.velocity"][0, 2], -DT + j[2])
        saved = w.state_dict()
        w.reset()
        w.restore(saved)
        self.assertEqual(saved, w.state_dict())

    def test_fracture_over_pad(self):
        b = block()
        w = World(
            dt=DT,
            gravity=(0, 0, 0),
            material=grains([[-0.006, 0, 0.045], [0.006, 0, 0.045]], [[0, 1]]),
            materials={"pad": b},
        )
        action = {"material.force": [[-20, 0, -1], [20, 0, -1]]}
        w.step(action)
        state = w.step()
        self.assertEqual(state["material.intact"][0], 0)
        self.assertGreater(state["material.loss"][0], 0)
        self.assertGreater(state["material.pad.node_impulses"][:, 2].sum(), 0)
        np.testing.assert_allclose(
            0.01 * state["material.velocity"].sum(0) + b.mass @ state["material.pad.velocity"],
            [0, 0, -4 * DT],
            atol=1e-12,
        )

    def test_water_pushes_grain_into_sheet(self):
        film = sheet()
        film.x += [0.06, 0.06, 0.04]
        liquid = water([[0.06, 0.06, 0.072]])
        liquid.v[:, 2] = -0.3
        w = World(
            dt=DT,
            gravity=(0, 0, 0),
            material=grains([[0.06, 0.06, 0.0555]], radius=0.015),
            materials={"s": film},
            liquid=liquid,
        )
        out = w.step()
        self.assertLess(out["material.liquid_impulses"][0, 2], 0)
        self.assertGreater(out["material.s.node_impulses"][0, 2], 0)
        np.testing.assert_allclose(
            0.01 * out["material.velocity"][0]
            + film.mass @ out["material.s.velocity"]
            + liquid.mass * out["liquid.velocity"][0],
            liquid.mass * liquid.v[0],
            atol=1e-12,
        )
