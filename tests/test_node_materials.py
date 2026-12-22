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
    def test_grain_between_sheet_and_floor(self):
        s = sheet()
        s.x[:, 2] = 0.0105
        s.v[:, 2] = -0.1
        w = World(
            dt=DT,
            gravity=(0, 0, 0),
            floor=0,
            material=grains([[0, 0, 0.005]]),
            materials={"s": s},
            iterations=80,
        )
        state = w.step()
        self.assertAlmostEqual(state["material.position"][0, 2], 0.005, places=14)
        support = state["material.floor_impulse"][0]
        self.assertGreater(support[2], 0)
        np.testing.assert_allclose(support, -state["material.s.node_impulses"][0], atol=1e-13)
        np.testing.assert_allclose(
            s.mass @ (state["material.s.velocity"] - s.v), support, atol=1e-13
        )

    def test_particles_and_water_without_robot_or_mesh(self):
        liquid = water([[0.06, 0.06, 0.072]])
        liquid.v[:, 2] = -0.3
        w = World(
            dt=DT,
            gravity=(0, 0, 0),
            material=grains([[0.06, 0.06, 0.0555]], radius=0.015),
            liquid=liquid,
        )
        state = w.step()
        impulse = state["material.liquid_impulses"][0]
        self.assertLess(impulse[2], 0)
        np.testing.assert_allclose(0.01 * state["material.velocity"][0], impulse, atol=1e-13)
        np.testing.assert_allclose(
            liquid.mass * (liquid.v[0] - state["liquid.velocity"][0]), impulse, atol=1e-13
        )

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
