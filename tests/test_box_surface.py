"""Dry contact patches in CPU World, including coupled liquid and rigid loads."""

import unittest

import numpy as np
from test_contact import sheet, slider
from test_elastic_contact import ZERO, block
from test_urdf import MODEL, read
from test_wet_elastic import DT, pad, water

from robophysics.contact import LinkBox
from robophysics.experiments import sliders
from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene
from robophysics.sheet import Sheet
from robophysics.solid import Solid
from robophysics.world import World


def tilt():
    c, s = np.cos(0.35), np.sin(0.35)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array(
        [[1, 0, 0], [0, c, -s], [0, s, c]]
    )


class BoxSurfaceTests(unittest.TestCase):
    def test_jaw_inside_one_triangle_matches_inelastic_impact(self):
        # No vertex of the film is inside the jaw's footprint.
        film = sheet()
        jaw = LinkBox(1, ZERO, (0.03, 0.025, 0.005), friction=0)
        for dt in (DT, DT / 2):
            world = World(
                dt=dt,
                arm=slider(),
                q=[0.0055],
                v=[-0.2],
                spheres=[jaw],
                materials={"film": film},
                iterations=160,
            )
            state = world.step()
            expected = -0.02 / (0.1 + film.mass.sum())
            np.testing.assert_allclose(state["arm.v"], expected, atol=1e-9)
            np.testing.assert_allclose(state["material.film.velocity"][:, 2], expected, atol=1e-8)
            impulse = state["material.film.probe_impulses"][0]
            np.testing.assert_allclose(impulse, [0, 0, -film.mass.sum() * expected], atol=1e-11)

    def test_urdf_box_loads_a_revolute_joint(self):
        source = MODEL.replace('<sphere radius=".05"/>', '<box size=".04 .03 .01"/>')
        robot = read(source, exact_boxes=True, gravity=ZERO)
        self.assertIsInstance(robot.spheres[0], LinkBox)
        film = sheet()
        film.x += [1, 0, -0.0055]
        world = World(dt=DT, v=[0.2], materials={"film": film}, **robot.world_options())
        state = world.step()
        self.assertGreater(state["material.film.probe_impulses"][0, 2], 0)
        free = World(dt=DT, v=[0.2], **robot.world_options()).step()
        self.assertLess(state["arm.v"][0], free["arm.v"][0])

    def test_crossing_edges_with_both_triangle_windings(self):
        # The slanted sheet edge touches the middle of the box's upper
        # edge. Neither shape has a vertex inside the other.
        normal = np.array([0, 1, 1]) / np.sqrt(2)
        vertices = 0.01 * np.array([[0, 2, 0], [0, 0, 2], [0.5, 2, 2]]) + 0.0005 * normal
        scene = StaticScene([Fixed(ZERO, half_extents=(0.01,) * 3, friction=0)])
        for face in ([0, 1, 2], [2, 1, 0]):
            film = Sheet(vertices, [face], sheet().material)
            film.v[:] = -0.2 * normal
            world = World(dt=DT, gravity=ZERO, scene=scene, materials={"film": film})
            state = world.step()
            impulse = state["material.film.fixed_impulses"][0]
            np.testing.assert_allclose(impulse / np.linalg.norm(impulse), -normal, atol=1e-12)
            change = film.mass @ (state["material.film.velocity"] - film.v)
            np.testing.assert_allclose(change, -impulse, atol=1e-13)

    def test_two_jaws_compress_one_block(self):
        arm = sliders([0, 0], [[1, 0, 0], [-1, 0, 0]], [0.1, 0.1], gravity=0)
        jaws = [
            LinkBox(i, (x, 0, 0.02), (0.005, 0.025, 0.025))
            for i, x in enumerate((-0.025, 0.025), start=1)
        ]
        world = World(dt=DT, arm=arm, spheres=jaws, materials={"pad": block()}, iterations=10)
        state = world.step({"arm.effort": [1.0, 1.0]}, steps=10)
        force = state["material.pad.probe_impulses"][:, 0] / DT
        self.assertLess(force[0], -0.1)
        self.assertAlmostEqual(force[0], -force[1], places=6)
        width = np.ptp(state["material.pad.position"][:, 0])
        self.assertLess(width, 0.04)
        self.assertAlmostEqual(width, 0.04 - state["arm.q"].sum(), places=9)

    def test_tilted_corner_transfers_friction_and_torque(self):
        solid = block()
        rotation = tilt()
        half = np.array([0.009, 0.007, 0.005])
        corner = rotation @ (-np.sign(rotation[2]) * half)
        box = Body(0.08, [0.004, 0.006, 0.04] - corner, half_extents=half, friction=0.3)
        box.rotation = rotation
        box.velocity[:] = [0.25, 0, -0.1]
        world = World(dt=DT, bodies=[box], materials={"pad": solid}, gravity=ZERO)
        state = world.step()
        impulse = state["material.pad.body_impulses"][0]
        self.assertGreater(impulse[2], 0)
        self.assertLess(impulse[0], 0)
        self.assertAlmostEqual(np.linalg.norm(impulse[:2]), 0.3 * impulse[2], places=11)
        np.testing.assert_allclose(
            state["body.0.angular_momentum"], np.cross(corner, impulse), atol=1e-14
        )
        np.testing.assert_allclose(
            solid.mass @ state["material.pad.velocity"], -impulse, atol=1e-13
        )
        np.testing.assert_allclose(
            box.mass * (state["body.0.velocity"] - box.velocity), impulse, atol=1e-14
        )

    def test_rotated_jaw_closing_gap_and_moving_away(self):
        rotation = tilt()
        half = (0.008, 0.006, 0.005)
        bottom = abs(rotation[2]) @ half
        jaw = LinkBox(1, ZERO, half, rotation=rotation)
        for speed, distance, expected in [(-0.1, 5e-6, True), (-0.1, 2e-5, False), (0.1, 0, False)]:
            world = World(
                dt=DT,
                arm=slider(),
                spheres=[jaw],
                q=[bottom + 0.0005 + distance],
                v=[speed],
                materials={"film": sheet()},
            )
            impulse = world.step()["material.film.probe_impulses"][0, 2]
            self.assertEqual(impulse > 1e-14, expected)

    def test_angular_motion_alone_closes_gap(self):
        film = sheet()
        box = Body(0.05, [0, 0, 0.00551], half_extents=[0.02, 0.01, 0.005], friction=0)
        box.angular_momentum[1] = 10 * box.inertia[1]
        world = World(dt=DT, gravity=ZERO, bodies=[box], materials={"film": film})
        state = world.step()
        upward = state["material.film.body_impulses"][0, 2]
        self.assertGreater(upward, 0)
        self.assertAlmostEqual(
            box.angular_momentum[1] - state["body.0.angular_momentum"][1],
            0.02 * upward,
            places=13,
        )

    def test_fixed_support_and_checkpoint(self):
        for shape in (
            Fixed((0, 0, -0.0055), half_extents=(0.2, 0.25, 0.005)),
            Fixed((0, 0, -0.0055), radius=0.005),
        ):
            film = sheet()
            film.v[:, 2] = -0.2
            scene = StaticScene([Fixed((1, 1, 1), radius=0.1), shape])
            world = World(dt=DT, gravity=ZERO, scene=scene, materials={"film": film})
            state = world.step()
            np.testing.assert_allclose(state["material.film.velocity"], 0, atol=1e-11)
            np.testing.assert_allclose(
                state["material.film.fixed_impulses"],
                [ZERO, [0, 0, -0.2 * film.mass.sum()]],
                atol=1e-13,
            )
            saved = world.state_dict()
            force = np.zeros_like(film.x)
            force[:, 2] = film.mass
            state = world.step({"material.film.force": force}, steps=2)
            np.testing.assert_array_equal(state["material.film.fixed_impulses"], 0)
            world.restore(saved)
            self.assertEqual(world.state_dict(), saved)

    def test_water_pushes_box_onto_pad_in_one_step(self):
        solid = pad()
        box = Body(0.01, [0.06, 0.06, 0.09], half_extents=[0.015, 0.015, 0.01])
        liquid = water([[0.06, 0.06, 0.1025]])
        liquid.v[0, 2] = -0.25
        world = World(dt=DT, gravity=ZERO, bodies=[box], materials={"pad": solid}, liquid=liquid)
        state = world.step()
        dry = state["material.pad.body_impulses"][0]
        wet = state["liquid.body_impulses"][0, :3]
        self.assertLess(wet[2], 0)
        self.assertGreater(dry[2], 0)
        np.testing.assert_allclose(box.mass * state["body.0.velocity"], wet + dry, atol=1e-13)
        np.testing.assert_allclose(solid.mass @ state["material.pad.velocity"], -dry, atol=1e-13)
        np.testing.assert_allclose(
            liquid.mass * (state["liquid.velocity"][0] - liquid.v[0]), -wet, atol=1e-13
        )

    def test_compound_geometry_is_not_replaced_by_its_bounds(self):
        solid = Solid.from_boxes([[-0.04, 0, 0], [0.04, 0, 0]], [[0.01] * 3] * 2)
        for x, touch in [(0, False), (0.04, True)]:
            body = Body(0.1, [x, 0, 0.05], solid=solid)
            body.velocity[2] = -0.1
            w = World(dt=DT, gravity=ZERO, bodies=[body], materials={"pad": block()})
            impulse = w.step()["material.pad.body_impulses"][0, 2]
            self.assertEqual(impulse > 1e-12, touch)
