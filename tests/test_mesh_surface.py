import unittest

import numpy as np
from test_contact import sheet, slider
from test_elastic_contact import ZERO, block
from test_wet_elastic import DT

from robophysics.link_geometry import LinkMesh
from robophysics.mesh import TriangleMesh
from robophysics.rigid import Body
from robophysics.scene import StaticScene
from robophysics.solid import Solid
from robophysics.world import World


def tip():
    return TriangleMesh(
        [[0, 0, 0], [0.01, 0.01, 0.02], [-0.01, 0.01, 0.02], [0, -0.01, 0.02]],
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        friction=0,
    )


class MeshSurface(unittest.TestCase):
    def test_robot_tip_hits_triangle_interior(self):
        film = sheet()
        w = World(
            dt=DT,
            arm=slider(),
            q=[0.0005],
            v=[-0.2],
            spheres=[LinkMesh(1, tip())],
            materials={"s": film},
        )
        state = w.step()
        impulse = state["material.s.probe_impulses"][0]
        self.assertGreater(impulse[2], 0)
        self.assertAlmostEqual(0.1 * (state["arm.v"][0] + 0.2), impulse[2])
        np.testing.assert_allclose(film.mass @ state["material.s.velocity"], -impulse, atol=1e-12)

    def test_offset_free_tip_torque(self):
        body = Body.from_solid(0.1, [0.005, 0, 0.00051], Solid(tip()), friction=0)
        body.velocity[2] = -0.2
        film = sheet()
        w = World(dt=DT, gravity=ZERO, bodies=[body], materials={"s": film})
        out = w.step()
        j = out["material.s.body_impulses"][0]
        self.assertGreater(j[2], 0)
        np.testing.assert_allclose(
            np.cross([0.005, 0, 0.00051] - body.position, j),
            out["body.0.angular_momentum"],
            atol=1e-14,
        )
        np.testing.assert_allclose(film.mass @ out["material.s.velocity"], -j, atol=1e-12)

    def test_sliding_mesh_conserves_angular_momentum(self):
        film = sheet()
        body = Body.from_solid(0.1, [0.005, 0, 0.0005], Solid(tip()), friction=0.2)
        body.velocity[:] = [0.25, 0, -0.2]
        w = World(dt=DT, gravity=ZERO, bodies=[body], materials={"s": film})
        out = w.step()
        self.assertLess(out["material.s.body_impulses"][0, 0], -1e-6)
        angular = out["body.0.angular_momentum"] + np.cross(
            out["body.0.position"], body.mass * out["body.0.velocity"]
        )
        angular += film.mass @ np.cross(out["material.s.position"], out["material.s.velocity"])
        np.testing.assert_allclose(
            angular, np.cross(body.position, body.mass * body.velocity), atol=1e-12, rtol=0
        )

    def test_static_triangle_supports_block_from_either_winding(self):
        for face in [[0, 1, 2], [2, 1, 0]]:
            support = TriangleMesh([[-0.2, -0.2, 0], [0.2, -0.2, 0], [0, 0.2, 0]], [face])
            pad = block()
            pad.v[:, 2] = -0.1
            world = World(dt=DT, gravity=ZERO, scene=StaticScene([support]), materials={"s": pad})
            out = world.step()
            j = out["material.s.fixed_impulses"][0]
            self.assertLess(j[2], 0)
            self.assertGreaterEqual(out["material.s.position"][:, 2].min(), -1e-13)
            np.testing.assert_allclose(
                pad.mass @ (out["material.s.velocity"] - pad.v), -j, atol=1e-12
            )

    def test_open_triangle_attached_to_a_link(self):
        from robophysics.camera import Pinhole
        from robophysics.world_camera import WorldCamera

        film = sheet()
        mesh = TriangleMesh(
            [[-0.02, -0.01, 0], [0.02, -0.01, 0], [0, 0.02, 0]], [[0, 1, 2]], friction=0
        )
        w = World(
            dt=DT,
            arm=slider(),
            q=[0.0005],
            v=[-0.2],
            surface_tools=[(1, mesh)],
            materials={"film": film},
        )
        cam = WorldCamera(w, Pinhole(61, 61, [0, 0, 0.1], [0, 0, 0], up=[0, 1, 0], fovy=60))
        self.assertEqual(cam.render().instance[30, 30], cam.instance_id("tool.0"))
        start = w.state_dict()
        out = w.step()
        j = out["material.film.tool_impulses"][0]
        self.assertGreater(j[2], 0.0)
        self.assertAlmostEqual(j[2], 0.1 * (out["arm.v"][0] + 0.2))
        np.testing.assert_allclose(film.mass @ out["material.film.velocity"], -j, atol=1e-12)
        w.restore(start)
        np.testing.assert_array_equal(w.step()["material.film.tool_impulses"][0], j)
        with self.assertRaises(ValueError):
            World(
                dt=DT, arm=slider(), surface_tools=[(1, tip())], materials={"film": film}
            ).restore(start)

    def test_opening_in_moving_triangle_soup(self):
        # A tool made of two open blades should pass around the block.
        blade = np.array([[0.025, -0.03, 0], [0.055, -0.03, 0], [0.03, 0.03, 0]])
        mesh = TriangleMesh(np.vstack((blade, -blade)), [[0, 1, 2], [3, 4, 5]])
        pad = block()
        w = World(
            dt=DT,
            arm=slider(),
            q=[0.04],
            v=[-0.2],
            surface_tools=[(1, mesh)],
            materials={"pad": pad},
        )
        out = w.step(steps=3)
        self.assertAlmostEqual(out["arm.v"][0], -0.2)
        np.testing.assert_array_equal(out["material.pad.tool_impulses"], 0.0)
        np.testing.assert_allclose(out["material.pad.position"], pad.x, atol=1e-12)
        cover = TriangleMesh([[-0.1, -0.1, 0], [0.1, -0.1, 0], [0, 0.1, 0]], [[2, 1, 0]])
        w = World(
            dt=DT,
            arm=slider(),
            q=[0.04],
            v=[-0.2],
            surface_tools=[(1, mesh), (1, cover)],
            materials={"pad": pad},
        )
        out = w.step()
        loads = out["material.pad.tool_impulses"]
        np.testing.assert_array_equal(loads[0], 0.0)
        self.assertGreater(loads[1, 2], 0.0)
        np.testing.assert_allclose(pad.mass @ out["material.pad.velocity"], -loads[1], atol=1e-11)

    def test_surface_tool_requires_link_and_deformable(self):
        for options in (
            {"arm": slider()},
            {"materials": {"pad": block()}},
            {"arm": slider(), "materials": {"pad": block()}, "surface_tools": [(2, tip())]},
        ):
            options.setdefault("surface_tools", [(1, tip())])
            with self.assertRaisesRegex(ValueError, "Surface tools"):
                World(dt=DT, **options)

    def test_rotating_open_tool_tracks_travel_and_torque(self):
        arm = slider()._replace(
            slide=np.array([False]), axis=np.array([[0.0, 1.0, 0.0]]), armature=np.array([0.01])
        )
        mesh = TriangleMesh(
            [[0.01, 0, 0.0005], [0.04, -0.01, 0.01], [0.04, 0.01, 0.01]], [[0, 1, 2]], friction=0
        )
        w = World(dt=DT, arm=arm, v=[1.0], surface_tools=[(1, mesh)], materials={"film": sheet()})
        start = w.state_dict()
        out = w.step()
        j = out["material.film.tool_impulses"][0]
        self.assertGreater(j[2], 0.0)
        self.assertAlmostEqual(
            0.01 * (out["arm.v"][0] - 1), np.cross(mesh.vertices[0], j)[1], places=12
        )
        w.restore(start)
        _, count = w.step_adaptive(max_travel=0.03 * DT)
        self.assertEqual(count, 2)
