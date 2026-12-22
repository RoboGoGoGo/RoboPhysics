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
