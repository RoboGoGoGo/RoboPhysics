import unittest
from xml.etree import ElementTree

import numpy as np

from robophysics.surfaces import ContactPair, pair_key
from robophysics.team import Mount, Team
from robophysics.urdf import load_urdf
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def collision(collide=True):
    r = load_urdf(
        ElementTree.fromstring("""<robot name="ball"><link name="hull">
    <inertial><mass value="1"/><inertia ixx=".004" iyy=".004" izz=".004" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius=".1"/></geometry></collision></link></robot>"""),
        base_speed=(5, 10),
        gravity=(0, 0, 0),
    )
    team = Team(
        {k: Mount(r, (x * 0.1, 0, 0), v=(-x, 0, 0, 0, 0, 0)) for k, x in [("a", -1), ("b", 1)]},
        collide=collide,
    )
    return team, World(
        dt=0.001,
        **team.world_options(),
        surfaces={pair_key("probe.0", "probe.1"): ContactPair(0, restitution=0.6)},
    )


class TeamTests(unittest.TestCase):
    def test_momentum(self):
        for enabled, speed in [(True, -0.6), (False, 1.0)]:
            team, w = collision(enabled)
            batch = WorldBatch(w, 2)
            for v in [w.step()["arm.v"], batch.step()["arm.v"]]:
                parts = team.split(v)
                np.testing.assert_allclose(parts["a"][..., 0], speed, atol=1e-8)
                np.testing.assert_allclose(parts["a"] + parts["b"], 0, atol=1e-10)
                np.testing.assert_array_equal(team.pack(**parts), v)
                with self.assertRaises(ValueError):
                    team.pack(a=parts["a"])


def test_swept_group_order():
    from robophysics.contact import Sphere, _inverse_blocks
    from robophysics.rigid import LinkPairs

    rng = np.random.default_rng(40)
    probes = [Sphere(i, (0, 0, 0), 0.05) for i in range(100)]
    grouped = LinkPairs(probes, [(0, 1), (7, 9)], groups=np.arange(100) // 5)
    dense = LinkPairs(probes, grouped.indices)
    points = rng.normal(size=(100, 3))
    velocities = rng.normal(size=(100, 3)) * 10.0
    radii = rng.uniform(0.01, 0.2, 100)
    args = (points, velocities, radii, 0.02)
    assert grouped.candidates(*args) == dense.candidates(*args)
    mass = np.kron(np.eye(7), np.eye(9) + np.ones((9, 9)))
    mass[5, 11] = mass[11, 5] = 1.0e-13
    inv, blocks = _inverse_blocks(mass)
    assert len(blocks) == 6
    np.testing.assert_allclose(inv, np.linalg.inv(mass), atol=1.0e-15)
