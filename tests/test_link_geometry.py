import numpy as np
from test_urdf import MODEL, read

from robophysics.link_geometry import LinkMesh, round_link
from robophysics.scene import Fixed, StaticScene
from robophysics.world import World


def test_mesh():
    mesh = round_link(0.04, 0.08, sides=8)
    model = read(
        MODEL.replace('<sphere radius=".05"/>', '<mesh filename="tip" scale="1 1 .5"/>'),
        meshes={"tip": mesh},
    )
    assert isinstance(model.spheres[0], LinkMesh)
    scene = StaticScene([Fixed([1, 0, -0.09], half_extents=[0.2, 0.2, 0.05])])
    w = World(dt=0.001, scene=scene, **model.world_options())
    state = w.step()
    assert w.contacts
    np.testing.assert_allclose(state["arm.v"], 0, atol=1e-9)
    w.restore(w.state_dict())
    tip = read(
        MODEL.replace('<sphere radius=".05"/>', '<capsule radius=".04" length=".08"/>'),
        round_sides=8,
    )
    q, v, hits = tip.step([0], [0], [0], 0.001, floor=-0.08)
    assert hits
    np.testing.assert_allclose(v, 0, atol=1e-9)
