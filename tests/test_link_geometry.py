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


def mesh_lanes(device):
    from robophysics.rigid import Body
    from robophysics.solid import Solid
    from robophysics.world_batch import WorldBatch

    mesh = round_link(0.04, 0.08, capsule=False, sides=8)
    b = Body(0.2, [0, 0, 0.04], solid=Solid(mesh))
    sphere = Body(0.1, [0, 0, 0.1], radius=0.02)
    scene = StaticScene([Fixed([0, 0, -0.01], half_extents=[0.3, 0.3, 0.01])])
    w = World(dt=0.001, scene=scene, bodies=[b, sphere], iterations=12)
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    batch.step(steps=3)
    for i, body in enumerate((b, sphere)):
        np.testing.assert_allclose(
            batch.state_dict()[0]["state"][f"body.{i}.position"], body.position, atol=1e-8
        )
    tip = read(
        MODEL.replace('<sphere radius=".05"/>', '<mesh filename="tip"/>'), meshes={"tip": mesh}
    )
    w = World(dt=0.001, **tip.world_options(), bodies=[Body(0.1, [1, 0, 0.06], radius=0.02)])
    batch = WorldBatch(w, 2, device=device)
    batch.step(steps=2)
    expected = w.step(steps=2)
    np.testing.assert_allclose(
        batch.state_dict()[0]["state"]["arm.v"], expected["arm.v"], atol=1e-8
    )


def test_mesh_lanes():
    mesh_lanes("cpu")


def test_cuda():
    import unittest

    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("requires torch") from None
    if not torch.cuda.is_available():
        raise unittest.SkipTest("requires CUDA")
    mesh_lanes("cuda")
    capsule_lanes("cuda")
    surface_lanes("cuda")


def capsule_lanes(device):
    from test_rigid import jaws

    from robophysics.link_geometry import LinkCapsule
    from robophysics.rigid import Body, LinkPairs
    from robophysics.world_batch import WorldBatch

    theta = np.pi / 8
    n = np.array([np.cos(theta), np.sin(theta), 0])
    pads = [
        LinkCapsule(i, origin=sign * 0.01 * n, length=0.04, cap_radius=0.01, sides=8)
        for i, sign in [(1, -1), (2, 1)]
    ]
    w = World(dt=0.001, arm=jaws(), spheres=pads, link_pairs=LinkPairs(pads, [(0, 1)]))
    for model in (
        w,
        World(dt=0.001, arm=jaws(), spheres=pads[:1], bodies=[Body(0.1, 0.01 * n, radius=0.01)]),
        World(
            dt=0.001,
            arm=jaws(),
            spheres=[LinkCapsule(1, origin=[-0.02, 0, 0], length=0.04, cap_radius=0.01, sides=8)],
            scene=StaticScene([Fixed([0, 0, 0], half_extents=[0.01, 0.02, 0.03])]),
        ),
    ):
        batch = WorldBatch(model, 2, device=device)
        action = {"arm.effort": [1, -1]}
        expected = model.step(action)
        assert model.contacts
        batch.step(action)
        np.testing.assert_allclose(
            batch.state_dict()[0]["state"]["arm.v"], expected["arm.v"], atol=1.0e-9
        )
    np.testing.assert_allclose(w.observe()["arm.v"], 0, atol=1e-10)


def test_capsule():
    capsule_lanes("cpu")


def surface_lanes(device):
    from robophysics.mesh import TriangleMesh
    from robophysics.rigid import Body
    from robophysics.world_batch import WorldBatch

    scene = StaticScene(
        [TriangleMesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])]
    )
    b = Body(1, [0, 0, 0.51], radius=0.01)
    b.velocity[2] = -100.0
    w = World(dt=0.01, bodies=[b], gravity=[0, 0, 0], scene=scene, continuous=True, iterations=4)
    batch = WorldBatch(w, 2, device=device)
    if device == "cuda":
        batch.capture()
    states = batch.state_dict()
    states[1]["state"]["body.0.position"] = [1.007, 1.009, 0.51]
    batch.restore(states)
    batch.step()
    expected = w.step()
    a, b = batch.state_dict()
    np.testing.assert_allclose(
        a["state"]["body.0.position"], expected["body.0.position"], atol=1.0e-10
    )
    assert b["state"]["body.0.position"][2] < 0
    box = Body(0.2, [0, 0, 0.1], half_extents=[0.08, 0.08, 0.1])
    batch = WorldBatch(World(dt=0.001, bodies=[box], scene=scene), 2, device=device)
    batch.step(steps=4)
    np.testing.assert_allclose(
        batch.state_dict()[0]["state"]["body.0.position"], box.position, atol=1.0e-8
    )


def test_facets():
    surface_lanes("cpu")
