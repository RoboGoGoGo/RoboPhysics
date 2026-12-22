import numpy as np

from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene
from robophysics.world import World


def test_sweep():
    scene = StaticScene(
        [Fixed([2, 0, 0], radius=0.1), Fixed([0, 0, 0], half_extents=[0.01, 0.2, 0.2])]
    )
    assert scene.sweep_sphere([-0.5, 0.28, 0.28], 0.1, [1.0, 0, 0]) is None
    t, i, n = scene.sweep_sphere([-0.5, 0.26, 0], 0.1, [1.0, 0, 0])
    assert i == 1
    np.testing.assert_allclose([t, *n], [0.41, -0.8, 0.6, 0], atol=1e-10)
    t, i, n = scene.sweep_sphere([1, 0, 0], 0.1, [2, 0, 0])
    assert i == 0
    np.testing.assert_allclose(t, 0.4)
    b = Body(1, [-0.5, 0.28, 0.28], radius=0.1, friction=0)
    b.velocity[0] = 100
    w = World(dt=0.01, bodies=[b], gravity=[0, 0, 0], scene=scene, continuous=True)
    x = w.step()
    np.testing.assert_allclose(x["body.0.position"], [0.5, 0.28, 0.28])


def batch_check(device):
    from robophysics.world_batch import WorldBatch

    b = Body(1, [-0.5, 0.26, 0], radius=0.1, friction=0)
    b.velocity[0] = 100
    for shape in [Fixed([0, 0, 0], half_extents=[0.01, 0.2, 0.2]), Fixed([0, 0.2, 0], radius=0.01)]:
        world = World(
            dt=0.01,
            bodies=[b],
            gravity=[0, 0, 0],
            scene=StaticScene([shape]),
            continuous=True,
            iterations=2,
        )
        batch = WorldBatch(world, 2, device=device)
        if device == "cuda":
            batch.capture()
        batch.step()
        state = world.step()
        assert state["body.0.velocity"][1] > 0
        np.testing.assert_allclose(
            batch.state_dict()[0]["state"]["body.0.velocity"], state["body.0.velocity"], atol=1e-10
        )


def test_batch():
    batch_check("cpu")


def test_cuda():
    import unittest

    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("requires torch") from None
    if not torch.cuda.is_available():
        raise unittest.SkipTest("requires CUDA")
    batch_check("cuda")


def _check_impact(world, expected, device):
    from robophysics.world_batch import WorldBatch

    batch = WorldBatch(world, 3, device=device, fused=device == "cuda")
    if device == "cuda":
        batch.capture()
    batch.step()
    state = world.step()
    for i, (position, velocity) in enumerate(expected):
        for key, value in (("position", position), ("velocity", velocity)):
            name = f"body.{i}.{key}"
            np.testing.assert_allclose(state[name], value, atol=1e-10)
            for lane in batch.state_dict():
                np.testing.assert_allclose(lane["state"][name], value, atol=1e-10)


def impacts(device):
    from robophysics.surfaces import ContactPair, pair_key

    # A ball crosses 40 cm in 4 ms and rebounds from a 2 mm plate.
    for restitution in (0.0, 0.5, 1.0):
        ball = Body(1, [-0.5, 0, 0], radius=0.1)
        ball.velocity[0] = 100
        w = World(
            dt=0.01,
            bodies=[ball],
            gravity=[0, 0, 0],
            continuous=True,
            iterations=3,
            scene=StaticScene([Fixed([0.001, 0, 0], half_extents=[0.001, 0.2, 0.2])]),
            surfaces={pair_key("fixed.0", "body.0"): ContactPair(0.5, restitution=restitution)},
        )
        _check_impact(w, [([-0.1 - 0.6 * restitution, 0, 0], [-100 * restitution, 0, 0])], device)
        np.testing.assert_allclose(w.contacts[0].point, 0, atol=1e-12)
    # Equal masses exchange velocities halfway through the interval.
    first = Body(1, [-0.4, 0, 0], radius=0.1)
    second = Body(1, [0.4, 0, 0], radius=0.1)
    first.velocity[0], second.velocity[0] = 80, -40
    w = World(
        dt=0.01,
        bodies=[first, second],
        gravity=[0, 0, 0],
        continuous=True,
        iterations=3,
        surfaces={pair_key("body.0", "body.1"): ContactPair(0, restitution=1)},
    )
    _check_impact(w, [([-0.2, 0, 0], [-40, 0, 0]), ([0.6, 0, 0], [80, 0, 0])], device)
    np.testing.assert_allclose(w.contacts[0].point, [0.1, 0, 0], atol=1e-12)

    # The same graph must handle a miss, a full rebound and an end-of-step hit.
    from robophysics.world_batch import WorldBatch

    ball = Body(1, [0, 0, 0.6], radius=0.1, friction=0)
    ball.velocity[:] = [2, 0, -100]
    floor = World(
        dt=0.01,
        bodies=[ball],
        floor=0,
        gravity=[0, 0, 0],
        continuous=True,
        surfaces={pair_key("body.0", "floor"): ContactPair(0, restitution=1)},
    )
    batch = WorldBatch(floor, 3, device=device, fused=device == "cuda")
    if device == "cuda":
        batch.capture()
    states = batch.state_dict()
    for lane, height in zip(states, (2.1, 0.6, 1.1), strict=True):
        lane["state"]["body.0.position"][2] = height
    batch.restore(states)
    batch.step()
    for lane, height, speed in zip(
        batch.state_dict(), (1.1, 0.6, 0.1), (-100, 100, 100), strict=True
    ):
        np.testing.assert_allclose(lane["state"]["body.0.position"], [0.02, 0, height], atol=1e-12)
        np.testing.assert_allclose(lane["state"]["body.0.velocity"], [2, 0, speed], atol=1e-12)


def test_impact_flight():
    impacts("cpu")


def test_impact_flight_cuda():
    import pytest

    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    impacts("cuda")
