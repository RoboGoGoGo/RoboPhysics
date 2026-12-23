"""Warm contact state remains local to each CPU and CUDA batch lane."""

import json

import numpy as np
import pytest

from robophysics import World
from robophysics.rigid import Body
from robophysics.world_batch import BatchFailure, WorldBatch


@pytest.fixture(params=[("cpu", False), ("cuda", False), ("cuda", True)])
def backend(request):
    device, fused = request.param
    if device == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    return {"device": device, "fused": fused}


def stack(warm=True):
    blocks = [Body(0.2, [0, 0, 0.025 + 0.05 * i], radius=0.025) for i in range(4)]
    return World(dt=0.002, bodies=blocks, floor=0, iterations=4, warm_start=warm)


def test_lane_history(backend):
    options = {"max_contact_error": 1e-4, "max_iterations": 128}
    world = stack()
    batch = WorldBatch(world, 3, **backend)
    _, first = batch.step_adaptive(**options)
    assert first.solver_iterations == 32
    assert first.warm_starts.tolist() == [0] * 3
    saved = json.loads(json.dumps(batch.state_dict()))
    if backend["device"] == "cuda":
        batch.capture()
    assert saved == batch.state_dict()
    _, second = batch.step_adaptive(**options)
    assert second.solver_iterations == 4
    assert second.warm_starts.tolist() == [4] * 3
    expected = batch.state_dict()
    world.restore(saved[0])
    world.step_adaptive(**options)
    for key, v in world.observe().items():
        np.testing.assert_allclose(expected[0]["state"][key], v, atol=1e-12)
    batch.restore(saved)
    batch.step_adaptive(**options)
    assert batch.state_dict() == expected
    batch.reset([1])
    before = batch.state_dict()
    with pytest.raises(BatchFailure) as exc:
        batch.step_adaptive(max_contact_error=1e-4, max_iterations=4)
    assert exc.value.lanes == (1,)
    assert batch.state_dict() == before
    _, report = batch.step_adaptive(**options)
    assert report.warm_starts.tolist() == [4, 0, 4]
    batch.restore(saved)
    batch.step(steps=3)
    after = batch.state_dict()
    batch.restore(saved)
    batch.step(steps=3)
    assert batch.state_dict() == after
    saved[2]["warm_start"]["contacts"][0]["normal"] = [0, 0, 0]
    with pytest.raises(ValueError):
        batch.restore(saved)
    assert batch.state_dict() == after


def test_multipoint_checkpoint_and_separation(backend):
    block = Body(0.2, [0, 0, 0.025], half_extents=[0.04, 0.04, 0.025])
    world = World(dt=0.002, bodies=[block], floor=0, iterations=8, warm_start=True)
    world.step()
    batch = WorldBatch(world, 2, **backend)
    snapshots = batch.state_dict()
    assert len(snapshots[0]["warm_start"]["contacts"]) == 4
    snapshots[0]["warm_start"]["contacts"].reverse()
    snapshots[1]["state"]["body.0.position"][2] += 0.1
    batch.restore(snapshots)
    _, report = batch.step_adaptive(max_contact_error=1e-4, max_iterations=64)
    assert report.warm_starts.tolist() == [4, 0]
    assert batch.state_dict()[1]["warm_start"]["contacts"] == []
    batch.reset()
    _, report = batch.step_adaptive(max_contact_error=1e-4, max_iterations=64)
    assert report.warm_starts.tolist() == [4, 4]


def test_gripper_continues_scalar_loads(backend):
    from test_rigid import jaws

    from robophysics.contact import Sphere

    pads = [Sphere(link, (0, 0, 0), 0.005) for link in (1, 2)]
    world = World(
        dt=0.001,
        arm=jaws()._replace(gravity=np.zeros(3)),
        q=[-0.025, 0.025],
        bodies=[Body(0.2, [0, 0, 0], radius=0.02)],
        spheres=pads,
        iterations=8,
        warm_start=True,
    )
    world.step({"arm.effort": [4, -4]})
    batch = WorldBatch(world, 2, **backend)
    state, report = batch.step_adaptive(max_contact_error=1e-5, max_iterations=64)
    assert report.warm_starts.tolist() == [2, 2]
    expected, _ = world.step_adaptive(max_contact_error=1e-5, max_iterations=64)
    for key in ("arm.q", "arm.v", "body.0.velocity"):
        np.testing.assert_allclose(batch._host(state[key][0]), expected[key], atol=1e-12)
    world.restore(batch.state_dict()[1])
    world.step()
    batch.step()
    np.testing.assert_allclose(
        world.observe()["arm.v"], batch.state_dict()[1]["state"]["arm.v"], atol=1e-12
    )
