"""CUDA contact islands must preserve the coupled rigid response and batch semantics."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.validation.dense import grippers
from robophysics import World
from robophysics.rigid import Body
from robophysics.world_batch import BatchFailure, WorldBatch


@pytest.fixture
def cuda():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch


def test_capacity_validation():
    with pytest.raises(ValueError, match="contact_capacity"):
        WorldBatch(World(**grippers(2)), 2, contact_capacity=4)
    with pytest.raises(ValueError, match="contact_capacity"):
        WorldBatch(World(**grippers(2)), 2, device="cuda", contact_capacity=True)


def compare(batch, ref, atol=1e-11):
    state = batch.observe()
    for key, expected in ref.observe().items():
        np.testing.assert_allclose(state[key].cpu(), expected, atol=atol, rtol=1e-10, err_msg=key)
    for a, b in zip(batch.contacts, ref.contacts, strict=True):
        assert (a.receiver, a.other) == (b.receiver, b.other)
        for field in ("point", "normal", "impulse"):
            np.testing.assert_allclose(
                getattr(a, field).cpu(), getattr(b, field), atol=atol, rtol=1e-10
            )


def test_gripper_islands_and_warm_replay(cuda):
    model = grippers(8)
    world = World(**model, warm_start=True)
    batch = WorldBatch(world, 3, device="cuda", contact_capacity=16)
    actions = {"arm.effort": np.tile([3.0, -3.0], 8)}
    options = {"max_contact_error": 1e-5, "max_iterations": 128}
    state, report = batch.step_adaptive(actions, **options)
    reference, _ = world.step_adaptive(actions, **options)
    assert report.contact_count.tolist() == [16] * 3
    assert report.contact_islands.tolist() == [8] * 3
    assert report.contact_row_updates.tolist() == [world.diagnostics().contact_row_updates] * 3
    assert report.contact_row_updates[0] < report.solver_iterations * 16 / 2
    for key, value in reference.items():
        np.testing.assert_allclose(state[key][0].cpu(), value, atol=1e-12)
    saved = batch.state_dict()
    batch.capture()
    assert batch.state_dict() == saved
    batch.step(steps=2)
    after = batch.state_dict()
    batch.restore(saved)
    batch.step(steps=2)
    assert batch.state_dict() == after
    # Two fixed passes per tick can leave more drift than the next
    # adaptive step can correct at the original timestep.
    batch.reset([1])
    before = batch.state_dict()
    with pytest.raises(BatchFailure, match="contact_error") as failure:
        batch.step_adaptive(actions, **options)
    assert failure.value.lanes == (0, 2)
    assert before == batch.state_dict()
    batch.restore(saved)
    batch.reset([1])
    _, report = batch.step_adaptive(actions, **options)
    assert report.warm_starts.tolist() == [16, 0, 16]


def test_connected_chain_and_idle_joints(cuda):
    # Six grippers holding touching spheres form a single 48-coordinate
    # component. Moving a sphere out of the chain must split only that lane.
    model = grippers(6)
    for i, b in enumerate(model["bodies"]):
        b.position[1] = 0.04 * i
    model["spheres"] = [
        replace(p, center=(0.0, 0.04 * (i // 2), 0.0)) for i, p in enumerate(model["spheres"])
    ]
    model["bodies"][0].velocity[1] = 0.15
    model["iterations"] = 12
    w = World(**model)
    options = {"body_density": [1.0, 1.2], "link_density": [1.0, 0.7], "friction_scale": [1.0, 0.8]}
    ref = WorldBatch(w, 2, **options)
    b = WorldBatch(w, 2, device="cuda", contact_capacity=17, **options)
    start = ref.state_dict()
    start[1]["state"]["body.2.position"][2] = 1.0
    for group in (ref, b):
        group.restore(start)
    cmd = {"arm.effort": np.tile([3.0, -3.0], 6)}
    ref.step(cmd)
    _, report = b.step_adaptive(cmd, max_contact_error=1.0, max_iterations=12)
    assert report.contact_islands.tolist() == [1, 2]
    assert report.contact_count.tolist() == [17, 13]
    compare(b, ref)


def test_overflow_rolls_back_contacts_and_cache(cuda):
    w = World(**grippers(2), warm_start=True)
    b = WorldBatch(w, 2, device="cuda", contact_capacity=3)
    start = b.state_dict()
    for lane in start:
        lane["state"]["body.1.position"][2] = 0.1
    b.restore(start)
    b.capture()
    b.step({"arm.effort": [3.0, -3.0, 0, 0]})
    saved = b.state_dict()
    last = b.contacts
    # A fast downward sweep in lane 1 brings both jaws into range.
    forces = np.zeros((2, 2, 3))
    forces[1, 1, 2] = -30000.0
    with pytest.raises(BatchFailure, match="contact_capacity=3") as failure:
        b.step({"forces": forces})
    assert failure.value.lanes == (1,)
    assert b.state_dict() == saved
    for old, new in zip(last, b.contacts, strict=True):
        cuda.testing.assert_close(old.impulse, new.impulse)


def test_mobile_robots_and_probe_contacts(cuda):
    from test_team import collision

    team, _ = collision()
    world = World(dt=0.001, **team.world_options(), iterations=8)
    ref = WorldBatch(world, 2)
    b = WorldBatch(world, 2, device="cuda", contact_capacity=1)
    ref.step()
    b.step()
    compare(b, ref)


def test_floor_and_moving_sphere(cuda):
    model = grippers(2)
    model["floor"] = -0.02
    model["bodies"].append(Body(0.1, [1, 0, 0.001], radius=0.02))
    model["bodies"][-1].velocity[:] = [0.1, 0.2, -2.0]
    w = World(**model)
    b = WorldBatch(w, 2, device="cuda", contact_capacity=7)
    ref = WorldBatch(w, 2)
    b.step()
    ref.step()
    compare(b, ref)


def test_hinge_contact_and_unbounded_free_motion(cuda):
    from robophysics.scene import Fixed, StaticScene

    model = grippers(2)
    del model["limits"]
    del model["frictionloss"]
    arm = model["arm"]
    arm.slide[0] = False
    arm.axis[0] = [0.0, 0.0, 1.0]
    arm.armature[0] = 0.005
    model["spheres"][0] = replace(model["spheres"][0], center=(-0.025, 0.2, 0))
    model["q"][0] = 0.0
    model["bodies"][0].position[1] = 0.2
    model["bodies"][0].velocity[0] = -0.25
    model["scene"] = StaticScene([Fixed([0.055, 1.0, 0.0], radius=0.025)])
    world = World(**model)
    ref = WorldBatch(world, 3)
    batch = WorldBatch(world, 3, device="cuda", contact_capacity=5)
    actions = {"arm.effort": [0, 0, 1.0, -1.0]}
    for _ in range(3):
        ref.step(actions)
        batch.step(actions)
        compare(batch, ref)
    assert abs(float(batch.observe()["arm.v"][0, 0])) > 0.01


def test_level_tree_mixed_links(cuda):
    from robophysics.arm import Arm
    from robophysics.contact import Sphere

    # Two hinge/slider chains, a welded tip and a separate hinge. Joint
    # indices cross between trees and do not follow the parent order.
    rng = np.random.default_rng(392)
    arm = Arm(
        parent=np.array([0, 0, 0, 1, 2, 3, 0]),
        joint=np.array([-1, 2, 4, 0, 1, -1, 3]),
        offset=rng.uniform(-0.2, 0.2, (7, 3)),
        rotation=np.tile(np.eye(3), (7, 1, 1)),
        axis=np.eye(3)[[0, 1, 2, 1, 0]],
        com=rng.uniform(-0.06, 0.06, (7, 3)),
        inertia=np.tile(np.diag([0.001, 0.002, 0.002]), (7, 1, 1)),
        mass=np.r_[0.0, rng.uniform(0.1, 0.7, 6)],
        armature=np.full(5, 0.002),
        damping=np.full(5, 0.03),
        gravity=np.array([0.0, 0.0, -9.81]),
        slide=np.array([True, False, False, False, True]),
    )
    world = World(
        dt=0.001,
        arm=arm,
        spheres=[Sphere(i, (0.02, 0.04, 0), 0.015) for i in (4, 5, 6)],
        q=rng.uniform(-0.3, 0.3, 5),
        v=rng.uniform(-1, 1, 5),
        speed_limits=np.full(5, 5.0),
        floor=-1.0,
        frictionloss=np.full(5, 0.01),
        iterations=4,
    )
    dynamics = {"link_density": rng.uniform(0.8, 1.2, (3, 6))}
    ref = WorldBatch(world, 3, **dynamics)
    gpu = WorldBatch(world, 3, device="cuda", contact_capacity=3, **dynamics)
    gpu.capture()
    for _ in range(3):
        action = {"arm.effort": rng.uniform(-0.1, 0.1, (3, 5))}
        ref.step(action)
        gpu.step(action)
        compare(gpu, ref)
