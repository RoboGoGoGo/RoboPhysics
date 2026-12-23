import numpy as np
import pytest

from robophysics.rigid import Body, step_bodies
from robophysics.scene import Fixed, StaticScene
from robophysics.sensors import contact_events
from robophysics.surfaces import ContactPair, pair_key
from robophysics.world import World

ZERO = (0, 0, 0)


def channel(limit, dt=0.05):
    ball = Body(1, ZERO, radius=0.05)
    ball.velocity[0] = 20
    walls = StaticScene(
        [Fixed([sign * 0.31, 0, 0], half_extents=(0.01, 0.2, 0.2)) for sign in (-1, 1)]
    )
    surfaces = {pair_key("body.0", f"fixed.{i}"): ContactPair(0, restitution=1) for i in range(2)}
    return World(
        dt=dt, gravity=ZERO, bodies=[ball], scene=walls, surfaces=surfaces, max_impacts=limit
    )


def test_repeated_bounce_and_timestamps():
    world = channel(2)
    state = world.step(steps=8)
    np.testing.assert_allclose(state["body.0.position"], ZERO, atol=1e-12)
    np.testing.assert_allclose(state["body.0.velocity"], [20, 0, 0], atol=1e-12)
    events = contact_events(world)
    assert [h["other"] for h in events] == ["fixed.1", "fixed.0"]
    np.testing.assert_allclose([h["time_s"] for h in events], [0.3625, 0.3875], atol=1e-12)
    np.testing.assert_allclose([h["impulse_Ns"][0] for h in events], [-40, 40])


def test_budget_and_distance_retry():
    world = channel(1)
    saved = world.state_dict()
    with pytest.raises(FloatingPointError, match="budget"):
        world.step()
    assert world.state_dict() == saved and not world.contacts
    state, n = world.step_adaptive(max_substeps=2)
    assert n == 2 and world.time == 0.05
    np.testing.assert_allclose(state["body.0.position"], ZERO, atol=1e-12)
    np.testing.assert_allclose([e["time_s"] for e in contact_events(world)], [0.0125, 0.0375])
    # The center returns to its start, but travelled a full metre.
    world = channel(4)
    _, n = world.step_adaptive(max_travel=0.26)
    assert n == 4 and len(world.contacts) == 2


def test_cradle_transfers_impulse_and_rolls_back():
    bodies = [Body(1, [x, 0, 0], radius=0.05) for x in (-0.2, 0, 0.1, 0.2)]
    bodies[0].velocity[0] = 2
    surfaces = {
        pair_key(f"body.{i}", f"body.{i + 1}"): ContactPair(0, restitution=1) for i in range(3)
    }
    with pytest.raises(FloatingPointError, match="budget"):
        step_bodies(bodies, 0.1, gravity=ZERO, surfaces=surfaces, max_impacts=2)
    assert bodies[0].position[0] == -0.2 and bodies[0].velocity[0] == 2
    hits = step_bodies(bodies, 0.1, gravity=ZERO, surfaces=surfaces, max_impacts=3)
    np.testing.assert_allclose([h.time_offset for h in hits], 0.05)
    np.testing.assert_allclose([b.velocity[0] for b in bodies], [0, 0, 0, 2], atol=1e-12)
    np.testing.assert_allclose([b.position[0] for b in bodies], [-0.1, 0, 0.1, 0.3], atol=1e-12)


def test_oblique_floor_hit_splits_spin_and_travel():
    ball = Body(1, [0, 0, 0.2], radius=0.1, friction=1)
    ball.velocity[:] = [1, 0, -2]
    hits = step_bodies([ball], 0.1, gravity=ZERO, floor=0, max_impacts=4)
    assert len(hits) == 1
    np.testing.assert_allclose(ball.velocity, [5 / 7, 0, 0], atol=1e-12)
    np.testing.assert_allclose(ball.position, [0.05 * (1 + 5 / 7), 0, 0.1], atol=1e-12)
    np.testing.assert_allclose(ball.rotation[0, 2], np.sin(0.05 * 5 / 0.7), atol=1e-12)


def test_invalid_event_world():
    with pytest.raises(ValueError, match="free spheres"):
        World(dt=0.01, bodies=[Body(1, ZERO, half_extents=(1, 1, 1))], max_impacts=2)
    for bad in [0, 1.2, True]:
        with pytest.raises(ValueError):
            channel(bad)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def test_batch_channel(device):
    from robophysics.world_batch import BatchFailure, WorldBatch

    b = WorldBatch(channel(2), 3, device=device)
    states = b.state_dict()
    states[1]["state"]["body.0.velocity"][0] = -20
    states[2]["state"]["body.0.velocity"][0] = 0
    b.restore(states)
    if device == "cuda":
        b.capture()
    log = []
    b.step(steps=2, contact_log=log)
    for tick, frame in enumerate(log):
        assert frame[2] == []
        for lane in (0, 1):
            assert [e["other"] for e in frame[lane]] == [f"fixed.{1 - lane}", f"fixed.{lane}"]
            np.testing.assert_allclose(
                [e["time_s"] for e in frame[lane]],
                np.array([0.0125, 0.0375]) + tick * 0.05,
                atol=1e-12,
            )
    before = b.state_dict()
    events = contact_events(b, lane=1)
    with pytest.raises(BatchFailure, match="lane 1 exceeded max_impacts=2") as exc:
        b.step({"forces": [[[0, 0, 0]], [[-1000, 0, 0]], [[0, 0, 0]]]}, contact_log=log)
    assert exc.value.lanes == (1,)
    assert b.state_dict() == before and contact_events(b, lane=1) == events and len(log) == 2
    with pytest.raises(ValueError):
        b.step_adaptive(max_contact_error=1e-4, max_iterations=128)
    b.reset([1])
    assert not contact_events(b, lane=1)
    assert len(contact_events(b, lane=0)) == 2


def test_batch_sphere_transfer_and_spin(device):
    from robophysics.world_batch import WorldBatch

    bodies = [Body(1, [x, 0, 0], radius=0.05) for x in (-0.2, 0, 0.1, 0.2)]
    bodies[0].velocity[0] = 2
    surfaces = {
        pair_key(f"body.{i}", f"body.{i + 1}"): ContactPair(0, restitution=1) for i in range(3)
    }
    ball = Body(1, [0, 0, 0.2], radius=0.1, friction=1)
    ball.velocity[:] = [1, 0, -2]
    for world in (
        World(dt=0.1, bodies=bodies, gravity=ZERO, surfaces=surfaces, max_impacts=3),
        World(dt=0.1, bodies=[ball], gravity=ZERO, floor=0, max_impacts=2),
        World(
            dt=0.1,
            bodies=[ball],
            gravity=ZERO,
            scene=StaticScene([Fixed([0.05, 0, -0.1], radius=0.1)]),
            max_impacts=2,
        ),
    ):
        batch = WorldBatch(
            world,
            2,
            device=device,
            body_density=[[1] * len(world._bodies), [2] * len(world._bodies)],
        )
        batch.step()
        expected = world.step()
        for key, value in batch.state_dict()[0]["state"].items():
            np.testing.assert_allclose(value, expected[key], atol=1e-12)
        events = contact_events(batch, lane=0)
        reference = contact_events(world)
        assert len(events) == len(reference) > 0
        for hit, target in zip(events, reference, strict=True):
            for key in ("impulse_Ns", "time_s", "point_m", "normal"):
                np.testing.assert_allclose(hit[key], target[key], atol=1e-12)
        for original, heavy in zip(events, contact_events(batch, lane=1), strict=True):
            np.testing.assert_allclose(
                heavy["impulse_Ns"], 2 * np.array(original["impulse_Ns"]), atol=1e-12
            )


def test_randomized_channel_parity(device):
    from robophysics.world_batch import WorldBatch

    rng = np.random.default_rng(157)
    w = channel(12)
    b = WorldBatch(w, 128, device=device)
    snapshots = b.state_dict()
    for saved in snapshots:
        saved["state"]["body.0.position"] = rng.uniform(
            [-0.24, -0.17, -0.17], [0.24, 0.17, 0.17]
        ).tolist()
        saved["state"]["body.0.velocity"] = rng.uniform([-90, -4, -4], [90, 4, 4]).tolist()
    b.restore(snapshots)
    b.step()
    counts = np.sum([b._host((r.impulse != 0).any(-1)) for r in b.contacts], axis=0)
    for lane, data in enumerate(b.state_dict()):
        w.restore(snapshots[lane])
        reference = w.step()
        assert len(w.contacts) == counts[lane]
        for key in ("body.0.velocity", "body.0.position"):
            np.testing.assert_allclose(data["state"][key], reference[key], rtol=1e-9, atol=1e-9)
