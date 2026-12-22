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
