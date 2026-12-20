import json
import unittest
from importlib.util import find_spec

import numpy as np

from robophysics.fixture import Gear
from robophysics.functional import (
    Battery,
    Circuit,
    Conductor,
    Machine,
    Resistor,
    Switch,
    Tank,
    ThermalMass,
    Valve,
)
from robophysics.functional_examples import (
    button,
    make_dispenser,
    make_door,
    make_faucet,
    make_heater,
    shaft,
)
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def gears():
    a, b, c = shaft(), shaft(), button()
    b.limits[:] = [-100, 0]
    c.frictionloss = 0.1
    return Machine(fixtures=[a, b, c], gears=[Gear(0, 1, -2), Gear(1, 2, -0.002)])


def network():
    a, b = ThermalMass(1, 350), ThermalMass(3, 300)
    circuit = Circuit(
        Battery(6, 1, 0.1, thermal=a),
        Resistor("-", "+", 4, thermal=b),
        Switch("mid", "+", 0.1),
        Resistor("mid", "-", 3, thermal=a),
    )
    t1, t2, t3 = (
        Tank(0.01, 0.002, 0.001, temperature=330),
        Tank(0.02, 0.002, 0.001),
        Tank(0.01, 0.001, 0.0002, overflow=True),
    )
    return Machine(circuit, Conductor(a, b, 1), Valve(t1, t2, 0.001), Valve(t1, t3, 0.002))


def compare(case, device):
    # Exercise event transitions in addition to comparing end states.
    for factory, dt, actions in [
        (gears, 0.002, {"fixture.0.effort": [0.1, 0.0, 0.05]}),
        (
            make_door,
            0.002,
            {
                "fixture.0.effort": [1.0, 0.1, 1.0],
                "fixture.1.effort": 1,
                "latch.0.locked": [False, False, True],
            },
        ),
        (make_faucet, 0.002, {"fixture.0.effort": [0.02, 0.005, 0.015]}),
        (
            make_dispenser,
            0.002,
            {"fixture.0.effort": [1.0, 0.1, 1.0], "valve.0.opening": [1, 0.5, 0]},
        ),
        (make_heater, 0.05, {"thermalmass.0.power": [0.0, 2.0, 5.0]}),
        (
            network,
            0.01,
            {"tank.0.pressure": [3000.0, 0.0, -3000.0], "switch.0.closed": [True, True, False]},
        ),
    ]:
        with case.subTest(model=factory.__name__, device=device):
            worlds = [World(factory(), dt=dt) for _ in range(3)]
            batch = WorldBatch(worlds[0], 3, device=device)
            start = batch.state_dict()
            if device != "cpu":
                batch.capture()
                case.assertEqual(start, batch.state_dict())
            for n in (1, 24, 100, 375):
                batch.step(actions, steps=n)
                checkpoints = batch.state_dict()
                for i, world in enumerate(worlds):
                    expected = world.step(
                        {k: v[i] if isinstance(v, list) else v for k, v in actions.items()}, steps=n
                    )
                    actual = checkpoints[i]["state"]
                    case.assertEqual(actual.keys(), expected.keys())
                    np.testing.assert_allclose(
                        list(actual.values()), list(expected.values()), atol=1e-9, rtol=1e-9
                    )
                    case.assertEqual(checkpoints[i]["tick"], world.state_dict()["tick"])
                actions = {}
            batch.reset([1])
            after = batch.state_dict()
            case.assertEqual(after, [checkpoints[0], start[1], checkpoints[2]])
            batch.restore(json.loads(json.dumps(checkpoints)))
            batch.step(steps=10)
            continued = batch.state_dict()
            batch.restore(checkpoints)
            batch.step(steps=10)
            case.assertEqual(batch.state_dict(), continued)


class BatchTests(unittest.TestCase):
    def test_scalar_equivalence(self):
        compare(self, "cpu")

    def test_independent_lanes_and_portable_checkpoints(self):
        w = World(make_dispenser(), dt=0.002)
        batch = WorldBatch(w, 4096)
        forces = np.arange(4096) % 2
        state = batch.step({"fixture.0.effort": forces}, steps=150)
        self.assertTrue((state["tank.1.volume"][1::2] > 0).all())
        self.assertTrue((state["tank.1.volume"][::2] == 0).all())
        state["tank.1.volume"][:] = np.nan
        saved = batch.state_dict()
        w.restore(saved[1])
        self.assertEqual(w.state_dict(), saved[1])
        self.assertEqual(w.time, 0.3)

    def test_rollback_invalid_restore_or_action(self):
        w = World(Machine(ThermalMass(1, 300)), dt=1)
        batch = WorldBatch(w, 2)
        before = batch.state_dict()
        with self.assertRaises(FloatingPointError):
            batch.step({"thermalmass.0.power": [1, -200]}, steps=2)
        self.assertEqual(before, batch.state_dict())
        bad = batch.state_dict()
        bad[1]["state"]["thermalmass.0.temperature"] = -1
        with self.assertRaises(ValueError):
            batch.restore(bad)
        for action in (np.nan, True, [1, 2, 3]):
            with self.assertRaises(ValueError):
                batch.step({"thermalmass.0.power": action})
        self.assertEqual(before, batch.state_dict())

    def test_reject_unsupported_circuit(self):
        world = World(Machine(Circuit(Battery(1, 10, 1), Resistor("+", "a", 1))), dt=0.01)
        with self.assertRaises(ValueError):
            WorldBatch(world, 3)

    @unittest.skipUnless(find_spec("torch"), "requires CUDA extra")
    def test_cuda_equivalence(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        compare(self, "cuda")
        batch = WorldBatch(World(Machine(ThermalMass(1, 300)), dt=1), 2, device="cuda")
        batch.capture()
        before = batch.state_dict()
        with self.assertRaises(FloatingPointError):
            batch.step({"thermalmass.0.power": torch.tensor([0, -200], device="cuda")}, steps=2)
        self.assertEqual(batch.state_dict(), before)


def test_rollout():
    from robophysics.fill import make_station

    env = WorldBatch(make_station(), 2)
    u = np.array([[[0.2], [0.1]], [[0.15], [0.0]], [[0.0], [0.3]]])
    fields = ["arm.q", "arm.v"]
    trace = env.rollout({"arm.effort": u}, stride=5, fields=fields)
    saved = env.state_dict()
    states = [env.reset()]
    for command in u:
        states.append(env.step({"arm.effort": command}, steps=5))
    for key in fields:
        np.testing.assert_array_equal(trace[key], np.stack([x[key] for x in states]))
    assert env.state_dict() == saved
    u[-1, 0, 0] = np.nan
    with unittest.TestCase().assertRaises(ValueError):
        env.rollout({"arm.effort": u}, stride=5)
    assert env.state_dict() == saved


def test_dry_slip():
    from test_rigid import jaws

    world = World(arm=jaws(), dt=0.001, frictionloss=[0.1, 0.04], slip_speed=[0.01, 0.03])
    batch = WorldBatch(world, 3)
    for cmd in ([0.05, 0.01], [-0.12, 0.2]):
        action = {"arm.effort": cmd}
        x = world.step(action, steps=4)
        y = batch.step(action, steps=4)
        np.testing.assert_allclose(y["arm.v"][0], x["arm.v"])
