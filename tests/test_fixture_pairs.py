import unittest

import numpy as np

from robophysics.fixture import Fixture
from robophysics.functional import Battery, Circuit, HeatPump, Machine, Resistor, ThermalMass, Vent
from robophysics.rigid import step_bodies
from robophysics.scene import Fixed
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def slider(x, speed):
    return Fixture(
        [Fixed((x, 0, 0), half_extents=(0.01, 0.05, 0.05))], [1], (1, 0, 0), (-1, 1), v=speed
    )


class MovingPairs(unittest.TestCase):
    def test_approach(self):
        for swap in [False, True]:
            a, b = slider(0, 1), slider(0.021, -1)
            fixtures = [b, a] if swap else [a, b]
            previous = ()
            for _ in range(2):
                previous = step_bodies(
                    [], 0.001, fixtures=fixtures, fixture_contacts=True, previous_contacts=previous
                )
                self.assertTrue(previous)
                for h in previous:
                    self.assertEqual((h.fixture, h.other_fixture), (0, 1))
                    self.assertFalse(h.pad_table)
                    self.assertGreater(h.normal @ h.impulse, 0)
            self.assertAlmostEqual(a.q, 0.0005)
            self.assertAlmostEqual(b.q, -0.0005)
            self.assertAlmostEqual(a.v + b.v, 0.0)

    def test_hinge(self):
        door = Fixture(
            [Fixed((0.25, 0, 0), half_extents=(0.25, 0.01, 0.2))],
            [1],
            (0, 0, 1),
            (0, 1),
            pivot=(0, 0, 0),
            v=1,
        )
        bolt = Fixture([Fixed((0.4, 0.03, 0), radius=0.02)], [1], (0, 1, 0), (0, 0.5))
        hits = step_bodies([], 0.001, fixtures=[door, bolt], fixture_contacts=True)
        self.assertTrue(hits)
        self.assertGreater(bolt.v, 0)
        self.assertLess(door.v, 1)
        self.assertAlmostEqual(
            door.inertia * (1 - door.v), np.cross(hits[0].point, hits[0].impulse)[2]
        )

    def test_world(self):
        machine = Machine(fixtures=[slider(0, 1), slider(0.021, -1)])
        enabled = World(machine, dt=0.001, fixture_contacts=True)
        default = World(machine, dt=0.001)
        self.assertNotEqual(default.model_id, enabled.model_id)
        self.assertAlmostEqual(default.step()["fixture.0.q"], 0.001)
        before = enabled.step()["fixture.0.q"]
        self.assertAlmostEqual(before, 0.0005)
        enabled.reset()
        self.assertEqual(enabled.step()["fixture.0.q"], before)
        with self.assertRaises(ValueError):
            WorldBatch(enabled, 2)

    def test_heat_balance(self):
        cold, hot = ThermalMass(10), ThermalMass(15)
        load = Resistor("+", "-", 10)
        pump = HeatPump(load, cold, hot, 2)
        circuit = Circuit(Battery(12, 1000, 0.1), load)
        world = World(Machine(pump, circuit), dt=0.1)
        state = world.step()
        work = state["resistor.0.heat_w"] * 0.1
        self.assertAlmostEqual((293.15 - state["thermalmass.0.temperature"]) * 10, 2 * work)
        self.assertAlmostEqual((state["thermalmass.1.temperature"] - 293.15) * 15, 3 * work)
        batch = WorldBatch(world, 2)
        result = batch.step()
        for key, value in world.step().items():
            np.testing.assert_allclose(result[key], value)
        with self.assertRaises(ValueError):
            Machine(pump).step(0.1)

    def test_vent(self):
        f = slider(0, 0)
        node = ThermalMass(10, 280)
        m = Machine(Vent(f, node, 300, 0, 10), fixtures=[f])
        world = World(m, dt=0.1)
        batch = WorldBatch(world, 2)
        result = batch.step(steps=3)
        np.testing.assert_allclose(
            result["thermalmass.0.temperature"], world.step(steps=3)["thermalmass.0.temperature"]
        )
        m.step(0.1)
        np.testing.assert_allclose(node.temperature, (100 * 280 + 5 * 300) / 105)

    def test_cuda_pump_and_vent(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        f = slider(0, 0)
        node = ThermalMass(10, 280)
        load = Resistor("+", "-", 12)
        machine = Machine(
            Circuit(Battery(12, 100, 0.02), load),
            HeatPump(load, node, 300, 2),
            Vent(f, node, 300, 0.1, 5),
            fixtures=[f],
        )
        world = World(machine, dt=0.01)
        batch = WorldBatch(world, 2, device="cuda")
        actual = batch.step({"fixture.0.effort": [1.0, -1.0]}, steps=10)
        for i, effort in enumerate((1.0, -1.0)):
            world.reset()
            for name, value in world.step({"fixture.0.effort": effort}, steps=10).items():
                np.testing.assert_allclose(actual[name][i].cpu().numpy(), value, atol=1e-10)
