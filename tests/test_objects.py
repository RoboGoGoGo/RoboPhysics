import unittest

import numpy as np

from robophysics import objects as obj
from robophysics.fill import make_station
from robophysics.world_batch import WorldBatch


class ObjectTests(unittest.TestCase):
    def test_shared_button_and_independent_worlds(self):
        button = obj.button()
        door = obj.door(release=button["pressed"])
        drawer = obj.drawer(release=button["pressed"], locked=True)
        cabinet = obj.join(upper=door, lower=drawer, release=button)
        w = cabinet.world(dt=0.002)
        before = w.state_dict()
        controls = {
            w.key("release.key", "effort"): 1,
            w.key("upper.panel", "effort"): 1,
            w.key("lower.panel", "effort"): 2,
        }
        state = w.step(controls, steps=100)
        self.assertGreater(state[w.key("upper.panel", "q")], 0.1)
        self.assertEqual(state[w.key("lower.panel", "q")], 0)
        state = w.step({w.key("lower.latch", "locked"): False}, steps=25)
        self.assertGreater(state[w.key("lower.panel", "q")], 0)
        self.assertEqual(before, cabinet.world(dt=0.002).state_dict())
        with self.assertRaises(KeyError):
            w.key("upper.panel", "unknown")

    def test_gear_offsets_and_nested_names(self):
        tool = obj.join(press=obj.screw_press(lead=0.02), grip=obj.parallel_gripper())
        assembly = obj.join(other=obj.drawer(), tool=tool)
        w = assembly.world(dt=0.001, gravity=[0, 0, 0])
        batch = WorldBatch(w, 2)
        out = batch.step(
            {
                batch.key("tool.press.shaft", "effort"): [0.1, 0],
                batch.key("tool.grip.left", "effort"): [0, 0.5],
            },
            steps=25,
        )
        drive = out[w.key("tool.press.shaft", "q")]
        platen = out[w.key("tool.press.platen", "q")]
        left = out[w.key("tool.grip.left", "q")]
        self.assertGreater(platen[0], 0)
        self.assertEqual(platen[1], 0)
        np.testing.assert_allclose(platen, drive * 0.02 / (2 * np.pi))
        self.assertEqual(left[0], 0)
        self.assertGreater(left[1], 0)
        np.testing.assert_allclose(left, out[w.key("tool.grip.right", "q")])

    def test_powered_station_and_channels(self):
        w = make_station()
        self.assertEqual(w.key("platform.plate", "q"), "fixture.1.q")
        self.assertEqual(w.key("cup.tank", "volume"), "tank.1.volume")
        self.assertEqual(w.key("line.pump", "power"), "pump.0.power")
        self.assertEqual(w.key("drive.coil", "current"), "motor.0.current")
        self.assertEqual(w.key("tap.valve", "flow"), "valve.0.flow")
        self.assertEqual(w.aliases, WorldBatch(w, 2).aliases)

    def test_water_weight_and_empty_source(self):
        platform = obj.scale()
        cup = obj.reservoir(volume=0, mount=platform["plate"])
        source = obj.reservoir(volume=0.0001, elevation=0.8)
        tap = obj.faucet(source["tank"], cup["tank"])
        station = obj.join(tap=tap, cup=cup, source=source, platform=platform)
        w = station.world(dt=0.002)
        state = w.step({w.key("tap.handle", "effort"): 0.08}, steps=700)
        self.assertAlmostEqual(state[w.key("cup.tank", "volume")], 0.0001)
        self.assertAlmostEqual(state[w.key("platform.plate", "q")], 0.2 * 9.81 / 100, places=5)

    def test_heater_and_free_body(self):
        w = obj.join(h=obj.heater(), load=obj.ball((0, 0, 0.4))).world(dt=0.01, floor=0)
        state = w.step(steps=50)
        self.assertGreater(state[w.key("h.block", "temperature")], 293)
        self.assertAlmostEqual(state[w.key("load.body", "position")][2], 0.02)

    def test_roller_impulse(self):
        station = obj.join(line=obj.roller_conveyor(count=3), load=obj.ball((0, 0, 0.045)))
        w = station.world(dt=0.001, iterations=6)
        batch = WorldBatch(w, 2)
        key = w.key("line.roller_0", "effort")
        state = batch.step({key: [0.01, -0.01]}, steps=10)
        speed = state[w.key("load.body", "velocity")][:, 0]
        self.assertGreater(speed[0], 0)
        self.assertAlmostEqual(speed[1], -speed[0])
        single = w.step({key: 0.01}, steps=10)
        self.assertAlmostEqual(single[w.key("load.body", "velocity")][0], speed[0])

    def test_rejected_connections(self):
        with self.assertRaises(ValueError):
            obj.drawer(release=obj.button()["pressed"]).world(dt=0.001)
        with self.assertRaises(ValueError):
            obj.parallel_gripper(gap=0.01, travel=0.02)
        with self.assertRaises(ValueError):
            obj.scale(stiffness=0.1)
        with self.assertRaises(ValueError):
            obj.join(a=obj.door()).world(dt=0.001).restore(
                obj.join(b=obj.door()).world(dt=0.001).state_dict()
            )
