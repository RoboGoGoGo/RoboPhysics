import json
import unittest

import numpy as np
from test_rigid import jaws

from robophysics.contact import Sphere
from robophysics.functional import Machine, Spring, ThermalMass
from robophysics.functional_examples import button, make_dispenser, make_door, make_heater
from robophysics.rigid import Body
from robophysics.world import World


class WorldTests(unittest.TestCase):
    def test_exact_checkpoint_replay_and_reset(self):
        source = make_dispenser()
        a, b = World(source, dt=0.002), World(make_dispenser(), dt=0.002)
        start = a.state_dict()
        a.step({"fixture.0.effort": 1}, steps=135)
        self.assertTrue(a.observe()["switch.0.closed"])
        self.assertGreater(a.observe()["tank.1.volume"], 0)
        saved = json.loads(json.dumps(a.state_dict(), allow_nan=False))
        b.restore(saved)
        self.assertEqual(source.time, 0)
        self.assertEqual(a.time, 0.27)
        for action in (
            {"fixture.0.effort": 0},
            {},
            {"valve.0.opening": 0.5},
            {"fixture.0.effort": 1},
        ):
            self.assertEqual(a.step(action, steps=20), b.step(action, steps=20))
        a.reset()
        self.assertEqual(a.state_dict(), start)
        self.assertNotEqual(a.observe(), b.observe())

    def test_invalid_checkpoint_is_atomic(self):
        w = World(make_door(), dt=0.01)
        w.step({"fixture.0.effort": 1})
        before = w.state_dict()
        for key, bad in (
            ("fixture.0.q", 1),
            ("fixture.1.v", np.inf),
            ("trigger.0.active", 0),
            ("latch.0.locked", "false"),
            ("extra", 1),
        ):
            checkpoint = w.state_dict()
            checkpoint["state"][key] = bad
            with self.assertRaises(ValueError):
                w.restore(checkpoint)
            self.assertEqual(w.state_dict(), before)
        other = make_door()
        other.parts[0].stiffness += 1
        for invalid in (
            World(other, dt=0.01).state_dict(),
            World(make_door(), dt=0.02).state_dict(),
            {**before, "format": "robophysics.world/99"},
            {**before, "tick": -1},
        ):
            with self.assertRaises(ValueError):
                w.restore(invalid)
            self.assertEqual(w.state_dict(), before)

    def test_failure_on_second_substep_restores_controls_and_time(self):
        w = World(Machine(ThermalMass(1, 300)), dt=1)
        before = w.state_dict()
        with self.assertRaises(FloatingPointError):
            w.step({"thermalmass.0.power": -200}, steps=2)
        self.assertEqual(w.state_dict(), before)
        with self.assertRaises(ValueError):
            w.step({"thermalmass.0.temperature": 1})
        self.assertEqual(w.step()["thermalmass.0.temperature"], 300)

    def test_arm_and_body_contact(self):
        f = button()
        w = World(
            Machine(Spring(f, 100), fixtures=[f]),
            dt=0.001,
            arm=jaws(),
            q=[-0.23, 0.2],
            v=[0.5, 0],
            spheres=[Sphere(1, [0, 0, 0], 0.02)],
            bodies=[Body(0.2, [1, 0, 1], radius=0.02)],
        )
        state = w.step({"arm.effort": [0, 0], "forces": [[2, 0, 0]]})
        self.assertEqual(w.contacts[0].fixture, 0)
        self.assertGreater(state["fixture.0.q"], 0)
        self.assertAlmostEqual(state["body.0.velocity"][0], 0.01)
        saved = json.loads(json.dumps(w.state_dict()))
        state["arm.q"][:] = 0
        self.assertNotEqual(w.observe()["arm.q"][0], 0)
        w.step(steps=10)
        after = w.state_dict()
        w.restore(saved)
        w.step(steps=10)
        self.assertEqual(w.state_dict(), after)
        saved["state"]["body.0.rotation"][0][0] = -1
        with self.assertRaises(ValueError):
            w.restore(saved)
        self.assertEqual(w.state_dict(), after)

    def test_automatic_switch_cannot_be_overridden(self):
        w = World(make_heater(), dt=0.05)
        self.assertNotIn("switch.0.closed", w.action_keys)
        with self.assertRaises(ValueError):
            w.step({"switch.0.closed": True})
