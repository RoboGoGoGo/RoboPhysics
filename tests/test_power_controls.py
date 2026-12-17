import unittest

import numpy as np

from robophysics.functional import (
    Battery,
    Burner,
    Circuit,
    Fan,
    Machine,
    Motor,
    Resistor,
    Rheostat,
    Rotor,
    Switch,
    ThermalMass,
)
from robophysics.functional_examples import button, shaft
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def appliance():
    control = button()
    control.q = control.limits[1] * 0.6
    spindle = shaft(q=6.28, v=38)
    knob = Rheostat("+", "speed", 0.1, control, 10)
    drive = Motor("speed", "-", 4.0, spindle, 0.08)
    pilot = Resistor("enable", "-", 24)
    circuit = Circuit(Battery(12, 5000, 0.1), knob, drive, Switch("+", "enable", 0.1), pilot)
    sample = ThermalMass(50, 350)
    pan = ThermalMass(40, 300)
    fan = Fan(spindle, sample, 295, 0.003, 0.00002, 50)
    burner = Burner(pilot, control, pan, 30, 500, 0.6)
    return World(
        Machine(burner, Rotor(spindle), fan, circuit, fixtures=[control, spindle]), dt=0.002
    )


class TestControls(unittest.TestCase):
    def test_energy_coast_reset(self):
        world = appliance()
        start = world.state_dict()
        s = world.step()
        self.assertAlmostEqual(s["fan.0.flow"], 0.114)
        self.assertLess(s["fixture.1.q"], 0.1)
        self.assertLess(s["thermalmass.1.temperature"], 350)
        self.assertEqual(s["burner.0.watts"], 0)
        self.assertAlmostEqual(s["rheostat.0.ohms"], 4.1)
        state = world.step({"switch.0.closed": True}, steps=10)
        self.assertAlmostEqual(state["burner.0.watts"], 180)
        cp = world.state_dict()
        s = world.step(steps=100)
        self.assertEqual(s["burner.0.fuel"], 0)
        self.assertEqual(s["burner.0.watts"], 0)
        self.assertAlmostEqual(s["thermalmass.0.temperature"], 300 + 30 * 0.6 / 40)
        world.restore(cp)
        self.assertEqual(world.step(steps=100), s)
        world.reset()
        self.assertEqual(start, world.state_dict())
        start["state"]["burner.0.fuel"] = -1
        with self.assertRaises(ValueError):
            world.restore(start)

    def compare(self, device):
        worlds = [appliance(), appliance()]
        batch = WorldBatch(worlds[0], 2, device=device)
        for steps in (1, 8, 80):
            actions = {"switch.0.closed": [True, False], "fixture.0.effort": [1.0, -1.0]}
            batch.step(actions, steps=steps)
            for i, cp in enumerate(batch.state_dict()):
                expected = worlds[i].step({k: v[i] for k, v in actions.items()}, steps=steps)
                for key, val in expected.items():
                    np.testing.assert_allclose(cp["state"][key], val, atol=1e-9, err_msg=key)

    def test_batch(self):
        self.compare("cpu")

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.compare("cuda")
