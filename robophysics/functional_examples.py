"""Matched interventions on four machines. Run python -m robophysics.functional_examples."""

import json

from robophysics.fixture import Fixture
from robophysics.functional import (
    Battery,
    Circuit,
    Conductor,
    Latch,
    Machine,
    Motor,
    Pump,
    Resistor,
    Spring,
    Switch,
    Tank,
    ThermalMass,
    Trigger,
    Valve,
)
from robophysics.scene import Fixed
from robophysics.world import World


def button():
    return Fixture([Fixed([-0.2, 0, 0], radius=0.01)], [0.05], [1, 0, 0], [0, 0.01])


def shaft(**kwargs):
    return Fixture(
        [Fixed([0, 0, 0], radius=0.05)],
        [0.5],
        [0, 0, 1],
        [0, 1e6],
        pivot=[0, 0, 0],
        damping=0.002,
        **kwargs,
    )


def make_door():
    handle = button()
    panel = Fixture(
        [Fixed([0.2, 0, 0], half_extents=[0.2, 0.01, 0.3])],
        [1],
        [0, 0, 1],
        [0, 1.5],
        pivot=[0, 0, 0],
    )
    latch = Latch(panel, Trigger(handle, 0.006, 0.002))
    machine = Machine(
        Spring(handle, 100, damping=4),
        Spring(panel, 1, damping=0.25),
        latch,
        fixtures=[handle, panel],
    )
    return machine


def door(force, locked=False):
    w = World(make_door(), dt=0.002)
    opened = w.step(
        {"fixture.0.effort": force, "fixture.1.effort": 1, "latch.0.locked": locked}, steps=250
    )
    closed = w.step({"fixture.0.effort": 0, "fixture.1.effort": 0}, steps=600)
    return {
        "open_rad": opened["fixture.1.q"],
        "returned_rad": closed["fixture.1.q"],
        "latched": closed["latch.0.engaged"],
    }


def make_dispenser(charge=30):
    key, rotor = button(), shaft()
    source = Battery(6, 30, 0.1, charge)
    switch = Switch("+", "drive", 0.05, Trigger(key, 0.006, 0.002))
    motor = Motor("drive", "-", 1, rotor, 0.05)
    lower = Tank(0.01, 0.002, 0.001)
    upper = Tank(0.01, 0.002, elevation=0.4)
    pump = Pump(rotor, 3, efficiency=0.6)
    line = Valve(lower, upper, 5e-5, pump=pump)
    machine = Machine(
        Circuit(source, switch, motor), Spring(key, 100, damping=4), line, fixtures=[key, rotor]
    )
    return machine


def dispenser(force, charge=30, opening=1):
    w = World(make_dispenser(charge), dt=0.002)
    state = w.step({"fixture.0.effort": force, "valve.0.opening": opening}, steps=500)
    return {
        "delivered_ml": state["tank.1.volume"] * 1e6,
        "speed_rad_s": state["fixture.1.v"],
        "charge_used_c": charge - state["battery.0.charge"],
        "hydraulic_w": state["pump.0.pressure"] * state["valve.0.flow"],
    }


def make_faucet(supply=0.0005):
    tap = Fixture(
        [Fixed([0, 0, 1], radius=0.03)],
        [0.2],
        [0, 0, 1],
        [0, 1],
        pivot=[0, 0, 1],
        frictionloss=0.01,
        damping=0.002,
    )
    scale = Fixture([Fixed([0, 0, 0], half_extents=[0.1, 0.1, 0.01])], [0.1], [0, 0, -1], [0, 0.1])
    tank = Tank(0.01, 0.001, supply, elevation=0.8)
    cup = Tank(0.005, 0.0003, mount=scale, overflow=True)
    line = Valve(tank, cup, 0.0001, handle=tap, one_way=True)
    machine = Machine(line, Spring(scale, 100, damping=10), fixtures=[tap, scale])
    return machine


def faucet(torque, supply=0.0005):
    w = World(make_faucet(supply), dt=0.002)
    w.step({"fixture.0.effort": torque}, steps=500)
    state = w.step({"valve.0.opening": 0}, steps=300)
    return {
        "tap_rad": state["fixture.0.q"],
        "filled_ml": state["tank.1.volume"] * 1e6,
        "scale_mm": state["fixture.1.q"] * 1000,
    }


def make_heater(charge=100):
    block = ThermalMass(10, 293)
    hot = Trigger(block, 310, 300)
    source = Battery(12, 100, 0.2, charge)
    switch = Switch("+", "element", 0.1, hot, inverted=True)
    element = Resistor("element", "-", 3, thermal=block)
    machine = Machine(Circuit(source, switch, element), Conductor(block, 293, 1))
    return machine


def heater(charge):
    w = World(make_heater(charge), dt=0.05)
    state = w.observe()
    peak = state["thermalmass.0.temperature"]
    cutoffs = 0
    for _ in range(800):
        was_hot = state["trigger.0.active"]
        state = w.step()
        cutoffs += int(state["trigger.0.active"] and not was_hot)
        peak = max(peak, state["thermalmass.0.temperature"])
    return {
        "peak_k": peak,
        "final_k": state["thermalmass.0.temperature"],
        "cutoffs": cutoffs,
        "charge_c": state["battery.0.charge"],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "door": {"weak": door(0.2), "pressed": door(1), "locked": door(1, True)},
                "dispenser": {
                    "weak": dispenser(0.2),
                    "pressed": dispenser(1),
                    "blocked": dispenser(1, opening=0),
                    "depleted": dispenser(1, charge=0),
                },
                "faucet": {"weak": faucet(0.005), "turned": faucet(0.02), "empty": faucet(0.02, 0)},
                "heater": {"powered": heater(100), "limited": heater(5)},
            },
            indent=2,
            allow_nan=False,
        )
    )
