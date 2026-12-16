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


def door(force, locked=False):
    handle = button()
    panel = Fixture(
        [Fixed([0.2, 0, 0], half_extents=[0.2, 0.01, 0.3])],
        [1],
        [0, 0, 1],
        [0, 1.5],
        pivot=[0, 0, 0],
    )
    latch = Latch(panel, Trigger(handle, 0.006, 0.002), locked)
    machine = Machine(
        Spring(handle, 100, damping=4),
        Spring(panel, 1, damping=0.25),
        latch,
        fixtures=[handle, panel],
    )
    handle.effort, panel.effort = force, 1
    for _ in range(250):
        machine.step(0.002)
    opened = panel.q
    handle.effort = panel.effort = 0
    for _ in range(600):
        machine.step(0.002)
    return {"open_rad": opened, "returned_rad": panel.q, "latched": latch.engaged}


def dispenser(force, charge=30, opening=1):
    key, rotor = button(), shaft()
    source = Battery(6, 30, 0.1, charge)
    switch = Switch("+", "drive", 0.05, Trigger(key, 0.006, 0.002))
    motor = Motor("drive", "-", 1, rotor, 0.05)
    lower = Tank(0.01, 0.002, 0.001)
    upper = Tank(0.01, 0.002, elevation=0.4)
    pump = Pump(rotor, 3, efficiency=0.6)
    line = Valve(lower, upper, 5e-5, pump=pump, opening=opening)
    machine = Machine(
        Circuit(source, switch, motor), Spring(key, 100, damping=4), line, fixtures=[key, rotor]
    )
    key.effort = force
    for _ in range(500):
        machine.step(0.002)
    return {
        "delivered_ml": upper.volume * 1e6,
        "speed_rad_s": rotor.v,
        "charge_used_c": charge - source.charge,
        "hydraulic_w": pump.pressure * line.flow,
    }


def faucet(torque, supply=0.0005):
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
    tap.effort = torque
    for _ in range(500):
        machine.step(0.002)
    # Shut the supply and let the scale settle.
    line.opening = 0
    for _ in range(300):
        machine.step(0.002)
    return {"tap_rad": tap.q, "filled_ml": cup.volume * 1e6, "scale_mm": scale.q * 1000}


def heater(charge):
    block = ThermalMass(10, 293)
    hot = Trigger(block, 310, 300)
    source = Battery(12, 100, 0.2, charge)
    switch = Switch("+", "element", 0.1, hot, inverted=True)
    element = Resistor("element", "-", 3, thermal=block)
    machine = Machine(Circuit(source, switch, element), Conductor(block, 293, 1))
    peak = block.temperature
    cutoffs = 0
    for _ in range(800):
        was_hot = hot.active
        machine.step(0.05)
        cutoffs += int(hot.active and not was_hot)
        peak = max(peak, block.temperature)
    return {
        "peak_k": peak,
        "final_k": block.temperature,
        "cutoffs": cutoffs,
        "charge_c": source.charge,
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
