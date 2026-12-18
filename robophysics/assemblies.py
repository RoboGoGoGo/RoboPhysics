"""Connected assemblies for the data-only task format. Dimensions use SI units."""

from . import objects
from .fixture import Fixture, Gear
from .functional import (
    Battery,
    Burner,
    Circuit,
    Fan,
    HeatPump,
    Motor,
    Resistor,
    Rheostat,
    Rotor,
    Spring,
    Tank,
    ThermalMass,
    Valve,
    Vent,
)
from .objects import Assembly
from .scene import Fixed


def latched_drawer(*, travel=0.12, friction=0.6):
    """A separate key must release the catch before the drawer can move."""
    key = objects.button((-0.1, -0.075, 0.145), radius=0.014, travel=0.015)
    tray = objects.drawer(
        (0, 0, 0.065),
        axis=(-1, 0, 0),
        half_extents=(0.01, 0.1, 0.05),
        travel=travel,
        friction=friction,
        damping=6,
        release=key["pressed"],
    )
    tray["latch"].engaged = True
    return objects.join(button=key, tray=tray)


def _rotor(center, radius, mass, damping, limits=(0, 1e6), axis=(0, 0, 1)):
    return Fixture(
        [Fixed(center, radius=radius)],
        [mass],
        axis,
        limits,
        pivot=center,
        damping=damping,
    )


def gear_pair(*, stiffness=0.04):
    """Ideal 2:1 external gears driving a torsion spring on the smaller shaft."""
    large = _rotor((-0.03, 0, 0.08), 0.06, 0.5, 0.005, (-3, 3))
    small = _rotor((0.06, 0, 0.08), 0.03, 0.25, 0.004, (-6, 6))
    spring = Spring(small, stiffness)
    return Assembly(
        (spring,),
        (large, small),
        (Gear(0, 1, -2),),
        ports={"large": large, "small": small},
    )


def balance_beam(*, payload=0.2):
    """A horizontal pivot carries a beam and a fixed eccentric weight."""
    pivot = (0, 0, 0.18)
    beam = Fixture(
        [Fixed(pivot, half_extents=(0.18, 0.025, 0.01)), Fixed((0.12, 0, 0.22), radius=0.03)],
        [0.4, payload],
        (0, 1, 0),
        (-0.75, 0.75),
        pivot=pivot,
        damping=0.10,
        q=0.5,
    )
    return Assembly((Spring(beam, 0.45),), (beam,), ports={"beam": beam})


def cooling_fan(*, temperature=350, ambient=295):
    """A rotary rheostat changes motor current, rotor drag and forced cooling."""
    dial = _rotor((-0.11, -0.065, 0.04), 0.022, 0.15, 0.01, (0, 1.5))
    shaft = _rotor((0, 0, 0.14), 0.04, 0.5, 0.002, axis=(0, 1, 0))
    knob = Rheostat("+", "drive", 0.1, dial, 25)
    motor = Motor("drive", "-", 4, shaft, 0.08)
    circuit = Circuit(Battery(12, 100, 0.1), knob, motor)
    block = ThermalMass(12, temperature)
    fan = Fan(shaft, block, ambient, 0.003, 0.00002, 50)
    return Assembly(
        (circuit, Rotor(shaft), fan),
        (dial, shaft),
        ports={"dial": dial, "shaft": shaft, "motor": motor, "fan": fan, "block": block},
    )


def metered_burner(*, fuel=1000, rating=500):
    """A spring-return dial meters fuel into an electrically enabled burner."""
    dial = _rotor((0, -0.13, 0.04), 0.024, 0.2, 0.008, (0, 1.5))
    pan = ThermalMass(40, 300)
    pilot = Resistor("+", "-", 24)
    source = Burner(pilot, dial, pan, fuel, rating, 0.6)
    return Assembly(
        (Spring(dial, 0.04), Circuit(Battery(12, 100, 0.1), pilot), source),
        (dial,),
        ports={"dial": dial, "burner": source, "pan": pan},
    )


def cold_box(*, ambient=298, temperature=288):
    """Opening the door increases heat transfer into a refrigerated compartment."""
    panel = Fixture(
        [Fixed((0, -0.1, 0.16), half_extents=(0.1, 0.01, 0.14))],
        [1.0],
        (0, 0, -1),
        (0, 1.4),
        pivot=(-0.1, -0.1, 0.16),
        damping=0.08,
        q=1.3,
    )
    load = Resistor("+", "-", 6)
    chamber = ThermalMass(14, temperature)
    pump = HeatPump(load, chamber, ambient, 2)
    return Assembly(
        (Circuit(Battery(12, 100, 0.1), load), pump, Vent(panel, chamber, ambient, 0.2, 6)),
        (panel,),
        ports={"door": panel, "chamber": chamber, "pump": pump, "load": load},
    )


def water_transfer(*, pumped=False, supply=0.00025, area=0.00005):
    """Transfer water between two 50 cm² tanks by gravity or against a head."""
    if type(pumped) is not bool:
        raise ValueError("Expected a boolean pump selection")
    source = Tank(0.005, 0.0003, supply, elevation=0.018 if pumped else 0.218)
    receiver = Tank(0.005, 0.0003, elevation=0.218 if pumped else 0.018)
    if pumped:
        drive = _rotor((-0.1, 0, 0.13), 0.03, 0.35, 0.002)
        line = Valve(source, receiver, area)
        pump = objects.pump(drive, line, coefficient=3)
        return Assembly(
            (line, Rotor(drive)),
            (drive,),
            ports={
                "source": source,
                "receiver": receiver,
                "shaft": drive,
                "pump": pump["pump"],
                "valve": line,
            },
        )
    tap = objects.faucet(source, receiver, pivot=(-0.1, 0, 0.14), area=area, arm=0.06)
    return Assembly(
        tap.parts,
        tap.fixtures,
        ports={**tap.ports, "source": source, "receiver": receiver},
    )
