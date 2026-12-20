"""Composable physical objects. Distances, loads and electrical quantities use SI units."""

from dataclasses import dataclass, field

import numpy as np

from .arm import _array
from .fixture import Fixture, Gear
from .functional import (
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
    lead_screw,
)
from .mesh import TriangleMesh
from .rigid import Body
from .scene import Fixed
from .solid import Solid
from .world import World


@dataclass
class Assembly:
    """Live components before construction. A new world copies the entire graph."""

    parts: tuple = ()
    fixtures: tuple = ()
    gears: tuple = ()
    bodies: tuple = ()
    ports: dict = field(default_factory=dict)

    def __post_init__(self):
        for g in self.gears:
            if not isinstance(g, Gear) or max(g.driver, g.driven) >= len(self.fixtures):
                raise ValueError("Gears must use indices local to this assembly")

    def __getitem__(self, name):
        return self.ports[name]

    def machine(self):
        return Machine(*self.parts, fixtures=self.fixtures, gears=self.gears)

    def world(self, *, dt, **options):
        return World(self.machine(), dt=dt, bodies=self.bodies, aliases=self.ports, **options)


def join(**objects):
    """Combine named objects and rebase each local transmission once."""
    parts, fixtures, gears, bodies, ports = [], [], [], [], {}
    for name, obj in objects.items():
        if not isinstance(obj, Assembly) or not name.isidentifier():
            raise ValueError("Expected named assemblies")
        base = len(fixtures)
        gears.extend(Gear(g.driver + base, g.driven + base, g.ratio, g.offset) for g in obj.gears)
        parts.extend(obj.parts)
        fixtures.extend(obj.fixtures)
        bodies.extend(obj.bodies)
        ports.update({f"{name}.{key}": value for key, value in obj.ports.items()})
    return Assembly(tuple(parts), tuple(fixtures), tuple(gears), tuple(bodies), ports)


def button(
    position=(0, 0, 0),
    *,
    axis=(1, 0, 0),
    radius=0.01,
    mass=0.05,
    travel=0.01,
    stiffness=100.0,
    damping=4.0,
    on=0.6,
    off=0.2,
):
    """Momentary plunger. Thresholds are fractions of full travel."""
    if not 0 <= off < on <= 1:
        raise ValueError("Expected 0 <= off < on <= 1")
    key = Fixture([Fixed(position, radius=radius)], [mass], axis, [0, travel])
    spring = Spring(key, stiffness, damping=damping)
    trigger = Trigger(key, travel * on, travel * off)
    return Assembly(
        (spring, trigger), (key,), ports={"key": key, "spring": spring, "pressed": trigger}
    )


def _panel(joint, stiffness, damping, release, locked):
    spring = Spring(joint, stiffness, damping=damping)
    parts = [spring]
    ports = {"panel": joint, "spring": spring}
    if release is not None:
        if not isinstance(release, Trigger):
            raise ValueError("Expected a release trigger")
        latch = Latch(joint, release, locked)
        parts.append(latch)
        ports["latch"] = latch
    elif locked:
        raise ValueError("A locking panel needs a release trigger")
    return Assembly(tuple(parts), (joint,), ports=ports)


def door(
    pivot=(0, 0, 0),
    *,
    width=0.4,
    height=0.6,
    thickness=0.02,
    mass=1.0,
    angle=1.5,
    stiffness=1.0,
    damping=0.25,
    release=None,
    locked=False,
):
    """Vertical hinge through the middle of the panel's left edge."""
    half = np.array([width, thickness, height]) / 2
    panel = Fixed(_array(pivot, (3,)) + [half[0], 0, 0], half_extents=half)
    hinge = Fixture([panel], [mass], [0, 0, 1], [0, angle], pivot=pivot)
    return _panel(hinge, stiffness, damping, release, locked)


def drawer(
    position=(0, 0, 0),
    *,
    axis=(1, 0, 0),
    half_extents=(0.01, 0.15, 0.07),
    mass=0.8,
    travel=0.3,
    friction=1.0,
    stiffness=0.0,
    damping=2.0,
    release=None,
    locked=False,
):
    """Sliding drawer front with dry friction and optional spring and latch."""
    face = Fixed(position, half_extents=half_extents)
    slide = Fixture([face], [mass], axis, [0, travel], frictionloss=friction)
    return _panel(slide, stiffness, damping, release, locked)


def parallel_gripper(
    position=(0, 0, 0),
    *,
    gap=0.08,
    travel=0.04,
    mass=0.1,
    finger_half=(0.005, 0.02, 0.035),
    friction=0.8,
):
    """Opposed fingers along x. Positive left finger effort closes the jaws."""
    center = _array(position, (3,))
    half = _array(finger_half, (3,))
    if not 0 < 2 * travel <= gap < np.inf:
        raise ValueError("Finger travel exceeds the jaw opening")
    jaws = []
    for sign in (1, -1):
        p = center - [sign * (gap / 2 + half[0]), 0, 0]
        part = Fixed(p, half_extents=half, friction=friction)
        jaws.append(Fixture([part], [mass], [sign, 0, 0], [0, travel]))
    return Assembly(
        fixtures=tuple(jaws),
        gears=(Gear(0, 1, 1),),
        ports=dict(zip(("left", "right"), jaws, strict=True)),
    )


def screw_press(position=(0, 0, 0), *, lead=0.01, stroke=0.1, mass=0.5, friction=1.0):
    """Backdrivable lead screw. Positive shaft rotation lowers the platen."""
    p = _array(position, (3,))
    if not 0 < lead < np.inf:
        raise ValueError("Expected positive screw lead")
    shaft = Fixture(
        [Fixed(p + [0, 0, 0.1], radius=0.025)],
        [0.2],
        [0, 0, 1],
        [0, stroke * 2 * np.pi / lead],
        pivot=p + [0, 0, 0.1],
        damping=0.001,
    )
    platen = Fixture(
        [Fixed(p, half_extents=[0.06, 0.06, 0.01])],
        [mass],
        [0, 0, -1],
        [0, stroke],
        frictionloss=friction,
    )
    return Assembly(
        fixtures=(shaft, platen),
        gears=(lead_screw(0, 1, lead),),
        ports={"shaft": shaft, "platen": platen},
    )


def motor(
    position=(0, 0, 0),
    *,
    axis=(0, 0, 1),
    radius=0.05,
    mass=0.5,
    damping=0.002,
    voltage=6.0,
    capacity=40.0,
    charge=None,
    constant=0.05,
    resistance=1.0,
    trigger=None,
    ambient=293.0,
    heat_capacity=12.0,
    cooling=0.5,
):
    """DC drive with finite charge, winding temperature and a manual or triggered switch."""
    shaft = Fixture(
        [Fixed(position, radius=radius)], [mass], axis, [0, 1e6], pivot=position, damping=damping
    )
    cell = Battery(voltage, capacity, 0.1, charge)
    contact = Switch("+", "drive", 0.05, trigger)
    winding = ThermalMass(heat_capacity, ambient)
    coil = Motor("drive", "-", resistance, shaft, constant, thermal=winding)
    circuit = Circuit(cell, contact, coil)
    return Assembly(
        (circuit, Conductor(winding, ambient, cooling)),
        (shaft,),
        ports={"shaft": shaft, "cell": cell, "switch": contact, "winding": winding, "coil": coil},
    )


def heater(
    *,
    voltage=12.0,
    capacity=100.0,
    charge=None,
    resistance=3.0,
    ambient=293.0,
    heat_capacity=10.0,
    cooling=1.0,
    on=300.0,
    off=310.0,
):
    """Thermostatic heater. The normally closed switch opens at the upper temperature."""
    block = ThermalMass(heat_capacity, ambient)
    hot = Trigger(block, on=off, off=on)
    contact = Switch("+", "element", 0.1, hot, inverted=True)
    element = Resistor("element", "-", resistance, thermal=block)
    cell = Battery(voltage, capacity, 0.2, charge)
    circuit = Circuit(cell, contact, element)
    return Assembly(
        (circuit, Conductor(block, ambient, cooling)),
        ports={"block": block, "hot": hot, "switch": contact, "element": element, "cell": cell},
    )


def reservoir(
    *,
    area=0.01,
    capacity=0.002,
    volume=0.001,
    elevation=0.0,
    pressure=0.0,
    temperature=293.15,
    overflow=False,
    mount=None,
):
    """Water reservoir with an optional sliding support."""
    tank = Tank(area, capacity, volume, elevation, pressure, temperature, mount, overflow)
    return Assembly((tank,), ports={"tank": tank})


def scale(
    position=(0, 0, 0),
    *,
    mass=0.1,
    travel=0.08,
    stiffness=100.0,
    damping=7.0,
    half_extents=(0.1, 0.1, 0.01),
    gravity=9.81,
):
    """Downward spring scale initialized at its dry equilibrium."""
    if not (
        0 < stiffness < np.inf
        and 0 <= gravity < np.inf
        and 0 <= mass * gravity / stiffness < travel
    ):
        raise ValueError("Scale must support its unloaded platform")
    plate = Fixture(
        [Fixed(position, half_extents=half_extents)],
        [mass],
        [0, 0, -1],
        [0, travel],
        q=mass * gravity / stiffness,
    )
    spring = Spring(plate, stiffness, damping=damping)
    return Assembly((spring,), (plate,), ports={"plate": plate, "spring": spring})


def faucet(
    source,
    destination,
    pivot=(0, 0, 0),
    *,
    area=5e-5,
    opening=1.0,
    arm=0.085,
    angle=1.0,
    mass=0.15,
    damping=0.006,
    friction=0.003,
):
    """Rotary valve with a switch signal for connecting an optional motor."""
    p = _array(pivot, (3,))
    handle = Fixture(
        [Fixed(p + [arm, 0, 0], radius=0.012)],
        [mass],
        [0, 0, 1],
        [0, angle],
        pivot=p,
        damping=damping,
        frictionloss=friction,
    )
    valve = Valve(source, destination, area, opening=opening, handle=handle, one_way=True)
    opened = Trigger(handle, 0.08 * angle, 0.03 * angle)
    return Assembly(
        (valve, opened), (handle,), ports={"handle": handle, "valve": valve, "opened": opened}
    )


def pump(shaft, valve, *, coefficient=3.0, efficiency=0.6):
    """Install a shaft-driven pump on a valve before creating the world."""
    if valve.pump is not None:
        raise ValueError("Valve already has a pump")
    valve.pump = Pump(shaft, coefficient, efficiency)
    return Assembly(ports={"pump": valve.pump})


def box(position=(0, 0, 0), *, mass=0.1, half_extents=(0.02, 0.02, 0.02), friction=0.5):
    """A free box with uniform density and a named rigid body."""
    body = Body(mass, position, half_extents=half_extents, friction=friction)
    return Assembly(bodies=(body,), ports={"body": body})


def mesh_body(vertices, faces, position=(0, 0, 0), *, mass=0.1, friction=0.5):
    """Free convex compound in its authored orientation, positioned by COM."""
    body = Body(mass, position, solid=Solid(TriangleMesh(vertices, faces)), friction=friction)
    return Assembly(bodies=(body,), ports={"body": body})


def ball(position=(0, 0, 0), *, mass=0.1, radius=0.02, friction=0.5):
    body = Body(mass, position, radius=radius, friction=friction)
    return Assembly(bodies=(body,), ports={"body": body})


def roller_conveyor(
    position=(0, 0, 0),
    *,
    count=5,
    radius=0.025,
    spacing=0.052,
    mass=0.2,
    friction=0.8,
    damping=0.0002,
):
    """Geared spherical rollers along x. Positive rotation about y drives the top forward."""
    if type(count) is not int or count < 2 or not 0 < 2 * radius <= spacing < np.inf:
        raise ValueError("Expected at least two non-overlapping rollers")
    origin = _array(position, (3,))
    rollers = []
    for i in range(count):
        p = origin + [spacing * i, 0, 0]
        part = Fixed(p, radius=radius, friction=friction)
        rollers.append(Fixture([part], [mass], [0, 1, 0], [-1e6, 1e6], pivot=p, damping=damping))
    gears = tuple(Gear(0, i, 1.0) for i in range(1, count))
    return Assembly(
        fixtures=tuple(rollers),
        gears=gears,
        ports={f"roller_{i}": r for i, r in enumerate(rollers)},
    )
