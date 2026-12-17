"""Composable functional components for dry rigid mechanisms and lumped systems."""

from copy import copy
from dataclasses import dataclass, field

import numpy as np

from .electric import Battery, Circuit, Motor, Resistor, Switch
from .fixture import Fixture, Gear
from .hydraulic import Pump, Tank, Valve, _solve_fluid
from .rigid import step_bodies, step_scene
from .thermal import Conductor, ThermalMass, _solve_heat


@dataclass(eq=False)
class Trigger:
    """Hysteretic switch driven by a joint position or an absolute temperature."""

    sensor: Fixture | ThermalMass
    on: float
    off: float
    active: bool = False

    def _sample(self, step):
        if not -np.inf < self.off < self.on < np.inf:
            raise ValueError("Expected finite off < on thresholds")
        if isinstance(self.sensor, Fixture):
            value = step.joint(self.sensor).q
        elif isinstance(self.sensor, ThermalMass):
            step.heat(self.sensor, 0)
            value = self.sensor.temperature
        else:
            raise ValueError("Expected a joint or temperature sensor")
        active = bool(value > self.off if self.active else value >= self.on)
        step.set(self, active=active)
        return active

    def _prepare(self, step):
        self._sample(step)


@dataclass(eq=False)
class HeatPump:
    """Use a dedicated resistive circuit load to move heat between two nodes.

    The hot side receives electrical work plus heat extracted from the cold side.
    A numeric hot endpoint represents an external bath.
    """

    load: Resistor
    cold: ThermalMass
    hot: ThermalMass | float
    cop: float
    watts: float = field(default=0.0, init=False)

    def _prepare(self, step):
        if (
            type(self.load) is not Resistor
            or self.load.thermal is not None
            or not 0 < self.cop < np.inf
            or self.hot is self.cold
            or self.load in step.compressors
        ):
            raise ValueError("Expected a dedicated heat pump load and positive COP")
        step.compressors[self.load] = self

    def _transfer(self, step):
        if self.load not in step.electric:
            raise ValueError("Heat pump needs a powered circuit branch")
        work = step.updates[self.load]["heat_w"]
        watts = work * self.cop
        step.heat(self.cold, -watts)
        if isinstance(self.hot, ThermalMass):
            step.heat(self.hot, work + watts)
        elif not 0 <= self.hot < np.inf:
            raise ValueError("Invalid hot reservoir")
        step.set(self, watts=watts)


@dataclass(eq=False)
class Vent:
    """Interpolate conductance in W/K over a joint's travel."""

    joint: Fixture
    node: ThermalMass
    ambient: float
    closed: float
    opened: float

    def _prepare(self, step):
        f = step.joint(self.joint)
        lo, hi = self.joint.limits
        if not (0 <= self.closed < np.inf and 0 <= self.opened < np.inf):
            raise ValueError("Invalid vent conductance")
        fraction = np.clip((f.q - lo) / (hi - lo), 0.0, 1.0)
        k = self.closed * (1 - fraction) + self.opened * fraction
        Conductor(self.node, self.ambient, k)._prepare(step)


@dataclass(eq=False)
class Spring:
    """Restoring force or torque. Stiffness in N/m or N m/rad."""

    joint: Fixture
    stiffness: float
    rest: float = 0.0
    damping: float = 0.0

    def _prepare(self, step):
        if not (
            0 <= self.stiffness < np.inf and np.isfinite(self.rest) and 0 <= self.damping < np.inf
        ):
            raise ValueError("Invalid spring")
        joint = step.joint(self.joint)
        joint.effort += self.stiffness * (self.rest - joint.q)
        # Backward Euler spring force at q + dt*v, including gear reflection.
        joint.damping += self.damping + step.dt * self.stiffness

    @property
    def energy(self):
        return 0.5 * self.stiffness * (self.joint.q - self.rest) ** 2


@dataclass(eq=False)
class Latch:
    """Hold a joint at its lower stop until released. Reengage upon closing."""

    joint: Fixture
    release: Trigger
    locked: bool = False
    engaged: bool = field(default=False, init=False)

    def _prepare(self, step):
        joint = step.joint(self.joint)
        release = self.release._sample(step)
        engaged = bool(joint.q <= joint.limits[0] + 1e-10 and (self.locked or not release))
        if engaged:
            joint.limits = np.repeat(joint.limits[0], 2)
        step.set(self, engaged=engaged)


def lead_screw(shaft, slider, lead, offset=0.0):
    """Ideal screw using fixture indices and signed metres of travel per revolution."""
    return Gear(shaft, slider, lead / (2 * np.pi), offset)


class _Step:
    """Stage all loads and measurements before the rigid solver commits motion."""

    def __init__(self, fixtures, dt):
        self.dt = dt
        self.joints = {f: copy(f) for f in fixtures}
        self.feedback = dict.fromkeys(self.joints.values(), 0.0)
        self.updates = {}
        self.electric = set()
        self.compressors = {}
        self.powers = {}
        self.links = []
        self.flows = []
        self.pumps = set()
        self.tanks = set()

    def joint(self, f):
        if f not in self.joints:
            raise ValueError("Component references a fixture outside this machine")
        return self.joints[f]

    def heat(self, node, watts):
        if not isinstance(node, ThermalMass):
            raise ValueError("Expected a thermal mass")
        self.powers[node] = self.powers.get(node, 0.0) + watts

    def set(self, obj, **fields):
        if any(not np.isfinite(v) for v in fields.values()):
            raise FloatingPointError("Nonfinite component response")
        self.updates.setdefault(obj, {}).update(fields)

    def commit(self):
        for original, shadow in self.joints.items():
            original.q, original.v = shadow.q, shadow.v
        for obj, values in self.updates.items():
            for name, value in values.items():
                setattr(obj, name, value)


class Machine:
    """One component network. Fixtures and parts are advanced in place.

    Sample controls at the start of each step. External fixture efforts
    persist, while component loads are applied only for this step.
    """

    def __init__(self, *parts, fixtures=(), gears=()):
        self.parts = parts
        self.fixtures = tuple(fixtures)
        self.gears = tuple(gears)
        self.time = 0.0
        if (
            len(set(map(id, parts))) != len(parts)
            or len(set(self.fixtures)) != len(self.fixtures)
            or not all(isinstance(f, Fixture) for f in self.fixtures)
            or not all(hasattr(p, "_prepare") for p in parts)
            or (self.gears and not self.fixtures)
        ):
            raise ValueError("Expected distinct components and fixtures")

    def _prepare(self, dt):
        if not 0 < dt < np.inf:
            raise ValueError("Expected positive finite timestep")
        step = _Step(self.fixtures, dt)
        for part in self.parts:
            part._prepare(step)
        for pump in step.compressors.values():
            pump._transfer(step)
        _solve_fluid(step)
        for joint, damping in step.feedback.items():
            if dt * damping > joint.inertia:
                raise ValueError("Drive feedback timestep too large")
        _solve_heat(step)
        return step

    def step(self, dt, *, bodies=(), **options):
        """Return dry impacts. Pass rigid.step_bodies options for external loads."""
        step = self._prepare(dt)
        bodies = tuple(bodies)
        hits = []
        if self.fixtures or bodies or options:
            hits = step_bodies(
                bodies, dt, fixtures=step.joints.values(), gears=self.gears, **options
            )
        step.commit()
        self.time += dt
        return hits

    def step_scene(self, arm, q, v, effort, dt, bodies, spheres, **options):
        """Advance the same network with an articulated arm and its contact probes."""
        step = self._prepare(dt)
        result = step_scene(
            arm,
            q,
            v,
            effort,
            dt,
            bodies,
            spheres,
            fixtures=step.joints.values(),
            gears=self.gears,
            **options,
        )
        step.commit()
        self.time += dt
        return result


__all__ = [
    "Pump",
    "Tank",
    "Valve",
    "Battery",
    "Circuit",
    "Motor",
    "Resistor",
    "Switch",
    "Machine",
    "Trigger",
    "Spring",
    "Latch",
    "lead_screw",
    "HeatPump",
    "Vent",
    "Conductor",
    "ThermalMass",
]
