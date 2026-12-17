"""Quasistatic DC networks with finite charge storage and reciprocal drives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .fixture import Fixture
from .thermal import ThermalMass

if TYPE_CHECKING:
    from .functional import Trigger


@dataclass(eq=False)
class Battery:
    """Single DC supply. Charge in coulombs. Positive current discharges the cell."""

    voltage: float
    capacity: float
    resistance: float
    charge: float | None = None
    thermal: ThermalMass | None = None
    current: float = field(default=0.0, init=False)
    terminal_voltage: float = field(init=False)
    heat_w: float = field(default=0.0, init=False)

    def __post_init__(self):
        if self.charge is None:
            self.charge = self.capacity
        self.terminal_voltage = self.voltage
        self._validate()

    def _validate(self):
        if not (
            0 < self.voltage < np.inf
            and 0 < self.resistance < np.inf
            and 0 <= self.charge <= self.capacity < np.inf
            and self.capacity > 0
        ):
            raise ValueError("Invalid battery voltage, resistance or charge")

    @property
    def energy(self):
        return self.charge * self.voltage


@dataclass(eq=False)
class Resistor:
    """Two named nodes and resistance in ohms. Current flows from a to b."""

    a: str
    b: str
    resistance: float
    thermal: ThermalMass | None = field(default=None, kw_only=True)
    current: float = field(default=0.0, init=False)
    voltage: float = field(default=0.0, init=False)
    heat_w: float = field(default=0.0, init=False)


@dataclass(eq=False)
class Switch(Resistor):
    """Manual or sensor-driven series contact. Set inverted for normally closed."""

    trigger: Trigger | None = None
    inverted: bool = False
    closed: bool = False


@dataclass(eq=False)
class Rheostat(Resistor):
    """Series control. Resistance falls from resistance + span to resistance over travel."""

    handle: Fixture
    span: float
    ohms: float = field(init=False)

    def __post_init__(self):
        if not isinstance(self.handle, Fixture) or not 0 <= self.span < np.inf:
            raise ValueError("Expected a control joint and finite nonnegative span")
        self.ohms = self.resistance + self.extra(self.handle.q)

    def extra(self, q):
        lo, hi = map(float, self.handle.limits)
        return self.span * ((hi - q) / (hi - lo))


@dataclass(eq=False)
class Motor(Resistor):
    """Permanent-magnet motor on a hinge or voice coil on a slider.

    The same constant converts speed to back EMF and current to effort.
    """

    joint: Fixture
    constant: float
    effort: float = field(default=0.0, init=False)


class Circuit:
    """DC branches between named nodes with battery terminals '+' and '-'."""

    def __init__(self, battery, *branches):
        if not isinstance(battery, Battery) or not all(isinstance(b, Resistor) for b in branches):
            raise ValueError("Expected a battery and DC branches")
        self.battery = battery
        self.branches = branches

    def _prepare(self, step):
        source = self.battery
        source._validate()
        for part in (source, *self.branches):
            if part in step.electric:
                raise ValueError("An electrical part must belong to one circuit only")
            step.electric.add(part)
        nodes = {"+": 0}
        for b in self.branches:
            if (
                not 0 < b.resistance < np.inf
                or b.a == b.b
                or not all(isinstance(n, str) and n for n in [b.a, b.b])
            ):
                raise ValueError("Invalid resistance or electrical terminals")
            for node in (b.a, b.b):
                if node != "-":
                    nodes.setdefault(node, len(nodes))
        A = np.zeros((len(nodes), len(self.branches)))
        emf = np.zeros(len(self.branches))
        conductance = np.zeros_like(emf)
        for i, b in enumerate(self.branches):
            for name, sign in ((b.a, 1), (b.b, -1)):
                if name != "-":
                    A[nodes[name], i] = sign
            if isinstance(b, Switch):
                closed = b.closed if b.trigger is None else b.trigger._sample(step) != b.inverted
                step.set(b, closed=bool(closed))
                if not closed:
                    continue
            if isinstance(b, Motor):
                joint = step.joint(b.joint)
                if not 0 < abs(b.constant) < np.inf:
                    raise ValueError("Expected nonzero motor constant")
                # Multiple drives on one shaft share a timestep bound.
                step.feedback[joint] += b.constant**2 / b.resistance
                emf[i] = joint.v * b.constant
            resistance = b.resistance
            if isinstance(b, Rheostat):
                resistance += b.extra(step.joint(b.handle).q)
                step.set(b, ohms=resistance)
            conductance[i] = 1 / resistance

        # Ground the negative terminal. Least squares fixes the arbitrary
        # reference of floating islands created by open switches.
        G = (A * conductance) @ A.T
        rhs = A @ (conductance * emf)
        system = G.copy()
        system[0, 0] += 1 / source.resistance
        supply = rhs.copy()
        supply[0] += source.voltage / source.resistance
        potential = np.linalg.lstsq(system, supply, rcond=None)[0]
        demand = (source.voltage - potential[0]) / source.resistance
        # Remove roundoff from floating islands before integrating charge.
        tolerance = 32 * np.finfo(float).eps * max(source.voltage, max(abs(potential)))
        if abs(source.voltage - potential[0]) <= tolerance:
            demand = 0.0
        lower = (source.charge - source.capacity) / step.dt
        upper = source.charge / step.dt
        current = float(np.clip(demand, lower, upper))
        if current != demand:
            # At the charge bounds the supply becomes current limited.
            rhs[0] += current
            potential = np.linalg.lstsq(G, rhs, rcond=None)[0]
        voltage = A.T @ potential
        drop = voltage - emf
        drop[abs(drop) <= tolerance] = 0
        currents = drop * conductance
        residual = A @ currents
        residual[0] -= current
        if np.max(abs(residual)) > 1e-9 * max(1, abs(current)):
            raise FloatingPointError("Electrical current balance failed")
        # Include dissipation in the charge limiter as well as internal resistance.
        heating = max(0.0, float((source.voltage - potential[0]) * current))
        if current == upper:
            charge = 0.0
        elif current == lower:
            charge = source.capacity
        else:
            charge = source.charge - step.dt * current
        step.set(
            source,
            current=current,
            charge=charge,
            terminal_voltage=float(potential[0]),
            heat_w=heating,
        )
        if source.thermal is not None:
            step.heat(source.thermal, heating)
        for b, u, i in zip(self.branches, voltage, currents, strict=True):
            resistance = step.updates[b]["ohms"] if isinstance(b, Rheostat) else b.resistance
            watts = float(i * i * resistance)
            step.set(b, current=float(i), voltage=float(u), heat_w=watts)
            if b.thermal is not None:
                step.heat(b.thermal, watts)
            if isinstance(b, Motor):
                effort = float(i * b.constant)
                step.joint(b.joint).effort += effort
                step.set(b, effort=effort)
