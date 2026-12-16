"""Lumped water reservoirs and pressure-driven connections in SI units."""

from dataclasses import dataclass, field
from math import sqrt

import numpy as np

from .fixture import Fixture

_DENSITY = 1000.0
_SPECIFIC_WEIGHT = _DENSITY * 9.81


@dataclass(eq=False)
class Tank:
    """Constant-area reservoir. Elevation is the bottom height at mount q=0.

    Pressure is externally applied gauge pressure above the liquid. Overflow
    spills well-mixed liquid. A sliding mount carries the current water mass.
    """

    area: float
    capacity: float
    volume: float = 0.0
    elevation: float = 0.0
    pressure: float = 0.0
    temperature: float = 293.15
    mount: Fixture | None = None
    overflow: bool = False
    spilled: float = field(default=0.0, init=False)

    @property
    def mass(self):
        return _DENSITY * self.volume

    @property
    def level(self):
        return self.volume / self.area

    @property
    def bottom(self):
        return self.elevation + (self.mount.q * self.mount.axis[2] if self.mount else 0.0)

    @property
    def center_height(self):
        return self.bottom + 0.5 * self.level

    @property
    def potential(self):
        """Pressure plus gravitational potential per unit volume at the surface."""
        return self.pressure + _SPECIFIC_WEIGHT * (self.bottom + self.level)

    def _prepare(self, step):
        if self in step.tanks:
            return
        if not (
            0 < self.area < np.inf
            and 0 < self.capacity < np.inf
            and 0 <= self.volume <= self.capacity
            and 0 <= self.temperature < np.inf
            and np.isfinite([self.elevation, self.pressure]).all()
        ):
            raise ValueError("Invalid hydraulic reservoir")
        step.tanks.add(self)
        if self.mount is not None:
            joint = step.joint(self.mount)
            if joint.pivot is not None:
                raise ValueError("Tank requires a sliding mount")
            joint.mass += self.mass
            joint.inertia += self.mass


@dataclass(eq=False)
class Pump:
    """One-way pump. Pressure rise is coefficient times positive shaft speed squared."""

    shaft: Fixture
    coefficient: float
    efficiency: float = 1.0
    pressure: float = field(default=0.0, init=False)
    power: float = field(default=0.0, init=False)
    torque: float = field(default=0.0, init=False)

    def _pressure(self, step):
        shaft = step.joint(self.shaft)
        if (
            self in step.pumps
            or shaft.pivot is None
            or not 0 < self.coefficient < np.inf
            or not 0 < self.efficiency <= 1
        ):
            raise ValueError("Expected one valve per pump, a hinge and valid pump settings")
        step.pumps.add(self)
        return self.coefficient * max(shaft.v, 0.0) ** 2


@dataclass(eq=False)
class Valve:
    """Orifice between two tanks. Flow in m³/s is positive towards destination.

    A handle multiplies the manual opening by its fraction of joint travel.
    A pump includes a check valve to prevent reverse flow.
    """

    source: Tank
    destination: Tank
    area: float
    opening: float = 1.0
    discharge: float = 0.62
    handle: Fixture | None = None
    one_way: bool = False
    pump: Pump | None = None
    flow: float = field(default=0.0, init=False)

    def _prepare(self, step):
        a, b = self.source, self.destination
        if not (
            isinstance(a, Tank)
            and isinstance(b, Tank)
            and a is not b
            and 0 < self.area < np.inf
            and 0 <= self.opening <= 1
            and 0 < self.discharge <= 1
        ):
            raise ValueError("Invalid valve or endpoints")
        a._prepare(step)
        b._prepare(step)
        aperture = self.area * self.opening
        if self.handle is not None:
            lo, hi = self.handle.limits
            aperture *= (step.joint(self.handle).q - lo) / (hi - lo)
        boost = self.pump._pressure(step) if self.pump is not None else 0.0
        dp = a.potential - b.potential + boost
        if self.one_way or self.pump is not None:
            dp = max(dp, 0.0)
        volume = step.dt * self.discharge * aperture * sqrt(2 * abs(dp) / _DENSITY)
        if dp < 0:
            a, b = b, a
        # Limit transfer to head equalization for a pair of finite tanks.
        balance = abs(dp) / (_SPECIFIC_WEIGHT * (1 / a.area + 1 / b.area))
        step.flows.append((self, a, b, volume, balance, boost))


def _solve_fluid(step):
    """Allocate simultaneous flows using starting inventories and free space."""
    if not step.flows:
        return
    outgoing = dict.fromkeys(step.tanks, 0.0)
    incoming = outgoing.copy()
    for _, a, b, volume, _, _ in step.flows:
        outgoing[a] += volume
        incoming[b] += volume
    remaining = {t: t.volume for t in step.tanks}
    received = dict.fromkeys(step.tanks, 0.0)
    heat = received.copy()
    for valve, a, b, volume, balance, boost in step.flows:
        if volume:
            # Each path shares both endpoint budgets, including parallel valves.
            scale = min(1.0, a.volume / outgoing[a], balance / max(outgoing[a], incoming[b]))
            if not b.overflow:
                scale = min(scale, (b.capacity - b.volume) / incoming[b])
            volume *= scale
        remaining[a] -= volume
        received[b] += volume
        heat[b] += volume * a.temperature
        flow = volume / step.dt
        step.set(valve, flow=flow if valve.source is a else -flow)
        pump = valve.pump
        if pump is not None:
            power = boost * flow / pump.efficiency
            torque = -power / pump.shaft.v if boost else 0.0
            shaft = step.joint(pump.shaft)
            shaft.effort += torque
            step.feedback[shaft] += pump.coefficient * flow / pump.efficiency
            step.set(pump, pressure=boost, power=power, torque=torque)
    for t in step.tanks:
        left = max(0.0, remaining[t])
        total = left + received[t]
        temperature = t.temperature
        if received[t]:
            temperature = (left * temperature + heat[t]) / total
        step.set(
            t,
            volume=min(total, t.capacity),
            temperature=temperature,
            spilled=t.spilled + max(0.0, total - t.capacity),
        )
