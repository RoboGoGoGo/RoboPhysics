"""Lumped ideal-air chambers, compressible valves and moving pistons in SI units."""

from copy import deepcopy
from dataclasses import dataclass
from math import expm1, isfinite, log, log1p, sqrt

import numpy as np

R = 287.05
GAMMA = 1.4
CV = R / (GAMMA - 1)
CP = CV + R
CRITICAL = (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1))


@dataclass(frozen=True)
class Reservoir:
    """Unlimited source or sink at fixed absolute pressure (Pa) and temperature (K)."""

    pressure: float = 101325.0
    temperature: float = 293.15

    def __post_init__(self):
        if not (0 < self.pressure < np.inf and 0 < self.temperature < np.inf):
            raise ValueError("Expected positive absolute pressure and temperature")


AIR = Reservoir()


@dataclass(frozen=True)
class Chamber:
    """Initial gas and wall settings. Volume is the unswept volume in m³."""

    volume: float
    pressure: float = AIR.pressure
    temperature: float = AIR.temperature
    conductance: float = 0.0  # W/K
    wall: float = AIR.temperature

    def __post_init__(self):
        if not (
            0 < self.volume < np.inf
            and 0 < self.pressure < np.inf
            and 0 < self.temperature < np.inf
            and 0 <= self.conductance < np.inf
            and 0 < self.wall < np.inf
        ):
            raise ValueError("Invalid chamber or heat transfer parameters")


@dataclass(frozen=True)
class Valve:
    """A positive flow goes from a to b. Use effective open area in m²."""

    a: int | Reservoir
    b: int | Reservoir
    area: float
    check: bool = False

    def __post_init__(self):
        if not 0 < self.area < np.inf or type(self.check) is not bool:
            raise ValueError("Expected positive valve area and boolean check flag")


@dataclass(frozen=True)
class Cylinder:
    """Equal-area faces. Positive travel increases the volume of chamber a."""

    a: int
    area: float
    stroke: float
    mass: float
    b: int | Reservoir = AIR
    position: float = 0.0
    velocity: float = 0.0
    stiffness: float = 0.0
    neutral: float = 0.0
    damping: float = 0.0

    def __post_init__(self):
        if not (
            type(self.a) is int
            and 0 < self.area < np.inf
            and 0 < self.stroke < np.inf
            and 0 < self.mass < np.inf
            and 0 <= self.position <= self.stroke
            and 0 <= self.damping < np.inf
            and 0 <= self.stiffness < np.inf
            and isfinite(self.neutral)
            and isfinite(self.velocity)
        ):
            raise ValueError("Invalid piston, mass, damper or spring")


def _flow(up, temperature, down, area):
    ratio = max(CRITICAL, down / up)
    drop = -expm1(log(ratio) * ((GAMMA - 1) / GAMMA))
    return (
        area * up * ratio ** (1 / GAMMA) * sqrt(2 * GAMMA * drop / ((GAMMA - 1) * R * temperature))
    )


def mass_flow(a, b, area):
    """Signed quasi-steady nozzle flow (kg/s) between two reservoir states."""
    if not isinstance(a, Reservoir) or not isinstance(b, Reservoir) or not 0 <= area < np.inf:
        raise ValueError("Expected two reservoir states and a nonnegative area")
    if a.pressure < b.pressure:
        return -_flow(b.pressure, b.temperature, a.pressure, area)
    return _flow(a.pressure, a.temperature, b.pressure, area)


@dataclass
class AirState:
    """Snapshot at a control boundary. Energy accounts are cumulative in joules."""

    mass: np.ndarray
    volume: np.ndarray
    internal: np.ndarray
    q: np.ndarray
    v: np.ndarray
    flow: np.ndarray  # Mean kg/s per valve in the last step
    stops: np.ndarray  # Impulse from stroke limits per piston in the last step
    exchanged: float = 0.0  # Net external air mass in kg
    enthalpy: float = 0.0
    heat: float = 0.0
    work: float = 0.0  # Applied loads
    boundary: float = 0.0  # Work by external pressure on exposed piston faces
    friction: float = 0.0
    impact: float = 0.0

    @property
    def pressure(self):
        return (GAMMA - 1) * self.internal / self.volume

    @property
    def temperature(self):
        return self.internal / (self.mass * CV)

    def _check(self):
        if (
            not all(np.isfinite(x).all() for x in vars(self).values())
            or not (self.mass > 0).all()
            or not (self.internal > 0).all()
            or not (self.volume > 0).all()
            or not np.isfinite(self.temperature).all()
            or not np.isfinite(self.pressure).all()
        ):
            raise FloatingPointError("Invalid chamber or piston state")


def _input(values, count, default):
    if values is None:
        return np.full(count, default)
    x = np.asarray(values)
    if x.dtype.kind not in "iuf" or x.shape != (count,) or not np.isfinite(x).all():
        raise ValueError("Expected one finite control per component")
    return x


class Pneumatic:
    """Finite chambers with fixed walls, optional pistons and controlled valves.

    Endpoints are chamber indices or external Reservoir instances. A chamber
    can participate in many valves and at most one cylinder. The initial
    pressure and temperature apply at the specified initial piston position.
    """

    def __init__(self, chambers, *, valves=(), cylinders=()):
        self.chambers = tuple(chambers)
        self.valves = tuple(valves)
        self.cylinders = tuple(cylinders)
        if not self.chambers or not all(isinstance(c, Chamber) for c in self.chambers):
            raise ValueError("Expected at least one chamber")
        if not all(isinstance(v, Valve) for v in self.valves) or not all(
            isinstance(c, Cylinder) for c in self.cylinders
        ):
            raise ValueError("Invalid valve or cylinder")
        moving = set()
        for obj in (*self.valves, *self.cylinders):
            if obj.a == obj.b or (isinstance(obj.a, Reservoir) and isinstance(obj.b, Reservoir)):
                raise ValueError("Connect distinct endpoints including at least one chamber")
            for endpoint in (obj.a, obj.b):
                if isinstance(endpoint, Reservoir):
                    continue
                if type(endpoint) is not int or not 0 <= endpoint < len(self.chambers):
                    raise ValueError("Unknown chamber index")
                if isinstance(obj, Cylinder):
                    if endpoint in moving:
                        raise ValueError("A chamber cannot share multiple pistons")
                    moving.add(endpoint)
        volume = np.array([c.volume for c in self.chambers], dtype=float)
        for piston in self.cylinders:
            volume[piston.a] += piston.area * piston.position
            if type(piston.b) is int:
                volume[piston.b] += piston.area * (piston.stroke - piston.position)
        internal = volume * [c.pressure for c in self.chambers] / (GAMMA - 1)
        mass = internal / CV / [c.temperature for c in self.chambers]
        self.state = AirState(
            mass,
            volume,
            internal,
            np.array([c.position for c in self.cylinders], dtype=float),
            np.array([c.velocity for c in self.cylinders], dtype=float),
            np.zeros(len(self.valves)),
            np.zeros(len(self.cylinders)),
        )
        self.state._check()
        self.initial_energy = self.energy()

    def energy(self):
        """Internal, translational and spring energy of the finite system."""
        s = self.state
        return float(
            s.internal.sum()
            + sum(
                0.5 * (p.mass * s.v[i] ** 2 + p.stiffness * (s.q[i] - p.neutral) ** 2)
                for i, p in enumerate(self.cylinders)
            )
        )

    def balance(self):
        """First-law residual in joules since construction."""
        s = self.state
        return (
            self.energy()
            - self.initial_energy
            - (s.enthalpy + s.heat + s.work + s.boundary - s.friction - s.impact)
        )

    def step(self, dt, openings=None, *, loads=None, heaters=None):
        """Advance seconds at fixed valve fractions, forces (N) and heater powers (W).

        Valves default to fully open. Return the next snapshot. Failure leaves
        the previous snapshot unchanged.
        """
        if not 0 < dt < np.inf:
            raise ValueError("Expected positive timestep")
        openings = _input(openings, len(self.valves), 1.0)
        if not ((openings >= 0) & (openings <= 1)).all():
            raise ValueError("Valve openings must be between zero and one")
        loads = _input(loads, len(self.cylinders), 0.0)
        heaters = _input(heaters, len(self.chambers), 0.0)
        s = deepcopy(self.state)
        s.flow.fill(0)
        s.stops.fill(0)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self._heat(s, heaters, dt / 2)
            # Symmetric composition. A valve only ever transfers mass and
            # enthalpy between the two endpoints of its own substep.
            for i, valve in enumerate(self.valves):
                s.flow[i] += _transfer(s, valve, openings[i], dt / 2)
            for i, piston in enumerate(self.cylinders):
                _move(s, i, piston, loads[i], dt)
            for i in reversed(range(len(self.valves))):
                s.flow[i] += _transfer(s, self.valves[i], openings[i], dt / 2)
            self._heat(s, heaters, dt / 2)
            s.flow /= dt
            s._check()
        self.state = s
        return s

    def _heat(self, s, powers, dt):
        for i, c in enumerate(self.chambers):
            if not (powers[i] or c.conductance):
                continue
            capacity = s.mass[i] * CV
            rate = c.conductance * (c.wall - s.internal[i] / capacity) + powers[i]
            x = dt * c.conductance / capacity
            change = dt * rate * (-expm1(-x) / x if x else 1)
            if s.internal[i] + change <= 0:
                raise FloatingPointError("Cooling exceeds available chamber energy")
            s.internal[i] += change
            s.heat += change


def _pressure(s, end):
    if isinstance(end, Reservoir):
        return end.pressure
    return (GAMMA - 1) * s.internal[end] / s.volume[end]


def _transfer(s, valve, opening, dt):
    """Midpoint mass flux with exact adiabatic donor cooling and equalization cap."""
    if not opening:
        return 0.0
    a, b = valve.a, valve.b
    pa, pb = _pressure(s, a), _pressure(s, b)
    if pa == pb or (valve.check and pa < pb):
        return 0.0
    sign = 1
    if pa < pb:
        a, b, pa, pb, sign = b, a, pb, pa, -1
    finite_a, finite_b = type(a) is int, type(b) is int
    ka = (GAMMA - 1) / s.volume[a] if finite_a else 0
    kb = (GAMMA - 1) / s.volume[b] if finite_b else 0
    # As energy H passes from a to b at fixed volumes, pa - pb decreases
    # by (ka + kb) H. Stop before pressure reversal even for a large valve.
    limit = (pa - pb) / (ka + kb)
    if finite_a:
        U, m = s.internal[a], s.mass[a]
        temperature = U / (CV * m)
        # The escaping mass carries cp T, so dU/dm = gamma U/m.
        maximum = -m * expm1(log1p(-min(limit / U, 1 - 1e-15)) / GAMMA)

        def enthalpy(dm):
            return -U * expm1(GAMMA * log1p(-dm / m))

    else:
        temperature = a.temperature
        maximum = limit / (CP * temperature)

        def enthalpy(dm):
            return dm * CP * temperature

    area = opening * valve.area
    half = 0.5 * min(maximum, dt * _flow(pa, temperature, pb, area))
    h = enthalpy(half)
    middle = (U - h) / (CV * (m - half)) if finite_a else temperature
    amount = min(maximum, dt * _flow(pa - ka * h, middle, pb + kb * h, area))
    h = enthalpy(amount)
    if finite_a:
        s.mass[a] -= amount
        s.internal[a] -= h
    else:
        s.exchanged += amount
        s.enthalpy += h
    if finite_b:
        s.mass[b] += amount
        s.internal[b] += h
    else:
        s.exchanged -= amount
        s.enthalpy -= h
    return sign * amount


def _mean_pressure(p, ratio):
    # Integrate p V^gamma = constant over a fractional volume change.
    if not ratio:
        return p
    return p * expm1((1 - GAMMA) * log1p(ratio)) / ((1 - GAMMA) * ratio)


def _move(s, i, piston, load, dt, events=0):
    """Work-consistent midpoint piston step, split at inelastic end stops."""
    a, b = piston.a, piston.b
    area, mass, span = piston.area, piston.mass, piston.stroke
    spring, damping = piston.stiffness, piston.damping
    if events >= 4:
        raise FloatingPointError("Too many impacts. Reduce the timestep")
    q, v = s.q[i], s.v[i]
    if (q == 0 and v < 0) or (q == span and v > 0):
        s.stops[i] -= mass * v
        s.impact += 0.5 * mass * v**2
        s.v[i] = v = 0.0
    pa, pb = _pressure(s, a), _pressure(s, b)
    ra = area / s.volume[a]
    rb = area / s.volume[b] if type(b) is int else 0.0

    def average(travel):
        pressure = _mean_pressure(pa, ra * travel) - _mean_pressure(pb, -rb * travel)
        return load + area * pressure - spring * (q + 0.5 * travel - piston.neutral)

    def residual(travel):
        speed = travel / dt
        return 2 * mass * (speed - v) / dt + damping * speed - average(travel)

    # The residual increases with travel. Test limits before solving
    # so a large acceleration never evaluates a nonpositive volume.
    low, high = -q, span - q
    direction = -1 if residual(low) >= 0 else 1 if residual(high) <= 0 else 0
    interval = dt
    if direction:
        travel = low if direction < 0 else high
        if not travel:
            if v:
                raise FloatingPointError("Unresolved piston reversal. Reduce the timestep")
            s.stops[i] -= dt * average(0.0)
            return
        # Solve the same momentum equation for time to the wall,
        # choosing the earliest positive root and a stable quotient.
        distance = abs(travel)
        force = direction * average(travel)
        h = 2 * mass * direction * v - damping * distance
        root = sqrt(max(0, h * h + 8 * mass * force * distance))
        if h >= 0:
            interval = 4 * mass * distance / (h + root)
        else:
            interval = (root - h) / (2 * force)
        interval = min(interval, dt)
    else:
        # The derivative is bounded below by the inertial, spring and
        # damper terms. This also tightens the bracket for small steps.
        limit = -residual(0.0) / (2 * mass / dt**2 + damping / dt + 0.5 * spring)
        low = max(low, min(0, limit))
        high = min(high, max(0, limit))
        for _ in range(53):
            travel = (low + high) / 2
            r = residual(travel)
            if r == 0:
                break
            if r < 0:
                low = travel
            else:
                high = travel
        travel = max(-q, min(span - q, travel))
    dv = area * travel
    s.internal[a] -= _mean_pressure(pa, ra * travel) * dv
    s.volume[a] += dv
    if type(b) is int:
        s.internal[b] += _mean_pressure(pb, -rb * travel) * dv
        s.volume[b] -= dv
    else:
        s.boundary -= pb * dv
    s.work += load * travel
    s.friction += damping * travel**2 / interval
    speed = 2 * travel / interval - v
    if not direction:
        s.q[i] = q + travel
        s.v[i] = speed
        return
    if direction * speed < -1e-10:
        raise FloatingPointError("Unresolved piston impact. Reduce the timestep")
    s.stops[i] -= mass * speed
    s.impact += 0.5 * mass * speed**2
    s.q[i] = 0.0 if direction < 0 else span
    s.v[i] = 0.0
    if dt - interval > 1e-15:
        _move(s, i, piston, load, dt - interval, events + 1)
