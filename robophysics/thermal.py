"""Lumped heat storage and implicit conduction in SI units."""

from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class ThermalMass:
    """Heat capacity in J/K, temperature in K and persistent external power in W."""

    capacity: float
    temperature: float = 293.15
    power: float = 0.0

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if not (
            0 < self.capacity < np.inf
            and 0 <= self.temperature < np.inf
            and np.isfinite(self.power)
        ):
            raise ValueError("Invalid thermal mass, temperature or power")

    def _prepare(self, step):
        step.heat(self, 0.0)


@dataclass(eq=False)
class Conductor:
    """Conductance in W/K. A numeric second endpoint is a fixed temperature bath."""

    a: ThermalMass
    b: ThermalMass | float
    conductance: float
    watts: float = 0.0

    def _prepare(self, step):
        if self.a is self.b or not 0 <= self.conductance < np.inf:
            raise ValueError("Invalid heat link")
        step.heat(self.a, 0)
        if isinstance(self.b, ThermalMass):
            step.heat(self.b, 0)
        elif not 0 <= self.b < np.inf:
            raise ValueError("Invalid bath temperature")
        step.links.append(self)


def _solve_heat(step):
    if not step.powers:
        return
    index = {m: i for i, m in enumerate(step.powers)}
    masses = list(index)
    for m in masses:
        m._validate()
    rate = np.array([m.capacity / step.dt for m in masses])
    system = np.diag(rate)
    rhs = rate * [m.temperature for m in masses] + [m.power + step.powers[m] for m in masses]
    for link in step.links:
        i, k = index[link.a], link.conductance
        system[i, i] += k
        if isinstance(link.b, ThermalMass):
            j = index[link.b]
            system[j, j] += k
            system[i, j] -= k
            system[j, i] -= k
        else:
            rhs[i] += k * link.b
    if np.any(system.diagonal() > 1e4 * rate):
        # In a stiff network the temperature difference can round to zero
        # even at finite flux. Eliminate the temperatures and solve for
        # flux divided by sqrt(conductance) instead.
        incidence = np.zeros((len(masses), len(step.links)))
        bath = np.zeros(len(step.links))
        scale = np.sqrt([link.conductance for link in step.links])
        for col, link in enumerate(step.links):
            incidence[index[link.a], col] = scale[col]
            if isinstance(link.b, ThermalMass):
                incidence[index[link.b], col] = -scale[col]
            else:
                bath[col] = scale[col] * link.b
        # Rebuild the unloaded temperature without subtracting large bath terms.
        free = (
            np.array([m.temperature for m in masses])
            + np.array([m.power + step.powers[m] for m in masses]) / rate
        )
        response = incidence / rate[:, None]
        flow = np.linalg.solve(
            np.eye(len(step.links)) + incidence.T @ response, incidence.T @ free - bath
        )
        temperature = free - response @ flow
        flux = flow * scale
    else:
        temperature = np.linalg.solve(system, rhs)
        flux = []
        for link in step.links:
            b = temperature[index[link.b]] if isinstance(link.b, ThermalMass) else link.b
            flux.append(link.conductance * (temperature[index[link.a]] - b))
    if not np.isfinite(temperature).all() or np.any(temperature < 0):
        raise FloatingPointError("Invalid absolute temperature")
    for m, t in zip(masses, temperature, strict=True):
        step.set(m, temperature=float(t))
    for link, watts in zip(step.links, flux, strict=True):
        step.set(link, watts=float(watts))
