"""Transient through-thickness heat transport and elastic bending in a layered strip."""

from dataclasses import dataclass

import numpy as np

from ._backend import njit


@dataclass(frozen=True)
class Layer:
    """Uniform layer in SI units. Capacity is volumetric, in J/(m³ K)."""

    thickness: float
    cells: int
    conductivity: float  # W/(m K)
    capacity: float
    temperature: float = 293.15

    def __post_init__(self):
        if not (
            0 < self.thickness < np.inf
            and type(self.cells) is int
            and self.cells >= 1
            and 0 < self.conductivity < np.inf
            and 0 < self.capacity < np.inf
            and 0 <= self.temperature < np.inf
        ):
            raise ValueError("Invalid thermal layer")


def _values(x, n):
    v = np.broadcast_to(np.asarray(x, dtype=float), (n,))
    if not np.isfinite(v).all():
        raise ValueError("Expected finite coefficients")
    return v


@njit(cache=True)
def _diffuse(rate, rhs, link):
    # Eliminate the left subtree as an equivalent positive conductance
    # and a source. This avoids subtracting two large, nearly equal links.
    n = len(rate)
    for i in range(n - 1):
        scale = link[i] / (rate[i] + link[i])
        rate[i + 1] += scale * rate[i]
        rhs[i + 1] += scale * rhs[i]
    temperature = np.empty(n)
    power = np.empty(n + 1)
    temperature[-1] = rhs[-1] / rate[-1]
    for i in range(n - 2, -1, -1):
        delta = (rhs[i] - rate[i] * temperature[i + 1]) / (rate[i] + link[i])
        power[i + 1] = link[i] * delta
        temperature[i] = temperature[i + 1] + delta
    return temperature, power


class Slab:
    """Finite volumes in a stack of planar layers with common area in m².

    Pass contact resistance per unit area (m² K/W) at each layer boundary.
    Within a layer each cell stores its mean temperature. Face powers are
    in W and positive toward increasing distance, including at the ends.
    """

    def __init__(self, layers, area, *, resistance=0.0):
        self.layers = tuple(layers)
        if not self.layers or not all(isinstance(layer, Layer) for layer in self.layers):
            raise ValueError("Expected one or more layers")
        r = _values(resistance, len(self.layers) - 1)
        if not 0 < area < np.inf or np.any(r < 0):
            raise ValueError("Expected positive area and nonnegative contact resistance")
        self.area = area
        counts = [s.cells for s in self.layers]
        self.ends = np.cumsum(counts)
        self.width = np.repeat([s.thickness / s.cells for s in self.layers], counts)
        self.edges = np.r_[0.0, self.width.cumsum()]
        self.x = self.edges[1:] - self.width / 2
        self.temperature = np.repeat([float(s.temperature) for s in self.layers], counts)
        self.capacity = area * self.width * np.repeat([s.capacity for s in self.layers], counts)
        k = np.repeat([s.conductivity for s in self.layers], counts)
        half = self.width / (2 * k)
        internal = half[1:] + half[:-1]
        internal[self.ends[:-1] - 1] += r
        self.link = area / internal
        self._boundary = area / half[[0, -1]]
        self.power = np.zeros(len(self.width) + 1)

    def step(self, dt, *, power=0.0, loss=0.0, ambient=293.15, left=None, right=None):
        """Advance by backward Euler. Return the new signed face powers.

        Power (W), loss to ambient (W/K) and ambient (K) are per cell.
        Scalars apply to each cell. Fix either outer face to an absolute
        temperature in K or leave it insulated. A specified heat input at
        an insulated end goes into the corresponding end cell's power.
        """
        if not 0 < dt < np.inf:
            raise ValueError("Expected a positive timestep")
        n = len(self.width)
        p, h, bath = (_values(v, n) for v in (power, loss, ambient))
        old = self.temperature
        if np.any(h < 0) or np.any(bath < 0) or not np.all((old >= 0) & (old < np.inf)):
            raise ValueError("Invalid conductance or absolute temperature")
        base = old[0]
        storage = self.capacity / dt
        rate = storage + h
        rhs = storage * (old - base) + p + h * (bath - base)
        for i, value in ((0, left), (-1, right)):
            if value is not None:
                if not 0 <= value < np.inf:
                    raise ValueError("Invalid surface temperature")
                rate[i] += self._boundary[i]
                rhs[i] += self._boundary[i] * (value - base)
        t, flow = _diffuse(rate, rhs, self.link)
        flow[0] = 0 if left is None else self._boundary[0] * (left - base - t[0])
        flow[-1] = 0 if right is None else self._boundary[-1] * (t[-1] - (right - base))
        t += base
        if not np.isfinite(flow).all() or not np.all((t >= 0) & (t < np.inf)):
            raise FloatingPointError("Invalid temperature or heat flow")
        self.temperature[:] = t
        self.power[:] = flow
        return flow


@dataclass(frozen=True)
class Section:
    """Small-strain free expansion, curvature and flexural rigidity per unit width."""

    neutral: float  # distance from the first face in m
    strain: float  # axial strain at the neutral axis
    curvature: float  # positive when bending toward the last face, in 1/m
    rigidity: float  # N m

    def cantilever(self, x, length, width, force=0.0):
        """Deflection at x (m), with transverse tip force (N) toward the last face."""
        x = np.asarray(x, dtype=float)
        if not (0 < length < np.inf and 0 < width < np.inf and np.isfinite(force)):
            raise ValueError("Invalid strip dimensions or load")
        if not np.all((x >= 0) & (x <= length)):
            raise ValueError("Expected a position along the strip")
        return x**2 * (self.curvature / 2 + force * (3 * length - x) / (6 * width * self.rigidity))


def strip_section(slab, young, expansion, *, reference=293.15):
    """Free equilibrium of a bonded strip, using each layer's E (Pa) and alpha (1/K).

    The temperature profile is uniform along the span. Assume plane sections,
    linear elasticity and one-way coupling from cell temperatures to strain.
    """
    counts = [s.cells for s in slab.layers]
    e, alpha = (np.repeat(_values(v, len(counts)), counts) for v in (young, expansion))
    if np.any(e <= 0) or not 0 <= reference < np.inf:
        raise ValueError("Expected positive Young's modulus and absolute reference temperature")
    weights = e * slab.width
    neutral = weights @ slab.x / weights.sum()
    z = slab.x - neutral
    free = alpha * (slab.temperature - reference)
    # Integrate z² through each cell, including its own second moment.
    rigidity = weights @ (z**2 + slab.width**2 / 12)
    strain = weights @ free / weights.sum()
    curvature = -(weights * z) @ free / rigidity
    return Section(neutral, strain, curvature, rigidity)
