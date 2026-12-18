"""Spatial bead-and-link cables with compliant stretch, bending and round guides."""

import numpy as np

from ._backend import njit
from ._math import _add, _dot, _scale
from .arm import _array
from .scene import Fixed


@njit(cache=True)
def _correct(x, weights, applied, i, delta):
    # Position multiplier divided by dt is a constraint impulse, even
    # for driven nodes with zero inverse mass.
    for k in range(3):
        x[i, k] += weights[i] * delta[k]
        applied[i, k] += delta[k]


@njit(cache=True)
def _stretch(x, w, applied, edge, length, alpha, multipliers):
    a, b = edge, edge + 1
    dx = _add(x[b], _scale(x[a], -1.0))
    current = np.sqrt(_dot(dx, dx))
    if current < 1.0e-12:
        raise FloatingPointError("Collapsed cable segment")
    dl = (length - current - alpha * multipliers[edge]) / (w[a] + w[b] + alpha)
    multipliers[edge] += dl
    correction = _scale(dx, dl / current)
    _correct(x, w, applied, a, _scale(correction, -1.0))
    _correct(x, w, applied, b, correction)


@njit(cache=True)
def _bend(x, w, applied, i, length, flex, multipliers):
    # Difference of consecutive edge vectors normalized by rest length.
    # Its squared norm approximates curvature energy at small strain.
    left, right = length[i - 1], length[i]
    a, c = 1 / left, 1 / right
    b = -a - c
    alpha = (left + right) * 0.5 / flex
    divisor = w[i - 1] * a * a + w[i] * b * b + w[i + 1] * c * c + alpha
    for k in range(3):
        err = a * (x[i - 1, k] - x[i, k]) + c * (x[i + 1, k] - x[i, k])
        dl = -(err + alpha * multipliers[i, k]) / divisor
        multipliers[i, k] += dl
        for j, factor in ((i - 1, a), (i, b), (i + 1, c)):
            x[j, k] += w[j] * factor * dl
            applied[j, k] += factor * dl


@njit(cache=True)
def _guide(x, w, applied, center, radius, reaction):
    # Project the closest point along every link, including its interior.
    for i in range(len(x) - 1):
        v = _add(x[i + 1], _scale(x[i], -1.0))
        u = _add(x[i], _scale(center, -1.0))
        t = min(1.0, max(0.0, -_dot(u, v) / max(_dot(v, v), 1.0e-24)))
        delta = _add(u, _scale(v, t))
        d2 = _dot(delta, delta)
        if d2 >= radius**2:
            continue
        mass = w[i] * (1 - t) ** 2 + w[i + 1] * t * t
        if d2 < 1.0e-24 or mass < 1.0e-15:
            raise FloatingPointError("Cable centerline or fixed endpoint inside guide")
        correction = _scale(delta, (radius / np.sqrt(d2) - 1.0) / mass)
        _correct(x, w, applied, i, _scale(correction, 1 - t))
        _correct(x, w, applied, i + 1, _scale(correction, t))
        for k in range(3):
            reaction[k] -= correction[k]


@njit(cache=True)
def _project(x, start, w, length, axial, flex, iterations, centers, radii, level, friction):
    stretch = np.zeros(len(x) - 1)
    bend = np.zeros_like(x)
    applied = np.zeros_like(x)
    reactions = np.zeros_like(centers)
    ground = np.zeros(3)
    for iteration in range(iterations):
        # Alternate direction to reduce bias between driven ends.
        if flex > 0:
            for j in range(1, len(x) - 1):
                i = j if iteration % 2 == 0 else len(x) - 1 - j
                _bend(x, w, applied, i, length, flex, bend)
        for j in range(len(x) - 1):
            i = j if iteration % 2 == 0 else len(x) - 2 - j
            _stretch(x, w, applied, i, length[i], length[i] / axial, stretch)
        for j in range(len(centers)):
            _guide(x, w, applied, centers[j], radii[j], reactions[j])
        for i in range(len(x)):
            if w[i] == 0 or x[i, 2] >= level:
                continue
            z = level - x[i, 2]
            a, b = start[i, 0] - x[i, 0], start[i, 1] - x[i, 1]
            gain = min(1.0, friction * z / max(1e-16, np.sqrt(a * a + b * b)))
            correction = _scale((gain * a, gain * b, z), 1 / w[i])
            _correct(x, w, applied, i, correction)
            for k in range(3):
                ground[k] -= correction[k]
    return stretch, applied, reactions, ground


class Cable:
    """An extensible line in SI units with point masses and driven endpoints.

    Supply rest vertices, linear density (kg/m), axial stiffness EA (N),
    optional bending stiffness EI (N m²) and contact radius (m). Add payloads
    to mass at any node. Set pinned and targets to move selected nodes.
    """

    def __init__(self, vertices, density, axial, *, bending=0.0, radius=0.003):
        self.x = np.array(vertices, dtype=float, order="C", copy=True)
        if (
            self.x.ndim != 2
            or self.x.shape[1] != 3
            or len(self.x) < 2
            or not np.isfinite(self.x).all()
            or not 0 < density < np.inf
            or not 0 < axial < np.inf
            or not 0 <= bending < np.inf
            or not 0 < radius < np.inf
        ):
            raise ValueError("Expected a cable path and valid material parameters")
        self.length = np.linalg.norm(np.diff(self.x, axis=0), axis=1)
        if not np.isfinite(self.length).all() or self.length.min() < 1.0e-10:
            raise ValueError("Cable links require distinct rest vertices")
        self.length.flags.writeable = False
        self.mass = np.zeros(len(self.x))
        for end in (self.mass[1:], self.mass[:-1]):
            end += density * 0.5 * self.length
        self.v = np.zeros_like(self.x)
        self.pinned = np.zeros(len(self.x), dtype=bool)
        self.targets = self.x.copy()
        self.axial, self.bending, self.radius = map(float, (axial, bending, radius))
        self.tension = np.zeros_like(self.length)
        self.guide_impulses = np.empty((0, 3))
        self.floor_impulse = np.zeros(3)

    def strain(self):
        return np.linalg.norm(np.diff(self.x, axis=0), axis=1) / self.length - 1.0

    def energy(self):
        """Kinetic and elastic energy in J, excluding external fields."""
        tangent = np.diff(self.x, axis=0) / self.length[:, None]
        turn = np.diff(tangent, axis=0)
        return float(
            0.5 * self.mass @ (self.v**2).sum(1)
            + 0.5 * self.axial * self.length @ (self.strain() ** 2)
            + self.bending * ((turn**2).sum(1) / (self.length[1:] + self.length[:-1])).sum()
        )

    def step(
        self,
        dt,
        *,
        gravity=(0, 0, -9.81),
        forces=None,
        iterations=16,
        floor=-np.inf,
        friction=0.4,
        guides=(),
    ):
        """Advance one XPBD step. Return impulse on each pin in N s.

        Optional Fixed spheres act as frictionless, stationary guides. Their
        impulses follow input order. Floor friction acts on unpinned nodes.
        """
        if (
            not 0 < dt < np.inf
            or type(iterations) is not int
            or iterations < 1
            or not floor < np.inf
            or not 0 <= friction < np.inf
            or not np.isfinite(self.mass).all()
            or self.mass.min() <= 0
        ):
            raise ValueError("Invalid cable mass, step or contact settings")
        if not all(isinstance(g, Fixed) and g.radius is not None for g in guides):
            raise ValueError("Expected spherical guides")
        centers = np.array([g.position for g in guides]).reshape(-1, 3)
        radii = np.array([g.radius + self.radius for g in guides])
        mass = self.mass[:, None]
        acceleration = _array(gravity, (3,))
        if forces is not None:
            acceleration = acceleration + _array(forces, self.x.shape) / mass
        free = self.v + dt * acceleration
        x = self.x + dt * free
        x[self.pinned] = self.targets[self.pinned]
        if not np.isfinite(x).all():
            raise ValueError("Non-finite predicted cable state")
        w = np.where(self.pinned, 0.0, 1 / self.mass)
        stretch, applied, tools, ground = _project(
            x,
            self.x,
            w,
            self.length,
            self.axial * dt**2,
            self.bending * dt**2,
            iterations,
            centers,
            radii,
            floor + self.radius,
            float(friction),
        )
        v = (x - self.x) / dt
        if not np.isfinite(v).all():
            raise FloatingPointError("Non-finite cable response")
        reaction = applied / dt + mass * (free - v)
        reaction[~self.pinned] = 0.0
        self.x[:], self.v[:] = x, v
        self.tension[:] = -stretch / dt**2
        self.guide_impulses = tools / dt
        self.floor_impulse = ground / dt
        return reaction
