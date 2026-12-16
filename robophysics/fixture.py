"""Fixed-axis slide and hinge constraints for rigid compound fixtures."""

from dataclasses import dataclass

import numpy as np

from .arm import _array
from .scene import Fixed


class Fixture:
    """One passive slide or hinge made of world-space boxes and spheres at q=0.

    Each primitive has an explicit mass. Overlaps contribute additively to
    inertia. Limits are in metres or radians. A pivot selects a hinge.
    """

    def __init__(
        self,
        parts,
        masses,
        axis,
        limits,
        *,
        pivot=None,
        damping=0.0,
        frictionloss=0.0,
        q=0.0,
        v=0.0,
        name="",
    ):
        self.parts = tuple(parts)
        mass = _array(masses, (len(self.parts),))
        self.axis = _array(axis, (3,)).copy()
        length = np.linalg.norm(self.axis)
        self.limits = _array(limits, (2,)).copy()
        if (
            not self.parts
            or not all(isinstance(x, Fixed) for x in self.parts)
            or np.any(mass <= 0)
            or not 0 < length < np.inf
            or not 0 <= damping < np.inf
            or not 0 <= frictionloss < np.inf
            or self.limits[0] >= self.limits[1]
            or not self.limits[0] <= q <= self.limits[1]
            or not np.isfinite(v)
        ):
            raise ValueError("Invalid fixture, mass, axis or joint settings")
        self.axis /= length
        self.pivot = None if pivot is None else _array(pivot, (3,)).copy()
        self.damping, self.frictionloss = float(damping), float(frictionloss)
        self.name = str(name)
        self.q, self.v = float(q), float(v)
        self.effort = 0.0
        self.mass = float(mass.sum())
        self.com = mass @ np.stack([p.position for p in self.parts]) / self.mass
        self.inertia = self.mass
        if self.pivot is not None:
            inertia = 0.0
            for p, m in zip(self.parts, mass, strict=True):
                if p.radius is None:
                    u = p.rotation.T @ self.axis
                    central = (1 - u * u) @ (p.half**2) / 3
                else:
                    central = 0.4 * p.radius**2
                lever = np.cross(self.axis, p.position - self.pivot)
                inertia += m * (central + lever @ lever)
            self.inertia = float(inertia)
        if not 0 < self.inertia < np.inf:
            raise ValueError("Invalid joint inertia")

    def transform(self, q=None):
        """Rigid motion taking the reference assembly to the requested pose."""
        x = self.q if q is None else float(q)
        if self.pivot is None:
            return x * self.axis, np.eye(3)
        a, b, c = self.axis
        K = np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])
        R = np.eye(3) + np.sin(x) * K + (1 - np.cos(x)) * (K @ K)
        return self.pivot - R @ self.pivot, R

    def shapes(self):
        """Current world geometry for collision or range sensing."""
        p, R = self.transform()
        return tuple(
            Fixed(
                p + R @ part.position,
                rotation=R @ part.rotation,
                half_extents=part.half,
                radius=part.radius,
                friction=part.friction,
                name=part.name,
            )
            for part in self.parts
        )

    def jacobian(self, point):
        if self.pivot is None:
            return self.axis
        return np.cross(self.axis, point - self.pivot)

    def free_velocity(self, gravity, dt):
        if (
            not np.isfinite([self.q, self.v, self.effort]).all()
            or not self.limits[0] - 1e-10 <= self.q <= self.limits[1] + 1e-10
        ):
            raise ValueError("Invalid fixture state")
        p, R = self.transform()
        load = self.effort + self.mass * (self.jacobian(p + R @ self.com) @ gravity)
        return (self.inertia * self.v + dt * load) / (self.inertia + dt * self.damping)


@dataclass(frozen=True)
class Gear:
    """Ideal transmission between fixture indices, q_driven = ratio*q_driver + offset."""

    driver: int
    driven: int
    ratio: float
    offset: float = 0.0

    def __post_init__(self):
        if (
            any(type(i) is not int or i < 0 for i in (self.driver, self.driven))
            or self.driver == self.driven
            or not 0 < abs(self.ratio) < np.inf
            or not np.isfinite(self.offset)
        ):
            raise ValueError("Invalid gear indices, ratio or offset")


def _gear_groups(fixtures, gears):
    """Validate transmission loops and yield each train with its velocity ratios."""
    edges = [[] for _ in fixtures]
    for gear in gears:
        if not isinstance(gear, Gear) or max(gear.driver, gear.driven) >= len(fixtures):
            raise ValueError("Expected gears referencing the supplied fixtures")
        i, j, r = gear.driver, gear.driven, gear.ratio
        if abs(fixtures[j].q - r * fixtures[i].q - gear.offset) > 1e-9:
            raise ValueError("Initial positions violate gear phase")
        edges[i].append((j, r))
        edges[j].append((i, 1.0 / r))

    scales = np.zeros(len(fixtures))
    for root, links in enumerate(edges):
        if not links or scales[root]:
            continue
        scales[root] = 1
        ids = [root]
        for i in ids:
            for j, ratio in edges[i]:
                scale = scales[i] * ratio
                if not 0 < abs(scale) < np.inf:
                    raise ValueError("Unrepresentable gear train ratio")
                if scales[j]:
                    if not np.isclose(scales[j], scale, rtol=1e-12, atol=0):
                        raise ValueError("Inconsistent gear loop")
                else:
                    scales[j] = scale
                    ids.append(j)
        yield ids, scales[ids]


def _transmissions(fixtures, gears, dt, velocity, inverse, bounds, caps):
    """Project each gear train onto a single speed before generating contacts."""
    for ids, s in _gear_groups(fixtures, gears):
        root = ids[0]
        # With v = s*u, inertia is s.T M s. Every impulse (including
        # contact and joint stops) acts through the same projected inverse.
        mass = np.array([fixtures[i].inertia + dt * fixtures[i].damping for i in ids])
        effective = (mass * s) @ s
        if not 0 < effective < np.inf:
            raise ValueError("Invalid reflected inertia")
        velocity[ids] = s * ((mass * s) @ velocity[ids] / effective)
        inverse[np.ix_(ids, ids)] = np.outer(s, s) / effective
        # Only one stop and friction row is needed per train. Intersect
        # all travel limits in the root coordinate, reversing negative ratios.
        ranges = np.sort(bounds[ids] / s[:, None], axis=1)
        bounds[ids] = [-np.inf, np.inf]
        bounds[root] = [ranges[:, 0].max(), ranges[:, 1].min()]
        friction = abs(s) @ caps[ids]
        caps[ids] = 0
        caps[root] = friction
