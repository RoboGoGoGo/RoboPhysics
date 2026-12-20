"""Local compliant contact and pressure-limited suction on rigid payloads."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Surface:
    """Contact friction and optional per-contact stiffness and damping in SI units."""

    friction: float
    stiffness: float = np.inf
    damping: float = 0.0
    kinetic: float | None = None
    transition: float = 0.01

    def __post_init__(self):
        if not (0 <= self.friction < np.inf and self.stiffness > 0 and 0 <= self.damping < np.inf):
            raise ValueError("Invalid surface friction, stiffness or damping")
        if not 0 < self.transition < np.inf or (
            self.kinetic is not None and not 0 <= self.kinetic <= self.friction
        ):
            raise ValueError("Invalid sliding friction curve")
        if not np.isfinite(self.stiffness) and self.damping:
            raise ValueError("Damping requires finite stiffness")

    @classmethod
    def layer(cls, material, *, area, thickness, friction, damping=0.0):
        """Linearized compression of an elastic layer under one contact patch."""
        if not (0 < area < np.inf and 0 < thickness < np.inf):
            raise ValueError("Expected positive patch area and thickness")
        return cls(friction, material.young * area / thickness, damping)


@dataclass(frozen=True)
class ContactPair:
    """Measured friction curve and rigid impact response for two specific sites."""

    friction: float
    kinetic: float | None = None
    transition: float = 0.01
    restitution: float = 0.0
    threshold: float = 0.1
    rolling: float = 0.0
    spinning: float = 0.0

    def __post_init__(self):
        Surface(self.friction, kinetic=self.kinetic, transition=self.transition)
        if not (0 <= self.rolling < np.inf and 0 <= self.spinning < np.inf):
            raise ValueError("Expected finite nonnegative resistance coefficients")
        if not (0 <= self.restitution <= 1 and 0 <= self.threshold < np.inf):
            raise ValueError("Expected restitution in [0,1] and a nonnegative speed threshold")

    @property
    def resistance(self):
        return bool(self.rolling or self.spinning)

    def angular_impulses(self, xp, omega, normal, impulse, radius, inertia):
        """Sphere on a fixed surface. Return transverse and axial impulses in N m s."""
        axial = (omega * normal).sum(-1)
        tangent = omega - axial[..., None] * normal
        rate = xp.sqrt((tangent * tangent).sum(-1))
        budget = xp.maximum((impulse * normal).sum(-1), axial * 0) * radius
        # Each component can at most remove the corresponding angular momentum.
        k = xp.minimum(inertia, self.rolling * budget / xp.where(rate > 0, rate, 1.0))
        cap = self.spinning * budget
        spin = xp.maximum(-cap, xp.minimum(cap, -inertia * axial))
        return -k[..., None] * tangent, spin


def pair_key(a, b):
    """Canonical key for the JSON-serializable World surface table."""
    if not all(isinstance(x, str) and x and "|" not in x for x in (a, b)) or a == b:
        raise ValueError("Expected two distinct contact sites")
    return a + "|" + b if a < b else b + "|" + a


def response(surfaces, a, b, friction, other, pad=None, *, xp=np, slip2=None, pair=None):
    """Combine two Kelvin-Voigt layers using the static displacement split."""
    left = surfaces.get(a)
    right = surfaces.get(b)

    def coefficient(site, default):
        if site is None:
            return default
        if site.kinetic is None or slip2 is None:
            return site.friction
        return site.kinetic + (site.friction - site.kinetic) * xp.exp(-slip2 / site.transition**2)

    if pair is not None:
        mu = coefficient(pair, None)
    else:
        value = coefficient(left, friction) * coefficient(right, other)
        mu = np.sqrt(value) if np.isscalar(value) else xp.sqrt(value)
    layers = [x for x in (left, right, pad) if x is not None and np.isfinite(x.stiffness)]
    if not layers:
        return mu, None
    k = 1 / sum(1 / x.stiffness for x in layers)
    damping = sum(x.damping * (k / x.stiffness) ** 2 for x in layers)
    return mu, (k, damping)


@dataclass(frozen=True)
class SuctionCup:
    """Circular seal on a spherical probe. The link-local axis points at the payload."""

    probe: int
    axis: tuple
    radius: float
    tolerance: float = 0.0002
    max_pressure: float = 80000.0

    def __post_init__(self):
        a = np.asarray(self.axis, dtype=float)
        if (
            type(self.probe) is not int
            or self.probe < 0
            or a.shape != (3,)
            or not np.isclose(np.linalg.norm(a), 1.0, rtol=0, atol=1e-8)
            or not 0 < self.tolerance < self.radius < np.inf
            or not 0 < self.max_pressure < np.inf
        ):
            raise ValueError("Invalid suction cup")
        object.__setattr__(self, "axis", tuple(a))

    @property
    def area(self):
        return np.pi * self.radius**2

    def sealed_sphere(self, xp, offset, direction, probe_radius, radius):
        """Check radial errors at both extrema of the circular rim."""
        axial = (offset * direction).sum(-1) - probe_radius
        radial = offset - (axial + probe_radius)[..., None] * direction
        rho = xp.sqrt((radial * radial).sum(-1))
        inner = axial**2 + (rho - self.radius) ** 2
        outer = axial**2 + (rho + self.radius) ** 2
        return (
            (axial > 0)
            & (rho + self.radius <= radius)
            & (inner >= (radius - self.tolerance) ** 2)
            & (outer <= (radius + self.tolerance) ** 2)
        )

    def sealed(self, xp, local, direction, probe_radius):
        """Require a complete rim over a planar face, within axial and tilt tolerance.

        The local pair contains the probe center in box coordinates and box half extents.
        """
        # Supplied separately to allow batched broadcasting without copying box shapes.
        center, half = local
        clearance = xp.abs(center) - half
        aligned = (center * direction < 0) & (xp.abs(direction) > 0.99)
        tilt = self.radius * xp.sqrt(xp.maximum(1 - direction**2, 0 * direction))
        face = aligned & (xp.abs(clearance - probe_radius) + tilt <= self.tolerance)
        return (face | (clearance <= -self.radius)).all(-1) & face.any(-1)
