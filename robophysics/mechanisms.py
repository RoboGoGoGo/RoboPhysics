"""Bilateral joint transmissions and point closures on rigid robot trees."""

from dataclasses import dataclass

import numpy as np

from .arm import _array
from .contact import _jacobian


@dataclass(frozen=True)
class JointCoupling:
    """Constrain a follower coordinate to ratio * driver + offset."""

    driver: int
    follower: int
    ratio: float = 1.0
    offset: float = 0.0

    def __post_init__(self):
        if not np.isfinite([self.ratio, self.offset]).all() or not self.ratio:
            raise ValueError("Expected finite ratio and offset with nonzero ratio")

    def row(self, n):
        row = np.zeros(n)
        row[self.driver] = -self.ratio
        row[self.follower] = 1.0
        return row


@dataclass(frozen=True)
class PointClosure:
    """Ball joint between two link-local anchors. Body zero is the world."""

    first: int
    second: int
    a: tuple
    b: tuple
    stabilization: float = 0.2

    def __post_init__(self):
        object.__setattr__(self, "a", tuple(_array(self.a, (3,))))
        object.__setattr__(self, "b", tuple(_array(self.b, (3,))))
        if not 0 < self.stabilization <= 1:
            raise ValueError("Expected a closure correction fraction in (0,1]")


def validate(arm, constraints):
    followers = {}
    for c in constraints:
        if isinstance(c, JointCoupling):
            i, j, size = c.driver, c.follower, len(arm.axis)
            if j in followers:
                raise ValueError("Multiple drivers for one joint")
            followers[j] = i
        elif isinstance(c, PointClosure):
            i, j, size = c.first, c.second, len(arm.mass)
        else:
            raise ValueError("Unknown robot constraint")
        if i == j or any(type(k) is not int or not 0 <= k < size for k in (i, j)):
            raise ValueError("Expected distinct, valid constraint indices")
    for j in followers:
        seen = set()
        while j in followers:
            if j in seen:
                raise ValueError("Cyclic joint coupling")
            seen.add(j)
            j = followers[j]


def equations(arm, constraints, tree, q, dt):
    """Point velocity targets include a fraction of the position residual."""
    if constraints:
        validate(arm, constraints)
    rows, targets = [], []
    for c in constraints:
        if isinstance(c, JointCoupling):
            row = c.row(len(q))
            rows.append(row)
            targets.append((c.offset - row @ q) / dt)
        else:

            def anchor(link, local):
                p = tree.origins[link] + tree.rotations[link] @ local
                return p, _jacobian(arm, tree.origins, tree.rotations, link, p)

            a, ja = anchor(c.first, c.a)
            b, jb = anchor(c.second, c.b)
            if isinstance(c, DistanceClosure):
                length = np.linalg.norm(a - b)
                if length < 1.0e-12:
                    raise ValueError("Coincident rod anchors")
                rows.append((a - b) @ (ja - jb) / length)
                targets.append((c.length - length) * c.stabilization / dt)
                continue
            rows.extend(ja - jb)
            targets.extend((b - a) * (c.stabilization / dt))
    return np.array(rows, dtype=float).reshape(len(rows), len(q)), np.asarray(targets, dtype=float)


@dataclass(frozen=True, kw_only=True)
class DistanceClosure(PointClosure):
    """Massless rod with spherical ends, length in metres."""

    length: float

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.length < np.inf:
            raise ValueError("Expected a positive rod length")


def project_constraints(xp, inverse, velocity, equations):
    """Project free velocity and subsequent impulse response onto the same closures.

    Each rank-one update removes motion along one constraint in the mass
    metric. Later rows see only the motion left by earlier rows. A redundant
    equation has zero response and is checked against the final velocity.
    """
    for row, target in equations:
        response = (inverse @ row[..., None])[..., 0]
        k = (row * response).sum(-1)
        direction = response / xp.where(k > 1e-14, k, np.inf)[..., None]
        velocity += direction * (target - (row * velocity).sum(-1))[..., None]
        inverse -= direction[..., :, None] * response[..., None, :]


def mounted_arm(arm, frame):
    """Recenter the ZYX chain at the current frame, with zero local angles."""
    rotation = arm.rotation.copy()
    rotation[4] = frame
    return arm._replace(rotation=rotation)


def advance_root(xp, identity, frame, v, dt):
    from ._batch_arm import dot, rotation

    omega = xp.stack((v[..., 5], v[..., 4], v[..., 3]), -1)
    speed = xp.sqrt(dot(omega, omega))
    unit = omega / xp.where(speed > 0, speed, 1.0)[..., None]
    return frame @ rotation(xp, identity, unit, dt * speed)
