"""Impulse contact between an articulated robot, a free body and a horizontal table."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from ._backend import njit
from ._math import _dot
from .arm import _array
from .contact import _jacobian, _prepare_step

_CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))


def _skew(r):
    x, y, z = r
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class Body:
    """Uniform solid, with world-space linear velocity and angular momentum."""

    def __init__(self, mass, position, *, half_extents=None, radius=None, friction=0.5):
        if (radius is None) == (half_extents is None):
            raise ValueError("Specify either radius or box half extents")
        if not np.isfinite([friction, mass]).all() or friction < 0 or mass <= 0:
            raise ValueError("Invalid mass or friction")
        self.mass, self.friction = mass, friction
        self.radius = radius
        if radius is not None:
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Invalid radius")
            self.inertia = np.full(3, 0.4 * mass * radius**2)
        else:
            self.half = _array(half_extents, (3,)).copy()
            if np.any(self.half <= 0):
                raise ValueError("Invalid box size")
            x, y, z = self.half**2
            self.inertia = mass / 3 * np.array([y + z, x + z, x + y])
        self.position = _array(position, (3,)).copy()
        self.rotation = np.eye(3)
        self.velocity = np.zeros(3)
        self.angular_momentum = np.zeros(3)

    def _inverse_inertia(self):
        return (self.rotation / self.inertia) @ self.rotation.T

    def _advance(self, velocity, omega, dt):
        # Convert the solved angular velocity back to world angular momentum
        # using the old pose. Free rotation conserves that vector.
        self.angular_momentum[:] = self.rotation @ (self.inertia * (self.rotation.T @ omega))
        self.velocity[:] = velocity
        self.position += dt * velocity
        angle = np.linalg.norm(omega) * dt
        if angle > 1e-14:
            A = _skew(omega * (dt / angle))
            self.rotation[:] = (
                np.eye(3) + np.sin(angle) * A + (1 - np.cos(angle)) * (A @ A)
            ) @ self.rotation

    def _distance(self, center):
        """Signed distance to this body and inward normal at a probe center."""
        delta = self.position - center
        if self.radius is not None:
            d = np.linalg.norm(delta)
            if d < 1e-14:
                raise ValueError("Coincident sphere centers")
            return d - self.radius, delta / d
        local = self.rotation.T @ (-delta)
        diff = np.clip(local, -self.half, self.half) - local
        d = np.linalg.norm(diff)
        if d > 1e-14:
            return d, self.rotation @ (diff / d)
        clearance = self.half - abs(local)
        k = np.argmin(clearance)
        return -clearance[k], self.rotation[:, k] * (-1 if local[k] >= 0 else 1)


@dataclass(frozen=True)
class Impact:
    sphere: int | None  # None denotes the table
    point: np.ndarray
    normal: np.ndarray
    impulse: np.ndarray  # impulse on the payload, or the pad for pad-table contacts
    pad_table: bool = False


@njit(cache=True)
def _solve(
    v,
    J,
    response,
    normals,
    target,
    mu,
    normal_k,
    tangent_k,
    joint_inv,
    lower,
    upper,
    dry_cap,
    slip_speed,
    iterations,
):
    """Projected Gauss-Seidel with a circular Coulomb bound per contact."""
    impulses = np.zeros((len(J), 3))
    dry = np.zeros(len(dry_cap))
    stops = np.zeros(len(dry_cap))
    for _ in range(iterations):
        for i in range(len(J)):
            n, old = normals[i], impulses[i]
            relative = J[i] @ v
            pn = _dot(old, n)
            next_pn = max(0.0, pn + (target[i] - _dot(relative, n)) / normal_k[i])
            if next_pn == 0.0 and pn == 0.0:
                continue
            change = (next_pn - pn) * n
            v += response[i] @ change
            slip = J[i] @ v
            tangent = old - pn * n
            trial = tangent - (slip - _dot(slip, n) * n) / tangent_k[i]
            limit = mu[i] * next_pn
            length = np.sqrt(_dot(trial, trial))
            if length > limit:
                trial *= limit / length
            v += response[i] @ (trial - tangent)
            impulses[i] = next_pn * n + trial
        for j in range(len(dry)):
            if dry_cap[j] > 0:
                # Implicit linear friction near zero, saturated at the dry limit.
                # Zero transition speed recovers set-valued static friction.
                k = joint_inv[j, j]
                trial_dry = (k * dry[j] - v[j]) / (k + slip_speed[j] / dry_cap[j])
                new = max(-dry_cap[j], min(dry_cap[j], trial_dry))
                for k in range(len(dry)):
                    v[k] += joint_inv[k, j] * (new - dry[j])
                dry[j] = new
            free = v[j] - joint_inv[j, j] * stops[j]
            new = (max(lower[j], min(upper[j], free)) - free) / joint_inv[j, j]
            for k in range(len(dry)):
                v[k] += joint_inv[k, j] * (new - stops[j])
            stops[j] = new
    return impulses


def step(
    arm,
    q,
    v,
    effort,
    dt,
    body,
    spheres,
    *,
    floor=-np.inf,
    floor_friction=0.5,
    limits=None,
    frictionloss=None,
    slip_speed=0.0,
    iterations=32,
    force=(0, 0, 0),
    torque=(0, 0, 0),
):
    """Advance an arm and one dynamic body. Return new q, v and active impacts."""
    if (
        not isinstance(iterations, int)
        or iterations < 1
        or not floor < np.inf
        or not np.isfinite(floor_friction)
        or floor_friction < 0
    ):
        raise ValueError("Invalid rigid contact settings")
    q, c = _prepare_step(arm, q, v, effort, dt, spheres, limits, frictionloss)
    transition = np.broadcast_to(np.asarray(slip_speed, dtype=float), q.shape).copy()
    if not np.isfinite(transition).all() or np.any(transition < 0):
        raise ValueError("Expected nonnegative friction transition speeds")
    for value in (body.position, body.velocity, body.angular_momentum):
        _array(value, (3,))
    R = _array(body.rotation, (3, 3))
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-8) or np.linalg.det(R) < 0:
        raise ValueError("Invalid body orientation")
    n = len(q)
    inv_I = body._inverse_inertia()
    velocity = np.concatenate(
        (
            c.dq / dt,
            body.velocity + dt * (arm.gravity + _array(force, (3,)) / body.mass),
            inv_I @ (body.angular_momentum + dt * _array(torque, (3,))),
        )
    )
    inverse = np.zeros((n + 6, n + 6))
    inverse[:n, :n] = c.inv
    inverse[n : n + 3, n : n + 3] = np.eye(3) / body.mass
    inverse[-3:, -3:] = inv_I
    rows = []

    def add(index, point, normal, gap, friction, pad_table=False):
        J = np.zeros((3, n + 6))
        if index is not None:
            link = int(c.spheres[index].body)
            J[:, :n] = -_jacobian(arm, c.origins, c.rotations, link, point)
        if pad_table:
            J *= -1.0
            if normal @ J @ inverse @ J.T @ normal < 1e-14:
                return
        else:
            J[:, n : n + 3] = np.eye(3)
            J[:, n + 3 :] = -_skew(point - body.position)
        # Speculate only where the unconstrained motion could close the gap.
        if gap > 1e-7 and gap + dt * (normal @ J @ velocity) > 0:
            return
        target = (-gap if gap > 0 else 0.2 * max(0.0, -gap - 1e-7)) / dt
        other = floor_friction if pad_table else body.friction
        rows.append((index, point, normal, target, np.sqrt(friction * other), J, pad_table))

    if np.isfinite(floor):
        up = np.array([0.0, 0.0, 1.0])
        if body.radius is None:
            points = body.position + (_CORNERS * body.half) @ body.rotation.T
        else:
            points = [body.position - up * body.radius]
        for point in points:
            add(None, point, up, point[2] - floor, floor_friction)
    for i, s in enumerate(c.spheres):
        center = c.origins[s.body] + c.rotations[s.body] @ s.center
        if np.isfinite(floor):
            add(i, center - up * s.radius, up, center[2] - s.radius - floor, s.friction, True)
        distance, normal = body._distance(center)
        add(
            i,
            center + 0.5 * (distance + s.radius) * normal,
            normal,
            distance - s.radius,
            s.friction,
        )

    jac = np.array([row[5] for row in rows], dtype=float).reshape(-1, 3, n + 6)
    response = np.ascontiguousarray(inverse @ jac.transpose(0, 2, 1))
    K = jac @ response
    normals = np.array([row[2] for row in rows], dtype=float).reshape(-1, 3)
    kn = np.einsum("bi,bij,bj->b", normals, K, normals)
    kt = np.trace(K, axis1=1, axis2=2) - kn
    kt[kt < 1e-14] = np.inf
    targets = np.array([row[3] for row in rows])
    mu = np.array([row[4] for row in rows])
    if c.bounds is None:
        lower, upper = np.full(n, -np.inf), np.full(n, np.inf)
    else:
        lower, upper = c.bounds.T / dt
    impulses = _solve(
        velocity,
        jac,
        response,
        normals,
        targets,
        mu,
        kn,
        kt,
        c.inv,
        lower,
        upper,
        c.cap / dt,
        transition,
        iterations,
    )
    if not np.isfinite(velocity).all():
        raise FloatingPointError("Invalid contact response")
    body._advance(velocity[n : n + 3], velocity[-3:], dt)
    impacts = [
        Impact(row[0], row[1], row[2], p, row[6])
        for row, p in zip(rows, impulses, strict=True)
        if row[2] @ p > 0
    ]
    return q + dt * velocity[:n], velocity[:n], impacts
