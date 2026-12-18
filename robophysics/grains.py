"""Frictional, spinning spheres with compliant contacts and translating tools."""

from typing import NamedTuple

import numpy as np

from ._backend import njit
from ._math import _add, _cross, _dot, _mv, _scale, _transpose
from .arm import _array
from .scene import Fixed


class _Walls(NamedTuple):
    center: np.ndarray
    half: np.ndarray
    rotation: np.ndarray
    radius: np.ndarray
    velocity: np.ndarray
    friction: np.ndarray


@njit(cache=True)
def _impulse(normal, depth, speed, inv_mass, inv_slip, k, damping, mu, dt):
    # Spring and dashpot in parallel, clipped to avoid adhesion. Limit
    # tangential impulse to the smaller of sticking and Coulomb sliding.
    closing = -_dot(speed, normal)
    magnitude = max(0.0, k * depth + 2 * damping * np.sqrt(k / inv_mass) * closing) * dt
    slip = _add(speed, _scale(normal, closing))
    drag = min(1 / inv_slip, mu * magnitude / max(1e-16, np.sqrt(_dot(slip, slip))))
    return _add(_scale(normal, magnitude), _scale(slip, -drag))


@njit(cache=True)
def _apply(v, omega, impulse, lever, inv_mass, inv_inertia):
    spin = _cross(lever, impulse)
    for k in range(3):
        v[k] += impulse[k] * inv_mass
        omega[k] += spin[k] * inv_inertia


@njit(cache=True)
def _step(x, v, omega, radii, inv, spin, stiffness, damping, mu, gravity, walls, dt, steps):
    reaction = np.zeros((len(walls.center), 6))
    max_radius = radii.max()
    deepest = 0.0
    for step in range(steps):
        order = np.argsort(x[:, 0], kind="mergesort")
        for i in range(len(x)):
            for k in range(3):
                v[i, k] += gravity[k] * dt
        for rank, i in enumerate(order):
            for other in range(rank + 1, len(order)):
                j = order[other]
                if x[j, 0] - x[i, 0] >= radii[i] + max_radius:
                    break
                delta = _add(x[i], _scale(x[j], -1.0))
                dist2 = _dot(delta, delta)
                if dist2 >= (radii[i] + radii[j]) ** 2:
                    continue
                dist = np.sqrt(dist2)
                depth = radii[i] + radii[j] - dist
                if depth >= min(radii[i], radii[j]):
                    raise FloatingPointError("Excessive grain overlap")
                deepest = max(deepest, depth / min(radii[i], radii[j]))
                n = _scale(delta, 1 / dist)
                # A common contact point preserves angular momentum even
                # with unequal radii and nonzero overlap.
                a, b = radii[i] - depth / 2, radii[j] - depth / 2
                ri, rj = _scale(n, -a), _scale(n, b)
                vi = _add(v[i], _cross(omega[i], ri))
                vj = _add(v[j], _cross(omega[j], rj))
                w = inv[i] + inv[j]
                slip = w + spin[i] * a * a + spin[j] * b * b
                impulse = _impulse(
                    n, depth, _add(vi, _scale(vj, -1.0)), w, slip, stiffness, damping, mu, dt
                )
                _apply(v[i], omega[i], impulse, ri, inv[i], spin[i])
                _apply(v[j], omega[j], _scale(impulse, -1.0), rj, inv[j], spin[j])

            for j in range(len(walls.center)):
                center = _add(walls.center[j], _scale(walls.velocity[j], dt * step))
                delta = _add(x[i], _scale(center, -1.0))
                if walls.radius[j] > 0:
                    dist = np.sqrt(_dot(delta, delta))
                    if dist >= radii[i] + walls.radius[j]:
                        continue
                    if dist <= walls.radius[j]:
                        raise FloatingPointError("Grain center inside spherical tool")
                    n = _scale(delta, 1 / dist)
                    gap = dist - walls.radius[j]
                else:
                    # Vector from nearest point on the oriented box.
                    rot = walls.rotation[j]
                    p = _mv(_transpose(rot), delta)
                    half = walls.half[j]
                    d = (
                        p[0] - min(half[0], max(-half[0], p[0])),
                        p[1] - min(half[1], max(-half[1], p[1])),
                        p[2] - min(half[2], max(-half[2], p[2])),
                    )
                    gap = np.sqrt(_dot(d, d))
                    if gap >= radii[i]:
                        continue
                    if gap == 0:
                        raise FloatingPointError("Grain center inside box tool")
                    n = _mv(rot, _scale(d, 1 / gap))
                depth = radii[i] - gap
                deepest = max(deepest, depth / radii[i])
                lever = _scale(n, -gap)
                speed = _add(_add(v[i], _cross(omega[i], lever)), _scale(walls.velocity[j], -1.0))
                slip = inv[i] + spin[i] * gap**2
                impulse = _impulse(
                    n,
                    depth,
                    speed,
                    inv[i],
                    slip,
                    stiffness,
                    damping,
                    np.sqrt(mu * walls.friction[j]),
                    dt,
                )
                _apply(v[i], omega[i], impulse, lever, inv[i], spin[i])
                angular = _cross(_add(delta, lever), impulse)
                for k in range(3):
                    reaction[j, k] -= impulse[k]
                    reaction[j, k + 3] -= angular[k]
        for i in range(len(x)):
            if dt**2 * _dot(v[i], v[i]) > (0.4 * radii[i]) ** 2:
                raise FloatingPointError("Grain travel exceeds 40% of its radius. Reduce dt")
            for k in range(3):
                x[i, k] += v[i, k] * dt
    return reaction, deepest


class Grains:
    """Discrete element model with a linear normal spring and Coulomb slip.

    Supply one radius or a radius per center, in metres. Density is kg/m³,
    stiffness is N/m and damping is a fraction of critical pair damping.
    World-frame velocities v and omega are m/s and rad/s, respectively.
    """

    def __init__(
        self, centers, radius, *, density=1200.0, stiffness=2500.0, damping=0.35, friction=0.55
    ):
        self.x = np.array(centers, dtype=float, order="C", copy=True)
        if (
            self.x.ndim != 2
            or self.x.shape[1] != 3
            or not len(self.x)
            or not np.isfinite(self.x).all()
        ):
            raise ValueError("Supply a nonempty array of finite 3D grain centers")
        self.radius = np.broadcast_to(np.asarray(radius, dtype=float), (len(self.x),)).copy()
        if (
            not np.isfinite(self.radius).all()
            or self.radius.min() <= 0
            or not 0 < density < np.inf
            or not 0 < stiffness < np.inf
            or not 0 <= damping <= 1
            or not 0 <= friction < np.inf
        ):
            raise ValueError("Invalid grain size or material")
        self.mass = 4 * np.pi / 3 * density * self.radius**3
        self.inertia = 0.4 * self.mass * self.radius**2
        self.stiffness, self.damping, self.friction = map(float, (stiffness, damping, friction))
        self.v = np.zeros_like(self.x)
        self.omega = np.zeros_like(self.x)
        self.overlap = 0.0
        for value in (self.mass, self.inertia, self.radius):
            value.flags.writeable = False

    @property
    def max_dt(self):
        """Conservative contact timescale. Also check displacement and overlap."""
        return 0.16 * np.sqrt(self.mass.min() / (2 * self.stiffness))

    def kinetic(self):
        return 0.5 * float(self.mass @ (self.v**2).sum(1) + self.inertia @ (self.omega**2).sum(1))

    def step(self, dt, *, steps=1, gravity=(0.0, 0.0, -9.81), walls=(), velocity=None):
        """Advance 'steps' steps of dt seconds. Return one tool impulse per row.

        Each Fixed box or sphere starts at its given pose and translates at
        velocity[j] for this call only. The caller updates the next start poses.
        Columns are linear impulse (N s), then angular impulse about each
        translating center (N m s). A rejected call leaves all grains unchanged.
        """
        if not 0 < dt <= self.max_dt or type(steps) is not int or steps < 1:
            raise ValueError("Expected positive steps and dt at or below max_dt")
        if not all(isinstance(w, Fixed) for w in walls):
            raise ValueError("Expected Fixed walls")
        n = len(walls)
        speeds = np.zeros((n, 3)) if velocity is None else _array(velocity, (n, 3))
        if n and np.linalg.norm(speeds, axis=1).max() * dt > 0.4 * self.radius.min():
            raise ValueError("Tool travel too large. Reduce dt")
        tools = _Walls(
            np.array([w.position for w in walls]).reshape(n, 3),
            np.array([w.half if w.half is not None else np.zeros(3) for w in walls]).reshape(n, 3),
            np.array([w.rotation for w in walls]).reshape(n, 3, 3),
            np.array([w.radius or 0.0 for w in walls], dtype=float),
            speeds,
            np.array([w.friction for w in walls], dtype=float),
        )
        shape = (len(self.mass), 3)
        x, v, omega = (_array(a, shape).copy() for a in (self.x, self.v, self.omega))
        impulse, overlap = _step(
            x,
            v,
            omega,
            self.radius,
            1 / self.mass,
            1 / self.inertia,
            self.stiffness,
            self.damping,
            self.friction,
            _array(gravity, (3,)),
            tools,
            float(dt),
            steps,
        )
        if not all(np.isfinite(a).all() for a in (x, v, omega, impulse)):
            raise FloatingPointError("Non-finite grain dynamics")
        self.x[:], self.v[:], self.omega[:], self.overlap = x, v, omega, overlap
        return impulse
