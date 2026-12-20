"""Thin triangular sheets with XPBD edge strain and signed bending constraints."""

from dataclasses import dataclass

import numpy as np

from . import _self_contact
from ._backend import njit
from ._math import _add, _cross, _dot, _scale


@dataclass(frozen=True)
class Material:
    areal_mass: float  # kg/m^2
    thickness: float  # displaced thickness in m
    stretch: float  # edge stiffness in N/m
    bending: float  # hinge stiffness in N m/rad
    yield_angle: float = np.inf  # maximum elastic bend in radians

    def __post_init__(self):
        props = [self.areal_mass, self.thickness, self.stretch, self.bending]
        if not np.isfinite(props).all() or min(props) <= 0 or not self.yield_angle > 0:
            raise ValueError("Material properties must be positive")


@njit(cache=True)
def _angle(x, h, grad):
    # Oriented edge i -> j. The opposite vertices k,m are on adjacent faces.
    i, j, k, m = h
    neg = _scale(x[i], -1.0)
    e = _add(x[j], neg)
    u, v = _add(x[k], neg), _add(x[m], neg)
    a, b = _cross(e, u), _cross(v, e)
    ee, aa, bb = _dot(e, e), _dot(a, a), _dot(b, b)
    if min(ee, aa, bb) < 1e-26:
        raise ValueError("Degenerate bending hinge")
    length = np.sqrt(ee)
    ue, ve = _dot(u, e), _dot(v, e)
    for c in range(3):
        grad[2, c] = (-length / aa) * a[c]
        grad[3, c] = (-length / bb) * b[c]
        grad[1, c] = -(ue * grad[2, c] + ve * grad[3, c]) / ee
        grad[0, c] = -grad[1, c] - grad[2, c] - grad[3, c]
    return np.arctan2(_dot(_cross(a, b), e) / length, _dot(a, b))


@njit(cache=True)
def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@njit(cache=True)
def _predict_forces(x, w, edges, hinges, le, lh):
    # XPBD multipliers represent force * dt^2. Apply the corresponding
    # displacement as well as seeding the multipliers, using frozen gradients.
    dx = np.zeros_like(x)
    grad = np.empty((4, 3))
    for t in range(len(edges)):
        i, j = edges[t]
        d = _add(x[i], _scale(x[j], -1.0))
        length = np.sqrt(_dot(d, d))
        if length < 1e-13:
            raise ValueError("Collapsed edge")
        for a in range(3):
            correction = d[a] * le[t] / length
            dx[i, a] += w[i] * correction
            dx[j, a] -= w[j] * correction
    for t in range(len(hinges)):
        h = hinges[t]
        _angle(x, h, grad)
        for k in range(4):
            for a in range(3):
                dx[h[k], a] += w[h[k]] * lh[t] * grad[k, a]
    x += dx


@njit(cache=True)
def _project(x, w, edges, lengths, hinges, rest, stretch, bend, iterations, floor, le, lh):
    grad = np.empty((4, 3))
    for _ in range(iterations):
        for t in range(len(edges)):
            i, j = edges[t]
            d = _add(x[i], _scale(x[j], -1.0))
            r = np.sqrt(_dot(d, d))
            if r < 1e-13:
                raise ValueError("Collapsed edge")
            dl = (lengths[t] - r - stretch * le[t]) / (w[i] + w[j] + stretch)
            le[t] += dl
            for a in range(3):
                x[i, a] += w[i] * dl * d[a] / r
                x[j, a] -= w[j] * dl * d[a] / r
        for t in range(len(hinges)):
            h = hinges[t]
            error = _wrap(_angle(x, h, grad) - rest[t])
            denom = bend
            for k in range(4):
                denom += w[h[k]] * _dot(grad[k], grad[k])
            dl = (-error - bend * lh[t]) / denom
            lh[t] += dl
            for k in range(4):
                for a in range(3):
                    x[h[k], a] += w[h[k]] * dl * grad[k, a]
        for i in range(len(x)):
            if w[i] and x[i, 2] < floor:
                x[i, 2] = floor


@njit(cache=True)
def _angles(x, hinges):
    result = np.empty(len(hinges))
    grad = np.empty((4, 3))
    for t in range(len(hinges)):
        result[t] = _angle(x, hinges[t], grad)
    return result


def _topology(faces):
    edges, hinges = {}, []
    for a, b, c in faces:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            key = (min(i, j), max(i, j))
            if key in edges:
                prev = edges[key]
                if prev is None or prev[0] != j or prev[2] == k:
                    raise ValueError("Expected an oriented manifold mesh")
                hinges.append((*prev, k))
                edges[key] = None
            else:
                edges[key] = (i, j, k)
    return np.array(list(edges), dtype=np.int64), np.array(hinges, dtype=np.int64).reshape(-1, 4)


def _geometry(x, faces):
    a, b, c = x[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    double_area = np.linalg.norm(normal, axis=1)
    if np.any(double_area < 1e-13):
        raise ValueError("Degenerate triangle")
    return double_area / 2, normal / double_area[:, None]


class Sheet:
    """A freely moving sheet. Set pinned[i] and targets[i] for driven vertices."""

    def __init__(self, vertices, faces, material, *, warm_start=0.0, self_friction=None):
        self.x = np.array(vertices, dtype=float, order="C", copy=True)
        self.faces = np.array(faces, copy=True)
        f = self.faces
        if (
            self.x.ndim != 2
            or self.x.shape[1] != 3
            or not np.isfinite(self.x).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(self.x)
        ):
            raise ValueError("Invalid vertices or triangle indices")
        self.faces = f.astype(np.int64)
        self.material = material
        self.edges, self.hinges = _topology(self.faces)
        if self_friction is not None and (not np.isfinite(self_friction) or self_friction < 0):
            raise ValueError("Expected a nonnegative sheet friction coefficient")
        self._self_friction = self_friction
        self._features = (
            None
            if self_friction is None
            else _self_contact.primitives(len(self.x), self.edges, self.faces)
        )
        i, j = self.edges.T
        self.lengths = np.linalg.norm(self.x[i] - self.x[j], axis=1)
        area, _ = _geometry(self.x, self.faces)
        self.mass = np.zeros(len(self.x))
        np.add.at(self.mass, self.faces, (area * material.areal_mass / 3)[:, None])
        if np.any(self.mass == 0):
            raise ValueError("Unused vertices")
        self.rest_angles = self.angles()
        self.v = np.zeros_like(self.x)
        self.liquid_impulses = np.zeros_like(self.x)
        self.pinned = np.zeros(len(self.x), dtype=bool)
        self.targets = self.x.copy()
        self.warm_start = warm_start
        self.clear_forces()

    @property
    def warm_start(self):
        return self._warm_start

    @warm_start.setter
    def warm_start(self, fraction):
        if not 0 <= fraction <= 1:
            raise ValueError("Expected a warm start fraction between 0 and 1")
        self._warm_start = fraction

    def clear_forces(self):
        """Discard the previous solution after a reset or discontinuous edit."""
        self._edge_force = np.zeros(len(self.edges))
        self._hinge_force = np.zeros(len(self.hinges))

    def angles(self):
        return _angles(self.x, self.hinges)

    def step(
        self,
        dt,
        *,
        gravity=(0, 0, -9.81),
        iterations=8,
        floor=-np.inf,
        forces=None,
        fluid=None,
        liquid=None,
        tank_origin=(0.0, 0.0, 0.0),
        _constraints=None,
    ):
        """Advance one step. A supplied fluid advances once alongside the sheet."""
        from ._wet_sheet import integrate

        stage = self._stages(
            dt,
            gravity=gravity,
            forces=forces,
            floor=floor,
            iterations=iterations,
            liquid=liquid,
            tank_origin=tank_origin,
            _constraints=_constraints,
            fluid=fluid,
        )
        integrate([stage], dt, gravity, liquid, tank_origin, _constraints, iterations)

    def _stages(
        self,
        dt,
        *,
        gravity,
        iterations,
        liquid,
        tank_origin,
        _constraints,
        forces=None,
        floor=-np.inf,
        fluid=None,
    ):
        # Stage the optional wet boundary, then yield after each dry projection.
        g = np.asarray(gravity, dtype=float)
        if (
            not np.isfinite(dt)
            or dt <= 0
            or not isinstance(iterations, int)
            or iterations < 1
            or g.shape != (3,)
            or not np.isfinite(g).all()
            or not floor < np.inf
        ):
            raise ValueError("Invalid integration settings")
        m = self.material
        w = np.where(self.pinned, 0.0, 1.0 / self.mass)
        v = self.v + dt * g
        if forces is not None:
            force = np.asarray(forces, dtype=float)
            if force.shape != self.x.shape or not np.isfinite(force).all():
                raise ValueError("Expected finite vertex forces [vertices, 3]")
            v += dt * w[:, None] * force
        if not np.isfinite(self.targets[self.pinned]).all():
            raise ValueError("Invalid pin target")
        v[self.pinned] = (self.targets[self.pinned] - self.x[self.pinned]) / dt
        if liquid is not None:
            from ._wet_sheet import Surface
            from .arm import _array

            if fluid is not None:
                raise ValueError("Choose either particle liquid or ambient fluid exchange")
            origin = _array(tank_origin, (3,))
            wet = np.zeros_like(self.x)
            yield Surface(self.x - origin, self.faces, v, w, m.thickness, wet)
        if fluid is not None:
            area, normals = _geometry(self.x, self.faces)
            centers = self.x[self.faces].mean(axis=1)
            # Measure slip before applying any gravity or buoyancy impulse.
            speed = np.where(self.pinned[:, None], v, self.v)[self.faces].mean(axis=1)
            impulse = fluid.exchange(centers, speed, normals, area, m, dt, g)
            dv = np.zeros_like(v)
            np.add.at(dv, self.faces, impulse[:, None, :] / 3)
            v += w[:, None] * dv

        x = self.x + dt * v
        x[self.pinned] = self.targets[self.pinned]
        le = self._edge_force * (self.warm_start * dt**2)
        lh = self._hinge_force * (self.warm_start * dt**2)
        if self.warm_start:
            _predict_forces(x, w, self.edges, self.hinges, le, lh)
        if _constraints is not None:
            _constraints.prepare(self, x, w)
            yield x, w
        rows = None
        passes = iterations if _constraints is None and self._features is None else 1
        for _ in range(iterations // passes):
            _project(
                x,
                w,
                self.edges,
                self.lengths,
                self.hinges,
                self.rest_angles,
                1 / (m.stretch * dt**2),
                1 / (m.bending * dt**2),
                passes,
                floor,
                le,
                lh,
            )
            if _constraints is not None:
                _constraints.solve(x)
            if self._features is not None:
                if rows is None:
                    rows = _self_contact.contacts(self.x, x, *self._features, m.thickness)
                _self_contact.project(self.x, x, w, m.thickness, self._self_friction, *rows)
            yield None
        if not np.all(np.isfinite(x)):
            raise FloatingPointError("Non-finite sheet state")
        if np.isfinite(m.yield_angle):
            # Perfect plasticity. Return the elastic part to the yield interval.
            delta = _wrap(_angles(x, self.hinges) - self.rest_angles)
            self.rest_angles += delta - np.clip(delta, -m.yield_angle, m.yield_angle)
            lh[np.abs(delta) > m.yield_angle] = 0.0
        self._edge_force[:] = le / dt**2
        self._hinge_force[:] = lh / dt**2
        self.v[:] = (x - self.x) / dt
        self.x[:] = x
        if liquid is not None:
            self.liquid_impulses[:] = wet
        else:
            self.liquid_impulses.fill(0.0)
