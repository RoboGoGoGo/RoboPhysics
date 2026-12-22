"""Frictionless sheets and closed deforming boundaries on a quadratic APIC grid."""

from typing import NamedTuple

import numpy as np

from ._backend import njit
from ._math import _cross, _dot


class Surface(NamedTuple):
    x: np.ndarray
    faces: np.ndarray
    velocity: np.ndarray
    inverse: np.ndarray
    thickness: float | None
    impulse: np.ndarray


def project_materials(stages, predicted, seams, impulses, dt):
    """One pass across all surface constraints and coincident vertices."""
    for stage in stages:
        next(stage)
    for k, (a, i, b, j, compliance) in enumerate(seams):
        x, w = predicted[a]
        y, u = predicted[b]
        alpha = compliance / dt**2
        delta = (y[j] - x[i] - alpha * impulses[k]) / (w[i] + u[j] + alpha)
        x[i] += w[i] * delta
        y[j] -= u[j] * delta
        impulses[k] += delta


def integrate(stages, dt, gravity, liquid, tank_origin, constraints, iterations, seams=()):
    """One fluid transfer, followed by interleaved constraint projections."""
    if liquid is not None:
        from .arm import _array

        origin = _array(tank_origin, (3,))
        surfaces = [next(stage) for stage in stages]
        if constraints is None:
            reaction = liquid._advance(dt, gravity, (), np.empty((0, 0)), membrane=surfaces)
        else:
            reaction = constraints.liquid_impulses(liquid, dt, origin, membrane=surfaces)
    impulses = np.zeros((len(seams), 3))
    if constraints is not None:
        # Prepare all manifolds from the same pre-contact robot state.
        predicted = [next(stage) for stage in stages]
        for _ in range(iterations):
            project_materials(stages, predicted, seams, impulses, dt)
        bounds = constraints.bounds
        dq = constraints.dq
        if not np.isfinite(dq).all() or (
            bounds is not None
            and (np.any(dq < bounds[:, 0] - 1e-10) or np.any(dq > bounds[:, 1] + 1e-10))
        ):
            raise FloatingPointError("Unresolved material contact joint limits")
    # Resume each generator to check the final deformation and publish its state.
    for stage in stages:
        for _ in stage:
            if constraints is not None:
                raise RuntimeError("Mismatched material iteration count")
    if liquid is not None:
        liquid._commit(reaction, np.empty((0, 6)))
    return impulses / dt


@njit(cache=True)
def project(grid, dx, sheet, offsets):
    """Bind each nearby interior node to at most one projected triangle."""
    # Include the bracketing grid nodes even for subcell sheet thickness.
    # At exact grid alignment the coincident layer alone suffices.
    half = max(dx, 0.5 * (dx + sheet.thickness))
    best = np.full(grid.shape[:3], np.inf)
    owner = np.full(grid.shape[:3], -1, np.int32)
    normals = np.empty((len(sheet.faces), 3))
    candidates = []
    for f in range(len(sheet.faces)):
        ia, ib, ic = sheet.faces[f]
        a, b, c = sheet.x[ia], sheet.x[ib], sheet.x[ic]
        ab, ac = b - a, c - a
        raw = _cross(ab, ac)
        length = np.sqrt(_dot(raw, raw))
        if length < 1e-13:
            raise ValueError("Degenerate surface triangle in liquid")
        # Gradients of the two nonconstant barycentric coordinates.
        du, dv = _cross(ac, raw), _cross(raw, ab)
        lower = np.empty(3, np.int64)
        upper = np.empty(3, np.int64)
        for k in range(3):
            normals[f, k] = raw[k] / length
            # Leave boundary nodes under the sole control of the tank.
            lower[k] = max(2, 1 + int(np.floor((min(a[k], b[k], c[k]) - half) / dx)))
            upper[k] = min(grid.shape[k] - 2, 2 + int(np.ceil((max(a[k], b[k], c[k]) + half) / dx)))
        for i in range(lower[0], upper[0]):
            for j in range(lower[1], upper[1]):
                for k in range(lower[2], upper[2]):
                    if grid[i, j, k, 3] <= 0:
                        continue
                    r = ((i - 1) * dx - a[0], (j - 1) * dx - a[1], (k - 1) * dx - a[2])
                    distance = _dot(r, normals[f])
                    if abs(distance) >= half - 1e-12 * dx or abs(distance) >= best[i, j, k]:
                        continue
                    u = _dot(r, du) / (length * length)
                    v = _dot(r, dv) / (length * length)
                    if min(1 - u - v, u, v) < -1e-10:
                        continue
                    owner[i, j, k] = f
                    best[i, j, k] = abs(distance)
                    candidates.append((i, j, k, f, u, v, distance))
    for i, j, k, f, u, v, distance in candidates:
        if f != owner[i, j, k]:
            continue
        normal = normals[f]
        node = grid[i, j, k]
        weights = 1 - u - v, u, v
        relative = _dot(node, normal)
        inv = 1 / node[3]
        for a in range(3):
            p = sheet.faces[f, a]
            relative -= weights[a] * _dot(sheet.velocity[p], normal)
            inv += weights[a] ** 2 * sheet.inverse[p]
        # The nearest node may be beyond the surface even when all liquid
        # contributing to it is on the approaching side.
        side = distance + _dot(offsets[i, j, k], normal) / node[3]
        if abs(side) > 1e-13 and side * relative >= 0:
            continue
        # A centered liquid sample shares its normal velocity.
        for component in range(3):
            impulse = relative / inv * normal[component]
            node[component] -= impulse / node[3]
            for a in range(3):
                p = sheet.faces[f, a]
                load = weights[a] * impulse
                sheet.impulse[p, component] += load
                sheet.velocity[p, component] += sheet.inverse[p] * load
