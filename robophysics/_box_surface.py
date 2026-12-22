"""Linearized contact patches between an oriented box and a deformable mesh."""

import numpy as np

from ._collision import _clip
from .contact import _add_row, _allocate_rows, _closest, _surface_jacobian
from .mesh import _box_axes


def _patch(triangle, half):
    """Return surface weights, box point, outward normal and gap in the box frame."""
    axes, low, high = _box_axes(triangle, half)
    gaps = np.maximum(low, -high)
    # Prefer the triangle normal at a tie so an internal edge on a flat
    # triangulated surface does not introduce a lateral impulse.
    best = np.flatnonzero(gaps >= gaps.max() - 1e-12)[0]
    n = axes[best] if low[best] > -high[best] else -axes[best]
    basis = np.eye(3)
    seen = []
    # Project the triangle along n onto each facing box face. Clipping the
    # preimage of each rectangle also captures edge crossings and a whole
    # jaw inside a single triangle, even when no mesh vertex touches it.
    for i in np.flatnonzero(abs(n) > 1e-10):
        plane = np.copysign(half[i], n[i])
        polygon = list(triangle)
        for k in range(3):
            if k == i:
                continue
            slope = n[k] / n[i]
            axis = basis[k] - slope * basis[i]
            for sign in (-1, 1):
                polygon = _clip(polygon, sign * axis, half[k] - sign * slope * plane)
        for p in polygon:
            if any(np.linalg.norm(p - q) < 1e-12 for q in seen):
                continue
            seen.append(p)
            gap = (p[i] - plane) / n[i]
            yield _closest(triangle, p), p - gap * n, n, gap


def prepare_box(
    arm, origins, rotations, body, center, rotation, half, offset, inv, dq, x, predicted, faces, w
):
    """Bound both moving shapes, then assemble rows at their contact points."""

    def jac(point):
        return _surface_jacobian(arm, origins, rotations, body, center, point)

    # The point Jacobian is affine in position. Advancing the three half
    # axes bounds all eight corners under the solver's linearized rotation.
    motion = jac(center) @ dq
    axes = rotation * half
    end = np.array([axis + jac(center + axis) @ dq - motion for axis in axes.T])
    extent = abs(axes).sum(axis=1)
    final = abs(end).sum(axis=0)
    lo = center + np.minimum(-extent, motion - final) - offset - 1e-12
    hi = center + np.maximum(extent, motion + final) + offset + 1e-12
    above = (np.minimum(x, predicted) > hi)[faces].all(axis=1)
    below = (np.maximum(x, predicted) < lo)[faces].all(axis=1)
    contacts = []
    for f in np.flatnonzero(~(above | below).any(axis=1)):
        local = (x[faces[f]] - center) @ rotation
        for weights, _, n, gap in _patch(local, half):
            contacts.append((f, weights, rotation @ n, gap - offset))

    rows = _allocate_rows(len(contacts), len(dq))
    used = 0
    for f, weights, normal, gap in contacts:
        point = weights @ x[faces[f]]
        used = _add_row(rows, used, f, weights, normal, gap, jac(point), inv, w[faces[f]])
    return rows, used
