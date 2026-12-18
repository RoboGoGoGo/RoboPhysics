"""Particle contact with a closed deforming solid, resolved on the APIC grid."""

import numpy as np

from ._backend import njit
from ._math import _cross, _dot
from .contact import _closest
from .liquid import _stencil


@njit(cache=True)
def _nearest(x, surface, dx, shape, reach):
    """Find one closest feature per liquid point using cell lists."""
    head = np.full(shape, -1, np.int64)
    link = np.empty(len(x), np.int64)
    for p in range(len(x)):
        cell = int(x[p, 0] / dx), int(x[p, 1] / dx), int(x[p, 2] / dx)
        link[p] = head[cell]
        head[cell] = p
    owner = np.full(len(x), -1, np.int64)
    squared = np.full(len(x), reach**2)
    bary = np.empty_like(x)
    normals = np.empty_like(x)
    lo = np.empty(3, np.int64)
    hi = np.empty(3, np.int64)
    for f in range(len(surface.faces)):
        tri = surface.x[surface.faces[f]]
        n = _cross(tri[1] - tri[0], tri[2] - tri[0])
        nn = _dot(n, n)
        if nn < 1e-26:
            raise ValueError("Degenerate wetted triangle")
        plane = _dot(tri[0], n)
        for a in range(3):
            low = min(tri[0, a], tri[1, a], tri[2, a]) - reach
            high = max(tri[0, a], tri[1, a], tri[2, a]) + reach
            lo[a] = max(0, int(np.floor(low / dx)))
            hi[a] = min(shape[a], 1 + int(np.floor(high / dx)))
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                for k in range(lo[2], hi[2]):
                    p = head[i, j, k]
                    while p >= 0:
                        # The distance to the infinite plane bounds the
                        # distance to any point on its triangle from below.
                        height = _dot(x[p], n) - plane
                        if height * height >= squared[p] * nn:
                            p = link[p]
                            continue
                        w = _closest(tri, x[p])
                        delta = x[p] - w @ tri
                        d2 = _dot(delta, delta)
                        if d2 < squared[p]:
                            owner[p] = f
                            squared[p] = d2
                            bary[p] = w
                            normals[p] = delta
                        p = link[p]
    return owner, squared, bary, normals


@njit(cache=True)
def project_solid(grid, dx, dt, volume, sound, x, velocity, retain, surface):
    # Half the nominal point spacing places the surface of a regular block
    # at its true boundary. The timestep limit bounds each side's travel.
    radius = 0.5 * volume ** (1 / 3)
    owner, squared, bary, normals = _nearest(x, surface, dx, grid.shape[:3], radius + 0.8 * dx)
    candidates = np.flatnonzero(owner >= 0)
    count = len(candidates)
    if not count:
        return
    nodes = np.empty((count, 27), np.int64)
    weights = np.empty((count, 27))
    response = np.zeros((count, 27))
    inv = np.zeros(count)
    bias = np.empty(count)
    flat = grid.reshape((-1, 4))
    for r in range(count):
        p = candidates[r]
        ids = surface.faces[owner[p]]
        a, b, c = surface.x[ids]
        outward = _cross(b - a, c - a)
        distance = np.sqrt(squared[p])
        if distance > 1e-13:
            normals[p] /= distance
            if _dot(outward, normals[p]) < -1e-12 * np.sqrt(_dot(outward, outward)):
                normals[p] *= -1
                distance = -distance
        else:
            length = np.sqrt(_dot(outward, outward))
            for k in range(3):
                normals[p, k] = outward[k] / length
        # Finite sweeps leave some drift in a patch of simultaneous contacts.
        # Restore overlap over two cell transit times at the acoustic speed.
        gap = distance - radius
        speed = gap / dt if gap >= 0 else max(-0.05, 0.5 * gap / dx) * sound
        # Include the retained particle velocity in the normal speed. The
        # subtracted initial grid velocity is already part of the field.
        bias[r] = speed + retain * _dot(velocity[p], normals[p])
        ix, wx, _ = _stencil(x[p, 0], dx)
        iy, wy, _ = _stencil(x[p, 1], dx)
        iz, wz, _ = _stencil(x[p, 2], dx)
        for i in range(3):
            inv[r] += bary[p, i] ** 2 * surface.inverse[ids[i]]
            for j in range(3):
                for k in range(3):
                    t = 9 * i + 3 * j + k
                    index = ((ix + i) * grid.shape[1] + iy + j) * grid.shape[2] + iz + k
                    w = wx[i] * wy[j] * wz[k]
                    nodes[r, t] = index
                    weights[r, t] = w
                    if flat[index, 3] > 0:
                        response[r, t] = w / flat[index, 3]
                        inv[r] += w * response[r, t]

    # Projected Gauss-Seidel with a nonnegative total impulse per point.
    # The grid and solid use the transpose of the two interpolations, so
    # both linear impulse and its moment balance at the particle position.
    multiplier = np.zeros(count)
    for sweep in range(8):
        changed = False
        for index in range(count):
            r = index if sweep % 2 == 0 else count - 1 - index
            p = candidates[r]
            ids = surface.faces[owner[p]]
            n = normals[p]
            rel = bias[r]
            for a in range(3):
                rel -= bary[p, a] * _dot(n, surface.velocity[ids[a]])
            for t in range(27):
                rel += weights[r, t] * _dot(n, flat[nodes[r, t]])
            impulse = max(-multiplier[r], -rel / inv[r])
            if impulse == 0:
                continue
            changed = True
            multiplier[r] += impulse
            for t in range(27):
                dv = impulse * response[r, t]
                for k in range(3):
                    flat[nodes[r, t], k] += dv * n[k]
            for a in range(3):
                vertex = ids[a]
                for k in range(3):
                    load = impulse * bary[p, a] * n[k]
                    surface.impulse[vertex, k] -= load
                    surface.velocity[vertex, k] -= surface.inverse[vertex] * load
        if not changed:
            break
