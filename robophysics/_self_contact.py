"""Swept thin-sheet contact and friction constraints for the position solver."""

import numpy as np

from ._backend import njit
from ._math import _dot
from .contact import _closest


def primitives(count, edges, faces):
    ids = np.full((count + len(edges) + len(faces), 3), -1, dtype=np.int64)
    ids[:count, 0] = np.arange(count)
    ids[count : count + len(edges), :2] = edges
    ids[count + len(edges) :] = faces
    return ids, (ids >= 0).sum(axis=1)


@njit(cache=True)
def _segments(x):
    # Minimize the squared distance over the two segment parameters.
    u, v, d = x[1] - x[0], x[3] - x[2], x[2] - x[0]
    a, b, c = _dot(u, u), _dot(u, v), _dot(v, v)
    if min(a, c) < 1e-26:
        raise ValueError("Collapsed edge during sheet contact")
    e, f = _dot(u, d), _dot(v, d)
    det = a * c - b * b
    s = min(1.0, max(0.0, (c * e - b * f) / det)) if det > 1e-14 * a * c else 0.0
    t = min(1.0, max(0.0, (b * s - f) / c))
    s = min(1.0, max(0.0, (e + b * t) / a))
    return np.array([1 - s, s, t - 1, -t])


@njit(cache=True)
def _sweep(start, delta, split, h, solids=False):
    # The plane normal at closest approach separates two convex primitives.
    # No point can close the gap faster than the fastest projected vertex pair.
    time = 0.0
    coeff = np.zeros(4)
    normal = np.zeros(3)
    for _ in range(32):
        x = start + time * delta
        if split == 1:
            coeff[0] = 1.0
            coeff[1:] = -_closest(x[1:], x[0])
        else:
            coeff = _segments(x)
        diff = coeff @ x
        dist = np.sqrt(_dot(diff, diff))
        if dist < 1e-14:
            if solids:
                if split == 2 and np.min(np.abs(coeff)) < 1e-10:
                    return False, coeff, normal
                # At a swept impact the preceding separating axis is
                # well defined. A resting contact needs a support plane.
                return True, coeff, normal
            raise ValueError("Intersecting sheet features have no initial separation")
        normal = diff / dist
        if dist <= h + max(1e-12, h * 1e-7):
            # Endpoint contacts are covered by vertex-triangle constraints.
            if split == 2 and np.min(np.abs(coeff)) < 1e-10:
                return False, coeff, normal
            return True, coeff, normal
        speed = delta @ normal
        closing = max(speed[split:]) - min(speed[:split])
        if closing <= 0.0 or dist - h > closing * (1.0 - time):
            return False, coeff, normal
        time += (dist - h) / closing
    # At grazing incidence use the last separating plane as a conservative bound.
    return True, coeff, normal


@njit(cache=True)
def _support(initial, indices, split, cut):
    """Find a separating plane through touching convex solid features."""
    p = initial[indices]
    if split == 1:
        axis = np.cross(p[2] - p[1], p[3] - p[1])
    else:
        axis = np.cross(p[1] - p[0], p[3] - p[2])
    length = np.sqrt(_dot(axis, axis))
    if length < 1e-14:
        return np.zeros(3)
    n = axis / length
    forward, reverse = True, True
    # All vertices of each body must be on its own side of the plane.
    for i in range(len(initial)):
        d = _dot(initial[i], n) - _dot(p[0], n)
        if (i < cut) != (indices[0] < cut):
            d = -d
        forward = forward and d >= -1e-12
        reverse = reverse and d <= 1e-12
        if not (forward or reverse):
            break
    if forward:
        return n
    if reverse:
        return -n
    # For example, a tangential side wall at the edge of a flat patch.
    return np.zeros(3)


@njit(cache=True)
def contacts(initial, x, ids, sizes, h, boundary=-1, solid_cut=0):
    """Sweep on the longest world axis, then test the overlapping feature pairs."""
    lo = np.empty((len(ids), 3))
    hi = np.empty_like(lo)
    for i in range(len(ids)):
        for k in range(3):
            low, high = np.inf, -np.inf
            for t in range(sizes[i]):
                v = ids[i, t]
                low = min(low, initial[v, k], x[v, k])
                high = max(high, initial[v, k], x[v, k])
            lo[i, k] = low
            hi[i, k] = high + h + 1e-12
    axis = np.argmax(np.array([np.max(hi[:, k]) - np.min(lo[:, k]) for k in range(3)]))
    order = np.argsort(lo[:, axis])
    pairs = []
    ambiguous = False
    delta = x - initial
    indices = np.empty(4, dtype=np.int64)
    for left, a in enumerate(order):
        for right in range(left + 1, len(order)):
            b = order[right]
            if lo[b, axis] > hi[a, axis]:
                break
            if boundary >= 0 and (a < boundary) == (b < boundary):
                continue
            if sizes[a] + sizes[b] != 4:
                continue
            overlap = True
            for k in range(3):
                if lo[a, k] > hi[b, k] or lo[b, k] > hi[a, k]:
                    overlap = False
                    break
            if not overlap:
                continue
            i, j = (a, b) if sizes[a] <= sizes[b] else (b, a)
            split = sizes[i]
            adjacent = False
            for u in range(split):
                indices[u] = ids[i, u]
                for v in range(4 - split):
                    indices[split + v] = ids[j, v]
                    if ids[i, u] == ids[j, v]:
                        adjacent = True
            if adjacent:
                continue
            hit, coeff, normal = _sweep(initial[indices], delta[indices], split, h, solid_cut > 0)
            if hit:
                if solid_cut > 0 and _dot(normal, normal) == 0:
                    normal = _support(initial, indices, split, solid_cut)
                    if _dot(normal, normal) == 0:
                        ambiguous = True
                        continue
                pairs.append((indices.copy(), coeff, normal))
    if ambiguous and not len(pairs):
        raise ValueError("Coincident solid features have no separating plane")
    nodes = np.empty((len(pairs), 4), dtype=np.int64)
    weights = np.empty((len(pairs), 4))
    normals = np.empty((len(pairs), 3))
    for i in range(len(pairs)):
        nodes[i], weights[i], normals[i] = pairs[i]
    return nodes, weights, normals, np.zeros_like(normals)


@njit(cache=True)
def project(initial, x, w, h, friction, nodes, weights, normals, multipliers):
    """Project unilateral thickness and Coulomb slip while preserving action/reaction."""
    for row in range(len(nodes)):
        idx, c, n = nodes[row], weights[row], normals[row]
        inv = 0.0
        separation = np.zeros(3)
        relative = np.zeros(3)
        for j in range(4):
            v = idx[j]
            inv += w[v] * c[j] * c[j]
            for k in range(3):
                separation[k] += c[j] * x[v, k]
                relative[k] += c[j] * (x[v, k] - initial[v, k])
        if inv == 0.0:
            continue
        old = multipliers[row]
        pn = _dot(old, n)
        load = max(0.0, pn + (h - _dot(separation, n)) / inv)
        tangent = old - pn * n - (relative - _dot(relative, n) * n) / inv
        length = np.sqrt(_dot(tangent, tangent))
        if length > friction * load:
            tangent *= friction * load / length
        update = load * n + tangent
        for j in range(4):
            v = idx[j]
            for k in range(3):
                x[v, k] += w[v] * c[j] * (update[k] - old[k])
        multipliers[row] = update
