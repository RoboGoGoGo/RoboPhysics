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


def features(count, faces, offset):
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    ids, sizes = primitives(count, edges, faces)
    # Interior tetrahedral vertices cannot make surface contact.
    keep = np.ones(len(ids), bool)
    keep[:count] = False
    keep[np.unique(faces)] = True
    return ids[keep] + offset, sizes[keep]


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
        if dist < 1e-14 or (solids and dist < 1e-12):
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
def _support(initial, indices, split, inward, open_start):
    """Orient a touching feature pair using the local solid interiors."""
    p = initial[indices]
    if split == 1:
        # Outer triangles have outward winding. A second face at the rim
        # can touch at the same vertex while facing the same direction.
        axis = np.cross(p[2] - p[1], p[3] - p[1])
        if indices[0] < open_start <= indices[1]:
            # A two-sided fixed triangle has no preferred winding.
            if _dot(axis, inward[indices[0]]) < 0:
                axis = -axis
        elif indices[0] < open_start and _dot(axis, inward[indices[0]]) <= 0:
            return np.zeros(3)
    else:
        axis = np.cross(p[1] - p[0], p[3] - p[2])
        a = inward[indices[0]] + inward[indices[1]]
        b = inward[indices[2]] + inward[indices[3]]
        if indices[0] >= open_start:
            a = -b
        elif indices[2] < open_start and _dot(axis, a) * _dot(axis, b) >= 0:
            return np.zeros(3)
        if _dot(axis, a) < 0:
            axis = -axis
    length = np.sqrt(_dot(axis, axis))
    if length < 1e-14:
        return np.zeros(3)
    return axis / length


@njit(cache=True)
def contacts(initial, x, ids, sizes, h, boundary=-1, inward=None, open_start=-1):
    """Sweep on the longest world axis, then test the overlapping feature pairs."""
    if open_start < 0:
        open_start = len(initial)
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
            hit, coeff, normal = _sweep(
                initial[indices], delta[indices], split, h, inward is not None
            )
            if hit:
                if inward is not None and _dot(normal, normal) == 0:
                    normal = _support(initial, indices, split, inward, open_start)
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
