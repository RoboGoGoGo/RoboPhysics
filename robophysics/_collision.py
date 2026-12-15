"""Sweep-and-prune and contact manifolds for moving spheres and oriented boxes."""

import numpy as np


def distance(body, center):
    """Signed distance to this body and inward normal at a probe center."""
    delta = body.position - center
    if body.radius is not None:
        d = np.linalg.norm(delta)
        if d < 1e-14:
            raise ValueError("Coincident sphere centers")
        return d - body.radius, delta / d
    local = body.rotation.T @ (-delta)
    diff = np.clip(local, -body.half, body.half) - local
    d = np.linalg.norm(diff)
    if d > 1e-14:
        return d, body.rotation @ (diff / d)
    clearance = body.half - abs(local)
    k = np.argmin(clearance)
    return -clearance[k], body.rotation[:, k] * (-1 if local[k] >= 0 else 1)


def overlapping_pairs(bodies, motion, padding):
    """Conservative swept AABBs, sorted along x. Include resting contacts."""
    ranges = []
    for i, b in enumerate(bodies):
        extent = b.radius if b.radius is not None else abs(b.rotation) @ b.half + padding[i]
        end = b.position + motion[i]
        lo = np.minimum(b.position, end) - extent - 1e-7
        hi = np.maximum(b.position, end) + extent + 1e-7
        ranges.append((lo, hi, i))
    active = []
    for lo, hi, i in sorted(ranges, key=lambda item: item[0][0]):
        active = [r for r in active if r[1][0] >= lo[0]]
        for start, stop, j in active:
            if all(lo[k] <= stop[k] and start[k] <= hi[k] for k in (1, 2)):
                yield min(i, j), max(i, j)
        active.append((lo, hi, i))


def _clip(vertices, axis, limit):
    if not vertices:
        return []
    result = []
    p = vertices[-1]
    a = p @ axis - limit
    for q in vertices:
        b = q @ axis - limit
        if (a < 0 < b) or (b < 0 < a):
            result.append(p + (q - p) * (a / (a - b)))
        if b <= 0:
            result.append(q)
        p, a = q, b
    return result


def _face_contacts(ref, other, index, n):
    # Clip the opposing face by the four lateral planes of the reference face.
    center = ref.position + n * ref.half[index]
    projections = other.rotation.T @ n
    j = np.argmax(abs(projections))
    origin = (
        other.position - center - np.sign(projections[j]) * other.half[j] * other.rotation[:, j]
    )
    u, v = [other.rotation[:, k] * other.half[k] for k in range(3) if k != j]
    polygon = [origin - u - v, origin + u - v, origin + u + v, origin - u + v]
    for k in range(3):
        if k != index:
            for sign in (-1, 1):
                polygon = _clip(polygon, sign * ref.rotation[:, k], ref.half[k])
    points = []
    for p in polygon:
        gap = p @ n
        point = center + p - 0.5 * gap * n
        if not any(np.linalg.norm(point - q) < 1e-10 for q in points):
            points.append(point)
            yield point, gap


def _edge_center(body, axis, n):
    signs = np.where(body.rotation.T @ n >= 0, 1.0, -1.0)
    signs[axis] = 0.0
    return body.position + body.rotation @ (signs * body.half)


def _boxes(a, b, relative_motion, padding):
    # The separating axes are the six face normals and nine edge cross-products.
    delta = b.position - a.position
    axes = [*a.rotation.T, *b.rotation.T]
    cross = np.cross(a.rotation.T[:, None, :], b.rotation.T[None, :, :]).reshape(9, 3)
    lengths = np.linalg.norm(cross, axis=1)
    valid = np.flatnonzero(lengths > 1e-8)
    axes = np.vstack((axes, cross[valid] / lengths[valid, None]))
    distances = axes @ delta
    gaps = abs(distances) - abs(axes @ a.rotation) @ a.half - abs(axes @ b.rotation) @ b.half
    if np.any(gaps > abs(axes @ relative_motion) + padding + 1e-7):
        return
    # Prefer a face over a nearly parallel edge for resting box stacks.
    best = int(np.argmax(gaps[:6]))
    edge = int(np.argmax(gaps))
    if gaps[edge] > gaps[best] + 1e-7:
        best = edge
    normal = axes[best] * (1.0 if distances[best] >= 0 else -1.0)
    if best < 6:
        ref, other, n = (a, b, normal) if best < 3 else (b, a, -normal)
        for point, gap in _face_contacts(ref, other, best % 3, n):
            yield point, normal, gap
    else:
        i, j = divmod(int(valid[best - 6]), 3)
        p, q = _edge_center(a, i, normal), _edge_center(b, j, -normal)
        u, v = a.rotation[:, i], b.rotation[:, j]
        d = q - p
        uv = u @ v
        s = np.clip((u @ d - uv * (v @ d)) / lengths[valid[best - 6]] ** 2, -a.half[i], a.half[i])
        t = np.clip(uv * s - v @ d, -b.half[j], b.half[j])
        s = np.clip(u @ d + uv * t, -a.half[i], a.half[i])
        yield 0.5 * (p + s * u + q + t * v), normal, gaps[best]


def manifold(a, b, relative_motion, padding):
    """Return world point, normal from a toward b, and signed separation."""
    if a.radius is None and b.radius is None:
        yield from _boxes(a, b, relative_motion, padding)
    else:
        sphere, other, sign = (a, b, 1.0) if a.radius is not None else (b, a, -1.0)
        distance, normal = other._distance(sphere.position)
        yield (
            sphere.position + 0.5 * (distance + sphere.radius) * normal,
            sign * normal,
            distance - sphere.radius,
        )
