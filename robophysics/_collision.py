"""Sweep-and-prune and contact manifolds for moving spheres and oriented boxes."""

import numpy as np

from ._backend import njit
from ._math import _dot, _transpose


def flight_time(xp, dt, gap, normal, mu, first, second):
    """Pre-impact travel for a smooth or central sphere collision."""
    relative = first[..., :3]
    spinning = (first[..., 3:] != 0).any(-1)
    if second is not None:
        relative = relative - second[..., :3]
        spinning = spinning | (second[..., 3:] != 0).any(-1)
    closing = (relative * normal).sum(-1)
    tangent = relative - closing[..., None] * normal
    central = ~spinning & ((tangent * tangent).sum(-1) < 1e-24)
    smooth = bool(mu == 0) if np.isscalar(mu) else mu == 0
    valid = (gap > 1e-7) & (closing < 0) & (central | smooth)
    return xp.clip(xp.where(valid, gap, 0.0) / xp.where(valid, -closing, 1.0), 0.0, dt)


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


def _sparse_pairs(ranges):
    """Choose a sweep axis for large scenes, keeping the stable x solver order."""
    count = len(ranges)
    low = np.stack([r[0] for r in ranges])
    high = np.stack([r[1] for r in ranges])
    order = np.argsort(low, axis=0, kind="stable")
    # Count preceding starts minus strictly earlier ends in each sweep.
    # Ties at the end point are resting contacts.
    work = []
    for axis in range(3):
        left = low[order[:, axis], axis]
        past = np.searchsorted(np.sort(high[:, axis]), left, side="left")
        work.append(count * (count - 1) // 2 - int(past.sum()))
    axis = int(np.argmin(work))
    if work[axis] == 0:
        return ()
    # Fall back to streaming in x when sorting cannot help or could
    # require buffering a quadratic number of overlapping pairs.
    if axis == 0 or work[axis] > 64 * count:
        return None
    rank = np.empty(count, dtype=np.intp)
    rank[order[:, 0]] = np.arange(count)
    indices = order[:, axis]
    left = low[indices, axis]
    end = np.searchsorted(left, high[indices, axis], side="right")
    u, v = (axis + 1) % 3, (axis + 2) % 3
    matches = []
    for k, i in enumerate(indices.tolist()):
        for j in indices[k + 1 : end[k]].tolist():
            if (
                low[i, u] <= high[j, u]
                and high[i, u] >= low[j, u]
                and low[i, v] <= high[j, v]
                and high[i, v] >= low[j, v]
            ):
                matches.append((min(i, j), max(i, j)))
    matches.sort(
        key=lambda pair: (max(rank[pair[0]], rank[pair[1]]), min(rank[pair[0]], rank[pair[1]]))
    )
    return matches


def overlapping_pairs(bodies, motion, padding):
    """Conservative swept AABBs. Include resting contacts."""
    ranges = []
    for i, b in enumerate(bodies):
        extent = b.radius if b.radius is not None else abs(b.rotation) @ b.half + padding[i]
        end = b.position + motion[i]
        lo = np.minimum(b.position, end) - extent - 1e-7
        hi = np.maximum(b.position, end) + extent + 1e-7
        ranges.append((lo, hi, i))
    if len(ranges) >= 64:
        matches = _sparse_pairs(ranges)
        if matches is not None:
            yield from matches
            return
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


def _face_contacts(ref, other, index, n, *, interior=False):
    # Clip the opposing face by the four lateral planes of the reference face.
    center = ref.position + n * ref.half[index]
    projections = other.rotation.T @ n
    j = np.argmax(abs(projections))
    origin = (
        other.position - center - np.sign(projections[j]) * other.half[j] * other.rotation[:, j]
    )
    u, v = [other.rotation[:, k] * other.half[k] for k in range(3) if k != j]
    polygon = [origin - u - v, origin + u - v, origin + u + v, origin - u + v]
    if interior:
        for p in polygon:
            gap = p @ n
            yield center + p - 0.5 * gap * n, gap
        return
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


@njit(cache=True)
def _interior_face(pa, ra, ha, pb, rb, hb, motion):
    """Return signed one-based index of a fully supporting face, else zero.

    At penetration p the deepest vertex stays inside A for every translation
    shorter than p if its lateral margins exceed p and A is at least 2p
    thick. Sliding B by p along the normal then attains the minimum.
    For separation, require the same vertex to enter A by the end of the
    translation so no other swept separating axis could reject this pair.
    """
    if min(hb[0], hb[1], hb[2]) <= 1e-9:
        return 0
    a = _transpose(ra)
    b = _transpose(rb)
    delta = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
    facing = 0
    edge_margin = np.inf
    depth = 0.0
    for k in range(3):
        offset = _dot(a[k], delta)
        extent = 0.0
        for j in range(3):
            extent += abs(_dot(a[k], b[j])) * hb[j]
        margin = ha[k] - abs(offset) - extent
        shift = _dot(a[k], motion)
        if margin > 1e-7:
            edge_margin = min(edge_margin, margin - abs(shift))
            continue
        if facing:
            return 0
        sign = 1 if offset > 0 else -1
        facing = sign * (k + 1)
        depth = ha[k] - abs(offset) + extent
        if depth < 0 and depth - sign * shift < 1e-9:
            return 0
        if max(depth, 0.0) + abs(shift) >= ha[k] - 1e-7:
            return 0
    if edge_margin <= max(0.0, depth) + 1e-7:
        return 0
    return facing


def _boxes(a, b, relative_motion, padding):
    face = _interior_face(
        a.position, a.rotation, a.half, b.position, b.rotation, b.half, relative_motion
    )
    if face:
        index = abs(face) - 1
        normal = a.rotation[:, index] * (1.0 if face > 0 else -1.0)
        for point, gap in _face_contacts(a, b, index, normal, interior=True):
            yield point, normal, gap
        return
    yield from _separating_axes(a, b, relative_motion, padding)


def _separating_axes(a, b, relative_motion, padding):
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


def manifold(a, b, relative_motion, padding, *, continuous=False):
    """Return world point, normal from a toward b, and signed separation."""
    if getattr(a, "capsule", None) or getattr(b, "capsule", None):
        from ._capsule import contact

        first, second, sign = (a, b, 1.0) if getattr(a, "capsule", None) else (b, a, -1.0)
        cap = getattr(second, "capsule", None)
        if cap or getattr(second, "solid", None) is None:
            point, normal, gap = contact(
                np,
                np.eye(3),
                first.position,
                first.capsule,
                second.position,
                second.radius,
                getattr(second, "half", None),
                second.rotation,
                cap,
            )
            yield point, sign * normal, gap
            return
    if getattr(a, "solid", None) is not None or getattr(b, "solid", None) is not None:
        from .solid import solid_contacts

        yield from solid_contacts(a, b, relative_motion, padding)
    elif a.radius is None and b.radius is None:
        yield from _boxes(a, b, relative_motion, padding)
    else:
        sphere, other, sign = (a, b, 1.0) if b.radius is None else (b, a, -1.0)
        distance, normal = sphere_plane(
            other,
            sphere.position,
            sphere.radius,
            -sign * relative_motion,
            padding,
            continuous=continuous,
        )
        if not np.isfinite(distance):
            return
        yield (
            sphere.position + 0.5 * (distance + sphere.radius) * normal,
            sign * normal,
            distance - sphere.radius,
        )


def sweep_primitive(shape, center, radius, motion):
    """First translating sphere hit on a fixed box or sphere. Normal points out."""
    from .mesh import _root, _sweep

    offset = center - shape.position
    if shape.radius is not None:
        total = radius + shape.radius
        t = 0.0 if offset @ offset <= total**2 else _root(offset, motion, total)
        if t > 1:
            return None
        n = offset + t * motion
        norm = np.linalg.norm(n)
        if norm < 1e-14:
            raise ValueError("Coincident sphere centers")
        return t, n / norm
    start = shape.rotation.T @ offset
    if np.all(abs(start) <= shape.half):
        return 0.0, -distance(shape, center)[1]
    shift = shape.rotation.T @ motion
    # Test all face triangles including rounded edge and corner regions.
    best = np.inf
    for k in range(3):
        for sign in (-1, 1):
            corners = np.array([[sign, -1, -1], [sign, 1, -1], [sign, 1, 1], [sign, -1, 1]])
            corners = np.roll(corners, k, axis=1) * shape.half
            for ids in ([0, 1, 2], [0, 2, 3]):
                t, n, _ = _sweep(corners[ids], start, shift, radius)
                if t < best:
                    best, axis = t, n
    return (best, shape.rotation @ axis) if best <= 1 else None


def sphere_plane(shape, center, radius, motion, padding=0.0, *, continuous=False):
    """Speculative contact against the tangent plane at first impact."""
    d, inward = distance(shape, center)
    gap = d - radius
    if continuous and gap > 1.0e-7 and gap <= inward @ motion + 1.0e-12:
        hit = sweep_primitive(shape, center, radius, motion)
        if hit is not None:
            t, outward = hit
            return radius - t * (outward @ motion), -outward
        if not padding:
            return np.inf, inward
    return d, inward
