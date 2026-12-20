"""Batched convex component queries. All candidate counts are graph-static."""

from itertools import product

import numpy as np

from ._batch_arm import cross, dot, mv


def components(batch, solid):
    if solid is None:
        return ()
    parts = []
    for vertices, normals, _, indices in solid.parts:
        tri = solid.triangles[indices]
        edges = np.unique(
            np.sort(
                np.stack(
                    (solid.faces[indices], np.roll(solid.faces[indices], -1, axis=1)), 2
                ).reshape(-1, 2),
                axis=1,
            ),
            axis=0,
        )
        parts.append(
            tuple(
                batch._array(np.array(a))
                for a in (vertices, normals, tri[:, 0], solid.vertices[edges], tri)
            )
        )
    return tuple(parts)


def sphere_distance(s, site, p, part):
    """Signed distance and outward normal for a sphere center and one convex piece."""
    xp = s.xp
    _, normal, origin, edges, tri = part
    local = mv(site.rotation.swapaxes(-1, -2), p - site.center)
    plane = dot(local[:, None] - origin, normal)
    face = xp.argmax(plane, -1)
    depth = plane[s.lanes, face]
    # If the closest supporting plane projects outside its polygon, the
    # closest point must lie on an edge or another triangle's interior.
    a = edges[:, 0]
    d = edges[:, 1] - a
    t = xp.clip(dot(local[:, None] - a, d) / dot(d, d), 0.0, 1.0)
    delta = local[:, None] - a - t[..., None] * d
    edge = xp.argmin(dot(delta, delta), -1)
    offset = delta[s.lanes, edge]
    ring = xp.roll(tri, -1, 1) - tri
    tests = cross(xp, normal[:, None], ring)
    valid = (dot(tests, local[:, None, None] - tri) >= -1.0e-14).all(-1)
    dist = xp.where(valid & (plane >= 0), plane, np.inf)
    i = xp.argmin(dist, -1)
    value = dist[s.lanes, i]
    length = xp.sqrt(dot(offset, offset))
    use = value <= length
    axis = xp.where(use[:, None], normal[i], offset / xp.where(length > 0, length, 1.0)[:, None])
    axis = xp.where((depth <= 0)[:, None], normal[face], axis)
    return xp.where(depth <= 0, depth, xp.minimum(value, length)), mv(site.rotation, axis)


def prepare_box(batch):
    signs = np.array(list(product((-1.0, 1.0), repeat=3)))
    edges = np.array(
        [[a, b] for i, a in enumerate(signs) for b in signs[:i] if np.sum(a != b) == 1]
    )
    return tuple(batch._array(x) for x in (signs, edges, np.vstack([np.eye(3), -np.eye(3)])))


def _world(s, site, part):
    if part is None:
        signs, edges, n = s.box_data
        v, o, e = signs * site.half, n * site.half, edges * site.half
    else:
        v, n, o, e, _ = part
    rt = site.rotation.swapaxes(-1, -2) + s.batch._zero[:, None, None]
    center = site.center[..., None, :]
    return v @ rt + center, n @ rt, o @ rt + center, e[:, 0] @ rt + center, e[:, 1] @ rt + center


def _clip_edges(s, a, b, shift):
    """Intersect each segment of a shifted polyhedron with the planes of b."""
    xp = s.xp
    _, n, o, _, _ = b
    p = a[3] + shift[:, None]
    d = a[4] - a[3]
    limit = dot(n, o)[:, None] - p @ n.swapaxes(-1, -2)
    rate = d @ n.swapaxes(-1, -2)
    flat = xp.abs(rate) < 1e-12
    t = limit / xp.where(flat, 1.0, rate)
    lo = xp.amax(xp.where(rate < -1e-12, t, 0.0), -1)
    hi = xp.amin(xp.where(rate > 1e-12, t, 1.0), -1)
    valid = (lo <= hi + 1e-8) & ~(flat & (limit < -1e-9)).any(-1)
    return p + xp.clip((lo + hi) * 0.5, 0.0, 1.0)[..., None] * d, valid


def convex_pair(s, a, b):
    """SAT and representative point from the clipped touching features."""
    xp = s.xp
    va, na, _, p, q = a
    vb, nb, _, r, t = b
    u, v = q - p, t - r
    u = u / xp.sqrt(dot(u, u))[..., None]
    v = v / xp.sqrt(dot(v, v))[..., None]
    best = s.batch._zero - np.inf
    axis = s.zero3

    # Tile the cross products to bound temporary projection storage.
    def axes():
        yield na
        yield nb
        for i in range(0, u.shape[1], 16):
            for j in range(0, v.shape[1], 16):
                yield cross(xp, u[:, i : i + 16, None], v[:, None, j : j + 16]).reshape(
                    -1, min(16, u.shape[1] - i) * min(16, v.shape[1] - j), 3
                )

    for raw in axes():
        length = xp.sqrt(dot(raw, raw))
        directions = raw / xp.where(length > 1e-9, length, 1.0)[..., None]
        pa = directions @ va.swapaxes(-1, -2)
        pb = directions @ vb.swapaxes(-1, -2)
        left = xp.amin(pa, -1) - xp.amax(pb, -1)
        right = xp.amin(pb, -1) - xp.amax(pa, -1)
        gap = xp.where(length > 1e-9, xp.maximum(left, right), -np.inf)
        i = xp.argmax(gap, -1)
        g = gap[s.lanes, i]
        orientation = xp.where(left[s.lanes, i] >= right[s.lanes, i], 1.0, -1.0)
        axis = xp.where(
            (g > best + 1e-10)[:, None], directions[s.lanes, i] * orientation[:, None], axis
        )
        best = xp.maximum(best, g)
    shift = best[:, None] * axis
    x, m = _clip_edges(s, a, b, -shift)
    y, k = _clip_edges(s, b, a, shift)
    points = xp.concatenate((x + 0.5 * shift[:, None], y - 0.5 * shift[:, None]), 1)
    valid = xp.concatenate((m, k), 1)
    count = valid.sum(-1)
    mean = (points * valid[..., None]).sum(1) / xp.where(count > 0, count, 1)[:, None]
    ia = xp.argmin(dot(va, axis[:, None]), -1)
    ib = xp.argmax(dot(vb, axis[:, None]), -1)
    fallback = (va[s.lanes, ia] + vb[s.lanes, ib]) * 0.5
    return xp.where((count > 0)[:, None], mean, fallback), axis, best


def pairs(s, a, b):
    for lpart in a.parts or (None,):
        if b.radius is not None:
            distance, n = sphere_distance(s, a, b.center, lpart)
            yield b.center - 0.5 * (distance + b.radius)[:, None] * n, -n, distance - b.radius
            continue
        for rpart in b.parts or (None,):
            if a.radius is not None:
                distance, n = sphere_distance(s, b, a.center, rpart)
                yield a.center - 0.5 * (distance + a.radius)[:, None] * n, n, distance - a.radius
            else:
                yield convex_pair(s, _world(s, a, lpart), _world(s, b, rpart))


def facets(batch, mesh):
    """A two-sided triangle is a zero-thickness prism with five half spaces."""
    parts = []
    for tri in mesh.vertices[mesh.faces]:
        end = np.roll(tri, -1, axis=0)
        edges = end - tri
        normal = np.cross(edges[0], edges[1])
        normal /= np.linalg.norm(normal)
        side = np.cross(edges, normal)
        side /= np.linalg.norm(side, axis=1)[:, None]
        planes = np.vstack([normal, -normal, side])
        points = np.vstack([tri[0], tri[0], tri])
        parts.append(
            tuple(
                batch._array(x)
                for x in (tri, planes, points, np.stack((tri, end), axis=1), tri[None])
            )
        )
    return tuple(parts)


def triangle_distance(s, part, center):
    """Closest point over the three edge segments and the triangle interior."""
    xp = s.xp
    tri, planes, _, edges, _ = part
    normal = planes[0]
    side = planes[2:]
    rel = center[:, None] - tri
    inside = (dot(rel, side) <= 1e-14).all(-1)
    signed = dot(center - tri[0], normal)
    v = edges[:, 1] - tri
    t = xp.clip(dot(v, rel) / dot(v, v), 0.0, 1.0)
    offset = rel - t[..., None] * v
    index = xp.argmin(dot(offset, offset), -1)
    diff = offset[s.lanes, index]
    length = xp.sqrt(dot(diff, diff))
    face = xp.where((signed < 0)[:, None], -normal, normal)
    unit = xp.where(
        (inside | (length < 1.0e-14))[:, None],
        face,
        diff / xp.where(length > 0, length, 1.0)[:, None],
    )
    return xp.where(inside, xp.abs(signed), length), unit
