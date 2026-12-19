"""Fixed-size oriented box manifolds and attitude drift for NumPy and CUDA."""

import numpy as np

from ._batch_arm import cross, dot, mv, skew


def drift(solver, frame, inertia, momentum):
    """Implicit midpoint in body coordinates, followed by a Cayley rotation."""
    xp = solver.xp
    p0 = mv(frame.swapaxes(-1, -2), momentum)
    p = p0
    scale = 0.5 * solver.dt / inertia
    for _ in range(16):
        next_p = p0 + cross(xp, p, scale * p)
        residual = p - next_p
        p = next_p
    solver.batch._bad |= dot(residual, residual) > 1e-24 * dot(p0, p0)
    h = scale * p
    K = skew(xp, h)
    return frame @ (solver.identity + (K + K @ K) * (2 / (1 + dot(h, h)))[:, None, None])


def _clip(s, poly, count, n, limit):
    """Clip a convex polygon by one plane. One extra vertex suffices per cut."""
    xp, lanes = s.xp, s.lanes
    width = poly.shape[1]
    ids = s.slots[:width]
    valid = ids < count[:, None]
    prev = poly[lanes[:, None], xp.where(ids == 0, count[:, None] - 1, ids - 1)]
    a = dot(prev, n[:, None]) - limit[:, None]
    b = dot(poly, n[:, None]) - limit[:, None]
    crossing = valid & (a * b < 0)
    inside = valid & (b <= 0)
    frac = xp.where(crossing, a, 0.0) / xp.where(crossing, a - b, 1.0)
    cuts = prev + frac[..., None] * (poly - prev)
    points = xp.stack((cuts, poly), 2).reshape(-1, 2 * width, 3)
    keep = xp.stack((crossing, inside), 2).reshape(-1, 2 * width)
    order = xp.argsort(s.slots[: 2 * width] + (~keep) * (2 * width), -1)
    return points[lanes[:, None], order[:, : width + 1]], keep.sum(-1)


def _edge(s, site, axis, n, rotation):
    local = mv(rotation.swapaxes(-1, -2), n)
    signs = s.xp.where(local >= 0, 1.0, -1.0) * (1 - s.identity[axis])
    return (
        site.center + mv(rotation, signs * site.half),
        rotation[s.lanes, :, axis],
        site.half[axis],
    )


def box_contacts(s, a, b):
    """Return point, normal toward a, gap. Mask unused rows with infinite gap."""
    xp, lanes = s.xp, s.lanes
    ra = a.rotation + s.batch._zero[:, None, None]
    rb = b.rotation + s.batch._zero[:, None, None]
    at, bt = ra.swapaxes(-1, -2), rb.swapaxes(-1, -2)
    edges = cross(xp, at[:, :, None], bt[:, None, :]).reshape(-1, 9, 3)
    lengths = xp.sqrt(dot(edges, edges))
    edges = edges / xp.where(lengths > 1e-8, lengths, 1.0)[..., None]
    axes = xp.concatenate((at, bt, edges), 1)
    distances = mv(axes, a.center - b.center)
    gaps = xp.abs(distances) - (xp.abs(axes @ ra) @ a.half) - (xp.abs(axes @ rb) @ b.half)
    gaps[:, 6:] = xp.where(lengths > 1e-8, gaps[:, 6:], -np.inf)
    best = xp.argmax(gaps, -1)
    face = xp.argmax(gaps[:, :6], -1)
    is_edge = gaps[lanes, best] > gaps[lanes, face] + 1e-7
    index = xp.where(is_edge, best, face)
    normal = axes[lanes, index] * xp.where(distances[lanes, index] >= 0, 1.0, -1.0)[:, None]

    # Closest points on the two supporting edges.
    edge = xp.where(is_edge, best - 6, 0)
    p, u, hu = _edge(s, a, edge // 3, -normal, ra)
    q, v, hv = _edge(s, b, edge % 3, normal, rb)
    uv = dot(u, v)
    du, dv = dot(u, q - p), dot(v, q - p)
    t = (du - uv * dv) / xp.where(is_edge, lengths[lanes, edge] ** 2, 1.0)
    t = xp.maximum(-hu, xp.minimum(hu, t))
    w = xp.maximum(-hv, xp.minimum(hv, uv * t - dv))
    t = xp.maximum(-hu, xp.minimum(hu, du + uv * w))
    edge_point = (p + q + t[:, None] * u + w[:, None] * v) * 0.5

    # Clip the incident face against the four sides of the reference face.
    first = (face < 3)[:, None]
    ref = xp.where(first[..., None], ra, rb)
    inc = xp.where(first[..., None], rb, ra)
    hr = xp.where(first, a.half, b.half)
    hi = xp.where(first, b.half, a.half)
    n = xp.where(first, -normal, normal)
    center = xp.where(first, a.center, b.center) + n * hr[lanes, face % 3][:, None]
    orient = mv(inc.swapaxes(-1, -2), n)
    j = xp.argmax(xp.abs(orient), -1)
    sign = xp.where(orient[lanes, j] > 0, -1.0, 1.0)
    offset = xp.where(first, b.center, a.center) - center
    offset = offset + (sign * hi[lanes, j])[:, None] * inc[lanes, :, j]
    u, v = [inc[lanes, :, k] * hi[lanes, k][:, None] for k in ((j + 1) % 3, (j + 2) % 3)]
    poly = xp.stack([offset - u - v, offset + u - v, offset + u + v, offset - u + v], 1)
    count = face * 0 + 4
    for k in ((face + 1) % 3, (face + 2) % 3):
        for side in (-1, 1):
            poly, count = _clip(s, poly, count, side * ref[lanes, :, k], hr[lanes, k])
    for i in range(8):
        d = dot(poly[:, i], n)
        point = center + poly[:, i] - 0.5 * d[:, None] * n
        gap = xp.where((count > i) & ~is_edge, d, np.inf)
        if i == 0:
            point = xp.where(is_edge[:, None], edge_point, point)
            gap = xp.where(is_edge, gaps[lanes, best], gap)
        yield point, normal, gap
