"""Closest features of finite round segments, shared by CPU and CUDA."""

import numpy as np

from ._batch_arm import cross, dot, mv


def _closest_box(xp, p, d, h, identity):
    # In the box frame the squared distance is piecewise quadratic
    # along p+t*d, -1 <= t <= 1. Minimize on every interval.
    rate = xp.where(xp.abs(d) > 1.0e-14, d, 1.0)
    ends = xp.concatenate(((h - p) / rate, (-h - p) / rate), -1)
    split = xp.sort(xp.clip(ends, -1.0, 1.0), -1)
    if xp is not np:
        split = split.values
    one = p[..., :1] * 0 + 1
    left = xp.concatenate((-one, split), -1)
    right = xp.concatenate((split, one), -1)
    mid = (left + right) * 0.5
    sample = p[..., None, :] + mid[..., None] * d[..., None, :]
    mask = xp.abs(sample) > h
    v = d[..., None, :] * mask
    a = dot(v, v)
    b = dot(v, p[..., None, :] - xp.sign(sample) * h)
    t = xp.where(a > 1.0e-24, -b / xp.where(a > 0, a, 1.0), mid)
    t = xp.maximum(left, xp.minimum(right, t))
    x = p[..., None, :] + t[..., None] * d[..., None, :]
    offset = xp.maximum(-h, xp.minimum(h, x)) - x
    dist2 = dot(offset, offset)
    best = xp.amin(dist2, -1)
    # Center collinear intervals of minimizers to avoid artificial moments.
    selected = dist2 <= best[..., None] + 1e-20
    lo = xp.amin(xp.where(selected, t, 1.0), -1)
    hi = xp.amax(xp.where(selected, t, -1.0), -1)
    point = p + ((lo + hi) * 0.5)[..., None] * d
    delta = xp.maximum(-h, xp.minimum(h, point)) - point
    length = xp.sqrt(dot(delta, delta))
    # If the centerline intersects the box, the separating direction
    # is a face normal or the cross of a box edge and the segment.
    base = identity + p[..., None, :] * 0
    axes = xp.concatenate((base, cross(xp, base, d[..., None, :])), -2)
    norm = xp.sqrt(dot(axes, axes))
    axes = axes / xp.where(norm > 1.0e-12, norm, 1.0)[..., None]
    proj = dot(axes, p[..., None, :])
    depth = dot(xp.abs(axes), h) + xp.abs(dot(axes, d[..., None, :])) - xp.abs(proj)
    depth = xp.where(norm > 1.0e-12, depth, np.inf)
    index = xp.argmin(depth, -1)
    if xp is np:
        axis = np.take_along_axis(axes, index[..., None, None], axis=-2)[..., 0, :]
    else:
        axis = xp.gather(axes, -2, index[..., None, None].expand(*index.shape, 1, 3))[..., 0, :]
    inside = axis * xp.where(dot(axis, p) > 0, -1.0, 1.0)[..., None]
    outside = length > 1.0e-12
    normal = xp.where(outside[..., None], delta / xp.where(outside, length, 1.0)[..., None], inside)
    return point, normal, xp.where(outside, length, -xp.amin(depth, -1))


def contact(xp, identity, center, cap, other, radius, half, rotation, other_cap):
    """Single contact, with normal pointing from the capsule to the other site."""
    axis, h, r = cap
    delta = other - center
    if other_cap is not None:
        v, k, radius = other_cap
        uv = dot(axis, v)
        du, dv = dot(axis, delta), dot(v, delta)
        divisor = 1 - uv * uv
        t = xp.clip(
            xp.where(
                divisor > 1.0e-12,
                (du - dv * uv) / xp.where(divisor > 1.0e-12, divisor, 1.0),
                du * 0.5,
            ),
            -h,
            h,
        )
        s = xp.clip(uv * t - dv, -k, k)
        t = xp.clip(du + uv * s, -h, h)
        other = other + s[..., None] * v
        point = center + t[..., None] * axis
    elif radius is not None:
        point = center + xp.clip(dot(delta, axis), -h, h)[..., None] * axis
    else:
        rt = rotation.swapaxes(-1, -2)
        p, n, dist = _closest_box(xp, mv(rt, -delta), mv(rt, axis) * h, half, identity)
        normal = mv(rotation, n)
        return other + mv(rotation, p) + (0.5 * (dist + r))[..., None] * normal, normal, dist - r
    offset = other - point
    length = xp.sqrt(dot(offset, offset))
    if xp is np and np.any(length < 1.0e-14):
        raise ValueError("Coincident round segment centers")
    normal = offset / xp.where(length > 1.0e-14, length, 0.0)[..., None]
    gap = length - r - radius
    return point + (r + 0.5 * gap)[..., None] * normal, normal, gap
