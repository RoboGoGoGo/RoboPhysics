"""Analytic sphere casts in the frame of a translating primitive."""

import numpy as np

from ._batch_arm import dot, mv


def _entry(xp, p, v, r):
    """Smaller quadratic root, masked when the moving point misses."""
    a = dot(v, v)
    b = dot(v, p)
    c = dot(p, p) - r * r
    disc = b * b - a * c
    good = (a > 0) & (disc >= 0) & (b < 0)
    denom = xp.sqrt(xp.clip(disc, 0.0, None)) - b
    return xp.where(good, c / xp.where(good, denom, 1.0), np.inf)


def sweep(s, sphere, other, velocity, dist, n):
    xp = s.xp

    def speed(site):
        if site.jacobian is None:
            return s.zero3
        i, j = site.jacobian(site.center)
        return mv(j, velocity[:, i : i + j.shape[-1]])

    motion = (speed(sphere) - speed(other)) * s.dt
    start = sphere.center - other.center
    radius = sphere.radius
    gap = dist - radius
    possible = (gap > 1.0e-7) & (gap <= -dot(n, motion) + 1.0e-12)
    if xp is np and not possible.any():
        return dist, n
    if other.radius is not None:
        t = _entry(xp, start, motion, radius + other.radius)
        delta = start + xp.clip(t, 0.0, 1.0)[:, None] * motion
    else:
        rt = other.rotation.swapaxes(-1, -2)
        p = mv(rt, start)
        v = mv(rt, motion)
        h = other.half
        # Partition time where the closest box feature changes. Only
        # coordinates outside the slab contribute to squared distance.
        moving = xp.abs(v) > 1.0e-15
        rate = xp.where(moving, v, 1.0)
        times = xp.concatenate(((h - p) / rate, (-h - p) / rate), -1)
        split = xp.sort(xp.clip(times, 0.0, 1.0), -1)
        if xp is not np:
            split = split.values
        z = s.batch._zero[:, None]
        left = xp.concatenate((z, split), -1)
        right = xp.concatenate((split, z + 1), -1)
        sample = p[:, None] + v[:, None] * ((left + right) * 0.5)[..., None]
        mask = xp.abs(sample) > h
        origin = xp.where(mask, p[:, None] - xp.sign(sample) * h, 0.0)
        speed_out = xp.where(mask, v[:, None], 0.0)
        roots = _entry(xp, origin, speed_out, radius)
        valid = (roots >= left - 1.0e-10) & (roots <= right + 1.0e-10)
        t = xp.amin(xp.where(valid, roots, np.inf), -1)
        hit = p + xp.clip(t, 0.0, 1.0)[:, None] * v
        delta = mv(other.rotation, hit - xp.maximum(-h, xp.minimum(h, hit)))
    valid = (t >= 0) & (t <= 1)
    axis = delta / xp.sqrt(dot(delta, delta) + 1.0e-30)[:, None]
    separation = radius - xp.clip(t, 0.0, 1.0) * dot(axis, motion)
    # Keep a finite point for disabled candidates and rotational padding.
    miss = (
        dist
        if other.radius is None and other.jacobian is not None
        else radius + xp.sqrt(dot(motion, motion)) + 1.0
    )
    return xp.where(possible, xp.where(valid, separation, miss), dist), xp.where(
        (possible & valid)[:, None], axis, n
    )
