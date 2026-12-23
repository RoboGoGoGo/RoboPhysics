"""Fixed-schedule chronological sphere impacts on NumPy and CUDA tensors."""

import numpy as np

from ._batch_arm import cross, dot, rotation
from ._batch_contact import Contact
from ._batch_sweep import cast
from .surfaces import pair_key, response


def prepare(s):
    """Reserve a slot per candidate and event so lane choices can differ."""
    pairs = []
    for i in range(len(s.world._bodies)):
        if np.isfinite(s.floor):
            pairs.append((i, None, None))
        pairs.extend((i, None, shape) for shape in s.fixed)
    pairs.extend((i, j, None) for i in range(len(s.world._bodies)) for j in range(i))
    s.event_pairs = pairs
    s.overflow = s.batch._copy(s.batch._bad)
    copy = s.batch._copy
    for index in range(len(pairs) * s.max_impacts):
        i, j, fixed = pairs[index % len(pairs)]
        other = f"body.{j}" if j is not None else "floor" if fixed is None else fixed.name
        s.records.append(
            Contact(
                f"body.{i}",
                other,
                copy(s.zero3),
                copy(s.zero3),
                copy(s.zero3),
                time_offset=copy(s.batch._zero),
            )
        )


def _first(s, sites, velocity, remaining, live):
    xp = s.xp
    best = s.batch._zero + 2
    winner = s.lanes * 0 - 1
    normals = []
    for k, (i, j, fixed) in enumerate(s.event_pairs):
        a = sites[i]
        relative = velocity[i] if j is None else velocity[i] - velocity[j]
        motion = remaining[:, None] * relative
        other = fixed if j is None else sites[j]
        if other is None:
            gap = a.center[:, 2] - a.radius - s.floor
            normal = s.zero3 + s.up
            closing = -motion[:, 2]
            t = xp.where(gap <= closing, gap / xp.where(closing > 0, closing, 1.0), 2.0)
        else:
            dist, axis = s._distance(other, a.center)
            gap = dist - a.radius
            t, normal = cast(s, a.center - other.center, motion, a.radius, other)
            normal = xp.where((gap <= 0)[:, None], axis, normal)
        s.batch._bad |= live & (gap < -1e-9)
        t = xp.where(gap <= 0, 0.0, t)
        earlier = live & (t >= 0) & (t <= 1) & (t < best) & (dot(normal, relative) < -1e-12)
        best = xp.where(earlier, t, best)
        winner = xp.where(earlier, k, winner)
        normals.append(normal)
    return winner, best, normals


def _resolve(s, sites, velocity, spin, mass, inertia, slot, winner, normals, elapsed):
    xp = s.xp
    for k, (i, j, fixed) in enumerate(s.event_pairs):
        record = s.records[slot * len(s.event_pairs) + k]
        a = sites[i]
        chosen = winner == k
        n = xp.where(chosen[:, None], normals[k], 0.0)
        ra = -a.radius * n
        relative = velocity[i] + cross(xp, spin[i], ra)
        kn = 1 / mass[i]
        kt = kn + a.radius**2 / inertia[i]
        friction = s.floor_mu if fixed is None else fixed.friction
        if j is not None:
            b = sites[j]
            rb = b.radius * n
            relative = relative - velocity[j] - cross(xp, spin[j], rb)
            kn = kn + 1 / mass[j]
            kt = kt + 1 / mass[j] + b.radius**2 / inertia[j]
            friction = b.friction
        speed = dot(relative, n)
        tangent = relative - speed[:, None] * n
        slip2 = dot(tangent, tangent)
        slip = xp.sqrt(slip2)
        pair = s.surfaces.get(pair_key(a.name, record.other))
        mu, _ = response(
            s.surfaces, a.name, record.other, a.friction, friction, xp=xp, slip2=slip2, pair=pair
        )
        if s.batch._friction_scale is not None:
            mu = mu * s.batch._friction_scale[:, 0]
        load = -speed / kn
        if pair is not None:
            load = xp.where(-speed > pair.threshold, load * (1 + pair.restitution), load)
        scale = xp.minimum(s.batch._zero + 1 / kt, mu * load / xp.where(slip > 0, slip, 1.0))
        impulse = load[:, None] * n - scale[:, None] * tangent
        velocity[i] = velocity[i] + impulse / s.masses[i]
        spin[i] = spin[i] + cross(xp, ra, impulse) / s.shapes[i][1]
        if j is not None:
            velocity[j] = velocity[j] - impulse / s.masses[j]
            spin[j] = spin[j] - cross(xp, rb, impulse) / s.shapes[j][1]
        record.normal[:] = n
        record.point[:] = xp.where(chosen[:, None], a.center + ra, 0.0)
        record.impulse[:] = impulse
        record.time_offset[:] = xp.where(chosen, elapsed, 0.0)


def advance(s, x, y):
    xp = s.xp
    bodies = s.world._bodies
    _, _, sites = s._sites(x, None)
    velocity, spin, frames, mass, inertia = [], [], [], [], []
    for i, body in enumerate(bodies):
        m = s.masses[i]
        moment = s.shapes[i][1]
        mass.append(m if s.batch._body_density is None else m[:, 0])
        inertia.append(moment[..., 0])
        velocity.append(x[body, "velocity"] + s.dt * (s.gravity + x[None, "forces"][:, i] / m))
        spin.append((x[body, "angular_momentum"] + s.dt * x[None, "torques"][:, i]) / moment)
        frames.append(x[body, "rotation"])
    elapsed = s.batch._zero
    live = elapsed == 0
    for slot in range(s.max_impacts + 1):
        remaining = s.dt - elapsed
        winner, fraction, normals = _first(s, sites, velocity, remaining, live)
        duration = remaining * xp.minimum(fraction, s.batch._zero + 1)
        elapsed = xp.minimum(s.batch._zero + s.dt, elapsed + duration)
        for i, site in enumerate(sites):
            site.center = site.center + duration[:, None] * velocity[i]
            speed = xp.sqrt(dot(spin[i], spin[i]))
            axis = spin[i] / xp.where(speed > 0, speed, 1.0)[:, None]
            frames[i] = rotation(xp, s.identity, axis, speed * duration) @ frames[i]
        live = winner >= 0
        if slot == s.max_impacts:
            s.overflow |= live
            s.batch._bad |= live
        else:
            _resolve(s, sites, velocity, spin, mass, inertia, slot, winner, normals, elapsed)
    for i, body in enumerate(bodies):
        y[body, "position"] = sites[i].center
        y[body, "velocity"] = velocity[i]
        y[body, "angular_momentum"] = s.shapes[i][1] * spin[i]
        y[body, "rotation"] = frames[i]
    # The event model has no fixture velocities.
    return None
