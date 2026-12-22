"""Chronological impacts for rigid spheres moving between fixed primitives."""

from copy import copy

import numpy as np

from ._collision import distance, overlapping_pairs, sweep_primitive
from .scene import Fixed, StaticScene
from .surfaces import ContactPair, Surface, pair_key, response


def validate(bodies, scene, surfaces, limit):
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive integer max_impacts")
    if not bodies or any(b.radius is None for b in bodies):
        raise ValueError("Impact events require free spheres")
    if scene is not None and (
        not isinstance(scene, StaticScene) or any(not isinstance(s, Fixed) for s in scene.shapes)
    ):
        raise ValueError("Impact events support fixed boxes and spheres")
    for surface in surfaces.values():
        if (isinstance(surface, Surface) and np.isfinite(surface.stiffness)) or (
            isinstance(surface, ContactPair) and surface.resistance
        ):
            raise ValueError("Impact events require rigid contacts without rolling resistance")


def _first(bodies, scene, floor, duration):
    motion = np.array([duration * b.velocity for b in bodies])
    best = None

    def consider(t, normal, i, other=None, fixed=None):
        nonlocal best
        if best is not None and t >= best[0]:
            return
        relative = bodies[i].velocity
        if other is not None:
            relative = relative - bodies[other].velocity
        if normal @ relative < -1e-12:
            best = (t, normal, i, other, fixed)

    def cast(i, shape, shift, other=None, fixed=None):
        b = bodies[i]
        gap = distance(shape, b.position)[0] - b.radius
        if gap < -1e-9:
            raise FloatingPointError("Overlapping spheres or fixed obstacle in impact solve")
        if gap > np.linalg.norm(shift) + 1e-12:
            return
        hit = sweep_primitive(shape, b.position, b.radius, shift)
        if hit is not None:
            consider(hit[0], hit[1], i, other, fixed)

    for i, b in enumerate(bodies):
        if np.isfinite(floor):
            gap = b.position[2] - b.radius - floor
            if gap < -1e-9:
                raise FloatingPointError("Sphere below floor in impact solve")
            if b.velocity[2] < 0 and gap <= -motion[i, 2]:
                consider(
                    max(0.0, gap) / -motion[i, 2] if motion[i, 2] else 0.0,
                    np.array([0.0, 0.0, 1.0]),
                    i,
                )
        if scene is not None:
            end = b.position + motion[i]
            lo = np.minimum(b.position, end) - b.radius
            hi = np.maximum(b.position, end) + b.radius
            for k in scene.query(lo, hi):
                cast(i, scene.shapes[k], motion[i], fixed=k)
    for j, i in overlapping_pairs(bodies, motion, np.zeros(len(bodies))):
        cast(i, bodies[j], motion[i] - motion[j], other=j)
    return best


def _resolve(bodies, scene, floor_mu, surfaces, hit, elapsed):
    from .rigid import Impact

    _, n, i, j, fixed = hit
    a = bodies[i]
    point = a.position - a.radius * n
    first = f"body.{i}"
    second, friction = "floor", floor_mu
    if fixed is not None:
        second, friction = f"fixed.{fixed}", scene.shapes[fixed].friction
    if j is not None:
        second, friction = f"body.{j}", bodies[j].friction
    pair = surfaces.get(pair_key(first, second))
    relative = a.velocity + np.cross(a.angular_momentum / a.inertia[0], -a.radius * n)
    kn = 1 / a.mass
    kt = kn + a.radius**2 / a.inertia[0]
    if j is not None:
        b = bodies[j]
        relative -= b.velocity + np.cross(b.angular_momentum / b.inertia[0], b.radius * n)
        kn += 1 / b.mass
        kt += 1 / b.mass + b.radius**2 / b.inertia[0]
    speed = n @ relative
    tangent = relative - speed * n
    slip = np.linalg.norm(tangent)
    mu, _ = response(surfaces, first, second, a.friction, friction, slip2=slip**2, pair=pair)
    rebound = pair.restitution if pair and -speed > pair.threshold else 0.0
    normal = -(1 + rebound) * speed / kn
    impulse = normal * n
    if slip:
        impulse -= min(1 / kt, mu * normal / slip) * tangent
    a.apply_impulse(impulse, point=point)
    if j is not None:
        b.apply_impulse(-impulse, point=point)
    return Impact(None, point, n, impulse, body=i, other=j, fixed=fixed, time_offset=elapsed)


def advance(bodies, velocity, momenta, dt, scene, floor, floor_mu, surfaces, limit, max_travel):
    """Stage velocities and poses until the complete interval has been resolved."""
    moving = [copy(b) for b in bodies]
    for i, b in enumerate(moving):
        b.position = b.position.copy()
        b.velocity = velocity[6 * i : 6 * i + 3].copy()
        b.angular_momentum = momenta[i].copy()
    events = []
    travel = np.zeros(len(bodies))
    elapsed = 0.0
    while True:
        remaining = dt - elapsed
        hit = _first(moving, scene, floor, remaining)
        duration = remaining if hit is None else remaining * hit[0]
        if duration:
            for i, b in enumerate(moving):
                b.position += duration * b.velocity
                travel[i] += duration * np.linalg.norm(b.velocity)
                omega = b.angular_momentum / b.inertia[0]
                if omega.any():
                    _, b.rotation = b._attitude(omega, duration, b.angular_momentum, omega)
            if max_travel is not None and travel.max() > max_travel:
                raise FloatingPointError("Motion exceeds max_travel")
            elapsed = min(dt, elapsed + duration)
        if hit is None:
            break
        if len(events) >= limit:
            raise FloatingPointError(
                "Impact budget exceeded. Subdivide the step or raise max_impacts"
            )
        events.append(_resolve(moving, scene, floor_mu, surfaces, hit, elapsed))
    for b in moving:
        if not all(
            np.isfinite(x).all() for x in (b.position, b.rotation, b.velocity, b.angular_momentum)
        ):
            raise FloatingPointError("Invalid impact response")
    for live, b in zip(bodies, moving, strict=True):
        live.position[:], live.velocity[:] = b.position, b.velocity
        live.rotation[:], live.angular_momentum[:] = b.rotation, b.angular_momentum
    return events
