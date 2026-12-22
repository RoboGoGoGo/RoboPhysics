"""Spatial velocities and reactions for articulated liquid and surface contacts."""

from types import SimpleNamespace

import numpy as np

from .contact import _jacobian
from .liquid import _hulls, _Solids


def fixture_parts(fixtures, width):
    for i, fixture in enumerate(fixtures):
        col = width - len(fixtures) + i
        for part in fixture.shapes():
            jac = np.zeros((6, width))
            jac[:3, col] = fixture.jacobian(part.position)
            if fixture.pivot is not None:
                jac[3:, col] = fixture.axis
            yield i, part, jac


def robot_parts(c, width):
    if c is None:
        return
    for i, probe in enumerate(c.spheres):
        link = int(probe.body)
        R = c.rotations[link]
        center = c.origins[link] + R @ probe.center
        jac = np.zeros((6, width))
        jac[:3, : len(c.dq)] = _jacobian(c.arm, c.origins, c.rotations, link, center)
        while link:
            j = c.arm.joint[link]
            if j >= 0 and not c.arm.slide[j]:
                jac[3:, j] = c.rotations[link] @ c.arm.axis[j]
            link = c.arm.parent[link]
        shape = SimpleNamespace(
            position=center,
            rotation=R if probe.radius is not None else R @ probe.rotation,
            radius=probe.radius,
            half=getattr(probe, "half", None),
            solid=getattr(probe, "solid", None),
        )
        yield i, shape, jac


def wet_parts(bodies, inertia, velocity, inverse, parts, origin, margin):
    """Pack independent and joint-constrained shapes in one grid projection."""
    n = len(inverse)
    shapes = [*bodies, *(part for _, part, _ in parts)]
    count = len(shapes)
    jac = np.vstack([j for _, _, j in parts]) if parts else np.zeros((0, n))
    response = inverse @ jac.T
    speeds = velocity[n:].reshape(len(bodies), 6)
    if parts:
        speeds = np.vstack((speeds, (jac @ velocity[:n]).reshape(-1, 6)))
    inv_I = np.zeros((count, 3, 3))
    if bodies:
        inv_I[: len(bodies)] = inertia
    solids = _Solids(
        np.array([b.position for b in shapes]).reshape(count, 3) - origin,
        np.array([b.rotation for b in shapes]).reshape(count, 3, 3),
        np.array([b.half if b.radius is None else np.zeros(3) for b in shapes]).reshape(count, 3),
        np.array([0.0 if b.radius is None else b.radius for b in shapes], dtype=float),
        np.array([1.0 / b.mass for b in bodies] + [0.0] * len(parts)),
        inv_I,
        speeds,
        np.zeros((count, 6)),
        _hulls(shapes, margin),
        jac @ response,
    )
    return solids, response
