"""Torque-free attitude drift after applying world-space impulses."""

import numpy as np

from ._backend import njit
from ._math import _add, _cross, _dot, _mv, _scale, _transpose


@njit(cache=True)
def midpoint(rotation, inertia, momentum, dt):
    """Advance a body-to-world frame with a body momentum midpoint solve.

    If p is the mean of the endpoint body momenta and h = dt I^-1 p / 2,
    Euler's equation gives p = p0 + p cross h. The increment Cayley(h)
    rotates 2p - p0 back to p0. This keeps world momentum fixed and
    preserves the quadratic kinetic energy up to solver roundoff.
    """
    inv = 1.0 / inertia
    bound = dt * np.sqrt(_dot(momentum, momentum)) * np.max(inv)
    if not np.isfinite(bound) or bound > 128.0:
        raise ValueError("Excessive angular displacement. Reduce the rigid timestep")
    count = max(1, int(np.ceil(bound / 0.125)))
    scale = 0.5 * dt / count
    frame = rotation.copy()
    for _ in range(count):
        p0 = _mv(_transpose(frame), momentum)
        p = p0
        for _ in range(24):
            h = (scale * p[0] * inv[0], scale * p[1] * inv[1], scale * p[2] * inv[2])
            trial = _add(p0, _cross(p, h))
            change = _add(trial, _scale(p, -1.0))
            if _dot(change, change) <= 1e-30 * _dot(p0, p0):
                break
            p = trial
        else:
            raise ArithmeticError("Angular midpoint iteration did not converge")
        # Right multiply by the rotation with quaternion (1,h)/sqrt(1+h.h).
        gain = 2.0 / (1.0 + _dot(h, h))
        for k in range(3):
            row = frame[k]
            delta = _cross(row, h)
            result = _add(row, _scale(_add(delta, _cross(delta, h)), gain))
            for j in range(3):
                frame[k, j] = result[j]
    return frame
