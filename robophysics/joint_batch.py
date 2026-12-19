"""Parallel joint-space trajectories with dry friction and joint stops."""

import numpy as np

from ._backend import njit, prange
from ._bounds import _resolve, _unresolved
from .arm import _array, _factor, _solve, _terms, _validate, _workspace


@njit(cache=True)
def _project(L, u, lower, upper, cap, iterations, columns, known, stops, dry):
    """Use inverse mass columns only for joints needing impulse corrections."""
    n = len(u)
    stops.fill(0.0)
    dry.fill(0.0)
    for _ in range(iterations):
        changed = False
        for j in range(n):
            lo, hi = lower[j], upper[j]
            if cap[j] == 0 and stops[j] == 0 and lo <= u[j] <= hi:
                continue
            if not known[j]:
                col = columns[j]
                col.fill(0.0)
                col[j] = 1.0
                _solve(L, col)
                known[j] = True
            response = columns[j]
            diag = response[j]
            if cap[j] > 0:
                value = max(-cap[j], min(cap[j], dry[j] - u[j] / diag))
                delta = value - dry[j]
                if delta != 0.0:
                    for k in range(n):
                        u[k] += response[k] * delta
                    dry[j] = value
                    changed = True
            free = u[j] - diag * stops[j]
            value = (max(lo, min(hi, free)) - free) / diag
            delta = value - stops[j]
            if delta != 0.0:
                for k in range(n):
                    u[k] += response[k] * delta
                stops[j] = value
                changed = True
        if not changed:
            break
    if _unresolved(u, lower, upper, stops):
        for j in range(n):
            if not known[j]:
                columns[j].fill(0.0)
                columns[j, j] = 1.0
                _solve(L, columns[j])
                known[j] = True
        _resolve(u, lower, upper, columns.T, stops)


@njit(cache=True, parallel=True)
def _batch(arm, q, v, torque, dt, refresh, limits, speed, friction, iterations, states):
    n = q.shape[1]
    for b in prange(len(q)):
        work = _workspace(n, len(arm.mass))
        L, bias = work[0], work[1]
        x, u = q[b].copy(), v[b].copy()
        known = np.empty(n, np.bool_)
        columns = np.empty((n, n))
        stops = np.empty(n)
        dry = np.empty(n)
        lower = np.empty(n)
        upper = np.empty(n)
        a = np.empty(n)
        cap = friction * dt
        for start in range(0, torque.shape[1], refresh):
            _terms(arm, x, u, work)
            _factor(L)
            known.fill(False)
            for t in range(start, min(start + refresh, torque.shape[1])):
                for j in range(n):
                    a[j] = torque[b, t, j] - bias[j] - arm.damping[j] * u[j]
                _solve(L, a)
                for j in range(n):
                    u[j] += dt * a[j]
                    lower[j] = max(-speed[j], (limits[j, 0] - x[j]) / dt)
                    upper[j] = min(speed[j], (limits[j, 1] - x[j]) / dt)
                _project(L, u, lower, upper, cap, iterations, columns, known, stops, dry)
                for j in range(n):
                    x[j] += dt * u[j]
                    states[b, t, 0, j] = x[j]
                    states[b, t, 1, j] = u[j]


def joint_rollout(model, q, v, torques, dt, *, refresh=1, iterations=32):
    """Screen free-space motions, with no contact geometry, in joint coordinates.

    Model is an Articulation. URDF models also enforce effort and speed.
    Returns [batch, step, position/velocity, joint]. The default refreshes
    dynamics at each step. Larger intervals approximate inertia and bias.
    """
    if getattr(model, "couplings", ()):
        raise ValueError("Use WorldBatch for coupled robot joints")
    arm = model.arm
    _validate(arm)
    if not 0 < dt < np.inf or any(type(k) is not int or k < 1 for k in (refresh, iterations)):
        raise ValueError("Expected positive timestep, refresh interval and iteration count")
    tau = np.asarray(torques)
    n = len(arm.axis)
    if tau.ndim != 3 or not all(tau.shape) or tau.shape[2] != n:
        raise ValueError("Expected nonempty torques [batch, steps, joints]")
    batch, steps, _ = tau.shape
    tau = _array(tau, tau.shape)
    effort = getattr(model, "effort", None)
    if effort is not None:
        effort = _array(effort, (n,))
        if np.any(abs(tau) > effort):
            raise ValueError("Joint effort limit exceeded")
    speed = getattr(model, "speed", None)
    speed = np.full(n, np.inf) if speed is None else _array(speed, (n,))
    limits = np.ascontiguousarray(model.limits, dtype=float)
    friction = _array(model.frictionloss, (n,))
    if (
        limits.shape != (n, 2)
        or not np.all(limits[:, 0] < limits[:, 1])
        or np.any(friction < 0)
        or np.any(speed <= 0)
    ):
        raise ValueError("Invalid joint constraints")
    q = _array(q, (batch, n))
    v = _array(v, (batch, n))
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Initial positions outside joint limits")
    states = np.empty((batch, steps, 2, n))
    _batch(arm, q, v, tau, float(dt), refresh, limits, speed, friction, iterations, states)
    if not np.isfinite(states).all():
        raise FloatingPointError("Non-finite joint trajectory")
    return states
