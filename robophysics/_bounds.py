"""Mass-metric projection for simultaneous joint stops."""

import numpy as np

from ._backend import njit
from .arm import _factor, _solve


@njit(cache=True)
def _unresolved(u, lower, upper, impulse):
    for j in range(len(lower)):
        if u[j] < lower[j] - 1e-10 or u[j] > upper[j] + 1e-10:
            return True
        if impulse[j] > 0 and u[j] > lower[j] + 1e-10:
            return True
        if impulse[j] < 0 and u[j] < upper[j] - 1e-10:
            return True
    return False


@njit(cache=True)
def _resolve(u, lower, upper, inverse, stops):
    """Solve the bound-constrained kinetic projection after friction and contacts.

    Restore the pre-stop velocity, then solve for the impulses of the
    active stops together. A lower stop can push only in the positive
    direction and an upper stop only in the negative direction.
    """
    n = len(lower)
    free = u[:n].copy()
    for j in range(n):
        if stops[j] != 0:
            for k in range(n):
                free[k] -= inverse[k, j] * stops[j]
    side = np.zeros(n, np.int8)
    active = np.empty(n, np.int64)
    impulse = np.zeros(n)
    A = np.empty((n, n))
    rhs = np.empty(n)
    count = 0
    for _ in range(4 * n * n + 4):
        if count:
            for a in range(count):
                j = active[a]
                rhs[a] = (lower[j] if side[j] > 0 else upper[j]) - free[j]
                for b in range(a + 1):
                    A[a, b] = inverse[j, active[b]]
            _factor(A[:count, :count])
            _solve(A[:count, :count], rhs[:count])
            # If a proposed stop would pull, step just to the first
            # zero crossing of the feasible dual impulses and release it.
            alpha = 1.0
            release = -1
            for a in range(count):
                j = active[a]
                if rhs[a] * side[j] < 0:
                    step = impulse[j] / (impulse[j] - rhs[a])
                    if step <= alpha:
                        alpha = step
                        release = a
            for a in range(count):
                j = active[a]
                impulse[j] += alpha * (rhs[a] - impulse[j])
            if release >= 0:
                j = active[release]
                impulse[j] = 0.0
                side[j] = 0
                count -= 1
                active[release] = active[count]
                continue
        worst = 1.0e-12
        idx = -1
        for j in range(n):
            if side[j]:
                u[j] = lower[j] if side[j] > 0 else upper[j]
                continue
            speed = free[j]
            for a in range(count):
                k = active[a]
                speed += inverse[j, k] * impulse[k]
            u[j] = speed
            violation = max(lower[j] - speed, speed - upper[j])
            if violation > worst:
                worst = violation
                idx = j
        if idx < 0:
            return
        side[idx] = 1 if u[idx] < lower[idx] else -1
        active[count] = idx
        count += 1
    raise FloatingPointError("Joint stop active set did not converge")
