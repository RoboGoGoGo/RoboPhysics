"""Independent adaptive solves for disconnected joint and rigid body systems."""

import numpy as np

from ._backend import get_num_threads, njit, prange
from .rigid import _normal_error, _partition, _solve


def _plan(rows, solver, multipliers):
    """Connect contact rows, joint coordinates and free bodies using exact nonzeros."""
    v, _, jac, response = solver[:4]
    inverse = solver[11]
    twist, twist_response = multipliers[:2]
    n = len(inverse)
    bodies = (len(v) - n) // 6
    # Start with a self-edge for each node. The resulting labels cover even
    # joints with only dry friction or stops, and bodies in free flight.
    base = len(rows)
    count = base + n + bodies
    nodes = np.arange(count)
    a, b = np.nonzero(inverse)
    active = np.any(jac[:, :, :n] != 0, axis=1) | np.any(response[:, :n] != 0, axis=2)
    if len(twist):
        active |= (twist[:, :n] != 0) | (twist_response[:, :n] != 0)
    contact, joint = np.nonzero(active)
    receivers = np.array([[j if j is not None else -1 for j in row[7:9]] for row in rows])
    hit, slot = np.nonzero(receivers >= 0)
    first = np.concatenate((nodes, base + a, contact, hit))
    second = np.concatenate((nodes, base + b, base + joint, base + n + receivers[hit, slot]))
    labels, _, _ = _partition(count, first, second)
    labels = labels[:count]
    # Self-edges were inserted in contact order. The first groups thus
    # correspond exactly to distinct islands containing at least one row.
    groups = int(labels[:base].max()) + 1
    if groups == 1:
        return groups, None
    row_groups = labels[:base]
    coords = np.concatenate((labels[base : base + n], np.repeat(labels[base + n :], 6)))
    # Solve all idle joints once for dry friction and stops. Leave free
    # flight velocities unchanged without scheduling a job per body.
    coords[:n] = np.minimum(coords[:n], groups)
    jobs = groups + int(np.any(coords[:n] == groups))
    coords[n:] = np.where(coords[n:] < groups, coords[n:], jobs)

    def layout(ids):
        order = np.argsort(ids, kind="stable")
        offsets = np.cumsum(np.bincount(ids, minlength=jobs)[:jobs])
        return order, np.concatenate((np.zeros(1, dtype=np.int64), offsets))

    return groups, (*layout(row_groups), *layout(coords))


@njit(cache=True)
def _local(
    solver, multipliers, selected, coords, iterations, budget, tolerance, out, loads, moments
):
    (
        v,
        columns,
        jac,
        response,
        normals,
        target,
        mu,
        kn,
        adhesion,
        softness,
        kt,
        inv,
        lower,
        upper,
        cap,
        slip,
    ) = solver
    twist, direction, twist_k, impulses, spin, _, _ = multipliers
    n = len(inv)
    nj = np.searchsorted(coords, n)
    joints = coords[:nj]
    if len(columns):
        # Keep the two body slots in sparse rows. Route any inactive slot
        # outside the island to private scratch space for zero updates.
        dims = np.concatenate((joints, np.arange(n, jac.shape[2])))
        local = np.concatenate((v[coords], np.zeros(6)))
        cols = columns[selected][:, dims]
        for i in range(len(selected)):
            for k in range(nj):
                cols[i, k] = k
            for k in range(nj, len(dims)):
                index = cols[i, k]
                pos = np.searchsorted(coords, index)
                if pos == len(coords) or coords[pos] != index:
                    pos = len(coords) + (k - nj) % 6
                cols[i, k] = pos
    else:
        dims = coords
        local = v[coords]
        cols = columns
    j = jac[selected][:, :, dims].copy()
    r = response[selected][:, dims, :].copy()
    normal, goals = normals[selected], target[selected]
    coeff, k, pull, soft, tangent = (
        mu[selected],
        kn[selected],
        adhesion[selected],
        softness[selected],
        kt[selected],
    )
    matrix = inv[joints][:, joints].copy()
    lo, hi, dry_cap, speed = lower[joints], upper[joints], cap[joints], slip[joints]
    if len(twist):
        twist = twist[selected][:, dims].copy()
        direction = direction[selected][:, dims].copy()
        twist_k = twist_k[selected]
    p, moment = impulses[selected], spin[selected]
    dry, stops = np.zeros(nj), np.zeros(nj)
    used = 0
    extra = iterations
    while True:
        _solve(
            local,
            cols,
            j,
            r,
            normal,
            goals,
            coeff,
            k,
            pull,
            soft,
            tangent,
            matrix,
            lo,
            hi,
            dry_cap,
            speed,
            extra,
            twist,
            direction,
            twist_k,
            p,
            moment,
            dry,
            stops,
            True,
        )
        used += extra
        error = _normal_error(local, cols, j, normal, goals, soft, k, pull, p)
        if used >= budget or error <= tolerance:
            break
        extra = min(used, budget - used)
    for i, idx in enumerate(coords):
        out[idx] = local[i]
    for i, row in enumerate(selected):
        loads[row] = p[i]
        moments[row] = moment[i]
    return used, error


@njit(cache=True, parallel=True)
def _parallel(
    solver, multipliers, plan, iterations, budget, tolerance, out, loads, moments, used, errors
):
    rows, start, coords, blocks = plan
    for i in prange(len(used)):
        selected = rows[start[i] : start[i + 1]]
        indices = coords[blocks[i] : blocks[i + 1]]
        used[i], errors[i] = _local(
            solver,
            multipliers,
            selected,
            indices,
            iterations,
            budget,
            tolerance,
            out,
            loads,
            moments,
        )


def solve(stats, rows, solver, multipliers, iterations):
    groups, plan = _plan(rows, solver, multipliers)
    stats.contact_islands = max(stats.contact_islands, groups)
    if plan is None:
        return False
    order, start, coords, blocks = plan
    jobs = len(start) - 1
    out = solver[0].copy()
    loads = np.empty_like(multipliers[3])
    moments = np.empty_like(multipliers[4])
    used, errors = np.empty(jobs, dtype=np.int64), np.empty(jobs)
    args = iterations, stats.budget, stats.tolerance, out, loads, moments
    if 1 < get_num_threads() <= groups and len(rows) * stats.budget >= 4096:
        _parallel(solver, multipliers, plan, *args, used, errors)
    else:
        for i in range(jobs):
            selected = order[start[i] : start[i + 1]]
            indices = coords[blocks[i] : blocks[i + 1]]
            used[i], errors[i] = _local(solver, multipliers, selected, indices, *args)
    solver[0][:] = out
    multipliers[3][:] = loads
    multipliers[4][:] = moments
    stats.iterations += int(used.max())
    stats.residual = max(stats.residual, float(errors.max()))
    stats.contact_row_updates += int(used @ np.diff(start))
    return True
