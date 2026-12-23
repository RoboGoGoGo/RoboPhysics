"""Batched tree dynamics for functional worlds. Same conventions as arm._terms."""

import numpy as np

from .arm import _validate


def mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def dot(a, b):
    return (a * b).sum(-1)


def cross(xp, a, b):
    if xp is np:
        return np.cross(a, b)
    a, b = xp.broadcast_tensors(a, b)
    return xp.linalg.cross(a, b)


def skew(xp, a):
    x, y, z = (a[..., i] for i in range(3))
    zero = x * 0
    return xp.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*a.shape[:-1], 3, 3)


def rotation(xp, identity, axis, angle):
    k = skew(xp, axis)
    return (
        identity
        + xp.sin(angle)[..., None, None] * k
        + (1 - xp.cos(angle))[..., None, None] * (k @ k)
    )


def _inverse(solver, mass, identity=None):
    """Unrolled Gauss-Jordan elimination for small positive definite matrices.

    No device-to-host status read during CUDA graph capture. Invalid pivots
    latch the batch error so the call rolls back.
    """
    batch = solver.batch
    xp = batch._xp
    n = mass.shape[-1]
    ident = solver.identity_arm if identity is None else identity
    rows = mass
    result = ident + batch._zero.reshape((batch.size,) + (1,) * (mass.ndim - 1))
    for j in range(n):
        pivot = rows[..., j, j]
        batch._bad |= (pivot <= 0).reshape(batch.size, -1).any(-1)
        divisor = xp.where(pivot > 0, pivot, 1.0)[..., None, None]
        factors = rows[..., :, j : j + 1] - ident[:, j : j + 1]
        result = result - factors * (result[..., j : j + 1, :] / divisor)
        if j + 1 < n:
            rows = rows - factors * (rows[..., j : j + 1, :] / divisor)
    return result


class Tree:
    """Positions, twists and joint-space dynamics for one batch step."""

    def __init__(self, solver, x):
        batch = solver.batch
        xp = batch._xp
        arm = solver.arm
        q = x[None, "arm.q"]
        v = x[None, "arm.v"]
        point = solver.zero3
        self.origins = [point]
        self.rotations = [solver.identity + batch._zero[:, None, None]]
        self.columns = [{}]
        self.xp = xp
        self.zero = point
        omega, alpha, accel = [point], [point], [point - solver.gravity]
        mass = solver.identity_arm * solver.armature
        bias = solver.damping * v
        for i in range(1, len(arm.mass)):
            p, j = arm.parent[i], arm.joint[i]
            parent = self.rotations[p]
            offset = mv(parent, solver.offset[i])
            rot = parent @ (
                x[None, "arm.base_rotation"]
                if i == 4 and solver.world._free_root
                else solver.rot[i]
            )
            w, dw, acc = omega[p], alpha[p], accel[p]
            chain = self.columns[p].copy()
            if j >= 0:
                axis = mv(rot, solver.axis[j])
                if arm.slide[j]:
                    offset = offset + q[:, j : j + 1] * axis
                    acc = acc + 2 * v[:, j : j + 1] * cross(xp, w, axis)
            point = self.origins[p] + offset
            acc = acc + cross(xp, dw, offset) + cross(xp, w, cross(xp, w, offset))
            if j >= 0:
                chain[j] = (axis, None if arm.slide[j] else point)
                if not arm.slide[j]:
                    rot = rot @ rotation(xp, solver.identity, solver.axis[j], q[:, j])
                    relative = axis * v[:, j : j + 1]
                    if i > 6 or not solver.world._free_root:
                        dw = dw + cross(xp, w, relative)
                    w = w + relative
            self.origins.append(point)
            self.rotations.append(rot)
            self.columns.append(chain)
            omega.append(w)
            alpha.append(dw)
            accel.append(acc)
            r = mv(rot, solver.com[i])
            inertia = rot @ solver.inertia[i] @ rot.swapaxes(-1, -2)
            force = float(arm.mass[i]) * (acc + cross(xp, dw, r) + cross(xp, w, cross(xp, w, r)))
            linear_mass = float(arm.mass[i])
            if batch._link_density is not None:
                density = batch._link_density[:, i - 1, None]
                inertia = inertia * density[..., None]
                force = force * density
                linear_mass = linear_mass * density[..., None]
            torque = mv(inertia, dw) + cross(xp, w, mv(inertia, w))
            linear, angular = self.jacobian(i, point + r, solver.n)
            lt, at = linear.swapaxes(-1, -2), angular.swapaxes(-1, -2)
            mass = mass + linear_mass * (lt @ linear) + at @ inertia @ angular
            bias = bias + mv(lt, force) + mv(at, torque)
        self.inverse = _inverse(solver, mass)
        self.velocity = v + batch.dt * mv(self.inverse, x[None, "arm.effort"] - bias)

    def jacobian(self, link, point, n):
        linear = [self.zero] * n
        angular = [self.zero] * n
        for j, (axis, pivot) in self.columns[link].items():
            if pivot is None:
                linear[j] = axis
            else:
                linear[j] = cross(self.xp, axis, point - pivot)
                angular[j] = axis
        return self.xp.stack(linear, -1), self.xp.stack(angular, -1)


def prepare_arm(solver):
    arm = solver.arm
    _validate(arm)
    array = solver.batch._array
    solver.identity_arm = array(np.eye(solver.n))
    solver.armature = array(arm.armature)
    solver.damping = array(arm.damping)
    for name, values in (
        ("offset", arm.offset),
        ("rot", arm.rotation),
        ("axis", arm.axis),
        ("com", arm.com),
        ("inertia", arm.inertia),
    ):
        setattr(solver, name, [array(a) for a in values])
