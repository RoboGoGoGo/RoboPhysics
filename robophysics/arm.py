"""Fixed-base articulated dynamics. All state and torque arrays are in SI units."""

from typing import NamedTuple

import numpy as np

from ._backend import njit, prange
from ._math import _add, _cross, _dot, _mul, _mv, _scale, _transpose, _vec


def _quat_matrix(quat):
    """Rotation from a unit scalar-first quaternion."""
    w, x, y, z = quat
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


class Arm(NamedTuple):
    parent: np.ndarray
    joint: np.ndarray  # -1 for a welded body
    offset: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray
    com: np.ndarray
    inertia: np.ndarray
    mass: np.ndarray
    armature: np.ndarray
    damping: np.ndarray
    gravity: np.ndarray
    slide: np.ndarray

    @classmethod
    def from_mujoco(cls, model, *, ignore_frictionloss=False):
        """Copy inertial parameters once. No MuJoCo calls during rollouts."""
        # Read the numeric fields of an already compiled model. No simulator import.
        slide = model.jnt_type == 2
        if (
            np.any(~slide & (model.jnt_type != 3))
            or np.any(model.body_jntnum > 1)
            or np.any(model.jnt_pos)
            or np.any(model.qpos0)
            or model.nv == 0
            or model.nmocap
        ):
            raise ValueError(
                "Expected a fixed base and zero-reference hinges or slides at body origins"
            )
        if np.any(model.dof_frictionloss) and not ignore_frictionloss:
            raise ValueError(
                "Dry joint friction requires a constraint solve. Pass ignore_frictionloss=True to omit it"
            )
        if (
            model.ntendon
            or np.any(model.jnt_stiffness)
            or np.any(model.body_gravcomp)
            or model.opt.density
            or model.opt.viscosity
        ):
            raise ValueError("Unsupported passive forces")

        def rotations(quats):
            return np.stack([_quat_matrix(q) for q in quats])

        r = rotations(model.body_iquat)
        inertia = (r * model.body_inertia[:, None, :]) @ r.transpose(0, 2, 1)
        return cls(
            model.body_parentid.copy(),
            model.body_jntadr.copy(),
            model.body_pos.copy(),
            rotations(model.body_quat),
            model.jnt_axis.copy(),
            model.body_ipos.copy(),
            inertia,
            model.body_mass.copy(),
            model.dof_armature.copy(),
            model.dof_damping.copy(),
            model.opt.gravity.copy(),
            slide,
        )


@njit(cache=True)
def _rotate(axis, angle):
    x, y, z = axis
    s, c = np.sin(angle), np.cos(angle)
    d = 1 - c
    return (
        (c + x * x * d, x * y * d - z * s, x * z * d + y * s),
        (x * y * d + z * s, c + y * y * d, y * z * d - x * s),
        (x * z * d - y * s, y * z * d + x * s, c + z * z * d),
    )


@njit(cache=True)
def _workspace(n, nb):
    R = np.empty((nb, 3, 3))
    R[0] = np.eye(3)
    return (
        np.empty((n, n)),
        np.empty(n),
        np.zeros((nb, 3)),
        R,
        np.zeros((nb, 3)),
        np.zeros((nb, 3)),
        np.empty((nb, 3)),
        np.empty((n, 3)),
        np.empty((n, 3)),
    )


@njit(cache=True)
def _terms(m, q, v, work):
    """Project link inertia and zero-qdd inertial wrenches into joint space."""
    mass, bias, origin, R, omega, alpha, accel, axis, jac = work
    for k in range(3):
        accel[0, k] = -m.gravity[k]
    for j in range(len(q)):
        bias[j] = 0.0
        for k in range(len(q)):
            mass[j, k] = m.armature[j] if j == k else 0.0
    for i in range(1, len(m.mass)):
        p, j = m.parent[i], m.joint[i]
        Rp = _vec(R[p][0]), _vec(R[p][1]), _vec(R[p][2])
        offset = _mv(Rp, m.offset[i])
        w, dw = _vec(omega[p]), _vec(alpha[p])
        rot = _mul(Rp, m.rotation[i])
        acc = _vec(accel[p])
        if j >= 0 and m.slide[j]:
            direction = _mv(rot, m.axis[j])
            offset = _add(offset, _scale(direction, q[j]))
            acc = _add(acc, _scale(_cross(w, direction), 2 * v[j]))
        point = _add(origin[p], offset)
        acc = _add(acc, _add(_cross(dw, offset), _cross(w, _cross(w, offset))))
        if j >= 0:
            direction = _mv(rot, m.axis[j])
            for k in range(3):
                axis[j, k] = direction[k]
            if not m.slide[j]:
                rot = _mul(rot, _rotate(m.axis[j], q[j]))
                relative = _scale(direction, v[j])
                dw = _add(dw, _cross(w, relative))
                w = _add(w, relative)
        for k in range(3):
            origin[i, k], omega[i, k], alpha[i, k], accel[i, k] = point[k], w[k], dw[k], acc[k]
            for col in range(3):
                R[i, k, col] = rot[k][col]

        r = _mv(rot, m.com[i])
        center = _add(point, r)
        inertia = _mul(_mul(rot, m.inertia[i]), _transpose(rot))
        force = _scale(_add(acc, _add(_cross(dw, r), _cross(w, _cross(w, r)))), m.mass[i])
        moment = _add(_mv(inertia, dw), _cross(w, _mv(inertia, w)))
        # Walk from the link to the root. Descendant columns are ready first.
        a = i
        while a:
            j = m.joint[a]
            if j >= 0:
                if m.slide[j]:
                    linear = _vec(axis[j])
                    angular = (0.0, 0.0, 0.0)
                else:
                    linear = _cross(axis[j], _add(center, _scale(origin[a], -1.0)))
                    angular = _mv(inertia, axis[j])
                    bias[j] += _dot(axis[j], moment)
                for k in range(3):
                    jac[j, k] = linear[k]
                bias[j] += _dot(linear, force)
                b = i
                while True:
                    k = m.joint[b]
                    if k >= 0:
                        mass[j, k] += m.mass[i] * _dot(linear, jac[k])
                        if not m.slide[k]:
                            mass[j, k] += _dot(angular, axis[k])
                        mass[k, j] = mass[j, k]
                    if b == a:
                        break
                    b = m.parent[b]
            a = m.parent[a]


@njit(cache=True)
def _factor(a):
    # Small dense SPD systems. Keep the factor for subsequent torque samples.
    for i in range(len(a)):
        for j in range(i + 1):
            x = a[i, j]
            for k in range(j):
                x -= a[i, k] * a[j, k]
            if i == j:
                if not x > 0:
                    raise ValueError("Non-positive joint inertia")
                a[i, i] = np.sqrt(x)
            else:
                a[i, j] = x / a[j, j]


@njit(cache=True)
def _solve(L, rhs):
    for i in range(len(rhs)):
        for j in range(i):
            rhs[i] -= L[i, j] * rhs[j]
        rhs[i] /= L[i, i]
    for i in range(len(rhs) - 1, -1, -1):
        for j in range(i + 1, len(rhs)):
            rhs[i] -= L[j, i] * rhs[j]
        rhs[i] /= L[i, i]


@njit(cache=True, parallel=True)
def _batch(m, q, v, tau, dt, refresh, out):
    for b in prange(len(q)):
        x, u = q[b].copy(), v[b].copy()
        work = _workspace(len(x), len(m.mass))
        L, bias = work[0], work[1]
        a = np.empty_like(x)
        for start in range(0, tau.shape[1], refresh):
            _terms(m, x, u, work)
            _factor(L)
            for t in range(start, min(start + refresh, tau.shape[1])):
                for j in range(len(x)):
                    a[j] = tau[b, t, j] - bias[j] - m.damping[j] * u[j]
                _solve(L, a)
                for j in range(len(x)):
                    u[j] += dt * a[j]
                    x[j] += dt * u[j]
                    out[b, t, 0, j] = x[j]
                    out[b, t, 1, j] = u[j]


def _array(x, shape):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.shape != shape or not np.all(np.isfinite(x)):
        raise ValueError(f"Expected finite array of shape {shape}")
    return x


@njit(cache=True)
def _finite(values):
    for x in values.flat:
        if not np.isfinite(x):
            return False
    return True


@njit(cache=True)
def _valid_tree(model):
    n = len(model.armature)
    if not n or not len(model.parent) or model.joint[0] != -1 or model.parent[0] != 0:
        return False
    seen = np.zeros(n, dtype=np.bool_)
    count = 0
    for i in range(1, len(model.parent)):
        j = model.joint[i]
        if model.parent[i] < 0 or model.parent[i] >= i or j < -1 or j >= n:
            return False
        if j >= 0:
            if seen[j] or abs(np.sqrt(_dot(model.axis[j], model.axis[j])) - 1.0) > 1.001e-5:
                return False
            seen[j] = True
            count += 1
    return count == n


def _validate(model):
    # Check indices before handing the tree to bounds-check-free compiled loops.
    n, b = len(model.armature), len(model.mass)
    shapes = [(b,), (b,), (b, 3), (b, 3, 3), (n, 3), (b, 3), (b, 3, 3), (b,), (n,), (n,), (3,)]
    for i, (a, shape) in enumerate(zip(model[:-1], shapes, strict=True)):
        if (
            a.shape != shape
            or (a.dtype.kind != "i" if i < 2 else a.dtype != np.float64)
            or (i >= 2 and not _finite(a))
        ):
            raise ValueError(f"Invalid arm field {Arm._fields[i]}")
    if model.slide.shape != (n,) or model.slide.dtype != bool:
        raise ValueError("Expected boolean slide mask for all joints")
    if not _valid_tree(model):
        raise ValueError("Expected a parent-first tree and one unit axis per hinge")


def dynamics(model, q, velocity):
    """Return joint mass matrix, bias including damping, body origins and rotations."""
    _validate(model)
    shape = (len(model.armature),)
    v = _array(velocity, shape)
    work = _workspace(shape[0], len(model.mass))
    _terms(model, _array(q, shape), v, work)
    mass, bias, origins, rotations = work[:4]
    return mass, bias + model.damping * v, origins, rotations


def rollout(model, q, velocity, torques, dt, refresh=1):
    """Return post-step states [batch, step, (position, velocity), joint].

    refresh > 1 holds the inertia and Coriolis/gravity terms fixed for that
    many steps. Damping, joint torques and integration still update every step.
    """
    if not isinstance(refresh, int) or refresh < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected positive dt and integer refresh interval")
    _validate(model)
    tau = np.asarray(torques)
    if tau.ndim != 3 or not all(tau.shape):
        raise ValueError("Expected nonempty torques [batch, steps, joints]")
    batch, steps, _ = tau.shape
    n = len(model.armature)
    out = np.empty((batch, steps, 2, n))
    _batch(
        model,
        _array(q, (batch, n)),
        _array(velocity, (batch, n)),
        _array(tau, (batch, steps, n)),
        dt,
        refresh,
        out,
    )
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Non-finite rollout")
    return out
