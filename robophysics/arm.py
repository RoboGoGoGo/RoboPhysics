"""Fixed-base articulated dynamics. All state and torque arrays are in SI units."""

from typing import NamedTuple

import numpy as np

from ._backend import njit, prange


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

    @classmethod
    def from_mujoco(cls, model):
        """Copy inertial parameters once. No MuJoCo calls during rollouts."""
        import mujoco as mj

        if (np.any(model.jnt_type != mj.mjtJoint.mjJNT_HINGE)
                or np.any(model.body_jntnum > 1) or np.any(model.jnt_pos)
                or np.any(model.qpos0) or model.nv == 0 or model.nmocap):
            raise ValueError("Expected a fixed base and zero-reference hinges at body origins")
        if (model.ntendon or np.any(model.dof_frictionloss) or np.any(model.jnt_stiffness)
                or np.any(model.body_gravcomp) or model.opt.density or model.opt.viscosity):
            raise ValueError("Unsupported passive forces")

        def rotations(quats):
            out = np.empty((len(quats), 3, 3))
            for r, q in zip(out, quats):
                mj.mju_quat2Mat(r.ravel(), q)
            return out

        r = rotations(model.body_iquat)
        inertia = (r * model.body_inertia[:, None, :]) @ r.transpose(0, 2, 1)
        return cls(model.body_parentid.copy(), model.body_jntadr.copy(), model.body_pos.copy(),
                   rotations(model.body_quat), model.jnt_axis.copy(), model.body_ipos.copy(),
                   inertia, model.body_mass.copy(), model.dof_armature.copy(),
                   model.dof_damping.copy(), model.opt.gravity.copy())


@njit(cache=True)
def _cross(a, b):
    return np.array((a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]))


@njit(cache=True)
def _rotate(axis, angle):
    x, y, z = axis
    s, c = np.sin(angle), np.cos(angle)
    d = 1 - c
    return np.array(((c+x*x*d, x*y*d-z*s, x*z*d+y*s),
                     (x*y*d+z*s, c+y*y*d, y*z*d-x*s),
                     (x*z*d-y*s, y*z*d+x*s, c+z*z*d)))


@njit(cache=True)
def _terms(m, q, v):
    """Project link inertia and zero-qdd inertial wrenches into joint space."""
    nb, n = len(m.mass), len(q)
    R = np.empty((nb, 3, 3))
    R[0] = np.eye(3)
    origin = np.zeros((nb, 3))
    omega = np.zeros((nb, 3))
    alpha = np.zeros((nb, 3))
    accel = np.zeros((nb, 3))
    accel[0] = -m.gravity
    axis = np.empty((n, 3))
    jac = np.empty((n, 3))
    mass = np.diag(m.armature)
    bias = np.zeros(n)
    for i in range(1, nb):
        p, j = m.parent[i], m.joint[i]
        offset = R[p] @ m.offset[i]
        origin[i] = origin[p] + offset
        accel[i] = (accel[p] + _cross(alpha[p], offset)
                    + _cross(omega[p], _cross(omega[p], offset)))
        R[i] = R[p] @ m.rotation[i]
        omega[i] = omega[p]
        alpha[i] = alpha[p]
        if j >= 0:
            axis[j] = R[i] @ m.axis[j]
            R[i] = R[i] @ _rotate(m.axis[j], q[j])
            omega[i] += axis[j] * v[j]
            alpha[i] += _cross(omega[p], axis[j]) * v[j]

        r = R[i] @ m.com[i]
        I = R[i] @ m.inertia[i] @ R[i].T
        force = m.mass[i] * (accel[i] + _cross(alpha[i], r)
                             + _cross(omega[i], _cross(omega[i], r)))
        moment = I @ alpha[i] + _cross(omega[i], I @ omega[i])
        # Walk from the link to the root. Descendant columns are ready first.
        a = i
        while a:
            j = m.joint[a]
            if j >= 0:
                jac[j] = _cross(axis[j], origin[i] + r - origin[a])
                bias[j] += jac[j] @ force + axis[j] @ moment
                angular = I @ axis[j]
                b = i
                while True:
                    k = m.joint[b]
                    if k >= 0:
                        mass[j, k] += m.mass[i] * (jac[j] @ jac[k]) + angular @ axis[k]
                        mass[k, j] = mass[j, k]
                    if b == a:
                        break
                    b = m.parent[b]
            a = m.parent[a]
    return mass, bias, origin, R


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
        for start in range(0, tau.shape[1], refresh):
            L, bias, _, _ = _terms(m, x, u)
            _factor(L)
            for t in range(start, min(start + refresh, tau.shape[1])):
                a = tau[b, t] - bias - m.damping * u
                _solve(L, a)
                u += dt * a
                x += dt * u
                out[b, t, 0] = x
                out[b, t, 1] = u


def _array(x, shape):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.shape != shape or not np.all(np.isfinite(x)):
        raise ValueError(f"Expected finite array of shape {shape}")
    return x


def _validate(model):
    # Check indices before handing the tree to bounds-check-free compiled loops.
    n, b = len(model.armature), len(model.mass)
    shapes = [(b,), (b,), (b, 3), (b, 3, 3), (n, 3), (b, 3), (b, 3, 3),
              (b,), (n,), (n,), (3,)]
    for i, (a, shape) in enumerate(zip(model, shapes)):
        if (a.shape != shape or not np.all(np.isfinite(a))
                or (a.dtype.kind != "i" if i < 2 else a.dtype != np.float64)):
            raise ValueError(f"Invalid arm field {Arm._fields[i]}")
    if (not n or not b or model.joint[0] != -1 or np.any(model.parent < 0)
            or np.any(model.parent[1:] >= np.arange(1, b)) or np.any(model.joint < -1)
            or not np.array_equal(np.sort(model.joint[model.joint >= 0]), np.arange(n))
            or not np.allclose(np.linalg.norm(model.axis, axis=1), 1)):
        raise ValueError("Expected a parent-first tree and one unit axis per hinge")


def dynamics(model, q, velocity):
    """Return joint mass matrix, bias including damping, body origins and rotations."""
    _validate(model)
    shape = (len(model.armature),)
    v = _array(velocity, shape)
    mass, bias, origins, rotations = _terms(model, _array(q, shape), v)
    return mass, bias + model.damping * v, origins, rotations


def rollout(model, q, velocity, torques, dt, refresh=1):
    """Return post-step states [batch, step, (position, velocity), joint].

    refresh > 1 holds the inertia and Coriolis/gravity terms fixed for that
    many steps. Damping, joint torques and integration still update every step.
    """
    if (not isinstance(refresh, int) or refresh < 1 or not np.isfinite(dt) or dt <= 0):
        raise ValueError("Expected positive dt and integer refresh interval")
    _validate(model)
    tau = np.asarray(torques)
    if tau.ndim != 3 or not all(tau.shape):
        raise ValueError("Expected nonempty torques [batch, steps, joints]")
    batch, steps, _ = tau.shape
    n = len(model.armature)
    out = np.empty((batch, steps, 2, n))
    _batch(model, _array(q, (batch, n)), _array(velocity, (batch, n)),
           _array(tau, (batch, steps, n)), dt, refresh, out)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Non-finite rollout")
    return out
