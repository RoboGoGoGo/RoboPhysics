"""Two-way coupling between robot links and sheets, liquids or elastic solids."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ._backend import njit
from ._math import _add, _cross, _dot, _mv, _scale
from .arm import _array, _validate, dynamics
from .liquid import Boundary


@dataclass(frozen=True)
class Sphere:
    body: int
    center: tuple[float, float, float]  # local offset in the body frame
    radius: float
    friction: float = 0.5
    compliant: bool = True  # Participates in optional rigid pad compliance
    floor_contact: bool = True  # Infinite plane only. Finite fixtures always apply.

    def __post_init__(self):
        if (
            not isinstance(self.body, (int, np.integer))
            or self.body < 0
            or not 0 < self.radius < np.inf
            or not 0 <= self.friction < np.inf
        ):
            raise ValueError("Invalid collision sphere")
        object.__setattr__(self, "center", tuple(_array(self.center, (3,))))
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(self, "friction", float(self.friction))


@dataclass(frozen=True)
class LinkBox:
    """Oriented collision box in the local frame of a rigid robot link."""

    body: int
    center: tuple
    half: tuple
    rotation: tuple = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    friction: float = 0.5
    compliant: bool = False
    floor_contact: bool = True
    radius = None

    def __post_init__(self):
        from .scene import Fixed

        if not isinstance(self.body, (int, np.integer)) or self.body < 0:
            raise ValueError("Invalid link index")
        shape = Fixed(
            self.center, half_extents=self.half, rotation=self.rotation, friction=self.friction
        )
        object.__setattr__(self, "center", tuple(shape.position))
        object.__setattr__(self, "half", tuple(shape.half))
        object.__setattr__(self, "rotation", tuple(map(tuple, shape.rotation)))


@dataclass(frozen=True)
class Contact:
    sphere: int
    face: int
    normal: np.ndarray
    impulse: np.ndarray  # N s delivered to the deformable surface


@njit(cache=True)
def _closest(triangle, p):
    """Barycentric coordinates of the closest point, including edge regions."""
    a, b, c = triangle
    e, f = b - a, c - a
    n = _cross(e, f)
    nn = _dot(n, n)
    if nn < 1e-26:
        raise ValueError("Degenerate contact triangle")
    u = _dot(_cross(p - a, f), n) / nn
    v = _dot(_cross(e, p - a), n) / nn
    if min(u, v, 1 - u - v) >= 0:
        return np.array([1 - u - v, u, v])
    best = np.inf
    for i, j in ((0, 1), (1, 2), (2, 0)):
        direction = triangle[j] - triangle[i]
        t = min(1.0, max(0.0, (p - triangle[i]) @ direction / (direction @ direction)))
        d = triangle[i] + t * direction - p
        if d @ d < best:
            best = d @ d
            weights = np.zeros(3)
            weights[i], weights[j] = 1 - t, t
    return weights


def point_jacobian(arm, origins, rotations, body, point):
    """Map joint velocities to world velocity at a point fixed to one body."""
    _validate(arm)
    nb = len(arm.mass)
    if not isinstance(body, (int, np.integer)) or not 0 <= body < nb:
        raise ValueError("Invalid body index")
    return _jacobian(
        arm, _array(origins, (nb, 3)), _array(rotations, (nb, 3, 3)), int(body), _array(point, (3,))
    )


@njit(cache=True)
def _jacobian(arm, origins, rotations, body, point):
    J = np.zeros((3, len(arm.axis)))
    while body:
        j = arm.joint[body]
        if j >= 0:
            axis = _mv(rotations[body], arm.axis[j])
            col = axis if arm.slide[j] else _cross(axis, point - origins[body])
            for k in range(3):
                J[k, j] = col[k]
        body = arm.parent[body]
    return J


class _Rows(NamedTuple):
    face: np.ndarray
    weights: np.ndarray
    weighted: np.ndarray
    normal: np.ndarray
    gap: np.ndarray
    jac: np.ndarray
    response: np.ndarray
    kn: np.ndarray
    kt: np.ndarray
    multiplier: np.ndarray


@njit(cache=True)
def _surface_jacobian(arm, origins, rotations, body, center, point):
    if arm is not None:
        return _jacobian(arm, origins, rotations, body, point)
    # Free body coordinates are linear and angular world velocities.
    J = np.eye(3, 6)
    x, y, z = point - center
    J[0, 4], J[0, 5] = z, -y
    J[1, 3], J[1, 5] = -z, x
    J[2, 3], J[2, 4] = y, -x
    return J


@njit(cache=True)
def _allocate_rows(count, width):
    return _Rows(
        np.empty(count, dtype=np.int64),
        np.empty((count, 3)),
        np.empty((count, 3)),
        np.empty((count, 3)),
        np.empty(count),
        np.empty((count, 3, width)),
        np.empty((count, width, 3)),
        np.empty(count),
        np.empty(count),
        np.zeros((count, 3)),
    )


@njit(cache=True)
def _add_row(rows, used, f, weights, n, gap, J, inv, vertex_inverse):
    """Couple a barycentric surface point to the rigid point with Jacobian J."""
    response = inv @ J.T
    weighted = vertex_inverse * weights
    K = J @ response + np.eye(3) * (weights @ weighted)
    kn = n @ K @ n
    if kn < 1e-14:
        return used
    rows.face[used] = f
    rows.weights[used] = weights
    rows.weighted[used] = weighted
    rows.normal[used] = n
    rows.gap[used] = gap
    rows.jac[used] = J
    rows.response[used] = response
    rows.kn[used], rows.kt[used] = kn, np.trace(K) - kn
    return used + 1


@njit(cache=True)
def _prepare(arm, origins, rotations, body, center, radius, inv, dq, x, predicted, faces, w):
    J = _surface_jacobian(arm, origins, rotations, body, center, center)
    target = center + J @ dq
    lo = np.minimum(center, target) - radius
    hi = np.maximum(center, target) + radius
    candidates = np.empty(len(faces), dtype=np.int64)
    count = 0
    for f in range(len(faces)):
        a, b, c = faces[f]
        for k in range(3):
            if (
                min(x[a, k], x[b, k], x[c, k], predicted[a, k], predicted[b, k], predicted[c, k])
                > hi[k]
                or max(x[a, k], x[b, k], x[c, k], predicted[a, k], predicted[b, k], predicted[c, k])
                < lo[k]
            ):
                break
        else:
            candidates[count] = f
            count += 1

    rows = _allocate_rows(count, len(dq))
    used = 0
    for f in candidates[:count]:
        ids = faces[f]
        triangle = x[ids]
        weights = _closest(triangle, center)
        delta = weights @ triangle - center
        distance = np.sqrt(delta @ delta)
        if distance < 1e-12:
            raise ValueError(
                "Sphere center lies on the contact surface. Reduce timestep or fix initial pose"
            )
        n = delta / distance
        # Use the barycentric material point on both sides. Applying
        # friction at the sphere skin instead introduces a spurious torque
        # whenever the contact gap or the sheet thickness is nonzero.
        point = center + delta
        J = _surface_jacobian(arm, origins, rotations, body, center, point)
        used = _add_row(rows, used, f, weights, n, distance - radius, J, inv, w[ids])
    return rows, used


@njit(cache=True)
def _relative(x, initial, ids, weights, J, dq):
    result = np.empty(3)
    for k in range(3):
        value = 0.0
        for j in range(3):
            value += weights[j] * (x[ids[j], k] - initial[ids[j], k])
        for j in range(len(dq)):
            value -= J[k, j] * dq[j]
        result[k] = value
    return result


@njit(cache=True)
def _apply(x, ids, weighted, dq, response, delta):
    for j in range(len(dq)):
        dq[j] -= _dot(response[j], delta)
    for j in range(3):
        for k in range(3):
            x[ids[j], k] += weighted[j] * delta[k]


@njit(cache=True)
def _solve_rows(rows, used, faces, x, initial, dq, friction):
    # Multipliers have units of impulse times dt. Both sides receive the
    # same correction mapped through their own inverse mass matrices.
    for i in range(used):
        ids = faces[rows.face[i]]
        weights, weighted = rows.weights[i], rows.weighted[i]
        n, lam = rows.normal[i], rows.multiplier[i]
        J, B = rows.jac[i], rows.response[i]
        relative = _relative(x, initial, ids, weights, J, dq)
        old = _dot(n, lam)
        normal = max(0.0, old - (rows.gap[i] + _dot(n, relative)) / rows.kn[i])
        if normal == 0.0 and old == 0.0:
            continue
        _apply(x, ids, weighted, dq, B, _scale(n, normal - old))
        tangent = _add(lam, _scale(n, -old))
        if rows.kt[i] > 1e-14:
            slip = _relative(x, initial, ids, weights, J, dq)
            slip_t = _add(slip, _scale(n, -_dot(n, slip)))
            trial = _add(tangent, _scale(slip_t, -1 / rows.kt[i]))
            limit = friction * normal
            length = np.sqrt(_dot(trial, trial))
            if length > limit:
                trial = _scale(trial, limit / length)
            _apply(x, ids, weighted, dq, B, _add(trial, _scale(tangent, -1.0)))
            tangent = trial
        for k in range(3):
            lam[k] = n[k] * normal + tangent[k]


@njit(cache=True)
def _boundaries(mass):
    # No tolerance here. Even small nonzero couplings must survive.
    ends = [0]
    last = 0
    for i in range(len(mass)):
        for j in range(len(mass) - 1, max(i, last), -1):
            if mass[i, j] != 0.0:
                last = j
                break
        if i >= last:
            ends.append(i + 1)
    return ends


def _inverse_blocks(mass):
    ends = _boundaries(mass) if len(mass) >= 32 else [0, len(mass)]
    if len(ends) == 2:
        return np.linalg.inv(mass), ()
    blocks = tuple(slice(i, j) for i, j in zip(ends, ends[1:], strict=False))
    inv = np.zeros_like(mass)
    for block in blocks:
        inv[block, block] = np.linalg.inv(mass[block, block])
    return inv, blocks


class _Constraints:
    def __init__(self, arm, q, v, effort, dt, spheres, limits, frictionloss):
        self.arm, self.spheres = arm, spheres
        mass, bias, self.origins, self.rotations = dynamics(arm, q, v)
        if callable(effort):
            effort = effort(mass, bias, self.origins, self.rotations)
        effort = _array(effort, q.shape)
        self.inv, self.blocks = _inverse_blocks(mass)
        self.dq = dt * (v + dt * (self.inv @ (effort - bias)))
        self.bounds = None if limits is None else limits - q[:, None]
        self.dry = np.zeros_like(q)
        self.cap = frictionloss * dt**2
        self.rows = []

    def liquid_impulses(self, liquid, dt, tank_origin, solids=None, membrane=None):
        # A grid impulse on any probe changes the velocity of every other
        # probe on the same kinematic tree through J M^-1 J^T.
        J = np.empty((3 * len(self.spheres), len(self.dq)))
        boundaries = []
        for i, sphere in enumerate(self.spheres):
            body = int(sphere.body)
            center = self.origins[body] + self.rotations[body] @ sphere.center
            jac = _jacobian(self.arm, self.origins, self.rotations, body, center)
            J[3 * i : 3 * i + 3] = jac
            boundaries.append(
                Boundary(tuple(center - tank_origin), sphere.radius, tuple(jac @ self.dq / dt))
            )
        response = self.inv @ J.T
        impulses = liquid._advance(dt, self.arm.gravity, boundaries, J @ response, solids, membrane)
        self.dq += dt * (response @ impulses.ravel())
        return impulses

    def prepare(self, sheet, predicted, w):
        self.prepare_surface(sheet.x, sheet.faces, predicted, w, sheet.material.thickness / 2)

    def prepare_surface(self, initial, faces, predicted, w, offset=0.0):
        self.initial, self.faces = initial, faces
        for sphere in self.spheres:
            body = int(sphere.body)
            center = self.origins[body] + self.rotations[body] @ sphere.center
            radius = sphere.radius + offset
            self.rows.append(
                _prepare(
                    self.arm,
                    self.origins,
                    self.rotations,
                    body,
                    center,
                    radius,
                    self.inv,
                    self.dq,
                    initial,
                    predicted,
                    faces,
                    w,
                )
            )

    def solve(self, x):
        for sphere, (rows, used) in zip(self.spheres, self.rows, strict=True):
            _solve_rows(rows, used, self.faces, x, self.initial, self.dq, sphere.friction)
        self.solve_joints()

    def solve_joints(self):
        for j in range(len(self.dq)):
            k = self.inv[j, j]
            if self.cap[j]:
                new = np.clip(self.dry[j] - self.dq[j] / k, -self.cap[j], self.cap[j])
                self.dq += self.inv[:, j] * (new - self.dry[j])
                self.dry[j] = new
            if self.bounds is not None:
                clipped = np.clip(self.dq[j], *self.bounds[j])
                self.dq += self.inv[:, j] * ((clipped - self.dq[j]) / k)


def _prepare_step(arm, q, v, effort, dt, spheres, limits, frictionloss, *, rigid=False):
    n = len(arm.axis)
    q, v = (_array(a, (n,)) for a in (q, v))
    spheres = tuple(spheres)
    from .link_geometry import LinkMesh

    allowed = (Sphere, LinkBox, LinkMesh) if rigid else Sphere
    if any(not isinstance(s, allowed) or s.body >= len(arm.mass) for s in spheres):
        raise ValueError("Invalid collision sphere")
    if limits is not None:
        limits = _array(limits, (n, 2))
        if np.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("Inverted joint limits")
    frictionloss = np.zeros(n) if frictionloss is None else _array(frictionloss, (n,))
    if np.any(frictionloss < 0) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid friction or timestep")
    return q, _Constraints(arm, q, v, effort, dt, spheres, limits, frictionloss)


def step_liquid(
    arm,
    q,
    v,
    effort,
    dt,
    liquid,
    spheres,
    *,
    tank_origin=(0.0, 0.0, 0.0),
    limits=None,
    frictionloss=None,
    iterations=12,
):
    """Advance the liquid in place. Return q, v and per-sphere impulses on the arm."""
    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Expected positive joint constraint iterations")
    q, constraints = _prepare_step(arm, q, v, effort, dt, spheres, limits, frictionloss)
    impulses = constraints.liquid_impulses(liquid, dt, _array(tank_origin, (3,)))
    if limits is not None or frictionloss is not None:
        for _ in range(iterations):
            constraints.solve_joints()
    return q + constraints.dq, constraints.dq / dt, impulses


def step(
    arm,
    q,
    v,
    effort,
    dt,
    sheet,
    spheres,
    *,
    iterations=12,
    fluid=None,
    liquid=None,
    tank_origin=(0.0, 0.0, 0.0),
    floor=-np.inf,
    forces=None,
    limits=None,
    frictionloss=None,
):
    """Advance a robot and sheet. Return new q, v and active contacts.

    Joint input arrays are read-only. Sheet and optional fluid advance in place.
    Pass limits as [joints, 2] and dry friction magnitudes as [joints].
    """
    q, constraints = _prepare_step(arm, q, v, effort, dt, spheres, limits, frictionloss)
    sheet.step(
        dt,
        iterations=iterations,
        forces=forces,
        floor=floor,
        fluid=fluid,
        liquid=liquid,
        tank_origin=tank_origin,
        gravity=arm.gravity,
        _constraints=constraints,
    )
    return _result(q, constraints, dt)


def _result(q, constraints, dt):
    contacts = [
        Contact(index, int(row.face[i]), row.normal[i].copy(), row.multiplier[i] / dt)
        for index, (row, used) in enumerate(constraints.rows)
        for i in range(used)
        if row.multiplier[i] @ row.normal[i] > 0
    ]
    return q + constraints.dq, constraints.dq / dt, contacts


@dataclass(frozen=True)
class Stitch:
    """Coincident material vertices. Compliance in m/N, zero for a rigid seam."""

    first: str
    i: int
    second: str
    j: int
    compliance: float = 0.0

    def _bind(self, materials):
        if self.first == self.second or not 0 <= self.compliance < np.inf:
            raise ValueError("Expected distinct stitched materials and nonnegative compliance")
        free = False
        for name, index in ((self.first, self.i), (self.second, self.j)):
            if (
                name not in materials
                or type(index) is not int
                or not 0 <= index < len(materials[name].x)
            ):
                raise ValueError("Invalid stitch vertex")
            free |= not materials[name].pinned[index]
        if not free:
            raise ValueError("A stitch needs a movable endpoint")
        keys = list(materials)
        return keys.index(self.first), self.i, keys.index(self.second), self.j, self.compliance


class MaterialContacts(dict):
    """Per-material dry contacts and ordered seam impulses on first endpoints in N s."""

    def __init__(self, contacts, stitch_impulses):
        super().__init__(contacts)
        self.stitch_impulses = stitch_impulses


def _bind_stitches(materials, stitches):
    seams = []
    used = set()
    for stitch in stitches:
        if not isinstance(stitch, Stitch):
            raise ValueError("Expected Stitch attachments")
        bound = stitch._bind(materials)
        key = frozenset((bound[:2], bound[2:4]))
        if key in used:
            raise ValueError("Duplicate stitch")
        used.add(key)
        seams.append(bound)
    return seams


def step_materials(
    arm,
    q,
    v,
    effort,
    dt,
    materials,
    spheres,
    *,
    iterations=12,
    liquid=None,
    tank_origin=(0.0, 0.0, 0.0),
    limits=None,
    frictionloss=None,
    options=None,
    stitches=(),
):
    """Advance named sheets and soft solids with one robot and optional shared liquid.

    Returns q, v and dry contacts keyed by material. Read wet impulses from
    liquid.boundary_impulses and each material.liquid_impulses. Surfaces
    interact through the robot, shared grid and optional stitches. Direct surface collisions are excluded.
    """
    from copy import copy

    from ._wet_sheet import integrate
    from .elastic import SoftBody
    from .liquid import Liquid
    from .sheet import Sheet

    if (
        not isinstance(materials, dict)
        or not materials
        or len({id(m) for m in materials.values()}) != len(materials)
    ):
        raise ValueError("Expected distinct named materials")
    options = {} if options is None else options
    if (
        not isinstance(options, dict)
        or options.keys() - materials.keys()
        or (liquid is not None and not isinstance(liquid, Liquid))
    ):
        raise ValueError("Expected per-material options and an optional Liquid")
    if liquid is not None and not all(a.flags.writeable for a in liquid._state()):
        raise ValueError("Expected writable liquid state")
    q, shared = _prepare_step(arm, q, v, effort, dt, spheres, limits, frictionloss)
    stages = []
    groups = {}
    pending = []
    for name, model in materials.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or not isinstance(model, (Sheet, SoftBody))
        ):
            raise ValueError("Expected named sheets or soft solids")
        solid = isinstance(model, SoftBody)
        allowed = {"forces", "floor"}
        if solid:
            allowed.update(("planes", "friction"))
        opts = options.get(name, {})
        if not isinstance(opts, dict) or opts.keys() - allowed:
            raise ValueError(f"Invalid material settings for {name}")
        # Stage writable history only. Preserve immutable topology and user views.
        work = copy(model)
        fields = ("x", "v", "liquid_impulses") + (
            ("reaction", "relaxed_strain")
            if solid
            else ("_edge_force", "_hinge_force", "rest_angles")
        )
        for field in fields:
            value = getattr(model, field)
            if not value.flags.writeable:
                raise ValueError("Expected writable material state")
            setattr(work, field, value.copy())
        pending.append((model, work, fields))
        # A separate manifold per surface shares the same dq and dry impulses.
        constraints = copy(shared)
        constraints.rows = []
        groups[name] = constraints
        stages.append(
            work._stages(
                dt,
                gravity=arm.gravity,
                iterations=iterations,
                liquid=liquid,
                tank_origin=tank_origin,
                _constraints=constraints,
                **opts,
            )
        )
    seams = _bind_stitches(materials, stitches)
    loads = integrate(stages, dt, arm.gravity, liquid, tank_origin, shared, iterations, seams)
    for model, work, fields in pending:
        for field in fields:
            getattr(model, field)[:] = getattr(work, field)
        if isinstance(model, SoftBody):
            model.dissipated = work.dissipated
            model.plane_impulses = work.plane_impulses
    return (
        q + shared.dq,
        shared.dq / dt,
        MaterialContacts({name: _result(q, group, dt)[2] for name, group in groups.items()}, loads),
    )


def step_elastic(
    arm,
    q,
    v,
    effort,
    dt,
    body,
    spheres,
    *,
    iterations=12,
    planes=(),
    floor=-np.inf,
    friction=0.5,
    forces=None,
    liquid=None,
    tank_origin=(0.0, 0.0, 0.0),
    limits=None,
    frictionloss=None,
):
    """Advance a robot and a tetrahedral SoftBody through shared impulses.

    Contacts index body.surface[0] and report impulses on the solid. The
    opposite impulse acts on the pad through the arm's point Jacobian.
    Input joint arrays are read-only. Start with all pad centers outside.
    With liquid, the grid exchanges momentum with both the robot and the
    solid before dry contact. Their water impulses are recorded separately.
    """
    from .elastic import SoftBody

    if not isinstance(body, SoftBody):
        raise ValueError("Expected a SoftBody")
    q, constraints = _prepare_step(arm, q, v, effort, dt, spheres, limits, frictionloss)
    body.step(
        dt,
        gravity=arm.gravity,
        forces=forces,
        liquid=liquid,
        tank_origin=tank_origin,
        iterations=iterations,
        planes=planes,
        floor=floor,
        friction=friction,
        _constraints=constraints,
    )
    return _result(q, constraints, dt)
