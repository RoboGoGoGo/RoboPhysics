"""Impulse contact between an articulated robot, free bodies and a horizontal table."""

from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np

from . import _collision
from ._articulated import fixture_parts, robot_parts, wet_parts
from ._backend import get_num_threads, njit, prange
from ._bounds import _resolve, _unresolved
from ._collision import distance as shape_distance
from ._collision import overlapping_pairs
from ._math import _cross, _dot
from ._rotation import midpoint
from .arm import _array
from .contact import _jacobian, _prepare_step
from .fixture import Fixture, _transmissions
from .link_geometry import LinkMesh
from .mechanisms import equations, project_constraints
from .mesh import surface_contacts
from .scene import Fixed, StaticScene
from .solid import Solid, sphere_contacts
from .surfaces import pair_key
from .surfaces import response as surface_response

_CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))
_IDENTITY = np.eye(3)


@njit(cache=True)
def _possible_contacts(
    arm, origins, rotations, links, offsets, radii, centers, bounds, velocity, dt, floor
):
    """Reject separated probes before building contact rows.

    A sphere's spin contributes no velocity along its contact normal.
    Evaluating relative velocity at its center therefore gives a bound
    on the closing speed, even for rotating boxes.
    """
    n = len(arm.axis)
    points = np.empty((len(links), 3))
    speeds = np.empty_like(points)
    active = np.empty((len(links), len(bounds) + 1), dtype=np.bool_)
    for i, link in enumerate(links):
        p = origins[link] + rotations[link] @ offsets[i]
        points[i] = p
        u = _jacobian(arm, origins, rotations, link, p) @ velocity[:n]
        speeds[i] = u
        active[i, -1] = p[2] + min(0.0, dt * u[2]) <= floor + radii[i] + 1e-7
        for j in range(len(bounds)):
            start = len(velocity) - 6 * (len(bounds) - j)
            delta = p - centers[j]
            w = _cross(velocity[start + 3 : start + 6], delta)
            speed2 = 0.0
            for k in range(3):
                speed2 += (u[k] - velocity[start + k] - w[k]) ** 2
            reach = bounds[j] + radii[i] + dt * np.sqrt(speed2) + 1e-7
            active[i, j] = _dot(delta, delta) <= reach * reach
    return points, active, speeds


@njit(cache=True)
def _link_candidates(centers, speeds, radii, pairs, dt):
    hits = []
    for k in range(len(pairs)):
        i, j = pairs[k]
        dist2, speed2 = 0.0, 0.0
        for axis in range(3):
            dist2 += (centers[i, axis] - centers[j, axis]) ** 2
            speed2 += (speeds[i, axis] - speeds[j, axis]) ** 2
        if dist2 <= (radii[i] + radii[j] + dt * np.sqrt(speed2) + 1e-7) ** 2:
            hits.append(k)
    return hits


@njit(cache=True)
def _group_candidates(points, speeds, radii, groups, dt):
    # Sweep conservative intervals on the longest axis, then do the same
    # relative swept-sphere test as for explicitly requested pairs.
    hits = []
    span = np.empty(3)
    for axis in range(3):
        span[axis] = np.max(points[:, axis]) - np.min(points[:, axis])
    axis = np.argmax(span)
    reach = radii + dt * np.sqrt((speeds * speeds).sum(axis=1)) + 1.0e-7
    start = points[:, axis] - reach
    order = np.argsort(start)
    for a in range(len(order)):
        i = order[a]
        end = points[i, axis] + reach[i]
        for b in range(a + 1, len(order)):
            j = order[b]
            if start[j] > end:
                break
            if groups[i] == groups[j]:
                continue
            d2, u2 = 0.0, 0.0
            for k in range(3):
                d2 += (points[i, k] - points[j, k]) ** 2
                u2 += (speeds[i, k] - speeds[j, k]) ** 2
            if d2 <= (radii[i] + radii[j] + dt * np.sqrt(u2) + 1.0e-7) ** 2:
                hits.append((min(i, j), max(i, j)))
    return hits


class LinkPairs:
    """Explicit collision pairs indexed into the robot sphere sequence."""

    def __init__(self, spheres, pairs, *, groups=None):
        self.spheres = tuple(spheres)
        unique = set()
        for i, j in pairs:
            if not all(
                isinstance(k, (int, np.integer)) and 0 <= k < len(self.spheres) for k in (i, j)
            ):
                raise ValueError("Invalid link collision pair index")
            if self.spheres[i].body == self.spheres[j].body:
                raise ValueError("Cannot pair probes on the same link")
            unique.add((min(i, j), max(i, j)))
        self.explicit = np.array(sorted(unique), dtype=np.int64).reshape(-1, 2)
        self.explicit.flags.writeable = False
        self.groups = None
        if groups is not None:
            labels = np.asarray(groups)
            if labels.shape != (len(spheres),) or labels.dtype.kind not in "iu":
                raise ValueError("Expected one integer group per probe")
            by_link = {}
            for s, g in zip(spheres, labels, strict=False):
                if by_link.setdefault(s.body, g) != g:
                    raise ValueError("One link cannot belong to different groups")
            if any(labels[i] != labels[j] for i, j in unique):
                raise ValueError("Cross-group pairs already enabled")
            self.groups = labels.copy()
            self.groups.flags.writeable = False

    @property
    def indices(self):
        """Materialize the fixed candidate set for batched graph capture."""
        if self.groups is None:
            return self.explicit
        i, j = np.triu_indices(len(self.groups), 1)
        cross = self.groups[i] != self.groups[j]
        all_pairs = np.vstack((self.explicit, np.column_stack((i[cross], j[cross]))))
        result = all_pairs[np.lexsort((all_pairs[:, 1], all_pairs[:, 0]))]
        result.flags.writeable = False
        return result

    def candidates(self, points, speeds, radii, dt):
        hits = [
            tuple(self.explicit[k])
            for k in _link_candidates(points, speeds, radii, self.explicit, dt)
        ]
        if self.groups is not None and len(points):
            hits.extend(_group_candidates(points, speeds, radii, self.groups, dt))
            hits.sort()
        return hits


@njit(cache=True)
def _floor_possible(points, center, velocity, dt, floor):
    result = np.empty(len(points), dtype=np.bool_)
    for k, p in enumerate(points):
        vz = velocity[2] + velocity[3] * (p[1] - center[1]) - velocity[4] * (p[0] - center[0])
        result[k] = p[2] + min(0.0, dt * vz) <= floor + 1e-7
    return result


def _skew(r):
    x, y, z = r
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class Body:
    """Uniform solid, with world-space linear velocity and angular momentum."""

    def __init__(
        self,
        mass,
        position,
        *,
        half_extents=None,
        radius=None,
        solid=None,
        friction=0.5,
        rotation_method="midpoint",
    ):
        if rotation_method not in ("midpoint", "frozen"):
            raise ValueError("Unknown rotation method")
        self.rotation_method = rotation_method
        if sum(x is not None for x in (radius, half_extents, solid)) != 1:
            raise ValueError("Specify radius, box half extents or a solid")
        if not np.isfinite([friction, mass]).all() or friction < 0 or mass <= 0:
            raise ValueError("Invalid mass or friction")
        self.mass, self.friction = mass, friction
        self.radius = radius
        self.solid = solid
        self.rotation = np.eye(3)
        if radius is not None:
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Invalid radius")
            self.inertia = np.full(3, 0.4 * mass * radius**2)
        elif solid is not None:
            if not isinstance(solid, Solid):
                raise ValueError("Expected a Solid")
            self.half = np.max(abs(solid.vertices), axis=0)
            self.inertia = mass * solid.inertia
            self.rotation = solid.axes.copy()
        else:
            self.half = _array(half_extents, (3,)).copy()
            if np.any(self.half <= 0):
                raise ValueError("Invalid box size")
            x, y, z = self.half**2
            self.inertia = mass / 3 * np.array([y + z, x + z, x + y])
        self.position = _array(position, (3,)).copy()
        self.velocity = np.zeros(3)
        self.angular_momentum = np.zeros(3)

    @classmethod
    def from_solid(cls, mass, position, solid, *, rotation=None, **options):
        """Place a solid by its authored origin instead of its center of mass."""
        if not isinstance(solid, Solid):
            raise ValueError("Expected a Solid")
        frame = np.eye(3) if rotation is None else _array(rotation, (3, 3))
        if not _valid_frame(frame):
            raise ValueError("Invalid body rotation")
        center = _array(position, (3,)) + frame @ solid.center
        body = cls(mass, center, solid=solid, **options)
        body.rotation = frame @ solid.axes
        return body

    def authored_pose(self):
        """Return the world position and rotation of the original geometry frame."""
        if self.solid is None:
            return self.position.copy(), self.rotation.copy()
        frame = self.rotation @ self.solid.axes.T
        return self.position - frame @ self.solid.center, frame

    def apply_impulse(self, impulse, *, point=None):
        """Apply a world-space impulse in N s, by default at the center of mass."""
        impulse = _array(impulse, (3,))
        if point is not None:
            lever = _array(point, (3,)) - self.position
            self.angular_momentum += np.cross(lever, impulse)
        self.velocity += impulse / self.mass

    def _inverse_inertia(self):
        return (self.rotation / self.inertia) @ self.rotation.T

    def _attitude(self, omega, dt, momentum, initial_omega):
        if self.rotation_method == "midpoint":
            # Recover only the angular impulse. Reconstructing the entire
            # momentum each step amplifies frame roundoff over long flights.
            momentum = momentum + self.rotation @ (
                self.inertia * (self.rotation.T @ (omega - initial_omega))
            )
            if self.radius is None:
                return momentum, midpoint(self.rotation, self.inertia, momentum, dt)
        else:
            momentum = self.rotation @ (self.inertia * (self.rotation.T @ omega))
        angle = np.linalg.norm(omega) * dt
        rotation = self.rotation
        if angle > 1e-14:
            A = _skew(omega * (dt / angle))
            rotation = (
                np.eye(3) + np.sin(angle) * A + (1 - np.cos(angle)) * (A @ A)
            ) @ self.rotation
        return momentum, rotation

    def _distance(self, center):
        if self.solid is not None:
            d, n = self.solid.distance(self.rotation.T @ (center - self.position))
            return d, self.rotation @ n
        return shape_distance(self, center)


@dataclass(frozen=True)
class PadCompliance:
    """Normal stiffness (N/m), damping (N s/m) and disk radius (m) per probe."""

    stiffness: float
    damping: float
    patch_radius: float = 0.0

    def __post_init__(self):
        if (
            not np.isfinite([self.stiffness, self.damping, self.patch_radius]).all()
            or self.stiffness <= 0
            or self.damping < 0
            or self.patch_radius < 0
        ):
            raise ValueError("Invalid contact stiffness or damping")


@dataclass(frozen=True)
class Impact:
    sphere: int | None  # Index of the robot pad, if involved
    point: np.ndarray
    normal: np.ndarray
    impulse: np.ndarray  # impulse on the payload, or the pad for pad-table contacts
    pad_table: bool = False
    body: int | None = 0  # Index receiving impulse, None for pad-table contact
    other: int | None = None  # Index receiving the opposite impulse for a body pair
    spin_impulse: float = 0.0  # N m s about the normal, on the same receiver as impulse
    fixed: int | None = None  # Index in StaticScene.shapes for a world fixture
    other_sphere: int | None = None  # Opposite robot probe for a self contact
    fixture: int | None = None  # Moving fixture receiving the opposite impulse
    other_fixture: int | None = None  # Fixture receiving impulse for a moving pair
    rolling_impulse: np.ndarray | None = None
    time_offset: float | None = None  # Seconds from the start of the tick for resolved events


@njit(cache=True)
def _angular_row(arm, rotations, link, direction, row):
    while link:
        joint = arm.joint[link]
        if joint >= 0 and not arm.slide[joint]:
            row[joint] = direction @ (rotations[link] @ arm.axis[joint])
        link = arm.parent[link]


def _twist_rows(rows, arm, c, inertia, sparse, width, lever, fixtures, inverse):
    """Project relative angular velocity onto the contact normal in m/s."""
    n = len(arm.axis)
    jac = np.zeros((len(rows), width))
    response = np.zeros_like(jac)
    for i, row in enumerate(rows):
        index, _, normal, _, _, _, fixed, body = row[:8]
        if index is None or row[9] == 0 or row[11] is not None or not c.spheres[index].compliant:
            continue
        link = c.spheres[index].body
        direction = (lever if fixed else -lever) * normal
        _angular_row(arm, c.rotations, link, direction, jac[i])
        m = n + len(fixtures)
        if row[12] is not None:
            fixture = fixtures[row[12]]
            if fixture.pivot is not None:
                jac[i, n + row[12]] = -direction @ fixture.axis
        response[i, :m] = inverse @ jac[i, :m]
        if not fixed:
            start = m + 6 * (0 if sparse else body) + 3
            jac[i, start : start + 3] = -direction
            response[i, start : start + 3] = inertia[body] @ (-direction)
    return jac, response


@njit(cache=True)
def _project_patch(slide, spin, kt, ks, limit):
    """Metric projection onto the shared sliding and spinning friction ball."""
    if limit <= 0:
        return 0.0, 0.0
    if slide * slide + spin * spin <= limit * limit:
        return 1.0, spin
    # Solve the scalar Lagrange multiplier equation. The larger of the
    # single-axis roots is a lower bound. Newton approaches from below.
    lam = max(kt * (slide / limit - 1), ks * (abs(spin) / limit - 1), 0.0)
    for _ in range(12):
        scale = kt / (kt + lam)
        turn = spin * ks / (ks + lam)
        a, b = (scale * slide) ** 2, turn * turn
        extra = a + b - limit * limit
        if extra <= 1e-12 * limit * limit:
            break
        lam += 0.5 * extra / (a / (kt + lam) + b / (ks + lam))
    correction = min(1.0, limit / np.sqrt(a + b))
    return scale * correction, turn * correction


def _warm_start(previous, rows, velocity, response, columns, eligible=None):
    """Match each old patch point once and project into the current friction cone."""
    impulses = np.zeros((len(rows), 3))
    groups = {}
    for hit in previous:
        if not isinstance(hit, Impact):
            raise ValueError("Expected prior Impact records")
        key = (
            hit.sphere,
            hit.body,
            hit.other,
            hit.fixed,
            hit.other_sphere,
            hit.fixture,
            hit.other_fixture,
        )
        groups.setdefault(key, []).append(hit)
    for i, row in enumerate(rows):
        if eligible is not None and not eligible[i]:
            continue
        key = (row[0], row[7], row[8], row[10], row[11], row[12], row[13])
        candidates = groups.get(key)
        if not candidates:
            continue
        normal = row[2]
        best = None
        closest = 0.002**2
        for j, hit in enumerate(candidates):
            delta = hit.point - row[1]
            dist = delta @ delta
            if dist < closest and hit.normal @ normal > 0.995:
                closest, best = dist, j
        if best is None:
            continue
        prior = candidates.pop(best).impulse * (0.65 if eligible is None else 1.0)
        load = prior @ normal
        if load <= 0:
            continue
        tangent = prior - load * normal
        tangent *= min(1.0, row[4] * load / max(np.linalg.norm(tangent), 1e-20))
        impulses[i] = load * normal + tangent
        dv = response[i] @ impulses[i]
        if len(columns):
            velocity[columns[i]] += dv
        else:
            velocity += dv
    return impulses


@njit(cache=True)
def _normal_error(v, columns, jac, normals, target, softness, kn, adhesion, impulses, order=None):
    """Largest remaining projected normal correction, in velocity units."""
    local = np.empty(jac.shape[2]) if len(columns) else v
    peak = 0.0
    for row in range(len(jac) if order is None else len(order)):
        i = row if order is None else order[row]
        if len(columns):
            for k in range(len(local)):
                local[k] = v[columns[i, k]]
        normal = normals[i]
        load = _dot(normal, impulses[i])
        residual = target[i] - _dot(normal, jac[i] @ local) - softness[i] * load
        # Separating contacts on the lower impulse bound need no correction.
        correction = max(-(kn[i] + softness[i]) * (load + adhesion[i]), residual)
        peak = max(peak, abs(correction))
    return peak


@njit(cache=True)
def _solve(
    v,
    columns,
    J,
    response,
    normals,
    target,
    mu,
    normal_k,
    adhesion,
    softness,
    tangent_k,
    joint_inv,
    lower,
    upper,
    dry_cap,
    slip_speed,
    iterations,
    twist,
    twist_response,
    twist_k,
    impulses,
    spin,
    dry,
    stops,
    final,
    order=None,
):
    """Projected Gauss-Seidel with a circular Coulomb bound per contact."""
    local = np.empty(J.shape[2]) if len(columns) else v
    for _ in range(iterations):
        for row in range(len(J) if order is None else len(order)):
            i = row if order is None else order[row]
            if len(columns):
                for k in range(len(local)):
                    local[k] = v[columns[i, k]]
            n, old = normals[i], impulses[i]
            relative = J[i] @ local
            pn = _dot(old, n)
            residual = target[i] - _dot(relative, n) - softness[i] * pn
            next_pn = max(-adhesion[i], pn + residual / (normal_k[i] + softness[i]))
            if next_pn == 0.0 and pn == 0.0 and adhesion[i] == 0:
                continue
            change = (next_pn - pn) * n
            local += response[i] @ change
            slip = J[i] @ local
            tangent = old - pn * n
            trial = tangent - (slip - _dot(slip, n) * n) / tangent_k[i]
            limit = mu[i] * (next_pn + adhesion[i])
            length = np.sqrt(_dot(trial, trial))
            moment = 0.0
            if len(twist) and twist_k[i] > 0:
                moment = spin[i] - (twist[i] @ local) / twist_k[i]
                scale, moment = _project_patch(length, moment, tangent_k[i], twist_k[i], limit)
                trial *= scale
            elif length > limit:
                trial *= limit / length
            local += response[i] @ (trial - tangent)
            if len(twist) and twist_k[i] > 0:
                local += twist_response[i] * (moment - spin[i])
                spin[i] = moment
            if len(columns):
                for k in range(len(local)):
                    v[columns[i, k]] = local[k]
            impulses[i] = next_pn * n + trial
        for j in range(len(dry)):
            if joint_inv[j, j] <= 1e-14:
                # A closure can lock a joint completely.
                if v[j] < lower[j] - 1e-10 or v[j] > upper[j] + 1e-10:
                    raise FloatingPointError("Closure conflicts with joint stop")
                continue
            if dry_cap[j] > 0:
                # Implicit linear friction near zero, saturated at the dry limit.
                # Zero transition speed recovers set-valued static friction.
                k = joint_inv[j, j]
                trial_dry = (k * dry[j] - v[j]) / (k + slip_speed[j] / dry_cap[j])
                new = max(-dry_cap[j], min(dry_cap[j], trial_dry))
                for k in range(len(dry)):
                    v[k] += joint_inv[k, j] * (new - dry[j])
                dry[j] = new
            free = v[j] - joint_inv[j, j] * stops[j]
            new = (max(lower[j], min(upper[j], free)) - free) / joint_inv[j, j]
            if new != stops[j]:
                for k in range(len(dry)):
                    v[k] += joint_inv[k, j] * (new - stops[j])
            stops[j] = new
    if final and _unresolved(v, lower, upper, stops):
        _resolve(v, lower, upper, joint_inv, stops)
    return impulses, spin


@njit(cache=True)
def _partition(count, first, second):
    """Group rows by connected dynamic bodies, preserving order within each group."""
    parent = np.arange(count)
    size = np.ones(count, dtype=np.int64)
    for i in range(len(first)):
        a, b = first[i], second[i]
        if b < 0:
            continue
        while a != parent[a]:
            a = parent[a]
        while b != parent[b]:
            b = parent[b]
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    groups = np.full(count, -1, dtype=np.int64)
    offsets = np.zeros(count + 1, dtype=np.int64)
    ids = np.empty(len(first), dtype=np.int64)
    total = 0
    for i in range(len(first)):
        root = first[i]
        while root != parent[root]:
            root = parent[root]
        if groups[root] < 0:
            groups[root] = total
            total += 1
        ids[i] = groups[root]
        offsets[ids[i] + 1] += 1
    offsets = np.cumsum(offsets[: total + 1])
    cursor = offsets.copy()
    order = np.empty(len(first), dtype=np.int64)
    for i in range(len(first)):
        order[cursor[ids[i]]] = i
        cursor[ids[i]] += 1
    return ids, offsets, order


@njit(cache=True)
def _one_island(data, order, iterations, budget, tolerance):
    v, columns, jac, response, normals, targets, mu, kn, adhesion, softness, kt, impulses = data
    empty = np.empty(0)
    matrix = np.empty((0, 0))
    used = 0
    extra = iterations
    while True:
        _solve(
            v,
            columns,
            jac,
            response,
            normals,
            targets,
            mu,
            kn,
            adhesion,
            softness,
            kt,
            matrix,
            empty,
            empty,
            empty,
            empty,
            extra,
            matrix,
            matrix,
            empty,
            impulses,
            empty,
            empty,
            empty,
            False,
            order,
        )
        used += extra
        error = _normal_error(
            v, columns, jac, normals, targets, softness, kn, adhesion, impulses, order
        )
        if used >= budget or error <= tolerance:
            return used, error
        extra = min(used, budget - used)


@njit(cache=True, parallel=True)
def _parallel_islands(data, order, offsets, iterations, budget, tolerance, used, errors):
    for i in prange(len(used)):
        rows = order[offsets[i] : offsets[i + 1]]
        used[i], errors[i] = _one_island(data, rows, iterations, budget, tolerance)


def _islands(stats, first, second, solver, impulses, iterations):
    """Only free rigid bodies can be separated using body pairs alone."""
    v, columns, *rows = solver[:11]
    ids, offsets, order = _partition(len(v) // 6, first, second)
    groups = len(offsets) - 1
    stats.contact_islands = max(stats.contact_islands, groups)
    if groups < 2:
        return False

    # A floor/static contact has a zero second Jacobian block. Scattering
    # even an unchanged velocity to another island would race its updates.
    padded = np.pad(v, (0, groups * 6))
    single = second < 0
    columns[single, 6:] = len(v) + ids[single, None] * 6 + np.arange(6)
    data = (padded, columns, *rows, impulses)
    used = np.empty(groups, dtype=np.int64)
    errors = np.empty(groups)
    args = iterations, stats.budget, stats.tolerance
    workers = get_num_threads()
    if 1 < workers <= groups and len(order) * stats.budget >= 4096:
        _parallel_islands(data, order, offsets, *args, used, errors)
    else:
        for i in range(groups):
            selected = order[offsets[i] : offsets[i + 1]]
            used[i], errors[i] = _one_island(data, selected, *args)
    v[:] = padded[: len(v)]
    stats.iterations += int(used.max())
    stats.residual = max(stats.residual, float(errors.max()))
    stats.contact_row_updates += int(used @ np.diff(offsets))
    return True


def step(
    arm,
    q,
    v,
    effort,
    dt,
    body,
    spheres,
    *,
    floor=-np.inf,
    floor_friction=0.5,
    limits=None,
    frictionloss=None,
    slip_speed=0.0,
    iterations=32,
    force=(0, 0, 0),
    torque=(0, 0, 0),
    pad_compliance=None,
    liquid=None,
    tank_origin=(0.0, 0.0, 0.0),
    scene=None,
    link_pairs=None,
    fixtures=(),
    gears=(),
    previous_contacts=(),
    fixture_contacts=False,
):
    """Advance an arm and one dynamic body. Return new q, v and active impacts."""
    return step_scene(
        arm,
        q,
        v,
        effort,
        dt,
        [body],
        spheres,
        floor=floor,
        floor_friction=floor_friction,
        limits=limits,
        frictionloss=frictionloss,
        slip_speed=slip_speed,
        iterations=iterations,
        forces=[force],
        torques=[torque],
        pad_compliance=pad_compliance,
        liquid=liquid,
        tank_origin=tank_origin,
        scene=scene,
        link_pairs=link_pairs,
        fixtures=fixtures,
        gears=gears,
        previous_contacts=previous_contacts,
        fixture_contacts=fixture_contacts,
    )


def step_scene(
    arm,
    q,
    v,
    effort,
    dt,
    bodies,
    spheres,
    *,
    floor=-np.inf,
    floor_friction=0.5,
    limits=None,
    frictionloss=None,
    slip_speed=0.0,
    iterations=32,
    forces=None,
    torques=None,
    pad_compliance=None,
    liquid=None,
    tank_origin=(0.0, 0.0, 0.0),
    scene=None,
    link_pairs=None,
    fixtures=(),
    gears=(),
    previous_contacts=(),
    fixture_contacts=False,
    surfaces=None,
    suction=(),
    constraints=(),
    continuous=False,
    _continuum=None,
    _solver_stats=None,
):
    """Advance all free bodies and articulated joints in one coupled constraint solve.

    Body order determines impact indices. Forces and torques are world-space [bodies,3].
    An effort callback receives the current mass, bias, origins and rotations.
    """
    q, c = _prepare_step(arm, q, v, effort, dt, spheres, limits, frictionloss, rigid=True)
    return _integrate(
        arm,
        q,
        c,
        arm.gravity,
        dt,
        bodies,
        floor,
        floor_friction,
        slip_speed,
        iterations,
        forces,
        torques,
        liquid,
        tank_origin,
        pad_compliance,
        scene,
        link_pairs,
        fixtures,
        gears,
        previous_contacts,
        fixture_contacts,
        surfaces,
        suction,
        constraints,
        continuous,
        _continuum,
        solver_stats=_solver_stats,
    )


def step_bodies(
    bodies,
    dt,
    *,
    gravity=(0.0, 0.0, -9.81),
    floor=-np.inf,
    floor_friction=0.5,
    iterations=64,
    forces=None,
    torques=None,
    liquid=None,
    tank_origin=(0.0, 0.0, 0.0),
    scene=None,
    fixtures=(),
    gears=(),
    previous_contacts=(),
    fixture_contacts=False,
    surfaces=None,
    continuous=False,
    max_impacts=None,
    _continuum=None,
    _travel_limit=None,
    _solver_stats=None,
):
    """Advance free bodies and return dry impacts.

    A positive max_impacts selects chronological sphere collisions against
    other free spheres, fixed boxes and spheres, and the floor.

    Pass the previous result as previous_contacts only when continuing the
    same system with unchanged ordering and time step. Discard it after reset.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a positive finite timestep")
    _, _, contacts = _integrate(
        None,
        np.empty(0),
        None,
        _array(gravity, (3,)),
        dt,
        bodies,
        floor,
        floor_friction,
        0.0,
        iterations,
        forces,
        torques,
        liquid,
        tank_origin,
        scene=scene,
        fixtures=fixtures,
        gears=gears,
        previous_contacts=previous_contacts,
        fixture_contacts=fixture_contacts,
        surfaces=surfaces,
        continuous=continuous,
        _continuum=_continuum,
        max_impacts=max_impacts,
        travel_limit=_travel_limit,
        solver_stats=_solver_stats,
    )
    return contacts


@njit(cache=True)
def _valid_frame(rotation):
    for i in range(3):
        if abs(_dot(rotation[i], rotation[i]) - 1.0) > 1e-8:
            return False
        for j in range(i):
            if abs(_dot(rotation[i], rotation[j])) > 1e-8:
                return False
    return _dot(rotation[0], _cross(rotation[1], rotation[2])) > 0


def _integrate(
    arm,
    q,
    c,
    gravity,
    dt,
    bodies,
    floor,
    floor_friction,
    slip_speed,
    iterations,
    forces,
    torques,
    liquid,
    tank_origin,
    pad_compliance=None,
    scene=None,
    link_pairs=None,
    fixtures=(),
    gears=(),
    previous_contacts=(),
    fixture_contacts=False,
    surfaces=None,
    suction=(),
    constraints=(),
    continuous=False,
    _continuum=None,
    max_impacts=None,
    travel_limit=None,
    solver_stats=None,
):
    manifold = partial(_collision.manifold, continuous=continuous)
    sphere_plane = partial(_collision.sphere_plane, continuous=continuous)
    if scene is not None and not isinstance(scene, StaticScene):
        raise ValueError("Expected a StaticScene")
    if pad_compliance is not None and not isinstance(pad_compliance, PadCompliance):
        raise ValueError("Expected PadCompliance")
    bodies = tuple(bodies)
    count = len(bodies)
    fixtures = tuple(fixtures)
    gears = tuple(gears)
    if type(fixture_contacts) is not bool:
        raise ValueError("Expected a boolean fixture_contacts")
    if gears and not fixtures:
        raise ValueError("Gears require fixtures")
    if len(set(map(id, fixtures))) != len(fixtures) or not all(
        isinstance(f, Fixture) for f in fixtures
    ):
        raise ValueError("Expected distinct fixtures")
    if (not count and c is None and not fixtures and _continuum is None) or len(
        {id(b) for b in bodies}
    ) != count:
        raise ValueError("Expected an arm or distinct free bodies")
    forces = np.zeros((count, 3)) if forces is None else _array(forces, (count, 3))
    torques = np.zeros((count, 3)) if torques is None else _array(torques, (count, 3))
    if (
        not isinstance(iterations, int)
        or iterations < 1
        or not floor < np.inf
        or not np.isfinite(floor_friction)
        or floor_friction < 0
    ):
        raise ValueError("Invalid rigid contact settings")
    spheres = c.spheres if c is not None else ()
    if link_pairs is not None and (
        not isinstance(link_pairs, LinkPairs) or link_pairs.spheres != spheres
    ):
        raise ValueError("Collision pairs must match the robot spheres")
    joint_inv = c.inv if c is not None else np.empty((0, 0))
    transition = np.broadcast_to(np.asarray(slip_speed, dtype=float), q.shape).copy()
    if not np.isfinite(transition).all() or np.any(transition < 0):
        raise ValueError("Expected nonnegative friction transition speeds")
    robot_n = len(q)
    n = robot_n + len(fixtures)
    width = n + 6 * count
    velocity = np.empty(width)
    if c is not None:
        velocity[:robot_n] = c.dq / dt
    bilateral, goals = equations(arm, constraints, c, q, dt)
    if len(goals):
        project_constraints(np, joint_inv, velocity[:robot_n], zip(bilateral, goals, strict=True))
        # Couplings can connect branches with disjoint unconstrained mass blocks.
        c.blocks = ()
        c.dq[:] = dt * velocity[:robot_n]
    if fixtures:
        block = np.zeros((n, n))
        block[:robot_n, :robot_n] = joint_inv
        for i, f in enumerate(fixtures, robot_n):
            velocity[i] = f.free_velocity(gravity, dt)
            block[i, i] = 1 / (f.inertia + dt * f.damping)
        bounds = np.stack([(f.limits - f.q) / dt for f in fixtures])
        fixture_caps = np.array([f.frictionloss * dt for f in fixtures])
        if gears:
            _transmissions(
                fixtures,
                gears,
                dt,
                velocity[robot_n:n],
                block[robot_n:, robot_n:],
                bounds,
                fixture_caps,
            )
        joint_inv = block
        transition = np.pad(transition, (0, len(fixtures)))
    inertia = []
    momenta = []
    initial_spin = []
    for i, body in enumerate(bodies):
        for value in (body.position, body.velocity, body.angular_momentum):
            _array(value, (3,))
        R = _array(body.rotation, (3, 3))
        if not _valid_frame(R):
            raise ValueError("Invalid body orientation")
        inv_I = body._inverse_inertia()
        start = n + 6 * i
        velocity[start : start + 3] = body.velocity + dt * (gravity + forces[i] / body.mass)
        momenta.append(body.angular_momentum + dt * torques[i])
        initial_spin.append(inv_I @ momenta[-1])
        velocity[start + 3 : start + 6] = initial_spin[-1]
        inertia.append(inv_I)
    if max_impacts is not None:
        from . import _impact_events

        if (
            c is not None
            or fixtures
            or liquid is not None
            or _continuum is not None
            or previous_contacts
        ):
            raise ValueError("Impact events require independent spheres without warm starts")
        _impact_events.validate(bodies, scene, surfaces or {}, max_impacts)
        events = _impact_events.advance(
            bodies,
            velocity,
            momenta,
            dt,
            scene,
            floor,
            floor_friction,
            surfaces or {},
            max_impacts,
            travel_limit,
        )
        return q, velocity[:0], events
    parts = list(fixture_parts(fixtures, n)) if liquid is not None or _continuum is not None else []
    stages = None
    if _continuum is not None and (_continuum.surfaces or _continuum.nodes is not None):
        stages = _continuum.stage(
            c,
            bodies,
            inertia,
            n,
            velocity,
            dt,
            gravity,
            iterations,
            floor,
            floor_friction,
            parts,
            joint_inv,
        )
    if liquid is not None:
        membrane = next(stages) if stages is not None else None
        origin = _array(tank_origin, (3,))
        articulated = bool(parts) or any(s.radius is None for s in spheres)
        linked = [*robot_parts(c, n), *parts] if articulated else []
        solids, response_grid = wet_parts(
            bodies, inertia, velocity, joint_inv, linked, origin, liquid.mesh_margin
        )
        nodes = _continuum.nodes if _continuum is not None else None
        if nodes is not None:
            solids = nodes.grid_shapes(origin)
        if c is None or articulated:
            reaction = liquid._advance(dt, gravity, (), joint_inv[:0, :0], solids, membrane)
            if articulated:
                velocity[n:] = solids.velocity[:count].ravel()
                loads = solids.impulses[count:]
                velocity[:n] += response_grid @ loads.ravel()
                reaction = loads[: len(spheres), :3]
        else:
            reaction = c.liquid_impulses(liquid, dt, origin, solids, membrane)
            velocity[:robot_n] = c.dq / dt
        if nodes is not None:
            nodes.receive(solids, dt)
    # Each row couples the articulated tree to at most two free bodies.
    # Keep direct velocity access for small scenes where the widths coincide.
    row_width = n + 6 * min(2, count)
    sparse = width > row_width
    rows = []
    # Equal free-fall accelerations cancel in a pair's closing speed. If
    # the lower box meets support, the upper box can still close this gap.
    support_gap = dt**2 * np.linalg.norm(gravity) if count > 1 else 0.0
    resistance = {}
    flights = {}
    touches = np.zeros(count, dtype=int) if continuous else None

    def add(
        index,
        point,
        normal,
        gap,
        friction,
        receiver,
        other=None,
        fixed=None,
        other_sphere=None,
        fixture=None,
        fixture_material=None,
        other_fixture=None,
        adhesion=0.0,
    ):
        J = np.zeros((3, row_width))
        pad_table = receiver is None
        if index is not None:
            link = int(spheres[index].body)
            J[:, :robot_n] = -_jacobian(arm, c.origins, c.rotations, link, point)
        if fixture is not None:
            J[:, robot_n + fixture] = (1 if pad_table else -1) * fixtures[fixture].jacobian(point)
        if pad_table:
            J *= -1.0
            if other_fixture is not None:
                J[:, robot_n + other_fixture] = fixtures[other_fixture].jacobian(point)
            if other_sphere is not None:
                J[:, :robot_n] -= _jacobian(
                    arm, c.origins, c.rotations, spheres[other_sphere].body, point
                )
            projected = normal @ J[:, :n]
            if projected @ joint_inv @ projected < 1e-14:
                return
        else:
            for slot, (idx, sign) in enumerate(((receiver, 1.0), (other, -1.0))):
                if idx is None:
                    continue
                start = n + 6 * (slot if sparse else idx)
                J[:, start : start + 3] = _IDENTITY * sign
                J[:, start + 3 : start + 6] = -sign * _skew(point - bodies[idx].position)
        awaiting_support = False
        if gap > 1e-7 and not adhesion:
            if sparse:
                projected = normal @ J
                speed = projected[:n] @ velocity[:n]
                for slot, idx in enumerate((receiver, other)):
                    if idx is not None:
                        a, b = n + 6 * slot, n + 6 * idx
                        speed += projected[a : a + 6] @ velocity[b : b + 6]
            else:
                speed = normal @ J @ velocity
            if gap + dt * speed > 0:
                if (
                    other is None
                    or bodies[receiver].radius is not None
                    or bodies[other].radius is not None
                    or gap > support_gap
                ):
                    return
                awaiting_support = True
        target = (-gap if gap > 0 else 0.2 * max(0.0, -gap - 1e-7)) / dt
        softness = 0.0
        if (
            index is not None
            and pad_compliance is not None
            and spheres[index].compliant
            and other_sphere is None
        ):
            # Backward Euler evaluates spring compression and damping at the
            # solved velocity. Restrict damping to motion after gap closure.
            stiffness = pad_compliance.stiffness
            denom = dt * stiffness + pad_compliance.damping
            softness = 1.0 / (dt * denom)
            if gap <= 0.0:
                target = -gap * stiffness / denom
        if other_sphere is not None:
            material = spheres[other_sphere].friction
        elif fixture is not None and pad_table:
            material = fixture_material
        elif pad_table:
            material = floor_friction if fixed is None else scene.shapes[fixed].friction
        else:
            material = bodies[receiver].friction
        mu = np.sqrt(friction * material)
        if surfaces:
            # Friction arguments follow the first contact site and its counterpart.
            if index is not None:
                first = f"probe.{index}"
            elif other is not None:
                first = f"body.{other}"
            elif fixture is not None:
                first = f"fixture.{fixture}"
            elif fixed is not None:
                first = f"fixed.{fixed}"
            else:
                first = "floor"
            if receiver is not None:
                second = f"body.{receiver}"
            elif other_sphere is not None:
                second = f"probe.{other_sphere}"
            elif other_fixture is not None:
                second = f"fixture.{other_fixture}"
            elif fixture is not None:
                second = f"fixture.{fixture}"
            elif fixed is not None:
                second = f"fixed.{fixed}"
            else:
                second = "floor"
            relative = J[:, :n] @ velocity[:n] if sparse else J @ velocity
            if sparse:
                for slot, idx in enumerate((receiver, other)):
                    if idx is not None:
                        a, b = n + 6 * slot, n + 6 * idx
                        relative += J[:, a : a + 6] @ velocity[b : b + 6]
            tangential = relative - normal * (normal @ relative)
            pair = surfaces.get(pair_key(first, second)) if first != second else None
            if pair and pair.resistance:
                if (
                    receiver is None
                    or bodies[receiver].radius is None
                    or not (first == "floor" or first.startswith("fixed."))
                ):
                    raise ValueError("Resistance requires a sphere on a fixed surface")
                resistance[len(rows)] = pair
            mu, layer = surface_response(
                surfaces,
                first,
                second,
                friction,
                material,
                pad_compliance if softness else None,
                slip2=tangential @ tangential,
                pair=pair,
            )
            if layer:
                stiffness, damping = layer
                denom = dt * stiffness + damping
                softness = 1.0 / (dt * denom)
                if gap <= 0:
                    target = -gap * stiffness / denom
            elif pair and pair.restitution and not adhesion and not awaiting_support:
                approach = -(normal @ relative)
                if approach > pair.threshold:
                    target = max(target, pair.restitution * approach)
        if continuous and receiver is not None:
            touches[receiver] += 1
            if other is not None:
                touches[other] += 1
            # For an isolated smooth sphere collision the sweep plane gives
            # the exact flight time. Tangential impulses need moving lever
            # arms, so retain speculative contact when there is sliding.
            if (
                gap > 1e-7
                and not softness
                and not adhesion
                and stages is None
                and liquid is None
                and index is None
                and fixture is None
                and bodies[receiver].radius is not None
                and (other is None or bodies[other].radius is not None)
                and (fixed is None or isinstance(scene.shapes[fixed], Fixed))
                and len(rows) not in resistance
            ):
                a = n + 6 * receiver
                b = None if other is None else n + 6 * other
                time = _collision.flight_time(
                    np,
                    dt,
                    gap,
                    normal,
                    mu,
                    velocity[a : a + 6],
                    None if b is None else velocity[b : b + 6],
                )
                if time > 0:
                    flights[len(rows)] = float(time)
        rows.append(
            (
                index,
                point,
                normal,
                target,
                mu,
                J,
                pad_table,
                receiver,
                other,
                softness,
                fixed,
                other_sphere,
                fixture,
                other_fixture,
                adhesion,
            )
        )

    if np.isfinite(floor):
        up = np.array([0.0, 0.0, 1.0])
        for j, body in enumerate(bodies):
            if body.solid is not None:
                points = body.position + body.solid.vertices @ body.rotation.T
            elif body.radius is None:
                points = body.position + (_CORNERS * body.half) @ body.rotation.T
            else:
                points = [body.position - up * body.radius]
            start = n + 6 * j
            if body.radius is None:
                points = points[
                    _floor_possible(points, body.position, velocity[start : start + 6], dt, floor)
                ]
            for point in points:
                add(None, point, up, point[2] - floor, floor_friction, j)
    if spheres:
        boxes = {}
        radii = np.array(
            [s.radius if s.radius is not None else np.linalg.norm(s.half) for s in spheres]
        )
        for i, s in enumerate(spheres):
            if s.radius is None:
                R = c.rotations[s.body]
                if isinstance(s, LinkMesh):
                    boxes[i] = s.posed(c.origins[s.body], R)
                    continue
                boxes[i] = Fixed(
                    c.origins[s.body] + R @ s.center,
                    half_extents=s.half,
                    rotation=R @ s.rotation,
                    friction=s.friction,
                )
        # A conservative bound on the swept corner motion about each probe center.
        sweep = np.zeros(len(spheres))
        for i in boxes:
            k = spheres[i].body
            while k:
                j = arm.joint[k]
                if j >= 0 and not arm.slide[j]:
                    sweep[i] += dt * radii[i] * abs(velocity[j])
                k = arm.parent[k]
        points, active, speeds = _possible_contacts(
            arm,
            c.origins,
            c.rotations,
            np.array([s.body for s in spheres], dtype=np.int64),
            np.array([s.center for s in spheres], dtype=float),
            radii,
            np.array([b.position for b in bodies]).reshape(-1, 3),
            np.array(
                [b.radius if b.radius is not None else np.linalg.norm(b.half) for b in bodies]
            ),
            velocity,
            dt,
            floor,
        )
    sealed = {}
    for cup, pressure in suction:
        if not 0 <= pressure <= cup.max_pressure:
            raise ValueError("Suction pressure outside rating")
        if not pressure:
            continue
        i = cup.probe
        probe = spheres[i]
        direction = c.rotations[probe.body] @ cup.axis
        for j, body in enumerate(bodies):
            if body.solid is not None:
                continue
            if body.radius is not None:
                fits = cup.sealed_sphere(
                    np, body.position - points[i], direction, probe.radius, body.radius
                )
            else:
                local = body.rotation.T @ (points[i] - body.position)
                fits = cup.sealed(np, (local, body.half), body.rotation.T @ direction, probe.radius)
            if fits:
                sealed[i, j] = pressure * cup.area * dt
                active[i, j] = True
                break
    for i, s in enumerate(spheres):
        center = points[i]
        if i in boxes:
            box = boxes[i]
            if np.isfinite(floor) and s.floor_contact:
                if getattr(box, "capsule", None):
                    axis, half, radius = box.capsule
                    corners = [center + sign * axis * half - up * radius for sign in (-1, 1)]
                else:
                    vertices = (
                        box.solid.vertices if isinstance(s, LinkMesh) else _CORNERS * box.half
                    )
                    corners = center + vertices @ box.rotation.T
                for p in corners:
                    add(i, p, up, p[2] - floor, s.friction, None)
            for j, body in enumerate(bodies):
                start = n + 6 * j
                motion = dt * (velocity[start : start + 3] - speeds[i])
                pad = sweep[i]
                if body.radius is None:
                    pad += (
                        dt
                        * np.linalg.norm(body.half)
                        * np.linalg.norm(velocity[start + 3 : start + 6])
                    )
                for p, normal, gap in manifold(box, body, motion, pad):
                    add(i, p, normal, gap, s.friction, j)
            continue
        if active[i, -1] and s.floor_contact:
            add(i, center - up * s.radius, up, center[2] - s.radius - floor, s.friction, None)
        for j, body in enumerate(bodies):
            if not active[i, j]:
                continue
            if body.solid is not None:
                start = n + 6 * j
                motion = dt * (speeds[i] - velocity[start : start + 3])
                pad = (
                    dt * np.linalg.norm(body.half) * np.linalg.norm(velocity[start + 3 : start + 6])
                )
                for point, outward, gap in sphere_contacts(body, center, s.radius, motion, pad):
                    add(i, point, -outward, gap, s.friction, j)
                continue
            start = n + 6 * j
            shift = dt * (speeds[i] - velocity[start : start + 3])
            distance, normal = sphere_plane(
                body,
                center,
                s.radius,
                shift,
                body.radius is None and np.any(velocity[start + 3 : start + 6]),
            )
            if not np.isfinite(distance):
                continue
            add(
                i,
                center + 0.5 * (distance + s.radius) * normal,
                normal,
                distance - s.radius,
                s.friction,
                j,
                adhesion=sealed.get((i, j), 0.0),
            )

    if spheres and link_pairs is not None:
        for pair in link_pairs.candidates(points, speeds, radii, dt):
            i, j = map(int, pair)
            if i in boxes or j in boxes:
                a = boxes.get(j) or Fixed(points[j], radius=radii[j])
                b = boxes.get(i) or Fixed(points[i], radius=radii[i])
                for p, normal, gap in manifold(
                    a, b, dt * (speeds[i] - speeds[j]), sweep[i] + sweep[j]
                ):
                    add(i, p, normal, gap, spheres[i].friction, None, other_sphere=j)
                continue
            if continuous:
                a = Fixed(points[j], radius=radii[j])
                b = Fixed(points[i], radius=radii[i])
                for p, normal, gap in manifold(a, b, dt * (speeds[i] - speeds[j]), 0.0):
                    add(i, p, normal, gap, spheres[i].friction, None, other_sphere=j)
                continue
            axis = points[i] - points[j]
            length = np.linalg.norm(axis)
            if length < 1e-14:
                raise ValueError("Coincident self-contact sphere centers")
            normal = axis / length
            point = 0.5 * (points[i] + points[j] + (radii[j] - radii[i]) * normal)
            add(
                i,
                point,
                normal,
                length - radii[i] - radii[j],
                spheres[i].friction,
                None,
                other_sphere=j,
            )
    if scene is not None and spheres:
        for i, k, facets in scene._probe_groups(points, speeds, radii + sweep, dt):
            if i in boxes:
                box = boxes[i]
                motion = speeds[i] * dt
                contacts = (
                    manifold(scene.shapes[k], box, motion, sweep[i])
                    if facets is None
                    else surface_contacts(
                        scene._triangles,
                        facets,
                        box.position,
                        None,
                        motion,
                        box=box,
                        padding=sweep[i],
                    )
                )
                for p, normal, gap in contacts:
                    add(i, p, normal, gap, box.friction, None, fixed=k)
                continue
            s = spheres[i]
            center = points[i]
            if facets is not None:
                for point, normal, gap in surface_contacts(
                    scene._triangles, facets, center, s.radius, dt * speeds[i]
                ):
                    add(i, point, normal, gap, s.friction, None, fixed=k)
                continue
            distance, inward = sphere_plane(scene.shapes[k], center, s.radius, dt * speeds[i])
            if not np.isfinite(distance):
                continue
            add(
                i,
                center + s.radius * inward,
                -inward,
                distance - s.radius,
                s.friction,
                None,
                fixed=k,
            )

    if count > 1 or scene is not None or fixtures:
        delta = velocity[n:].reshape(count, 6) * dt
        motion = delta[:, :3]
        # An extreme corner travels at most radius times angle under free rotation.
        padding = [
            0.0 if b.radius is not None else np.linalg.norm(b.half) * np.linalg.norm(d[3:])
            for b, d in zip(bodies, delta, strict=True)
        ]
    # Reuse the bodies' swept bounds across all moving fixture parts.
    if fixtures and count:
        centers = np.stack([b.position for b in bodies])
        radii_body = np.array(
            [b.radius if b.radius is not None else np.linalg.norm(b.half) for b in bodies]
        )
        reach_body = radii_body + np.asarray(padding) + 1e-7
    moving_parts = []
    for fidx, fixture in enumerate(fixtures):
        travel = velocity[robot_n + fidx] * dt
        for part in fixture.shapes():
            shift = fixture.jacobian(part.position) * travel
            bound = part.radius if part.radius is not None else np.linalg.norm(part.half)
            pad = 0.0 if fixture.pivot is None else bound * abs(travel)
            if fixture_contacts:
                extent = part.radius if part.radius is not None else abs(part.rotation) @ part.half
                lo = part.position + np.minimum(shift, 0) - extent - pad - 1e-7
                hi = part.position + np.maximum(shift, 0) + extent + pad
                moving_parts.append((lo, hi, fidx, part, shift, pad))
            if spheres:
                delta = points - part.position
                reach = (
                    bound + radii + sweep + np.linalg.norm(speeds * dt - shift, axis=1) + pad + 1e-7
                )
                for i in np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= reach**2):
                    s = spheres[i]
                    if i in boxes:
                        for p, normal, gap in manifold(
                            part, boxes[i], dt * speeds[i] - shift, pad + sweep[i]
                        ):
                            add(
                                int(i),
                                p,
                                normal,
                                gap,
                                s.friction,
                                None,
                                fixture=fidx,
                                fixture_material=part.friction,
                            )
                        continue
                    distance, inward = sphere_plane(
                        part, points[i], s.radius, dt * speeds[i] - shift, pad
                    )
                    if not np.isfinite(distance):
                        continue
                    add(
                        int(i),
                        points[i] + s.radius * inward,
                        -inward,
                        distance - s.radius,
                        s.friction,
                        None,
                        fixture=fidx,
                        fixture_material=part.friction,
                    )
            if not count:
                continue
            delta = centers - part.position
            travel_body = motion - shift
            reach = reach_body + bound + pad + np.linalg.norm(travel_body, axis=1)
            active = np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= reach**2)
            for j in active.tolist():
                for point, normal, gap in manifold(
                    part, bodies[j], travel_body[j], padding[j] + pad
                ):
                    add(None, point, normal, gap, part.friction, j, fixture=fidx)
    if moving_parts:
        # Sweep on X, prune on Y and Z. Preserve fixture order in impact IDs
        # even when the sweep order changes between consecutive steps.
        active_parts = []
        for entry in sorted(moving_parts, key=lambda item: item[0][0]):
            lo, hi, idx, *_ = entry
            active_parts = [a for a in active_parts if a[1][0] >= lo[0]]
            for prev in active_parts:
                low, high, other_idx, *_ = prev
                if idx == other_idx or np.any(low > hi) or np.any(high < lo):
                    continue
                a, b = (prev, entry) if other_idx < idx else (entry, prev)
                _, _, i, first, u, p = a
                _, _, j, second, v, qpad = b
                for point, normal, gap in manifold(first, second, v - u, p + qpad):
                    add(
                        None,
                        point,
                        normal,
                        gap,
                        first.friction,
                        None,
                        fixture=i,
                        fixture_material=second.friction,
                        other_fixture=j,
                    )
            active_parts.append(entry)
    if scene is not None:
        for j, b in enumerate(bodies):
            extent = (
                b.radius if b.radius is not None else abs(b.rotation) @ b.half + padding[j]
            ) + 1e-7
            lo = b.position + np.minimum(motion[j], 0) - extent
            hi = b.position + np.maximum(motion[j], 0) + extent
            for k, facets in scene._groups(lo, hi):
                shape = scene.shapes[k]
                if facets is not None:
                    contacts = surface_contacts(
                        scene._triangles,
                        facets,
                        b.position,
                        b.radius,
                        motion[j],
                        box=b if b.radius is None else None,
                        padding=padding[j],
                    )
                else:
                    contacts = manifold(shape, b, motion[j], padding[j])
                for point, normal, gap in contacts:
                    add(None, point, normal, gap, shape.friction, j, fixed=k)
    if count > 1:
        for i, j in overlapping_pairs(bodies, motion, padding):
            for point, normal, gap in manifold(
                bodies[i],
                bodies[j],
                motion[j] - motion[i],
                padding[i]
                + padding[j]
                + (support_gap if bodies[i].radius is None and bodies[j].radius is None else 0.0),
            ):
                add(None, point, normal, gap, bodies[i].friction, j, i)

    jac = np.array([row[5] for row in rows], dtype=float).reshape(len(rows), 3, row_width)
    response = np.empty((len(rows), row_width, 3))
    jt = jac.transpose(0, 2, 1)
    if c is not None and c.blocks and not fixtures:
        for block in c.blocks:
            response[:, block] = joint_inv[block, block] @ jt[:, block]
    else:
        response[:, :n] = joint_inv @ jt[:, :n]
    if sparse:
        # Unused slots have zero Jacobians. Assign distinct valid indices so
        # scattering a zero update never overwrites an active body's velocity.
        first = np.array([r[7] if r[7] is not None else 0 for r in rows], dtype=np.int64)
        second = np.array([r[8] if r[8] is not None else -1 for r in rows], dtype=np.int64)
        partners = second
        second = np.where(second < 0, (first + 1) % count, second)
        columns = np.empty((len(rows), row_width), dtype=np.int64)
        columns[:, :n] = np.arange(n)
        masses = np.array([b.mass for b in bodies])
        inertia = np.stack(inertia)
        slots = (first, second)
    else:
        columns = np.empty((0, 0), dtype=np.int64)
        slots = range(count)
    for i, ids in enumerate(slots):
        start = n + 6 * i
        if sparse:
            columns[:, start : start + 6] = n + 6 * ids[:, None] + np.arange(6)
            mass = masses[ids, None, None]
        else:
            mass = bodies[i].mass
        response[:, start : start + 3] = jt[:, start : start + 3] / mass
        response[:, start + 3 : start + 6] = inertia[ids] @ jt[:, start + 3 : start + 6]

    # The inverse mass is block diagonal. Only the per-body response is stored.
    K = jac @ response
    normals = np.array([row[2] for row in rows], dtype=float).reshape(-1, 3)
    kn = np.einsum("bi,bij,bj->b", normals, K, normals)
    kt = np.trace(K, axis1=1, axis2=2) - kn
    kt[kt < 1e-14] = np.inf
    targets = np.array([row[3] for row in rows])
    free_flight = {}
    for i, time in flights.items():
        receiver, other = rows[i][7:9]
        if touches[receiver] != 1 or (other is not None and touches[other] != 1):
            continue
        targets[i] = max(0.0, targets[i])
        for j in (receiver, other):
            if j is not None:
                start = n + 6 * j
                free_flight[j] = time, velocity[start : start + 3].copy()
        body = bodies[receiver]
        rows[i][1][:] = body.position + time * free_flight[receiver][1] - body.radius * normals[i]
    mu = np.array([row[4] for row in rows])
    if c is None or c.bounds is None:
        lower, upper = np.full(robot_n, -np.inf), np.full(robot_n, np.inf)
    else:
        lower, upper = c.bounds.T / dt
    cap = c.cap / dt if c is not None else np.empty(0)
    if fixtures:
        lower = np.concatenate((lower, bounds[:, 0]))
        upper = np.concatenate((upper, bounds[:, 1]))
        cap = np.concatenate((cap, fixture_caps))
    # Uniform pressure on a disk has mean moment arm 2r/3. Scaling the
    # angular row by this lever makes its dual variable a linear impulse.
    lever = 0.0 if pad_compliance is None else 2 * pad_compliance.patch_radius / 3
    twist = twist_response = np.empty((0, row_width))
    if lever and any(r[0] is not None for r in rows):
        twist, twist_response = _twist_rows(
            rows, arm, c, inertia, sparse, row_width, lever, fixtures, joint_inv
        )
    adhesion = np.array([row[14] for row in rows], dtype=float)
    softness = np.array([row[9] for row in rows], dtype=float)
    solver = (
        velocity,
        columns,
        jac,
        response,
        normals,
        targets,
        mu,
        kn,
        adhesion,
        softness,
        kt,
        joint_inv,
        lower,
        upper,
        cap,
        transition,
    )
    eligible = None
    if solver_stats is not None and solver_stats.history is not None:
        # Carry steady loads at full strength. A collision impulse can be
        # much larger than the support needed on the following substep.
        previous_contacts = solver_stats.history
        eligible = [
            not (softness[i] or adhesion[i] or i in resistance or i in flights)
            and abs(targets[i]) < 0.1
            and abs(normals[i] @ jac[i] @ (velocity[columns[i]] if sparse else velocity)) < 0.1
            for i in range(len(rows))
        ]
    initial = (
        _warm_start(previous_contacts, rows, velocity, response, columns, eligible)
        if previous_contacts
        else np.zeros((len(rows), 3))
    )
    if eligible is not None:
        solver_stats.warm_starts += int(np.count_nonzero(np.any(initial, axis=1)))
    multipliers = (
        twist,
        twist_response,
        np.einsum("ij,ij->i", twist, twist_response),
        initial,
        np.zeros(len(rows)),
        np.zeros(len(cap)),
        np.zeros(len(cap)),
    )
    split = False
    if solver_stats is not None and solver_stats.budget is not None and stages is None and rows:
        if n and len(rows) > 1:
            from ._articulated_islands import solve as solve_islands

            split = solve_islands(solver_stats, rows, solver, multipliers, iterations)
        elif not n and sparse:
            split = _islands(solver_stats, first, partners, solver, initial, iterations)
    if split:
        impulses, spin = initial, multipliers[4]
    elif stages is None:
        impulses, spin = _solve(*solver, iterations, *multipliers, True)
    else:
        # Keep contact, spin, dry friction and stop multipliers across passes.
        for i in range(iterations):
            next(stages)
            impulses, spin = _solve(*solver, 1, *multipliers, i == iterations - 1)
        if next(stages, False) is not False:
            raise RuntimeError("Mismatched material passes")
    if solver_stats is not None and not split:
        used = iterations
        budget = solver_stats.budget or iterations
        while True:
            error = (
                _normal_error(
                    velocity, columns, jac, normals, targets, softness, kn, adhesion, impulses
                )
                if rows
                else 0.0
            )
            if used >= budget or error <= solver_stats.tolerance:
                break
            # Continue from the existing impulses, including friction and stops.
            extra = min(used, budget - used)
            impulses, spin = _solve(*solver, extra, *multipliers, True)
            used += extra
        solver_stats.iterations += used
        solver_stats.contact_row_updates += used * len(rows)
        solver_stats.residual = max(solver_stats.residual, error)
    axial = lever * spin
    rolling = {}
    for idx, pair in resistance.items():
        i = rows[idx][7]
        body = bodies[i]
        normal = rows[idx][2]
        omega = velocity[n + 6 * i + 3 : n + 6 * i + 6]
        roll, twirl = pair.angular_impulses(
            np, omega, normal, impulses[idx], body.radius, body.inertia[0]
        )
        omega += (roll + twirl * normal) / body.inertia[0]
        rolling[idx] = roll
        axial[idx] += twirl
    if len(goals) and np.any(abs(bilateral @ velocity[:robot_n] - goals) > 1e-6):
        raise FloatingPointError("Unresolved robot constraint. Check anchors, limits or iterations")
    if not np.isfinite(velocity).all():
        raise FloatingPointError("Invalid contact response")
    # Stage every orientation before committing the fluid or any body.
    attitudes = [
        body._attitude(velocity[n + 6 * i + 3 : n + 6 * i + 6], dt, momenta[i], initial_spin[i])
        for i, body in enumerate(bodies)
    ]
    if liquid is not None:
        liquid._commit(reaction, solids.impulses[:count])
        if articulated:
            liquid.boundary_moments = loads[: len(spheres), 3:].copy()
            liquid.fixture_impulses = np.zeros((len(fixtures), 3))
            for (index, _, _), load in zip(parts, loads[len(spheres) :], strict=True):
                liquid.fixture_impulses[index] += load[:3]
    for i, f in enumerate(fixtures, robot_n):
        f.v = float(velocity[i])
        f.q = float(np.clip(f.q + dt * f.v, *f.limits))
    for i, body in enumerate(bodies):
        start = n + 6 * i
        body.angular_momentum[:], body.rotation[:] = attitudes[i]
        body.velocity[:] = velocity[start : start + 3]
        body.position += dt * body.velocity
        if i in free_flight:
            time, incoming = free_flight[i]
            body.position += time * (incoming - body.velocity)
    impacts = []
    history = []
    for i, (row, p, moment) in enumerate(zip(rows, impulses, axial, strict=True)):
        if not (row[2] @ p > 0 or (row[14] and np.any(p))):
            continue
        hit = Impact(
            row[0],
            row[1],
            row[2],
            p,
            row[6] and row[10] is None and row[11] is None and row[12] is None,
            row[7],
            row[8],
            moment,
            row[10],
            row[11],
            row[12],
            row[13],
            rolling.get(i),
        )
        impacts.append(hit)
        if eligible is not None and eligible[i]:
            history.append(hit)
    if eligible is not None:
        solver_stats.history = tuple(history)
    return q + dt * velocity[:robot_n], velocity[:robot_n], impacts
