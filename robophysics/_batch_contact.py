"""Fixed contact candidates and vectorized impulse solve for WorldBatch."""

from dataclasses import dataclass

import numpy as np

from ._batch_arm import Tree, dot, mv, prepare_arm, rotation, skew
from ._batch_boxes import box_contacts, drift
from ._batch_solids import components, facets, prepare_box, triangle_distance
from ._batch_solids import pairs as solid_pairs
from ._batch_sweep import sweep, triangle
from ._capsule import contact as capsule_contact
from ._collision import flight_time
from .arm import _array
from .bonded import batch_probes
from .contact import LinkBox, Sphere
from .link_geometry import LinkCapsule, LinkMesh
from .mechanisms import DistanceClosure, JointCoupling, advance_root, project_constraints
from .mesh import TriangleMesh
from .rigid import LinkPairs, PadCompliance
from .scene import StaticScene
from .surfaces import pair_key
from .surfaces import response as surface_response


@dataclass(frozen=True)
class Contact:
    """World-space candidate. Zero impulse indicates no active contact."""

    receiver: str
    other: str
    point: object
    normal: object
    impulse: object
    spin_impulse: object = None
    rolling_impulse: object = None
    time_offset: object = None


@dataclass
class _Site:
    name: str
    center: object
    radius: float | None
    friction: float
    jacobian: object
    half: object = None
    rotation: object = None
    parts: tuple = ()
    capsule: tuple | None = None
    neighbors: tuple = ()


@dataclass
class ContactBudget:
    tolerance: float
    maximum: int
    iterations: int
    error: object = None
    warm_starts: object = None
    contact_islands: object = None
    contact_count: object = None
    contact_row_updates: object = None


class Contacts:
    def __init__(self, batch, gravity):
        self.batch = batch
        self.xp = batch._xp
        self.world = w = batch._world
        opts = w._options
        self.dt = batch.dt
        self.network = None if w._network is None else w._network.on_device(batch._array)
        self.arm = w._arm
        self.n = 0 if self.arm is None else len(self.arm.axis)
        self.base = self.n + len(batch._groups)
        self.width = self.base + 6 * len(w._bodies)
        self.jac_template = batch._array(np.zeros((3, self.width)))
        self.inverse_template = batch._array(np.zeros((self.width, self.width)))
        self.velocity_template = batch._array(np.zeros(self.width))
        self.budget = None
        self.iterations = opts.get("iterations", 32 if self.n else 64)
        self.floor = float(opts.get("floor", -np.inf))
        self.floor_mu = float(opts.get("floor_friction", 0.5))
        if (
            type(self.iterations) is not int
            or self.iterations < 1
            or not self.floor < np.inf
            or not 0 <= self.floor_mu < np.inf
        ):
            raise ValueError("Invalid batch contact settings")
        self.meshes = {
            id(b): components(batch, getattr(b, "solid", None)) for b in (*w._spheres, *w._bodies)
        }
        self.box_data = prepare_box(batch)
        self.lanes = batch._array(np.arange(batch.size))
        self.slots = batch._array(np.arange(16))
        self.shapes = [
            (None if b.radius is not None else batch._array(b.half), batch._array(b.inertia))
            for b in w._bodies
        ]
        self.masses = [b.mass for b in w._bodies]
        if batch._body_density is not None:
            for i, (half, inertia) in enumerate(self.shapes):
                factor = batch._body_density[:, i, None]
                self.shapes[i] = (half, inertia * factor)
                self.masses[i] = self.masses[i] * factor
        self.identity = batch._array(np.eye(3))
        self.zero3 = batch._array(np.zeros((batch.size, 3)))
        self.up = batch._array(np.array([0.0, 0.0, 1.0]))
        self.gravity = batch._array(gravity)
        self.support_gap = float(self.dt**2 * np.linalg.norm(gravity))
        self.limits = opts.get("limits")
        self.speed = opts.get("speed_limits")
        dry = opts.get("frictionloss")
        self.dry = np.zeros(self.n) if dry is None else _array(dry, (self.n,))
        self.slip = np.broadcast_to(np.asarray(opts.get("slip_speed", 0.0), dtype=float), (self.n,))
        if np.any(self.slip < 0) or not np.isfinite(self.slip).all():
            raise ValueError("Invalid joint slip speed")
        if np.any(self.dry < 0):
            raise ValueError("Invalid joint friction")
        if self.limits is not None:
            # World has checked the bounds against q. Continuous URDF joints
            # use infinite endpoints, intersected with finite speed limits below.
            if self.speed is not None:
                self.limits = np.asarray(self.limits, dtype=float)
            else:
                self.limits = _array(self.limits, (self.n, 2))
        # Latch the peak residual throughout an atomic rollout. These arrays also
        # work inside a captured CUDA graph without a host read per step.
        self.residuals = {}
        if self.limits is not None:
            self.position_bounds = batch._array(self.limits)
            self.residuals["position"] = batch._array(np.zeros((batch.size, self.n)))
        if self.speed is not None:
            self.speed_bound = batch._array(np.asarray(self.speed))
            self.residuals["speed"] = batch._array(np.zeros((batch.size, self.n)))
        if self.n:
            prepare_arm(self)
        self.surfaces = opts.get("surfaces", {})
        self.resistance = {}
        self.pad = opts.get("pad_compliance")
        if self.pad is not None and not isinstance(self.pad, PadCompliance):
            raise ValueError("Expected PadCompliance")
        self.lever = 0.0 if self.pad is None else 2 * self.pad.patch_radius / 3
        self.cups = {
            f"probe.{cup.probe}": (i, cup, batch._array(np.asarray(cup.axis)))
            for i, cup in enumerate(w._cups)
        }
        self.capsule_axes = {
            id(p): batch._array(np.array(p.orientation)[:, 2].copy())
            for p in w._spheres
            if isinstance(p, LinkCapsule)
        }
        self.probes = []
        for probe in w._spheres:
            if not isinstance(probe, (Sphere, LinkBox, LinkMesh)) or probe.body >= len(
                self.arm.mass
            ):
                raise ValueError("Invalid arm probe")
            self.probes.append(
                (
                    probe,
                    batch._array(np.array(probe.center)),
                    None if probe.radius is not None else batch._array(np.array(probe.half)),
                    None if probe.radius is not None else batch._array(np.array(probe.rotation)),
                )
            )
        pairs = opts.get("link_pairs")
        if pairs is not None and (not isinstance(pairs, LinkPairs) or pairs.spheres != w._spheres):
            raise ValueError("Collision pairs must match the robot spheres")
        self.link_pairs = () if pairs is None else pairs.indices.tolist()
        self.closures = []
        for constraint in opts.get("constraints", ()):
            if isinstance(constraint, JointCoupling):
                data = batch._array(constraint.row(self.n))
            else:
                data = tuple(batch._array(np.array(p)) for p in (constraint.a, constraint.b))
            self.closures.append((constraint, data))
        self.fixtures = []
        groups = {f: (self.n + i, r) for i, g in enumerate(batch._groups) for f, r in g}
        for i, f in enumerate(w._machine.fixtures):
            axis = batch._array(f.axis)
            pivot = None if f.pivot is None else batch._array(f.pivot)
            for j, p in enumerate(f.parts):
                self.fixtures.append(
                    (f, groups[f], axis, pivot, self._shape(p, f"fixture.{i}.{j}"))
                )
        scene = opts.get("scene")
        self.fixed = []
        if scene is not None:
            if not isinstance(scene, StaticScene):
                raise ValueError("Expected a StaticScene")
            self.fixed = [self._shape(p, f"fixed.{i}") for i, p in enumerate(scene.shapes)]
        self.records = []
        self.packed = None
        if batch._contact_capacity is not None:
            from ._cuda_robot import RobotContacts

            self.packed = RobotContacts(self, batch._contact_capacity)
        self.history = None
        if w._warm_start:
            from ._batch_history import History

            self.history = History(self)
        self.max_impacts = opts.get("max_impacts")
        if self.max_impacts is not None:
            from ._batch_impacts import prepare

            prepare(self)

    def _shape(self, p, name):
        array = self.batch._array
        if isinstance(p, TriangleMesh):
            seen = {}
            neighbors = []
            for i, face in enumerate(p.faces):
                adjacent = set()
                for vertex in face:
                    prior = seen.setdefault(tuple(p.vertices[vertex]), [])
                    adjacent.update(prior)
                    prior.append(i)
                neighbors.append(tuple(sorted(adjacent)))
            return _Site(
                name,
                array(np.zeros(3)),
                None,
                p.friction,
                None,
                rotation=self.identity,
                parts=facets(self.batch, p),
                neighbors=tuple(neighbors),
            )
        return _Site(
            name,
            array(p.position),
            p.radius,
            p.friction,
            None,
            None if p.half is None else array(p.half),
            array(p.rotation),
        )

    def _sites(self, x, tree):
        xp = self.xp
        probes = []
        for i, (p, local, half, rotation_local) in enumerate(self.probes):
            center = tree.origins[p.body] + mv(tree.rotations[p.body], local)

            def robot(point, link=p.body):
                return 0, tree.jacobian(link, point, self.n)[0]

            probes.append(
                _Site(
                    f"probe.{i}",
                    center,
                    p.radius,
                    p.friction,
                    robot,
                    half,
                    None if half is None else tree.rotations[p.body] @ rotation_local,
                    self.meshes[id(p)],
                    (
                        mv(tree.rotations[p.body], self.capsule_axes[id(p)]),
                        p.length / 2,
                        p.cap_radius,
                    )
                    if isinstance(p, LinkCapsule)
                    else None,
                )
            )
        fixtures = []
        for f, (col, ratio), axis, pivot, part in self.fixtures:
            q = x[f, "q"]
            if pivot is None:
                center = part.center + axis * q[:, None]
                rot = part.rotation
            else:
                motion = rotation(xp, self.identity, axis, q)
                center = pivot + mv(motion, part.center - pivot)
                rot = motion @ part.rotation

            def fixture(point, j=col, r=ratio, a=axis, p=pivot):
                direction = self.zero3 + a if p is None else mv(skew(xp, a), point - p)
                return j, (r * direction)[..., None]

            fixtures.append(
                _Site(part.name, center, part.radius, part.friction, fixture, part.half, rot)
            )
        bodies = []
        for i, b in enumerate(self.world._bodies):
            center = x[b, "position"]

            def body(point, offset=self.base + 6 * i, c=center):
                linear = self.identity + self.batch._zero[:, None, None]
                return offset, xp.concatenate((linear, -skew(xp, point - c)), -1)

            bodies.append(
                _Site(
                    f"body.{i}",
                    center,
                    b.radius,
                    b.friction,
                    body,
                    self.shapes[i][0],
                    x[b, "rotation"],
                    self.meshes[id(b)],
                )
            )
        return probes, fixtures, bodies

    def _distance(self, site, point):
        """Distance and unit normal pointing out of a sphere or oriented box."""
        xp = self.xp
        delta = point - site.center
        if site.radius is not None:
            length = xp.sqrt(dot(delta, delta))
            self.batch._bad |= length < 1e-14
            return length - site.radius, delta / xp.where(length > 0, length, 1.0)[:, None]
        local = mv(site.rotation.swapaxes(-1, -2), delta)
        diff = local - xp.maximum(-site.half, xp.minimum(site.half, local))
        d = xp.sqrt(dot(diff, diff))
        clearance = site.half - xp.abs(local)
        nearest = xp.argmin(clearance, -1)
        face = self.identity[nearest]
        inside = face * xp.where(local >= 0, 1.0, -1.0)
        outside = d > 1e-14
        unit = xp.where(outside[:, None], diff / xp.where(outside, d, 1.0)[:, None], inside)
        return xp.where(outside, d, -dot(face, clearance)), mv(site.rotation, unit)

    def _pairs(self, x, tree, velocity):
        probes, fixtures, bodies = self._sites(x, tree)

        def floor(site):
            n = self.zero3 + self.up
            if site.radius is not None:
                point = site.center - site.radius * n
                yield site, None, point, n, point[:, 2] - self.floor
            elif site.capsule:
                axis, h, r = site.capsule
                for sign in (-1, 1):
                    point = site.center + sign * h * axis - r * n
                    yield site, None, point, n, point[:, 2] - self.floor
            elif site.parts:
                for part in site.parts:
                    for vertex in part[0]:
                        point = site.center + mv(site.rotation, vertex)
                        yield site, None, point, n, point[:, 2] - self.floor
            else:
                for i in range(8):
                    point = site.center
                    for k in range(3):
                        sign = 1 if i & (4 >> k) else -1
                        point = point + sign * site.half[k] * site.rotation[..., :, k]
                    yield site, None, point, n, point[:, 2] - self.floor

        def pair(a, b, probe=False):
            # A probe contacts a fixed or moving fixture at the probe surface.
            # Free spheres and self-contact use the midpoint of both surfaces.
            if b.neighbors and a.radius is not None:
                col, jac = a.jacobian(a.center)
                motion = self.dt * mv(jac, velocity[:, col : col + jac.shape[-1]])
                earlier = []
                for part, neighbors in zip(b.parts, b.neighbors, strict=True):
                    distance, n = triangle_distance(self, part, a.center)
                    gap = distance - a.radius
                    if self.world._options.get("continuous"):
                        gap, n = triangle(self, part, a.center, a.radius, motion, distance, n)
                    point = a.center - a.radius * n
                    for k in neighbors:
                        prev, normal, prior_gap = earlier[k]
                        diff = point - prev
                        same = (
                            (dot(diff, diff) < 1.0e-14)
                            & (dot(normal, n) > 1 - 1e-7)
                            & (prior_gap <= gap + 1e-10)
                        )
                        gap = self.xp.where(same, np.inf, gap)
                    earlier.append((point, n, gap))
                    yield a, b, point, n, gap
                return
            if a.capsule or b.capsule:
                first, second, sign = (a, b, -1.0) if a.capsule else (b, a, 1.0)
                if second.capsule or not second.parts:
                    point, n, gap = capsule_contact(
                        self.xp,
                        self.identity,
                        first.center,
                        first.capsule,
                        second.center,
                        second.radius,
                        second.half,
                        second.rotation,
                        second.capsule,
                    )
                    self.batch._bad |= ~self.xp.isfinite(n).all(-1)
                    yield a, b, point, sign * n, gap
                    return
            if a.parts or b.parts:
                for point, n, gap in solid_pairs(self, a, b):
                    yield a, b, point, n, gap
                return
            if a.radius is None:
                if b.radius is None:
                    for point, n, gap in box_contacts(self, a, b):
                        yield a, b, point, n, gap
                else:
                    distance, n = self._distance(a, b.center)
                    if self.world._options.get("continuous"):
                        distance, n = sweep(self, b, a, velocity, distance, n)
                    point = b.center - (0.5 * (distance + b.radius))[:, None] * n
                    yield a, b, point, -n, distance - b.radius
                return
            distance, n = self._distance(b, a.center)
            if self.world._options.get("continuous"):
                distance, n = sweep(self, a, b, velocity, distance, n)
            gap = distance - a.radius
            radius = a.radius if probe else (0.5 * (distance + a.radius))[:, None]
            yield a, b, a.center - radius * n, n, gap

        if np.isfinite(self.floor):
            for b in bodies:
                yield from floor(b)
        for i, p in enumerate(probes):
            if np.isfinite(self.floor) and self.probes[i][0].floor_contact:
                yield from floor(p)
            for b in bodies:
                yield from pair(b, p)
        for i, j in self.link_pairs:
            yield from pair(probes[i], probes[j])
        for p in probes:
            for static in self.fixed:
                yield from pair(p, static, True)
        for f in fixtures:
            for p in probes:
                yield from pair(p, f, True)
            for b in bodies:
                yield from pair(b, f)
        for i, b in enumerate(bodies):
            for static in self.fixed:
                yield from pair(b, static)
            for other in bodies[:i]:
                yield from pair(b, other)

    def _twist(self, tree, a, b, point, n, inverse):
        row = self.batch._zero[:, None] + self.velocity_template
        for site, sign in ((a, 1.0), (b, -1.0)):
            if site is None:
                continue
            kind, index, *_ = site.name.split(".")
            direction = sign * self.lever * n
            if kind == "probe":
                link = self.probes[int(index)][0].body
                angular = tree.jacobian(link, point, self.n)[1]
                row[:, : self.n] = mv(angular.swapaxes(-1, -2), direction)
            elif kind == "body":
                j = self.base + 6 * int(index) + 3
                row[:, j : j + 3] = direction
            elif kind == "fixture":
                for _f, (col, ratio), axis, pivot, part in self.fixtures:
                    if part.name == site.name and pivot is not None:
                        row[:, col] = ratio * dot(axis, direction)
        response = mv(inverse, row)
        return row, response, dot(row, response)

    def _constraints(self, x, tree, velocity, inverse):
        xp = self.xp
        rows = []
        used = {}
        self.twists = {}
        continuous = self.world._options.get("continuous", False)
        touches, flights = {}, []
        eligible = []
        for a, b, point, n, gap in self._pairs(x, tree, velocity):
            jac = self.batch._zero[:, None, None] + self.jac_template
            for site, sign in ((a, 1), (b, -1)):
                if site is not None and site.jacobian is not None:
                    start, block = site.jacobian(point)
                    # Both links of a self-contact use the same joint columns.
                    jac[:, :, start : start + block.shape[-1]] += sign * block
            response = inverse @ jac.swapaxes(-1, -2)
            k = jac @ response
            kn = dot(n, mv(k, n))
            kt = k[:, 0, 0] + k[:, 1, 1] + k[:, 2, 2] - kn
            relative = mv(jac, velocity)
            closing = dot(n, relative)
            other = "floor" if b is None else b.name
            adhesion = self.batch._zero
            if other in self.cups and a.name.startswith("body.") and not a.parts:
                index, cup, axis = self.cups[other]
                probe = self.probes[cup.probe][0]
                axis = mv(tree.rotations[probe.body], axis)
                if a.radius is not None:
                    sealed = cup.sealed_sphere(
                        xp, a.center - b.center, axis, probe.radius, a.radius
                    )
                else:
                    rot = a.rotation.swapaxes(-1, -2)
                    local = mv(rot, b.center - a.center)
                    direction = mv(rot, axis)
                    sealed = cup.sealed(xp, (local, a.half), direction, probe.radius)
                if index in used:
                    sealed = sealed & ~used[index]
                    used[index] = used[index] | sealed
                else:
                    used[index] = sealed
                adhesion = xp.where(
                    sealed, x[None, "arm.vacuum"][:, index] * (cup.area * self.dt), 0.0
                )
            active = (kn >= 1e-14) & (
                (gap <= 1e-7) | (gap + self.dt * closing <= 0) | (adhesion > 0)
            )
            target = (
                xp.where(gap > 0, -gap, 0.2 * xp.maximum(self.batch._zero, -gap - 1e-7)) / self.dt
            )
            pad = None
            if self.pad and a.name.startswith("probe.") != other.startswith("probe."):
                name = a.name if a.name.startswith("probe.") else other
                if self.probes[int(name.split(".")[1])][0].compliant:
                    pad = self.pad
            label = other.rsplit(".", 1)[0] if other.startswith("fixture.") else other
            pair = self.surfaces.get(pair_key(a.name, label)) if self.surfaces else None
            mu, layer = surface_response(
                self.surfaces,
                a.name,
                label,
                a.friction,
                self.floor_mu if b is None else b.friction,
                pad,
                xp=xp,
                pair=pair,
                slip2=xp.maximum(self.batch._zero, dot(relative, relative) - closing**2)
                if self.surfaces
                else None,
            )
            if self.batch._friction_scale is not None:
                mu = mu * self.batch._friction_scale[:, 0]
            softness = 0.0
            if layer:
                stiffness, damping = layer
                denom = self.dt * stiffness + damping
                softness = 1.0 / (self.dt * denom)
                target = xp.where(gap <= 0.0, -gap * stiffness / denom, target)
            elif pair and pair.restitution:
                bounce = -closing * pair.restitution
                target = xp.where(
                    active & (closing < -pair.threshold) & (adhesion == 0) & (bounce > target),
                    bounce,
                    target,
                )
            # Include near boxes that can close once the lower box is
            # supported. The negative gap target still allows free travel.
            if (
                a.radius is None
                and b is not None
                and b.radius is None
                and a.name.startswith("body.")
                and other.startswith("body.")
            ):
                active = active | ((kn >= 1e-14) & (gap <= self.support_gap))
            if self.history is not None:
                eligible.append(
                    (active & (adhesion == 0) & (abs(target) < 0.1) & (abs(closing) < 0.1))
                    if not layer and not (pair and pair.resistance)
                    else active & False
                )
            if continuous:
                names = [name for name in (a.name, other) if name.startswith("body.")]
                for name in names:
                    touches[name] = touches.get(name, self.batch._zero) + active
                if (
                    a.name.startswith("body.")
                    and a.radius is not None
                    and (
                        b is None
                        or (other.startswith("fixed.") and not b.parts)
                        or (other.startswith("body.") and b.radius is not None)
                    )
                    and not layer
                    and not (pair and pair.resistance)
                ):
                    offsets = [self.base + 6 * int(name.split(".")[1]) for name in names]
                    speeds = [velocity[:, j : j + 6] for j in offsets]
                    time = flight_time(
                        xp, self.dt, gap, n, mu, speeds[0], speeds[1] if len(speeds) == 2 else None
                    )
                    flights.append((len(rows), names, a, time, speeds))
            inv_n = 1 / xp.where(active, kn + softness, 1.0)
            inv_t = xp.where(kt >= 1e-14, 1 / xp.where(kt >= 1e-14, kt, 1.0), 0.0)
            if self.lever and pad:
                self.twists[len(rows)] = self._twist(tree, a, b, point, n, inverse)
            rows.append((jac, response, n, active, target, inv_n, inv_t, mu, softness, adhesion))
            if len(rows) > len(self.records):
                resist = pair and pair.resistance
                if resist:
                    self.resistance[len(self.records)] = (int(a.name.split(".")[1]), pair)
                self.records.append(
                    Contact(
                        a.name,
                        "floor" if b is None else b.name,
                        *(self.batch._copy(self.zero3) for _ in range(3)),
                        self.batch._copy(self.batch._zero)
                        if (self.lever and pad) or resist
                        else None,
                        self.batch._copy(self.zero3) if resist else None,
                    )
                )
            record = self.records[len(rows) - 1]
            record.point[:] = point
            record.normal[:] = n
        # Count active contacts per lane before replacing a speculative
        # velocity target. Keep simultaneous constraints in the joint solve.
        travel = {}
        for i, names, sphere, time, speeds in flights:
            jac, response, n, active, target, *rest = rows[i]
            isolated = active & (time > 0)
            for name in names:
                isolated = isolated & (touches[name] == 1)
            target = xp.where(isolated, xp.clip(target, 0.0, None), target)
            rows[i] = (jac, response, n, active, target, *rest)
            if self.history is not None:
                eligible[i] = eligible[i] & ~(time > 0)
            t = xp.where(isolated, time, 0.0)[:, None]
            record = self.records[i]
            point = sphere.center + t * speeds[0][:, :3] - sphere.radius * n
            record.point[:] = xp.where(isolated[:, None], point, record.point)
            for name, speed in zip(names, speeds, strict=True):
                # Snapshot before the fused solver overwrites velocity.
                old_t, old_x = travel.get(name, (0, 0))
                travel[name] = old_t + t, old_x + t * speed[:, :3]
        return rows, travel, eligible

    def _bilateral(self, tree, q):
        def anchor(i, offset):
            p = tree.origins[i] + mv(tree.rotations[i], offset)
            return p, tree.jacobian(i, p, self.n)[0]

        for c, data in self.closures:
            if isinstance(c, JointCoupling):
                yield data, (c.offset - dot(data, q)) / self.dt
            else:
                a, ja = anchor(c.first, data[0])
                b, jb = anchor(c.second, data[1])
                if isinstance(c, DistanceClosure):
                    length = self.xp.sqrt(dot(a - b, a - b))
                    self.batch._bad |= length < 1e-12
                    axis = (a - b) / self.xp.where(length > 0, length, 1.0)[:, None]
                    yield (
                        mv((ja - jb).swapaxes(-1, -2), axis),
                        (c.length - length) * (c.stabilization / self.dt),
                    )
                    continue
                for i in range(3):
                    yield ja[:, i] - jb[:, i], (b[:, i] - a[:, i]) * (c.stabilization / self.dt)

    def correction(self, velocity, jac, normal, active, target, inv_n, softness, adhesion, impulse):
        """Projected error for one row or the stacked CUDA row arrays."""
        load = dot(normal, impulse)
        residual = target - dot(normal, mv(jac, velocity)) - softness * load
        correction = self.xp.maximum(-(load + adhesion) / inv_n, residual)
        return self.xp.where(active, abs(correction), 0.0)

    def _normal_error(self, velocity, rows, impulses):
        """Per-lane projected normal correction in m/s, as in rigid._normal_error."""
        xp = self.xp
        peak = self.batch._zero
        for row, p in zip(rows, impulses, strict=True):
            jac, _, normal, active, target, inv_n, _, _, softness, adhesion = row
            error = self.correction(
                velocity, jac, normal, active, target, inv_n, softness, adhesion, p
            )
            peak = xp.maximum(peak, error)
        return peak

    def more_passes(self, error):
        budget = self.budget
        budget.error = error
        if budget.iterations >= budget.maximum or not (budget.error > budget.tolerance).any():
            return 0
        extra = min(budget.iterations, budget.maximum - budget.iterations)
        budget.iterations += extra
        return extra

    def _solve(self, velocity, inverse, rows, bounds, bilateral, initial=None):
        xp = self.xp
        z = self.batch._zero
        if (
            self.batch._fused
            and rows
            and self.width <= 32
            and not self.closures
            and all(
                i == j and lo is not None and not cap for i, (j, lo, hi, cap) in enumerate(bounds)
            )
        ):
            from ._cuda_contact import solve

            return solve(self, velocity.contiguous(), inverse.contiguous(), rows, bounds, initial)
        impulses = [self.zero3] * len(rows) if initial is None else list(initial)
        spin = [z] * len(rows)
        dry = [z] * len(bounds)
        stops = [z] * len(bounds)
        # A row inactive in every CPU lane cannot change during this solve.
        # Keep its record and zero impulse. CUDA capture needs a fixed schedule.
        schedule = [(i, row) for i, row in enumerate(rows) if xp is not np or row[3].any()]
        budget = self.budget
        maximum = self.iterations if budget is None else budget.maximum
        for iteration in range(maximum if schedule or bounds else 0):
            for i, (
                jac,
                response,
                n,
                active,
                target,
                inv_n,
                inv_t,
                mu,
                softness,
                adhesion,
            ) in schedule:
                old = impulses[i]
                pn = dot(old, n)
                speed = dot(n, mv(jac, velocity))
                new = xp.where(
                    active, xp.maximum(-adhesion, pn + (target - speed - softness * pn) * inv_n), z
                )
                change = (new - pn)[:, None] * n
                velocity = velocity + mv(response, change)
                if not np.isscalar(mu) or mu:
                    slip = mv(jac, velocity)
                    tangent = old - pn[:, None] * n
                    trial = tangent - inv_t[:, None] * (slip - dot(slip, n)[:, None] * n)
                    length = xp.sqrt(dot(trial, trial))
                    scale = xp.minimum(
                        z + 1, mu * (new + adhesion) / xp.where(length > 0, length, 1.0)
                    )
                    if i in self.twists:
                        twist, spin_response, ks = self.twists[i]
                        valid = active & (ks > 0)
                        safe = xp.where(valid, ks, 1.0)
                        moment = xp.where(valid, spin[i] - dot(twist, velocity) / safe, 0.0)
                        kt = 1 / xp.where(inv_t > 0, inv_t, 1.0)
                        scale, moment = _project_patch(
                            xp, length, moment, kt, safe, mu * (new + adhesion)
                        )
                        velocity = velocity + spin_response * (moment - spin[i])[:, None]
                        spin[i] = moment
                    trial = trial * scale[:, None]
                    velocity = velocity + mv(response, trial - tangent)
                    impulses[i] = new[:, None] * n + trial
                else:
                    impulses[i] = new[:, None] * n
            for i, (j, lo, hi, cap) in enumerate(bounds):
                response = inverse[:, :, j]
                k = response[:, j]
                if self.closures:
                    k = xp.where(k > 1e-14, k, 1.0)
                if cap:
                    slip = float(self.slip[j]) if j < self.n else 0.0
                    trial = (k * dry[i] - velocity[:, j]) / (k + slip / cap)
                    updated = xp.maximum(z - cap, xp.minimum(z + cap, trial))
                    velocity = velocity + response * (updated - dry[i])[:, None]
                    dry[i] = updated
                if lo is not None:
                    free = velocity[:, j] - k * stops[i]
                    updated = (xp.maximum(lo, xp.minimum(hi, free)) - free) / k
                    velocity = velocity + response * (updated - stops[i])[:, None]
                    stops[i] = updated
            if budget is not None and iteration + 1 == budget.iterations:
                if not self.more_passes(self._normal_error(velocity, rows, impulses)):
                    break
        if (
            bounds
            and xp is np
            and self.n > 1
            and (self.limits is not None or self.speed is not None)
        ):
            from ._bounds import _resolve

            # Solve coupled active stops together, holding the contact and dry impulses fixed.
            lower = np.stack([b[1] for b in bounds[: self.n]], axis=1)
            upper = np.stack([b[2] for b in bounds[: self.n]], axis=1)
            joint = velocity[:, : self.n]
            failed = ((joint < lower - 1e-10) | (joint > upper + 1e-10)).any(axis=1)
            if failed.any():
                old = np.stack(stops[: self.n], axis=1)
                for lane in np.flatnonzero(failed):
                    _resolve(
                        joint[lane],
                        lower[lane],
                        upper[lane],
                        inverse[lane, : self.n, : self.n],
                        old[lane],
                    )
        elif xp is not np and bounds:
            for _ in range(self.batch._stop_passes):
                for i, (j, lo, hi, _) in enumerate(bounds):
                    if lo is not None:
                        k = inverse[:, j, j]
                        if self.closures:
                            k = xp.where(k > 1e-14, k, 1.0)
                        free = velocity[:, j] - k * stops[i]
                        updated = (xp.maximum(lo, xp.minimum(hi, free)) - free) / k
                        velocity = velocity + inverse[:, :, j] * (updated - stops[i])[:, None]
                        stops[i] = updated
        for row, target in bilateral:
            self.batch._bad |= abs(target - dot(row, velocity[:, : self.n])) > 1e-6
        for i in self.twists:
            self.records[i].spin_impulse[:] = self.lever * spin[i]
            self.batch._bad |= ~xp.isfinite(spin[i])
        for record, p in zip(self.records, impulses, strict=True):
            record.impulse[:] = p
            self.batch._bad |= ~xp.isfinite(p).all(-1)
        return velocity

    def advance(self, x, y, groups):
        if self.max_impacts is not None:
            from ._batch_impacts import advance

            return advance(self, x, y)
        xp = self.xp
        z = self.batch._zero
        n = self.n
        plan = self.packed.tree if self.packed is not None else None
        tree = Tree(self, x) if n and plan is None else None
        inverse = z[:, None, None] + self.inverse_template
        velocity = z[:, None] + self.velocity_template
        bounds = []
        if n:
            if plan is not None:
                inverse[:, :n, :n], velocity[:, :n] = plan.advance(self, x)
            else:
                inverse[:, :n, :n] = tree.inverse
                velocity[:, :n] = tree.velocity
            if self.network is not None:
                state = {k: x[None, k] for k in self.world._extra if k.startswith("material.")}
                reaction, fields = self.network.advance(
                    xp,
                    state,
                    self.gravity,
                    self.dt,
                    self.floor,
                    batch_probes(self, tree, x[None, "arm.v"]),
                )
                velocity[:, :n] += self.dt * mv(tree.inverse, reaction)
                for k, value in fields.items():
                    y[None, k] = value
            for j in range(n if self.packed is None else 0):
                lo = hi = None
                if self.limits is not None:
                    lo = (float(self.limits[j, 0]) - x[None, "arm.q"][:, j]) / self.dt
                    hi = (float(self.limits[j, 1]) - x[None, "arm.q"][:, j]) / self.dt
                if self.speed is not None:
                    cap = float(self.speed[j])
                    lo = z - cap if lo is None else xp.maximum(lo, z - cap)
                    hi = z + cap if hi is None else xp.minimum(hi, z + cap)
                if lo is not None or self.dry[j]:
                    bounds.append((j, lo, hi, float(self.dry[j]) * self.dt))
        for i, (momentum, mass, lo, hi, cap) in enumerate(groups, n):
            inverse[:, i, i] = 1 / mass
            velocity[:, i] = momentum / mass
            bounds.append((i, lo, hi, cap))
        for i, b in enumerate(self.world._bodies):
            start = self.base + 6 * i
            half, inertia = self.shapes[i]
            R = x[b, "rotation"]
            mass = self.masses[i]
            column = inertia if self.batch._body_density is None else inertia[:, None, :]
            inverse[:, start : start + 3, start : start + 3] = self.identity / (
                mass if self.batch._body_density is None else mass[..., None]
            )
            inv_I = self.identity / column if half is None else (R / column) @ R.swapaxes(-1, -2)
            inverse[:, start + 3 : start + 6, start + 3 : start + 6] = inv_I
            force = x[None, "forces"][:, i]
            torque = x[None, "torques"][:, i]
            velocity[:, start : start + 3] = x[b, "velocity"] + self.dt * (
                self.gravity + force / mass
            )
            velocity[:, start + 3 : start + 6] = mv(
                inv_I, x[b, "angular_momentum"] + self.dt * torque
            )
        bilateral = tuple(self._bilateral(tree, x[None, "arm.q"])) if self.closures else ()
        if bilateral:
            project_constraints(xp, inverse[:, :n, :n], velocity[:, :n], bilateral)
        if self.packed is not None:
            travel = {}
            velocity = self.packed.advance(self, tree, x, velocity, inverse)
        else:
            rows, travel, eligible = self._constraints(x, tree, velocity, inverse)
            initial = None
            if self.history is not None:
                velocity, initial = self.history.begin(self, rows, velocity, eligible)
            velocity = self._solve(velocity, inverse, rows, bounds, bilateral, initial)
            if self.history is not None:
                self.history.finish(self)
        if self.budget is not None:
            # Joint stop projection may modify velocity after the final check.
            budget = self.budget
            if self.packed is None and (budget.error is None or bounds):
                budget.error = self._normal_error(velocity, rows, [r.impulse for r in self.records])
            self.batch._bad |= ~xp.isfinite(budget.error) | (budget.error > budget.tolerance)
        for idx, (i, pair) in self.resistance.items():
            record = self.records[idx]
            start = self.base + 6 * i + 3
            omega = velocity[:, start : start + 3]
            inertia = self.shapes[i][1][..., 0]
            roll, spin = pair.angular_impulses(
                xp, omega, record.normal, record.impulse, self.world._bodies[i].radius, inertia
            )
            omega[:] = omega + (roll + spin[:, None] * record.normal) / inertia[..., None]
            record.spin_impulse[:] = spin
            record.rolling_impulse[:] = roll
        if n:
            y[None, "arm.v"] = velocity[:, :n]
            q = x[None, "arm.q"] + self.dt * velocity[:, :n]
            if self.limits is not None:
                low, high = self.position_bounds[:, 0], self.position_bounds[:, 1]
                residual = self.residuals["position"]
                residual[:] = xp.maximum(residual, xp.maximum(low - q, q - high))
                self.batch._bad |= ((q < low - 1e-9) | (q > high + 1e-9)).any(1)
            if self.speed is not None:
                speed = abs(velocity[:, :n])
                residual = self.residuals["speed"]
                residual[:] = xp.maximum(residual, speed - self.speed_bound)
                self.batch._bad |= (speed > self.speed_bound + 1e-9).any(1)
            if self.world._free_root:
                y[None, "arm.base_rotation"] = advance_root(
                    xp, self.identity, x[None, "arm.base_rotation"], velocity, self.dt
                )
                q[:, 3:6] = 0
            y[None, "arm.q"] = q
        for i, b in enumerate(self.world._bodies):
            start = self.base + 6 * i
            v = velocity[:, start : start + 3]
            spin = velocity[:, start + 3 : start + 6]
            y[b, "velocity"] = v
            y[b, "position"] = x[b, "position"] + self.dt * v
            if f"body.{i}" in travel:
                time, incoming = travel[f"body.{i}"]
                y[b, "position"] += incoming - time * v
            half, inertia = self.shapes[i]
            if half is not None:
                frame = x[b, "rotation"]
                start_L = x[b, "angular_momentum"] + self.dt * x[None, "torques"][:, i]
                inv_I = inverse[:, start + 3 : start + 6, start + 3 : start + 6]
                L = start_L + mv(
                    frame, inertia * mv(frame.swapaxes(-1, -2), spin - mv(inv_I, start_L))
                )
                y[b, "angular_momentum"] = L
                if b.rotation_method == "midpoint":
                    y[b, "rotation"] = drift(self, frame, inertia, L)
                    continue
            else:
                y[b, "angular_momentum"] = spin * inertia
            speed = xp.sqrt(dot(spin, spin))
            axis = spin / xp.where(speed > 0, speed, 1.0)[:, None]
            y[b, "rotation"] = rotation(xp, self.identity, axis, speed * self.dt) @ x[b, "rotation"]
        return velocity[:, n : self.base]


def _project_patch(xp, slide, spin, kt, ks, limit):
    """Metric projection onto the shared sliding and spin impulse bound."""
    positive = limit > 0
    safe = xp.where(positive, limit, 1.0)
    bound = safe**2
    lam = xp.clip(xp.maximum(kt * (slide / safe - 1), ks * (xp.abs(spin) / safe - 1)), 0.0, None)
    for _ in range(12):
        scale = kt / (kt + lam)
        turn = spin * ks / (ks + lam)
        a, b = (scale * slide) ** 2, turn**2
        extra = a + b - bound
        denom = a / (kt + lam) + b / (ks + lam)
        update = positive & (extra > 1.0e-12 * bound)
        # Stop once every lane is inside the tolerance. Torch uses a
        # fixed schedule so the non-fused path remains graph-capturable.
        if xp is np and not update.any():
            break
        lam = lam + xp.where(update, 0.5 * extra / xp.where(update, denom, 1.0), 0.0)
    else:
        # The final Newton update may still have changed the multiplier.
        scale = kt / (kt + lam)
        turn = spin * ks / (ks + lam)
        a, b = (scale * slide) ** 2, turn**2
    correction = xp.clip(limit / xp.sqrt(a + b + 1.0e-40), 0.0, 1.0)
    return scale * correction, turn * correction
