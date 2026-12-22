"""CPU World bindings for deformable surfaces and a common particle grid."""

from copy import deepcopy

import numpy as np

from . import _self_contact
from ._box_surface import prepare_box
from ._mesh_surface import prepare_mesh
from ._wet_sheet import project_materials
from .arm import _array
from .contact import LinkBox, Sphere, _bind_stitches, _prepare, _solve_rows
from .elastic import SoftBody, _edges, _resolve_planes
from .link_geometry import LinkMesh
from .liquid import Liquid
from .mesh import TriangleMesh
from .scene import StaticScene
from .sheet import Sheet


class _Surface:
    """One material's controls and dry contact readouts, independent of solver scratch."""

    def __init__(self, model, probes, bodies, fixed):
        self.model = model
        self.force = np.zeros_like(model.x)
        self.probe_impulses = np.zeros((probes, 3))
        self.body_impulses = np.zeros((bodies, 3))
        self.fixed_impulses = np.zeros((fixed, 3))


class Continuum:
    def __init__(self, world, materials, liquid, tank_origin, stitches, contacts):
        if (
            not isinstance(materials, dict)
            or any(
                not isinstance(k, str) or not k.isidentifier() or type(m) not in (Sheet, SoftBody)
                for k, m in materials.items()
            )
            or len(set(map(id, materials.values()))) != len(materials)
        ):
            raise ValueError("Expected distinct named Sheet or SoftBody models")
        if liquid is not None and type(liquid) is not Liquid:
            raise ValueError("Expected a Liquid")
        if liquid is None and tank_origin is not None:
            raise ValueError("A tank origin requires a liquid")
        if materials and any(
            not isinstance(s, (Sphere, LinkBox, LinkMesh)) for s in world._spheres
        ):
            raise ValueError("Expected sphere, box or mesh probes")
        scene = world._options.get("scene")
        if scene is not None and not isinstance(scene, StaticScene):
            raise ValueError("Expected a StaticScene")
        self.scene = scene
        fixtures = len(world._machine.fixtures)
        fixed = 0 if scene is None else len(scene.shapes)
        self.origin = np.zeros(3) if tank_origin is None else _array(tank_origin, (3,)).copy()
        self.seams = _bind_stitches(materials, stitches)
        self.stitch_impulses = np.zeros((len(self.seams), 3))
        self.surfaces = {}
        self.nodes = None
        probes, bodies = len(world._spheres), len(world._bodies)
        # Preserve order: vertex projections and stitch indices depend on it.
        config = []

        def register(prefix, obj, *fields):
            for field in fields:
                if np.size(getattr(obj, field)):
                    world._fields[prefix + "." + field.lstrip("_")] = (obj, field)

        if self.seams:
            register("material", self, "stitch_impulses")
        for name, original in materials.items():
            model = deepcopy(original)
            prefix = f"material.{name}"
            surface = self.surfaces[name] = _Surface(model, probes, bodies, fixed)
            surface.tools = world._surface_tools
            surface.tool_impulses = np.zeros((len(surface.tools), 3))
            surface.fixture_impulses = np.zeros((fixtures, 3))
            register(
                prefix,
                surface,
                "fixture_impulses",
                "force",
                "body_impulses",
                "probe_impulses",
                "tool_impulses",
                "fixed_impulses",
            )
            register(prefix, model, "targets", "liquid_impulses")
            world._fields[prefix + ".position"] = (model, "x")
            world._fields[prefix + ".velocity"] = (model, "v")
            world._actions.add(prefix + ".force")
            if model.pinned.any():
                world._actions.add(prefix + ".targets")
            if isinstance(model, SoftBody):
                if world.dt > model.max_dt:
                    raise ValueError(f"Timestep above max_dt for {name}")
                register(prefix, model, "reaction", "relaxed_strain", "dissipated")
                rest = (model.rest, model.cells, model.branches)
                if model.fracture is not None:
                    f = model.fracture
                    register(prefix, f, "intact", "traction")
                    rest = (*rest, f.source, f.strength)
            else:
                register(prefix, model, "_edge_force", "_hinge_force", "rest_angles")
                rest = (
                    model.faces,
                    model.lengths,
                    model.mass,
                    model.warm_start,
                    model._self_friction,
                )
            config.append((name, model.material, model.pinned, rest))

        self.pairs = []
        seen = set()
        for a, b, mu in contacts:
            key = frozenset((a, b))
            if (
                a not in materials
                or b not in materials
                or a == b
                or key in seen
                or not 0 <= mu < np.inf
            ):
                raise ValueError("Expected unique distinct material pairs and nonnegative friction")
            seen.add(key)
            self.pairs.append(
                _Pair(
                    list(materials).index(a),
                    list(materials).index(b),
                    materials[a],
                    materials[b],
                    mu,
                )
            )
        self.contact_impulses = np.zeros((len(contacts), 3))
        if contacts:
            register("material", self, "contact_impulses")
            config.append(("contacts", contacts))

        self.liquid = w = deepcopy(liquid)
        tank = None
        if w is not None:
            w._validate()
            if world.dt * w.sound_speed > 0.4 * w.dx or world.dt * w.viscosity > 0.08 * w.dx**2:
                raise ValueError("Acoustic or viscous timestep limit exceeded")
            w.boundary_moments = np.zeros((probes, 3))
            w.fixture_impulses = np.zeros((fixtures, 3))
            if fixtures or any(s.radius is None for s in world._spheres):
                register("liquid", w, "boundary_moments", "fixture_impulses")
            w.boundary_impulses = np.zeros((probes, 3))
            w.body_impulses = np.zeros((bodies, 6))
            register("liquid", w, "gradient", "ratio", "boundary_impulses", "body_impulses")
            world._fields["liquid.position"] = (w, "x")
            world._fields["liquid.velocity"] = (w, "v")
            # Exclude scratch buffers and uninitialized storage from model identity.
            tank = (
                len(w.x),
                w.dx,
                w.extent,
                self.origin,
                w.volume,
                w.density,
                w.sound_speed,
                w.viscosity,
                w.bed_drag,
                w.mesh_margin,
                w.tensile_limit,
                w.residual_time,
            )
        self.config = (config, self.seams, tank)
        if world._surface_tools:
            self.config += ("surface_tools", world._surface_tools)
        if fixtures:
            self.config += ("fixture_impulses",)
        if fixed and materials:
            # Older worlds with a static scene had no support reactions.
            self.config += ("fixed_impulses",)

    def bind_nodes(self, world):
        self.nodes = _Nodes(world._network, world._extra)
        for name, s in self.surfaces.items():
            s.node_impulses = np.zeros_like(self.nodes.motion[:, :3])
            world._fields[f"material.{name}.node_impulses"] = (s, "node_impulses")
        if self.liquid is not None:
            self.nodes.wet = np.zeros_like(self.nodes.motion[:, :3])
            world._fields["material.liquid_impulses"] = (self.nodes, "wet")

    def validate(self, state, *, geometry=False):
        if self.liquid is not None:
            x = state["liquid.position"]
            ratio = state["liquid.ratio"]
            if np.any((x < 0) | (x > self.liquid.extent)) or np.any((ratio <= 0.1) | (ratio >= 10)):
                raise ValueError("Invalid liquid position or volume ratio")
        for name, surface in self.surfaces.items():
            m = surface.model
            if isinstance(m, SoftBody):
                if state[f"material.{name}.dissipated"] < 0:
                    raise ValueError("Negative material dissipation")
                if m.fracture is not None:
                    intact = state[f"material.{name}.intact"]
                    if not np.isin(intact, [0.0, 1.0]).all():
                        raise ValueError("Invalid fracture history")
                    if geometry:
                        i, j = m.fracture.links[intact > 0].reshape(-1, 2).T
                        p = state[f"material.{name}.position"]
                        if not np.allclose(p[i], p[j], rtol=0, atol=1e-12):
                            raise ValueError("Separated vertices on an intact interface")
                if geometry:
                    x = state[f"material.{name}.position"]
                    try:
                        m.material.stress(_edges(x[m.cells]) @ m.inverse)
                    except FloatingPointError as exc:
                        raise ValueError("Invalid material deformation") from exc

    def stage(
        self,
        c,
        bodies,
        inertia,
        n,
        velocity,
        dt,
        gravity,
        iterations,
        floor,
        friction,
        parts,
        inverse,
    ):
        """Yield wet boundaries, then alternate surface projections with rigid passes."""
        displacement = np.empty_like(velocity)
        groups, stages = [], []
        for surface in self.surfaces.values():
            group = _Contacts(
                surface, c, bodies, inertia, n, displacement, self.scene, parts, inverse
            )
            group.nodes = self.nodes
            groups.append(group)
            m = surface.model
            opts = {"friction": friction} if isinstance(m, SoftBody) else {}
            stages.append(
                m._stages(
                    dt,
                    gravity=gravity,
                    iterations=iterations,
                    floor=floor,
                    forces=surface.force,
                    liquid=self.liquid,
                    tank_origin=self.origin,
                    _constraints=group,
                    **opts,
                )
            )
        if self.liquid is not None:
            yield [next(s) for s in stages]
        # The fluid solve may have accelerated both the robot and free bodies.
        if self.nodes is not None:
            self.nodes.prepare(dt, floor)
        displacement[:] = velocity * dt
        predicted = [next(s) for s in stages]
        for pair in self.pairs:
            pair.prepare(groups, predicted)
        loads = np.zeros_like(self.stitch_impulses)
        for _ in range(iterations):
            before = velocity * dt
            displacement[:] = before
            project_materials(stages, predicted, self.seams, loads, dt)
            for pair in self.pairs:
                pair.solve(predicted)
            if self.nodes is not None and np.isfinite(floor):
                self.nodes.solve_floor()
            velocity += (displacement - before) / dt
            yield None
        for stage, group in zip(stages, groups, strict=True):
            if next(stage, False) is not False:
                raise RuntimeError("Mismatched material iteration count")
            group.publish(dt)
        if self.nodes is not None:
            self.nodes.publish(dt)
        self.stitch_impulses[:] = loads / dt
        for i, pair in enumerate(self.pairs):
            self.contact_impulses[i] = pair.impulse(dt)


class _Contacts:
    """Assemble point Jacobians against the same velocity used by rigid contacts."""

    def __init__(self, surface, c, bodies, inertia, n, displacement, scene, parts, inverse):
        self.parts, self.inverse = parts, inverse
        self.scene = scene
        self.surface = surface
        self.c, self.bodies, self.inertia = c, bodies, inertia
        self.n, self.dq = n, displacement
        self.rows = []

    def prepare(self, sheet, predicted, w):
        self.prepare_surface(sheet.x, sheet.faces, predicted, w, sheet.material.thickness / 2)

    def prepare_surface(self, initial, faces, predicted, w, offset=0.0):
        self.initial, self.faces = initial, faces

        def add(shape, inv, dq, load, robot=None, twist=None):
            if isinstance(shape, TriangleMesh):
                frame = (None, None, None, 0, np.zeros(3))
            elif robot is None:
                frame = (None, None, None, 0, shape.position)
            else:
                index = int(shape.body)
                center = robot.origins[index] + robot.rotations[index] @ shape.center
                frame = (robot.arm, robot.origins, robot.rotations, index, center)
            surface = (inv, dq, initial, predicted, faces, w)
            row_faces = faces
            if isinstance(shape, TriangleMesh):
                rows, used, row_faces = prepare_mesh(*frame, np.eye(3), shape, offset, *surface)
            elif shape.radius is None:
                rotation = shape.rotation
                if robot is not None:
                    rotation = robot.rotations[index] @ rotation
                if getattr(shape, "solid", None) is not None:
                    rows, used, row_faces = prepare_mesh(
                        *frame, rotation, shape.solid, offset, *surface
                    )
                else:
                    rows, used = prepare_box(*frame, rotation, shape.half, offset, *surface)
            else:
                rows, used = _prepare(*frame, shape.radius + offset, shape.radius, *surface)
            if twist is not None:
                # Map both sides of the point constraint back to joint space.
                jac = rows.jac[:used] @ twist
                rows = rows._replace(jac=jac, response=self.inverse @ jac.transpose(0, 2, 1))
                dq = self.dq[: self.n]
            self.rows.append((rows, used, row_faces, dq, shape.friction, load))

        c = self.c
        if c is not None:
            for i, s in enumerate(c.spheres):
                add(s, c.inv, self.dq[: len(c.dq)], self.surface.probe_impulses[i], c)
            for i, (link, mesh) in enumerate(self.surface.tools):
                dq = self.dq[: len(c.dq)]
                rows, used, triangles = prepare_mesh(
                    c.arm,
                    c.origins,
                    c.rotations,
                    link,
                    c.origins[link],
                    c.rotations[link],
                    mesh,
                    offset,
                    c.inv,
                    dq,
                    initial,
                    predicted,
                    faces,
                    w,
                )
                self.rows.append(
                    (rows, used, triangles, dq, mesh.friction, self.surface.tool_impulses[i])
                )
        for i, b in enumerate(self.bodies):
            start = self.n + 6 * i
            inv = np.eye(6) / b.mass
            inv[3:, 3:] = self.inertia[i]
            add(b, inv, self.dq[start : start + 6], self.surface.body_impulses[i])
        if self.nodes is not None:
            spec = self.nodes.network.spec
            for i, center in enumerate(self.nodes.state["material.contact_point"]):
                inv = self.nodes.inverse[i]
                rows, used = _prepare(
                    None,
                    None,
                    None,
                    0,
                    center,
                    spec.radius + offset,
                    spec.radius,
                    inv,
                    self.nodes.motion[i],
                    initial,
                    predicted,
                    faces,
                    w,
                )
                self.rows.append(
                    (
                        rows,
                        used,
                        faces,
                        self.nodes.motion[i],
                        spec.friction,
                        self.surface.node_impulses[i],
                    )
                )
        self.surface.fixture_impulses.fill(0)
        for i, part, twist in self.parts:
            add(
                part,
                twist @ self.inverse @ twist.T,
                twist @ self.dq[: self.n],
                self.surface.fixture_impulses[i],
                twist=twist,
            )
        if self.scene is not None:
            loads = self.surface.fixed_impulses
            loads.fill(0)
            lo = np.minimum(initial, predicted).min(axis=0) - offset - 1e-12
            hi = np.maximum(initial, predicted).max(axis=0) + offset + 1e-12
            for i in self.scene.query(lo, hi):
                shape = self.scene.shapes[i]
                add(shape, np.zeros((6, 6)), np.zeros(6), loads[i])

    def solve(self, x):
        for rows, used, faces, dq, friction, _ in self.rows:
            _solve_rows(rows, used, faces, x, self.initial, dq, friction)

    def publish(self, dt):
        for *_, load in self.rows:
            load.fill(0)
        for rows, used, _, _, _, load in self.rows:
            load[:] -= rows.multiplier[:used].sum(axis=0) / dt


def _features(model, offset):
    faces = model.faces if isinstance(model, Sheet) else model.surface[0]
    return _self_contact.features(len(model.x), faces, offset)


class _Pair:
    """Reuse the sheet solver with disjoint feature sets and a shared scratch array."""

    def __init__(self, a, b, first, second, mu):
        self.a, self.b, self.mu = a, b, mu
        self.split = len(first.x)
        left, u = _features(first, 0)
        right, v = _features(second, self.split)
        self.features = (np.vstack((left, right)), np.r_[u, v])
        self.boundary = len(left)
        self.h = sum(
            (m.material.thickness / 2 for m in (first, second) if isinstance(m, Sheet)), 0.0
        )

    def prepare(self, groups, predicted):
        first, second = groups[self.a].surface.model, groups[self.b].surface.model
        if any(getattr(model, "fracture", None) is not None for model in (first, second)):
            left, u = _features(first, 0)
            right, v = _features(second, self.split)
            self.features = (np.vstack((left, right)), np.r_[u, v])
            self.boundary = len(left)
        self.initial = np.vstack((groups[self.a].initial, groups[self.b].initial))
        x, w = predicted[self.a]
        y, u = predicted[self.b]
        self.x = np.vstack((x, y))
        self.w = np.r_[w, u]
        inward = None
        if self.h == 0:
            # The contact patch can curve under load. Rebuild inward
            # directions from current face areas, including after restore.
            ids, sizes = self.features
            faces = ids[sizes == 3]
            a, b, c = self.initial[faces].transpose(1, 0, 2)
            inward = np.zeros_like(self.initial)
            np.add.at(inward, faces, np.cross(c - a, b - a)[:, None, :])
        self.rows = _self_contact.contacts(
            self.initial,
            self.x,
            *self.features,
            self.h,
            self.boundary,
            inward,
        )

    def solve(self, predicted):
        if not len(self.rows[0]):
            return
        x, y = predicted[self.a][0], predicted[self.b][0]
        self.x[: self.split], self.x[self.split :] = x, y
        _self_contact.project(self.initial, self.x, self.w, self.h, self.mu, *self.rows)
        x[:], y[:] = self.x[: self.split], self.x[self.split :]

    def impulse(self, dt):
        ids, weights, _, multipliers = self.rows
        return ((ids < self.split) * weights).sum(1) @ multipliers / dt


class _Nodes:
    """Share translational motion across wet, dry and breakable particle contacts."""

    def __init__(self, network, state):
        self.network, self.state = network, state
        count = len(network.fixed)
        self.motion = np.zeros((count, 6))
        self.inverse = np.zeros((count, 6, 6))
        self.inverse[:, :3, :3] = np.eye(3) / network.spec.mass
        self.inverse[network.fixed[:, 0]] = 0

    def grid_shapes(self, origin):
        from .liquid import _Hulls, _Solids

        n = len(self.motion)
        speeds = np.zeros_like(self.motion)
        speeds[:, :3] = self.state["material.velocity"]
        return _Solids(
            self.state["material.contact_point"] - origin,
            np.broadcast_to(np.eye(3), (n, 3, 3)),
            np.zeros((n, 3)),
            np.full(n, self.network.spec.radius),
            self.inverse[:, 0, 0],
            self.inverse[:, 3:, 3:],
            speeds,
            np.zeros_like(speeds),
            _Hulls(
                np.zeros(n + 1, np.int64),
                np.empty((0, 2, 3)),
                np.zeros(1, np.int64),
                np.empty((0, 4)),
            ),
            np.empty((0, 0)),
        )

    def receive(self, solids, dt):
        self.wet[:] = solids.impulses[:, :3]
        self.state["material.velocity"][:] = solids.velocity[:, :3]
        self.state["material.position"][:] = (
            self.state["material.contact_point"] + dt * solids.velocity[:, :3]
        )

    def prepare(self, dt, floor):
        self.motion[:, :3] = dt * self.state["material.velocity"]
        self.floor_correction = self.state["material.floor_impulse"][None]
        self.floor_correction.fill(0)
        if np.isfinite(floor):
            self.plane = (
                np.array([[0.0, 0.0, floor + self.network.spec.radius]]),
                np.array([[0.0, 0.0, 1.0]]),
                np.zeros((1, 3)),
                np.array([float(self.network.spec.friction)]),
            )

    def solve_floor(self):
        start = self.state["material.contact_point"]
        x = start + self.motion[:, :3]
        _resolve_planes(start, x, self.network.fixed[:, 0], *self.plane, self.floor_correction)
        self.motion[:, :3] = x - start

    def publish(self, dt):
        self.floor_correction *= self.network.spec.mass / dt
        self.state["material.position"][:] = (
            self.state["material.contact_point"] + self.motion[:, :3]
        )
        self.state["material.velocity"][:] = self.motion[:, :3] / dt
