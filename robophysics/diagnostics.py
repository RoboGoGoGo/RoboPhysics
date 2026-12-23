"""Endpoint measurements for scalar world integration and adaptive retries."""

from copy import copy
from dataclasses import dataclass
from numbers import Real

import numpy as np

from . import _collision
from .arm import dynamics
from .elastic import SoftBody
from .functional import Spring
from .link_geometry import LinkMesh
from .mechanisms import DistanceClosure, JointCoupling, mounted_arm
from .scene import Fixed


@dataclass
class _SolverStats:
    tolerance: float | None = None
    budget: int | None = None
    iterations: int = 0
    residual: float = 0.0
    history: tuple | None = None
    warm_starts: int = 0
    contact_islands: int = 0
    contact_row_updates: int = 0


@dataclass(frozen=True)
class Diagnostics:
    """Mechanical energy in J, rigid overlap in m, closure error in m or rad."""

    time: float
    substeps: int
    solver_iterations: int
    contact_count: int
    contact_error: float | None
    max_penetration: float | None
    constraint_error: float
    mechanical_energy: float | None
    energy_drift: float | None
    stable: bool | None
    violations: tuple[str, ...]
    warm_starts: int = 0
    contact_islands: int = 0
    contact_row_updates: int = 0


def _tree(world, state):
    arm = world._arm
    if arm is None:
        return None
    if world._free_root:
        arm = mounted_arm(arm, state["arm.base_rotation"])
    return dynamics(arm, state["arm.q"], state["arm.v"])


def has_energy(world):
    if world._network is not None or world._motor is not None:
        return False
    if any(not isinstance(p, Spring) for p in world._machine.parts):
        return False
    continuum = world._continuum
    if continuum is not None:
        if continuum.liquid is not None or continuum.seams:
            return False
        if any(
            not isinstance(s.model, SoftBody) or s.model.fracture is not None
            for s in continuum.surfaces.values()
        ):
            return False
    return True


def energy(world, state, tree=None):
    """Mechanical state energy. External work and dissipation are not subtracted."""
    if not has_energy(world):
        return None
    gravity = np.asarray(world._options.get("gravity", (0, 0, -9.81)))
    total = 0.0
    arm = world._arm
    if arm is not None:
        gravity = arm.gravity
        mass, _, origins, rotations = tree if tree is not None else _tree(world, state)
        centers = origins + (rotations @ arm.com[..., None])[..., 0]
        v = state["arm.v"]
        total += 0.5 * v @ mass @ v - arm.mass @ centers @ gravity
    for i, b in enumerate(world._bodies):
        key = f"body.{i}."
        v = state[key + "velocity"]
        spin = state[key + "rotation"].T @ state[key + "angular_momentum"]
        total += b.mass * (0.5 * (v @ v) - state[key + "position"] @ gravity)
        total += 0.5 * spin @ (spin / b.inertia)
    for f in world._machine.fixtures:
        key = world._names[f]
        offset, rotation = f.transform(state[key + ".q"])
        total += 0.5 * f.inertia * state[key + ".v"] ** 2 - f.mass * (
            (offset + rotation @ f.com) @ gravity
        )
    for p in world._machine.parts:
        displacement = state[world._names[p.joint] + ".q"] - state[world._names[p] + ".rest"]
        total += 0.5 * p.stiffness * displacement**2
    if world._continuum is not None:
        for name, surface in world._continuum.surfaces.items():
            prefix = f"material.{name}."
            solid = copy(surface.model)
            solid.x = state[prefix + "position"]
            solid.v = state[prefix + "velocity"]
            if solid.branches:
                solid.relaxed_strain = state[prefix + "relaxed_strain"]
            total += solid.energy() - solid.mass @ solid.x @ gravity
    return float(total)


def constraint_error(world, state, tree):
    error = 0.0
    for g in world._machine.gears:
        diff = state[f"fixture.{g.driven}.q"] - g.ratio * state[f"fixture.{g.driver}.q"] - g.offset
        error = max(error, abs(diff))
    for c in world._options.get("constraints", ()):
        if isinstance(c, JointCoupling):
            error = max(error, abs(c.row(len(state["arm.q"])) @ state["arm.q"] - c.offset))
        else:
            _, _, origins, rotations = tree
            a = origins[c.first] + rotations[c.first] @ c.a
            b = origins[c.second] + rotations[c.second] @ c.b
            target = c.length if isinstance(c, DistanceClosure) else 0.0
            error = max(error, abs(np.linalg.norm(a - b) - target))
    return float(error)


def _depth(a, b):
    if a.radius is not None and b.radius is not None:
        return a.radius + b.radius - np.linalg.norm(a.position - b.position)
    return max((-gap for _, _, gap in _collision.manifold(a, b, np.zeros(3), 0.0)), default=0.0)


def penetration(world, tree):
    """Recompute rigid gaps at the accepted poses, including unloaded contacts."""
    opts = world._options
    scene = opts.get("scene")
    if not (world._bodies or world._spheres or world._machine.fixtures):
        return None
    if scene is not None and any(not isinstance(s, Fixed) for s in scene.shapes):
        return None
    floor = opts.get("floor", -np.inf)
    bodies = world._bodies
    fixtures = [(i, p) for i, f in enumerate(world._machine.fixtures) for p in f.shapes()]
    probes = []
    for s in world._spheres:
        _, _, origins, rotations = tree
        r = rotations[s.body]
        center = origins[s.body] + r @ s.center
        if isinstance(s, LinkMesh):
            probes.append(s.posed(origins[s.body], r))
        elif s.radius is not None:
            probes.append(Fixed(center, radius=s.radius))
        else:
            probes.append(Fixed(center, half_extents=s.half, rotation=r @ s.rotation))
    peak = 0.0
    for i, shape in enumerate((*bodies, *probes)):
        extent = shape.radius if shape.radius is not None else abs(shape.rotation) @ shape.half
        if np.isfinite(floor) and (
            i < len(bodies) or world._spheres[i - len(bodies)].floor_contact
        ):
            if shape.radius is not None:
                bottom = shape.position[2] - shape.radius
            elif getattr(shape, "capsule", None):
                axis, half, radius = shape.capsule
                bottom = shape.position[2] - abs(axis[2]) * half - radius
            elif getattr(shape, "solid", None) is not None:
                bottom = shape.position[2] + (shape.solid.vertices @ shape.rotation[2]).min()
            else:
                bottom = shape.position[2] - extent[2]
            peak = max(peak, floor - bottom)
        if scene is not None:
            for k in scene.query(shape.position - extent, shape.position + extent):
                peak = max(peak, _depth(scene.shapes[k], shape))
        for _, part in fixtures:
            peak = max(peak, _depth(part, shape))
    for i, j in _collision.overlapping_pairs(
        bodies, np.zeros((len(bodies), 3)), np.zeros(len(bodies))
    ):
        peak = max(peak, _depth(bodies[i], bodies[j]))
    for p in probes:
        for b in bodies:
            peak = max(peak, _depth(b, p))
    pairs = opts.get("link_pairs")
    if pairs is not None:
        for i, j in pairs.indices:
            peak = max(peak, _depth(probes[i], probes[j]))
    if opts.get("fixture_contacts"):
        for k, (i, a) in enumerate(fixtures):
            for j, b in fixtures[:k]:
                if i != j:
                    peak = max(peak, _depth(a, b))
    return float(peak)


def limits(max_penetration, max_constraint_error, max_energy_error, max_contact_error):
    bounds = {
        "max_penetration": max_penetration,
        "constraint_error": max_constraint_error,
        "energy_drift": max_energy_error,
        "contact_error": max_contact_error,
    }
    for key, value in bounds.items():
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value < np.inf
        ):
            raise ValueError(f"Expected a finite nonnegative limit for {key}")
    return {key: v for key, v in bounds.items() if v is not None}


def measure(world, state, before, substeps, stats, bounds):
    tree = _tree(world, state)
    mechanical = energy(world, state, tree)
    drift = (
        None
        if mechanical is None
        else (0.0 if before is None else mechanical - energy(world, before))
    )
    values = {
        "contact_error": None if stats is None else stats.residual,
        "max_penetration": penetration(world, tree),
        "constraint_error": constraint_error(world, state, tree),
        "mechanical_energy": mechanical,
        "energy_drift": drift,
    }
    failures = tuple(
        key
        for key, value in values.items()
        if value is not None
        and (not np.isfinite(value) or (key in bounds and abs(value) > bounds[key]))
    )
    unknown = any(values[k] is None for k in bounds)
    stable = False if failures else None if unknown or not bounds else True
    return Diagnostics(
        world.time,
        substeps,
        0 if stats is None else stats.iterations,
        len(world.contacts),
        **values,
        stable=stable,
        violations=failures,
        warm_starts=0 if stats is None else stats.warm_starts,
        contact_islands=0 if stats is None else stats.contact_islands,
        contact_row_updates=0 if stats is None else stats.contact_row_updates,
    )
