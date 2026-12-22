"""Batched breakable, plastically deforming networks with robot contact."""

from dataclasses import dataclass

import numpy as np

from ._batch_arm import cross, dot, mv
from .contact import _jacobian


@dataclass(frozen=True)
class BondedMaterial:
    """Central-force bonds between equal-mass spherical nodes.

    Stiffness is N/m, damping is N s/m, and both strain limits are engineering
    strain. The tensile break threshold is relative to original length.
    """

    points: object
    bonds: object
    mass: float
    radius: float
    stiffness: float
    damping: float
    contact_stiffness: float
    contact_damping: float
    friction: float = 0.5
    yield_strain: float = np.inf
    break_strain: float = np.inf
    pinned: tuple = ()
    particle_contacts: bool = False

    def bind(self, dt, probes):
        nodes = np.asarray(self.points, dtype=float)
        ids = np.asarray(self.bonds)
        if type(self.particle_contacts) is not bool:
            raise ValueError("Expected a Boolean for particle_contacts")
        if self.particle_contacts and ids.shape == (0,):
            ids = np.empty((0, 2), dtype=int)
        if (
            nodes.ndim != 2
            or nodes.shape[1] != 3
            or not np.isfinite(nodes).all()
            or ids.ndim != 2
            or ids.shape[1] != 2
            or not len(nodes)
            or (not len(ids) and not self.particle_contacts)
            or ids.dtype.kind not in "iu"
            or ids.min(initial=0) < 0
            or ids.max(initial=0) >= len(nodes)
            or len(np.unique(np.sort(ids, axis=1), axis=0)) != len(ids)
            or any(type(i) is not int or not 0 <= i < len(nodes) for i in self.pinned)
        ):
            raise ValueError("Expected finite XYZ nodes and unique bond pairs")
        if (
            not all(
                0 < x < np.inf
                for x in (self.mass, self.radius, self.stiffness, self.contact_stiffness)
            )
            or not all(0 <= x < np.inf for x in (self.damping, self.contact_damping, self.friction))
            or not self.yield_strain > 0
            or not self.break_strain > 0
        ):
            raise ValueError("Invalid material parameters")
        incidence = np.zeros((len(ids), len(nodes)))
        incidence[np.arange(len(ids)), ids[:, 0]] = -1
        incidence[np.arange(len(ids)), ids[:, 1]] = 1
        initial = np.linalg.norm(incidence @ nodes, axis=1)
        if np.any(initial < 1e-10):
            raise ValueError("Coincident bond endpoints")
        degree = abs(incidence).sum(0).max()
        rate = 2 * degree * self.damping + len(probes) * self.contact_damping
        k = 2 * degree * self.stiffness + len(probes) * self.contact_stiffness
        if self.particle_contacts:
            # Conservative graph Laplacian bound for any contact subset.
            k += len(nodes) * self.contact_stiffness
            rate += len(nodes) * self.contact_damping
        if dt * (dt * k + 2 * rate) >= 4 * self.mass:
            raise ValueError("Reduce timestep for material stiffness and damping")
        fixed = np.zeros((len(nodes), 1), bool)
        fixed[list(self.pinned)] = True
        state = {
            "material.position": nodes.copy(),
            "material.velocity": np.zeros_like(nodes),
            "material.force": np.zeros_like(nodes),
            "material.rest_length": initial.copy(),
            "material.intact": np.ones_like(initial),
            "material.loss": np.zeros_like(initial),
            "material.pad_force": np.zeros((len(probes), 3)),
            "material.contact_point": nodes.copy(),
            "material.contact_normal": np.zeros((len(probes), len(nodes), 3)),
            "material.contact_impulse": np.zeros((len(probes), len(nodes), 3)),
            "material.floor_impulse": np.zeros_like(nodes),
        }
        fallback = None
        if self.particle_contacts:
            # Antisymmetric normal even for coincident particle centres.
            index = np.arange(len(nodes))
            fallback = np.sign(index[:, None] - index[None, :])[..., None] * np.array(
                [1.0, 0.0, 0.0]
            )
            state["material.particle_impulse"] = np.zeros_like(nodes)
        return _Network(self, incidence, initial, fixed, fallback), state


@dataclass(frozen=True)
class _Network:
    spec: BondedMaterial
    incidence: object
    initial: object
    fixed: object
    fallback: object

    def on_device(self, array):
        return _Network(
            self.spec,
            array(self.incidence),
            array(self.initial),
            array(self.fixed),
            None if self.fallback is None else array(self.fallback),
        )

    def _particles(self, xp, p, v, active, dt):
        """Equal and opposite normal and Coulomb forces on unbonded pairs."""
        m = self.spec
        delta = p[:, :, None] - p[:, None, :]
        dist = xp.sqrt(dot(delta, delta))
        normal = xp.where(
            (dist > 1e-12)[..., None], delta / xp.clip(dist[..., None], 1e-12, None), self.fallback
        )
        touching = (dist < 2 * m.radius) & (abs(self.fallback[..., 0]) > 0)
        if len(self.initial):
            # The off-diagonal graph Laplacian is -1 for an intact edge.
            laplacian = self.incidence.T @ (active[..., None] * self.incidence)
            touching = touching & (laplacian >= 0)
        rel = v[:, :, None] - v[:, None, :]
        speed = dot(normal, rel)
        pressure = xp.where(
            touching,
            xp.clip(
                m.contact_stiffness * (2 * m.radius - dist) - m.contact_damping * speed, 0.0, None
            ),
            0.0,
        )
        tangent = rel - normal * speed[..., None]
        # Limit total tangential drag by the larger endpoint degree to avoid
        # velocity reversal when several neighbours slip at once.
        degree = touching.sum(-1)
        count = xp.maximum(degree[:, :, None], degree[:, None, :])
        drag = xp.minimum(
            m.friction * pressure / xp.sqrt(dot(tangent, tangent) + 1.0e-24),
            0.5 * m.mass / dt / xp.clip(count, 1, None),
        )
        return (pressure[..., None] * normal - drag[..., None] * tangent).sum(2)

    def advance(self, xp, state, gravity, dt, floor, probes):
        """All inputs carry a leading lane dimension. Return generalized reaction."""
        m = self.spec
        p = state["material.position"]
        v = state["material.velocity"]
        old = state["material.rest_length"]
        delta = self.incidence @ p
        length = xp.sqrt(dot(delta, delta))
        axis = delta / xp.where(length > 1e-12, length, 1.0)[..., None]
        rate = dot(axis, self.incidence @ v)
        # Project elastic extension onto the yield interval. Broken
        # edges stay disconnected, including during later compression.
        extension = length - old
        cap = m.yield_strain * self.initial
        trial = length - xp.maximum(-cap, xp.minimum(extension, cap))
        intact = state["material.intact"]
        active = (intact > 0) & (length < self.initial * (1 + m.break_strain))
        rest = xp.where(active, trial, old)
        elastic = length - rest
        force = xp.where(active, m.stiffness * elastic + m.damping * rate, 0.0)
        loss = 0.5 * m.stiffness * (intact * extension**2 - active * elastic**2)
        loads = state["material.force"] - self.incidence.T @ (force[..., None] * axis)
        extra = {}
        if m.particle_contacts:
            particles = self._particles(xp, p, v, active, dt)
            loads = loads + particles
            extra["material.particle_impulse"] = dt * particles
        reactions, normals, impulses = [], [], []
        joint = 0.0
        for center, linear, angular, speed, spin, radius, mu in probes:
            offset = p - center[:, None]
            dist = xp.sqrt(dot(offset, offset))
            normal = offset / xp.where(dist > 1e-12, dist, 1.0)[..., None]
            depth = radius + m.radius - dist
            rel = v - speed[:, None] - cross(xp, spin[:, None], offset)
            approach = dot(rel, normal)
            compression = xp.clip(
                m.contact_stiffness * depth - m.contact_damping * approach, 0.0, None
            )
            pressure = xp.where(depth > 0, compression, 0.0)
            slip = rel - approach[..., None] * normal
            speed2 = dot(slip, slip)
            drag = xp.clip(
                (m.friction * mu) ** 0.5 * pressure / xp.sqrt(speed2 + 1.0e-24), 0.0, m.mass / dt
            )
            load = pressure[..., None] * normal - drag[..., None] * slip
            loads = loads + load
            reaction = -load.sum(1)
            moment = -cross(xp, offset, load).sum(1)
            joint = (
                joint + mv(linear.swapaxes(-1, -2), reaction) + mv(angular.swapaxes(-1, -2), moment)
            )
            reactions.append(reaction)
            normals.append(normal)
            impulses.append(dt * load)
        velocity = v + dt * (gravity + loads / m.mass)
        before = velocity
        if np.isfinite(floor):
            velocity = velocity + 0.0
            correction = xp.clip((floor + m.radius - p[..., 2]) / dt - velocity[..., 2], 0.0, None)
            velocity[..., 2] += correction
            tangent = velocity[..., :2]
            scale = xp.clip(
                1 - m.friction * correction / xp.sqrt(dot(tangent, tangent) + 1.0e-24), 0.0, 1.0
            )
            velocity[..., :2] = tangent * scale[..., None]
        velocity = xp.where(self.fixed, 0.0, velocity)
        contact = {}
        if reactions:
            contact = {
                "material.pad_force": xp.stack(reactions, 1),
                "material.contact_normal": xp.stack(normals, 1),
                "material.contact_impulse": xp.stack(impulses, 1),
            }
        return joint, {
            **contact,
            **extra,
            "material.position": p + dt * velocity,
            "material.velocity": velocity,
            "material.rest_length": rest,
            "material.intact": intact * active,
            "material.loss": state["material.loss"] + xp.clip(loss, 0.0, None),
            "material.contact_point": p + 0.0,
            "material.floor_impulse": xp.where(self.fixed, 0.0, m.mass * (velocity - before)),
        }


def scalar_probes(world, origins, rotations):
    arm = world._arm
    v = world._extra["arm.v"]
    for pad in world._spheres:
        point = origins[pad.body] + rotations[pad.body] @ pad.center
        J = _jacobian(arm, origins, rotations, pad.body, point)
        A = np.zeros_like(J)
        i = pad.body
        while i:
            j = arm.joint[i]
            if j >= 0 and not arm.slide[j]:
                A[:, j] = rotations[i] @ arm.axis[j]
            i = arm.parent[i]
        yield point[None], J[None], A[None], (J @ v)[None], (A @ v)[None], pad.radius, pad.friction


def batch_probes(s, tree, v):
    for pad, local, _, _ in s.probes:
        point = tree.origins[pad.body] + mv(tree.rotations[pad.body], local)
        linear, angular = tree.jacobian(pad.body, point, s.n)
        yield point, linear, angular, mv(linear, v), mv(angular, v), pad.radius, pad.friction
