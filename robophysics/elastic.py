"""Finite-strain tetrahedral solids with lumped mass and explicit integration."""

from dataclasses import dataclass
from functools import cached_property
from itertools import permutations

import numpy as np

from ._backend import njit
from .arm import _array
from .viscoelastic import Maxwell, _green, _held_stress, _relax, _transient


@dataclass(frozen=True)
class Elastic:
    """Density in kg/m³, small-strain shear and bulk moduli in Pa.

    The rubber law uses a Gent limit on the isochoric first invariant
    minus three. Infinity gives compressible neo-Hookean elasticity.
    Blatz-Ko foam has fixed small-strain Poisson ratio 0.25.
    """

    density: float
    shear: float
    bulk: float
    limit: float = np.inf
    foam: bool = False

    def __post_init__(self):
        if (
            not all(0 < x < np.inf for x in (self.density, self.shear, self.bulk))
            or not self.limit > 0
            or self.foam
            and (self.bulk != 5 * self.shear / 3 or self.limit != np.inf)
        ):
            raise ValueError("Invalid material parameters")

    @property
    def young(self):
        """Tangent Young's modulus about the undeformed state, in Pa."""
        return 9 * self.bulk * self.shear / (3 * self.bulk + self.shear)

    @property
    def poisson(self):
        """Small-strain Poisson ratio."""
        return (3 * self.bulk - 2 * self.shear) / (2 * (3 * self.bulk + self.shear))

    @classmethod
    def blatz_ko(cls, density, shear):
        return cls(density, shear, 5 * shear / 3, foam=True)

    def stress(self, gradient):
        """First Piola stress in Pa at one or more deformation gradients."""
        return self._evaluate(gradient)[0]

    def energy(self, gradient):
        """Stored energy per reference volume in J/m³."""
        return self._evaluate(gradient)[1]

    def _evaluate(self, gradient):
        F = np.asarray(gradient, dtype=float)
        if F.shape[-2:] != (3, 3) or not np.isfinite(F).all():
            raise ValueError("Expected finite 3 by 3 deformation gradients")
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            stress, energy, valid = _response(F, self, np)
        if not valid.all() or not np.isfinite(stress).all() or not np.isfinite(energy).all():
            raise FloatingPointError("Inverted element or extension limit exceeded")
        return stress, energy


def _response(F, material, xp):
    # Shared NumPy/CUDA law. Cofactors avoid a batched matrix inversion.
    cross = np.cross if xp is np else xp.linalg.cross
    a, b, c = F[..., 0, :], F[..., 1, :], F[..., 2, :]
    cof = xp.stack((cross(b, c), cross(c, a), cross(a, b)), -2)
    J = (a * cof[..., 0, :]).sum(-1)
    valid = J > 1e-8
    inv_t = cof / J[..., None, None]
    mu = material.shear
    if material.foam:
        energy = 0.5 * mu * ((inv_t * inv_t).sum((-2, -1)) + 2 * J - 5)
        P = mu * (cof - inv_t @ inv_t.swapaxes(-2, -1) @ inv_t)
    else:
        scale = J ** (-2 / 3)
        invariant = (F * F).sum((-2, -1)) * scale
        strain = invariant - 3
        factor = mu * scale
        if material.limit == np.inf:
            energy = 0.5 * mu * strain
        else:
            fraction = strain / material.limit
            valid = valid & (fraction < 1)
            factor = factor / (1 - fraction)
            energy = -0.5 * mu * material.limit * xp.log1p(-fraction)
        energy = energy + 0.5 * material.bulk * (J - 1) ** 2
        pressure = material.bulk * (J - 1) * J - factor * invariant / (3 * scale)
        P = factor[..., None, None] * F + pressure[..., None, None] * inv_t
    return P, energy, valid


@dataclass(frozen=True)
class ElasticFields:
    """One row per tetrahedron, evaluated in the current configuration."""

    volume_ratio: np.ndarray
    energy_density: np.ndarray  # Stored J per reference m³
    cauchy: np.ndarray  # True stress in Pa, shape (elements,3,3)
    von_mises: np.ndarray  # Equivalent stress in Pa


def _edges(points):
    return (points[..., 1:, :] - points[..., :1, :]).swapaxes(-2, -1)


@dataclass(frozen=True)
class Plane:
    """Translating platen at a step's start. Normal points into the allowed half-space."""

    point: tuple[float, float, float]
    normal: tuple[float, float, float]
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    friction: float = 0.5

    def __post_init__(self):
        for name in ("point", "normal", "velocity"):
            object.__setattr__(self, name, tuple(_array(getattr(self, name), (3,))))
        if not 0 <= self.friction < np.inf or abs(np.linalg.norm(self.normal) - 1) > 1.0e-9:
            raise ValueError("Expected nonnegative friction and a unit normal")


@njit(cache=True)
def _resolve_planes(initial, x, pinned, point, normal, motion, friction, corrections):
    # Multipliers are displacements, converted to impulses using nodal mass.
    for j in range(len(point)):
        n = normal[j]
        for i in range(len(x)):
            if pinned[i]:
                continue
            old = corrections[j, i]
            gap, previous = 0.0, 0.0
            for k in range(3):
                gap += (x[i, k] - point[j, k] - motion[j, k]) * n[k]
                previous += old[k] * n[k]
            load = max(0.0, previous - gap)
            if previous == 0 and load == 0:
                continue
            # Trial displacement to stick to the moving tool.
            slip = old - (x[i] - initial[i] - motion[j])
            slip -= n * np.dot(slip, n)
            gain = min(1.0, friction[j] * load / max(1.0e-30, np.sqrt(np.dot(slip, slip))))
            for k in range(3):
                new = load * n[k] + gain * slip[k]
                x[i, k] += new - old[k]
                old[k] = new


class SoftBody:
    """Tetrahedra indexed into rest positions in metres. Mutable x, v and pin targets.

    Optional Maxwell branches maintain their own relaxed strain per element.
    The supplied elastic material describes the fully relaxed response.
    """

    def __init__(self, vertices, cells, material, *, branches=()):
        x = np.array(vertices, dtype=float, copy=True)
        t = np.asarray(cells)
        if (
            not isinstance(material, Elastic)
            or x.ndim != 2
            or x.shape[1] != 3
            or not np.isfinite(x).all()
            or t.ndim != 2
            or t.shape[1] != 4
            or len(t) == 0
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() >= len(x)
            or len(np.unique(t)) != len(x)
            or len(np.unique(np.sort(t, axis=1), axis=0)) != len(t)
        ):
            raise ValueError(
                "Expected indexed tetrahedra with distinct cells and no unused vertices"
            )
        self.fracture = None
        self.material = material
        self.branches = tuple(branches)
        if not all(isinstance(branch, Maxwell) for branch in self.branches):
            raise ValueError("Expected Maxwell branches")
        self.relaxed_strain = np.zeros((len(self.branches), len(t), 3, 3))
        self.dissipated = 0.0
        self.cells = t.astype(np.int64)
        self.rest = x.copy()
        D = _edges(x[self.cells])
        self.volume = abs(np.linalg.det(D)) / 6
        if not np.all(self.volume > 1e-18):
            raise ValueError("Degenerate rest tetrahedron")
        self.inverse = np.linalg.inv(D)
        self.mass = np.zeros(len(x))
        np.add.at(self.mass, self.cells, material.density * self.volume[:, None] / 4)
        gradients = np.concatenate((-self.inverse.sum(1, keepdims=True), self.inverse), 1)
        altitude = 1 / np.linalg.norm(gradients, axis=-1).max()
        # Use the fastest (instantaneous) wave speed even during a long hold.
        shear = material.shear + sum(b.shear for b in self.branches)
        bulk = material.bulk + sum(b.bulk for b in self.branches)
        wave = np.sqrt((bulk + 4 * shear / 3) / material.density)
        self.max_dt = 0.2 * altitude / wave
        for item in (self.cells, self.rest, self.mass, self.volume, self.inverse):
            item.flags.writeable = False
        self.x, self.v = x, np.zeros_like(x)
        self.pinned = np.zeros(len(x), bool)
        self.targets = x.copy()
        self.reaction = np.zeros_like(x)
        self.liquid_impulses = np.zeros_like(x)
        self.plane_impulses = np.empty((0, 3))

    @classmethod
    def block(
        cls, size, subdivisions, material, *, origin=(0, 0, 0), split="diagonal", branches=()
    ):
        """Split each cell into six diagonal or five alternating tetrahedra.

        Alternating cells use the same global parity on every shared face.
        Even subdivision counts preserve reflection symmetry on that axis.
        """
        size = _array(size, (3,))
        n = np.asarray(subdivisions)
        if n.shape != (3,) or n.dtype.kind not in "iu" or np.any(n < 1) or np.any(size <= 0):
            raise ValueError("Invalid block size or subdivision counts")
        n = n.astype(np.int64)
        x = np.indices(n + 1).reshape(3, -1).T * (size / n) + _array(origin, (3,))
        start = np.indices(n).reshape(3, -1).T
        if split == "alternating":
            corner = np.indices((2, 2, 2)).reshape(3, -1).T
            indices = np.ravel_multi_index((start[:, None] + corner).transpose(2, 0, 1), n + 1)
            cells = []
            for parity in (0, 1):
                # A central tetrahedron joins the even global vertices.
                # The four others join each odd vertex to its three neighbors.
                even = corner.sum(1) % 2 == parity
                odd = np.flatnonzero(~even)
                pattern = np.vstack((np.flatnonzero(even), odd[:, None] ^ [0, 1, 2, 4]))
                cube = indices[start.sum(1) % 2 == parity]
                cells.append(cube[:, pattern].reshape(-1, 4))
            return cls(x, np.concatenate(cells), material, branches=branches)
        if split != "diagonal":
            raise ValueError("Expected diagonal or alternating cell split")
        cells = []
        for axes in permutations(range(3)):
            path = np.vstack((np.zeros(3, int), np.eye(3, dtype=int)[list(axes)].cumsum(0)))
            cells.append(np.ravel_multi_index((start[:, None] + path).transpose(2, 0, 1), n + 1))
        return cls(x, np.concatenate(cells), material, branches=branches)

    def equilibrate(self):
        """Initialize a long-held deformation and reset the material loss counter."""
        F = self.gradients()
        self.material.stress(F)
        self.relaxed_strain[:] = _green(F, np.eye(3))
        self.dissipated = 0.0

    def _evaluate(self, F):
        stress, energy = self.material._evaluate(F)
        if self.branches:
            extra, stored = _transient(F, self.branches, self.relaxed_strain, np.eye(3))
            stress = stress + extra
            energy = energy + stored
            if not np.isfinite(stress).all() or not np.isfinite(energy).all():
                raise FloatingPointError("Invalid viscoelastic state")
        return stress, energy

    def with_fracture(self, tensile_strength):
        """Copy into a brittle model with a strength in Pa per shared triangle.

        Each tetrahedron has its own four nodes. fracture.source maps them
        to the original mesh. Copies initially share motion across intact faces.
        """
        from ._fracture import split_body

        return split_body(self, tensile_strength)

    @property
    def surface(self):
        """The exterior and both sides of broken interfaces."""
        if self.fracture is not None:
            return self.fracture.surface(self._boundary)
        return self._boundary

    @cached_property
    def _boundary(self):
        """Outward boundary triangles and their incident tetrahedron indices."""
        faces = self.cells[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
        _, first, count = np.unique(
            np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
        )
        if np.any(count > 2):
            raise ValueError("Non-manifold tetrahedral face")
        keep = first[count == 1]
        owner = keep // 4
        faces = faces[keep]
        a, b, c = self.rest[faces].transpose(1, 0, 2)
        inside = self.rest[self.cells[owner, keep % 4]]
        backwards = (np.cross(b - a, c - a) * (inside - a)).sum(1) > 0
        faces[backwards] = faces[backwards, ::-1]
        faces.flags.writeable = owner.flags.writeable = False
        return faces, owner

    def fields(self):
        """True stress, volume change and stored energy density per element."""
        F = self.gradients()
        P, energy = self._evaluate(F)
        J = np.linalg.det(F)
        sigma = (P @ F.swapaxes(1, 2)) / J[:, None, None]
        mean = np.trace(sigma, axis1=1, axis2=2) / 3
        dev = sigma - mean[:, None, None] * np.eye(3)
        mises = np.sqrt(1.5 * (dev * dev).sum((1, 2)))
        return ElasticFields(J, energy, sigma, mises)

    def gradients(self):
        return _edges(self.x[self.cells]) @ self.inverse

    def internal_forces(self):
        return self._forces(self.gradients())

    def _forces(self, F):
        P, _ = self._evaluate(F)
        return self._assemble(P)

    def _assemble(self, P):
        loads = -self.volume[:, None, None] * (self.inverse @ P.swapaxes(-2, -1))
        force = np.zeros_like(self.x)
        np.add.at(force, self.cells[:, 1:], loads)
        np.add.at(force, self.cells[:, 0], -loads.sum(1))
        return force

    def energy(self):
        """Total kinetic and elastic energy, excluding external fields."""
        _, stored = self._evaluate(self.gradients())
        return float(self.volume @ stored + 0.5 * self.mass @ (self.v**2).sum(1))

    def _history_update(self, F, next_F, dt):
        history, loss = _relax(F, next_F, self.branches, self.relaxed_strain, np.eye(3), dt, np)
        total = self.dissipated + float(self.volume @ loss)
        if not np.isfinite(total) or not np.isfinite(history).all():
            raise FloatingPointError("Invalid material history")
        self.relaxed_strain[:] = history
        self.dissipated = total

    def hold(self, duration, *, gravity=(0, 0, -9.81), forces=None):
        """Relax a stationary, fully prescribed deformation for any positive duration.

        Every node must be pinned at its current position with zero velocity.
        No free dynamics are skipped. Return the integrated support impulse
        per node in N s, including constant external loads.
        """
        if (
            not 0 < duration < np.inf
            or not self.pinned.all()
            or not np.array_equal(self.x, self.targets)
            or self.v.any()
        ):
            raise ValueError("A hold requires a positive duration and all nodes fixed at rest")
        F = self.gradients()
        mean = self.material.stress(F)
        if self.branches:
            mean += _held_stress(F, self.branches, self.relaxed_strain, np.eye(3), duration)
        load = self._assemble(mean) + self.mass[:, None] * _array(gravity, (3,))
        if forces is not None:
            load += _array(forces, self.rest.shape)
        impulse = -duration * load
        if not np.isfinite(impulse).all():
            raise FloatingPointError("Invalid support impulse")
        if self.fracture is not None:
            traction = self.fracture.failure(self, self.x, F)
        if self.branches:
            self._history_update(F, F, duration)
        if self.fracture is not None:
            self.fracture.traction[:] = traction
            self.fracture.intact[:] *= traction < self.fracture.strength
        self.plane_impulses = np.empty((0, 3))
        self.liquid_impulses.fill(0)
        self.reaction[:] = impulse
        return impulse.copy()

    def step(
        self,
        dt,
        *,
        gravity=(0, 0, -9.81),
        forces=None,
        floor=-np.inf,
        friction=0.5,
        planes=(),
        iterations=12,
        liquid=None,
        tank_origin=(0.0, 0.0, 0.0),
        _constraints=None,
    ):
        """Advance once. Return support and dry contact impulses per node in N s.

        Optional Plane objects apply unilateral contact and Coulomb friction.
        plane_impulses holds the reaction on each, followed by the optional
        floor. Driven nodes override plane contact. An optional particle
        liquid advances once. liquid_impulses records its load on each node,
        including pinned nodes. Place water outside the solid at reset.
        """
        from ._wet_sheet import integrate

        stage = self._stages(
            dt,
            gravity=gravity,
            forces=forces,
            floor=floor,
            iterations=iterations,
            liquid=liquid,
            tank_origin=tank_origin,
            _constraints=_constraints,
            friction=friction,
            planes=planes,
        )
        integrate([stage], dt, gravity, liquid, tank_origin, _constraints, iterations)
        return self.reaction.copy()

    def _stages(
        self,
        dt,
        *,
        gravity,
        iterations,
        liquid,
        tank_origin,
        _constraints,
        forces=None,
        floor=-np.inf,
        friction=0.5,
        planes=(),
    ):
        # Stage the optional wet boundary, then yield after each dry projection.
        if (
            not 0 < dt <= self.max_dt
            or not floor < np.inf
            or not 0 <= friction < np.inf
            or type(iterations) is not int
            or iterations < 1
        ):
            raise ValueError("Invalid contact settings or timestep above max_dt")
        planes = tuple(planes)
        if not all(isinstance(p, Plane) for p in planes):
            raise ValueError("Expected Plane boundaries")
        F = self.gradients()
        force = self._forces(F)
        if forces is not None:
            force += _array(forces, self.rest.shape)
        g = _array(gravity, (3,))
        free = self.v + dt * (g + force / self.mass[:, None])
        if liquid is not None:
            from ._wet_sheet import Surface

            velocity = free.copy()
            ids = self.pinned
            velocity[ids] = (self.targets[ids] - self.x[ids]) / dt
            wet = np.zeros_like(self.x)
            yield Surface(
                self.x - _array(tank_origin, (3,)),
                self.surface[0],
                velocity,
                np.where(ids, 0.0, 1 / self.mass),
                None,
                wet,
            )
            # Include the fluid load even on driven vertices. Their supports
            # supply the opposite impulse when imposing the prescribed motion.
            free += wet / self.mass[:, None]
        if not planes and _constraints is None and self.fracture is None:
            # Retain the floor-only integrator and the same arithmetic as CUDA.
            v = free.copy()
            if np.isfinite(floor):
                change = np.maximum((floor - self.x[:, 2]) / dt - v[:, 2], 0)
                v[:, 2] += change
                speed = np.linalg.norm(v[:, :2], axis=1)
                v[:, :2] *= np.maximum(0, 1 - friction * change / np.maximum(speed, 1e-30))[:, None]
            ids = self.pinned
            v[ids] = (self.targets[ids] - self.x[ids]) / dt
            x = self.x + dt * v
            x[ids] = self.targets[ids]
            plane_impulses = np.empty((0, 3))
            if np.isfinite(floor):
                plane_impulses = -(self.mass[~ids] @ (v - free)[~ids])[None]
        else:
            x, plane_impulses = yield from self._resolve(
                dt, free, planes, floor, friction, iterations, _constraints
            )
            v = (x - self.x) / dt
        if not np.isfinite(v).all() or not np.isfinite(x).all():
            raise FloatingPointError("Invalid soft body state")
        next_F = _edges(x[self.cells]) @ self.inverse
        self.material.stress(next_F)
        if self.fracture is not None:
            traction = self.fracture.failure(self, x, next_F)
        if self.branches:
            self._history_update(F, next_F, dt)
        if self.fracture is not None:
            self.fracture.traction[:] = traction
            self.fracture.intact[:] *= traction < self.fracture.strength
        if liquid is not None:
            self.liquid_impulses[:] = wet
        else:
            self.liquid_impulses.fill(0)
        self.plane_impulses = plane_impulses
        self.reaction[:] = self.mass[:, None] * (v - free)
        self.x[:], self.v[:] = x, v

    def _resolve(self, dt, free, planes, floor, friction, iterations, constraints):
        x = self.x + dt * free
        x[self.pinned] = self.targets[self.pinned]
        if not np.isfinite(x).all():
            raise FloatingPointError("Invalid soft body state")
        tie = None if self.fracture is None else self.fracture.constraints(self)
        if tie is not None:
            tie(x)
        if constraints is not None:
            w = np.where(self.pinned, 0.0, 1 / self.mass)
            constraints.prepare_surface(self.x, self.surface[0], x, w)
            yield x, w
        if np.isfinite(floor):
            planes += (Plane((0, 0, floor), (0, 0, 1), friction=friction),)
        if planes:
            points = np.array([p.point for p in planes])
            normals = np.array([p.normal for p in planes])
            motion = np.array([p.velocity for p in planes]) * dt
            mu = np.array([p.friction for p in planes], dtype=float)
            corrections = np.zeros((len(planes), *x.shape))
        for _ in range(
            iterations if constraints is not None or tie is not None or len(planes) > 1 else 1
        ):
            if constraints is not None:
                constraints.solve(x)
            if planes:
                _resolve_planes(self.x, x, self.pinned, points, normals, motion, mu, corrections)
            if tie is not None:
                tie(x)
            yield None
        if tie is not None:
            tie(x)
        impulses = (
            -np.einsum("i,pij->pj", self.mass, corrections) / dt if planes else np.empty((0, 3))
        )
        return x, impulses
