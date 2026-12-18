"""Finite-strain tetrahedral solids with lumped mass and explicit integration."""

from dataclasses import dataclass
from functools import cached_property
from itertools import permutations

import numpy as np

from .arm import _array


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


class SoftBody:
    """Tetrahedra indexed into rest positions in metres. Mutable x, v and pin targets."""

    def __init__(self, vertices, cells, material):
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
        self.material = material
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
        wave = np.sqrt((material.bulk + 4 * material.shear / 3) / material.density)
        self.max_dt = 0.2 * altitude / wave
        for item in (self.cells, self.rest, self.mass, self.volume, self.inverse):
            item.flags.writeable = False
        self.x, self.v = x, np.zeros_like(x)
        self.pinned = np.zeros(len(x), bool)
        self.targets = x.copy()
        self.reaction = np.zeros_like(x)

    @classmethod
    def block(cls, size, subdivisions, material, *, origin=(0, 0, 0), split="diagonal"):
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
            return cls(x, np.concatenate(cells), material)
        if split != "diagonal":
            raise ValueError("Expected diagonal or alternating cell split")
        cells = []
        for axes in permutations(range(3)):
            path = np.vstack((np.zeros(3, int), np.eye(3, dtype=int)[list(axes)].cumsum(0)))
            cells.append(np.ravel_multi_index((start[:, None] + path).transpose(2, 0, 1), n + 1))
        return cls(x, np.concatenate(cells), material)

    @cached_property
    def surface(self):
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
        P, energy = self.material._evaluate(F)
        J = np.linalg.det(F)
        sigma = (P @ F.swapaxes(1, 2)) / J[:, None, None]
        mean = np.trace(sigma, axis1=1, axis2=2) / 3
        dev = sigma - mean[:, None, None] * np.eye(3)
        mises = np.sqrt(1.5 * (dev * dev).sum((1, 2)))
        return ElasticFields(J, energy, sigma, mises)

    def gradients(self):
        return _edges(self.x[self.cells]) @ self.inverse

    def internal_forces(self):
        P = self.material.stress(self.gradients())
        loads = -self.volume[:, None, None] * (self.inverse @ P.swapaxes(-2, -1))
        force = np.zeros_like(self.x)
        np.add.at(force, self.cells[:, 1:], loads)
        np.add.at(force, self.cells[:, 0], -loads.sum(1))
        return force

    def energy(self):
        """Total kinetic and elastic energy, excluding external fields."""
        return float(
            self.volume @ self.material.energy(self.gradients())
            + 0.5 * self.mass @ (self.v**2).sum(1)
        )

    def step(self, dt, *, gravity=(0, 0, -9.81), forces=None, floor=-np.inf, friction=0.5):
        """Advance once. Return external impulses from pins and floor in N s."""
        if not 0 < dt <= self.max_dt or not floor < np.inf or not 0 <= friction < np.inf:
            raise ValueError("Invalid floor, friction or timestep above max_dt")
        force = self.internal_forces()
        if forces is not None:
            force += _array(forces, self.rest.shape)
        free = self.v + dt * (_array(gravity, (3,)) + force / self.mass[:, None])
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
        if not np.isfinite(v).all() or not np.isfinite(x).all():
            raise FloatingPointError("Invalid soft body state")
        self.material.stress(_edges(x[self.cells]) @ self.inverse)
        self.reaction[:] = self.mass[:, None] * (v - free)
        self.x[:], self.v[:] = x, v
        return self.reaction.copy()
