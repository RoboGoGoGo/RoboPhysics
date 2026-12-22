"""Free-surface weakly compressible liquid with quadratic APIC grid transfers."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ._backend import njit
from ._math import _add, _cross, _dot, _mv, _scale


@dataclass(frozen=True)
class Boundary:
    """Instantaneous spherical boundary with prescribed rigid motion in world space."""

    center: tuple[float, float, float]
    radius: float
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


@njit(cache=True, inline="always")
def _stencil(position, dx):
    """First grid index (including the halo), weights and offsets on one axis."""
    x = position / dx
    base = int(np.floor(x - 0.5))
    t = x - base
    weights = 0.5 * (1.5 - t) ** 2, 0.75 - (t - 1.0) ** 2, 0.5 * (t - 0.5) ** 2
    offsets = (0 - t) * dx, (1 - t) * dx, (2 - t) * dx
    return base + 1, weights, offsets


@njit(cache=True)
def _scatter(
    grid, x, v, C, J, dx, dt, volume, rho, bulk, viscosity, tensile_limit, offsets, initial
):
    affine = np.empty((3, 3))
    mass = rho * volume
    for p in range(len(x)):
        ix, wx, rx = _stencil(x[p, 0], dx)
        iy, wy, ry = _stencil(x[p, 1], dx)
        iz, wz, rz = _stencil(x[p, 2], dx)
        # Allow limited cohesion during expansion. The default leaves the
        # free surface tensionless. Positive pressure is never capped.
        pressure = max(bulk * (1 / J[p] - 1), -tensile_limit)
        scale = 4 * dt * volume * J[p] / dx**2
        for a in range(3):
            for b in range(3):
                stress = viscosity * (C[p, a, b] + C[p, b, a])
                if a == b:
                    stress -= pressure
                affine[a, b] = mass * C[p, a, b] - scale * stress
        momentum = _scale(v[p], mass)
        if initial is not None:
            # Keep the three columns in registers over the 27-node stencil.
            cx = _scale(C[p, :, 0], mass)
            cy = _scale(C[p, :, 1], mass)
            cz = _scale(C[p, :, 2], mass)
        for i in range(3):
            for j in range(3):
                xy = _add(_scale(affine[:, 0], rx[i]), _scale(affine[:, 1], ry[j]))
                if initial is not None:
                    old_xy = _add(momentum, _add(_scale(cx, rx[i]), _scale(cy, ry[j])))
                for k in range(3):
                    w = wx[i] * wy[j] * wz[k]
                    correction = _add(xy, _scale(affine[:, 2], rz[k]))
                    node = grid[ix + i, iy + j, iz + k]
                    node[3] += w * mass
                    if initial is not None:
                        # Momentum from the old affine field, before pressure,
                        # viscosity, gravity, wall and contact impulses.
                        old = initial[ix + i, iy + j, iz + k]
                        old_momentum = _add(old_xy, _scale(cz, rz[k]))
                        for a in range(3):
                            old[a] += w * old_momentum[a]
                    if offsets is not None:
                        # First moment of the material feeding this node,
                        # relative to the node's own location.
                        offset = offsets[ix + i, iy + j, iz + k]
                        offset[0] -= w * mass * rx[i]
                        offset[1] -= w * mass * ry[j]
                        offset[2] -= w * mass * rz[k]
                    for a in range(3):
                        node[a] += w * (momentum[a] + correction[a])


class _Hulls(NamedTuple):
    parts: np.ndarray  # body -> range of convex components
    bounds: np.ndarray
    faces: np.ndarray  # component -> range of supporting planes
    planes: np.ndarray


def _hulls(bodies, margin):
    """Pack immutable mesh data once per solve, leaving primitives with empty ranges."""
    meshes = [b.solid for b in bodies if getattr(b, "solid", None) is not None]
    parts = np.cumsum(
        [0] + [len(b.solid.bounds) if getattr(b, "solid", None) is not None else 0 for b in bodies]
    )
    if not meshes:
        return _Hulls(parts, np.empty((0, 2, 3)), np.zeros(1, np.int64), np.empty((0, 4)))
    sizes = np.concatenate([np.diff(s.offsets) for s in meshes])
    bounds = np.concatenate([s.bounds for s in meshes])
    planes = np.concatenate([s.planes for s in meshes])
    bounds[:, 0] -= margin
    bounds[:, 1] += margin
    planes[:, 3] += margin
    return _Hulls(parts, bounds, np.cumsum(np.r_[0, sizes]), planes)


@njit(cache=True)
def _hull_face(hulls, b, local):
    # Use the closest face of the deepest containing piece. A node in an
    # overlap sees one boundary, and nodes in open cavities see none.
    best = 0.0
    face = -1
    for part in range(hulls.parts[b], hulls.parts[b + 1]):
        bounds = hulls.bounds[part]
        if not (
            bounds[0, 0] <= local[0] <= bounds[1, 0]
            and bounds[0, 1] <= local[1] <= bounds[1, 1]
            and bounds[0, 2] <= local[2] <= bounds[1, 2]
        ):
            continue
        depth = np.inf
        nearest = -1
        for i in range(hulls.faces[part], hulls.faces[part + 1]):
            plane = hulls.planes[i]
            gap = plane[3] - _dot(plane, local)
            if gap <= best:
                break
            if gap < depth:
                depth, nearest = gap, i
        else:
            best, face = depth, nearest
    return face


class _Solids(NamedTuple):
    centers: np.ndarray
    rotations: np.ndarray
    half: np.ndarray
    radii: np.ndarray
    inv_mass: np.ndarray
    inv_inertia: np.ndarray
    velocity: np.ndarray
    impulses: np.ndarray
    hulls: _Hulls
    mobility: np.ndarray


@njit(cache=True)
def _solid_contact(node, point, solids):
    for b in range(len(solids.centers)):
        center = solids.centers[b]
        r = (point[0] - center[0], point[1] - center[1], point[2] - center[2])
        if solids.radii[b] > 0.0:
            dist2 = _dot(r, r)
            if dist2 >= solids.radii[b] ** 2 or dist2 < 1e-24:
                continue
            d = np.sqrt(dist2)
            normal = (r[0] / d, r[1] / d, r[2] / d)
        elif solids.hulls.parts[b] != solids.hulls.parts[b + 1]:
            R = solids.rotations[b]
            face = _hull_face(solids.hulls, b, _mv(R.T, r))
            if face < 0:
                continue
            normal = _mv(R, solids.hulls.planes[face])
        else:
            R = solids.rotations[b]
            local = _mv(R.T, r)
            gap = np.inf
            face = 0
            for k in range(3):
                clearance = solids.half[b, k] - abs(local[k])
                if clearance < gap:
                    gap = clearance
                    face = k
            if gap <= 0.0:
                continue
            sign = 1.0 if local[face] >= 0 else -1.0
            normal = (sign * R[0, face], sign * R[1, face], sign * R[2, face])
        # Project the relative normal velocity including the lever arm
        # of this grid node. Update the body before the next node sees it.
        v = solids.velocity[b]
        moment = _cross(r, normal)
        speed = _dot(node, normal) - _dot(v, normal) - _dot(v[3:], moment)
        if speed >= 0.0:
            continue
        # A contact on a joint-constrained shape changes every connected
        # part's twist. Use the same mobility for the normal effective mass.
        first = len(solids.centers) - len(solids.mobility) // 6
        if b >= first:
            column = 6 * (b - first)
            direction = (normal[0], normal[1], normal[2], moment[0], moment[1], moment[2])
            inv = 1.0 / node[3]
            for a in range(6):
                for d in range(6):
                    inv += direction[a] * solids.mobility[column + a, column + d] * direction[d]
            impulse = speed / inv
            for a in range(len(solids.mobility)):
                for d in range(6):
                    solids.velocity[first + a // 6, a % 6] += (
                        solids.mobility[a, column + d] * direction[d] * impulse
                    )
            for d in range(6):
                solids.impulses[b, d] += direction[d] * impulse
            for k in range(3):
                node[k] -= normal[k] * impulse / node[3]
            continue
        spin = _mv(solids.inv_inertia[b], moment)
        inverse = 1.0 / node[3] + solids.inv_mass[b] + _dot(moment, spin)
        impulse = speed / inverse
        for k in range(3):
            linear = impulse * normal[k]
            node[k] -= linear / node[3]
            v[k] += linear * solids.inv_mass[b]
            v[k + 3] += impulse * spin[k]
            solids.impulses[b, k] += linear
            solids.impulses[b, k + 3] += impulse * moment[k]


@njit(cache=True)
def _project(grid, dx, dt, gravity, boundaries, mobility, bed_drag, solids):
    # A one-node halo keeps the quadratic basis complete at the tank walls.
    reaction = np.zeros((len(boundaries), 3))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            for k in range(grid.shape[2]):
                if grid[i, j, k, 3] <= 0.0:
                    continue
                node = grid[i, j, k]
                for a in range(3):
                    node[a] = node[a] / node[3] + gravity[a] * dt
                for b in range(len(boundaries)):
                    s = boundaries[b]
                    r = (i - 1) * dx - s[0], (j - 1) * dx - s[1], (k - 1) * dx - s[2]
                    dist2 = _dot(r, r)
                    if dist2 >= s[3] ** 2 or dist2 < 1e-24:
                        continue
                    # Frictionless unilateral contact. Rotation of a sphere
                    # contributes no normal velocity.
                    relative = node[0] - s[4], node[1] - s[5], node[2] - s[6]
                    normal_speed = _dot(relative, r)
                    if normal_speed >= 0:
                        continue
                    # Resolve the normal velocity of the grid node relative to
                    # the moving body. A finite body responds during this pass.
                    denom = dist2
                    if len(mobility):
                        for a in range(3):
                            for d in range(3):
                                denom += node[3] * r[a] * mobility[3 * b + a, 3 * b + d] * r[d]
                    inward = normal_speed / denom
                    for a in range(3):
                        node[a] -= r[a] * inward
                        impulse = node[3] * r[a] * inward
                        reaction[b, a] += impulse
                        for d in range(len(mobility)):
                            boundaries[d // 3, 4 + d % 3] += mobility[d, 3 * b + a] * impulse
                if solids is not None:
                    _solid_contact(node, ((i - 1) * dx, (j - 1) * dx, (k - 1) * dx), solids)
                if k <= 1 and bed_drag:
                    # Integrate du/dt = -C |u| u / dx at bed nodes.
                    speed = np.sqrt(node[0] ** 2 + node[1] ** 2)
                    damping = 1 / (1 + bed_drag * speed * dt / dx)
                    node[0] *= damping
                    node[1] *= damping
                index = i, j, k
                for a in range(3):
                    if index[a] <= 1:
                        node[a] = max(0.0, node[a])
                    elif index[a] >= grid.shape[a] - 2:
                        node[a] = min(0.0, node[a])
    return reaction


@njit(cache=True)
def _subtract_initial(grid, initial, retain):
    # Apply the grid part of the residual before interpolation. The old
    # particle part is added to both velocity and gradient after interpolation.
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            for k in range(grid.shape[2]):
                mass = grid[i, j, k, 3]
                if mass > 0:
                    for a in range(3):
                        grid[i, j, k, a] -= retain * initial[i, j, k, a] / mass


@njit(cache=True)
def _gather(grid, x, J, dx, dt, last_v, last_C, retain, out_x, out_v, out_C, out_J):
    peak = 0.0
    for p in range(len(x)):
        ix, wx, rx = _stencil(x[p, 0], dx)
        iy, wy, ry = _stencil(x[p, 1], dx)
        iz, wz, rz = _stencil(x[p, 2], dx)
        # Keep the velocity and three gradient rows local across the 27
        # nodes. Publish them once so the compiler can use registers.
        velocity = gx = gy = gz = (0.0, 0.0, 0.0)
        scale = 4 / dx**2
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    w = wx[i] * wy[j] * wz[k]
                    r = rx[i], ry[j], rz[k]
                    node = grid[ix + i, iy + j, iz + k]
                    contribution = _scale(node, w)
                    velocity = _add(velocity, contribution)
                    gx = _add(gx, _scale(_scale(r, contribution[0]), scale))
                    gy = _add(gy, _scale(_scale(r, contribution[1]), scale))
                    gz = _add(gz, _scale(_scale(r, contribution[2]), scale))
        vel, grad = out_v[p], out_C[p]
        vel[:] = velocity
        grad[0], grad[1], grad[2] = gx, gy, gz
        if retain:
            for a in range(3):
                vel[a] += retain * last_v[p, a]
                for b in range(3):
                    grad[a, b] += retain * last_C[p, a, b]
        for a in range(3):
            # Quadratic interpolation samples interior nodes even exactly on
            # the wall. Enforce the unilateral condition on material points too.
            bound = (grid.shape[a] - 3) * dx
            predicted = x[p, a] + dt * vel[a]
            if not -0.4 * dx <= predicted <= bound + 0.4 * dx:
                raise FloatingPointError("Excessive wall crossing. Reduce dt")
            out_x[p, a] = min(bound, max(0.0, predicted))
            if predicted != out_x[p, a]:
                vel[a] = 0.0
        divergence = grad[0, 0] + grad[1, 1] + grad[2, 2]
        out_J[p] = J[p] * (1 + dt * divergence)
        if not 0.1 < out_J[p] < 10:
            raise FloatingPointError("Excessive volume change. Reduce dt or increase resolution")
        peak = max(peak, np.sqrt(_dot(vel, vel)))
    return peak


class TimestepError(ValueError):
    """A valid state needs a shorter grid step."""


class Liquid:
    """Equal-mass material points in a rectangular tank with optional bed drag.

    A positive residual_time (seconds) retains motion smoothed by the affine
    particle-grid transfer. Zero uses the original APIC update. This is a
    numerical time scale, independent of material viscosity.
    """

    def __init__(
        self,
        points,
        particle_volume,
        cells,
        dx,
        *,
        density=1000.0,
        sound_speed=10.0,
        viscosity=1e-6,
        bed_drag=0.0,
        tensile_limit=0.0,
        mesh_margin=None,
        residual_time=0.0,
    ):
        if (
            len(cells) != 3
            or not all(isinstance(n, int) and n >= 3 for n in cells)
            or not np.isfinite([particle_volume, dx, density, sound_speed, viscosity]).all()
            or min(particle_volume, dx, density, sound_speed) <= 0
            or viscosity < 0
            or not np.isfinite(bed_drag)
            or bed_drag < 0
        ):
            raise ValueError("Invalid tank or material properties")
        # The contact band covers half a grid cell by default to sample
        # thin walls and seams. Dry contacts always use the original mesh.
        self.mesh_margin = dx / 2 if mesh_margin is None else float(mesh_margin)
        if not 0 <= self.mesh_margin < np.inf:
            raise ValueError("Expected a finite nonnegative mesh margin")
        if not 0 <= tensile_limit < np.inf:
            raise ValueError("Expected a finite nonnegative tensile limit in Pa")
        if not 0 <= residual_time < np.inf:
            raise ValueError("Expected a finite nonnegative residual time in seconds")
        self.residual_time = float(residual_time)
        self.tensile_limit = float(tensile_limit)
        self.dx = dx
        self.bed_drag = bed_drag
        self.extent = np.array(cells) * dx
        self._grid = np.zeros(tuple(n + 3 for n in cells) + (4,))
        self.volume, self.density = particle_volume, density
        self.sound_speed, self.viscosity = sound_speed, viscosity
        self.x = np.array(points, dtype=float, order="C", copy=True)
        if self.x.ndim != 2 or self.x.shape[1] != 3 or not len(self.x):
            raise ValueError("Expected nonempty [points, 3] positions")
        self.v = np.zeros_like(self.x)
        self.gradient = np.zeros((len(self.x), 3, 3))
        self.ratio = np.ones(len(self.x))
        self._buffers = tuple(np.empty_like(a) for a in self._state())
        self._initial = None
        self._storage = None
        self.body_impulses = np.zeros((0, 6))
        self.boundary_impulses = np.zeros((0, 3))
        self._validate()

    def emit(self, points, velocity=(0.0, 0.0, 0.0)):
        """Add equal-volume particles between CPU steps. Return the new index slice.

        Points are local to the tank. Supply one velocity or one per point.
        Reacquire array views after emission. The emitter supplies the added
        mass and momentum. Fluid already in the tank is left unchanged.
        """
        self._validate()
        points = np.asarray(points, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or velocity.shape not in ((3,), points.shape)
            or not np.isfinite(points).all()
            or not np.isfinite(velocity).all()
            or (points < 0).any()
            or (points > self.extent).any()
        ):
            raise ValueError("Expected finite positions in the tank and matching velocities")
        start = len(self.x)
        end = start + len(points)
        if (
            self._storage is None
            or len(self._storage[0][0]) < end
            or any(
                a.base is not buf for a, buf in zip(self._state(), self._storage[0], strict=True)
            )
        ):
            capacity = max(32, 2 * start, end)
            arrays = tuple(np.empty((capacity, *a.shape[1:])) for a in self._state())
            for dest, src in zip(arrays, self._state(), strict=True):
                dest[:start] = src
            self._storage = (arrays, tuple(np.empty_like(a) for a in arrays))
        arrays, buffers = self._storage
        self.x, self.v, self.gradient, self.ratio = (a[:end] for a in arrays)
        self._buffers = tuple(a[:end] for a in buffers)
        added = slice(start, end)
        self.x[added] = points
        self.v[added] = velocity
        self.gradient[added] = 0
        self.ratio[added] = 1
        return added

    def _state(self):
        return self.x, self.v, self.gradient, self.ratio

    def _validate(self):
        for a, b in zip(self._state(), self._buffers, strict=True):
            if a.shape != b.shape or a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError("Invalid particle state")
        if np.any(self.x < 0) or np.any(self.x > self.extent) or np.any(self.ratio <= 0):
            raise ValueError("Invalid particle position or volume")

    @property
    def mass(self):
        return self.density * self.volume * len(self.x)

    def step(self, dt, *, gravity=(0.0, 0.0, -9.81), boundaries=()):
        """Advance one step and return the reaction impulse on each boundary."""
        return self._advance(dt, gravity, boundaries, np.empty((0, 0)))

    def _advance(self, dt, gravity, boundaries, mobility, solids=None, membrane=None):
        self._validate()
        g = np.asarray(gravity, dtype=float)
        if not np.isfinite(dt) or dt <= 0 or g.shape != (3,) or not np.isfinite(g).all():
            raise ValueError("Invalid timestep or gravity")
        data = np.empty((len(boundaries), 7))
        peak = np.linalg.norm(self.v, axis=1).max()
        surfaces = (
            [] if membrane is None else membrane if isinstance(membrane, list) else [membrane]
        )
        for surface in surfaces:
            speed = np.linalg.norm(surface.velocity, axis=1).max()
            if not np.isfinite(speed) or not np.isfinite(surface.x).all():
                raise ValueError("Invalid membrane state")
            peak = max(peak, speed)
        if solids is not None and len(solids.radii):
            reach = np.maximum(solids.radii, np.linalg.norm(solids.half, axis=1))
            if len(solids.hulls.planes):
                reach[np.diff(solids.hulls.parts) > 0] += np.sqrt(3) * self.mesh_margin
            speeds = np.linalg.norm(solids.velocity[:, :3], axis=1) + reach * np.linalg.norm(
                solids.velocity[:, 3:], axis=1
            )
            if not np.isfinite(speeds).all():
                raise ValueError("Invalid rigid motion")
            peak = max(peak, speeds.max())
        for i, b in enumerate(boundaries):
            if len(b.center) != 3 or len(b.velocity) != 3:
                raise ValueError("Expected three-component center and velocity")
            data[i] = (*b.center, b.radius, *b.velocity)
            if not np.isfinite(data[i]).all() or b.radius <= 0:
                raise ValueError("Invalid spherical boundary")
            peak = max(peak, np.linalg.norm(b.velocity))
        if (
            dt * (self.sound_speed + peak + dt * np.linalg.norm(g)) > 0.4 * self.dx
            or dt * self.viscosity > 0.08 * self.dx**2
        ):
            raise TimestepError("Acoustic or viscous timestep limit exceeded")
        self._grid.fill(0.0)
        offsets = None
        if any(surface.thickness is not None for surface in surfaces):
            offsets = np.zeros((*self._grid.shape[:3], 3))
        retain = np.exp(-dt / self.residual_time) if self.residual_time else 0.0
        initial = None
        if retain:
            if self._initial is None:
                self._initial = np.empty((*self._grid.shape[:3], 3))
            initial = self._initial
            initial.fill(0)
        _scatter(
            self._grid,
            *self._state(),
            self.dx,
            dt,
            self.volume,
            self.density,
            self.density * self.sound_speed**2,
            self.density * self.viscosity,
            self.tensile_limit,
            offsets,
            initial,
        )
        reaction = _project(self._grid, self.dx, dt, g, data, mobility, self.bed_drag, solids)
        if offsets is not None:
            from ._wet_sheet import project

            for surface in surfaces:
                if surface.thickness is not None:
                    project(self._grid, self.dx, surface, offsets)
        if retain:
            _subtract_initial(self._grid, initial, retain)
        for surface in surfaces:
            if surface.thickness is not None:
                continue
            from ._wet_elastic import project_solid

            project_solid(
                self._grid,
                self.dx,
                dt,
                self.volume,
                self.sound_speed,
                self.x,
                self.v,
                retain,
                surface,
            )
        peak = _gather(
            self._grid,
            self.x,
            self.ratio,
            self.dx,
            dt,
            self.v,
            self.gradient,
            retain,
            *self._buffers,
        )
        if dt * (self.sound_speed + peak) > 0.4 * self.dx:
            raise FloatingPointError("Flow accelerated beyond stability limit. Reduce dt")
        if solids is None and membrane is None:
            self._commit(reaction, np.empty((0, 6)))
        return reaction

    def _commit(self, reaction, impulses):
        # The rigid solver defers publication until its contact solve succeeds.
        for dest, src in zip(self._state(), self._buffers, strict=True):
            dest[:] = src
        self.boundary_impulses = reaction.copy()
        self.body_impulses = impulses
