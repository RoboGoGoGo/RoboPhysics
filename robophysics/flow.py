"""Prescribed currents and a periodic D3Q19 lattice Boltzmann fluid."""

from itertools import product

import numpy as np

from ._backend import njit, prange

# Rest, axis and face-diagonal lattice velocities.
_C = np.array([c for c in product((-1, 0, 1), repeat=3) if sum(map(abs, c)) < 3])
_W = np.array([1 / 3, 1 / 18, 1 / 36])[np.abs(_C).sum(axis=1)]


def _load(relative, normals, area, density, material, dt, gravity, drag):
    # Quadratic normal drag. Implicit scalar damping bounds the velocity
    # change even for a thin, low mass sheet submerged in dense fluid.
    speed = (relative * normals).sum(axis=1)
    scale = 0.5 * drag * density * np.abs(speed) * dt
    pressure = scale * speed / (1 + scale / material.areal_mass)
    impulse = (area * pressure)[:, None] * normals
    buoyancy = -(area * density * material.thickness * dt)[:, None] * gravity
    return impulse, buoyancy


class Current:
    """Uniform medium below a fixed horizontal level. Vacuum above the level."""

    def __init__(self, density, velocity=(0, 0, 0), level=np.inf, drag=1.0):
        self.velocity = np.array(velocity, dtype=float)
        if (
            self.velocity.shape != (3,)
            or not np.isfinite(self.velocity).all()
            or not np.isfinite([density, drag]).all()
            or density <= 0
            or drag < 0
            or not level > -np.inf
        ):
            raise ValueError("Invalid current")
        self.density, self.level, self.drag = density, level, drag

    def exchange(self, centers, speed, normals, area, material, dt, gravity):
        density = np.where(centers[:, 2] <= self.level, self.density, 0.0)
        drag, lift = _load(
            self.velocity - speed, normals, area, density, material, dt, gravity, self.drag
        )
        return drag + lift


@njit(cache=True, parallel=True)
def _advance(f, out, relaxation, kick):
    nx, ny, nz, _ = f.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                rho = px = py = pz = 0.0
                for a in range(19):
                    val = f[i, j, k, a]
                    rho += val
                    px += val * _C[a, 0]
                    py += val * _C[a, 1]
                    pz += val * _C[a, 2]
                u, v, w = px / rho, py / rho, pz / rho
                du = kick[i, j, k, 0] / rho
                dv = kick[i, j, k, 1] / rho
                dw = kick[i, j, k, 2] / rho
                # Exact difference of equilibria gives a local momentum kick.
                before = 1 - 1.5 * (u * u + v * v + w * w)
                after = 1 - 1.5 * ((u + du) ** 2 + (v + dv) ** 2 + (w + dw) ** 2)
                for a in range(19):
                    x, y, z = _C[a]
                    cu = 3 * (x * u + y * v + z * w)
                    cv = cu + 3 * (x * du + y * dv + z * dw)
                    eq = _W[a] * rho * (before + cu + 0.5 * cu * cu)
                    shifted = _W[a] * rho * (after + cv + 0.5 * cv * cv)
                    val = shifted + (1 - relaxation) * (f[i, j, k, a] - eq)
                    out[(np.int64(i) + x + nx) % nx, (j + y + ny) % ny, (k + z + nz) % nz, a] = val


class Fluid:
    """Single-phase low Mach flow on a periodic grid, indexed in x,y,z order."""

    def __init__(self, shape, dx, dt, density, viscosity, velocity=(0, 0, 0), drag=1.0):
        u = self._configure(shape, dx, dt, density, viscosity, velocity, drag)
        cu = 3 * (u @ _C.T)
        self._f = _W * (1 + cu + 0.5 * cu**2 - 1.5 * (u * u).sum(axis=-1, keepdims=True))
        self._out = np.empty_like(self._f)
        self._kick = np.zeros_like(u, order="C")

    def _configure(self, shape, dx, dt, density, viscosity, velocity, drag):
        if (
            len(shape) != 3
            or not all(isinstance(n, int) and n >= 3 for n in shape)
            or not np.isfinite([dx, dt, density, viscosity, drag]).all()
            or min(dx, dt, density, viscosity) <= 0
            or drag < 0
        ):
            raise ValueError("Invalid grid or fluid properties")
        self.shape = tuple(shape)
        self.dx, self.dt, self.density, self.drag = dx, dt, density, drag
        self.relaxation = 1 / (0.5 + 3 * viscosity * dt / dx**2)
        if not 0 < self.relaxation < 2:
            raise ValueError("Viscosity outside representable range")
        self.unit_speed = dx / dt
        self.unit_mass = dx**3 * density
        u = np.broadcast_to(np.asarray(velocity, dtype=float) / self.unit_speed, self.shape + (3,))
        if not np.isfinite(u).all() or np.linalg.norm(u, axis=-1).max() > 0.1:
            raise ValueError("Choose dt so that speed * dt / dx <= 0.1")
        return u

    def fields(self):
        """Density in kg/m^3 and velocity in m/s at each cell center."""
        rho = self._f.sum(axis=-1)
        return self.density * rho, (self._f @ _C) * (self.unit_speed / rho[..., None])

    def step(self):
        self._kick.fill(0)
        self._step()

    def _step(self):
        _advance(self._f, self._out, self.relaxation, self._kick)
        if not np.isfinite(self._out).all() or self._out.min() < 0:
            raise FloatingPointError(
                "Unstable fluid populations. Reduce velocity or refine the grid"
            )
        self._f, self._out = self._out, self._f

    def _stencil(self, centers, dt):
        if dt != self.dt:
            raise ValueError("Sheet and grid must use the same dt")
        cell = centers / self.dx - 0.5
        lower = np.floor(cell).astype(np.int64)
        frac = cell - lower
        for corner in product((0, 1), repeat=3):
            index = tuple(((lower + corner) % self.shape).T)
            weight = np.prod(np.where(corner, frac, 1 - frac), axis=1)[:, None]
            yield index, weight

    def exchange(self, centers, speed, normals, area, material, dt, gravity):
        """Sample cell-centered flow and spread equal and opposite drag impulses."""
        stencil = list(self._stencil(centers, dt))
        flow = np.zeros_like(centers)
        for index, weight in stencil:
            f = self._f[index]
            flow += weight * (f @ _C) * (self.unit_speed / f.sum(axis=1, keepdims=True))
        impulse, buoyancy = _load(
            flow - speed, normals, area, self.density, material, dt, gravity, self.drag
        )
        self._kick.fill(0)
        for index, weight in stencil:
            np.add.at(self._kick, index, -weight * impulse / (self.unit_speed * self.unit_mass))
        self._step()
        # Hydrostatic buoyancy is an external load. Only drag drives grid motion.
        return impulse + buoyancy
