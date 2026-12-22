"""Batched quadratic APIC free surfaces on independent dense CUDA grids."""

import numpy as np
import torch
import triton
import triton.language as tl

from ._cuda_batch import Batch
from .arm import _array
from .liquid import Liquid


@triton.jit
def _weight(q):
    a = tl.abs(q)
    return tl.where(a < 0.5, 0.75 - q * q, 0.5 * (1.5 - a) * (1.5 - a))


@triton.jit
def _transfer(
    Cell,
    Grid,
    Momentum,
    Affine,
    Velocity,
    Gradient,
    Spacing,
    n,
    PARTICLES: tl.constexpr,
    NX: tl.constexpr,
    NY: tl.constexpr,
    NZ: tl.constexpr,
    SCATTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One warp per particle. Its 27 active lanes cover the quadratic
    # stencil. Both passes use exactly the same grid addresses and weights.
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = p < n
    u = tl.load(Cell + 3 * p, live, 0.0)
    v = tl.load(Cell + 3 * p + 1, live, 0.0)
    w = tl.load(Cell + 3 * p + 2, live, 0.0)
    ix = tl.maximum(-1, tl.minimum(NX - 4, tl.floor(u - 0.5).to(tl.int32)))
    iy = tl.maximum(-1, tl.minimum(NY - 4, tl.floor(v - 0.5).to(tl.int32)))
    iz = tl.maximum(-1, tl.minimum(NZ - 4, tl.floor(w - 0.5).to(tl.int32)))
    k = tl.arange(0, 32)
    active = live[:, None] & (k[None, :] < 27)
    x = ix[:, None] + (k // 9)[None, :]
    y = iy[:, None] + (k // 3 % 3)[None, :]
    z = iz[:, None] + (k % 3)[None, :]
    rx = x - u[:, None]
    ry = y - v[:, None]
    rz = z - w[:, None]
    dx = tl.load(Spacing)
    weight = _weight(rx) * _weight(ry) * _weight(rz)
    grid = (((p // PARTICLES)[:, None] * NX + x + 1) * NY + y + 1) * NZ + z + 1
    if SCATTER:
        tl.atomic_add(Grid + 4 * grid + 3, weight * tl.load(Spacing + 1), active, sem="relaxed")
        for a in tl.static_range(3):
            base = tl.load(Momentum + 3 * p + a, live, 0.0)
            ax = tl.load(Affine + 9 * p + 3 * a, live, 0.0)
            ay = tl.load(Affine + 9 * p + 3 * a + 1, live, 0.0)
            az = tl.load(Affine + 9 * p + 3 * a + 2, live, 0.0)
            value = base[:, None] + dx * (ax[:, None] * rx + ay[:, None] * ry + az[:, None] * rz)
            tl.atomic_add(Grid + 4 * grid + a, value * weight, active, sem="relaxed")
    else:
        for a in tl.static_range(3):
            value = weight * tl.load(Grid + 3 * grid + a, active, 0.0)
            tl.store(Velocity + 3 * p + a, tl.sum(value, 1), live)
            tl.store(Gradient + 9 * p + 3 * a, tl.sum(value * rx, 1) * 4 / dx, live)
            tl.store(Gradient + 9 * p + 3 * a + 1, tl.sum(value * ry, 1) * 4 / dx, live)
            tl.store(Gradient + 9 * p + 3 * a + 2, tl.sum(value * rz, 1) * 4 / dx, live)


class CudaLiquid(Batch):
    """Replicate a CPU Liquid state. Grids share size and material, not particles."""

    def __init__(
        self, water, worlds, dt, *, gravity=(0, 0, -9.81), precision="float32", device="cuda"
    ):
        if not isinstance(water, Liquid):
            raise ValueError("Expected a Liquid")
        water._validate()
        super().__init__(worlds, dt, precision, device)
        self.dx = water.dx
        self.sound_speed = water.sound_speed
        if dt * self.sound_speed > 0.4 * self.dx or dt * water.viscosity > 0.08 * self.dx**2:
            raise ValueError("Acoustic or viscous timestep limit exceeded")
        self.gravity = self._repeat(_array(gravity, (3,)))
        self.drag = water.bed_drag
        self.viscosity = water.density * water.viscosity
        self.volume = water.volume
        self.mass = water.density * water.volume
        self.bulk = water.density * water.sound_speed**2
        self.tension = water.tensile_limit
        self.retain = float(np.exp(-dt / water.residual_time)) if water.residual_time else 0.0
        self.x, self.v, self.gradient, self.ratio = [self._repeat(a) for a in water._state()]
        self._state = [self.x, self.v, self.gradient, self.ratio]
        self.extent = self._tensor(water.extent)
        shape = water._grid.shape[:3]
        self._shape = shape
        self._spacing = self._tensor([self.dx, self.mass])
        self._identity = torch.eye(3, dtype=self.dtype, device=device)
        self._nodes = int(np.prod(shape))
        axes = torch.tensor(np.indices(shape).reshape(3, -1).T, device=device)
        self._low = axes <= 1
        self._high = axes >= torch.tensor(shape, device=device) - 2

        self._remember()

    def _advance(self):
        dx, dt = self.dx, self.dt
        x, v, C, J = self._state
        invalid = (~torch.isfinite(x) | (x < 0) | (x > self.extent)).any((1, 2)) | (J <= 0).any(1)
        peak = torch.linalg.vector_norm(v, dim=2).amax(1)
        peak = peak + dt * torch.linalg.vector_norm(self.gravity, dim=1)
        invalid |= dt * (self.sound_speed + peak) > 0.4 * dx
        # Bound indices even in invalid lanes before any indexed memory access.
        cell = torch.minimum(x.nan_to_num().clamp_min(0), self.extent) / dx
        pressure = (self.bulk * (1 / J - 1)).clamp_min(-self.tension)
        stress = (
            self.viscosity * (C + C.transpose(-1, -2)) - self._identity * pressure[:, :, None, None]
        )
        affine = self.mass * C - (4 * dt * self.volume / dx**2) * J[:, :, None, None] * stress
        momentum = self.mass * v
        grid = x.new_zeros((self.worlds, self._nodes, 4))
        particles = x.shape[1]
        n = self.worlds * particles
        launch = _transfer[(triton.cdiv(n, 8),)]
        vel = torch.empty_like(v)
        grad = torch.empty_like(C)
        launch(
            cell,
            grid,
            momentum,
            affine,
            vel,
            grad,
            self._spacing,
            n,
            particles,
            *self._shape,
            True,
            8,
            num_warps=8,
        )
        u = (
            grid[:, :, :3] / grid[:, :, 3:].clamp_min(torch.finfo(self.dtype).tiny)
            + dt * self.gravity[:, None]
        )
        if self.drag:
            damping = 1 + (self.drag * dt / dx) * torch.linalg.vector_norm(u[:, :, :2], dim=-1)
            u = torch.cat(
                (u[:, :, :2] / torch.where(self._low[:, 2], damping, 1.0)[:, :, None], u[:, :, 2:]),
                2,
            )
        u = torch.where(self._low, u.clamp_min(0), torch.where(self._high, u.clamp_max(0), u))
        if self.retain:
            # A second affine scatter supplies the unforced reference grid.
            initial = torch.zeros_like(grid)
            launch(
                cell,
                initial,
                momentum,
                self.mass * C,
                vel,
                grad,
                self._spacing,
                n,
                particles,
                *self._shape,
                True,
                8,
                num_warps=8,
            )
            mass = initial[:, :, 3:].clamp_min(torch.finfo(self.dtype).tiny)
            u = u - self.retain * initial[:, :, :3] / mass
        launch(
            cell,
            u.contiguous(),
            momentum,
            affine,
            vel,
            grad,
            self._spacing,
            n,
            particles,
            *self._shape,
            False,
            8,
            num_warps=8,
        )
        if self.retain:
            vel = vel + self.retain * v
            grad = grad + self.retain * C
        ratio = J * (1 + dt * grad.diagonal(dim1=-2, dim2=-1).sum(2))
        predicted = x + dt * vel
        bounded = torch.minimum(predicted.clamp_min(0), self.extent)
        vel = torch.where(predicted == bounded, vel, 0.0)
        invalid |= (abs(predicted - bounded) > 0.4 * dx).any((1, 2))
        invalid |= ((ratio <= 0.1) | (ratio >= 10)).any(1)
        invalid |= dt * (self.sound_speed + torch.linalg.vector_norm(vel, dim=2).amax(1)) > 0.4 * dx
        self._publish(invalid, bounded, vel, grad, ratio)
