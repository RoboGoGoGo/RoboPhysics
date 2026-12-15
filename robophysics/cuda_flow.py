"""Optional GPU-resident periodic flow with a fused D3Q19 collision and stream."""

import numpy as np
import torch
import triton
import triton.language as tl

from .flow import _C, Fluid, _load

_LATTICE = tuple(tuple(map(int, row)) for row in _C)
# Each axis has 19 signed offsets in {-1,0,1}. Encode them as two-bit
# constants to let the compiler eliminate zeros and simplify the shifts.
_OFFSETS = tuple(
    sum((c + 1) << (2 * a) for a, c in enumerate(axis)) for axis in zip(*_LATTICE, strict=True)
)
_BLOCK = 128


@triton.jit
def _advance(
    f,
    out,
    kick,
    bad,
    omega,
    NX: tl.constexpr,
    NY: tl.constexpr,
    NZ: tl.constexpr,
    CX: tl.constexpr,
    CY: tl.constexpr,
    CZ: tl.constexpr,
    FORCED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n: tl.constexpr = NX * NY * NZ
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    i, j, k = idx // (NY * NZ), idx // NZ % NY, idx % NZ
    zero = tl.full((BLOCK,), 0.0, f.dtype.element_ty)
    rho = zero
    px = zero
    py = zero
    pz = zero
    for a in tl.static_range(19):
        p = tl.load(f + a * n + idx, mask, other=0.0)
        rho += p
        px += (((CX >> (2 * a)) & 3) - 1) * p
        py += (((CY >> (2 * a)) & 3) - 1) * p
        pz += (((CZ >> (2 * a)) & 3) - 1) * p
    rho = tl.where(mask, rho, 1.0)
    u, v, w = px / rho, py / rho, pz / rho
    before = 1.0 - 1.5 * (u * u + v * v + w * w)
    if FORCED:
        du = tl.load(kick + idx, mask, other=0.0) / rho
        dv = tl.load(kick + n + idx, mask, other=0.0) / rho
        dw = tl.load(kick + 2 * n + idx, mask, other=0.0) / rho
        after = 1.0 - 1.5 * ((u + du) * (u + du) + (v + dv) * (v + dv) + (w + dw) * (w + dw))
    invalid = rho <= 0.0
    relaxation = tl.load(omega)
    for a in tl.static_range(19):
        x = ((CX >> (2 * a)) & 3) - 1
        y = ((CY >> (2 * a)) & 3) - 1
        z = ((CZ >> (2 * a)) & 3) - 1
        weight = rho / (
            3 if (x * x + y * y + z * z) == 0 else (18 if (x * x + y * y + z * z) == 1 else 36)
        )
        cu = 3 * (x * u + y * v + z * w)
        eq = weight * (before + cu + 0.5 * cu * cu)
        if FORCED:
            cv = cu + 3 * (x * du + y * dv + z * dw)
            goal = weight * (after + cv + 0.5 * cv * cv)
        else:
            goal = eq
        p = tl.load(f + a * n + idx, mask, other=0.0)
        value = goal + (1.0 - relaxation) * (p - eq)
        invalid = invalid | ~((value >= 0.0) & (value < float("inf")))
        dest = ((i + x + NX) % NX * NY + (j + y + NY) % NY) * NZ + (k + z + NZ) % NZ
        tl.store(out + a * n + dest, value, mask)
    tl.store(bad + tl.program_id(0), tl.max((mask & invalid).to(tl.int32), 0))


class CudaFluid(Fluid):
    """Periodic flow using Triton on NVIDIA CUDA. Host-facing inputs and outputs use SI."""

    def __init__(
        self,
        shape,
        dx,
        dt,
        density,
        viscosity,
        velocity=(0, 0, 0),
        drag=1.0,
        *,
        precision="float64",
        device="cuda",
    ):
        if precision not in ("float32", "float64"):
            raise ValueError("Expected float32 or float64")
        if torch.device(device).type != "cuda":
            raise ValueError("Expected a CUDA device")
        u = self._configure(shape, dx, dt, density, viscosity, velocity, drag)
        n = int(np.prod(self.shape))
        if n * 19 >= 2**31:
            raise ValueError("Grid exceeds 32-bit population indexing")
        dtype = getattr(torch, precision)
        self._f = torch.empty((19, n), device=device, dtype=dtype)
        self._out = torch.empty_like(self._f)
        self._kick = self._f.new_zeros((3, n))
        self._omega = self._f.new_tensor(self.relaxation)
        if not 0 < self._omega.item() < 2:
            raise ValueError("Viscosity outside representable range for this precision")
        self._bad = torch.empty(triton.cdiv(n, _BLOCK), device=device, dtype=torch.int32)
        v = torch.tensor(u.copy().reshape(-1, 3), device=device, dtype=dtype)
        base = 1 - 1.5 * (v * v).sum(1)
        for a, (x, y, z) in enumerate(_LATTICE):
            cu = 3 * (x * v[:, 0] + y * v[:, 1] + z * v[:, 2])
            self._f[a] = (base + cu + 0.5 * cu * cu) / (3, 18, 36)[x * x + y * y + z * z]

    def fields(self):
        f = self._f.cpu().numpy().T.reshape(*self.shape, 19)
        rho = f.sum(axis=-1, dtype=float)
        return rho * self.density, (f @ _C) * (self.unit_speed / rho[..., None])

    def step(self):
        self._step(False)

    def _step(self, forced):
        # Do not publish a failed step. The error reduction is also a synchronization point.
        with torch.cuda.device(self._f.device):
            _advance[(len(self._bad),)](
                self._f,
                self._out,
                self._kick,
                self._bad,
                self._omega,
                *self.shape,
                *_OFFSETS,
                forced,
                _BLOCK,
            )
            if self._bad.any().item():
                raise FloatingPointError(
                    "Unstable fluid populations. Reduce velocity or refine the grid"
                )
        self._f, self._out = self._out, self._f

    def exchange(self, centers, speed, normals, area, material, dt, gravity):
        """Only transfer the sheet stencil across the host/device boundary."""
        stencil = list(self._stencil(centers, dt))
        flat = np.stack([np.ravel_multi_index(ids, self.shape) for ids, _ in stencil])
        cells, inverse = np.unique(flat.ravel(), return_inverse=True)
        inverse = inverse.reshape(flat.shape)
        indices = torch.as_tensor(cells, device=self._f.device, dtype=torch.long)
        f = self._f.index_select(1, indices)
        # Keep sparse interpolation and deterministic scatter in double precision.
        local = f.cpu().numpy().T
        velocities = (local @ _C) * (self.unit_speed / local.sum(axis=1, dtype=float)[:, None])
        flow = np.zeros_like(centers)
        for ids, (_, weight) in zip(inverse, stencil, strict=True):
            flow += weight * velocities[ids]
        impulse, buoyancy = _load(
            flow - speed, normals, area, self.density, material, dt, gravity, self.drag
        )
        kick = np.zeros((len(cells), 3))
        for ids, (_, weight) in zip(inverse, stencil, strict=True):
            np.add.at(kick, ids, -weight * impulse / (self.unit_speed * self.unit_mass))
        self._kick.zero_()
        self._kick.index_copy_(1, indices, self._f.new_tensor(kick.T.copy()))
        self._step(True)
        return impulse + buoyancy
