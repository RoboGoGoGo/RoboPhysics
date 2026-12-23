"""Small multi-body worlds with sphere pairs, spin, dry friction and a plane."""

import numpy as np
import torch
import triton
import triton.language as tl

from ._cuda_batch import Batch
from .arm import _array
from .cuda_rigid import _relative, _triplet, _update


@triton.jit
def _pairs(
    V,
    W,
    Im,
    Ii,
    Rows,
    Imp,
    A,
    B,
    Counts,
    n,
    iterations,
    COUNT: tl.constexpr,
    CONTACTS: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if WIDE:
        lane = lane.to(tl.int64)
    live = lane < n
    if CONTACTS:
        limit = CONTACTS
    else:
        limit = tl.max(tl.load(Counts + lane, live, 0), 0)
    for _ in range(iterations):
        for k in range(limit):
            idx = k * n + lane
            row = idx * 13
            kn = tl.load(Rows + row + 9, live, 0.0)
            active = live & (kn > 0)
            if CONTACTS:
                i = lane * COUNT + tl.load(A + k)
                j = lane * COUNT + tl.load(B + k)
            else:
                i = lane * COUNT + tl.load(A + idx, live, 0)
                j = lane * COUNT + tl.load(B + idx, live, 0)
            mi = tl.load(Im + i, active, 0.0)
            mj = tl.load(Im + j, active, 0.0)
            ii = tl.load(Ii + i, active, 0.0)
            ij = tl.load(Ii + j, active, 0.0)
            vi = _triplet(V, 3 * i, active)
            vj = _triplet(V, 3 * j, active)
            wi = _triplet(W, 3 * i, active)
            wj = _triplet(W, 3 * j, active)
            ri = _triplet(Rows, row, active)
            rj = _triplet(Rows, row + 3, active)
            nx, ny, nz = _triplet(Rows, row + 6, active)
            kt = tl.load(Rows + row + 10, active, 1.0)
            target = tl.load(Rows + row + 11, active, 0.0)
            mu = tl.load(Rows + row + 12, active, 0.0)
            oldx, oldy, oldz = _triplet(Imp, 3 * idx, active)
            # Each lever is parallel to the normal. A normal impulse
            # therefore leaves tangential velocity unchanged.
            zero = nx * 0.0
            u = _relative(vi, wi, ri, (zero, zero, zero))
            x, y, z = _relative(vj, wj, rj, u)
            vn = x * nx + y * ny + z * nz
            old = oldx * nx + oldy * ny + oldz * nz
            pn = tl.maximum(0.0, old + (target - vn) / tl.where(active, kn, 1.0))
            tx = oldx - old * nx - (x - vn * nx) / kt
            ty = oldy - old * ny - (y - vn * ny) / kt
            tz = oldz - old * nz - (z - vn * nz) / kt
            factor = tl.minimum(
                1.0, mu * pn / tl.maximum(1e-30, tl.sqrt(tx * tx + ty * ty + tz * tz))
            )
            impulse = (pn * nx + factor * tx, pn * ny + factor * ty, pn * nz + factor * tz)
            dx, dy, dz = impulse[0] - oldx, impulse[1] - oldy, impulse[2] - oldz
            vi, wi = _update(vi, wi, ri, (-dx, -dy, -dz), mi, ii, ii, ii)
            vj, wj = _update(vj, wj, rj, (dx, dy, dz), mj, ij, ij, ij)
            for d in tl.static_range(3):
                tl.store(Imp + 3 * idx + d, impulse[d], active)
                tl.store(V + 3 * i + d, vi[d], active)
                tl.store(V + 3 * j + d, vj[d], active)
                tl.store(W + 3 * i + d, wi[d], active)
                tl.store(W + 3 * j + d, wj[d], active)


class CudaSpheres(Batch):
    """Replicate a list of spherical Body objects across independent CUDA worlds."""

    def __init__(
        self,
        bodies,
        worlds,
        dt,
        *,
        gravity=(0, 0, -9.81),
        floor=-np.inf,
        floor_friction=0.5,
        iterations=32,
        pair_capacity=None,
        precision="float32",
        device="cuda",
    ):
        bodies = tuple(bodies)
        if (
            (pair_capacity is not None and (type(pair_capacity) is not int or pair_capacity < 1))
            or not bodies
            or any(b.radius is None for b in bodies)
            or len(set(map(id, bodies))) != len(bodies)
            or not floor < np.inf
            or not 0 <= floor_friction < np.inf
            or type(iterations) is not int
            or iterations < 1
        ):
            raise ValueError("Expected distinct spheres and valid contact settings")
        super().__init__(worlds, dt, precision, device)
        self.floor, self.iterations = float(floor), iterations
        self.gravity = self._repeat(_array(gravity, (3,)))
        self.position, self.velocity, self.angular_momentum, self.rotation = [
            self._repeat(np.stack([getattr(b, field) for b in bodies]))
            for field in ("position", "velocity", "angular_momentum", "rotation")
        ]
        self.force = torch.zeros_like(self.velocity)
        self.torque = torch.zeros_like(self.velocity)
        # Slot zero is the fixed plane. Each pair impulse acts on its second index.
        self._im = self._repeat([0.0] + [1 / b.mass for b in bodies])
        self._ii = self._repeat([0.0] + [1 / b.inertia[0] for b in bodies])
        radii = np.array([0.0] + [b.radius for b in bodies], dtype=float)
        self._r = self._tensor(radii)
        mu = self._tensor([floor_friction] + [b.friction for b in bodies])
        n = len(bodies)
        self._grid = None
        if pair_capacity is None:
            self._i, self._j = torch.triu_indices(n + 1, n + 1, offset=1, device=device)
            # Round the contact distance once. A spurious positive gap
            # becomes a velocity error proportional to 1/dt at first touch.
            a, b = np.triu_indices(n + 1, k=1)
            self._distance = self._tensor(radii[a] + radii[b])
            self._mu = torch.sqrt(mu[self._i] * mu[self._j])
            slots = len(self._i)
        else:
            from ._sphere_grid import SphereGrid

            self._grid = SphereGrid(n, pair_capacity, float(radii.max()), self.device)
            self._r64 = torch.as_tensor(radii, device=self.device)
            self._friction = mu
            self._lanes = torch.arange(worlds, device=self.device)[:, None]
            slots = pair_capacity + (n if np.isfinite(floor) else 0)
            self.candidate_count = torch.zeros(worlds, dtype=torch.long, device=self.device)
            self._diagnostics.append(self.candidate_count)
            self.pair_indices = torch.zeros(
                (worlds, slots, 2), dtype=torch.long, device=self.device
            )
        self._up = self._tensor([0.0, 0.0, 1.0])
        self._zero = torch.zeros_like(self.velocity[:, :1])
        self.impulse = self.position.new_zeros((worlds, slots, 3))
        self._state = [
            self.position,
            self.velocity,
            self.angular_momentum,
            self.rotation,
            self.impulse,
        ]

        if self._grid is not None:
            self._state.append(self.pair_indices)
        self._remember(self.force, self.torque)

    def _advance(self):
        dt = self.dt
        pos = torch.cat((self._zero, self.position), 1)
        v = torch.cat(
            (
                self._zero,
                self.velocity + dt * (self.gravity[:, None] + self.force * self._im[:, 1:, None]),
            ),
            1,
        )
        w = torch.cat(
            (self._zero, (self.angular_momentum + dt * self.torque) * self._ii[:, 1:, None]), 1
        )
        if self._grid is None:
            i, j = self._i, self._j
            lanes = slice(None)
            distance, mu = self._distance, self._mu
            valid = True
            counts = i
            contacts = len(i)
        else:
            grid = self._grid
            i, j, total = grid.pairs(self.position, v[:, 1:], dt)
            self.candidate_count.copy_(total)
            valid = grid.slots < total[:, None]
            if np.isfinite(self.floor):
                plane_ids = (grid.indices + 1).expand(self.worlds, -1)
                i = torch.cat((torch.zeros_like(plane_ids), i), 1)
                j = torch.cat((plane_ids, j), 1)
                valid = torch.cat((plane_ids > 0, valid), 1)
            lanes = self._lanes
            distance = (self._r64[i] + self._r64[j]).to(self.dtype)
            mu = torch.sqrt(self._friction[i] * self._friction[j])
            contacts = 0
        delta = pos[lanes, j] - pos[lanes, i]
        length = torch.linalg.vector_norm(delta, dim=2)
        plane = i == 0
        bad = ((length < 1e-14) & ~plane & valid).any(1)
        normal = torch.where(
            plane[..., None], self._up, delta / length.clamp_min(1e-14)[:, :, None]
        )
        gap = torch.where(plane, pos[lanes, j, 2] - self.floor, length) - distance
        speed = ((v[lanes, j] - v[lanes, i]) * normal).sum(-1)
        active = ((gap <= 1e-7) | (gap + dt * speed <= 0)) & valid
        offset = torch.where(plane, 0.0, 0.5 * gap)
        ri = (self._r[i] + offset)[:, :, None] * normal
        rj = -(self._r[j] + offset)[:, :, None] * normal
        kn = self._im[lanes, i] + self._im[lanes, j]
        kt = 2 * (
            kn + self._ii[lanes, i] * ri.square().sum(-1) + self._ii[lanes, j] * rj.square().sum(-1)
        )
        target = torch.where(gap > 0, -gap, 0.2 * (-gap - 1e-7).clamp_min(0)) / dt
        params = torch.stack((kn * active, kt, target, mu.expand_as(kn)), 2)
        rows = torch.cat((ri, rj, normal, params), 2)
        extra = ()
        if self._grid is not None:
            bad |= total > grid.capacity
            # Restore the dense solver's pair order and skip inactive slots.
            count = v.shape[1]
            keys, order = torch.where(active, i * count + j, count**2).sort(1)
            keys = torch.where(keys < count**2, keys, 0)
            pairs = torch.stack((keys // count, keys % count), -1)
            extra = (pairs,)
            i, j = pairs.permute(2, 1, 0).contiguous()
            counts = active.sum(1)
            rows = rows[lanes, order]
        rows = rows.transpose(0, 1).contiguous()
        impulse = rows.new_zeros((*rows.shape[:2], 3))
        _pairs[(triton.cdiv(self.worlds, 128),)](
            v,
            w,
            self._im,
            self._ii,
            rows,
            impulse,
            i,
            j,
            counts,
            self.worlds,
            self.iterations,
            COUNT=v.shape[1],
            CONTACTS=contacts,
            WIDE=rows.numel() + 13 * 128 >= 2**31,
            BLOCK=128,
        )
        v, w = v[:, 1:], w[:, 1:]
        angle = dt * torch.linalg.vector_norm(w, dim=2, keepdim=True)
        axis = w * dt / angle.clamp_min(1e-30)
        R = self.rotation.transpose(-1, -2)
        # Compute the six independent Gram matrix entries directly.
        lengths = (R.square().sum(-1) - 1).abs()
        dots = (R * R.roll(1, -2)).sum(-1).abs()
        frame_error = torch.maximum(lengths, dots).amax(-1)
        orientation = (torch.linalg.cross(R[:, :, 0], R[:, :, 1]) * R[:, :, 2]).sum(-1)
        bad |= ((frame_error > 1e-4) | (orientation < 0)).any(1)
        turn = torch.linalg.cross(axis[:, :, None, :], R)
        R = (
            R
            + angle.sin()[..., None] * turn
            + (1 - angle.cos())[..., None] * torch.linalg.cross(axis[:, :, None, :], turn)
        )
        # Keep orientation orthonormal after many float32 steps.
        x = torch.nn.functional.normalize(R[:, :, 0], dim=-1)
        z = torch.nn.functional.normalize(torch.linalg.cross(x, R[:, :, 1]), dim=-1)
        rot = torch.stack((x, torch.linalg.cross(z, x), z), -1)
        self._publish(
            bad,
            self.position + dt * v,
            v,
            w / self._ii[:, 1:, None],
            rot,
            impulse.transpose(0, 1),
            *extra,
        )
