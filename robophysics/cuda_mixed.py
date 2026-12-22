"""Batched breakable particles coupled to a tetrahedral solid on CUDA."""

import numpy as np
import torch
import triton
import triton.language as tl

from .cuda_elastic import CudaElastic
from .elastic import SoftBody
from .world import World


@triton.jit
def _project(
    D, Ids, C, W, N, Gap, Inv, Order, Count, Lam, B, R, V, mu, iterations, BLOCK: tl.constexpr
):
    # One thread per world. Sweep the candidate list in CPU order so rows
    # sharing a particle or mesh vertex observe the preceding correction.
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(Count + lane, lane < B, 0)
    width = tl.max(count, 0)
    for step in range(iterations * width):
        slot = step % width
        live = slot < count
        index = tl.load(Order + lane * R + slot, live, 0)
        row = lane * R + index
        dx = tl.load(D + lane * V * 3, lane < B, 0.0) * 0.0
        dy = dx
        dz = dx
        for k in tl.static_range(4):
            off = 3 * (lane * V + tl.load(Ids + 4 * index + k, live, 0))
            coeff = tl.load(C + 4 * row + k, live, 0.0)
            dx += coeff * tl.load(D + off, live, 0.0)
            dy += coeff * tl.load(D + off + 1, live, 0.0)
            dz += coeff * tl.load(D + off + 2, live, 0.0)
        nx = tl.load(N + 3 * row, live, 0.0)
        ny = tl.load(N + 3 * row + 1, live, 0.0)
        nz = tl.load(N + 3 * row + 2, live, 0.0)
        lx = tl.load(Lam + 3 * row, live, 0.0)
        ly = tl.load(Lam + 3 * row + 1, live, 0.0)
        lz = tl.load(Lam + 3 * row + 2, live, 0.0)
        old = nx * lx + ny * ly + nz * lz
        vn = nx * dx + ny * dy + nz * dz
        inv = tl.load(Inv + row, live, 1.0)
        pn = tl.maximum(0.0, old - (tl.load(Gap + row, live, 0.0) + vn) / inv)
        tx = lx - nx * old - (dx - nx * vn) / (2 * inv)
        ty = ly - ny * old - (dy - ny * vn) / (2 * inv)
        tz = lz - nz * old - (dz - nz * vn) / (2 * inv)
        scale = tl.minimum(1.0, mu * pn / tl.maximum(1e-30, tl.sqrt(tx * tx + ty * ty + tz * tz)))
        ax = nx * pn + tx * scale
        ay = ny * pn + ty * scale
        az = nz * pn + tz * scale
        tl.store(Lam + 3 * row, ax, live)
        tl.store(Lam + 3 * row + 1, ay, live)
        tl.store(Lam + 3 * row + 2, az, live)
        for k in tl.static_range(4):
            off = 3 * (lane * V + tl.load(Ids + 4 * index + k, live, 0))
            factor = tl.load(W + 4 * row + k, live, 0.0)
            tl.store(D + off, tl.load(D + off, live, 0.0) + factor * (ax - lx), live)
            tl.store(D + off + 1, tl.load(D + off + 1, live, 0.0) + factor * (ay - ly), live)
            tl.store(D + off + 2, tl.load(D + off + 2, live, 0.0) + factor * (az - lz), live)


def _dot(a, b):
    return (a * b).sum(-1)


def _closest(tri, p, eye):
    """Clamped barycentric projection, including triangle edge regions."""
    a, b, c = tri.unbind(-2)
    e, f = b - a, c - a
    n = torch.linalg.cross(e, f)
    det = _dot(n, n).clamp_min(1e-26)
    u = _dot(torch.linalg.cross(p - a, f), n) / det
    v = _dot(torch.linalg.cross(e, p - a), n) / det
    plane = torch.stack((1 - u - v, u, v), -1)
    edges = tri.roll(-1, -2) - tri
    d = p.unsqueeze(-2) - tri
    t = (_dot(d, edges) / _dot(edges, edges).clamp_min(1e-26)).clamp(0, 1)
    residual = d - t[..., None] * edges
    nearest = _dot(residual, residual).argmin(-1)
    edge = eye[nearest]
    part = edge * t
    weights = edge - part + part.roll(1, -1)
    return torch.where((plane >= 0).all(-1, keepdim=True), plane, weights)


class CudaMixed(CudaElastic):
    """Independent lanes copied from one CPU World with nodes and one solid."""

    def __init__(self, world, worlds, *, precision="float64", device="cuda"):
        if not isinstance(world, World) or world._network is None or world._continuum is None:
            raise ValueError("Expected a World with a bonded network and a soft solid")
        m = world._continuum
        if (
            len(m.surfaces) != 1
            or m.liquid is not None
            or world._arm is not None
            or world._machine.parts
            or m.seams
            or world._options.keys() - {"gravity", "iterations"}
        ):
            raise ValueError("Expected one solid and particles with gravity and iterations only")
        surface = next(iter(m.surfaces.values()))
        body = surface.model
        if not isinstance(body, SoftBody):
            raise ValueError("Expected a tetrahedral solid")
        super().__init__(
            body,
            worlds,
            world.dt,
            gravity=world._options.get("gravity", (0, 0, -9.81)),
            device=device,
            precision=precision,
        )
        self.forces.copy_(self._repeat(surface.force))
        self.iterations = world._options.get("iterations", 64)
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("Expected positive iteration count")
        self.network = world._network.on_device(
            lambda x: self._tensor(x).bool() if x.dtype == bool else self._tensor(x)
        )
        self.nodes = {
            k: self._repeat(v) for k, v in world._extra.items() if k.startswith("material.")
        }
        self.node_impulses = self._repeat(surface.node_impulses)
        self.outputs = [k for k in self.nodes if k != "material.force"]
        self._state.extend([self.nodes[k] for k in self.outputs] + [self.node_impulses])
        self.faces = torch.tensor(body.surface[0], device=self.device, dtype=torch.long)
        self.eye3 = self._tensor(np.eye(3))
        n = len(self.network.fixed)
        self.indices = torch.cat(
            (
                self.faces.expand(n, -1, -1),
                (torch.arange(n, device=self.device) + len(body.x))[:, None, None].expand(
                    -1, len(self.faces), 1
                ),
            ),
            2,
        )
        self.rows = torch.arange(n * len(self.faces), device=self.device, dtype=torch.int32)
        self.inv_mass = self._tensor(
            np.r_[
                np.where(body.pinned, 0.0, 1 / body.mass),
                np.where(world._network.fixed[:, 0], 0.0, 1 / self.network.spec.mass),
            ]
        )[self.indices]

    def _couple(self, x, v):
        spec = self.network.spec
        _, out = self.network.advance(
            torch, self.nodes, self.gravity[:, None], self.dt, -np.inf, ()
        )
        start = self.nodes["material.position"]
        p = start[:, :, None]
        tri = self.x[:, None, self.faces]
        end = x[:, None, self.faces]
        node_end = out["material.position"][:, :, None]
        low = torch.minimum(tri, end).amin(-2)
        high = torch.maximum(tri, end).amax(-2)
        hit = (
            (low <= torch.maximum(p, node_end) + spec.radius)
            & (high >= torch.minimum(p, node_end) - spec.radius)
        ).all(-1)
        bary = _closest(tri, p, self.eye3)
        delta = (bary[..., None] * tri).sum(-2) - p
        dist = torch.linalg.vector_norm(delta, dim=-1)
        self.invalid.logical_or_((hit & (dist < 1e-12)).flatten(1).any(1))
        normal = delta / dist.clamp_min(1e-12)[..., None]
        coeff = torch.cat((bary, -torch.ones_like(dist[..., None])), -1)
        weighted = coeff * self.inv_mass
        inverse = _dot(weighted, coeff)
        active = (hit & (inverse > 1e-14)).flatten(1)
        # Compact without a host read or a data-dependent allocation.
        order = torch.where(active, self.rows, len(self.rows)).sort(1).values
        count = active.sum(1, dtype=torch.int32)
        disp = torch.cat((x - self.x, self.dt * out["material.velocity"]), 1).contiguous()
        lam = torch.zeros_like(normal, memory_format=torch.contiguous_format)
        _project[(triton.cdiv(self.worlds, 32),)](
            disp,
            self.indices,
            coeff.contiguous(),
            weighted.contiguous(),
            normal.contiguous(),
            (dist - spec.radius).contiguous(),
            inverse.contiguous(),
            order,
            count,
            lam,
            self.worlds,
            len(self.rows),
            disp.shape[1],
            spec.friction,
            self.iterations,
            BLOCK=32,
            num_warps=1,
        )
        mesh = disp[:, : x.shape[1]]
        motion = disp[:, x.shape[1] :]
        out["material.position"] = start + motion
        out["material.velocity"] = motion / self.dt
        return (
            self.x + mesh,
            mesh / self.dt,
            [out[k] for k in self.outputs] + [-lam.sum(2) / self.dt],
        )
