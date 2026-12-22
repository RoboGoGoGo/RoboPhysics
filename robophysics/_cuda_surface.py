"""Shared per-lane projection of articulated and deformable contact rows."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


@triton.jit
def _project(
    D,
    Ids,
    C,
    W,
    N,
    Gap,
    Inv,
    Order,
    Count,
    Lam,
    B,
    R,
    V,
    Mu,
    IdStride,
    FloorRows: tl.constexpr,
    iterations,
    Dq,
    J,
    Response,
    KnAxis,
    Kt,
    RobotRows,
    JOINTS: tl.constexpr,
    BLOCK: tl.constexpr,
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
            off = 3 * (lane * V + tl.load(Ids + lane * IdStride + 4 * index + k, live, 0))
            coeff = tl.load(C + 4 * row + k, live, 0.0)
            dx += coeff * tl.load(D + off, live, 0.0)
            dy += coeff * tl.load(D + off + 1, live, 0.0)
            dz += coeff * tl.load(D + off + 2, live, 0.0)
        if JOINTS:
            robot = live & (index < RobotRows)
            base = (lane * RobotRows + index) * JOINTS * 3
            for j in tl.static_range(JOINTS):
                dq = tl.load(Dq + lane * JOINTS + j, robot, 0.0)
                dx -= dq * tl.load(J + base + 3 * j, robot, 0.0)
                dy -= dq * tl.load(J + base + 3 * j + 1, robot, 0.0)
                dz -= dq * tl.load(J + base + 3 * j + 2, robot, 0.0)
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
        kt = 2 * inv
        if FloorRows:
            # A single floor node has scalar tangential mobility. Its
            # Coulomb update resolves both components in one projection.
            kt = tl.where(index < FloorRows, inv, kt)
        if JOINTS:
            # The normal correction also changes slip on an articulated link.
            loc = lane * RobotRows + index
            dx += (pn - old) * tl.load(KnAxis + loc * 3, robot, 0.0)
            dy += (pn - old) * tl.load(KnAxis + loc * 3 + 1, robot, 0.0)
            dz += (pn - old) * tl.load(KnAxis + loc * 3 + 2, robot, 0.0)
            vn = nx * dx + ny * dy + nz * dz
            kt = tl.where(robot, tl.load(Kt + loc, robot, 1.0), kt)
        inv_t = tl.where(kt > 1e-14, 1.0 / kt, 0.0)
        tx = lx - nx * old - (dx - nx * vn) * inv_t
        ty = ly - ny * old - (dy - ny * vn) * inv_t
        tz = lz - nz * old - (dz - nz * vn) * inv_t
        mu = tl.load(Mu + index, live, 0.0)
        scale = tl.minimum(1.0, mu * pn / tl.maximum(1e-30, tl.sqrt(tx * tx + ty * ty + tz * tz)))
        ax = nx * pn + tx * scale
        ay = ny * pn + ty * scale
        az = nz * pn + tz * scale
        if JOINTS:
            for j in tl.static_range(JOINTS):
                ptr = Dq + lane * JOINTS + j
                corr = (
                    tl.load(Response + base + 3 * j, robot, 0.0) * (ax - lx)
                    + tl.load(Response + base + 3 * j + 1, robot, 0.0) * (ay - ly)
                    + tl.load(Response + base + 3 * j + 2, robot, 0.0) * (az - lz)
                )
                tl.store(ptr, tl.load(ptr, robot, 0.0) - corr, robot)
        tl.store(Lam + 3 * row, ax, live)
        tl.store(Lam + 3 * row + 1, ay, live)
        tl.store(Lam + 3 * row + 2, az, live)
        for k in tl.static_range(4):
            off = 3 * (lane * V + tl.load(Ids + lane * IdStride + 4 * index + k, live, 0))
            factor = tl.load(W + 4 * row + k, live, 0.0)
            tl.store(D + off, tl.load(D + off, live, 0.0) + factor * (ax - lx), live)
            tl.store(D + off + 1, tl.load(D + off + 1, live, 0.0) + factor * (ay - ly), live)
            tl.store(D + off + 2, tl.load(D + off + 2, live, 0.0) + factor * (az - lz), live)


class Rows(NamedTuple):
    ids: torch.Tensor
    coeff: torch.Tensor
    weighted: torch.Tensor
    normal: torch.Tensor
    gap: torch.Tensor
    inverse: torch.Tensor
    active: torch.Tensor
    friction: torch.Tensor


def project(
    disp, groups, iterations, robot_args=(None, None, None, None, None, 0, 0), *, floor_rows=0
):
    """Process all interactions in a single projected Gauss-Seidel sweep per iteration."""
    if len(groups) == 1:
        rows = groups[0]
    else:
        rows = Rows(
            *(
                torch.cat(vals, dim=0 if k == 7 else 1)
                for k, vals in enumerate(zip(*groups, strict=True))
            )
        )
    batch, size = rows.active.shape
    active = rows.active & (rows.inverse > 1e-14)
    # Compact without a host read or a data-dependent allocation.
    idx = torch.arange(size, dtype=torch.int32, device=disp.device)
    order = torch.where(active, idx, size).sort(1).values
    count = active.sum(1, dtype=torch.int32)
    lam = torch.zeros_like(rows.normal, memory_format=torch.contiguous_format)
    _project[(triton.cdiv(batch, 32),)](
        disp,
        rows.ids,
        rows.coeff.contiguous(),
        rows.weighted.contiguous(),
        rows.normal.contiguous(),
        rows.gap.contiguous(),
        rows.inverse.contiguous(),
        order,
        count,
        lam,
        batch,
        size,
        disp.shape[1],
        rows.friction,
        rows.ids.stride(0),
        floor_rows,
        iterations,
        *robot_args,
        BLOCK=32,
        num_warps=1,
    )
    return lam
