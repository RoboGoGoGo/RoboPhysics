"""Group active sphere contacts on the device and solve disjoint coordinates in parallel."""

import torch
import triton
import triton.language as tl

from ._cuda_contact import _contact


def _layout(tags, cuts):
    sorted_tags, order = torch.sort(tags, dim=1, stable=True)
    return order, torch.searchsorted(sorted_tags, cuts)


def partition(nodes, owners, first, second, active):
    """Compute per-lane components, conservatively merging any unresolved chain."""
    lanes = len(active)
    size = len(nodes)
    labels = nodes.expand(lanes, -1)
    # Inactive pairs become self edges. Each edge joins two movable roots
    # or bodies. Static surfaces never connect separate mechanisms.
    second = torch.where(active, second, first)
    endpoints = torch.cat((first, second), 1)
    for _ in range((size - 1).bit_length() + 1):
        left = labels.gather(1, first)
        right = labels.gather(1, second)
        labels = labels.scatter_reduce(1, endpoints, torch.cat((right, left), 1), "amin")
        labels = labels.gather(1, labels)
    unresolved = (labels.gather(1, first) != labels.gather(1, second)).any(1, keepdim=True)
    labels = torch.where(unresolved, 0, labels)
    cuts = torch.arange(size + 1, device=active.device).expand(lanes, -1).contiguous()
    columns, starts = _layout(labels[:, owners], cuts)
    tags = torch.where(active, labels.gather(1, first), size)
    rows, offsets = _layout(tags, cuts)
    return columns, starts, rows, offsets, tags


@triton.jit
def _islands(
    V,
    J,
    R,
    C,
    P,
    Inv,
    Limits,
    Dry,
    Stops,
    Columns,
    Starts,
    Rows,
    Offsets,
    Pending,
    lanes,
    passes,
    extra,
    W: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    LARGE: tl.constexpr,
):
    lane = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    base = lane * (G + 1) + group
    if not tl.load(Pending + base):
        return
    start = tl.load(Starts + base)
    end = tl.load(Starts + base + 1)
    width = end - start
    if LARGE:
        if width <= 32:
            return
    else:
        if (width == 0) | (width > 32):
            return
    begin = tl.load(Offsets + base)
    stop = tl.load(Offsets + base + 1)
    idx = tl.arange(0, B)
    valid = idx < width
    col = tl.load(Columns + lane * W + start + idx, valid, 0)
    velocity = tl.load(V + lane * W + col, valid, 0.0)
    # The stable sort keeps joint columns before free-body coordinates.
    joints = tl.sum((valid & (col < N)).to(tl.int32), 0)
    for iteration in range(passes + extra):
        for slot in range(begin, tl.where(iteration < passes, stop, begin)):
            row = tl.load(Rows + lane * K + slot)
            i = row * lanes + lane
            velocity = _contact(velocity, J, R, C, P, P, P, i, col, valid, W, False)
        for slot in range(joints):
            j = tl.load(Columns + lane * W + start + slot)
            loc = j * lanes + lane
            response = tl.load(Inv + lane * W * W + col * W + j, valid, 0.0)
            k = tl.load(Inv + lane * W * W + j * W + j)
            cap = tl.load(Limits + 4 * loc + 2)
            if (cap > 0.0) & (iteration < passes):
                old = tl.load(Dry + loc)
                speed = tl.sum(tl.where(idx == slot, velocity, 0.0), 0)
                trial = (k * old - speed) / (k + tl.load(Limits + 4 * loc + 3) / cap)
                dry = tl.maximum(-cap, tl.minimum(cap, trial))
                velocity = velocity + response * (dry - old)
                tl.store(Dry + loc, dry)
            old_stop = tl.load(Stops + loc)
            free = tl.sum(tl.where(idx == slot, velocity, 0.0), 0) - k * old_stop
            lo = tl.load(Limits + 4 * loc)
            hi = tl.load(Limits + 4 * loc + 1)
            impulse = (tl.maximum(lo, tl.minimum(hi, free)) - free) / k
            velocity = velocity + response * (impulse - old_stop)
            tl.store(Stops + loc, impulse)
    tl.store(V + lane * W + col, velocity, valid)


def solve(s, velocity, inverse, jac, response, data, impulses, limits, plan):
    lanes, width = velocity.shape
    groups = plan[1].shape[1] - 1
    dry = velocity.new_zeros((s.n, lanes))
    stops = torch.zeros_like(dry)
    passes = s.iterations
    columns, starts, rows, offsets, tags = plan
    pending = torch.ones_like(offsets, dtype=torch.bool)
    if s.budget is not None:
        sizes = offsets.diff(dim=1)
        updates = torch.zeros_like(sizes[:, 0])
    while passes:
        # One warp handles small components even in a wide scene. A second
        # launch handles larger merged islands without splitting shared loads.
        for large in [False, True] if width > 32 else [False]:
            block = triton.next_power_of_2(width) if large else 32
            _islands[(lanes, groups)](
                velocity,
                jac,
                response,
                data,
                impulses,
                inverse,
                limits,
                dry,
                stops,
                columns,
                starts,
                rows,
                offsets,
                pending,
                lanes,
                passes,
                s.batch._stop_passes,
                width,
                len(jac),
                groups,
                s.n if limits.numel() else 0,
                block,
                large,
                num_warps=max(1, min(8, block // 32)),
            )
        if s.budget is None:
            break
        error = s.correction(
            velocity,
            jac,
            data[..., :3],
            data[..., 3] > 0,
            data[..., 4],
            data[..., 5],
            data[..., 8],
            data[..., 9],
            impulses,
        )
        updates = updates + (sizes * pending[:, :-1]).sum(1) * passes
        s.budget.contact_row_updates = updates
        passes = s.more_passes(error.amax(0))
        if passes:
            peak = velocity.new_zeros(offsets.shape)
            peak.scatter_reduce_(1, tags, error.transpose(0, 1), "amax")
            pending = peak > s.budget.tolerance
    return velocity
