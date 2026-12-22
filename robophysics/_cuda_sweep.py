"""Deterministic sweep and prune for moving fracture features."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan(
    Order,
    Low,
    High,
    Kind,
    Part,
    Split,
    Counts,
    Prefix,
    Pairs,
    N,
    Capacity,
    WRITE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per lower endpoint. The count and write passes use
    # identical bounds so no atomics or host-dependent allocations are needed.
    p = tl.program_id(0).to(tl.int64)
    lane = p // N
    if not tl.load(Split + lane):
        if not WRITE:
            tl.store(Counts + p, 0)
        return
    start = lane * N
    a = tl.load(Order + p).to(tl.int32)
    ia = start + a
    limit = tl.load(High + 3 * ia)
    if tl.load(Low + 3 * ia) > limit:
        if not WRITE:
            tl.store(Counts + p, 0)
        return
    kind = tl.load(Kind + a)
    component = tl.load(Part + ia)
    count = 0
    if WRITE:
        count = tl.load(Prefix + p) - tl.load(Counts + p)
    j = p + 1
    while j < start + N:
        first = tl.load(Order + j).to(tl.int32)
        if tl.load(Low + 3 * (start + first)) > limit:
            j = start + N
        else:
            q = j + tl.arange(0, BLOCK)
            valid = q < start + N
            b = tl.load(Order + q, valid, 0).to(tl.int32)
            ib = start + b
            mask = valid & (tl.load(Kind + b) + kind == 4) & (tl.load(Part + ib) != component)
            mask &= tl.load(Low + 3 * ib) <= limit
            for axis in tl.static_range(1, 3):
                mask &= tl.load(Low + 3 * ib + axis) <= tl.load(High + 3 * ia + axis)
                mask &= tl.load(High + 3 * ib + axis) >= tl.load(Low + 3 * ia + axis)
            hit = mask.to(tl.int32)
            if WRITE:
                slot = count + tl.cumsum(hit, 0) - 1
                target = Pairs + 2 * (lane * Capacity + slot)
                keep = mask & (slot < Capacity)
                tl.store(target, tl.where(kind == 3, b, a), keep)
                tl.store(target + 1, tl.where(kind == 3, a, b), keep)
            count += tl.sum(hit, 0)
            j += BLOCK
    if not WRITE:
        tl.store(Counts + p, count)


def sweep(low, high, kind, parts, split, capacity):
    """Return candidate pairs (vertex first) and untruncated counts by lane."""
    worlds, n = parts.shape
    order = low[:, :, 0].argsort(dim=1, stable=True)
    counts = torch.empty_like(parts, dtype=torch.int32)
    pairs = torch.zeros((worlds, capacity, 2), dtype=torch.int32, device=parts.device)
    args = (order, low.contiguous(), high.contiguous(), kind, parts.contiguous(), split, counts)
    _scan[(worlds * n,)](*args, None, None, n, capacity, False, 128, num_warps=4)
    # Dense fragments can exceed the 32-bit count range even when the
    # output buffer is small. Never let a wrapped offset bypass its bound.
    prefix = counts.cumsum(1, dtype=torch.int64)
    _scan[(worlds * n,)](*args, prefix, pairs, n, capacity, True, 128, num_warps=4)
    return pairs, prefix[:, -1]
