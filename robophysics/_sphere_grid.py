"""Fixed-storage sphere broad phase for device-resident graph replay."""

from itertools import product

import torch


class SphereGrid:
    def __init__(self, count, capacity, max_radius, device):
        self.capacity = capacity
        self.max_radius = max_radius
        self.slots = torch.arange(capacity, device=device)
        self.indices = torch.arange(count, device=device)
        # Center plus the positive half of the 26 adjacent cells. Including
        # each direction only once avoids duplicates between different cells.
        stride = 1 << 21
        self.strides = torch.tensor([stride**2, stride, 1], device=device)
        offsets = [d for d in product((-1, 0, 1), repeat=3) if d >= (0, 0, 0)]
        self.offsets = (torch.tensor(offsets, device=device) * self.strides).sum(-1)

    def pairs(self, position, velocity, dt):
        # A speculative hit can close at most twice the largest displacement.
        # Clamping distant cell coordinates can only add candidate pairs.
        speed = torch.linalg.vector_norm(velocity.double(), dim=-1).amax(1)
        width = (2 * (self.max_radius + dt * speed) + 1e-7) * 1.00001
        cell = torch.floor(position.double() / width[:, None, None])
        cell = cell.nan_to_num().clamp(-(1 << 19), 1 << 19).long() + (1 << 19) + 1
        keys, ids = (cell * self.strides).sum(-1).sort(1)
        query = (keys[:, :, None] + self.offsets).flatten(1)
        start = torch.searchsorted(keys, query)
        end = torch.searchsorted(keys, query, right=True)
        # In the center cell pair only with a later entry in sorted order.
        start[:, :: len(self.offsets)] = self.indices + 1
        prefix = (end - start).cumsum(1)
        total = prefix[:, -1]
        slots = self.slots.expand(len(keys), -1).contiguous()
        row = torch.searchsorted(prefix, slots, right=True).clamp_max(prefix.shape[1] - 1)
        a = ids.gather(1, row // len(self.offsets)) + 1
        partner = slots + (end - prefix).gather(1, row)
        b = ids.gather(1, partner.clamp(0, ids.shape[1] - 1)) + 1
        return torch.minimum(a, b), torch.maximum(a, b), total
