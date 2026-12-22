"""Fixed-size tetrahedral fracture and fragment contact on CUDA."""

from typing import NamedTuple

import numpy as np
import torch

from ._cuda_surface import Rows


def _dot(a, b):
    return (a * b).sum(-1)


def _unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-25)


def _components(batch, ids, edges, active):
    """Hook larger labels to smaller neighbors and compress paths on device."""
    a, b = edges.unbind(1)
    labels = ids.expand(batch.worlds, -1)
    for _ in range(2 * len(ids).bit_length() + 1):
        u, v = labels[:, a], labels[:, b]
        hi = torch.maximum(u, v)
        lo = torch.where(active, torch.minimum(u, v), hi)
        labels = labels.scatter_reduce(1, hi, lo, reduce="amin")
        labels = labels.gather(1, labels)
    # Never publish a partial merge if a pathological mesh exceeds the budget.
    batch.invalid.logical_or_((active & (labels[:, a] != labels[:, b])).any(1))
    return labels


class Constraints(NamedTuple):
    labels: torch.Tensor
    inverse: torch.Tensor
    exposed: torch.Tensor
    rows: list

    def expand(self, disp):
        return disp.gather(1, self.labels[..., None].expand_as(disp))


class Interfaces:
    def __init__(self, batch, body):
        f = body.fracture
        self.intact = batch._repeat(f.intact)
        self.traction = batch._repeat(f.traction)
        self.strength = batch._tensor(f.strength)
        device = batch.device

        def indices(a):
            return torch.tensor(a, dtype=torch.long, device=device)

        faces, owner = body._boundary
        self.faces = indices(faces)
        self.cells = indices(f.cells)
        self.links = indices(f.links.reshape(-1, 2))
        self.vertices = indices(np.arange(len(body.x)))
        self.elements = indices(np.arange(len(body.cells)))
        self.pair_faces = indices(f.pairs)
        self.fracture_faces = indices(faces[f.pairs[:, 0]])
        slot = np.full(len(faces), len(f.intact))
        slot[f.pairs] = np.arange(len(f.intact))[:, None]
        self.slot = indices(slot)
        # Enumerate just the features belonging to different cells. Connectivity
        # and exposed faces are selected per lane at the start of each step.
        edges = body.cells[:, np.triu_indices(4, 1)].transpose(0, 2, 1).reshape(-1, 2)
        self.edges = indices(edges)
        edge_faces = np.zeros((len(body.cells) * 6, 2), dtype=np.int64)
        lookup = {tuple(sorted(pair)): i for i, pair in enumerate(edges)}
        for i, face in enumerate(faces):
            for a, b in zip(face, np.roll(face, 1), strict=True):
                j = lookup[tuple(sorted((a, b)))]
                edge_faces[j, 0 if not edge_faces[j, 0] else 1] = i + 1
        self.edge_faces = indices(edge_faces - 1)
        self.pairs = torch.triu_indices(len(body.cells), len(body.cells), offset=1, device=device)
        self.local_faces = indices(np.argsort(owner).reshape(-1, 4))
        self.local_edges = indices(np.arange(len(self.edges)).reshape(-1, 6))
        self.local_nodes = indices(body.cells)
        self.floor = indices(np.repeat(np.arange(len(body.x))[:, None], 4, axis=1))
        self.up = batch._tensor([0, 0, 1])
        self.coeff = batch._tensor([1, 0, 0, 0])
        self.corner_weights = batch._tensor([1, 0, -1, 0])

    def failure(self, x, F, P):
        # Use the unrelaxed end-of-step stress, matching SoftBody._stages.
        a, b, c = F.unbind(-2)
        volume = _dot(a, torch.linalg.cross(b, c))
        sigma = (P @ F.transpose(-2, -1)) / volume[..., None, None]
        A, B, C = x[:, self.fracture_faces].unbind(2)
        n = _unit(torch.linalg.cross(B - A, C - A))
        traction = _dot(n, (sigma[:, self.cells].mean(2) @ n[..., None]).squeeze(-1))
        traction = torch.where(self.intact > 0, traction, self.traction)
        return self.intact * (traction < self.strength), traction

    def exposed(self):
        broken = torch.cat(
            (self.intact == 0, torch.ones_like(self.intact[:, :1], dtype=torch.bool)), 1
        )
        return broken[:, self.slot]

    def prepare(self, batch, x):
        intact = self.intact > 0
        labels = _components(batch, self.vertices, self.links, intact.repeat_interleave(3, 1))
        parts = _components(batch, self.elements, self.cells, intact)
        # Resolve pins once per connected set, including a single pinned copy.
        idx = labels[..., None].expand_as(x)
        start = batch.x.gather(1, idx)
        mass = batch.mass[:, 0].expand_as(labels)
        total = torch.zeros_like(mass).scatter_add_(1, labels, mass)
        pin = torch.where(batch.pinned, self.vertices, len(self.vertices))
        first = torch.full_like(labels, len(self.vertices)).scatter_reduce_(
            1, labels, pin, reduce="amin"
        )
        inverse = torch.where((total > 0) & (first == len(self.vertices)), 1 / total, 0.0)
        motion = torch.zeros_like(x).scatter_add_(1, idx, (x - start) * mass[..., None])
        motion = motion * inverse[..., None]
        target = batch.targets.gather(
            1, first.clamp_max(len(self.vertices) - 1)[..., None].expand_as(idx)
        )
        driven = first.gather(1, labels) < len(self.vertices)
        target = target.gather(1, idx)
        batch.invalid.logical_or_((batch.pinned & (target != batch.targets).any(2)).any(1))
        x = torch.where(driven[..., None], target, start + motion.gather(1, idx))
        exposed = self.exposed()
        rows = []
        if np.isfinite(batch.floor):
            normal = self.up.expand_as(x)
            coeff = self.coeff.expand(*labels.shape, 4)
            inv = inverse.gather(1, labels)
            gap = batch.x[..., 2] - batch.floor
            rows.append(
                Rows(
                    self.floor[None].expand(batch.worlds, -1, -1),
                    coeff,
                    coeff * inv[..., None],
                    normal,
                    gap,
                    inv,
                    (labels == self.vertices) & ((gap <= 0) | (x[..., 2] <= batch.floor)),
                    torch.full_like(self.vertices, batch.friction, dtype=x.dtype),
                )
            )
        self._contacts(batch, x, labels, parts, exposed, inverse, rows)
        return x, Constraints(labels, inverse.gather(1, labels), exposed, rows)

    def _contacts(self, batch, x, labels, parts, exposed, inverse, rows):
        """Cull swept cell bounds before testing vertex-face and edge-edge crossings."""
        start = batch.x
        lo = torch.minimum(start, x).view(batch.worlds, -1, 4, 3).amin(2)
        hi = torch.maximum(start, x).view(batch.worlds, -1, 4, 3).amax(2)
        i, j = self.pairs
        active = (parts[:, i] != parts[:, j]) & (self.intact == 0).any(1, keepdim=True)
        active &= ((lo[:, i] <= hi[:, j] + 1e-12) & (lo[:, j] <= hi[:, i] + 1e-12)).all(-1)
        # A fixed allocation keeps graph replay independent of the number of
        # cracks. Fail a lane on overflow instead of dropping potential impacts.
        capacity = min(len(i), 16 * len(self.elements))
        batch.invalid.logical_or_(active.sum(1) > capacity)
        selected = active.to(torch.int32).topk(capacity, dim=1, sorted=False)
        live = selected.values.bool()
        left, right = i[selected.indices], j[selected.indices]
        tri = start[:, self.faces]
        a, b, c = tri.unbind(2)
        normals = torch.linalg.cross(b - a, c - a)
        inward = -normals * exposed[..., None]
        corners = labels[:, self.faces].flatten(1)
        inward = torch.zeros_like(x).scatter_add_(
            1, corners[..., None].expand(-1, -1, 3), inward.repeat_interleave(3, 1)
        )
        # Only exterior vertices and edges can hit another fragment.
        external = (
            torch.zeros_like(labels).scatter_add_(
                1, corners, exposed.long().repeat_interleave(3, 1)
            )
            > 0
        )
        edge_mask = exposed[:, self.edge_faces].any(2)
        lane = torch.arange(batch.worlds, device=x.device)[:, None]
        a, b = torch.cat((left, right), 1), torch.cat((right, left), 1)
        node = self.local_nodes[a].repeat_interleave(4, dim=-1).flatten(1)
        face = self.local_faces[b].repeat(1, 1, 4).flatten(1)
        valid = live.repeat(1, 2).repeat_interleave(16, dim=1)
        valid &= external[lane, labels[lane, node]] & exposed[lane, face]
        ids = torch.cat((node[..., None], self.faces[face]), 2)
        rows.append(
            _collision(
                start, x, labels[lane, ids.flatten(1)].view_as(ids), valid, inverse, inward, False
            )
        )
        e = self.local_edges[left].repeat_interleave(6, dim=-1).flatten(1)
        f = self.local_edges[right].repeat(1, 1, 6).flatten(1)
        valid = live.repeat_interleave(36, dim=1) & edge_mask[lane, e] & edge_mask[lane, f]
        ids = torch.cat((self.edges[e], self.edges[f]), 2)
        rows.append(
            _collision(
                start, x, labels[lane, ids.flatten(1)].view_as(ids), valid, inverse, inward, True
            )
        )

        # Apply the same near-coincident crack support as the CPU solver.
        axes = _unit(normals[:, self.pair_faces])
        axis = _unit(axes[:, :, 1] - axes[:, :, 0])
        opposed = _dot(axes[:, :, 0], axes[:, :, 1]) < -0.99
        detached = parts[:, self.cells[:, 0]] != parts[:, self.cells[:, 1]]
        edges = tri.roll(1, 2) - tri
        scale2 = _dot(edges, edges).amin(2)[:, self.pair_faces].amin(2)
        a, b = self.links.unbind(1)
        delta = start[:, a] - start[:, b]
        valid = (opposed & detached).repeat_interleave(3, 1)
        valid &= _dot(delta, delta) <= 1e-8 * scale2.repeat_interleave(3, 1)
        axis = axis.repeat_interleave(3, 1)
        ids = labels[:, self.links].repeat_interleave(2, 2)
        coeff = self.corner_weights.expand_as(ids)
        weighted = coeff * inverse[lane[..., None], ids]
        rows.append(
            Rows(
                ids,
                coeff,
                weighted,
                axis,
                _dot(axis, delta),
                _dot(coeff, weighted),
                valid,
                torch.zeros_like(delta[0, :, 0]),
            )
        )


def _frame(points, edge):
    a, b, c, d = points.unbind(2)
    if edge:
        u, v, r = a - b, c - d, b - d
    else:
        u, v, r = c - b, d - b, a - b
    axis = torch.linalg.cross(u, v)
    return u, v, r, axis


def _collision(start, x, ids, valid, inverse, inward, edge):
    """Intersect swept features using their signed distances to the separating plane."""
    lane = torch.arange(len(start), device=x.device)[:, None, None]
    p = start[lane, ids]
    end = x[lane, ids]
    _, _, r, axis = _frame(p, edge)
    _, _, finish, other = _frame(end, edge)
    gap0 = _dot(r, _unit(axis))
    gap1 = _dot(finish, _unit(other))
    eps = 1e-12 if x.dtype == torch.float64 else 1e-7
    support = inward[lane, ids]
    if edge:
        a, b, c, d = support.unbind(2)
        direction = _dot(axis, a + b)
        sign = torch.where(gap0.abs() <= eps, direction.sign(), gap0.sign())
        valid &= (gap0.abs() > eps) | (direction * _dot(axis, c + d) < 0)
    else:
        sign = torch.ones_like(gap0)
        valid &= (gap0 > eps) | ((gap0 >= -eps) & (_dot(axis, support[:, :, 0]) > 0))
    valid &= (gap0 * sign >= -eps) & (gap1 * sign <= eps)
    # Estimate impact within the linear step, then evaluate the local features.
    t = (gap0 / (gap0 - gap1).where((gap0 - gap1).abs() > eps, 1.0)).clamp(0, 1)
    u, v, r, axis = _frame(p + (end - p) * t[..., None, None], edge)
    det = _dot(axis, axis)
    valid &= det > 1e-28
    s = _dot(torch.linalg.cross(r, v), axis) / det.clamp_min(1e-28)
    h = _dot(torch.linalg.cross(u, r), axis) / det.clamp_min(1e-28)
    if edge:
        # b + (-s) u = d + h v. Endpoint hits use the vertex rows.
        valid &= (s < -eps) & (s > -1 + eps) & (h > eps) & (h < 1 - eps)
        coeff = torch.stack((-s, 1 + s, -h, h - 1), -1)
    else:
        valid &= (s >= -eps) & (h >= -eps) & (s + h <= 1 + eps)
        coeff = torch.stack((torch.ones_like(s), s + h - 1, -s, -h), -1)
    normal = _unit(axis) * sign[..., None]
    gap = _dot(normal, (p * coeff[..., None]).sum(2))
    weighted = coeff * inverse[lane, ids]
    return Rows(
        ids, coeff, weighted, normal, gap, _dot(coeff, weighted), valid, torch.zeros_like(gap[0])
    )
