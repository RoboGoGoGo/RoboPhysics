"""Persistent rigid contact loads, with fixed device storage for CUDA graph replay."""

from collections import defaultdict

import numpy as np

from ._batch_arm import Tree, dot, mv


def _sites(receiver, other):
    # Match the site fields in rigid.Impact. The first body receives the impulse.
    sites = {}
    for name in (receiver, other):
        if name == "floor":
            continue
        kind, index, *_ = name.split(".")
        key = {"probe": "sphere"}.get(kind, kind)
        if key in sites:
            key = "other" if key == "body" else "other_sphere"
        sites[key] = int(index)
    return sites


class History:
    def __init__(self, solver):
        self.batch = batch = solver.batch
        self.keys = tuple(solver.world._site_counts())
        if solver.packed is not None:
            pairs = ((r.receiver, r.other) for r in solver.records)
        else:
            tree = Tree(solver, batch._state) if solver.n else None
            velocity = batch._zero[:, None] + solver.velocity_template
            pairs = (
                (a.name, b.name if b is not None else "floor")
                for a, b, *_ in solver._pairs(batch._state, tree, velocity)
            )
        self.indices = defaultdict(list)
        self.sites = []
        for receiver, other in pairs:
            sites = _sites(receiver, other)
            key = tuple(sites.get(k) for k in self.keys)
            self.indices[key].append(len(self.sites))
            self.sites.append(dict(zip(self.keys, key, strict=True)))
        widths = defaultdict(list)
        for indices in self.indices.values():
            widths[len(indices)].append(indices)
        self.groups = [
            (batch._array(np.array(ids)), batch._array(np.arange(width)))
            for width, ids in widths.items()
        ]
        self.initial = self.decode([batch._initial])
        # Include the cache in step rollback and graph capture backups. It is
        # private state, never an action or an observation.
        self.values = batch._array(np.zeros((batch.size, len(self.sites), 9)))
        self.values[:] = self.initial
        batch._state[None, "_contact_history"] = self.values

    def decode(self, snapshots):
        values = np.zeros((len(snapshots), len(self.sites), 9))
        for lane, snapshot in enumerate(snapshots):
            substeps, hits = self.batch._world._read_cache(snapshot["warm_start"])
            if substeps != 1:
                continue
            used = defaultdict(int)
            for h in hits:
                key = tuple(getattr(h, k) for k in self.keys)
                candidates = self.indices.get(key, ())
                if used[key] >= len(candidates):
                    raise ValueError("Cached contact does not fit batch geometry")
                row = candidates[used[key]]
                values[lane, row] = np.concatenate((h.point, h.normal, h.impulse))
                used[key] += 1
        return self.batch._array(values)

    def encode(self, snapshots):
        for snapshot, data in zip(snapshots, self.batch._host(self.values), strict=True):
            hits = []
            for i in np.flatnonzero(np.any(data[:, 6:], axis=1)):
                row = data[i]
                hits.append(
                    {
                        **self.sites[i],
                        "point": row[:3].tolist(),
                        "normal": row[3:6].tolist(),
                        "impulse": row[6:].tolist(),
                    }
                )
            snapshot["warm_start"] = {"substeps": 1, "contacts": hits}

    def begin(self, solver, rows, velocity, eligible):
        if not rows:
            if solver.budget is not None:
                solver.budget.warm_starts = solver.lanes * 0
            return velocity, None
        xp = solver.xp
        self.eligible = xp.stack(eligible, 1)
        self.point = xp.stack([r.point for r in solver.records], 1)
        self.normal = xp.stack([r.normal for r in solver.records], 1)
        prior = xp.zeros_like(self.point)
        # Match each previous point at most once. Process all pairs with
        # equal candidate counts together, including all lanes on device.
        for ids, slots in self.groups:
            old = self.values[:, ids]
            available = dot(old[..., 6:], old[..., 3:6]) > 0
            for index in range(len(slots)):
                selected = ids[:, index]
                delta = old[..., :3] - self.point[:, selected, None, :]
                distance = dot(delta, delta)
                aligned = dot(old[..., 3:6], self.normal[:, selected, None, :]) > 0.995
                possible = available & aligned & (distance < 0.002**2)
                nearest = xp.argmin(xp.where(possible, distance, np.inf), -1)
                take = possible & (slots == nearest[..., None]) & self.eligible[:, selected, None]
                prior[:, selected] = xp.where(take[..., None], old[..., 6:], 0.0).sum(-2)
                available = available & ~take
        load = dot(prior, self.normal)
        tangent = prior - load[..., None] * self.normal
        length = xp.sqrt(dot(tangent, tangent))
        friction = xp.stack([self.batch._zero + r[7] for r in rows], 1)
        scale = xp.clip(friction * load / xp.clip(length, 1e-20, None), 0.0, 1.0)
        seed = xp.where(
            (load > 0)[..., None], load[..., None] * self.normal + scale[..., None] * tangent, 0.0
        )
        if solver.budget is not None:
            solver.budget.warm_starts = (load > 0).sum(1)
        for i, row in enumerate(rows):
            velocity = velocity + mv(row[1], seed[:, i])
        return velocity, seed.swapaxes(0, 1)

    def finish(self, solver):
        if solver.records:
            xp = solver.xp
            impulses = xp.stack([r.impulse for r in solver.records], 1)
            keep = self.eligible & (dot(impulses, self.normal) > 0)
            data = xp.concatenate((self.point, self.normal, impulses), -1)
            self.values[:] = xp.where(keep[..., None], data, 0.0)
