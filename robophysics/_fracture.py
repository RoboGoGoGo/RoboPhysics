"""Brittle tensile failure along tetrahedral interfaces with fixed-size state."""

import numpy as np

from . import _self_contact

# Match the two sides only at the onset of sliding. Allow more motion
# along the crack than across it as each side expands under compression.
_CORNER_SLIP = 1e-3
_CORNER_GAP = 1e-4


def split_body(body, strength):
    from .elastic import SoftBody

    if body.fracture is not None:
        raise ValueError("Body already has fracture interfaces")
    source = body.cells.ravel()
    split = SoftBody(
        body.rest[source],
        np.arange(len(source)).reshape(-1, 4),
        body.material,
        branches=body.branches,
    )
    for key in ("x", "v", "targets", "pinned"):
        getattr(split, key)[:] = getattr(body, key)[source]
    for key in ("reaction", "liquid_impulses"):
        getattr(split, key)[:] = (
            getattr(body, key)[source] * (split.mass / body.mass[source])[:, None]
        )
    split.relaxed_strain[:] = body.relaxed_strain
    split.dissipated = body.dissipated
    split.fracture = Interfaces(source, split._boundary, strength)
    return split


class Interfaces:
    """Each cell owns its four corners. Intact faces tie three pairs of corners."""

    def __init__(self, source, boundary, strength):
        faces, owners = boundary
        ordered = np.take_along_axis(faces, np.argsort(source[faces], axis=1), axis=1)
        _, inverse, count = np.unique(
            source[ordered], axis=0, return_inverse=True, return_counts=True
        )
        if np.any(count > 2) or not np.any(count == 2):
            raise ValueError("Expected a manifold mesh with shared tetrahedral faces")
        inverse = inverse.ravel()
        order = np.argsort(inverse, kind="stable")
        self.pairs = order[count[inverse[order]] == 2].reshape(-1, 2)
        self.links = ordered[self.pairs].transpose(0, 2, 1)
        self.cells = owners[self.pairs]
        self.source = source.copy()
        self.strength = np.broadcast_to(
            np.asarray(strength, dtype=float), (len(self.pairs),)
        ).copy()
        if not np.all((self.strength > 0) & np.isfinite(self.strength)):
            raise ValueError("Expected a positive finite tensile strength in Pa per interface")
        self.intact = np.ones(len(self.pairs))
        self.traction = np.zeros_like(self.intact)
        for a in (self.pairs, self.links, self.cells, self.source, self.strength):
            a.flags.writeable = False

    def surface(self, boundary):
        active = np.ones(len(boundary[0]), bool)
        active[self.pairs[self.intact > 0]] = False
        return boundary[0][active], boundary[1][active]

    def evaluate(self, body, F):
        P, _ = body._evaluate(F)
        stress = (P @ F.swapaxes(-2, -1)) / np.linalg.det(F)[:, None, None]
        return stress

    def failure(self, body, x, F):
        faces = body._boundary[0][self.pairs[:, 0]]
        a, b, c = x[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        stress = self.evaluate(body, F)[self.cells].mean(axis=1)
        traction = np.einsum("ij,ijk,ik->i", normal, stress, normal)
        if not np.isfinite(traction).all():
            raise FloatingPointError("Invalid interface traction")
        # A detached face carries no further tensile traction. Preserve
        # the value at failure for inspection.
        return np.where(self.intact > 0, traction, self.traction)

    @staticmethod
    def _groups(size, links):
        # A corner may still be connected around the crack front by
        # another intact path. Use the full connected components.
        labels = np.arange(size)
        a, b = links.reshape(-1, 2).T
        for _ in range(len(labels)):
            old = labels.copy()
            np.minimum.at(labels, a, old[b])
            np.minimum.at(labels, b, old[a])
            labels = labels[labels]
            if np.array_equal(labels, old):
                break
        return labels

    def _matching_corners(self, body, labels, parts):
        """Keep a unilateral normal constraint at nearly coincident crack corners."""
        detached = parts[self.cells[:, 0]] != parts[self.cells[:, 1]]
        if not detached.any():
            return None
        # As the faces deform, a shared corner can move just beyond both
        # adjacent triangle edges. Only use the original correspondence
        # within a small fraction of the shortest current edge.
        tri = body.x[body._boundary[0][self.pairs[detached]]]
        edges = np.roll(tri, -1, axis=2) - tri
        scale = np.linalg.norm(edges, axis=-1).min(axis=(1, 2))
        axes = np.cross(edges[:, :, 0], edges[:, :, 1])
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        opposing = (axes[:, 0] * axes[:, 1]).sum(1) < -0.99
        pairs = labels[self.links[detached]]
        delta = body.x[pairs[:, :, 0]] - body.x[pairs[:, :, 1]]
        normal = axes[:, 1] - axes[:, 0]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-25)
        gap = np.einsum("ijk,ik->ij", delta, normal)
        slip = delta - gap[:, :, None] * normal[:, None, :]
        near = (np.linalg.norm(slip, axis=2) <= _CORNER_SLIP * scale[:, None]) & (
            abs(gap) <= _CORNER_GAP * scale[:, None]
        )
        face, corner = np.nonzero(near & opposing[:, None])
        if not len(face):
            return None
        normals = normal[face]
        nodes = pairs[face, corner].repeat(2, axis=1)
        weights = np.tile([1.0, 0.0, -1.0, 0.0], (len(face), 1))
        return nodes, weights, normals, np.zeros_like(normals)

    def _collisions(self, body, x, labels):
        if self.intact.all():
            return []
        parts = self._groups(len(body.cells), self.cells[self.intact > 0])
        if np.all(parts == parts[0]):
            return []
        faces, owner = body.surface
        # Only disconnected pieces collide. A partially cracked interface
        # inside one connected piece is not a second exterior contact.
        faces = labels[faces]
        inward = np.zeros_like(x)
        a, b, c = body.x[faces].transpose(1, 0, 2)
        np.add.at(inward, faces, np.cross(c - a, b - a)[:, None, :])
        sets = []
        rows = []
        for part in np.unique(parts):
            local = faces[parts[owner] == part]
            ids = np.unique(local)
            lo = np.minimum(body.x[ids], x[ids]).min(0)
            hi = np.maximum(body.x[ids], x[ids]).max(0)
            features, sizes = _self_contact.features(len(x), local, 0)
            for low, high, other, counts in sets:
                if np.any(lo > high + 1e-12) or np.any(hi < low - 1e-12):
                    continue
                row = _self_contact.contacts(
                    body.x,
                    x,
                    np.vstack((features, other)),
                    np.r_[sizes, counts],
                    0.0,
                    len(features),
                    inward,
                )
                if len(row[0]):
                    rows.append(row)
            sets.append((lo, hi, features, sizes))
        matched = self._matching_corners(body, labels, parts)
        if matched is not None:
            rows.append(matched)
        return rows

    def constraints(self, body):
        labels = self._groups(len(self.source), self.links[self.intact > 0])
        total = np.bincount(labels, weights=body.mass, minlength=len(labels))
        factor = (body.mass / total[labels])[:, None]
        pinned = body.pinned
        pins = labels[pinned]
        if pins.size:
            target = np.zeros_like(body.targets)
            target[pins] = body.targets[pinned]
            driven = np.isin(labels, pins)
            if not np.array_equal(target[pins], body.targets[pinned]):
                raise ValueError("Conflicting pin targets across an intact face")

        inverse = np.zeros_like(total)
        np.divide(1.0, total, out=inverse, where=total > 0)
        inverse[pins] = 0
        rows = None

        def tie(x):
            nonlocal rows
            # Average displacements about a common origin to preserve rest
            # coordinates exactly and conserve the momentum of free groups.
            start = body.x[labels]
            movement = np.zeros_like(x)
            np.add.at(movement, labels, (x - start) * factor)
            if pins.size:
                movement[pins] = body.targets[pinned] - body.x[pins]
            x[:] = start + movement[labels]
            if pins.size:
                x[driven] = target[labels[driven]]
            if rows is None:
                rows = self._collisions(body, x, labels)
            else:
                for row in rows:
                    _self_contact.project(body.x, x, inverse, 0.0, 0.0, *row)
                if rows:
                    x[:] = x[labels]

        return tie
