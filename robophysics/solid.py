"""Closed convex components of one rigid body, including additive mass moments."""

from itertools import product

import numpy as np

from ._backend import njit
from .contact import _closest
from .mesh import TriangleMesh, _sweep


def _components(mesh):
    # Separate OBJ objects often share coordinates but use distinct vertex indices.
    groups = {}
    for i, face in enumerate(mesh.faces):
        for j in face:
            groups.setdefault(j, []).append(i)
    done = set()
    for i in range(len(mesh.faces)):
        if i in done:
            continue
        stack = [i]
        indices = []
        while stack:
            k = stack.pop()
            if k not in done:
                done.add(k)
                indices.append(k)
                for j in mesh.faces[k]:
                    stack.extend(groups.pop(j, ()))
        yield np.array(sorted(indices))


def _unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


class Solid:
    """One closed convex mesh or multiple disconnected convex pieces.

    Coordinates are in metres. Volume is counted once per component, so
    overlapping material contributes to mass and inertia more than once.
    """

    _boxes = None

    @classmethod
    def from_boxes(cls, centers, half_extents):
        """Uniform solid assembled from local axis-aligned boxes in metres.

        Rows correspond one-to-one. Touching pieces retain distinct vertex
        indices. As for mesh components, overlapping volumes add mass twice.
        """
        centers = np.array(centers, dtype=float)
        half = np.array(half_extents, dtype=float)
        if (
            centers.ndim != 2
            or centers.shape[1] != 3
            or not len(centers)
            or centers.shape != half.shape
            or not np.isfinite(centers).all()
            or not np.isfinite(half).all()
            or np.any(half <= 0)
        ):
            raise ValueError("Expected finite (N, 3) centers and positive half extents")
        vertices = centers[:, None] + _CORNERS * half[:, None]
        faces = []
        for axis in _CORNERS.T:
            for sign in (-1, 1):
                a, b, c, d = np.flatnonzero(axis == sign)
                faces.extend(((a, b, c), (c, b, d)))
        triangles = np.asarray(faces) + 8 * np.arange(len(centers))[:, None, None]
        result = cls(TriangleMesh(vertices.reshape(-1, 3), triangles.reshape(-1, 3)))
        centers -= result.center
        centers.flags.writeable = half.flags.writeable = False
        result._boxes = centers, half
        return result

    def __init__(self, mesh):
        if not isinstance(mesh, TriangleMesh):
            raise ValueError("Expected a TriangleMesh")
        v = mesh.vertices
        if len(np.unique(mesh.faces)) != len(v):
            raise ValueError("Unreferenced solid vertices")
        origin = v.mean(axis=0)
        faces = mesh.faces.copy()
        parts = []
        for indices in _components(mesh):
            ids = np.unique(faces[indices])
            center = v[ids].mean(axis=0)
            triangles = v[faces[indices]]
            a, b, c = triangles.transpose(1, 0, 2)
            normals = _unit(np.cross(b - a, c - a))
            flip = np.einsum("ij,ij->i", normals, a - center) < 0
            normals[flip] *= -1
            faces[indices[flip]] = faces[indices[flip], ::-1]
            oriented = {}
            for face, normal in zip(faces[indices], normals, strict=True):
                for i, j in zip(face, np.roll(face, -1), strict=True):
                    if (i, j) in oriented:
                        raise ValueError("Duplicate or inconsistent solid face")
                    oriented[i, j] = normal
            if any((j, i) not in oriented for i, j in oriented):
                raise ValueError("Open solid component")
            limits = np.einsum("ij,ij->i", normals, a - center)
            # Allow sub-micrometre OBJ quantization, not concave shells.
            if np.any(limits <= 0) or np.any((v[ids] - center) @ normals.T > limits + 2e-6):
                raise ValueError("Solid components must be convex")
            edges = [
                v[j] - v[i]
                for (i, j), n in oriented.items()
                if i < j and n @ oriented[j, i] < 1 - 1e-12
            ]
            parts.append((ids, normals, _unit(np.array(edges)), indices))
        # Signed tetrahedra about a common nearby origin. Interior faces cancel.
        t = v[faces] - origin
        volumes = np.linalg.det(t) / 6
        self.volume = float(volumes.sum())
        if not 0 < self.volume < np.inf:
            raise ValueError("Invalid solid volume")
        weights = volumes / self.volume
        sums = t.sum(axis=1)
        centroid = weights @ sums / 4
        self.center = origin + centroid
        second = (
            np.einsum("i,ijk,ijl->kl", weights, t, t) + sums.T @ (weights[:, None] * sums)
        ) / 20
        covariance = second - np.outer(centroid, centroid)
        self.inertia, self.axes = np.linalg.eigh(np.eye(3) * np.trace(covariance) - covariance)
        if np.any(self.inertia <= 0):
            raise ValueError("Singular solid inertia")
        if np.linalg.det(self.axes) < 0:
            self.axes[:, 0] *= -1
        self.vertices = (v - self.center) @ self.axes
        self.faces = faces
        self.parts = [
            (self.vertices[ids], normals @ self.axes, edges @ self.axes, indices)
            for ids, normals, edges, indices in parts
        ]
        self.triangles = self.vertices[faces]
        self.normals = _unit(
            np.cross(
                self.triangles[:, 1] - self.triangles[:, 0],
                self.triangles[:, 2] - self.triangles[:, 0],
            )
        )
        # Body-frame supporting planes grouped by component for liquid grid queries.
        self.bounds = np.array([[p.min(axis=0), p.max(axis=0)] for p, _, _, _ in self.parts])
        self.indices = np.concatenate([i for *_, i in self.parts])
        self.offsets = np.cumsum([0] + [len(i) for *_, i in self.parts])
        limits = np.einsum("ij,ij->i", self.normals, self.triangles[:, 0])
        self.planes = np.column_stack((self.normals, limits))[self.indices]
        for a in (
            self.planes,
            self.vertices,
            self.faces,
            self.axes,
            self.center,
            self.inertia,
            self.triangles,
            self.bounds,
            self.indices,
            self.offsets,
            self.normals,
        ):
            a.flags.writeable = False

    def distance(self, point):
        return _nearest(self.triangles, self.normals, self.indices, self.offsets, point)


@njit(cache=True)
def _nearest(triangles, normals, indices, offsets, point):
    distance = np.inf
    axis = np.zeros(3)
    for k in range(len(offsets) - 1):
        start, stop = offsets[k], offsets[k + 1]
        side = -np.inf
        face = 0
        for i in indices[start:stop]:
            gap = normals[i] @ (point - triangles[i, 0])
            if gap > side:
                side, face = gap, i
        if side >= distance:
            continue
        if side <= 1e-13:
            distance, axis = side, -normals[face]
            continue
        for i in indices[start:stop]:
            tri = triangles[i]
            delta = _closest(tri, point) @ tri - point
            d = np.sqrt(delta @ delta)
            if d < distance and d > 0:
                distance, axis = d, delta / d
    return distance, axis


def sphere_contacts(body, center, radius, motion, padding):
    """Return impulses' contact geometry on the sphere for each nearby piece."""
    s = body.solid
    R = body.rotation
    p = R.T @ (center - body.position)
    u = R.T @ motion
    margin = radius + padding + 1e-7
    mask = np.all(
        (s.bounds[:, 0] <= np.maximum(p, p + u) + margin)
        & (s.bounds[:, 1] >= np.minimum(p, p + u) - margin),
        axis=1,
    )
    for k in np.flatnonzero(mask):
        distance, axis = _nearest(s.triangles, s.normals, s.indices, s.offsets[k : k + 2], p)
        gap = distance - radius
        if gap > padding + 1e-7:
            t = np.inf
            for i in s.parts[k][3]:
                hit, n, d = _sweep(s.triangles[i], p, u, radius)
                if hit < t:
                    t, axis, gap = hit, -n, d
            if t > 1:
                continue
        normal = R @ axis
        yield center + (radius + 0.5 * gap) * normal, -normal, gap


_CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))


def _pieces(body):
    R = body.rotation.T
    if getattr(body, "solid", None) is None:
        yield body.position + (_CORNERS * body.half) @ R, np.vstack([R, -R]), R
    else:
        for v, n, e, _ in body.solid.parts:
            yield body.position + v @ R, n @ R, e @ R


def _feature(v, n):
    # Monotone chain in the supporting plane removes interior vertices
    # introduced by triangulation and orders the boundary round n.
    depth = v @ n
    points = v[depth >= depth.max() - 1e-8]
    if len(points) < 3:
        return points
    u = points[1] - points[0]
    order = np.lexsort((points @ np.cross(n, u), points @ u))

    def chain(indices):
        result = []
        for i in indices:
            p = points[i]
            while (
                len(result) > 1 and n @ np.cross(result[-1] - result[-2], p - result[-1]) <= 1e-16
            ):
                result.pop()
            result.append(p)
        return result[:-1]

    return np.asarray(chain(order) + chain(order[::-1]))


def _patch(a, b, motion, padding):
    """Swept separating axis intervals. Clip the incident feature at first touch."""
    from ._collision import _clip

    va, na, ea = a
    vb, nb, eb = b
    cross = np.cross(ea[:, None], eb).reshape(-1, 3)
    cross = cross[np.linalg.norm(cross, axis=1) > 1e-9]
    axes = np.vstack((na, nb, _unit(cross)))
    # Both sides of every interval count, including for nested shapes.
    pa, pb = va @ axes.T, vb @ axes.T
    gaps = np.r_[pb.min(axis=0) - pa.max(axis=0), pa.min(axis=0) - pb.max(axis=0)]
    speeds = axes @ motion
    speeds = np.r_[speeds, -speeds]
    if np.any(gaps + np.minimum(0.0, speeds) > padding + 1e-7):
        return
    best = int(gaps.argmax())
    t = 0.0
    if gaps[best] > 1e-7:
        closing = speeds < -1e-14
        entry = np.full(len(gaps), -np.inf)
        entry[closing] = gaps[closing] / -speeds[closing]
        if np.any(closing) and entry.max() > 0:
            best = int(entry.argmax())
            t = min(1.0, entry[best])
            if np.any(gaps + t * speeds > padding + 1e-7):
                return
    n = axes[best % len(axes)] * (1 if best < len(axes) else -1)
    gap = gaps[best]
    shift = t * motion - (gap + t * (n @ motion)) * n
    support = _feature(va, n)
    opposite = _feature(vb, -n)
    if len(support) >= 3 or len(opposite) >= 3:
        # Clip the whole incident face. A small tilt should not discard
        # the remaining points that will close during this timestep.
        if len(support) >= 3:
            ref, axis, vertices, normals, travel = support, n, vb, nb, motion
        else:
            ref, axis, vertices, normals, travel = opposite, -n, va, na, -motion
        tangent = t * (travel - axis * (travel @ axis))
        direction = normals[np.argmin(normals @ axis)]
        polygon = list(_feature(vertices, direction) + tangent)
        for a0, b0 in zip(ref, np.roll(ref, -1, axis=0), strict=True):
            side = np.cross(b0 - a0, axis)
            polygon = _clip(polygon, side, a0 @ side)
        emitted = []
        for point in polygon:
            if not any(np.linalg.norm(point - q) < 1e-8 for q in emitted):
                emitted.append(point)
                separation = (point - ref[0]) @ axis
                yield point - 0.5 * (separation * axis + tangent), n, separation
        return
    polygon = list(support)
    limits = (nb @ vb.T).max(axis=1) + nb @ shift
    for plane, limit in zip(nb, limits, strict=True):
        polygon = _clip(polygon, plane, limit + 1e-9)
        if not polygon:
            return
    emitted = []
    for point in polygon:
        if not any(np.linalg.norm(point - q) < 1e-8 for q in emitted):
            emitted.append(point)
            yield point - 0.5 * shift, n, gap


def _box_support(a, b, motion, padding):
    """Cull pieces together and reuse the box solver on fully supported faces."""
    from types import SimpleNamespace

    from ._collision import _face_contacts, _interior_face

    centers, halves = b.solid._boxes
    rotation = b.rotation @ b.solid.axes.T
    positions = centers @ rotation.T + b.position
    extent = abs(a.rotation) @ a.half + padding + 1e-7
    reach = halves @ abs(rotation).T + extent
    delta = positions - a.position
    mask = np.all(
        (delta <= reach - np.minimum(motion, 0)) & (delta >= -reach - np.maximum(motion, 0)), axis=1
    )
    first = None
    for i in np.flatnonzero(mask):
        center, half = positions[i], halves[i]
        face = _interior_face(a.position, a.rotation, a.half, center, rotation, half, motion)
        if face:
            k = abs(face) - 1
            normal = a.rotation[:, k] * np.sign(face)
            other = SimpleNamespace(position=center, rotation=rotation, half=half)
            for point, gap in _face_contacts(a, other, k, normal, interior=True):
                yield point, normal, gap
        else:
            # Keep swept clipping for edges and partial support.
            if first is None:
                first = next(_pieces(a))
            v, n, e, _ = b.solid.parts[i]
            R = b.rotation.T
            yield from _patch(first, (b.position + v @ R, n @ R, e @ R), motion, padding)


def solid_contacts(a, b, motion, padding):
    """Contact of a solid with another solid, box, sphere or static triangle."""
    if isinstance(a, np.ndarray):
        edges = np.roll(a, -1, axis=0) - a
        left = [(a, _unit(np.cross(edges[:1], edges[1:2])), _unit(edges))]
    elif a.radius is not None:
        for p, n, d in sphere_contacts(b, a.position, a.radius, -motion, padding):
            yield p, -n, d
        return
    elif b.radius is not None:
        yield from sphere_contacts(a, b.position, b.radius, motion, padding)
        return
    elif (
        getattr(a, "solid", None) is None
        and getattr(getattr(b, "solid", None), "_boxes", None) is not None
    ):
        yield from _box_support(a, b, motion, padding)
        return
    else:
        left = _pieces(a)
    right = list(_pieces(b))
    for first in left:
        low = first[0].min(axis=0) - padding - 1e-7 - np.maximum(motion, 0)
        high = first[0].max(axis=0) + padding + 1e-7 - np.minimum(motion, 0)
        for second in right:
            if np.all(second[0].max(axis=0) >= low) and np.all(second[0].min(axis=0) <= high):
                yield from _patch(first, second, motion, padding)
