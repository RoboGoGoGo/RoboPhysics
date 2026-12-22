"""Native two-sided triangle geometry and continuous translation queries."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._backend import njit
from ._math import _cross, _dot, _vec
from .arm import _array
from .contact import _closest


@dataclass(frozen=True, eq=False, init=False)
class TriangleMesh:
    """Indexed world-space collision surface. Winding need not be consistent."""

    vertices: np.ndarray
    faces: np.ndarray
    friction: float
    name: str

    def __init__(self, vertices, faces, *, friction=0.5, name=""):
        v, f = np.array(vertices, float), np.asarray(faces)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or len(f) == 0
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(v)
            or not 0 <= friction < np.inf
        ):
            raise ValueError("Invalid triangle mesh")
        f = f.astype(np.int32)
        a, b, c = v[f].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        if np.any(np.einsum("ij,ij->i", normals, normals) < 1e-26):
            raise ValueError("Degenerate collision triangle")
        v.flags.writeable = f.flags.writeable = False
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "faces", f)
        object.__setattr__(self, "friction", float(friction))
        object.__setattr__(self, "name", str(name))

    @classmethod
    def from_obj(cls, path, *, scale=1.0, **options):
        """Read positions and triangular or convex polygon faces of a Wavefront OBJ."""
        vertices, faces = [], []
        with Path(path).open(encoding="utf8") as source:
            for line in source:
                fields = line.split("#")[0].split()
                if not fields:
                    continue
                if fields[0] == "v":
                    vertices.append([float(x) for x in fields[1:4]])
                elif fields[0] == "f":
                    ids = [int(x.split("/")[0]) for x in fields[1:]]
                    if len(ids) < 3 or 0 in ids:
                        raise ValueError("Invalid OBJ face")
                    ids = [i - 1 if i > 0 else len(vertices) + i for i in ids]
                    faces.extend((ids[0], j, k) for j, k in zip(ids[1:-1], ids[2:], strict=True))
        scale = _array(np.broadcast_to(scale, (3,)), (3,))
        if np.any(scale <= 0) or not vertices:
            raise ValueError("Expected positive scale and OBJ geometry")
        return cls(np.array(vertices) * scale, faces, **options)


@njit(cache=True)
def _ray(o, d, tri):
    a = _vec(tri[0])
    ab = _vec(tri[1] - tri[0])
    ac = _vec(tri[2] - tri[0])
    cross = _cross(d, ac)
    det = _dot(ab, cross)
    if abs(det) <= 1e-14 * np.sqrt(_dot(ab, ab) * _dot(ac, ac)):
        return np.inf
    w = o[0] - a[0], o[1] - a[1], o[2] - a[2]
    u = _dot(w, cross) / det
    if u < -1e-12 or u > 1 + 1e-12:
        return np.inf
    q = _cross(w, ab)
    v = _dot(d, q) / det
    if v < -1e-12 or u + v > 1 + 1e-12:
        return np.inf
    return _dot(ac, q) / det


@njit(cache=True)
def _root(w, d, radius):
    # Earliest entry into a ball (or projected infinite cylinder).
    a, b = _dot(d, d), _dot(w, d)
    c = _dot(w, w) - radius * radius
    disc = b * b - a * c
    if b >= 0 or disc < 0 or c < 0:
        return np.inf
    return c / (np.sqrt(disc) - b)


@njit(cache=True)
def _sweep(tri, start, motion, radius):
    """Earliest sphere touch in [0,1] with either face, edges or vertices."""
    nearest = _closest(tri, start) @ tri
    diff = start - nearest
    distance = np.sqrt(_dot(diff, diff))
    face = np.array(_cross(tri[1] - tri[0], tri[2] - tri[0]))
    face /= np.sqrt(_dot(face, face))
    if _dot(face, motion) > 0:
        face *= -1
    if distance <= radius + 1e-10:
        if distance > 1e-14:
            face = diff / distance
        return 0.0, face, distance - radius
    if distance > radius + np.sqrt(_dot(motion, motion)):
        return np.inf, face, distance - radius
    t = _ray(start - radius * face, motion, tri)
    if t < 0 or t > 1:
        t = np.inf
    for k in range(3):
        edge = tri[(k + 1) % 3] - tri[k]
        rel = start - tri[k]
        t = min(t, _root(rel, motion, radius))
        length2 = _dot(edge, edge)
        u, v = _dot(rel, edge) / length2, _dot(motion, edge) / length2
        candidate = _root(rel - u * edge, motion - v * edge, radius)
        if candidate < t and 0 <= u + candidate * v <= 1:
            t = candidate
    if t > 1:
        return np.inf, face, distance - radius
    center = start + t * motion
    axis = center - _closest(tri, center) @ tri
    axis /= np.sqrt(_dot(axis, axis))
    return t, axis, -t * _dot(motion, axis)


def _box_axes(local, half):
    """Signed triangle intervals relative to a box along all separating axes."""
    edges = np.roll(local, -1, axis=0) - local
    basis = np.eye(3)
    axes = np.vstack(
        (np.cross(edges[0], edges[1]), basis, np.cross(edges[:, None], basis).reshape(-1, 3))
    )
    lengths = np.linalg.norm(axes, axis=1)
    valid = lengths > 1e-14
    axes = axes[valid] / lengths[valid, None]
    projection = axes @ local.T
    extent = abs(axes) @ half
    low = projection.min(axis=1) - extent
    high = projection.max(axis=1) + extent
    return axes, low, high


def _box_hits(tri, body, motion, padding):
    """Swept separating axes for a translating oriented box and one triangle."""
    from ._collision import _clip

    local = (tri - body.position) @ body.rotation
    axes, low, high = _box_axes(local, body.half)
    delta = body.rotation.T @ motion
    speed = axes @ delta
    # Constrain all axes to the same time interval.
    moving = abs(speed) > 1e-15
    if np.any((~moving) & ((low > padding + 1e-7) | (high < -padding - 1e-7))):
        return
    enter = np.full(len(low), -np.inf)
    leave = np.full(len(low), np.inf)
    for bound, lower in ((enter, True), (leave, False)):
        use_low = (speed > 0) == lower
        bound[moving] = (
            np.where(use_low, low - padding - 1e-7, high + padding + 1e-7)[moving] / speed[moving]
        )
    if max(0.0, enter.max()) > min(1.0, leave.min()):
        return
    gap = np.maximum(low, -high)
    best = int(np.argmax(gap))
    t = 0.0
    if gap[best] > 1e-7:
        exact = np.full(len(low), -np.inf)
        exact[moving] = np.where(speed > 0, low, high)[moving] / speed[moving]
        last = int(np.argmax(exact))
        if gap[last] > 0 and 0 < exact[last] <= 1:
            best, t = last, exact[last]
    normal = axes[best] * (-1.0 if low[best] > -high[best] else 1.0)
    polygon = list(local - t * delta)
    basis = np.eye(3)
    for k in range(3):
        for sign in (-1, 1):
            polygon = _clip(polygon, sign * basis[k], body.half[k] + padding + 1e-8)
    axis = body.rotation @ normal
    for p in polygon:
        yield body.position + body.rotation @ p, axis, gap[best]


def surface_contacts(triangles, indices, position, radius, motion, *, box=None, padding=0.0):
    """Merge shared edges and keep the first swept contact patch per surface."""
    contacts = []
    earliest = np.inf
    for idx in indices:
        tri = triangles[idx]
        if box is not None and getattr(box, "solid", None) is not None:
            from .solid import solid_contacts

            hits = solid_contacts(tri, box, motion, padding)
        elif box is not None:
            hits = _box_hits(tri, box, motion, padding)
        else:
            t, n, gap = _sweep(tri, position, motion, radius)
            if t > 1 or t > earliest + 1e-8:
                continue
            if t < earliest - 1e-8:
                contacts.clear()
                earliest = t
            hits = [(position - radius * n, n, gap)]
        for point, normal, gap in hits:
            if not any(
                np.linalg.norm(point - p) < 1e-7 and n @ normal > 1 - 1e-7 for p, n, _ in contacts
            ):
                contacts.append((point, normal, gap))
    return contacts
