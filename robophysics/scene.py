"""Fixed collision geometry and reusable spatial index for robot workspaces."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from ._backend import njit
from ._math import _dot, _mv, _vec
from .arm import _array
from .mesh import TriangleMesh, _ray, _sweep


def _readonly(x):
    x = x.copy()
    x.flags.writeable = False
    return x


@dataclass(frozen=True, eq=False, init=False)
class Fixed:
    """An oriented box or sphere attached to the world. Dimensions are metres."""

    position: np.ndarray
    rotation: np.ndarray
    half: np.ndarray | None
    radius: float | None
    friction: float
    name: str

    def __init__(
        self, position, *, half_extents=None, rotation=None, radius=None, friction=0.5, name=""
    ):
        if (half_extents is None) == (radius is None):
            raise ValueError("Choose one box or sphere shape")
        half = None if half_extents is None else _readonly(_array(half_extents, (3,)))
        if half is not None and np.min(half) <= 0 or radius is not None and not 0 < radius < np.inf:
            raise ValueError("Expected positive finite dimensions")
        if not 0 <= friction < np.inf:
            raise ValueError("Invalid surface friction")
        R = np.eye(3) if rotation is None else _array(rotation, (3, 3))
        if not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-8) or np.linalg.det(R) < 0:
            raise ValueError("Invalid surface orientation")
        object.__setattr__(self, "position", _readonly(_array(position, (3,))))
        object.__setattr__(self, "rotation", _readonly(R))
        object.__setattr__(self, "half", half)
        object.__setattr__(self, "radius", None if radius is None else float(radius))
        object.__setattr__(self, "friction", float(friction))
        object.__setattr__(self, "name", str(name))

    def _distance(self, center):
        from ._collision import distance

        return distance(self, center)


@njit(cache=True)
def _query(low, high, skip, leaf, lo, hi):
    """Walk depth-first without allocating a stack. A miss skips an entire subtree."""
    hits = []
    i = 0
    while i < len(leaf):
        overlap = True
        for k in range(3):
            if low[i, k] > hi[k] or high[i, k] < lo[k]:
                overlap = False
                break
        if not overlap:
            i = skip[i]
            continue
        if leaf[i] >= 0:
            hits.append(leaf[i])
        i += 1
    return sorted(hits)


@njit(cache=True)
def _swept_probes(low, high, skip, leaf, points, speeds, radii, dt):
    hits = []
    lo = np.empty(3)
    hi = np.empty(3)
    for i in range(len(points)):
        for k in range(3):
            dx = dt * speeds[i, k]
            lo[k] = points[i, k] + min(dx, 0.0) - radii[i] - 1e-7
            hi[k] = points[i, k] + max(dx, 0.0) + radii[i] + 1e-7
        for idx in _query(low, high, skip, leaf, lo, hi):
            hits.append((i, idx))
    return hits


@njit(cache=True)
def _interval(origin, direction, low, high):
    enter, leave = -np.inf, np.inf
    for axis in range(3):
        d = direction[axis]
        if d == 0:
            if origin[axis] < low[axis] or origin[axis] > high[axis]:
                return np.inf, -np.inf
        else:
            a = (low[axis] - origin[axis]) / d
            b = (high[axis] - origin[axis]) / d
            enter = max(enter, min(a, b))
            leave = min(leave, max(a, b))
    return enter, leave


@njit(cache=True)
def _rays(
    origins,
    directions,
    near,
    far,
    low,
    high,
    skip,
    leaf,
    centers,
    rotations,
    half,
    radii,
    owners,
    faces,
    triangles,
):
    dist = np.full(len(origins), np.inf)
    ids = np.full(len(origins), -1, np.int32)
    for j in range(len(origins)):
        o, d = _vec(origins[j]), _vec(directions[j])
        node = 0
        best = far
        while node < len(leaf):
            a, b = _interval(o, d, low[node], high[node])
            if max(a, near) > min(b, best):
                node = skip[node]
                continue
            primitive = leaf[node]
            node += 1
            if primitive < 0:
                continue
            i = owners[primitive]
            face = faces[primitive]
            if face >= 0:
                distance = _ray(o, d, triangles[face])
                if near <= distance <= best and (distance < dist[j] or i < ids[j]):
                    best = distance
                    dist[j], ids[j] = distance, i
                continue
            c = centers[i]
            rel = o[0] - c[0], o[1] - c[1], o[2] - c[2]
            if radii[i] > 0:
                mid = -_dot(rel, d)
                disc = mid * mid - _dot(rel, rel) + radii[i] ** 2
                if disc < 0:
                    continue
                delta = np.sqrt(disc)
                a, b = mid - delta, mid + delta
            else:
                R = rotations[i]
                h = half[i]
                a, b = _interval(_mv(R, rel), _mv(R, d), (-h[0], -h[1], -h[2]), h)
                if b < a:
                    continue
            distance = a if a >= near else b
            if near <= distance <= best and (distance < dist[j] or i < ids[j]):
                best = distance
                dist[j], ids[j] = distance, i
    return dist, ids


def _hierarchy(lo, hi):
    """Depth-first bounding volume hierarchy for collision or lighting queries."""
    centers = (lo + hi) / 2
    n = max(0, 2 * len(centers) - 1)
    low = np.empty((n, 3))
    high = np.empty((n, 3))
    skip = np.empty(n, dtype=np.int32)
    leaf = np.full(n, -1, dtype=np.int32)

    def build(ids, i):
        low[i] = lo[ids].min(axis=0)
        high[i] = hi[ids].max(axis=0)
        if len(ids) == 1:
            leaf[i] = ids[0]
            end = i + 1
        else:
            axis = np.argmax(np.ptp(centers[ids], axis=0))
            order = ids[np.argsort(centers[ids, axis], kind="stable")]
            mid = len(ids) // 2
            right = build(order[:mid], i + 1)
            end = build(order[mid:], right)
        skip[i] = end
        return end

    if n:
        build(np.arange(len(centers)), 0)
    return low, high, skip, leaf


class StaticScene:
    """Immutable shapes in stable input order. Build the hierarchy once per scene."""

    def __init__(self, shapes):
        self.shapes = tuple(shapes)
        if not self.shapes or any(not isinstance(x, (Fixed, TriangleMesh)) for x in self.shapes):
            raise ValueError("Expected one or more fixed shapes")
        count = len(self.shapes)
        self._centers = np.zeros((count, 3))
        self._inverse = np.zeros((count, 3, 3))
        self._half = np.zeros((count, 3))
        self._radii = np.zeros(count)
        lo, hi, triangles, owners, faces = [], [], [], [], []
        first = 0
        for i, shape in enumerate(self.shapes):
            if isinstance(shape, TriangleMesh):
                tri = shape.vertices[shape.faces]
                triangles.append(tri)
                owners.extend([i] * len(tri))
                faces.extend(range(first, first + len(tri)))
                first += len(tri)
                lo.append(tri.min(axis=1))
                hi.append(tri.max(axis=1))
            else:
                self._centers[i] = shape.position
                self._inverse[i] = shape.rotation.T
                if shape.radius is None:
                    self._half[i] = shape.half
                    extent = abs(shape.rotation) @ shape.half
                else:
                    self._radii[i] = extent = shape.radius
                lo.append((shape.position - extent)[None])
                hi.append((shape.position + extent)[None])
                owners.append(i)
                faces.append(-1)
        self._triangles = np.concatenate(triangles) if first else np.empty((0, 3, 3))
        self._owners = np.array(owners, np.int32)
        self._faces = np.array(faces, np.int32)
        lo, hi = np.concatenate(lo), np.concatenate(hi)
        self._low, self._high, self._skip, self._leaf = _hierarchy(lo, hi)

    def _candidates(self, low, high):
        return _query(self._low, self._high, self._skip, self._leaf, low, high)

    def _probe_candidates(self, points, speeds, radii, dt):
        return _swept_probes(
            self._low, self._high, self._skip, self._leaf, points, speeds, radii, dt
        )

    def _groups(self, low, high):
        hits = self._candidates(low, high)
        if not len(self._triangles):
            for i in hits:
                yield i, None
            return
        for k, group in groupby(hits, key=self._owners.__getitem__):
            idx = self._faces[list(group)]
            yield int(k), idx if idx[0] >= 0 else None

    def _probe_groups(self, points, speeds, radii, dt):
        hits = self._probe_candidates(points, speeds, radii, dt)
        if not len(self._triangles):
            for i, k in hits:
                yield i, k, None
            return
        for (i, k), group in groupby(hits, key=lambda pair: (pair[0], self._owners[pair[1]])):
            idx = self._faces[[p for _, p in group]]
            yield i, int(k), idx if idx[0] >= 0 else None

    def query(self, low, high):
        """Return indices whose world bounds overlap the closed query box."""
        low, high = _array(low, (3,)), _array(high, (3,))
        if np.any(low > high):
            raise ValueError("Invalid query bounds")
        return sorted({int(self._owners[i]) for i in self._candidates(low, high)})

    def sweep_sphere(self, center, radius, motion):
        """Return first hit as (fraction, shape index, outward normal), or None.

        Test spheres, oriented boxes and triangles. Motion is world displacement.
        """
        p, d = _array(center, (3,)), _array(motion, (3,))
        if not 0 < radius < np.inf:
            raise ValueError("Expected positive sphere radius")
        best = None
        for i in self._candidates(np.minimum(p, p + d) - radius, np.maximum(p, p + d) + radius):
            f = self._faces[i]
            if f >= 0:
                t, normal, _ = _sweep(self._triangles[f], p, d, radius)
            else:
                from ._collision import sweep_primitive

                hit = sweep_primitive(self.shapes[self._owners[i]], p, radius, d)
                if hit is None:
                    continue
                t, normal = hit
            if t <= 1 and (best is None or t < best[0]):
                best = t, int(self._owners[i]), normal
        return best

    def raycast(self, origins, directions, *, near=0.0, far=np.inf):
        """Return ranges in metres and shape indices, with inf and -1 for misses.

        Ray batches broadcast over the leading dimensions. Rays beginning
        inside a solid report the first forward exit surface.
        """
        origins, directions = np.asarray(origins, float), np.asarray(directions, float)
        if (
            origins.shape[-1:] != (3,)
            or directions.shape[-1:] != (3,)
            or not np.isfinite(origins).all()
            or not 0 <= near < far
        ):
            raise ValueError("Invalid ray inputs or distance interval")
        lengths = np.linalg.norm(directions, axis=-1, keepdims=True)
        if not np.isfinite(lengths).all() or np.any(lengths == 0):
            raise ValueError("Invalid ray direction")
        o, d = np.broadcast_arrays(origins, directions / lengths)
        o, d = o.view(), d.view()
        o.flags.writeable = False
        d.flags.writeable = False
        dist, ids = _rays(
            o.reshape(-1, 3),
            d.reshape(-1, 3),
            float(near),
            float(far),
            self._low,
            self._high,
            self._skip,
            self._leaf,
            self._centers,
            self._inverse,
            self._half,
            self._radii,
            self._owners,
            self._faces,
            self._triangles,
        )
        return dist.reshape(o.shape[:-1]), ids.reshape(o.shape[:-1])
