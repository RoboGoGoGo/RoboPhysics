"""Optional CPU lighting pass over native camera visibility, in world metres."""

import numpy as np

from ._backend import njit, prange
from ._math import _add, _cross, _dot, _scale, _vec
from .mesh import _ray
from .scene import _hierarchy, _interval


@njit(cache=True)
def _unit(v):
    return _scale(v, 1.0 / max(1e-30, np.sqrt(_dot(v, v))))


@njit(cache=True)
def _corners(faces, normals, order, starts):
    """Smooth shared vertices within a crease, keeping box edges and end caps sharp."""
    result = np.empty((len(faces), 3, 3))
    for i in range(len(faces)):
        for j in range(3):
            k = faces[i, j]
            total = (0.0, 0.0, 0.0)
            for idx in range(starts[k], starts[k + 1]):
                n = _vec(normals[order[idx] // 3])
                if _dot(n, normals[i]) > 0.78:
                    total = _add(total, n)
            result[i, j] = _unit(total)
    return result


@njit(cache=True)
def _normal(point, tri, corners, normal):
    # Signed areas on the original face work even for near-plane clipped triangles.
    a = _add(_vec(tri[0]), _scale(point, -1.0))
    b = _add(_vec(tri[1]), _scale(point, -1.0))
    c = _add(_vec(tri[2]), _scale(point, -1.0))
    u = _dot(_cross(b, c), normal)
    v = _dot(_cross(c, a), normal)
    w = _dot(_cross(a, b), normal)
    return _unit(_add(_scale(corners[0], u), _add(_scale(corners[1], v), _scale(corners[2], w))))


@njit(cache=True)
def _blocked(p, d, far, tree, triangles):
    low, high, skip, leaf = tree
    i = 0
    while i < len(leaf):
        a, b = _interval(p, d, low[i], high[i])
        if max(1e-6, a) > min(far, b):
            i = skip[i]
            continue
        if leaf[i] >= 0 and 1e-6 < _ray(p, d, triangles[leaf[i]]) < far:
            return True
        i += 1
    return False


@njit(cache=True)
def _tangent(n):
    axis = (0.0, 0.0, 1.0) if abs(n[2]) < 0.95 else (1.0, 0.0, 0.0)
    return _unit(_cross(axis, n))


@njit(cache=True)
def _lighting(point, n, light, tree, triangles, disk, angle):
    # One disk sample drives both a broad key light and a cosine-weighted
    # ambient ray. Rotate the pattern per pixel to avoid bands in the penumbra.
    t = _tangent(n)
    b = _cross(n, t)
    u = _scale(_tangent(light), 0.22)
    v = _cross(light, u)
    c, s = np.cos(angle), np.sin(angle)
    direct, sky = 0.0, 0.0
    for j in range(len(disk)):
        x = c * disk[j, 0] - s * disk[j, 1]
        y = s * disk[j, 0] + c * disk[j, 1]
        direction = _add(light, _add(_scale(u, x), _scale(v, y)))
        cosine = _dot(n, direction)
        if cosine > 0 and not _blocked(point, direction, np.inf, tree, triangles):
            direct += cosine
        ray = _add(_scale(n, disk[j, 2]), _add(_scale(t, x), _scale(b, y)))
        if not _blocked(point, ray, 0.085, tree, triangles):
            sky += 1.0
    return direct / len(disk), sky / len(disk)


@njit(cache=True)
def _grain(p):
    # World-anchored growth rings and fine fibres along the table's long axis.
    x, y, z = p
    x += 0.0025 * np.sin(17 * y + 40 * x) + 0.0006 * np.sin(52 * y + 91 * x)
    ring = 1070 * np.hypot(x - 0.19, z - 0.42) + 1.6 * np.sin(140 * x) + 0.72 * np.sin(530 * x)
    broad = 0.059 * np.sin(81 * x + np.sin(130 * x + 3 * y)) + 0.028 * np.sin(
        270 * x + 1.5 * np.sin(39 * x)
    )
    fibre = np.sin(5800 * x + 3 * np.sin(1300 * x) + 41 * y)
    return (
        1.0 + broad + 0.036 * np.sin(ring) - 0.094 * (0.5 + 0.5 * np.cos(ring)) ** 8 + 0.029 * fibre
    )


@njit(cache=True, parallel=True)
def _render(
    image,
    depth,
    visible,
    eye,
    basis,
    focal,
    light,
    triangles,
    tree,
    normals,
    corners,
    albedo,
    finishes,
    disk,
):
    height, width = visible.shape
    for y in prange(height):
        for x in range(width):
            i = visible[y, x] - 1
            if i < 0:
                # Neutral backdrop, with no geometry or sensor return.
                value = 126.0 + 88.0 * y / height - 54.0 * (x / width - 0.5) ** 2
                for k in range(3):
                    image[y, x, k] = value + 4 * k
                continue
            dx, dy = (x - (width - 1) * 0.5) / focal, (y - (height - 1) * 0.5) / focal
            ray = _add(_vec(basis[2]), _add(_scale(basis[0], dx), _scale(basis[1], dy)))
            p = _add(eye, _scale(ray, depth[y, x]))
            view = _scale(_unit(ray), -1.0)
            n = _normal(p, triangles[i], corners[i], normals[i])
            if _dot(normals[i], view) < 0:
                n = _scale(n, -1.0)
            angle = 2 * np.pi * ((52.982 * ((0.06711056 * x + 0.00583715 * y) % 1.0)) % 1.0)
            direct, sky = _lighting(p, n, light, tree, triangles, disk, angle)
            # Broad reflected softboxes and a warm floor bounce in linear light.
            nv = max(0.0, min(1.0, _dot(n, view)))
            reflection = _add(_scale(n, 2 * nv), _scale(view, -1.0))
            metal = finishes[i] == 2
            wood = finishes[i] == 1
            matte = finishes[i] == 3
            fresnel = 0.04 + 0.96 * (1.0 - nv) ** 5
            key = max(0.0, _dot(reflection, light)) ** (42 if metal else 18)
            strip = max(0.0, _dot(reflection, (-0.808, 0.505, 0.303))) ** 12
            spec = (5.0 * key * direct + 2.8 * strip * sky + 0.32 * sky) * fresnel
            if matte or wood:
                spec *= 0.28
            grain = _grain(p) if wood else 1.0
            for k in range(3):
                base = albedo[i, k] * grain
                ambient = (0.35 + 0.115 * n[2] + 0.026 * k) * (0.10 + 0.90 * sky)
                color = base * (ambient + (0.93 - 0.056 * k) * direct) + spec
                if metal:
                    color = base * (0.35 + 0.65 * reflection[2] ** 2) * sky + spec * 3.0
                # Compress highlights smoothly before conversion to display RGB.
                if color > 0.72:
                    color = 1.0 - 0.28 * np.exp(-((color - 0.72) / 0.28))
                image[y, x, k] = 255.0 * max(0.0, color) ** (1.0 / 2.2) + 0.5


def shade(camera, samples, vertices, faces, colors, ids, materials, visible, depth, image):
    finishes = np.zeros(len(faces), np.int8)
    for label, name in (materials or {}).items():
        finishes[ids == label] = ("paint", "wood", "metal", "matte").index(name)
    triangles = vertices[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(1e-30, np.linalg.norm(normals, axis=1, keepdims=True))
    indices = faces.ravel().astype(np.intp)
    starts = np.concatenate(([0], np.bincount(indices, minlength=len(vertices)).cumsum()))
    corners = _corners(faces.astype(np.intp), normals, np.argsort(indices), starts)
    tree = _hierarchy(triangles.min(axis=1), triangles.max(axis=1))
    count = 24 if samples == 1 else 8
    angle = np.arange(count) * 2.399963229728653
    r = np.sqrt((np.arange(count) + 0.5) / count)
    disk = np.column_stack((r * np.cos(angle), r * np.sin(angle), np.sqrt(1.0 - r * r)))
    _render(
        image,
        depth,
        visible,
        camera.eye,
        camera.basis,
        camera.focal * samples,
        camera.basis.T @ camera.light,
        triangles,
        tree,
        normals,
        corners,
        (colors / 255.0) ** 2.2,
        finishes,
        disk,
    )
