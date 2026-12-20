"""Z-up terrain collision geometry in metres, shared by sensors and dynamics."""

import numpy as np

from .arm import _array
from .mesh import TriangleMesh
from .scene import Fixed


def heightfield(heights, spacing, *, origin=(0, 0, 0), friction=0.7, name="ground"):
    """Triangulate samples [y,x] along each cell's SW to NE diagonal."""
    z = np.asarray(heights, dtype=float)
    step = np.broadcast_to(np.asarray(spacing, dtype=float), (2,))
    if z.ndim != 2 or min(z.shape) < 2 or not np.isfinite(step).all() or np.any(step <= 0):
        raise ValueError("Expected a 2D grid of at least 2x2 and positive spacing")
    y, x = np.indices(z.shape)
    v = np.column_stack((x.ravel() * step[0], y.ravel() * step[1], z.ravel())) + _array(
        origin, (3,)
    )
    left = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
    w = z.shape[1]
    faces = left[:, None, None] + np.array([[0, 1, w + 1], [0, w + 1, w]])
    return TriangleMesh(v, faces.reshape(-1, 3), friction=friction, name=name)


def rough_ground(
    shape, spacing, *, seed, amplitude, slope=(0, 0), origin=(0, 0, 0), friction=0.7, name="ground"
):
    """Uniform bounded vertical noise around a plane with rise/run slopes."""
    if not 0 <= amplitude < np.inf or len(shape) != 2:
        raise ValueError("Expected a grid and a finite nonnegative amplitude")
    noise = np.random.default_rng(seed).uniform(-amplitude, amplitude, size=shape)
    y, x = np.indices(shape)
    dx, dy = _array(slope, (2,)) * np.broadcast_to(spacing, (2,))
    return heightfield(
        noise + dx * x + dy * y, spacing, origin=origin, friction=friction, name=name
    )


def stairs(count, rise, run, width, *, origin=(0, 0, 0), heading=0.0, friction=0.7, name="step"):
    """Return box treads with vertical risers. Heading in radians from +X."""
    if (
        type(count) is not int
        or count < 1
        or not all(0 < d < np.inf for d in (rise, run, width))
        or not np.isfinite(heading)
    ):
        raise ValueError("Expected positive step dimensions, count and finite heading")
    a, b = np.cos(heading), np.sin(heading)
    R = np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]])
    p = _array(origin, (3,))
    return tuple(
        Fixed(
            p + R @ [(i + 0.5) * run, 0, (i + 1) * rise / 2],
            half_extents=[run / 2, width / 2, (i + 1) * rise / 2],
            rotation=R,
            friction=friction,
            name=f"{name}_{i}",
        )
        for i in range(count)
    )
