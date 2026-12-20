"""Instantaneous planar or multi-ring laser scans against indexed RoboPhysics collision geometry."""

import numpy as np


def scan(
    scene, sensor_to_world, *, beams=360, min_range_m=0.05, max_range_m=20.0, elevations_deg=(0.0,)
):
    """Return metric ranges and separate shape IDs. Missing returns are inf and -1.

    The horizontal sweep starts on sensor +X, counterclockwise towards +Y,
    with no duplicate endpoint. The caller supplies geometry excluding the
    sensor carrier. Separate the first surface from out-of-range returns
    so a near obstruction cannot reveal the wall behind it.
    """
    angles_deg = tuple(elevations_deg)
    transform = np.asarray(sensor_to_world, dtype=float)
    if (
        not 1 <= len(angles_deg) <= 256
        or any(type(a) not in (float, int) or not -90 <= a <= 90 for a in angles_deg)
        or any(a >= b for a, b in zip(angles_deg, angles_deg[1:], strict=False))
        or type(beams) is not int
        or not 1 <= beams <= 65536
        or any(type(r) not in (int, float) for r in (min_range_m, max_range_m))
        or not 0 <= min_range_m < max_range_m < np.inf
        or transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], (0, 0, 0, 1), atol=1e-9, rtol=0)
    ):
        raise ValueError("Invalid LiDAR transform or sampling parameters")
    rotation = transform[:3, :3]
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError("Expected a rigid right-handed LiDAR frame")
    angles = np.arange(beams) * (2 * np.pi / beams)
    xy = np.column_stack((np.cos(angles), np.sin(angles))) @ rotation[:, :2].T
    rows = []
    for elevation in np.deg2rad(angles_deg):
        directions = np.cos(elevation) * xy + np.sin(elevation) * rotation[:, 2]
        ranges, labels = scene.raycast(transform[:3, 3], directions, far=max_range_m)
        invalid = (ranges < min_range_m) | (labels < 0)
        rows.append((np.where(invalid, np.inf, ranges), np.where(invalid, -1, labels)))
    if len(rows) == 1:
        return rows[0]
    return tuple(np.stack(values) for values in zip(*rows, strict=True))
