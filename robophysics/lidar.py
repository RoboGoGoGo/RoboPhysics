"""Instantaneous planar laser scans against indexed RoboPhysics collision geometry."""

import numpy as np


def scan(scene, sensor_to_world, *, beams=360, min_range_m=0.05, max_range_m=20.0):
    """Return metric ranges and separate shape IDs. Missing returns are inf and -1.

    The horizontal sweep starts on sensor +X, counterclockwise towards +Y,
    with no duplicate endpoint. The caller supplies geometry excluding the
    sensor carrier. Separate the first surface from out-of-range returns
    so a near obstruction cannot reveal the wall behind it.
    """
    transform = np.asarray(sensor_to_world, dtype=float)
    if (
        type(beams) is not int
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
    directions = np.column_stack((np.cos(angles), np.sin(angles))) @ rotation[:, :2].T
    ranges, labels = scene.raycast(transform[:3, 3], directions, far=max_range_m)
    invalid = (ranges < min_range_m) | (labels < 0)
    return np.where(invalid, np.inf, ranges), np.where(invalid, -1, labels)
