"""Translate a pinned sheet and incoming slug together through one liquid cell."""

import json

import numpy as np

from robophysics.liquid import Liquid
from robophysics.sheet import Material, Sheet


def impact(offset_mm, tilt_deg, side):
    """Probe both sides with the same 64 g slug, at fixed separation and speed."""
    angle = np.deg2rad(tilt_deg)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    direction = side * matrix[:, 2]
    origin = 0.10 + offset_mm * 0.001 * matrix[:, 2]
    uv = np.array([[-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0]]) * 0.074
    sheet = Sheet(
        uv @ matrix.T + origin, [[0, 1, 2], [2, 1, 3]], Material(0.55, 0.0006, 1500, 0.0003)
    )
    sheet.pinned[:] = True
    points = (np.indices((8, 8, 8)).reshape(3, -1).T - 3.5) * 0.005
    water = Liquid(
        points @ matrix.T + origin - 0.038 * direction,
        0.005**3,
        (20, 20, 20),
        0.01,
        tensile_limit=1000,
    )
    water.v[:] = 0.75 * direction
    crossed = np.zeros(len(points), bool)
    impulse = np.zeros(3)
    start = water.mass * water.v.mean(0)
    for _ in range(340):
        sheet.step(0.00025, liquid=water, gravity=(0.0, 0.0, 0.0))
        impulse += sheet.liquid_impulses.sum(0)
        crossed |= (water.x - origin) @ direction > 0
    return {
        "tilt_deg": tilt_deg,
        "side": side,
        "offset_mm": offset_mm,
        "particles_crossed": int(crossed.sum()),
        "support_impulse_Ns": float(direction @ impulse),
        "momentum_error_Ns": float(np.linalg.norm(water.mass * water.v.mean(0) + impulse - start)),
    }


if __name__ == "__main__":
    for tilt in [0, 30, 45]:
        for side in [1, -1]:
            for offset in range(10):
                print(json.dumps(impact(offset, tilt, side), allow_nan=False), flush=True)
