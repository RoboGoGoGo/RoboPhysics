"""Measure two-way transfer from a 64 g liquid block hitting a free membrane."""

import json

import numpy as np

from robophysics.liquid import Liquid
from robophysics.sheet import Material, Sheet


def trial(n, m):
    dx = 0.04 / n
    points = (np.indices((2 * n,) * 3).reshape(3, -1).T + 0.5) * dx / 2 + [0.06, 0.06, 0.04]
    tank = Liquid(points, (dx / 2) ** 3, (4 * n,) * 3, dx)
    tank.v[:, 2] = 0.5
    grid = np.indices((m + 1, m + 1)).reshape(2, -1).T * 0.08 / m + 0.04
    vertices = np.column_stack((grid, np.full(len(grid), 0.085)))
    faces = []
    for i in range(m):
        for j in range(m):
            p = i * (m + 1) + j
            faces.extend([(p, p + 1, p + m + 1), (p + 1, p + m + 2, p + m + 1)])
    membrane = Sheet(vertices, faces, Material(0.3, 0.0005, 1500.0, 0.001))

    def total():
        return tank.mass * tank.v.mean(0) + membrane.mass @ membrane.v

    initial = total()
    peak_error, peak_volume = 0.0, 0.0
    count = 80 * n
    for _ in range(count):
        membrane.step(0.02 / count, liquid=tank, gravity=[0.0, 0.0, 0.0])
        peak_error = max(peak_error, np.linalg.norm(total() - initial))
        peak_volume = max(peak_volume, abs(tank.ratio.mean() - 1))
    return {
        "cells": n,
        "sheet_elements_per_side": m,
        "peak_momentum_error_Ns": peak_error,
        "peak_relative_volume_change": peak_volume,
        "center_lift_m": membrane.x[len(grid) // 2, 2] - 0.085,
        "sheet_vertical_momentum_Ns": membrane.mass @ membrane.v[:, 2],
    }


if __name__ == "__main__":
    for n in (4, 8, 12):
        for m in (4, 8):
            print(json.dumps(trial(n, m), allow_nan=False), flush=True)
