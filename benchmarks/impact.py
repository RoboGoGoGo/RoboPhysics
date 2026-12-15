"""Refine grid and timestep independently for a box entering a free liquid column."""

import argparse
import json

import numpy as np

from robophysics.liquid import Liquid
from robophysics.rigid import Body, step_bodies


def impact(n, substeps, tensile_limit=0.0):
    if n < 4 or substeps < 1:
        raise ValueError("Use at least four cells per width and a positive time subdivision")
    dx = 0.04 / n
    # A 64 g box approaches 64 g of water at 1 m/s across a 10 mm gap.
    # All material stays away from the tank edges throughout the 30 ms test.
    points = 0.08 + (np.indices((2 * n,) * 3).reshape(3, -1).T + 0.5) * dx * 0.5
    water = Liquid(points, (dx * 0.5) ** 3, (5 * n,) * 3, dx, tensile_limit=tensile_limit)
    box = Body(0.064, [0.05, 0.10, 0.10], half_extents=[0.02, 0.03, 0.03])
    box.velocity[0] = 1.0
    initial = box.mass * box.velocity
    steps = 30 * n * substeps
    dt = 0.03 / steps
    peak_drift = peak_error = 0.0
    for _ in range(steps):
        step_bodies([box], dt, gravity=(0.0, 0.0, 0.0), liquid=water)
        momentum = box.mass * box.velocity + water.mass * water.v.mean(axis=0)
        peak_error = max(peak_error, float(np.linalg.norm(momentum - initial)))
        peak_drift = max(peak_drift, float(abs(water.ratio.mean() - 1)))
    return {
        "tensile_limit_Pa": tensile_limit,
        "cells_per_width": n,
        "subdivision": substeps,
        "dt_s": dt,
        "box_speed_x_m_s": float(box.velocity[0]),
        "peak_momentum_error_N_s": peak_error,
        "final_volume_drift": float(water.ratio.mean() - 1),
        "peak_volume_drift": peak_drift,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=[4, 6, 8])
    parser.add_argument("--subdivide", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--tensile-limit", type=float, default=0.0, help="Maximum tension in Pa")
    args = parser.parse_args()
    for cells in args.cells:
        for factor in args.subdivide:
            print(
                json.dumps(impact(cells, factor, args.tensile_limit), allow_nan=False), flush=True
            )
