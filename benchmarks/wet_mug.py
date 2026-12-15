"""Drop 8 g of liquid into the LIBERO porcelain mug and measure the table load."""

import argparse
import json
from time import perf_counter

import numpy as np

from robophysics.liquid import Liquid
from robophysics.mesh import TriangleMesh
from robophysics.rigid import Body, step_bodies
from robophysics.solid import Solid


def drop(path, n, subdivision, margin=None, tensile_limit=0.0):
    if n < 4 or subdivision < 1:
        raise ValueError("Use at least four cells per width and a positive time subdivision")
    mesh = TriangleMesh.from_obj(path)
    solid = Solid(mesh)
    dx = 0.02 / n
    # World coordinates coincide with the OBJ frame. Keep the liquid away
    # from the tank walls so the table supplies the only support.
    origin = np.array([-0.065, -0.08, -0.02])
    floor = mesh.vertices[:, 2].min()
    cup = Body(0.24, solid.center, solid=solid)
    points = [0.005, -0.011, 0.024] + (np.indices((2 * n,) * 3).reshape(3, -1).T + 0.5) * dx / 2
    water = Liquid(
        points - origin,
        (dx / 2) ** 3,
        (8 * n, 8 * n, 7 * n),
        dx,
        mesh_margin=margin,
        tensile_limit=tensile_limit,
    )
    steps = 320 * n * subdivision
    dt = 0.16 / steps
    impulse = support = peak_error = peak_drift = 0.0
    below = np.zeros(len(points), dtype=bool)
    error = None
    # Run the first step before timing to exclude JIT compilation.
    for i in range(steps):
        if i == 1:
            start = perf_counter()
        try:
            hits = step_bodies([cup], dt, floor=floor, liquid=water, tank_origin=origin)
        except FloatingPointError as exc:
            error = str(exc)
            break
        up = cup.rotation @ solid.axes[2]
        height = (water.x + origin - cup.position) @ up + solid.center[2]
        below |= height < floor
        impulse -= water.body_impulses[0, 2]
        if i >= 3 * steps // 4:
            support += sum(hit.impulse[2] for hit in hits)
        momentum = water.mass * water.v[:, 2].mean()
        peak_error = max(peak_error, abs(momentum + water.mass * 9.81 * (i + 1) * dt - impulse))
        peak_drift = max(peak_drift, abs(water.ratio.mean() - 1))
    completed = steps if error is None else i
    rate = (completed - 1) / (perf_counter() - start) if completed > 1 else None
    return {
        "cells_per_width": n,
        "tensile_limit_Pa": tensile_limit,
        "mesh_margin_m": water.mesh_margin,
        "error": error,
        "duration_s": completed * dt,
        "steps_per_s": rate,
        "simulated_seconds_per_second": rate * dt if rate else None,
        "dt_s": dt,
        "peak_vertical_momentum_error_N_s": float(peak_error),
        "peak_volume_drift": float(peak_drift),
        "ever_below_base_fraction": float(below.mean()),
        "final_min_z_m": float(height.min()) if completed else None,
        "mean_table_load_N": float(support / 0.04) if error is None else None,
        "combined_weight_N": (cup.mass + water.mass) * 9.81,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("porcelain_mug_col_obj")
    parser.add_argument("--cells", nargs="+", type=int, default=[4, 6, 8])
    parser.add_argument("--subdivide", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--margin", type=float, help="Mesh margin in metres (default half a cell)")
    parser.add_argument("--tensile-limit", type=float, default=0.0, help="Maximum tension in Pa")
    args = parser.parse_args()
    failed = False
    for n in args.cells:
        for factor in args.subdivide:
            row = drop(args.porcelain_mug_col_obj, n, factor, args.margin, args.tensile_limit)
            print(json.dumps(row, allow_nan=False), flush=True)
            failed |= row["error"] is not None
    raise SystemExit(int(failed))
