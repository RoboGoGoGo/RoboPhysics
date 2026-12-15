"""Liquid front versus Martin and Moyce (1952), Fig. 3, digitized by PySPH."""

import argparse
import ast
import hashlib
import json
from io import StringIO
from pathlib import Path

import numpy as np

from robophysics.liquid import Liquid


def measurements(source, case):
    # Read literal numeric tables only. Never import or run the external file.
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == f"mm_data_{case}":
                table = np.loadtxt(StringIO(ast.literal_eval(node.value)))
                if (
                    table.ndim != 2
                    or table.shape[1] != 2
                    or not np.isfinite(table).all()
                    or np.any(np.diff(table[:, 0]) <= 0)
                ):
                    raise ValueError("Invalid experimental table")
                return table.T
    raise ValueError("Missing Martin and Moyce data")


def evaluate(case, samples, n, sound_speed, drag, tensile_limit=0.0):
    # Width a, height 2a. Three cells span a free-slip transverse slice.
    a = (1.125 if case == 1 else 2.25) * 0.0254
    times, observed = samples
    seconds = times * np.sqrt(a / (2 * 9.81))
    dx = a / n
    points = (np.indices((2 * n, 6, 4 * n)).reshape(3, -1).T + 0.5) * (dx / 2)
    tank = Liquid(
        points,
        (dx / 2) ** 3,
        (17 * n, 3, 4 * n),
        dx,
        sound_speed=sound_speed,
        bed_drag=drag,
        tensile_limit=tensile_limit,
    )
    max_dt = 0.25 * dx / (sound_speed + np.sqrt(4 * 9.81 * a))
    t = 0.0
    front = []
    peak = 0.0
    for target in seconds:
        count = int(np.ceil((target - t) / max_dt))
        dt = (target - t) / count
        for _ in range(count):
            tank.step(dt)
            peak = max(peak, abs(tank.ratio.mean() - 1))
        t = target
        # Include half the initial point spacing to estimate the leading edge.
        front.append((tank.x[:, 0].max() + 0.25 * dx) / a)
    error = np.asarray(front) - observed
    return {
        "case": case,
        "bed_drag": drag,
        "tensile_limit_Pa": tensile_limit,
        "width_m": a,
        "cells_per_width": n,
        "samples": len(seconds),
        "relative_mae": np.mean(abs(error) / observed),
        "max_relative_error": np.max(abs(error) / observed),
        "rmse_m": a * np.sqrt(np.mean(error**2)),
        "peak_volume_drift": peak,
        "predicted_front_over_width": front,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cells", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--sound-speed", type=float, default=10.0)
    parser.add_argument("--tensile-limit", type=float, default=0.0, help="Maximum tension in Pa")
    parser.add_argument("--bed-drag", type=float, default=0.0)
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Choose bed drag on the smaller column at eight cells per width",
    )
    args = parser.parse_args()
    data = args.data.read_bytes()
    print(json.dumps({"sha256": hashlib.sha256(data).hexdigest(), "sound_speed": args.sound_speed}))
    drag = args.bed_drag
    if args.fit:
        scores = {}
        for candidate in (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
            run = evaluate(
                1, measurements(data, 1), 8, args.sound_speed, candidate, args.tensile_limit
            )
            scores[candidate] = run["relative_mae"]
        drag = min(scores, key=scores.get)
        print(json.dumps({"fit_relative_mae": scores, "chosen_drag": drag}), flush=True)
    for n in args.cells:
        for case in (1, 2):
            samples = measurements(data, case)
            row = evaluate(case, samples, n, args.sound_speed, drag, args.tensile_limit)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
