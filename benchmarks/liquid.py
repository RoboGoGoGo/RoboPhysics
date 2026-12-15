"""Gravity-driven column collapse. Report volume drift and front location."""

import argparse
import json
from time import perf_counter

import numpy as np

from robophysics.liquid import Liquid


def collapse(n, duration, sound_speed, tensile_limit=0.0):
    # Initial column is 5 x 5 x 10 cm. Two points per axis per occupied cell.
    dx = 0.05 / n
    spacing = dx / 2
    points = (np.indices((2 * n, 2 * n, 4 * n)).reshape(3, -1).T + 0.5) * spacing
    liquid = Liquid(
        points,
        spacing**3,
        (6 * n, n, 3 * n),
        dx,
        sound_speed=sound_speed,
        tensile_limit=tensile_limit,
    )
    dt_limit = 0.25 * dx / (sound_speed + np.sqrt(2 * 9.81 * 0.1))
    steps = int(np.ceil(duration / dt_limit))
    dt = duration / steps
    start = perf_counter()
    peak = 0.0
    for _ in range(steps):
        liquid.step(dt)
        peak = max(peak, abs(liquid.ratio.mean() - 1))
    elapsed = perf_counter() - start
    return {
        "tensile_limit_Pa": tensile_limit,
        "dx_m": dx,
        "dt_s": dt,
        "particles": len(points),
        "steps": steps,
        "elapsed_s": elapsed,
        "particle_steps_s": int(len(points) * steps / elapsed),
        "mass_kg": liquid.mass,
        "volume_drift": float(liquid.ratio.mean() - 1),
        "peak_volume_drift": float(peak),
        "front_p99_m": np.quantile(liquid.x[:, 0], 0.99),
        "center_m": liquid.x.mean(axis=0).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--duration", type=float, default=0.12)
    p.add_argument("--sound-speed", type=float, default=10.0)
    p.add_argument("--tensile-limit", type=float, default=0.0, help="Maximum tension in Pa")
    args = p.parse_args()
    collapse(3, 0.001, args.sound_speed)
    for n in args.cells:
        print(
            json.dumps(collapse(n, args.duration, args.sound_speed, args.tensile_limit)), flush=True
        )


if __name__ == "__main__":
    main()
