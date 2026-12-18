"""Check water on a soft scale and the timing and impulse of a free impact."""

import argparse
import json

import numpy as np

from robophysics.elastic import Elastic, Maxwell, SoftBody
from robophysics.liquid import Liquid


def _column(n, cells, origin):
    dx = 0.04 / n
    x = (np.indices((2 * n,) * 3).reshape(3, -1).T + 0.5) * dx / 2 + origin
    return Liquid(x, (dx / 2) ** 3, cells, dx, tensile_limit=1000)


def scale(n):
    """A 40 mm water column covering a pad bonded to a rigid base."""
    b = SoftBody.block(
        (0.05, 0.05, 0.02),
        (4, 4, 2),
        Elastic(850, 5500, 16500),
        origin=(-0.005, -0.005, 0.02),
        split="alternating",
        branches=[Maxwell(0.004, 3600, 8200)],
    )
    b.pinned[:] = b.x[:, 2] == 0.02
    w = _column(n, (n, n, 3 * n), [0, 0, 0.04])
    dt = 0.00015
    weight = 9.81 * w.mass
    forces = []
    readings = []
    clearance = np.inf
    for _ in range(2000):
        support = b.step(dt, liquid=w)
        forces.append(-b.liquid_impulses[:, 2].sum() / dt)
        readings.append(support[:, 2].sum() / dt - b.mass.sum() * 9.81)
        # Conservative lower bound, even if the closest particle and the
        # highest vertex are on opposite sides of the pad.
        clearance = min(clearance, w.x[:, 2].min() - b.x[:, 2].max())
    return {
        "trial": "scale",
        "cells": n,
        "weight_N": weight,
        "mean_water_load_N": np.mean(forces[1000:]),
        "mean_tared_support_N": np.mean(readings[1000:]),
        "support_std_N": np.std(readings[1000:]),
        "minimum_clearance_mm": 1000 * clearance,
        "volume_change_pct": 100 * (w.ratio.mean() - 1),
    }


def impact(n, m, phase):
    """Translate a free water block and target together by a fraction of a cell."""
    shift = phase * 0.04 / n
    b = SoftBody.block(
        (0.08, 0.08, 0.02),
        (m, m, 2),
        Elastic(900, 7500, 18000),
        origin=np.array([0.06, 0.06, 0.11]) + shift,
        split="alternating",
    )
    w = _column(n, (5 * n,) * 3, np.array([0.08, 0.08, 0.05]) + shift)
    speed = 0.55
    w.v[:, 2] = speed
    initial = w.mass * w.v.mean(0)
    first = None
    peak = 0
    dt = 0.000125
    for i in range(440):
        b.step(dt, liquid=w, gravity=(0, 0, 0))
        if first is None and b.liquid_impulses[:, 2].sum() > 1e-12:
            first = dt * (i + 1)
        peak = max(peak, np.linalg.norm(initial - (w.mass * w.v.mean(0) + b.mass @ b.v)))
    if first is None:
        raise AssertionError("Missing impact")
    return {
        "trial": "impact",
        "cells": n,
        "elements_across_target": m,
        "grid_shift_cells": phase,
        "first_impulse_ms": first * 1000,
        "contact_delay_us": 1e6 * (first - 0.02 / speed),
        "solid_impulse_mNs": 1000 * (b.mass @ b.v[:, 2]),
        "peak_momentum_error_Ns": peak,
        "center_of_mass_travel_mm": 1000 * (b.mass @ (b.x - b.rest)[:, 2]) / b.mass.sum(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    for n in [4] if args.quick else [4, 6, 8]:
        print(json.dumps(scale(n), allow_nan=False), flush=True)
        for m in [4] if args.quick else [4, 8]:
            for phase in [0, 0.5] if args.quick else [0, 0.25, 0.5, 0.75]:
                print(json.dumps(impact(n, m, phase), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
