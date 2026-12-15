"""Measure unforced tumble drift for a 250 g asymmetric box."""

import json
from time import perf_counter

import numpy as np

from robophysics.rigid import Body, step_bodies


def trial(method, dt, duration=4.0):
    b = Body(0.25, [0, 0, 0], half_extents=[0.01, 0.03, 0.04], rotation_method=method)
    initial = b.inertia * [6, 13, -10]
    b.angular_momentum[:] = initial
    energy = initial @ b._inverse_inertia() @ initial
    steps = round(duration / dt)
    peak = 0.0
    start = perf_counter()
    for _ in range(steps):
        step_bodies([b], dt, gravity=(0, 0, 0))
        p = b.angular_momentum
        change = p @ b._inverse_inertia() @ p / energy - 1.0
        peak = max(peak, abs(change))
    return {
        "method": method,
        "dt": dt,
        "steps": steps,
        "steps_per_s": round(steps / (perf_counter() - start)),
        "final_relative_energy_change": change,
        "peak_relative_energy_error": peak,
        "relative_momentum_error": np.linalg.norm(p - initial) / np.linalg.norm(initial),
    }


if __name__ == "__main__":
    for mode in ("frozen", "midpoint"):
        trial(mode, 0.002, 0.01)
        for dt in (0.004, 0.002, 0.001):
            print(json.dumps(trial(mode, dt)))
