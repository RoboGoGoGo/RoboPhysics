"""Compare damping of a sinusoidal shear field at fixed grid spacing."""

import json

import numpy as np

from robophysics.liquid import Liquid


def trial(steps, residual_time):
    points = (np.indices((12, 12, 12)).reshape(3, -1).T + 0.5) * 0.005 + 0.04
    w = Liquid(points, 0.005**3, (14, 14, 14), 0.01, residual_time=residual_time, viscosity=0)
    frequency = 2 * np.pi / 0.04
    w.v[:, 0] = 0.1 * np.sin(frequency * w.x[:, 1])
    w.gradient[:, 0, 1] = 0.1 * frequency * np.cos(frequency * w.x[:, 1])

    def energy():
        # The quadratic stencil has second central moment dx²/4 on each axis.
        affine = (w.gradient**2).sum((1, 2)) * w.dx**2 / 4
        return 0.5 * w.mass * np.mean((w.v**2).sum(1) + affine)

    initial = energy()
    momentum = w.mass * w.v.mean(0)
    dt = 0.01 / steps
    peak_error = 0.0
    for _ in range(steps):
        w.step(dt, gravity=(0, 0, 0))
        peak_error = max(peak_error, np.linalg.norm(w.mass * w.v.mean(0) - momentum))
    return {
        "dt_s": dt,
        "residual_time_s": residual_time,
        "remaining_energy_fraction": float(energy() / initial),
        "peak_momentum_error_Ns": float(peak_error),
        "max_final_volume_error": float(np.max(abs(w.ratio - 1))),
    }


if __name__ == "__main__":
    for tau in (0.0, 0.002, 0.005):
        for n in (50, 100, 200):
            print(json.dumps(trial(n, tau), allow_nan=False), flush=True)
