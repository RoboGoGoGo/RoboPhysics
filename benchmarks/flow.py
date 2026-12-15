"""Throughput and error of a periodic shear wave, excluding setup and JIT."""

import argparse
import json
from time import perf_counter

import numpy as np

from robophysics.flow import Fluid


def trial(n, steps, backend):
    if n < 8 or steps < 1:
        raise ValueError("Expected a side of at least eight and positive steps")
    dx, dt, nu = 0.01, 0.001, 0.01
    k = 2 * np.pi / (n * dx)
    init = np.zeros((1, n, 1, 3))
    init[0, :, 0, 0] = 0.05 * np.sin(np.arange(n) * k * dx)
    args = ((n, n, n), dx, dt, 1.2, nu, init)
    if backend == "cpu":
        grid = Fluid(*args)
    else:
        from robophysics.cuda_flow import CudaFluid

        grid = CudaFluid(*args, precision=backend)
    warmup = 5
    for _ in range(warmup):
        grid.step()
    start = perf_counter()
    for _ in range(steps):
        grid.step()
    seconds = perf_counter() - start
    density, u = grid.fields()
    expected = init * np.exp(-nu * k * k * dt * (steps + warmup))
    return {
        "backend": backend,
        "side": n,
        "timed_steps": steps,
        "warmup": warmup,
        "million_cells_s": steps * n**3 / seconds / 1e6,
        "ms_step": 1e3 * seconds / steps,
        "mass_relative_error": abs(density.mean() / 1.2 - 1),
        "max_velocity_error_m_s": float(np.max(abs(u - expected))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", nargs="+", choices=["cpu", "float32", "float64"], default=["cpu"]
    )
    parser.add_argument("--side", type=int, default=96)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    for mode in args.backend:
        print(json.dumps(trial(args.side, args.steps, mode), allow_nan=False), flush=True)
