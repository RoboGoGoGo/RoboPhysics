"""Measure bounded joint rollout throughput and approximation error on local URDFs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from robophysics.arm import dynamics
from robophysics.joint_batch import joint_rollout
from robophysics.urdf import load_urdf


def check(path, batch, steps, seed):
    model = load_urdf(path, geometry="none")
    n = len(model.joint_names)
    rng = np.random.default_rng(seed)
    dt = 0.001
    q = np.clip(rng.normal(0, 0.1, (batch, n)), *model.limits.T)
    v = np.zeros_like(q)
    commands = np.empty((batch, steps, n))
    # Bounded random acceleration targets around the initial gravity load.
    for i in range(batch):
        mass, bias, _, _ = dynamics(model.arm, q[i], v[i])
        accelerations = rng.uniform(-12.0, 12.0, ((steps + 15) // 16, n))
        cmds = accelerations.repeat(16, axis=0)[:steps] @ mass.T + bias
        commands[i] = np.clip(cmds, -model.effort, model.effort)
    ref = joint_rollout(model, q, v, commands, dt)
    # Replay a complete lane against the unbatched constrained solver.
    x, u = q[0], v[0]
    for k, cmd in enumerate(commands[0]):
        x, u, _ = model.step(x, u, cmd, dt)
        np.testing.assert_allclose(ref[0, k], [x, u], atol=1e-8, rtol=1e-7)
    for refresh in (1, 2, 4, 8):
        times = []
        for _ in range(5):
            start = perf_counter()
            result = joint_rollout(model, q, v, commands, dt, refresh=refresh)
            times.append(perf_counter() - start)
        delta = abs(result[:, :, 0] - ref[:, :, 0])
        if (
            np.any(abs(result[:, :, 1]) > model.speed + 1e-8)
            or np.any(result[:, :, 0] < model.limits[:, 0] - 1e-8)
            or np.any(result[:, :, 0] > model.limits[:, 1] + 1e-8)
        ):
            raise AssertionError("Joint bound violation")
        slide = model.arm.slide
        yield {
            "model": path.name,
            "joints": n,
            "batch": batch,
            "steps": steps,
            "dt_s": dt,
            "seed": seed,
            "refresh": refresh,
            "steps_per_second": int(steps * batch / np.median(times)),
            "max_angular_error_rad": float(delta[:, :, ~slide].max(initial=0)),
            "max_linear_error_m": float(delta[:, :, slide].max(initial=0)),
            "max_speed_excess": float((abs(result[:, :, 1]) - model.speed).max(initial=0)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch <= 0 or args.steps <= 0:
        parser.error("Positive batch and step counts required")
    for path in args.paths:
        for row in check(path, args.batch, args.steps, args.seed):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
