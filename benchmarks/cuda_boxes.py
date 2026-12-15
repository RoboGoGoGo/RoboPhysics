"""Time GPU box pushing and measure support, travel and failed worlds."""

import argparse
import json
from time import perf_counter

import torch

from robophysics.cuda_rigid import CudaBoxes


def trial(n, steps, precision):
    weights = torch.linspace(0.09, 0.18, n, device="cuda")
    b = CudaBoxes(weights, [0.016, 0.02, 0.025], radii=[0.004] * 6, precision=precision)
    b.position[:, 2] = 0.025
    probes = b.probes
    probes[:, :, 0] = probes.new_tensor([-0.004, 0.004, 0.0] * 2)
    probes[:, :, 2] = probes.new_tensor([0.021, 0.021, 0.029] * 2)
    probes[:, :3, 1] = -0.024
    probes[:, 3:, 1] = 0.05
    probes[:, :, 4] = 0.06
    b.capture()
    b.step()
    load = torch.zeros_like(weights, dtype=b.position.dtype)
    push = load.clone()
    vertical = load.clone()
    initial = b.velocity[:, 2].clone()
    torch.cuda.synchronize()
    begin = perf_counter()
    for _ in range(steps):
        probes[:, :, :3].add_(probes[:, :, 3:], alpha=b.dt)
        impulse = b.step(check=False)
        load += impulse[:, :8, 2].sum(-1)
        push += impulse[:, 8:, 1].sum(-1)
        vertical += impulse[:, 8:, 2].sum(-1)
    torch.cuda.synchronize()
    time = perf_counter() - begin
    error = (b.position[:, 1] - 0.06 * b.dt * (steps + 1)).abs()
    speed = b.velocity[:, 2].abs()
    active = (push > 0) & (load > 0)
    return {
        "worlds": n,
        "steps": steps,
        "precision": precision,
        "dt": b.dt,
        "iterations": b.iterations,
        "seconds": time,
        "world_steps_per_s": round(n * steps / time),
        "invalid": int(b.invalid.sum()),
        "loaded": int(active.sum()),
        "max_travel_error_m": float(error.max()),
        "max_vertical_speed_m_s": float(speed.max()),
        "max_vertical_balance_error": float(
            (
                (load + vertical - weights * (b.velocity[:, 2] - initial))
                / (steps * b.dt * weights * 9.81)
                - 1
            )
            .abs()
            .max()
        ),
        "mean_probe_vertical_weight_fraction": float(
            (vertical / (steps * b.dt * weights * 9.81)).mean()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", nargs="+", type=int, default=[1024, 8192, 32768])
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--precision", choices=["float32", "float64"], default="float32")
    args = parser.parse_args()
    if min(*args.worlds, args.steps) < 1:
        parser.error("Choose positive batch and step counts")
    print(torch.cuda.get_device_name())
    for count in args.worlds:
        report = trial(count, args.steps, args.precision)
        print(json.dumps(report, allow_nan=False), flush=True)
        if (
            report["invalid"]
            or report["loaded"] != count
            or report["max_vertical_balance_error"] > 1e-4
            or report["max_travel_error_m"] > 0.001
        ):
            raise RuntimeError("Invalid or missing contacts")
