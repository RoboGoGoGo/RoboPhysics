"""Time independent CUDA worlds and compare their final states to CPU rollouts."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from robophysics.cuda_elastic import CudaElastic
from robophysics.cuda_liquid import CudaLiquid
from robophysics.cuda_spheres import CudaSpheres
from robophysics.elastic import Elastic, SoftBody
from robophysics.liquid import Liquid
from robophysics.rigid import Body, step_bodies


def setup(kind, precision):
    if kind == "spheres":
        bodies = [
            Body(m, [0, 0, 0.02 + 0.04 * i], radius=0.02) for i, m in enumerate([0.2, 0.1, 0.15])
        ]
        bodies[2].velocity[:] = [0.02, -0.01, -0.1]
        dt = 0.001
        group = CudaSpheres(bodies, 8192, dt, precision=precision, floor=0)

        def advance():
            step_bodies(bodies, dt, floor=0, iterations=32)

        def reference():
            return np.stack([b.position for b in bodies])

        positions = group.position
        count = len(bodies)
    elif kind == "elastic":
        body = SoftBody.block([0.08, 0.04, 0.02], [8, 4, 2], Elastic.blatz_ko(120, 30000))
        body.pinned[:] = body.rest[:, 0] == 0
        dt = body.max_dt / 2
        group = CudaElastic(body, 512, dt, precision=precision)

        def advance():
            body.step(dt)

        def reference():
            return body.x

        positions = group.x
        count = len(body.cells)
    else:
        dx = 0.01
        points = (np.indices((8, 8, 16)).reshape(3, -1).T + 0.5) * dx / 2
        water = Liquid(points, (dx / 2) ** 3, (24, 4, 12), dx)
        dt = 0.0002
        group = CudaLiquid(water, 64, dt, precision=precision)

        def advance():
            water.step(dt)

        def reference():
            return water.x

        positions = group.x
        count = len(points)
    return group, positions, count, advance, reference


def measure(kind, steps, precision):
    group, x, count, advance, reference = setup(kind, precision)
    group.capture()
    group.step()
    advance()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(steps):
        group.step(check=False)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    start = perf_counter()
    for _ in range(steps):
        advance()
    serial = perf_counter() - start
    error = float((x.double() - torch.as_tensor(reference(), device=x.device)).abs().max())
    return {
        "kind": kind,
        "worlds": group.worlds,
        "items_per_world": count,
        "precision": precision,
        "steps": steps,
        "dt": group.dt,
        "elapsed_s": elapsed,
        "world_steps_s": round(group.worlds * steps / elapsed),
        "serial_cpu_steps_s": round(steps / serial),
        "invalid": int(group.invalid.sum()),
        "max_position_error_m": error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=["float32", "float64"], default="float32")
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Expected positive step count")
    print(json.dumps({"device": torch.cuda.get_device_name()}), flush=True)
    for kind in ["spheres", "elastic", "liquid"]:
        row = measure(kind, args.steps, args.precision)
        print(json.dumps(row, allow_nan=False), flush=True)
        if row["invalid"] or row["max_position_error_m"] > 1e-4:
            raise SystemExit(1)
