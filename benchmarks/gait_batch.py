"""Generate varied quadruped torques and stance histories on one device."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.locomotion import dog
from robophysics.task_config import host
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def run(urdf, worlds, seconds, device, output, seed):
    if not 0.1 <= seconds < np.inf or worlds < 1:
        raise ValueError("Expected a positive world count and at least 100 ms")
    r = dog(urdf)
    dt = 0.001
    w = World(dt=dt, floor=0.0, floor_friction=1.0, iterations=8, **r.world_options(free_root=True))
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.7, 1.3, worlds)
    rho = rng.uniform(0.9, 1.1, worlds)
    b = WorldBatch(
        w,
        worlds,
        device=device,
        fused=device == "cuda",
        link_density=rho,
        friction_scale=mu,
        stop_passes=32,
    )
    if device == "cuda":
        b.capture()
    xp = b._xp
    array = b._array
    hz = array(rng.uniform(1.5, 3.0, (worlds, 1)))
    stride = array(rng.uniform(0.028, 0.054, (worlds, 1)))
    phase = array(np.array([0.0, np.pi, np.pi, 0.0]))
    sign = array(np.array([-1.0, -1.0, 1.0, 1.0]))
    pad = array(np.zeros((worlds, 6)))
    cap = array(r.effort[6:])
    feet = [f"probe.{i}" for i, n in enumerate(r.sphere_names) if n.endswith("_foot")]
    a = np.hypot(0.105, 0.19)
    c = np.hypot(0.105, 0.219)

    def goal(t):
        ph = t * 2 * np.pi * hz + phase
        ramp = min(t * 4, 1.0)
        dy = stride * xp.sin(ph) * ramp
        h = 0.409 - 0.037 * xp.clip(-xp.cos(ph), 0.0, 1.0) * ramp
        d = sign * xp.arccos(xp.clip((h * h + dy * dy - a * a - c * c) / (2 * a * c), -1.0, 1.0))
        hip = (
            xp.arctan2(dy, h)
            - xp.arctan2(c * xp.sin(d), a + c * xp.cos(d))
            - xp.arctan2(-sign * 0.105, sign * 0 + 0.19)
        )
        knee = (
            d
            - xp.arctan2(sign * 0.105, sign * 0 + 0.219)
            + xp.arctan2(-sign * 0.105, sign * 0 + 0.19)
        )
        return xp.stack([hip * 0, hip, knee], -1).reshape(worlds, 12)

    s = b.observe()

    def state():
        return xp.concatenate(
            [s["arm.q"], s["arm.v"], s["arm.base_rotation"].reshape(worlds, 9)], 1
        )

    trace = [state()]
    last = goal(0.0)
    efforts, forces = [], []
    steps = round(seconds / dt)
    start = perf_counter()
    for i in range(steps):
        target = goal(i * dt)
        tau = 180 * (target - s["arm.q"][:, 6:]) + 1.4 * ((target - last) / dt - s["arm.v"][:, 6:])
        last = target
        act = xp.clip(tau, -cap, cap)
        s = b.step({"arm.effort": xp.concatenate([pad, act], 1)})
        loads = {hit.receiver: hit.impulse[:, 2] / dt for hit in b.contacts if hit.other == "floor"}
        forces.append(xp.stack([loads[k] for k in feet], 1))
        efforts.append(act)
        trace.append(state())
    states = host(xp.stack(trace))
    loads = host(xp.stack(forces))
    actions = host(xp.stack(efforts))
    elapsed = perf_counter() - start
    if output:
        np.savez_compressed(
            output,
            states=states,
            foot_normal_N=loads,
            effort=actions,
            dt=dt,
            frequency_hz=host(hz),
            stride_m=host(stride),
            link_density=rho,
            friction_scale=mu,
            seed=seed,
            feet=feet,
            joints=r.joint_names,
        )
    return {
        "device": device,
        "worlds": worlds,
        "steps": steps,
        "seed": seed,
        "elapsed_s": elapsed,
        "ticks_per_s": round(steps * worlds / elapsed),
        "forward_quantiles_m": np.quantile(-states[-1, :, 1], [0.1, 0.5, 0.9]).tolist(),
        "fallen": int((states[:, :, -1].min(0) < 0.5).sum()),
        "airborne_ticks": int((loads.sum(2) < 1.0).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urdf", type=Path)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, default=47)
    print(json.dumps(run(**vars(p.parse_args()))))
