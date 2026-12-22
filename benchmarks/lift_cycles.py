"""Measure autonomous lift, hold, set-down and retry sequences."""

import argparse
import json
from time import perf_counter

import numpy as np

from robophysics.collection import LiftCycles, lift_worlds
from robophysics.task_config import host


def run(worlds, cycles, device, seed, retries, patch_radius=0.005, friction_min=0.45):
    env, _ = lift_worlds(
        worlds, device=device, seed=seed, patch_radius=patch_radius, friction=(friction_min, 1.25)
    )
    weak = np.arange(worlds) % 2 == 1
    c = LiftCycles(env, cycles=cycles, retries=retries, weak_first=weak)
    start = perf_counter()
    lengths = 0
    xp = env._xp
    # Retain one set of statistics per world regardless of run length.
    causes = env._array(np.zeros((worlds, 5), dtype=np.int64))
    phases = env._array(np.arange(5))
    mass = env._world._bodies[0].mass * env._body_density
    gravity = env._array(np.array([0.0, 0.0, -9.81]))
    initial = c.obs["body.0.position"]
    anchor = initial[:, 2]
    peak = env._array(np.zeros((worlds, 5)))
    holds = 0
    for _i in range(c.max_steps):
        previous = c.obs["body.0.velocity"]
        row = c.step()
        lengths = lengths + row["valid"].sum()
        phase = row["phase"]
        causes += row["miss"][:, None] & (phase[:, None] == phases)
        holding = phase == 2
        holds = holds + holding.sum()
        position = c.obs["body.0.position"]
        q = c.obs["arm.q"]
        relative = position[:, 2] - (q[:, 0] + q[:, 2]) * 0.5
        anchor = xp.where((phase == 1) & (c.phase == 2), relative, anchor)
        # In free space the two pad reactions and gravity must account
        # for the payload's measured change in linear momentum.
        duration = c.stride * env.dt
        dv = c.obs["body.0.velocity"] - previous
        pad = row["force_N"]
        residual = mass * (dv - duration * gravity) + duration * pad.sum(1)
        lateral = position[:, :2] - initial[:, :2]
        measurements = xp.stack(
            [
                abs(position[:, 2] - 0.127) * holding,
                abs(relative - anchor) * holding,
                xp.sqrt((residual**2).sum(1)) * holding,
                xp.sqrt((lateral**2).sum(1)) * row["placed"],
                xp.maximum(abs(pad[:, 0, 0]), abs(pad[:, 1, 0])) * row["valid"],
            ],
            1,
        )
        peak = xp.maximum(peak, measurements)
        if (c.phase >= 6).all():
            break
    else:
        raise RuntimeError("Incomplete lanes")
    done = host(c.phase) == 6
    missed = host(c.errors)
    height, slip, imbalance, drift, force = host(peak).max(axis=0).tolist()
    transitions = int(host(lengths))
    elapsed = perf_counter() - start
    return {
        "worlds": worlds,
        "cycles": cycles,
        "device": device,
        "seed": seed,
        "patch_radius": patch_radius,
        "friction_min": friction_min,
        "retries": retries,
        "weak_first": int(weak.sum()),
        "completed": int(done.sum()),
        "failed": int((~done).sum()),
        "recovered": int((done & (missed > 0)).sum()),
        "recovered_weak": int((done & weak).sum()),
        "placements": int(host(c.completed).sum()),
        "transitions": transitions,
        "valid_world_steps_per_s": transitions * c.stride / elapsed,
        "misses_by_phase": host(causes.sum(0)).tolist(),
        "hold_intervals": int(host(holds)),
        "peak_hold_height_error_m": height,
        "peak_hold_slip_m": slip,
        "peak_hold_impulse_error_Ns": imbalance,
        "peak_placement_drift_m": drift,
        "peak_pad_force_N": force,
        "control_steps": _i + 1,
        "elapsed_s": elapsed,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {"worlds": 8, "cycles": 3, "seed": 37, "retries": 2}.items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--patch-radius", type=float, default=0.005)
    p.add_argument("--friction-min", type=float, default=0.45)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
