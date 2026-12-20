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
    causes = []
    for _i in range(c.max_steps):
        row = c.step()
        lengths = lengths + row["valid"].sum()
        causes.append((row["phase"] + 1) * row["miss"])
        if (c.phase >= 6).all():
            break
    else:
        raise RuntimeError("Incomplete lanes")
    done = host(c.phase) == 6
    missed = host(c.errors)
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
        "transitions": int(host(lengths)),
        "misses_by_phase": np.bincount(host(env._xp.stack(causes)).ravel(), minlength=6)[
            1:
        ].tolist(),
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
