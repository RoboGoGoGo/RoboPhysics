"""Time paired, physically heterogeneous cooperative lifts including state readback."""

import argparse
import json
from time import perf_counter

import numpy as np

from robophysics.task_config import TaskConfig, host
from robophysics.tasks import example
from robophysics.viewer import _demo


def run(size, device, seed):
    rng = np.random.default_rng(seed)
    if size % 2 or size < 2:
        raise ValueError("Expected an even number of worlds")
    task = example("team_lift")
    task["kwargs"]["device"] = device
    config = TaskConfig.from_dict(task)
    params = {
        k: np.repeat(rng.uniform(lo, hi, size // 2), 2)
        for k, lo, hi in (
            ("body_density", 0.65, 1.6),
            ("link_density", 0.85, 1.15),
            ("friction_scale", 0.12, 1.3),
        )
    }
    batch, _ = config.build(size, fused=device == "cuda", dynamics=params)
    env = batch.world
    stride = config.kwargs["scene"]["physics_hz"] // config.control_hz
    commands = np.array(_demo("team_lift", batch, config.max_steps))
    actions = np.repeat(commands[:, None], size, axis=1)
    actions[:, 1::2, 3] = 0

    def simulate():
        trace = env.rollout(
            {"arm.target_q": actions}, stride=stride, fields=("arm.q", "arm.v", "body.0.position")
        )
        return host(trace["body.0.position"][-1, :, 2])

    first = simulate()
    env.reset()
    start = perf_counter()
    heights = simulate()
    elapsed = perf_counter() - start
    np.testing.assert_allclose(first, heights, atol=1e-10, rtol=0)
    success = np.abs(heights - batch.goal["target"]) <= batch.goal["tolerance"]
    if not success[::2].any() or success[1::2].any() or not np.isfinite(heights).all():
        raise RuntimeError("Unexpected control outcomes")
    return {
        "device": device,
        "worlds": size,
        "seed": seed,
        "paired_models": size // 2,
        "both_pads": int(success[::2].sum()),
        "one_pad": int(success[1::2].sum()),
        "seconds": elapsed,
        "physics_ticks_per_s": round(size * len(commands) * stride / elapsed),
        "controls_per_s": round(size * len(commands) / elapsed),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", dest="size", type=int, default=32)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=42)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
