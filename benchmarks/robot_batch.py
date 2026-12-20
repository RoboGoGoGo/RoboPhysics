"""End-to-end raw state throughput for the three-finger pickup."""

import argparse
from time import perf_counter

import numpy as np

from robophysics.task_config import TaskConfig, host
from robophysics.tasks import example
from robophysics.viewer import _demo


def run(size, device, fused=False):
    task = example("tripod_pick")
    task["kwargs"]["device"] = device
    config = TaskConfig.from_dict(task)
    batch, _ = config.build(size, fused=fused)
    env = batch.world
    stride = config.kwargs["scene"]["physics_hz"] // config.control_hz
    commands = np.array(_demo("tripod_pick", batch, config.max_steps))
    controls = np.repeat(commands[:, None], size, axis=1)
    controls[:, 1::2, 3] = 0
    actions = {"arm.target_q": env._array(controls)}
    fields = ("arm.q", "arm.v", "body.0.position")

    def simulate():
        return env.rollout(actions, stride=stride, fields=fields)

    simulate()
    env.reset()
    start = perf_counter()
    trace = simulate()
    elapsed = perf_counter() - start
    goal = batch.goal
    heights = host(trace["body.0.position"][-1, :, 2])
    solved = np.abs(heights - goal["target"]) <= goal["tolerance"]
    if not np.array_equal(solved, np.arange(size) % 2 == 0):
        raise RuntimeError("Unexpected grip or release outcome")
    print(
        device,
        size,
        "worlds",
        round(size * len(commands) * stride / elapsed),
        "physics ticks/s",
        round(size * len(commands) / elapsed),
        "controls/s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    for size in args.worlds:
        run(size, args.device, args.fused)
