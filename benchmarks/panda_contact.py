"""Time Panda control and contact with a recorded full-arm trajectory."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from robophysics.panda import Panda
from robophysics.rigid import Body, PadCompliance
from robophysics.scene import Fixed, StaticScene


def measure(path, repeats):
    record = json.loads((path.parent / "manifest.json").read_text())
    cfg = record["config"]
    episode = record["episodes"][path.stem]
    if hashlib.sha256(path.read_bytes()).hexdigest() != episode["sha256"]:
        raise ValueError("Changed episode archive")
    cell = cfg.get("workcell", {})
    if cell.get("model") != "panda-links.v1" or repeats < 1:
        raise ValueError("Expected a full-arm recording and positive repeats")
    layout = next(c["layout"] for c in cfg["cases"] if c["id"] == episode["case"])
    pad = cfg.get("pad_compliance")
    env = Panda(
        dt=cfg["dt"],
        substeps=cfg["substeps"],
        iterations=cfg["iterations"],
        floor=cfg["floor"],
        rotation_method=cfg.get("rotation_method", "frozen"),
        scene=StaticScene([Fixed(cell["table_center"], half_extents=cell["table_half"])]),
        ground_plane=False,
        link_collisions=True,
        pad_compliance=PadCompliance(**pad) if pad else None,
    )
    extras = []
    if "green" in layout:
        g = layout["green"]
        extras.append(
            Body(
                g["mass"],
                [*g["xy"], env.floor + g["half_extents"][2]],
                half_extents=g["half_extents"],
                friction=g["friction"],
                rotation_method=env.rotation_method,
            )
        )
    primary = {k: layout[k] for k in ("xy", "mass", "half_extents", "friction")}

    def replay(actions):
        initial = env.reset(extra_bodies=extras, **primary)
        start = perf_counter()
        rows = [env.advance(a) for a in actions]
        elapsed = perf_counter() - start
        return initial, rows, elapsed

    with np.load(path, allow_pickle=False) as data:
        actions = data["action"]
        initial, rows, _ = replay(actions)
        for key in initial:
            np.testing.assert_array_equal(
                [initial[key], *(obs[key] for obs, _ in rows)], data[key], err_msg=key
            )
        np.testing.assert_array_equal([effort for _, effort in rows], data["effort"])
    steps = len(actions) * env.substeps
    rates = [steps / replay(actions)[2] for _ in range(repeats)]
    return {
        "episode_sha256": episode["sha256"],
        "steps": steps,
        "physics_steps_per_s": rates,
        "median_steps_per_s": float(np.median(rates)),
        "median_simulated_seconds_per_second": float(np.median(rates) * env.dt),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(measure(args.episode, args.repeats)))
