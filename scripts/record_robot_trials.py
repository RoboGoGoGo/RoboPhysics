"""Record paired robot task episodes with post-action labels and calibrated images."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from robophysics.sensors import contact_events
from robophysics.task_config import TaskConfig, host
from robophysics.tasks import example
from robophysics.viewer import _ALTERNATIVES, _demo

TASKS = (
    "vacuum_pick",
    "jaw_center",
    "motor_lift",
    "soft_landing",
    "tripod_pick",
    "snap_strip",
    "coil_lift",
    "curved_pick",
)


def put(archive, path, data):
    if not isinstance(data, bytes):
        data = json.dumps(data, indent=2, allow_nan=False) + "\n"
    archive.writestr(ZipInfo(path), data, compress_type=ZIP_DEFLATED)


def record_pair(archive, name, seed):
    config = TaskConfig.from_dict(example(name))
    batch, spec = config.build(2, seed=seed)
    camera = batch.camera("side", *config.camera_size)
    lens = camera.camera
    spec["camera"] = {
        "instances": camera.instances,
        "eye_m": lens.eye.tolist(),
        "world_to_camera_basis": lens.basis.tolist(),
        "center_px": lens.center.tolist(),
        "focal_px": float(lens.focal),
        "near_m": float(lens.near),
    }
    spec["seed"] = seed
    spec["aliases"] = batch.world.aliases
    label, channel, alternative = _ALTERNATIVES[name]
    spec["comparison"] = {
        "label": label,
        "action": batch.action_names[channel],
        "value": alternative,
    }
    put(archive, name + "/task.json", spec)
    actions = np.array(_demo(name, batch, config.max_steps), dtype=float)
    commands = np.stack([actions, actions], axis=1)
    commands[:, 1, channel] = alternative
    states = [host(batch.reset())]
    frames, events, times, rewards, success = [], [], [], [], []

    def sample():
        frames.append([camera.render(lane=i) for i in range(2)])
        events.append([contact_events(batch.world, lane=i) for i in range(2)])
        times.append(batch.world.time.copy())

    sample()
    for action in commands:
        state, reward, goal = batch.step(action)
        states.append(host(state))
        rewards.append(host(reward))
        success.append(host(goal))
        sample()
    for i, trial in enumerate(("default", "comparison")):
        payload = BytesIO()
        np.savez(
            payload,
            time_s=np.asarray(times)[:, i],
            state=np.asarray(states)[:, i],
            action=commands[:, i],
            reward=np.asarray(rewards)[:, i],
            success=np.asarray(success)[:, i],
            rgb=np.stack([f[i].rgb for f in frames]),
            depth_m=np.stack([f[i].depth for f in frames]),
            instance=np.stack([f[i].instance for f in frames]),
        )
        put(archive, f"{name}/{trial}.npz", payload.getvalue())
        put(archive, f"{name}/{trial}_contacts.json", [e[i] for e in events])
        yield {
            "task": name,
            "trial": trial,
            "steps": len(actions),
            "final_success": bool(success[-1][i]),
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.output, "x") as archive:
        trials = [result for name in TASKS for result in record_pair(archive, name, args.seed)]
        put(
            archive,
            "manifest.json",
            {
                "episodes": trials,
                "alignment": "action[t] is applied after observation t. reward[t] and success[t] describe observation t+1. Frame zero is reset.",
                "images": "RGB bytes and axial depth in metres from the physics camera. Zero depth and instance ID zero mean background.",
                "contacts": "One list per observation. Only the final physics tick of each control interval is reported. Impulses act on receiver.",
                "purpose": "Matched simulated examples. Both trials in each task share one reset. Keep each pair together in any dataset split.",
            },
        )
    print(f"Wrote {len(trials)} episodes to {args.output}")


if __name__ == "__main__":
    main()
