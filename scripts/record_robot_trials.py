"""Record paired robot task episodes with post-action labels and calibrated images."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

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


def variant_task(name, seed, index):
    """Reproducible small perturbations. Every pair uses one complete shared model."""
    task = example(name)
    if not index:
        return task
    rng = np.random.default_rng([seed, index, *name.encode()])
    scene = task["kwargs"]["scene"]
    model = scene["model"]
    robot = model["robot"]
    xml = ET.fromstring(robot["urdf"])
    for inertial in xml.iter("inertial"):
        scale = rng.uniform(0.9, 1.1)
        for part in ("mass", "inertia"):
            tag = inertial.find(part)
            for k, value in tag.items():
                tag.set(k, str(float(value) * scale))
    robot["urdf"] = ET.tostring(xml, encoding="unicode")
    for obj in model.get("objects", []):
        props = obj["params"]
        props["mass"] *= rng.uniform(0.85, 1.15)
        props["friction"] = props.get("friction", 0.5) * rng.uniform(0.8, 1.2)
    for surface in model.get("surfaces", {}).values():
        factor = rng.uniform(0.8, 1.2)
        for k in ("friction", "kinetic"):
            if k in surface:
                surface[k] *= factor
        if "stiffness" in surface:
            surface["stiffness"] *= rng.uniform(0.9, 1.1)
    if "network" in model:
        model["network"]["stiffness"] *= rng.uniform(0.9, 1.1)
    if "series_motor" in robot:
        robot["series_motor"]["resistance"] *= rng.uniform(0.9, 1.1)
    if "motor" in robot:
        robot["motor"]["time_constant"] *= rng.uniform(0.9, 1.1)
    camera = scene["cameras"]["side"]
    camera["eye"] = (np.array(camera["eye"]) + rng.uniform(-0.015, 0.015, 3)).tolist()
    return task


def record_pair(archive, name, seed, index=0):
    folder = f"variants/{index:04d}/{name}" if index else name
    config = TaskConfig.from_dict(variant_task(name, seed, index))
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
    spec["variant"] = index
    spec["physics_dt_s"] = batch.world.dt
    put(archive, folder + "/task.json", spec)
    actions = np.array(_demo(name, batch, config.max_steps), dtype=float)
    commands = np.stack([actions, actions], axis=1)
    commands[:, 1, channel] = alternative
    states = [host(batch.reset())]
    frames, events, times, rewards, success = [], [], [], [], []

    physical = []

    def sample(log):
        physical.append(batch.world.observe())
        frames.append([camera.render(lane=i) for i in range(2)])
        events.append([[event for tick in log for event in tick[i]] for i in range(2)])
        times.append(batch.world.time.copy())

    sample([])
    for action in commands:
        log = []
        state, reward, goal = batch.step(action, contact_log=log)
        states.append(host(state))
        rewards.append(host(reward))
        success.append(host(goal))
        sample(log)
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
            **{"physics." + k: np.stack([host(x[k])[i] for x in physical]) for k in physical[0]},
        )
        put(archive, f"{folder}/{trial}.npz", payload.getvalue())
        put(archive, f"{folder}/{trial}_contacts.json", [e[i] for e in events])
        yield {
            "task": name,
            "folder": folder,
            "variant": index,
            "trial": trial,
            "steps": len(actions),
            "final_success": bool(success[-1][i]),
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--variants", type=int, default=0, help="Additional randomized pairs per task")
    args = cli.parse_args()
    if args.variants < 0 or args.seed < 0:
        cli.error("Expected nonnegative variants and seed")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.output, "x") as archive:
        trials = [
            result
            for index in range(args.variants + 1)
            for name in TASKS
            for result in record_pair(archive, name, args.seed, index)
        ]
        put(
            archive,
            "manifest.json",
            {
                "episodes": trials,
                "format": "robophysics.paired-trials/2",
                "physics": "physics.* fields are privileged simulator state aligned with observations. Keep them separate from policy inputs.",
                "alignment": "action[t] is applied after observation t. reward[t] and success[t] describe observation t+1. Frame zero is reset.",
                "images": "RGB bytes and axial depth in metres from the physics camera. Zero depth and instance ID zero mean background.",
                "contacts": "One list per observation. Each list contains all physics ticks after the previous observation through this observation. Impulses act on receiver.",
                "purpose": "Matched simulated examples. Both trials in each task share one reset. Keep each pair together in any dataset split.",
            },
        )
    print(f"Wrote {len(trials)} episodes to {args.output}")


if __name__ == "__main__":
    main()
