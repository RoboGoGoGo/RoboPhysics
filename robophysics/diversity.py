"""Sample physical models independently of appearance and record matched control trials."""

import json
from xml.etree import ElementTree as ET

import numpy as np

from .task_config import TaskConfig, host
from .tasks import example
from .viewer import _ALTERNATIVES, _demo, _mesh

# Maximum radial displacement (metres). Stay within the support or open fingers.
_OFFSETS = {
    "team_lift": 0.003,
    "curved_pick": 0.001,
    "vacuum_pick": 0.0002,
    "tripod_pick": 0.006,
    "motor_lift": 0.012,
    "jaw_center": 0.009,
    "gripper": 0.012,
}
# Bounds for joint zero, in metres or radians as defined by the joint.
_JOINTS = {
    "soft_landing": (0.095, 0.17),
    "coil_lift": (0.0, 0.025),
    "snap_strip": (0.0, 0.007),
    "door": (-0.49, -0.31),
    "drawer": (0.0, 0.035),
}
TASKS = (*_OFFSETS, *_JOINTS, "push")


def sample_task(name, *, seed, reset=True, dynamics=True):
    """Return a complete JSON task. Independent streams permit one-factor comparisons."""
    if name not in TASKS:
        raise ValueError("No physics sampling profile for this task")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit physics seed")
    if type(reset) is not bool or type(dynamics) is not bool:
        raise ValueError("Expected boolean reset and dynamics switches")
    task = example(name)
    m = task["kwargs"]["scene"]["model"]
    arm = m.get("robot", {})
    objects = m["objects"]
    streams = np.random.SeedSequence([seed, *name.encode()]).spawn(3)
    pose, load, joint = [np.random.default_rng(s) for s in streams]
    if reset:
        if name in _OFFSETS:
            xy = objects[-1]["params"]["position"]
            radius = _OFFSETS[name] * np.sqrt(pose.random())
            theta = pose.uniform(-np.pi, np.pi)
            xy[0] += float(radius * np.cos(theta))
            xy[1] += float(radius * np.sin(theta))
        elif name in _JOINTS:
            arm["q"] = [pose.uniform(*_JOINTS[name])]
        else:
            objects[0]["params"]["position"][0] += pose.uniform(-0.02, 0.02)
    if not dynamics:
        return task

    members = [arm] if arm else m.get("team", {}).get("members", [])
    for arm in members:
        xml = ET.fromstring(arm["urdf"])
        for inertial in xml.iter("inertial"):
            # Uniform density change preserves the inertia tensor's shape and COM.
            scale = joint.uniform(0.85, 1.15)
            for part in ("mass", "inertia"):
                tag = inertial.find(part)
                for key, value in tag.items():
                    tag.set(key, str(float(value) * scale))
        for tag in xml.iter("dynamics"):
            if "damping" in tag.attrib:
                tag.set("damping", str(float(tag.get("damping")) * joint.uniform(0.7, 1.3)))
        arm["urdf"] = ET.tostring(xml, encoding="unicode")
        if "motor" in arm:
            arm["motor"]["time_constant"] *= joint.uniform(0.7, 1.4)
            arm["motor"]["delay"] = int(joint.integers(0, 5))
        if "series_motor" in arm:
            for field in ("resistance", "inductance", "stiffness"):
                arm["series_motor"][field] *= joint.uniform(0.85, 1.15)
        for cup in arm.get("cups", []):
            cup["tolerance"] = cup.get("tolerance", 0.0002) * joint.uniform(0.85, 1.35)
    for obj in objects:
        props = obj["params"]
        if obj["type"] == "drawer":
            props.update(
                mass=load.uniform(0.5, 1.1),
                friction=load.uniform(0.4, 1.8),
                damping=load.uniform(1, 3),
            )
        elif obj["type"] == "parallel_gripper":
            props.update(mass=load.uniform(0.075, 0.125), friction=load.uniform(0.45, 1.15))
        else:
            props["mass"] *= load.uniform(0.65, 1.45)
        if obj["type"] == "door":
            props["stiffness"] *= load.uniform(0.6, 1.5)
            props["damping"] *= load.uniform(0.6, 1.5)
        if obj["type"] in ("ball", "box"):
            if "material" in obj:
                m["materials"][obj["material"]]["friction"] *= load.uniform(0.6, 1.4)
            elif "body.0" not in m.get("surfaces", {}):
                props["friction"] = props.get("friction", 0.5) * load.uniform(0.6, 1.4)
            m.setdefault("contact_pairs", []).append(
                {
                    "sites": ["body.0", "floor"],
                    "friction": load.uniform(0.2, 0.85),
                    "kinetic": load.uniform(0.05, 0.2),
                }
            )
    for surface in [
        *m.get("surfaces", {}).values(),
        *(p for p in m.get("contact_pairs", []) if "floor" not in p["sites"]),
    ]:
        scale = load.uniform(0.6, 1.4)
        for key in ("friction", "kinetic"):
            if key in surface:
                surface[key] *= scale
        for key in ("stiffness", "damping"):
            if key in surface:
                surface[key] *= load.uniform(0.7, 1.3)
    if "network" in m:
        for field in ("stiffness", "damping", "break_strain", "contact_stiffness"):
            m["network"][field] *= load.uniform(0.8, 1.2)
    return task


def simulate(name, *, seed, reset=True, dynamics=True, paired=True, device="cpu", progress=None):
    """Run fresh physics and return viewer-compatible trajectories with interval impulses."""
    task = sample_task(name, seed=seed, reset=reset, dynamics=dynamics)
    task["kwargs"]["device"] = device
    config = TaskConfig.from_dict(task)
    trials = ("default", "comparison") if paired else ("default",)
    batch, spec = config.build(len(trials), seed=seed)
    camera = batch.camera(config.cameras[0], *config.camera_size)
    commands = np.repeat(
        np.array(_demo(name, batch, config.max_steps), dtype=float)[:, None, :], len(trials), axis=1
    )
    label, channel, value = _ALTERNATIVES[name]
    if paired:
        commands[:, 1, channel] = value
    spec.update(
        seed=seed,
        physics_dt_s=batch.world.dt,
        reset_varied=reset,
        dynamics_varied=dynamics,
        example=name,
        comparison={"label": label, "action": batch.action_names[channel], "value": value},
    )
    shared = {
        "example": name,
        "steps": config.max_steps,
        "task": config.task,
        "instruction": config.instruction,
        "hz": config.control_hz,
        "seed": seed,
        "device": device,
        "goal": batch.goal,
        "floor": task["kwargs"]["scene"]["model"].get("floor"),
        "names": batch.state_names,
        "actions": batch.action_names,
        "units": batch.units,
        "low": batch.low,
        "high": batch.high,
        "aliases": {v: k for k, v in batch.world.aliases.items()},
        "mesh": _mesh(camera),
    }
    runs = [dict(shared, frames=[], physics=dict(spec, trial=t)) for t in trials]
    state = host(batch.reset())
    for i in range(config.max_steps + 1):
        if progress is not None:
            progress(i, config.max_steps)
        events = []
        if i:
            values, rewards, hits = batch.step(commands[i - 1], contact_log=events)
            state = host(values)
        for j, run in enumerate(runs):
            origin, rotation = camera._poses(j)
            poses = np.column_stack((origin, rotation.reshape(len(origin), 9)))[1:]
            run["frames"].append(
                {
                    "step": i,
                    "time": i / config.control_hz,
                    "success": bool(hits[j]) if i else None,
                    "reward": float(rewards[j]) if i else None,
                    "action": commands[i - 1, j].tolist() if i else None,
                    "state": state[j].tolist(),
                    "poses": poses.tolist(),
                    "contacts": [e for tick in events for e in tick[j]],
                }
            )
    # Reject nonfinite motion, labels and impulses before any episode is published.
    json.dumps(runs, allow_nan=False)
    return runs
