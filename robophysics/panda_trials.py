# Copyright 2026 RoboGoGoGo contributors. SPDX-License-Identifier: Apache-2.0
# Adapted from RoboScenario 319bbc3, src/roboscenario/panda_physics.py
"""Collect and replay goal-matched Panda manipulation episodes on RoboPhysics."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

GOALS = {
    "blue": "Place the package on the blue target.",
    "orange": "Place the package on the orange target.",
    "still": "Keep still.",
}
CHOICES = {
    f"{color}-{target}": f"Place the {color} package on the {target} target."
    for color in ("red", "green")
    for target in ("blue", "orange")
} | {"still": GOALS["still"]}
# Keep the original identifier so existing recordings still replay.
SCHEMA = "roboscenario.panda-transfer.v1"
STEPS = 92
OBS = ("time", "q", "v", "tcp", "forces", "object", "rotation", "velocity", "angular_momentum")
BODY_SHAPES = {
    "body_position": (2, 3),
    "body_rotation": (2, 3, 3),
    "body_velocity": (2, 3),
    "body_angular_momentum": (2, 3),
    "body_forces": (2, 4),
}


def layout(seed, *, revision=2):
    rng = np.random.default_rng(seed)
    side = 1 if revision == 1 or seed % 2 == 0 else -1
    scene = {
        "xy": [rng.uniform(0.285, 0.345), rng.uniform(-0.018, 0.018)],
        "mass": rng.uniform(0.09, 0.18),
        "friction": rng.uniform(0.45, 0.85),
        "half_extents": [0.016, rng.uniform(0.017, 0.022), 0.025],
        "targets": {
            name: [rng.uniform(0.29, 0.34), sign * rng.uniform(0.085, 0.115)]
            for name, sign in (("blue", -side), ("orange", side))
        },
    }
    if revision == 3:
        # Counterbalance package and destination sides independently over four seeds.
        red, green = (0.265, 0.365) if seed % 4 < 2 else (0.365, 0.265)

        def xy(x):
            return [x + rng.uniform(-0.009, 0.009), rng.uniform(-0.014, 0.014)]

        scene["xy"] = xy(red)
        scene["green"] = {
            "xy": xy(green),
            "mass": rng.uniform(0.09, 0.18),
            "friction": rng.uniform(0.45, 0.85),
            "half_extents": [0.016, rng.uniform(0.017, 0.022), 0.025],
        }
    return scene


def plan(seed, train, test, *, revision=2, development=0):
    """Reserve disjoint layout ranges before any teacher or policy rollout."""
    if (
        any(type(n) is not int for n in (seed, train, development, test))
        or min(seed, development) < 0
        or min(train, test) < 1
        or revision not in (1, 2, 3)
    ):
        raise ValueError("Expected nonnegative seed/development and positive train/test sizes")
    cases = []
    for i in range(train + development + test):
        split = "train" if i < train else "development" if i < train + development else "test"
        cases.append(
            {
                "id": f"layout-{seed + i}",
                "seed": seed + i,
                "split": split,
                "layout": layout(seed + i, revision=revision),
            }
        )
    return cases


def _check_schedule(cases, revision, reserved_goal):
    if reserved_goal is not None and (
        revision != 3 or reserved_goal not in CHOICES or reserved_goal == "still"
    ):
        raise ValueError("Reserve one object-destination pair in a two-package collection")
    counts = {s: sum(c["split"] == s for c in cases) for s in ("train", "development", "test")}
    if not counts["train"] or not counts["test"]:
        raise ValueError("Missing split")
    if cases != plan(cases[0]["seed"], revision=revision, **counts):
        raise ValueError("Case schedule or physical split changed")
    return counts


def episode_split(case, goal, reserved_goal):
    """A reserved pair stays out of training and development on every layout."""
    return "test" if goal == reserved_goal else case["split"]


def reset(env, scene):
    extras = []
    if "green" in scene:
        from robophysics.rigid import Body

        g = scene["green"]
        extras.append(
            Body(
                g["mass"],
                [*g["xy"], env.floor + g["half_extents"][2]],
                half_extents=g["half_extents"],
                friction=g["friction"],
                rotation_method=env.rotation_method,
            )
        )
    return env.reset(
        extra_bodies=extras,
        **{key: scene[key] for key in ("xy", "mass", "friction", "half_extents")},
    )


def selection(scene, goal):
    if "green" not in scene or goal == "still":
        return 0, scene, goal
    if goal not in CHOICES:
        raise ValueError("Unknown package or destination")
    color, target = goal.split("-")
    return (1, scene["green"], target) if color == "green" else (0, scene, target)


def camera_settings(size):
    return {
        "renderer": "robophysics.pinhole.v1",
        "eye": [0.7, 0.0, 0.91],
        "target": [0.315, 0.0, 0.36],
        "up": [0.0, 0.0, 1.0],
        "fovy": 42.0,
        "near": 0.005,
        "size": size,
        "pixel_centers": "integer",
        "depth": "axial_m",
        "background": 0,
    }


class Camera:
    """Native CPU RGB, axial depth and instance IDs from the same physical state."""

    def __init__(self, env, size):
        from robophysics.camera import Pinhole
        from robophysics.panda_camera import PandaCamera

        cfg = camera_settings(size)
        pinhole = Pinhole(
            size, size, cfg["eye"], cfg["target"], up=cfg["up"], fovy=cfg["fovy"], near=cfg["near"]
        )
        self.renderer = PandaCamera(env, camera=pinhole)

    def configure(self, scene):
        self.renderer.configure(scene["targets"])

    def capture(self, obs):
        return self.renderer.capture(obs)

    def frame(self, obs):
        return self.capture(obs).rgb


def teacher(scene, goal, obs, floor, *, grip=12.0):
    """Privileged task-space teacher. Only commands the robot actuators."""
    if goal == "still":
        return np.tile(np.r_[obs["tcp"], 0.0], (STEPS, 1))
    _, package, target = selection(scene, goal)
    x, y = package["xy"]
    a, b = scene["targets"][target]
    z = floor + package["half_extents"][2]
    commands = [
        (16, [x, y, z, -6.0]),
        (10, [x, y, z, grip]),
        (12, [x, y, z + 0.08, grip]),
        (17, [a, b, z + 0.08, grip]),
        (12, [a, b, z + 0.001, grip]),
        (11, [a, b, z + 0.001, -7.0]),
        (14, [a, b, z + 0.085, -7.0]),
    ]
    return np.repeat([row for _, row in commands], [n for n, _ in commands], axis=0)


def measure(arrays, scene, goal, floor):
    """Score an observed trajectory without consulting actions or teacher phases."""
    selected, package, target = selection(scene, goal)
    pos, forces, velocity = arrays["object"], arrays["forces"], arrays["velocity"]
    disturbance = {}
    clear = True
    if "green" in scene:
        pos = arrays["body_position"][:, selected]
        velocity = arrays["body_velocity"][:, selected]
        forces = np.column_stack((arrays["body_forces"][:, selected, :3], arrays["forces"][:, 3]))
        other = 1 - selected
        check = slice(None) if goal == "still" else other
        centers = arrays["body_position"][:, check]
        rotations = arrays["body_rotation"][:, check]
        drift = np.linalg.norm(centers - centers[0], axis=-1).max()
        angle = 2 * np.arcsin(
            min(1.0, np.linalg.norm(rotations - rotations[0], axis=(-2, -1)).max() / np.sqrt(8))
        )
        contact = arrays["body_forces"][:, check][..., [0, 1, 3]].max()
        clear = drift < 0.001 and angle < np.deg2rad(2) and contact < 0.05
        disturbance = {
            "unrequested_motion_m": float(drift),
            "unrequested_rotation_rad": float(angle),
            "unrequested_contact_N": float(contact),
            "undisturbed": bool(clear),
        }
    if "link_loads" in arrays:
        loads = arrays["link_loads"]
        grips = (
            arrays["body_forces"][:, :, :2].sum(axis=(1, 2))
            if "body_forces" in arrays
            else forces[:, :2].sum(axis=1)
        )
        contact = max(0.0, float(np.max(loads[:, :, 0].sum(axis=1) - grips)))
        structure = float(loads[:, :, 1:3].sum(axis=(1, 2)).max())
        self_load = float(loads[:, :, 3].sum(axis=1).max() / 2)
        disturbance.update(
            nonpad_contact_N=contact, structure_contact_N=structure, self_contact_N=self_load
        )
        clear = clear and max(contact, structure, self_load) < 0.05
    lift = pos[:, 2] - pos[0, 2]
    motion = np.linalg.norm(pos - pos[0], axis=1)
    robot_motion = abs(arrays["q"] - arrays["q"][0]).max()
    base = {
        **disturbance,
        "peak_lift_m": float(lift.max()),
        "object_motion_m": float(motion.max()),
        "max_joint_change": float(robot_motion),
        "pad_table_N": float(forces[:, 3].max()),
    }
    if goal == "still":
        return {**base, "success": bool(clear and motion.max() < 0.001 and robot_motion < 0.001)}
    dist = np.linalg.norm(pos[-6:, :2] - scene["targets"][target], axis=1)
    supported = (forces[:, :2].min(axis=1) > 0.1) & (lift > 0.045) & (forces[:, 2] < 0.05)
    resting = (
        np.max(abs(pos[-6:, 2] - floor - package["half_extents"][2])) < 0.002
        and np.linalg.norm(velocity[-6:], axis=1).max() < 0.005
        and forces[-6:, 2].min() > 0.1
        and forces[-6:, :2].max() < 0.05
        and np.min(arrays["tcp"][-6:, 2] - pos[-6:, 2]) > 0.04
    )
    return {
        **base,
        "target_error_m": float(dist.max()),
        "settled": bool(resting),
        "supported_frames": int(supported.sum()),
        "success": bool(
            resting
            and clear
            and supported.sum() >= 4
            and dist.max() < 0.012
            and forces[:, 3].max() < 0.05
            and lift.min() > -0.002
        ),
    }


def execute(env, camera, actions):
    if np.shape(actions) != (STEPS, 4) or not np.isfinite(actions).all():
        raise ValueError("Expected a finite control sequence")
    history = [env.observe()]
    images = [camera.capture(history[0])] if camera else []
    efforts = []
    for a in actions:
        obs, trace = env.advance(a)
        history.append(obs)
        efforts.append(trace)
        if camera:
            images.append(camera.capture(obs))
    out = {k: np.stack([obs[k] for obs in history]) for k in history[0]}
    out.update(action=np.asarray(actions), effort=np.stack(efforts))
    if images:
        for field in ("rgb", "depth", "instance"):
            out[field] = np.stack([getattr(frame, field) for frame in images])
    return out


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start_hash(arrays):
    extra = BODY_SHAPES if "body_position" in arrays else ()
    if "link_loads" in arrays:
        extra = (*extra, "link_loads")
    sensors = ("rgb", "depth", "instance") if "depth" in arrays else ("rgb",)
    return hashlib.sha256(
        b"".join(arrays[k][0].tobytes() for k in (*OBS, *extra, *sensors))
    ).hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


PAD_MODEL = {"stiffness": 40000.0, "damping": 20.0}
PATCH_MODEL = {**PAD_MODEL, "patch_radius": 0.002}
PHYSICS_HZ = (500, 1000, 2000)
CONTROL_HZ = 25
WORKCELL = {
    "model": "panda-links.v1",
    "table_center": [0.35, 0.0, 0.335],
    "table_half": [0.25, 0.32, 0.025],
    "load_channels": ["payload", "fixture", "plane", "self"],
}


def _robot(pad_model, substeps, workcell=None, rotation_method="midpoint"):
    from robophysics.panda import Panda
    from robophysics.rigid import PadCompliance

    scene = None
    if workcell:
        from robophysics.scene import Fixed, StaticScene

        scene = StaticScene(
            [Fixed(workcell["table_center"], half_extents=workcell["table_half"], name="bench")]
        )
    return Panda(
        scene=scene,
        link_collisions=bool(workcell),
        rotation_method=rotation_method,
        ground_plane=not workcell,
        dt=1.0 / (CONTROL_HZ * substeps),
        substeps=substeps,
        pad_compliance=None if pad_model is None else PadCompliance(**pad_model),
    )


def _start_worker(function, size, pad_model, substeps, workcell, rotation_method):
    global _worker
    env = _robot(pad_model, substeps, workcell, rotation_method)
    camera = Camera(env, size)
    _worker = function, env, camera


def _worker_trial(job):
    function, env, camera = _worker
    return function(env, camera, job)


def rendered_trials(
    function,
    jobs,
    size,
    revision,
    workers,
    *,
    pad_model=None,
    substeps=20,
    workcell=None,
    rotation_method="midpoint",
):
    """Run independent robots and cameras and return results in schedule order."""

    if workers < 1:
        raise ValueError("Expected a positive worker count")
    if not jobs:
        return
    if workers == 1:
        env = _robot(pad_model, substeps, workcell, rotation_method)
        camera = Camera(env, size)
        for job in jobs:
            yield function(env, camera, job)
        return
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(
        min(len(jobs), workers),
        mp_context=get_context("spawn"),
        initializer=_start_worker,
        initargs=(function, size, pad_model, substeps, workcell, rotation_method),
    ) as pool:
        yield from pool.map(_worker_trial, jobs)


def _record(env, camera, job):
    target, scene, entry = job
    try:
        obs = reset(env, scene)
        camera.configure(scene)
        actions = teacher(
            scene, entry["goal"], obs, env.floor, grip=0.5 if entry["control"] else 12.0
        )
        data = execute(env, camera, actions)
        result = measure(data, scene, entry["goal"], env.floor)
        with target.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **data)
        os.replace(target.with_suffix(".tmp"), target)
        entry.update(
            status="success" if result["success"] else "failure",
            measurements=result,
            sha256=digest(target),
            start=start_hash(data),
        )
    except Exception as exc:
        entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
    return target.stem, entry


def collect(
    path,
    cases,
    size,
    *,
    resume=False,
    workers=1,
    compliant_pads=False,
    physics_hz=500,
    finite_pads=False,
    link_collisions=False,
    reserved_goal=None,
):
    if finite_pads and compliant_pads:
        raise ValueError("Choose one pad model")
    if type(physics_hz) is not int or physics_hz not in PHYSICS_HZ:
        raise ValueError("Unsupported physics frequency")
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    if (
        not cases
        or len({c["id"] for c in cases}) != len(cases)
        or any(c["id"] != f"layout-{c['seed']}" or not isinstance(c["seed"], int) for c in cases)
    ):
        raise ValueError("Expected distinct scheduled layout IDs")

    revision = 3 if "green" in cases[0]["layout"] else 2
    counts = _check_schedule(cases, revision, reserved_goal)
    goals = CHOICES if revision == 3 else GOALS
    weak = next(iter(goals))
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "manifest.json"
    config = {
        "schema": SCHEMA,
        "scene_revision": revision,
        "camera": camera_settings(size),
        "cases": cases,
        "size": size,
        "goals": goals,
        "steps": STEPS,
        "floor": 0.36,
        "dt": 1.0 / physics_hz,
        "substeps": physics_hz // CONTROL_HZ,
        "iterations": 24,
        "rotation_method": "midpoint",
        "teacher_inputs": ["object start", "target positions", "package geometry"],
        "policy_inputs": ["rgb", "q", "v", "tcp", "instruction"],
    }
    if counts["development"] or reserved_goal is not None:
        config["split_sizes"] = counts
    if reserved_goal is not None:
        config["reserved_goal"] = reserved_goal
    if compliant_pads:
        config["pad_compliance"] = PAD_MODEL
    if finite_pads:
        config["pad_compliance"] = PATCH_MODEL
    if link_collisions:
        config["workcell"] = WORKCELL
    records = {}
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if "rotation_method" not in previous["config"]:
            # Keep pre-midpoint collections numerically reproducible on resume.
            config.pop("rotation_method")
        if not resume or previous["config"] != config:
            raise ValueError("Existing collection requires --resume and identical settings")
        records = previous["episodes"]
    elif any(path.iterdir()):
        raise ValueError("Refusing to mix files into a nonempty directory")
    atomic_json(manifest, {"config": config, "episodes": records})
    jobs = []
    for case in cases:
        for goal in (*goals, "weak"):
            label = weak if goal == "weak" else goal
            key = case["id"] + "-" + goal
            target = path / (key + ".npz")
            old = records.get(key)
            if (
                old
                and old["status"] != "error"
                and target.is_file()
                and digest(target) == old["sha256"]
            ):
                continue
            entry = {
                "case": case["id"],
                "goal": label,
                "instruction": goals[label],
                "control": goal == "weak",
                "split": episode_split(case, label, reserved_goal),
            }
            jobs.append((target, case["layout"], entry))
    for key, entry in rendered_trials(
        _record,
        jobs,
        size,
        revision,
        workers,
        pad_model=config.get("pad_compliance"),
        substeps=config["substeps"],
        workcell=config.get("workcell"),
        rotation_method=config.get("rotation_method", "frozen"),
    ):
        records[key] = entry
        atomic_json(manifest, {"config": config, "episodes": records})
        print(key, entry["status"], entry.get("error", ""), flush=True)


def _replay_group(jobs, cfg):
    env = _robot(
        cfg.get("pad_compliance"),
        cfg["substeps"],
        cfg.get("workcell"),
        cfg.get("rotation_method", "frozen"),
    )
    camera = Camera(env, cfg["size"]) if "camera" in cfg else None
    for file, sha, scene in jobs:
        if digest(file) != sha:
            raise ValueError(f"{file.stem} changed before replay")
        reset(env, scene)
        if camera:
            camera.configure(scene)
        with np.load(file, allow_pickle=False) as data:
            observed = execute(env, camera, data["action"])
            for field, value in observed.items():
                if field in ("rgb", "depth", "instance"):
                    np.testing.assert_array_equal(
                        value, data[field], err_msg=f"{file.stem} {field}"
                    )
                    continue
                np.testing.assert_allclose(
                    value, data[field], atol=1e-8, rtol=1e-7, err_msg=f"{file.stem} {field}"
                )


def _verify_camera(data, size, key, revision, table_id=1):
    shape = (STEPS + 1, size, size)
    if not {"depth", "instance"} <= data.keys():
        raise ValueError(f"{key} missing camera channels")
    depth, ids = data["depth"], data["instance"]
    allowed = (
        (ids == 0)
        | (ids == table_id)
        | (ids == 2)
        | (ids == 3)
        | (ids == 10)
        | ((ids == 11) & (revision == 3))
        | ((ids >= 101) & (ids <= 116))
    )
    if (
        depth.dtype != np.float32
        or ids.dtype != np.uint16
        or depth.shape != shape
        or ids.shape != shape
        or not allowed.all()
        or np.any(depth < 0.0)
        or not np.isfinite(depth).all()
        or not np.array_equal(depth == 0, ids == 0)
        or not np.all(np.any(ids == table_id, axis=(1, 2)))
    ):
        raise ValueError(f"{key} invalid camera channels")


def audit(path, *, replay=False, workers=1):
    if workers < 1:
        raise ValueError("Expected a positive replay worker count")
    manifest = json.loads((path / "manifest.json").read_text())
    cfg, records = manifest["config"], manifest["episodes"]
    revision = cfg.get("scene_revision", 1)
    goals = CHOICES if revision == 3 else GOALS
    if (
        cfg["schema"] != SCHEMA
        or ("rotation_method" in cfg and cfg["rotation_method"] != "midpoint")
        or ("camera" in cfg and cfg["camera"] != camera_settings(cfg["size"]))
        or ("workcell" in cfg and (cfg["workcell"] != WORKCELL or "camera" not in cfg))
        or ("pad_compliance" in cfg and cfg["pad_compliance"] not in (PAD_MODEL, PATCH_MODEL))
        or cfg["goals"] != goals
        or cfg["steps"] != STEPS
        or type(cfg["substeps"]) is not int
        or cfg["substeps"] * CONTROL_HZ not in PHYSICS_HZ
        or cfg["dt"] != 1.0 / (cfg["substeps"] * CONTROL_HZ)
        or cfg["iterations"] != 24
        or cfg["floor"] != 0.36
    ):
        raise ValueError("Unsupported episode contract")
    cases = cfg["cases"]
    reserved_goal = cfg.get("reserved_goal")
    sizes = _check_schedule(cases, revision, reserved_goal)
    if "split_sizes" in cfg or sizes["development"] or reserved_goal is not None:
        if cfg.get("split_sizes") != sizes:
            raise ValueError("Declared split sizes differ from schedule")
    jobs = []
    counts = {"success": 0, "failure": 0, "error": 0}
    expected = set()
    starts = set()
    for case in cfg["cases"]:
        scene = case["layout"]
        group = set()
        for name in (*goals, "weak"):
            key = f"{case['id']}-{name}"
            expected.add(key)
            if key not in records:
                raise ValueError(f"Incomplete batch, missing {key}")
            meta = records[key]
            label = next(iter(goals)) if name == "weak" else name
            if (
                meta["goal"] != label
                or meta["split"] != episode_split(case, label, reserved_goal)
                or meta["case"] != case["id"]
                or meta["control"] != (name == "weak")
                or meta["instruction"] != goals[label]
            ):
                raise ValueError(f"{key} inconsistent episode identity")
            if meta["status"] not in counts:
                raise ValueError(f"{key} invalid episode status")
            counts[meta["status"]] += 1
            if meta["status"] == "error":
                continue
            file = path / (key + ".npz")
            if digest(file) != meta["sha256"]:
                raise ValueError(f"{key} file digest differs")
            with np.load(file, allow_pickle=False) as f:
                data = dict(f)
            if "camera" in cfg:
                _verify_camera(data, cfg["size"], key, revision, 1000 if "workcell" in cfg else 1)
            elif "depth" in data or "instance" in data:
                raise ValueError(f"{key} camera metadata missing")
            shapes = {
                "time": (),
                "q": (9,),
                "v": (9,),
                "tcp": (3,),
                "forces": (4,),
                "object": (3,),
                "rotation": (3, 3),
                "velocity": (3,),
                "angular_momentum": (3,),
            }
            if ("workcell" in cfg) != ("link_loads" in data):
                raise ValueError(f"{key} link load contract mismatch")
            if "workcell" in cfg:
                shapes["link_loads"] = (17, 4)
                if np.any(data["link_loads"] < 0):
                    raise ValueError(f"{key} negative normal load")
            if revision == 3:
                shapes.update(BODY_SHAPES)
                for key1, key2 in (
                    ("position", "object"),
                    ("rotation", "rotation"),
                    ("velocity", "velocity"),
                    ("angular_momentum", "angular_momentum"),
                ):
                    if not np.array_equal(data["body_" + key1][:, 0], data[key2]):
                        raise ValueError(f"{key} primary state differs")
                green = scene["green"]
                if not np.allclose(
                    data["body_position"][0, 1],
                    [*green["xy"], cfg["floor"] + green["half_extents"][2]],
                ) or not np.array_equal(data["body_forces"][:, 0, :3], data["forces"][:, :3]):
                    raise ValueError(f"{key} inconsistent second package or forces")
            if (
                any(data[k].shape != (STEPS + 1, *shape) for k, shape in shapes.items())
                or data["rgb"].shape != (STEPS + 1, cfg["size"], cfg["size"], 3)
                or data["rgb"].dtype != np.uint8
                or data["rgb"].std() < 2.0
                or data["action"].shape != (STEPS, 4)
                or data["effort"].shape != (STEPS, cfg["substeps"], 9)
                or any(not np.isfinite(a).all() for a in data.values())
                or not np.allclose(data["time"], np.arange(STEPS + 1) * cfg["dt"] * cfg["substeps"])
            ):
                raise ValueError(f"{key} invalid trace")
            if not np.allclose(
                data["object"][0], [*scene["xy"], cfg["floor"] + scene["half_extents"][2]]
            ):
                raise ValueError(f"{key} object start does not match schedule")
            if (
                label != "still"
                and meta["status"] == "success"
                and np.array_equal(data["rgb"][0], data["rgb"][-1])
            ):
                raise ValueError(f"{key} stale image stream")
            h = start_hash(data)
            group.add(h)
            result = measure(data, scene, label, cfg["floor"])
            if (
                h != meta["start"]
                or result != meta["measurements"]
                or result["success"] != (meta["status"] == "success")
            ):
                raise ValueError(f"{key} mismatched initial state or verdict")
            if name == "weak" and result["success"]:
                raise ValueError(f"{key} negative control unexpectedly succeeded")
            if replay:
                jobs.append((file, meta["sha256"], scene))
        # A layout with only simulator errors has no start to compare. Report
        # it as an incomplete batch after checking the remaining identities.
        if len(group) > 1 or starts.intersection(group):
            raise ValueError("Expected a distinct matched start per layout")
        starts.update(group)
    if expected != set(records) or counts["error"] or len(starts) != len(cfg["cases"]):
        raise ValueError(f"Incomplete batch {counts}")
    if replay and workers == 1:
        _replay_group(jobs, cfg)
    elif replay:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        n = min(len(jobs), workers)
        # A fresh process prevents workers inheriting the renderer or a live JIT thread pool.
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            list(pool.map(_replay_group, [jobs[i::n] for i in range(n)], [cfg] * n))
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "audit"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--train", type=int, default=6)
    parser.add_argument(
        "--development", type=int, default=0, help="Additional layouts for feedback"
    )
    parser.add_argument(
        "--reserve-goal",
        choices=sorted(CHOICES.keys() - {"still"}),
        help="Exclude this package and destination pair from fitting and feedback on every layout",
    )
    parser.add_argument("--test", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=128, choices=(96, 128, 160, 224))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--two-packages", action="store_true")
    parser.add_argument("--link-collisions", action="store_true")
    pads = parser.add_mutually_exclusive_group()
    pads.add_argument("--compliant-pads", action="store_true")
    pads.add_argument(
        "--finite-pads", action="store_true", help="Compliant contacts with 2 mm friction patches"
    )
    parser.add_argument("--physics-hz", type=int, choices=PHYSICS_HZ, default=500)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--replay-workers", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "collect":
        collect(
            args.path,
            plan(
                args.seed,
                args.train,
                args.test,
                development=args.development,
                revision=3 if args.two_packages else 2,
            ),
            args.size,
            resume=args.resume,
            workers=args.workers,
            compliant_pads=args.compliant_pads,
            finite_pads=args.finite_pads,
            link_collisions=args.link_collisions,
            reserved_goal=args.reserve_goal,
            physics_hz=args.physics_hz,
        )
    workers = args.replay_workers
    if workers is None:
        workers = args.workers if args.command == "audit" else 1
    print(json.dumps(audit(args.path, replay=args.replay, workers=workers)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
