"""Evaluate a saved Panda checkpoint against the fixed geometry of a room snapshot."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from robophysics.panda import Panda
from robophysics.rigid import PadCompliance
from robophysics.room import load_room

METHODS = ("mean", "rgb", "rgb_depth")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _start(snapshot, setup, checkpoint, cfg, output, save):
    from robopolicy.panda_transfer import Policy
    from roboscenario.panda_physics import Camera

    global _state
    room = load_room(snapshot, **setup)
    pad = cfg.get("pad_compliance")
    env = Panda(
        scene=room.scene,
        ground_plane=False,
        link_collisions=True,
        rotation_method=cfg.get("rotation_method", "frozen"),
        dt=cfg["dt"],
        substeps=cfg["substeps"],
        iterations=cfg["iterations"],
        floor=cfg["floor"],
        pad_compliance=PadCompliance(**pad) if pad else None,
    )
    _state = env, Camera(env, cfg["size"]), Policy(checkpoint), output, save


def _guard(camera, depth, action, floor):
    # Use only calibration, observed depth, the predicted release and a
    # conservative footprint for this package family. No goal or object IDs.
    closed = action[:, 3] > 0
    if not closed.any():
        return "no_grasp"
    releases = np.flatnonzero(closed[:-1] & ~closed[1:]) + 1
    if not len(releases) or closed[-1]:
        return "missing_release"
    for i in releases:
        result = camera.check_support(depth, [*action[i, :2], floor], [0.016, 0.022])
        if result != "clear":
            return result
    return "clear"


def _trial(job):
    from roboscenario.panda_physics import execute, measure, reset, start_hash

    env, cam, policy, output, save = _state
    case, goal, text, method = job
    scene = case["layout"]
    name = f"{case['id']}-{goal}-{method}"
    result = {"case": case["id"], "goal": goal, "policy": method}
    obs = reset(env, scene)
    cam.renderer.configure(scene["targets"], virtual_targets=True)
    frame = cam.capture(obs)
    try:
        action = policy.predict(frame.rgb, text, baseline=method == "mean")
    except ValueError as exc:
        return dict(result, status="perception_failure", error=str(exc))
    refused = False
    if method == "rgb_depth":
        check = _guard(cam.renderer.camera, frame.depth, action, env.floor)
        result["depth_check"] = check
        refused = check not in ("clear", "no_grasp")
        if refused:
            action = np.tile(np.r_[obs["tcp"], 0.0], (len(action), 1))
    trace = execute(env, cam, action)
    np.testing.assert_array_equal(trace["rgb"][0], frame.rgb)
    np.testing.assert_array_equal(trace["depth"][0], frame.depth)
    metrics = measure(trace, scene, goal, env.floor)
    heights = trace["body_position"][:, :, 2] if "body_position" in trace else trace["object"][:, 2]
    metrics["max_drop_m"] = float(np.max(heights[0] - heights))
    result.update(
        metrics=metrics,
        start=start_hash(trace),
        status="refused" if refused else "success" if metrics["success"] else "failure",
    )
    result["trace_sha256"] = _trace_digest(trace)
    if save:
        path = output / f"{name}.npz"
        np.savez_compressed(path, **trace)
        result["sha256"] = _digest(path)
    return result


def _trace_digest(trace):
    digest = hashlib.sha256()
    for key in sorted(trace):
        array = trace[key]
        digest.update(f"{key}:{array.shape}:{array.dtype}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _verify_trial(output, previous, row):
    expected = previous.copy()
    file_hash = expected.pop("sha256", None)
    name = f"{row['case']}-{row['goal']}-{row['policy']}"
    if expected != row:
        raise ValueError(f"Replay mismatch for {name}")
    if file_hash is not None:
        path = output / f"{name}.npz"
        if file_hash != _digest(path):
            raise ValueError(f"Archive digest mismatch for {name}")
        with np.load(path, allow_pickle=False) as trace:
            if _trace_digest(trace) != row["trace_sha256"]:
                raise ValueError(f"Archived channels differ for {name}")


def _support(room, scene, floor):
    # Probe before execution, but do not filter the schedule by the result.
    sites = {"red": scene["xy"], **scene["targets"]}
    if "green" in scene:
        sites["green"] = scene["green"]["xy"]
    origins = np.array([[*xy, floor + 0.08] for xy in sites.values()])
    ranges, ids = room.scene.raycast(origins, [0.0, 0.0, -1.0])
    return {
        name: {
            "geometry": room.geometry_ids[i] if i >= 0 else None,
            "height_error_m": float(0.08 - r) if i >= 0 else None,
        }
        for name, r, i in zip(sites, ranges, ids, strict=True)
    }


def main(argv):
    from roboscenario.panda_physics import atomic_json, audit, plan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--origin", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--approximate", action="store_true")
    parser.add_argument(
        "--triangles", action="store_true", help="Use indexed collision faces for room meshes"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layouts", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-traces", action="store_true")
    mode.add_argument("--verify", action="store_true", help="Replay and compare an existing report")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.layouts < 1 or args.seed < 0:
        parser.error("Use a nonnegative seed and positive layouts and workers")
    episodes = args.run / "episodes"
    manifest = episodes / "manifest.json"
    checkpoint = args.run / "policy.json"
    cfg = json.loads(manifest.read_text())["config"]
    model = json.loads(checkpoint.read_text())
    if not cfg.get("workcell") or _digest(manifest) != model["manifest_sha256"]:
        raise ValueError("Expected a matching full-arm collection and checkpoint")
    if (
        _digest(checkpoint)
        != json.loads((args.run / "summary.json").read_text())["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint digest mismatch")
    audit(episodes)
    cases = plan(args.seed, args.layouts, 1, revision=cfg["scene_revision"])[: args.layouts]
    if {case["seed"] for case in cases}.intersection(c["seed"] for c in cfg["cases"]):
        raise ValueError("Choose new layout seeds outside the source run")
    for case in cases:
        case["split"] = "transfer"
    setup = {
        "origin": args.origin,
        "yaw": args.yaw,
        "freeze": args.freeze,
        "approximate": args.approximate,
    }
    if args.triangles:
        setup["triangles"] = True
    room = load_room(args.snapshot, **setup)
    jobs = [
        (case, goal, text, method)
        for case in cases
        for goal, text in cfg["goals"].items()
        for method in METHODS
    ]
    report = {
        "schema": "robophysics.panda-room.v1",
        "config": setup,
        "snapshot_sha256": _digest(args.snapshot),
        "checkpoint_sha256": _digest(checkpoint),
        "manifest_sha256": _digest(manifest),
        "fixtures": len(room.geometry_ids),
        "approximated": list(room.approximated),
        "cases": cases,
        "support": {case["id"]: _support(room, case["layout"], cfg["floor"]) for case in cases},
        "trials": [],
    }
    if args.triangles:
        report.update(triangles=len(room.scene._triangles), discarded_faces=room.discarded_faces)
    path = args.output / "report.json"
    if args.verify:
        previous = json.loads(path.read_text())
        old_trials = previous.pop("trials")
        old_summary = previous.pop("summary", None)
        if len(old_trials) != len(jobs) or previous != {
            k: v for k, v in report.items() if k != "trials"
        }:
            raise ValueError("Incomplete or incompatible report")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        atomic_json(path, report)
    starts = {}
    init = (args.snapshot, setup, checkpoint, cfg, args.output, args.save_traces)

    def record(rows):
        for row in rows:
            if "start" in row and starts.setdefault(row["case"], row["start"]) != row["start"]:
                raise ValueError("Initial states differ within a layout")
            if args.verify:
                _verify_trial(args.output, old_trials[len(report["trials"])], row)
            report["trials"].append(row)
            if not args.verify:
                atomic_json(path, report)

    if args.workers == 1:
        _start(*init)
        record(map(_trial, jobs))
    else:
        with ProcessPoolExecutor(
            min(args.workers, len(jobs)),
            mp_context=get_context("spawn"),
            initializer=_start,
            initargs=init,
        ) as pool:
            record(pool.map(_trial, jobs))
    if (
        report["snapshot_sha256"] != _digest(args.snapshot)
        or report["checkpoint_sha256"] != _digest(checkpoint)
        or report["manifest_sha256"] != _digest(manifest)
    ):
        raise ValueError("Inputs changed during evaluation")
    summary = {}
    for method in METHODS:
        rows = [r for r in report["trials"] if r["policy"] == method]
        summary[method] = {
            "placements": sum(r["goal"] != "still" and r["status"] == "success" for r in rows),
            "requested": sum(r["goal"] != "still" for r in rows),
            "refused": sum(r["status"] == "refused" for r in rows),
            "drops_over_5cm": sum(r.get("metrics", {}).get("max_drop_m", 0) > 0.05 for r in rows),
            "still": sum(r["goal"] == "still" and r["status"] == "success" for r in rows),
            "perception_failures": sum(r["status"] == "perception_failure" for r in rows),
        }
    report["summary"] = summary
    if args.verify:
        if old_summary != summary:
            raise ValueError("Summary mismatch")
    else:
        atomic_json(path, report)
    print(json.dumps(summary))
    return 0
