# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==1.26.4",
#   "numba==0.68.1",
#   "scipy==1.17.1",
#   "robosuite==1.5.2",
#   "mujoco==3.3.7",
# ]
# ///
"""Optional external cross-check, isolated from the native experiment."""

import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as ET

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root.parent / "roboscenario" / "src")]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import mujoco as mj
import numpy as np

from robophysics.panda import Panda, panda_xml


def reference_xml(assets=None):
    if assets is None:
        assets = Path(find_spec("robosuite").origin).parent / "models/assets"
    return panda_xml(assets)


def simulate(env, actions):
    from benchmarks.panda import reference_model

    xml = reference_xml(env.assets)
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    ref, data = reference_model(
        xml,
        model,
        env.q,
        env.pads,
        env.payload,
        env.floor,
        env.dt,
        match_friction=True,
        extra_bodies=env.bodies[1:],
    )
    ids = {ref.body(f"payload_{i}" if i else "payload").id: i for i in range(len(env.bodies))}
    probe = np.empty(6)
    states = [env.observe()]
    for a in actions:
        normal = np.zeros((len(ids), 4))
        pad_table = 0.0
        for _ in range(env.substeps):
            # The same controller observes MuJoCo joints on every internal step.
            env.q[:] = data.qpos[:9]
            env.v[:] = data.qvel[:9]
            data.qfrc_applied[:9] = env.control(a[:3], a[3])
            mj.mj_step(ref, data)
            for i in range(data.ncon):
                bodies = ref.geom_bodyid[data.contact[i].geom]
                mj.mj_contactForce(ref, data, i, probe)
                objects = [ids[b] for b in bodies if b in ids]
                if len(objects) == 2:
                    normal[objects, 3] += probe[0]
                elif objects:
                    channel = 2 if 0 in bodies else 0 if env.fingers[0] in bodies else 1
                    normal[objects[0], channel] += probe[0]
                elif 0 in bodies:
                    pad_table += probe[0]
        env.q[:] = data.qpos[:9]
        env.v[:] = data.qvel[:9]
        for j, body in enumerate(env.bodies):
            pose = data.qpos[9 + 7 * j : 16 + 7 * j]
            speed = data.qvel[9 + 6 * j : 15 + 6 * j]
            body.position[:] = pose[:3]
            mj.mju_quat2Mat(body.rotation.ravel(), pose[3:])
            body.velocity[:] = speed[:3]
            body.angular_momentum[:] = body.rotation @ (body.inertia * speed[3:])
        env.body_forces[:] = normal / env.substeps
        env.last_forces[:3] = env.body_forces[0, :3]
        env.last_forces[3] = pad_table / env.substeps
        env.ticks += env.substeps
        states.append(env.observe())
    if not np.isclose(data.time, len(actions) * env.dt * env.substeps) or np.any(
        data.warning.number
    ):
        raise RuntimeError("MuJoCo did not complete a clean rollout")
    return {k: np.stack([s[k] for s in states]) for k in states[0]}


def compare(path):
    from roboscenario.panda_physics import atomic_json, audit, digest, measure, reset

    path = Path(path)
    audit(path / "episodes")
    summary = json.loads((path / "summary.json").read_text())
    folder = (path / summary["evaluation"]).resolve()
    if folder.parent != path.resolve():
        raise ValueError("Invalid evaluation directory")
    report = json.loads((folder / "report.json").read_text())
    manifest = path / "episodes" / "manifest.json"
    if (
        digest(manifest) != report["manifest_sha256"]
        or digest(path / "policy.json") != report["checkpoint_sha256"]
    ):
        raise ValueError("Mismatched evaluation data")
    config = json.loads(manifest.read_text())["config"]
    if "workcell" in config or "patch_radius" in config.get("pad_compliance", {}):
        raise ValueError("The external comparison lacks these contact models. Use native verify.")
    scenes = {case["id"]: case["layout"] for case in config["cases"] if case["split"] == "test"}
    expected = {
        (case, goal, method)
        for case in scenes
        for goal in config["goals"]
        for method in ("rgb", "mean")
    }
    actual = {(r["case"], r["goal"], r["policy"]) for r in report["trials"]}
    if actual != expected or len(actual) != len(report["trials"]):
        raise ValueError("Missing, duplicated or unexpected comparison trial")
    env = Panda(dt=config["dt"], substeps=config["substeps"])
    comparisons = []
    for row in report["trials"]:
        name, goal, policy = row["case"], row["goal"], row["policy"]
        if name not in scenes or goal not in config["goals"] or policy not in ("mean", "rgb"):
            raise ValueError("Unknown trial")
        file = folder / f"{name}-{goal}-{policy}.npz"
        if digest(file) != row["sha256"]:
            raise ValueError("Trial contents changed")
        initial = reset(env, scenes[name])
        with np.load(file, allow_pickle=False) as f:
            for key in initial:
                np.testing.assert_allclose(initial[key], f[key][0], atol=1e-10)
            if measure(f, scenes[name], goal, env.floor) != row["metrics"]:
                raise ValueError("Saved outcome does not match state trace")
            trace = simulate(env, f["action"])
            field = "body_position" if "body_position" in trace else "object"
            error = np.linalg.norm(trace[field] - f[field], axis=-1)
        metrics = measure(trace, scenes[name], goal, env.floor)
        comparisons.append(
            {
                "case": name,
                "goal": goal,
                "policy": policy,
                "mujoco": metrics,
                "robophysics": row["metrics"],
                "max_position_difference_m": float(error.max()),
            }
        )
        print(name, goal, policy, metrics["success"], flush=True)
    if len(comparisons) != len(expected) or not comparisons:
        raise ValueError("Incomplete evaluation")
    result = {
        "mujoco_version": mj.__version__,
        "matched_pair_friction": True,
        "checkpoint_sha256": report["checkpoint_sha256"],
        "trials": len(comparisons),
        "agreement": sum(
            c["mujoco"]["success"] == c["robophysics"]["success"] for c in comparisons
        ),
        "rgb_pass": sum(c["mujoco"]["success"] and c["policy"] == "rgb" for c in comparisons),
        "mean_pass": sum(c["mujoco"]["success"] and c["policy"] == "mean" for c in comparisons),
    }
    atomic_json(folder / "reference.json", {"summary": result, "comparisons": comparisons})
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Expected a run directory")
    raise SystemExit(compare(sys.argv[1]))
