"""Re-execute held-out control sequences with an independent MuJoCo plant."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robophysics.panda import Panda, panda_xml


def simulate(env, actions):
    from benchmarks.panda import reference_model

    ref, data = reference_model(
        panda_xml(), env.model, env.q, env.pads, env.payload, env.floor, env.dt, match_friction=True
    )
    payload = ref.body("payload").id
    probe = np.empty(6)
    states = [env.observe()]
    for a in actions:
        normal = np.zeros(4)
        for _ in range(env.substeps):
            # The same controller observes MuJoCo joints on every internal step.
            env.q[:] = data.qpos[:9]
            env.v[:] = data.qvel[:9]
            data.qfrc_applied[:9] = env.control(a[:3], a[3])
            mj.mj_step(ref, data)
            for i in range(data.ncon):
                bodies = ref.geom_bodyid[data.contact[i].geom]
                mj.mj_contactForce(ref, data, i, probe)
                if payload in bodies:
                    channel = 2 if 0 in bodies else 0 if env.fingers[0] in bodies else 1
                    normal[channel] += probe[0]
                elif 0 in bodies:
                    normal[3] += probe[0]
        env.q[:] = data.qpos[:9]
        env.v[:] = data.qvel[:9]
        obs = env.observe()
        obs.update(
            object=data.qpos[9:12].copy(),
            velocity=data.qvel[9:12].copy(),
            forces=normal / env.substeps,
            time=data.time,
        )
        states.append(obs)
    if not np.isclose(data.time, len(actions) * env.dt * env.substeps) or np.any(
        data.warning.number
    ):
        raise RuntimeError("MuJoCo did not complete a clean rollout")
    return {
        k: np.stack([s[k] for s in states])
        for k in ("q", "object", "velocity", "forces", "tcp", "time")
    }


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
    env = Panda()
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
            for key in ("q", "v", "object", "rotation"):
                np.testing.assert_allclose(initial[key], f[key][0], atol=1e-10)
            if measure(f, scenes[name], goal, env.floor) != row["metrics"]:
                raise ValueError("Saved outcome does not match state trace")
            trace = simulate(env, f["action"])
            error = np.linalg.norm(trace["object"] - f["object"], axis=1)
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
    if len(comparisons) != 6 * len(scenes) or not comparisons:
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
