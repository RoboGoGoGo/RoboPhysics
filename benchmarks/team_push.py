"""A team of torque-controlled mobile dogs and one freely moving crate."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.locomotion import dog
from robophysics._assets import _library
from robophysics.contact import Sphere
from robophysics.robot_trials import frame, gait_effort, push_world


def run(urdf, seconds, walk, output, count=2):
    if count < 2:
        raise ValueError("Expected at least two dogs")
    if not 0.1 <= seconds < np.inf:
        raise ValueError("Expected a positive duration of at least 0.1 s")
    r = None
    if urdf is not None:
        r = dog(urdf)
        config = _library()["models"]["team_push"]["equipment"]
        shell = r.body_names.index("base")
        bumper = tuple(
            Sphere(shell, tuple(pos), config["bumper_radius"]) for pos in config["bumpers"]
        )
        r = replace(
            r,
            spheres=r.spheres + bumper,
            sphere_names=r.sphere_names + tuple(f"bumper_{i}" for i in range(len(bumper))),
        )
    w, team, box, mounts = push_world(count, r)
    r = next(iter(mounts.values())).robot
    owners = np.repeat(np.arange(count), len(r.spheres))
    dt = w.dt
    s = w.observe()

    def observe():
        return np.r_[s["arm.q"], s["arm.v"], s["body.0.position"], s["body.0.rotation"].ravel()]

    states = [observe()]
    base_frames = []
    forces = []
    actions = []
    last = np.zeros((count, 12))
    correction = np.zeros_like(last)
    for i in range(round(seconds / dt)):
        base_frames.append([frame(s["arm.q"][idx]) for idx in team.joints.values()])
        cmds = {}
        for j, (key, idx) in enumerate(team.joints.items()):
            q = s["arm.q"][idx]
            v = s["arm.v"][idx]
            t = (
                i * dt
                if walk in ("both", "all")
                or (walk == "left" and j < count // 2)
                or (walk == "right" and j >= count // 2)
                else 0.0
            )
            cmds[key] = gait_effort(q, v, t, dt, r.effort[6:], last[j], correction[j])
        effort = team.pack(**cmds)
        s = w.step({"arm.effort": effort})
        actions.append(effort.reshape(count, 18)[:, 6:])
        states.append(observe())
        contact = np.zeros((count, 3))
        for hit in w.contacts:
            if hit.body == 0 and hit.sphere is not None:
                contact[owners[hit.sphere]] += hit.impulse / dt
        forces.append(contact)
    base_frames.append([frame(s["arm.q"][idx]) for idx in team.joints.values()])
    forces = np.array(forces)
    if output:
        np.savez_compressed(
            output,
            states=states,
            base_frames=base_frames,
            effort=actions,
            crate_forces_N=forces,
            dt=dt,
            walk=walk,
            joints=r.joint_names,
            mounts=[a.position for a in mounts.values()],
            half_extents=box.half,
        )
    load = -forces[:, :, 1]
    R = s["body.0.rotation"]
    return {
        "walk": walk,
        "robots": count,
        "peak_loaded": int((load > 1.0).sum(axis=1).max()),
        "min_upright": float(np.asarray(base_frames)[:, :, 2, 2].min()),
        "seconds": len(actions) * dt,
        "forward_m": float(box.position[1] - s["body.0.position"][1]),
        "yaw_rad": float(np.arctan2(R[1, 0], R[0, 0])),
        "impulse_Ns": (load.sum(axis=0) * dt).tolist(),
        ("both_loaded_s" if count == 2 else "all_loaded_s"): float(
            np.sum((load > 1.0).all(axis=1)) * dt
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urdf", type=Path)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--walk", choices=("all", "both", "left", "right", "neither"), default="all")
    p.add_argument("--output", type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))
