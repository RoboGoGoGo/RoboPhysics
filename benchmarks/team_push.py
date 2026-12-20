"""A team of torque-controlled mobile dogs and one freely moving crate."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.locomotion import dog, goal
from robophysics.contact import Sphere
from robophysics.rigid import Body
from robophysics.team import Mount, Team
from robophysics.world import World


def frame(q):
    yaw, pitch, roll = q[3:6]
    a, b, c = np.cos([yaw, pitch, roll])
    x, y, z = np.sin([yaw, pitch, roll])
    return (
        np.array([[a, -x, 0], [x, a, 0], [0, 0, 1]])
        @ np.array([[b, 0, y], [0, 1, 0], [-y, 0, b]])
        @ np.array([[1, 0, 0], [0, c, -z], [0, z, c]])
    )


def run(urdf, seconds, walk, output, count=2):
    if count < 2:
        raise ValueError("Expected at least two dogs")
    if not 0.1 <= seconds < np.inf:
        raise ValueError("Expected a positive duration of at least 0.1 s")
    r = dog(urdf)
    # A transverse padded bumper sits in front of the two optical modules.
    shell = r.body_names.index("base")
    bumper = tuple(Sphere(shell, (x, -0.286, 0.432), 0.04) for x in (-0.055, 0.0, 0.055))
    r = replace(
        r,
        spheres=r.spheres + bumper,
        sphere_names=r.sphere_names + ("bumper_left", "bumper_center", "bumper_right"),
    )
    dt = 0.001
    names = ["left", "right"] if count == 2 else [f"dog{i}" for i in range(count)]
    mounts = {key: Mount(r, ((i - (count - 1) / 2) * 0.56, 0, 0)) for i, key in enumerate(names)}
    owners = np.repeat(np.arange(count), len(r.spheres))
    team = Team(mounts)
    box = Body(
        1.5 * count, [0, -0.53, 0.24], half_extents=[0.28 * count + 0.02, 0.17, 0.24], friction=0.07
    )
    w = World(
        dt=dt, iterations=12, bodies=[box], floor=0.0, floor_friction=1.0, **team.world_options()
    )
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
            obs = {"arm.q": q, "arm.base_rotation": base_frames[-1][j], "arm.v": v}
            target = goal(t, obs, False)
            correction[j] += (goal(t, obs, True) - target - correction[j]) * dt / 0.045
            target += correction[j]
            tau = 180 * (target - q[6:]) + 1.4 * ((target - last[j]) / dt - v[6:])
            last[j] = target
            cmds[key] = np.r_[np.zeros(6), np.clip(tau, -r.effort[6:], r.effort[6:])]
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
