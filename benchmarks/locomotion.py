"""Closed-loop RoboAssets dog on held-out ground. Record SI training transitions."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from robophysics.arm import dynamics
from robophysics.contact import point_jacobian
from robophysics.identification import StanceDetector
from robophysics.mechanisms import mounted_arm
from robophysics.scene import StaticScene
from robophysics.terrain import rough_ground, stairs
from robophysics.urdf import load_urdf
from robophysics.world import World


def dog(path):
    if path is None:
        from roboassets import robots

        xml = ET.fromstring(robots.load_robot("robot_dog").urdf())
    else:
        xml = ET.parse(path).getroot()
    # Keep measured centres from the asset, with rounded guards on shins and knees.
    for link in xml.findall("link"):
        for c in link.findall("collision"):
            label = c.get("name")
            r = next(
                (
                    v
                    for suffix, v in [
                        ("_foot", 0.019),
                        ("_knee_0", 0.03),
                        ("_knee_3", 0.016),
                        ("_hip_4", 0.021),
                    ]
                    if label.endswith(suffix)
                ),
                None,
            )
            if r is None:
                link.remove(c)
            else:
                shape = c.find("geometry")
                shape.clear()
                ET.SubElement(shape, "sphere", radius=str(r))
        if link.get("name") == "base":
            for i, y in enumerate((-0.18, 0, 0.20)):
                guard = ET.SubElement(link, "collision", name=f"belly_{i}")
                ET.SubElement(guard, "origin", xyz=f"0 {y} .444")
                ET.SubElement(ET.SubElement(guard, "geometry"), "sphere", radius=".085")
    r = load_urdf(xml, base_speed=(4.0, 10.0))
    if len(r.spheres) != 19 or len(r.joint_names) != 18:
        raise ValueError("Expected the RoboAssets 12-axis dog")
    return r


def goal(t, state, feedback):
    k = np.array([-1, -1, 1, 1])
    side = np.array([-1, 1, -1, 1])
    phase = t * np.pi * 3 + np.array([0, np.pi, np.pi, 0])
    ramp = min(t * 4, 1.0)
    dy = 0.044 * np.sin(phase) * ramp
    h = 0.409 - 0.037 * np.maximum(0, -np.cos(phase)) * ramp
    roll = np.zeros(4)
    if feedback:
        tilt = state["arm.base_rotation"][2, :2]
        # Shorten the high-side stance legs and damp lateral motion.
        h -= np.clip(0.10 * side * tilt[0] + 0.16 * k * tilt[1], -0.014, 0.014)
        # Mirrored abduction axes. Place the feet toward the lateral velocity.
        x = state["arm.q"][0]
        roll[:] = side * np.clip(
            0.14 * tilt[0] + 0.032 * state["arm.v"][0] + 0.12 * x, -0.065, 0.065
        )
        frame = state["arm.base_rotation"]
        yaw = np.arctan2(frame[1, 0], frame[0, 0])
        dy *= 1 + side * np.clip(0.85 * yaw + 0.7 * x + 0.015 * state["arm.v"][3], -0.5, 0.5)
    return leg_angles(h, dy, roll)


def leg_angles(h, dy, roll):
    k = np.array([-1, -1, 1, 1])
    a = np.hypot(0.105, 0.19)
    b = np.hypot(0.105, 0.219)
    d = k * np.arccos(np.clip((h * h + dy * dy - a * a - b * b) / (2 * a * b), -1.0, 1.0))
    hip = (
        np.arctan2(dy, h)
        - np.arctan2(b * np.sin(d), a + b * np.cos(d))
        - np.arctan2(-k * 0.105, 0.19)
    )
    knee = d - np.arctan2(k * 0.105, 0.219) + np.arctan2(-k * 0.105, 0.19)
    return np.stack((roll, hip, knee), axis=-1).ravel()


def run(terrain, seed, seconds, push, urdf, output, feedback):
    if not 0.751 <= seconds < np.inf or not np.isfinite(push):
        raise ValueError("Run through the 750 ms perturbation with a finite push")
    r = dog(urdf)
    dt = 0.001
    opts = {"floor": 0.0, "floor_friction": 1.0}
    if terrain == "stairs":
        opts["scene"] = StaticScene(
            stairs(5, 0.012, 0.18, 1.4, heading=-np.pi / 2, origin=(0, -0.36, 0), friction=1.0)
        )
    if terrain in ("rough", "slope"):
        rough = terrain == "rough"
        mesh = rough_ground(
            (31, 21),
            0.08,
            seed=seed,
            amplitude=0.008 if rough else 0.0,
            slope=(0, 0 if rough else -0.055),
            origin=(-0.8, -1.6, 0 if rough else 0.088),
            friction=1.0,
        )
        opts = {"scene": StaticScene([mesh])}
        opts["q"] = np.r_[0.0, 0.0, 0.01 if rough else 0.018, np.zeros(15)]
    w = World(dt=dt, iterations=10, **r.world_options(free_root=True), **opts)
    feet = [i for i, n in enumerate(r.sphere_names) if n.endswith("_foot")]
    s = w.observe()
    last = goal(0, s, feedback)
    correction = np.zeros_like(last)

    def state():
        return np.r_[s["arm.q"], s["arm.v"], s["arm.base_rotation"].ravel()]

    states = [state()]
    actions = []
    loads = []
    pushes = []
    slip = 0.0
    stance = guards = 0
    treads = set()
    for i in range(round(seconds / dt)):
        impulse = push if i == 750 else 0.0
        if impulse:
            s = w.apply_impulse(r.body_names.index("base"), (0, 0, 0.444), (impulse, 0, 0))
        pushes.append(impulse)
        target = goal(i * dt, s, False)
        if feedback:
            correction += (goal(i * dt, s, True) - target - correction) * (dt / 0.045)
            target += correction
        tau = 180 * (target - s["arm.q"][6:]) + 1.4 * ((target - last) / dt - s["arm.v"][6:])
        last = target
        action = np.clip(tau, -r.effort[6:], r.effort[6:])
        actions.append(action)
        prev = s
        s = w.step({"arm.effort": np.r_[np.zeros(6), action]})
        states.append(state())
        support = np.zeros(4)
        if w.contacts:
            arm = mounted_arm(r.arm, prev["arm.base_rotation"])
            _, _, origins, rotations = dynamics(arm, prev["arm.q"], prev["arm.v"])
            for hit in w.contacts:
                if hit.sphere not in feet:
                    guards += 1
                    continue
                if terrain == "stairs" and hit.fixed is not None:
                    treads.add(hit.fixed)
                f = feet.index(hit.sphere)
                load = hit.impulse @ hit.normal / dt
                support[f] += load
                if load > 1:
                    jac = point_jacobian(
                        arm, origins, rotations, r.spheres[hit.sphere].body, hit.point
                    )
                    u = jac @ s["arm.v"]
                    slip += np.linalg.norm(u - hit.normal * (u @ hit.normal))
                    stance += 1
        loads.append(support)
    states = np.array(states)
    if output:
        np.savez_compressed(
            output,
            states=states,
            effort=actions,
            foot_normal_N=loads,
            stance=np.stack(
                [StanceDetector(1.0, 4.0).classify(f) for f in np.array(loads).T], axis=1
            ),
            push_Ns=pushes,
            dt=dt,
            joints=r.joint_names,
            feet=[r.sphere_names[j] for j in feet],
            terrain=terrain,
            seed=seed,
            feedback=feedback,
        )
    return {
        "terrain": terrain,
        "seed": seed,
        "seconds": len(actions) * dt,
        "feedback": feedback,
        "push_Ns": sum(pushes),
        "forward_m": -states[-1, 1],
        "lateral_m": states[-1, 0],
        "min_upright": states[:, -1].min(),
        "fallen": bool(np.any(states[:, -1] < 0.5)),
        "contacted_steps": len(treads),
        "guard_contacts": guards,
        "stance_slip_m_s": slip / stance if stance else None,
        "mean_support_N": float(np.mean(np.sum(loads, axis=1))),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("terrain", choices=("flat", "rough", "slope", "stairs"))
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--push", type=float, default=1.5)
    p.add_argument("--urdf", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--feedback", action=argparse.BooleanOptionalAction, default=True)
    print(json.dumps(run(**vars(p.parse_args()))))
