"""Torque-driven repeated jumps, touchdown detection and push recovery."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.locomotion import dog, leg_angles
from robophysics.identification import StanceDetector
from robophysics.scene import StaticScene
from robophysics.surfaces import Surface
from robophysics.terrain import rough_ground
from robophysics.world import World


def run(urdf, output, push=0.0, jumps=2, seed=91, rough=False, stride=0.0):
    r = dog(urdf)
    opts = {"floor": 0.0, "floor_friction": 1.0}
    if rough:
        opts = {
            "scene": StaticScene(
                [
                    rough_ground(
                        (21, 21),
                        0.08,
                        seed=seed,
                        amplitude=0.008,
                        origin=(-0.8, -0.8, 0),
                        friction=1.0,
                    )
                ]
            ),
            "q": np.r_[0, 0, 0.012, np.zeros(15)],
        }
    if jumps < 1 or not np.isfinite(push):
        raise ValueError("Expected positive jump count and finite lateral impulse")
    dt = 0.001
    feet = [i for i, n in enumerate(r.sphere_names) if n.endswith("_foot")]
    pads = {f"probe.{i}": Surface(r.spheres[i].friction, 42000.0, 90.0) for i in feet}
    w = World(dt=dt, iterations=12, surfaces=pads, **opts, **r.world_options(free_root=True))
    side = np.array([-1, 1, -1, 1])
    end = np.array([-1, -1, 1, 1])
    s = w.observe()

    def state():
        return np.r_[s["arm.q"], s["arm.v"], s["arm.base_rotation"].ravel()]

    states = [state()]
    actions, loads, stages, pushes = [], [], [], []
    stage = "settle"
    age = 0
    last = np.zeros(12)
    h = 0.409
    filtered = np.zeros(12)
    supported = 0
    landings = 0
    attempts = 0
    guards = 0
    stable = 0
    if not 0 <= stride <= 0.045:
        raise ValueError("Expected stride between 0 and .045 m")
    for _i in range(3000 * jumps):
        q, v, R = s["arm.q"], s["arm.v"], s["arm.base_rotation"]
        upright = R[2, 2] > 0.975 and np.linalg.norm(v[3:6]) < 0.5
        balanced = upright and abs(v[2]) < 0.15 and np.linalg.norm(v[:2]) < 0.28
        stable = stable + 1 if balanced else 0
        ready = stable >= 50 and supported >= 3
        if stage == "settle" and age >= 300 and ready:
            stage, age = "crouch", 0
        elif stage == "crouch" and age >= 320:
            attempts += 1
            stage, age = "thrust", 0
        elif stage == "thrust":
            if supported == 0 and v[2] > 0.25:
                stage, age = "flight", 0
            elif age >= 140:
                stage, age = "miss", 0
        elif stage == "flight" and age >= 15 and supported and v[2] < 0.1:
            stage, age = "land", 0
            landings += 1
        elif stage in ("miss", "land") and age >= 550 and ready:
            if attempts >= jumps:
                break
            stage, age = "crouch", 0
        impulse = push if stage == "flight" and age == 85 else 0.0
        if impulse:
            s = w.apply_impulse(r.body_names.index("base"), (0, 0, 0.444), (impulse, 0, 0))
            v = s["arm.v"]
        desired = {
            "settle": 0.409,
            "crouch": 0.362,
            "thrust": 0.454,
            "flight": 0.401,
            "land": 0.395 if age < 80 else 0.409,
            "miss": 0.409,
        }[stage]
        rate = {"thrust": 2.7, "flight": 1.3, "land": 1.2 if age < 85 else 0.24}.get(stage, 0.24)
        h += np.clip(desired - h, -rate * dt, rate * dt)
        correction = np.clip(0.09 * side * R[2, 0] + 0.14 * end * R[2, 1], -0.024, 0.024)
        roll = side * np.clip(0.12 * R[2, 0] + 0.022 * v[0], -0.14, 0.14)
        sweep = {
            "crouch": -min(1.0, age / 200),
            "thrust": min(1.0, age / 25 - 1.0),
            "flight": max(-1.0, 1.0 - age / 50),
            "land": min(0.0, age / 150 - 1.0),
        }.get(stage, 0.0)
        fore = np.clip(0.024 * v[1] + 0.055 * R[2, 1] + stride * sweep, -0.06, 0.06)
        filtered += (
            leg_angles(
                h
                - correction
                - (
                    np.clip(0.017 * v[2], -0.016, 0.016)
                    if stage != "flight" and stage != "thrust"
                    else 0
                ),
                fore,
                roll,
            )
            - filtered
        ) * (0.3 if stage == "thrust" else 0.035)
        target = filtered.copy()
        tau = 180 * (target - q[6:]) + 1.4 * (np.clip((target - last) / dt, -14, 14) - v[6:])
        last = target
        action = np.clip(tau, -r.effort[6:], r.effort[6:])
        s = w.step({"arm.effort": np.r_[np.zeros(6), action]})
        force = np.zeros(4)
        for hit in w.contacts:
            load = hit.impulse @ hit.normal / dt
            if hit.sphere in feet:
                force[feet.index(hit.sphere)] += load
            elif load > 1:
                guards += 1
        supported = np.count_nonzero(force > 1.0)
        states.append(state())
        loads.append(force)
        stages.append(stage)
        pushes.append(impulse)
        actions.append(action)
        age += 1
    states = np.asarray(states)
    stance = np.stack([StanceDetector(1, 4).classify(f) for f in np.asarray(loads).T], 1)
    if output:
        np.savez_compressed(
            output,
            states=states,
            effort=actions,
            foot_normal_N=loads,
            stance=stance,
            phase=stages,
            push_Ns=pushes,
            dt=dt,
            joints=r.joint_names,
            feet=[r.sphere_names[j] for j in feet],
            rough=rough,
            seed=seed,
        )
    air = np.r_[False, ~stance.any(1), False]
    start, stop = (
        np.flatnonzero(np.diff(air.astype(int)) == 1),
        np.flatnonzero(np.diff(air.astype(int)) == -1),
    )
    return {
        "stride_m": stride,
        "forward_m": float(-states[-1, 1]),
        "attempts": attempts,
        "landings": landings,
        "rough": rough,
        "seed": seed,
        "push_Ns": float(sum(pushes)),
        "flight_ms": (stop - start)[stop - start >= 15].tolist(),
        "peak_m": float(states[:, 2].max()),
        "lowest_upright": float(states[:, -1].min()),
        "peak_load_N": float(np.sum(loads, axis=1).max()),
        "guard_contacts": guards,
        "seconds": len(actions) * dt,
        "recovered": bool(
            landings == jumps and stage == "land" and age >= 550 and ready and not guards
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urdf", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--push", type=float, default=0.0)
    p.add_argument("--jumps", type=int, default=2)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--stride", type=float, default=0.0)
    p.add_argument("--rough", action="store_true")
    print(json.dumps(run(**vars(p.parse_args()))))
