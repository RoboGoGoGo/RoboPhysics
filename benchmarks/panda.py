"""Counterfactual grasp trials with a Panda arm and two independently driven fingers."""

import argparse
import copy
import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from robophysics.arm import Arm, dynamics
from robophysics.contact import Sphere, point_jacobian
from robophysics.rigid import Body, step


def load_model(robot_xml, hand_xml):
    """Read the inertial and joint trees from standalone robosuite XML files."""
    root = ET.Element("mujoco")
    robot = ET.parse(robot_xml)
    hand = ET.parse(hand_xml)
    root.append(robot.find("compiler"))
    root.append(robot.find("worldbody"))
    root.find('.//body[@name="right_hand"]').append(hand.find("worldbody/body"))
    # Collision geometry is explicitly supplied to the contact solver. Avoid
    # loading visual mesh files or inferring inertia from their volumes.
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if model.nv != 9 or not np.all(model.jnt_limited):
        raise ValueError("Expected seven Panda joints and two bounded finger slides")
    return model, root


def reference_model(
    root, model, q, pads, block, floor, dt, *, match_friction=False, extra_bodies=()
):
    """Construct an independently solved soft-contact scene with matched geometry."""

    def vector(x):
        return " ".join(map(str, x))

    scene = copy.deepcopy(root)
    world = scene.find("worldbody")
    ET.SubElement(scene, "option", timestep=str(dt), cone="elliptic", integrator="Euler")
    config = {"solref": ".004 1", "solimp": ".95 .99 .001", "condim": "3"}
    surfaces = {}
    for i, body in enumerate((block, *extra_bodies)):
        name = f"payload_{i}" if i else "payload"
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, body.rotation.ravel())
        obj = ET.SubElement(world, "body", name=name, pos=vector(body.position), quat=vector(quat))
        ET.SubElement(obj, "freejoint")
        surface = name + "_surface"
        surfaces[surface] = body.friction
        ET.SubElement(
            obj,
            "geom",
            name=surface,
            type="box",
            size=vector(body.half),
            mass=str(body.mass),
            friction=str(body.friction),
            **config,
        )
    ET.SubElement(
        world,
        "geom",
        name="table_surface",
        type="plane",
        size="0 0 .01",
        pos=vector((0, 0, floor)),
        friction=str(np.sqrt(0.5 * block.friction)),
        **config,
    )
    pairs = ET.SubElement(scene, "contact")

    def pair(first, second, mu):
        ET.SubElement(
            pairs,
            "pair",
            geom1=first,
            geom2=second,
            friction=vector((mu, mu, 0.005, 0.0001, 0.0001)),
            **config,
        )

    if match_friction:
        for first, mu in surfaces.items():
            pair(first, "table_surface", np.sqrt(0.5 * mu))
            for second, other in surfaces.items():
                if first < second:
                    pair(first, second, np.sqrt(mu * other))
    for index, pad in enumerate(pads):
        name = model.body(pad.body).name
        link = world.find(f'.//body[@name="{name}"]')
        ET.SubElement(
            link,
            "geom",
            name=f"pad_{index}",
            type="sphere",
            size=str(pad.radius),
            pos=vector(pad.center),
            friction=str(pad.friction),
            **config,
        )
        if match_friction:
            for surface, mu in surfaces.items():
                pair(f"pad_{index}", surface, np.sqrt(mu * pad.friction))
            pair(f"pad_{index}", "table_surface", np.sqrt(0.5 * pad.friction))
    ref = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    data = mj.MjData(ref)
    data.qpos[:9] = q
    return ref, data


def trial(model, mass, friction, load, dt, iterations, reference_xml=None, slip_speed=0.0):
    arm = Arm.from_mujoco(model, ignore_frictionloss=True)
    q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4, 0.02, -0.02])
    v = np.zeros(9)
    pads = [
        Sphere(model.body(name).id, (0.0, sign * 0.005, 0.044), 0.005, friction)
        for name, sign in (("leftfinger", 1), ("rightfinger", -1))
    ]
    _, _, origins, rotations = dynamics(arm, q, v)
    center = np.mean([origins[p.body] + rotations[p.body] @ p.center for p in pads], axis=0)
    block = Body(mass, center, half_extents=(0.016, 0.02, 0.025), friction=friction)
    block.rotation[:] = rotations[pads[0].body]
    floor = center[2] - 0.025
    wrist = model.body("right_hand").id
    start = origins[wrist].copy()
    lift = 0.05
    normals = []
    held = []
    if reference_xml is not None:
        ref, data = reference_model(reference_xml, model, q, pads, block, floor, dt)
        wrench = np.empty(6)
    for k in range(round(0.7 / dt)):
        t = k * dt
        M, bias, origins, rotations = dynamics(arm, q, v)
        # Track a vertical wrist displacement with a damped inverse Jacobian.
        # The object state never enters the controller.
        u = np.clip((t - 0.1) / 0.4, 0.0, 1.0)
        desired = start + [0.0, 0.0, lift * (0.5 - 0.5 * np.cos(np.pi * u))]
        speed = np.array([0.0, 0.0, lift * 0.5 * np.pi / 0.4 * np.sin(np.pi * u)])
        J = point_jacobian(arm, origins, rotations, wrist, origins[wrist])[:, :7]
        correction = speed + 30 * (desired - origins[wrist])
        reference = J.T @ np.linalg.solve(J @ J.T + np.eye(3) * 1e-5, correction)
        effort = bias.copy()
        effort[:7] += M[:7, :7] @ (100 * (reference - v[:7]))
        effort[:7] = np.clip(effort[:7], [-87] * 4 + [-12] * 3, [87] * 4 + [12] * 3)
        effort[7:] = [-load, load]
        if reference_xml is None:
            q, v, impacts = step(
                arm,
                q,
                v,
                effort,
                dt,
                block,
                pads,
                floor=floor,
                limits=model.jnt_range,
                frictionloss=model.dof_frictionloss,
                iterations=iterations,
                slip_speed=slip_speed,
            )
            normal = sum(c.normal @ c.impulse for c in impacts if c.sphere is not None) / dt
            height = block.position[2]
        else:
            data.qfrc_applied[:9] = effort
            mj.mj_step(ref, data)
            q, v = data.qpos[:9], data.qvel[:9]
            normal = 0.0
            for j in range(data.ncon):
                if np.any(ref.geom_type[data.contact[j].geom] == mj.mjtGeom.mjGEOM_SPHERE):
                    mj.mj_contactForce(ref, data, j, wrench)
                    normal += wrench[0]
            height = data.qpos[11]
        if t >= 0.6:
            normals.append(normal / 2)
            held.append(height - center[2])
    _, _, origins, _ = dynamics(arm, q, v)
    return {
        "mass_kg": mass,
        "friction": friction,
        "effort_N": load,
        "dt": dt,
        "static_threshold_N": mass * 9.81 / (2 * friction),
        "mean_normal_N": float(np.mean(normals)),
        "wrist_lift_m": origins[wrist, 2] - start[2],
        "min_final_lift_m": float(min(held)),
        "held": bool(min(held) >= 0.8 * lift),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot_xml")
    parser.add_argument("gripper_xml")
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--slip-speed", type=float, default=0.0)
    parser.add_argument("--no-dry-friction", action="store_true")
    args = parser.parse_args()
    model, root = load_model(args.robot_xml, args.gripper_xml)
    if args.no_dry_friction:
        model.dof_frictionloss[:] = 0.0
        for joint in root.iter("joint"):
            joint.set("frictionloss", "0")
    agreement = []
    for mass, friction in ((0.2, 0.5), (0.2, 0.2), (0.4, 0.5)):
        for load in (2.0, 4.0, 8.0):
            result = trial(
                model, mass, friction, load, args.dt, args.iterations, slip_speed=args.slip_speed
            )
            ref = trial(model, mass, friction, load, args.dt, args.iterations, root)
            result.update(
                slip_speed=args.slip_speed,
                dry_friction=not args.no_dry_friction,
                mujoco_held=ref["held"],
                mujoco_lift_m=ref["min_final_lift_m"],
                mujoco_normal_N=ref["mean_normal_N"],
            )
            agreement.append(ref["held"] == result["held"])
            print(json.dumps(result), flush=True)
    print(json.dumps({"agreement": sum(agreement), "trials": len(agreement)}))


if __name__ == "__main__":
    main()
