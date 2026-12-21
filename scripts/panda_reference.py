"""MuJoCo reference model and contact measurements for simulator tests."""

from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from robophysics.panda import panda_xml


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
