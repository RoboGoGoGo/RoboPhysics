"""Headless reference simulations. External packages are imported only on request."""

from pathlib import Path

import numpy as np

from robophysics.arm import dynamics
from robophysics.urdf import load_urdf
from robophysics.world import World

from .mechanics import G, rolling_trace

MODEL = Path(__file__).with_name("two_link.urdf")
DT = 0.001
Q = (0.5, -0.6)
V = (0.2, 0.35)


def commands():
    t = DT * np.arange(1000)
    return np.column_stack((1.7 * np.cos(7 * t), 0.4 * np.sin(19 * t) - 0.1))


def arm_world():
    return World(dt=DT, arm=load_urdf(MODEL, geometry="none").arm, q=Q, v=V)


def _reference():
    w = arm_world()
    history = []
    for control in commands():
        state = w.step({"arm.effort": control})
        history.append((state["arm.q"], state["arm.v"]))
    return np.array(history)


def _joint_errors(check, external):
    reference = _reference()
    if np.shape(external) != reference.shape:
        raise ValueError("Arm trajectories have different lengths or dimensions")
    delta = np.asarray(external) - reference
    check.details.update(dt_s=DT, steps=len(delta))
    check.error("angle_rad", delta[:, 0], 1e-7)
    check.error("speed_rad_s", delta[:, 1], 1e-6)


def mujoco_arm(check):
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(MODEL))
    model.opt.timestep = DT
    model.opt.gravity[:] = [0, 0, -G]
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    data = mj.MjData(model)
    data.qpos[:], data.qvel[:] = Q, V
    history = []
    for torque in commands():
        data.qfrc_applied[:] = torque
        mj.mj_step(model, data)
        history.append((data.qpos.copy(), data.qvel.copy()))
    _joint_errors(check, history)


def pybullet_arm(check):
    import pybullet as pb

    c = pb.connect(pb.DIRECT)
    try:
        pb.setTimeStep(DT, physicsClientId=c)
        pb.setGravity(0, 0, -G, physicsClientId=c)
        robot = pb.loadURDF(
            str(MODEL), useFixedBase=True, flags=pb.URDF_USE_INERTIA_FROM_FILE, physicsClientId=c
        )
        joints = [0, 1]
        pb.setJointMotorControlArray(
            robot, joints, pb.VELOCITY_CONTROL, forces=[0.0, 0.0], physicsClientId=c
        )
        for i in joints:
            pb.changeDynamics(
                robot, i, linearDamping=0, angularDamping=0, jointDamping=0, physicsClientId=c
            )
            pb.resetJointState(robot, i, Q[i], V[i], physicsClientId=c)
        history = []
        for torque in commands():
            pb.setJointMotorControlArray(
                robot, joints, pb.TORQUE_CONTROL, forces=torque.tolist(), physicsClientId=c
            )
            pb.stepSimulation(physicsClientId=c)
            states = pb.getJointStates(robot, joints, physicsClientId=c)
            history.append([[s[k] for s in states] for k in (0, 1)])
    finally:
        pb.disconnect(c)
    _joint_errors(check, history)


def _rolling_errors(check, external):
    # Retain the coarse discrepancy as an explicit diagnostic. Apply the
    # same criteria to both engines at the refined step.
    for dt in (DT, DT / 2):
        ref = rolling_trace(dt)
        trace = np.asarray(external(dt))
        if trace.shape != ref.shape:
            raise ValueError("Rolling trajectories have different lengths or dimensions")
        delta = trace - ref
        time = dt * np.arange(1, len(trace) + 1)
        ideal_spin = np.minimum(2.5 * 0.4 * G * time, 5 / 7) / 0.02
        label = f"{dt * 1e6:.0f}us"
        check.details[label] = {
            "dt_s": dt,
            "steps": len(delta),
            "external_peak_vs_coulomb_rad_s": float(abs(trace[:, 2] - ideal_spin).max()),
            "robophysics_peak_vs_coulomb_rad_s": float(abs(ref[:, 2] - ideal_spin).max()),
            "external_final_m_s": trace[-1, 1],
            "robophysics_final_m_s": ref[-1, 1],
            "peak_spin_time_s": float((np.argmax(abs(delta[:, 2])) + 1) * dt),
        }
        for metric, values, limit in (
            ("travel_m", delta[:, 0], 0.005),
            ("speed_m_s", delta[:, 1], 0.05),
            ("spin_rad_s", delta[:, 2], 5.0),
            ("terminal_speed_m_s", delta[-1, 1], 0.01),
        ):
            check.error(label + "_" + metric, values, limit, diagnostic=dt == DT)


def mujoco_rolling(check):
    _rolling_errors(check, _mujoco_trace)


def pybullet_rolling(check):
    _rolling_errors(check, _pybullet_trace)


def _mujoco_trace(dt):
    import mujoco as mj

    model = mj.MjModel.from_xml_string(f"""<mujoco>
      <option timestep="{dt}" gravity="0 0 -{G}" integrator="Euler" cone="elliptic"/>
      <default><geom friction=".4 0 0" condim="3" solref=".004 1"/></default>
      <worldbody>
        <geom type="plane" size="1 1 .01"/>
        <body pos="0 0 .02"><freejoint/><geom type="sphere" size=".02" mass=".2"/></body>
      </worldbody></mujoco>""")
    data = mj.MjData(model)
    data.qvel[0] = 1.0
    history = []
    for _ in range(round(0.3 / dt)):
        mj.mj_step(model, data)
        history.append((data.qpos[0], data.qvel[0], data.qvel[4]))
    return history


def _pybullet_trace(dt):
    import pybullet as pb

    c = pb.connect(pb.DIRECT)
    try:
        pb.setTimeStep(dt, physicsClientId=c)
        pb.setGravity(0, 0, -G, physicsClientId=c)
        plane = pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=c)
        floor = pb.createMultiBody(0, plane, physicsClientId=c)
        shape = pb.createCollisionShape(pb.GEOM_SPHERE, radius=0.02, physicsClientId=c)
        ball = pb.createMultiBody(0.2, shape, basePosition=[0, 0, 0.02], physicsClientId=c)
        pb.changeDynamics(floor, -1, lateralFriction=1.0, physicsClientId=c)
        pb.changeDynamics(
            ball,
            -1,
            lateralFriction=0.4,
            linearDamping=0,
            angularDamping=0,
            rollingFriction=0,
            spinningFriction=0,
            physicsClientId=c,
        )
        pb.resetBaseVelocity(ball, linearVelocity=[1, 0, 0], physicsClientId=c)
        history = []
        for _ in range(round(0.3 / dt)):
            pb.stepSimulation(physicsClientId=c)
            p, _ = pb.getBasePositionAndOrientation(ball, physicsClientId=c)
            v, w = pb.getBaseVelocity(ball, physicsClientId=c)
            history.append((p[0], v[0], w[1]))
    finally:
        pb.disconnect(c)
    return history


def joint_dynamics(check):
    """Independent planar two-link mass, Coriolis and gravity equations."""
    arm = load_urdf(MODEL, geometry="none").arm
    rng = np.random.default_rng(53)
    a, b, length = 0.2, 0.15, 0.4
    m, n = 1.2, 0.6
    errors = []
    for _ in range(128):
        q = rng.uniform(-np.pi, np.pi, 2)
        v = rng.uniform(-4, 4, 2)
        mtx, bias, _, _ = dynamics(arm, q, v)
        inertia = 0.005 + n * b * b
        coupling = n * length * b * np.cos(q[1])
        expected = np.array(
            [
                [
                    0.017 + m * a * a + n * length * length + inertia + 2 * coupling,
                    inertia + coupling,
                ],
                [inertia + coupling, inertia],
            ]
        )
        h = n * length * b * np.sin(q[1])
        elbow = n * G * b * np.sin(q.sum())
        gravity = [(m * a + n * length) * G * np.sin(q[0]) + elbow, elbow]
        coriolis = np.array([-h * (2 * v[0] * v[1] + v[1] ** 2), h * v[0] ** 2])
        errors.append([np.max(abs(mtx - expected)), np.max(abs(bias - gravity - coriolis))])
    check.details.update(seed=53, poses=len(errors))
    check.error("mass_matrix_kg_m2", np.array(errors)[:, 0], 1e-11)
    check.error("bias_N_m", np.array(errors)[:, 1], 1e-10)
