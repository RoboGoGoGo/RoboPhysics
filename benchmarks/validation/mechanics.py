"""Reference trajectories and invariants for free motion, joints and contact."""

import numpy as np

from robophysics.arm import Arm, rollout
from robophysics.contact import Sphere
from robophysics.rigid import Body, step, step_bodies

G = 9.81


def free_fall(check):
    """Ballistic displacement converges at first order, velocity is exact."""
    errors = []
    for dt in (0.004, 0.002, 0.001):
        b = Body(0.4, [0, 0, 4], radius=0.02)
        initial = np.array([0.4, -0.2, 0.5])
        b.velocity[:] = initial
        peak = np.zeros(2)
        for i in range(1, round(0.8 / dt) + 1):
            step_bodies([b], dt)
            t = i * dt
            p = [0, 0, 4] + t * initial - [0, 0, 0.5 * G * t * t]
            v = initial - [0, 0, G * t]
            peak = np.maximum(
                peak, [np.linalg.norm(b.position - p), np.linalg.norm(b.velocity - v)]
            )
        errors.append(peak)
    check.details.update(dt_s=[0.004, 0.002, 0.001], peak_position_m=[p for p, _ in errors])
    check.error("velocity_m_s", max(v for _, v in errors), 1e-10)
    check.error("position_m", errors[-1][0], 0.004)
    check.error("error_ratio", max(np.array(errors)[1:, 0] / np.array(errors)[:-1, 0]), 0.51)


def pendulum(check):
    """Finite-amplitude period for a uniform rod swinging about one end."""
    mass, length = 1.2, 0.8
    com = length / 2
    inertia = mass * length**2 / 12
    model = Arm(
        np.array([0, 0]),
        np.array([-1, 0]),
        np.zeros((2, 3)),
        np.array([np.eye(3)] * 2),
        np.array([[0.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -com]]),
        np.array([np.zeros((3, 3)), np.diag([inertia, inertia, 0.0])]),
        np.array([0.0, mass]),
        np.zeros(1),
        np.zeros(1),
        np.array([0.0, 0.0, -G]),
        np.array([False]),
    )
    dt = 0.001
    initial = np.array([[0.2], [1.2]])
    data = rollout(model, initial, np.zeros_like(initial), np.zeros((2, 7000, 1)), dt)
    for amplitude, trace in zip(initial[:, 0], data, strict=True):
        # K(sin(theta/2)) = pi / (2 AGM(1, cos(theta/2))).
        a, b = 1.0, np.cos(amplitude / 2)
        for _ in range(8):
            a, b = 0.5 * (a + b), np.sqrt(a * b)
        pivot = inertia + mass * com**2
        expected = 2 * np.pi * np.sqrt(pivot / (mass * G * com)) / a
        q, v = trace[:, :, 0].T
        ix = np.flatnonzero((q[:-1] > 0) & (q[1:] <= 0))
        if len(ix) < 3:
            raise AssertionError("Insufficient downward crossings")
        crossings = dt * (1 + ix + q[ix] / (q[ix] - q[ix + 1]))
        energy = 0.5 * pivot * v**2 + mass * G * com * (1 - np.cos(q))
        e0 = mass * G * com * (1 - np.cos(amplitude))
        check.error(f"period_error_at_{amplitude}_rad_seconds", np.diff(crossings) - expected, 5e-6)
        check.error(f"energy_{amplitude}_rad_relative", energy / e0 - 1, 0.003)
    check.details.update(dt_s=dt, steps=len(trace))


def impact(check):
    """Perfectly inelastic normal impact between unequal frictionless spheres."""
    a, b = (
        Body(0.3, [-0.05, 0, 0], radius=0.05, friction=0),
        Body(0.7, [0.05, 0, 0], radius=0.05, friction=0),
    )
    a.velocity[:] = [2.0, 0.15, 0]
    b.velocity[:] = [-0.5, -0.2, 0]

    def invariants():
        momenta = [x.mass * x.velocity for x in (a, b)]
        return (
            sum(momenta),
            sum(
                np.cross(x.position, p) + x.angular_momentum
                for x, p in zip((a, b), momenta, strict=True)
            ),
            0.5 * sum(x.mass * (x.velocity @ x.velocity) for x in (a, b)),
        )

    p, angular0, e = invariants()
    hits = step_bodies([a, b], 0.001, gravity=[0, 0, 0])
    if len(hits) != 1:
        raise AssertionError("Expected one sphere collision")
    p1, angular1, e1 = invariants()
    reduced = a.mass * b.mass / (a.mass + b.mass)
    check.error(
        "normal_speed_m_s",
        np.array([a.velocity[0], b.velocity[0]]) - p[0] / (a.mass + b.mass),
        1e-10,
    )
    check.error("impulse_N_s", np.linalg.norm(hits[0].impulse) - reduced * 2.5, 1e-10)
    check.error("momentum_kg_m_s", p1 - p, 1e-11)
    check.error("angular_momentum_kg_m2_s", angular1 - angular0, 1e-11)
    check.error("dissipation_J", e - e1 - 0.5 * reduced * 2.5**2, 1e-10)


def friction(check):
    """Sliding stop, static hold and breakaway on a horizontal plane."""
    dt = 0.001
    mu = 0.4
    check.details.update(dt_s=dt, mu=mu)
    for speed, ratio, name in ((1.0, 0.0, "slide"), (0.0, 0.8, "hold"), (0.0, 1.2, "breakaway")):
        b = Body(0.2, [0, 0, 0.02], half_extents=[0.04, 0.04, 0.02], friction=mu)
        b.velocity[0] = speed
        acceleration = mu * G * (ratio - 1) if speed or ratio > 1 else 0.0
        errors = []
        for i in range(300):
            step_bodies(
                [b],
                dt,
                floor=0,
                floor_friction=mu,
                iterations=64,
                forces=[[ratio * mu * G * b.mass, 0, 0]],
            )
            t = (i + 1) * dt
            moving = min(t, speed / -acceleration) if acceleration < 0 else t
            expected = speed * moving + 0.5 * acceleration * moving**2
            errors.append(
                [b.velocity[0] - max(0, speed + acceleration * t), b.position[0] - expected]
            )
        velocity, distance = np.array(errors).T
        check.error(name + "_m_s", velocity, 0.0001 if name != "hold" else 1e-6)
        check.error(name + "_m", distance, 0.00055 if name != "hold" else 1e-7)


def rolling_trace(dt=0.001):
    """Uniform solid sphere launched without spin on a Coulomb plane."""
    ball = Body(0.2, [0, 0, 0.02], radius=0.02, friction=0.4)
    ball.velocity[0] = 1.0
    trace = []
    for _ in range(round(0.3 / dt)):
        step_bodies([ball], dt, floor=0, floor_friction=0.4, iterations=16)
        trace.append(
            (ball.position[0], ball.velocity[0], ball.angular_momentum[1] / ball.inertia[1])
        )
    return np.array(trace)


def rolling(check):
    x, v, w = rolling_trace().T
    # v = v0 - mu*g*t and R*omega = (5/2)*mu*g*t until no slip.
    t = 0.001 * np.arange(1, len(v) + 1)
    slide = np.minimum(t, (2 / 7) / (0.4 * G))
    check.error("translation_m_s", v - (1 - 0.4 * G * slide), 1e-6)
    check.error("spin_rad_s", w - 2.5 * 0.4 * G * slide / 0.02, 0.0001)
    check.error("rolling_slip_m_s", v[-1] - 0.02 * w[-1], 1e-10)
    check.error("travel_m", x - (slide - 0.2 * G * slide**2 + 5 / 7 * (t - slide)), 0.00015)
    check.details.update(dt_s=0.001, steps=len(v), final_speed_m_s=v[-1])


def stack(check):
    """Observe accumulated creep and support impulse in a three-box stack."""
    dt = 0.002
    count = 100 if check.quick else 1000
    blocks = [Body(0.1, [0, 0, 0.02 + 0.04 * i], half_extents=[0.03, 0.03, 0.02]) for i in range(3)]
    start = np.stack([b.position for b in blocks])
    shifts = []
    impulse = 0.0
    for _ in range(count):
        hits = step_bodies(blocks, dt, floor=0, iterations=64)
        impulse += sum(h.impulse[2] for h in hits if h.other is None)
        shifts.append(np.stack([b.position for b in blocks]) - start)
    check.details.update(dt_s=dt, steps=count, iterations=64)
    check.error("peak_displacement_m", shifts, 0.0002)
    check.error("support_impulse_N_s", impulse - count * dt * 0.3 * G, 1e-5)
    check.error("final_speed_m_s", [b.velocity for b in blocks], 0.0003)


def grasp(check):
    """Force-driven symmetric pinch above and below the static friction threshold."""
    arm = Arm(
        np.array([0, 0, 0]),
        np.array([-1, 0, 1]),
        np.zeros((3, 3)),
        np.array([np.eye(3)] * 3),
        np.array([[1.0, 0.0, 0.0]] * 2),
        np.zeros((3, 3)),
        np.zeros((3, 3, 3)),
        np.array([0.0, 0.08, 0.08]),
        np.zeros(2),
        np.zeros(2),
        np.array([0.0, 0.0, -G]),
        np.array([True, True]),
    )
    pads = [Sphere(i, (0.0, 0.0, 0.0), 0.005, friction=0.5) for i in (1, 2)]
    dt = 0.001
    threshold = 0.2 * G / (2 * 0.5)
    check.details.update(dt_s=dt, threshold_per_finger_N=threshold)
    for ratio in (0.8, 1.2):
        load = threshold * ratio
        block = Body(0.2, [0, 0, 0], half_extents=[0.02, 0.02, 0.04], friction=0.5)
        q, v = [-0.025, 0.025], [0.0, 0.0]
        n = 100 if ratio < 1 else (100 if check.quick else 1000)
        for _ in range(n):
            q, v, hits = step(arm, q, v, [load, -load], dt, block, pads, iterations=48)
            if len(hits) != 2:
                raise AssertionError("Lost opposing contacts")
        check.error(
            f"speed_{ratio}_m_s", block.velocity[2] - min(0.0, ratio - 1) * G * dt * n, 1e-6
        )
        if ratio > 1:
            check.error("hold_drift_m", block.position, 1e-6)
        else:
            check.details["slip_m"] = float(-block.position[2])


def tumble(check):
    """Torque-free asymmetric box with nonzero translational momentum."""
    b = Body(0.25, [0, 0, 0], half_extents=[0.01, 0.03, 0.04])
    b.angular_momentum[:] = b.inertia * [6, 13, -10]
    b.velocity[:] = [0.1, -0.3, 0.4]

    def invariants():
        p = b.mass * b.velocity
        spin = b.angular_momentum
        return p, spin + np.cross(b.position, p), spin @ b._inverse_inertia() @ spin

    p, angular0, e = invariants()
    peak = np.zeros(4)
    steps = 1000 if check.quick else 100000
    for _ in range(steps):
        step_bodies([b], 0.002, gravity=[0, 0, 0])
        linear, angular, energy = invariants()
        peak = np.maximum(
            peak,
            [
                np.linalg.norm(linear - p),
                np.linalg.norm(angular - angular0),
                abs(energy / e - 1),
                abs(b.rotation.T @ b.rotation - np.eye(3)).max(),
            ],
        )
    check.details.update(dt_s=0.002, steps=steps)
    check.error("momentum_kg_m_s", peak[0], 1e-10)
    check.error("angular_momentum_kg_m2_s", peak[1], 1e-9)
    check.error("spin_energy_relative", peak[2], 1e-9)
    check.error("orthogonality", peak[3], 1e-9)
