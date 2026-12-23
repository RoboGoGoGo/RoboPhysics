"""Numerical reliability checks for scalar contact and mechanism integration."""

import numpy as np

from robophysics import World
from robophysics.fixture import Fixture, Gear
from robophysics.functional import Machine, Spring
from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene
from robophysics.surfaces import ContactPair, pair_key


def rebounds(check):
    """A perfectly elastic ball returns to its start after every two impacts."""
    ball = Body(1, [0, 0, 0], radius=0.05)
    ball.velocity[0] = 20
    scene = StaticScene([Fixed([x, 0, 0], half_extents=[0.01, 0.2, 0.2]) for x in (-0.31, 0.31)])
    pairs = {pair_key("body.0", f"fixed.{i}"): ContactPair(0, restitution=1) for i in range(2)}
    w = World(dt=0.05, bodies=[ball], scene=scene, gravity=[0, 0, 0], surfaces=pairs, max_impacts=2)
    ticks = 20 if check.quick else 1000
    errors = []
    for _ in range(ticks):
        out = w.step()
        a, b = w.contacts
        errors.append(
            [
                a.time_offset - 0.0125,
                b.time_offset - 0.0375,
                np.linalg.norm(out["body.0.position"]),
                w.diagnostics().mechanical_energy - 200,
            ]
        )
    check.details.update(impacts=2 * ticks, seconds=w.time)
    values = np.array(errors)
    check.error("time_s", values[:, :2], 1e-10)
    check.error("position_m", values[:, 2], 1e-9)
    check.error("energy_J", values[:, 3], 1e-8)


def resting_stack(check):
    """Verify sustained support after reducing the normal contact error."""
    blocks = [
        Body(0.2, [0, 0, 0.025 + i * 0.05], half_extents=[0.04, 0.04, 0.025]) for i in range(4)
    ]
    ticks = 20 if check.quick else 500
    for warm in (False, True):
        w = World(dt=0.002, bodies=blocks, floor=0, iterations=4, warm_start=warm)
        _support(check, w, blocks, ticks, "warm_" if warm else "")


def _support(check, w, blocks, ticks, prefix):
    w.step()
    baseline = w.diagnostics()
    w.reset()
    errors = []
    impulse = 0.0
    passes = 0
    matches = 0
    for _ in range(ticks):
        state, _ = w.step_adaptive(max_contact_error=1e-4, max_iterations=512, max_substeps=1)
        report = w.diagnostics()
        passes += report.solver_iterations
        matches += report.warm_starts
        impulse += sum(h.impulse[2] for h in w.contacts if h.other is None)
        motion = max(
            np.linalg.norm(state[f"body.{i}.position"] - b.position) for i, b in enumerate(blocks)
        )
        errors.append([report.contact_error, report.max_penetration, motion])
    check.details.update(
        ticks=ticks,
        dt_s=w.dt,
        first_tick_four_pass_error_m_s=baseline.contact_error,
    )
    check.details[prefix + "mean_iterations"] = passes / ticks
    if prefix:
        check.details["warm_starts"] = matches
        check.error("iteration_ratio", (passes / ticks) / check.details["mean_iterations"], 0.5)
    residual, overlap, drift = np.array(errors).T
    check.error(prefix + "residual_m_s", residual, 1e-4)
    check.error(prefix + "overlap_m", overlap, 1e-5)
    check.error(prefix + "drift_m", drift, 1e-4)
    check.error(prefix + "support_impulse_Ns", impulse - 0.8 * 9.81 * w.time, 1e-4)


def transmission(check):
    """Compare a spring-driven gear pair to its reduced one-coordinate solution."""

    def shaft(x, q):
        return Fixture(
            [Fixed([x, 0, 0], radius=0.1)], [1.0], [0, 0, 1], [-10, 10], pivot=[x, 0, 0], q=q
        )

    a, b = shaft(0, 0.1), shaft(1, -0.2)
    spring = Spring(b, 5.0)
    w = World(Machine(spring, fixtures=[a, b], gears=[Gear(0, 1, -2)]), dt=0.01, gravity=[0, 0, 0])
    inertia = a.inertia + 4 * b.inertia
    stiffness = 4 * spring.stiffness
    q, v = a.q, a.v
    ticks = 20 if check.quick else 500
    errors = []
    passes = 0
    for _ in range(ticks):
        out, n = w.step_adaptive(max_energy_error=0.003)
        passes += n
        h = w.dt / n
        for _ in range(n):
            v = (inertia * v - h * stiffness * q) / (inertia + h * h * stiffness)
            q += h * v
        report = w.diagnostics()
        errors.append(
            [
                report.constraint_error,
                out["fixture.0.q"] - q,
                out["fixture.0.v"] - v,
                report.mechanical_energy - 0.5 * (inertia * v * v + stiffness * q * q),
                report.energy_drift,
            ]
        )
    check.details.update(ticks=ticks, substeps=passes, seconds=w.time)
    phase, angle, speed, energy, delta = np.array(errors).T
    check.error("phase_rad", phase, 1e-12)
    check.error("angle_rad", angle, 1e-10)
    check.error("speed_rad_s", speed, 1e-9)
    check.error("energy_J", energy, 1e-10)
    check.error("tick_energy_change_J", delta, 0.003)
    check.error("energy_gain_J", np.maximum(delta, 0), 1e-12)
