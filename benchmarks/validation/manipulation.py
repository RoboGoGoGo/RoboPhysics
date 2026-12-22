"""Closed-loop crate transport and three-finger ball pickup with negative controls."""

import numpy as np

from benchmarks.lift_cycles import run
from robophysics.task_config import TaskConfig, host
from robophysics.tasks import example


def _lift(check, device, worlds, cycles):
    result = run(worlds, cycles, device, seed=37, retries=2)
    check.details.update(result)
    placements = worlds * cycles
    weak = worlds // 2
    check.error("failed_worlds", result["failed"], 0)
    check.error("missing_placements", result["placements"] - placements, 0)
    check.error("missing_hold_intervals", result["hold_intervals"] - placements * 5, 0)
    check.error("miss_count_error", np.array(result["misses_by_phase"]) - [weak, 0, 0, 0, 0], 0)
    check.error("missing_recoveries", result["recovered_weak"] - weak, 0)
    check.error("height_m", result["peak_hold_height_error_m"], 0.007)
    check.error("slip_m", result["peak_hold_slip_m"], 0.002)
    check.error("impulse_Ns", result["peak_hold_impulse_error_Ns"], 1e-9)
    check.error("lateral_drift_m", result["peak_placement_drift_m"], 0.005)


def lift(check):
    _lift(check, "cpu", 2 if check.quick else 8, 1 if check.quick else 3)


def endurance(check):
    _lift(check, "cuda", 32, 2 if check.quick else 25)


def parallel_lift(check):
    _lift(check, "cuda", 128 if check.quick else 2048, 1 if check.quick else 3)


def _tripod(check, device, worlds):
    spec = example("tripod_pick")
    spec["kwargs"]["device"] = device
    config = TaskConfig.from_dict(spec)
    batch, _ = config.build(worlds, fused=device == "cuda")
    env = batch.world
    stride = config.kwargs["scene"]["physics_hz"] // config.control_hz
    # Hold the lifted hand still, then open it without lowering the wrist.
    pickup = config.max_steps
    release = pickup + (10 if check.quick else 60)
    controls = np.zeros((release + 30, worlds, 4))
    controls[:9, :, 0] = 0.012
    controls[9:, :, 0] = 0.095
    controls[:release, :, 1:] = 0.024
    controls[:, 1::2, 3] = 0
    trace = env.rollout(
        {"arm.target_q": env._array(controls)},
        stride=stride,
        fields=("body.0.position", "body.0.velocity"),
    )
    z = host(trace["body.0.position"])[:, :, 2]
    vz = host(trace["body.0.velocity"])[:, :, 2]
    floor_height = 0.030
    check.details.update(
        worlds=worlds,
        hold_s=(release - pickup) / config.control_hz,
        physics_steps_per_world=len(controls) * stride,
        open_finger_worlds=worlds // 2,
    )
    held = z[pickup : release + 1, ::2]
    check.error("hold_height_m", held - batch.goal["target"], batch.goal["tolerance"])
    check.error("hold_drift_m", held - held[0], 0.0005)
    check.error("open_finger_lift_m", z[: release + 1, 1::2] - floor_height, 0.005)
    check.error("released_height_m", z[-5:] - floor_height, 0.0001)
    check.error("released_vertical_speed_m_s", vz[-5:], 0.001)


def tripod(check):
    _tripod(check, "cpu", 2)


def parallel_tripod(check):
    _tripod(check, "cuda", 16 if check.quick else 256)
