"""Refine a DC motor step response against its analytical two-pole solution."""

import json

import numpy as np

from robophysics.oscillator import Oscillator, connections


def motor(dt):
    # SI units. Constant voltage step from rest, with viscous bearing drag.
    inertia, drag, constant = 0.002, 0.001, 0.1
    resistance, inductance, voltage = 2.0, 0.015, 5.0
    s = Oscillator(
        [inertia, inductance], damping=[drag, resistance], coupling=[[0, -constant], [constant, 0]]
    )

    # Eliminate current, solve the scalar second-order equation for speed,
    # then obtain current from the shaft torque balance.
    a = inertia * inductance
    b = inertia * resistance + drag * inductance
    c = drag * resistance + constant**2
    left, right = np.roots([a, b, c])
    steady = voltage * constant / c
    error = np.zeros(2)
    residual = 0.0
    for step in range(round(1.0 / dt)):
        t = dt * (step + 1)
        fast, slow = np.exp(left * t), np.exp(right * t)
        speed = steady * (1 + (right * fast - left * slow) / (left - right))
        acceleration = steady * left * right * (fast - slow) / (left - right)
        current = (inertia * acceleration + drag * speed) / constant
        s.step(dt, [0, voltage])
        error = np.maximum(error, abs(s.v - [speed, current]))
        residual = max(residual, abs(s.energy() + s.dissipated - s.work))
    return {
        "dt_s": dt,
        "max_speed_error_rad_s": float(error[0]),
        "max_current_error_A": float(error[1]),
        "max_energy_error_J": residual,
        "speed_rad_s": float(s.v[0]),
        "input_J": s.work,
        "stored_J": s.energy(),
        "dissipated_J": s.dissipated,
    }


def absorber():
    # Equal bare primary natural frequency and auxiliary tuning frequency.
    primary = Oscillator([0.5], [200], [0.8])
    pair = Oscillator([0.5, 0.1], connections(2, [(0, None, 200), (0, 1, 40)]), [0.8, 0])
    for multiplier in (0.75, 0.9, 1.0, 1.1, 1.25):
        frequency = 20 * multiplier / (2 * np.pi)
        bare = abs(primary.response(frequency, [1])[0])
        main, secondary = abs(pair.response(frequency, [1, 0]))
        yield {
            "frequency_Hz": float(frequency),
            "bare_mm": float(1000 * bare),
            "primary_mm": float(1000 * main),
            "secondary_mm": float(1000 * secondary),
        }


if __name__ == "__main__":
    for dt in (0.004, 0.002, 0.001, 0.0005):
        print(json.dumps(motor(dt), allow_nan=False))
    for row in absorber():
        print(json.dumps(row, allow_nan=False))
