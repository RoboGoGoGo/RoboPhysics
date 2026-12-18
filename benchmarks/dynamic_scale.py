"""Estimate water mass during rebound from tared force and vertical motion."""

import json

import numpy as np

from robophysics.sensors import mass_from_motion
from robophysics.wet_elastic_trials import WetDrive


def drop(layers):
    """Record the same 260 ms, including free flight, for every fill."""
    scene = WetDrive("softscale", 250)
    samples = []
    for _ in range(65):
        scene.advance(layers)
        frame = scene.measure()
        samples.append([frame["load_N"], frame["water_shift_mm"], frame["pad_shift_mm"]])
    return np.array(samples), scene.pad.mass.sum(), 1000 * scene.water.mass


def measure(samples, tare_mass):
    force, rise, platform = samples.T
    return 1000 * mass_from_motion(
        force, 0.004, rise[-1] / 1000, tare_mass=tare_mass, tare_rise=platform[-1] / 1000
    )


def compare(samples, tare_mass, rng):
    delayed = samples.copy()
    delayed[:, 0] = np.r_[0.0, 0.0, samples[:-2, 0]]
    aligned = samples[:-2].copy()
    aligned[:, 0] = delayed[2:, 0]
    noisy = samples + rng.normal(size=(64, *samples.shape)) * [0.02, 1.0, 1.0]
    return {
        "last_40_ms": samples[-10:, 0].mean() * 1000 / 9.81,
        "whole_interval": samples[:, 0].mean() * 1000 / 9.81,
        "motion": measure(samples, tare_mass),
        "motion_force_8_ms_late": measure(delayed, tare_mass),
        "motion_aligned_at_252_ms": measure(aligned, tare_mass),
        "motion_noisy": np.array([measure(row, tare_mass) for row in noisy]),
    }


def main():
    rng = np.random.default_rng(131)
    errors = {}
    for layers in range(11):
        samples, tare, target = drop(layers)
        estimates = compare(samples, tare, rng)
        for name, result in estimates.items():
            errors.setdefault(name, []).extend(np.atleast_1d(result - target))
        print(
            json.dumps(
                {
                    "mass_g": target,
                    "estimates_g": {name: np.mean(result) for name, result in estimates.items()},
                },
                allow_nan=False,
            ),
            flush=True,
        )
    for name, values in errors.items():
        error = np.abs(values)
        print(
            json.dumps(
                {
                    "method": name,
                    "samples": len(values),
                    "mae_g": error.mean(),
                    "max_g": error.max(),
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
