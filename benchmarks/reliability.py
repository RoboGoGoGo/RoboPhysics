"""Numerical regression gates and optional held-out TCLab heater comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from robophysics.fixture import Fixture
from robophysics.functional import (
    Battery,
    Circuit,
    Conductor,
    Machine,
    Motor,
    Resistor,
    Spring,
    Tank,
    ThermalMass,
    Valve,
)
from robophysics.scene import Fixed

TCLAB_SHA256 = "eb47c65abd5cdf39571c9df3e6256d9f43d8d770c77ec4bebe3fbcbfb39c1a1f"


def _require(ok, message):
    if not ok:
        raise AssertionError(message)


def _slider(**options):
    return Fixture([Fixed([0, 0, 0], radius=0.05)], [1], [1, 0, 0], [-2, 2], **options)


def convergence():
    """Integrate for one second, comparing four independent closed forms."""
    errors = []
    for n in (50, 100, 200, 400):
        oscillator, drive = _slider(q=1), _slider()
        # I=(3-v)/2, m=1, hence dv/dt=(3-v)/2.
        motor = Motor("+", "-", 1, drive, 1)
        source = Battery(3, 10, 1)
        block = ThermalMass(10, 350)
        above, below = Tank(0.1, 0.2, 0.1), Tank(0.1, 0.2)
        link = Valve(above, below, 0.005, discharge=0.6)
        m = Machine(
            Spring(oscillator, 4),
            Circuit(source, motor),
            Conductor(block, 300, 5),
            link,
            fixtures=[oscillator, drive],
        )
        for _ in range(n):
            m.step(1 / n)
        # For equal areas, d(sqrt(h1-h2))/dt = -Cd*A_orifice*sqrt(2g)/A_tank.
        errors.append(
            [
                abs(oscillator.q - np.cos(2)),
                abs(drive.v - 3 * (1 - np.exp(-0.5))),
                abs(block.temperature - (300 + 50 * np.exp(-0.5))),
                abs(above.level - below.level - (1 - 0.03 * np.sqrt(19.62)) ** 2),
            ]
        )
    errors = np.array(errors)
    _require(np.all(errors[1:] < 0.56 * errors[:-1]), "Timestep refinement failed")
    _require(np.all(errors[-1] < [0.003, 0.001, 0.012, 0.0001]), "Analytical error exceeds bound")
    return dict(
        zip(("spring_m", "drive_m_s", "cooling_K", "head_m"), errors.T.tolist(), strict=True)
    )


def endurance(steps):
    """Closed energy and water inventories, alternating flow and damped motion."""
    if type(steps) is not int or steps <= 0:
        raise ValueError("Expected a positive step count")
    dt = 0.01
    joint = _slider(q=0.9)
    spring = Spring(joint, 25, damping=0.1)
    hot, cold = ThermalMass(2, 320), ThermalMass(4, 290)
    battery = Battery(6, 100, 1, thermal=hot)
    circuit = Circuit(battery, Resistor("+", "-", 2, thermal=cold))
    a, b = Tank(0.1, 0.1, 0.04, temperature=340), Tank(0.1, 0.1, 0.06, temperature=300)
    m = Machine(spring, circuit, Conductor(hot, cold, 1), Valve(a, b, 0.0002), fixtures=[joint])

    def total():
        return battery.energy + hot.capacity * hot.temperature + cold.capacity * cold.temperature

    energy = total()
    previous = spring.energy
    peak = np.zeros(4)
    for i in range(steps):
        a.pressure = 2000 if i // 100 % 2 else -2000
        m.step(dt)
        mechanical = spring.energy + 0.5 * joint.v**2
        peak = np.maximum(
            peak,
            [
                abs(total() - energy),
                abs(a.mass + b.mass - 100),
                abs(a.mass * a.temperature + b.mass * b.temperature - 31600),
                mechanical - previous,
            ],
        )
        previous = mechanical
    _require(np.all(peak < [1e-6, 1e-8, 1e-5, 1e-12]), "Inventory drift or spring energy growth")
    _require(abs(battery.charge - max(0, 100 - steps * 0.02)) < 1e-9, "Charge drift")
    return {
        "steps": steps,
        "seconds": dt * steps,
        "max_electrothermal_J": peak[0],
        "max_water_kg": peak[1],
        "max_mixing_kg_K": peak[2],
        "max_spring_gain_J": peak[3],
        "final_charge_C": battery.charge,
    }


def fit_heater(command, temperature):
    """Fit the step response of two coupled nodes using only calibration samples.

    Normalize heater heat capacity to 1 J/K and sensor capacity to 0.001 J/K.
    Vectorize the same implicit 2x2 solve over a fixed grid of loss and sensor
    rates. Response is linear in input power for any pair of rates.
    """
    ambient = temperature[:10].mean()
    loss = np.geomspace(0.002, 0.03, 180)[:, None]
    sensor = np.geomspace(0.01, 1, 100)
    det = (1 + loss) * (1 + sensor) + 0.001 * sensor
    heater = reading = 0
    xy = xx = 0
    for power, target in zip(command[1:], temperature[1:], strict=True):
        rhs = heater + power / 100
        heater = ((1 + sensor) * rhs + 0.001 * sensor * reading) / det
        reading = (reading + sensor * heater) / (1 + sensor)
        xy += reading * (target - ambient)
        xx += reading**2
    i, j = np.unravel_index(np.argmax(xy**2 / xx), xx.shape)
    return ambient, loss[i, 0], sensor[j], xy[i, j] / xx[i, j]


def measured(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TCLAB_SHA256:
        raise ValueError("Expected the pinned APMonitor single-heater measurements")
    _, command, temp = np.loadtxt(raw.splitlines(), delimiter=",", skiprows=1).T
    split = 200
    bath, k, rate, gain = fit_heater(command[:split], temp[:split])
    heater, sensor = ThermalMass(1, bath + 273.15), ThermalMass(0.001, bath + 273.15)
    m = Machine(Conductor(heater, sensor, 0.001 * rate), Conductor(heater, bath + 273.15, k))
    prediction = [bath]
    for u in command[1:]:
        heater.power = gain * u / 100
        m.step(1)
        prediction.append(sensor.temperature - 273.15)
    error = prediction - temp
    held = error[split:]
    _require(np.mean(held**2) < 1 and np.max(abs(held)) < 2, "TCLab prediction outside tolerance")
    return {
        "sha256": TCLAB_SHA256,
        "train": split,
        "test": len(held),
        "ambient_C": bath,
        "loss_per_s": k,
        "sensor_per_s": rate,
        "full_power_K_s": gain,
        "fit_rmse_K": np.sqrt(np.mean(error[:split] ** 2)),
        "test_rmse_K": np.sqrt(np.mean(held**2)),
        "test_peak_K": np.max(abs(held)),
        "hold_last_rmse_K": np.sqrt(np.mean((temp[split:] - temp[split - 1]) ** 2)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tclab", type=Path)
    parser.add_argument("--steps", type=int, default=100000)
    args = parser.parse_args()
    result = {"absolute_errors": convergence(), "endurance": endurance(args.steps)}
    if args.tclab:
        result["tclab"] = measured(args.tclab)
    print(json.dumps(result, indent=2, allow_nan=False))
