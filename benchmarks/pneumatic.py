"""Compare the air integrator with a separate continuous cylinder model."""

import json

import numpy as np

from robophysics.pneumatic import (
    AIR,
    CP,
    CV,
    GAMMA,
    Chamber,
    Cylinder,
    Pneumatic,
    R,
    Reservoir,
    Valve,
)

SUPPLY = Reservoir(400000, 300)
PORT = 0.35e-6
AREA = 4e-4
DEAD = 50e-6
END = 0.3


def _continuous(t, state):
    # Independent state variables and nozzle expression. The reference
    # uses temperature rather than stored energy and integrates all rates
    # together. The inlet moves from sonic to subsonic during the stroke.
    q, v, mass, temp = state
    volume = DEAD + AREA * q
    p = mass * R * temp / volume
    mach2 = 2 * ((SUPPLY.pressure / p) ** ((GAMMA - 1) / GAMMA) - 1) / (GAMMA - 1)
    mach = np.sqrt(min(1, mach2))
    throat_t = SUPPLY.temperature / (1 + 0.5 * (GAMMA - 1) * mach**2)
    throat_p = SUPPLY.pressure * (throat_t / SUPPLY.temperature) ** (GAMMA / (GAMMA - 1))
    flux = PORT * throat_p / (R * throat_t) * mach * np.sqrt(GAMMA * R * throat_t)
    heat = 0.3 * (310 - temp)
    rate = (heat + flux * (CP * SUPPLY.temperature - CV * temp) - p * AREA * v) / (mass * CV)
    acceleration = (AREA * (p - AIR.pressure) - 900 * q - 20 * v - 6) / 0.5
    return [v, acceleration, flux, rate]


def compare():
    from scipy.integrate import solve_ivp

    initial = [0.035, 0.0, 180000 * (DEAD + 0.035 * AREA) / (R * 295), 295]
    reference = solve_ivp(
        _continuous,
        (0, END),
        initial,
        method="DOP853",
        dense_output=True,
        rtol=1e-12,
        atol=1e-14,
        max_step=0.0005,
    )
    if not reference.success:
        raise ArithmeticError(reference.message)
    rows = []
    for count in (75, 150, 300, 600):
        system = Pneumatic(
            [Chamber(DEAD, 180000, 295, 0.3, 310)],
            valves=[Valve(SUPPLY, 0, PORT)],
            cylinders=[Cylinder(0, AREA, 0.14, 0.5, stiffness=900, position=0.035, damping=20)],
        )
        dt = END / count
        q, v, mass, temp = reference.sol(np.arange(1, count + 1) * dt)
        pressure = mass * R * temp / (DEAD + AREA * q)
        errors = []
        for i in range(count):
            s = system.step(dt, loads=[-6])
            errors.append(
                [
                    1e3 * (s.q[0] - q[i]),
                    s.v[0] - v[i],
                    s.temperature[0] - temp[i],
                    s.pressure[0] - pressure[i],
                    system.balance(),
                ]
            )
        keys = ("position_mm", "speed_m_s", "temperature_K", "pressure_Pa", "balance_J")
        rows.append(
            {
                "step_ms": 1e3 * dt,
                "max_abs": dict(zip(keys, np.max(np.abs(errors), axis=0), strict=True)),
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
