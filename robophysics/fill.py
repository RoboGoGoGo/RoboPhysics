"""Close a powered tap using only arm encoders and a spring scale."""

import argparse
import json

import numpy as np

from . import objects
from .arm import Arm
from .contact import Sphere
from .sensors import LoadCell, Sensor, SensorSuite
from .world_batch import WorldBatch


def make_station(*, charge=40.0, supply=0.001, aperture=1.0, probes=True, dt=0.002):
    """A rotary actuator straddles a valve handle with two spherical fingers."""
    arm = Arm(
        np.array([0, 0]),
        np.array([-1, 0]),
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.4]]),
        np.array([np.eye(3)] * 2),
        np.array([[0.0, 0.0, 1.0]]),
        np.zeros((2, 3)),
        np.array([np.zeros((3, 3)), np.diag([0.001, 0.001, 0.002])]),
        np.array([0.0, 0.3]),
        np.array([0.0002]),
        np.array([0.01]),
        np.array([0.0, 0.0, -9.81]),
        np.array([False]),
    )
    fingers = (
        [
            Sphere(1, (0.085 * np.cos(t), 0.085 * np.sin(t), 0), 0.012, friction=0)
            for t in (-0.30, 0.30)
        ]
        if probes
        else []
    )
    source = objects.reservoir(volume=supply, elevation=-0.2)
    platform = objects.scale()
    cup = objects.reservoir(
        area=0.005, capacity=0.0003, volume=0.0, mount=platform["plate"], overflow=True
    )
    tap = objects.faucet(source["tank"], cup["tank"], pivot=(0, 0, 0.4), opening=aperture)
    drive = objects.motor((-0.3, 0, 0.2), charge=charge, trigger=tap["opened"])
    pump = objects.pump(drive["shaft"], tap["valve"])
    station = objects.join(
        tap=tap, platform=platform, drive=drive, source=source, cup=cup, line=pump
    )
    return station.world(dt=dt, arm=arm, spheres=fingers, iterations=5)


def scale_ml(state):
    """Water estimate from the displacement of a tared 100 N/m scale."""
    return 1000 * (state["fixture.1.q"] * 100 / 9.81 - 0.1)


def dispense(env, target_ml, *, duration=2.8):
    """Close the valve based on the scale, with a bounded run time for faults."""
    period = round(0.01 / env.dt)
    if env.dt > 0.01 or not 0.6 <= duration < np.inf:
        raise ValueError("Expected at least 0.6 s and a step at or below 10 ms")
    sensors = SensorSuite(
        env,
        {
            "arm.q": "arm.q",
            "arm.v": "arm.v",
            "millilitres": Sensor(LoadCell("platform.spring"), gain=1000 / 9.81),
            "rate": Sensor("platform.plate.v", gain=100000 / 9.81),
        },
        stride=period,
    )
    state = sensors.observe()
    if isinstance(env, WorldBatch) and env.device != "cpu":
        import torch

        target_ml = torch.as_tensor(target_ml, dtype=torch.float64, device=env.device)
        where = torch.where
    else:
        target_ml = np.asarray(target_ml, dtype=float)
        where = np.where
    if tuple(target_ml.shape) not in ((), tuple(state["arm.q"].shape[:-1])):
        raise ValueError("Expected a single target or one per world")
    opened = target_ml * 0 + 0.98
    closed = target_ml * 0 - 0.03
    valid = (target_ml > 0) & (target_ml <= 300)
    if not valid.all():
        raise ValueError("Expected targets within the 300 mL cup capacity")
    closing = state["millilitres"] >= target_ml
    interval = period * env.dt
    for tick in range(round(duration / interval)):
        # Estimate the remaining inflow during sensor lag and handle travel.
        rate = state["rate"]
        # Leave enough time to turn the handle back even if the supply is empty.
        closing = (
            closing
            | (state["millilitres"] + 0.15 * rate >= target_ml)
            | (tick * interval >= duration - 0.5)
        )
        reference = where(closing, closed, opened)
        effort = 5 * (reference - state["arm.q"][..., 0]) - 0.25 * state["arm.v"][..., 0]
        state = sensors.step({"arm.effort": effort.clip(-0.6, 0.6)[..., None]})
    return env.observe()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    targets = np.array([40.0, 80.0, 120.0])
    batch = WorldBatch(make_station(), len(targets), device=args.device)
    if args.device != "cpu":
        batch.capture()
    final = dispense(batch, targets)
    print(
        json.dumps(
            {
                "target_ml": targets.tolist(),
                "scale_ml": scale_ml(final).tolist(),
                "actual_ml": (final["tank.1.volume"] * 1e6).tolist(),
                "valve_rad": final["fixture.0.q"].tolist(),
                "current_A": final["battery.0.current"].tolist(),
                "winding_K": final["thermalmass.0.temperature"].tolist(),
            },
            indent=2,
        )
    )
