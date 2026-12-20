from dataclasses import replace

import numpy as np
import pytest
from test_rigid import jaws

from robophysics.actuation import SeriesMotor
from robophysics.identification import StanceDetector, fit_series_motor, fit_torques
from robophysics.world import World
from robophysics.world_batch import WorldBatch

motor = SeriesMotor(12, 2, 0.01, 0.04, 0.0001, 10, 100, 0.4, 0.1, 0.1, rotor_drag=0.001)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_limiting(device):
    if device == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    model = replace(motor, current_limit=[1.0, 2.0], derate_start=293.2, shutdown=293.6)
    w = World(arm=jaws(), dt=0.001, effort_limits=[20, 20], motor=model)
    b = WorldBatch(w, 2, device=device)
    if device == "cuda":
        b.capture()
    action = {"arm.voltage": [12, -12]}
    for n in (3, 30):
        x = w.step(action, steps=n)
        b.step(action, steps=n)
        for key, val in b.state_dict()[0]["state"].items():
            np.testing.assert_allclose(x[key], val, atol=1e-10)
        assert (abs(x["arm.current"]) <= x["arm.available_current"]).all()
    assert (x["arm.available_current"] < 1.0).all()
    assert (x["arm.copper_energy"] > 0).all()
    with pytest.raises(ValueError):
        replace(model, shutdown=293).bind(0.001, (2,), None)


def test_motor_fit():
    dt = 0.001
    c = motor.bind(dt, (1,), None)
    x = {
        "arm." + k: np.zeros(1)
        for k in (
            "q",
            "v",
            "rotor_q",
            "rotor_v",
            "current",
            "voltage",
            "effort",
            "winding_temperature",
        )
    }
    x["arm.winding_temperature"][:] = motor.ambient
    log = {k: [val.item()] for k, val in x.items()}
    for i in range(800):
        x["arm.voltage"][:] = 7 * np.sin(0.055 * i) + 3 * np.cos(0.41 * i)
        c.advance(np, x, None, np.array([100.0]))
        x["arm.q"] += dt * x["arm.v"]
        x["arm.v"][:] = np.sin(0.1 * i)
        for k, val in x.items():
            log[k].append(val.item())
    rec = {
        k.removeprefix("arm.").replace("winding_", ""): a[1:]
        if k in ("arm.voltage", "arm.effort")
        else a
        for k, a in log.items()
    }
    fitted = fit_series_motor(dt=dt, ratio=10, voltage_limit=12, **rec)
    for k, v in vars(motor).items():
        if v is not None:
            np.testing.assert_allclose(getattr(fitted, k), v, rtol=1e-7)


def test_estimates():
    q, v, a = np.random.default_rng(543).normal(size=(3, 300, 2))
    y = np.sin(q) + 0.4 * v + 2 * a
    f = fit_torques(q[:200], v[:200], a[:200], y[:200])
    np.testing.assert_allclose(f.predict(q[200:], v[200:], a[200:]), y[200:], atol=0.01)
    assert StanceDetector.fit([0, 10] * 8).classify([0, 6, 2, 1]).tolist() == [
        False,
        True,
        True,
        False,
    ]
