"""Separate identification and open-loop validation on DFKI hardware logs."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from robophysics.calibration import fit_hinge
from robophysics.rigid import step_scene

SOURCE = (
    "https://raw.githubusercontent.com/dfki-ric-underactuated-lab/"
    "torque_limited_simple_pendulum/dbd72be94453939a75e0833ab0da00816daa1329/"
    "results/control_method_"
)
DIGESTS = {
    "energy_shaping": "e1844e56f87cf763bdecb3f6f7e5b622a9a3b2d71e907b48ed6148b0a059c209",
    "ilqr": "f678b8650c167b04476be244f1b2d807d3e0949c5d7b7fa58522164bdcad0afe",
    "direct_collocation": "c3f990980169815b93ab37078780e13803327dcb6fc9e019f2d261b988cdaf8f",
    "ddp": "14748fd189abae7b6392a016f2f0494b54bb2a8c014bc435a84b58dbecb2da35",
}


def trace(name):
    path = Path("build") / (name + ".csv")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(SOURCE + name + "/data_measured.csv", timeout=30) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
            raise ValueError("Measurement digest mismatch")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected contents of {path}")
    return np.loadtxt(path, delimiter=",", skiprows=1).T


def replay(model, data, horizon, *, detailed=False):
    t, q, v, tau = data
    errors = []
    i = 0
    while i < len(t) - 1:
        end = np.searchsorted(t, t[i] + horizon)
        if end >= len(t):
            break
        pos, vel = q[i : i + 1].copy(), v[i : i + 1].copy()
        for k in range(i, end):
            pos, vel, _ = step_scene(
                q=pos,
                v=vel,
                effort=[(tau[k] + tau[k + 1]) / 2],
                dt=t[k + 1] - t[k],
                bodies=(),
                spheres=(),
                **model,
            )
        errors.append([pos[0] - q[end], vel[0] - v[end]])
        i = end
    if not errors:
        raise ValueError("No complete evaluation windows")
    rms = np.sqrt(np.mean(np.square(errors), axis=0))
    if detailed:
        return {
            "windows": len(errors),
            "rms": rms.tolist(),
            "p95_absolute": np.quantile(np.abs(errors), 0.95, axis=0).tolist(),
            "bias": np.mean(errors, axis=0).tolist(),
        }
    return len(errors), rms


def evaluate():
    fit = fit_hinge(*trace("ilqr"), window=20)
    models = {"fitted": fit.model(), "no_losses": replace(fit, damping=0.0, friction=0.0).model()}
    results = []
    for name in ("direct_collocation", "ddp", "energy_shaping"):
        data = trace(name)
        for duration in (0.05, 0.2, 0.5):
            results.append(
                {
                    "log": name,
                    "horizon_s": duration,
                    **{
                        key: replay(model, data, duration, detailed=True)
                        for key, model in models.items()
                    },
                }
            )
    return {
        "fit_log": "ilqr",
        "sha256": DIGESTS,
        "fit": asdict(fit),
        "units": ["rad", "rad/s"],
        "evaluations": results,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
