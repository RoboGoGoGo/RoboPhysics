"""Separate identification and open-loop validation on DFKI hardware logs."""

import hashlib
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


def replay(model, data, horizon):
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
    return len(errors), np.sqrt(np.mean(np.square(errors), axis=0))


if __name__ == "__main__":
    fit = fit_hinge(*trace("ilqr"), window=20)
    print(fit)
    for name in ("direct_collocation", "ddp"):
        for duration in (0.05, 0.2):
            print(name, duration, replay(fit.model(), trace(name), duration))
