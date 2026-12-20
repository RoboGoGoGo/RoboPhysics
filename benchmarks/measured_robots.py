"""Held-out robot telemetry. Run from the project root with scipy installed."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

from robophysics.identification import StanceDetector, fit_torques

HASHES = {
    "sarcos_inv.mat": "b8a249733253ba6097372fedee7696833fcf30de42037d5b4a7227f21a6d1d97",
    "sarcos_inv_test.mat": "161a59b5c3b4f4b404584323f181607b2acbe620eb134dc720760dc3f38f5cec",
    "GO1_matress.csv": "24a48b1ee59ea1e74f2eabaf6413f8ed1f4ed13c4909f1835296ed2fc1e87773",
    "GO1_normal_surface.csv": "a55605969d0c95067cef534504bb9eae0b19cbd7ec42637d76d9a4b5027304ff",
    "GO1_slippery_surface.csv": "7bd2ec60a7d3ced70cf19ed580403aadbf403cb57381b1bce15cce92b59bd098",
}


def read(name):
    root = (
        "https://gaussianprocess.org/gpml/data/"
        if name.endswith(".mat")
        else "https://raw.githubusercontent.com/MichaelMarav/ProbabilisticContactEstimation/8977bbd6bc027341b547e55c1c7416eda1392001/offline/data/"
    )
    path = Path("build") / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(root + name, timeout=60) as f:
            data = f.read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError("Unexpected recording digest")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    if name.endswith(".mat"):
        return np.split(loadmat(path)[path.stem], 4, axis=1)
    # Only Fz is sampled throughout. The IMU columns end earlier.
    return np.loadtxt(path, delimiter=",", usecols=(0,))


def report():
    train = read("sarcos_inv.mat")
    q, v, a, tau = read("sarcos_inv_test.mat")
    fit = fit_torques(*train)
    residual = fit.predict(q, v, a) - tau
    var = np.mean((tau - train[-1].mean(0)) ** 2, axis=0)
    rms = np.sqrt(np.mean(residual**2, axis=0))
    rule = StanceDetector.fit(read("GO1_normal_surface.csv"))
    loads = {}
    for k in ("normal_surface", "matress", "slippery_surface"):
        f = read("GO1_" + k + ".csv")
        stance = rule.classify(f)
        loads[k] = {
            "samples": len(f),
            "load_quantiles": np.quantile(f, [0.1, 0.5, 0.9]).tolist(),
            "estimated_duty": float(stance.mean()),
            "rising_edges": int(np.sum(~stance[:-1] & stance[1:])),
        }
    return {
        "sha256": HASHES,
        "sarcos": {
            "train": len(train[0]),
            "test": len(q),
            "rms": rms.tolist(),
            "training_mean_rms": np.sqrt(var).tolist(),
            "normalized_mse": (rms**2 / var).tolist(),
        },
        "go1": {"thresholds": asdict(rule), "fit": "normal_surface", "force_summary": loads},
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
