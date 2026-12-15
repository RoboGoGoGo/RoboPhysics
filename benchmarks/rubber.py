"""Fit Treloar uniaxial stresses and evaluate unseen deformation modes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from robophysics.elastic import Elastic

SOURCE = "8ba103d345d41a5a5a507b6bb7a68df752ef28b2deafeb53383416077a7f626a"


def measurements(path):
    import pymupdf

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE:
        raise ValueError("Expected the pinned Anssari-Benam and Bucchi PDF")
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        table = doc[32].get_text().rsplit("[MPa]", 1)[-1]
    values = np.array([float(x) for x in table.split()]).reshape(-1, 2)
    if len(values) != 56:
        raise ValueError("Unexpected Table A.1 layout")
    samples = {}
    for i, (mode, count) in enumerate([("uniaxial", 25), ("biaxial", 17), ("planar", 14)]):
        rows = values[:42].reshape(14, 3, 2)[:, i]
        if i < 2:
            rows = np.vstack([rows, values[42:48].reshape(3, 2, 2)[:, i]])
        if i == 0:
            rows = np.vstack([rows, values[48:]])
        if len(rows) != count or not np.all(rows[0] == [1, 0]) or np.any(np.diff(rows[:, 0]) <= 0):
            raise ValueError("Unexpected stretch series")
        samples[mode] = rows.T
    return samples


def deformation(mode, stretch):
    # Incompressible test path. Direction 3 is traction free.
    transverse = {"uniaxial": stretch**-0.5, "biaxial": stretch, "planar": np.ones_like(stretch)}[
        mode
    ]
    return np.column_stack((stretch, transverse, 1 / (stretch * transverse)))[:, :, None] * np.eye(
        3
    )


def predict(material, mode, stretch):
    F = deformation(mode, stretch)
    sigma = material.stress(F) @ F.transpose(0, 2, 1)
    # Eliminate the incompressibility multiplier by subtracting the
    # traction-free stress. Table A.1 reports Cauchy stresses in MPa.
    return (sigma[:, 0, 0] - sigma[:, 2, 2]) * 1e-6


def fit(stretch, stress, *, gent):
    # For each trial chain limit the stress is linear in shear modulus.
    # Minimize squared Cauchy stress error in MPa on uniaxial data alone.
    base = predict(Elastic(1, 1e6, 1e6), "uniaxial", stretch)
    strain = stretch**2 + 2 / stretch - 3
    limits = strain.max() + np.geomspace(0.001, 1e4, 4096) if gent else np.array([np.inf])
    basis = base / (1 - strain / limits[:, None])
    moduli = (basis @ stress) / (basis * basis).sum(1)
    best = np.argmin(((basis * moduli[:, None] - stress) ** 2).sum(1))
    # Density and bulk are placeholders. Neither affects this stress difference.
    return Elastic(1, moduli[best] * 1e6, 1e6, limits[best])


def report(samples):
    for gent in (False, True):
        material = fit(*samples["uniaxial"], gent=gent)
        for mode, (stretch, stress) in samples.items():
            predicted = predict(material, mode, stretch)
            error = predicted - stress
            yield {
                "model": "Gent" if gent else "neo-Hookean",
                "mode": mode,
                "split": "fit" if mode == "uniaxial" else "held-out",
                "count": len(stress),
                "shear_Pa": float(material.shear),
                "limit": float(material.limit) if gent else None,
                "rmse_MPa": float(np.sqrt(np.mean(error**2))),
                "mae_MPa": float(np.abs(error).mean()),
                "peak_abs_error_MPa": float(np.abs(error).max()),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    for row in report(measurements(parser.parse_args().pdf)):
        print(json.dumps(row, allow_nan=False))
