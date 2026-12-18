"""Forecast late stress under a fixed 25% compression in ten measured elastomers."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from robophysics.elastic import Elastic, Maxwell, SoftBody

SOURCE = "79b9887b989bc8b420b53cd07b0ea9301b5f00def955febedf451932ee2fd3ed"
TAU = np.array([5, 50, 500, 5000])
START = 5
CUTOFFS = (60, 600, 3600)
TEST = np.arange(3700, 10801, 100)
COUNT = 161


def measurements(path):
    """Read directly from the pinned archive. No extraction or network access."""
    with path.open("rb") as stream:
        source = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            source.update(block)
    if source.hexdigest() != SOURCE:
        raise ValueError("Expected Stress relaxation.zip from Zenodo record 14983287")
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith("-relaxation.csv"):
                continue
            with archive.open(name) as f:
                if f.readline().strip() != b"Force (N),Strain (%),Stress (MPa),Time (s)":
                    raise ValueError("Unexpected measurement columns")
                strain, stress, time = np.loadtxt(f, delimiter=",", usecols=(1, 2, 3), unpack=True)
            window = (time >= START) & (time <= TEST[-1])
            if (
                not np.all(np.diff(time) > 0)
                or time[0] > START
                or time[-1] < TEST[-1]
                or not np.isfinite(stress).all()
                or not np.all(stress[window] > 0)
                or not np.all(abs(strain[window] - 25) <= 0.002)
            ):
                raise ValueError("Invalid sampling times, stresses or held strain")
            yield Path(name).stem.removesuffix("-relaxation"), time, stress * 1e6


def basis(time):
    return -np.expm1(-(np.asarray(time)[:, None] - START) / TAU)


def fit(time, stress, cutoff):
    """Nonnegative transient weights with the initial retained fraction fixed at one."""
    from scipy.optimize import nnls

    # Restrict interpolation to observations available at prediction time.
    seen = time <= cutoff
    grid = np.geomspace(START, cutoff, COUNT)
    y = np.interp(grid, time[seen], stress[seen])
    weights, _ = nnls(basis(grid), 1 - y / y[0])
    if weights.sum() >= 1:
        raise ValueError("Fit would imply nonpositive equilibrium stress")
    return weights, y[-1] / y[0]


def predict(weights, reference_pa, times=TEST):
    """Embed an axial relaxation curve in a fully constrained material point.

    This is an equivalent scalar test. The chosen bulk/shear ratio 2:1
    and prescribed lateral stretch do not identify 3D material properties.
    """
    stretch = 0.75
    F = np.diag([1, 1, stretch])
    unit = -Elastic(1000, 1, 2).stress(F)[2, 2]
    relaxed = reference_pa * (1 - sum(weights)) / unit
    strain = (1 - stretch**2) / 2
    # Under the imposed axial strain each transient nominal stress initially
    # has magnitude stretch * strain * (K + 4 mu / 3).
    shear = reference_pa * weights / (stretch * strain * (2 + 4 / 3))
    branches = [Maxwell(tau, mu, 2 * mu) for tau, mu in zip(TAU, shear, strict=True) if mu > 0]
    body = SoftBody.block(
        (0.01,) * 3, (1,) * 3, Elastic(1000, relaxed, 2 * relaxed), branches=branches
    )
    body.x[:] = body.rest @ F
    body.targets[:] = body.x
    body.pinned[:] = True
    start = START
    retained = []
    for t in times:
        body.hold(float(t - start), gravity=(0, 0, 0))
        retained.append(-body.fields().cauchy[0, 2, 2] / reference_pa)
        start = t
    np.testing.assert_allclose(retained, 1 - basis(times) @ weights, rtol=1e-12)
    return np.array(retained)


def study(path):
    rows = []
    for name, t, stress in measurements(path):
        initial = np.interp(START, t, stress)
        actual = np.interp(TEST, t, stress) / initial
        row = {
            "material": name,
            "reference_kPa": initial / 1000,
            "observed_final_pct": actual[-1] * 100,
            "mae_pp": {"elastic": float(abs(1 - actual).mean() * 100)},
            "fits": {},
        }
        for cutoff in CUTOFFS:
            weights, last = fit(t, stress, cutoff)
            predicted = predict(weights, initial)
            row["fits"][str(cutoff)] = {
                "branch_fractions": weights.tolist(),
                "predicted_final_pct": predicted[-1] * 100,
            }
            row["mae_pp"][f"hold_{cutoff}"] = float(abs(last - actual).mean() * 100)
            row["mae_pp"][f"fit_{cutoff}"] = float(abs(predicted - actual).mean() * 100)
        rows.append((row, actual))
    if len(rows) != 10:
        raise ValueError("Expected the ten material records")
    for row, actual in rows:
        others = [
            other["fits"]["3600"]["branch_fractions"] for other, _ in rows if other is not row
        ]
        predicted = predict(np.mean(others, axis=0), row["reference_kPa"] * 1000)
        row["mae_pp"]["other_nine"] = float(abs(predicted - actual).mean() * 100)
    return {
        "source": "https://doi.org/10.5281/zenodo.14983287",
        "sha256": SOURCE,
        "tau_s": TAU.tolist(),
        "start_s": START,
        "train_samples_per_fit": COUNT,
        "score_times_s": TEST.tolist(),
        "mean_mae_pp": {
            k: np.mean([r["mae_pp"][k] for r, _ in rows]) for k in rows[0][0]["mae_pp"]
        },
        "materials": [r for r, _ in rows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = study(args.archive)
    if args.output:
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(result["mean_mae_pp"], indent=2))
