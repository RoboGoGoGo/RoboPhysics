"""Compare Panda static inverse dynamics against NAD lift-and-hold torque telemetry."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from robophysics.arm import dynamics
from robophysics.contact import point_jacobian
from robophysics.panda import Panda

REVISION = "88838bce278e381a830a71af83e27dfbb1dac414"
CHECKSUM = "1483300e7926de3a877e0619b759d2fbb2709f99e3d833417c6dd6012e980bd6"
GROUPS = (slice(3, 6), slice(6, 8), slice(8, 10), slice(10, 17))


def trials():
    tests = (6, 1, 1, 6, 3)
    for mass, index in zip(range(200, 601, 100), tests, strict=True):
        for repeat in range(1, 8):
            split = "test" if repeat == index else "train"
            yield (
                f"{split}/{mass}_{repeat:03}.csv",
                mass * 0.001,
                ("unseen_mass" if mass == 600 else split),
            )


def load(path, mass):
    d = np.genfromtxt(path, names=True, delimiter=",")

    def columns(prefix):
        return np.stack([d[f"{prefix}{j}"] for j in range(1, 8)], axis=1)

    q, v, tau = columns("pos"), columns("vel"), columns("tau")
    if (
        not np.isfinite(np.stack([q, v, tau])).all()
        or not np.all(np.diff(d["timestamp"]) > 0)
        or not np.allclose(d["force_z"], -9.81 * mass)
    ):
        raise ValueError(f"Unexpected telemetry in {path.name}")
    # Use position and velocity alone to find the quiet elevated interval.
    hold = (q[:, 1] < -0.25) & (np.max(abs(v), axis=1) < 0.02)
    selected = np.convolve(hold.astype(float), np.ones(9), mode="same") == 9
    if selected.sum() < 5:
        raise ValueError(f"No stationary elevated hold in {path.name}")
    return q[selected], tau[selected]


def predict(panda, arm, q, mass):
    # Gripper width is normalized in the recording. Use symmetric fingers
    # and put the nominal payload at the tool center.
    state = np.r_[q, 0.02, -0.02]
    _, bias, p, r = dynamics(arm, state, np.zeros(9))
    center = panda._center(p, r)
    jac = point_jacobian(arm, p, r, panda.wrist, center)
    return (bias - mass * (arm.gravity @ jac))[:7]


def rescale(arm, scales):
    factors = np.ones(len(arm.mass))
    for g, s in zip(GROUPS, scales, strict=True):
        factors[g] = s
    return arm._replace(mass=arm.mass * factors, inertia=arm.inertia * factors[:, None, None])


def fit(panda, training):
    from scipy.optimize import lsq_linear

    # Equal weight per recording. Constrain effective mass changes around
    # the nominal model. One posture cannot identify individual link inertias.
    x, y = [], []
    for mass, q, tau in training:
        state = q.mean(axis=0)
        base = predict(panda, panda.arm, state, mass)
        y.append(tau.mean(axis=0) - base)
        x.append(
            np.stack(
                [
                    predict(panda, rescale(panda.arm, 1 + delta), state, mass) - base
                    for delta in np.eye(len(GROUPS))
                ],
                axis=1,
            )
        )
    result = lsq_linear(
        np.vstack([*x, np.eye(len(GROUPS))]),
        np.concatenate([*y, np.zeros(len(GROUPS))]),
        bounds=(-0.25, 0.25),
    )
    if not result.success:
        raise ValueError("Could not fit static model")
    return 1 + result.x, np.mean(y, axis=0)


def evaluate(folder):
    panda = Panda()
    inputs = {}
    for filename, mass, split in trials():
        path = folder / filename
        q, tau = load(path, mass)
        inputs[filename] = (mass, split, q, tau, hashlib.sha256(path.read_bytes()).hexdigest())
    signature = "".join(path + row[-1] for path, row in sorted(inputs.items()))
    if hashlib.sha256(signature.encode()).hexdigest() != CHECKSUM:
        raise ValueError("Recording hashes differ from the pinned NAD revision")
    scales, offset = fit(panda, [(m, q, t) for m, s, q, t, _ in inputs.values() if s == "train"])
    adjusted = rescale(panda.arm, scales)
    records = {}
    for filename, (mass, split, q, tau, digest) in inputs.items():
        row = {"split": split, "samples": len(q), "sha256": digest}
        for key, arm in (("nominal", panda.arm), ("adjusted", adjusted)):
            values = np.stack([predict(panda, arm, pose, mass) for pose in q])
            row[key] = abs(values - tau).mean(axis=0).tolist()
            if key == "nominal":
                row["offset"] = abs(values + offset - tau).mean(axis=0).tolist()
        records[filename] = row
    by_split = {}
    for split in ("train", "test", "unseen_mass", "published_test"):
        rows = [
            r
            for name, r in records.items()
            if (name.startswith("test/") if split == "published_test" else r["split"] == split)
        ]
        result = {"trials": len(rows), "samples": sum(r["samples"] for r in rows)}
        for method in ("nominal", "adjusted", "offset"):
            errors = np.array([r[method] for r in rows])
            result[method + "_mae_Nm"] = float(errors.mean())
            result[method + "_joint_mae_Nm"] = errors.mean(axis=0).tolist()
        by_split[split] = result
    return {
        "dataset": "frankzydou/NAD",
        "revision": REVISION,
        "scales": scales.tolist(),
        "offset_Nm": offset.tolist(),
        "summary": by_split,
        "recordings": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local data/franka/lift_hold directory")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder), allow_nan=False, indent=2))
