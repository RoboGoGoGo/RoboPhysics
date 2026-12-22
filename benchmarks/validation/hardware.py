"""Offline tests of World forces and WorldBatch trajectories on held-out measurements."""

import hashlib
from dataclasses import asdict, replace
from io import BytesIO

import numpy as np

from benchmarks import measured_hinge, rubber
from robophysics.calibration import fit_hinge
from robophysics.elastic import SoftBody
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def _log(folder, name):
    raw = (folder / (name + ".csv")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != measured_hinge.DIGESTS[name]:
        raise ValueError(f"Unexpected digest for {name}.csv")
    return np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1).T


def _windows(data, dt, steps):
    """Start on recorded samples and hold the last available torque at each tick."""
    t, q, v, torque = data
    if not 0 < dt < np.inf or type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive timestep and step count")
    if np.any(np.diff(t) <= 0) or not np.isfinite(data).all():
        raise ValueError("Expected finite measurements at increasing times")
    starts = []
    i = 0
    while i < len(t) and t[i] + steps * dt <= t[-1]:
        starts.append(i)
        i = np.searchsorted(t, t[i] + steps * dt)
    if not starts:
        raise ValueError("No complete evaluation windows")
    ticks = t[starts] + dt * np.arange(steps)[:, None]
    controls = torque[np.searchsorted(t, ticks, side="right") - 1]
    ends = t[starts] + steps * dt
    target = np.column_stack([np.interp(ends, t, x) for x in (q, v)])
    return np.column_stack((q[starts], v[starts])), controls, target


def _replay(model, data, dt, steps):
    initial, actions, target = _windows(data, dt, steps)
    # Paired lanes share initial conditions. Only the second half disables torque.
    n = len(initial)
    batch = WorldBatch(World(dt=dt, q=[0.0], v=[0.0], **model), 2 * n)
    snapshots = batch.state_dict()
    for lane, snapshot in enumerate(snapshots):
        q, v = initial[lane % n]
        snapshot["state"].update({"arm.q": [q], "arm.v": [v]})
    batch.restore(snapshots)
    effort = np.concatenate((actions, np.zeros_like(actions)), axis=1)
    keys = ("arm.q", "arm.v")
    trace = batch.rollout({"arm.effort": effort[..., None]}, fields=keys)
    final = np.column_stack([trace[key][-1, :, 0] for key in keys])
    result = {"windows": n}
    for label, predicted in zip(
        ("measured_torque", "zero_torque"), np.split(final, 2), strict=True
    ):
        err = predicted - target
        result[label] = {
            "rmse": np.sqrt(np.mean(err**2, axis=0)).tolist(),
            "p95_absolute": np.quantile(abs(err), 0.95, axis=0).tolist(),
            "bias": err.mean(axis=0).tolist(),
        }
    return result


def _balance(fit, data, duration=0.2):
    """Measure unexplained angular impulse without integrating a simulated trajectory."""
    t, q, v, torque = data
    drive = torque - fit.gravity_moment * np.sin(q) - fit.damping * v - fit.friction * np.sign(v)
    impulse = np.r_[0.0, np.cumsum(0.5 * np.diff(t) * (drive[1:] + drive[:-1]))]
    stop = np.searchsorted(t, t + duration)
    stop = stop[stop < len(t)]
    if not len(stop):
        raise ValueError("No complete impulse windows")
    start = np.arange(len(stop))
    residual = fit.inertia * (v[stop] - v[start]) - (impulse[stop] - impulse[start])
    peak = abs(residual).argmax()
    return {
        "peak_abs_Nm_s": float(abs(residual[peak])),
        "p95_abs_Nm_s": float(np.quantile(abs(residual), 0.95)),
        "peak_start_s": float(t[peak]),
        "peak_end_s": float(t[stop[peak]]),
    }


def pendulum(check):
    fit = fit_hinge(*_log(check.data_dir, "ilqr"), window=20)
    dt = 0.002
    trials = []
    check.details.update(
        fit_log="ilqr",
        fit=asdict(fit),
        sha256=measured_hinge.DIGESTS,
        dt_s=dt,
        impulse_balance_200ms={},
        units=["rad", "rad/s"],
        evaluations=trials,
    )
    for name in ("direct_collocation", "ddp", "energy_shaping"):
        data = _log(check.data_dir, name)
        check.details["impulse_balance_200ms"][name] = _balance(fit, data)
        for steps, angle_limit, speed_limit in [
            (25, 0.02, 0.4),
            (100, 0.06, 0.5),
            (250, 0.15, 0.75),
        ]:
            trial = _replay(fit.model(), data, dt, steps)
            refined = _replay(fit.model(), data, dt / 2, steps * 2)
            trial["half_step_rmse"] = refined["measured_torque"]["rmse"]
            # Separate physical accuracy from regression against scalar replay.
            _, scalar = measured_hinge.replay(fit.model(), data, steps * dt)
            trial["scalar_variable_step_rmse"] = scalar.tolist()
            trials.append({"log": name, "horizon_s": steps * dt, **trial})
            prefix = f"{name}_{steps * 2}ms"
            q, v = trial["measured_torque"]["rmse"]
            check.error(prefix + "_angle_rmse_rad", q, angle_limit, diagnostic=True)
            check.error(prefix + "_speed_rmse_rad_s", v, speed_limit, diagnostic=True)
            check.error(prefix + "_angle_rmse_rad_vs_scalar", q, scalar[0] + 0.01)
            check.error(prefix + "_speed_rmse_rad_s_vs_scalar", v, scalar[1] + 0.1)
            check.error(prefix + "_angle_rmse_change_rad", q - trial["half_step_rmse"][0], 0.01)
            check.error(prefix + "_speed_rmse_change_rad_s", v - trial["half_step_rmse"][1], 0.05)
            check.error(
                prefix + "_angle_vs_unforced", q, trial["zero_torque"]["rmse"][0], diagnostic=True
            )


def _plane_stress(material, mode, stretch):
    """Find the thickness giving zero transverse stress at each prescribed stretch."""
    F = rubber.deformation(mode, stretch)
    lo = F[:, 2, 2].copy()
    hi = 1.1 * lo
    F[:, 2, 2] = hi
    if (material.stress(F)[:, 2, 2] < 0).any():
        raise ValueError("Cannot bracket the traction-free thickness")
    for _ in range(48):
        mid = (lo + hi) / 2
        F[:, 2, 2] = mid
        negative = material.stress(F)[:, 2, 2] < 0
        lo = np.where(negative, mid, lo)
        hi = np.where(negative, hi, mid)
    return F


def _coupon(material, gradient):
    # Impose an affine boundary on a cube. The interior node is free.
    block = SoftBody.block((0.01,) * 3, (2,) * 3, material, split="alternating")
    block.x[:] = block.rest @ gradient.T
    block.targets[:] = block.x
    block.pinned[:] = ((block.rest == block.rest.min(0)) | (block.rest == block.rest.max(0))).any(1)
    dt = 0.5 * block.max_dt
    world = World(dt=dt, gravity=(0.0, 0.0, 0.0), materials={"coupon": block})
    force = world.step()["material.coupon.reaction"] / dt
    size = np.ptp(block.x, axis=0)
    areas = np.prod(size) / size
    traction = (
        np.array([force[block.rest[:, i] == block.rest[:, i].max(), i].sum() for i in range(3)])
        / areas
    )
    return traction, force.sum(0)


def rubber_coupon(check):
    samples = rubber.measurements(check.data_dir / "treloar-source.pdf")
    fit = rubber.fit(*samples["uniaxial"], gent=True)
    # Illustrative nearly incompressible bulk modulus. The table does not identify it.
    material = replace(fit, density=1000.0, bulk=2e9)
    check.details.update(sha256=rubber.SOURCE, fit_mode="uniaxial", material=asdict(material))
    for mode, limit in (("biaxial", 1.0), ("planar", 0.5)):
        stretch, measured = samples[mode]
        F = _plane_stress(material, mode, stretch)
        results = [_coupon(material, g) for g in F]
        stress, balance = map(np.asarray, zip(*results, strict=True))
        predicted = stress[:, 0] * 1e-6
        err = predicted - measured
        check.details[mode] = {
            "count": len(measured),
            "stretch": stretch.tolist(),
            "predicted_MPa": predicted.tolist(),
            "mae_MPa": float(abs(err).mean()),
            "peak_error_MPa": float(abs(err).max()),
            "max_volume_change": float(abs(np.linalg.det(F) - 1).max()),
        }
        check.error(mode + "_rmse_MPa", np.sqrt(np.mean(err**2)), limit)
        check.error(mode + "_transverse_Pa", stress[:, 2], 1.0e-4)
        check.error(mode + "_imbalance_N", balance, 1.0e-8)
