"""Offline calibration for time-aligned actuator, force and inverse dynamics logs."""

from dataclasses import dataclass

import numpy as np

from .actuation import SeriesMotor
from .calibration import _fit_pair


def fit_series_motor(
    *,
    dt,
    voltage,
    current,
    temperature,
    rotor_q,
    rotor_v,
    q,
    v,
    effort,
    ratio,
    voltage_limit,
    ambient=293.15,
    alpha=0.00393,
    mask=None,
):
    """Identify a single elastic drive from unsaturated SI telemetry.

    Voltage and joint-side transmitted effort have T samples. Other arrays
    start with the initial observation. Mask out current or effort limiting.
    """
    u = np.asarray(voltage, float)
    if u.ndim != 1 or not 0 < dt < np.inf or not 0 < ratio < np.inf:
        raise ValueError("Expected one voltage trace, positive dt and gear ratio")
    use = np.ones(u.shape, bool) if mask is None else np.asarray(mask)
    if use.shape != u.shape or use.dtype.kind != "b" or use.sum() < 6:
        raise ValueError("Need at least six valid intervals")

    def trace(x, n):
        a = np.asarray(x, float)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError("Expected finite synchronized channels")
        return a

    n = len(u)
    amps, temp, angle, speed, pos, vel = (
        trace(a, n + 1) for a in (current, temperature, rotor_q, rotor_v, q, v)
    )
    torque = trace(effort, n)
    resistance_factor = 1 + alpha * (temp[:-1] - ambient)
    A = np.column_stack((amps[1:] * resistance_factor, np.diff(amps) / dt, speed[1:]))[use]
    norm = np.linalg.norm(A, axis=0)
    if np.any(norm == 0) or np.linalg.cond(A / norm) > 1e5:
        raise ValueError("Insufficient electrical excitation")
    resistance, inductance, constant = (
        np.linalg.lstsq(A / norm, trace(u, n)[use], rcond=None)[0] / norm
    )

    def fit(a, b, y):
        return _fit_pair(a[use], b[use], y[use])[0]

    inertia, drag = fit(np.diff(speed) / dt, speed[1:], constant * amps[1:] - torque / ratio)
    slip = speed[1:] / ratio - vel[:-1]
    k, c = fit(angle[1:] / ratio - pos[:-1] - dt * vel[:-1], slip, torque)
    capacity, cooling = fit(
        np.diff(temp) / dt, temp[1:] - ambient, resistance * resistance_factor * amps[1:] ** 2
    )
    model = SeriesMotor(
        voltage_limit,
        resistance,
        inductance,
        constant,
        inertia,
        ratio,
        k,
        c,
        capacity,
        cooling,
        ambient,
        alpha,
        drag,
    )
    model.bind(dt, (1,), None)
    return model


def _features(q, v, a):
    arrays = [np.asarray(x, float) for x in (q, v, a)]
    q, v, a = arrays
    if (
        q.ndim != 2
        or not q.size
        or any(x.shape != q.shape or not np.isfinite(x).all() for x in arrays)
    ):
        raise ValueError("Expected finite [samples, axes] channels")
    i, j = np.triu_indices(q.shape[1])
    # Gravity harmonics, velocity products, and configuration-dependent acceleration terms.
    sin, cos = np.sin(q), np.cos(q)
    return np.column_stack(
        (
            sin,
            cos,
            v,
            np.tanh(v / 0.04),
            a,
            v[:, i] * v[:, j],
            sin[:, i] * cos[:, j],
            cos[:, i] * sin[:, j],
            sin[:, i] * sin[:, j],
            cos[:, i] * cos[:, j],
            (sin[:, :, None] * a[:, None, :]).reshape(len(q), -1),
            (cos[:, :, None] * a[:, None, :]).reshape(len(q), -1),
        )
    )


@dataclass(frozen=True)
class TorqueFit:
    """Empirical feedforward estimator for logged poses. No forward integration."""

    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    def predict(self, q, v, acceleration, *, limits=None):
        x = _features(q, v, acceleration)
        if x.shape[1] != len(self.center):
            raise ValueError("Different robot dimension")
        result = (x - self.center) / self.scale @ self.weights + self.bias
        if limits is not None:
            cap = np.asarray(limits, float)
            if cap.shape != self.bias.shape or not np.isfinite(cap).all() or np.any(cap < 0):
                raise ValueError("Expected an effort bound per axis")
            result = np.clip(result, -cap, cap)
        return result


def fit_torques(q, v, acceleration, effort, *, ridge=1e-4):
    """Fit all joint efforts on a training split, with normalized ridge penalty."""
    x = _features(q, v, acceleration)
    y = np.asarray(effort, float)
    if y.shape != np.shape(q) or len(x) < 2 or not np.isfinite(y).all() or not 0 < ridge < np.inf:
        raise ValueError("Invalid torque samples or penalty")
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-10] = 1.0
    x = (x - center) / scale
    bias = y.mean(0)
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * ridge * len(x), x.T @ (y - bias))
    return TorqueFit(center, scale, weights, bias)


@dataclass(frozen=True)
class StanceDetector:
    """Force hysteresis in the transducer's own units. Operates one foot at a time."""

    release: float
    engage: float

    def __post_init__(self):
        if not -np.inf < self.release < self.engage < np.inf:
            raise ValueError("Expected ordered finite contact thresholds")

    @classmethod
    def fit(cls, force):
        samples = np.asarray(force, float)
        if samples.ndim != 1 or len(samples) < 10 or not np.isfinite(samples).all():
            raise ValueError("Expected a force trace with loaded and unloaded intervals")
        low, high = np.quantile(samples, [0.1, 0.9])
        return cls(float(low + 0.15 * (high - low)), float(low + 0.35 * (high - low)))

    def classify(self, force, *, initial=False):
        samples = np.asarray(force, float)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError("Expected a finite foot load trace")
        result = np.empty(len(samples), bool)
        for i, value in enumerate(samples):
            initial = value > self.release if initial else value >= self.engage
            result[i] = initial
        return result
