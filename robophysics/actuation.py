"""Joint-side motor response shared by NumPy and CUDA worlds."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointMotor:
    """Per-axis motor parameters in joint units, with a common integer delay."""

    time_constant: float | np.ndarray = 0.0
    no_load_speed: float | np.ndarray = np.inf
    efficiency: float | np.ndarray = 1.0
    backlash: float | np.ndarray = 0.0
    delay: int = 0

    def bind(self, dt, shape, drive):
        def vector(value):
            a = np.asarray(value)
            if a.shape not in ((), shape) or a.dtype.kind not in "fiu":
                raise ValueError("Motor coefficients must be numeric scalars or joint vectors")
            return np.broadcast_to(a, shape).astype(float)

        tau, speed, efficiency, play = map(
            vector, (self.time_constant, self.no_load_speed, self.efficiency, self.backlash)
        )
        if (
            not np.all((tau >= 0) & np.isfinite(tau))
            or not np.all(speed > 0)
            or not np.all((efficiency > 0) & (efficiency <= 1))
            or not np.all((play >= 0) & np.isfinite(play))
            or type(self.delay) is not int
            or self.delay < 0
        ):
            raise ValueError("Invalid joint motor parameters")
        if np.any(play > 0) and (drive is None or np.any((play > 0) & (drive.kp <= 0))):
            raise ValueError("Backlash requires position control on the affected axes")
        gain = np.ones(shape)
        active = tau > 0
        gain[active] = -np.expm1(-dt / tau[active])
        return _Response(gain, speed, efficiency, play * 0.5, self.delay)


@dataclass(frozen=True)
class _Response:
    gain: np.ndarray
    speed: np.ndarray
    efficiency: np.ndarray
    half_play: np.ndarray
    delay: int

    def on_device(self, array):
        return _Response(
            array(self.gain),
            array(self.speed),
            array(self.efficiency),
            array(self.half_play),
            self.delay,
        )

    def advance(self, xp, x, drive, cap):
        if drive is None:
            request = x["arm.command"]
        else:
            # Hysteretic play operator. A reversal must traverse the lost motion.
            target = x["arm.target_q"]
            position = x["arm.gear_q"]
            position[:] = xp.maximum(
                target - self.half_play, xp.minimum(target + self.half_play, position)
            )
            request = drive._effort(
                xp, cap, x["arm.q"], x["arm.v"], position, x["arm.target_v"], x["arm.feedforward"]
            )
        if self.delay:
            pending = x["arm.pending"]
            shifted = xp.concatenate((pending[..., 1:, :], request[..., None, :]), -2)
            request = pending[..., 0, :]
        shaft = x["arm.motor_effort"]
        shaft[:] = shaft + self.gain * (request - shaft)
        if self.delay:
            pending[:] = shifted
        # A linear motoring envelope and full braking up to the stall rating.
        fraction = 1 - xp.sign(shaft) * x["arm.v"] / self.speed
        available = cap * xp.clip(fraction, 0.0, 1.0)
        x["arm.effort"][:] = self.efficiency * xp.maximum(-available, xp.minimum(available, shaft))
