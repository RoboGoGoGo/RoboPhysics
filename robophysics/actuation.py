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


@dataclass(frozen=True)
class SeriesMotor:
    """DC motor, ideal reduction, elastic output and lumped winding heat.

    All fields accept scalars or one value per axis in SI units. Ratio is
    shaft radians per joint unit. Resistance is specified at ambient (K).
    The same constant sets torque per ampere and back EMF per rad/s.
    """

    voltage_limit: float
    resistance: float
    inductance: float
    constant: float
    rotor_inertia: float
    ratio: float
    stiffness: float
    damping: float
    heat_capacity: float
    cooling: float
    ambient: float = 293.15
    alpha: float = 0.00393
    rotor_drag: float = 0.0
    current_limit: float | None = None
    derate_start: float | None = None
    shutdown: float | None = None

    def bind(self, dt, shape, drive):
        if drive is not None:
            raise ValueError("SeriesMotor uses direct voltage control")
        values = {}
        for name, field in vars(self).items():
            if name in ("current_limit", "derate_start", "shutdown") and field is None:
                continue
            a = np.asarray(field)
            if a.shape not in ((), shape) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
                raise ValueError(f"Invalid motor coefficient {name}")
            allowed_zero = name in ("damping", "cooling", "alpha", "rotor_drag")
            if np.any(a < 0 if allowed_zero else a <= 0):
                raise ValueError(f"Invalid motor coefficient {name}")
            values[name] = np.broadcast_to(a, shape).astype(float)
        if self.derate_start is not None or self.shutdown is not None:
            if not {"derate_start", "shutdown", "current_limit"} <= values.keys() or not np.all(
                (values["ambient"] < values["derate_start"])
                & (values["derate_start"] < values["shutdown"])
            ):
                raise ValueError(
                    "Thermal limiting requires current_limit and ambient < derate_start < shutdown"
                )
        return _Circuit(**values, dt=dt)


@dataclass(frozen=True, kw_only=True)
class _Circuit(SeriesMotor):
    dt: float

    def on_device(self, array):
        return _Circuit(
            **{k: array(v) if k != "dt" and v is not None else v for k, v in vars(self).items()}
        )

    def advance(self, xp, x, drive, cap):
        dt = self.dt
        temp = x["arm.winding_temperature"]
        current = x["arm.current"]
        rotor = x["arm.rotor_v"]
        angle = x["arm.rotor_q"]
        r = self.resistance * (1 + self.alpha * (temp - self.ambient))
        # Eliminate current from the backward Euler shaft equation.
        conductance = 1 / (r + self.inductance / dt)
        emf = x["arm.voltage"] + self.inductance / dt * current
        inertia = self.rotor_inertia / dt
        mobility = 1 / (inertia + self.rotor_drag + self.constant**2 * conductance)
        unloaded = mobility * (inertia * rotor + self.constant * conductance * emf)
        # Joint velocity is held during the motor substep. Solve for the
        # spring reaction, including the reflected load at the rotor.
        gain = self.damping + self.stiffness * dt
        torque = (
            self.stiffness * (angle / self.ratio - x["arm.q"])
            + gain * (unloaded / self.ratio - x["arm.v"])
        ) / (1 + gain * mobility / self.ratio**2)
        effort = x["arm.effort"]
        effort[:] = xp.maximum(-cap, xp.minimum(cap, torque))
        speed = unloaded - mobility * effort / self.ratio
        amps = conductance * (emf - self.constant * speed)
        if self.current_limit is not None:
            # Ideal four-quadrant current regulator. On a saturated axis the
            # shaft sees prescribed current, so remove electrical damping and
            # re-solve the coupled rotor and elastic transmission.
            limit = self.current_limit
            if self.shutdown is not None:
                limit = limit * xp.clip(
                    (self.shutdown - temp) / (self.shutdown - self.derate_start), 0.0, 1.0
                )
            x["arm.available_current"][:] = limit
            limited = abs(amps) > limit
            amps = xp.maximum(-limit, xp.minimum(limit, amps))
            mobility = 1 / (inertia + self.rotor_drag)
            unloaded = mobility * (inertia * rotor + self.constant * amps)
            reaction = (
                self.stiffness * (angle / self.ratio - x["arm.q"])
                + gain * (unloaded / self.ratio - x["arm.v"])
            ) / (1 + gain * mobility / self.ratio**2)
            effort[:] = xp.where(limited, xp.maximum(-cap, xp.minimum(cap, reaction)), effort)
            speed = xp.where(limited, unloaded - mobility * effort / self.ratio, speed)
            x["arm.copper_energy"][:] += dt * r * amps**2
        rotor[:] = speed
        angle[:] = angle + dt * rotor
        current[:] = amps
        temp[:] = self.ambient + (
            (temp - self.ambient) * self.heat_capacity + dt * r * current**2
        ) / (self.heat_capacity + dt * self.cooling)
