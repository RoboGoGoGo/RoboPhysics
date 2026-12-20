"""Estimate passive loads from recorded transitions and sample repeatable variants."""

from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from .arm import _array, dynamics
from .surfaces import ContactPair, Surface
from .urdf import Robot


def _fit_pair(a, b, y):
    """Nonnegative two-coefficient fit, including both boundary solutions."""
    design = np.column_stack((a, b))
    if len(y) < 3 or not np.isfinite(design).all() or not np.isfinite(y).all():
        raise ValueError("Need at least three finite samples")
    scale = np.linalg.norm(design, axis=0)
    if np.any(scale == 0) or np.linalg.cond(design / scale) > 1e5:
        raise ValueError("Insufficient independent excitation")
    candidates = [np.maximum(0, np.linalg.lstsq(design / scale, y, rcond=None)[0] / scale)]
    for j in (0, 1):
        c = np.zeros(2)
        c[j] = max(0.0, design[:, j] @ y / scale[j] ** 2)
        candidates.append(c)
    errors = [np.mean((design @ c - y) ** 2) for c in candidates]
    return candidates[np.argmin(errors)], float(np.sqrt(min(errors)))


@dataclass(frozen=True)
class PassiveFit:
    robot: Robot
    samples: tuple[int, ...]
    rms_effort: tuple[float, ...]


def fit_passive(robot, q, v, effort, dt, *, min_speed=1e-4, mask=None):
    """Fit viscous and dry friction from synchronized, unloaded sliding motion.

    q and v include the initial observation. effort[k] acts from k to k+1.
    Exclude all external loads with a boolean mask over transitions.
    """
    if robot.couplings or not 0 < dt < np.inf or not 0 <= min_speed < np.inf:
        raise ValueError("Expected uncoupled robot, positive dt and nonnegative speed threshold")
    n = len(robot.joint_names)
    count = len(effort)
    q = _array(q, (count + 1, n))
    v = _array(v, q.shape)
    effort = _array(effort, (count, n))
    use = np.ones(count, bool) if mask is None else np.asarray(mask).copy()
    if use.shape != (count,) or use.dtype.kind != "b":
        raise ValueError("Expected a boolean mask per transition")
    # A stop or speed clamp on one joint can transmit loads across the tree.
    use &= np.all(
        (q[1:] > robot.limits[:, 0] + 1e-8)
        & (q[1:] < robot.limits[:, 1] - 1e-8)
        & (abs(v[1:]) < robot.speed - 1e-8),
        axis=1,
    )
    residual = np.zeros_like(effort)
    arm = robot.arm._replace(damping=np.zeros(n))
    for i in np.flatnonzero(use):
        mass, bias, _, _ = dynamics(arm, q[i], v[i])
        residual[i] = effort[i] - bias - mass @ ((v[i + 1] - v[i]) / dt)
    damping = robot.arm.damping.copy()
    friction = robot.frictionloss.copy()
    samples, errors = [], []
    for j in range(n):
        valid = use & (abs(v[1:, j]) > min_speed) & (v[1:, j] * v[:-1, j] > 0)
        try:
            pair, error = _fit_pair(v[:-1, j][valid], np.sign(v[1:, j][valid]), residual[valid, j])
        except ValueError as exc:
            raise ValueError(f"Cannot fit joint {robot.joint_names[j]}: {exc}") from exc
        damping[j], friction[j] = pair
        samples.append(int(valid.sum()))
        errors.append(error)
    result = replace(robot, arm=arm._replace(damping=damping), frictionloss=friction)
    return PassiveFit(result, tuple(samples), tuple(errors))


def fit_surface(compression, rate, force, *, friction):
    """Fit a single loaded patch. Compression and compressive force are positive."""
    x = np.asarray(compression, dtype=float)
    if x.ndim != 1 or (x < 0).any():
        raise ValueError("Expected nonnegative compression in metres")
    f = _array(force, x.shape)
    if (f < 0).any():
        raise ValueError("Expected compressive force")
    (k, d), rms = _fit_pair(x, _array(rate, x.shape), f)
    return Surface(friction, k, d), rms


def fit_resistance(time, speed, spin, *, radius, friction, gravity=9.81):
    """Fit a level solid-sphere coast from horizontal speed and axial rad/s.

    Use the unpowered, rolling-without-slip interval before either rate
    reaches zero. Returns the contact pair and RMS residuals in m/s, rad/s.
    """
    t = np.asarray(time, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 3
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not (0 < radius < np.inf and 0 < gravity < np.inf)
    ):
        raise ValueError("Expected increasing timestamps, positive radius and gravity")
    values = np.column_stack((_array(speed, t.shape), _array(spin, t.shape)))
    if np.any(values * values[0] <= 0):
        raise ValueError("Exclude stops and reversals")
    rates = abs(values)
    dt = t - t.mean()
    slope = dt @ rates / (dt @ dt)
    if np.any(slope > 0):
        raise ValueError("Expected passive deceleration")
    # Rolling effective mass is m + I/r². Spin acts on I alone.
    roll, twirl = -slope * np.array([1.4, 0.4 * radius]) / gravity
    if friction < (5 / 7) * roll:
        raise ValueError("Insufficient traction for rolling without slip")
    residual = rates - rates.mean(axis=0) - dt[:, None] * slope
    return ContactPair(friction, rolling=float(roll), spinning=float(twirl)), np.sqrt(
        np.mean(residual**2, axis=0)
    )


@dataclass(frozen=True)
class Variation:
    """Uniform fractional half widths relative to the supplied nominal model."""

    mass: float = 0.0
    friction: float = 0.0
    damping: float = 0.0
    stiffness: float = 0.0

    def __post_init__(self):
        if not all(0 <= x < 1 for x in (self.mass, self.friction, self.damping, self.stiffness)):
            raise ValueError("Variation fractions must be in [0,1)")

    def sample(self, robot, *, seed, bodies=(), surfaces=None):
        """Return independent World keyword arguments for one seeded episode."""
        rng = np.random.default_rng(seed)

        def factors(width, size=None):
            return rng.uniform(1 - width, 1 + width, size)

        model = deepcopy(robot)
        arm = model.arm
        scale = factors(self.mass, len(arm.mass))
        arm.mass[:] *= scale
        arm.inertia[:] *= scale[:, None, None]
        arm.damping[:] *= factors(self.damping, len(arm.damping))
        model.frictionloss[:] *= factors(self.friction, len(model.frictionloss))
        # Keep all pieces of one authored collision shape on the same surface.
        scales = {}
        probes = []
        for i, p in enumerate(model.spheres):
            name = model.sphere_names[i] if model.sphere_names else None
            key = (p.body, name if name is not None else i)
            if key not in scales:
                scales[key] = factors(self.friction)
            probes.append(replace(p, friction=p.friction * scales[key]))
        options = replace(model, spheres=tuple(probes)).world_options()
        options["bodies"] = deepcopy(tuple(bodies))
        for body in options["bodies"]:
            scale = factors(self.mass)
            body.mass *= scale
            body.inertia *= scale
            body.angular_momentum *= scale
            body.friction *= factors(self.friction)
        if surfaces:

            def vary(s):
                scale = factors(self.friction)
                return replace(
                    s,
                    friction=s.friction * scale,
                    kinetic=None if s.kinetic is None else s.kinetic * scale,
                    **(
                        {"rolling": s.rolling * scale, "spinning": s.spinning * scale}
                        if isinstance(s, ContactPair)
                        else {
                            "stiffness": s.stiffness * factors(self.stiffness),
                            "damping": s.damping * factors(self.damping),
                        }
                    ),
                )

            options["surfaces"] = {k: vary(s) for k, s in sorted(surfaces.items())}
        return options


@dataclass(frozen=True)
class HingeFit:
    """Effective single pendulum parameters in SI units, zero pointing down."""

    inertia: float
    gravity_moment: float
    damping: float
    friction: float
    rms_torque: float

    def model(self):
        """Rigid equivalent with the same pivot inertia and first moment.

        Individual mass, COM and link inertia are not separately identifiable.
        Use only for unloaded motion about this pivot.
        """
        from .arm import Arm

        radius = self.inertia * 9.81 / (2 * self.gravity_moment)
        arm = Arm(
            np.array([0, 0]),
            np.array([-1, 0]),
            np.zeros((2, 3)),
            np.array([np.eye(3)] * 2),
            np.array([[0.0, 1.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -radius]]),
            np.array([np.zeros((3, 3)), np.eye(3) * self.inertia / 2]),
            np.array([0.0, self.gravity_moment / (radius * 9.81)]),
            np.zeros(1),
            np.array([self.damping]),
            np.array([0.0, 0.0, -9.81]),
            np.array([False]),
        )
        return {"arm": arm, "frictionloss": np.array([self.friction])}


def fit_hinge(time, angle, speed, torque, *, window):
    """Fit unloaded hinge dynamics by matching angular impulse on sliding windows.

    Samples are simultaneous (s, rad, rad/s, Nm). Window counts intervals.
    Use unwrapped angles with zero at stable equilibrium and measured torque
    at the joint. Windows with a reversal or a stationary sample are excluded.
    """
    t = np.asarray(time, dtype=float)
    if (
        t.ndim != 1
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or type(window) is not int
        or not 0 < window < len(t)
    ):
        raise ValueError("Expected increasing timestamps and a valid window")
    q, v, u = (_array(a, t.shape) for a in (angle, speed, torque))
    samples = np.column_stack((np.sin(q), v, np.sign(v), u))
    integral = np.vstack(
        (np.zeros(4), np.cumsum((samples[:-1] + samples[1:]) * (0.5 * np.diff(t))[:, None], axis=0))
    )
    spans = np.lib.stride_tricks.sliding_window_view(v, window + 1)
    use = (spans.min(1) > 0) | (spans.max(1) < 0)
    avg = (integral[window:] - integral[:-window]) / (t[window:] - t[:-window])[:, None]
    design = np.column_stack(((v[window:] - v[:-window]) / (t[window:] - t[:-window]), avg[:, :3]))[
        use
    ]
    y = avg[use, 3]
    scale = np.linalg.norm(design, axis=0)
    if len(y) < 5 or np.any(scale == 0) or np.linalg.cond(design / scale) > 1e5:
        raise ValueError("Insufficient independent sliding motion")
    # Both friction terms may lie on the nonnegative boundary.
    candidates = []
    for columns in ([0, 1, 2, 3], [0, 1, 2], [0, 1, 3], [0, 1]):
        c = np.zeros(4)
        c[columns] = np.linalg.lstsq(design[:, columns], y, rcond=None)[0]
        if np.all(c >= 0) and min(c[:2]) > 0:
            candidates.append(
                HingeFit(*map(float, c), float(np.mean((design @ c - y) ** 2) ** 0.5))
            )
    if not candidates:
        raise ValueError("No physical hinge fit")
    return min(candidates, key=lambda fit: fit.rms_torque)
